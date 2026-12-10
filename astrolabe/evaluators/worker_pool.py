"""Framework-wide, evaluator-agnostic single-GPU multi-slot worker pool.

Enables any evaluator backend (RF3, AF3, Protenix, Boltz, Chai1, AF2, ESMFold,
Mol-1, or custom daemon/runner callables) to saturate spare VRAM and compute
headroom on a single GPU via isolated multi-slot workers while preserving:
- Conservative default ``workers_per_gpu=1`` for backwards compatibility.
- Explicit VRAM budget guard (refusing to oversubscribe GPU memory above
  ``vram_budget_mb`` unless explicitly configured to ``clamp``).
- Least-pending worker routing with round-robin tie-breaking.
- Strict per-worker execution isolation (``max_inflight_per_worker=1`` default).
- Explicit health tracking and worker quarantine on crash (errors propagate
  cleanly to callers; never swallowed or silently retried).
- Optional ``ResourceBroker`` (``astrolabe.runtime.admission``) integration for
  certified concurrent GPU slot leases and VRAM accounting.
- Exact per-request and aggregate telemetry (``queue_wait_ms``,
  ``active_workers``, ``in_flight``, ``utilization_slots``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import threading
import time
from typing import Any


__all__ = [
    "WORKERS_PER_GPU_ENV",
    "WorkerPoolError",
    "PoolExhaustedError",
    "RequestTelemetry",
    "WorkerSlotStats",
    "PoolFuture",
    "resolve_workers_per_gpu",
    "resolve_vram_workers",
    "GpuEvaluatorPool",
    "runner_shutdown_lock",
    "close_runner_pool_worker",
    "shutdown_runner_pool",
]


WORKERS_PER_GPU_ENV = "ASTROLABE_WORKERS_PER_GPU"
_RECENT_TELEMETRY_LIMIT = 128


class WorkerPoolError(RuntimeError):
    """Base error raised for GPU evaluator pool lifecycle/routing failures."""


class PoolExhaustedError(WorkerPoolError):
    """Raised when no healthy evaluator worker remains available."""


def resolve_workers_per_gpu(
    workers_per_gpu: int | None = None,
    *,
    default: int = 1,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve and validate ``workers_per_gpu`` from argument or environment."""
    if isinstance(default, bool) or not isinstance(default, int) or default < 1:
        raise ValueError("default workers_per_gpu must be a positive integer")
    if workers_per_gpu is not None:
        if isinstance(workers_per_gpu, bool) or not isinstance(workers_per_gpu, int) or workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be a positive integer")
        return workers_per_gpu
    environ = os.environ if env is None else env
    raw = environ.get(WORKERS_PER_GPU_ENV)
    if raw is None or not str(raw).strip():
        return default
    try:
        parsed = int(str(raw).strip())
    except ValueError as error:
        raise ValueError(
            f"{WORKERS_PER_GPU_ENV} must be a positive integer; got {raw!r}"
        ) from error
    if parsed < 1:
        raise ValueError(f"{WORKERS_PER_GPU_ENV} must be >= 1; got {parsed}")
    return parsed


def _positive_finite(value: float | int, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _nonnegative_finite(value: float | int, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be non-negative and finite")
    return float(value)


def resolve_vram_workers(
    requested: int,
    *,
    vram_budget_mb: float | None = None,
    per_worker_vram_mb: float | None = None,
    vram_headroom_mb: float = 0.0,
    vram_budget_policy: str = "raise",
) -> tuple[int, bool, float | None, float | None, float]:
    """Validate a multi-slot VRAM budget before any worker/child is spawned.

    Returns ``(effective_workers, clamped, budget_mb, per_worker_mb,
    headroom_mb)``. Raises ``ValueError`` instead of launching workers that
    cannot fit the configured budget.
    """
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError("requested workers_per_gpu must be a positive integer")
    if vram_budget_policy not in ("raise", "clamp"):
        raise ValueError("vram_budget_policy must be 'raise' or 'clamp'")
    budget_mb = None if vram_budget_mb is None else _positive_finite(vram_budget_mb, "vram_budget_mb")
    per_worker_mb = (
        None if per_worker_vram_mb is None else _positive_finite(per_worker_vram_mb, "per_worker_vram_mb")
    )
    headroom_mb = _nonnegative_finite(vram_headroom_mb, "vram_headroom_mb")
    effective = requested
    clamped = False
    if budget_mb is not None and per_worker_mb is not None:
        usable_mb = budget_mb - headroom_mb
        if usable_mb <= 0:
            raise ValueError(
                f"Usable VRAM budget must be positive after headroom "
                f"(vram_budget_mb={budget_mb}, vram_headroom_mb={headroom_mb})"
            )
        max_by_vram = int(usable_mb // per_worker_mb)
        if max_by_vram < 1:
            raise ValueError(
                f"per_worker_vram_mb ({per_worker_mb:.1f} MiB) exceeds usable GPU VRAM budget "
                f"({usable_mb:.1f} MiB)"
            )
        if requested > max_by_vram:
            if vram_budget_policy == "clamp":
                effective = max_by_vram
                clamped = True
            else:
                raise ValueError(
                    f"Requested {requested} workers ({requested * per_worker_mb:.1f} MiB) "
                    f"exceeds usable GPU VRAM budget ({usable_mb:.1f} MiB); "
                    f"maximum allowed workers_per_gpu is {max_by_vram}"
                )
    return effective, clamped, budget_mb, per_worker_mb, headroom_mb


def _error_outcome_unknown(error: BaseException) -> bool:
    """Whether the device may still be executing the failed request."""
    try:
        from astrolabe.design.runtime import outcome_is_unknown
    except Exception:  # Import cycle during early startup: fall back conservatively.
        outcome_is_unknown = None
    if outcome_is_unknown is not None:
        try:
            return bool(outcome_is_unknown(error))
        except Exception:
            pass
    return bool(getattr(error, "outcome_unknown", False))


def _default_invoke(worker: Any, request: Any) -> Any:
    if callable(worker):
        return worker(request)
    predict = getattr(worker, "predict", None)
    if callable(predict):
        return predict(request)
    evaluate = getattr(worker, "evaluate", None)
    if callable(evaluate):
        return evaluate(request)
    raise TypeError(
        f"Worker {type(worker).__name__!r} is not callable and has neither .predict() nor .evaluate()"
    )


def _close_worker(worker: Any, closer: Callable[[Any], None] | None) -> None:
    if worker is None:
        return
    if closer is not None:
        closer(worker)
    else:
        close_fn = getattr(worker, "close", None)
        if callable(close_fn):
            close_fn()


@dataclass(frozen=True)
class RequestTelemetry:
    """Per-request routing, queue wait, concurrency, and outcome telemetry."""

    request_index: int
    worker_index: int
    device: str
    queue_wait_ms: float
    broker_lease_wait_ms: float
    exec_ms: float
    active_workers: int
    in_flight: int
    utilization_slots: float
    ok: bool
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkerSlotStats:
    """Immutable health and load snapshot for one GPU worker slot."""

    slot_index: int
    device: str
    initialized: bool
    healthy: bool
    quarantined: bool
    quarantine_reason: str | None
    in_flight: int
    completed: int
    failed: int
    recycled_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PoolFuture(Future):
    """Standard ``Future`` carrying per-request ``RequestTelemetry`` upon completion."""

    def __init__(self) -> None:
        super().__init__()
        self.telemetry: RequestTelemetry | None = None


class _WorkerSlot:
    def __init__(self, slot_index: int, device: str, worker: Any = None, *, initialized: bool = False):
        self.slot_index = slot_index
        self.device = device
        self.worker = worker
        self.initialized = initialized
        self.healthy = True
        self.quarantined = False
        self.quarantine_reason: str | None = None
        self.in_flight = 0
        self.completed = 0
        self.failed = 0
        self.recycled_count = 0
        # Each worker instance is one generation. A quarantine bumps the
        # generation so pre-reserved-but-unstarted work aborts instead of
        # touching a worker that is scheduled for teardown.
        self.generation = 0
        self.close_pending = False
        self.recycle_allowed = True
        self.init_lock = threading.Lock()
        self.exec_lock = threading.Lock()

    def stats(self) -> WorkerSlotStats:
        return WorkerSlotStats(
            slot_index=self.slot_index,
            device=self.device,
            initialized=self.initialized,
            healthy=self.healthy,
            quarantined=self.quarantined,
            quarantine_reason=self.quarantine_reason,
            in_flight=self.in_flight,
            completed=self.completed,
            failed=self.failed,
            recycled_count=self.recycled_count,
        )


class GpuEvaluatorPool:
    """Evaluator-agnostic single-GPU multi-slot worker pool.

    Supports both synchronous ``submit(request).result()`` / ``evaluate(request)``
    and asynchronous ``submit_async(request)`` / ``map_async(requests)``
    execution across ``workers_per_gpu`` isolated worker slots on a single GPU.
    """

    def __init__(
        self,
        *,
        worker_factory: Callable[[int, str], Any] | None = None,
        workers: Sequence[Any] | None = None,
        workers_per_gpu: int | None = None,
        device: str = "cuda:0",
        max_inflight_per_worker: int = 1,
        vram_budget_mb: float | None = None,
        per_worker_vram_mb: float | None = None,
        vram_headroom_mb: float = 0.0,
        vram_budget_policy: str = "raise",
        invoke: Callable[[Any, Any], Any] | None = None,
        worker_closer: Callable[[Any], None] | None = None,
        lazy_init: bool = False,
        quarantine_on_error: bool = True,
        recycle_quarantined: bool = False,
        max_recycles_per_worker: int = 1,
        resource_client: Any = None,
        resource_socket: str | os.PathLike[str] | None = None,
        backend: str = "evaluator",
        identity: str = "gpu_evaluator_pool",
        shape: str = "default",
        phase: str = "compute",
        resident_bytes: int = 0,
        scratch_bytes: int | None = None,
        concurrency_certified: bool = True,
        lease_timeout: float | None = None,
        broker_device: str | None = None,
    ):
        if (worker_factory is None) == (workers is None):
            raise ValueError("Provide exactly one of worker_factory or workers")
        if (
            isinstance(max_inflight_per_worker, bool)
            or not isinstance(max_inflight_per_worker, int)
            or max_inflight_per_worker < 1
        ):
            raise ValueError("max_inflight_per_worker must be a positive integer")
        if vram_budget_policy not in ("raise", "clamp"):
            raise ValueError("vram_budget_policy must be 'raise' or 'clamp'")
        if (
            isinstance(max_recycles_per_worker, bool)
            or not isinstance(max_recycles_per_worker, int)
            or max_recycles_per_worker < 0
        ):
            raise ValueError("max_recycles_per_worker must be a non-negative integer")
        if resource_client is not None and resource_socket is not None:
            raise ValueError("Provide at most one of resource_client or resource_socket")

        if workers is not None:
            worker_list = list(workers)
            if not worker_list:
                raise ValueError("workers sequence must be non-empty")
            requested = (
                len(worker_list)
                if workers_per_gpu is None
                else resolve_workers_per_gpu(workers_per_gpu)
            )
            if requested > len(worker_list):
                raise ValueError(
                    f"workers_per_gpu ({requested}) exceeds provided workers count ({len(worker_list)})"
                )
        else:
            worker_list = None
            requested = resolve_workers_per_gpu(workers_per_gpu)

        effective, vram_clamped, budget_mb, per_worker_mb, headroom_mb = resolve_vram_workers(
            requested,
            vram_budget_mb=vram_budget_mb,
            per_worker_vram_mb=per_worker_vram_mb,
            vram_headroom_mb=vram_headroom_mb,
            vram_budget_policy=vram_budget_policy,
        )

        if resource_socket is not None:
            from astrolabe.runtime.admission import ResourceClient
            resource_client = ResourceClient(resource_socket)

        if scratch_bytes is None:
            if per_worker_mb is not None:
                effective_scratch = int(round(per_worker_mb * 1024 * 1024))
            else:
                effective_scratch = 0
        else:
            if isinstance(scratch_bytes, bool) or not isinstance(scratch_bytes, int) or scratch_bytes < 0:
                raise ValueError("scratch_bytes must be a non-negative integer")
            effective_scratch = scratch_bytes

        if isinstance(resident_bytes, bool) or not isinstance(resident_bytes, int) or resident_bytes < 0:
            raise ValueError("resident_bytes must be a non-negative integer")

        self.device = str(device)
        self.requested_workers_per_gpu = requested
        self.workers_per_gpu = effective
        self.max_inflight_per_worker = max_inflight_per_worker
        self.total_capacity = effective * max_inflight_per_worker
        self.vram_budget_mb = budget_mb
        self.per_worker_vram_mb = per_worker_mb
        self.vram_headroom_mb = headroom_mb
        self.vram_clamped = vram_clamped
        self.vram_reserved_mb = (
            effective * per_worker_mb if per_worker_mb is not None else None
        )

        self._worker_factory = worker_factory
        self._invoke = _default_invoke if invoke is None else invoke
        self._worker_closer = worker_closer
        self._lazy_init = bool(lazy_init)
        self._quarantine_on_error = bool(quarantine_on_error)
        self._recycle_quarantined = bool(recycle_quarantined)
        self._max_recycles_per_worker = max_recycles_per_worker

        self._resource_client = resource_client
        self._backend = str(backend)
        self._identity = str(identity)
        self._shape = str(shape)
        self._phase = str(phase)
        self._resident_bytes = resident_bytes
        self._scratch_bytes = effective_scratch
        self._concurrency_certified = bool(concurrency_certified)
        self._lease_timeout = lease_timeout
        self._broker_device = broker_device

        self._cv = threading.Condition(threading.RLock())
        self._cursor = 0
        self._closing = False
        self._closed = False
        self._close_attempt: Future | None = None
        self._request_counter = 0
        self._in_flight = 0
        self._peak_in_flight = 0
        self._peak_active_workers = 0
        self._completed_requests = 0
        self._failed_requests = 0
        self._total_queue_wait_ms = 0.0
        self._max_queue_wait_ms = 0.0
        self._recent_requests: deque[RequestTelemetry] = deque(maxlen=_RECENT_TELEMETRY_LIMIT)

        self._slots: list[_WorkerSlot] = []
        if worker_list is not None:
            for index in range(effective):
                self._slots.append(
                    _WorkerSlot(index, self.device, worker_list[index], initialized=True)
                )
        else:
            created: list[_WorkerSlot] = []
            try:
                for index in range(effective):
                    if self._lazy_init:
                        slot = _WorkerSlot(index, self.device, None, initialized=False)
                    else:
                        worker = worker_factory(index, self.device)
                        slot = _WorkerSlot(index, self.device, worker, initialized=True)
                    created.append(slot)
            except BaseException as error:
                for slot in created:
                    try:
                        _close_worker(slot.worker, self._worker_closer)
                    except BaseException as cleanup:
                        error.add_note(f"worker {slot.slot_index} cleanup failed: {cleanup!r}")
                raise
            self._slots = created

        self._executor = ThreadPoolExecutor(
            max_workers=self.total_capacity,
            thread_name_prefix="gpu-evaluator-pool",
        )

    def _active_workers_locked(self) -> int:
        return sum(1 for slot in self._slots if slot.in_flight > 0)

    def _healthy_slots_locked(self) -> list[_WorkerSlot]:
        return [slot for slot in self._slots if slot.healthy and not slot.quarantined]

    def _available_slots_locked(self) -> list[_WorkerSlot]:
        return [
            slot
            for slot in self._slots
            if slot.healthy
            and not slot.quarantined
            and slot.in_flight < self.max_inflight_per_worker
        ]

    @property
    def is_closing(self) -> bool:
        with self._cv:
            return self._closing or self._closed

    @property
    def is_closed(self) -> bool:
        with self._cv:
            return self._closed

    def _acquire_slot(self) -> tuple[_WorkerSlot, int, int]:
        """Select least-pending healthy worker slot with round-robin tie-breaking."""
        with self._cv:
            while True:
                if self._closing or self._closed:
                    raise WorkerPoolError("GpuEvaluatorPool is closed")
                available = self._available_slots_locked()
                if available:
                    n = len(self._slots)
                    chosen = min(
                        available,
                        key=lambda s: (s.in_flight, (s.slot_index - self._cursor) % n),
                    )
                    chosen.in_flight += 1
                    self._cursor = (chosen.slot_index + 1) % n
                    self._in_flight += 1
                    active_workers = self._active_workers_locked()
                    self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
                    self._peak_active_workers = max(self._peak_active_workers, active_workers)
                    return chosen, active_workers, self._in_flight
                if not self._healthy_slots_locked():
                    raise PoolExhaustedError(
                        "All GPU evaluator workers are quarantined; request cannot be dispatched"
                    )
                self._cv.wait()

    def _ensure_worker_initialized(self, slot: _WorkerSlot) -> Any:
        with slot.init_lock:
            if slot.initialized and slot.worker is not None:
                return slot.worker
            if self._worker_factory is None:
                raise WorkerPoolError(f"Worker slot {slot.slot_index} has no worker_factory")
            with self._cv:
                if self._closing or self._closed:
                    raise WorkerPoolError("GpuEvaluatorPool is closed")
                if slot.quarantined or not slot.healthy:
                    raise PoolExhaustedError(
                        f"GPU worker slot {slot.slot_index} was quarantined before initialization"
                    )
            worker = self._worker_factory(slot.slot_index, slot.device)
            with self._cv:
                rejected = self._closing or self._closed or slot.quarantined or not slot.healthy
                # Publish ownership even on rejection: close waits for this
                # executor lane, and quarantine cleanup retains failed handles.
                slot.worker = worker
                slot.initialized = True
            if rejected:
                # The slot was fenced while the worker was being created.
                raise PoolExhaustedError(
                    f"GPU worker slot {slot.slot_index} was quarantined during initialization"
                )
            return worker

    def _quarantine_or_recycle(
        self,
        slot: _WorkerSlot,
        error: BaseException,
        *,
        allow_recycle: bool = True,
    ) -> None:
        """Fence a failed slot without closing a worker that is still in use.

        The generation bump invalidates pre-reserved work immediately. The
        actual close/recycle happens from ``_maybe_close_quarantined_slot``
        once every in-flight call on this slot has exited.
        """
        if not self._quarantine_on_error:
            return
        reason = f"{type(error).__name__}: {error}"
        with self._cv:
            slot.healthy = False
            slot.quarantined = True
            slot.quarantine_reason = reason
            slot.recycle_allowed = bool(allow_recycle)
            slot.generation += 1
            self._cv.notify_all()

    def _maybe_close_quarantined_slot(self, slot: _WorkerSlot) -> None:
        """Close (and optionally recycle) a quarantined slot once it is idle."""
        with self._cv:
            if slot.quarantined is False or slot.in_flight > 0 or slot.close_pending:
                return
            slot.close_pending = True
            worker = slot.worker
            slot.worker = None
            slot.initialized = False
            can_recycle = (
                slot.recycle_allowed
                and self._recycle_quarantined
                and self._worker_factory is not None
                and slot.recycled_count < self._max_recycles_per_worker
                and not (self._closing or self._closed)
            )
        try:
            _close_worker(worker, self._worker_closer)
        except BaseException:
            with self._cv:
                slot.worker = worker
                slot.initialized = worker is not None
                slot.close_pending = False
                self._cv.notify_all()
            raise
        with self._cv:
            slot.close_pending = False
            if can_recycle and not (self._closing or self._closed):
                slot.recycled_count += 1
                slot.generation += 1
                slot.healthy = True
                slot.quarantined = False
                slot.quarantine_reason = None
                slot.recycle_allowed = True
            self._cv.notify_all()

    def _acquire_broker_lease(self) -> tuple[Any, float]:
        if self._resource_client is None:
            return None, 0.0
        lease_wait_start = time.monotonic_ns()
        lease = self._resource_client.lease(
            resource="gpu",
            backend=self._backend,
            identity=self._identity,
            shape=self._shape,
            phase=self._phase,
            resident_bytes=self._resident_bytes,
            scratch_bytes=self._scratch_bytes,
            concurrency_certified=self._concurrency_certified,
            timeout=self._lease_timeout,
            device=self._broker_device,
        )
        lease.__enter__()
        lease_wait_ms = (time.monotonic_ns() - lease_wait_start) / 1_000_000.0
        return lease, lease_wait_ms

    @staticmethod
    def _release_broker_lease(lease: Any, error: BaseException | None = None) -> None:
        if lease is None:
            return
        if error is None:
            lease.finish()
            return
        if _error_outcome_unknown(error):
            # The device may still be executing. ``finish()`` would assert a
            # synchronized completion we cannot prove; fence the lease instead
            # and keep the slot quarantined until the worker is torn down.
            try:
                lease.cancel()
            except BaseException:
                pass
            return
        message = f"{type(error).__name__}: {error}"
        lower = message.lower()
        oom = "out of memory" in lower or "oom" in lower
        try:
            lease.finish(error=message, oom=oom)
        except BaseException as release_error:
            error.add_note(f"Broker lease release also failed: {release_error!r}")
            lease.cancel()

    def _slot_still_valid(self, slot: _WorkerSlot, generation: int) -> bool:
        with self._cv:
            return (
                not (self._closing or self._closed)
                and slot.generation == generation
                and slot.healthy
                and not slot.quarantined
            )

    def _execute_request(
        self,
        request_index: int,
        request: Any,
        submitted_ns: int,
        future: PoolFuture,
        context: Any = None,
    ) -> None:
        # Honour PoolFuture.cancel() before touching any GPU/broker resource.
        if not future.set_running_or_notify_cancel():
            return

        slot: _WorkerSlot | None = None
        lease: Any = None
        broker_lease_wait_ms = 0.0
        active_workers = 0
        in_flight = 0
        queue_wait_ms = 0.0
        exec_started_ns: int | None = None
        worker_invoked = False
        ok = False
        error: BaseException | None = None
        result: Any = None
        reserved_generation: int | None = None

        try:
            slot, active_workers, in_flight = self._acquire_slot()
            reserved_generation = slot.generation
            if not self._slot_still_valid(slot, reserved_generation):
                raise PoolExhaustedError(
                    f"GPU worker slot {slot.slot_index} was quarantined before dispatch"
                )
            lease, broker_lease_wait_ms = self._acquire_broker_lease()
            worker = self._ensure_worker_initialized(slot)
            # A quarantine may have happened while waiting for the broker or
            # during lazy initialization; never dispatch pre-reserved work onto
            # a fenced generation.
            if not self._slot_still_valid(slot, reserved_generation):
                raise PoolExhaustedError(
                    f"GPU worker slot {slot.slot_index} was quarantined before invocation"
                )
            exec_started_ns = time.monotonic_ns()
            queue_wait_ms = (exec_started_ns - submitted_ns) / 1_000_000.0
            worker_invoked = True

            def invoke() -> Any:
                return self._invoke(worker, request)

            def dispatch() -> Any:
                if self.max_inflight_per_worker == 1:
                    with slot.exec_lock:
                        return invoke()
                return invoke()

            result = context.run(dispatch) if context is not None else dispatch()
            self._release_broker_lease(lease, error=None)
            lease = None
            ok = True
        except BaseException as exc:
            error = exc
            if exec_started_ns is None:
                queue_wait_ms = (time.monotonic_ns() - submitted_ns) / 1_000_000.0
            if lease is not None:
                self._release_broker_lease(lease, error=exc)
                lease = None
            if slot is not None and worker_invoked:
                # Unknown outcomes must stay quarantined: never recycle a
                # worker whose device work may still be running.
                self._quarantine_or_recycle(
                    slot, exc, allow_recycle=not _error_outcome_unknown(exc),
                )
        finally:
            finished_ns = time.monotonic_ns()
            exec_ms = (
                (finished_ns - exec_started_ns) / 1_000_000.0
                if exec_started_ns is not None
                else 0.0
            )
            utilization = (
                in_flight / self.total_capacity if self.total_capacity else 0.0
            )
            telemetry = RequestTelemetry(
                request_index=request_index,
                worker_index=-1 if slot is None else slot.slot_index,
                device=self.device,
                queue_wait_ms=queue_wait_ms,
                broker_lease_wait_ms=broker_lease_wait_ms,
                exec_ms=exec_ms,
                active_workers=active_workers,
                in_flight=in_flight,
                utilization_slots=utilization,
                ok=ok,
                error_type=None if error is None else type(error).__name__,
            )
            with self._cv:
                if slot is not None:
                    slot.in_flight -= 1
                    if ok:
                        slot.completed += 1
                    else:
                        slot.failed += 1
                    self._in_flight -= 1
                if ok:
                    self._completed_requests += 1
                else:
                    self._failed_requests += 1
                self._total_queue_wait_ms += queue_wait_ms
                self._max_queue_wait_ms = max(self._max_queue_wait_ms, queue_wait_ms)
                self._recent_requests.append(telemetry)
                self._cv.notify_all()

            # The failing/in-flight request has released its reservation before
            # we consider tearing the worker down.
            if slot is not None:
                try:
                    self._maybe_close_quarantined_slot(slot)
                except BaseException as cleanup:
                    if error is None:
                        error = cleanup
                        ok = False
                    else:
                        error.add_note(f"quarantined worker cleanup failed: {cleanup!r}")

            future.telemetry = telemetry
            if ok:
                future.set_result(result)
            else:
                assert error is not None
                future.set_exception(error)

    def submit(self, request: Any) -> PoolFuture:
        """Submit one request to the pool and return a ``PoolFuture``."""
        submitted_ns = time.monotonic_ns()
        with self._cv:
            if self._closing or self._closed:
                raise WorkerPoolError("GpuEvaluatorPool is closed")
            if not self._healthy_slots_locked():
                raise PoolExhaustedError(
                    "All GPU evaluator workers are quarantined; request cannot be submitted"
                )
            request_index = self._request_counter
            self._request_counter += 1
        # Propagate the caller's context into the pool worker thread so
        # current_evaluation_dispatch() and dispatch receipts stay accurate.
        context = copy_context()
        future = PoolFuture()
        self._executor.submit(
            self._execute_request,
            request_index,
            request,
            submitted_ns,
            future,
            context,
        )
        return future

    def submit_async(self, request: Any) -> PoolFuture:
        """Asynchronously submit a request (alias of ``submit``)."""
        return self.submit(request)

    def map_async(self, requests: Iterable[Any]) -> list[PoolFuture]:
        """Submit a batch of requests concurrently and return futures in input order."""
        return [self.submit(request) for request in requests]

    def map(self, requests: Iterable[Any], *, timeout: float | None = None) -> list[Any]:
        """Execute a batch concurrently and return results in exact input order."""
        futures = self.map_async(requests)
        return [future.result(timeout=timeout) for future in futures]

    def evaluate(self, request: Any, *, timeout: float | None = None) -> Any:
        """Synchronously submit one request and wait for its result."""
        return self.submit(request).result(timeout=timeout)

    def __call__(self, request: Any) -> Any:
        return self.evaluate(request)

    def telemetry(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of pool load, health, VRAM, and queue telemetry."""
        with self._cv:
            active_workers = self._active_workers_locked()
            healthy_workers = len(self._healthy_slots_locked())
            quarantined_workers = sum(1 for slot in self._slots if slot.quarantined)
            total_finished = self._completed_requests + self._failed_requests
            return {
                "device": self.device,
                "workers_per_gpu": self.workers_per_gpu,
                "requested_workers_per_gpu": self.requested_workers_per_gpu,
                "max_inflight_per_worker": self.max_inflight_per_worker,
                "total_capacity": self.total_capacity,
                "active_workers": active_workers,
                "healthy_workers": healthy_workers,
                "quarantined_workers": quarantined_workers,
                "in_flight": self._in_flight,
                "peak_in_flight": self._peak_in_flight,
                "peak_active_workers": self._peak_active_workers,
                "utilization_slots": (
                    self._in_flight / self.total_capacity if self.total_capacity else 0.0
                ),
                "vram_budget_mb": self.vram_budget_mb,
                "per_worker_vram_mb": self.per_worker_vram_mb,
                "vram_headroom_mb": self.vram_headroom_mb,
                "vram_reserved_mb": self.vram_reserved_mb,
                "vram_clamped": self.vram_clamped,
                "completed_requests": self._completed_requests,
                "failed_requests": self._failed_requests,
                "total_requests": total_finished,
                "total_queue_wait_ms": self._total_queue_wait_ms,
                "mean_queue_wait_ms": (
                    self._total_queue_wait_ms / total_finished if total_finished else 0.0
                ),
                "max_queue_wait_ms": self._max_queue_wait_ms,
                "closed": self._closed,
                "workers": [slot.stats().to_dict() for slot in self._slots],
                "recent_requests": [entry.to_dict() for entry in self._recent_requests],
            }

    snapshot = telemetry

    def _drain_and_close(self, attempt: Future) -> None:
        # Joining also waits for lazy construction and quarantine cleanup. No
        # other lane may touch these slots once shutdown returns.
        try:
            self._executor.shutdown(wait=True)
            errors = []
            for slot in self._slots:
                try:
                    _close_worker(slot.worker, self._worker_closer)
                except BaseException as error:
                    errors.append(error)  # retain failed handle for explicit retry
                else:
                    with self._cv:
                        slot.worker = None
                        slot.initialized = False
            if errors:
                for other in errors[1:]:
                    errors[0].add_note(f"additional worker cleanup error: {other!r}")
                raise errors[0]
        except BaseException as error:
            attempt.set_exception(error)
        else:
            with self._cv:
                self._closed = True
            attempt.set_result(None)

    def close(self, *, wait: bool = True) -> None:
        """Fence admission and join one cleanup pass (asynchronously if requested).

        Concurrent closers share its result. An explicit close after a failed
        pass retries only retained handles. No issued request is replayed.
        """
        with self._cv:
            if self._closed:
                return
            attempt = self._close_attempt
            drive = attempt is None or attempt.done()
            if drive:
                self._close_attempt = attempt = Future()
                self._closing = True
                self._cv.notify_all()
        if drive:
            if wait:
                self._drain_and_close(attempt)
            else:
                try:
                    threading.Thread(
                        target=self._drain_and_close, args=(attempt,),
                        name="gpu-evaluator-pool-close", daemon=True,
                    ).start()
                except BaseException as error:
                    attempt.set_exception(error)
                    raise
        if wait:
            attempt.result()

    def __enter__(self) -> GpuEvaluatorPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close(wait=True)
        return False


_RUNNER_SHUTDOWN_LOCK_GUARD = threading.Lock()


def runner_shutdown_lock(runner: Any) -> threading.RLock:
    """Return the single per-runner shutdown owner lock, even for ``__new__`` instances."""
    lock = getattr(runner, "_shutdown_lock", None)
    if lock is not None:
        return lock
    with _RUNNER_SHUTDOWN_LOCK_GUARD:
        lock = getattr(runner, "_shutdown_lock", None)
        if lock is None:
            lock = threading.RLock()
            setattr(runner, "_shutdown_lock", lock)
        return lock


def close_runner_pool_worker(runner: Any, worker: Any) -> None:
    """Close one pooled runner worker and track unresolved failures under ``_pool_lock``."""
    try:
        worker.shutdown()
    except Exception as error:
        pool_lock = getattr(runner, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            runner._cleanup_pending = True
            errors = getattr(runner, "_pool_cleanup_errors", None)
            if errors is None:
                errors = []
                runner._pool_cleanup_errors = errors
            errors.append(error)
            failed_workers = getattr(runner, "_failed_pool_workers", None)
            if failed_workers is None:
                failed_workers = []
                runner._failed_pool_workers = failed_workers
            if all(existing is not worker for existing in failed_workers):
                failed_workers.append(worker)
        # Ownership transferred to the runner retry list. Do not also retain
        # this worker in its former slot. shutdown reports the recorded error.
        return
    except BaseException:
        # Non-Exception BaseException (e.g. KeyboardInterrupt) propagates out of
        # pool.close() with the slot worker preserved on the pool; keep the fence
        # up without duplicating the worker in _failed_pool_workers.
        pool_lock = getattr(runner, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            runner._cleanup_pending = True
        raise


def shutdown_runner_pool(
    runner: Any,
) -> tuple[list[BaseException], list[BaseException], bool]:
    """Close ``runner._pool`` and retry failed workers under the single shutdown owner."""
    pool_close_errors: list[BaseException] = []
    pool_worker_errors: list[BaseException] = []
    pool_lock = getattr(runner, "_pool_lock", None)

    with pool_lock if pool_lock is not None else nullcontext():
        pool = getattr(runner, "_pool", None)
        failed_workers = list(getattr(runner, "_failed_pool_workers", None) or ())
        if hasattr(runner, "_failed_pool_workers"):
            runner._failed_pool_workers = []
        prior_errors = list(getattr(runner, "_pool_cleanup_errors", None) or ())
        if hasattr(runner, "_pool_cleanup_errors"):
            runner._pool_cleanup_errors = []
        untracked_prior_errors = [] if failed_workers else prior_errors
        # Fence pool creation even when shutdown won the race before _get_pool.
        runner._cleanup_pending = True

    if pool is not None:
        try:
            pool.close(wait=True)
        except BaseException as error:
            pool_close_errors.append(error)
        else:
            pool_confirmed_closed = bool(getattr(pool, "is_closed", True))
            if pool_confirmed_closed:
                with pool_lock if pool_lock is not None else nullcontext():
                    if getattr(runner, "_pool", None) is pool:
                        runner._pool = None
            else:
                pool_close_errors.append(
                    RuntimeError("GPU evaluator pool cleanup did not confirm worker shutdown")
                )
        with pool_lock if pool_lock is not None else nullcontext():
            new_worker_errors = list(getattr(runner, "_pool_cleanup_errors", None) or ())
            if hasattr(runner, "_pool_cleanup_errors"):
                runner._pool_cleanup_errors = []
        for error in new_worker_errors:
            if all(error is not existing for existing in pool_close_errors):
                pool_worker_errors.append(error)

    if untracked_prior_errors:
        pool_worker_errors.extend(untracked_prior_errors)
        with pool_lock if pool_lock is not None else nullcontext():
            existing_errors = getattr(runner, "_pool_cleanup_errors", None)
            if existing_errors is None:
                runner._pool_cleanup_errors = list(untracked_prior_errors)
            else:
                existing_errors.extend(untracked_prior_errors)

    still_failed_workers: list[Any] = []
    for worker in failed_workers:
        try:
            worker.shutdown()
        except BaseException as error:
            still_failed_workers.append(worker)
            pool_worker_errors.append(error)
    if still_failed_workers:
        with pool_lock if pool_lock is not None else nullcontext():
            existing_failed = getattr(runner, "_failed_pool_workers", None)
            if existing_failed is None:
                existing_failed = []
                runner._failed_pool_workers = existing_failed
            for worker in still_failed_workers:
                if all(item is not worker for item in existing_failed):
                    existing_failed.append(worker)

    with pool_lock if pool_lock is not None else nullcontext():
        pool_unresolved = (
            getattr(runner, "_pool", None) is not None
            or bool(getattr(runner, "_failed_pool_workers", None))
            or bool(getattr(runner, "_pool_cleanup_errors", None))
        )
    return pool_close_errors, pool_worker_errors, pool_unresolved

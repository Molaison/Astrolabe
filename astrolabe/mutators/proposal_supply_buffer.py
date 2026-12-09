"""Framework-wide, mutator-agnostic anti-starvation proposal buffering and prefetch.

Maintains a strict FIFO queue of proposals generated for one fixed parent state
(``parent_key``) so slow mutators (e.g., vdM, Proton-Potts MPNN, inverse folding,
or custom structure-conditioned mutators) can generate lookahead / batched
proposals while the GPU evaluator evaluates the current candidate.

Scientific & determinism invariants:
1. Strict K=1 FIFO consumption: proposals are handed out strictly one-by-one in
   exact deterministic draw order ``0, 1, 2, ...`` — never reordered, ranked, or
   converted into best-of-N / first-completed search.
2. Immediate invalidation on parent change (ACCEPT / stage / evidence change):
   all queued proposals are immediately discarded and any in-flight speculative
   generation for the stale ``parent_key`` is fenced by generation counter so a
   stale proposal can NEVER be evaluated or accepted.
3. Isolated deterministic RNG: child seeds are derived purely from
   ``(base_seed, parent_key, draw_index)`` via SHA-256 (or via explicit
   ``rng_stepper`` state threading on a single serial lane), never racing on
   global Python/NumPy RNG state.
4. No swallowed exceptions: producer exceptions propagate cleanly to callers in
   exact draw order.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import threading
import time
from typing import Any


__all__ = [
    "BufferTelemetry",
    "derive_proposal_seed",
    "SameParentProposalBuffer",
    "AsyncProposalPrefetcher",
]


def _canonical_parent_bytes(parent_key: Any) -> bytes:
    """Serialize an arbitrary parent_key deterministically for seed derivation."""
    try:
        encoded = json.dumps(
            parent_key,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        encoded = repr(parent_key)
    return encoded.encode("utf-8")


def derive_proposal_seed(
    base_seed: int,
    parent_key: Any,
    draw_index: int,
    *,
    salt: str = "proposal_supply",
) -> int:
    """Derive a deterministic 64-bit unsigned seed for ``(parent_key, draw_index)``.

    Does not touch global Python ``random`` or NumPy RNG state.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError("base_seed must be an integer")
    if isinstance(draw_index, bool) or not isinstance(draw_index, int) or draw_index < 0:
        raise ValueError("draw_index must be a non-negative integer")
    hasher = hashlib.sha256()
    hasher.update(str(salt).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(base_seed).encode("ascii"))
    hasher.update(b"\x00")
    hasher.update(_canonical_parent_bytes(parent_key))
    hasher.update(b"\x00")
    hasher.update(str(draw_index).encode("ascii"))
    return int.from_bytes(hasher.digest()[:8], "big")


@dataclass(frozen=True)
class BufferTelemetry:
    """Immutable snapshot of proposal supply buffer counters and wait timings."""

    buffer_hits: int
    buffer_misses: int
    invalidations: int
    starvation_wait_ns: int
    proposals_wasted_on_accept: int
    refill_count: int
    proposals_produced: int
    proposals_consumed: int
    in_flight_discards: int
    ready_depth: int

    @property
    def starvation_wait_ms(self) -> float:
        return self.starvation_wait_ns / 1_000_000.0

    @property
    def hit_rate(self) -> float:
        total = self.buffer_hits + self.buffer_misses
        return self.buffer_hits / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["starvation_wait_ms"] = self.starvation_wait_ms
        payload["hit_rate"] = self.hit_rate
        return payload


def _validate_producer_config(
    producer: Callable[..., Any] | None,
    batch_producer: Callable[..., Sequence[Any]] | None,
    rng_stepper: Callable[..., tuple[Any, Any]] | None,
    batch_size: int,
    low_watermark: int,
) -> str:
    provided = [
        name
        for name, fn in (
            ("producer", producer),
            ("batch_producer", batch_producer),
            ("rng_stepper", rng_stepper),
        )
        if fn is not None
    ]
    if len(provided) != 1:
        raise ValueError(
            "Exactly one of producer, batch_producer, or rng_stepper must be provided"
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(low_watermark, bool) or not isinstance(low_watermark, int) or low_watermark < 0:
        raise ValueError("low_watermark must be a non-negative integer")
    return provided[0]


class SameParentProposalBuffer:
    """Mutator-agnostic synchronous FIFO buffer for proposals on one fixed parent.

    Generates proposals in batches (or via sequential deterministic draws) for
    ``parent_key``. On REJECT (unchanged ``parent_key``), ``next_proposal`` pops
    the next ready proposal in exact FIFO order without invoking the mutator.
    On ACCEPT (or any ``parent_key`` change), all queued proposals are
    immediately invalidated and discarded.
    """

    def __init__(
        self,
        producer: Callable[..., Any] | None = None,
        *,
        batch_producer: Callable[..., Sequence[Any]] | None = None,
        rng_stepper: Callable[..., tuple[Any, Any]] | None = None,
        initial_rng_state: Callable[[Any, int], Any] | None = None,
        batch_size: int = 4,
        low_watermark: int = 1,
        base_seed: int = 0,
        seed_salt: str = "proposal_supply",
    ):
        self._mode = _validate_producer_config(
            producer, batch_producer, rng_stepper, batch_size, low_watermark,
        )
        self._producer = producer
        self._batch_producer = batch_producer
        self._rng_stepper = rng_stepper
        self._initial_rng_state = initial_rng_state
        self.batch_size = batch_size
        self.low_watermark = low_watermark
        self.base_seed = int(base_seed)
        self.seed_salt = str(seed_salt)

        self._lock = threading.RLock()
        self._has_parent = False
        self._parent_key: Any = None
        self._generation = 0
        self._queue: deque[Any] = deque()
        self._draw_index = 0
        self._rng_state: Any = None
        self._rng_initialized = False

        # Telemetry counters
        self._buffer_hits = 0
        self._buffer_misses = 0
        self._invalidations = 0
        self._starvation_wait_ns = 0
        self._proposals_wasted_on_accept = 0
        self._refill_count = 0
        self._proposals_produced = 0
        self._proposals_consumed = 0
        self._in_flight_discards = 0

    @property
    def parent_key(self) -> Any:
        with self._lock:
            return self._parent_key if self._has_parent else None

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def peek_depth(self, parent_key: Any = None) -> int:
        """Number of ready proposals buffered for the active (or given) parent."""
        with self._lock:
            if not self._has_parent:
                return 0
            if parent_key is not None and self._parent_key != parent_key:
                return 0
            return len(self._queue)

    def _seed_for(self, parent_key: Any, draw_index: int) -> int:
        return derive_proposal_seed(
            self.base_seed, parent_key, draw_index, salt=self.seed_salt,
        )

    def _init_rng_state(self, parent_key: Any) -> Any:
        seed = self._seed_for(parent_key, 0)
        if self._initial_rng_state is not None:
            return self._initial_rng_state(parent_key, seed)
        return seed

    def _reset_parent_locked(self, new_parent_key: Any, *, has_parent: bool) -> int:
        discarded = len(self._queue)
        if self._has_parent:
            self._invalidations += 1
            self._proposals_wasted_on_accept += discarded
        self._queue.clear()
        self._generation += 1
        self._parent_key = new_parent_key if has_parent else None
        self._has_parent = has_parent
        self._draw_index = 0
        self._rng_state = None
        self._rng_initialized = False
        return discarded

    def invalidate(self, reason: str = "parent_changed") -> int:
        """Immediately discard all buffered proposals for the current parent."""
        del reason
        with self._lock:
            if not self._has_parent and not self._queue:
                return 0
            return self._reset_parent_locked(None, has_parent=False)

    def on_accept(self, new_parent_key: Any = None, *, reason: str = "accepted") -> int:
        """Invalidate stale proposals after a candidate is accepted."""
        del reason
        with self._lock:
            if new_parent_key is None:
                if not self._has_parent and not self._queue:
                    return 0
                return self._reset_parent_locked(None, has_parent=False)
            return self._reset_parent_locked(new_parent_key, has_parent=True)

    def on_reject(self, parent_key: Any) -> int:
        """Record a rejected candidate; keeps ready FIFO proposals for the same parent.

        A late reject notification for an older parent must never roll the
        buffer backwards over a newer parent established by ``on_accept``.
        """
        with self._lock:
            if not self._has_parent:
                self._reset_parent_locked(parent_key, has_parent=True)
            elif self._parent_key != parent_key:
                return 0
            return len(self._queue)

    def _refill_sync_locked(self, parent_key: Any, count: int) -> None:
        self._refill_count += 1
        if self._mode == "batch_producer":
            seed = self._seed_for(parent_key, self._draw_index)
            batch = list(self._batch_producer(parent_key, count, seed))
            if not batch:
                raise RuntimeError("batch_producer returned an empty proposal batch")
            self._draw_index += len(batch)
            self._proposals_produced += len(batch)
            self._queue.extend(batch)
            return

        if self._mode == "rng_stepper":
            if not self._rng_initialized:
                self._rng_state = self._init_rng_state(parent_key)
                self._rng_initialized = True
            produced: list[Any] = []
            state = self._rng_state
            for _ in range(count):
                proposal, state = self._rng_stepper(parent_key, state)
                produced.append(proposal)
                self._draw_index += 1
                self._rng_state = state
                self._proposals_produced += 1
                self._queue.append(proposal)
            return

        for _ in range(count):
            seed = self._seed_for(parent_key, self._draw_index)
            proposal = self._producer(parent_key, seed)
            self._draw_index += 1
            self._proposals_produced += 1
            self._queue.append(proposal)

    def next_proposal(self, parent_key: Any) -> Any:
        """Return the next FIFO proposal for ``parent_key``.

        Invalidates immediately if ``parent_key`` changed since the last draw.
        """
        with self._lock:
            if not self._has_parent or self._parent_key != parent_key:
                self._reset_parent_locked(parent_key, has_parent=True)

            if self._queue:
                self._buffer_hits += 1
                self._proposals_consumed += 1
                return self._queue.popleft()

            self._buffer_misses += 1
            wait_start = time.monotonic_ns()
            try:
                self._refill_sync_locked(parent_key, self.batch_size)
            finally:
                self._starvation_wait_ns += time.monotonic_ns() - wait_start

            self._proposals_consumed += 1
            return self._queue.popleft()

    def telemetry(self) -> BufferTelemetry:
        """Return an immutable snapshot of buffer telemetry."""
        with self._lock:
            return BufferTelemetry(
                buffer_hits=self._buffer_hits,
                buffer_misses=self._buffer_misses,
                invalidations=self._invalidations,
                starvation_wait_ns=self._starvation_wait_ns,
                proposals_wasted_on_accept=self._proposals_wasted_on_accept,
                refill_count=self._refill_count,
                proposals_produced=self._proposals_produced,
                proposals_consumed=self._proposals_consumed,
                in_flight_discards=self._in_flight_discards,
                ready_depth=len(self._queue),
            )

    def close(self) -> None:
        self.invalidate("closed")

    def __enter__(self) -> SameParentProposalBuffer:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


class AsyncProposalPrefetcher(SameParentProposalBuffer):
    """Asynchronous lookahead proposal prefetcher for slow mutators.

    Overlaps mutator proposal generation with GPU evaluation while preserving
    strict K=1 FIFO order, generation-fenced invalidation on parent change,
    deterministic RNG isolation, and clean exception propagation.

    ``prefetch_workers`` defaults to ``1`` (serial background producer lane,
    safe for stateful mutators and ``rng_stepper``). Setting
    ``prefetch_workers >= 2`` for stateless ``producer(parent_key, seed)``
    callables enables parallel lookahead while still delivering proposals in
    exact contiguous ``draw_index`` FIFO order via an internal reorder buffer.
    """

    def __init__(
        self,
        producer: Callable[..., Any] | None = None,
        *,
        batch_producer: Callable[..., Sequence[Any]] | None = None,
        rng_stepper: Callable[..., tuple[Any, Any]] | None = None,
        initial_rng_state: Callable[[Any, int], Any] | None = None,
        batch_size: int = 4,
        low_watermark: int = 1,
        max_buffer_size: int | None = None,
        prefetch_workers: int = 1,
        draw_limit: int | None = None,
        eager_refill: bool = True,
        pass_cancel_event: bool = False,
        base_seed: int = 0,
        seed_salt: str = "proposal_supply",
    ):
        super().__init__(
            producer=producer,
            batch_producer=batch_producer,
            rng_stepper=rng_stepper,
            initial_rng_state=initial_rng_state,
            batch_size=batch_size,
            low_watermark=low_watermark,
            base_seed=base_seed,
            seed_salt=seed_salt,
        )
        if (
            isinstance(prefetch_workers, bool)
            or not isinstance(prefetch_workers, int)
            or prefetch_workers < 1
        ):
            raise ValueError("prefetch_workers must be a positive integer")
        if self._mode == "rng_stepper" and prefetch_workers != 1:
            raise ValueError(
                "rng_stepper requires prefetch_workers=1 for deterministic RNG chaining"
            )
        if self._mode == "batch_producer" and prefetch_workers != 1:
            raise ValueError("batch_producer requires prefetch_workers=1")

        default_max = max(batch_size * 2, low_watermark + batch_size, 2)
        resolved_max = default_max if max_buffer_size is None else max_buffer_size
        if isinstance(resolved_max, bool) or not isinstance(resolved_max, int) or resolved_max < 1:
            raise ValueError("max_buffer_size must be a positive integer")
        if resolved_max < batch_size and self._mode == "batch_producer":
            resolved_max = batch_size

        self.max_buffer_size = resolved_max
        if draw_limit is not None and (type(draw_limit) is not int or draw_limit < 1
                                       or self._mode == "batch_producer"):
            raise ValueError("draw_limit requires a positive single-draw budget")
        self.draw_limit = draw_limit
        self.prefetch_workers = prefetch_workers
        self.eager_refill = bool(eager_refill)
        self.pass_cancel_event = bool(pass_cancel_event)

        self._cv = threading.Condition(self._lock)
        self._cancel_event = threading.Event()
        self._ready_by_index: dict[int, Any] = {}
        self._errors_by_index: dict[int, BaseException] = {}
        self._next_enqueue_index = 0
        self._next_submit_index = 0
        self._inflight_slots = 0
        self._closed = False
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=prefetch_workers,
            thread_name_prefix="proposal-supply-prefetch",
        )

    def _pipeline_depth_locked(self) -> int:
        return len(self._queue) + len(self._ready_by_index) + self._inflight_slots

    def _promote_ready_locked(self) -> None:
        while self._next_enqueue_index in self._ready_by_index:
            self._queue.append(self._ready_by_index.pop(self._next_enqueue_index))
            self._next_enqueue_index += 1

    def _pop_head_error_locked(self) -> BaseException:
        """Consume the head error and immediately promote now-contiguous draws.

        Callers must hold ``self._cv``. Advancing the cursor without promoting
        would strand already-ready successors behind the error cursor and can
        hang the next consumer when no further refill is in flight.
        """
        error = self._errors_by_index.pop(self._next_enqueue_index)
        self._next_enqueue_index += 1
        self._promote_ready_locked()
        self._cv.notify_all()
        return error

    def _reset_parent_locked(self, new_parent_key: Any, *, has_parent: bool) -> int:
        discarded = len(self._queue) + len(self._ready_by_index)
        if self._has_parent:
            self._invalidations += 1
            self._proposals_wasted_on_accept += discarded
        self._cancel_event.set()
        self._cancel_event = threading.Event()
        self._queue.clear()
        self._ready_by_index.clear()
        self._errors_by_index.clear()
        self._generation += 1
        self._parent_key = new_parent_key if has_parent else None
        self._has_parent = has_parent
        self._draw_index = 0
        self._next_enqueue_index = 0
        self._next_submit_index = 0
        self._inflight_slots = 0
        self._rng_state = None
        self._rng_initialized = False
        self._cv.notify_all()
        return discarded

    def _run_batch_task(
        self,
        generation: int,
        parent_key: Any,
        start_index: int,
        count: int,
        seed: int,
        cancel_event: threading.Event,
    ) -> None:
        try:
            if cancel_event.is_set():
                raise _StaleTaskCancelled()
            if self.pass_cancel_event:
                batch = list(self._batch_producer(parent_key, count, seed, cancel_event))
            else:
                batch = list(self._batch_producer(parent_key, count, seed))
            if not batch:
                raise RuntimeError("batch_producer returned an empty proposal batch")
        except _StaleTaskCancelled:
            with self._cv:
                if generation == self._generation:
                    self._inflight_slots = max(0, self._inflight_slots - count)
                    self._cv.notify_all()
                else:
                    self._in_flight_discards += 1
            return
        except BaseException as error:
            with self._cv:
                if generation != self._generation or self._closed:
                    self._in_flight_discards += 1
                else:
                    self._inflight_slots = max(0, self._inflight_slots - count)
                    self._next_submit_index = start_index + 1
                    self._errors_by_index[start_index] = error
                    self._cv.notify_all()
            return

        with self._cv:
            if generation != self._generation or self._closed or cancel_event.is_set():
                self._in_flight_discards += 1
                self._proposals_wasted_on_accept += len(batch)
                return
            self._inflight_slots = max(0, self._inflight_slots - count)
            self._next_submit_index = start_index + len(batch)
            self._proposals_produced += len(batch)
            for offset, proposal in enumerate(batch):
                self._ready_by_index[start_index + offset] = proposal
            self._promote_ready_locked()
            self._cv.notify_all()

    def _run_single_task(
        self,
        generation: int,
        parent_key: Any,
        draw_index: int,
        seed: int,
        cancel_event: threading.Event,
    ) -> None:
        try:
            if cancel_event.is_set():
                raise _StaleTaskCancelled()
            if self._mode == "rng_stepper":
                with self._cv:
                    if generation != self._generation or self._closed or cancel_event.is_set():
                        raise _StaleTaskCancelled()
                    if not self._rng_initialized:
                        self._rng_state = self._init_rng_state(parent_key)
                        self._rng_initialized = True
                    state_in = self._rng_state
                if self.pass_cancel_event:
                    proposal, state_out = self._rng_stepper(parent_key, state_in, cancel_event)
                else:
                    proposal, state_out = self._rng_stepper(parent_key, state_in)
            else:
                state_out = None
                if self.pass_cancel_event:
                    proposal = self._producer(parent_key, seed, cancel_event)
                else:
                    proposal = self._producer(parent_key, seed)
        except _StaleTaskCancelled:
            with self._cv:
                if generation == self._generation:
                    self._inflight_slots = max(0, self._inflight_slots - 1)
                    self._cv.notify_all()
                else:
                    self._in_flight_discards += 1
            return
        except BaseException as error:
            with self._cv:
                if generation != self._generation or self._closed:
                    self._in_flight_discards += 1
                else:
                    self._inflight_slots = max(0, self._inflight_slots - 1)
                    self._errors_by_index[draw_index] = error
                    self._cv.notify_all()
            return

        with self._cv:
            if generation != self._generation or self._closed or cancel_event.is_set():
                self._in_flight_discards += 1
                self._proposals_wasted_on_accept += 1
                return
            self._inflight_slots = max(0, self._inflight_slots - 1)
            if self._mode == "rng_stepper":
                self._rng_state = state_out
            self._proposals_produced += 1
            self._ready_by_index[draw_index] = proposal
            self._promote_ready_locked()
            self._cv.notify_all()

    def _schedule_refill_locked(self, *, force: bool = False) -> None:
        if self._closed or not self._has_parent or self._executor is None:
            return
        if self._errors_by_index:
            return

        generation = self._generation
        parent_key = self._parent_key
        cancel_event = self._cancel_event

        if self._mode == "batch_producer":
            if self._inflight_slots > 0:
                return
            ready = len(self._queue) + len(self._ready_by_index)
            if not force and ready > self.low_watermark:
                return
            room = self.max_buffer_size - ready
            if room <= 0:
                return
            count = min(self.batch_size, room) if not force else min(self.batch_size, max(room, 1))
            start_index = self._next_submit_index
            seed = self._seed_for(parent_key, start_index)
            self._next_submit_index += count
            self._inflight_slots += count
            self._refill_count += 1
            self._executor.submit(
                self._run_batch_task,
                generation,
                parent_key,
                start_index,
                count,
                seed,
                cancel_event,
            )
            return

        pipeline = self._pipeline_depth_locked()
        should_refill = (
            force
            or len(self._queue) <= self.low_watermark
            or (self.eager_refill and pipeline < self.max_buffer_size)
        )
        if not should_refill or pipeline >= self.max_buffer_size:
            return

        to_submit = self.max_buffer_size - pipeline
        if self.draw_limit is not None:
            to_submit = min(to_submit, self.draw_limit - self._next_submit_index)
        if not self.eager_refill and not force:
            to_submit = min(to_submit, self.batch_size)
        if to_submit <= 0:
            return
        self._refill_count += 1
        for _ in range(to_submit):
            draw_index = self._next_submit_index
            seed = self._seed_for(parent_key, draw_index)
            self._next_submit_index += 1
            self._inflight_slots += 1
            self._executor.submit(
                self._run_single_task,
                generation,
                parent_key,
                draw_index,
                seed,
                cancel_event,
            )

    def front(self):
        """Observe the FIFO without advancing it or waiting for the producer."""
        with self._cv:
            head = self._queue[0] if self._queue else None
            error = self._errors_by_index.get(self._next_enqueue_index)
            return head, error, len(self._queue), self._inflight_slots

    def warm(self, parent_key: Any) -> None:
        """Asynchronously begin filling the buffer for ``parent_key``."""
        with self._cv:
            if self._closed:
                raise RuntimeError("AsyncProposalPrefetcher is closed")
            if not self._has_parent or self._parent_key != parent_key:
                self._reset_parent_locked(parent_key, has_parent=True)
            self._schedule_refill_locked(force=True)

    def on_accept(
        self,
        new_parent_key: Any = None,
        *,
        reason: str = "accepted",
        warm: bool = False,
    ) -> int:
        """Invalidate stale proposals on ACCEPT and optionally pre-warm the new parent."""
        del reason
        with self._cv:
            if new_parent_key is None:
                if not self._has_parent and not self._queue and not self._ready_by_index:
                    return 0
                return self._reset_parent_locked(None, has_parent=False)
            discarded = self._reset_parent_locked(new_parent_key, has_parent=True)
            if warm and not self._closed:
                self._schedule_refill_locked(force=True)
            return discarded

    def on_reject(self, parent_key: Any) -> int:
        """Keep ready FIFO proposals for ``parent_key`` and trigger refill if low.

        A stale reject for an older parent is ignored so a newer accepted
        parent can never be rolled back.
        """
        with self._cv:
            if self._closed:
                raise RuntimeError("AsyncProposalPrefetcher is closed")
            if not self._has_parent:
                self._reset_parent_locked(parent_key, has_parent=True)
            elif self._parent_key != parent_key:
                return 0
            self._schedule_refill_locked(force=False)
            return len(self._queue)

    def next_proposal(self, parent_key: Any) -> Any:
        """Pop the next FIFO proposal for ``parent_key``, overlapping future refills."""
        with self._cv:
            if self._closed:
                raise RuntimeError("AsyncProposalPrefetcher is closed")
            if not self._has_parent or self._parent_key != parent_key:
                self._reset_parent_locked(parent_key, has_parent=True)

            if self._queue:
                proposal = self._queue.popleft()
                self._buffer_hits += 1
                self._proposals_consumed += 1
                self._schedule_refill_locked(force=False)
                return proposal

            if self._next_enqueue_index in self._errors_by_index:
                raise self._pop_head_error_locked()

            self._buffer_misses += 1
            wait_start = time.monotonic_ns()
            if (self.draw_limit is not None and self._next_enqueue_index >= self.draw_limit):
                raise StopIteration("No remaining draw in this generation")
            my_generation = self._generation
            self._schedule_refill_locked(force=True)
            try:
                while (
                    not self._closed
                    and self._generation == my_generation
                    and not self._queue
                    and self._next_enqueue_index not in self._errors_by_index
                ):
                    self._cv.wait()
            finally:
                self._starvation_wait_ns += time.monotonic_ns() - wait_start

            if self._closed:
                raise RuntimeError("AsyncProposalPrefetcher closed while waiting for proposal")
            if self._generation != my_generation:
                raise RuntimeError("Proposal buffer invalidated while waiting for proposal")

            if self._queue:
                proposal = self._queue.popleft()
                self._proposals_consumed += 1
                self._schedule_refill_locked(force=False)
                return proposal

            raise self._pop_head_error_locked()

    def close(self, *, wait: bool = True) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._cancel_event.set()
            self._queue.clear()
            self._ready_by_index.clear()
            self._errors_by_index.clear()
            self._generation += 1
            executor = self._executor
            self._executor = None
            self._cv.notify_all()
        if executor is not None:
            executor.shutdown(wait=wait)


class _StaleTaskCancelled(Exception):
    """Internal sentinel for cancelled speculative tasks."""

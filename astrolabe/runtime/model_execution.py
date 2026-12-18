"""Execution policy and random-state transfer for native model kernels."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import logging
from numbers import Integral
import hashlib
import json
import importlib.metadata
import importlib.util
import os
import random
import sys
import traceback
import threading
import time
import uuid
from pathlib import Path
import subprocess
from typing import Any, Callable

from astrolabe.profiling import event, span
from astrolabe.profiling.stages import stage_span
from astrolabe.evaluators.worker_pool import (
    GpuEvaluatorPool, resolve_workers_per_gpu, resolve_vram_workers,
)


_RUN_OWNERS = ContextVar("astrolabe_model_run_owners", default=None)
DEFAULT_MODEL_FRAME_BYTES = 256 * 1024 * 1024
_REMOTE_CUDA_STATE = None
_INITIALIZATION_RANDOM_STATE = ContextVar("astrolabe_initialization_random_state", default=None)
_STARTUP_SCOPE = ContextVar("astrolabe_startup_scope", default=None)
_CALLER_RANDOM_LOCK = threading.RLock()
_KERNEL_CONTEXT = ContextVar("astrolabe_kernel_context", default=None)
_ACTIVE_DEVICE_LEASE = ContextVar("astrolabe_active_device_lease", default=None)
_PROPOSAL_REQUESTS = ContextVar("astrolabe_proposal_requests", default=None)
_EVALUATOR_QUEUE_ITEM = ContextVar("astrolabe_evaluator_queue_item", default=None)
# Per-call sink for the runtime receipt of a pooled request. The caller seeds a
# fresh list before submitting; the copied context carries it to the pool lane,
# so concurrent slots receive their own receipts instead of clobbering one
# shared attribute.
_CALL_RECEIPT = ContextVar("astrolabe_call_runtime_receipt", default=None)
_MULTI_ENDPOINT_REGISTRY_ENV = "ASTROLABE_RESIDENT_MODEL_MULTI_ENDPOINT"
_RECEIPT_MISSING = object()
# Python, NumPy and Torch default generators are process global. A transport
# worker is not an independent RNG owner.
_KERNEL_RANDOM_LOCK = threading.RLock()


def _estimated_host_bytes(value):
    """Estimate a Python/native input graph without mistaking it for RSS."""
    seen = set()
    pending = [value]
    total = 0
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        size = sys.getsizeof(current, 0)
        native_size = getattr(current, "nbytes", None)
        if isinstance(native_size, Integral) and native_size >= 0:
            size = max(size, int(native_size))
        total += size
        if type(current).__module__.startswith("numpy") and hasattr(current, "base"):
            # Views retain their backing allocation; count its base chain once.
            base = current.base
            if base is not None:
                pending.append(base)
        elif isinstance(current, Mapping):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, (tuple, list, set, frozenset)):
            pending.extend(current)
        else:
            attributes = getattr(current, "__dict__", None)
            if isinstance(attributes, dict):
                pending.append(attributes)
    return total


class EvaluatorRequestCancelled(RuntimeError):
    cancelled = True


@contextmanager
def capture_native_proposal_requests(*, require_daemon=True):
    """Observe the native requests actually issued by one proposal adapter."""
    receipts = []
    token = _PROPOSAL_REQUESTS.set((receipts, require_daemon))
    try:
        yield receipts
    finally:
        _PROPOSAL_REQUESTS.reset(token)


def _record_native_proposal_request(client, request_id, runtime=None):
    if _PROPOSAL_REQUESTS.get() is None:
        return
    runtime = runtime or {}
    lifecycle = client.metadata.get("runtime_lifecycle") or {}
    record_native_proposal_receipt({
        "request_id": request_id, "model_id": runtime.get("model_id") or lifecycle.get("model_id"),
        "pid": client.pid, "device": client.metadata.get("device"), "stages": runtime.get("stages", ()),
    })


def record_native_proposal_receipt(receipt):
    """Collect a validated receipt from a runner with its own transport."""
    capture = _PROPOSAL_REQUESTS.get()
    if capture is not None:
        capture[0].append(receipt)


class StartupScope:
    """Retain shared cleanup receipts across startup, construction and run scopes."""

    def __init__(self, parent=None):
        self.lock = threading.RLock()
        self.cancelled = False
        self.owners = []
        self._cleanups = {}
        self._parent = parent
        self.first_error = None

    def _find_cleanup(self, owner):
        with self.lock:
            cleanup = self._cleanups.get(id(owner))
        if cleanup is None and self._parent is not None:
            return self._parent._find_cleanup(owner)
        return cleanup

    @property
    def cleanup_report(self):
        from astrolabe.runtime.runtime_support import CloseReport
        with self.lock:
            cleanups = list(self._cleanups.values())
        reports = [cleanup.report for cleanup in cleanups]
        return CloseReport(tuple(record for report in reports for record in report.records),
                           any(report.draining for report in reports))

    @property
    def stopped(self):
        return {id(record.resource) for record in self.cleanup_report.records
                if record.state == "closed"}

    @property
    def cleanup_errors(self):
        return [record.error for record in self.cleanup_report.failed]

    def add(self, owner, *, source=None):
        from astrolabe.runtime.runtime_support import ResourceOwner
        if owner is None:
            return
        # Look up shared receipts before taking the lifecycle lock. Never invoke
        # shutdown under this lock, including registration after cancellation.
        inherited = (source or self)._find_cleanup(owner)
        with self.lock:
            cleanup = self._cleanups.get(id(owner))
            if cleanup is None:
                cleanup = inherited
                if cleanup is None:
                    cleanup = ResourceOwner()
                    cleanup.add(owner, type(owner).__name__)
                self._cleanups[id(owner)] = cleanup
                self.owners.append(owner)
            cancelled = self.cancelled
        if cancelled:
            report = cleanup.close()
            error = RuntimeError("evaluator startup was cancelled" +
                                 ("; owner cleanup failed" if report.failed else ""))
            self.retain_errors(error)
            if report.failed:
                raise error from report.failed[0].error
            raise error

    def retain_errors(self, error):
        """Keep failed/in-flight ownership reachable through the original error."""
        report = self.cleanup_report
        error.cleanup_report = report
        scopes = getattr(error, "cleanup_scopes", ())
        if not any(scope is self for scope in scopes):
            error.cleanup_scopes = (*scopes, self)
        for record in report.failed:
            error.add_note(f"model owner cleanup failed: {record.error!r}")

    def cancel(self, *, retry_failed=False):
        """Retry only when the caller asserts adapter shutdown is idempotent."""
        from astrolabe.runtime.runtime_support import cleanup_pass
        with self.lock:
            self.cancelled = True
            cleanups = [self._cleanups[id(owner)] for owner in reversed(self.owners)]
        with cleanup_pass():
            for cleanup in cleanups:
                cleanup.close(retry_failed=retry_failed)
        if self.first_error is not None and not self.cleanup_report.complete:
            self.retain_errors(self.first_error)
        return self.cleanup_errors


@contextmanager
def startup_scope():
    scope = StartupScope()
    token = _STARTUP_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _STARTUP_SCOPE.reset(token)


def _identity(value):
    return value


def _process_epoch(pid):
    """Linux start ticks distinguish a retained model PID from later reuse."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _request_evidence(event, owner, metadata, **fields):
    """Optional host-only association of consumers, owners and native stages."""
    from .evaluator_journal import model_event
    model_event(event, getattr(owner, "pid", None), fields)
    target = os.environ.get("ASTROLABE_MODEL_REQUEST_TRACE_PATH")
    if not target:
        return
    lifecycle = metadata.get("runtime_lifecycle", {})
    provider = metadata.get("execution_provider")
    record = {
        "schema": "astrolabe.model-request-evidence/v1", "event": event,
        "time": time.time(), "client_pid": os.getpid(),
        "client_epoch": _process_epoch(os.getpid()),
        "model_pid": owner.pid, "model_epoch": _process_epoch(owner.pid),
        "identity": owner.identity, "model_id": lifecycle.get("model_id"),
        "attached": bool(getattr(owner, "attached", False)),
        "broker_socket": os.environ.get("ASTROLABE_RESOURCE_SOCKET"),
        **({"execution_provider": provider["provenance"]} if provider else {}),
        **fields,
    }
    data = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    try:
        if os.write(descriptor, data) != len(data):
            raise OSError("Incomplete model request evidence")
    finally:
        os.close(descriptor)


def resource_shape(value):
    """Stable, conservative request scope without transferring tensor values.

    Array shape/dtype define device workloads; file-backed structural inputs
    include their content digest. Scalar controls and sequence strings remain
    in scope. This is an admission/profile key, never a feature-cache key.
    """
    def describe(item):
        if hasattr(item, "shape") and hasattr(item, "dtype"):
            return {"shape": list(item.shape), "dtype": str(item.dtype)}
        if isinstance(item, Mapping):
            return {str(key): describe(value) for key, value in sorted(
                item.items(), key=lambda pair: str(pair[0]))}
        if isinstance(item, (tuple, list)):
            return [describe(value) for value in item]
        if isinstance(item, (str, Path)):
            text = str(item)
            if text.lower().endswith((".pdb", ".cif", ".npz", ".npy")):
                path = Path(text)
                if path.is_file():
                    digest = hashlib.sha256()
                    with path.open("rb") as handle:
                        for block in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(block)
                    return {"file_sha256": digest.hexdigest()}
            return text
        if item is None or isinstance(item, (bool, int, float)):
            return item
        # Opaque objects are never eligible for a portable resource profile.
        raise TypeError(f"Cannot describe resource scope for {type(item).__name__}")
    raw = json.dumps(describe(value), sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _verify_asset_hashes(values):
    for path, expected in values.items():
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Resource profile asset changed: {path}")


def _profile_device(settings):
    """Resolve only unambiguous device declarations for production evidence."""
    def normalize(value):
        if value is None or str(value).lower() in {"auto", "none"}:
            return None
        if isinstance(value, bool):
            raise ValueError("Resource profile GPU device cannot be boolean")
        value = str(value).lower().replace("gpu:", "cuda:")
        if value in {"cuda", "gpu"}:
            return "cuda:0"
        if value.isdigit():
            return f"cuda:{int(value)}"
        if value.startswith("cuda:") and value[5:].isdigit():
            return f"cuda:{int(value[5:])}"
        raise ValueError("Resource profile cannot resolve selected model device")

    declarations = []
    scopes = [settings] + [settings.get(key) for key in (
        "runner_config", "model_config", "config", "factory_kwargs", "constructor")]
    for scope in scopes:
        if not isinstance(scope, Mapping):
            continue
        # Adapters prefer a non-None gpu_device. Refuse conflicting declarations
        # rather than certifying a different adapter's field precedence.
        gpu_device, device = scope.get("gpu_device"), scope.get("device")
        if gpu_device is not None:
            # A non-None "auto"/"none" still takes precedence in adapters and
            # selects their default card; it does not expose the device field.
            selected = normalize(gpu_device) or "cuda:0"
            other = normalize(device)
            if other is not None and other != selected:
                raise ValueError("Resource profile has conflicting configured GPU devices")
            declarations.append(selected)
        elif device is not None:
            declarations.append(normalize(device) or "cuda:0")
    if len(set(declarations)) > 1:
        raise ValueError("Resource profile has conflicting configured GPU devices")
    return declarations[0] if declarations else "cuda:0"


def _validate_production_profile(profile, backend, settings, factory, cwd=None, *,
                                 require_verified=True):
    """Reject incomplete certificates before loading any scientific model."""
    if require_verified and profile.get("verified") is not True:
        raise ValueError("Automatic resource profiles require verified evidence")
    assets = profile.get("asset_sha256")
    weights = profile.get("weights_sha256")
    shapes = profile.get("shapes")
    hardware = profile.get("hardware")
    environment = profile.get("environment")
    if (not isinstance(assets, dict) or not assets
            or not isinstance(weights, dict) or not weights
            or not isinstance(shapes, list) or not shapes
            or any(not isinstance(shape, str) or len(shape) != 64 for shape in shapes)
            or not isinstance(hardware, dict)
            or not isinstance(environment, dict)):
        raise ValueError("Verified resource profile needs source, weight, shape and hardware evidence")
    configured_weights = set()
    weight_loader_source = None

    def collect(value, key=""):
        if isinstance(value, Mapping):
            for name, item in value.items():
                collect(item, str(name).lower())
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item, key)
        elif isinstance(value, str) and any(
                token in key for token in ("checkpoint", "ckpt", "weight", "model_path")):
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(cwd or os.getcwd()) / path
            if path.is_file():
                configured_weights.add(str(path.resolve()))
    config = settings.get("config")
    model_directory = config.get("model_dir") if isinstance(config, Mapping) else None
    if backend == "alphafold3" and model_directory is not None:
        from alphafold3.model import params

        # AF3's model setting is a directory. Use the exact selection rule
        # used by get_model_haiku_params, including compressed and sharded files.
        directory = Path(model_directory).expanduser()
        if not directory.is_absolute():
            directory = Path(cwd or os.getcwd()) / directory
        selected, _ = params.select_model_files(directory)
        configured_weights = {str(path.resolve()) for path in selected}
        weight_loader_source = Path(params.__file__).resolve()
    else:
        collect(settings)
    certified_weights = {str(Path(path).expanduser().resolve()) for path in weights}
    if not configured_weights or not configured_weights <= certified_weights:
        raise ValueError("Verified resource profile does not identify the selected weight contents")
    factory_module = factory.split(":", 1)[0]
    module_spec = importlib.util.find_spec(factory_module)
    required_source = {Path(__file__).resolve(),
                       Path(__file__).with_name("model_daemon.py").resolve(),
                       Path(__file__).with_name("admission.py").resolve(),
                       Path(__file__).with_name("session.py").resolve()}
    if module_spec is None or not module_spec.origin:
        raise ValueError("Cannot resolve selected model factory implementation")
    required_source.add(Path(module_spec.origin).resolve())
    if not require_verified:
        required_source.add(Path(__file__).with_name("af3_qualification.py").resolve())
    if weight_loader_source is not None:
        required_source.add(weight_loader_source)
    if not required_source <= {Path(path).resolve() for path in assets}:
        raise ValueError("Resource profile lacks the actual selected source evidence")
    _verify_asset_hashes(assets)
    _verify_asset_hashes(weights)
    if environment.get("python_abi") != sys.implementation.cache_tag:
        raise ValueError("Resource profile Python runtime changed")
    distributions = environment.get("distributions", {})
    framework = "jax" if backend in {"alphafold2", "alphafold3"} else "torch"
    if not isinstance(distributions, dict) or framework not in distributions:
        raise ValueError("Resource profile lacks the selected framework runtime")
    for name, expected in distributions.items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Resource profile runtime changed: {name}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        raise ValueError("Resource profile has no visible GPU allocation")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,driver_version",
         "--format=csv,noheader,nounits"], text=True, timeout=5,
    )
    devices = [tuple(part.strip() for part in row.split(",")) for row in rows.splitlines()]
    matched = [row for row in devices if row[1] == hardware.get("gpu_uuid")
               and row[2] == hardware.get("driver_version")]
    if len(matched) != 1:
        raise ValueError("Resource profile hardware or driver changed")
    if visible is not None:
        tokens = [token.strip() for token in visible.split(",")]
        if not any(token == matched[0][0] or matched[0][1].startswith(token)
                   for token in tokens if token):
            raise ValueError("Resource profile GPU is outside this allocation")
    # A certificate for another visible GPU must not authorize this model.
    logical = _profile_device(settings)
    ordinal = int(logical[5:])
    selected = ([token.strip() for token in visible.split(",")]
                if visible is not None else [row[0] for row in devices])
    if ordinal >= len(selected):
        raise ValueError("Resource profile model device is outside this allocation")
    token = selected[ordinal]
    if token != matched[0][0] and not matched[0][1].startswith(token):
        raise ValueError("Resource profile does not match the model's selected GPU")


@dataclass(frozen=True)
class KernelStages:
    """A backend's proven CPU/device boundary, without changing its algorithm.

    ``resource`` is evaluated against the original request, so native feature
    operations can remain CPU work. An unclassified callable remains one
    conservative device operation, rather than claiming a fictitious split.
    """

    prepare: Callable[[Any], Any]
    execute: Callable[[Any], Any]
    finalize: Callable[[Any], Any] = _identity
    resource: str | Callable[[Any], str] = "gpu"
    # A backend may overlap host stages only after proving they neither touch
    # default generators nor mutate shared model/request state. Device execution
    # keeps its native RNG critical section. This is not a GPU concurrency
    # certificate and does not alter the broker's admission limits.
    pipeline_slots: int = 1
    rng_free_host_stages: bool = False


@dataclass(frozen=True)
class EvaluatorStages(KernelStages):
    """Strict model boundary, retaining native outputs until finalize.

    Optional host_prepare constructs CPU features before device capacity is
    reserved; prepare then owns input transfer. Execute contains
    the complete model algorithm and must return a Pending completion (or an
    already completed value). Finalize owns native reductions and output
    materialization. With ``host_prepare``, the remaining native device chain
    stays inside one execution slot, including upload, model completion and
    materialization. ``host_finalize`` is a post-materialization CPU stage: it
    runs only after the device completion boundary and after device capacity can
    be released. Other adapters retain their declared prepare/infer/finalize
    admission. Host memory is retained from host_prepare through host_finalize;
    device capacity starts at prepare and lasts through materialization.

    Default-generator inference remains serial. Explicit RNG-free CPU host
    stages may overlap it, but never authorize concurrent device inference.
    """

    prepare_resource: str = "gpu"
    finalize_resource: str = "gpu"
    # Explicit-key CPU stages and AF3's immutable JAX model can opt out of
    # process-global RNG transfer. Other device backends remain fenced.
    request_local_rng: bool = False
    adaptive: Any = None
    host_prepare: Callable[[Any], Any] | None = None
    host_finalize: Callable[[Any], Any] | None = None


@contextmanager
def model_kernel_context(backend, identity):
    token = _KERNEL_CONTEXT.set({"backend": backend, "identity": identity})
    try:
        yield
    finally:
        _KERNEL_CONTEXT.reset(token)


def _resource_client():
    if not os.environ.get("ASTROLABE_RESOURCE_SOCKET"):
        return None
    from astrolabe.runtime.admission import ResourceClient

    return ResourceClient.from_env()


@contextmanager
def device_operation(backend, *, phase="compute", identity=None, shape="",
                     exclusive=True):
    """Fence an unconverted GPU/CLI subgraph, including its child processes."""
    client = _resource_client()
    if client is None:
        yield None
        return
    active = _ACTIVE_DEVICE_LEASE.get()
    if active is not None and active[0] == str(client.socket_path):
        # An already admitted native device subgraph can call guarded legacy
        # helpers locally. It still holds the outer conservative device lease.
        yield active[1]
        return
    with client.lease(
        resource="gpu", backend=backend, identity=identity or backend,
        shape=shape, phase=phase, concurrency_certified=not exclusive,
    ) as lease:
        token = _ACTIVE_DEVICE_LEASE.set((str(client.socket_path), lease))
        try:
            yield lease
        finally:
            _ACTIVE_DEVICE_LEASE.reset(token)


def _complete_device(value):
    # Keep a lease until actual completion, including any backend-owned buffers.
    from astrolabe.evaluators.inference_pipeline import Pending

    if isinstance(value, Pending):
        completion = value.completion
        if hasattr(completion, "result"):
            completion.result()
        else:
            completion()
        value = value.value
    return host_result(value)


def _complete_native(value):
    """Wait without D2H, dtype changes, or walking a backend's raw output."""
    from astrolabe.evaluators.inference_pipeline import Pending

    if isinstance(value, Pending):
        completion = value.completion
        if hasattr(completion, "result"):
            completion.result()
        else:
            completion()
        return value.value
    return value


def reset_remote_random_state() -> None:
    """Begin a new CUDA stream when the scientific coordinator is reseeded."""
    global _REMOTE_CUDA_STATE
    _REMOTE_CUDA_STATE = None


@contextmanager
def preserve_remote_cuda_state():
    """Preserve the opaque CUDA receipt around a native restoring seed scope.

    Vendor fork/restore contexts restore actual Python/NumPy/Torch generators.
    A temporary manual_seed also passes through our CUDA seed recorder before
    Torch changes its CPU seed, so restoring the CPU generator alone does not
    restore this receipt. This helper changes no native generator.
    """
    global _REMOTE_CUDA_STATE
    previous = _REMOTE_CUDA_STATE
    try:
        yield
    finally:
        _REMOTE_CUDA_STATE = previous


def register_model_owner(owner) -> None:
    from astrolabe.runtime.model_pool import pool_owns_registration
    if pool_owns_registration(owner):
        return
    scope = _STARTUP_SCOPE.get()
    if scope is not None and not getattr(owner, "attached", False):
        scope.add(owner)
    owners = _RUN_OWNERS.get()
    if owners is not None and not getattr(owner, "attached", False):
        owners.add(owner, source=scope)


@dataclass
class _RepeatClient:
    key: tuple
    client: NativeModelClient
    in_use: bool = True


_REPEAT_CLIENTS = ContextVar("astrolabe_repeat_clients", default=None)


@contextmanager
def repeat_client_scope():
    """Own explicitly shared native clients until this serial repeat plan ends."""
    with model_run_scope() as owners:
        token = _REPEAT_CLIENTS.set((owners, {}, threading.RLock()))
        try:
            yield
        finally:
            _REPEAT_CLIENTS.reset(token)


def acquire_repeat_client(backend, key, factory):
    """Lend one idle, compatible client per backend to a repeat-local owner."""
    scope = _REPEAT_CLIENTS.get()
    if scope is None:
        return factory(), None
    owners, clients, lock = scope
    with lock:
        entry = clients.get(backend)
        if entry is not None and entry.in_use:
            # A second live alias needs its own request receipts and lifecycle.
            return factory(), None
        if entry is None or entry.key != key:
            if entry is not None:
                entry.client.shutdown()
                del clients[backend]
            # Both the transport and client must close before the batch broker.
            # Keep placement, RNG and profiling bound to the actual caller.
            run_token = _RUN_OWNERS.set(owners)
            startup_token = _STARTUP_SCOPE.set(None)
            try:
                client = factory()
                owners.add(client)
                entry = clients[backend] = _RepeatClient(key, client)
            finally:
                _STARTUP_SCOPE.reset(startup_token)
                _RUN_OWNERS.reset(run_token)
        else:
            entry.in_use = True

    def release():
        with lock:
            entry.in_use = False

    return entry.client, release


@contextmanager
def model_run_scope():
    owners = StartupScope(parent=_RUN_OWNERS.get())
    token = _RUN_OWNERS.set(owners)
    active_error = None
    try:
        yield owners
    except BaseException as error:
        active_error = error
        raise
    finally:
        try:
            errors = owners.cancel()
        finally:
            _RUN_OWNERS.reset(token)
        if errors or not owners.cleanup_report.complete:
            if active_error is not None:
                owners.retain_errors(active_error)
            else:
                error = RuntimeError("A model owner failed to stop after the run")
                owners.retain_errors(error)
                raise error from (errors[0] if errors else None)


class ExecutionMode(str, Enum):
    DAEMON = "daemon"
    IN_PROCESS = "in_process"


def execution_mode(value=None) -> ExecutionMode:
    if value is None:
        value = os.environ.get("ASTROLABE_MODEL_EXECUTION", "daemon")
    try:
        return ExecutionMode(value)
    except ValueError as error:
        raise ValueError("Model execution must be 'daemon' or 'in_process'.") from error


def execution_directory(cwd=None) -> str:
    return str(Path(cwd).expanduser().resolve() if cwd else Path(__file__).resolve().parents[2])


def capture_random_state() -> dict:
    state = {"python": random.getstate()}
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        algorithm, keys, position, has_gauss, cached_gauss = numpy.random.get_state()
        state["numpy"] = [algorithm, keys.tolist(), position, has_gauss, cached_gauss]
    torch = sys.modules.get("torch")
    if torch is not None:
        state["torch"] = torch.get_rng_state().tolist()
        state["torch_seed"] = torch.initial_seed()
        if torch.cuda.is_initialized():
            state["cuda"] = [item.tolist() for item in torch.cuda.get_rng_state_all()]
            state["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        elif _REMOTE_CUDA_STATE is not None:
            pending = _REMOTE_CUDA_STATE
            if pending["cpu_seed"] == state["torch_seed"]:
                if pending["states"] is not None:
                    state["cuda"] = [list(item) for item in pending["states"]]
                    state["cuda_visible_devices"] = pending["visible_devices"]
                else:
                    state["cuda_seed"] = pending["seed"]
            else:
                state["cuda_seed"] = state["torch_seed"]
        else:
            state["cuda_seed"] = state["torch_seed"]
    return state


def restore_random_state(state: Mapping, *, defer_cuda=False) -> None:
    global _REMOTE_CUDA_STATE
    if "python" in state:
        version, internal, gaussian = state["python"]
        random.setstate((version, tuple(internal), gaussian))
    if "numpy" in state:
        import numpy as np
        algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32),
                             position, has_gauss, cached_gauss))
    if "torch" in state:
        import torch
        torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
        _REMOTE_CUDA_STATE = {
            "cpu_seed": state["torch_seed"],
            "seed": state.get("cuda_seed", state["torch_seed"]),
            "states": [list(item) for item in state["cuda"]] if "cuda" in state else None,
            "visible_devices": state.get("cuda_visible_devices"),
        }
        if defer_cuda or not torch.cuda.is_initialized():
            return
        elif "cuda" in state:
            if ("cuda_visible_devices" in state and
                    state["cuda_visible_devices"] != os.environ.get("CUDA_VISIBLE_DEVICES")):
                raise ValueError("CUDA RNG continuation requires the same CUDA_VISIBLE_DEVICES mapping")
            torch.cuda.set_rng_state_all([
                torch.tensor(item, dtype=torch.uint8) for item in state["cuda"]
            ])
        else:
            torch.cuda.manual_seed_all(state.get("cuda_seed", state["torch_seed"]))


@contextmanager
def _kernel_random_scope(state, torch_device, *, defer_cuda=False):
    global _REMOTE_CUDA_STATE
    if torch_device is not None:
        import torch
    else:
        torch = sys.modules.get("torch")
    restore_random_state(state, defer_cuda=defer_cuda)
    if torch is not None and torch_device is not None:
        device = str(torch_device)
        if device == "auto":
            uses_cuda = torch.cuda.is_available()
        elif device == "cpu":
            uses_cuda = False
        elif device.startswith("cuda"):
            uses_cuda = True
        else:
            raise ValueError(f"Unsupported kernel torch_device {device!r}")
        if uses_cuda:
            if ("cuda_visible_devices" in state and
                    state["cuda_visible_devices"] != os.environ.get("CUDA_VISIBLE_DEVICES")):
                raise ValueError("CUDA RNG continuation requires the same CUDA_VISIBLE_DEVICES mapping")
            torch.cuda.init()
            restore_random_state(state)
    if torch is None:
        yield
        return
    original_seed = torch.cuda.manual_seed_all
    def record_seed(seed):
        global _REMOTE_CUDA_STATE
        _REMOTE_CUDA_STATE = {
            "cpu_seed": torch.initial_seed(), "seed": int(seed),
            "states": None, "visible_devices": None,
        }
        return original_seed(seed)
    torch.cuda.manual_seed_all = record_seed
    try:
        yield
    finally:
        torch.cuda.manual_seed_all = original_seed


def host_result(value):
    if isinstance(value, Mapping):
        return {key: host_result(item) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [host_result(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [host_result(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: host_result(getattr(value, field.name))
                                 for field in fields(value) if field.init})
    module = type(value).__module__
    if module.startswith("torch") and hasattr(value, "detach"):
        return value.detach().cpu()
    if module.startswith(("jax", "jaxlib")) and hasattr(value, "shape"):
        import numpy as np
        return np.asarray(value)
    if module.startswith("pyrosetta"):
        raise TypeError("PyRosetta objects belong to the scientific coordinator.")
    return value


_CUDA_ENDPOINT_PROTOCOL = "private-torch-cuda-endpoint/v1"


def _private_cuda_binding(client, declaration, torch_device):
    """Bind an adapter's code opt-in to the owned daemon session and real broker."""
    from astrolabe.runtime.admission import GPU_ADMISSION_WAIT_ENV

    if (not _KERNEL_CONTEXT.get() or os.getsid(0) != os.getpid()
            or os.environ.get("ASTROLABE_MODEL_PARENT_PID") != str(os.getppid())
            or os.environ.get("ASTROLABE_MODEL_OWNER", "daemon") != "daemon"):
        raise ValueError("Brokered CUDA endpoints require a private model daemon session")
    if client is None or os.environ.get(GPU_ADMISSION_WAIT_ENV) != "no-wait":
        raise ValueError("Brokered CUDA endpoints require native no-wait GPU admission")
    if (declaration.get("request_local_rng") is not True or declaration.get("resource") != "gpu"
            or declaration.get("device") != "cuda:0" or torch_device != "cuda:0"):
        raise ValueError("Private CUDA endpoint requires explicit request-local keys and cuda:0")
    if type(declaration.get("concurrency_certified", False)) is not bool:
        raise TypeError("Private CUDA concurrency certification must be boolean")
    for name in ("resident_bytes", "scratch_bytes"):
        if type(declaration.get(name)) is not int or declaration[name] <= 0:
            raise ValueError(f"Private CUDA endpoint requires a positive declared {name}")
    device = client.resolve_device(torch_device)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != device:
        raise ValueError("Private CUDA endpoint needs exactly one broker-bound visible GPU UUID")
    return {"protocol": _CUDA_ENDPOINT_PROTOCOL, "device": device,
            "broker_socket": str(Path(client.socket_path).resolve())}


def _endpoint_host_result(value):
    """Materialize only known data; an opaque handle is not a completed host result."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _endpoint_host_result(item) for key, item in value.items()}
    if type(value) is tuple:
        return tuple(_endpoint_host_result(item) for item in value)
    if type(value) is list:
        return [_endpoint_host_result(item) for item in value]
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    raise TypeError("Private CUDA endpoints must return tensors or plain scalar/container data")


def kernel_handler(settings: dict, loader, *, torch_device=None, lifecycle=None,
                   provider_owns_load=False, private_cuda_endpoint=False):
    """Load once; Torch CUDA kernels declare 'auto' or their configured device.

    CPU and JAX kernels carry CUDA state opaquely. Default-generator operations
    are serialized; explicitly qualified host stages can overlap those sections.

    private_cuda_endpoint is an adapter contract, not a user config override.
    Import, prepare and finalize must be host-only. Load has a fixed resident
    envelope; infer uses only its explicit rng_seed, not any default RNG.
    A dedicated daemon materializes the result and synchronizes its sole GPU
    inside the inference lease. No production model opts in by default.
    """
    context = dict(_KERNEL_CONTEXT.get() or {})
    pipeline_enabled = os.environ.get("ASTROLABE_MODEL_PIPELINE", "0")
    if pipeline_enabled not in {"0", "1"}:
        raise ValueError("ASTROLABE_MODEL_PIPELINE must be 0 or 1")
    declaration = dict(lifecycle or {})
    backend = context.get("backend", declaration.get("backend", loader.__module__))
    identity = context.get("identity", backend)
    profile = dict(settings.get("_runtime_profile") or {})
    if profile:
        if profile.get("identity") != identity:
            raise ValueError("Resource profile belongs to a different exact model identity")
        for name in ("resident_bytes", "scratch_bytes", "ram_bytes",
                     "resident_ram_bytes", "scratch_ram_bytes", "output_bytes"):
            if name not in profile:
                continue
            value = profile.get(name, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"Resource profile {name} must be a nonnegative integer")
            declaration[name] = value
        certified = profile.get("concurrency_certified", False)
        if type(certified) is not bool:
            raise ValueError("concurrency_certified must be boolean")
        declaration["concurrency_certified"] = certified
    loader_settings = {key: value for key, value in settings.items()
                       if key != "_runtime_profile"}
    from astrolabe.runtime.evaluation import require_private_evaluator_owner
    endpoint = None
    if private_cuda_endpoint is True:
        # Only adapter code may declare this protocol, not settings, an
        # environment flag, or a resource profile supplied by a caller.
        from astrolabe.runtime.loading import StagedLoader
        if profile or provider_owns_load or isinstance(loader, StagedLoader):
            raise ValueError("Private CUDA endpoint requires its adapter's own fixed load envelope")
        client = _resource_client()
        endpoint = _private_cuda_binding(client, declaration, torch_device)
    else:
        if private_cuda_endpoint is not False:
            raise TypeError("private_cuda_endpoint must be boolean")
        require_private_evaluator_owner(declaration.get("request_local_rng", False))
        client = _resource_client()
        require_private_evaluator_owner(declaration.get("request_local_rng", False), broker=client)
    model_id = f"{identity}:{os.getpid()}:{uuid.uuid4().hex}"
    initial_state = {} if endpoint else settings.get("_initial_random_state") or capture_random_state()
    cpu_only = torch_device == "cpu" or declaration.get("resource") == "cpu"
    device_hint = declaration.get("device")
    if device_hint is None and str(torch_device).startswith("cuda:"):
        device_hint = str(torch_device)
    resident_ram = int(declaration.get("resident_ram_bytes",
                                      declaration.get("ram_bytes", 0)))
    scratch_ram = int(declaration.get("scratch_ram_bytes", 0))
    status_lock = threading.RLock()
    status = None

    def ensure_owner_accepting():
        if status is None:
            return
        with status_lock:
            if status["state"] == "quarantined":
                raise EvaluatorRequestCancelled(
                    "Kernel is quarantined; request was not executed; rebuild its owner"
                )

    def quarantine_unconfirmed_release(error, acquired_lease):
        # The lease state, not exception text, is authoritative. This covers
        # BrokerClosed and equivalent failures while retaining the broker fence.
        if not bool(getattr(acquired_lease, "finish_unconfirmed", False)):
            return
        if status is None:
            return
        request = getattr(acquired_lease, "request", {})
        with status_lock:
            status.update(
                state="quarantined",
                quarantine_reason="broker_release_unconfirmed",
                quarantine_error_type=type(error).__name__,
                quarantine_phase=(request.get("phase")
                                  if isinstance(request, Mapping) else None),
            )
        if controller is not None:
            controller.quarantine()

    def unconfirmed_release_error(acquired_lease, fallback=None):
        from astrolabe.runtime.admission import BrokerClosed

        release_error = getattr(acquired_lease, "finish_error", None)
        if isinstance(release_error, BaseException):
            return release_error
        if isinstance(fallback, BrokerClosed):
            return fallback
        return BrokerClosed("broker did not confirm evaluator lease finish")

    @contextmanager
    def lease(resource, phase, shape="", profile_active=True, concurrency_allowed=True,
              prepared_model_id=None, reservation=None, capacity_only=False,
              evaluator_inference=False, host_reserved=False, ram_bytes_override=None,
              timeout=None):
        ensure_owner_accepting()
        if client is None:
            yield None
            return
        borrowed = reservation is not None
        ram_bytes = (0 if prepared_model_id is not None or borrowed or host_reserved else
                     resident_ram + scratch_ram if phase == "load" else scratch_ram)
        if ram_bytes_override is not None and not borrowed and not host_reserved:
            ram_bytes = max(ram_bytes, int(ram_bytes_override))
        acquired = None
        try:
            with client.lease(
                resource=resource, backend=backend, identity=identity, shape=shape,
                phase=phase,
                resident_bytes=(int(declaration.get("resident_bytes", 0))
                                if resource == "gpu" and phase == "load" else 0),
                scratch_bytes=(int(declaration.get("scratch_bytes", 0))
                               if resource == "gpu" and profile_active and not borrowed else 0),
                ram_bytes=ram_bytes,
                output_bytes=0 if borrowed or host_reserved else int(declaration.get("output_bytes", 0)),
                concurrency_certified=(profile_active and concurrency_allowed and
                                       bool(declaration.get("concurrency_certified", False))),
                timeout=0 if endpoint is not None and resource == "gpu" else timeout,
                device=device_hint if resource == "gpu" else None,
                **({"prepared_model_id": prepared_model_id}
                   if prepared_model_id is not None else {}),
                **({"reservation_token": reservation.token,
                    "evaluator_inference": evaluator_inference and resource == "gpu"}
                   if borrowed else {}),
                **({"capacity_only": True} if capacity_only else {}),
            ) as acquired:
                if resource != "gpu" or capacity_only:
                    yield acquired
                else:
                    certified_device = (profile.get("hardware") or {}).get("gpu_uuid")
                    if certified_device and acquired.device != certified_device:
                        # No backend/device operation has run yet. Complete this empty
                        # lease before rejecting the physical admission mismatch.
                        finish = getattr(acquired, "finish", None)
                        if callable(finish):
                            finish()
                        raise ValueError("Resource profile does not match the admitted physical GPU")
                    token = _ACTIVE_DEVICE_LEASE.set((str(client.socket_path), acquired))
                    try:
                        yield acquired
                    finally:
                        _ACTIVE_DEVICE_LEASE.reset(token)
            if bool(getattr(acquired, "finish_unconfirmed", False)):
                raise unconfirmed_release_error(acquired)
        except BaseException as error:
            if bool(getattr(acquired, "finish_unconfirmed", False)):
                release_error = unconfirmed_release_error(acquired, fallback=error)
                quarantine_unconfirmed_release(release_error, acquired)
                if release_error is not error:
                    raise release_error from error
            raise

    from astrolabe.runtime.loading import StagedLoader

    def register_loaded(metadata, prepared_model_id=None):
        if client is not None:
            reported_device = metadata.get("device")
            registration_device = "cpu" if cpu_only else device_hint
            if (registration_device is None and isinstance(reported_device, str)
                    and (reported_device == "cpu" or reported_device.startswith(
                        ("cuda", "GPU-")))):
                registration_device = reported_device
            client.register_model(
                # JAX display names (e.g. TFRT_GPU_0) are diagnostics, not
                # physical GPU identifiers. The current load lease remains
                # authoritative when no configured logical device is supplied.
                model_id, device=registration_device,
                resident_bytes=int(declaration.get("resident_bytes", 0)),
                resident_ram_bytes=resident_ram,
                metadata={"backend": backend, "identity": identity,
                          "residency": declaration.get("residency", "unknown")},
                **({"prepared_model_id": prepared_model_id}
                   if prepared_model_id is not None else {}),
            )

    started = time.perf_counter()
    initialization_transition = None
    load_stages = {}
    staged_loading = isinstance(loader, StagedLoader) and resident_ram + scratch_ram > 0
    if staged_loading:
        # CPU construction does not monopolize the physical GPU. Its prepared
        # weights remain charged to RAM while waiting for device placement.
        cpu_model_id = f"{identity}:prepared:{os.getpid()}:{uuid.uuid4().hex}"
        begin = time.perf_counter()
        with lease("cpu", "load"):
            admitted = time.perf_counter()
            with _kernel_random_scope(initial_state, "cpu", defer_cuda=True):
                prepared = loader.prepare(loader_settings)
                prepared_state = capture_random_state()
            if client is not None:
                client.register_model(
                    cpu_model_id, device="cpu",
                    resident_ram_bytes=resident_ram + scratch_ram,
                    metadata={"backend": backend, "identity": identity,
                              "residency": "prepared_cpu_weights"},
                )
        load_stages["cpu_prepare"] = {
            "wait_seconds": admitted - begin,
            "run_seconds": time.perf_counter() - admitted,
        }
        begin = time.perf_counter()
        with lease("cpu" if cpu_only else "gpu", "load",
                   prepared_model_id=cpu_model_id):
            admitted = time.perf_counter()
            with _kernel_random_scope(prepared_state, torch_device):
                # This observed CUDA state, before placement, proves whether a
                # later initialized caller matches the first lazy seed. Reuse
                # never guesses CUDA state from the seed alone.
                cuda_before_place = capture_random_state()
                infer, metadata = loader.place(prepared)
                if not cpu_only and torch_device is not None:
                    import torch
                    if torch.cuda.is_initialized():
                        torch.cuda.synchronize()
            register_loaded(metadata, prepared_model_id=cpu_model_id)
        load_stages["device_place"] = {
            "wait_seconds": admitted - begin,
            "run_seconds": time.perf_counter() - admitted,
        }
        initialization_transition = {
            "before": initial_state, "cuda_before_place": cuda_before_place,
        }
        del prepared
    else:
        def load():
            if endpoint is not None:
                # A private keyed adapter neither consumes nor returns a default
                # RNG stream. Only its own explicit load settings are inputs.
                return loader({k: v for k, v in loader_settings.items() if k != "_initial_random_state"})
            with _kernel_random_scope(initial_state, torch_device):
                if isinstance(loader, StagedLoader):
                    # Unknown host-memory needs retain the original conservative
                    # loading lease until a measured prepare envelope exists.
                    return loader.place(loader.prepare(loader_settings))
                return loader(loader_settings)

        with lease("cpu" if cpu_only else "gpu", "load"):
            if provider_owns_load:
                from astrolabe.runtime.provider_runtime import load_with_model_provider
                # The kit sets its allocator policy before the random scope
                # initializes CUDA and restores the model's initial RNG state.
                (infer, metadata), provider_report = load_with_model_provider(
                    backend, loader_settings, load,
                )
                if provider_report is not None:
                    metadata = {**metadata, "execution_provider": provider_report}
            else:
                infer, metadata = load()
            if endpoint is not None:
                if (not isinstance(infer, EvaluatorStages) or infer.request_local_rng is not True
                        or infer.resource != "gpu" or infer.prepare_resource != "cpu"
                        or infer.finalize_resource != "cpu" or infer.adaptive is not None
                        or infer.host_prepare is not None or infer.host_finalize is not None
                        or metadata.get("device") != torch_device):
                    raise ValueError("Private CUDA endpoint requires CPU prepare/finalize and one keyed GPU infer")
                import torch
                torch.cuda.synchronize(torch_device)
            register_loaded(metadata)
    load_seconds = time.perf_counter() - started
    initialized_state = {} if endpoint else capture_random_state()
    if isinstance(infer, EvaluatorStages) and type(infer.request_local_rng) is not bool:
        raise ValueError("request_local_rng must be boolean")
    request_local_rng = isinstance(infer, EvaluatorStages) and infer.request_local_rng
    if (isinstance(infer, EvaluatorStages) and "request_local_rng" in declaration
            and declaration["request_local_rng"] is not request_local_rng):
        raise ValueError("Evaluator request-local RNG differs from its pre-load owner declaration")
    if endpoint is None:
        require_private_evaluator_owner(request_local_rng, broker=client)
    controller = None
    if request_local_rng and endpoint is None:
        explicit_cpu = (cpu_only and infer.resource == "cpu"
                        and infer.prepare_resource == infer.finalize_resource == "cpu")
        if not explicit_cpu and (backend != "alphafold3" or torch_device is not None):
            raise ValueError("Request-local RNG requires an immutable AF3 owner")
        if not explicit_cpu:
            from astrolabe.runtime.evaluation import EvaluatorInferController, adaptive_settings
            from astrolabe.evaluators.inference_service import mark

            adaptive = adaptive_settings(infer.adaptive)
            controller = EvaluatorInferController(adaptive, device=device_hint or "cuda:0", emit=mark)
        elif infer.adaptive is not None:
            raise ValueError("CPU request-local stages do not support GPU adaptive admission")
    pipeline_slots = 1
    if isinstance(infer, KernelStages):
        if type(infer.pipeline_slots) is not int or infer.pipeline_slots < 1:
            raise ValueError("Kernel pipeline_slots must be a positive integer")
        if type(infer.rng_free_host_stages) is not bool:
            raise ValueError("rng_free_host_stages must be boolean")
        if (pipeline_enabled == "1" and infer.rng_free_host_stages
                and (not isinstance(infer, EvaluatorStages)
                     or (infer.prepare_resource == infer.finalize_resource == "cpu"))):
            pipeline_slots = infer.pipeline_slots
    pipeline_limit = threading.BoundedSemaphore(pipeline_slots)
    device_limit = threading.BoundedSemaphore(1)
    active_requests = 0
    metadata = dict(metadata)
    if isinstance(loader, StagedLoader):
        metadata["split_loading"] = staged_loading
        metadata["split_loading_reason"] = (
            "declared_prepared_ram" if staged_loading else
            "unknown_prepared_ram_conservative_load")
    if initialization_transition is not None:
        initialization_transition["after"] = initialized_state
        metadata["initialization_transition"] = initialization_transition
        metadata["load_admission_stages"] = load_stages
    status = {
        "backend": backend, "identity": identity, "model_id": model_id,
        "pid": os.getpid(), "epoch": model_id.rsplit(":", 1)[1],
        "process_alive": True, "loader_count": 1,
        "quarantine_reason": None,
        "quarantine_error_type": None,
        "quarantine_phase": None,
        "residency": declaration.get("residency", "unknown"),
        "weights_loaded": declaration.get("weights_loaded"),
        "gpu_resident": declaration.get("gpu_resident"),
        "device": metadata.get("device", declaration.get("device")),
        "load_seconds": load_seconds, "requests": 0, "failures": 0,
        "split_stages": isinstance(infer, KernelStages),
        "state": "ready",
        "resource_profile": profile,
        "pipeline_slots": pipeline_slots,
        # Keep request workers distinct from the device inference limit: one
        # additional evaluator worker can finalize request A while request B
        # prepares and waits for the same single device slot.
        "request_queue_workers": 2 if request_local_rng else pipeline_slots,
        "request_queue_certified": bool(request_local_rng or pipeline_slots > 1),
        "request_local_rng": bool(request_local_rng),
        "device_execution_slots": 1,
        "pipeline_contract": "rng_free_host_stages_with_serial_request_rng",
        "active_requests": 0,
        "peak_active_requests": 0,
    }
    if endpoint is not None:
        status.update(private_cuda_endpoint=endpoint, request_queue_workers=1,
                      request_queue_certified=False, pipeline_contract=_CUDA_ENDPOINT_PROTOCOL)
    if isinstance(infer, EvaluatorStages):
        if infer.host_prepare is not None and not callable(infer.host_prepare):
            raise TypeError("Evaluator host_prepare must be callable")
        if infer.host_finalize is not None and not callable(infer.host_finalize):
            raise TypeError("Evaluator host_finalize must be callable")
        for resource in (infer.prepare_resource, infer.finalize_resource):
            if resource not in {"cpu", "gpu"}:
                raise ValueError(f"Unknown evaluator stage resource {resource!r}")
        status["stage_contract"] = (
            ("host_prepare_prepare_complete_model_materialize_host_finalize"
             if infer.host_finalize is not None else
             "host_prepare_prepare_complete_model_finalize")
            if infer.host_prepare is not None else
            "prepare_complete_model_finalize")
        status["native_outputs_until_finalize"] = True
        status["cpu_only_stages"] = cpu_only and (
            infer.prepare_resource == infer.resource == infer.finalize_resource == "cpu"
        )
    if controller is not None:
        status["pipeline_contract"] = "af3_request_local_jax_rng"
        status["device_execution_slots"] = controller.limit

    def describe():
        # Return a detached snapshot: a retained describe result is not live state.
        with status_lock:
            refresh_lifecycle()
            result = dict(metadata, runtime_lifecycle=dict(status))
        if controller is not None:
            result["adaptive"] = controller.snapshot()
            result["runtime_lifecycle"]["device_execution_slots"] = result["adaptive"]["limit"]
        return result

    def refresh_lifecycle():
        for key in ("model_state", "component_state"):
            facts = metadata.get(key)
            if isinstance(facts, dict):
                for fact in ("weights_loaded", "gpu_resident", "model_load_count",
                             "cached_components"):
                    if fact in facts:
                        status[fact] = facts[fact]

    def run_stage(name, resource, function, value, timings, shape, profile_active,
                  concurrency_allowed=True, reservation=None, strict=False,
                  device_state=None, host_reserved=False, postprocess=None):
        begin = time.perf_counter()
        evidence = bool(os.environ.get("ASTROLABE_MODEL_REQUEST_TRACE_PATH"))
        wall_begin = time.time() if evidence else None
        attempted = False
        dispatched = False
        confirmed = False
        pending_completion = False
        acquired_lease = None
        handled_error = False
        stage_record = {
            "stage": name, "resource": resource, "attempted": False,
            "dispatched": False, "confirmed": False,
            "pending_completion": False,
        }
        if device_state is not None:
            device_state.setdefault("history", []).append(stage_record)

        def record_state():
            stage_record.update(attempted=attempted, dispatched=dispatched,
                                confirmed=confirmed,
                                pending_completion=pending_completion,
                                inference_confirmed=(device_state.get("inference_confirmed", False)
                                                     if device_state is not None else False))
            if device_state is not None:
                device_state.update(attempted=attempted, dispatched=dispatched,
                                    confirmed=confirmed,
                                    stage_completion_confirmed=confirmed,
                                    pending_completion=pending_completion,
                                    uncertain=(resource == "gpu"
                                               and dispatched and not confirmed
                                               and not (name == "finalize"
                                                        and device_state.get("inference_confirmed", False)
                                                        and not pending_completion)))

        admitted = begin
        wall_admitted = None
        def handle_error(error):
            nonlocal handled_error
            handled_error = True
            finished = time.perf_counter()
            timings[name] = {
                "wait_seconds": admitted - begin,
                "run_seconds": finished - admitted,
                "failed": True,
            }
            if evidence:
                timings[name].update(started_unix=wall_begin,
                                     admitted_unix=wall_admitted,
                                     finished_unix=time.time())
            known_post_infer_finalize = (name == "finalize"
                                         and device_state is not None
                                         and device_state.get("inference_confirmed", False)
                                         and not pending_completion)
            unknown = (getattr(error, "outcome_unknown", False)
                       or (resource == "gpu" and dispatched and not confirmed
                           and not known_post_infer_finalize))
            if unknown:
                with status_lock:
                    status["state"] = "quarantined"
                if controller is not None:
                    controller.quarantine()
                from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

                if not getattr(error, "outcome_unknown", False):
                    original_error = error
                    error = RequestOutcomeUnknown(
                        f"{backend} {name} device completion is unverified "
                        f"({type(error).__name__}: {error}); not replayed"
                    )
                    error.__cause__ = original_error
            elif acquired_lease is not None:
                # Finish known failures while the broker context is still
                # open; __exit__ must never mistake them for an unsafe abort.
                acquired_lease.finish(error=error)
            record_state()
            if unknown and device_state is not None:
                device_state["uncertain"] = True
            raise error

        try:
            with lease(resource, name, shape, profile_active, concurrency_allowed,
                       reservation=reservation,
                       host_reserved=host_reserved,
                       evaluator_inference=strict and (name == "infer" or infer.host_prepare is not None)):
                active_lease = _ACTIVE_DEVICE_LEASE.get() if resource == "gpu" else None
                acquired_lease = active_lease[1] if active_lease is not None else None
                admitted = time.perf_counter()
                wall_admitted = time.time() if evidence else None
                attempted = True
                record_state()
                try:
                    with status_lock:
                        if resource == "gpu" and status["state"] == "quarantined":
                            raise EvaluatorRequestCancelled("Kernel is quarantined; device stage was not executed")
                    completed = (span("evaluator.infer_completed", resource=resource)
                                 if strict and name == "infer" else nullcontext())
                    with completed:
                        stage_name = (("evaluator.infer_host" if name == "infer" else
                                       "evaluator." + name) if strict else "model." + name + "_host")
                        with span(stage_name, resource=resource, stage=name):
                            dispatched = resource == "gpu"
                            record_state()
                            result = function(value)
                        from astrolabe.evaluators.inference_pipeline import Pending
                        pending_completion = isinstance(result, Pending)
                        if strict:
                            with span("evaluator.completion_wait", resource=resource, stage=name):
                                result = _complete_native(result)
                                if endpoint is not None and resource == "gpu":
                                    # Never infer completion from a host return or a Pending
                                    # callback. This daemon owns the only visible device.
                                    import torch
                                    result = _endpoint_host_result(result)
                                    torch.cuda.synchronize(torch_device)
                        elif resource == "gpu":
                            with span("model.completion_wait", resource=resource, stage=name):
                                result = _complete_device(result)
                        confirmed = True
                        if name == "infer" and device_state is not None:
                            device_state["inference_confirmed"] = True
                        record_state()
                        if postprocess is not None:
                            result = postprocess(result)
                        if not strict and resource == "gpu":
                            event("model.stage_completed", resource=resource, stage=name)
                    record_state()
                except BaseException as error:
                    handle_error(error)
        except BaseException as error:
            if handled_error or bool(getattr(acquired_lease, "finish_unconfirmed", False)):
                raise
            handle_error(error)
        timings[name] = {
            "wait_seconds": admitted - begin,
            "run_seconds": time.perf_counter() - admitted,
        }
        if endpoint is not None and resource == "gpu":
            timings[name].update(completion="torch.cuda.synchronize", device=acquired_lease.device,
                                 lease_token=acquired_lease.token)
        if evidence:
            timings[name].update(started_unix=wall_begin, admitted_unix=wall_admitted,
                                 finished_unix=time.time())
        return result

    @contextmanager
    def evaluator_memory(payload, timings, shape, profile_active, needs_gpu):
        # CPU feature preparation must not wait for a GPU-memory reservation.
        # Its host envelope stays charged until native finalization, including
        # the time spent waiting for device capacity. No memory is double charged.
        separate_host = infer.host_prepare is not None
        host_prepare = separate_host or (needs_gpu and infer.prepare_resource == "cpu")
        broker_host_reserved = bool(getattr(payload, "host_capacity_reserved", False))
        needs_host_capacity = host_prepare or (not needs_gpu and not broker_host_reserved)
        with ExitStack() as host_leases:
            host_reservation = (host_leases.enter_context(
                lease("cpu", "evaluation_host_memory", shape, profile_active,
                      capacity_only=True, host_reserved=broker_host_reserved,
                      ram_bytes_override=_estimated_host_bytes(payload)))
                if needs_host_capacity else None)
            host_req = getattr(host_reservation, "request", None)
            admitted_host_bytes = (host_req.get("ram_bytes", 0)
                                   if isinstance(host_req, Mapping) else 0)
            prepared = payload
            if separate_host or host_prepare:
                prepared = run_stage(
                    "host_prepare" if separate_host else "prepare", "cpu",
                    infer.host_prepare if separate_host else infer.prepare,
                    payload, timings, shape, profile_active,
                    reservation=host_reservation, strict=True,
                )
                retained_value = (prepared.get("value", prepared)
                                  if isinstance(prepared, Mapping) else prepared)
                retained_host_bytes = _estimated_host_bytes((payload, retained_value))
                # Do not let this temporary alias pin device arrays after the
                # AF3 materializer removes them from the shared prepared item.
                del retained_value
                extra_host_bytes = max(0, retained_host_bytes - admitted_host_bytes)
                if extra_host_bytes and host_reservation is not None and not broker_host_reserved:
                    # Grow only after observing native host features, and fail
                    # fast rather than waiting while holding the base lease.
                    host_leases.enter_context(lease(
                        "cpu", "evaluation_host_memory", shape, profile_active,
                        capacity_only=True, ram_bytes_override=extra_host_bytes, timeout=0,
                    ))
            capacity = (lease("gpu", "evaluation_memory", shape, profile_active,
                              capacity_only=True,
                              host_reserved=host_prepare or broker_host_reserved)
                        if needs_gpu else nullcontext(None))
            with capacity as reservation:
                yield reservation, host_reservation, host_prepare, prepared

    def run_evaluator(payload, timings, shape, profile_active, concurrency_allowed=False,
                      rng_receipt=None):
        """Host preparation precedes device capacity; native order is unchanged."""
        resource = infer.resource(payload) if callable(infer.resource) else infer.resource
        if resource not in {"cpu", "gpu"}:
            raise ValueError(f"Unknown evaluator inference resource {resource!r}")
        host_only_request = (infer.host_prepare is not None
                            and isinstance(payload, Mapping)
                            and payload.get("operation") == "extract_structures")
        needs_gpu = (resource == "gpu"
                     or (not host_only_request and infer.finalize_resource == "gpu")
                     or (infer.host_prepare is None and infer.prepare_resource == "gpu"))
        device_chain = infer.host_prepare is not None and needs_gpu
        broker_host_reserved = bool(getattr(payload, "host_capacity_reserved", False))
        with evaluator_memory(payload, timings, shape, profile_active, needs_gpu) as memory:
            reservation, host_reservation, host_prepare, value = memory
            device_state = {"uncertain": False}

            def stage(name, kind, function, value, postprocess=None):
                value = run_stage(name, kind, function, value, timings, shape,
                                  profile_active, concurrency_allowed=concurrency_allowed,
                                  reservation=(host_reservation if host_reservation is not None
                                               and kind == "cpu"
                                               else reservation), strict=True,
                                  device_state=device_state,
                                  host_reserved=broker_host_reserved,
                                  postprocess=postprocess)
                return value

            host_only = (infer.host_prepare is not None and isinstance(value, Mapping)
                         and "extract" in value)
            if host_only:
                value = stage("finalize", "cpu", infer.finalize, value)
                if infer.host_finalize is not None:
                    value = stage("host_finalize", "cpu", infer.host_finalize, value)
                return value

            try:
                if not device_chain and (infer.host_prepare is not None or not host_prepare):
                    value = stage("prepare", infer.prepare_resource, infer.prepare, value)
                # The local infer slot covers complete native completion only.
                # Capacity and raw outputs remain live until finalize below.
                gate = (controller.inference_slot() if controller is not None and resource == "gpu"
                        else device_limit if needs_gpu else nullcontext())
                entered_device_slot = False
                finalized_inside_device_slot = False
                materialized_for_host_finalize = False
                try:
                    # Only native inference consumes default generators. The
                    # same kernel lock owns all its requests, not CPU prepare
                    # or collect. AF3 instead retains its admitted controller.
                    rng_guard = _KERNEL_RANDOM_LOCK if rng_receipt is not None else nullcontext()
                    waiting = time.perf_counter()
                    with rng_guard:
                        acquired = time.perf_counter()
                        rng_scope = (_kernel_random_scope(rng_receipt["before"], torch_device)
                                     if rng_receipt is not None else nullcontext())
                        with rng_scope:
                            try:
                                with status_lock:
                                    if status["state"] == "quarantined":
                                        raise EvaluatorRequestCancelled("Kernel is quarantined; inference was not executed")
                                with gate:
                                    entered_device_slot = True
                                    if device_chain:
                                        value = stage("prepare", infer.prepare_resource, infer.prepare, value)
                                    value = stage("infer", resource, infer.execute, value)
                                    if device_chain:
                                        value = stage(
                                            "finalize", infer.finalize_resource,
                                            infer.finalize, value, postprocess=host_result)
                                        if infer.host_finalize is not None:
                                            materialized_for_host_finalize = True
                                        else:
                                            finalized_inside_device_slot = True
                            finally:
                                if rng_receipt is not None:
                                    rng_receipt["after"] = capture_random_state()
                        if rng_receipt is not None:
                            timings["rng_owner"] = {
                                "wait_seconds": acquired - waiting,
                                "run_seconds": time.perf_counter() - acquired,
                            }
                except RuntimeError as error:
                    if controller is not None and controller._stop.is_set() and not entered_device_slot:
                        raise EvaluatorRequestCancelled(
                            "Evaluator device-stage request cancelled during owner shutdown"
                        ) from error
                    raise
                # Inference has ended; raw tensors and capacity remain live
                # through native reduction, transfer, decoding and I/O.
                if finalized_inside_device_slot:
                    return value
                if materialized_for_host_finalize:
                    # AF3's materializer has returned host arrays and dropped
                    # device outputs. Release device capacity before bounded
                    # CPU extraction; host RAM remains reserved by the outer
                    # evaluation_memory context.
                    if reservation is not None:
                        reservation.finish()
                    return stage("host_finalize", "cpu", infer.host_finalize, value)
                value = stage(
                    "finalize", infer.finalize_resource,
                    infer.finalize, value, postprocess=host_result)
                if infer.host_finalize is not None:
                    return stage("host_finalize", "cpu", infer.host_finalize, value)
                return value
            except BaseException as error:
                if (reservation is not None and not device_state["uncertain"]
                        and not bool(getattr(reservation, "finish_unconfirmed", False))):
                    reservation.finish(error=error)
                raise

    def serial_handle(request):
        operation = request.get("operation")
        if operation == "describe":
            return {"ok": True, "metadata": describe(),
                    "random_state": initialized_state}
        if operation != "infer":
            raise ValueError(f"Unknown kernel operation {operation!r}")
        if status["state"] == "quarantined":
            raise EvaluatorRequestCancelled("Kernel is quarantined; request was not executed; rebuild its owner")
        timings = {}
        status["state"] = "busy"
        status["requests"] += 1
        try:
            shape = resource_shape(request["payload"])
        except (TypeError, ValueError, OSError):
            # Unclassified payloads retain the original scientific path, with
            # unknown memory and no concurrency certification.
            shape = "unclassified"
        profile_active = not profile or shape in profile.get("shapes", ())
        # A reused owner keeps its certified upper bound. An individual
        # trajectory may only narrow concurrency, never widen that evidence.
        request_serial = request.get("concurrency_certified") is False
        try:
            with _kernel_random_scope(request["random_state"], torch_device):
                payload = request["payload"]
                if isinstance(infer, EvaluatorStages):
                    result = run_evaluator(
                        payload, timings, shape, profile_active,
                        concurrency_allowed=(backend == "alphafold3" and not request_serial
                                             and profile.get("qualification") is True
                                             and profile.get("af3_paired_trial") is True),
                    )
                elif isinstance(infer, KernelStages):
                    resource = (infer.resource(payload) if callable(infer.resource)
                                else infer.resource)
                    if resource not in {"cpu", "gpu"}:
                        raise ValueError(f"Unknown kernel resource {resource!r}")
                    value = run_stage("prepare", "cpu", infer.prepare, payload,
                                      timings, shape, profile_active)
                    value = run_stage("execute", resource, infer.execute, value,
                                      timings, shape, profile_active,
                                      concurrency_allowed=not request_serial)
                    result = run_stage("finalize", "cpu", infer.finalize, value,
                                       timings, shape, profile_active)
                    result = host_result(result)
                else:
                    result = run_stage("execute", "cpu" if cpu_only else "gpu",
                                       infer, payload, timings, shape, profile_active,
                                       concurrency_allowed=not request_serial)
                    result = host_result(result)
            response = {"ok": True, "result": result}
        except Exception as error:
            status["failures"] += 1
            if ("outofmemory" in type(error).__name__.lower()
                    or "out of memory" in str(error).lower()):
                status["state"] = "quarantined"
            traceback.print_exc(file=sys.stderr)
            from astrolabe.runtime.model_daemon import request_failure
            runtime_request_id = request.get("runtime_request_id")
            payload_obj = request.get("payload")
            payload_map = payload_obj if isinstance(payload_obj, Mapping) else {}
            response = request_failure(
                error, request_id=runtime_request_id,
                runtime_request_id=runtime_request_id,
                runtime_timings=timings,
                identity=payload_map.get("identity"),
                evaluation_request_id=payload_map.get("evaluation_request_id"),
                input_identity=payload_map.get("input_identity"),
                seed=payload_map.get("rng_seed"))
        finally:
            if status["state"] != "quarantined":
                status["state"] = "ready"
            refresh_lifecycle()
        response["random_state"] = capture_random_state()
        response["runtime"] = {"request_id": request.get("runtime_request_id"),
                               "model_id": model_id, "timings": timings,
                               "shape": shape, "profile_matched": profile_active,
                               "lifecycle": dict(status)}
        return response

    def pipelined_handle(request):
        """Prepare the next request while the current request owns native RNG.

        The executor returns host materialized values before releasing its
        device lease, so finalization/transport never hide unaccounted GPU work.
        The returned RNG receipt is captured inside its request's critical
        section; another request cannot replace it before response delivery.
        """
        nonlocal active_requests
        timings = {}
        state = request["random_state"]
        rng_receipt = {"before": state}
        shape = "unclassified"
        profile_active = False
        with status_lock:
            if status["state"] == "quarantined":
                raise EvaluatorRequestCancelled("Kernel is quarantined; request was not executed; rebuild its owner")
            active_requests += 1
            status["active_requests"] = active_requests
            status["peak_active_requests"] = max(status["peak_active_requests"], active_requests)
            status["requests"] += 1
            status["state"] = "busy"
        try:
            try:
                shape = resource_shape(request["payload"])
            except (TypeError, ValueError, OSError):
                pass
            profile_active = not profile or shape in profile.get("shapes", ())
            payload = request["payload"]
            if isinstance(infer, EvaluatorStages):
                result = run_evaluator(
                    payload, timings, shape, profile_active,
                    concurrency_allowed=False, rng_receipt=rng_receipt,
                )
            else:
                resource = infer.resource(payload) if callable(infer.resource) else infer.resource
                if resource not in {"cpu", "gpu"}:
                    raise ValueError(f"Unknown kernel resource {resource!r}")
                value = run_stage("prepare", "cpu", infer.prepare, payload,
                                  timings, shape, profile_active)
                waiting = time.perf_counter()
                with _KERNEL_RANDOM_LOCK:
                    acquired = time.perf_counter()
                    timings["rng_owner"] = {"wait_seconds": acquired - waiting,
                                            "run_seconds": 0.0}
                    with status_lock:
                        if status["state"] == "quarantined":
                            raise EvaluatorRequestCancelled("Kernel is quarantined; device stage was not executed")
                    with _kernel_random_scope(state, torch_device):
                        try:
                            value = run_stage(
                                "execute", resource, infer.execute, value,
                                timings, shape, profile_active,
                                concurrency_allowed=False,
                            )
                            # Generic conversion remains in the RNG section;
                            # strict EvaluatorStages finalize after infer ends.
                            value = host_result(value)
                        except Exception as error:
                            if (resource == "gpu"
                                    or "outofmemory" in type(error).__name__.lower()
                                    or "out of memory" in str(error).lower()):
                                with status_lock:
                                    status["state"] = "quarantined"
                            raise
                        finally:
                            state = capture_random_state()
                    timings["rng_owner"]["run_seconds"] = time.perf_counter() - acquired
                result = run_stage("finalize", "cpu", infer.finalize, value,
                                   timings, shape, profile_active)
            response = {"ok": True, "result": host_result(result)}
        except Exception as error:
            with status_lock:
                status["failures"] += 1
                if ("outofmemory" in type(error).__name__.lower()
                        or "out of memory" in str(error).lower()):
                    status["state"] = "quarantined"
            traceback.print_exc(file=sys.stderr)
            from astrolabe.runtime.model_daemon import request_failure
            runtime_request_id = request.get("runtime_request_id")
            payload_obj = request.get("payload")
            payload_map = payload_obj if isinstance(payload_obj, Mapping) else {}
            response = request_failure(
                error, request_id=runtime_request_id,
                runtime_request_id=runtime_request_id,
                runtime_timings=timings,
                identity=payload_map.get("identity"),
                evaluation_request_id=payload_map.get("evaluation_request_id"),
                input_identity=payload_map.get("input_identity"),
                seed=payload_map.get("rng_seed"))
        finally:
            with status_lock:
                active_requests -= 1
                status["active_requests"] = active_requests
                if status["state"] != "quarantined":
                    status["state"] = "busy" if active_requests else "ready"
                refresh_lifecycle()
        response["random_state"] = rng_receipt.get("after", state)
        with status_lock:
            snapshot = dict(status)
        response["runtime"] = {
            "request_id": request.get("runtime_request_id"), "model_id": model_id,
            "timings": timings, "shape": shape, "profile_matched": profile_active,
            "lifecycle": snapshot,
        }
        return response

    def request_local_handle(request):
        """Explicit-key CPU/AF3 stages bypass global default-generator mutation."""
        nonlocal active_requests
        timings = {}
        shape = "unclassified"
        profile_active = False
        if endpoint is not None:
            payload = request["payload"]
            if not isinstance(payload, Mapping) or type(payload.get("rng_seed")) is not int:
                raise ValueError("Private CUDA endpoint requires an explicit integer rng_seed")
        with status_lock:
            if status["state"] == "quarantined":
                raise EvaluatorRequestCancelled("Kernel is quarantined; request was not executed; rebuild its owner")
            active_requests += 1
            status.update(state="busy", active_requests=active_requests,
                          peak_active_requests=max(status["peak_active_requests"], active_requests),
                          requests=status["requests"] + 1)
        try:
            try:
                shape = resource_shape(request["payload"])
            except (TypeError, ValueError, OSError):
                pass
            profile_active = not profile or shape in profile.get("shapes", ())
            result = run_evaluator(request["payload"], timings, shape, profile_active,
                                   concurrency_allowed=request.get("concurrency_certified") is not False)
            response = {"ok": True, "result": result}
        except Exception as error:
            with status_lock:
                status["failures"] += 1
                uncertain = bool(getattr(error, "outcome_unknown", False))
                if uncertain:
                    status.update(state="quarantined",
                                  quarantine_reason="inference_outcome_unknown",
                                  quarantine_error_type=type(error).__name__,
                                  quarantine_phase=None)
            if controller is not None and uncertain:
                controller.quarantine()
            traceback.print_exc(file=sys.stderr)
            from astrolabe.runtime.model_daemon import request_failure
            runtime_request_id = request.get("runtime_request_id")
            payload_obj = request.get("payload")
            payload_map = payload_obj if isinstance(payload_obj, Mapping) else {}
            response = request_failure(
                error, request_id=runtime_request_id,
                runtime_request_id=runtime_request_id,
                runtime_timings=timings,
                identity=payload_map.get("identity"),
                evaluation_request_id=payload_map.get("evaluation_request_id"),
                input_identity=payload_map.get("input_identity"),
                seed=payload_map.get("rng_seed"))
        finally:
            with status_lock:
                active_requests -= 1
                status["active_requests"] = active_requests
                if status["state"] != "quarantined":
                    status["state"] = "busy" if active_requests else "ready"
                refresh_lifecycle()
                snapshot = dict(status)
            if controller is not None:
                snapshot["device_execution_slots"] = controller.snapshot()["limit"]
        # Explicit JAX keys advance no Python/NumPy/Torch default generators.
        response["random_state"] = request["random_state"]
        response["runtime"] = {
            "request_id": request.get("runtime_request_id"), "model_id": model_id,
            "timings": timings, "shape": shape, "profile_matched": profile_active,
            "lifecycle": snapshot,
        }
        return response

    def adaptive_control(*, enabled, reset=False):
        if controller is None:
            raise RuntimeError("adaptive_control requires an explicitly enabled AF3 owner")
        with status_lock:
            if active_requests:
                raise RuntimeError("adaptive_control requires all evaluator stages to drain")
            result = controller.control(enabled=enabled, reset=reset)
            status["device_execution_slots"] = result["limit"]
            return result

    def handle(request):
        if request.get("operation") == "describe":
            return {"ok": True, "metadata": describe(), "random_state": initialized_state}
        if request.get("operation") != "infer":
            raise ValueError(f"Unknown kernel operation {request.get('operation')!r}")
        expected_model = request.get("expected_model_id")
        if expected_model is not None and expected_model != model_id:
            raise ValueError("Attached resident model changed; request was not executed")
        if request_local_rng:
            return request_local_handle(request)
        if pipeline_slots > 1:
            with pipeline_limit:
                return pipelined_handle(request)
        with _KERNEL_RANDOM_LOCK:
            return serial_handle(request)

    handle.max_concurrency = controller.settings.max_concurrency if controller is not None else 1
    handle.request_workers = status["request_queue_workers"]
    handle.request_queue_certified = status["request_queue_certified"]
    handle.request_local_rng = bool(request_local_rng)
    handle.adaptive_control = adaptive_control
    handle.describe_snapshot = describe
    handle.close = controller.close if controller is not None else lambda: None
    if controller is not None:
        controller.start()
    return handle


def _resident_model_entry(spec, identity):
    """Resolve an explicit registry entry; never authorize a replacement load."""
    registry_path = os.environ.get("ASTROLABE_RESIDENT_MODEL_REGISTRY")
    if registry_path is None:
        return None
    if not registry_path:
        raise ValueError("Resident model registry path must be nonempty")
    with Path(registry_path).expanduser().open(encoding="utf-8") as handle:
        registry = json.load(handle)
    if (not isinstance(registry, dict)
            or registry.get("schema") != "astrolabe.resident-model-registry/v1"):
        raise ValueError("Invalid resident model registry schema")
    broker = os.environ.get("ASTROLABE_RESOURCE_SOCKET")
    broker = str(Path(broker).expanduser().resolve()) if broker else None
    if "broker_socket" not in registry or registry["broker_socket"] != broker:
        raise ValueError("Resident model registry broker_socket does not match current broker")
    models = registry.get("models")
    if not isinstance(models, dict) or identity not in models:
        raise ValueError(f"Resident model registry has no exact identity: {identity}")
    entry = models[identity]
    if not isinstance(entry, dict) or entry.get("backend") != spec.backend:
        raise ValueError("Resident model registry backend does not match selected model")
    return entry, broker


def _endpoint_path(endpoint):
    if not isinstance(endpoint, str) or not endpoint or not Path(endpoint).is_absolute():
        raise ValueError("Resident model registry socket must be an absolute private socket path")
    return Path(endpoint).resolve()


def _resident_model_endpoint(spec, identity, socket_path):
    selected = _resident_model_entry(spec, identity)
    if selected is None:
        return None
    entry, broker = selected
    if "endpoints" in entry:
        raise ValueError("A resident endpoint list requires matching workers_per_gpu > 1")
    endpoint = _endpoint_path(entry.get("socket"))
    if socket_path is not None and Path(socket_path).expanduser().resolve() != endpoint:
        raise ValueError("Explicit socket_path conflicts with resident model registry socket")
    return endpoint, broker


def _require_shareable_pool_slot(lifecycle, broker):
    if lifecycle.get("request_local_rng") is not True:
        raise ValueError("Shared resident pools require request_local_rng=True on every owner")
    endpoint = lifecycle.get("private_cuda_endpoint")
    if broker and isinstance(endpoint, Mapping) and endpoint.get("protocol") == _CUDA_ENDPOINT_PROTOCOL:
        from astrolabe.runtime.admission import ResourceClient, GPU_ADMISSION_WAIT_ENV

        if os.environ.get(GPU_ADMISSION_WAIT_ENV) != "no-wait":
            raise ValueError("Attaching a private CUDA endpoint requires no-wait admission")
        client = ResourceClient(broker)
        if (endpoint.get("broker_socket") != str(Path(broker).resolve())
                or endpoint.get("device") != client.resolve_device("cuda:0")):
            raise ValueError("Private CUDA endpoint broker or physical GPU mismatch")
        records = [record for record in client.snapshot()["models"]
                   if record["model_id"] == lifecycle["model_id"]]
        if (len(records) != 1 or records[0]["pid"] != lifecycle["pid"]
                or records[0]["worker_epoch"] != lifecycle["epoch"]
                or records[0]["process_epoch"] != _process_epoch(lifecycle["pid"])
                or records[0]["device"] != endpoint["device"] or records[0]["unknown"]
                or not records[0]["resident_bytes"]):
            raise ValueError("Private CUDA endpoint lacks its live physical residency registration")
        return
    if endpoint is not None:
        raise ValueError("Private CUDA endpoint requires its original live broker")
    from astrolabe.runtime.evaluation import require_private_evaluator_owner
    require_private_evaluator_owner(True, broker=broker)
    if lifecycle.get("device") != "cpu" or lifecycle.get("cpu_only_stages") is not True:
        raise ValueError("Shared GPU endpoints require qualified physical device admission")


def _resident_pool_endpoints(spec, identity, workers):
    """A v1 multi-slot entry pins each socket to one live model incarnation."""
    entry, broker = _resident_model_entry(spec, identity)
    records = entry.get("endpoints")
    if broker and entry.get("protocol") != _CUDA_ENDPOINT_PROTOCOL:
        from astrolabe.runtime.evaluation import require_private_evaluator_owner
        require_private_evaluator_owner(True, broker=broker)
    if not broker and "protocol" in entry:
        raise ValueError("Private CUDA endpoint registry requires its owning resource broker")
    if "socket" in entry or not isinstance(records, list) or len(records) != workers:
        raise ValueError("Resident registry requires exactly workers_per_gpu distinct endpoints")
    slots = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Resident endpoint must declare socket, pid and model_id")
        path = _endpoint_path(record.get("socket"))
        pid, model_id = record.get("pid"), record.get("model_id")
        if type(pid) is not int or pid <= 0 or not isinstance(model_id, str) or not model_id:
            raise ValueError("Resident endpoint requires a positive pid and nonempty model_id")
        slots.append((path, pid, model_id))
    if any(len(set(column)) != workers for column in zip(*slots)):
        raise ValueError("Resident pool sockets, PIDs and model IDs must each be distinct")
    return slots, broker


def _shared_model_metadata(metadata, owner, spec, identity, broker):
    """Bind describe to this broker's existing ledger without registering anew."""
    lifecycle = metadata.get("runtime_lifecycle", {})
    if (not isinstance(lifecycle, Mapping)
            or lifecycle.get("identity") != identity
            or lifecycle.get("backend") != spec.backend
            or lifecycle.get("pid") != owner.pid
            or not lifecycle.get("model_id")):
        raise ValueError("Shared model describe does not match the attached owner identity/backend/PID")
    lifecycle = dict(lifecycle)
    resources = {"broker_socket": broker}
    metadata = dict(metadata)
    if broker is not None:
        from astrolabe.runtime.admission import ResourceClient

        snapshot = ResourceClient(broker).snapshot()
        records = [record for record in snapshot["models"]
                   if record["model_id"] == lifecycle["model_id"]]
        if len(records) != 1 or records[0]["pid"] != owner.pid:
            raise ValueError("Shared model owner is not registered with the current broker")
        record = records[0]
        device = record["device"]
        if device is not None and device not in snapshot["devices"]:
            raise ValueError("Shared model ledger device is not a physical device of this broker")
        resources.update(record)
        # The consumer's CUDA visibility may differ from the GPU owner's.
        # Preserve physical ledger identity instead of relabeling its cuda:0.
        metadata["device"] = lifecycle["device"] = device if device is not None else "cpu"
    lifecycle["resources"] = resources
    metadata["runtime_lifecycle"] = lifecycle
    return metadata


def seeded_random_state(seed: int) -> dict:
    """Build a private Python, NumPy and loaded Torch stream without advancing the caller."""
    import numpy as np

    algorithm, keys, position, has_gauss, cached = np.random.RandomState(seed).get_state()
    state = {
        "python": random.Random(seed).getstate(),
        "numpy": [algorithm, keys.tolist(), position, has_gauss, cached],
        "torch_seed": seed,
        "cuda_seed": seed,
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        state["torch"] = torch.Generator(device="cpu").manual_seed(seed).get_state().tolist()
    return state


@contextmanager
def independent_initialization(seed: int):
    """Give an explicitly seeded model load a private random stream."""
    token = _INITIALIZATION_RANDOM_STATE.set(seeded_random_state(seed))
    try:
        yield
    finally:
        _INITIALIZATION_RANDOM_STATE.reset(token)


@contextmanager
def model_construction_scope():
    """Roll back even owners created by a constructor that never returned."""
    parent = _RUN_OWNERS.get()
    owners = StartupScope(parent=parent)
    token = _RUN_OWNERS.set(owners)
    try:
        yield owners
    except BaseException as error:
        owners.cancel()
        if not owners.cleanup_report.complete:
            owners.retain_errors(error)
        raise
    else:
        if parent is not None:
            try:
                for owner in owners.owners:
                    parent.add(owner, source=owners)
            except BaseException as error:
                # A parent may drain while construction is finishing. Retain
                # and clean every local owner, not only the first transfer.
                owners.cancel()
                if not owners.cleanup_report.complete:
                    owners.retain_errors(error)
                raise
    finally:
        _RUN_OWNERS.reset(token)


class EvaluatorRequestQueue:
    """Bound host request workers and retain ordered, identity-bound receipts.

    Requests are executed exactly once. The evaluator kernel owns the separate
    device admission limit; queued CPU preparation/finalization can use the
    additional host worker without widening that device limit.
    """

    _owners: dict[tuple[str, str], tuple["EvaluatorRequestQueue", int]] = {}
    _owners_lock = threading.RLock()

    @classmethod
    def acquire_owner(cls, *, socket_path, model_id, **settings):
        """One host handoff queue per actual resident in this caller process.

        Across caller processes the daemon's single bounded transport queue and
        kernel infer gate remain authoritative; this is not device admission.
        """
        if not model_id:
            raise ValueError("Evaluator queue requires the actual resident model identity")
        key = (str(Path(socket_path).resolve()), model_id)
        with cls._owners_lock:
            existing = cls._owners.get(key)
            if existing is None:
                queue = cls(**settings)
                cls._owners[key] = (queue, 1)
            else:
                queue, users = existing
                if (queue.max_pending != settings["max_pending"]
                        or queue.workers != settings["workers"]
                        or queue.device != settings["device"]):
                    raise ValueError("Attached Evaluator queue settings differ from its resident owner")
                cls._owners[key] = (queue, users + 1)
        return key, queue

    @classmethod
    def release_owner(cls, key):
        with cls._owners_lock:
            queue, users = cls._owners[key]
            if users > 1:
                cls._owners[key] = (queue, users - 1)
            else:
                # Finish draining before allowing a replacement host queue.
                try:
                    queue.shutdown()
                finally:
                    del cls._owners[key]

    def __init__(self, *, max_pending: int, workers: int = 1,
                 concurrency_certified: bool = False, device: str | None = None):
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("Evaluator queue capacity must be a positive integer")
        if type(workers) is not int or not 1 <= workers <= max_pending:
            raise ValueError("Evaluator request workers must fit the bounded queue")
        if type(concurrency_certified) is not bool:
            raise TypeError("Evaluator queue concurrency certification must be boolean")
        if workers > 1 and not concurrency_certified:
            raise ValueError("More than one evaluator request worker requires explicit admission")
        self.max_pending = max_pending
        self.workers = workers
        self.device = device or "unknown"
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="evaluator-request",
        )
        self._capacity = threading.BoundedSemaphore(max_pending)
        self._lock = threading.RLock()
        self._closed = False
        self._entries: list[dict[str, Any]] = []
        self._by_request: dict[str, dict[str, Any]] = {}
        self._next_sequence = 0

    def submit(self, receipt, operation: Callable[[], Any], *, dispatch=None,
               started: threading.Event | None = None) -> Future:
        from astrolabe.evaluators.contract import EvaluationDispatchReceipt

        if not isinstance(receipt, EvaluationDispatchReceipt):
            raise TypeError("Evaluator requests require a typed identity receipt")
        if not callable(operation):
            raise TypeError("Evaluator queue operation must be callable")
        while not self._capacity.acquire(timeout=0.1):
            with self._lock:
                if self._closed:
                    raise RuntimeError("Evaluator request queue is shutting down")
        with self._lock:
            if self._closed:
                self._capacity.release()
                raise RuntimeError("Evaluator request queue is shutting down")
            if (receipt.request_id in self._by_request
                    or any(entry["request_id"] == receipt.request_id
                           for entry in self._entries)):
                self._capacity.release()
                raise ValueError(f"Duplicate evaluator request identity: {receipt.request_id}")
            entry = {
                "sequence": self._next_sequence,
                "request_id": receipt.request_id,
                "evaluation_request_id": receipt.evaluation_request_id,
                "seed": receipt.seed,
                "input_identity": receipt.input_identity,
                "device": self.device,
                "status": "queued",
                "error": None,
                "daemon_sequence": None,
                "outcome_unknown": False,
                "dispatch_recorded": False,
            }
            self._next_sequence += 1
            self._entries.append(entry)
            self._by_request[receipt.request_id] = entry
        execution_context = copy_context()

        def record_dispatch() -> None:
            if dispatch is None:
                return
            from astrolabe.evaluators.contract import EvaluationDispatchReceipt

            with self._lock:
                if entry["dispatch_recorded"]:
                    return
                entry["dispatch_recorded"] = True
                completed = EvaluationDispatchReceipt(
                    request_id=entry["request_id"],
                    evaluation_request_id=entry["evaluation_request_id"],
                    sequence=receipt.sequence, seed=entry["seed"],
                    input_identity=entry["input_identity"],
                    status=entry["status"], error=entry["error"],
                    daemon_sequence=entry["daemon_sequence"],
                    outcome_unknown=entry["outcome_unknown"],
                    cancelled=entry["status"] == "cancelled",
                )
            dispatch.record(completed)

        def run():
            if started is not None:
                # The caller's queue-wait span ends the moment a request worker
                # actually begins executing this queued request.
                started.set()
            with self._lock:
                entry["status"] = "running"

            def execute():
                token = _EVALUATOR_QUEUE_ITEM.set(entry)
                try:
                    return operation()
                finally:
                    _EVALUATOR_QUEUE_ITEM.reset(token)

            try:
                result = execution_context.run(execute)
            except BaseException as error:
                with self._lock:
                    entry["outcome_unknown"] = bool(
                        getattr(error, "outcome_unknown", False)
                    )
                    entry["status"] = (
                        "unknown" if entry["outcome_unknown"] else
                        "cancelled" if getattr(error, "cancelled", False) else
                        "failed"
                    )
                    entry["error"] = f"{type(error).__name__}: {error}"
                record_dispatch()
                raise
            else:
                with self._lock:
                    entry["status"] = "completed"
                record_dispatch()
                return result

        try:
            future = self._executor.submit(run)
        except BaseException:
            if started is not None:
                started.set()
            with self._lock:
                entry["status"] = "cancelled"
                entry["error"] = "request was not dispatched"
                self._by_request.pop(receipt.request_id, None)
            self._capacity.release()
            record_dispatch()
            raise
        with self._lock:
            entry["future"] = future

        def release_capacity(done: Future) -> None:
            if done.cancelled():
                with self._lock:
                    entry["status"] = "cancelled"
                    entry["error"] = "request was not dispatched before shutdown"
            self._capacity.release()
            if done.cancelled():
                record_dispatch()
            with self._lock:
                entry.pop("future", None)
                self._by_request.pop(entry["request_id"], None)

        def unblock_started(done: Future) -> None:
            # A request cancelled/failed before its worker starts must still
            # release the caller blocked in ``started.wait()``.
            if started is not None:
                started.set()

        future.add_done_callback(unblock_started)
        future.add_done_callback(release_capacity)
        return future

    def call(self, receipt, operation: Callable[[], Any], *, dispatch=None) -> Any:
        started = threading.Event()
        future = self.submit(receipt, operation, dispatch=dispatch, started=started)
        with stage_span("evaluator", "queue_wait", alias=self.device):
            started.wait()
        return future.result()

    def record_daemon_sequence(self, request_id: str, sequence: int | None) -> None:
        with self._lock:
            entry = self._by_request.get(request_id)
            if entry is not None:
                entry["daemon_sequence"] = sequence

    @property
    def receipts(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            internal = {"future", "dispatch_recorded"}
            return tuple(
                {key: value for key, value in entry.items() if key not in internal}
                for entry in self._entries
            )

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = tuple(
                entry["future"] for entry in self._entries
                if entry.get("future") is not None and entry["status"] == "queued"
            )
        for future in pending:
            future.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)


def _resident_registry_multi_endpoint_enabled() -> bool:
    """Whether an explicit multi-endpoint resident registry is configured."""
    raw = os.environ.get(_MULTI_ENDPOINT_REGISTRY_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


class NativeModelClient:
    """One typed backend kernel behind a private resident model owner.

    ``poolable=False`` bypasses local pooling and automatic resident-registry
    attachment. Without an explicit socket_path it always owns a private daemon,
    even in trajectory mode, so normal shutdown releases it before replacement.
    Explicit socket attachment is still honored; the default True is unchanged.
    """
    def __init__(self, backend, factory, settings, *, python_bin=None, cwd=None,
                 env=None, request_timeout=None,
                 max_frame_bytes=DEFAULT_MODEL_FRAME_BYTES, socket_path=None,
                 startup_timeout=300, shutdown_timeout=30, max_pending=4,
                 provider=None, resource_profile=None, direct_payload=False,
                 poolable=True, explicit_seed_only=False,
                 workers_per_gpu: int | None = None,
                 vram_budget_mb: float | None = None,
                 per_worker_vram_mb: float | None = None):
        self._pool = None
        self._shutdown_lock = threading.Lock()
        self._cleanup_complete = False
        self._resident_model_id = None
        self._resident_calls = 0
        self._resident_cv = threading.Condition()
        self._pool_children: tuple[NativeModelClient, ...] = ()
        self.last_pool_telemetry: dict[str, Any] | None = None
        # Call-scoped receipts live in thread-local storage; the plain attribute
        # remains as a safely locked fallback for callers in other threads.
        self._receipt_local = threading.local()
        self._fallback_runtime_receipt: dict[str, Any] | None = None
        resolved_workers = resolve_workers_per_gpu(workers_per_gpu)
        if resolved_workers > 1:
            self._initialize_pooled(
                resolved_workers, backend, factory, settings,
                python_bin=python_bin, cwd=cwd, env=env,
                request_timeout=request_timeout, max_frame_bytes=max_frame_bytes,
                socket_path=socket_path, startup_timeout=startup_timeout,
                shutdown_timeout=shutdown_timeout, max_pending=max_pending,
                provider=provider, resource_profile=resource_profile,
                direct_payload=direct_payload, poolable=poolable,
                explicit_seed_only=explicit_seed_only,
                vram_budget_mb=vram_budget_mb,
                per_worker_vram_mb=per_worker_vram_mb,
            )
            return
        if explicit_seed_only and (direct_payload or poolable):
            raise ValueError("Explicit-seed clients require a private kernel daemon")
        self._transfer_rng = not explicit_seed_only
        independent_state = _INITIALIZATION_RANDOM_STATE.get()
        guard = (_CALLER_RANDOM_LOCK if independent_state is None and not direct_payload and self._transfer_rng
                 else nullcontext())
        with guard:
            self._initialize(
                backend, factory, settings, python_bin=python_bin, cwd=cwd, env=env,
                request_timeout=request_timeout, max_frame_bytes=max_frame_bytes,
                socket_path=socket_path, startup_timeout=startup_timeout,
                shutdown_timeout=shutdown_timeout, max_pending=max_pending,
                provider=provider, resource_profile=resource_profile,
                direct_payload=direct_payload, independent_state=independent_state,
                poolable=poolable,
            )

    @property
    def last_runtime_receipt(self):
        """Runtime receipt for the current call in this thread.

        Pooled slots execute concurrently, so a single shared attribute would
        let one slot observe another slot's receipt. The thread-local value is
        authoritative; the locked fallback preserves the historical attribute
        for callers running on a different thread.
        """
        local = getattr(self._receipt_local, "receipt", _RECEIPT_MISSING)
        if local is not _RECEIPT_MISSING:
            return local
        lock = getattr(self, "_receipt_lock", None)
        if lock is None:
            return self._fallback_runtime_receipt
        with lock:
            return self._fallback_runtime_receipt

    @last_runtime_receipt.setter
    def last_runtime_receipt(self, value):
        self._receipt_local.receipt = value
        lock = getattr(self, "_receipt_lock", None)
        if lock is None:
            self._fallback_runtime_receipt = value
        else:
            with lock:
                self._fallback_runtime_receipt = value

    def _initialize_pooled(self, workers, backend, factory, settings, *, python_bin,
                           cwd, env, request_timeout, max_frame_bytes, socket_path,
                           startup_timeout, shutdown_timeout, max_pending, provider,
                           resource_profile, direct_payload, poolable,
                           explicit_seed_only, vram_budget_mb, per_worker_vram_mb):
        """Route across distinct private daemons or explicitly registered CPU residents."""
        if socket_path is not None:
            # An attached resident endpoint already has one owning process;
            # multiple slots must not silently duplicate its model.
            raise ValueError("workers_per_gpu > 1 requires private per-slot owners")

        # (a) Reject an infeasible VRAM budget before spawning any child.
        resolve_vram_workers(
            int(workers),
            vram_budget_mb=vram_budget_mb,
            per_worker_vram_mb=per_worker_vram_mb,
        )

        slots = None
        if os.environ.get("ASTROLABE_RESIDENT_MODEL_REGISTRY") is not None:
            if not _resident_registry_multi_endpoint_enabled() or not poolable or direct_payload or explicit_seed_only:
                raise ValueError(
                    "ASTROLABE_RESIDENT_MODEL_REGISTRY with workers_per_gpu > 1 requires "
                    "explicit multi-endpoint opt-in and an attachable typed kernel"
                )
            from astrolabe.runtime.model_daemon import DaemonSpec, _prepare_provider_spec, model_identity
            spec = _prepare_provider_spec(DaemonSpec(
                backend=backend, factory=factory, settings=dict(settings),
                python_bin=python_bin or sys.executable, cwd=cwd, env=env,
                max_frame_bytes=max_frame_bytes, provider=provider,
            ))
            identity = model_identity(spec, max_pending=max_pending)
            slots, shared_broker = _resident_pool_endpoints(spec, identity, workers)

        children: list[NativeModelClient] = []
        try:
            for index in range(workers):
                child = NativeModelClient(
                    backend, factory, settings, python_bin=python_bin, cwd=cwd, env=env,
                    request_timeout=request_timeout, max_frame_bytes=max_frame_bytes,
                    socket_path=slots[index][0] if slots else None, startup_timeout=startup_timeout,
                    shutdown_timeout=shutdown_timeout, max_pending=max_pending,
                    provider=provider, resource_profile=resource_profile,
                    direct_payload=direct_payload,
                    # Never let the trajectory-local pool collapse distinct slots.
                    poolable=False,
                    explicit_seed_only=bool(slots) or explicit_seed_only, workers_per_gpu=1,
                )
                children.append(child)
                lifecycle = child.metadata.get("runtime_lifecycle") or {}
                if lifecycle.get("request_local_rng") is not True:
                    raise ValueError("workers_per_gpu > 1 requires request_local_rng=True on every owner")
                if slots:
                    _, pid, model_id = slots[index]
                    child.metadata = _shared_model_metadata(child.metadata, child.owner, spec, identity, shared_broker)
                    if child.pid != pid or lifecycle["model_id"] != model_id or lifecycle.get("state") not in {"ready", "busy"}:
                        raise ValueError("Resident endpoint PID/model_id/state differs from registry or is not ready")
                    _require_shareable_pool_slot(lifecycle, shared_broker)
                    if lifecycle.get("resource_profile") != (child._resource_profile or {}):
                        raise ValueError("Resident resource profile differs from requested profile")
                    child._resident_model_id = model_id
            self._finish_pool(children, workers, backend, vram_budget_mb, per_worker_vram_mb)
        except BaseException as error:
            for child in reversed(children):
                try:
                    child.shutdown()
                except BaseException as cleanup:
                    error.add_note(f"native pool child cleanup failed: {cleanup!r}")
            raise

    def _finish_pool(self, children, workers, backend, vram_budget_mb, per_worker_vram_mb):
        self._pool_children = tuple(children)
        first = children[0]
        self.metadata = first.metadata
        self.owner = first.owner
        self.max_pending = first.max_pending
        self.direct_payload = first.direct_payload
        self._transfer_rng = first._transfer_rng
        self.request_queue = None
        self._request_queue_key = None
        self._request_lock = threading.RLock()
        self._receipt_lock = threading.RLock()
        self._closed = False
        self.last_runtime_receipt = None
        self._resource_profile = first._resource_profile
        self.workers_per_gpu = int(workers)

        def lane(child: NativeModelClient):
            def invoke(payload):
                result = child.request(payload)
                receipt = getattr(child, "last_runtime_receipt", None)
                if receipt is not None:
                    # The copied per-call context carries this sink, so two
                    # slots never overwrite each other's receipt.
                    sink = _CALL_RECEIPT.get()
                    if sink is not None:
                        sink.append(receipt)
                    # Keep the legacy attribute populated for observation.
                    self.last_runtime_receipt = receipt
                return result
            return invoke

        self._pool = GpuEvaluatorPool(
            workers=[lane(child) for child in children],
            workers_per_gpu=int(workers),
            device=str(first.metadata.get("device") or "cuda:0"),
            backend=str(backend),
            identity=str(first.metadata.get("runtime_lifecycle", {}).get("model_id") or backend),
            vram_budget_mb=vram_budget_mb,
            per_worker_vram_mb=per_worker_vram_mb,
        )
        _request_evidence("client_pooled", first.owner, first.metadata,
                          workers_per_gpu=int(workers))

    def _initialize(self, backend, factory, settings, *, python_bin, cwd, env,
                    request_timeout, max_frame_bytes, socket_path, startup_timeout,
                    shutdown_timeout, max_pending, provider, resource_profile,
                    direct_payload, independent_state, poolable):
        from astrolabe.runtime.model_daemon import (
            DaemonSpec, LocalModelOwner, OwnedModelDaemon,
            model_identity, _prepare_provider_spec,
        )
        self._request_lock = threading.RLock()
        self._receipt_lock = threading.RLock()
        self._closed = False
        self.request_queue = None
        self._request_queue_key = None
        self.max_pending = max_pending
        self.last_runtime_receipt = None
        self.direct_payload = direct_payload
        settings = dict(settings)
        if not direct_payload and self._transfer_rng:
            settings["_initial_random_state"] = (
                capture_random_state() if independent_state is None else independent_state
            )
        spec = DaemonSpec(backend=backend, factory=factory, settings=settings,
                          python_bin=python_bin or sys.executable, cwd=cwd, env=env,
                          max_frame_bytes=max_frame_bytes, provider=provider)
        spec = _prepare_provider_spec(spec)
        identity = model_identity(spec, max_pending=max_pending)
        shared_endpoint = (_resident_model_endpoint(spec, identity, socket_path)
                           if poolable else None)
        if shared_endpoint is not None:
            socket_path, shared_broker = shared_endpoint
        profiles_path = os.environ.get("ASTROLABE_RESOURCE_PROFILES")
        automatic_profile = resource_profile is None and bool(profiles_path)
        if resource_profile is None and profiles_path:
            with open(profiles_path) as handle:
                resource_profile = json.load(handle).get("profiles", {}).get(identity)
            if resource_profile and resource_profile.get("verified") is not True:
                raise ValueError("Automatic resource profiles require verified evidence")
            if resource_profile and resource_profile.get("af3_paired_trial") is True:
                raise ValueError("AF3 paired qualification requires an explicit trial profile")
        if resource_profile is not None:
            resource_profile = dict(resource_profile)
            if resource_profile.get("identity", identity) != identity:
                raise ValueError("Resource profile does not match the selected model")
            paired_trial = resource_profile.get("af3_paired_trial") is True
            if paired_trial and (backend != "alphafold3" or resource_profile.get("qualification") is not True):
                raise ValueError("AF3 paired qualification requires an explicit AF3 trial profile")
            if automatic_profile or resource_profile.get("qualification") is not True or paired_trial:
                if (Path(spec.python_bin).resolve() != Path(sys.executable).resolve()
                        or spec.provider is not None
                        or any(str(value) != os.environ.get(str(key))
                               for key, value in (spec.env or {}).items())):
                    raise ValueError(
                        "Production resource profiles require attestation in the "
                        "actual child runtime; cross-environment qualification "
                        "must use an explicit bounded trial"
                    )
                _validate_production_profile(
                    resource_profile, backend, spec.settings, spec.factory, spec.cwd,
                    require_verified=not paired_trial)
            else:
                _verify_asset_hashes(resource_profile.get("asset_sha256", {}))
            resource_profile["identity"] = identity
            spec.settings["_runtime_profile"] = resource_profile
        self._resource_profile = resource_profile
        owner_type = (LocalModelOwner if poolable and not direct_payload and shared_endpoint is None
                      and os.environ.get("ASTROLABE_MODEL_OWNER") == "trajectory"
                      else OwnedModelDaemon)
        owner_kwargs = dict(request_timeout=request_timeout,
                            socket_path=socket_path,
                            startup_timeout=startup_timeout,
                            shutdown_timeout=shutdown_timeout,
                            max_pending=max_pending)
        from astrolabe.runtime.model_pool import get_local_model_pool
        # Direct drivers own their job/seed loops in the isolated daemon; they
        # are not typed infer kernels eligible for trajectory-local pooling.
        pool = get_local_model_pool() if poolable and shared_endpoint is None and not direct_payload else None
        self.owner = None
        try:
            self.owner = (pool.acquire(spec, owner_type, owner_kwargs, identity)
                          if pool is not None and socket_path is None else None)
            if self.owner is None:
                self.owner = owner_type(spec, **owner_kwargs)
            description = self.owner.request({"operation": "describe"})
            self.metadata = description["metadata"]
            lifecycle = self.metadata.get("runtime_lifecycle") or {}
            request_local_rng = lifecycle.get("request_local_rng") is True
            if "private_cuda_endpoint" in lifecycle:
                if direct_payload or not getattr(self.owner, "socket_path", None):
                    raise ValueError("Private CUDA endpoints require the typed daemon transport")
                if (lifecycle.get("identity") != identity or lifecycle.get("backend") != backend
                        or lifecycle.get("pid") != self.owner.pid):
                    raise ValueError("Private CUDA endpoint describe differs from the selected daemon")
                _require_shareable_pool_slot(lifecycle, os.environ.get("ASTROLABE_RESOURCE_SOCKET"))
                self._resident_model_id = lifecycle["model_id"]
            if request_local_rng:
                # Explicit per-request keys make caller-global RNG transfer both
                # unnecessary and a serialization bottleneck. The kernel still
                # owns its independently bounded device slot.
                self._transfer_rng = False
                queue_workers = lifecycle.get("request_queue_workers", 1)
                queue_certified = lifecycle.get("request_queue_certified") is True
                if type(queue_workers) is not int or queue_workers < 1:
                    raise ValueError("Evaluator runtime request_queue_workers must be positive")
                queue_workers = min(queue_workers, max_pending)
                if getattr(self.owner, "socket_path", None):
                    self._request_queue_key, self.request_queue = EvaluatorRequestQueue.acquire_owner(
                        socket_path=self.owner.socket_path, model_id=lifecycle.get("model_id"),
                        max_pending=max_pending, workers=queue_workers,
                        concurrency_certified=queue_certified,
                        device=str(lifecycle.get("device") or self.metadata.get("device") or "unknown"),
                    )
                    if queue_workers > 1:
                        self._request_lock = nullcontext()
            if not self._transfer_rng and self.metadata.get("explicit_seed_only") is not True:
                if not request_local_rng:
                    raise ValueError("The selected daemon does not declare explicit request-local seeds")
            if shared_endpoint is not None:
                self.metadata = _shared_model_metadata(
                    self.metadata, self.owner, spec, identity, shared_broker)
                self._resident_model_id = lifecycle["model_id"]
            if not direct_payload and self._transfer_rng:
                if independent_state is None:
                    restore_random_state(description["random_state"])
                else:
                    _INITIALIZATION_RANDOM_STATE.set(description["random_state"])
            _request_evidence("client_ready", self.owner, self.metadata)
        except BaseException as error:
            if self.request_queue is not None:
                try:
                    self._release_request_queue()
                except BaseException as cleanup_error:
                    error.add_note(f"evaluator request queue cleanup failed: {cleanup_error!r}")
            if self.owner is not None:
                quarantine = getattr(self.owner, "quarantine", None)
                if callable(quarantine):
                    quarantine()
                try:
                    self.owner.shutdown()
                except BaseException as cleanup_error:
                    error.add_note(f"native owner cleanup failed: {cleanup_error!r}")
            raise

    def resident_registry_entry(self):
        """Publishable v1 model record for an externally supervised, live owner.

        Multi-slot readers require the explicit opt-in, exact slot count and
        matching live incarnations. A path alone is not a pooled owner lease.
        Publication neither starts models nor transfers shutdown ownership.
        """
        if self._closed:
            raise RuntimeError("Cannot publish a closed model client")
        children = self._pool_children or (self,)
        broker = os.environ.get("ASTROLABE_RESOURCE_SOCKET")
        endpoints = []
        for child in children:
            owner = child.owner
            path = getattr(owner, "socket_path", None)
            if not path or owner.attached or child._closed:
                raise ValueError("Registry publication requires owned, live daemon sockets")
            if owner.identity != self.owner.identity:
                raise ValueError("Pool members have different model identities")
            if len(children) == 1:
                return {"backend": owner.spec.backend, "socket": str(path)}
            lifecycle = child.metadata["runtime_lifecycle"]
            _require_shareable_pool_slot(lifecycle, broker)
            endpoints.append({"socket": str(path), "pid": owner.pid, "model_id": lifecycle["model_id"]})
        entry = {"backend": self.owner.spec.backend, "endpoints": endpoints}
        if broker:
            entry["protocol"] = _CUDA_ENDPOINT_PROTOCOL
        return entry

    def request(self, payload):
        if self._resident_model_id is None:
            return self._admit_request(payload)
        with self._resident_cv:
            if self._closed:
                raise RuntimeError("Native model client is shut down; no new requests are admitted")
            self._resident_calls += 1
        try:
            return self._admit_request(payload)
        finally:
            with self._resident_cv:
                self._resident_calls -= 1
                self._resident_cv.notify_all()

    def _admit_request(self, payload):
        if self._closed:
            raise RuntimeError("Native model client is shut down; no new requests are admitted")
        if self._pool is not None:
            sink: list[dict[str, Any]] = []
            token = _CALL_RECEIPT.set(sink)
            try:
                # Each call starts without a stale receipt; the pool lane
                # appends this call's receipt to ``sink`` under the copied
                # context.
                self._receipt_local.receipt = None
                future = self._pool.submit(payload)
                result = future.result()
            finally:
                _CALL_RECEIPT.reset(token)
            telemetry = future.telemetry
            if telemetry is not None:
                self.last_pool_telemetry = telemetry.to_dict()
            if sink:
                self.last_runtime_receipt = sink[-1]
            return result
        if self.request_queue is not None:
            from astrolabe.evaluators.contract import (
                EvaluationDispatchReceipt, current_evaluation_dispatch,
            )

            dispatch = current_evaluation_dispatch()
            if dispatch is not None:
                receipt = dispatch.reserve(payload)
            else:
                request_id = uuid.uuid4().hex
                seed = payload.get("rng_seed") if isinstance(payload, Mapping) else None
                if isinstance(seed, Integral) and not isinstance(seed, bool):
                    seed = int(seed)
                elif seed is not None:
                    raise TypeError("Evaluator request seeds must be integers")
                receipt = EvaluationDispatchReceipt(
                    request_id=request_id, evaluation_request_id=request_id, sequence=0,
                    seed=seed,
                    input_identity=(
                        f"{self.metadata.get('backend', 'evaluator')}/"
                        f"{payload.get('target_name') or payload.get('state') or 'unidentified'}"
                    ),
                    status="queued",
                )
            def invoke():
                self._receipt_local.receipt = None
                result = self._request(payload)
                return result, self._receipt_local.receipt

            self._receipt_local.receipt = None
            result, runtime = self.request_queue.call(receipt, invoke, dispatch=dispatch)
            self.last_runtime_receipt = runtime
            return result
        guard = (nullcontext() if getattr(self, "direct_payload", False) or not self._transfer_rng
                 else _CALLER_RANDOM_LOCK)
        with guard:
            return self._request(payload)

    def _request(self, payload):
        with self._request_lock:
            capture = _PROPOSAL_REQUESTS.get()
            if capture is not None and capture[1] and not getattr(self.owner, "socket_path", None):
                raise ValueError("Unified mutator proposals require a native daemon owner")
            queue_item = _EVALUATOR_QUEUE_ITEM.get()
            request_id = queue_item["request_id"] if queue_item else uuid.uuid4().hex
            queue_receipt = None
            if queue_item is not None:
                queue_receipt = {
                    "client_sequence": queue_item["sequence"],
                    "evaluation_request_id": queue_item["evaluation_request_id"],
                    "seed": queue_item["seed"],
                    "input_identity": queue_item["input_identity"],
                    "device": queue_item["device"],
                }
            payload = host_result(payload)
            infer_alias = str(self.metadata.get("backend") or "evaluator")
            try:
                _request_evidence("request_started", self.owner, self.metadata,
                                  request_id=request_id, **(queue_receipt or {}))
                if getattr(self, "direct_payload", False):
                    # The native driver dispatches its own per-sample stages.
                    # Do not wrap the call or replace the owner's RNG stream.
                    direct_request = payload
                    if queue_receipt is not None:
                        direct_request = dict(payload)
                        direct_request["_queue_receipt"] = {
                            "request_id": request_id, **queue_receipt,
                        }
                    with span("ipc.model_request_wait", request_id=request_id):
                        with stage_span("evaluator", "infer", alias=infer_alias):
                            result = self.owner.request(direct_request)
                    if queue_item is not None and isinstance(result, Mapping):
                        self.request_queue.record_daemon_sequence(
                            request_id, result.get("queue_sequence"),
                        )
                        result = dict(result)
                        result.pop("queue_sequence", None)
                    _record_native_proposal_request(self, request_id)
                    _request_evidence("request_finished", self.owner, self.metadata,
                                      request_id=request_id, ok=True, runtime=None)
                    return result
                with span("ipc.model_request_wait", request_id=request_id):
                    owner_request = {
                        "operation": "infer", "payload": payload,
                        "random_state": capture_random_state() if self._transfer_rng else {},
                        "runtime_request_id": request_id,
                        "concurrency_certified": (
                            os.environ.get("ASTROLABE_REQUEST_CONCURRENCY") != "0"),
                    }
                    if self._resident_model_id is not None:
                        owner_request["expected_model_id"] = self._resident_model_id
                    if queue_receipt is not None:
                        owner_request["_queue_receipt"] = {
                            "request_id": request_id, **queue_receipt,
                        }
                    with stage_span("evaluator", "infer", alias=infer_alias):
                        response = self.owner.request(owner_request)
                runtime = response.get("runtime")
                if runtime is not None and runtime["request_id"] != request_id:
                    raise RuntimeError("Kernel result belongs to a different runtime request")
                if self._resident_model_id is not None and (
                    runtime is None or runtime.get("model_id") != self._resident_model_id
                ):
                    from astrolabe.runtime.model_daemon import RequestOutcomeUnknown
                    raise RequestOutcomeUnknown(
                        "Resident result has no matching model identity; not replayed",
                        request_id=request_id, generation=self.owner.generation,
                    )
                if callable(getattr(self.owner, "quarantine", None)):
                    expected_model = self.metadata["runtime_lifecycle"]["model_id"]
                    if runtime is None or runtime.get("model_id") != expected_model:
                        raise RuntimeError("Pooled kernel result has no matching model identity")
                with self._receipt_lock:
                    self.last_runtime_receipt = runtime
                if queue_item is not None:
                    self.request_queue.record_daemon_sequence(
                        request_id, response.get("queue_sequence"),
                    )
                if self._transfer_rng:
                    restore_random_state(response["random_state"])
                _request_evidence("request_finished", self.owner, self.metadata,
                                  request_id=request_id, ok=response["ok"],
                                  runtime=runtime)
                if not response["ok"]:
                    from astrolabe.runtime.model_daemon import raise_request_failure
                    raise_request_failure(response, request_id=request_id,
                                          generation=getattr(self.owner, "generation", None))
                _record_native_proposal_request(self, request_id, runtime)
                return response["result"]
            except BaseException as error:
                if queue_item is not None:
                    sequence = getattr(error, "daemon_sequence", None)
                    if sequence is not None:
                        self.request_queue.record_daemon_sequence(request_id, sequence)
                try:
                    _request_evidence(
                        "request_error", self.owner, self.metadata, request_id=request_id,
                        error_type=type(error).__name__,
                        outcome_unknown=bool(getattr(error, "outcome_unknown", False)),
                        **(queue_receipt or {}),
                    )
                except Exception:
                    logging.getLogger(__name__).exception("Failed to persist model request error")
                quarantine = getattr(self.owner, "quarantine", None)
                if callable(quarantine):
                    quarantine()
                raise

    def _release_request_queue(self):
        if self._request_queue_key is not None:
            EvaluatorRequestQueue.release_owner(self._request_queue_key)
            self._request_queue_key = None

    def shutdown(self):
        # Other closers must observe actual drain/detach, not just the admission fence.
        with self._shutdown_lock:
            if self._cleanup_complete:
                return
            with self._resident_cv:
                self._closed = True
            self._shutdown_owners()
            self._cleanup_complete = True

    def _shutdown_owners(self):
        if self._pool is not None:
            self._pool.close(wait=True)
            errors = []
            for child in self._pool_children:
                try:
                    child.shutdown()
                except BaseException as error:
                    errors.append(error)
            if errors:
                for other in errors[1:]:
                    errors[0].add_note(f"additional pool cleanup error: {other!r}")
                raise errors[0]
            return
        try:
            # Cancel unsent requests and drain the last caller's host queue.
            # Releasing an attached caller cannot close another caller's queue.
            self._release_request_queue()
        finally:
            # Another client may still own the queue: releasing a reference
            # alone does not prove this client's issued operations finished.
            with self._resident_cv:
                self._resident_cv.wait_for(lambda: not self._resident_calls)
            self.owner.shutdown()
        # An allocator can retain VRAM after del/offload. Only acknowledge
        # resident release after the private worker has actually exited.
        lifecycle = self.metadata.get("runtime_lifecycle", {})
        client = _resource_client()
        if (client is not None and lifecycle.get("model_id")
                and not getattr(self.owner, "attached", False)):
            if not getattr(self.owner, "release_requires_process_exit", False):
                client.unregister_model(lifecycle["model_id"])

    @property
    def request_receipts(self):
        if self._pool is not None:
            receipts: list[dict[str, Any]] = []
            for child in self._pool_children:
                receipts.extend(child.request_receipts)
            return tuple(receipts)
        if self.request_queue is None:
            return ()
        return self.request_queue.receipts

    def pool_telemetry(self) -> dict[str, Any] | None:
        """Routing/queue telemetry for a multi-slot client (``None`` for one slot)."""
        if self._pool is None:
            return None
        return self._pool.telemetry()

    @property
    def pid(self):
        return self.owner.pid

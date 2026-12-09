from __future__ import annotations

import atexit
import inspect
import json
import os
import random
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from astrolabe.evaluators.worker_pool import GpuEvaluatorPool, resolve_workers_per_gpu
from astrolabe.profiling import stage_span
from astrolabe.runtime.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime.stdio_daemon import json_line_request, positive_timeout, stop_owned_stdio_process

_REQUEST_ONLY_META_KEYS = frozenset(
    {
        "template_selection",
        "ground_truth_conformer_selection",
        "fixed_ligands",
        "add_missing_atoms",
        "request_timeout",
        "workers_per_gpu",
    }
)


@dataclass(frozen=True, slots=True)
class _RNGStateSnapshot:
    python_state: object
    numpy_state: tuple[Any, ...]
    torch_state: Any
    cuda_states: tuple[Any, ...] | None


def _capture_rng_state() -> _RNGStateSnapshot:
    import torch

    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
    return _RNGStateSnapshot(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_state=torch.get_rng_state().clone(),
        cuda_states=cuda_states,
    )


def _restore_rng_state(snapshot: _RNGStateSnapshot) -> None:
    import torch

    random.setstate(snapshot.python_state)
    np.random.set_state(snapshot.numpy_state)
    torch.set_rng_state(snapshot.torch_state.clone())
    if snapshot.cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.clone() for state in snapshot.cuda_states])


def _normalize_config(config: Any | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        container = dict(config)
    else:
        container = OmegaConf.to_container(config, resolve=True)
    if not isinstance(container, dict):
        raise ValueError(f"RF3 config must resolve to a mapping, got {type(container).__name__}")
    container.pop("_type", None)
    return container


def _engine_config(config: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(config)
    for key in _REQUEST_ONLY_META_KEYS:
        cleaned.pop(key, None)
    if cleaned.get("fallback_conformer_to_input_coords") is None:
        cleaned.pop("fallback_conformer_to_input_coords", None)
    return cleaned


def _config_cache_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


def _load_rf3_inference_engine(repo_path: str | Path):
    repo_root = Path(repo_path).expanduser().resolve()
    import_roots = (
        repo_root / "src",
        repo_root / "models" / "rf3" / "src",
    )
    for import_root in import_roots:
        import_root_str = str(import_root)
        if import_root.exists() and import_root_str not in sys.path:
            sys.path.insert(0, import_root_str)

    from rf3.inference_engines.rf3 import RF3InferenceEngine

    return RF3InferenceEngine


def _accepts_keyword(callable_obj: Any, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return keyword in signature.parameters


def _resolve_existing_path(path_like: str | Path | None, *, label: str) -> Path | None:
    if path_like in (None, "", "null", "None"):
        return None
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"RF3 {label} does not exist: {path}")
    return path


@dataclass(frozen=True, slots=True)
class RF3RunnerRequest:
    request_id: str
    prepared_input_path: Path
    output_dir: Path
    template_selection: list[str]
    ground_truth_conformer_selection: list[str]
    rf3_overrides: dict[str, Any]
    ground_truth_conformer_replace: tuple[str, ...] = ()
    capture_confidence: bool = False


@dataclass(frozen=True, slots=True)
class RF3RunnerResponse:
    status: str
    request_id: str
    output_dir: Path
    predicted_structure_path: Path | None
    summary_confidence_path: Path | None
    summary_confidences: dict[str, Any] | None
    confidences_path: Path | None
    ranking_scores_path: Path | None
    error: str | None = None
    execution_provider: dict[str, Any] | None = None


@dataclass(slots=True)
class _CachedEngine:
    engine: Any
    post_init_rng_state: _RNGStateSnapshot
    kernel: Any = None


class RF3RunnerService:
    def __init__(self, base_config: Any):
        self.base_config = _normalize_config(base_config)
        self.python_bin = _resolve_existing_path(
            self.base_config.get("python_bin"),
            label="python_bin",
        )
        self.request_timeout = positive_timeout(self.base_config.get("request_timeout"), default=600.0)
        from astrolabe.runtime.model_daemon import DaemonSpec
        from astrolabe.runtime.provider_runtime import PROVIDER_REQUEST_KEY, prepare_provider_spec

        if os.environ.get("ROSETTAFOLD3_OPT", "").strip().lower() not in {"", "off"}:
            raise ValueError("Select RF3 exact through ASTROLABE_MODEL_PROVIDERS, not ROSETTAFOLD3_OPT")
        provider_spec = prepare_provider_spec(DaemonSpec(backend="rf3", factory="", settings={}))
        provider = provider_spec.settings.get(PROVIDER_REQUEST_KEY)
        self._exact_provider = (
            provider if provider and provider["provider"] == "anthropic" and provider["mode"] == "exact"
            else None
        )
        if self._exact_provider is not None and self.python_bin is None:
            raise ValueError("RF3 exact requires the kit's patched worker interpreter, not in-process RF3")
        self._provider_env = dict(provider_spec.env or {})
        self.daemon_script_path = Path(__file__).resolve().parent / "rf3_daemon.py"
        self.repo_root = Path(__file__).resolve().parents[3]
        self._engine_cache: dict[str, _CachedEngine] = {}
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._unknown: RequestOutcomeUnknown | None = None
        self._unknown_lock = threading.Lock()
        self._cleanup_pending = False
        # Opt-in single-GPU multi-slot execution; default 1 preserves the
        # original serialized single-daemon behaviour exactly.
        self.workers_per_gpu = resolve_workers_per_gpu(self.base_config.get("workers_per_gpu"))
        if self.workers_per_gpu > 1 and self.python_bin is None:
            raise ValueError(
                "RF3 in-process execution requires workers_per_gpu=1 because "
                "runner slots share Python, NumPy, and Torch RNG state"
            )
        self._pool: GpuEvaluatorPool | None = None
        self._pool_lock = threading.Lock()
        self._pool_cleanup_errors: list[BaseException] = []
        self._failed_pool_workers: list[Any] = []
        if self.python_bin is not None:
            atexit.register(self.shutdown)

    def _clone(self) -> "RF3RunnerService":
        """Create an isolated service (own daemon/engine cache) for one slot."""
        clone = RF3RunnerService(self.base_config)
        # A slot worker must never spawn its own nested pool.
        clone.workers_per_gpu = 1
        return clone

    def _get_pool(self) -> GpuEvaluatorPool:
        pool_lock = getattr(self, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            if getattr(self, "_cleanup_pending", False):
                raise RuntimeError("RF3 daemon cleanup is unresolved")
            if getattr(self, "_pool", None) is None:
                self._pool = GpuEvaluatorPool(
                    worker_factory=lambda _index, _device: self._clone(),
                    workers_per_gpu=self.workers_per_gpu,
                    backend="rf3",
                    lazy_init=True,
                    invoke=lambda worker, request: worker.submit(request),
                    worker_closer=self._close_pool_worker,
                )
            return self._pool

    def _close_pool_worker(self, worker) -> None:
        try:
            worker.shutdown()
        except BaseException as error:
            pool_lock = getattr(self, "_pool_lock", None)
            with pool_lock if pool_lock is not None else nullcontext():
                self._cleanup_pending = True
                errors = getattr(self, "_pool_cleanup_errors", None)
                if errors is None:
                    errors = []
                    self._pool_cleanup_errors = errors
                errors.append(error)
                failed_workers = getattr(self, "_failed_pool_workers", None)
                if failed_workers is None:
                    failed_workers = []
                    self._failed_pool_workers = failed_workers
                if all(existing is not worker for existing in failed_workers):
                    failed_workers.append(worker)
            raise

    def _has_unresolved_pool_cleanup(self) -> bool:
        pool_lock = getattr(self, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            return (
                bool(getattr(self, "_failed_pool_workers", None))
                or bool(getattr(self, "_pool_cleanup_errors", None))
            )

    def _shutdown_pool(self) -> tuple[list[BaseException], list[BaseException], bool]:
        pool_close_errors: list[BaseException] = []
        pool_worker_errors: list[BaseException] = []
        pool_lock = getattr(self, "_pool_lock", None)

        with pool_lock if pool_lock is not None else nullcontext():
            pool = getattr(self, "_pool", None)
            failed_workers = list(getattr(self, "_failed_pool_workers", None) or ())
            if hasattr(self, "_failed_pool_workers"):
                self._failed_pool_workers = []
            prior_errors = list(getattr(self, "_pool_cleanup_errors", None) or ())
            if hasattr(self, "_pool_cleanup_errors"):
                self._pool_cleanup_errors = []
            untracked_prior_errors = [] if failed_workers else prior_errors
            if pool is not None or failed_workers or untracked_prior_errors:
                self._cleanup_pending = True

        if pool is not None:
            try:
                pool.close(wait=True)
            except BaseException as error:
                pool_close_errors.append(error)
            else:
                with pool_lock if pool_lock is not None else nullcontext():
                    if getattr(self, "_pool", None) is pool:
                        self._pool = None
            with pool_lock if pool_lock is not None else nullcontext():
                new_worker_errors = list(getattr(self, "_pool_cleanup_errors", None) or ())
                if hasattr(self, "_pool_cleanup_errors"):
                    self._pool_cleanup_errors = []
            for error in new_worker_errors:
                if all(error is not existing for existing in pool_close_errors):
                    pool_worker_errors.append(error)

        if untracked_prior_errors:
            pool_worker_errors.extend(untracked_prior_errors)
            with pool_lock if pool_lock is not None else nullcontext():
                existing_errors = getattr(self, "_pool_cleanup_errors", None)
                if existing_errors is None:
                    self._pool_cleanup_errors = list(untracked_prior_errors)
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
                existing_failed = getattr(self, "_failed_pool_workers", None)
                if existing_failed is None:
                    existing_failed = []
                    self._failed_pool_workers = existing_failed
                for worker in still_failed_workers:
                    if all(item is not worker for item in existing_failed):
                        existing_failed.append(worker)

        with pool_lock if pool_lock is not None else nullcontext():
            pool_unresolved = (
                getattr(self, "_pool", None) is not None
                or bool(getattr(self, "_failed_pool_workers", None))
                or bool(getattr(self, "_pool_cleanup_errors", None))
            )
        return pool_close_errors, pool_worker_errors, pool_unresolved

    def _unknown_outcome(self) -> RequestOutcomeUnknown | None:
        lock = getattr(self, "_unknown_lock", None)
        if lock is None:
            return getattr(self, "_unknown", None)
        with lock:
            return getattr(self, "_unknown", None)

    def _remember_unknown(self, error: RequestOutcomeUnknown) -> RequestOutcomeUnknown:
        lock = getattr(self, "_unknown_lock", None)
        if lock is None:
            if getattr(self, "_unknown", None) is None:
                self._unknown = error
            return self._unknown
        with lock:
            if getattr(self, "_unknown", None) is None:
                self._unknown = error
            return self._unknown

    def _build_effective_config(self, overrides: dict[str, Any] | None) -> dict[str, Any]:
        effective = dict(self.base_config)
        effective.update(dict(overrides or {}))
        return effective

    def _get_engine(self, overrides: dict[str, Any] | None) -> _CachedEngine:
        effective = _engine_config(self._build_effective_config(overrides))
        effective.pop("python_bin", None)
        repo_path = effective.pop("repo_path", None)
        if not repo_path:
            raise ValueError("RF3 config requires `repo_path`.")

        cache_key = _config_cache_key({"repo_path": str(repo_path), **effective})
        cached = self._engine_cache.get(cache_key)
        if cached is not None:
            return cached
        engine_cls = _load_rf3_inference_engine(repo_path)
        from astrolabe.evaluators.runtime_stages import resident_engine_kernel

        engine, kernel = resident_engine_kernel(engine_cls, effective)
        cached = _CachedEngine(
            engine=engine,
            post_init_rng_state=_capture_rng_state(),
            kernel=kernel,
        )
        self._engine_cache[cache_key] = cached
        return cached

    def _ensure_daemon(self) -> subprocess.Popen:
        unknown = getattr(self, "_unknown", None)
        if unknown is not None:
            raise unknown
        if getattr(self, "_cleanup_pending", False):
            raise RuntimeError("RF3 daemon cleanup is unresolved")
        if self.python_bin is None:
            raise ValueError("RF3 daemon requires `python_bin`.")
        if self._proc is not None:
            if self._proc.poll() is None:
                return self._proc
            # A dead leader can still own live descendants. Drain that group
            # before replacing its last handle.
            self._stop_daemon()

        cmd = [
            str(self.python_bin),
            "-u",
            str(self.daemon_script_path),
        ]
        proc = subprocess.Popen(
            args=cmd,
            cwd=str(self.repo_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env={**os.environ, **self._provider_env},
            start_new_session=True,
        )
        self._proc = proc
        return proc

    @staticmethod
    def _run_kwargs(engine: Any, request: RF3RunnerRequest) -> dict[str, Any]:
        kwargs = {
            "inputs": request.prepared_input_path,
            "out_dir": Path(request.output_dir),
            "annotate_b_factor_with_plddt": True,
            "template_selection": list(request.template_selection),
            "ground_truth_conformer_selection": list(
                request.ground_truth_conformer_selection
            ),
        }
        if _accepts_keyword(getattr(engine, "run"), "add_missing_atoms"):
            kwargs["add_missing_atoms"] = bool(
                request.rf3_overrides.get("add_missing_atoms", True)
            )
        return kwargs

    @staticmethod
    def _build_response(request: RF3RunnerRequest, *, execution_provider=None) -> RF3RunnerResponse:
        example_id = json.loads(request.prepared_input_path.read_text(encoding="utf-8"))["name"]
        output_dir = Path(request.output_dir)
        candidate_dirs = [output_dir, output_dir / example_id]

        def _first_existing(name: str) -> Path | None:
            for candidate_dir in candidate_dirs:
                candidate = candidate_dir / name
                if candidate.exists():
                    return candidate
            return None

        structure_path = _first_existing(f"{example_id}_model.cif")
        if structure_path is None:
            structure_path = _first_existing(f"{example_id}_model.pdb")

        summary_path = _first_existing(f"{example_id}_summary_confidences.json")
        confidences_path = _first_existing(f"{example_id}_confidences.json")
        ranking_scores_path = _first_existing(f"{example_id}_ranking_scores.csv")
        summary_confidences = None
        if summary_path is not None:
            summary_confidences = json.loads(summary_path.read_text(encoding="utf-8"))

        return RF3RunnerResponse(
            status="success",
            request_id=request.request_id,
            output_dir=output_dir,
            predicted_structure_path=structure_path,
            summary_confidence_path=summary_path,
            summary_confidences=summary_confidences,
            confidences_path=confidences_path,
            ranking_scores_path=ranking_scores_path,
            error=None,
            execution_provider=execution_provider,
        )

    def _submit_via_daemon(self, request: RF3RunnerRequest) -> RF3RunnerResponse:
        effective_config = _engine_config(self._build_effective_config(request.rf3_overrides))
        payload = {
            "type": "infer",
            "id": request.request_id,
            "config": effective_config,
            "prepared_input_path": str(request.prepared_input_path),
            "output_dir": str(request.output_dir),
            "template_selection": list(request.template_selection),
            "ground_truth_conformer_selection": list(request.ground_truth_conformer_selection),
            **({"ground_truth_conformer_replace": request.ground_truth_conformer_replace}
               if request.ground_truth_conformer_replace else {}),
            "add_missing_atoms": bool(request.rf3_overrides.get("add_missing_atoms", True)),
            "capture_confidence": request.capture_confidence,
            **({"execution_provider": self._exact_provider} if self._exact_provider is not None else {}),
        }
        started = time.perf_counter()
        proc = self._ensure_daemon()
        try:
            response = json_line_request(proc, payload, timeout=self.request_timeout)
        except RequestOutcomeUnknown as error:
            raise self._remember_unknown(error)

        try:
            status = response.get("status")
            if response.get("type") != "result" or status not in ("success", "failed"):
                raise ValueError(f"Unexpected RF3 daemon response: {response}")
            execution_provider = response.get("execution_provider")
            lifecycle = response.get("runtime_lifecycle")
            if lifecycle is not None:
                from astrolabe.runtime.model_execution import _request_evidence

                _request_evidence(
                    "request_finished",
                    SimpleNamespace(pid=proc.pid, identity=lifecycle["identity"]),
                    {"runtime_lifecycle": lifecycle, "execution_provider": execution_provider},
                    request_id=request.request_id, ok=status == "success",
                    round_trip_seconds=time.perf_counter() - started, runtime={"lifecycle": lifecycle},
                )
            if status == "failed":
                error = response.get("error")
                if not isinstance(error, str) or not error:
                    raise ValueError("RF3 daemon failure reply lacks an error message")
                return RF3RunnerResponse(
                    status="failed",
                    request_id=request.request_id,
                    output_dir=Path(request.output_dir),
                    predicted_structure_path=None,
                    summary_confidence_path=None,
                    summary_confidences=None,
                    confidences_path=None,
                    ranking_scores_path=None,
                    error=error,
                )
            if self._exact_provider is not None:
                from astrolabe.runtime.provider_runtime import assert_provider_attestation

                assert_provider_attestation(self._exact_provider, execution_provider)
                (Path(request.output_dir) / "rf3_execution_provider.json").write_text(
                    json.dumps(execution_provider, indent=2) + "\n", encoding="utf-8",
                )
            result = self._build_response(request, execution_provider=execution_provider)
            if result.predicted_structure_path is None:
                raise FileNotFoundError("RF3 daemon reported success without a predicted structure")
            return result
        except Exception as error:
            unknown = RequestOutcomeUnknown(
                f"RF3 request outcome unknown; not replayed: {error}",
                request_id=request.request_id, generation=str(proc.pid),
            )
            raise self._remember_unknown(unknown) from error

    def _stop_daemon(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._cleanup_pending = True
        stop_owned_stdio_process(proc)
        self._proc = None
        if not self._has_unresolved_pool_cleanup():
            self._cleanup_pending = False

    def shutdown(self) -> None:
        pool_close_errors, pool_worker_errors, pool_unresolved = self._shutdown_pool()
        daemon_errors: list[BaseException] = []
        lock = getattr(self, "_lock", None)
        try:
            with lock if lock is not None else nullcontext():
                self._stop_daemon()
        except BaseException as error:
            daemon_errors.append(error)
        self._cleanup_pending = (
            pool_unresolved
            or bool(daemon_errors)
            or getattr(self, "_proc", None) is not None
        )
        all_errors = [*pool_close_errors, *pool_worker_errors, *daemon_errors]
        if all_errors:
            if len(all_errors) == 1 and not pool_worker_errors:
                raise all_errors[0]
            details = "; ".join(f"{type(error).__name__}: {error}" for error in all_errors)
            raise RuntimeError(f"RF3 runner cleanup failed: {details}") from all_errors[0]

    def submit(self, request: RF3RunnerRequest) -> RF3RunnerResponse:
        """Submit one request, using isolated multi-slot workers when enabled."""
        unknown = self._unknown_outcome()
        if unknown is not None:
            raise unknown
        if getattr(self, "workers_per_gpu", 1) > 1:
            try:
                return self._get_pool().evaluate(request)
            except RequestOutcomeUnknown as error:
                raise self._remember_unknown(error)
        return self._submit_single(request)

    def _submit_single(self, request: RF3RunnerRequest) -> RF3RunnerResponse:
        unknown = self._unknown_outcome()
        if unknown is not None:
            raise unknown
        output_dir = Path(request.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            if self.python_bin is not None:
                with stage_span("evaluator", "queue_wait", backend="RF3RunnerService"):
                    with self._lock:
                        return self._submit_via_daemon(request)

            with self._lock:
                cached = self._get_engine(request.rf3_overrides)
                _restore_rng_state(cached.post_init_rng_state)
                kwargs = self._run_kwargs(cached.engine, request)
                if request.ground_truth_conformer_replace:
                    from astrolabe.evaluators.wrappers.rf3_conformer import prepare_replaced_conformers

                    prepare_replaced_conformers(kwargs, request.ground_truth_conformer_replace)
                from astrolabe.evaluators.rf3_samples import capture_rf3_confidence

                with capture_rf3_confidence(cached.engine.run, request.capture_confidence):
                    if cached.kernel is None:
                        cached.engine.run(**kwargs)
                    else:
                        cached.kernel(kwargs)
            return self._build_response(request)
        except RequestOutcomeUnknown:
            raise
        except Exception as exc:
            return RF3RunnerResponse(
                status="failed",
                request_id=request.request_id,
                output_dir=output_dir,
                predicted_structure_path=None,
                summary_confidence_path=None,
                summary_confidences=None,
                confidences_path=None,
                ranking_scores_path=None,
                error=f"{type(exc).__name__}: {exc}",
            )


_RUNNER_CACHE: dict[str, RF3RunnerService] = {}


def rf3_setup(config: Any) -> RF3RunnerService:
    normalized = _normalize_config(config)
    from astrolabe.runtime.provider_runtime import PROVIDER_ENV

    cache_key = _config_cache_key({"config": normalized, "provider": os.environ.get(PROVIDER_ENV)})
    runner = _RUNNER_CACHE.get(cache_key)
    if runner is not None:
        return runner
    runner = RF3RunnerService(normalized)
    _RUNNER_CACHE[cache_key] = runner
    return runner

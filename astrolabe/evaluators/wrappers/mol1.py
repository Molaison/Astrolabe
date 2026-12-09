"""Mol-1 facade; the existing native model owner owns execution and recovery."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading

from astrolabe.evaluators.mol1_contract import (
    SOURCE_COMMIT, checkpoint_paths, configuration_errors, local_assets, selected_model,
)
from astrolabe.evaluators.worker_pool import GpuEvaluatorPool, resolve_workers_per_gpu


class Mol1Runner:
    def __init__(self, settings, *, constraint_hint=False):
        self.settings = deepcopy(dict(settings))
        self._constraint_hint = constraint_hint
        self._client = None
        self._owned_settings = None
        self._frozen_settings = None
        self._cleanup_pending = False
        self._request_failure = None
        # Opt-in multi-slot execution; default one worker is unchanged.
        self._workers_per_gpu = resolve_workers_per_gpu(None)
        self._pool: GpuEvaluatorPool | None = None
        self._pool_lock = threading.Lock()
        self._pool_cleanup_errors: list[BaseException] = []
        self._failed_pool_workers: list[object] = []

    def _clone(self) -> "Mol1Runner":
        clone = type(self)(deepcopy(self.settings), constraint_hint=self._constraint_hint)
        clone._workers_per_gpu = 1
        return clone

    def _get_pool(self) -> GpuEvaluatorPool:
        pool_lock = getattr(self, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            if getattr(self, "_cleanup_pending", False):
                raise RuntimeError("Mol-1 owner cleanup is unresolved")
            request_failure = getattr(self, "_request_failure", None)
            if request_failure is not None:
                raise RuntimeError(
                    "Mol-1 native request failed; model switching cannot clear its fence"
                ) from request_failure
            if getattr(self, "_pool", None) is None:
                self._pool = GpuEvaluatorPool(
                    worker_factory=lambda _index, _device: self._clone(),
                    workers_per_gpu=self._workers_per_gpu,
                    backend="mol1",
                    lazy_init=True,
                    invoke=lambda worker, request: worker.run_inference(
                        input_json=request[0], out_dir=request[1],
                    ),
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

        still_failed_workers: list[object] = []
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

    @classmethod
    def from_config(cls, conf, *, constraint_hint=False):
        from omegaconf import OmegaConf
        settings = OmegaConf.to_container(conf, resolve=True) if OmegaConf.is_config(conf) else dict(conf)
        settings.pop("_type", None)
        errors = configuration_errors(settings)
        if errors:
            raise ValueError("; ".join(errors))
        return cls(settings, constraint_hint=constraint_hint)

    @property
    def native_client(self):
        """Currently held native client, or None; observation never loads/switches."""
        return self._client

    def prepare_shared_model(self, job=None):
        from astrolabe.runtime.model_daemon import _content_identity
        from astrolabe.runtime.model_execution import NativeModelClient

        if getattr(self, "_cleanup_pending", False):
            raise RuntimeError("Mol-1 owner cleanup is unresolved")
        request_failure = getattr(self, "_request_failure", None)
        if request_failure is not None:
            raise RuntimeError("Mol-1 native request failed; model switching cannot clear its fence") from request_failure
        settings = deepcopy(self.settings)
        # Resolve against the host cwd, before the child switches to repo_path.
        for key in ("repo_path", "mol_root_dir"):
            settings[key] = str(Path(settings[key]).expanduser().resolve(strict=True))
        checkpoints = {name: path.resolve(strict=True) for name, path in checkpoint_paths(settings).items()}
        # Normalize the legacy override to its model-specific key before freezing.
        settings.pop("load_checkpoint_path", None)
        settings.pop("base_checkpoint_path", None)
        settings.pop("constraint_checkpoint_path", None)
        for name, path in checkpoints.items():
            settings["base_checkpoint_path" if name == "mol-1-base" else "constraint_checkpoint_path"] = str(path)
        extra = settings.get("extra_python_paths") or []
        if isinstance(extra, str):
            extra = [path for path in extra.split(os.pathsep) if path]
        settings["extra_python_paths"] = [str(Path(path).expanduser().resolve()) for path in extra]
        # Expand an explicit executable path lexically; resolving its symlink
        # would escape the venv and lose that environment's site-packages.
        python_bin = os.path.expanduser(settings["python_bin"])
        settings["python_bin"] = os.path.abspath(python_bin) if os.path.dirname(python_bin) else python_bin
        settings["source_commit"] = SOURCE_COMMIT
        paths, references = local_assets(settings)
        settings["reference_assets"] = references
        settings["asset_sha256"] = {str(path): _content_identity(path) for path in paths}
        if self._frozen_settings is not None and settings != self._frozen_settings:
            raise ValueError("Mol-1 configuration/assets changed after native owner initialization")
        self._frozen_settings = deepcopy(settings)
        model_name = selected_model(settings, job, constraint_hint=self._constraint_hint)
        checkpoint = checkpoints[model_name]
        # The durable/config identity above freezes *both* switchable checkpoints.
        # NativeModelClient identity contains only the model/assets actually used.
        for key in ("base_checkpoint_path", "constraint_checkpoint_path", "constraints", "dynamic_binding_site"):
            settings.pop(key, None)
        settings["model_name"] = model_name
        settings["load_checkpoint_path"] = str(checkpoint)
        settings["asset_sha256"] = {path: identity for path, identity in settings["asset_sha256"].items()
                                    if Path(path) not in checkpoints.values() or Path(path) == checkpoint}
        if self._client is not None and settings != self._owned_settings:
            # Do not retain a second client or clear an unresolved cleanup failure.
            self.shutdown()
        if self._client is None:
            source = settings["repo_path"]
            repo = str(Path(__file__).resolve().parents[3])
            inherited = os.environ.get("PYTHONPATH")
            inherited_paths = ([str(Path(path or ".").expanduser().resolve())
                                for path in inherited.split(os.pathsep)] if inherited else [])
            env = {"MOL_ROOT_DIR": settings["mol_root_dir"],
                   "LAYERNORM_TYPE": "torch",
                   "PYTHONPATH": os.pathsep.join((source, repo, *settings["extra_python_paths"], *inherited_paths))}
            try:
                self._client = NativeModelClient(
                    "mol1", "astrolabe.evaluators.wrappers.mol1_daemon:create_handler", settings,
                    python_bin=settings["python_bin"], cwd=source, env=env,
                    request_timeout=settings.get("timeout_seconds"), startup_timeout=600,
                    poolable=False,
                    workers_per_gpu=1,
                )
            except BaseException as error:
                # Construction can leave failed cleanup in the native owner scope.
                # Ordinary access/switching is not permission to retry initialization.
                self._request_failure = error
                raise
            self._owned_settings = settings
        return self._client

    def run_inference(self, *, input_json, out_dir):
        if getattr(self, "_workers_per_gpu", 1) > 1:
            return self._get_pool().evaluate((input_json, out_dir))
        return self._run_inference_single(input_json=input_json, out_dir=out_dir)

    def _run_inference_single(self, *, input_json, out_dir):
        jobs = json.loads(Path(input_json).read_text())
        if not isinstance(jobs, list) or len(jobs) != 1:
            raise ValueError("Mol-1 native request requires exactly one job")
        job = jobs[0]
        client = self.prepare_shared_model(job)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix="request-", dir=out_dir))
        try:
            # No local retry or exception conversion: retain the native outcome.
            reply = client.request({"input_json": str(Path(input_json).resolve()), "out_dir": str(target.resolve())})
            expected = {"output_dir": str(target.resolve()), "job": job["name"],
                        "modelSeeds": job["modelSeeds"],
                        "model_name": self._owned_settings["model_name"]}
            # ``deep_profile`` is optional non-scientific daemon metadata.
            if (not isinstance(reply, dict)
                    or any(reply.get(key) != value for key, value in expected.items())
                    or set(reply) - set(expected) - {"deep_profile"}):
                from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

                raise RequestOutcomeUnknown("Mol-1 returned mismatched output identity; native request must not be replayed")
        except BaseException as error:
            self._request_failure = error
            raise
        return target

    def shutdown(self):
        pool_close_errors, pool_worker_errors, pool_unresolved = self._shutdown_pool()
        daemon_errors: list[BaseException] = []
        client = getattr(self, "_client", None)
        if client is not None:
            self._cleanup_pending = True
            try:
                client.shutdown()
            except BaseException as error:
                daemon_errors.append(error)
            else:
                self._client = self._owned_settings = None
        self._cleanup_pending = (
            pool_unresolved
            or bool(daemon_errors)
            or getattr(self, "_client", None) is not None
        )
        all_errors = [*pool_close_errors, *pool_worker_errors, *daemon_errors]
        if all_errors:
            if len(all_errors) == 1 and not pool_worker_errors:
                raise all_errors[0]
            details = "; ".join(f"{type(error).__name__}: {error}" for error in all_errors)
            raise RuntimeError(f"Mol-1 runner cleanup failed: {details}") from all_errors[0]

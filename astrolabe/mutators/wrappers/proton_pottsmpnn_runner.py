from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import operator
import os
import re
import selectors
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from enum import Enum, auto
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from astrolabe.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime import ResourceClient
from astrolabe.runtime.admission import _epoch
from astrolabe.runtime.cpu_scope import cpu_lock_scope, yield_cpu_slot

from .proton_pottsmpnn_daemon import (
    _validated_encoded_binder_tokens,
    _validated_state_patterns,
)

_SHARED_RUNNER_LOCK = threading.RLock()
_SHARED_RUNNERS: dict[str, tuple[str, "ProtonPottsMPNNRunner"]] = {}
_SHARED_ATEXIT_REGISTERED = False


def _plain_config(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    if not isinstance(config, Mapping):
        raise ValueError("Proton-PottsMPNN shared runner config must be a mapping.")
    return dict(config)


def _register_runtime_owner(runner) -> None:
    """Bind lazy Proton resources to the active main run, when present."""
    from astrolabe.core import global_config

    try:
        owner = global_config.get_const("resource_owner")
    except RuntimeError:
        return  # Standalone posthoc callers own and close their runner.
    if owner is not None:
        previous = getattr(runner, "_runtime_owner", None)
        if previous is not None and previous is not owner:
            raise RuntimeError("Shared Proton runner already belongs to another resource owner")
        owner.add(runner, "proton_pottsmpnn")
        runner._runtime_owner = owner


def _proposal_seed(value: Any) -> int:
    # Match the daemon's NumPy seed range; do not silently coerce floats/bools.
    if isinstance(value, bool):
        raise ValueError("Proton proposal_seed must be a uint32 integer.")
    try:
        seed = operator.index(value)
    except TypeError as exc:
        raise ValueError("Proton proposal_seed must be a uint32 integer.") from exc
    if not 0 <= seed < 2**32:
        raise ValueError("Proton proposal_seed must be a uint32 integer.")
    return seed


def _request_identity(value: Any) -> str:
    if not isinstance(value, (str, Mapping)) or not value:
        raise ValueError("Proton branch_request_identity must be a nonempty string or JSON mapping.")

    def check(item):
        if isinstance(item, Mapping):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("Proton branch_request_identity requires string JSON keys.")
            return {key: check(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [check(child) for child in item]
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        raise ValueError("Proton branch_request_identity must contain only JSON values.")

    try:
        return json.dumps(check(value), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Proton branch_request_identity must be finite canonical JSON.") from exc


def proton_request_seed_features(runtime_config) -> dict[str, Any]:
    """Forward explicit, replayable seed inputs without storing branch state.

    Native owners must persist proposal_seed (request.sample.seed) or a stable
    branch_request_identity in their runtime-config blob before invocation.
    Missing fields deliberately preserve revision39's sequential seed policy.
    """
    features = {}
    if runtime_config is None:
        return features
    if "proposal_seed" in runtime_config:
        features["proposal_seed"] = _proposal_seed(runtime_config["proposal_seed"])
    if "branch_request_identity" in runtime_config:
        identity = runtime_config["branch_request_identity"]
        _request_identity(identity)
        # Freeze caller-owned mappings before they can change between phases.
        features["branch_request_identity"] = json.loads(_request_identity(identity))
    return features


def configure_proton_proposal_seed(mutator, runtime_config, *, request, **kwargs):
    """Composable NativeOperationHooks.configure adapter; does not set budgets.

    The beam/stack owner calls this within its configure hook. It must not drop
    the returned fields when it then calls the producer and consumer.
    """
    config = dict(runtime_config)
    seed = _proposal_seed(request.sample.seed)
    if "proposal_seed" in config and _proposal_seed(config["proposal_seed"]) != seed:
        raise ValueError("Proton runtime proposal_seed differs from native request.sample.seed.")
    config["proposal_seed"] = seed
    proton_request_seed_features(config)
    return config


def resolve_proton_request_seed(base_seed, request_index, features):
    """Stable explicit seed, otherwise identity hash, otherwise legacy counter."""
    explicit = proton_request_seed_features(features)
    if "proposal_seed" in explicit:
        return explicit["proposal_seed"], {"policy": "native_proposal_seed/v1",
                                            **explicit}
    if "branch_request_identity" in explicit:
        canonical = _request_identity(explicit["branch_request_identity"])
        digest = hashlib.sha256(json.dumps(
            ["proton-branch-seed/v1", int(base_seed), canonical],
            separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()
        return int(digest[:8], 16), {"policy": "branch_request_identity/v1",
                                    "base_seed": int(base_seed), "identity_sha256": digest,
                                    **explicit}
    return base_seed + request_index, {"policy": "legacy_request_index/v1",
                                      "base_seed": base_seed, "request_index": request_index}


def _config_fingerprint(config: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(config),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _runner_is_alive(runner: "ProtonPottsMPNNRunner") -> bool:
    if runner._closed:
        return False
    if runner._started and runner._proc is not None:
        return runner._proc.poll() is None
    return True


def _unregister_shared_runner(runner: "ProtonPottsMPNNRunner") -> None:
    key = runner._shared_registry_key
    if not key:
        return
    with _SHARED_RUNNER_LOCK:
        registered = _SHARED_RUNNERS.get(key)
        if registered is not None and registered[1] is runner:
            _SHARED_RUNNERS.pop(key, None)


def _close_shared_runners_at_exit() -> None:
    with _SHARED_RUNNER_LOCK:
        runners = [entry[1] for entry in _SHARED_RUNNERS.values()]
    for runner in runners:
        try:
            runner.close()
        except Exception:
            pass


def get_shared_proton_runner(
    config: Mapping[str, Any] | Any | None = None,
    *,
    key: str = "default",
) -> "ProtonPottsMPNNRunner":
    """Return one live Proton runner per logical key.

    A config is required only to create the first runner. Repeating the same
    resolved config reuses it; a different config for the same key is rejected.
    Without a config, a live registered runner is returned or a clear error is
    raised. Closing the runner unregisters it, so a dead runner is never reused.
    """
    global _SHARED_ATEXIT_REGISTERED
    registry_key = str(key or "").strip()
    if not registry_key:
        raise ValueError("Proton-PottsMPNN shared runner key must be nonempty.")
    with _SHARED_RUNNER_LOCK:
        existing = _SHARED_RUNNERS.get(registry_key)
        if existing is not None:
            fingerprint, runner = existing
            if getattr(runner, "_cleanup_pending", False):
                raise RuntimeError("Shared Proton runner cleanup is unresolved; registration retained")
            if _runner_is_alive(runner):
                if config is None:
                    _register_runtime_owner(runner)
                    return runner
                candidate = _plain_config(config)
                if _config_fingerprint(candidate) != fingerprint:
                    raise ValueError(
                        "Conflicting Proton-PottsMPNN config for shared runner "
                        f"key {registry_key!r}; close the existing runner before "
                        "registering different settings."
                    )
                _register_runtime_owner(runner)
                return runner
            if not runner._closed:
                raise RuntimeError("Shared Proton runner exited; close its original owner before replacement")
            _SHARED_RUNNERS.pop(registry_key, None)
        if config is None:
            raise RuntimeError(
                "No live shared Proton-PottsMPNN runner is registered for "
                f"key {registry_key!r}; initialize it first with a config."
            )
        candidate = _plain_config(config)
        runner = ProtonPottsMPNNRunner(candidate)
        runner._shared_registry_key = registry_key
        _SHARED_RUNNERS[registry_key] = (
            _config_fingerprint(candidate),
            runner,
        )
        if not _SHARED_ATEXIT_REGISTERED:
            atexit.register(_close_shared_runners_at_exit)
            _SHARED_ATEXIT_REGISTERED = True
        return runner


def _timing(phase: str, started: float, proc, request_id=None) -> None:
    if os.environ.get("GH_PROTON_TIMING") == "1":
        logging.getLogger(__name__).info(
            "event=proton_timing phase=%s duration_ms=%.3f epoch=%.6f pid=%s request_id=%s",
            phase, (time.perf_counter() - started) * 1000, time.time(),
            proc.pid, request_id,
        )


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


_CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _canonical_sequence(value: Any, label: str) -> str:
    sequence = str(value or "").strip().upper()
    invalid = sorted(set(sequence) - _CANONICAL_AA)
    if not sequence:
        raise ValueError(f"Proton-PottsMPNN {label} must be nonempty.")
    if invalid:
        raise ValueError(
            f"Proton-PottsMPNN {label} must contain canonical amino acids only; "
            f"invalid={invalid}."
        )
    return sequence


def _validated_histidine_positions(
    binder_sequence: str, histidine_positions: Any
) -> list[int]:
    if not isinstance(histidine_positions, (list, tuple)):
        raise ValueError(
            "Proton-PottsMPNN histidine_positions must be a nonempty list of "
            "0-based binder positions."
        )
    positions: list[int] = []
    for raw in histidine_positions:
        if isinstance(raw, bool):
            raise ValueError("Proton-PottsMPNN histidine_positions cannot contain booleans.")
        try:
            position = operator.index(raw)
        except TypeError as exc:
            raise ValueError(
                "Proton-PottsMPNN histidine_positions must contain integers."
            ) from exc
        if position < 0 or position >= len(binder_sequence):
            raise ValueError(
                "Proton-PottsMPNN histidine_positions must be within binder "
                f"sequence length {len(binder_sequence)}; got {position}."
            )
        if binder_sequence[position] != "H":
            raise ValueError(
                "Proton-PottsMPNN histidine_positions must identify His residues "
                f"in binder_sequence; position {position} is "
                f"{binder_sequence[position]!r}."
            )
        positions.append(position)
    if not positions:
        raise ValueError(
            "Proton-PottsMPNN histidine_positions must contain at least one position."
        )
    if len(positions) != len(set(positions)):
        raise ValueError("Proton-PottsMPNN histidine_positions must be unique.")
    return positions


class _RunnerState(Enum):
    NEW = auto()
    STARTING = auto()
    READY = auto()
    UNKNOWN = auto()
    CLOSING = auto()
    CLOSED = auto()


class ProtonPottsMPNNRunner:
    """Persistent JSONL adapter for the pinned Proton-PottsMPNN design engine."""

    _ENGINE_REL = (
        "foundry/models/mpnn/src/mpnn/inference_engines/potts_mpnn_ph.py"
    )
    _DEFAULT_CHECKPOINT_REL = (
        "checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt"
    )

    def __init__(self, config: Mapping[str, Any] | Any):
        cfg = _plain_config(config or {})
        self._config_fingerprint = _config_fingerprint(cfg)
        self._shared_registry_key: str | None = None
        if not _as_bool(cfg.get("daemon", True)):
            raise ValueError(
                "Proton-PottsMPNN only supports persistent daemon execution; "
                "per-call model loading is disabled."
            )

        self.python_bin = self._required_executable(
            cfg.get("python_bin"), "python_bin"
        )
        self.repo_path = self._required_dir(cfg.get("repo_path"), "repo_path")
        engine_path = self.repo_path / self._ENGINE_REL
        if not engine_path.is_file():
            raise FileNotFoundError(
                f"Proton-PottsMPNN engine source does not exist: {engine_path}"
            )
        self.checkpoint_path = self._resolve_checkpoint(cfg.get("checkpoint_path"))
        self.hbplus_bin = self._required_executable(
            cfg.get("hbplus_bin"), "hbplus_bin"
        )

        self.extended_vocab = str(cfg.get("extended_vocab") or "v6").strip()
        if self.extended_vocab != "v6":
            raise ValueError(
                "Proton-PottsMPNN requires extended_vocab='v6' for the pinned "
                f"30-token checkpoint; got {self.extended_vocab!r}."
            )
        self.device = str(cfg.get("device") or "auto").strip()
        if re.fullmatch(r"auto|cpu|cuda(?::\d+)?", self.device) is None:
            raise ValueError(
                "Proton-PottsMPNN device must be auto, cpu, cuda, or cuda:<index>; "
                f"got {self.device!r}."
            )
        self.design_mask_adapter = str(cfg.get("design_mask_adapter") or "none")
        if self.design_mask_adapter not in {"none", "preserve"}:
            raise ValueError("design_mask_adapter must be 'none' or 'preserve'.")

        self.seed = int(cfg.get("seed", 0) if cfg.get("seed") is not None else 0)
        self.n_jobs = int(cfg.get("n_jobs", 1) or 1)
        if self.n_jobs < 1:
            raise ValueError("Proton-PottsMPNN n_jobs must be at least 1.")

        output_dir = cfg.get("output_dir") or "proton_pottsmpnn_outputs"
        self.output_dir = self._resolve_path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.startup_timeout = float(cfg.get("startup_timeout", 600.0))
        request_timeout = cfg.get("request_timeout")
        self.request_timeout = (
            None
            if request_timeout in (None, "", "None", "null")
            else float(request_timeout)
        )
        daemon_script = cfg.get("daemon_script_path")
        if daemon_script is None:
            daemon_script = Path(__file__).with_name("proton_pottsmpnn_daemon.py")
        self.daemon_script_path = self._required_file(
            daemon_script, "daemon_script_path"
        )

        self._proc: subprocess.Popen[str] | None = None
        self._broker_client = None
        self._broker_identity = "proton_pottsmpnn-" + uuid.uuid4().hex
        self._state = _RunnerState.NEW
        self._daemon_device: str | None = None
        self._unknown: RequestOutcomeUnknown | None = None
        self._unknown_request: dict[str, Any] | None = None
        self._request_index = 0
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._close_lock = threading.Lock()
        _register_runtime_owner(self)

    @property
    def _started(self) -> bool:
        return self._state is not _RunnerState.NEW

    @property
    def _closed(self) -> bool:
        return self._state is _RunnerState.CLOSED

    @property
    def _cleanup_pending(self) -> bool:
        return self._state is _RunnerState.CLOSING

    @staticmethod
    def _resolve_path(value: str | os.PathLike[str]) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path

    @classmethod
    def _required_file(cls, value: Any, name: str) -> Path:
        if value in (None, "", "None", "null", "???"):
            raise ValueError(f"Proton-PottsMPNN {name} must be configured.")
        path = cls._resolve_path(value)
        if not path.is_file():
            raise FileNotFoundError(
                f"Proton-PottsMPNN {name} does not exist: {path}"
            )
        return path

    @classmethod
    def _required_executable(cls, value: Any, name: str) -> Path:
        path = cls._required_file(value, name)
        if not os.access(path, os.X_OK):
            raise PermissionError(
                f"Proton-PottsMPNN {name} is not executable: {path}"
            )
        return path

    @classmethod
    def _required_dir(cls, value: Any, name: str) -> Path:
        if value in (None, "", "None", "null", "???"):
            raise ValueError(f"Proton-PottsMPNN {name} must be configured.")
        path = cls._resolve_path(value)
        if not path.is_dir():
            raise FileNotFoundError(
                f"Proton-PottsMPNN {name} does not exist: {path}"
            )
        return path

    def _resolve_checkpoint(self, value: Any) -> Path:
        if value in (None, "", "None", "null", "???"):
            value = self.repo_path / self._DEFAULT_CHECKPOINT_REL
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            cwd_path = (Path.cwd() / path).resolve()
            path = cwd_path if cwd_path.exists() else (self.repo_path / path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Proton-PottsMPNN checkpoint_path does not exist: {path}"
            )
        return path

    def _command(self) -> list[str]:
        command = [
            str(self.python_bin),
            "-u",
            str(self.daemon_script_path),
            "--repo-path",
            str(self.repo_path),
            "--checkpoint",
            str(self.checkpoint_path),
            "--hbplus-bin",
            str(self.hbplus_bin),
            "--extended-vocab",
            self.extended_vocab,
            "--device",
            self.device,
            "--output-dir",
            str(self.output_dir),
        ]
        if getattr(self, "design_mask_adapter", "none") == "preserve":
            command.extend(["--design-mask-adapter", "preserve"])
        return command

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("PYTHONPATH", None)
        env.pop("APPTAINERENV_PYTHONPATH", None)
        isolated_pythonpath = env.get("GH_PROTON_POTTSMPNN_PYTHONPATH", "").strip()
        if isolated_pythonpath:
            env["PYTHONPATH"] = isolated_pythonpath
        if self._broker_client is not None:
            env["ASTROLABE_RESOURCE_SOCKET"] = self._broker_client.socket_path
            env["ASTROLABE_PROTON_MODEL_IDENTITY"] = self._broker_identity
        return env

    def _ensure_usable(self) -> None:
        if self._unknown is not None:
            raise self._unknown
        if self._cleanup_pending:
            raise RuntimeError("Proton-PottsMPNNRunner cleanup is unresolved.")
        if self._closed:
            raise RuntimeError("Proton-PottsMPNNRunner is closed.")
        if self._state in {_RunnerState.STARTING, _RunnerState.UNKNOWN}:
            raise RuntimeError("Proton-PottsMPNNRunner startup is incomplete; restart is disabled.")

    def _ensure_daemon(self) -> subprocess.Popen[str]:
        with self._state_lock:
            self._ensure_usable()
            if self._proc is not None:
                if self._proc.poll() is None:
                    return self._proc
                raise RuntimeError(
                    "Proton-PottsMPNN daemon is no longer running; "
                    "implicit model restart is disabled."
                )
            self._state = _RunnerState.STARTING

        started = time.perf_counter()
        try:
            self._broker_client = ResourceClient.from_env()
            proc = subprocess.Popen(
                self._command(),
                cwd=str(self.repo_path),
                env=self._subprocess_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                bufsize=1,
            )
            with self._state_lock:
                self._proc = proc
                if self._state is not _RunnerState.STARTING:
                    raise RuntimeError("Proton-PottsMPNNRunner closed during startup.")
            ready = self._read_response(proc, self.startup_timeout)
            if ready.get("type") != "ready" or ready.get("model_load_count") != 1:
                raise RuntimeError(
                    f"Unexpected Proton-PottsMPNN daemon startup response: {ready}"
                )
            if self._broker_client is not None:
                self._validate_admission(proc, ready)
            with self._state_lock:
                if self._state is not _RunnerState.STARTING:
                    raise RuntimeError("Proton-PottsMPNNRunner closed during startup.")
                self._daemon_device = ready.get("device")
                self._state = _RunnerState.READY
        except BaseException as error:
            with self._state_lock:
                if self._state is _RunnerState.STARTING:
                    self._state = _RunnerState.UNKNOWN
            if self._proc is not None:
                if self._close_lock.acquire(blocking=False):
                    try:
                        self._stop_owned_child(self._proc)
                    except BaseException as cleanup_error:
                        error.add_note(f"Proton startup cleanup failed: {cleanup_error!r}")
                    finally:
                        self._close_lock.release()
                else:
                    error.add_note("Proton cleanup is already in progress; owner retained.")
            raise
        _timing("daemon_ready", started, proc)
        return proc

    def _validate_admission(self, proc, ready):
        proof = ready.get("admission")
        epoch = _epoch(proc.pid)
        model_id = f"{self._broker_identity}:{proc.pid}:{epoch}"
        if (not isinstance(proof, dict) or proof.get("version") != 1
                or epoch is None or ready.get("pid") != proc.pid
                or proof.get("pid") != proc.pid or proof.get("process_epoch") != epoch
                or proof.get("model_id") != model_id or "device" not in proof
                or (self.device == "cpu" and proof["device"] is not None)
                or (self.device.startswith("cuda") and proof["device"] is None)):
            raise RuntimeError("Proton daemon ready admission proof is missing or invalid")
        models = self._broker_client.snapshot()["models"]
        if not any(model["model_id"] == model_id and model["pid"] == proc.pid
                   and model["process_epoch"] == model["worker_epoch"] == epoch
                   and model["device"] == proof["device"] for model in models):
            raise RuntimeError("Proton daemon ready admission residency is not registered")
        if proof["device"] is not None:
            requested = "cuda" if self.device == "auto" else self.device
            expected = self._broker_client.resolve_device(
                requested, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
            if proof["device"] != expected:
                raise RuntimeError("Proton daemon ready admission device differs from requested GPU")

    @staticmethod
    def _read_response(
        proc: subprocess.Popen[str], timeout: float | None
    ) -> dict[str, Any]:
        with yield_cpu_slot():
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            buffer = getattr(proc, "_proton_response_buffer", None)
            if buffer is None:
                buffer = bytearray()
                proc._proton_response_buffer = buffer
            deadline = None if timeout is None else time.monotonic() + timeout
            blocking = os.get_blocking(fd)
            selector = selectors.DefaultSelector()
            try:
                os.set_blocking(fd, False)
                selector.register(fd, selectors.EVENT_READ)
                while True:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            "Timed out waiting for Proton-PottsMPNN daemon response."
                        )
                    newline = buffer.find(b"\n")
                    if newline >= 0:
                        line = bytes(buffer[:newline])
                        del buffer[:newline + 1]
                        response = json.loads(line)
                        if not isinstance(response, dict):
                            raise ValueError("Proton-PottsMPNN daemon response must be a JSON object.")
                        return response
                    if not selector.select(remaining):
                        raise TimeoutError(
                            "Timed out waiting for Proton-PottsMPNN daemon response."
                        )
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        raise EOFError(
                            "Proton-PottsMPNN daemon exited before a complete response "
                            f"with code {proc.poll()}."
                        )
                    buffer.extend(chunk)
            finally:
                selector.close()
                os.set_blocking(fd, blocking)

    @staticmethod
    def _write_request(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
        assert proc.stdin is not None
        with yield_cpu_slot():
            proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            proc.stdin.flush()

    @contextmanager
    def _scientific_request(self, payload: dict[str, Any], phase: str):
        proc = self._ensure_daemon()
        started = time.perf_counter()
        try:
            self._write_request(proc, payload)
            response = self._read_response(proc, self.request_timeout)
            if (
                not isinstance(response, dict)
                or response.get("id") != payload["id"]
                or response.get("type") not in {"result", "error", "unknown"}
            ):
                raise RuntimeError(f"Unexpected Proton-PottsMPNN daemon response: {response}")
            if response["type"] == "unknown":
                raise RuntimeError(f"Proton daemon completion unknown: {response.get('error')}")
            _timing(phase, started, proc, payload["id"])
            if response["type"] == "result":
                yield response
                return
        except BaseException as error:
            unknown = RequestOutcomeUnknown(
                f"Proton-PottsMPNN {payload['type']} outcome unknown; not replayed: {error}",
                request_id=payload["id"], generation=str(proc.pid),
            )
            with self._state_lock:
                self._unknown = unknown
                self._unknown_request = dict(payload)
                if self._state is not _RunnerState.CLOSING:
                    self._state = _RunnerState.UNKNOWN
            if isinstance(error, Exception):
                raise unknown from error
            error.add_note(str(unknown))
            raise
        raise RuntimeError(
            "Proton-PottsMPNN daemon error: "
            f"{response.get('error_type')}: {response.get('error')}"
        )

    @staticmethod
    def _stop_owned_child(proc: subprocess.Popen[str]) -> None:
        with yield_cpu_slot(cleanup=True):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                    return
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc.wait(timeout=10.0)

    @staticmethod
    def _plain_mapping(value: Any, name: str) -> dict[str, Any]:
        if value is None:
            return {}
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        if not isinstance(value, Mapping):
            raise ValueError(f"Proton-PottsMPNN {name} must be a mapping.")
        return dict(value)

    def snapshot_request_cursor(self):
        with cpu_lock_scope(self._lock):
            self._ensure_usable()
            return self._request_index

    def restore_request_cursor(self, request_index):
        from astrolabe.mutators.state_protocol import natural

        request_index = natural(request_index)
        with cpu_lock_scope(self._lock):
            self._ensure_usable()
            self._request_index = request_index

    def design_sequences(self, **features: Any) -> dict[str, Any]:
        pdb_path = self._required_file(features.get("pdb_path"), "pdb_path")
        if pdb_path.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError(
                "Proton-PottsMPNN requires evaluator structures in PDB or mmCIF format."
            )
        binder_chain = str(features.get("binder_chain") or "").strip()
        if not binder_chain:
            raise ValueError("Proton-PottsMPNN binder_chain must be configured.")
        binder_sequence = str(features.get("binder_sequence") or "").strip().upper()
        if not binder_sequence:
            raise ValueError("Proton-PottsMPNN binder_sequence must be provided.")
        chain_sequences = self._plain_mapping(
            features.get("chain_sequences"), "chain_sequences"
        )
        if binder_chain not in {str(k) for k in chain_sequences}:
            raise ValueError(
                f"Proton-PottsMPNN chain_sequences is missing binder chain {binder_chain!r}."
            )
        fixed_positions = sorted(
            {int(p) for p in (features.get("fixed_positions") or [])}
        )
        if any(p < 0 or p >= len(binder_sequence) for p in fixed_positions):
            raise ValueError(
                "Proton-PottsMPNN fixed_positions must be 0-based and within the "
                f"binder sequence length {len(binder_sequence)}."
            )
        max_mutations = int(features.get("max_mutations") or 0)
        if max_mutations <= 0:
            raise ValueError("Proton-PottsMPNN max_mutations must be greater than zero.")
        criteria = self._plain_mapping(features.get("criteria"), "criteria")
        n_jobs = int(features.get("n_jobs", self.n_jobs) or self.n_jobs)

        request_id = uuid.uuid4().hex
        with cpu_lock_scope(self._lock):
            self._ensure_usable()
            request_seed, seed_provenance = resolve_proton_request_seed(
                self.seed, self._request_index, features
            )
            payload = {
                "type": "infer",
                "id": request_id,
                "pdb_path": str(pdb_path),
                "binder_chain": binder_chain,
                "binder_sequence": binder_sequence,
                "chain_sequences": {
                    str(k): str(v).strip().upper()
                    for k, v in chain_sequences.items()
                },
                "fixed_positions": fixed_positions,
                "criteria": criteria,
                "max_mutations": max_mutations,
                "n_jobs": n_jobs,
                "seed": request_seed,
                "seed_provenance": seed_provenance,
            }
            if "structure_chain_sequences" in features:
                payload["structure_chain_sequences"] = features["structure_chain_sequences"]
            if features.get("require_joint_two_state"):
                payload["require_joint_two_state"] = True
            self._request_index += 1
            with self._scientific_request(payload, "request_roundtrip") as response:
                selected = response.get("selected")
                if not isinstance(selected, Mapping):
                    raise RuntimeError("Proton-PottsMPNN daemon returned no selected design.")
                canonical_sequence = selected.get("canonical_sequence")
                if (
                    not isinstance(canonical_sequence, str)
                    or not canonical_sequence
                    or not set(canonical_sequence) <= _CANONICAL_AA
                ):
                    raise RuntimeError(
                        "Proton-PottsMPNN selected canonical_sequence must be a nonempty "
                        "string containing only uppercase canonical amino acids."
                    )
                if len(canonical_sequence) != len(binder_sequence):
                    raise RuntimeError(
                        "Proton-PottsMPNN selected canonical_sequence length "
                        f"{len(canonical_sequence)} does not match binder length "
                        f"{len(binder_sequence)}."
                    )
                from astrolabe.model_execution import record_native_proposal_receipt

                record_native_proposal_receipt({
                    "request_id": request_id, "pid": response.get("pid"),
                    "device": self._daemon_device, "seed": request_seed,
                    "designs_considered": int(response.get("designs_considered") or 0),
                })
                return {
                    "selected": dict(selected),
                    "designs_considered": int(response.get("designs_considered") or 0),
                    "raw_output_path": response.get("raw_output_path"),
                    "seed_energies": response.get("seed_energies"),
                    "seed": request_seed,
                    "seed_provenance": seed_provenance,
                    "request_id": request_id,
                    "daemon_pid": response.get("pid"),
                    "daemon_device": self._daemon_device,
                    "model_load_count": response.get("model_load_count"),
                    "request_count": response.get("request_count"),
                }

    def score_states(
        self,
        *,
        pdb_path: str | os.PathLike[str],
        binder_chain: str,
        binder_sequence: str,
        chain_sequences: Mapping[str, str],
        histidine_positions: list[int],
        state_patterns: list[str | list[str]] | Mapping[str, str | list[str]] | None = None,
        encoded_binder_tokens: list[str] | None = None,
    ) -> dict[str, Any]:
        """Score one all-His neutral/protonated pair without redesigning.

        ``histidine_positions`` are 0-based binder-sequence positions. Every
        selected residue is set to HIS-S in one clone and HIS-P in the other;
        all other encoded states remain identical.

        Explicit ``state_patterns`` are S/P strings or S/P lists, optionally a
        mapping of names to patterns (<=16 unique patterns, <=4 centers). Their
        order follows ``histidine_positions``. ``encoded_binder_tokens`` replaces
        the full encoded binder on this same fixed-geometry context; it does not
        change the structure-validation identity ``binder_sequence``. Energies
        are not probabilities/pKa or physical geometry validation. Legacy gap
        remains E(all-P)-E(all-S), including when explicit states are supplied.
        """
        path = self._required_file(pdb_path, "pdb_path")
        if path.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError(
                "Proton-PottsMPNN score_states requires PDB or mmCIF input."
            )
        chain = str(binder_chain or "").strip()
        if not chain:
            raise ValueError("Proton-PottsMPNN score_states binder_chain must be configured.")
        sequence = _canonical_sequence(binder_sequence, "binder_sequence")
        chain_map = self._plain_mapping(chain_sequences, "chain_sequences")
        normalized_chains = {
            str(chain_id): _canonical_sequence(sequence_value, f"chain_sequences[{chain_id!r}]")
            for chain_id, sequence_value in chain_map.items()
        }
        if chain not in normalized_chains:
            raise ValueError(
                f"Proton-PottsMPNN score_states chain_sequences is missing binder "
                f"chain {chain!r}."
            )
        if normalized_chains[chain] != sequence:
            raise ValueError(
                "Proton-PottsMPNN score_states binder_sequence does not match "
                f"chain_sequences[{chain!r}]."
            )
        encoded_tokens, scored_sequence = _validated_encoded_binder_tokens(encoded_binder_tokens, sequence)
        positions = _validated_histidine_positions(scored_sequence, histidine_positions)
        pattern_input = dict(state_patterns) if isinstance(state_patterns, Mapping) else state_patterns
        patterns = _validated_state_patterns(pattern_input, len(positions))
        audit = patterns is not None or encoded_tokens is not None

        request_id = uuid.uuid4().hex
        with cpu_lock_scope(self._lock):
            payload = {
                "type": "score_states",
                "id": request_id,
                "pdb_path": str(path),
                "binder_chain": chain,
                "binder_sequence": sequence,
                "chain_sequences": normalized_chains,
                "histidine_positions": positions,
            }
            if audit:
                if patterns is not None:
                    payload["state_patterns"] = pattern_input
                if encoded_tokens is not None:
                    payload["encoded_binder_tokens"] = encoded_tokens
                payload["audit_parameters"] = {
                    "repo_path": str(self.repo_path),
                    "checkpoint_path": str(self.checkpoint_path),
                    "extended_vocab": self.extended_vocab,
                    "device": self.device,
                }
            with self._scientific_request(payload, "score_states_roundtrip") as response:
                neutral = response.get("neutral_energy")
                protonated = response.get("protonated_energy")
                gap = response.get("gap")
                numeric = {}
                for label, value in (
                    ("neutral_energy", neutral),
                    ("protonated_energy", protonated),
                    ("gap", gap),
                ):
                    try:
                        parsed = float(value)
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Proton-PottsMPNN score_states returned invalid {label}: {value!r}"
                        ) from exc
                    if not math.isfinite(parsed):
                        raise RuntimeError(
                            f"Proton-PottsMPNN score_states returned non-finite {label}: {value!r}"
                        )
                    numeric[label] = parsed
                if not math.isclose(numeric["gap"], numeric["protonated_energy"] - numeric["neutral_energy"], rel_tol=1e-7, abs_tol=1e-7):
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states returned inconsistent gap: "
                        f"{numeric['gap']} != {numeric['protonated_energy']} - {numeric['neutral_energy']}"
                    )
                if response.get("n_centers") != len(positions):
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states returned wrong n_centers: "
                        f"{response.get('n_centers')} != {len(positions)}"
                    )
                if response.get("histidine_positions") != positions:
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states returned different histidine_positions."
                    )
                if response.get("binder_sequence") != sequence:
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states returned different binder_sequence."
                    )
                if response.get("outside_centers_unchanged") is not True:
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states did not preserve non-centre states."
                    )
                raw_output_path = response.get("raw_output_path")
                if not raw_output_path or not Path(raw_output_path).is_file():
                    raise RuntimeError(
                        "Proton-PottsMPNN score_states returned no existing raw_output_path."
                    )
                audit_fields = {}
                if audit:
                    requested = patterns if patterns is not None else [
                        {"name": "S" * len(positions), "pattern": "S" * len(positions)},
                        {"name": "P" * len(positions), "pattern": "P" * len(positions)},
                    ]
                    try:
                        if (response["same_context"] is not True
                                or response["audit_source"] != "fixed_geometry_potts_context"
                                or response["energy_method"] != "ctx.scorer.H_of"
                                or response["scored_binder_sequence"] != scored_sequence
                                or response["state_names"] != [spec["name"] for spec in requested]
                                or response["state_patterns"] != requested):
                            raise ValueError("identity, patterns, or same context mismatch")
                        baseline = response["scored_encoded_sequence"]
                        native = response["native_encoded_sequence"]
                        vocab = response["token_to_idx"]
                        binder_indices = response["context_binder_positions"]
                        centers = response["context_histidine_positions"]
                        if (not isinstance(baseline, list) or not baseline
                                or len(native) != len(baseline)
                                or len(binder_indices) != len(sequence)
                                or len(set(binder_indices)) != len(binder_indices)
                                or any(type(p) is not int or not 0 <= p < len(baseline) for p in binder_indices)
                                or centers != [binder_indices[p] for p in positions]):
                            raise ValueError("context mapping mismatch")
                        noncenters = [p for p in range(len(baseline)) if p not in centers]
                        if response["noncenter_context_positions"] != noncenters:
                            raise ValueError("noncenter mapping mismatch")

                        def check_tokens(values, tokens):
                            if (len(values) != len(baseline) or len(tokens) != len(baseline)
                                    or any(type(v) is not int or vocab[t] != v for v, t in zip(values, tokens))):
                                raise ValueError("encoded tokens mismatch")

                        check_tokens(baseline, response["scored_tokens"])
                        check_tokens(native, response["native_tokens"])
                        binder_tokens = [response["scored_tokens"][p] for p in binder_indices]
                        if response["scored_binder_tokens"] != binder_tokens:
                            raise ValueError("binder tokens mismatch")
                        if encoded_tokens is not None:
                            if binder_tokens != encoded_tokens:
                                raise ValueError("encoded override mismatch")
                            if any(baseline[p] != native[p] for p in range(len(baseline)) if p not in set(binder_indices)):
                                raise ValueError("override changed nonbinder states")
                        elif baseline != native:
                            raise ValueError("baseline changed native states")
                        states = response["states"]
                        if not isinstance(states, list) or len(states) != len(requested):
                            raise ValueError("incomplete states")
                        for state, spec in zip(states, requested):
                            if state["name"] != spec["name"] or state["pattern"] != spec["pattern"]:
                                raise ValueError("state identity mismatch")
                            center_tokens = [f"HIS-{s}" for s in spec["pattern"]]
                            expected = list(baseline)
                            for p, token in zip(centers, center_tokens):
                                expected[p] = vocab[token]
                            if state["encoded_sequence"] != expected or state["center_tokens"] != center_tokens:
                                raise ValueError("state changed noncenters or selected states")
                            check_tokens(state["encoded_sequence"], state["tokens"])
                            if type(state["energy"]) not in (int, float) or not math.isfinite(state["energy"]):
                                raise ValueError("non-finite or invalid state energy")
                            endpoint = {"S" * len(positions): numeric["neutral_energy"],
                                        "P" * len(positions): numeric["protonated_energy"]}
                            if spec["pattern"] in endpoint and state["energy"] != endpoint[spec["pattern"]]:
                                raise ValueError("legacy endpoint energy mismatch")
                        audit_fields = {key: response[key] for key in (
                            "state_names", "states", "state_patterns", "scored_binder_sequence",
                            "context_binder_positions", "context_histidine_positions",
                            "scored_encoded_sequence", "scored_tokens", "scored_binder_tokens",
                            "native_encoded_sequence", "native_tokens", "token_to_idx",
                            "noncenter_context_positions", "same_context", "audit_source",
                            "energy_method", "energy_semantics",
                        )}
                    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
                        raise RuntimeError(f"Proton-PottsMPNN score_states invalid state audit: {exc}") from exc
                return {
                    **numeric,
                    "n_centers": len(positions),
                    "histidine_positions": positions,
                    "binder_sequence": sequence,
                    "outside_centers_unchanged": True,
                    "raw_output_path": raw_output_path,
                    "request_id": request_id,
                    "daemon_pid": response.get("pid"),
                    "model_load_count": response.get("model_load_count"),
                    "request_count": response.get("request_count"),
                    **audit_fields,
                }

    def close(self) -> None:
        if self._closed:
            _unregister_shared_runner(self)
            return
        if not self._close_lock.acquire(blocking=False):
            raise RuntimeError("Proton-PottsMPNNRunner cleanup is already in progress.")
        locked = False
        try:
            with self._state_lock:
                previous = self._state
                self._state = _RunnerState.CLOSING
            locked = self._lock.acquire(blocking=False)
            proc = self._proc
            if not locked:
                error = RuntimeError(
                    "Proton-PottsMPNN RPC is still in progress; cleanup owner retained."
                )
                if proc is not None:
                    try:
                        self._stop_owned_child(proc)
                    except BaseException as cleanup_error:
                        error.add_note(f"Proton cleanup failed: {cleanup_error!r}")
                raise error
            if proc is not None:
                error = None
                graceful = False
                if previous is _RunnerState.READY:
                    try:
                        if proc.poll() is not None:
                            raise RuntimeError(
                                "Proton-PottsMPNN daemon exited before shutdown; "
                                f"return code {proc.returncode}."
                            )
                        self._write_request(proc, {"type": "shutdown"})
                        response = self._read_response(proc, 30.0)
                        if not isinstance(response, dict) or response.get("type") != "ok":
                            raise RuntimeError(
                                "Unexpected Proton-PottsMPNN daemon shutdown response: "
                                f"{response}"
                            )
                        with yield_cpu_slot(cleanup=True):
                            return_code = proc.wait(timeout=30.0)
                        if return_code != 0:
                            raise RuntimeError(
                                "Proton-PottsMPNN daemon shutdown returned code "
                                f"{return_code}."
                            )
                        graceful = True
                    except BaseException as shutdown_error:
                        error = shutdown_error
                if not graceful:
                    try:
                        self._stop_owned_child(proc)
                    except BaseException as cleanup_error:
                        if error is None:
                            if self._unknown is not None:
                                cleanup_error.add_note(f"Original request failure: {self._unknown!r}")
                            raise
                        error.add_note(f"Proton cleanup failed: {cleanup_error!r}")
                if error is not None:
                    raise error
                for name in ("stdin", "stdout"):
                    stream = getattr(proc, name, None)
                    if stream is not None:
                        stream.close()
            with self._state_lock:
                self._proc = None
                self._state = _RunnerState.CLOSED
            _unregister_shared_runner(self)
        finally:
            if locked:
                self._lock.release()
            self._close_lock.release()

    shutdown = close

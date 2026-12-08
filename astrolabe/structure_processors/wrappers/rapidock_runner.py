from __future__ import annotations

import atexit
import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List

from astrolabe.runtime.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime.stdio_daemon import json_line_request, positive_timeout, stop_owned_stdio_process
from astrolabe.mutators.state_protocol import (
    ScientificState, digest, fields, natural, file_reference, validate_reference,
)


_CACHE_PAYLOAD_VERSION = 7
_TRACKED_SOURCE_PATTERNS = (
    "*.py", "*.pyw", "*.pyc", "*.pyx", "*.pxd", "*.so", "*.so.*", "*.pyd",
    "*.yaml", "*.yml", "*.json", "*.toml", "*.sh",
)


@dataclass(frozen=True)
class _CoordinateInput:
    filename: str
    contents: bytes
    sha256: str

    @classmethod
    def capture(cls, source: str) -> _CoordinateInput:
        # RAPiDock uses the filename to distinguish a structure from a sequence.
        path = pathlib.Path(source).expanduser().resolve(strict=True)
        contents = path.read_bytes()
        return cls(path.name, contents, hashlib.sha256(contents).hexdigest())

    def stage(self, directory: pathlib.Path) -> dict[str, str]:
        directory.mkdir(parents=True)
        path = directory / self.filename
        path.write_bytes(self.contents)
        return {"path": str(path), "sha256": self.sha256}


def default_rapidock_daemon_script_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "rapidock_daemon.py"


class RAPiDockRunner:
    """Thin subprocess wrapper around a long-lived RAPiDock daemon."""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.python_bin = self._resolve_path(self._get("python_bin"), must_exist=True)
        self.repo_path = self._resolve_path(self._get("repo_path"), must_exist=True)
        self.model_dir = self._resolve_path(self._get("model_dir"), must_exist=True)
        self.ckpt = str(self._get("ckpt", "rapidock_global.pt"))
        ckpt_path = self.model_dir / self.ckpt
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Required RAPiDock checkpoint '{ckpt_path}' does not exist.")

        self.confidence_model_dir = self._get("confidence_model_dir")
        self.confidence_ckpt = str(self._get("confidence_ckpt", "best_model.pt"))
        self.device = self._get("device")
        self.daemon = bool(self._get("daemon", True))
        self.response_cache = bool(self._get("response_cache", True))
        self.num_samples_bank = int(self._get("num_samples_bank", self._get("num_samples", 5)))
        self.batch_size = int(self._get("batch_size", min(max(self.num_samples_bank, 1), 10)))
        self.inference_steps = int(self._get("inference_steps", 20))
        self.actual_steps = self._get("actual_steps")
        self.no_final_step_noise = bool(self._get("no_final_step_noise", False))
        self.scoring_function = self._get("scoring_function")
        self.fastrelax = bool(self._get("fastrelax", False))
        self.save_visualisation = bool(self._get("save_visualisation", False))
        self.cpu = int(self._get("cpu", os.cpu_count() or 1))
        self.conformation_type = str(self._get("conformation_type", "E"))
        self.conformation_partial = self._get("conformation_partial")

        response_cache_dir = self._get("response_cache_dir")
        if response_cache_dir in (None, "", "null", "None"):
            response_cache_dir = pathlib.Path("~/.cache/gh/rapidock_runner").expanduser()
        self.response_cache_dir = self._resolve_path(response_cache_dir, must_exist=False)
        self.response_cache_dir.mkdir(parents=True, exist_ok=True)

        work_dir = self._get("work_dir")
        if work_dir in (None, "", "null", "None"):
            work_dir = self.response_cache_dir / "banks"
        self.work_dir = self._resolve_path(work_dir, must_exist=False)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        daemon_script_path = self._get("daemon_script_path")
        if daemon_script_path in (None, "", "null", "None"):
            daemon_script_path = default_rapidock_daemon_script_path()
        self.daemon_script_path = self._resolve_path(daemon_script_path, must_exist=True)

        self._proc: subprocess.Popen | None = None
        self._resident_assets = None
        self._resident_source = None
        self._bytecode_cache = None
        self._asset_references = {}
        self._unknown: RequestOutcomeUnknown | None = None
        self._last_request_id: str | None = None
        self._cleanup_pending = False
        self.request_timeout = positive_timeout(self._get("request_timeout"))
        self.startup_timeout = positive_timeout(self._get("startup_timeout"), default=600.0)
        self._lock = threading.RLock()
        self._response_cache_mem: Dict[str, dict] = {}
        self._cursor_mem: Dict[str, int] = {}
        self.last_runtime_status: Dict[str, Any] | None = None
        atexit.register(self.shutdown)

    def _require_quiescent(self):
        if self._unknown is not None:
            raise self._unknown
        if self._cleanup_pending:
            raise ValueError("RAPiDock cleanup is unresolved")

    def _state_identity(self, binding, assets, source):
        return {"binding": binding, "bank_format": _CACHE_PAYLOAD_VERSION,
                "model_assets": assets, "source": source, "params": self._dock_params(),
                "repo_path": str(self.repo_path), "model_dir": str(self.model_dir),
                "ckpt": self.ckpt, "confidence_model_dir": self.confidence_model_dir,
                "confidence_ckpt": self.confidence_ckpt, "device": self.device,
                "response_cache": self.response_cache}

    def snapshot_state(self, *, binding):
        """Quiescent bank receipts; no daemon creation, ping or model loading.

        Bind the snapshot to the current model assets and source. Retain
        each bank's publication identity and cursor across revisions.
        """
        with self._lock:
            self._require_quiescent()
            assets, observation = self._model_assets()
            source = self._source_cache_metadata()
            banks = {}
            for key, bank in self._response_cache_mem.items():
                self._validate_bank(key, bank)
                banks[key] = {**bank, "cursor": self._cursor_mem.get(key, 0)}
            self._check_model_assets(observation)
            self._check_source(source)
            return ScientificState.create(
                "rapidock-bank", self._state_identity(binding, assets, source), {"banks": banks})

    def export_state(self):
        return self.snapshot_state(binding={}).to_dict()

    def restore_state(self, state, *, binding=None):
        binding = {} if binding is None else binding
        with self._lock:
            self._require_quiescent()
            record = state.to_dict() if isinstance(state, ScientificState) else state
            if isinstance(record, dict) and record.get("protocol") == "rapidock-bank":
                identity = record.get("identity")
                if isinstance(identity, dict) and "bank_format" not in identity:
                    raise ValueError(
                        "Legacy RAPiDock bank state lacks checkpoint provenance; "
                        "the consumption cursor cannot be restored"
                    )
                if isinstance(identity, dict) and identity.get("bank_format") == 5:
                    raise ValueError(
                        "RAPiDock v5 bank state lacks frozen request coordinates; "
                        "the consumption cursor cannot be restored"
                    )
                if isinstance(identity, dict) and identity.get("bank_format") == 6:
                    raise ValueError(
                        "RAPiDock v6 bank state cannot identify the source loaded by the daemon; "
                        "the consumption cursor cannot be restored"
                    )
            assets, observation = self._model_assets()
            source = self._source_cache_metadata()
            payload = ScientificState.validate(
                record, "rapidock-bank", self._state_identity(binding, assets, source))
            fields(payload, ("banks",))
            if not isinstance(payload["banks"], dict):
                raise ValueError("Invalid RAPiDock banks")
            banks, cursors = {}, {}
            for key, record in payload["banks"].items():
                fields(record, ("samples", "bank_id", "model_assets", "inputs", "source", "cursor"))
                if (not isinstance(key, str) or len(key) != 64
                        or not isinstance(record["samples"], list)
                        or natural(record["cursor"]) > len(record["samples"])):
                    raise ValueError("Invalid RAPiDock bank/consumption binding")
                bank = {field: value for field, value in record.items() if field != "cursor"}
                self._validate_bank(key, bank)
                banks[key] = bank
                cursors[key] = record["cursor"]
            self._check_model_assets(observation)
            self._check_source(source)
            self._response_cache_mem, self._cursor_mem = banks, cursors

    def _get(self, key: str, default=None):
        if hasattr(self.args, key):
            return getattr(self.args, key)
        if isinstance(self.args, dict):
            return self.args.get(key, default)
        return default

    def _resolve_path(self, value, *, must_exist: bool) -> pathlib.Path:
        if value is None:
            raise ValueError("Required RAPiDock runner argument is missing.")
        path = pathlib.Path(value).expanduser()
        if not path.is_absolute():
            path = (pathlib.Path.cwd() / path).resolve()
        if must_exist and not path.exists():
            raise FileNotFoundError(f"Required path '{path}' does not exist.")
        return path

    @staticmethod
    def _source_file_sha256(path: pathlib.Path) -> str | None:
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"RAPiDock source must be a regular file: {path}")
        return file_reference(path)["sha256"]

    def _model_asset_observation(self):
        """Observe the score and configured confidence files through their load paths."""
        paths = {
            "score_checkpoint": self.model_dir / self.ckpt,
            "score_config": self.model_dir / "model_parameters.yml",
        }
        if self.confidence_model_dir not in (None, "", "null", "None"):
            # The daemon resolves relative confidence paths in its repository cwd.
            confidence_dir = self.repo_path / pathlib.Path(self.confidence_model_dir).expanduser()
            paths["confidence_checkpoint"] = confidence_dir / self.confidence_ckpt
            paths["confidence_config"] = confidence_dir / "model_parameters.yml"

        observation = {}
        for role, path in paths.items():
            try:
                info = path.stat()
            except FileNotFoundError:
                if role.endswith("_checkpoint"):
                    raise FileNotFoundError(f"Required RAPiDock {role} is missing: {path}") from None
                observation[role] = (path, None)
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"RAPiDock {role} must be a regular file: {path}")
            observation[role] = (
                path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
        return observation

    def _model_assets(self):
        files = self._model_asset_observation()
        references = {}
        for role, (path, stamp) in files.items():
            if stamp is None:
                references[role] = None
                continue
            previous = self._asset_references.get(role)
            # Some filesystems report ctime at whole-second resolution. An
            # in-place rewrite in that second can leave every stat field equal.
            precise_ctime = stamp[-1] % 1_000_000_000 != 0
            if precise_ctime and previous is not None and previous[0] == files[role]:
                references[role] = previous[1]
            else:
                references[role] = file_reference(path)
        current_files = self._model_asset_observation()
        self._reject_changed_assets(
            role for role in files if files[role] != current_files[role]
        )
        self._asset_references = {
            role: (observed, references[role]) for role, observed in files.items()
        }
        return references, (files, references)

    @staticmethod
    def _reject_changed_assets(roles):
        changed = sorted(roles)
        if changed:
            raise ValueError(f"RAPiDock model assets changed during the operation: {', '.join(changed)}")

    def _check_model_assets(self, expected):
        expected_files, expected_references = expected
        references, (files, _) = self._model_assets()
        self._reject_changed_assets(
            role for role in expected_files.keys() | files.keys()
            if files.get(role) != expected_files.get(role)
            or references.get(role) != expected_references.get(role)
        )

    def _has_git_worktree_marker(self) -> bool:
        # Inspect both the configured path and the directory that Git reaches
        # through it. A worktree can have a .git file or directory.
        for root in {self.repo_path, self.repo_path.resolve()}:
            for directory in (root, *root.parents):
                marker = directory / ".git"
                try:
                    mode = marker.lstat().st_mode
                except FileNotFoundError:
                    continue
                # An empty container placeholder in an ancestor cannot
                # describe a checkout. Keep rejecting a broken local marker.
                if directory != root and stat.S_ISDIR(mode) and not any(marker.iterdir()):
                    continue
                return True
        return False

    def _source_cache_metadata(self) -> Dict[str, Any]:
        git = ["git", "-C", str(self.repo_path)]
        env = dict(os.environ, LC_ALL="C", GIT_OPTIONAL_LOCKS="0")
        try:
            head = subprocess.run(
                [*git, "rev-parse", "--revs-only", "HEAD"],
                capture_output=True, env=env,
            )
        except FileNotFoundError:
            # A binary with a missing interpreter can also raise ENOENT.
            if shutil.which("git", path=env.get("PATH")) is not None:
                raise
            head = None
        revision = None
        files = None
        if head is not None and head.returncode == 0:
            revision = head.stdout.decode("ascii").strip() or None
            # Include HEAD as well as the index. A staged removal can leave
            # an importable file in the worktree.
            tree = [f"--with-tree={revision}"] if revision is not None else []
            tracked = subprocess.run(
                [*git, "ls-files", "-z", "--cached", *tree, "--", *_TRACKED_SOURCE_PATTERNS],
                capture_output=True, env=env, check=True,
            )
            paths = set(tracked.stdout.split(b"\0")) - {b""}
            # Read worktree bytes even for clean-index paths. Git's dirtiness
            # and stat cache cannot distinguish some same-size rewrites.
            files = {
                os.fsdecode(path): self._source_file_sha256(self.repo_path / os.fsdecode(path))
                for path in sorted(paths)
            }
        else:
            missing_git = head is None
            diagnostic = (
                "Git executable was not found on PATH"
                if missing_git else os.fsdecode(head.stderr).strip()
            )
            source_only_candidate = (
                missing_git or diagnostic.startswith("fatal: not a git repository (or any")
            )
            if not source_only_candidate or self._has_git_worktree_marker():
                raise ValueError(
                    f"Cannot enumerate tracked RAPiDock source at {self.repo_path}: {diagnostic}"
                )

        entrypoints = {
            self.repo_path / "RAPiDock" / "API.py",
            self.repo_path / "inference.py",
            self.daemon_script_path,
            default_rapidock_daemon_script_path().with_name("rapidock_runtime.py"),
            self.daemon_script_path.resolve().with_name("rapidock_runtime.py"),
        }
        return {
            "revision": revision,
            "tracked_source_sha256": digest(files) if files is not None else None,
            "entrypoints": {
                str(path): self._source_file_sha256(path) for path in sorted(entrypoints)
            },
        }

    def _check_source(self, expected: dict) -> None:
        current = self._source_cache_metadata()
        if current != expected:
            raise ValueError(f"RAPiDock source changed during the operation: {self.repo_path}")

    def _dock_params(self) -> Dict[str, Any]:
        params = {
            "num_samples_bank": int(self.num_samples_bank),
            "batch_size": int(self.batch_size),
            "inference_steps": int(self.inference_steps),
            "actual_steps": (
                None if self.actual_steps in (None, "", "null", "None") else int(self.actual_steps)
            ),
            "no_final_step_noise": bool(self.no_final_step_noise),
            "scoring_function": self.scoring_function,
            "fastrelax": bool(self.fastrelax),
            "save_visualisation": bool(self.save_visualisation),
            "cpu": int(self.cpu),
            "conformation_type": str(self.conformation_type),
            "conformation_partial": self.conformation_partial,
        }
        return params

    def _cache_key(self, *, coordinates: dict[str, _CoordinateInput], assets: dict,
                   source: dict) -> str:
        payload = {
            "version": _CACHE_PAYLOAD_VERSION,
            "model_assets": assets,
            "source": source,
            "inputs": {
                role: {"sha256": coordinate.sha256, "suffix": pathlib.Path(coordinate.filename).suffix}
                for role, coordinate in coordinates.items()
            },
            "repo_path": str(self.repo_path),
            "model_dir": str(self.model_dir),
            "ckpt": self.ckpt,
            "device": None if self.device in (None, "", "null", "None") else str(self.device),
            "confidence_model_dir": (
                None
                if self.confidence_model_dir in (None, "", "null", "None")
                else str(self.confidence_model_dir)
            ),
            "confidence_ckpt": self.confidence_ckpt,
            "params": self._dock_params(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> pathlib.Path:
        return self.response_cache_dir / f"{key}.json"

    @staticmethod
    def _validate_staged_coordinates(inputs) -> None:
        fields(inputs, ("protein", "peptide"))
        for role, reference in inputs.items():
            try:
                validate_reference(reference)
            except (OSError, ValueError) as error:
                raise ValueError(f"cannot verify frozen {role} coordinates: {error}") from error

    def _validate_bank(self, key, bank) -> List[str]:
        try:
            fields(bank, ("samples", "bank_id", "model_assets", "inputs", "source"))
            samples = bank["samples"]
            assets = bank["model_assets"]
            inputs = bank["inputs"]
            source = bank["source"]
            if (not isinstance(assets, dict) or not isinstance(source, dict)
                    or not isinstance(samples, list) or not samples
                    or bank["bank_id"] != digest([key, assets, source, inputs, samples])):
                raise ValueError("invalid model, source, request coordinate or ordered candidate binding")
            self._validate_staged_coordinates(inputs)
            paths = []
            for sample in samples:
                try:
                    paths.append(validate_reference(sample))
                except (OSError, ValueError) as error:
                    path = sample.get("path") if isinstance(sample, dict) else None
                    raise ValueError(f"cannot verify candidate {path}: {error}") from error
            return paths
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot verify RAPiDock bank {key}: {error}") from error

    def _load_cached_candidates(self, key: str, assets: dict, source: dict) -> List[str]:
        bank = self._response_cache_mem.get(key)
        if bank is None:
            path = self._cache_path(key)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return []
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read RAPiDock bank receipt {path}: {error}") from error
            # Legacy banks stay in their own key space. V6 could identify
            # frozen inputs, but not the source loaded by the daemon.
            if not isinstance(payload, dict) or payload.get("version") != _CACHE_PAYLOAD_VERSION:
                raise ValueError(f"Unsupported RAPiDock bank version at {path}")
            fields(payload, ("version", "bank"))
            bank = payload["bank"]
        candidates = self._validate_bank(key, bank)
        if bank["model_assets"] != assets:
            raise ValueError(f"RAPiDock bank {key} has a different model asset identity")
        if bank["source"] != source:
            raise ValueError(f"RAPiDock bank {key} has a different source identity")
        self._response_cache_mem[key] = bank
        return candidates

    def _store_cached_candidates(self, key: str, samples: list[dict], assets: dict, source: dict,
                                 inputs: dict) -> None:
        bank = {"samples": samples, "bank_id": digest([key, assets, source, inputs, samples]),
                "model_assets": assets, "source": source, "inputs": inputs}
        payload = {"version": _CACHE_PAYLOAD_VERSION, "bank": bank}
        path = self._cache_path(key)
        tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(str(tmp_path), str(path))
        self._response_cache_mem[key] = bank
        self._cursor_mem[key] = 0

    def _ensure_daemon(self, observation, source: dict) -> subprocess.Popen:
        self._require_quiescent()
        self._check_model_assets(observation)
        if (self._proc is not None and self._proc.poll() is None
                and self._resident_assets == observation and self._resident_source == source):
            return self._proc
        if self._proc is not None:
            self.shutdown()
            self._check_model_assets(observation)
        self._check_source(source)

        # -B alone would still read timestamp-valid bytecode from the repo.
        bytecode_cache = tempfile.TemporaryDirectory(prefix="rapidock-pycache-")
        cmd = [
            str(self.python_bin),
            "-u",
            "-B",
            "-X",
            f"pycache_prefix={bytecode_cache.name}",
            str(self.daemon_script_path),
            "--repo-path",
            str(self.repo_path),
            "--model-dir",
            str(self.model_dir),
            "--ckpt",
            str(self.ckpt),
        ]
        if self.daemon_script_path.resolve() == default_rapidock_daemon_script_path():
            cmd.extend(["--isolated-bytecode-prefix", bytecode_cache.name])
        if self.confidence_model_dir not in (None, "", "null", "None"):
            cmd.extend(["--confidence-model-dir", str(self.confidence_model_dir)])
            cmd.extend(["--confidence-ckpt", str(self.confidence_ckpt)])
        if self.device not in (None, "", "null", "None"):
            cmd.extend(["--device", str(self.device)])

        try:
            proc = subprocess.Popen(
                args=cmd,
                cwd=str(self.repo_path),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except BaseException:
            bytecode_cache.cleanup()
            raise
        self._bytecode_cache = bytecode_cache
        self._proc = proc
        try:
            request_id = uuid.uuid4().hex
            response = self._daemon_exchange({"type": "ping", "id": request_id})
            if response.get("type") != "pong" or response.get("id") != request_id:
                raise RuntimeError(f"Unexpected RAPiDock daemon startup response: {response}")
            if response.get("model_ready") is False:
                detail = response.get("message") or "model is not ready"
                raise RuntimeError(f"RAPiDock daemon startup failed: {detail}")
            self._check_model_assets(observation)
            self._check_source(source)
            self._resident_assets = observation
            self._resident_source = source
            self.last_runtime_status = {
                key: response[key]
                for key in (
                    "runtime",
                    "source_revision",
                    "model_ready",
                    "load_count",
                    "load_attempts",
                    "confidence_model_ready",
                    "confidence_load_count",
                    "confidence_load_attempts",
                    "message",
                    "confidence_message",
                )
                if key in response
            }
        except Exception as error:
            try:
                self.shutdown()
            except Exception as cleanup_error:
                error.add_note(f"RAPiDock startup cleanup remains unresolved: {cleanup_error!r}")
            raise
        return proc

    def _daemon_exchange(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        proc = self._proc
        if proc is None:
            raise RuntimeError("RAPiDock daemon exited unexpectedly.")
        try:
            return json_line_request(
                proc, payload,
                timeout=self.request_timeout if payload.get("type") == "dock" else self.startup_timeout)
        except RequestOutcomeUnknown as error:
            self._unknown = error
            raise

    def _request_bank(self, *, name: str, coordinates: dict[str, _CoordinateInput],
                      observation, source: dict) -> tuple[dict, list[dict]]:
        request_id = uuid.uuid4().hex
        request_dir = self.work_dir / request_id
        # RAPiDock can search output_dir recursively for ranked PDBs.
        output_dir = request_dir / "outputs"
        output_dir.mkdir(parents=True)
        inputs = {
            role: coordinate.stage(request_dir / "inputs" / role)
            for role, coordinate in coordinates.items()
        }
        payload = {
            "type": "dock",
            "id": request_id,
            "tasks": [
                {
                    "name": str(name),
                    "protein_pdb": inputs["protein"]["path"],
                    "peptide_pdb": inputs["peptide"]["path"],
                    "output_dir": str(output_dir),
                }
            ],
            "params": self._dock_params(),
        }
        proc = self._ensure_daemon(observation, source)
        self._check_model_assets(observation)
        self._check_source(source)
        self._last_request_id = request_id
        response = self._daemon_exchange(payload)
        if response.get("type") != "result" or response.get("id") != request_id:
            self._unknown = RequestOutcomeUnknown(
                "Unexpected RAPiDock daemon response; not replayed",
                request_id=request_id, generation=str(proc.pid))
            raise self._unknown

        try:
            results = response.get("results") or []
            if not results:
                raise ValueError("RAPiDock daemon returned no results.")
            rows = results[0].get("candidates")
            if not isinstance(rows, list) or not rows:
                raise ValueError("RAPiDock daemon returned no candidate pdb paths.")
            samples = []
            for row in rows:
                path = row.get("peptide_pdb")
                if not isinstance(path, str) or not path:
                    raise ValueError("RAPiDock daemon returned an invalid candidate path.")
                # A custom daemon may only supply paths. The bundled daemon
                # supplies the file reference captured before replying.
                if "reference" in row:
                    reference = row["reference"]
                    if validate_reference(reference) != str(pathlib.Path(path).absolute()):
                        raise ValueError(f"RAPiDock candidate reference has a different path: {path}")
                else:
                    reference = file_reference(path)
                samples.append(reference)
            self._validate_staged_coordinates(inputs)
            # Confidence may load lazily inside this request. A changed file
            # in this window leaves the delivered computation unverifiable.
            self._check_model_assets(observation)
            self._check_source(source)
            return inputs, samples
        except Exception as error:
            self._unknown = RequestOutcomeUnknown(
                f"RAPiDock output validation failed; not replayed: {error}",
                request_id=request_id, generation=str(proc.pid))
            raise self._unknown from error

    def ping(self) -> str:
        with self._lock:
            self._require_quiescent()
            _, observation = self._model_assets()
            source = self._source_cache_metadata()
            self._ensure_daemon(observation, source)
            self._check_source(source)
            request_id = uuid.uuid4().hex
            response = self._daemon_exchange({"type": "ping", "id": request_id})
            if response.get("type") != "pong" or response.get("id") != request_id:
                raise RuntimeError(f"Unexpected RAPiDock ping response: {response}")
            if response.get("model_ready") is False:
                detail = response.get("message") or "model is not ready"
                raise RuntimeError(f"RAPiDock daemon is not ready: {detail}")
            self._check_source(source)
            self.last_runtime_status = {
                key: response[key]
                for key in (
                    "runtime",
                    "source_revision",
                    "model_ready",
                    "load_count",
                    "load_attempts",
                    "confidence_model_ready",
                    "confidence_load_count",
                    "confidence_load_attempts",
                    "message",
                    "confidence_message",
                )
                if key in response
            }
            return "pong"

    def _request_bank_with_retry(
        self, *, name: str, coordinates: dict[str, _CoordinateInput], observation, source: dict
    ) -> tuple[dict, list[dict]]:
        # Kept as a compatibility seam; retries belong to the durable owner.
        return self._request_bank(
            name=name, coordinates=coordinates, observation=observation, source=source)

    def _load_or_request_bank(
        self,
        *,
        key: str | None,
        assets: dict,
        source: dict,
        observation,
        name: str,
        coordinates: dict[str, _CoordinateInput],
        force_refresh: bool,
    ) -> List[str]:
        if key is not None and not force_refresh:
            candidates = self._load_cached_candidates(key, assets, source)
            if candidates:
                self._check_model_assets(observation)
                self._check_source(source)
                return candidates

        inputs, samples = self._request_bank_with_retry(
            name=name,
            coordinates=coordinates,
            observation=observation,
            source=source,
        )
        if key is not None:
            try:
                self._store_cached_candidates(key, samples, assets, source, inputs)
            except Exception as error:
                self._unknown = RequestOutcomeUnknown(
                    "RAPiDock computed bank but cache publication failed",
                    request_id=self._last_request_id, generation=str(self._proc.pid))
                raise self._unknown from error
        return [ref["path"] for ref in samples]

    def _bank_request(self, *, name: str, protein_pdb: str, peptide_pdb: str) -> dict:
        self._require_quiescent()
        coordinates = {"protein": _CoordinateInput.capture(protein_pdb),
                       "peptide": _CoordinateInput.capture(peptide_pdb)}
        assets, observation = self._model_assets()
        source = self._source_cache_metadata()
        key = (
            self._cache_key(coordinates=coordinates, assets=assets, source=source)
            if self.response_cache else None
        )
        return dict(key=key, assets=assets, source=source, observation=observation,
                    name=name, coordinates=coordinates)

    def dock_candidates(self, *, name: str, protein_pdb: str, peptide_pdb: str) -> List[str]:
        with self._lock:
            request = self._bank_request(name=name, protein_pdb=protein_pdb, peptide_pdb=peptide_pdb)
            return self._load_or_request_bank(**request, force_refresh=False)

    def dock_candidate(self, *, name: str, protein_pdb: str, peptide_pdb: str) -> str:
        with self._lock:
            request = self._bank_request(name=name, protein_pdb=protein_pdb, peptide_pdb=peptide_pdb)
            key = request["key"]
            candidates = self._load_or_request_bank(**request, force_refresh=False)
            if key is None:
                return candidates[0]
            cursor = self._cursor_mem.get(key, 0)
            if cursor >= len(candidates):
                candidates = self._load_or_request_bank(**request, force_refresh=True)
                cursor = 0

            candidate = candidates[cursor]
            self._cursor_mem[key] = cursor + 1
            return candidate

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is None:
                return
            self._cleanup_pending = True
            stop_owned_stdio_process(proc)
            self._proc = None
            self._resident_assets = None
            self._resident_source = None
            self._cleanup_pending = False
            self._bytecode_cache.cleanup()
            self._bytecode_cache = None

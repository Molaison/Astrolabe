from __future__ import annotations

import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from string import Formatter
from typing import Any, Callable, Mapping

from astrolabe.mutators.runtime_stages import device_guard

import numpy as np
from omegaconf import OmegaConf

from astrolabe.runtime.model_execution import (
    ExecutionMode,
    NativeModelClient,
    capture_random_state,
    execution_mode,
    restore_random_state,
)
from astrolabe.mutators.wrappers.dynamicmpnn_multichain import FACTORY as MULTICHAIN_FACTORY
from astrolabe.mutators.wrappers.native_dynamicmpnn import (
    DYNAMICMPNN_DAEMON_FACTORY,
    create_handler as create_dynamicmpnn_handler,
)


class DynamicMPNNRunner:
    """Adapter for Alex-Abrudan/DynamicMPNN.

    The real DynamicMPNN project is an external GVP-GNN inverse-folding model.  This
    adapter deliberately does not reuse LigandMPNN. Daemon execution requires a
    typed backend_factory that loads one persistent object or callable in the
    child. Existing backend_callable and command_template configurations remain
    available only through explicit in_process compatibility. torch_device
    defaults to None. A custom factory that uses CUDA must declare and support
    torch_device explicitly.

    For unified proposals a resident factory receives `manifest["proposal"]`
    with the explicit seed and expected state paths/axes. It returns normalized
    `sampling_probs`, `native_alphabet`, and actual `native_axes` keyed by
    assembly, each with the `residue_ids` and `input_sequence` in the common
    row order. The optional `native_sample_count` counts backend draws, not
    probability planes. A legacy array-only factory remains valid outside the
    unified path; it cannot certify the identity of those rows. The built-in
    `dynamicmpnn_multichain:create_backend` restricts its native axis to one
    shared target chain per state; all other coordinate chains are fixed.
    """

    def __init__(self, config: Mapping[str, Any] | Any):
        cfg = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config or {})
        self.output_dir = Path(str(cfg.get("output_dir") or cfg.get("out_folder") or "dynamicmpnn_outputs"))
        self.mode = execution_mode(cfg.get("execution_mode"))
        self.backend_factory = cfg.get("backend_factory")
        self.builtin_multichain = self.backend_factory in {
            MULTICHAIN_FACTORY, MULTICHAIN_FACTORY.replace(":", "."),
        } if isinstance(self.backend_factory, str) else False
        self.torch_device = cfg.get("torch_device")
        self.backend_callable = cfg.get("backend_callable")
        self.command_template = cfg.get("command_template")
        self.repo_path = cfg.get("repo_path")
        self.checkpoint = cfg.get("checkpoint") or cfg.get("model_ref")
        self.temperature = float(cfg.get("temperature", 0.3))
        self.num_samples = int(cfg.get("num_samples", 1))
        self.probabilities_path = str(cfg.get("probabilities_path", "probabilities.npy"))
        self.probabilities_key = str(cfg.get("probabilities_key", "probabilities"))
        self.timeout = cfg.get("timeout", None)
        self.extra_env = dict(cfg.get("env") or {})
        if self.builtin_multichain:
            # The selected interpreter owns its graph packages. Inheriting
            # the coordinator's PYTHONPATH can put the SIF's newer PyG ahead
            # of a compatible venv. OwnedModelDaemon supplies Astrolabe's
            # source path; the factory adds the pinned DynamicMPNN checkout.
            self.extra_env.setdefault("PYTHONPATH", "")
        self._run_index = 0
        self._resident_client = None
        self._in_process_handler = None
        self.model_metadata = {
            "backend": "dynamicmpnn",
            "residency": "one_shot" if self.command_template and not (self.backend_factory or self.backend_callable) else "unknown",
            "device": "unknown",
        }
        if self.backend_factory is not None and not isinstance(
            self.backend_factory, str
        ):
            raise TypeError("DynamicMPNN backend_factory must be an import path.")
        request_only_keys = {
            "backend_callable",
            "command_template",
            "env",
            "execution_mode",
            "num_samples",
            "out_folder",
            "output_dir",
            "probabilities_key",
            "probabilities_path",
            "python_bin",
            "request_timeout",
            "timeout",
        }
        self._backend_settings = {
            str(key): value
            for key, value in cfg.items()
            if key not in request_only_keys
        }
        self._backend_settings.update(
            {
                "backend_factory": str(self.backend_factory or ""),
                "checkpoint": self.checkpoint,
                "temperature": self.temperature,
                "torch_device": self.torch_device,
            }
        )

        if self.builtin_multichain and self.mode is not ExecutionMode.DAEMON:
            raise ValueError("The built-in DynamicMPNN multi-chain factory requires daemon execution")
        if self.mode is ExecutionMode.DAEMON:
            if not self.backend_factory:
                if self.backend_callable:
                    detail = (
                        "backend_callable runs in the current process and cannot "
                        "guarantee resident weights."
                    )
                elif self.command_template:
                    detail = (
                        "command_template launches an external command and cannot "
                        "guarantee resident weights."
                    )
                else:
                    detail = "No resident backend was configured."
                raise RuntimeError(
                    "DynamicMPNN execution_mode='daemon' requires backend_factory. "
                    f"{detail} Set ASTROLABE_MODEL_EXECUTION=in_process or "
                    "execution_mode='in_process' only for explicit compatibility."
                )
            request_timeout = cfg.get("request_timeout")
            if request_timeout is None:
                request_timeout = self.timeout
            self._resident_client = NativeModelClient(
                "dynamicmpnn",
                DYNAMICMPNN_DAEMON_FACTORY,
                self._backend_settings,
                python_bin=cfg.get("python_bin") or sys.executable,
                cwd=str(self.repo_path) if self.repo_path else None,
                env=self.extra_env,
                poolable=not self.builtin_multichain,
                explicit_seed_only=self.builtin_multichain,
                request_timeout=(
                    float(request_timeout) if request_timeout is not None else None
                ),
            )
            self.model_metadata = self._resident_client.metadata
        elif self.backend_factory:
            self._in_process_handler = create_dynamicmpnn_handler(
                self._backend_settings
            )
            description = self._in_process_handler({"operation": "describe"})
            self.model_metadata = description["metadata"]
            restore_random_state(description["random_state"])

    def design_sequences(self, **features):
        proposal = features.get("proposal")
        if self.builtin_multichain and proposal is None:
            raise ValueError("The built-in DynamicMPNN multi-chain factory requires a unified proposal")
        if proposal is not None and (self.mode is not ExecutionMode.DAEMON or not self.backend_factory):
            raise ValueError("DynamicMPNN unified proposals require a resident backend_factory")
        pdb_paths = self._load_pdb_paths(features)
        if len(pdb_paths) < 2:
            raise ValueError(
                "DynamicMPNN requires multiple conformations for joint inference; "
                "got fewer than two PDB paths."
            )

        run_dir = self.output_dir / f"run_{self._run_index:04d}"
        self._run_index += 1
        run_dir.mkdir(parents=True, exist_ok=True)
        probabilities_file = run_dir / self.probabilities_path
        manifest = self._build_manifest(features, pdb_paths, run_dir, probabilities_file)

        if self.backend_factory:
            result = self._request_resident(manifest, features)
            if proposal is not None:
                required = {"sampling_probs", "native_axes", "native_alphabet"}
                if not isinstance(result, Mapping) or not required.issubset(result):
                    raise ValueError(
                        "DynamicMPNN proposal factory must return sampling_probs, "
                        "native_axes and native_alphabet; bare tensors do not certify row identity"
                    )
                sampling_probs = self._validate_probabilities(
                    result["sampling_probs"], Path("<resident DynamicMPNN probabilities>")
                )
                native_sample_count = result.get("native_sample_count")
                if (native_sample_count is not None and
                        (type(native_sample_count) is not int or native_sample_count < 0)):
                    raise ValueError("Invalid DynamicMPNN native sample count")
                output = {
                    "sampling_probs": sampling_probs,
                    "native_axes": result["native_axes"],
                    "native_alphabet": result["native_alphabet"],
                    "native_sample_count": native_sample_count,
                }
                if self.builtin_multichain:
                    from astrolabe.mutators.native_daemons import proposal_daemon_receipt

                    if result.get("native_scope") != "shared_target_chain":
                        raise ValueError("The native DynamicMPNN shared-target scope is missing")
                    output["native_scope"] = result["native_scope"]
                    output["native_fixed_sites_verified"] = result["native_fixed_sites_verified"]
                    output["proposal_receipt"] = proposal_daemon_receipt(self._resident_client)
                return output
            sampling_probs = self._validate_probabilities(
                result, Path("<resident DynamicMPNN probabilities>")
            )
            return {
                "sampling_probs": sampling_probs,
                "dynamicmpnn_backend": "Alex-Abrudan/DynamicMPNN",
                "dynamicmpnn_backend_mode": self.mode.value,
                "dynamicmpnn_backend_factory": str(self.backend_factory),
            }

        if self.backend_callable:
            callable_fn = self._resolve_callable(self.backend_callable)
            with device_guard("dynamicmpnn", identity=str(self.checkpoint)):
                sampling_probs = self._validate_probabilities(
                    callable_fn(manifest=manifest, features=features),
                    Path("<in-process DynamicMPNN probabilities>"),
                )
            return {
                "sampling_probs": sampling_probs,
                "dynamicmpnn_backend": "Alex-Abrudan/DynamicMPNN",
                "dynamicmpnn_backend_mode": "in_process",
            }

        if not self.command_template:
            raise RuntimeError(
                "DynamicMPNN mutator is configured for the real Alex-Abrudan/DynamicMPNN "
                "backend, but neither backend_factory nor a compatibility backend "
                "is configured."
            )

        probabilities_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "dynamicmpnn_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        command = self._format_command(manifest_path, run_dir, probabilities_file)
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in self.extra_env.items()})
        with device_guard("dynamicmpnn", identity=str(self.checkpoint)):
            subprocess.run(
                command,
                shell=True,
                cwd=str(self.repo_path) if self.repo_path else None,
                env=env,
                check=True,
                timeout=float(self.timeout) if self.timeout else None,
            )

        sampling_probs = self._read_probabilities(probabilities_file)
        return {
            "sampling_probs": sampling_probs,
            "dynamicmpnn_probabilities": str(probabilities_file),
            "dynamicmpnn_manifest": str(manifest_path),
            "dynamicmpnn_command": command,
            "dynamicmpnn_backend": "Alex-Abrudan/DynamicMPNN",
            "dynamicmpnn_backend_mode": "subprocess",
        }

    def _request_resident(
        self,
        manifest: Mapping[str, Any],
        features: Mapping[str, Any],
    ):
        payload = {
            "manifest": dict(manifest),
            "features": dict(features),
        }
        if self._resident_client is not None:
            return self._resident_client.request(payload)
        response = self._in_process_handler(
            {
                "operation": "infer",
                "payload": payload,
                "random_state": capture_random_state(),
            }
        )
        restore_random_state(response["random_state"])
        if not response["ok"]:
            raise RuntimeError(
                f"{response['error_type']}: {response['error']}"
            )
        return response["result"]

    def shutdown(self) -> None:
        if self._resident_client is not None:
            self._resident_client.shutdown()

    @property
    def pid(self) -> int | None:
        return self._resident_client.pid if self._resident_client is not None else None

    @staticmethod
    def _resolve_callable(value) -> Callable[..., Any]:
        if callable(value):
            return value
        if not isinstance(value, str) or not value.strip():
            raise TypeError("DynamicMPNN backend_callable must be a callable or import path.")
        module_name, sep, attr_name = value.strip().partition(":")
        if not sep:
            module_name, _, attr_name = value.strip().rpartition(".")
        if not module_name or not attr_name:
            raise ValueError(
                "DynamicMPNN backend_callable must use 'module:function' or 'module.function'."
            )
        fn = getattr(importlib.import_module(module_name), attr_name)
        if not callable(fn):
            raise TypeError(f"DynamicMPNN backend_callable is not callable: {value!r}")
        return fn

    def _format_command(self, manifest_path: Path, run_dir: Path, probabilities_file: Path) -> str:
        values = {
            "manifest": shlex.quote(str(manifest_path)),
            "out_dir": shlex.quote(str(run_dir)),
            "probabilities": shlex.quote(str(probabilities_file)),
            "checkpoint": shlex.quote(str(self.checkpoint or "")),
            "temperature": str(self.temperature),
            "num_samples": str(self.num_samples),
        }
        fields = {field_name for _, field_name, _, _ in Formatter().parse(str(self.command_template)) if field_name}
        missing = sorted(fields - set(values))
        if missing:
            raise ValueError(f"Unsupported DynamicMPNN command_template fields: {missing}")
        return str(self.command_template).format(**values)

    def _build_manifest(
        self,
        features: Mapping[str, Any],
        pdb_paths: list[str],
        run_dir: Path,
        probabilities_file: Path,
    ) -> dict[str, Any]:
        manifest = {
            "backend": "Alex-Abrudan/DynamicMPNN",
            "pdb_paths": pdb_paths,
            "fixed_residues_multi": self._load_mapping(features.get("fixed_residues_multi")),
            "redesigned_residues_multi": self._load_mapping(features.get("redesigned_residues_multi")),
            "chain_ids": features.get("parse_these_chains_only") or None,
            "temperature": self.temperature,
            "num_samples": self.num_samples,
            "checkpoint": self.checkpoint,
            "out_dir": str(run_dir),
            "probabilities_path": str(probabilities_file),
            "probabilities_key": self.probabilities_key,
        }
        if features.get("proposal") is not None:
            manifest["proposal"] = features["proposal"]
        return manifest

    @staticmethod
    def _load_pdb_paths(features: Mapping[str, Any]) -> list[str]:
        if features.get("pdb_path_multi"):
            values = features["pdb_path_multi"]
            if isinstance(values, (list, tuple)):
                return [str(path) for path in values]
            with open(values, "r", encoding="utf-8") as fh:
                return [str(x) for x in json.load(fh)]
        if features.get("pdb_path"):
            return [str(features["pdb_path"])]
        raise ValueError("DynamicMPNN features require pdb_path_multi or pdb_path.")

    @staticmethod
    def _load_mapping(value):
        if not value:
            return {}
        if isinstance(value, dict):
            return value
        with open(value, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def _read_probabilities(self, path: Path) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(f"DynamicMPNN raw probability file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                if self.probabilities_key not in data:
                    raise KeyError(
                        f"DynamicMPNN probability archive {path} lacks key "
                        f"{self.probabilities_key!r}; available keys: {sorted(data.files)}"
                    )
                arr = data[self.probabilities_key]
        elif suffix == ".json":
            arr = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=float)
        else:
            raise ValueError(
                f"Unsupported DynamicMPNN probability file suffix {suffix!r}; "
                "write .npy, .npz, or .json probabilities."
            )
        return self._validate_probabilities(arr, path)

    @staticmethod
    def _validate_probabilities(arr, path: Path) -> np.ndarray:
        probs = np.asarray(arr, dtype=float)
        if probs.ndim == 2:
            probs = probs[None, ...]
        if probs.ndim != 3 or probs.shape[-1] != 20:
            raise ValueError(
                f"DynamicMPNN probabilities must have shape [samples, residues, 20] "
                f"or [residues, 20], got {probs.shape} from {path}."
            )
        if not np.all(np.isfinite(probs)):
            raise ValueError(f"DynamicMPNN probabilities contain non-finite values: {path}")
        if np.any(probs < 0.0):
            raise ValueError(f"DynamicMPNN probabilities contain negative values: {path}")
        row_sums = probs.sum(axis=-1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            raise ValueError(
                f"DynamicMPNN probabilities must sum to 1 over amino acids; "
                f"observed min/max sums {row_sums.min():.6g}/{row_sums.max():.6g} in {path}."
            )
        return probs

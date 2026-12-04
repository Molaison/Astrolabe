#!/usr/bin/env python3
from __future__ import annotations

import inspect
import json
import os
import random
import subprocess
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

# This entrypoint is also launched by absolute filename in a separate vendor
# interpreter. Its cwd alone does not make the Astrolabe package importable.
_ASTROLABE_ROOT = str(Path(__file__).resolve().parents[3])
if _ASTROLABE_ROOT not in sys.path:
    sys.path.insert(0, _ASTROLABE_ROOT)

_REQUEST_ONLY_META_KEYS = frozenset(
    {
        "template_selection",
        "ground_truth_conformer_selection",
        "fixed_ligands",
        "add_missing_atoms",
    }
)


def _config_cache_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


def _load_rf3_inference_engine(repo_path: str | Path, *, patched_interpreter=False):
    if not patched_interpreter:
        sys.modules.pop("rf3", None)

    repo_root = Path(repo_path).expanduser().resolve()
    import_roots = (
        repo_root / "src",
        repo_root / "models" / "rf3" / "src",
    )
    for import_root in () if patched_interpreter else import_roots:
        import_root_str = str(import_root)
        if import_root.exists() and import_root_str not in sys.path:
            sys.path.insert(0, import_root_str)

    from rf3.inference_engines.rf3 import RF3InferenceEngine

    return RF3InferenceEngine


def _require_stock_repo(repo_path, request):
    required = request["model_identity"].rsplit("@", 1)[-1]
    source = Path(repo_path).expanduser().resolve()
    observed = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    if observed != [str(source), required]:
        raise ValueError(
            f"RF3 exact requires Foundry {required}; configured repo_path {source} "
            f"resolved to {observed[-1] if observed else 'no Git revision'}"
        )
    if subprocess.run(
        ["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "models/rf3", "src/foundry"],
        check=False,
    ).returncode != 0:
        raise ValueError(f"RF3 exact cannot replace a locally edited Foundry model at {source}")


def _require_patched_engine(kit, engine):
    site_packages = kit.status().get("site_packages")
    engine_file = Path(inspect.getfile(type(engine))).resolve()
    if not site_packages or not engine_file.is_relative_to(Path(site_packages).resolve() / "rf3"):
        raise ValueError(f"RF3 exact engine was not imported from the kit's patched interpreter: {engine_file}")


def _accepts_keyword(callable_obj: Any, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return keyword in signature.parameters


def _write(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _capture_rng_state():
    import torch

    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
    return {
        "python_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "torch_state": torch.get_rng_state().clone(),
        "cuda_states": cuda_states,
    }


def _restore_rng_state(snapshot: dict[str, Any]) -> None:
    import torch

    random.setstate(snapshot["python_state"])
    np.random.set_state(snapshot["numpy_state"])
    torch.set_rng_state(snapshot["torch_state"].clone())
    cuda_states = snapshot.get("cuda_states")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.clone() for state in cuda_states])


def main() -> int:
    # The provider probes rf3 before the engine import. The wrapper's rf3.py
    # would shadow the installed Foundry package in that probe.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != script_dir]
    engine_cache: dict[str, dict[str, Any]] = {}
    bound_request, provider_report = None, None

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            _write({"type": "error", "message": f"invalid json: {exc}"})
            continue

        msg_type = message.get("type")
        if msg_type == "shutdown":
            _write({"type": "ok", "message": "bye"})
            return 0
        if msg_type != "infer":
            _write({"type": "error", "message": f"unknown type: {msg_type}"})
            continue

        request_id = str(message.get("id") or "")
        config = dict(message.get("config") or {})
        config.pop("python_bin", None)
        for key in _REQUEST_ONLY_META_KEYS:
            config.pop(key, None)
        if config.get("fallback_conformer_to_input_coords") is None:
            config.pop("fallback_conformer_to_input_coords", None)
        repo_path = config.pop("repo_path", None)
        if not repo_path:
            _write(
                {
                    "type": "result",
                    "id": request_id,
                    "status": "failed",
                    "error": "ValueError: RF3 config requires `repo_path`.",
                }
            )
            continue

        try:
            provider_request = message.get("execution_provider")
            if engine_cache and provider_request != bound_request:
                raise ValueError("RF3 provider changed after the first model initialization")
            cache_key = _config_cache_key({"repo_path": str(repo_path), **config})
            cached = engine_cache.get(cache_key)
            # A provider may print its activation lines to stdout. Keep the
            # existing JSON request protocol distinct from those diagnostics.
            diagnostics = redirect_stdout(sys.stderr) if provider_request else nullcontext()
            if cached is None:
                from astrolabe.evaluators.runtime_stages import resident_engine_kernel

                with diagnostics:
                    if provider_request is None:
                        build_engine = _load_rf3_inference_engine(repo_path)
                    else:
                        _require_stock_repo(repo_path, provider_request)

                        def build_engine(**settings):
                            import rosettafold3_opt

                            engine_cls = _load_rf3_inference_engine(repo_path, patched_interpreter=True)
                            engine = engine_cls(**settings)
                            _require_patched_engine(rosettafold3_opt, engine)
                            return engine

                    activation_request = provider_request if provider_report is None else None
                    engine, kernel = resident_engine_kernel(
                        build_engine, config, provider_request=activation_request,
                    )
                    if activation_request is not None:
                        provider_report = kernel.metadata["execution_provider"]
                        bound_request = provider_request
                cached = {
                    "engine": engine,
                    "kernel": kernel,
                    "post_init_rng_state": _capture_rng_state(),
                }
                engine_cache[cache_key] = cached

            _restore_rng_state(cached["post_init_rng_state"])
            run_kwargs = {
                "inputs": Path(str(message["prepared_input_path"])),
                "out_dir": Path(str(message["output_dir"])),
                "annotate_b_factor_with_plddt": True,
                "template_selection": list(message.get("template_selection") or []),
                "ground_truth_conformer_selection": list(
                    message.get("ground_truth_conformer_selection") or []
                ),
            }
            if _accepts_keyword(cached["engine"].run, "add_missing_atoms"):
                run_kwargs["add_missing_atoms"] = bool(
                    message.get("add_missing_atoms", True)
                )
            with diagnostics:
                replace_selections = message.get("ground_truth_conformer_replace")
                if replace_selections:
                    from astrolabe.evaluators.wrappers.rf3_conformer import prepare_replaced_conformers

                    prepare_replaced_conformers(run_kwargs, replace_selections)
                from astrolabe.evaluators.rf3_samples import capture_rf3_confidence

                with capture_rf3_confidence(cached["engine"].run, message.get("capture_confidence", False)):
                    cached["kernel"](run_kwargs)
            evidence = {}
            if os.environ.get("ASTROLABE_MODEL_REQUEST_TRACE_PATH"):
                evidence["runtime_lifecycle"] = cached["kernel"].metadata["runtime_lifecycle"]
            _write({
                "type": "result", "id": request_id, "status": "success",
                **({"execution_provider": provider_report} if provider_report is not None else {}),
                **evidence,
            })
        except Exception as exc:
            _write(
                {
                    "type": "result",
                    "id": request_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

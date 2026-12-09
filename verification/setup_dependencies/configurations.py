"""Replay the setup and composition entry points for every Git-tracked config file."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any


_INPUT_SECTIONS = ("seqs", "types", "homologies", "named_files", "structure_start", "initializer.structure")
_TASK_INPUT_SECTIONS = {"benchmark_channel_v1_refine": ("loss.loss_terms.channel_hole",)}
_INPUT_ENV = re.compile(r"\$\{oc\.env:([A-Z_][A-Z_0-9]*)\}")
_OVERLAY_PARENTS = {
    "pipeline_overlap": "beam_refinement",
    "profiling": "profiling_cpu_example",
}


@dataclass(frozen=True)
class SetupCase:
    role: str
    task: str
    overlay: str | None = None
    env: str | None = None
    protocol: str | None = None


def _finding(path: str, kind: str, message: str, **evidence) -> dict:
    return {"id": f"configurations/{path}/{kind}", "path": path, "message": message, **evidence}


def _tracked_configs(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--deduplicate", "--", "config/"],
        cwd=root, check=True, stdout=subprocess.PIPE,
    )
    return sorted(os.fsdecode(path) for path in result.stdout.split(b"\0") if path)


def _setup_case(path: str, raw: dict, templates: list[str], protocols: set[str]) -> SetupCase:
    prefix, stem = str(Path(path).parent), Path(path).stem
    if path in {"config/env.yaml", "config/env_container.yaml"}:
        return SetupCase("environment_default", "container_protenix_smoke", env=stem)
    if prefix == "config/env" and Path(path).suffix == ".yaml":
        return SetupCase("environment_group", "container_protenix_smoke", env=stem)
    if prefix == "config/components" and raw:
        return SetupCase("component_defaults", "base")
    if prefix == "config/paper":
        protocol = stem.replace("_", "-")
        if protocol in protocols:
            return SetupCase("paper_protocol", f"paper/{stem}", protocol=protocol)
        if isinstance(raw.get("defaults"), list):
            return SetupCase("paper_helper", f"paper/{stem}")
    if prefix == "config":
        if isinstance(raw.get("defaults"), list):
            role = {"base": "base_template", "rfd4_mol1_partial": "partial_method"}.get(stem, "task_template")
            return SetupCase(role, stem)
        if stem in _OVERLAY_PARENTS:
            return SetupCase("task_overlay", _OVERLAY_PARENTS[stem], overlay=path)
        if stem.endswith(".overlay"):
            # These input overlays append the parent task to the case name.
            parents = [name for name in templates if stem.removesuffix(".overlay").endswith("_" + name)]
            if parents:
                return SetupCase("task_overlay", max(parents, key=len), overlay=path)
    raise ValueError(f"no declared setup or composition entry point for {path}")


def _compose(root: Path, case: SetupCase):
    from astrolabe.cli.main import _compose_run_task, with_command_run_config

    if case.protocol:
        return with_command_run_config(_paper_command(root, case.protocol), lambda cfg: cfg)
    return _compose_run_task(argparse.Namespace(
        config_dir=str(root / "config"), task=case.task, standalone=None,
        overlay=str(root / case.overlay) if case.overlay else None, chdir=False,
        overrides=f"env={case.env}" if case.env else None,
        overrides_file=None, hydra_overrides=[],
    ))


def _paper_command(root: Path, protocol: str) -> list[str]:
    return ["--config-dir", str(root / "config"), "paper", "run", protocol, "--config-env", "env"]


def _setup_command(root: Path, case: SetupCase, install_root: Path) -> list[str]:
    if case.protocol:
        # This passes through the public command registration and delegates to installer --plan.
        return [
            sys.executable, "-B", "-m", "astrolabe", "setup", "--json", "--root",
            str(install_root), "--command", *_paper_command(root, case.protocol),
        ]
    argv = [
        sys.executable, "-B", "scripts/install.py", "--plan", "--root", str(install_root),
        "--config-dir", str(root / "config"), "--task", case.task,
    ]
    if case.overlay:
        argv.extend(["--overlay", case.overlay])
    if case.env:
        argv.extend(["--overrides", f"env={case.env}"])
    return argv


def _plan_environment() -> dict[str, str]:
    return {
        **{
            key: value for key, value in os.environ.items()
            if not key.startswith(("ASTROLABE_", "GH_"))
            and key not in {"PYTHONPATH", "PYTHONHOME", "OPENDDE_ROOT_DIR", "MOL_ROOT_DIR",
                            "JAX_COMPILATION_CACHE_DIR"}
        },
        "ASTROLABE_RUNTIME_ACTIVE": "1",  # Bypass the host's optional launcher profile.
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _invoke(root: Path, argv: list[str], env: dict[str, str]) -> dict:
    receipt: dict[str, Any] = {"command": argv}
    try:
        result = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**receipt, "returncode": None, "diagnostic": str(exc)}
    receipt.update(returncode=result.returncode, diagnostic=result.stderr.strip())
    if result.returncode:
        if result.stdout.strip():
            receipt["stdout"] = result.stdout.strip()
        return receipt
    try:
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
    except ValueError as exc:
        return {**receipt, "output_error": str(exc), "stdout": result.stdout.strip()}
    return {**receipt, "plan": payload}


def _external_inputs(raw: dict, case: SetupCase) -> dict:
    def scan(value, prefix):
        if isinstance(value, dict):
            for key, item in value.items():
                scan(item, f"{prefix}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                scan(item, f"{prefix}.{index}")
        elif value == "???":
            unset.append(prefix)
        elif isinstance(value, str):
            for key in _INPUT_ENV.findall(value):
                environment.setdefault(key, set()).add(prefix)

    unset: list[str] = []
    environment: dict[str, set[str]] = {}
    if case.role == "partial_method":
        # The documented RFD4/Mol-1 method profile defers even task and selected
        # method settings to a complete case, as marked by ??? in the source.
        for field, value in raw.items():
            scan(value, field)
    else:
        fields = (
            _INPUT_SECTIONS + ("pre_eval_hooks.af3_antibody_msa_cache",)
            + _TASK_INPUT_SECTIONS.get(case.task, ())
        )
        for field in fields:
            value = raw
            for key in field.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            scan(value, field)
    paper = raw.get("paper_protocol") or {}
    return {
        "mandatory_placeholders": sorted(unset),
        "declared_paper_input_paths": list(paper.get("required_input_paths") or []),
        "environment_references_without_default": {key: sorted(environment[key]) for key in sorted(environment)},
    }


def _only_missing_inputs(receipt: dict, external: dict) -> bool:
    """Distinguish known missing input from composition and validation defects."""
    lines = receipt["diagnostic"].splitlines()
    header = "Startup configuration errors:"
    if header not in lines or not lines[-1].startswith("- "):
        return False
    errors = lines[lines.index(header) + 1:]
    known_fields = set(external["mandatory_placeholders"]) | set(external["declared_paper_input_paths"])
    known_env = external["environment_references_without_default"]
    return bool(errors) and all(
        (line.startswith("- ") and line.endswith(": mandatory value is missing")
         and line[2:].split(": ", 1)[0] in known_fields)
        or (line.startswith("- ") and "Environment variable" in line
            and any(re.search(rf"\b{re.escape(key)}\b", line) for key in known_env))
        for line in errors
    )


def _declared_aliases(cfg) -> dict[str, list[str]]:
    """Only directly named stage consumers, including transition gate evaluators."""
    aliases: dict[str, set[str]] = {"evaluator": set(), "mutator": set()}
    for stage in (cfg.get("stages") or {}).values():
        if stage is None:
            continue
        evaluator = stage.get("evaluator")
        gate = stage.get("transition_consistency_gate") or {}
        aliases["evaluator"].update(alias for alias in (evaluator, gate.get("evaluator")) if alias)
        aliases["mutator"].update(stage.get("mutators") or [])
    return {family: sorted(names) for family, names in aliases.items()}


def _alias_findings(path: str, cfg, plan: dict, aliases: dict) -> list[dict]:
    from astrolabe.evaluators.backend_catalog import BACKENDS
    from astrolabe.config.component_config import merge_component_config

    catalog = {
        (backend.component, alias.lower()): backend.software
        for backend in BACKENDS
        for alias in (backend.name, *backend.aliases)
    }
    findings = []
    for family, names in aliases.items():
        terms = cfg[family][f"{family}_terms"] if names else {}
        for alias in names:
            consumer = f"{family}.{family}_terms.{alias}"
            term = terms.get(alias)
            if term is None:
                findings.append(_finding(path, f"undefined/{consumer}", f"setup accepted undefined {consumer}"))
                continue
            backend = str(term.get("_type", "")).lower()
            expected = catalog.get((family, backend), ())
            if family == "evaluator" and backend == "opendde":
                merged = merge_component_config(cfg[family], ("opendde",), term, resolve=False)
                if merged.get("model_name") == "opendde_v2":
                    expected = ("opendde-v2",)
            actual = sorted(
                name for name, component in plan["components"].items()
                if consumer in component["required_by"]
            )
            if sorted(expected) != actual:
                findings.append(_finding(
                    path, f"stage-dependency/{consumer}",
                    f"{consumer} ({backend}): expected dependency origins {list(expected)}, got {actual}",
                    consumer=consumer, expected=list(expected), actual=actual,
                ))
    return findings


def _missing_layer_fields(expected: dict, actual: dict, prefix: str = "") -> list[str]:
    missing = []
    for key, value in expected.items():
        field = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            missing.append(field)
        elif isinstance(value, dict) and isinstance(actual[key], dict):
            missing.extend(_missing_layer_fields(value, actual[key], field))
        elif actual[key] != value:
            missing.append(field)
    return missing


def _evaluate_setup(root: Path, path: str, raw: dict, case: SetupCase, receipt: dict) -> list[dict]:
    from omegaconf import OmegaConf

    from astrolabe.config import software_catalog
    from astrolabe.config.environment_plan import plan_environment, selected_configuration
    from astrolabe.runtime.runtime_requirements import task_requirements
    from .graph import plan_findings

    findings = []
    cfg = None
    try:
        cfg = _compose(root, case)
        merged = OmegaConf.to_container(cfg, resolve=False)
        receipt["declared_stage_aliases"] = _declared_aliases(cfg)
        receipt["external_inputs"] = _external_inputs(merged, case)
    except Exception as exc:
        receipt["composition_error"] = f"{type(exc).__name__}: {exc}"
        receipt["external_inputs"] = _external_inputs(raw, case)
    plan = receipt.get("plan")
    needs_external_input = False
    if plan is None:
        needs_external_input = bool(receipt["returncode"]) and _only_missing_inputs(
            receipt, receipt["external_inputs"],
        )
        if not needs_external_input:
            findings.append(_finding(
                path, "setup-plan", receipt.get("output_error") or receipt["diagnostic"]
                or f"setup plan exited {receipt['returncode']} without a JSON plan",
            ))
        elif cfg is not None:
            # Check dependency selection before startup input validation when
            # composition succeeds. This never counts as a public setup plan.
            try:
                selected = selected_configuration(cfg)
                provisional = plan_environment(
                    selected, requirements=task_requirements(selected, inspect_installation=False),
                )
            except Exception as exc:
                external = receipt["external_inputs"]
                missing = set(external["mandatory_placeholders"]) | set(external["declared_paper_input_paths"])
                match = re.search(r"\bMissing mandatory value: ([\w.-]+)", str(exc))
                if match and match[1] in missing:
                    receipt["dependency_preview_blocked_by"] = match[1]
                else:
                    findings.append(_finding(path, "dependency-preview", f"{type(exc).__name__}: {exc}"))
            else:
                receipt["dependency_preview"] = {
                    "software": provisional["software"],
                    "required_env_keys": provisional["required_env_keys"],
                }
                findings.extend(_alias_findings(path, cfg, provisional, receipt["declared_stage_aliases"]))
                findings.extend(_finding(path, "dependency-closure", message)
                                for message in plan_findings(provisional, software_catalog))
    elif not isinstance(plan.get("components"), dict) or not isinstance(plan.get("software"), list) or any(
        not isinstance(component, dict) or not isinstance(component.get("required_by"), list)
        for component in plan["components"].values()
    ):
        findings.append(_finding(path, "plan-shape", "setup JSON is missing software, components or dependency origins"))
    elif case.protocol and (plan.get("command_requirements") or {}).get("configuration_count") != 1:
        findings.append(_finding(path, "paper-configuration", "paper run plan must consume one effective configuration"))
    elif cfg is not None and "declared_stage_aliases" in receipt:
        findings.extend(_alias_findings(path, cfg, plan, receipt["declared_stage_aliases"]))
    if isinstance(plan, dict) and "plan-shape" not in {item["id"].rsplit("/", 1)[-1] for item in findings}:
        findings.extend(_finding(path, "dependency-closure", message)
                        for message in plan_findings(plan, software_catalog))
    if "composition_error" in receipt:
        if plan is not None:
            findings.append(_finding(path, "composition", receipt["composition_error"]))
    elif case.role in {"task_overlay", "component_defaults", "environment_default", "environment_group"}:
        unconsumed = _missing_layer_fields(raw, merged)
        if unconsumed:
            findings.append(_finding(path, "layer", f"effective configuration differs at {unconsumed}"))
    receipt["status"] = "needs_external_input" if needs_external_input else "planned"
    if findings:
        receipt["status"] = "finding"
    return findings


def _auxiliary(root: Path, path: str, raw: dict, install_root: Path, env: dict) -> dict | None:
    if path == "config/anthropic_kits.yaml":
        from astrolabe.evaluators.optimized_backends import load_manifest, selected_kit_specs

        kits = selected_kit_specs(load_manifest(root / path))
        return {
            "role": "kit_inventory", "owner": "astrolabe.evaluators.optimized_backends.load_manifest/selected_kit_specs",
            "status": "composed", "evidence": {"kits": {name: spec["softwareIds"] for name, spec in kits}},
        }
    if path == "config/env/runtime.example.json":
        from astrolabe.cli.launcher import runtime_profile

        selected = runtime_profile(
            root, ["refine", "interface"], {"ASTROLABE_RUNTIME_CONFIG": str(root / path)},
        )
        unrelated = runtime_profile(root, ["setup"], {"ASTROLABE_RUNTIME_CONFIG": str(root / path)})
        if selected is None or unrelated is not None:
            raise ValueError(f"expected a profile for refine interface only, got {selected!r}, {unrelated!r}")
        return {
            "role": "launcher_profile", "owner": "astrolabe.cli.launcher.runtime_profile",
            "status": "composed", "evidence": {"selected": selected, "unrelated_setup": unrelated},
        }
    if path == "config/third_party_envs.yaml":
        receipt = _invoke(root, [
            sys.executable, "-B", "scripts/installation/env_setup.py", "--plan", "--profile", "all",
            "--spec", path, "--root-prefix", str(install_root),
        ], env)
        names = [spec["name"] for spec in raw["envs"]]
        receipt.update(role="host_environment_inventory", status="planned")
        if receipt.get("plan", {}).get("environments") != names or len(set(names)) != len(names):
            receipt["status"] = "finding"
            receipt["findings"] = [_finding(
                path, "environment-plan", receipt["diagnostic"] or "environment plan differs from the inventory",
                expected=names, actual=receipt.get("plan", {}).get("environments"),
            )]
        return receipt
    if path == "config/third_party_sources.yaml":
        from scripts.installation.env_setup import _gitmodules_branches, _gitmodules_urls, SNAPSHOT_SOURCE_MODES

        urls, branches = _gitmodules_urls(root), _gitmodules_branches(root)
        sources = raw["components"]
        expected = {
            spec["path"]: (spec["expected_url"], spec.get("expected_branch"))
            for spec in sources.values() if spec["source_mode"] not in SNAPSHOT_SOURCE_MODES
        }
        actual = {name: (url, branches.get(name)) for name, url in urls.items()}
        mismatches = [
            {"path": name, "expected": expected.get(name), "actual": actual.get(name)}
            for name in sorted(expected.keys() | actual.keys()) if expected.get(name) != actual.get(name)
        ]
        return {
            "role": "vendor_source_inventory", "owner": "scripts.installation.env_setup Git source metadata",
            "status": "finding" if mismatches else "composed",
            "evidence": {"sources": sorted(sources), "gitmodule_mismatches": mismatches,
                         "scope": "source paths, URLs and branches; source byte validation excluded"},
            "findings": [
                _finding(path, "source-inventory", "source inventory differs from .gitmodules", mismatches=mismatches)
            ] if mismatches else [],
        }
    return None


def collect(root: Path, *, focus=None) -> dict:
    """Return JSON-serializable per-file receipts and explicit coverage findings."""
    from omegaconf import OmegaConf

    from astrolabe.posthoc.paper import PROTOCOLS

    paths = _tracked_configs(root)
    templates = [Path(path).stem for path in paths if Path(path).parent == Path("config")]
    if focus is not None:
        paths = [path for path in paths if focus.startswith(f"configurations/{path}/")]
        if not paths:
            raise ValueError(f"No tracked configuration matches {focus!r}")
    receipts: dict[str, dict] = {}
    pending = []
    env = _plan_environment()
    with TemporaryDirectory(prefix="astrolabe-config-verification-") as scratch:
        install_root = Path(scratch) / "absent-install-root"
        # Run CPU-only setup subprocesses concurrently. Hydra composition remains serial.
        with ThreadPoolExecutor(max_workers=min(4, len(os.sched_getaffinity(0)))) as executor:
            for path in paths:
                try:
                    source = root / path
                    raw = (json.loads(source.read_text(encoding="utf-8")) if source.suffix == ".json"
                           else OmegaConf.to_container(OmegaConf.load(source), resolve=False))
                    if not isinstance(raw, dict):
                        raise ValueError("expected a configuration mapping")
                    auxiliary = _auxiliary(root, path, raw, install_root, env)
                    if auxiliary is not None:
                        receipts[path] = auxiliary
                        continue
                    case = _setup_case(path, raw, templates, set(PROTOCOLS))
                    argv = _setup_command(root, case, install_root)
                    pending.append((path, raw, case, executor.submit(_invoke, root, argv, env)))
                except Exception as exc:
                    receipts[path] = {"role": "unclassified", "status": "finding", "findings": [
                        _finding(path, "classification-or-input", f"{type(exc).__name__}: {exc}"),
                    ]}
            for path, raw, case, future in pending:
                receipt = future.result()
                receipt["role"] = case.role
                with redirect_stderr(io.StringIO()) as diagnostics:
                    try:
                        receipt["findings"] = _evaluate_setup(root, path, raw, case, receipt)
                    except Exception as exc:
                        receipt["status"] = "finding"
                        receipt["findings"] = [
                            _finding(path, "receipt", f"{type(exc).__name__}: {exc}"),
                        ]
                if diagnostics.getvalue().strip():
                    receipt["composition_diagnostic"] = diagnostics.getvalue().strip()
                receipts[path] = receipt
        unexpected_writes = sorted(item.name for item in install_root.iterdir()) if install_root.is_dir() else []
        wrote_root = install_root.exists()

    cases = [{"path": path, **receipts[path]} for path in paths]
    findings = [finding for case in cases for finding in case.get("findings", ())]
    if wrote_root:
        findings.append(_finding("config", "plan-writes", f"plan created the requested root: {unexpected_writes}"))
    if not cases:
        findings.append(_finding("config", "inventory", "Git reported no tracked configuration files"))
    return {
        "checked": len(cases), "findings": findings, "cases": cases,
        "summary": {
            "by_role": dict(sorted(Counter(case["role"] for case in cases).items())),
            "by_status": dict(sorted(Counter(case["status"] for case in cases).items())),
            "setup_plan_attempted": len(pending),
            "setup_plan_returned_json": sum("plan" in receipts[path] for path, *_ in pending),
            "dependency_preview_without_inputs": sum("dependency_preview" in case for case in cases),
        },
    }

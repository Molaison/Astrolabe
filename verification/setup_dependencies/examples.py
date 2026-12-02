"""Inventory Git-tracked example YAML and replay documented dependency entry points."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .configurations import _invoke, _plan_environment


_PAPER_INPUT = Path("examples/paper/inputs")
_GUIDE = "docs/paper_workflows.md"
_CYCLIC_GUIDE = "examples/paper/inputs/cyclic/README.md"
_BASELINE_GUIDE = "examples/paper/baselines/README.md"
_PH_GUIDE = "docs/ph_sensitive_design.md"
_PAPER_FAMILIES = {
    "assemblies": ("pseudo-c3",),
    "cyclic/bound": ("cyclic-peptide-bound", "cyclic-peptide-bound-archived"),
    "cyclic/multiring": ("cyclic-peptide-multiring", "cyclic-peptide-multiring-archived"),
    "cyclic/representation": ("cyclic-peptide-representation",),
    "interventions": ("pocket-rescue", "pocket-oriented", "pocket-iptm"),
}
_PAPER_PREFIXES = {
    "nucleic": {
        "dna_aptamer_": ("dna-aptamer",),
        "rna_aptamer_": ("rna-aptamer",),
        "protein_binder_dna_": ("protein-binder-dna", "protein-binder-dna-haddock"),
        "protein_binder_rna_": ("protein-binder-rna", "protein-binder-rna-haddock"),
    },
    "protein": {
        "antibody_": ("antibody-framework",),
        "cre.": ("cre-binder-af3", "cre-binder-protenix2"),
        "dual_": ("dual-target-af3", "dual-target-protenix2", "dual-target-esmfold2"),
        "idr_": ("idr-binder",),
        "sap_parent_": ("protein-binder-sap",),
        "single_archived_": ("single-target-control-archived",),
        "single_": ("single-target-control",),
        "vhh_": ("cross-reactive-vhh",),
    },
}
_DOCUMENTED_PAPER_EXAMPLES = {
    "antibody-framework": "antibody_cd38_3dzi_vhh_7eow.yaml",
    "cross-reactive-vhh": "vhh_il4_il13.yaml",
    "dual-target-af3": "dual_il4_il13.yaml",
    "protein-binder-af3": "cd38_3dzi.yaml",
}
_BASELINES = {
    "02_boltzgen": ("boltzgen",),
    "03_rfdiffusion_proteinmpnn": ("rfdiffusion-proteinmpnn",),
    "05_rf_ligand": ("rfaa", "rfdiffusion2"),
    "06_rfd3_ligand": ("rfdiffusion3",),
    "07_boltzdesign1": ("boltzdesign1",),
}
_EXCLUDED = {
    "tests/fixtures": "test fixtures include deliberately invalid configurations",
    "vendor": "third-party configuration, outside Astrolabe command ownership",
    ".github": "CI workflow configuration",
}


def _tracked_yaml(root: Path) -> tuple[list[Path], dict]:
    output = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--deduplicate", "--", "examples/", *_EXCLUDED],
        cwd=root, check=True, stdout=subprocess.PIPE,
    ).stdout
    paths = sorted(Path(os.fsdecode(path)) for path in output.split(b"\0") if path)
    yamls = [path for path in paths if path.suffix.lower() in {".yaml", ".yml"}]
    exclusions = {
        prefix: {"tracked_yaml": sum(path.is_relative_to(prefix) for path in yamls), "reason": reason}
        for prefix, reason in _EXCLUDED.items()
    }
    return [path for path in yamls if path.is_relative_to("examples")], exclusions


def _external_references(raw: dict) -> dict:
    fields = []
    environment = set()

    def inspect(value, parts):
        if isinstance(value, dict):
            for key, item in value.items():
                inspect(item, (*parts, str(key)))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                inspect(item, (*parts, str(index)))
        elif isinstance(value, str):
            environment.update(re.findall(r"\$\{oc\.env:([A-Z_][A-Z_0-9]*)\}", value))
            if "???" in value or value.startswith(("/path/to/", "/absolute/path/to/")):
                fields.append(".".join(parts))

    inspect(raw, ())
    return {"placeholder_fields": sorted(fields), "environment_variables": sorted(environment)}


def _paper_route(path: Path) -> tuple[tuple[str, ...], str]:
    family = path.parent.relative_to(_PAPER_INPUT).as_posix()
    if family in _PAPER_FAMILIES:
        return _PAPER_FAMILIES[family], _CYCLIC_GUIDE if family.startswith("cyclic/") else _GUIDE
    for prefix, protocols in _PAPER_PREFIXES.get(family, {}).items():
        if path.name.startswith(prefix):
            return protocols, _GUIDE
    if family == "protein":
        return ("protein-binder-af3", "protein-binder-protenix"), _GUIDE
    return (), _GUIDE


def _setup_prefix(scratch: Path) -> list[str]:
    return [sys.executable, "-B", "-m", "astrolabe", "setup", "--json", "--root", str(scratch / "install")]


def _register(
    root: Path, path: Path, raw: dict, scratch: Path, represented: set[str], tracked: set[Path],
) -> tuple[dict, list[list[str]]]:
    str_path = str(path)
    evidence = {"top_level_fields": sorted(map(str, raw)), "external_inputs": _external_references(raw)}
    if path.is_relative_to(_PAPER_INPUT):
        protocols, source = _paper_route(path)
        receipt = {
            "role": "paper_input", "status": "caller_required", "evidence": evidence,
            "source": source, "candidate_protocols": list(protocols),
            "reason": "Input layer for a caller-selected `paper run` protocol; requires the input data it references.",
        }
        # Replay the five documented multiring topologies. For the larger
        # families, replay one documented example and register every input.
        preferred = _DOCUMENTED_PAPER_EXAMPLES.get(protocols[0]) if protocols else None
        preferred_available = preferred and path.with_name(preferred) in tracked
        multiring = path.parent == _PAPER_INPUT / "cyclic/multiring"
        if protocols and (multiring or protocols[0] not in represented) and (
            not preferred_available or path.name == preferred
        ):
            represented.add(protocols[0])
            return receipt, [[
                *_setup_prefix(scratch), "--command", "--config-dir", str(root / "config"),
                "paper", "run", protocols[0], "--config-env", "env", "--inputs", str_path,
                "--out-dir", str(scratch / "output"),
            ]]
        return receipt, []
    if path.is_relative_to("examples/paper/baselines") and path.stem in _BASELINES:
        methods = _BASELINES[path.stem]
        return {
            "role": "external_baseline_launcher", "status": "caller_required", "evidence": evidence,
            "source": _BASELINE_GUIDE, "reason": "Native software and referenced assets belong to the external caller.",
        }, [[
            sys.executable, "-B", "-m", "astrolabe", "paper", "baseline", method,
            "--inputs", str_path, "--out-dir", str(scratch / "baseline-output"), "--dry-run",
        ] for method in methods]
    if path.name.endswith(".protocol.yaml"):
        from astrolabe.design.ph_binder import load_protocol

        protocol = load_protocol(root / path)
        evidence["protocol_fields"] = sorted(protocol)
        return {
            "role": "ph_protocol", "status": "caller_required", "evidence": evidence, "source": _PH_GUIDE,
            "owner": "astrolabe.design.ph_binder.load_protocol",
            "reason": "`design ph-binder --protocol` requires a compatible task and the selected placement assets.",
        }, []
    if isinstance(raw.get("defaults"), list):
        receipt = {"role": "standalone_task", "status": "caller_required", "evidence": evidence}
        return receipt, [[
            sys.executable, "-B", "scripts/install.py", "--plan", "--root", str(scratch / "install"),
            "--config-dir", str(root / "config"), "--config", str_path,
        ]]
    if path == Path("examples/benchmark_ligand_v1_pocket_redesign_delivery_candidate.yaml"):
        receipt = {
            "role": "task_overlay", "status": "caller_required", "evidence": evidence,
            "source": "docs/development/loss.md",
            "reason": "Applies to benchmark_ligand_v1_pocket_redesign with the caller's ligand and input.",
        }
        return receipt, [[
            *_setup_prefix(scratch), "--command", "--config-dir", str(root / "config"),
            "run", "--task", "benchmark_ligand_v1_pocket_redesign", "--overlay", str_path,
            "--overrides", "task_name=verify_delivery out_dir=unused seqs.A=ACDEFGHIKL seqs.B=ATP types.B=c",
        ]]
    if path.name.endswith(".overlay.yaml"):
        receipt = {"role": "task_overlay", "status": "caller_required", "evidence": evidence}
        task = next((name for name in ("benchmark_binder_v1_4", "benchmark_antibody_v1")
                     if name in path.name), None)
        if path.name.startswith(("01_ph_sensitive", "02_ph_core")):
            receipt.update(source=_PH_GUIDE, reason="Requires the caller's task and pH proposal assets.")
        elif path.name.startswith("hcar1_constraint_compliance"):
            receipt.update(source="examples/hcar1/run_constraint_compliance_benchmark.py",
                           reason="The benchmark driver supplies evaluator/mode overrides and target homology.")
        elif task and not any(field.startswith("seqs.") for field in evidence["external_inputs"]["placeholder_fields"]):
            return receipt, [[
                *_setup_prefix(scratch), "--command", "--config-dir", str(root / "config"),
                "run", "--task", task, "--overlay", str_path,
            ]]
        elif task:
            receipt["reason"] = "The named benchmark task requires the caller to replace the indicated placeholder fields."
        else:
            receipt["reason"] = "Requires a compatible caller-supplied parent task and inputs; no opener is recorded."
        return receipt, []
    raise ValueError("no declared example YAML role or recorded composition entry point")


def _complete(path: str, row: dict, previews: list[dict]) -> list[dict]:
    if not previews:
        return []
    row["previews"] = previews
    blockers = []
    findings = []
    external = row["evidence"]["external_inputs"]
    for index, preview in enumerate(previews, start=1):
        plan = preview.get("plan")
        diagnostic = preview.get("diagnostic", "")
        if plan is not None:
            blockers.extend(plan.get("missing_assets", []))
            blockers.extend(plan.get("blockers", []))
            continue
        missing_env = "Environment variable" in diagnostic and any(
            name in diagnostic for name in external["environment_variables"]
        )
        if missing_env and preview["returncode"]:
            blockers.append(diagnostic)
        else:
            findings.append({
                "id": f"{path}/preview-{index}", "path": path,
                "message": diagnostic or preview.get("output_error") or "Opener did not return a JSON preview",
            })
    if blockers:
        row["external_blockers"] = sorted(set(blockers))
    row["status"] = "finding" if findings else "needs_external_input" if blockers else "previewed"
    return findings


def collect(root: Path, *, focus=None) -> dict:
    """Return per-example YAML receipts and exclusion counts outside the checked denominator."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    paths, exclusions = _tracked_yaml(root)
    tracked = set(paths)
    if focus is not None:
        paths = [path for path in paths if focus.startswith(f"{path}/")]
        if not paths:
            raise ValueError(f"No tracked example matches {focus!r}")
    env = _plan_environment()
    represented: set[str] = set()
    findings = []
    rows = []
    pending = []
    with TemporaryDirectory(prefix="astrolabe-example-verification-") as directory:
        scratch = Path(directory)
        with ThreadPoolExecutor(max_workers=4) as executor:
            for path in paths:
                row = {"path": str(path)}
                rows.append(row)
                try:
                    raw = OmegaConf.to_container(OmegaConf.load(root / path), resolve=False)
                    if not isinstance(raw, dict) or not raw:
                        raise ValueError("expected a nonempty YAML mapping")
                    registered, commands = _register(root, path, raw, scratch, represented, tracked)
                    row.update(registered)
                    pending.append((row, [executor.submit(_invoke, root, argv, env) for argv in commands]))
                except (OSError, TypeError, ValueError, OmegaConfBaseException) as exc:
                    row.update(role="unclassified", status="finding")
                    findings.append({
                        "id": f"{path}/registration", "path": str(path),
                        "message": f"{type(exc).__name__}: {exc}",
                    })
            for row, futures in pending:
                findings.extend(_complete(row["path"], row, [future.result() for future in futures]))
        writes = sorted(path.name for path in scratch.iterdir())
        if writes:
            findings.append({
                "id": "examples/plan-writes", "path": "examples",
                "message": f"Read-only example previews created {writes}",
            })
    return {
        "checked": len(rows), "findings": findings, "cases": rows,
        "summary": {
            "by_role": dict(sorted(Counter(row["role"] for row in rows).items())),
            "by_status": dict(sorted(Counter(row["status"] for row in rows).items())),
            "opener_examples": sum(bool(row.get("previews")) for row in rows),
            "opener_calls": sum(len(row.get("previews", [])) for row in rows),
            "excluded_yaml": exclusions,
        },
    }

#!/usr/bin/env python3
"""Architecture debt ratchet for Astrolabe.

Enforces a strict one-way ratchet against legacy/glue/duplicate patterns.
Any metric exceeding its ceiling in ``ratchet_baseline.json`` fails with exit 1.
Use ``--tighten`` to lock in reductions (never raises ceilings).
"""
from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tokenize

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = Path(__file__).resolve().with_name("ratchet_baseline.json")

DEAD_MODULES = (
    "astrolabe/design/sampling.py",
    "astrolabe/design/native_confidence_score.py",
    "astrolabe/design/native_typed_trial.py",
    "astrolabe/beam_reporting.py",
    "astrolabe/mutators/surfdesign.py",
    "astrolabe/mutators/surfpro.py",
    "astrolabe/evaluators/sequence.py",
    "astrolabe/structure_start.py",
)

REFINEMENT_OWNERS = (
    "astrolabe/design/native_refinement.py",
    "astrolabe/design/native_refinement_runtime.py",
    "astrolabe/design/parallel_refinement.py",
)

LEGACY_SCORES_KWARGS = frozenset({
    "plddt",
    "ptm",
    "iptm",
    "pae",
    "pde",
    "complex_paths",
    "complex_poses",
    "per_proto_scores",
    "per_proto_score_terms",
    "chain_pair_scores",
    "score_contributions",
})


def _prod_py_files() -> list[Path]:
    files = sorted((REPO_ROOT / "astrolabe").rglob("*.py"))
    run_py = REPO_ROOT / "run.py"
    if run_py.exists():
        files.append(run_py)
    return [p for p in files if "__pycache__" not in p.parts]


def _test_py_files() -> list[Path]:
    return [
        p for p in sorted((REPO_ROOT / "tests").rglob("*.py"))
        if "__pycache__" not in p.parts
    ]


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len(path.read_text(encoding="utf-8", errors="replace").splitlines())


def _count_flat_scores_ctor_files(prod_files: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in prod_files:
        if _rel(path) == "astrolabe/evaluators/scores.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "Scores(" not in text:
            continue
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            continue
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute)
                else None
            )
            if name not in ("Scores", "StandardScores"):
                continue
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            has_dict_splat = any(kw.arg is None for kw in node.keywords)
            if kw_names & LEGACY_SCORES_KWARGS or (has_dict_splat and "overall" not in kw_names):
                found = True
                break
        if found:
            hits.append(_rel(path))
    return hits


def _count_mpnn_classes() -> list[str]:
    found: list[str] = []
    mutators_dir = REPO_ROOT / "astrolabe" / "mutators"
    for path in sorted(mutators_dir.glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mutator"):
                if any(tok in node.name for tok in ("MPNN", "NeMO", "Surf")):
                    found.append(f"{_rel(path)}:{node.name}")
    return found


def _tracked_files() -> set[str]:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True, text=True, check=True,
    )
    return set(res.stdout.splitlines())


def collect_metrics() -> tuple[dict[str, int], dict[str, list[str]]]:
    prod_files = _prod_py_files()
    test_files = _test_py_files()
    details: dict[str, list[str]] = {}

    gc_files: list[str] = []
    gc_design_state = 0
    legacy_importers: list[str] = []
    run_reverse: list[str] = []
    std_scores_prod: list[str] = []
    legacy_aliases_lines = 0
    norm_calls = 0
    popen_files: list[str] = []
    hidden_runtime_roots: list[str] = []
    hidden_root_owners = {"astrolabe/design/retention.py", "astrolabe/design/checkpoint_blobs.py"}
    hidden_root_literals = {".framework", ".native_refinement", ".prediction_workers", ".trajectory"}

    re_gc = re.compile(r"\bglobal_config\b")
    re_gc_ds = re.compile(r"\bglobal_config\.design_state\b")
    re_legacy_imp = re.compile(
        r"(?:from\s+(?:astrolabe\.design|\.)\s+import\s+legacy\b|"
        r"from\s+(?:astrolabe\.design\.legacy|\.legacy)\s+import\b|"
        r"import\s+astrolabe\.design\.legacy\b)"
    )
    re_run_rev = re.compile(r"(?:_load_run_module|run_module\b|import_module\([\"']run[\"']\))")
    re_std_scores = re.compile(r"\bStandardScores\b")
    re_type_alias = re.compile(r"\b(?:Polymer|Occurrence|Domain)\b")
    re_norm = re.compile(r"\bnormalize_construction_config\s*\(")
    re_popen = re.compile(r"\bsubprocess\.Popen\b|\bPopen\s*\(")

    for path in prod_files:
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        if rel not in hidden_root_owners:
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError:
                if sys.version_info >= (3, 10):
                    raise
                for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                    if tok.type != tokenize.STRING:
                        continue
                    try:
                        val = ast.literal_eval(tok.string)
                    except (SyntaxError, ValueError):
                        continue
                    if isinstance(val, str) and val in hidden_root_literals:
                        hidden_runtime_roots.append(f"{rel}:{tok.start[0]}:{val}")
            else:
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                            and node.value in hidden_root_literals):
                        hidden_runtime_roots.append(f"{rel}:{node.lineno}:{node.value}")

        if rel != "astrolabe/core/global_config.py" and re_gc.search(text):
            gc_files.append(rel)
        gc_design_state += len(re_gc_ds.findall(text))

        if rel != "astrolabe/design/legacy.py" and re_legacy_imp.search(text):
            legacy_importers.append(rel)

        if rel.startswith("astrolabe/") and re_run_rev.search(text):
            run_reverse.append(rel)

        if rel != "astrolabe/evaluators/utils.py" and re_std_scores.search(text):
            std_scores_prod.append(rel)

        if rel not in ("astrolabe/design/types.py", "astrolabe/design/__init__.py"):
            if "design.types" in text or "astrolabe.design" in text or "from .types" in text:
                for line in text.splitlines():
                    if re_type_alias.search(line) and not line.lstrip().startswith("#"):
                        legacy_aliases_lines += 1

        if rel != "astrolabe/initializers/config.py":
            norm_calls += len(re_norm.findall(text))

        if re_popen.search(text):
            popen_files.append(rel)

    std_scores_tests = [
        _rel(p) for p in test_files
        if re_std_scores.search(p.read_text(encoding="utf-8", errors="replace"))
    ]

    flat_ctor_files = _count_flat_scores_ctor_files(prod_files)
    dead_present = [rel for rel in DEAD_MODULES if (REPO_ROOT / rel).exists()]
    refinement_present = [rel for rel in REFINEMENT_OWNERS if (REPO_ROOT / rel).exists()]

    retired_cfg = 0
    for yml in sorted((REPO_ROOT / "config").rglob("*.yaml")):
        txt = yml.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if re.search(r"\bstructure_start\s*:|_type:\s*(?:generated_structure|sequence)\b", stripped):
                retired_cfg += 1

    portable_loc = sum(
        _line_count(p)
        for p in sorted((REPO_ROOT / "astrolabe" / "design").glob("portable_native_*.py"))
    )

    mpnn_classes = _count_mpnn_classes()

    reg_path = REPO_ROOT / "astrolabe" / "mutators" / "registry.py"
    reg_ast_parse = 1 if (reg_path.exists() and "ast.parse" in reg_path.read_text(encoding="utf-8")) else 0

    losses_init = REPO_ROOT / "astrolabe" / "losses" / "__init__.py"
    losses_swallow = 1 if (losses_init.exists() and "except Exception" in losses_init.read_text(encoding="utf-8")) else 0

    tracked = _tracked_files()
    junk_present = [name for name in ("=4,",) if name in tracked]

    root_loose_py = sorted(
        _rel(p) for p in (REPO_ROOT / "astrolabe").glob("*.py")
        if p.name != "__init__.py"
    )

    metrics = {
        "tracked_root_junk_files": len(junk_present),
        "dead_modules_present": len(dead_present),
        "mutator_registry_ast_parse": reg_ast_parse,
        "losses_init_swallow_exception": losses_swallow,
        "retired_config_markers": retired_cfg,
        "standard_scores_prod_files": len(std_scores_prod),
        "standard_scores_test_files": len(std_scores_tests),
        "scores_legacy_flat_ctor_files": len(flat_ctor_files),
        "legacy_type_alias_prod_lines": legacy_aliases_lines,
        "normalize_construction_config_callsites": norm_calls,
        "mpnn_mutator_classes": len(mpnn_classes),
        "duplicate_trajectory_proposal_present": int((REPO_ROOT / "astrolabe/mutators/trajectory_proposal.py").exists()),
        "refinement_owner_files": len(refinement_present),
        "portable_native_loc": portable_loc,
        "run_py_loc": _line_count(REPO_ROOT / "run.py"),
        "run_module_reverse_importers": len(run_reverse),
        "legacy_py_loc": _line_count(REPO_ROOT / "astrolabe/design/legacy.py"),
        "legacy_module_importers": len(legacy_importers),
        "global_config_prod_files": len(gc_files),
        "global_config_design_state_refs": gc_design_state,
        "subprocess_popen_prod_files": len(popen_files),
        "hidden_runtime_root_literals": len(hidden_runtime_roots),
        "astrolabe_root_loose_py_files": len(root_loose_py),
    }

    details["dead_modules_present"] = dead_present
    details["standard_scores_prod_files"] = std_scores_prod
    details["scores_legacy_flat_ctor_files"] = flat_ctor_files
    details["run_module_reverse_importers"] = run_reverse
    details["legacy_module_importers"] = legacy_importers
    details["mpnn_mutator_classes"] = mpnn_classes
    details["hidden_runtime_root_literals"] = hidden_runtime_roots
    details["astrolabe_root_loose_py_files"] = root_loose_py
    return metrics, details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-baseline", action="store_true", help="Write initial baseline file")
    parser.add_argument("--tighten", action="store_true", help="Lower baseline ceilings to current values (never raises)")
    parser.add_argument("--details", action="store_true", help="Print file details for tracked metrics")
    parser.add_argument("--json", action="store_true", help="Print metrics and complete details as JSON without updating the baseline")
    args = parser.parse_args(argv)

    metrics, details = collect_metrics()
    if args.json:
        print(json.dumps({"metrics": metrics, "details": details}, indent=2, sort_keys=True))
        return 0

    if args.init_baseline:
        BASELINE_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote baseline to {_rel(BASELINE_PATH)} ({len(metrics)} metrics).")
        return 0

    if not BASELINE_PATH.exists():
        print(f"ERROR: baseline missing: {_rel(BASELINE_PATH)} (run with --init-baseline)", file=sys.stderr)
        return 2

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    regressions: list[str] = []
    improvements: list[str] = []

    print(f"{'METRIC':42s} {'CURRENT':>8s} {'CEILING':>8s}  STATUS")
    print("-" * 74)
    for key, current in metrics.items():
        ceiling = baseline.get(key)
        if ceiling is None:
            status = "NEW (untracked in baseline)"
            regressions.append(f"{key}: untracked (current={current})")
        elif current > ceiling:
            status = f"FAIL (+{current - ceiling})"
            regressions.append(f"{key}: {current} > ceiling {ceiling}")
        elif current < ceiling:
            status = f"IMPROVED (-{ceiling - current})"
            improvements.append(f"{key}: {ceiling} -> {current}")
        else:
            status = "OK"
        ceil_s = "-" if ceiling is None else str(ceiling)
        print(f"{key:42s} {current:8d} {ceil_s:>8s}  {status}")

    if args.details:
        print("\nDetails:")
        for key, items in details.items():
            if items:
                print(f"  {key} ({len(items)}): {', '.join(items[:15])}" + (" ..." if len(items) > 15 else ""))

    if args.tighten:
        if regressions:
            print("\nRefusing to tighten while regressions exist:", file=sys.stderr)
            for item in regressions:
                print(f"  - {item}", file=sys.stderr)
            return 1
        updated = {k: min(baseline.get(k, v), v) for k, v in metrics.items()}
        BASELINE_PATH.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nTightened {_rel(BASELINE_PATH)} ({len(improvements)} metrics lowered).")
        return 0

    if regressions:
        print("\nRATCHET FAILED:", file=sys.stderr)
        for item in regressions:
            print(f"  - {item}", file=sys.stderr)
        return 1

    if improvements:
        print(f"\nPASS ({len(improvements)} metric(s) improved; run with --tighten to lock in).")
    else:
        print("\nPASS (all metrics at or below ceiling).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

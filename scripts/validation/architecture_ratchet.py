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
from typing import Any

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

HIDDEN_ROOT_OWNERS = frozenset({
    "astrolabe/design/retention.py",
    "astrolabe/design/checkpoint_blobs.py",
})

HIDDEN_ROOT_LITERALS = frozenset({
    ".framework",
    ".native_refinement",
    ".prediction_workers",
    ".trajectory",
})

LEGACY_TYPE_ALIASES = frozenset({"Polymer", "Occurrence", "Domain"})
_PATH_SPLIT_RE = re.compile(r"[/\\]")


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


def _package_parts_for_rel(rel: str) -> list[str]:
    posix = rel.replace("\\", "/")
    if posix.endswith(".py"):
        posix = posix[:-3]
    parts = [part for part in posix.split("/") if part and part != "."]
    if not parts:
        return []
    return parts[:-1]


def _resolve_import_from_base(rel: str, module: str | None, level: int) -> str:
    if level <= 0:
        return module or ""
    pkg = _package_parts_for_rel(rel)
    climb = level - 1
    if climb > len(pkg):
        base_parts: list[str] = []
    elif climb == 0:
        base_parts = list(pkg)
    else:
        base_parts = list(pkg[:-climb])
    if module:
        base_parts.extend(part for part in module.split(".") if part)
    return ".".join(base_parts)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if (isinstance(first, ast.Expr)
                        and isinstance(first.value, ast.Constant)
                        and isinstance(first.value.value, str)):
                    ids.add(id(first.value))
    return ids


def _raw_dotted_parts(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _resolve_dotted(node: ast.AST, bindings: dict[str, set[str]]) -> set[str]:
    parts = _raw_dotted_parts(node)
    if not parts:
        return set()
    root = parts[0]
    suffix = ".".join(parts[1:])
    raw_full = ".".join(parts)
    resolved: set[str] = set()
    if root in bindings:
        for target in bindings[root]:
            resolved.add(f"{target}.{suffix}" if suffix else target)
    else:
        resolved.add(raw_full)
    return resolved


def _collect_bindings(tree: ast.AST, rel: str) -> tuple[dict[str, set[str]], set[str], list[tuple[int, str, str | None]]]:
    """Build import-binding and simple alias map for a module AST.

    Returns ``(bindings, imported_targets, import_from_entries)`` where each
    ``import_from_entries`` item is ``(lineno, full_target, asname)``.
    """
    bindings: dict[str, set[str]] = {}
    imported_targets: set[str] = set()
    import_from_entries: list[tuple[int, str, str | None]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_targets.add(alias.name)
                if alias.asname:
                    bindings.setdefault(alias.asname, set()).add(alias.name)
                else:
                    top = alias.name.split(".", 1)[0]
                    bindings.setdefault(top, set()).add(top)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from_base(rel, node.module, node.level)
            if base:
                imported_targets.add(base)
            for alias in node.names:
                if alias.name == "*":
                    if base:
                        imported_targets.add(f"{base}.*")
                    continue
                full = f"{base}.{alias.name}" if base else alias.name
                local = alias.asname or alias.name
                imported_targets.add(full)
                bindings.setdefault(local, set()).add(full)
                import_from_entries.append((node.lineno, full, alias.asname))

    # Propagate simple local aliases (e.g. ``S = Scores``, ``start = subprocess.Popen``).
    assigns: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigns.append((target.id, node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns.append((node.target.id, node.value))

    for _ in range(4):
        changed = False
        for name, value in assigns:
            targets = _resolve_dotted(value, bindings)
            if not targets:
                continue
            bucket = bindings.setdefault(name, set())
            before = len(bucket)
            bucket.update(targets)
            if len(bucket) > before:
                changed = True
        if not changed:
            break

    return bindings, imported_targets, import_from_entries


def _parse_python_ast(
    text: str,
    rel: str,
    *,
    strict_syntax: bool | None = None,
    warn_stream: Any = None,
) -> ast.Module | None:
    """Parse Python source; fail loudly on Python >= 3.10, warn on < 3.10."""
    enforce_strict = (sys.version_info >= (3, 10)) if strict_syntax is None else strict_syntax
    try:
        return ast.parse(text, filename=rel)
    except SyntaxError as err:
        if enforce_strict:
            raise
        stream = sys.stderr if warn_stream is None else warn_stream
        print(
            f"WARNING: {rel}:{err.lineno}: cannot AST-parse on Python "
            f"{sys.version_info.major}.{sys.version_info.minor} ({err.msg}); "
            "running token fallback (run on Python 3.10+ for full AST enforcement).",
            file=stream,
        )
        return None


def _has_hidden_root_segment(value: str) -> bool:
    if value in HIDDEN_ROOT_LITERALS:
        return True
    return any(part in HIDDEN_ROOT_LITERALS for part in _PATH_SPLIT_RE.split(value))


def _is_global_config_target(target: str) -> bool:
    return (
        target == "astrolabe.core.global_config"
        or target.startswith("astrolabe.core.global_config.")
        or target == "global_config"
        or target.startswith("global_config.")
    )


def _is_global_config_module(target: str) -> bool:
    return target in {"astrolabe.core.global_config", "global_config"}


def _is_legacy_type_alias_target(target: str) -> bool:
    for alias in LEGACY_TYPE_ALIASES:
        if target in {f"astrolabe.design.{alias}", f"astrolabe.design.types.{alias}"}:
            return True
    return False


def _is_scores_ctor_target(target: str) -> bool:
    leaf = target.rsplit(".", 1)[-1]
    return leaf in {"Scores", "StandardScores"}


def _is_standard_scores_target(target: str) -> bool:
    return target == "StandardScores" or target.endswith(".StandardScores")


def _is_popen_target(target: str) -> bool:
    return target in {"subprocess.Popen", "Popen"}


def _is_legacy_module_target(target: str) -> bool:
    return target == "astrolabe.design.legacy" or target.startswith("astrolabe.design.legacy.")


def _is_normalize_config_target(target: str) -> bool:
    return (
        target == "normalize_construction_config"
        or target.endswith(".normalize_construction_config")
    )


def _analyze_tokens_fallback(text: str, rel: str) -> dict[str, Any]:
    """Token-level fallback used only on Python < 3.10 when 3.10+ syntax appears."""
    hidden_roots: list[str] = []
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    if rel not in HIDDEN_ROOT_OWNERS:
        for tok in tokens:
            if tok.type != tokenize.STRING:
                continue
            try:
                val = ast.literal_eval(tok.string)
            except (SyntaxError, ValueError):
                continue
            if isinstance(val, str) and _has_hidden_root_segment(val):
                hidden_roots.append(f"{rel}:{tok.start[0]}:{val}")

    code_tokens = [
        tok for tok in tokens
        if tok.type not in (
            tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
            tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER,
        )
    ]
    uses_gc = False
    gc_ds = 0
    uses_legacy = False
    uses_run_rev = False
    uses_std_scores = False
    uses_popen = False
    norm_calls = 0
    flat_scores = False

    for idx, tok in enumerate(code_tokens):
        if tok.type != tokenize.NAME:
            continue
        prev = code_tokens[idx - 1] if idx > 0 else None
        nxt = code_tokens[idx + 1] if idx + 1 < len(code_tokens) else None
        if tok.string == "global_config" and (prev is None or prev.string != "."):
            if rel != "astrolabe/core/global_config.py":
                uses_gc = True
            if (nxt is not None and nxt.string == "."
                    and idx + 2 < len(code_tokens)
                    and code_tokens[idx + 2].string == "design_state"):
                gc_ds += 1
        elif tok.string == "StandardScores" and rel != "astrolabe/evaluators/utils.py":
            uses_std_scores = True
        elif tok.string == "Popen" and (
            (prev is not None and prev.string == ".")
            or (nxt is not None and nxt.string == "(")
        ):
            uses_popen = True
        elif tok.string == "normalize_construction_config" and nxt is not None and nxt.string == "(":
            if rel != "astrolabe/initializers/config.py":
                norm_calls += 1
        elif tok.string in {"_load_run_module", "run_module"} and rel.startswith("astrolabe/"):
            uses_run_rev = True
        elif tok.string in {"Scores", "StandardScores"} and nxt is not None and nxt.string == "(":
            if rel != "astrolabe/evaluators/scores.py":
                depth = 0
                j = idx + 1
                while j < len(code_tokens):
                    s = code_tokens[j].string
                    if s == "(":
                        depth += 1
                    elif s == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    elif depth == 1 and code_tokens[j].type == tokenize.NAME:
                        if (code_tokens[j].string in LEGACY_SCORES_KWARGS
                                and j + 1 < len(code_tokens)
                                and code_tokens[j + 1].string == "="):
                            flat_scores = True
                            break
                    j += 1

    if rel != "astrolabe/design/legacy.py" and re.search(
        r"\b(?:astrolabe\.design\.legacy|from\s+(?:astrolabe\.design|\.)\s+import\s+legacy)\b",
        text,
    ):
        uses_legacy = True

    return {
        "hidden_runtime_roots": hidden_roots,
        "uses_global_config": uses_gc,
        "global_config_design_state_refs": gc_ds,
        "imports_legacy_module": uses_legacy,
        "run_module_reverse_import": uses_run_rev,
        "uses_standard_scores": uses_std_scores,
        "uses_flat_scores_ctor": flat_scores,
        "legacy_type_alias_lines": 0,
        "normalize_construction_config_calls": norm_calls,
        "uses_subprocess_popen": uses_popen,
        "parsed_with_ast": False,
    }


def analyze_python_source(
    text: str,
    rel: str,
    *,
    strict_syntax: bool | None = None,
    warn_stream: Any = None,
) -> dict[str, Any]:
    """Run alias-aware AST checks for one Python source file."""
    tree = _parse_python_ast(
        text,
        rel,
        strict_syntax=strict_syntax,
        warn_stream=warn_stream,
    )
    if tree is None:
        return _analyze_tokens_fallback(text, rel)

    bindings, imported_targets, import_from_entries = _collect_bindings(tree, rel)
    docstrings = _docstring_nodes(tree)

    hidden_roots: list[str] = []
    uses_gc = False
    gc_ds = 0
    imports_legacy = False
    run_rev = False
    uses_std_scores = False
    uses_flat_scores_ctor = False
    legacy_type_alias_lines: set[int] = set()
    norm_calls = 0
    uses_popen = False

    # 1. Check imported targets (handles import aliases & relative imports).
    if rel != "astrolabe/core/global_config.py":
        for target in imported_targets:
            if _is_global_config_target(target):
                uses_gc = True
    for lineno, full, _asname in import_from_entries:
        if full in {"astrolabe.core.global_config.design_state", "global_config.design_state"}:
            if rel != "astrolabe/core/global_config.py":
                gc_ds += 1
        if rel not in ("astrolabe/design/types.py", "astrolabe/design/__init__.py"):
            if _is_legacy_type_alias_target(full):
                legacy_type_alias_lines.add(lineno)

    if rel != "astrolabe/design/legacy.py":
        if any(_is_legacy_module_target(t) for t in imported_targets):
            imports_legacy = True

    if rel.startswith("astrolabe/"):
        for target in imported_targets:
            if (target == "run"
                    or target.startswith("run.")
                    or target == "_load_run_module"
                    or target.endswith("._load_run_module")):
                run_rev = True

    if rel != "astrolabe/evaluators/utils.py":
        if any(_is_standard_scores_target(t) for t in imported_targets):
            uses_std_scores = True

    if any(_is_popen_target(t) for t in imported_targets):
        uses_popen = True

    # 2. Walk AST nodes for calls, attributes, names, args, and string literals.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if rel not in HIDDEN_ROOT_OWNERS and id(node) not in docstrings:
                if _has_hidden_root_segment(node.value):
                    hidden_roots.append(f"{rel}:{node.lineno}:{node.value}")
            continue

        if isinstance(node, ast.Call):
            resolved_callees = _resolve_dotted(node.func, bindings)

            if rel != "astrolabe/evaluators/scores.py" and not uses_flat_scores_ctor:
                if any(_is_scores_ctor_target(callee) for callee in resolved_callees):
                    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                    has_dict_splat = any(kw.arg is None for kw in node.keywords)
                    if kw_names & LEGACY_SCORES_KWARGS or (has_dict_splat and "overall" not in kw_names):
                        uses_flat_scores_ctor = True

            if any(_is_popen_target(callee) for callee in resolved_callees):
                uses_popen = True

            if rel != "astrolabe/initializers/config.py":
                if any(_is_normalize_config_target(callee) for callee in resolved_callees):
                    norm_calls += 1

            if rel != "astrolabe/evaluators/utils.py":
                if any(_is_standard_scores_target(callee) for callee in resolved_callees):
                    uses_std_scores = True

            # Dynamic importlib.import_module("run") / import_module("astrolabe.design.legacy")
            if any(c in {"importlib.import_module", "import_module"} for c in resolved_callees):
                mod_node: ast.AST | None = node.args[0] if node.args else None
                if mod_node is None:
                    for kw in node.keywords:
                        if kw.arg == "name":
                            mod_node = kw.value
                            break
                if isinstance(mod_node, ast.Constant) and isinstance(mod_node.value, str):
                    mod_arg = mod_node.value
                    if rel.startswith("astrolabe/") and (mod_arg == "run" or mod_arg.startswith("run.")):
                        run_rev = True
                    if rel != "astrolabe/design/legacy.py" and _is_legacy_module_target(mod_arg):
                        imports_legacy = True

            if rel.startswith("astrolabe/"):
                if any(c == "_load_run_module" or c.endswith("._load_run_module") for c in resolved_callees):
                    run_rev = True

        elif isinstance(node, ast.Attribute):
            resolved_attr = _resolve_dotted(node, bindings)
            if rel != "astrolabe/core/global_config.py":
                if any(_is_global_config_target(t) for t in resolved_attr):
                    uses_gc = True
                if node.attr == "design_state":
                    owner_targets = _resolve_dotted(node.value, bindings)
                    if any(_is_global_config_module(t) for t in owner_targets):
                        gc_ds += 1
            if any(_is_popen_target(t) for t in resolved_attr):
                uses_popen = True
            if rel != "astrolabe/evaluators/utils.py":
                if node.attr == "StandardScores" or any(_is_standard_scores_target(t) for t in resolved_attr):
                    uses_std_scores = True
            if rel.startswith("astrolabe/"):
                if node.attr in {"run_module", "_load_run_module"}:
                    run_rev = True
            if rel not in ("astrolabe/design/types.py", "astrolabe/design/__init__.py"):
                if any(_is_legacy_type_alias_target(t) for t in resolved_attr):
                    legacy_type_alias_lines.add(node.lineno)

        elif isinstance(node, ast.Name):
            resolved_name = _resolve_dotted(node, bindings)
            if rel != "astrolabe/core/global_config.py":
                if node.id == "global_config" or any(_is_global_config_target(t) for t in resolved_name):
                    uses_gc = True
                if isinstance(node.ctx, ast.Load) and any(
                    t in {"astrolabe.core.global_config.design_state", "global_config.design_state"}
                    for t in resolved_name
                ):
                    gc_ds += 1
            if rel != "astrolabe/evaluators/utils.py":
                if node.id == "StandardScores" or any(_is_standard_scores_target(t) for t in resolved_name):
                    uses_std_scores = True
            if rel.startswith("astrolabe/"):
                if node.id in {"run_module", "_load_run_module"}:
                    run_rev = True
            if rel not in ("astrolabe/design/types.py", "astrolabe/design/__init__.py"):
                if any(_is_legacy_type_alias_target(t) for t in resolved_name):
                    legacy_type_alias_lines.add(node.lineno)

        elif isinstance(node, ast.arg):
            if rel.startswith("astrolabe/") and node.arg == "run_module":
                run_rev = True

    return {
        "hidden_runtime_roots": hidden_roots,
        "uses_global_config": uses_gc,
        "global_config_design_state_refs": gc_ds,
        "imports_legacy_module": imports_legacy,
        "run_module_reverse_import": run_rev,
        "uses_standard_scores": uses_std_scores,
        "uses_flat_scores_ctor": uses_flat_scores_ctor,
        "legacy_type_alias_lines": len(legacy_type_alias_lines),
        "normalize_construction_config_calls": norm_calls,
        "uses_subprocess_popen": uses_popen,
        "parsed_with_ast": True,
    }


def _count_mpnn_classes() -> list[str]:
    found: list[str] = []
    mutators_dir = REPO_ROOT / "astrolabe" / "mutators"
    for path in sorted(mutators_dir.glob("*.py")):
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = _parse_python_ast(text, rel)
        if tree is None:
            for m in re.finditer(r"^class\s+(\w+Mutator)\b", text, re.MULTILINE):
                if any(tok in m.group(1) for tok in ("MPNN", "NeMO", "Surf")):
                    found.append(f"{rel}:{m.group(1)}")
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mutator"):
                if any(tok in node.name for tok in ("MPNN", "NeMO", "Surf")):
                    found.append(f"{rel}:{node.name}")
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
    flat_ctor_files: list[str] = []
    legacy_aliases_lines = 0
    norm_calls = 0
    popen_files: list[str] = []
    hidden_runtime_roots: list[str] = []

    for path in prod_files:
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        info = analyze_python_source(text, rel)

        hidden_runtime_roots.extend(info["hidden_runtime_roots"])
        if info["uses_global_config"]:
            gc_files.append(rel)
        gc_design_state += info["global_config_design_state_refs"]
        if info["imports_legacy_module"]:
            legacy_importers.append(rel)
        if info["run_module_reverse_import"]:
            run_reverse.append(rel)
        if info["uses_standard_scores"]:
            std_scores_prod.append(rel)
        if info["uses_flat_scores_ctor"]:
            flat_ctor_files.append(rel)
        legacy_aliases_lines += info["legacy_type_alias_lines"]
        norm_calls += info["normalize_construction_config_calls"]
        if info["uses_subprocess_popen"]:
            popen_files.append(rel)

    std_scores_tests: list[str] = []
    for path in test_files:
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        info = analyze_python_source(text, rel)
        if info["uses_standard_scores"]:
            std_scores_tests.append(rel)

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
    details["standard_scores_test_files"] = std_scores_tests
    details["scores_legacy_flat_ctor_files"] = flat_ctor_files
    details["run_module_reverse_importers"] = run_reverse
    details["legacy_module_importers"] = legacy_importers
    details["global_config_prod_files"] = gc_files
    details["subprocess_popen_prod_files"] = popen_files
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

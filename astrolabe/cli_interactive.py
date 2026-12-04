"""Interactive builders for task configurations and local environment settings."""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import pathlib
import shlex
import subprocess
import sys
from collections.abc import Callable
from functools import lru_cache
from shutil import which
from typing import Any, List, Optional

from omegaconf import OmegaConf

from astrolabe import backend_catalog
from astrolabe.dev_wrapper import (
    default_local_env_path_for_config_dir,
    write_astrolabe_python_hint_for_config_dir,
)
from astrolabe.doctor import (
    _classify_env_key_kind,
    _cmd_doctor,
    _expand_user_vars,
    _extract_oc_env_name,
    _validate_path_value,
)
from astrolabe.hydra_compose import (
    _compose_hydra_config,
    _default_config_dir,
    _ensure_sys_path_has_repo_root,
    _get_by_dotted_key,
    _list_available_tasks,
    _repo_root,
    _set_by_dotted_key,
    _split_overrides_string,
    _strip_defaults_key,
)
from astrolabe.mutator_config import DISABLED_MUTATOR_TYPES, MUTATOR_DEFAULTS
from astrolabe.runtime_requirements import task_requirements as _task_requirements


def _sanitize_name(raw: str) -> str:
    s = (raw or "").strip().lower().replace(" ", "_")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_-.")
    out = "".join([c for c in s if c in allowed])
    return out or "compose"


def _ast_literal(node: Any) -> Any:
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError, SyntaxError):
        return None


@lru_cache(maxsize=1)
def _loss_index_from_source() -> dict[str, dict]:
    """
    Fast loss registry snapshot without importing `astrolabe.losses` (which is slow).

    Returns mapping: loss_type -> {description, required_params, optional_params, supports_oligomer_specific}
    """
    losses_dir = _repo_root() / "astrolabe" / "losses"
    out: dict[str, dict] = {}
    if not losses_dir.exists():
        return out

    skip = {"__init__.py", "base.py", "utils.py"}
    for path in sorted(losses_dir.glob("*.py")):
        if path.name in skip:
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))

        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            dec_call = None
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                fn = dec.func
                if not (isinstance(fn, ast.Attribute) and fn.attr == "register"):
                    continue
                if not (isinstance(fn.value, ast.Name) and fn.value.id == "loss_registry"):
                    continue
                dec_call = dec
                break
            if dec_call is None:
                continue

            meta: dict[str, Any] = {
                "description": "",
                "required_params": [],
                "optional_params": [],
                "supports_oligomer_specific": False,
            }
            explicit_params = False
            name = None
            for kw in dec_call.keywords:
                if not kw.arg:
                    continue
                if kw.arg == "name":
                    v = _ast_literal(kw.value)
                    if isinstance(v, str) and v.strip():
                        name = v.strip()
                elif kw.arg == "description":
                    v = _ast_literal(kw.value)
                    if isinstance(v, str):
                        meta["description"] = v
                elif kw.arg == "supports_oligomer_specific":
                    v = _ast_literal(kw.value)
                    if isinstance(v, bool):
                        meta["supports_oligomer_specific"] = v
                elif kw.arg in {"params", "required_params", "optional_params"}:
                    v = _ast_literal(kw.value)
                    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
                        if kw.arg == "required_params":
                            meta["required_params"] = list(v)
                            explicit_params = True
                        elif kw.arg == "optional_params":
                            meta["optional_params"] = list(v)
                            explicit_params = True
                        else:
                            # "params" isn't enough to split req/opt; treat as optional list.
                            meta["optional_params"] = list(v)
                            explicit_params = True

            loss_name = name or node.name
            if not explicit_params:
                # Match LossRegistry.register() auto-inference rules.
                exclude = {"eval_result", "runtime_config", "oligo2complex"}
                args = [a.arg for a in (node.args.args or []) if a.arg not in exclude and a.arg != "self"]
                # positional defaults apply to last N args
                n_pos = len(args)
                n_def = len(node.args.defaults or [])
                req = args[: max(0, n_pos - n_def)]
                opt = args[max(0, n_pos - n_def) :]
                # kw-only
                kwonly = [a.arg for a in (node.args.kwonlyargs or []) if a.arg not in exclude and a.arg != "self"]
                kw_defs = list(node.args.kw_defaults or [])
                for i, k in enumerate(kwonly):
                    d = kw_defs[i] if i < len(kw_defs) else None
                    if d is None:
                        req.append(k)
                    else:
                        opt.append(k)
                meta["required_params"] = req
                meta["optional_params"] = opt

            out[str(loss_name)] = meta

    return out


def _scan_missing_keys_for_scaffold(cfg_obj: Any) -> List[str]:
    missing_keys: List[str] = []

    def _scan(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key = str(k)
                next_prefix = f"{prefix}.{key}" if prefix else key
                _scan(v, next_prefix)
            return
        if isinstance(node, list):
            for i, v in enumerate(node):
                next_prefix = f"{prefix}[{i}]"
                _scan(v, next_prefix)
            return
        if isinstance(node, str) and node.strip() == "???":
            if prefix:
                missing_keys.append(prefix)
            return

    _scan(cfg_obj)
    return [k for k in missing_keys if k]


def _parse_scalar_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    low = s.lower()
    if low in {"null", "none"}:
        return None
    if low in {"true", "false"}:
        return low == "true"
    # int/float best-effort
    try:
        if low.startswith("0") and len(low) > 1 and low[1].isdigit():
            return s  # keep leading-zero strings as strings
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _classify_scaffold_key_kind(key: str) -> str:
    if key == "out_dir":
        return "dir_may_create"
    if key.startswith("seqs."):
        return "sequence"
    if key.startswith("homologies."):
        return "file_or_null"
    if key.endswith(".json") or key.endswith(".jsonl"):
        return "file"
    return "string"


def _validate_scaffold_value(key: str, value: Any) -> tuple[bool, str]:
    kind = _classify_scaffold_key_kind(key)
    if kind == "string":
        if value is None:
            return False, "null_not_allowed"
        if str(value).strip() == "":
            return False, "empty"
        return True, "ok"

    if kind == "sequence":
        if value is None:
            return False, "null_not_allowed"
        s = str(value).strip()
        if not s:
            return False, "empty"
        if s.startswith("+"):
            s = s[1:]
        # Allow common AA alphabet + X
        allowed = set("ACDEFGHIKLMNPQRSTVWYXBZUOJ")  # permissive
        bad = [c for c in s.upper() if c not in allowed]
        if bad:
            return False, "bad_chars:%s" % "".join(sorted(set(bad))[:12])
        return True, "ok"

    if kind == "dir_may_create":
        if value is None:
            return False, "null_not_allowed"
        s = str(value).strip()
        if not s:
            return False, "empty"
        p = pathlib.Path(_expand_user_vars(s))
        if p.exists() and not p.is_dir():
            return False, "exists_not_dir"
        # allow non-existing (will be created by pipeline)
        return True, "ok"

    if kind == "file_or_null":
        if value is None:
            return True, "ok"
        s = str(value).strip()
        if not s:
            return False, "empty"
        p = pathlib.Path(_expand_user_vars(s))
        if not p.exists():
            return False, "missing"
        if not p.is_file():
            return False, "not_a_file"
        return True, "ok"

    return True, "ok"


def _prompt_line(
    prompt_text: str,
    *,
    default: str = "",
    path_kind: Optional[str] = None,
) -> str:
    """
    Read one line, best-effort with path completion + fuzzy matching.

    `path_kind`: "file" | "dir" | "path" | None
    """
    from prompt_toolkit import prompt as pt_prompt  # type: ignore
    from prompt_toolkit.completion import FuzzyCompleter, PathCompleter  # type: ignore
    from prompt_toolkit.key_binding import KeyBindings  # type: ignore

    completer = None
    if path_kind in {"file", "dir", "path"}:
        completer = FuzzyCompleter(
            PathCompleter(
                expanduser=True,
                only_directories=(path_kind == "dir"),
            )
        )

    kb = KeyBindings()

    @kb.add("enter")
    def _enter(event):  # pragma: no cover - interactive
        buf = event.current_buffer
        # If a completion menu is active, accept the current completion but do not submit.
        if buf.complete_state and buf.complete_state.current_completion:
            buf.apply_completion(buf.complete_state.current_completion)
            return
        buf.validate_and_handle()

    return pt_prompt(
        prompt_text,
        default=default or "",
        completer=completer,
        complete_while_typing=False,
        key_bindings=kb,
    ).strip()


def _prompt_choice_from_list(
    prompt_text: str,
    options: List[str],
    *,
    default: Optional[str] = None,
    allow_empty: bool = False,
) -> str:
    opts = [o for o in options if o]
    opt_map = {str(i + 1): o for i, o in enumerate(opts)}
    # When we show a narrowed "Matches:" list, allow choosing by 1-based index within that list.
    last_match_map: Optional[dict[str, str]] = None
    from prompt_toolkit import prompt as pt_prompt  # type: ignore
    from prompt_toolkit.completion import FuzzyCompleter, WordCompleter  # type: ignore
    from prompt_toolkit.key_binding import KeyBindings  # type: ignore
    while True:
        kb = KeyBindings()

        @kb.add("enter")
        def _enter(event):  # pragma: no cover - interactive
            buf = event.current_buffer
            if buf.complete_state and buf.complete_state.current_completion:
                buf.apply_completion(buf.complete_state.current_completion)
                return
            buf.validate_and_handle()

        completer = FuzzyCompleter(
            WordCompleter(opts + list(opt_map.keys()), ignore_case=True)
        )
        raw = pt_prompt(
            prompt_text,
            default=(default or ""),
            completer=completer,
            complete_while_typing=False,
            key_bindings=kb,
        ).strip()
        if not raw:
            if allow_empty:
                return ""
            if default is not None:
                return default
            continue

        # If user is picking from the most recently displayed narrowed match list, interpret
        # numbers against that list (not the global numbering of all options).
        if raw.isdigit() and last_match_map and raw in last_match_map:
            return last_match_map[raw]
        # Any non-numeric input invalidates the previous match list context.
        if not raw.isdigit():
            last_match_map = None

        if raw in {":back", "b", "back"}:
            if allow_empty:
                return ""
            continue
        if raw in opt_map:
            return opt_map[raw]
        low = raw.lower()
        for option in opts:
            if low == option.lower():
                return option
        matches = [o for o in opts if low in o.lower()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            print("Matches:")
            matches = matches[:30]
            last_match_map = {str(i + 1): o for i, o in enumerate(matches)}
            for i, o in enumerate(matches, start=1):
                print(f"{i:02d} {o}")
            continue
        print("ERR: no match")


def _prompt_words(prompt_text: str, words: List[str], *, default: str = "") -> str:
    """
    Prompt with fuzzy word completion (Tab to complete).
    """
    from prompt_toolkit import prompt as pt_prompt  # type: ignore
    from prompt_toolkit.completion import FuzzyCompleter, WordCompleter  # type: ignore
    from prompt_toolkit.key_binding import KeyBindings  # type: ignore

    kb = KeyBindings()

    @kb.add("enter")
    def _enter(event):  # pragma: no cover - interactive
        buf = event.current_buffer
        if buf.complete_state and buf.complete_state.current_completion:
            buf.apply_completion(buf.complete_state.current_completion)
            return
        buf.validate_and_handle()

    completer = FuzzyCompleter(WordCompleter([w for w in words if w], ignore_case=True))
    return pt_prompt(
        prompt_text,
        default=default or "",
        completer=completer,
        complete_while_typing=False,
        key_bindings=kb,
    ).strip()


def _prompt_expr_line(prompt_text: str, *, default: str, words: List[str]) -> str:
    """
    Prompt for a free-form expression string with word completion (Tab).

    Uses prompt_toolkit when available; falls back to input().
    """
    from prompt_toolkit import prompt as pt_prompt  # type: ignore
    from prompt_toolkit.completion import FuzzyCompleter, WordCompleter  # type: ignore
    from prompt_toolkit.key_binding import KeyBindings  # type: ignore

    kb = KeyBindings()

    @kb.add("enter")
    def _enter(event):  # pragma: no cover - interactive
        buf = event.current_buffer
        if buf.complete_state and buf.complete_state.current_completion:
            buf.apply_completion(buf.complete_state.current_completion)
            return
        buf.validate_and_handle()

    uniq: List[str] = []
    seen = set()
    for w in words:
        ww = str(w)
        if not ww or ww in seen:
            continue
        uniq.append(ww)
        seen.add(ww)

    completer = FuzzyCompleter(WordCompleter(uniq, ignore_case=True))
    return pt_prompt(
        prompt_text,
        default=default or "",
        completer=completer,
        complete_while_typing=False,
        complete_in_thread=True,
        key_bindings=kb,
    ).strip()


def _prompt_multi_select_from_list(prompt_text: str, options: List[str]) -> List[str]:
    """
    Multi-select via text input with completion.

    Input forms:
    - numbers: "1 3 4"
    - names: "MCMC, LigandMPNN"
    - mixed
    Empty / :back / b / back => []
    """
    opts = [o for o in options if o]
    if not opts:
        return []
    opt_map = {str(i + 1): o for i, o in enumerate(opts)}
    raw = _prompt_words(prompt_text, opts + list(opt_map.keys()), default="").strip()
    if raw in {"", ":back", "b", "back"}:
        return []
    toks = [t.strip() for t in raw.replace(",", " ").split() if t.strip()]
    picked: List[str] = []
    for t in toks:
        if t in opt_map:
            picked.append(opt_map[t])
            continue
        matches = [o for o in opts if t.lower() == o.lower()]
        if matches:
            picked.append(matches[0])
            continue
        matches = [o for o in opts if t.lower() in o.lower()]
        if len(matches) == 1:
            picked.append(matches[0])
            continue
    # de-dupe keep order
    seen = set()
    out: List[str] = []
    for x in picked:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def _compose_build_oligo_from_parts(parts: List[str]) -> str:
    # Allow input like ["A","+","B"] or ["A+B"] etc -> "AB"
    joined = "".join([p for p in parts if p and p != "+"]).strip()
    if "+" in joined:
        joined = "".join([x.strip() for x in joined.split("+") if x.strip()])
    return joined


def _compose_prompt_oligo_list(overlay_obj: dict, *, default: Optional[List[str]] = None) -> List[str]:
    seqs = overlay_obj.get("seqs")
    protos: List[str] = []
    if isinstance(seqs, dict):
        protos = sorted([str(k) for k in seqs.keys() if str(k)])
    if not protos:
        protos = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    cur = default or []
    cur_s = ", ".join(cur) if cur else ""
    raw = _prompt_words(
        "oligo (comma-sep; ':build' interactive) [%s]: " % cur_s if cur_s else "oligo (comma-sep; ':build' interactive): ",
        [":build", ":back"] + protos,
        default=cur_s,
    ).strip()
    if raw in {"", ":back", "b", "back"}:
        return cur
    if raw == ":build":
        built: List[str] = []
        while True:
            parts: List[str] = []
            while True:
                p = _prompt_words("add protomer (+ allowed; enter to finish oligomer): ", protos + ["+"], default="").strip()
                if p in {"", ":back", "b", "back"}:
                    break
                parts.append(p)
            ol = _compose_build_oligo_from_parts(parts)
            if ol:
                built.append(ol)
            more = input("add another oligomer? [y/N]: ").strip().lower()
            if more not in {"y", "yes"}:
                break
        return built or cur

    # Try literal list
    try:
        v = ast.literal_eval(raw)
        if isinstance(v, str):
            return [_compose_build_oligo_from_parts([v])]
        if isinstance(v, list):
            out = []
            for it in v:
                if it is None:
                    continue
                out.append(_compose_build_oligo_from_parts([str(it)]))
            return [x for x in out if x]
    except (ValueError, SyntaxError):
        pass

    # Comma/space list
    items = [x.strip() for x in raw.replace(" ", ",").split(",") if x.strip()]
    return [_compose_build_oligo_from_parts([x]) for x in items if _compose_build_oligo_from_parts([x])]


def _compose_expression_words(overlay_obj: dict, stage_conf: dict) -> List[str]:
    # Loss aliases (user-defined)
    loss_terms = _get_by_dotted_key(overlay_obj, "loss.loss_terms") or {}
    loss_aliases: List[str] = sorted([str(k) for k in loss_terms.keys()]) if isinstance(loss_terms, dict) else []

    # Standard evaluator score keys (common)
    score_keys = [
        "plddt",
        "ptm",
        "iptm",
        "pae",
        "pde",
    ]

    # Handy functions/constants for expressions
    funcs = ["min", "max", "abs", "sum", "len", "float", "int"]
    literals = ["true", "false", "null", "None"]
    ops = ["and", "or", "not"]

    # Oligomer prefixes (AB., ACD., ...) + expanded tokens like AB.plddt
    oligos = stage_conf.get("oligo")
    prefixes: List[str] = []
    expanded: List[str] = []
    if isinstance(oligos, list):
        for o in oligos:
            oo = str(o).strip()
            if not oo:
                continue
            prefixes.append(oo)
            prefixes.append(oo + ".")
            for k in score_keys:
                expanded.append(f"{oo}.{k}")
            for k in loss_aliases:
                expanded.append(f"{oo}.{k}")

    return expanded + prefixes + score_keys + loss_aliases + funcs + ops + literals


def _compose_default_config_tree(config_dir: pathlib.Path) -> dict:
    base_path = config_dir / "base.yaml"
    if not base_path.exists():
        return {}
    cfg = _compose_hydra_config(
        config_dir=config_dir.resolve(), config_name="base", overrides=["env=env"]
    )
    obj = OmegaConf.to_container(cfg, resolve=False)
    return obj if isinstance(obj, dict) else {}


def _flatten_dict_keys(obj: Any, *, prefix: str = "", max_depth: int = 2) -> List[str]:
    out: List[str] = []

    def _walk(node: Any, pfx: str, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                kk = str(k)
                np = f"{pfx}.{kk}" if pfx else kk
                out.append(np)
                _walk(v, np, depth + 1)

    _walk(obj, prefix, 1)
    # de-dupe keep order
    seen = set()
    dedup: List[str] = []
    for k in out:
        if k not in seen:
            dedup.append(k)
            seen.add(k)
    return dedup


def _ensure_dict_at(obj: dict, dotted_key: str) -> dict:
    """
    Ensure a dict exists at dotted_key and return the live reference.

    Important: do NOT use `... or {}` when retrieving nested dicts; that creates a
    detached dict when the real value is an empty dict.
    """
    cur = _get_by_dotted_key(obj, dotted_key)
    if isinstance(cur, dict):
        return cur
    _set_by_dotted_key(obj, dotted_key, {})
    cur2 = _get_by_dotted_key(obj, dotted_key)
    return cur2 if isinstance(cur2, dict) else {}


def _ensure_list_at(obj: dict, dotted_key: str) -> list:
    """
    Ensure a list exists at dotted_key and return the live reference.
    """
    cur = _get_by_dotted_key(obj, dotted_key)
    if isinstance(cur, list):
        return cur
    _set_by_dotted_key(obj, dotted_key, [])
    cur2 = _get_by_dotted_key(obj, dotted_key)
    return cur2 if isinstance(cur2, list) else []


def _compose_write_yaml(path: pathlib.Path, obj: dict, *, with_header: bool = True) -> None:
    header = "# @package _global_\n\n" if with_header else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(header + OmegaConf.to_yaml(OmegaConf.create(obj), resolve=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _compose_get_section_status(overlay_obj: dict) -> dict:
    loss_terms = _get_by_dotted_key(overlay_obj, "loss.loss_terms") or {}
    eval_terms = _get_by_dotted_key(overlay_obj, "evaluator.evaluator_terms") or {}
    mut_terms = _get_by_dotted_key(overlay_obj, "mutator.mutator_terms") or {}
    stages = _get_by_dotted_key(overlay_obj, "stages") or {}
    pred_terms = _get_by_dotted_key(overlay_obj, "predocker.predocker_terms") or {}
    return {
        "basic": any(k in overlay_obj for k in ["task_name", "out_dir", "steps", "seed"]),
        "evaluator": bool(isinstance(eval_terms, dict) and eval_terms),
        "mutator": bool(isinstance(mut_terms, dict) and mut_terms),
        "loss": bool(isinstance(loss_terms, dict) and loss_terms),
        "predocker": bool(isinstance(pred_terms, dict) and pred_terms),
        "stages": bool(isinstance(stages, dict) and stages),
    }


def _compose_validate_basic(overlay_obj: dict) -> List[str]:
    errs: List[str] = []
    for dotted in ["loss.loss_terms", "evaluator.evaluator_terms", "mutator.mutator_terms", "predocker.predocker_terms", "stages"]:
        v = _get_by_dotted_key(overlay_obj, dotted)
        if v is None:
            continue
        if not isinstance(v, dict):
            errs.append(f"{dotted}: expected dict, got {type(v).__name__}")

    eval_terms = _get_by_dotted_key(overlay_obj, "evaluator.evaluator_terms") or {}
    if isinstance(eval_terms, dict):
        for alias, conf in eval_terms.items():
            if not isinstance(conf, dict):
                errs.append(f"evaluator.evaluator_terms.{alias}: expected dict")
                continue
            if "_type" not in conf:
                errs.append(f"evaluator.evaluator_terms.{alias} missing _type")

    mut_terms = _get_by_dotted_key(overlay_obj, "mutator.mutator_terms") or {}
    if isinstance(mut_terms, dict):
        for alias, conf in mut_terms.items():
            if not isinstance(conf, dict):
                errs.append(f"mutator.mutator_terms.{alias}: expected dict")
                continue
            if "_type" not in conf:
                errs.append(f"mutator.mutator_terms.{alias} missing _type")

    # This is a partial overlay. Reference names and required initializer
    # fields can come from its base; validate the complete run at the shared
    # construction boundary after composition.
    initializer = overlay_obj.get("initializer")
    if initializer is not None and not isinstance(initializer, dict):
        errs.append("initializer: expected mapping")
    elif isinstance(initializer, dict) and initializer.get("kind") is not None:
        from astrolabe.initializers.config import KINDS
        if initializer["kind"] not in KINDS:
            errs.append(f"initializer.kind: expected one of {KINDS}")
        if initializer.get("mode") is not None:
            errs.append("Ambiguous initializer.kind with legacy mode")

    loss_terms = _get_by_dotted_key(overlay_obj, "loss.loss_terms") or {}
    if isinstance(loss_terms, dict):
        for alias, conf in loss_terms.items():
            if not isinstance(conf, dict):
                errs.append(f"loss.loss_terms.{alias}: expected dict")
                continue
            if "_type" not in conf:
                errs.append(f"loss.loss_terms.{alias} missing _type")

    pred_terms = _get_by_dotted_key(overlay_obj, "predocker.predocker_terms") or {}
    if isinstance(pred_terms, dict):
        for alias, conf in pred_terms.items():
            if not isinstance(conf, dict):
                errs.append(f"predocker.predocker_terms.{alias}: expected dict")
                continue
            if "_type" not in conf:
                errs.append(f"predocker.predocker_terms.{alias} missing _type")

    stages = _get_by_dotted_key(overlay_obj, "stages") or {}
    if isinstance(stages, dict):
        eval_aliases = set(eval_terms.keys()) if isinstance(eval_terms, dict) else set()
        mut_aliases = set(mut_terms.keys()) if isinstance(mut_terms, dict) else set()
        for stage_name, conf in stages.items():
            if not isinstance(conf, dict):
                errs.append(f"stages.{stage_name}: expected dict")
                continue
            ev = conf.get("evaluator")
            if ev and eval_aliases and str(ev) not in eval_aliases:
                errs.append(f"stages.{stage_name}.evaluator references unknown alias: {ev}")
            gate = conf.get("transition_consistency_gate")
            if isinstance(gate, dict):
                gate_ev = gate.get("evaluator")
                if gate_ev and eval_aliases and str(gate_ev) not in eval_aliases:
                    errs.append(
                        f"stages.{stage_name}.transition_consistency_gate.evaluator references unknown alias: {gate_ev}"
                    )
            muts = conf.get("mutators")
            if muts and isinstance(muts, list) and mut_aliases:
                for m in muts:
                    if str(m) not in mut_aliases:
                        errs.append(f"stages.{stage_name}.mutators references unknown alias: {m}")
            w = conf.get("mutator_weights")
            if isinstance(muts, list) and isinstance(w, list) and len(muts) != len(w):
                errs.append(f"stages.{stage_name}.mutator_weights length != mutators length")
            if "extra_template" in conf:
                errs.append(
                    f"stages.{stage_name}.extra_template is not supported; use transition_consistency_gate instead"
                )
            if gate is None:
                continue
            if stage_name == "default":
                errs.append("stages.default.transition_consistency_gate is not allowed")
                continue
            try:
                from astrolabe.stage_transition import (
                    TransitionConsistencyGateConfig,
                )

                TransitionConsistencyGateConfig.from_raw(gate, stage_name=stage_name)
            except ValueError as exc:
                message = str(exc).rstrip(".")
                prefix = f"Stage '{stage_name}' "
                if message.startswith(prefix):
                    message = f"stages.{stage_name}." + message[len(prefix):]
                errs.append(message)
    return errs


def _compose_section_basic(overlay_obj: dict) -> None:
    key_hints = {
        "task_name": "string",
        "out_dir": "dir_may_create",
        "steps": "int",
        "stages.default.mutation_num": "nonnegative integer|percentage|all",
        "seed": "int|null",
        "initializer.kind": "string(sequence_sampling|from_mutator|generator)",
        "initializer.sampling.aa_set": "string|list",
        "initializer.sampling.pssm.path": "file",
        "initializer.dplm_alias": "string|null",
        "initializer.mutator": "string|null",
        "initializer.structure": "structure reference name",
        "initializer.generator": "string(dplm|rfd3)",
        "initializer.rfd3.specification": "mapping|null",
        "initializer.rfd3.motif_map": "mapping",
        "enable_pyrosetta": "bool",
        "skip_complex_poses": "bool",
        "allow_mmcif_pdb_fallback": "bool",
    }
    keys = list(key_hints.keys()) + ["<custom dotted key>"]
    while True:
        print("basic: pick key to set (:back to menu)")
        for i, k in enumerate(keys, start=1):
            print(f"{i:02d} {k}")
        raw = input("basic> ").strip()
        if raw in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if raw in {":?", ":help"}:
            print("Enter number/key; or 'foo.bar=123'. Commands: :back")
            continue
        if "=" in raw and not raw.startswith("="):
            k, vraw = raw.split("=", 1)
            k = k.strip()
            val = _parse_scalar_value(vraw)
            _set_by_dotted_key(overlay_obj, k, val)
            continue

        choice = raw
        if not choice:
            continue
        if choice.isdigit() and 1 <= int(choice) <= len(keys):
            choice = keys[int(choice) - 1]
        if choice == "<custom dotted key>":
            dk = input("dotted key: ").strip()
            if not dk:
                continue
            cur = _get_by_dotted_key(overlay_obj, dk)
            rawv = input(f"{dk} = ").strip()
            if not rawv and cur is not None:
                rawv = str(cur)
            _set_by_dotted_key(overlay_obj, dk, _parse_scalar_value(rawv))
            continue
        if choice not in key_hints:
            print("ERR: unknown key")
            continue
        hint = key_hints[choice]
        cur = _get_by_dotted_key(overlay_obj, choice)
        cur_s = "" if cur is None else str(cur)
        pk = "dir" if hint == "dir_may_create" else None
        rawv = _prompt_line(f"{choice} ({hint}) [{cur_s}]: " if cur_s else f"{choice} ({hint}): ", default=cur_s, path_kind=pk)
        if rawv == ":back":
            continue
        if not rawv and cur_s:
            rawv = cur_s
        _set_by_dotted_key(overlay_obj, choice, _parse_scalar_value(rawv))


def _backend_type_choices(component: str) -> List[str]:
    """Offer config `_type` aliases, not catalog labels such as local_mutation."""
    disabled = DISABLED_MUTATOR_TYPES if component == "mutator" else ()
    return list(dict.fromkeys(
        alias
        for backend in backend_catalog.BACKENDS
        if backend.component == component and backend.name.lower() not in disabled
        for alias in backend.aliases
        if alias.lower() not in disabled
    ))


def _compose_section_evaluator(overlay_obj: dict, config_dir: pathlib.Path) -> None:
    evaluator_types = _backend_type_choices("evaluator")
    eval_terms = _ensure_dict_at(overlay_obj, "evaluator.evaluator_terms")
    defaults = _compose_default_config_tree(config_dir).get("evaluator") or {}

    def _edit_alias(alias: str) -> None:
        conf = eval_terms.get(alias) or {}
        if not isinstance(conf, dict):
            conf = {}
        t = str(conf.get("_type") or "").strip()
        # Match the evaluator factory's alias normalization.
        kind = t.lower()
        base_node = defaults.get("mol1" if kind == "mol-1" else kind)
        default_keys = _flatten_dict_keys(base_node)
        while True:
            print(json.dumps(conf, indent=2, sort_keys=True))
            raw = _prompt_words(
                "edit> field (Tab) or key=value (:back to stop): ",
                [":back", ":show", ":del"]
                + [k.split(".", 1)[0] for k in default_keys]
                + list(conf.keys()),
                default="",
            ).strip()
            if raw in {"", "b", "back", ":back"}:
                break
            if raw in {":show"}:
                continue
            if raw.startswith(":del"):
                dk = _prompt_choice_from_list(
                    "delete key: ",
                    sorted([k for k in conf.keys() if k != "_type"]),
                    allow_empty=True,
                )
                if dk:
                    conf.pop(dk, None)
                continue
            if "=" in raw:
                k, v = raw.split("=", 1)
                kk = k.strip()
                if kk == "_type":
                    print("ERR: _type locked; delete+re-add instead")
                    continue
                conf[kk] = _parse_scalar_value(v)
                continue

            field = raw.strip()
            if not field or field == "_type":
                continue
            cur = conf.get(field)
            cur_s = "" if cur is None else str(cur)
            hint = ""
            # pull hint from base defaults if present
            if isinstance(base_node, dict) and field in base_node:
                hint = f" (default type={type(base_node[field]).__name__})"
            v = _prompt_line(f"{field}{hint} [{cur_s}]: " if cur_s else f"{field}{hint}: ", default=cur_s)
            if v.strip() == "":
                continue
            try:
                conf[field] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                conf[field] = _parse_scalar_value(v)
        eval_terms[alias] = conf

    while True:
        print("evaluator: [a]dd [e]dit [d]elete :back")
        if eval_terms:
            for k in sorted(eval_terms.keys()):
                t = (eval_terms.get(k) or {}).get("_type") if isinstance(eval_terms.get(k), dict) else None
                print(f"- {k} (_type={t})")
        cmd = input("evaluator> ").strip()
        if cmd in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if cmd in {"a", "add"}:
            t = _prompt_choice_from_list("type (Tab to complete): ", evaluator_types, allow_empty=True)
            if not t:
                continue
            alias_default = t
            alias = input(f"alias [{alias_default}]: ").strip() or alias_default
            if not alias:
                continue
            eval_terms[alias] = {"_type": t}
            # Immediately allow setting type-specific fields (press Enter to skip).
            _edit_alias(alias)
            continue
        if cmd in {"d", "del", "delete"}:
            if not eval_terms:
                continue
            alias = _prompt_choice_from_list("delete alias: ", sorted(list(eval_terms.keys())), allow_empty=True)
            if not alias:
                continue
            eval_terms.pop(alias, None)
            continue
        if cmd in {"e", "edit"}:
            if not eval_terms:
                continue
            alias = _prompt_choice_from_list("edit alias: ", sorted(list(eval_terms.keys())), allow_empty=True)
            if not alias:
                continue
            _edit_alias(alias)
            continue
        if cmd in {":?", ":help"}:
            print("Add/edit evaluator_terms entries used by stages.evaluator.")
            continue


def _compose_section_mutator(overlay_obj: dict, config_dir: pathlib.Path) -> None:
    mutator_types = _backend_type_choices("mutator")
    mut_terms = _ensure_dict_at(overlay_obj, "mutator.mutator_terms")
    defaults = _compose_default_config_tree(config_dir).get("mutator") or {}

    def _edit_alias(alias: str) -> None:
        conf = mut_terms.get(alias) or {}
        if not isinstance(conf, dict):
            conf = {}
        t = str(conf.get("_type") or "").strip()
        base_node = {}
        for key in MUTATOR_DEFAULTS.get(t.lower(), (t,)):
            node = defaults.get(key)
            if isinstance(node, dict):
                base_node.update(node)
        default_keys = _flatten_dict_keys(base_node)
        while True:
            print(json.dumps(conf, indent=2, sort_keys=True))
            raw = _prompt_words(
                "edit> field (Tab) or key=value (:back to stop): ",
                [":back", ":show", ":del"]
                + [k.split(".", 1)[0] for k in default_keys]
                + list(conf.keys()),
                default="",
            ).strip()
            if raw in {"", "b", "back", ":back"}:
                break
            if raw in {":show"}:
                continue
            if raw.startswith(":del"):
                dk = _prompt_choice_from_list(
                    "delete key: ",
                    sorted([k for k in conf.keys() if k != "_type"]),
                    allow_empty=True,
                )
                if dk:
                    conf.pop(dk, None)
                continue
            if "=" in raw:
                k, v = raw.split("=", 1)
                kk = k.strip()
                if kk == "_type":
                    print("ERR: _type locked; delete+re-add instead")
                    continue
                conf[kk] = _parse_scalar_value(v)
                continue

            field = raw.strip()
            if not field or field == "_type":
                continue
            cur = conf.get(field)
            cur_s = "" if cur is None else str(cur)
            hint = ""
            if field in base_node:
                hint = f" (default type={type(base_node[field]).__name__})"
            v = _prompt_line(f"{field}{hint} [{cur_s}]: " if cur_s else f"{field}{hint}: ", default=cur_s)
            if v.strip() == "":
                continue
            try:
                conf[field] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                conf[field] = _parse_scalar_value(v)
        mut_terms[alias] = conf

    while True:
        print("mutator: [a]dd [e]dit [d]elete :back")
        if mut_terms:
            for k in sorted(mut_terms.keys()):
                t = (mut_terms.get(k) or {}).get("_type") if isinstance(mut_terms.get(k), dict) else None
                print(f"- {k} (_type={t})")
        cmd = input("mutator> ").strip()
        if cmd in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if cmd in {"a", "add"}:
            t = _prompt_choice_from_list("type (Tab to complete): ", mutator_types, allow_empty=True)
            if not t:
                continue
            alias_default = t
            alias = input(f"alias [{alias_default}]: ").strip() or alias_default
            if not alias:
                continue
            mut_terms[alias] = {"_type": t}
            # Immediately allow setting type-specific fields (press Enter to skip).
            _edit_alias(alias)
            continue
        if cmd in {"d", "del", "delete"}:
            if not mut_terms:
                continue
            alias = _prompt_choice_from_list("delete alias: ", sorted(list(mut_terms.keys())), allow_empty=True)
            if not alias:
                continue
            mut_terms.pop(alias, None)
            continue
        if cmd in {"e", "edit"}:
            if not mut_terms:
                continue
            alias = _prompt_choice_from_list("edit alias: ", sorted(list(mut_terms.keys())), allow_empty=True)
            if not alias:
                continue
            _edit_alias(alias)
            continue
        if cmd in {":?", ":help"}:
            print("Add/edit mutator_terms entries used by stages.mutators (mutator.names is ignored).")
            continue


def _compose_section_loss(overlay_obj: dict) -> None:
    # NOTE: do NOT import `astrolabe.losses` here (slow). Use source index instead.
    loss_index = _loss_index_from_source()
    loss_types = sorted(list(loss_index.keys()))
    loss_terms = _ensure_dict_at(overlay_obj, "loss.loss_terms")

    while True:
        print("loss: [a]dd [e]dit [d]elete :back")
        if loss_terms:
            for k in sorted(loss_terms.keys()):
                t = (loss_terms.get(k) or {}).get("_type") if isinstance(loss_terms.get(k), dict) else None
                print(f"- {k} (_type={t})")
        cmd = input("loss> ").strip()
        if cmd in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if cmd in {"a", "add"}:
            lt = _prompt_choice_from_list("loss type (Tab to complete): ", loss_types, allow_empty=True)
            if not lt:
                continue
            meta = loss_index.get(lt) or {}
            desc = str(meta.get("description") or "").strip()
            if desc:
                print(f"desc: {desc}")
            req_params = list(meta.get("required_params") or [])
            opt_params = list(meta.get("optional_params") or [])
            alias_default = lt
            alias = input(f"alias [{alias_default}]: ").strip() or alias_default
            if not alias:
                continue
            if alias in loss_terms:
                print("ERR: alias exists")
                continue
            conf: dict = {"_type": lt}
            raw_for = input("_for (oligo, comma-sep; blank skip): ").strip()
            if raw_for:
                conf["_for"] = [x.strip() for x in raw_for.split(",") if x.strip()]
            for p in req_params:
                cur = conf.get(p)
                cur_s = "" if cur is None else str(cur)
                v = _prompt_line(f"{p} (required) [{cur_s}]: " if cur_s else f"{p} (required): ", default=cur_s)
                conf[p] = _parse_scalar_value(v)
            for p in opt_params:
                cur = conf.get(p)
                cur_s = "" if cur is None else str(cur)
                v = _prompt_line(f"{p} (optional) [{cur_s}] (blank skip): ", default=cur_s)
                if v.strip() == "" and cur is None:
                    continue
                if v.strip() == "":
                    continue
                conf[p] = _parse_scalar_value(v)
            loss_terms[alias] = conf
            continue
        if cmd in {"d", "del", "delete"}:
            if not loss_terms:
                continue
            alias = _prompt_choice_from_list("delete alias: ", sorted(list(loss_terms.keys())), allow_empty=True)
            if not alias:
                continue
            loss_terms.pop(alias, None)
            continue
        if cmd in {"e", "edit"}:
            if not loss_terms:
                continue
            alias = _prompt_choice_from_list("edit alias: ", sorted(list(loss_terms.keys())), allow_empty=True)
            if not alias:
                continue
            conf = loss_terms.get(alias) or {}
            if not isinstance(conf, dict):
                conf = {}
            print(json.dumps(conf, indent=2, sort_keys=True))
            raw = input("set 'key=value' (under loss.loss_terms.<alias>), blank stops: ").strip()
            while raw:
                if "=" in raw:
                    k, v = raw.split("=", 1)
                    conf[k.strip()] = _parse_scalar_value(v)
                raw = input("... ").strip()
            loss_terms[alias] = conf
            continue
        if cmd in {":?", ":help"}:
            print("Losses live under loss.loss_terms; stage expressions reference aliases.")
            continue


def _compose_section_predocker(overlay_obj: dict) -> None:
    from astrolabe.predocker_config import SMALL_MOLECULE_METHODS, public_predocker_types
    from astrolabe.structure_processors.base import _PREDOCKER_TYPE_TO_MODULE  # type: ignore
    from astrolabe.structure_expressions import parse_structure_expression

    pred_terms = _ensure_dict_at(overlay_obj, "predocker.predocker_terms")

    types = public_predocker_types(_PREDOCKER_TYPE_TO_MODULE)

    def _edit_alias(alias: str) -> None:
        conf = pred_terms.get(alias) or {}
        if not isinstance(conf, dict):
            conf = {}
        print(json.dumps(conf, indent=2, sort_keys=True))
        raw = input("set 'key=value' (under predocker.predocker_terms.<alias>), blank stops: ").strip()
        while raw:
            if "=" in raw:
                k, v = raw.split("=", 1)
                kk = k.strip()
                if kk == "_type":
                    print("ERR: _type locked; delete+re-add instead")
                else:
                    conf[kk] = _parse_scalar_value(v)
            raw = input("... ").strip()
        pred_terms[alias] = conf

    while True:
        print("predocker: [a]dd [e]dit [d]elete :back")
        if pred_terms:
            for k in sorted(pred_terms.keys()):
                t = (pred_terms.get(k) or {}).get("_type") if isinstance(pred_terms.get(k), dict) else None
                print(f"- {k} (_type={t})")
        cmd = input("predocker> ").strip()
        if cmd in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if cmd in {"a", "add"}:
            t = _prompt_choice_from_list("type (Tab to complete): ", types, allow_empty=True)
            if not t:
                continue
            config = {"_type": t}
            if t == "small_molecule":
                method = _prompt_choice_from_list("method: ", list(SMALL_MOLECULE_METHODS), allow_empty=True)
                if not method:
                    continue
                config["method"] = method
            elif t == "align":
                expression = input("expression (e.g. align(AB,AC,by={B,C})): ").strip()
                if not expression:
                    continue
                try:
                    parse_structure_expression(expression)
                except ValueError as exc:
                    print(f"ERR: {exc}")
                    continue
                config["expression"] = expression
            alias_default = t
            alias = input(f"alias [{alias_default}]: ").strip() or alias_default
            if not alias:
                continue
            pred_terms[alias] = config
            # Immediately allow setting fields like exhaustiveness (press Enter to skip).
            _edit_alias(alias)
            continue
        if cmd in {"d", "del", "delete"}:
            if not pred_terms:
                continue
            alias = _prompt_choice_from_list("delete alias: ", sorted(list(pred_terms.keys())), allow_empty=True)
            if not alias:
                continue
            pred_terms.pop(alias, None)
            continue
        if cmd in {"e", "edit"}:
            if not pred_terms:
                continue
            alias = _prompt_choice_from_list("edit alias: ", sorted(list(pred_terms.keys())), allow_empty=True)
            if not alias:
                continue
            _edit_alias(alias)
            continue
        if cmd in {":?", ":help"}:
            print("Predockers are optional; mutator terms can reference predocker aliases.")
            continue


def _compose_section_stages(overlay_obj: dict) -> None:
    stages = _ensure_dict_at(overlay_obj, "stages")

    eval_terms = _get_by_dotted_key(overlay_obj, "evaluator.evaluator_terms") or {}
    mut_terms = _get_by_dotted_key(overlay_obj, "mutator.mutator_terms") or {}

    eval_aliases = sorted(list(eval_terms.keys())) if isinstance(eval_terms, dict) else []
    mut_aliases = sorted(list(mut_terms.keys())) if isinstance(mut_terms, dict) else []

    def _edit_stage(name: str) -> None:
        conf = stages.get(name) or {}
        if not isinstance(conf, dict):
            conf = {}
        print(f"edit stage: {name} (enter/b/back to stop)")
        fields = [
            "evaluator",
            "oligo",
            "mutators",
            "mutator_weights",
            "weighted_score_expression",
            "acceptance_threshold",
            "early_stopping",
            "_entrance",
            "mutation_num",
        ]
        while True:
            print(json.dumps(conf, indent=2, sort_keys=True))
            raw = _prompt_words(
                "stage> field (Tab) or key=value: ",
                fields
                + [":show", ":del", ":back"]
                + eval_aliases
                + mut_aliases,
                default="",
            ).strip()
            if raw in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
                break
            if raw in {":show"}:
                continue
            if raw.startswith(":del"):
                _, *rest = raw.split(" ", 1)
                tgt = rest[0].strip() if rest else ""
                if not tgt:
                    tgt = _prompt_choice_from_list("delete field: ", fields, allow_empty=True)
                if tgt and tgt in conf:
                    conf.pop(tgt, None)
                continue
            if "=" in raw:
                k, v = raw.split("=", 1)
                kk = k.strip()
                vv = v.strip()
                if kk in {"oligo", "mutators", "mutator_weights"}:
                    try:
                        conf[kk] = ast.literal_eval(vv)
                    except (ValueError, SyntaxError):
                        conf[kk] = [x.strip() for x in vv.split(",") if x.strip()]
                else:
                    conf[kk] = vv if kk.endswith("expression") or kk.endswith("threshold") or kk.endswith("stopping") or kk == "_entrance" else _parse_scalar_value(vv)
                continue

            field = raw
            if field == "evaluator":
                if eval_aliases:
                    ev = _prompt_choice_from_list("evaluator alias (Tab): ", eval_aliases, allow_empty=True)
                    if ev:
                        conf["evaluator"] = ev
                else:
                    ev = input("evaluator alias: ").strip()
                    if ev:
                        conf["evaluator"] = ev
                continue
            if field == "mutators":
                if mut_aliases:
                    muts = _prompt_multi_select_from_list("mutators (Tab; comma/space): ", mut_aliases)
                    if muts:
                        conf["mutators"] = muts
                else:
                    vv = input("mutators (comma): ").strip()
                    if vv:
                        conf["mutators"] = [x.strip() for x in vv.split(",") if x.strip()]
                continue
            if field == "oligo":
                cur_list = conf.get("oligo") if isinstance(conf.get("oligo"), list) else None
                ols = _compose_prompt_oligo_list(overlay_obj, default=cur_list or [])
                if ols:
                    conf["oligo"] = ols
                continue
            if field == "mutator_weights":
                muts = conf.get("mutators") if isinstance(conf.get("mutators"), list) else []
                if muts:
                    weights: List[float] = []
                    for m in muts:
                        w = _prompt_line(f"weight for {m} [1.0]: ", default="1.0")
                        weights.append(float(w))
                    conf["mutator_weights"] = weights
                else:
                    vv = input("mutator_weights (python list or comma): ").strip()
                    if vv:
                        try:
                            conf["mutator_weights"] = ast.literal_eval(vv)
                        except (ValueError, SyntaxError):
                            conf["mutator_weights"] = [float(x) for x in vv.split(",") if x.strip()]
                continue
            if field in {"weighted_score_expression", "acceptance_threshold", "early_stopping", "_entrance"}:
                cur = str(conf.get(field) or "")
                words = _compose_expression_words(overlay_obj, conf)
                v = _prompt_expr_line(f"{field}: ", default=cur, words=words)
                if v.strip() == "":
                    conf[field] = None
                else:
                    conf[field] = v
                continue
            if field in {"mutation_num"}:
                cur = conf.get("mutation_num")
                cur_s = "" if cur is None else str(cur)
                v = _prompt_line(f"mutation_num [{cur_s}]: " if cur_s else "mutation_num: ", default=cur_s)
                conf["mutation_num"] = _parse_scalar_value(v)
                continue

            print("ERR: unknown field")
        stages[name] = conf

    while True:
        print("stages: [a]dd [e]dit [d]elete :back")
        if stages:
            for k in sorted(stages.keys()):
                ev = (stages.get(k) or {}).get("evaluator") if isinstance(stages.get(k), dict) else None
                print(f"- {k} (evaluator={ev})")
        cmd = _prompt_words(
            "stages> ",
            ["add", "a", "edit", "e", "delete", "del", "d", ":back", "back", "b"]
            + sorted(list(stages.keys())),
            default="",
        ).strip()
        if cmd in {"", "b", "back", ":back", ":q", ":quit", ":exit"}:
            return
        if cmd in {"a", "add"}:
            name = input("stage name [default]: ").strip() or "default"
            if name in stages:
                print("ERR: exists")
                continue
            stages[name] = {}
            _edit_stage(name)
            continue
        if cmd in {"e", "edit"}:
            if not stages:
                stages["default"] = {}
            name = _prompt_choice_from_list(
                "stage name: ", sorted(list(stages.keys())), default="default", allow_empty=True
            ) or "default"
            _edit_stage(name)
            continue
        if cmd in {"d", "del", "delete"}:
            if not stages:
                continue
            name = _prompt_choice_from_list(
                "delete stage: ", sorted(list(stages.keys())), allow_empty=True
            )
            if not name:
                continue
            stages.pop(name, None)
            continue
        if cmd in {":?", ":help"}:
            if eval_aliases:
                print("Known evaluator aliases: " + ", ".join(eval_aliases))
            if mut_aliases:
                print("Known mutator aliases: " + ", ".join(mut_aliases))
            continue


def _interactive_scaffold_prompt(key: str, current: Optional[Any]) -> Any:
    kind = _classify_scaffold_key_kind(key)
    cur_s = "" if current is None else str(current)

    while True:
        if cur_s:
            prompt = f"{key} ({kind}) [{cur_s}]: "
        else:
            prompt = f"{key} ({kind}): "
        raw = _prompt_line(prompt, default=cur_s, path_kind="dir" if kind == "dir_may_create" else "file" if kind == "file_or_null" else None)
        if not raw:
            print("ERR: empty")
            continue

        if raw in {":q", ":quit", ":exit"}:
            raise SystemExit(1)
        if raw in {":?", ":help"}:
            print("Commands: :back previous | :q quit | !<cmd> use stdout | :which <exe> | :glob <pattern>")
            continue
        if raw == ":back":
            return ":back"
        if raw.startswith(":which "):
            exe = raw.split(" ", 1)[1].strip()
            p = which(exe) or ""
            print(p if p else f"ERR: not found in PATH: {exe}")
            if p:
                cur_s = p
            continue
        if raw.startswith(":glob "):
            pat = raw.split(" ", 1)[1].strip()
            matches = sorted(glob.glob(_expand_user_vars(pat)))
            if not matches:
                print(f"ERR: no matches: {pat}")
                continue
            if len(matches) == 1:
                cur_s = matches[0]
                print(cur_s)
                continue
            for i, m in enumerate(matches[:50], start=1):
                print(f"{i:02d} {m}")
            choice = input("pick number: ").strip()
            try:
                idx = int(choice)
                cur_s = matches[idx - 1]
                print(cur_s)
            except (ValueError, IndexError):
                print("ERR: bad choice")
            continue
        if raw.startswith("!"):
            cmd = raw[1:].strip()
            if not cmd:
                print("ERR: empty shell cmd")
                continue
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"ERR: cmd failed rc={res.returncode}")
                if res.stderr:
                    print(res.stderr.strip().splitlines()[-1])
                continue
            out = (res.stdout or "").strip().splitlines()
            if not out:
                print("ERR: cmd stdout empty")
                continue
            raw = out[-1].strip()

        val = _parse_scalar_value(raw)
        ok, reason = _validate_scaffold_value(key, val)
        if ok:
            return val
        print(f"ERR: {reason}")


def _interactive_env_prompt(
    key: str,
    current: Optional[str],
    *,
    env_path: pathlib.Path | None = None,
) -> str:
    kind = _classify_env_key_kind(key)
    cur = "" if current is None else str(current)
    while True:
        hint = f" ({kind})" if kind else ""
        if cur:
            prompt = f"{key}{hint} [{cur}]: "
        else:
            prompt = f"{key}{hint}: "
        raw = _prompt_line(prompt, default=cur, path_kind=kind if kind in {"file", "dir", "path"} else "path")
        if not raw:
            print("ERR: empty")
            continue

        if raw in {":q", ":quit", ":exit"}:
            raise SystemExit(1)
        if raw == ":back":
            return ":back"
        if raw in {":?", ":help"}:
            print("Commands: :back previous | :q quit | !<cmd> use stdout as value | :which <exe> | :glob <pattern>")
            continue
        if raw.startswith(":which "):
            exe = raw.split(" ", 1)[1].strip()
            p = which(exe) or ""
            print(p if p else f"ERR: not found in PATH: {exe}")
            if p:
                cur = p
            continue
        if raw.startswith(":glob "):
            pat = raw.split(" ", 1)[1].strip()
            matches = sorted(glob.glob(_expand_user_vars(pat)))
            if not matches:
                print(f"ERR: no matches: {pat}")
                continue
            if len(matches) == 1:
                cur = matches[0]
                print(cur)
                continue
            for i, m in enumerate(matches[:50], start=1):
                print(f"{i:02d} {m}")
            choice = input("pick number: ").strip()
            try:
                idx = int(choice)
                cur = matches[idx - 1]
                print(cur)
            except (ValueError, IndexError):
                print("ERR: bad choice")
            continue
        if raw.startswith("!"):
            cmd = raw[1:].strip()
            if not cmd:
                print("ERR: empty shell cmd")
                continue
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"ERR: cmd failed rc={res.returncode}")
                if res.stderr:
                    print(res.stderr.strip().splitlines()[-1])
                continue
            out = (res.stdout or "").strip().splitlines()
            if not out:
                print("ERR: cmd stdout empty")
                continue
            raw = out[-1].strip()

        # UX: if a file is required but user hits enter on an existing directory,
        # treat it as "drill into this dir" instead of a hard error / advancing.
        if kind == "file" and "${" not in raw:
            expanded = _expand_user_vars(raw)
            p = pathlib.Path(expanded)
            if p.exists() and p.is_dir():
                cur = str(p.resolve())
                if not cur.endswith(os.sep):
                    cur += os.sep
                print(cur)
                continue

        ok, reason = _validate_path_value(key, raw, env_path=env_path)
        if ok:
            return raw
        print(f"ERR: {reason} -> {raw}")


def _require_interactive_tty(command_name: str) -> bool:
    if sys.stdin.isatty():
        return True
    print(
        f"{command_name} requires an interactive TTY.",
        file=sys.stderr,
    )
    return False


def _cmd_wizard(ns: argparse.Namespace, *, run_task: Callable[[argparse.Namespace], int]) -> int:
    if not _require_interactive_tty("astrolabe config wizard"):
        return 2

    config_dir = pathlib.Path(ns.config_dir).resolve() if ns.config_dir else _default_config_dir()
    _ensure_sys_path_has_repo_root(config_dir)

    config_file_raw = ns.standalone
    if not config_file_raw:
        config_file_raw = input("config file path: ").strip()
    if not config_file_raw:
        raise ValueError("Missing config file path.")

    config_file_path = pathlib.Path(config_file_raw).expanduser().resolve()
    if not config_file_path.exists():
        raise FileNotFoundError(f"config file not found: {config_file_path}")

    external_cfg = OmegaConf.load(str(config_file_path))
    external_raw = OmegaConf.to_container(external_cfg, resolve=False)
    missing_keys: List[str] = []

    def _scan_raw(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                _scan_raw(value, next_prefix)
            return
        if isinstance(node, list):
            for idx, value in enumerate(node):
                _scan_raw(value, f"{prefix}[{idx}]")
            return
        if isinstance(node, str) and node.strip() == "???" and prefix:
            missing_keys.append(prefix)

    _scan_raw(external_raw)
    missing_keys = sorted(set([k for k in missing_keys if k]))

    overrides: List[str] = []
    if missing_keys:
        print("Missing keys:")
        for key in missing_keys:
            print(f"- {key}")
        for key in missing_keys:
            value = input(f"{key} = ").strip()
            if value:
                overrides.append(f"{key}={value}")

    if ns.overrides:
        overrides.extend(_split_overrides_string(ns.overrides))

    cmd = [
        "astrolabe",
        *(["--config-dir", str(config_dir)] if ns.config_dir else []),
        "run",
        "--standalone",
        str(config_file_path),
    ]
    if ns.task:
        cmd.extend(["--task", ns.task])
    if overrides:
        cmd.extend(["--overrides", " ".join(overrides)])
    if ns.print_config:
        cmd.append("--print-config")
    if ns.dry_run:
        cmd.append("--dry-run")

    print("Command:")
    print(" ".join(shlex.quote(c) for c in cmd))

    if not ns.execute:
        return 0

    run_ns = argparse.Namespace(
        cmd="run",
        config_dir=str(config_dir) if ns.config_dir else None,
        task=ns.task,
        standalone=str(config_file_path),
        overlay=None,
        chdir=True,
        overrides=" ".join(overrides) if overrides else None,
        overrides_file=None,
        print_config=ns.print_config,
        dry_run=ns.dry_run,
        hydra_overrides=[],
        autoselect_gpu=bool(getattr(ns, "autoselect_gpu", False)),
    )
    return run_task(run_ns)


def _cmd_compose(ns: argparse.Namespace) -> int:
    if not _require_interactive_tty("astrolabe config compose"):
        return 2

    config_dir = pathlib.Path(ns.config_dir).resolve() if ns.config_dir else _default_config_dir()
    _ensure_sys_path_has_repo_root(config_dir)

    base_kind = (ns.base or "").strip().lower() if getattr(ns, "base", None) else ""
    base_task = getattr(ns, "task", None)

    if not base_kind:
        raw = input("base [base/template] (default: base): ").strip().lower()
        base_kind = raw or "base"
    if base_kind not in {"base", "template"}:
        print("ERR: base must be 'base' or 'template'")
        return 2
    if base_kind == "template" and not base_task:
        tasks = _list_available_tasks(config_dir)
        if not tasks:
            raise RuntimeError(f"No templates found under: {config_dir}")
        print("Available templates:")
        for idx, task_name in enumerate(tasks, start=1):
            print(f"{idx:02d} {task_name}")
        base_task = _prompt_choice_from_list("template: ", tasks)

    name = (ns.name or "").strip() if getattr(ns, "name", None) else ""
    if not name:
        name = input("name (used for output filenames): ").strip()
    name = _sanitize_name(name or "compose")

    overlay_out = (
        pathlib.Path(ns.overlay_out).expanduser().resolve()
        if getattr(ns, "overlay_out", None)
        else pathlib.Path(f"d.{name}.overlay.yaml").resolve()
    )
    standalone_out = (
        pathlib.Path(ns.standalone_out).expanduser().resolve()
        if getattr(ns, "standalone_out", None)
        else pathlib.Path(f"{name}.yaml").resolve()
    )

    overlay_obj: dict = {}

    def _write(*, write_standalone: bool, write_overlay: bool) -> None:
        base_ref = base_task if base_kind == "template" else "base"
        if write_standalone:
            standalone_obj = {"defaults": [base_ref, "_self_"]}
            standalone_obj.update(OmegaConf.to_container(OmegaConf.create(overlay_obj), resolve=False) or {})
            _compose_write_yaml(standalone_out, standalone_obj, with_header=True)
            print(f"Wrote: {standalone_out}")
        if write_overlay:
            _compose_write_yaml(overlay_out, overlay_obj, with_header=True)
            print(f"Wrote: {overlay_out}")
        print("Run examples:")
        if write_standalone:
            print(f"  astrolabe run --standalone {shlex.quote(str(standalone_out))}")
        if write_overlay:
            if base_kind == "template" and base_task:
                print(f"  astrolabe run --task {shlex.quote(str(base_task))} --overlay {shlex.quote(str(overlay_out))}")
            else:
                print(f"  astrolabe run --task base --overlay {shlex.quote(str(overlay_out))}")

    while True:
        section_status = _compose_get_section_status(overlay_obj)
        print("== astrolabe config compose ==")
        print(f"base: {base_kind}{'/' + str(base_task) if base_kind == 'template' else ''}")
        print(f"overlay: {overlay_out.name}  standalone: {standalone_out.name}")
        print("sections: basic evaluator mutator loss predocker stages")
        print("status: " + " ".join([f"{key}={'ok' if value else 'empty'}" for key, value in section_status.items()]))
        raw = _prompt_words(
            "compose> ",
            [
                "basic",
                "evaluator",
                "mutator",
                "loss",
                "predocker",
                "stages",
                ":show",
                ":validate",
                ":write",
                ":write-all",
                ":write-overlay",
                ":quit",
                ":help",
            ],
        ).strip()
        if raw in {":q", ":quit", ":exit"}:
            return 0
        if raw in {":w", ":write"}:
            _write(write_standalone=True, write_overlay=False)
            continue
        if raw in {":write-all"}:
            _write(write_standalone=True, write_overlay=True)
            continue
        if raw in {":write-overlay"}:
            _write(write_standalone=False, write_overlay=True)
            continue
        if raw in {":v", ":validate"}:
            errs = _compose_validate_basic(overlay_obj)
            if errs:
                print("ERRS:")
                for err in errs:
                    print("- " + err)
            else:
                print("OK")
            continue
        if raw in {":show"}:
            print(OmegaConf.to_yaml(OmegaConf.create(overlay_obj), resolve=False))
            continue
        if raw in {":?", ":help"} or not raw:
            print("Commands: basic|evaluator|mutator|loss|predocker|stages | :show :validate :write :write-all :write-overlay :quit")
            continue

        cmd = raw.lower()
        if cmd == "basic":
            _compose_section_basic(overlay_obj)
            continue
        if cmd == "evaluator":
            _compose_section_evaluator(overlay_obj, config_dir)
            continue
        if cmd == "mutator":
            _compose_section_mutator(overlay_obj, config_dir)
            continue
        if cmd == "loss":
            _compose_section_loss(overlay_obj)
            continue
        if cmd == "predocker":
            _compose_section_predocker(overlay_obj)
            continue
        if cmd == "stages":
            _compose_section_stages(overlay_obj)
            continue
        print("ERR: unknown command (try :help)")


def _cmd_scaffold(ns: argparse.Namespace) -> int:
    if not _require_interactive_tty("astrolabe config scaffold"):
        return 2

    config_dir = pathlib.Path(ns.config_dir).resolve() if ns.config_dir else _default_config_dir()
    task = ns.task
    if not task:
        raise ValueError("--task is required for scaffold.")
    task_path = config_dir / f"{task}.yaml"
    if not task_path.exists():
        tasks = _list_available_tasks(config_dir)
        hint = f" Available tasks: {', '.join(tasks)}" if tasks else ""
        raise FileNotFoundError(f"Task template not found: {task_path}.{hint}")

    template_cfg = OmegaConf.load(str(task_path))
    template_raw = OmegaConf.to_container(template_cfg, resolve=False)
    missing_keys = _scan_missing_keys_for_scaffold(template_raw)
    missing_keys = list(dict.fromkeys(missing_keys))
    if not missing_keys:
        print("No '???' keys found in template; nothing to scaffold.")
        return 0

    out_path = pathlib.Path(ns.out).expanduser().resolve() if ns.out else pathlib.Path(f"d.{task}.overlay.yaml").resolve()
    overlay_obj: dict = {}

    index = 0
    while index < len(missing_keys):
        key = missing_keys[index]
        current = _get_by_dotted_key(overlay_obj, key)
        value = _interactive_scaffold_prompt(key, current)
        if value == ":back":
            index = max(0, index - 1)
            continue
        _set_by_dotted_key(overlay_obj, key, value)
        index += 1

    _compose_write_yaml(out_path, overlay_obj, with_header=True)
    print(f"Wrote: {out_path}")
    print("Next:")
    print(" ".join([shlex.quote("astrolabe"), "run", "--task", shlex.quote(task), "--overlay", shlex.quote(str(out_path))]))
    return 0


def _cmd_env_wizard(ns: argparse.Namespace) -> int:
    if not _require_interactive_tty("astrolabe env wizard"):
        return 2

    config_dir = pathlib.Path(ns.config_dir).resolve() if ns.config_dir else _default_config_dir()
    task_path = config_dir / f"{ns.task}.yaml"
    if not task_path.exists():
        tasks = _list_available_tasks(config_dir)
        hint = f" Available tasks: {', '.join(tasks)}" if tasks else ""
        raise FileNotFoundError(f"Task template not found: {task_path}.{hint}")

    task_cfg = OmegaConf.load(str(task_path))
    task_cfg = _strip_defaults_key(task_cfg)
    req = _task_requirements(OmegaConf.to_container(task_cfg, resolve=False))

    env_in = pathlib.Path(ns.env).expanduser().resolve() if ns.env else default_local_env_path_for_config_dir(config_dir)
    env_out = pathlib.Path(ns.out).expanduser().resolve() if ns.out else env_in
    if env_in.exists():
        base_cfg = OmegaConf.load(str(env_in))
        base_obj = OmegaConf.to_container(base_cfg, resolve=False)
        if not isinstance(base_obj, dict):
            base_obj = {}
    else:
        base_obj = {}

    required_keys = list(req.get("required_env_keys") or [])
    reason_map = dict(req.get("env_key_reasons") or {})
    if not required_keys:
        print("No required env keys inferred for task.")

    index = 0
    while index < len(required_keys):
        key = required_keys[index]
        current_value = _get_by_dotted_key(base_obj, key)
        current = None if current_value is None else str(current_value)
        ok = False
        why = reason_map.get(key)
        if why:
            print(f"WHY: {key} -> {why}")
        env_var = _extract_oc_env_name(current or "")
        if env_var:
            print(
                f"NOTE: current value is an oc.env placeholder; set {env_var} in your shell/.env or replace it here."
            )
        if current:
            ok, reason = _validate_path_value(key, current, env_path=env_in)
            if reason == "interpolated":
                ok = False
        if ok and not ns.force:
            index += 1
            continue
        new_value = _interactive_env_prompt(key, current, env_path=env_in)
        if new_value == ":back":
            index = max(0, index - 1)
            continue
        _set_by_dotted_key(base_obj, key, new_value)
        index += 1

    _compose_write_yaml(env_out, base_obj, with_header=True)
    write_astrolabe_python_hint_for_config_dir(
        config_dir,
        _get_by_dotted_key(base_obj, "subprocess_envs.gh.python_bin"),
    )
    print(f"Wrote: {env_out}")

    doctor_ns = argparse.Namespace(
        config_dir=str(config_dir),
        env=str(env_out),
        task=str(ns.task),
        resolve=True,
        strict=True,
        python_deps=True,
        format="text",
        show_ok=bool(ns.show_ok),
        soft_fail=bool(ns.soft_fail),
    )
    return _cmd_doctor(doctor_ns)

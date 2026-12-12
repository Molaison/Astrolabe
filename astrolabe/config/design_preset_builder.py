from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from omegaconf import OmegaConf


ComposeConfig = Callable[..., Any]
DumpConfig = Callable[[Any, str | None], None]
MutateConfig = Callable[[Any], None]
RunConfig = Callable[..., None]

DRY_RUN_HELP = (
    "Preview without running. The terminal shows a task summary. "
    "Add --print-config or redirect stdout for the full YAML."
)


def terminal_preview(ns: argparse.Namespace, cfg: Any, *, repeats=(), gpus=None) -> str | None:
    """Describe the requested work, not the model's internal defaults."""
    if not (getattr(ns, "dry_run", False) and sys.stdout.isatty()):
        return None
    if getattr(ns, "print_config", False) or getattr(ns, "explain", False):
        return None

    def short_list(items: Sequence) -> str:
        shown = ", ".join(str(item) for item in items[:4])
        return shown if len(items) <= 4 else f"{shown} (+{len(items) - 4} more)"

    from astrolabe.config.configuration import (
        SearchAlgorithm, selected_search_target, selects_proposal_only, selects_repeat_design,
    )

    task = cfg.get("task_name") or getattr(ns, "task", None) or "unnamed task"
    algorithm = selected_search_target(cfg) or SearchAlgorithm.SEQUENTIAL
    proposal_only = selects_proposal_only(cfg)
    repeat_design = selects_repeat_design(cfg)
    mode = "proposal only" if proposal_only else algorithm.value
    if repeat_design:
        mode = f"repeat design, {mode}"
    lines = [f"Preview: {task} / {mode} (nothing started)"]
    source = getattr(ns, "standalone", None) or getattr(ns, "task", None)
    if source and source != task:
        lines.append(f"Input: {source}")
    stages = cfg.get("stages")
    if isinstance(stages, Mapping) and stages:
        lines.append(f"Stages: {short_list(list(stages))}")
        evaluators = []
        for stage in stages.values():
            names = stage.get("evaluator") if isinstance(stage, Mapping) else None
            if isinstance(names, str):
                names = [names]
            if isinstance(names, Sequence):
                evaluators.extend(name for name in names if isinstance(name, str))
        if evaluators:
            lines.append(f"Evaluators: {short_list(list(dict.fromkeys(evaluators)))}")
    if not proposal_only and not repeat_design and algorithm == SearchAlgorithm.SEQUENTIAL and cfg.get("steps") is not None:
        lines.append(f"Steps: {cfg['steps']}")
    if repeats:
        lines.append(f"Repeats: {len(repeats)}  Seeds: {short_list([r.seed for r in repeats])}")
    elif cfg.get("repeats") is not None:
        lines.append(f"Repeats: {cfg['repeats']}")
    if gpus:
        lines.append(f"Requested GPUs: {short_list(gpus)}")
    if cfg.get("out_dir"):
        lines.append(f"Output base: {cfg['out_dir']}")
    if getattr(ns, "dump_config", None):
        lines.append(f"Save configuration: {ns.dump_config}")
    lines.append("Full YAML: --dry-run --print-config")
    return "\n".join(lines)


def config_dir_from_namespace(
    ns: argparse.Namespace,
    *,
    default_config_dir: Callable[[], pathlib.Path],
) -> pathlib.Path:
    raw_config_dir = getattr(ns, "config_dir", None)
    return pathlib.Path(raw_config_dir).resolve() if raw_config_dir else default_config_dir()


def compose_config_from_namespace(
    ns: argparse.Namespace,
    *,
    config_name: str,
    default_config_dir: Callable[[], pathlib.Path],
    compose_config: ComposeConfig,
) -> Any:
    return compose_config(
        config_dir=config_dir_from_namespace(ns, default_config_dir=default_config_dir),
        config_name=config_name,
        overrides=[],
    )


def finish_config(
    ns: argparse.Namespace,
    cfg: Any,
    *,
    dump_config: DumpConfig,
    run_config: RunConfig,
    resolve_print: bool = False,
) -> int:
    capture = getattr(ns, "_capture_run_config", None)
    if capture is not None:
        capture(cfg)
        return 0

    dry_run = bool(getattr(ns, "dry_run", False))
    if getattr(ns, "print_config", False) or dry_run:
        preview = terminal_preview(ns, cfg)
        if preview and resolve_print:
            OmegaConf.to_container(cfg, resolve=True)
        print(preview or OmegaConf.to_yaml(cfg, resolve=resolve_print))
    dump_config(cfg, getattr(ns, "dump_config", None))
    if dry_run:
        return 0
    run_config(cfg, autoselect_gpu=bool(getattr(ns, "autoselect_gpu", False)))
    return 0


def run_design_preset(
    ns: argparse.Namespace,
    *,
    config_name: str,
    mutate_config: MutateConfig,
    default_config_dir: Callable[[], pathlib.Path],
    compose_config: ComposeConfig,
    dump_config: DumpConfig,
    run_config: RunConfig,
    resolve_print: bool = False,
) -> int:
    cfg = compose_config_from_namespace(
        ns,
        config_name=config_name,
        default_config_dir=default_config_dir,
        compose_config=compose_config,
    )
    mutate_config(cfg)
    return finish_config(
        ns,
        cfg,
        dump_config=dump_config,
        run_config=run_config,
        resolve_print=resolve_print,
    )

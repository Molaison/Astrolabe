"""Post-evaluation scoring, PyRosetta pose finalization, hooks, scheduling, and summary helpers."""
from __future__ import annotations

import math
import os
import pathlib
from typing import Any, Callable, Dict

import numpy as np
from omegaconf import OmegaConf

from astrolabe.core.runtime_context import (
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.config.loss_metadata import PYROSETTA_LOSS_TYPES
from astrolabe.losses.base import LossEngine
from astrolabe.evaluators.per_residue_scores import (
    attach_per_residue_scores,
    per_residue_scores_enabled,
    per_residue_scores_requires_complex_poses,
)
from astrolabe.utils.extra_residues import setup_extra_residues
from astrolabe.utils.log_events import summarize_event_items


POST_EVAL_HOOK_LOSS_TYPES = {
    "bindcraft_binder_score",
    "bindcraft_interface_dG",
    "bindcraft_interface_dSASA",
    "bindcraft_interface_delta_unsat_hbonds",
    "bindcraft_interface_interface_hbonds",
    "bindcraft_interface_sc",
    "bindcraft_surface_hydrophobicity",
}


def _config_get(node: Any, key: str, default: Any = None) -> Any:
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    try:
        if OmegaConf.is_config(node):
            return node.get(key, default)
    except Exception:
        pass
    return getattr(node, key, default)


def _evaluation_scheduling_config(args: Any) -> Any:
    return _config_get(_config_get(args, "evaluator", None), "scheduling", None)


def _overlap_cpu_postprocess_enabled(args: Any, work_items: list[Any]) -> bool:
    if len(work_items) <= 1:
        return False
    scheduling = _evaluation_scheduling_config(args)
    return bool(_config_get(scheduling, "overlap_cpu_postprocess", False))


def _cpu_postprocess_workers(args: Any, work_items: list[Any]) -> int:
    scheduling = _evaluation_scheduling_config(args)
    raw_workers = _config_get(scheduling, "cpu_postprocess_workers", 1)
    try:
        workers = int(raw_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "evaluator.scheduling.cpu_postprocess_workers must be an integer >= 1"
        ) from exc
    if workers < 1:
        raise ValueError("evaluator.scheduling.cpu_postprocess_workers must be an integer >= 1")
    return min(workers, len(work_items))


def init_pyrosetta_runtime(structure_files=None, *, runtime_context=None) -> None:
    with bind_runtime_context(runtime_context) as ctx:
        setup_extra_residues(structure_files=structure_files)
        try:
            from contextlib import redirect_stderr, redirect_stdout

            import pyrosetta  # type: ignore
            from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

            with open(os.devnull, "w") as fnull:
                with redirect_stdout(fnull), redirect_stderr(fnull):
                    param_files = list(
                        pathlib.Path(ctx.runtime_resources.out_dir).glob("raw_model_results/*.params")
                    )
                    extra_res = (
                        f" -extra_res_fa {' '.join(str(i) for i in param_files)}"
                        if param_files
                        else ""
                    )
                    init_opts = f"-ignore_zero_occupancy false -mute all -beta{extra_res}"

                    from astrolabe.config.startup_dependencies import dalphaball_init_options

                    init_opts = dalphaball_init_options(init_opts)

                    ensure_pyrosetta_initialized(pyrosetta, init_opts, params=param_files)
        except Exception as exc:
            raise RuntimeError(f"PyRosetta init failed: {type(exc).__name__}: {exc}") from exc


def _loss_computer_needs_complex_poses(loss_computer: LossEngine | None) -> bool:
    """Return whether active loss specs require PyRosetta-backed poses."""
    if loss_computer is None:
        return False
    for spec_tuple in getattr(loss_computer, "loss_specs", {}).values():
        if not spec_tuple:
            continue
        spec_name = spec_tuple[0]
        if spec_name in PYROSETTA_LOSS_TYPES:
            return True
        loss_func = spec_tuple[1] if len(spec_tuple) > 1 else None
        code = getattr(loss_func, "__code__", None)
        if code is not None and "_require_pyrosetta" in code.co_names:
            return True
    return False


def _loss_computer_specs(loss_computer: LossEngine | None) -> set[str]:
    if loss_computer is None:
        return set()
    specs = set()
    for spec_tuple in getattr(loss_computer, "loss_specs", {}).values():
        if spec_tuple:
            specs.add(str(spec_tuple[0]))
    return specs


def _loss_computer_needs_post_eval_hook(loss_computer: LossEngine | None) -> bool:
    return bool(_loss_computer_specs(loss_computer).intersection(POST_EVAL_HOOK_LOSS_TYPES))


def _loss_computer_needs_pyrosetta_runtime(loss_computer: LossEngine | None) -> bool:
    return bool(
        _loss_computer_needs_complex_poses(loss_computer)
        or _loss_computer_needs_post_eval_hook(loss_computer)
    )


def _runtime_bool(name: str, default: bool = False, *, runtime_context=None) -> bool:
    ctx = resolve_runtime_context(runtime_context)
    try:
        if name == "enable_pyrosetta":
            return bool(ctx.runtime_resources.enable_pyrosetta)
        raise KeyError(name)
    except (RuntimeError, KeyError):
        return default


def sync_enable_pyrosetta_from_loss_computer(
    args,
    loss_computer: LossEngine | None,
    *,
    runtime_context=None,
) -> bool:
    if not _loss_computer_needs_pyrosetta_runtime(loss_computer):
        return False
    if not bool(getattr(args, "enable_pyrosetta", False)):
        setattr(args, "enable_pyrosetta", True)
    ctx = resolve_runtime_context(runtime_context)
    if not _runtime_bool("enable_pyrosetta", False, runtime_context=ctx):
        try:
            ctx.runtime_resources.enable_pyrosetta = True
        except RuntimeError:
            pass
    return True


def evaluation_result_needs_complex_poses(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
    *,
    runtime_context=None,
) -> bool:
    if bool(getattr(args, "skip_complex_poses", False)):
        return False
    if getattr(evaluation_result, "complex_poses", None) is not None:
        return False
    return bool(
        getattr(args, "enable_pyrosetta", False)
        or _runtime_bool("enable_pyrosetta", False, runtime_context=runtime_context)
        or per_residue_scores_requires_complex_poses(getattr(args, "per_residue_scores", None))
        or _loss_computer_needs_complex_poses(loss_computer)
    )


def current_loss_computer(
    loss_computer: LossEngine | None,
    *,
    runtime_context=None,
) -> LossEngine | None:
    if loss_computer is not None:
        return loss_computer
    ctx = resolve_runtime_context(runtime_context)
    try:
        return ctx.components.loss_computer
    except RuntimeError:
        return None


def needs_sample_loss_evidence(
    loss_computer,
    inputs,
    *,
    runtime_context=None,
) -> bool:
    requires_evidence = getattr(
        current_loss_computer(loss_computer, runtime_context=runtime_context),
        "needs_sample_loss_evidence",
        None,
    )
    return callable(requires_evidence) and requires_evidence(inputs)


def ensure_evaluation_complex_poses(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
    *,
    init_pyrosetta_fn: Callable[..., None] | None = None,
    complex_poses_cls: Any = None,
    needs_complex_poses_fn: Callable[..., bool] | None = None,
    runtime_context=None,
):
    with bind_runtime_context(runtime_context) as ctx:
        loss_computer = current_loss_computer(loss_computer, runtime_context=ctx)
        sync_enable_pyrosetta_from_loss_computer(args, loss_computer, runtime_context=ctx)
        if needs_complex_poses_fn is None:
            needs_poses = evaluation_result_needs_complex_poses(
                args, evaluation_result, loss_computer, runtime_context=ctx
            )
        else:
            needs_poses = bool(
                needs_complex_poses_fn(args, evaluation_result, loss_computer)
            )
        if not needs_poses:
            return evaluation_result
        if init_pyrosetta_fn is None:
            init_pyrosetta_runtime(
                structure_files=evaluation_result.complex_paths,
                runtime_context=ctx,
            )
        else:
            init_pyrosetta_fn(structure_files=evaluation_result.complex_paths)
        poses_cls = ComplexPoses if complex_poses_cls is None else complex_poses_cls
        evaluation_result.complex_poses = poses_cls.construct_complex_poses(evaluation_result)
        return evaluation_result


def _attach_evaluation_per_residue_scores(args, evaluation_result):
    cfg = getattr(args, "per_residue_scores", None)
    if not per_residue_scores_enabled(cfg):
        return evaluation_result
    return attach_per_residue_scores(evaluation_result, cfg)


def finalize_evaluation_result(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
    *,
    ensure_complex_poses_fn: Callable[..., Any] | None = None,
    runtime_context=None,
):
    with bind_runtime_context(runtime_context) as ctx:
        if ensure_complex_poses_fn is None:
            evaluation_result = ensure_evaluation_complex_poses(
                args,
                evaluation_result,
                loss_computer,
                runtime_context=ctx,
            )
        else:
            evaluation_result = ensure_complex_poses_fn(
                args,
                evaluation_result,
                loss_computer,
            )
        return _attach_evaluation_per_residue_scores(args, evaluation_result)


def _post_eval_hook_config(args, loss_computer: LossEngine | None = None):
    raw = getattr(args, "post_eval_hooks", None)
    try:
        raw = OmegaConf.to_container(raw, resolve=True)
    except Exception:
        pass
    if raw in (None, {}, "null", "None"):
        raw = None
    if raw is None and _loss_computer_needs_post_eval_hook(loss_computer):
        return {"rosetta_minimize": {"enabled": True, "mode": "repack"}}
    if not isinstance(raw, dict):
        return None
    hook = raw.get("rosetta_minimize") or raw.get("rosetta_repack")
    if hook in (None, {}, "null", "None"):
        return None
    if not isinstance(hook, dict):
        raise ValueError("post_eval_hooks.rosetta_minimize must be a mapping.")
    if not bool(hook.get("enabled", False)):
        return None
    return {"rosetta_minimize": hook}


def apply_post_eval_hooks(
    args,
    evaluation_result,
    *,
    runtime_config: Dict,
    loss_computer: LossEngine | None = None,
    evaluator=None,
    post_eval_hook_config_fn: Callable[..., Any] = _post_eval_hook_config,
    init_pyrosetta_fn: Callable[..., None] | None = None,
    runtime_context=None,
):
    with bind_runtime_context(runtime_context) as ctx:
        if getattr(evaluator, "preserves_generated_coordinates", False):
            return evaluation_result
        hook_config = post_eval_hook_config_fn(args, loss_computer)
        if hook_config is None:
            return evaluation_result
        hook = hook_config["rosetta_minimize"]
        from astrolabe.post_eval_hooks import rosetta_minimize

        scheduling = _evaluation_scheduling_config(args)
        if not bool(_config_get(scheduling, "overlap_cpu_postprocess", False)):
            if init_pyrosetta_fn is None:
                init_pyrosetta_runtime(
                    structure_files=evaluation_result.complex_paths,
                    runtime_context=ctx,
                )
            else:
                init_pyrosetta_fn(structure_files=evaluation_result.complex_paths)
        step = int(runtime_config.get("step", ctx.current_run_state.step) or 0)
        out_dir = ctx.runtime_resources.out_dir / "structures" / "post_eval_hooks"
        evaluation_result = rosetta_minimize.apply_rosetta_minimize_hook(
            evaluation_result,
            hook,
            out_dir=out_dir,
            step=step,
        )
        # Paths changed; any old pose cache on this Scores object is stale.
        evaluation_result.complex_poses = None
        candidates = getattr(evaluation_result, "candidate_scores", None)
        if candidates:
            updated_candidates = []
            for idx, candidate in enumerate(candidates):
                candidate = rosetta_minimize.apply_rosetta_minimize_hook(
                    candidate,
                    hook,
                    out_dir=out_dir / "candidates" / f"candidate_{idx:03d}",
                    step=step,
                )
                candidate.complex_poses = None
                updated_candidates.append(candidate)
            evaluation_result.candidate_scores = updated_candidates
        return evaluation_result


def _standard_scores_field_names() -> set[str]:
    # Historical wire vocabulary, never the merge implementation.
    return Scores.score_field_names()


def _merge_standard_scores(results: list[Scores]) -> Scores:
    return Scores.merge(results)


def _should_evaluate_oligomers_incrementally(
    args,
    oligo_names: list[str] | None,
    loss_computer: LossEngine | None,
    *,
    post_eval_hook_config_fn: Callable[..., Any] = _post_eval_hook_config,
) -> bool:
    if not oligo_names or len(oligo_names) <= 1:
        return False
    return post_eval_hook_config_fn(args, loss_computer) is not None


def _evaluation_artifact_summary(evaluation_result: Any) -> str | None:
    complex_paths = getattr(evaluation_result, "complex_paths", None)
    if isinstance(complex_paths, dict) and complex_paths:
        parts = []
        for name in sorted(complex_paths):
            parts.append(f"{name}:{complex_paths[name]}")
            if len(parts) == 3:
                break
        if len(complex_paths) > len(parts):
            parts.append(f"+{len(complex_paths) - len(parts)}")
        return ",".join(parts)

    names = getattr(evaluation_result, "names", None)
    if names:
        return ",".join(str(name) for name in names)
    return None


def _standard_score_metric_mean(
    evaluation_result: Any,
    metric_name: str,
) -> float | None:
    values_by_oligomer = getattr(evaluation_result, metric_name, None)
    if not isinstance(values_by_oligomer, dict):
        return None

    run_means = []
    for values in values_by_oligomer.values():
        run_values = values if isinstance(values, (list, tuple)) else [values]
        for value in run_values:
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                if value.size == 0 or not np.issubdtype(value.dtype, np.number):
                    continue
                finite_values = value[np.isfinite(value)]
                if finite_values.size == 0:
                    continue
                scalar = float(np.mean(finite_values))
            elif isinstance(value, (int, float, np.integer, np.floating)):
                scalar = float(value)
            else:
                continue
            if math.isfinite(scalar):
                run_means.append(scalar)
    if not run_means:
        return None
    return sum(run_means) / len(run_means)


def _evaluation_result_event_fields(evaluation_result: Any) -> dict[str, Any]:
    names = list(getattr(evaluation_result, "names", None) or [])
    complex_paths = getattr(evaluation_result, "complex_paths", None)
    fields: dict[str, Any] = {
        "result": "standard_scores",
        "oligomer_count": len(names),
        "artifact_count": len(complex_paths) if isinstance(complex_paths, dict) else 0,
    }
    if names:
        fields["oligomers"] = summarize_event_items(names)
    for metric_name in ("plddt", "ptm", "iptm"):
        metric_mean = _standard_score_metric_mean(evaluation_result, metric_name)
        if metric_mean is not None:
            fields[f"{metric_name}_mean"] = metric_mean
    return fields

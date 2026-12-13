from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.design.stage_transition import (
    TransitionConsistencyGateResult,
    compute_reference_consistency,
)
from astrolabe.config.structure_reference_config import (
    ReferenceSelectionConfig,
)

@dataclass(frozen=True)
class ReferenceSelectionState:
    config: ReferenceSelectionConfig
    reference_scores: Scores
    manifest_path: Path
    reference_hotspot_score: float | None = None
    reference_hotspot_threshold: float | None = None


@dataclass(frozen=True)
class ReferenceGateResult:
    gate_active: bool
    score: float
    threshold: float
    passed: bool
    comparisons: dict[str, float]
    per_oligo_tmscore: dict[str, float] = dataclasses.field(default_factory=dict)
    hotspot_score: float | None = None
    hotspot_threshold: float | None = None
    hotspot_passed: bool | None = None
    candidate_count: int = 1
    selected_candidate_index: int = 0
    tmscore_measured: bool = True


def build_reference_selection(raw_value: Any, *, loss_computer=None) -> ReferenceSelectionState | None:
    runtime_ctx = resolve_runtime_context()
    references = runtime_ctx.initializer_state.structure_references
    specs = {name: {"file": ref.file, "oligo": ref.oligo, "chain_map": ref.chain_map}
             for name, ref in references.references.items()}
    config = ReferenceSelectionConfig.from_raw(raw_value, specs)
    if config is None:
        return None
    reference_scores = references.scores_for(list(raw_value["references"]))
    if config.hotspot_gate.enabled:
        reference_scores = dataclasses.replace(
            reference_scores, complex_poses=ComplexPoses.construct_complex_poses(reference_scores),
        )
    reference_hotspot_score = None
    reference_hotspot_threshold = None
    if config.hotspot_gate.enabled:
        if loss_computer is None:
            raise ValueError("reference_selection.hotspot_gate requires a loss computer")
        reference_hotspot_score = _evaluate_hotspot_expression(
            loss_computer, reference_scores, config.hotspot_gate.expression, context_label="reference",
        )
        reference_hotspot_threshold = max(
            config.hotspot_gate.floor,
            config.hotspot_gate.reference_fraction * reference_hotspot_score - config.hotspot_gate.tolerance,
        )
    manifest_path = Path(runtime_ctx.runtime_resources.out_dir) / "structure_references" / "selection.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({
        "mode": config.mode, "references": list(raw_value["references"]),
        "gate_timing": list(config.gate_timing),
        "reference_tmscore": dataclasses.asdict(config.reference_tmscore),
        "hotspot_gate": dataclasses.asdict(config.hotspot_gate),
        "reference_hotspot_score": reference_hotspot_score,
        "reference_hotspot_threshold": reference_hotspot_threshold,
        "complex_paths": {key: str(value) for key, value in reference_scores.complex_paths.items()},
    }, indent=2) + "\n")
    return ReferenceSelectionState(config, reference_scores, manifest_path,
                                   reference_hotspot_score, reference_hotspot_threshold)


def _evaluate_hotspot_expression(
    loss_computer,
    scores: Scores,
    expression: str,
    *,
    context_label: str,
) -> float:
    try:
        env = loss_computer.score_context_for_expressions(scores, [expression])
        value = loss_computer.weighted_score(env, expression)
    except Exception as exc:
        raise ValueError(
            f"Failed to evaluate reference_selection.hotspot_gate.expression "
            f"{expression!r} on {context_label} structures."
        ) from exc
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"reference_selection.hotspot_gate.expression {expression!r} on "
            f"{context_label} structures did not produce a numeric value: {value!r}."
        ) from exc


def _per_oligo_tmscore(comparisons: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in comparisons.items():
        if not str(key).startswith("min~"):
            continue
        oligo = str(key).split("~", 1)[1]
        out[oligo] = float(value)
    return out


def evaluate_reference_gate(
    eval_result: Scores,
    *,
    timing: str,
    loss_computer=None,
    compare_fn=None,
    candidate_count: int = 1,
    selected_candidate_index: int = 0,
) -> ReferenceGateResult | None:
    try:
        state = resolve_runtime_context().initializer_state.reference_selection
    except RuntimeError:
        return None
    if state is None:
        return None
    if timing not in state.config.gate_timing:
        return None

    tm_result = TransitionConsistencyGateResult(
        gate_active=True,
        score=1.0,
        threshold=0.0,
        passed=True,
        comparisons={},
    )
    if state.config.reference_tmscore.enabled:
        tm_result = compute_reference_consistency(
            current_scores=eval_result,
            reference_scores=state.reference_scores,
            threshold=state.config.reference_tmscore.threshold,
            compare_fn=compare_fn,
        )

    hotspot_score = None
    hotspot_threshold = state.reference_hotspot_threshold
    hotspot_passed = None
    if state.config.hotspot_gate.enabled:
        if loss_computer is None:
            raise ValueError("reference_selection hotspot gate requires a loss computer.")
        hotspot_score = _evaluate_hotspot_expression(
            loss_computer,
            eval_result,
            state.config.hotspot_gate.expression,
            context_label="candidate",
        )
        hotspot_passed = bool(hotspot_score >= float(hotspot_threshold))

    hard_gate = state.config.mode == "repredict_gate"
    passed = bool(tm_result.passed)
    if hotspot_passed is not None:
        passed = passed and bool(hotspot_passed)

    return ReferenceGateResult(
        gate_active=hard_gate,
        score=float(tm_result.score),
        threshold=float(tm_result.threshold),
        passed=passed,
        comparisons={k: float(v) for k, v in tm_result.comparisons.items()},
        per_oligo_tmscore=_per_oligo_tmscore(tm_result.comparisons),
        hotspot_score=hotspot_score,
        hotspot_threshold=hotspot_threshold,
        hotspot_passed=hotspot_passed,
        candidate_count=int(candidate_count),
        selected_candidate_index=int(selected_candidate_index),
        tmscore_measured=state.config.reference_tmscore.enabled,
    )


def select_reference_candidate(
    eval_result: Scores,
    *,
    timing: str,
    loss_computer=None,
    compare_fn=None,
) -> tuple[Scores, ReferenceGateResult | None]:
    try:
        state = resolve_runtime_context().initializer_state.reference_selection
    except RuntimeError:
        state = None
    if state is None or timing not in state.config.gate_timing or state.config.mode != "soft_select":
        return eval_result, evaluate_reference_gate(
            eval_result,
            timing=timing,
            loss_computer=loss_computer,
            compare_fn=compare_fn,
        )

    candidates = (
        getattr(eval_result, "candidate_scores", None)
        or getattr(eval_result, "candidate_results", None)
        or None
    )
    if not candidates:
        result = evaluate_reference_gate(
            eval_result,
            timing=timing,
            loss_computer=loss_computer,
            compare_fn=compare_fn,
            candidate_count=1,
            selected_candidate_index=0,
        )
        return eval_result, result

    scored: list[tuple[float, int, Scores, ReferenceGateResult | None]] = []
    for idx, candidate in enumerate(candidates):
        result = evaluate_reference_gate(
            candidate,
            timing=timing,
            loss_computer=loss_computer,
            compare_fn=compare_fn,
            candidate_count=len(candidates),
            selected_candidate_index=idx,
        )
        score = float(getattr(result, "score", 0.0) if result is not None else 0.0)
        scored.append((score, idx, candidate, result))
    scored.sort(key=lambda item: item[0], reverse=True)
    _score, idx, selected, result = scored[0]
    if result is not None:
        result = dataclasses.replace(
            result,
            candidate_count=len(candidates),
            selected_candidate_index=idx,
        )
    return selected, result


def reference_gate_score_context(result: ReferenceGateResult | None) -> dict[str, Any]:
    if result is None:
        return {}
    context: dict[str, Any] = {
        "reference_gate_passed": 1.0 if bool(result.passed) else 0.0,
        "reference_soft_select_candidate_count": int(result.candidate_count),
        "reference_soft_select_selected_index": int(result.selected_candidate_index),
    }
    if result.tmscore_measured:
        context["reference_tmscore"] = float(result.score)
        context["reference_tmscore_threshold"] = float(result.threshold)
    if result.hotspot_score is not None:
        context["reference_hotspot_score"] = float(result.hotspot_score)
    if result.hotspot_threshold is not None:
        context["reference_hotspot_threshold"] = float(result.hotspot_threshold)
    if result.hotspot_passed is not None:
        context["reference_hotspot_passed"] = 1.0 if result.hotspot_passed else 0.0
    for oligo, score in result.per_oligo_tmscore.items():
        context.setdefault(oligo, {})["reference_tmscore"] = float(score)
    return context

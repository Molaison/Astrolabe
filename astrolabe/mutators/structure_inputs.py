from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from astrolabe.core import global_config
from astrolabe.evaluators.utils import StandardScores
from astrolabe.structure_processors.base import run_nested_predocker_on_scores
from astrolabe.structure_processors.delivery import verify_score_structure_inputs



@dataclass(frozen=True)
class SupplementalStructureScores:
    source: str
    scores: StandardScores


@dataclass(frozen=True)
class StructureInputScores:
    primary: StandardScores
    supplemental: tuple[SupplementalStructureScores, ...] = ()
    skipped: tuple[dict, ...] = ()


def normalize_supplemental_structures(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        items: Iterable[Any] = [value]
    elif isinstance(value, Iterable):
        items = value
    else:
        raise ValueError(
            "supplemental_structures must be a string or a list of strings."
        )

    normalized: list[str] = []
    for item in items:
        source = str(item).strip()
        if not source:
            continue
        if source == "structure_start_reference":
            raise ValueError("structure_start_reference must be migrated to explicit structure reference names")
        if source not in normalized:
            normalized.append(source)
    return tuple(normalized)


def prepare_structure_input_scores(
    evaluation_scores: StandardScores,
    *,
    supplemental_structures: Any = None,
    predocker: Any = None,
    mutator_name: str = "mutator",
    predocker_runner: Any | None = None,
) -> StructureInputScores:
    primary = _maybe_predock(
        predocker,
        evaluation_scores,
        input_role="primary",
        predocker_runner=predocker_runner,
    )
    supplemental, skipped = [], []
    for source in normalize_supplemental_structures(supplemental_structures):
        reference = global_config.structure_references.resolve(source)
        if not reference.oligo:
            raise ValueError(f"{mutator_name}: structure reference {source!r} needs an oligo")
        if reference.oligo not in evaluation_scores.names:
            skipped.append({"source": source, "status": "skipped", "reason": "oligomer_not_in_request"})
            continue
        scores = _resolve_supplemental_structure_scores(evaluation_scores, source, mutator_name)
        supplemental.append(SupplementalStructureScores(source, _maybe_predock(
            predocker, scores, input_role=source, predocker_runner=predocker_runner,
        )))
    return StructureInputScores(primary, tuple(supplemental), tuple(skipped))


def _maybe_predock(
    predocker: Any,
    scores: StandardScores,
    *,
    input_role: str,
    predocker_runner: Any | None = None,
) -> StandardScores:
    if predocker is None:
        prepared = scores
    elif predocker_runner is None or predocker_runner is run_nested_predocker_on_scores:
        prepared = run_nested_predocker_on_scores(predocker, scores, input_role=input_role)
    else:
        prepared = predocker_runner(predocker, scores)
    verify_score_structure_inputs(prepared, input_role=input_role)
    return prepared


def _resolve_supplemental_structure_scores(
    evaluation_scores: StandardScores,
    source: str,
    mutator_name: str,
) -> StandardScores:
    references = global_config.structure_references
    reference = references.resolve(source)
    scores = reference.scores()
    selected = [name for name in evaluation_scores.names if name in scores.names]
    return scores.filter_by_oligomer(selected)

from __future__ import annotations

from astrolabe.evaluators.evidence import resolve_evaluation_scalar
from astrolabe.evaluators.rosetta_crystal_metrics import STATE_AGGREGATES
from astrolabe.losses.base import _loss_scalar, loss_registry


@loss_registry.register(
    required_params=["metric"],
    description="Read an oligomer-level metric emitted by RosettaCrystalEvaluator",
    supports_oligomer_specific=True,
    result_scope="object",
    # Unit depends on the requested native metric, not the Rosetta evaluator name.
)
def rosetta_crystal_metric(eval_result, metric: str) -> dict[str, float]:
    raw = getattr(eval_result, "rosetta_metrics", None)
    records = tuple(getattr(eval_result, "evaluation_records", None) or ())
    publications = getattr(eval_result, "scoped_scalar_publications", None) or {}
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        values = raw.get(oligo_name) if isinstance(raw, dict) else None
        sources = [
            record for record in records if record.input.oligomer == oligo_name
            and any(row.name in STATE_AGGREGATES for row in record.scoped_scalars)
        ]
        if sources:
            if len(sources) != 1 or not sources[0].evaluator_alias:
                raise ValueError(f"Ambiguous Rosetta publication for {oligo_name!r}; qualify the evaluator")
            if metric not in STATE_AGGREGATES:
                raise ValueError(f"Not a Rosetta aggregate: {metric!r}")
            value = resolve_evaluation_scalar(records, oligo_name, sources[0].evaluator_alias, metric)
        elif oligo_name in publications:
            # Direct evaluator calls have no dispatch alias. Do not invent one.
            matches = [row.value for row in publications[oligo_name]
                       if row.name == metric and row.name in STATE_AGGREGATES
                       and row.reference_state is None and row.replicate is None and row.reduction is None]
            if len(matches) != 1:
                raise ValueError(f"Expected one Rosetta aggregate {metric!r} for {oligo_name!r}")
            value = matches[0]
        else:
            # Historical reports predate the scoped publication.
            value = _loss_scalar(values.get(metric)) if isinstance(values, dict) else None
            if value is None:
                raise ValueError(f"Missing finite Rosetta metric {metric!r} for {oligo_name!r}")
        if isinstance(values, dict) and metric in values and _loss_scalar(values[metric]) != value:
            raise ValueError(f"Conflicting Rosetta metric {metric!r} for {oligo_name!r}")
        scores[str(oligo_name)] = value
    return scores

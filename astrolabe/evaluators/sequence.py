from __future__ import annotations

from typing import Any, Mapping

from astrolabe.core.folding_input import CoreInput
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    CoreExecution,
    CoreInputField,
    EvaluationRequest,
    EvaluatorContract,
    StatePrediction,
)
from astrolabe.evaluators.scores import PerResidueScores, Scores


class SequenceEvaluator(Evaluator):
    """Expose input assemblies for sequence losses without predicting structures."""

    supports_candidate_input_preparation = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.CONTROL,
        frozenset({CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA}),
        deterministic_recovery=True,
    )

    def debug_cache_identity(self):
        return {"sequence_evaluator": "v1"}

    def _evaluate_core_projected(
        self, inputs: Mapping[str, CoreInput], runtime_config: Mapping[str, Any],
    ) -> tuple[Scores, tuple[StatePrediction, ...]]:
        """Publish the requested states with no native samples or coordinates."""
        scores = Scores(names=inputs, per_residue=PerResidueScores(metrics={"plddt": {}}))
        predictions = tuple(StatePrediction(state, ()) for state in inputs)
        return scores, predictions

    def evaluate(self, inputs=None, runtime_config=None) -> Scores:
        """Compatibility entry for callers that consume only the score view."""
        request = EvaluationRequest(inputs or {}, runtime_config or {})
        return self.evaluate_core(request).scores

from __future__ import annotations

from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, CoreInputField, EvaluatorContract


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

    def evaluate(self, inputs=None, runtime_config=None):
        from astrolabe.evaluators.scores import Scores

        return Scores(names=list(inputs or {}), producer=str(getattr(self, "alias", None) or type(self).__name__))

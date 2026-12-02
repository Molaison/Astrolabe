from __future__ import annotations

from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, CoreInputField, EvaluatorContract


class SequenceEvaluator(Evaluator):
    """Expose input assemblies for sequence losses without predicting structures."""

    supports_proposal_lookahead = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.CONTROL,
        frozenset({CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA}),
    )

    def debug_cache_identity(self):
        return {"sequence_evaluator": "v1"}

    def evaluate(self, inputs=None, runtime_config=None):
        from astrolabe.evaluators.utils import StandardScores

        return StandardScores(
            names=list(inputs or {}),
            plddt={},
            complex_paths={},
            per_proto_scores={},
            per_proto_score_terms={},
            ptm={},
            pae={},
            pde={},
            iptm={},
            chain_pair_scores={},
        )

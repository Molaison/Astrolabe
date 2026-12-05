"""Actionable rejection for the retired sequence Evaluator entry."""


class SequenceEvaluator:
    def __init__(self, *args, **kwargs):
        raise ValueError(
            "SequenceEvaluator is retired; configure stages.<stage>.evaluator: [] "
            "for sequence-only Loss. Direct candidate consumers should use "
            "astrolabe.candidate_sources.sequence_candidate_scores(inputs)."
        )

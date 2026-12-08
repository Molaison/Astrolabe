"""Score the exact current generated coordinates, without model inference."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    CoreExecution,
    CoreInputField,
    EvaluatorContract,
    SampleKey,
    SamplePrediction,
    StatePrediction,
)


class GeneratedStructureEvaluator(Evaluator):
    preserves_generated_coordinates = True
    supports_candidate_input_preparation = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.CONTROL,
        frozenset({CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA, CoreInputField.CCD}),
    )

    def __init__(self, *, initial_structures: Mapping[str, str | Path]):
        self.initial_structures = {
            str(assembly): Path(path).expanduser().resolve()
            for assembly, path in initial_structures.items()
        }
        if not self.initial_structures:
            raise ValueError("generated_structure.initial_structures must map assembly to path")

    @property
    def candidate_source(self):
        from astrolabe.core.candidate_sources import GeneratedStructureSource

        return GeneratedStructureSource(
            str(getattr(self, "alias", None) or type(self).__name__), self.initial_structures,
        )

    def evaluate(self, inputs=None, runtime_config=None):
        from astrolabe.evaluators.scores import ScoreArtifacts, Scores

        runtime_config = runtime_config or {}
        step = int(runtime_config.get("step", 0))
        if step < 0:
            raise ValueError("generated_structure requires a nonnegative step")
        producer = str(getattr(self, "alias", None) or type(self).__name__)
        scores = self.candidate_source.read(inputs, runtime_config, step=step)
        return Scores(names=inputs, artifacts=ScoreArtifacts(structures=scores.artifacts.structures), producer=producer)

    def _evaluate_core_projected(self, inputs, runtime_config):
        scores = self.evaluate(inputs, runtime_config)
        step = int(runtime_config.get("step", 0))
        predictions = []
        for assembly, path in scores.artifacts.structures.items():
            native_id = (
                str(runtime_config["generated_structure_records"][assembly]["attempt"])
                if step else "initial"
            )
            key = SampleKey(native_id)
            predictions.append(StatePrediction(assembly, (SamplePrediction(key, path),), key))
        return scores, tuple(predictions)

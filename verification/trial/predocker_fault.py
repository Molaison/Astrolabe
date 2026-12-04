"""Run the real CLI while corrupting only a completed Predocker's handoff path."""

import runpy
import sys

from astrolabe.structure_processors.base import StructureProcessor


transform = StructureProcessor.transform_scores


def bypass(self, scores, *, input_role="primary"):
    delivered = transform(self, scores, input_role=input_role)
    # Keep the genuine delivered record and substitute the unprocessed path.
    # The Mutator preparation boundary must reject this before daemon dispatch.
    delivered.complex_paths = dict(scores.complex_paths)
    return delivered


if __name__ == "__main__":
    StructureProcessor.transform_scores = bypass
    sys.argv = ["astrolabe", *sys.argv[1:]]
    runpy.run_module("astrolabe", run_name="__main__")

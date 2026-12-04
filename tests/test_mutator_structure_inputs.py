from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.evaluators.utils import StandardScores
from astrolabe.mutators.structure_inputs import (
    normalize_supplemental_structures,
    prepare_structure_input_scores,
)


def _scores(tmp_path: Path, prefix: str, names: list[str]) -> StandardScores:
    return StandardScores(
        names=names,
        plddt={name: [0.9] for name in names},
        complex_paths={name: tmp_path / f"{prefix}_{name}.pdb" for name in names},
        ptm={name: [0.1] for name in names},
    )


def test_prepare_structure_input_scores_requires_complete_supplemental_references(
    tmp_path: Path,
) -> None:
    global_config.reset()
    current = _scores(tmp_path, "current", ["A", "C"])
    references = _scores(tmp_path, "reference", ["A", "B"])
    global_config.init_const(
        "structure_start",
        SimpleNamespace(reference_scores=references),
    )

    with pytest.raises(ValueError, match="missing structure_start reference"):
        prepare_structure_input_scores(
            current,
            supplemental_structures=["structure_start_reference"],
            mutator_name="test_mutator",
        )


def test_normalize_supplemental_structures_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match="supplemental_structures"):
        normalize_supplemental_structures(["latest_reference"])

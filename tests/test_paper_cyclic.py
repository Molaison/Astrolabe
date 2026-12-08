from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.cyclization import (
    derive_cyclic_relative_patches,
    parse_cyclization,
    resolve_cyclization_bonds,
    resolve_cyclization_bond_specs,
)
from astrolabe.evaluators.scores import ScoreArtifacts, Scores
from astrolabe.losses.cyclic_closure import (
    cyclic_all_bonds_within_error,
    cyclic_closure_norm,
    cyclic_max_bond_error,
)


@pytest.fixture(autouse=True)
def reset_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _pdb(path: Path, distance: float) -> Path:
    path.write_text(
        "ATOM      1    N ALA A   1       0.000   0.000   0.000  1.00 20.00           N\n"
        "ATOM      2   CA ALA A   2       0.000   4.000   0.000  1.00 20.00           C\n"
        "ATOM      3   CA ALA A   3       0.000   9.000   0.000  1.00 20.00           C\n"
        f"ATOM      4    C ALA A   4    {distance:8.3f}   0.000   0.000  1.00 20.00           C\n"
        "TER\nEND\n"
    )
    return path


def _context(path: Path | None, *, atom: str = "C", extra_bond: bool = False):
    bonds = [{
        "a": {"proto": "A", "pos": 1, "atom": "N"},
        "b": {"proto": "A", "pos": 4, "atom": atom},
        "order": "single",
        "target_distance": 2.0,
    }]
    if extra_bond:
        bonds.append({
            "a": {"proto": "A", "pos": 2, "atom": "CA"},
            "b": {"proto": "A", "pos": 3, "atom": "CA"},
            "order": "single",
            "target_distance": 1.54,
        })
    global_config.design_state.protomers = {"A": SimpleNamespace(sequence="AAAA")}
    global_config.input_factory.cyclization = {
        "bonds": bonds,
        "encoding": {"scope": "head_to_tail_only" if extra_bond else "all_bonds"},
    }
    return Scores(
        names=["A"],
        artifacts=ScoreArtifacts(structures={} if path is None else {"A": path}),
    )


def test_publication_endpoint_includes_bonds_omitted_from_encoding(tmp_path):
    result = _context(_pdb(tmp_path / "encoding.pdb", 2.0), extra_bond=True)
    assert cyclic_closure_norm(result)["A"] == pytest.approx(1)
    assert cyclic_max_bond_error(result)["A"] == pytest.approx(3.46)
    assert cyclic_all_bonds_within_error(result)["A"] == 0

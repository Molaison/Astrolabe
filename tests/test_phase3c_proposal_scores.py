"""Regression tests for canonical scoped Scores construction in proposal_batch."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.mutators.proposal_batch import _project_structure
from astrolabe.mutators.proposal_contract import StructureProposal


def _base_scores(tmp_path: Path) -> Scores:
    ab_path = tmp_path / "base_ab.cif"
    a_path = tmp_path / "base_a.cif"
    return Scores(
        names=["AB", "A"],
        overall=OverallScores(
            metrics={"ptm": {"AB": [0.85], "A": [0.91]}, "iptm": {"AB": [0.78]}},
            units={"ptm": "fraction", "iptm": "fraction"},
        ),
        per_residue=PerResidueScores(
            metrics={
                "plddt": {
                    "AB": [np.array([0.8, 0.9, 0.85, 0.88])],
                    "A": [np.array([0.92, 0.94])],
                }
            },
            units={"plddt": "fraction"},
        ),
        residue_pair=ResiduePairScores(
            metrics={"pae": {"AB": [np.zeros((4, 4))]}},
            units={"pae": "angstrom"},
        ),
        artifacts=ScoreArtifacts(structures={"AB": ab_path, "A": a_path}),
    )


def test_project_structure_explicit_reference_builds_canonical_geometry_view(
    tmp_path: Path,
) -> None:
    base = _base_scores(tmp_path)
    state = SimpleNamespace(sequences={"A": "AC", "B": "DE"})
    new_ab = tmp_path / "proposed_ab.cif"
    new_a = tmp_path / "proposed_a.cif"
    structures = {
        "vdm": {
            "AB": StructureProposal("vdm", "AB", new_ab, {"A": "AC", "B": "DE"}, "req-ab"),
            "A": StructureProposal("vdm", "A", new_a, {"A": "AC"}, "req-a"),
        }
    }

    projected = _project_structure(base, state, "vdm.structure", structures)

    assert projected is not base
    assert projected.names == ["AB", "A"]
    assert projected.artifacts.structures == {"AB": new_ab, "A": new_a}
    assert projected.complex_paths == {"AB": new_ab, "A": new_a}
    assert projected.artifacts.poses is None
    assert projected.complex_poses is None
    assert projected.artifacts.samples == ()
    assert projected.artifacts.selected_predictions == {}
    assert set(projected.artifacts.origins) == {"AB", "A"}

    # Geometry view must not carry stale Evaluator confidence or observations.
    assert projected.plddt == {}
    assert projected.overall.metrics == {}
    assert projected.overall.native == ()
    assert projected.per_residue.metrics == {"plddt": {}}
    assert projected.per_residue.native == ()
    assert projected.per_proto_scores is None
    assert projected.residue_pair.metrics == {}
    assert projected.residue_pair.native == ()
    assert projected.ptm is None
    assert projected.iptm is None
    assert projected.pae is None
    assert projected.pde is None
    assert projected.evaluation_records is None

    # Original base Scores remains untouched.
    assert base.artifacts.structures == {
        "AB": tmp_path / "base_ab.cif",
        "A": tmp_path / "base_a.cif",
    }
    assert base.ptm == {"AB": [0.85], "A": [0.91]}
    assert "AB" in base.plddt


def test_project_structure_implicit_overlay_merges_matching_paths_only(
    tmp_path: Path,
) -> None:
    base = _base_scores(tmp_path)
    state = SimpleNamespace(sequences={"A": "AC", "B": "DE"})
    new_ab = tmp_path / "proposed_ab.cif"
    stale_a = tmp_path / "stale_a.cif"
    structures = {
        "vdm": {
            "AB": StructureProposal("vdm", "AB", new_ab, {"A": "AC", "B": "DE"}, "req-ab"),
            "A": StructureProposal("vdm", "A", stale_a, {"A": "ZZ"}, "req-a"),
        }
    }

    projected = _project_structure(base, state, None, structures)

    assert projected is not base
    assert projected.artifacts.structures == {
        "AB": new_ab,
        "A": tmp_path / "base_a.cif",
    }
    assert projected.complex_paths == projected.artifacts.structures
    assert projected.plddt == {}
    assert projected.ptm is None
    assert projected.pae is None


def test_project_structure_without_matching_bound_structures_returns_base(
    tmp_path: Path,
) -> None:
    base = _base_scores(tmp_path)
    state = SimpleNamespace(sequences={"A": "AC", "B": "DE"})
    structures = {
        "vdm": {
            "AB": StructureProposal("vdm", "AB", tmp_path / "stale.cif", {"A": "XX", "B": "DE"}, "req-1"),
        }
    }

    projected = _project_structure(base, state, None, structures)

    assert projected is base


def test_project_structure_rejects_incomplete_or_stale_explicit_reference(
    tmp_path: Path,
) -> None:
    base = _base_scores(tmp_path)
    state = SimpleNamespace(sequences={"A": "AC", "B": "DE"})

    incomplete = {
        "vdm": {
            "AB": StructureProposal("vdm", "AB", tmp_path / "ab.cif", {"A": "AC", "B": "DE"}, "req-ab"),
        }
    }
    with pytest.raises(ValueError, match="does not cover the requested assemblies"):
        _project_structure(base, state, "vdm.structure", incomplete)

    stale = {
        "vdm": {
            "AB": StructureProposal("vdm", "AB", tmp_path / "ab.cif", {"A": "ZZ", "B": "DE"}, "req-ab"),
            "A": StructureProposal("vdm", "A", tmp_path / "a.cif", {"A": "AC"}, "req-a"),
        }
    }
    with pytest.raises(ValueError, match="stale for its downstream working sequence"):
        _project_structure(base, state, "vdm.structure", stale)


def test_proposal_batch_uses_only_canonical_scoped_scores_constructor() -> None:
    source_path = Path(__file__).resolve().parents[1] / "astrolabe" / "mutators" / "proposal_batch.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    legacy_kwargs = {
        "plddt",
        "ptm",
        "iptm",
        "pae",
        "pde",
        "complex_paths",
        "complex_poses",
        "per_proto_scores",
        "per_proto_score_terms",
        "chain_pair_scores",
        "score_contributions",
    }

    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name == "Scores":
            calls.append(node)

    assert calls, "Expected canonical Scores(...) call in proposal_batch.py"
    for call in calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        assert not (kw_names & legacy_kwargs), f"Legacy flat Scores kwargs found: {kw_names & legacy_kwargs}"
        assert {"names", "overall", "per_residue", "residue_pair", "artifacts"} <= kw_names

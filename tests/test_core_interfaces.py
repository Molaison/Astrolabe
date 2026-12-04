from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.evaluators.utils import ComplexPoses, StandardScores, construct_evaluators


def test_build_mutators_skips_null_term_entries() -> None:
    from omegaconf import OmegaConf

    from astrolabe.mutators.base import build_mutators

    class _MutConf:
        # Minimal defaults required by the RandomSubstitutionMutator constructor.
        MCMC = OmegaConf.create({"mutation_method": "random", "select_positions": "random"})
        mutator_terms = {
            "MCMC": {"_type": "MCMC"},
            "Unused": None,
        }

    mutators = build_mutators(_MutConf(), raw_model_results_dir=Path("/tmp"))
    assert set(mutators.keys()) == {"MCMC"}
    from astrolabe.mutators.random_substitution import RandomSubstitutionMutator

    assert type(mutators["MCMC"]) is RandomSubstitutionMutator
    assert type(mutators["MCMC"]).__name__ == "RandomSubstitutionMutator"
    assert mutators["MCMC"].name == "MCMC"


def test_standard_scores_filter_by_oligomer_preserves_per_proto_scores() -> None:
    scores = StandardScores(
        names=["AB", "AC"],
        plddt={
            "AB": [np.array([0.9, 0.9])],
            "AC": [np.array([0.8, 0.8])],
        },
        complex_paths={"AB": Path("ab.pdb"), "AC": Path("ac.pdb")},
        per_proto_scores={
            "A": [np.array([0.9])],
            "B": [np.array([0.1])],
            "C": [np.array([0.2])],
        },
    )

    filtered = scores.filter_by_oligomer(["AB"])

    assert filtered.names == ["AB"]
    assert set((filtered.plddt or {}).keys()) == {"AB"}
    assert set((filtered.complex_paths or {}).keys()) == {"AB"}

    # per_proto_scores is keyed by protomer, not oligomer; keep protomers present in the filtered oligomers.
    assert set((filtered.per_proto_scores or {}).keys()) == {"A", "B"}


def test_complex_poses_cif_error_does_not_require_private_path_attr() -> None:
    class _PathWithoutPrivateStr:
        def __init__(self, value: str) -> None:
            self._value = value

        def __str__(self) -> str:
            return self._value

    def pose_from_file(_path, **_kwargs):
        raise RuntimeError("boom")

    fake_pyrosetta = types.SimpleNamespace(
        pose_from_pdb=lambda _path: None,
        pose_from_file=pose_from_file,
        rosetta=types.SimpleNamespace(
            core=types.SimpleNamespace(
                import_pose=types.SimpleNamespace(
                    FileType=types.SimpleNamespace(CIF_file="CIF")
                )
            )
        ),
    )

    prev = sys.modules.get("pyrosetta")
    sys.modules["pyrosetta"] = fake_pyrosetta
    try:
        scores = StandardScores(
            names=["AC"],
            plddt={"AC": [np.array([0.8, 0.8])]},
            complex_paths={"AC": _PathWithoutPrivateStr("ac.cif")},
        )
        with pytest.raises(RuntimeError) as excinfo:
            ComplexPoses.construct_complex_poses(scores)
        assert "ac.cif" in str(excinfo.value)
    finally:
        if prev is None:
            del sys.modules["pyrosetta"]
        else:
            sys.modules["pyrosetta"] = prev


def test_interaction_load_pose_can_explicitly_fallback_to_centered_pdb(
    monkeypatch, tmp_path: Path
) -> None:
    import astrolabe.losses.interaction as interaction

    calls: list[tuple] = []

    def pose_from_file(_path, **_kwargs):
        raise RuntimeError("boom")

    def pose_from_pdb(path):
        calls.append(("pdb", path))
        return f"POSE:{path}"

    fake_pyrosetta = types.SimpleNamespace(
        pose_from_pdb=pose_from_pdb,
        pose_from_file=pose_from_file,
        rosetta=types.SimpleNamespace(
            core=types.SimpleNamespace(
                import_pose=types.SimpleNamespace(
                    FileType=types.SimpleNamespace(CIF_file="CIF")
                )
            )
        ),
    )

    cif_path = tmp_path / "ac.cif"
    cif_path.write_text("data_ac\n", encoding="utf-8")
    fallback_path = tmp_path / "ac.pyrosetta_fallback.pdb"
    fallback_path.write_text("MODEL\nENDMDL\n", encoding="utf-8")

    monkeypatch.setattr(interaction, "pyrosetta", fake_pyrosetta)
    monkeypatch.setattr(
        interaction,
        "ensure_centered_pdb_fallback",
        lambda mmcif_path, suffix=".pyrosetta_fallback.pdb": fallback_path,
        raising=False,
    )

    interaction._load_pose_cached.cache_clear()
    global_config.reset()
    global_config.init_const("allow_mmcif_pdb_fallback", True)
    try:
        pose = interaction.load_pose(cif_path)
        assert pose == f"POSE:{fallback_path}"
    finally:
        interaction._load_pose_cached.cache_clear()
        global_config.reset()

    assert calls == [("pdb", str(fallback_path))]

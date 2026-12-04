from __future__ import annotations

from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.losses.interaction import contact_molecular_surface
from astrolabe.losses.interaction import interface_buried_unsatisfied_hbonds
from astrolabe.losses.interaction import ligand_buried_unsat_hbonds


def _eval_result(oligo_name: str = "AB") -> SimpleNamespace:
    return SimpleNamespace(
        names=[oligo_name],
        complex_poses=SimpleNamespace(poses={oligo_name: object()}),
    )


def test_contact_molecular_surface_passes_chain_relative_residue_range(
    monkeypatch,
) -> None:
    captured = {}

    monkeypatch.setattr(
        "astrolabe.losses.interaction._require_pyrosetta",
        lambda: None,
    )

    def fake_compute(pose, chain_a, chain_b, **kwargs):
        captured.update(kwargs)
        return 500.0

    monkeypatch.setattr(
        "astrolabe.losses.interaction._compute_contact_molecular_surface_between_chains",
        fake_compute,
    )

    out = contact_molecular_surface(
        _eval_result(),
        protomer_a="A",
        protomer_b="B",
        protomer_b_residues="138-343",
        distance_weight=1.0,
    )

    assert out["AB"] == pytest.approx(500.0)
    assert captured["protomer_b_residues"] == "138-343"
    assert captured["distance_weight"] == 1.0


def test_contact_molecular_surface_treats_target_chains_as_one_group(
    monkeypatch,
) -> None:
    captured = {}

    monkeypatch.setattr(
        "astrolabe.losses.interaction._require_pyrosetta",
        lambda: None,
    )

    def fake_compute(pose, chain_a, chain_b, **kwargs):
        captured["chain_a"] = chain_a
        captured["chain_b"] = chain_b
        return 600.0

    monkeypatch.setattr(
        "astrolabe.losses.interaction._compute_contact_molecular_surface_between_chains",
        fake_compute,
    )

    out = contact_molecular_surface(
        _eval_result("ABCD"),
        protomer_a="A",
        protomer_b=["B", "C", "D"],
    )

    assert out["ABCD"] == pytest.approx(600.0)
    assert captured["chain_a"] == ["A"]
    assert captured["chain_b"] == ["B", "C", "D"]


def test_interface_buns_uses_grouped_target_and_complex_path(monkeypatch) -> None:
    loaded_pose = object()
    captured = {}

    monkeypatch.setattr(
        "astrolabe.losses.interaction._require_pyrosetta",
        lambda: None,
    )
    monkeypatch.setattr(
        "astrolabe.losses.interaction.load_pose",
        lambda path: loaded_pose,
    )

    def fake_compute(pose, binder_chains, target_chains, **kwargs):
        captured["pose"] = pose
        captured["binder_chains"] = binder_chains
        captured["target_chains"] = target_chains
        return 8.0

    monkeypatch.setattr(
        "astrolabe.losses.interaction._compute_interface_buried_unsatisfied_hbonds",
        fake_compute,
    )
    eval_result = SimpleNamespace(
        names=["ABCD"],
        complex_poses=None,
        complex_paths={"ABCD": "model.cif"},
    )

    out = interface_buried_unsatisfied_hbonds(
        eval_result,
        protomer_a="A",
        protomer_b=["B", "C", "D"],
    )

    assert out["ABCD"] == pytest.approx(8.0)
    assert captured["pose"] is loaded_pose
    assert captured["binder_chains"] == ["A"]
    assert captured["target_chains"] == ["B", "C", "D"]


def test_ligand_buried_unsat_hbonds_keeps_filter_failures_visible(
    monkeypatch,
) -> None:
    global_config.reset()
    global_config.init_const(
        "protomers",
        {
            "A": SimpleNamespace(type=ProtomerTypes.PROTEIN),
            "B": SimpleNamespace(type=ProtomerTypes.SMILES),
        },
    )

    class _FailingFilter:
        def report_sm(self, _pose):
            raise RuntimeError("dalphaball missing")

    monkeypatch.setattr(
        "astrolabe.losses.interaction._require_pyrosetta",
        lambda: None,
    )
    monkeypatch.setattr(
        "astrolabe.losses.interaction._build_ligand_environment_pose",
        lambda *_args, **_kwargs: SimpleNamespace(total_residue=lambda: 2),
    )
    monkeypatch.setattr(
        "astrolabe.losses.interaction.pyrosetta",
        SimpleNamespace(
            rosetta=SimpleNamespace(
                protocols=SimpleNamespace(
                    rosetta_scripts=SimpleNamespace(
                        XmlObjects=SimpleNamespace(
                            static_get_filter=lambda _xml: _FailingFilter()
                        )
                    )
                )
            )
        ),
    )

    try:
        with pytest.raises(RuntimeError, match="dalphaball missing"):
            ligand_buried_unsat_hbonds(
                SimpleNamespace(complex_poses=SimpleNamespace(poses={"AB": object()}))
            )
    finally:
        global_config.reset()

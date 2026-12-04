from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes, Segment, SegmentManager
from astrolabe.mutators import proton_pottsmpnn as adapter
from astrolabe.mutators.wrappers import proton_pottsmpnn_daemon as daemon
from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import ProtonPottsMPNNRunner


def _register_segments(protomers):
    manager = SegmentManager()
    segments = {}
    for proto in protomers.values():
        for name, span in zip(proto.components, proto.components_slices):
            segments[name] = Segment(proto.sequence[span], ptm_dict={})
            manager.add_segment(name, segments[name])
    global_config.init_const("protomers", protomers)
    global_config.init_const("segments", segments)
    global_config.init_const("segment_manager", manager)


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _runner_config(tmp_path: Path) -> dict[str, object]:
    repo = tmp_path / "proton"
    engine = (
        repo
        / "foundry"
        / "models"
        / "mpnn"
        / "src"
        / "mpnn"
        / "inference_engines"
        / "potts_mpnn_ph.py"
    )
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_text("# pinned engine stub\n", encoding="utf-8")
    checkpoint = repo / "checkpoint.ckpt"
    checkpoint.write_text("stub\n", encoding="utf-8")
    return {
        "python_bin": sys.executable,
        "repo_path": str(repo),
        "checkpoint_path": str(checkpoint),
        "hbplus_bin": str(_executable(tmp_path / "hbplus")),
        "extended_vocab": "v6",
        "device": "cpu",
        "daemon": True,
        "output_dir": str(tmp_path / "out"),
        "startup_timeout": 5,
    }


def test_pin_reserve_and_center_free_budget() -> None:
    block = {"method": "block_descent", "center_count": 1}
    assert adapter.estimate_pin_count(block) == 1
    assert adapter.resolve_designable_cap(block, 8, binder_length=10) == (7, 1)
    assert adapter.resolve_designable_cap(block, 4, binder_length=10) == (3, 1)
    with pytest.raises(ValueError, match="derived per proposal"):
        adapter.resolve_designable_cap(
            {**block, "max_mutations": 4}, 8, binder_length=10
        )

    centre_free = {
        "method": "greedy_energy_block",
        "infill_scope": "chain",
        "center_count": 0,
    }
    assert adapter.estimate_pin_count(centre_free) == 0
    assert adapter.resolve_designable_cap(centre_free, 8, binder_length=10) == (8, 0)
    assert adapter.resolve_designable_cap(centre_free, 4, binder_length=10) == (4, 0)
    with pytest.raises(ValueError, match="derived per proposal"):
        adapter.resolve_designable_cap(
            {**centre_free, "max_mutations": 3}, 8, binder_length=10
        )


def test_center_free_rejects_implicit_or_invalid_modes() -> None:
    with pytest.raises(ValueError, match="centre-free form"):
        adapter.resolve_designable_cap(
            {"method": "greedy_energy_block", "center_count": 0},
            8,
            binder_length=10,
        )
    with pytest.raises(ValueError, match="derived per proposal"):
        adapter.resolve_designable_cap(
            {
                "method": "greedy_energy_block",
                "infill_scope": "chain",
                "center_count": 0,
                "max_mutations": 9,
            },
            8,
            binder_length=10,
        )


def test_whole_chain_requires_budget_for_entire_binder() -> None:
    assert adapter.resolve_designable_cap(
        {"method": "gibbs"}, 5, binder_length=5
    ) == (5, 0)
    with pytest.raises(ValueError, match="whole binder"):
        adapter.resolve_designable_cap({"method": "gibbs"}, 4, binder_length=5)


def test_canonical_edits_are_joint_and_respect_fixed_positions() -> None:
    assert adapter.canonical_edits("ACDE", "ACDE") == []
    assert adapter.canonical_edits("ACDE", "ACDF") == [(3, "E", "F")]

    with pytest.raises(ValueError, match="fixed position"):
        adapter.canonical_edits("ACDE", "ACDF", fixed_positions=[3])
    with pytest.raises(ValueError, match="non-canonical"):
        adapter.canonical_edits("ACDE", "ACDX")
    with pytest.raises(ValueError, match="length"):
        adapter.canonical_edits("ACDE", "ACD")


def test_runner_requires_persistent_v6_configuration(tmp_path: Path) -> None:
    config = _runner_config(tmp_path)
    runner = ProtonPottsMPNNRunner(config)
    assert runner.extended_vocab == "v6"
    runner.close()

    config["daemon"] = False
    with pytest.raises(ValueError, match="persistent daemon"):
        ProtonPottsMPNNRunner(config)

    config = _runner_config(tmp_path)
    config["extended_vocab"] = "v4"
    with pytest.raises(ValueError, match="extended_vocab='v6'"):
        ProtonPottsMPNNRunner(config)


def test_prepare_rejects_multiple_active_complexes_before_model(monkeypatch) -> None:
    class Proto:
        def __init__(self, name: str, sequence: str, mutable: bool) -> None:
            self.name = name
            self.sequence = sequence
            self.type = ProtomerTypes.PROTEIN
            self.mutable_mask = np.full(len(sequence), mutable, dtype=bool)
            self.tied_positions = []
            self.ptm_dict = {}
            self.components = [name]
            self.components_slices = [slice(0, len(sequence))]

    protomers = {
        "P1": Proto("P1", "ACD", True),
        "T1": Proto("T1", "GG", False),
        "P2": Proto("P2", "EFG", True),
        "T2": Proto("T2", "HH", False),
    }
    scores = SimpleNamespace(
        names=[("P1", "T1"), ("P2", "T2")],
        complex_paths={
            ("P1", "T1"): "/tmp/one.pdb",
            ("P2", "T2"): "/tmp/two.pdb",
        },
    )
    monkeypatch.setattr(adapter, "prepare_exclude_sites", lambda *_args, **_kwargs: {})

    mutator = adapter.ProtonPottsMPNNMutator(
        sequence_model_runner=SimpleNamespace(close=lambda: None)
    )
    global_config.reset()
    global_config.set_variable("mutation_num", 8)
    try:
        with pytest.raises(ValueError, match="exactly one active complex"):
            mutator.prepare_mutation_input(protomers, scores, runtime_config=None)
    finally:
        global_config.reset()


def test_v3_v4_neutral_histidine_dep_map_is_rejected() -> None:
    with pytest.raises(ValueError, match="HIS-S"):
        adapter._normalize_criteria({"dep_map": {"HIS-P": ["HID", "HIE"]}})

    class Criteria:
        __dataclass_fields__ = {
            "seed_source": None,
            "dep_map": None,
            "max_mutations": None,
        }

    with pytest.raises(ValueError, match="HIS-S"):
        daemon._validate_criteria(
            Criteria, {"dep_map": {"HIS-P": ["HID"]}}, 2
        )


def test_daemon_rejects_explicit_centre_at_fixed_position() -> None:
    token_aa = SimpleNamespace(
        chain_id=np.array(["A", "A", "B"]),
        res_id=np.array([10, 11, 1]),
    )
    with pytest.raises(ValueError, match="fixed position"):
        daemon._validate_explicit_centers(
            {"explicit_centers": [{"res_id": 10, "protonation_type": "HIS-P"}]},
            token_aa,
            "A",
            [0],
        )
    with pytest.raises(ValueError, match=r"centre A:99 is .*missing"):
        daemon._validate_explicit_centers(
            {"explicit_centers": [{"res_id": 99, "protonation_type": "HIS-P"}]},
            token_aa,
            "A",
            [0],
        )


def test_forbidden_tokens_merge_and_centre_pool_filtering() -> None:
    criteria = adapter._normalize_criteria(
        {"method": "block_descent", "forbidden_tokens": ["ALA"]}
    )
    assert {"HIS-A", "ASP-A", "GLU-A", "HIS-D", "ALA"}.issubset(
        set(criteria["forbidden_tokens"])
    )

    filtered = adapter._apply_excluded_amino_acids(criteria, ["H", "D"])
    assert "CYS" not in filtered["forbidden_tokens"]
    assert filtered["center_protonation_types"] == ["GLU-P"]

    with pytest.raises(ValueError, match="removes every configured"):
        adapter._apply_excluded_amino_acids(criteria, ["H", "D", "E"])

    centre_free = adapter._normalize_criteria(
        {
            "method": "greedy_energy_block",
            "infill_scope": "chain",
            "center_count": 0,
        }
    )
    assert adapter._apply_excluded_amino_acids(
        centre_free, ["H", "D", "E"]
    )["center_protonation_types"] == []


def test_exclusion_conflicts_with_explicit_centres_are_preflight_errors() -> None:
    criteria = adapter._normalize_criteria(
        {
            "method": "block_descent",
            "explicit_centers": [
                {"res_id": 10, "protonation_type": "HIS-P"},
            ],
        }
    )
    with pytest.raises(ValueError, match="explicit centre"):
        adapter._apply_excluded_amino_acids(criteria, ["H"])

    exact = adapter._normalize_criteria(
        {"method": "block_descent", "center_types": ["HIS-P", "ASP-P"]}
    )
    with pytest.raises(ValueError, match="center_types"):
        adapter._apply_excluded_amino_acids(exact, ["H"])

    with pytest.raises(ValueError, match="mpnn_sample"):
        adapter._apply_excluded_amino_acids(
            adapter._normalize_criteria({"method": "mpnn_sample"}), ["C"]
        )


def test_selected_joint_design_rejects_forbidden_token_at_mutable_site() -> None:
    features = {
        "binder_sequence": "CA",
        "fixed_positions": [0],
        "criteria": {"forbidden_tokens": ["CYS"]},
    }
    adapter._assert_no_forbidden_tokens(
        {"extended_tokens": ["CYS", "ALA"]}, features
    )
    with pytest.raises(ValueError, match="forbidden token"):
        adapter._assert_no_forbidden_tokens(
            {"extended_tokens": ["ALA", "CYS"]}, features
        )


def test_greedy_energy_block_rejects_existing_mutable_excluded_residue(
    monkeypatch, tmp_path: Path
) -> None:
    class Proto:
        name = "P1"
        sequence = "CA"
        type = ProtomerTypes.PROTEIN
        mutable_mask = np.array([True, True], dtype=bool)
        tied_positions = []
        ptm_dict = {}
        components = ["P1"]
        components_slices = [slice(0, 2)]

    scores = SimpleNamespace(
        names=[("P1",)],
        complex_paths={("P1",): str(tmp_path / "complex.pdb")},
    )
    monkeypatch.setattr(adapter, "prepare_exclude_sites", lambda *_args, **_kwargs: {})
    mutator = adapter.ProtonPottsMPNNMutator(
        sequence_model_runner=SimpleNamespace(close=lambda: None),
        criteria={
            "method": "greedy_energy_block",
            "infill_scope": "chain",
            "center_count": 0,
        },
    )
    global_config.reset()
    global_config.init_const("exclude_AA", ["C"])
    _register_segments({"P1": Proto()})
    global_config.set_variable("mutation_num", 8)
    try:
        with pytest.raises(ValueError, match="greedy_energy_block"):
            mutator.prepare_mutation_input(
                {"P1": Proto()}, scores, runtime_config=None
            )
    finally:
        global_config.reset()

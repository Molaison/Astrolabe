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
    global_config.design_state.protomers = protomers
    global_config.design_state.segments = segments
    global_config.design_state.segment_manager = manager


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
    global_config.current_run_state.mutation_num = 8
    try:
        with pytest.raises(ValueError, match="exactly one active complex"):
            mutator.prepare_mutation_input(protomers, scores, runtime_config=None)
    finally:
        global_config.reset()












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
    global_config.mutation_policy.excluded_amino_acids = ["C"]
    _register_segments({"P1": Proto()})
    global_config.current_run_state.mutation_num = 8
    try:
        with pytest.raises(ValueError, match="greedy_energy_block"):
            mutator.prepare_mutation_input(
                {"P1": Proto()}, scores, runtime_config=None
            )
    finally:
        global_config.reset()

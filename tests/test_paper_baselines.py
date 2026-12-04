from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from astrolabe.paper_baselines import METHODS, build_baseline_plan, run_baseline


def _inputs(tmp_path, payload):
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def test_real_execution_stops_at_missing_native_assets(tmp_path):
    cfg = _inputs(tmp_path, {"native_config": "target.yaml", "num_designs": 1000, "budget": 80})
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Baseline inputs are incomplete"):
        run_baseline("boltzgen", inputs=cfg, tool_dir=tmp_path / "missing", out_dir=output, seed=1)
    assert not output.exists()


def test_rf_msd_does_not_silently_use_another_configured_checkout(tmp_path):
    native = tmp_path / "native.yaml"
    native.write_text(yaml.safe_dump({"rfdiffusion": {"source": "other_checkout"}}))
    cfg = _inputs(tmp_path, {"native_config": "native.yaml", "pair": "il4_il13", "unit_id": "u1", "gpu": "0"})
    plan = build_baseline_plan("rf-msd", inputs=cfg, tool_dir=tmp_path / "chosen_checkout", out_dir=tmp_path / "out", seed=1)
    assert "Native config rfdiffusion.source must equal --tool-dir" in plan["blockers"]


def test_arbitrary_command_is_not_a_named_baseline(tmp_path):
    cfg = _inputs(tmp_path, {"command": ["echo", "wrong"]})
    with pytest.raises(ValueError, match="arbitrary commands"):
        build_baseline_plan("boltzgen", inputs=cfg, tool_dir=tmp_path, out_dir=tmp_path / "out", seed=1)
    assert len(METHODS) == 14


def test_rf_sequence_fitting_preserves_five_candidates_per_backbone(tmp_path):
    root = Path(__file__).resolve().parents[1]
    helper = root / "examples/paper/baselines/adapters/fit_ligand_sequences.py"
    spec = importlib.util.spec_from_file_location("fit_paper_sequences", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    outputs = [{"structure_path": str(tmp_path / f"design_{i}.pdb")} for i in range(100)]
    commands = module.build_commands(outputs, python="python", tool_dir=tmp_path / "mpnn",
                                    checkpoint=tmp_path / "weights.pt", chains="A", out_dir=tmp_path / "out", seed=1)
    assert len(commands) == 100
    for command in commands:
        assert command[command.index("--batch_size") + 1] == "5"
        assert command[command.index("--number_of_batches") + 1] == "1"
        assert command[command.index("--model_type") + 1] == "ligand_mpnn"
    with pytest.raises(ValueError, match="requires 100 backbones"):
        module.build_commands(outputs[:-1], python="python", tool_dir=tmp_path, checkpoint="x", chains="A", out_dir=tmp_path, seed=1)

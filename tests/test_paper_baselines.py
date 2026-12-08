from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from astrolabe.posthoc.paper_baselines import METHODS, build_baseline_plan, run_baseline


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

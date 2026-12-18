from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

import astrolabe.config.configuration as configuration
import astrolabe.design.beam.protein_beam as beam
from astrolabe.design.repeats import RepeatRun


def _configured_cfg(tmp_path: Path, **execution_overrides):
    execution = {
        "socket_path": str(tmp_path / "af3.sock"),
        "workers": 4,
        "in_flight": 3,
        "resume": False,
        "retry_interrupted": False,
    }
    execution.update(execution_overrides)
    return OmegaConf.create(
        {
            "task_name": "routing-test",
            "seed": 11,
            "repeats": 1,
            "scientific_option": "first",
            "out_dir": str(tmp_path / "configured"),
            "raw_model_results_dir": None,
            "protein_beam": {
                "workers": 2,
                "in_flight": 2,
                "af3_call_budget": {
                    "ledger": "${out_dir}/af3_calls.json",
                    "scope": "${task_name}",
                },
            },
            "evaluator": {"alphafold3": {"service_socket": None}},
            "search": {
                "algorithm": "branching",
                "owner": "isolated_native",
                "execution": execution,
            },
        }
    )


@pytest.mark.parametrize(("overrides", "error"), [
    ({"search": {"algorithm": "other"}}, "algorithm"),
    ({"search": {"owner": "rna_only"}}, "owner"),
    ({"beam_search": {"algorithm": "legacy"}}, "Legacy beam_search"),
])
def test_configured_branching_rejects_conflicting_selection_before_run(
    monkeypatch, tmp_path, overrides, error,
):
    cfg = OmegaConf.merge(_configured_cfg(tmp_path), overrides)
    repeat = RepeatRun(index=0, total=1, seed=29, output=tmp_path / "out")
    monkeypatch.setattr(
        beam, "run_beam", lambda *args, **kwargs: pytest.fail("conflicting search reached run_beam"),
    )
    with pytest.raises(ValueError, match=error):
        beam.run_configured_branching(cfg, repeat)


def test_protein_beam_rejects_bool_as_duplicate_stagnation_limit(tmp_path, monkeypatch):
    cfg = _configured_cfg(tmp_path)
    del cfg.search.owner
    cfg.search.algorithm = "protein_beam"
    cfg.search.max_stagnant_generations = 1
    cfg.protein_beam.max_stagnant_generations = True
    repeat = RepeatRun(index=0, total=1, seed=29, output=tmp_path / "out")
    monkeypatch.setattr(beam, "run_beam", lambda *args, **kwargs: pytest.fail("dispatched"))
    with pytest.raises(ValueError, match="Conflicting search.max_stagnant_generations"):
        beam.run_configured_branching(cfg, repeat)

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

import astrolabe.configuration as configuration
import astrolabe.protein_beam as beam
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


def test_configured_branching_validates_before_creating_owned_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _configured_cfg(tmp_path, socket_path=None)
    output = tmp_path / "must-not-exist"
    repeat = RepeatRun(index=0, total=1, seed=29, output=output)
    monkeypatch.setattr(
        beam,
        "run_beam",
        lambda *args, **kwargs: pytest.fail("invalid configuration reached run_beam"),
    )
    def invalid_config(value):
        assert value.seed == repeat.seed
        raise ValueError("invalid science configuration")
    monkeypatch.setattr(beam, "validate_config", invalid_config)
    monkeypatch.setattr(
        "astrolabe.evaluators.af3_lifecycle.OwnedAF3",
        lambda *args: pytest.fail("invalid configuration created a model owner"),
    )

    with pytest.raises(ValueError, match="invalid science configuration"):
        beam.run_configured_branching(cfg, repeat)
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("algorithm", "other", "search.algorithm"),
        ("owner", "rna_only", "search.owner"),
        ("policy", {"mode": "legacy"}, "unknown=.*policy"),
        ("width", 3, "unknown=.*width"),
    ],
)
def test_run_beam_rejects_invalid_search_before_creating_output(
    tmp_path: Path,
    field: str,
    value,
    match: str,
) -> None:
    cfg = _configured_cfg(tmp_path)
    cfg.search[field] = value
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match=match):
        beam.run_beam(
            cfg,
            output,
            tmp_path / "actual-owner.sock",
            workers=4,
            in_flight=3,
        )
    assert not output.exists()


def test_run_beam_rejects_invalid_execution_map_before_creating_output(
    tmp_path: Path,
) -> None:
    cfg = beam.load_config(
        str(Path(__file__).parent / "data/protein_beam/02_fixture.yaml")
    )
    cfg.search = _configured_cfg(tmp_path).search
    del cfg.search.execution.in_flight
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="missing=.*in_flight"):
        beam.run_beam(
            cfg,
            output,
            tmp_path / "actual-owner.sock",
            workers=4,
            in_flight=3,
        )
    assert not output.exists()


def test_historical_markerless_output_requires_explicit_dedicated_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "historical"
    output.mkdir()
    (output / "config.yaml").write_text("task_name: historical\n")
    (output / "beam_state.json").write_text("{}\n")

    cfg = _configured_cfg(tmp_path)
    repeat = RepeatRun(index=0, total=1, seed=29, output=output)
    calls = []

    monkeypatch.setattr(
        beam,
        "run_beam",
        lambda value, run_output, socket, **kwargs: calls.append(
            (value, Path(run_output), socket, kwargs)
        )
        or {"status": "resumed"},
    )

    with pytest.raises(FileExistsError, match="Historical.*no canonical"):
        beam.run_configured_branching(cfg, repeat)
    assert calls == []

    cfg.search.execution.resume = True
    assert beam.run_configured_branching(cfg, repeat) == {"status": "resumed"}
    value, run_output, _socket, kwargs = calls[0]
    assert run_output == output.resolve()
    assert kwargs["resume"] is True
    assert value.task_name == "routing-test"

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

from astrolabe import cli, paper
from astrolabe.configuration import (
    validate_execution_selection,
)
import run as run_module


@pytest.mark.parametrize(
    "search, error, match",
    [
        ({}, ValueError, "non-empty factory"),
        ({"owner": "isolated_native"}, ValueError, "search.algorithm"),
        ({"algorithm": "branching"}, ValueError, "search.owner"),
        (
            {"algorithm": "", "owner": "isolated_native"},
            ValueError,
            "search.algorithm",
        ),
        (
            {"algorithm": "branching", "owner": "missing"},
            ValueError,
            "unknown selected search factory",
        ),
    ],
)
def test_explicit_search_must_be_complete_and_registered(
    search,
    error,
    match,
) -> None:
    cfg = OmegaConf.create({"search": search})

    with pytest.raises(error, match=match):
        validate_execution_selection(cfg)


def test_non_isolated_search_rejects_effective_protein_beam_execution() -> None:
    cfg = OmegaConf.create(
        {
            "search": {"algorithm": "branching", "owner": "archived_refinement"},
            "protein_beam": {"width": 4},
        }
    )

    with pytest.raises(ValueError, match="protein_beam.*conflict.*archived_refinement"):
        validate_execution_selection(cfg)


def test_obvious_protein_beam_configuration_requires_explicit_search() -> None:
    cfg = OmegaConf.create(
        {
            "protein_beam": {
                "width": 4,
                "proposals_per_parent": 6,
                "max_evaluations": 7,
            }
        }
    )

    with pytest.raises(ValueError, match="Protein-beam.*search.algorithm"):
        validate_execution_selection(cfg)


def test_legacy_engine_and_beam_search_cannot_fall_back_to_trajectory() -> None:
    with pytest.raises(
        ValueError,
        match="deprecated.*search.algorithm",
    ):
        validate_execution_selection(
            OmegaConf.create(
                {"paper_protocol": {"engine": "rna_beam"}}
            )
        )

    with pytest.raises(ValueError, match="Legacy beam_search"):
        validate_execution_selection(
            OmegaConf.create(
                {
                    "beam_search": {
                        "initialization": "archived",
                        "archived_starts": [{"sequence": "ACGU"}],
                    }
                }
            )
        )

    assert validate_execution_selection(
        OmegaConf.create({"paper_protocol": {"engine": "trajectory"}})
    ) is None
    assert validate_execution_selection(
        OmegaConf.create({"beam_search": {}})
    ) is None


def test_old_rna_measurement_requires_an_explicit_owner_migration() -> None:
    cfg = OmegaConf.create(
        {
            "search": {
                "algorithm": "branching",
                "owner": "native_refinement",
                "measurement": "confidence",
            }
        }
    )

    with pytest.raises(ValueError, match="archived_refinement"):
        validate_execution_selection(cfg)

    migrated = OmegaConf.create(
        {
            "search": {
                "algorithm": "branching",
                "owner": "archived_refinement",
                "measurement": "confidence",
            }
        }
    )
    assert validate_execution_selection(migrated) == (
        "branching",
        "archived_refinement",
    )


def test_paper_null_override_rejects_retained_legacy_marker_before_dump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dump = tmp_path / "selected.yaml"
    ns = cli._build_parser().parse_args(
        [
            "paper",
            "run",
            "rna-oligomer-4",
            "--overrides",
            "search=null",
            "--dump-config",
            str(dump),
            "--dry-run",
            "--config-env",
            "env",
        ]
    )
    monkeypatch.setattr(
        paper,
        "_compose",
        lambda _ns: OmegaConf.create(
            {
                "paper_protocol": {"engine": "rna_beam"},
                "seqs": {"A": "ACGU"},
                "search": {
                    "algorithm": "branching",
                    "owner": "archived_refinement",
                    "measurement": "confidence",
                },
            }
        ),
    )
    monkeypatch.setattr(
        cli,
        "_run_from_config",
        lambda *args, **kwargs: pytest.fail("invalid route reached execution"),
    )

    with pytest.raises(ValueError, match="deprecated.*search.algorithm"):
        paper._run(ns)

    assert not dump.exists()


def test_run_repeats_revalidates_each_materialized_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from astrolabe.design.repeats import RepeatRun
    monkeypatch.setattr("astrolabe.startup_validation.validate_startup_config", lambda *a, **k: None)

    events: list[str] = []

    def validate(_cfg):
        events.append("validate")
        if events.count("validate") == 2:
            raise ValueError("materialized execution selection is invalid")
        return None

    repeat = RepeatRun(index=0, total=1, seed=7)
    monkeypatch.setattr(run_module, "validate_execution_selection", validate)
    monkeypatch.setattr(
        run_module,
        "plan_repeat_runs",
        lambda _cfg: events.append("plan") or (repeat,),
    )
    monkeypatch.setattr(
        run_module,
        "materialize_repeat",
        lambda cfg, _repeat: events.append("materialize") or cfg,
    )
    monkeypatch.setattr(run_module, "install_handlers", lambda: None)
    monkeypatch.setattr(
        run_module,
        "dispatch_selected_search",
        lambda *_args, **_kwargs: pytest.fail("invalid selection was dispatched"),
    )
    monkeypatch.setattr(
        run_module,
        "_run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("invalid selection reached the pipeline"),
    )

    with pytest.raises(ValueError, match="materialized execution selection"):
        run_module.run_repeats(OmegaConf.create({}))

    assert events == ["validate", "plan", "materialize", "validate"]

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

from astrolabe.cli import main as cli
from astrolabe.posthoc import paper
from astrolabe.config.configuration import (
    validate_execution_selection,
)
import run as run_module


@pytest.mark.parametrize(
    "search, error, match",
    [
        ({}, ValueError, "search.algorithm"),
        ({"owner": "isolated_native"}, ValueError, "search.owner is retired"),
        ({"algorithm": "branching"}, ValueError, "search.algorithm.*unknown"),
        (
            {"algorithm": "", "owner": "isolated_native"},
            ValueError,
            "search.owner is retired",
        ),
        (
            {"algorithm": "branching", "owner": "missing"},
            ValueError,
            "search.owner is retired",
        ),
    ],
)
def test_explicit_search_must_select_a_supported_algorithm(
    search,
    error,
    match,
) -> None:
    cfg = OmegaConf.create({"search": search})

    with pytest.raises(error, match=match):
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


def test_rna_measurement_requires_an_explicit_algorithm() -> None:
    cfg = OmegaConf.create(
        {
            "search": {
                "algorithm": "beam",
                "measurement": "confidence",
            }
        }
    )

    with pytest.raises(ValueError, match="rna_beam"):
        validate_execution_selection(cfg)

    migrated = OmegaConf.create(
        {
            "search": {
                "algorithm": "rna_beam",
                "measurement": "confidence",
            }
        }
    )
    assert validate_execution_selection(migrated).value == "rna_beam"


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
                    "algorithm": "rna_beam",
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

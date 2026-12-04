from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from astrolabe import cli
from astrolabe.configuration import (
    SearchAlgorithm,
    dispatch_selected_search,
)
from astrolabe.design.repeats import RepeatRun, materialize_repeat


def invoke(arguments):
    return invoke_capture(arguments)[0]


def invoke_capture(arguments):
    ns = cli._build_parser().parse_args(["paper", *arguments])
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = ns._handler(ns)
    return result, output.getvalue()


def test_deprecated_paper_engine_requires_explicit_search_selection(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        cli,
        "_run_from_config",
        lambda *args, **kwargs: pytest.fail("deprecated engine was routed"),
    )

    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("paper_protocol:\n  engine: rna_beam\n")
    with pytest.raises(ValueError, match="deprecated.*search.algorithm"):
        invoke(
            [
                "run",
                "evaluate-af3",
                "--inputs",
                str(legacy),
                "--config-env",
                "env",
                "--dry-run",
            ]
        )

    empty = tmp_path / "empty.yaml"
    empty.write_text("paper_protocol:\n  engine: ''\n")
    with pytest.raises(ValueError, match="deprecated.*search.algorithm"):
        invoke(
            [
                "run",
                "evaluate-af3",
                "--inputs",
                str(empty),
                "--config-env",
                "env",
                "--dry-run",
            ]
        )

    selected = tmp_path / "selected.yaml"
    selected.write_text(
        "paper_protocol:\n"
        "  engine: rna_beam\n"
        "search:\n"
        "  algorithm: rna_beam\n"
    )
    assert invoke(
        [
            "run",
            "rna-oligomer-4",
            "--inputs",
            str(selected),
            "--config-env",
            "env",
            "--dry-run",
        ]
    ) == 0

    trajectory = tmp_path / "trajectory.yaml"
    trajectory.write_text("paper_protocol:\n  engine: trajectory\n")
    assert invoke(
        [
            "run",
            "evaluate-af3",
            "--inputs",
            str(trajectory),
            "--config-env",
            "env",
            "--dry-run",
        ]
    ) == 0


def test_fixed_evaluation_rejects_random_sequence_generation(tmp_path, monkeypatch):
    inputs = tmp_path / "fixed.yaml"
    inputs.write_text("seqs:\n  A: 80-120\n  B: +AGST\n")
    monkeypatch.setattr(cli, "_run_from_config", lambda *a, **k: pytest.fail("random evaluation ran"))
    with pytest.raises(ValueError, match="literal sequences"):
        invoke(["run", "evaluate-af3", "--inputs", str(inputs), "--config-env", "env"])


@pytest.mark.parametrize(
    ("search", "message"),
    [
        (None, "explicit search route"),
        ({}, "search.algorithm"),
        ({"algorithm": "test"}, "search.algorithm.*unknown"),
        ({"owner": "test"}, "search.owner is retired"),
    ],
)
def test_materialize_repeat_start_requires_explicit_search_route(
    tmp_path: Path,
    search: dict[str, str] | None,
    message: str,
) -> None:
    cfg = {
        "task_name": "repeat-start-route",
        "repeats": 1,
        "seed": 7,
        "out_dir": str(tmp_path),
    }
    if search is not None:
        cfg["search"] = search
    repeat = RepeatRun(
        index=0,
        total=1,
        seed=7,
        start={"sequence": "AAAA"},
    )

    with pytest.raises(ValueError, match=message):
        materialize_repeat(OmegaConf.create(cfg), repeat)


def test_selected_search_dispatch_is_explicit_and_never_falls_back(monkeypatch):
    from astrolabe.design import configured_refinement

    repeat = SimpleNamespace()
    assert dispatch_selected_search(OmegaConf.create({"steps": 1}), repeat) is False
    with pytest.raises(ValueError, match="search.algorithm.*unknown"):
        dispatch_selected_search(
            OmegaConf.create({"search": {"algorithm": "missing"}}),
            repeat,
        )

    seen = []
    monkeypatch.setattr(
        configured_refinement,
        "run_configured_refinement",
        lambda cfg, item: seen.append((cfg.search.algorithm, item)),
    )
    selected = OmegaConf.create(
        {"search": {"algorithm": SearchAlgorithm.BEAM.value}}
    )
    assert dispatch_selected_search(selected, repeat) is True
    assert seen == [(SearchAlgorithm.BEAM, repeat)]

    rejected = []
    monkeypatch.setattr(
        configured_refinement,
        "run_configured_refinement",
        lambda cfg, item: rejected.append(item),
    )
    with pytest.raises(ValueError, match="summary_format.*json"):
        dispatch_selected_search(
            OmegaConf.create(
                {
                    "search": {
                        "algorithm": SearchAlgorithm.BEAM.value,
                        "summary_format": "yaml",
                    }
                }
            ),
            repeat,
        )
    assert rejected == []

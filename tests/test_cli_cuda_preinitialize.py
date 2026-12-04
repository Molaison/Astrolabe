from __future__ import annotations

import argparse
import ctypes
from types import SimpleNamespace

import pytest

from astrolabe import cli


def _run_main(argv: list[str] | None) -> int:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    return int(excinfo.value.code)


def test_successful_gpu_run_validates_before_initializing_then_loads_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    original_parse_args = argparse.ArgumentParser.parse_args

    def _parse_args(parser, *args, **kwargs):
        ns = original_parse_args(parser, *args, **kwargs)
        if parser.prog == "astrolabe":
            events.append("parse")
        return ns

    def _cu_init(flags: int) -> int:
        assert flags == 0
        events.append("cuInit")
        return 0

    def _handler(_ns: argparse.Namespace) -> int:
        events.append("compose config")
        cli._run_from_config({"steps": 1}, autoselect_gpu=False)
        return 0

    monkeypatch.setenv("GH_CUDA_PREINITIALIZE", "1")
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _parse_args)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda _name: SimpleNamespace(cuInit=_cu_init),
    )
    monkeypatch.setattr(cli, "_cmd_run", _handler)
    from astrolabe import app, startup_validation

    def _validate_config(cfg, *, require_inputs=False):
        assert require_inputs is True
        events.append("validate")

    monkeypatch.setattr(startup_validation, "validate_startup_config",
                        _validate_config)
    monkeypatch.setattr(app, "run_from_cfg", lambda cfg: events.append("application/model import"))

    assert _run_main(["run", "--task", "demo"]) == 0
    assert events == ["parse", "compose config", "validate", "cuInit", "application/model import"]


@pytest.mark.parametrize(
    ("argv", "exit_code"),
    [
        (["run", "--help"], 0),
        (["not-a-command"], 2),
        (["posthoc"], 2),
        (["posthoc", "refold"], 2),
    ],
)
def test_help_invalid_and_missing_arguments_exit_before_cuda(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    exit_code: int,
) -> None:
    monkeypatch.setenv("GH_CUDA_PREINITIALIZE", "1")
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda _name: pytest.fail("parse exit initialized CUDA"),
    )

    assert _run_main(argv) == exit_code
    capsys.readouterr()


def test_parsed_dry_run_suppresses_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GH_CUDA_PREINITIALIZE", "1")
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda _name: pytest.fail("dry-run initialized CUDA"),
    )
    monkeypatch.setattr(cli, "_cmd_run", lambda _ns: 0)

    assert _run_main(["run", "--task", "demo", "--dry-run"]) == 0


_REFOLD_EXPORT = ["--db", "x", "--filter-expr", "x", "--out-manifest", "m"]


def test_legacy_rewrite_does_not_move_root_option_after_leaf() -> None:
    parser = cli._build_parser()
    argv = [
        "posthoc",
        "refold",
        "export",
        *_REFOLD_EXPORT,
        "--autoselect-gpu",
    ]

    with pytest.raises(SystemExit):
        parser.parse_args(cli._rewrite_legacy_posthoc_refold_argv(argv, parser))

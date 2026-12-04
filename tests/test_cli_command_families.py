from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import pytest

import astrolabe.cli as cli


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(autouse=True)
def _patch_default_config_dir(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "default_config"
    shutil.copytree(CONFIG_DIR, config_dir, ignore=shutil.ignore_patterns("__pycache__"))
    (config_dir / "env").mkdir(exist_ok=True)
    (config_dir / "env" / "env_local.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_config_dir", lambda: config_dir)


def _run(argv: list[str]) -> int:
    parser = cli._build_parser()
    ns = parser.parse_args(cli._rewrite_legacy_posthoc_refold_argv(argv, parser))
    handler = getattr(ns, "_handler", None)
    assert handler is not None
    return int(handler(ns))


def _install_fake_module(monkeypatch, name: str, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_cli_run_without_config_selection_prints_help_and_returns_2(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_run_from_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    rc = _run(["run"])

    assert rc == 2
    out = capsys.readouterr()
    assert "usage: astrolabe run" in out.out
    assert "--task" in out.out
    assert "--standalone" in out.out


def test_cli_posthoc_filter_missing_required_returns_2(monkeypatch, capsys):
    class MissingRequiredMetricsError(RuntimeError):
        pass

    def _filter_structures(**_kwargs):
        raise MissingRequiredMetricsError("missing required metrics in db")

    _install_fake_module(
        monkeypatch,
        "astrolabe.posthoc.filtering",
        MissingRequiredMetricsError=MissingRequiredMetricsError,
        filter_structures=_filter_structures,
    )

    rc = _run(
        [
            "posthoc",
            "filter",
            "--db",
            "scores.sqlite",
            "--preset",
            "preset.yaml",
            "--dst",
            "filtered",
        ]
    )
    assert rc == 2
    assert "missing required metrics in db" in capsys.readouterr().err


def test_cli_posthoc_filter_runtime_error_returns_2(monkeypatch, capsys):
    class MissingRequiredMetricsError(RuntimeError):
        pass

    class FilterExpressionRuntimeError(RuntimeError):
        pass

    def _filter_structures(**_kwargs):
        raise FilterExpressionRuntimeError("filter expression runtime error")

    _install_fake_module(
        monkeypatch,
        "astrolabe.posthoc.filtering",
        MissingRequiredMetricsError=MissingRequiredMetricsError,
        FilterExpressionRuntimeError=FilterExpressionRuntimeError,
        filter_structures=_filter_structures,
    )

    rc = _run(
        [
            "posthoc",
            "filter",
            "--db",
            "scores.sqlite",
            "--filter-expr",
            "missing(weighted_score, weighted_score)",
            "--dst",
            "filtered",
        ]
    )

    assert rc == 2
    assert "filter expression runtime error" in capsys.readouterr().err


def test_cli_posthoc_refold_rejects_unknown_evaluator(capsys):
    rc = _run(
        [
            "posthoc",
            "refold",
            "--db",
            "scores.sqlite",
            "--filter-expr",
            "binder_ptm >= 0.7",
            "--evaluators",
            "esmfold",
            "--dry-run",
        ]
    )

    assert rc == 2
    assert "Unsupported refold backend" in capsys.readouterr().err


def test_cli_posthoc_refold_run_rejects_unknown_evaluator(capsys):
    rc = _run(
        [
            "posthoc",
            "refold",
            "run",
            "--manifest",
            "manifest.jsonl",
            "--out-root",
            "refold_out",
            "--evaluators",
            "esmfold",
            "--dry-run",
        ]
    )

    assert rc == 2
    assert "Unsupported refold backend" in capsys.readouterr().err


def test_cli_env_doctor_missing_paths_fail_by_default(tmp_path: Path):
    env_path = tmp_path / "env.yaml"
    env_path.write_text(f"paths:\n  missing: {tmp_path / 'missing'}\n", encoding="utf-8")
    rc = _run(["env", "doctor", "--env", str(env_path)])
    assert rc == 2


def test_cli_posthoc_filter_preview_preset_without_preset_returns_2(capsys):
    rc = _run(
        [
            "posthoc",
            "filter",
            "--preview-preset",
        ]
    )

    assert rc == 2
    assert "--preview-preset requires --preset" in capsys.readouterr().err


def test_cli_design_cid_rejects_multiple_protein_a_sources():
    parser = cli._build_parser()

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(
            [
                "design",
                "cid",
                "-t",
                "t_cid",
                "-o",
                "outputs",
                "--protein-a-len",
                "80",
                "--protein-a-seq",
                "ACDEF",
                "--protein-b-len",
                "80",
                "--ligand",
                "ATP",
                "--dry-run",
            ]
        )

    assert excinfo.value.code == 2


def test_cli_design_binder_rejects_multiple_initial_binder_sources():
    parser = cli._build_parser()

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(
            [
                "design",
                "binder",
                "-t",
                "t_binder",
                "-o",
                "outputs",
                "--binder-len",
                "80-120",
                "--initial-binder-seq",
                "ACDEF",
                "--target-seq",
                "MSEQUENCE",
                "--dry-run",
            ]
        )

    assert excinfo.value.code == 2


def test_cli_config_compose_without_tty_returns_2(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    rc = _run(["config", "compose"])

    assert rc == 2
    assert "astrolabe config compose requires an interactive TTY." in capsys.readouterr().err

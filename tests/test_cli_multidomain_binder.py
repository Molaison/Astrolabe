from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import astrolabe.cli as cli


CONFIG_DIR = Path(cli.__file__).resolve().parents[1] / "config"


@pytest.fixture(autouse=True)
def _patch_default_config_dir(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, config_dir, ignore=shutil.ignore_patterns("__pycache__"))
    (config_dir / "env").mkdir(exist_ok=True)
    (config_dir / "env" / "env_local.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_config_dir", lambda: config_dir)


def _run(argv: list[str]) -> int:
    parser = cli._build_parser()
    ns = parser.parse_args(argv)
    handler = getattr(ns, "_handler", None)
    assert handler is not None
    return int(handler(ns))


def test_cli_design_multidomain_binder_requires_multiple_domain_index_groups() -> None:
    with pytest.raises(ValueError, match="Provide at least two --domain-indices groups"):
        _run(
            [
                "design",
                "multidomain-binder",
                "--task-name",
                "t_multidomain_domains",
                "--out-dir",
                "outputs",
                "--variant",
                "af3",
                "--target-name",
                "cre_like",
                "--binder-len",
                "80",
                "--target-seq",
                "ACDEFGHIKL",
                "--domain-indices",
                "1-2",
                "--dry-run",
            ]
        )


def test_cli_design_multidomain_binder_rejects_mismatched_domain_hotspot_group_count() -> None:
    with pytest.raises(ValueError, match="Domain hotspot groups must match domain index groups"):
        _run(
            [
                "design",
                "multidomain-binder",
                "--task-name",
                "t_multidomain_bad_hotspots",
                "--out-dir",
                "outputs",
                "--variant",
                "af3",
                "--target-name",
                "cre_like",
                "--binder-len",
                "80",
                "--target-seq",
                "ACDEFGHIKL",
                "--domain-indices",
                "1-2",
                "--domain-indices",
                "8-9",
                "--domain-hotspots",
                "1",
                "--dry-run",
            ]
        )


def test_cli_design_multidomain_binder_rejects_hotspots_outside_domain() -> None:
    with pytest.raises(ValueError, match="must be a subset"):
        _run(
            [
                "design",
                "multidomain-binder",
                "--task-name",
                "t_multidomain_bad_hotspot_value",
                "--out-dir",
                "outputs",
                "--variant",
                "af3",
                "--target-name",
                "cre_like",
                "--binder-len",
                "80",
                "--target-seq",
                "ACDEFGHIKL",
                "--domain-indices",
                "1-2",
                "--domain-indices",
                "8-9",
                "--domain-hotspots",
                "3",
                "--domain-hotspots",
                "8",
                "--dry-run",
            ]
        )

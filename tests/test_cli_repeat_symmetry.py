from __future__ import annotations

import shutil
from pathlib import Path

import astrolabe.cli as cli
import pytest
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.structure_processors.symmetry import SymmetryRescueProcessor


CONFIG_DIR = Path(cli.__file__).resolve().parents[1] / "config"


@pytest.fixture(autouse=True)
def _patch_default_config_dir(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "default_config"
    shutil.copytree(CONFIG_DIR, config_dir, ignore=shutil.ignore_patterns("__pycache__"))
    (config_dir / "env").mkdir(exist_ok=True)
    (config_dir / "env" / "env_local.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_config_dir", lambda: config_dir)


def _minimal_predocker_cfg():
    return OmegaConf.create(
        {
            "predocker": {"predocker_terms": {"symmetry": None}},
            "mutator": {
                "mutator_terms": {
                    "ligand_mpnn_refine": {"_type": "LigandMPNN"},
                }
            },
        }
    )


def _run(argv: list[str]) -> int:
    parser = cli._build_parser()
    ns = parser.parse_args(argv)
    handler = getattr(ns, "_handler", None)
    assert handler is not None
    return int(handler(ns))


def test_symmetry_predocker_requires_manual_interface_at_runtime(tmp_path: Path) -> None:
    global_config.reset()
    global_config.init_const("is_debug", False)
    global_config.init_const("out_dir", tmp_path)
    with pytest.raises(ValueError, match="requires interface"):
        SymmetryRescueProcessor(
            mode="pseudocycle",
            oligo="A",
            backend="rpxdock",
            order=4,
            interface_selection="manual",
        )


def test_cli_refine_oligomer_v3_rejects_legacy_cyclic_symmetry_backend() -> None:
    with pytest.raises(ValueError, match="backend='legacy' is not supported for mode='cyclic_oligomer'"):
        _run(
            [
                "refine-oligomer-v3",
                "--task-name",
                "oligo",
                "--out-dir",
                "outputs",
                "--seq",
                "ACDEFGHIK",
                "--copies",
                "4",
                "--symmetry-predocker",
                "--symmetry-predocker-backend",
                "legacy",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize("shape", ["C0", "C1", "D5", "Q3"])
def test_cli_design_oligomer_rejects_invalid_shapes(shape: str) -> None:
    with pytest.raises(ValueError, match="Unsupported oligomer shape"):
        _run(
            [
                "design",
                "oligomer",
                "--task-name",
                "bad",
                "--out-dir",
                "outputs",
                "--shape",
                shape,
                "--protein-len",
                "72-72",
                "--dry-run",
            ]
        )


def test_cli_bench_tandem_repeat_v1_rejects_exact_backend_override() -> None:
    with pytest.raises(ValueError, match="backend='rfdiffusion' is not supported for mode='tandem_repeat'"):
        _run(
            [
                "bench-tandem-repeat-v1",
                "--task-name",
                "tandem",
                "--out-dir",
                "outputs",
                "--unit-len",
                "10-10",
                "--copies",
                "3",
                "--symmetry-predocker",
                "--symmetry-predocker-backend",
                "rfdiffusion",
                "--dry-run",
            ]
        )


def test_cli_bench_pseudocycle_v1_rejects_order_with_legacy_backend() -> None:
    cfg = _minimal_predocker_cfg()

    with pytest.raises(ValueError, match="Symmetry order is not supported for backend='legacy'"):
        cli._enable_symmetry_predocker(
            cfg,
            mode="pseudocycle",
            oligo="A",
            backend="legacy",
            order=5,
        )

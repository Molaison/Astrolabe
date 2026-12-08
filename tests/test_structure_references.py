"""Canonical shipped structure configuration works without a retired key."""
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from astrolabe.initializers.config import normalize_construction_config


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("plain_dict", [False, True])
def test_base_config_normalizes_without_structure_start(plain_dict):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="base")
    if plain_dict:
        cfg = OmegaConf.to_container(cfg, resolve=False)
    assert "structure_start" not in cfg
    normalize_construction_config(cfg)
    assert "structure_start" not in cfg
    assert cfg["structure_references"] == {}
    assert cfg["reference_selection"] is None


def test_partial_rfd4_profile_accepts_canonical_structure_reference():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="rfd4_mol1_partial")
    assert set(cfg.evaluator.evaluator_terms) == {"Mol1"}
    cfg.named_files.initial_complex = "/input/initial_complex.cif"
    cfg.structure_references = {
        "initial_complex": {
            "file": "initial_complex", "oligo": "AB",
            "chain_map": {"A": "A", "B": "B"},
        },
    }
    normalize_construction_config(cfg)
    assert "structure_start" not in cfg
    assert cfg.structure_references.initial_complex.file == "initial_complex"
    assert cfg.reference_selection is None

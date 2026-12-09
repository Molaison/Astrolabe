from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from astrolabe.cli.argparser import parse_arguments
from astrolabe.core import global_config


def _base_args(tmp_path: Path):
    return {
        "task_name": "t",
        "out_dir": str(tmp_path),
        "raw_model_results_dir": str(tmp_path / "raw"),
        "seed": 1,
        "debug": False,
        "named_files": None,
        "seqs": {"A": "AAA"},
        "types": None,
        "dssp_path": None,
        "usalign_path": None,
        # Required structured sections
        "loss": {"loss_terms": {}},
    }








def test_parse_arguments_rejects_legacy_mutator_mutation_num_root(
    tmp_path: Path,
) -> None:
    global_config.reset()

    args = OmegaConf.create(
        {
            **_base_args(tmp_path),
            "stages": {
                "default": {
                    "oligo": ["A"],
                    "mutation_num": 1,
                    "weighted_score_expression": "plddt",
                    "mutators": ["MCMC"],
                    "mutator_weights": [1.0],
                    "evaluator": "E_default",
                }
            },
            "mutator": {
                "mutator_terms": {"MCMC": {"_type": "MCMC"}},
                "MCMC": {"mutation_method": "random", "select_positions": "random"},
                "selector_expression": None,
                "mutation_num": 5,
            },
            "evaluator": {
                "evaluator_terms": {"E_default": {"_type": "dummy"}},
            },
        }
    )

    with pytest.raises(ValueError, match="mutator.mutation_num"):
        parse_arguments(args)

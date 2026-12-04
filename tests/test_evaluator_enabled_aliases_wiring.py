from __future__ import annotations

import types
from omegaconf import OmegaConf

def test_uses_alphafold3_evaluator_ignores_unused_unresolved_defaults() -> None:
    import run as run_mod

    class _StageUnit:
        evaluator = "Dummy"

    class _StageManager:
        default_setting = _StageUnit()
        stage_args = {"default": _StageUnit()}

    args = types.SimpleNamespace(
        evaluator=OmegaConf.create(
            {
                "alphafold3": {
                    "model_dir": "${weight_path.alphafold3}",
                    "datapipeline": {
                        "jackhmmer_binary_path": "${hmmer.jackhmmer}",
                    },
                },
                "rhofold": {
                    "checkpoint": "${rhofold.checkpoint}",
                },
                "evaluator_terms": {
                    "Dummy": {"_type": "dummy"},
                },
            }
        )
    )

    assert run_mod._uses_alphafold3_evaluator(args, _StageManager()) is False


def test_af3_future_stage_does_not_require_initial_af3_token_setup() -> None:
    import run as run_mod

    secondary = types.SimpleNamespace(evaluator="secondary")
    joint = types.SimpleNamespace(evaluator="joint")
    stages = types.SimpleNamespace(
        default_setting=secondary,
        current_setting=secondary,
        stage_args={"default": secondary, "joint": joint},
    )
    args = types.SimpleNamespace(evaluator={"evaluator_terms": {
        "secondary": {"_type": "sequence"},
        "joint": {"_type": "alphafold3"},
    }})
    assert run_mod._uses_alphafold3_evaluator(args, stages) is True
    assert run_mod._uses_alphafold3_evaluator(args, stages, current_only=True) is False

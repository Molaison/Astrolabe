"""Exercise installed entry routing, runtime isolation and real exec boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from astrolabe.cli.launcher import command_words, runtime_command, runtime_profile


def profile(tmp_path):
    engine = tmp_path / "engine"
    engine.write_text("#!/bin/sh\nexit 0\n")
    engine.chmod(0o755)
    image = tmp_path / "runtime.sif"
    image.touch()
    return {"command": ["refine", "interface"], "engine": str(engine), "image": str(image),
            "env": {"PYTHONPATH": "/deps", "GH_CUDA_PREINITIALIZE": "0"},
            "forward_env": ["PROTEIN_BEAM_CPU_SET"]}










def test_public_astrolabe_cold_route_builds_recipe_before_any_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from astrolabe.cli import app as app_module
    from astrolabe.config.configuration import load_composed_config
    from astrolabe.core import global_config
    from astrolabe.design.portable_native_builder import PortableNativeRecipe
    from omegaconf import open_dict

    global_config.reset()
    try:
        model_dir = tmp_path / "af3-model"
        model_dir.mkdir()
        (model_dir / "weights.bin").write_bytes(b"portable-cold-route-test")

        root = Path(__file__).resolve().parents[1]
        cfg = load_composed_config(root / "config/container_af3_smoke.yaml")
        with open_dict(cfg):
            cfg.task_name = "portable-public-cold-route"
            cfg.out_dir = str(tmp_path / "run")
            cfg.raw_model_results_dir = str(tmp_path / "raw")
            cfg.steps = 2
            cfg.repeats = 1
            cfg.evaluator.evaluator_terms.Alphafold3.model_dir = str(model_dir)
            cfg.recovery = {"mode": "durable", "resume": False}

        app_module._load_run_module.cache_clear()
        run_module = app_module._load_run_module()
        assert sys.modules["astrolabe_run_module"] is run_module

        forbidden = []

        def forbid(name):
            def fail(*_args, **_kwargs):
                forbidden.append(name)
                raise AssertionError(f"cold public route reached {name}")

            return fail

        monkeypatch.setattr(run_module, "build_mutators", forbid("build_mutators"))
        monkeypatch.setattr(
            run_module,
            "construct_evaluators",
            forbid("construct_evaluators"),
        )
        monkeypatch.setattr(
            run_module,
            "initialize_predockers",
            forbid("initialize_predockers"),
        )
        monkeypatch.setattr(run_module, "setup_logging", lambda *_args, **_kwargs: None)

        built = []

        class StopBeforeModelExecution(RuntimeError):
            pass

        def stop_before_run(recipe):
            built.append(recipe)
            raise StopBeforeModelExecution("cold route stopped before recipe.run")

        monkeypatch.setattr(PortableNativeRecipe, "run", stop_before_run)

        with pytest.raises(
            StopBeforeModelExecution,
            match="stopped before recipe.run",
        ):
            app_module.Astrolabe(cfg).run()

        assert forbidden == []
        assert len(built) == 1
        recipe = built[0]
        assert recipe.flow.evaluator.owner.ready is False
        assert recipe.flow.mutator.owner.ready is False
        assert any(
            Path(item["path"]).name == "weights.bin"
            for item in recipe.asset_manifest["files"]
        )
    finally:
        app_module._load_run_module.cache_clear()
        global_config.reset()

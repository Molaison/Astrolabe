"""Exercise installed entry routing, runtime isolation and real exec boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from astrolabe.launcher import command_words, runtime_command, runtime_profile


def profile(tmp_path):
    engine = tmp_path / "engine"
    engine.write_text("#!/bin/sh\nexit 0\n")
    engine.chmod(0o755)
    image = tmp_path / "runtime.sif"
    image.touch()
    return {"command": ["refine", "interface"], "engine": str(engine), "image": str(image),
            "env": {"PYTHONPATH": "/deps", "GH_CUDA_PREINITIALIZE": "0"},
            "forward_env": ["PROTEIN_BEAM_CPU_SET"]}


def test_runtime_is_command_scoped_and_never_recurses(tmp_path):
    config = tmp_path / "config/env/runtime_local.json"
    config.parent.mkdir(parents=True)
    p = profile(tmp_path)
    config.write_text(json.dumps({"version": 1, "profiles": [p]}))
    args = ["--config-dir", "/a space/refine", "--debug", "refine", "interface", "--help"]
    assert command_words(args) == ["refine", "interface", "--help"]
    assert runtime_profile(tmp_path, args, {}) == p
    assert runtime_profile(tmp_path, ["env", "doctor"], {}) is None
    assert runtime_profile(tmp_path, args, {"ASTROLABE_RUNTIME_ACTIVE": "1"}) is None
    with pytest.raises(ValueError, match="does not exist"):
        runtime_profile(tmp_path, args, {"ASTROLABE_RUNTIME_CONFIG": str(tmp_path / "missing")})


def test_python_module_enters_configured_runtime_before_cli_dependencies(tmp_path):
    """A fresh interpreter must exec the engine, not import the heavy CLI first."""
    p = profile(tmp_path)
    capture = tmp_path / "args.json"
    Path(p["engine"]).write_text("#!" + sys.executable + "\nimport json,sys\nfrom pathlib import Path\nPath(" + repr(str(capture)) + ").write_text(json.dumps(sys.argv[1:]))\n")
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps({"version": 1, "profiles": [p]}))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-S", "-m", "astrolabe", "refine", "interface", "--input", "one space.pdb"], cwd=root,
                            env=dict(os.environ, ASTROLABE_RUNTIME_ACTIVE="0", ASTROLABE_RUNTIME_CONFIG=str(config)), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[-5:] == ["astrolabe", "refine", "interface", "--input", "one space.pdb"]


def test_symlink_inputs_outside_cwd_keep_original_and_target_visible(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "complex.pdb").touch()
    aliases = tmp_path / "aliases"
    aliases.mkdir()
    link = aliases / "complex.pdb"
    link.symlink_to(actual / "complex.pdb")
    working = tmp_path / "working"
    working.mkdir()
    args = ["refine", "interface", "--input", str(link)]
    cmd, _ = runtime_command(tmp_path, args, profile(tmp_path), {}, working)
    assert f"{aliases}:{aliases}" in cmd
    assert f"{actual}:{actual}" in cmd
    assert cmd[-len(args):] == args


def test_owner_and_cpu_proxy_share_real_af3_settings_without_loading_a_model(monkeypatch):
    """Catch release integrations that remove the owner's proxy dependency."""
    from omegaconf import OmegaConf
    from astrolabe.evaluators import af3_service
    from astrolabe.evaluators.wrappers import alphafold3 as af3
    cfg = OmegaConf.create(dict(model_dir="/weights", flash_attention_implementation="xla", num_samples=1,
                                num_recycles=3, save_embeddings=False, service_socket="/rpc/model.sock"))
    proxy = af3.RemoteModelRunner(cfg)
    assert proxy._settings == af3.service_model_settings(cfg)
    # Construct the real native owner's handler; importing its real dependency
    # used to fail after the GPU weights had already loaded.
    runner = SimpleNamespace(
        _model_config=SimpleNamespace(global_config=SimpleNamespace(
            cyclic_asym_ids=(), cyclic_relative_patches=())),
        _device=SimpleNamespace(platform="cpu"),
    )
    handler = af3_service.inference_handler(runner, cfg)
    try:
        assert callable(handler)
        assert runner._inference_owner_settings == ((), ())
    finally:
        handler.close()
    monkeypatch.setattr(af3, "_configure_refstructure_env", lambda config: None)
    monkeypatch.setattr(af3, "_configure_msa_env", lambda config: None)
    monkeypatch.setattr(af3.jax, "local_devices", lambda *args, **kwargs: pytest.fail("CPU proxy initialized GPU"))
    assert isinstance(af3.alphafold3_setup(cfg), af3.RemoteModelRunner)


def test_public_astrolabe_cold_route_builds_recipe_before_any_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from astrolabe import app as app_module
    from astrolabe.configuration import load_composed_config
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

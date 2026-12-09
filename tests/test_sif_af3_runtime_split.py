"""CPU behavioral contracts for image-owned AF3 interpreter selection."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import venv

from omegaconf import OmegaConf
import pytest

from astrolabe.evaluators import af3_lifecycle as lifecycle

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def af3_python(tmp_path):
    directory = tmp_path / "af3-runtime"
    venv.EnvBuilder(system_site_packages=True, symlinks=True, with_pip=False).create(directory)
    executable = directory / "bin/python"
    assert executable.is_symlink()
    return executable


def test_resolve_python_preserves_real_venv_symlink(af3_python):
    selected = lifecycle._resolve_python(af3_python)
    assert selected == af3_python
    assert selected != af3_python.resolve()
    probe = subprocess.run(
        [str(selected), "-I", "-c", "import sys; print(sys.prefix)"],
        check=True, capture_output=True, text=True,
    )
    assert Path(probe.stdout.strip()) == af3_python.parent.parent


def test_target_sysconfig_contains_venv_and_base_paths(af3_python):
    probe = subprocess.run(
        [str(af3_python), "-I", "-c",
         'import json,sys,sysconfig; print(json.dumps([sysconfig.get_paths(), '
         'sysconfig.get_paths(vars={"base":sys.base_prefix,"platbase":sys.base_exec_prefix})]))'],
        check=True, capture_output=True, text=True,
    )
    overlay, base = json.loads(probe.stdout)
    roots = lifecycle._target_sysconfig_paths(af3_python)
    for paths in (overlay, base):
        for name in ("purelib", "platlib", "stdlib", "platstdlib"):
            assert Path(paths[name]).resolve() in roots
    assert Path(overlay["purelib"]).is_relative_to(af3_python.parent.parent)
    assert overlay["purelib"] != base["purelib"]
    assert len(roots) == len(set(roots))


def test_child_environment_strips_host_python_and_preserves_runtime(af3_python):
    environment = {
        "PYTHONPATH": "/host/deps", "PYTHONHOME": "/host/python",
        "CUDA_VISIBLE_DEVICES": "0", "GH_WEIGHT_AF3": "/models/alphafold3",
        "ASTROLABE_AF3_PYTHON": str(af3_python),
        "ASTROLABE_RESOURCE_SOCKET": "/tmp/broker.sock",
        "LD_LIBRARY_PATH": "/driver/lib", "JAX_PLATFORMS": "cuda,cpu",
    }
    original = environment.copy()
    child = lifecycle.af3_child_environment(af3_python, environment)
    assert child.python_bin == str(af3_python)
    assert "PYTHONPATH" not in child.environment
    assert "PYTHONHOME" not in child.environment
    for name in set(environment) - {"PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH"}:
        assert child.environment[name] == environment[name]
    assert child.environment["LD_LIBRARY_PATH"].split(os.pathsep)[0] == "/driver/lib"
    assert environment == original


def test_owned_af3_selects_image_interpreter(af3_python, tmp_path):
    cfg = OmegaConf.create({"evaluator": {"alphafold3": {"service_socket": None}}})
    owner = lifecycle.OwnedAF3(
        cfg, tmp_path / "owner", {"ASTROLABE_AF3_PYTHON": str(af3_python)},
    )
    assert owner.python_bin == str(af3_python)
    assert lifecycle._owner_command(owner.config_path, "owner.sock", owner.python_bin)[0] == str(af3_python)
    assert owner.process is None


@pytest.fixture
def af3_config():
    return OmegaConf.create({
        "model_dir": "/models/alphafold3", "flash_attention_implementation": "triton",
        "num_samples": 2, "num_recycles": 1, "save_embeddings": False,
        "service_socket": None,
    })


def test_native_runner_selects_image_interpreter_and_honors_explicit_override(
    af3_python, af3_config, monkeypatch,
):
    from astrolabe.evaluators import native_daemons
    captured = []

    def client(*args, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setenv("ASTROLABE_AF3_PYTHON", str(af3_python))
    monkeypatch.setattr(native_daemons, "_KernelClient", client)
    native_daemons.NativeAF3Runner(af3_config).shutdown()
    native_daemons.NativeAF3Runner(af3_config, python_bin=sys.executable).shutdown()
    assert [item["python_bin"] for item in captured] == [str(af3_python), sys.executable]


def test_factory_rejects_in_process_before_model_construction_and_allows_daemon(
    af3_python, af3_config, tmp_path, monkeypatch,
):
    from astrolabe.evaluators import native_daemons, utils
    from astrolabe.evaluators.wrappers import alphafold3
    calls = []
    runner = SimpleNamespace()

    def daemon(config, **kwargs):
        calls.append(OmegaConf.to_container(config))
        return runner

    monkeypatch.setenv("ASTROLABE_AF3_PYTHON", str(af3_python))
    monkeypatch.delenv("ASTROLABE_AF3_SERVICE_SOCKET", raising=False)
    monkeypatch.setattr(native_daemons, "NativeAF3Runner", daemon)
    monkeypatch.setattr(alphafold3, "alphafold3_setup",
                        lambda *args, **kwargs: pytest.fail("must not construct an in-process model"))
    evaluator_conf = OmegaConf.create({"alphafold3": OmegaConf.to_container(af3_config)})
    arguments = dict(alias="AF3", raw_model_results_dir=tmp_path, oligo_names=["A"],
                     evaluator_conf=evaluator_conf)
    with pytest.raises(ValueError, match="execution_mode=daemon"):
        utils._build_alphafold3_evaluator(
            OmegaConf.create({"execution_mode": "in_process"}), **arguments,
        )
    assert calls == []
    evaluator = utils._build_alphafold3_evaluator(
        OmegaConf.create({"execution_mode": "daemon"}), **arguments,
    )
    assert evaluator.model_runner is runner
    assert len(calls) == 1
    assert calls[0]["model_dir"] == "/models/alphafold3"


@pytest.fixture
def runtime_checker(monkeypatch):
    module = load_script("split_container_runtime", "scripts/installation/container_runtime.py")
    checked = []
    monkeypatch.setattr(module, "_check_accelerators", lambda entries: checked.append(entries))
    monkeypatch.delenv("ASTROLABE_AF3_PYTHON", raising=False)
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file",
                        lambda path: False if str(path) == "/opt/af3-runtime/bin/python" else original(path))
    return module, checked


def test_verify_runtime_requires_af3_only_in_full_mode(runtime_checker):
    module, checked = runtime_checker
    module.verify_runtime(ROOT, shared_only=True)
    with pytest.raises(SystemExit, match="AF3 child interpreter is missing"):
        module.verify_runtime(ROOT)
    assert len(checked) == 2


@pytest.mark.parametrize("shared_only", [True, False])
def test_check_cli_preserves_shared_only_contract(runtime_checker, monkeypatch, shared_only):
    module, checked = runtime_checker
    monkeypatch.setattr(sys, "argv", ["container_runtime.py", "check", "--root", str(ROOT)]
                        + (["--shared-only"] if shared_only else []))
    if shared_only:
        module.main()
    else:
        with pytest.raises(SystemExit, match="AF3 child interpreter is missing"):
            module.main()
    assert len(checked) == 1


def test_full_check_rejects_external_af3_interpreter(runtime_checker, monkeypatch):
    module, _ = runtime_checker
    monkeypatch.setenv("ASTROLABE_AF3_PYTHON", sys.executable)
    with pytest.raises(SystemExit, match="must be image-owned"):
        module.verify_runtime(ROOT)


def test_engine_explicit_path_path_lookup_and_missing_error(tmp_path, monkeypatch):
    module = load_script("split_sif_af3_smoke", "scripts/validation/sif_af3_smoketest.py")
    engine = tmp_path / "apptainer"
    engine.write_text("#!/bin/sh\nexit 0\n")
    engine.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert module._detect_engine() == str(engine)
    assert module._detect_engine(str(engine)) == str(engine)
    engine.unlink()
    with pytest.raises(FileNotFoundError, match="not executable"):
        module._detect_engine(str(engine))
    with pytest.raises(FileNotFoundError, match="--apptainer-bin"):
        module._detect_engine()


def test_smoke_verifies_new_run_from_real_directory_allocator(tmp_path, monkeypatch):
    from astrolabe.cli.argparser import create_run_directory
    module = load_script("split_sif_af3_output", "scripts/validation/sif_af3_smoketest.py")
    image = tmp_path / "image.sif"
    image.touch()
    models = tmp_path / "models"
    models.mkdir()
    (models / "af3.bin").touch()
    output = tmp_path / "output"
    old = create_run_directory(output, "af3_explicit_core")
    assert old.name == "001_run"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)

    def run(command, **kwargs):
        current = create_run_directory(output, "af3_explicit_core")
        assert current.name == "002_run"
        (current / "scores.csv").write_text("plddt\n75\n")
        (current / "structures").mkdir()
        (current / "structures/model.cif").write_text("data_fixture\n")

    monkeypatch.setattr(module, "_run", run)
    assert module.main(["--apptainer-bin", sys.executable, "--sif", str(image),
                        "--af3-models", str(models), "--nv", "--device-uuid", "GPU-test",
                        "--out-dir", str(output)]) == 0

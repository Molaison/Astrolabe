import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
DALPHABALL = Path("astrolabe/assets/DAlphaBall.gcc")


def _run_in_fresh_python(tmp_path, code, *args):
    result = subprocess.run(
        [sys.executable, "-c", dedent(code), *args],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_manifest_includes_dalphaball(monkeypatch, tmp_path):
    from setuptools import Distribution
    from setuptools.command.egg_info import FileList, manifest_maker

    (tmp_path / DALPHABALL.parent).mkdir(parents=True)
    shutil.copy2(REPO_ROOT / DALPHABALL, tmp_path / DALPHABALL)
    shutil.copy2(REPO_ROOT / "MANIFEST.in", tmp_path)
    monkeypatch.chdir(tmp_path)

    manifest = manifest_maker(Distribution())
    manifest.filelist = FileList()
    manifest.read_template()
    assert str(DALPHABALL) in manifest.filelist.files


def test_importing_astrolabe_leaves_sys_path_unchanged(tmp_path):
    _run_in_fresh_python(tmp_path, """
        import sys

        before = sys.path.copy()
        import astrolabe
        assert sys.path == before, sys.path
    """)


@pytest.mark.parametrize(
    "mode", ["loader-first", "import-first", "pathless", "foreign-loaded", "foreign-on-path"]
)
def test_run_module_identity(tmp_path, mode):
    if mode.startswith("foreign-"):
        (tmp_path / "run.py").write_text("foreign_runner = True\n")

    _run_in_fresh_python(tmp_path, """
        from importlib.util import find_spec
        from pathlib import Path
        import sys

        mode = sys.argv[1]
        assert "run" not in sys.modules
        if mode in ("import-first", "foreign-loaded"):
            import run
            first = run

        from astrolabe.app import _load_run_module, run_script_path

        if mode == "pathless":
            sys.path.remove(str(run_script_path().parent))
        # A regular wheel install may supply its own run.py after removing the checkout.
        external_run = mode == "pathless" and find_spec("run") is not None

        runner = _load_run_module()
        assert Path(runner.__file__).resolve() == run_script_path().resolve()
        assert sys.modules["astrolabe_run_module"] is runner
        if mode == "foreign-on-path" or external_run:
            assert "run" not in sys.modules

        if not external_run:
            import run
            if mode in ("import-first", "foreign-loaded"):
                assert run is first
            if mode.startswith("foreign-"):
                assert run.foreign_runner and run is not runner
            else:
                assert run is runner
                assert run.RawModelResultsCleanupError is runner.RawModelResultsCleanupError

        _load_run_module.cache_clear()
        assert _load_run_module() is runner
    """, mode)


@pytest.mark.parametrize("caller", ["protein_beam", "rna_beam", "rna_source_content", "hipae"])
def test_internal_caller_uses_canonical_loader(monkeypatch, tmp_path, caller):
    from astrolabe import app

    runner = app._load_run_module()
    reached = runner.RawModelResultsCleanupError("canonical loader reached")

    def stop_at_loader():
        raise reached

    monkeypatch.setattr(app, "_load_run_module", stop_at_loader)
    with pytest.raises(type(reached)) as caught:
        if caller == "protein_beam":
            from astrolabe import protein_beam, protein_beam_contract

            # Exercise the worker entry without changing the test process or loading torch.
            monkeypatch.setattr(protein_beam_contract, "protect_worker_lifetime", lambda: None)
            monkeypatch.setattr(protein_beam, "os", SimpleNamespace(environ={}))
            monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
            protein_beam.worker_init(None, tmp_path, None)
        elif caller in ("rna_beam", "rna_source_content"):
            from astrolabe import rna_beam

            if caller == "rna_beam":
                rna_beam.run_rna_beam({}, out_dir=tmp_path, seed=1)
            else:
                rna_beam._rna_source_content()
        else:
            from astrolabe.posthoc import hipae

            hipae._initialize_protomers({}, tmp_path, None)
    assert caught.value is reached

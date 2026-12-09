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

        from astrolabe.cli.app import _load_run_module, run_script_path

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

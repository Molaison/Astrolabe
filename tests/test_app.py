from __future__ import annotations

from pathlib import Path
import sys

from astrolabe import Astrolabe, app


def test_load_run_module_does_not_depend_on_cwd_or_repo_root_on_syspath(
    monkeypatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)

    module = app._load_run_module()

    # The runner is resolved from the package location, not from the cwd or sys.path.
    assert Path(module.__file__).resolve() == app.run_script_path().resolve()
    assert Path(module.__file__).name == "run.py"
    assert hasattr(module, "_run_pipeline")
    assert sys.modules[module.__name__] is module

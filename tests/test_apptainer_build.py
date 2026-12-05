from __future__ import annotations

import importlib.util
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "containers" / "apptainer_build.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_apptainer_build", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
















def test_python_runner_preserves_child_error_without_traceback(tmp_path: Path) -> None:
    module = _load_script_module()
    engine = tmp_path / "apptainer"
    engine.write_text("#!/bin/sh\necho 'invalid input: choose an existing file' >&2\nexit 2\n")
    engine.chmod(0o755)
    runner_path = tmp_path / "runner.py"
    module.write_python_runner(runner_path, apptainer=str(engine), sif_path="unused.sif", use_nv=False)
    result = subprocess.run([sys.executable, str(runner_path), "-c", "pass"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "invalid input" in result.stderr
    assert "Traceback" not in result.stderr


def test_main_skip_build_rejects_missing_or_contractless_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    image = tmp_path / "image.sif"
    image.write_bytes(b"sif")
    monkeypatch.setattr(module, "_detect_apptainer", lambda: "/usr/bin/apptainer")
    monkeypatch.setattr(
        module,
        "_inspect_image",
        lambda **_kwargs: pytest.fail("invalid provenance must fail before inspect"),
    )
    argv = [
        "--skip-build",
        "--output",
        str(image),
        "--without-pyrosetta",
    ]

    with pytest.raises(SystemExit, match="requires existing schema-v5"):
        module.main(argv)
    metadata_path = Path(str(image) + ".build.json")
    assert not metadata_path.exists()
    assert not Path(str(image) + ".sha256").exists()

    metadata_path.write_text(
        json.dumps(
            {
                "size": image.stat().st_size,
                "sha256": module._sha256_file(image),
                "build_features": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="schema-v5"):
        module.main(argv)
    assert "build_contract" not in json.loads(metadata_path.read_text(encoding="utf-8"))
    assert not Path(str(image) + ".sha256").exists()

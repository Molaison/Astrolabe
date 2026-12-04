from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import astrolabe.dev_wrapper as dev_wrapper


def test_resolve_default_astrolabe_python_uses_only_canonical_hint(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    env_dir = repo_root / "config" / "env"
    env_dir.mkdir(parents=True)
    (env_dir / ".astrolabe_python_path").write_text("/missing/hint/python\n", encoding="utf-8")
    (env_dir / "env_local.yaml").write_text(
        "# @package _global_\n\nsubprocess_envs:\n  astrolabe:\n    python_bin: /missing/env/python\n",
        encoding="utf-8",
    )
    assert dev_wrapper.resolve_default_astrolabe_python(repo_root) is None


def test_resolve_default_astrolabe_python_uses_canonical_hint(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    hint = dev_wrapper.default_astrolabe_python_hint_path(repo_root)
    hint.parent.mkdir(parents=True)
    hint.write_text(f"{sys.executable}\n", encoding="utf-8")

    assert dev_wrapper.resolve_default_astrolabe_python(repo_root) == sys.executable


def test_gh_dev_reports_unavailable_configured_interpreter(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    unavailable = tmp_path / "missing-python"
    env = os.environ.copy()
    env.update({
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "ASTROLABE_PY": str(unavailable),
        "ASTROLABE_RUNTIME_ACTIVE": "1",
    })

    result = subprocess.run(
        ["bash", str(repo_root / "scripts" / "gh_dev"), "--help"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "interpreter must be an executable absolute path" in result.stderr
    assert str(unavailable) in result.stderr
    assert "Traceback" not in result.stderr


def test_gh_dev_auto_resolved_runner_binds_current_checkout(tmp_path: Path) -> None:
    source_root = Path(__file__).resolve().parents[1]
    repo_root = tmp_path / "checkout"
    (repo_root / "scripts").mkdir(parents=True)
    for name in ("astrolabe", "gh_dev"):
        shutil.copy2(source_root / "scripts" / name, repo_root / "scripts" / name)
    (repo_root / "astrolabe").symlink_to(source_root / "astrolabe", target_is_directory=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    runner = tmp_path / "container_runner"
    runner.write_text(
        "#!/bin/sh\n"
        "case \"$*\" in *sys.version_info*) exit 0;; esac\n"
        "printf 'host=%s\\n' \"${GH_HOST_REPO_ROOT-}\"\n"
        "printf 'map=%s\\n' \"${GH_HOST_REPO_MAP_ROOT-}\"\n"
        "printf 'args=%s\\n' \"$*\"\n",
        encoding="utf-8",
    )
    runner.chmod(0o755)
    (bin_dir / "python3").symlink_to(sys.executable)
    dev_wrapper.write_astrolabe_python_hint_for_config_dir(repo_root / "config", str(runner))
    env = os.environ.copy()
    for key in (
        "ASTROLABE_PY", "GH_HOST_REPO_ROOT", "GH_HOST_REPO_MAP_ROOT",
        "ASTROLABE_HOST_REPO_ROOT", "ASTROLABE_HOST_REPO_MAP_ROOT",
        "ASTROLABE_RUNTIME_CONFIG",
    ):
        env.pop(key, None)
    env.update(
        {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "ASTROLABE_RUNTIME_ACTIVE": "1",
        }
    )

    result = subprocess.run(
        ["bash", str(repo_root / "scripts" / "gh_dev"), "run", "--task", "test"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert f"host={repo_root}" in result.stdout
    assert f"map={repo_root}" in result.stdout
    assert "run --task test" in result.stdout

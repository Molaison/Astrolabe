from __future__ import annotations

import os
from pathlib import Path


def _config_env_dir(config_dir: str | Path) -> Path:
    return Path(config_dir) / "env"


def default_local_env_path_for_config_dir(config_dir: str | Path) -> Path:
    return _config_env_dir(config_dir) / "env_local.yaml"


def default_astrolabe_python_hint_path_for_config_dir(config_dir: str | Path) -> Path:
    return _config_env_dir(config_dir) / ".astrolabe_python_path"


def default_astrolabe_python_hint_path(repo_root: str | Path) -> Path:
    return default_astrolabe_python_hint_path_for_config_dir(Path(repo_root) / "config")


def _executable_path(value: str | None) -> str | None:
    if not value:
        return None
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value).strip())))
    if not expanded.is_absolute():
        return None
    if expanded.is_file() and os.access(str(expanded), os.X_OK):
        return str(expanded)
    return None


def resolve_default_astrolabe_python(repo_root: str | Path) -> str | None:
    hint_path = default_astrolabe_python_hint_path(repo_root)
    if hint_path.exists():
        return _executable_path(hint_path.read_text(encoding="utf-8").strip())
    return None


def write_astrolabe_python_hint(repo_root: str | Path, python_bin: str | None) -> Path | None:
    if not python_bin:
        return None
    value = str(python_bin).strip()
    if not value:
        return None
    hint_path = default_astrolabe_python_hint_path(repo_root)
    hint_path.parent.mkdir(parents=True, exist_ok=True)
    hint_path.write_text(value + "\n", encoding="utf-8")
    return hint_path


def write_astrolabe_python_hint_for_config_dir(
    config_dir: str | Path, python_bin: str | None
) -> Path | None:
    if not python_bin:
        return None
    value = str(python_bin).strip()
    if not value:
        return None
    hint_path = default_astrolabe_python_hint_path_for_config_dir(config_dir)
    hint_path.parent.mkdir(parents=True, exist_ok=True)
    hint_path.write_text(value + "\n", encoding="utf-8")
    return hint_path

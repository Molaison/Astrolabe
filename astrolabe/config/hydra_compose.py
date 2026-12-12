"""Hydra composition and configuration discovery shared by CLI and library callers."""

from __future__ import annotations

import importlib.util
import pathlib
import shlex
import sys
from typing import Any, List, Optional

from hydra.errors import MissingConfigException
from omegaconf import DictConfig, OmegaConf, open_dict


_BUNDLED_SUPPORT_FILES = {
    "anthropic_kits.yaml",
    "env_container.yaml",
    "env_local.yaml",
    "profiling.yaml",
    "third_party_envs.yaml",
    "third_party_envs_native.yaml",
    "third_party_sources.yaml",
}


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _ensure_sys_path_has_repo_root(_config_dir: pathlib.Path | None = None) -> pathlib.Path:
    repo_root = _repo_root()
    if _config_dir is not None:
        repo_root = pathlib.Path(_config_dir).resolve().parent
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    # Vendored deps: allow importing pure-Python parts without requiring
    # `pip install -e vendor/...`.
    af2_root = repo_root / "vendor" / "alphafold2"
    af2_root_str = str(af2_root)
    if af2_root.exists() and af2_root_str not in sys.path:
        sys.path.insert(0, af2_root_str)

    # This is used by the AlphaFold3 evaluator path; non-AF3 evaluators should
    # avoid importing AF3 modules unless strictly necessary.
    af3_src = repo_root / "vendor" / "alphafold3" / "src"
    af3_src_str = str(af3_src)
    # A source checkout does not contain AF3's generated CCD/extension files.
    # Preserve an installed (possibly editable) package; source-only use remains
    # available when no package is installed or through explicit PYTHONPATH.
    if (af3_src.exists() and af3_src_str not in sys.path
            and importlib.util.find_spec("alphafold3") is None):
        sys.path.insert(0, af3_src_str)
    return repo_root


def _default_config_dir() -> pathlib.Path:
    return _repo_root() / "config"


def _list_available_tasks(config_dir: pathlib.Path) -> List[str]:
    if not config_dir.exists():
        return []
    bundled = config_dir.resolve() == _default_config_dir().resolve()
    tasks = []  # type: List[str]
    for path in sorted(config_dir.glob("*.yaml")):
        if path.name == "env.yaml":
            continue
        if bundled and (path.name in _BUNDLED_SUPPORT_FILES or path.name.endswith(".overlay.yaml")):
            continue
        tasks.append(path.stem)
    return tasks


def _resolve_template_config(config_dir: pathlib.Path, task: Optional[str]) -> str:
    if task:
        config_path = config_dir / f"{task}.yaml"
        if not config_path.exists():
            tasks = _list_available_tasks(config_dir)
            hint = f" Available tasks: {', '.join(tasks)}" if tasks else ""
            raise FileNotFoundError(
                f"Task template not found: {config_path}.{hint}"
            )
        return task

    base_path = config_dir / "base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Base template not found: {base_path}")
    return "base"


def _read_overrides_file(path: Optional[str]) -> List[str]:
    if not path:
        return []
    override_path = pathlib.Path(path)
    lines = []  # type: List[str]
    for raw_line in override_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _split_overrides_string(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [token for token in shlex.split(value) if token]


def _normalize_remainder_overrides(values):  # type: (List[str]) -> List[str]
    if not values:
        return []
    if values and values[0] == "--":
        values = values[1:]
    return [v for v in values if v]


def _compose_hydra_config(
    *,
    config_dir: pathlib.Path,
    config_name: str,
    overrides: List[str],
) -> Any:
    import hydra
    from hydra.core.global_hydra import GlobalHydra

    # Local env overlays are intentionally partial; if a newer repo schema adds
    # keys under `env.yaml`, promote matching overrides to Hydra `+key=value`
    # so sparse env_local files do not block forward-compatible config updates.
    overrides = _normalize_env_local_overrides(config_dir, overrides)

    # Hydra keeps global state; clear it to allow repeated calls in the same process.
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    hydra.initialize_config_dir(
        version_base=None,
        config_dir=str(config_dir),
        job_name="astrolabe",
    )
    try:
        return hydra.compose(config_name=config_name, overrides=overrides)
    except MissingConfigException as exc:
        # A fresh distribution has no site-local file. Preserve explicit env
        # choices and all configured checkouts; only the absent default changes.
        if exc.missing_cfg_file != "env/env_local" or any(
            token.lstrip("+").startswith("env=") for token in overrides
        ):
            raise
        print(
            "No site-local environment: using env=env. Configure model paths "
            "before inference (see README installation).",
            file=sys.stderr,
        )
        return hydra.compose(config_name=config_name, overrides=["env=env", *overrides])


def _apply_override_config_file(cfg, override_config_path):  # type: (Any, Optional[str]) -> Any
    if not override_config_path:
        return cfg
    override_cfg = _load_run_config_file(pathlib.Path(override_config_path))
    from astrolabe.config.config_merge import merge_configs
    return merge_configs(cfg, override_cfg)


def _load_run_config_file(path: pathlib.Path) -> DictConfig:
    if path.suffix.lower() == ".toml":
        import tomllib

        with path.open("rb") as stream:
            return OmegaConf.create(tomllib.load(stream))
    return OmegaConf.load(path)


def _strip_defaults_key(cfg: Any) -> Any:
    # Standalone configs often include Hydra-style `defaults:`. In `astrolabe run --standalone`
    # mode we treat that file as an overlay on top of the repo template, so `defaults`
    # is ignored (the template already defines the base config composition).
    if not isinstance(cfg, (dict, DictConfig)):
        return cfg
    if "defaults" not in cfg:
        return cfg

    cfg_copy = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(cfg_copy):
        if "defaults" in cfg_copy:
            del cfg_copy["defaults"]
    return cfg_copy


def _get_by_dotted_key(obj: Any, dotted_key: str) -> Any:
    cur = obj
    for part in str(dotted_key).split("."):
        if not part:
            continue
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _has_dotted_key(obj: Any, dotted_key: str) -> bool:
    cur = obj
    for part in str(dotted_key).split("."):
        if not part:
            continue
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


def _normalize_env_local_overrides(config_dir: pathlib.Path, overrides: List[str]) -> List[str]:
    env_schema_path = config_dir / "env.yaml"
    env_local_path = config_dir / "env" / "env_local.yaml"
    if not env_schema_path.exists() or not env_local_path.exists() or not overrides:
        return overrides

    env_schema = OmegaConf.to_container(OmegaConf.load(env_schema_path), resolve=False)
    env_local = OmegaConf.to_container(OmegaConf.load(env_local_path), resolve=False)
    normalized: List[str] = []
    for override in overrides:
        if override.startswith(("+", "~")) or "=" not in override:
            normalized.append(override)
            continue
        key, _value = override.split("=", 1)
        if _has_dotted_key(env_schema, key) and not _has_dotted_key(env_local, key):
            normalized.append(f"+{override}")
        else:
            normalized.append(override)
    return normalized


def _set_by_dotted_key(obj: dict, dotted_key: str, value: Any) -> None:
    parts = [p for p in str(dotted_key).split(".") if p]
    if not parts:
        return
    cur = obj
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _normalize_dotlist_overrides(overrides: List[str]) -> List[str]:
    out: List[str] = []
    for item in overrides:
        if not item:
            continue
        if item.startswith("+++"):
            item = item[3:]
        elif item.startswith("++"):
            item = item[2:]
        elif item.startswith("+"):
            item = item[1:]
        out.append(item)
    return out

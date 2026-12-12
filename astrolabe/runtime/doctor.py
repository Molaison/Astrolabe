"""Environment diagnostics shared by the doctor commands and environment wizard."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import re
import subprocess
from collections import namedtuple
from shutil import which
from typing import Any, Iterable, List, Tuple

import yaml
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf.errors import OmegaConfBaseException

from astrolabe.runtime import runtime_requirements
from astrolabe.runtime.process_lifetime import (
    managed_process_scope,
    spawn_managed_process,
    terminate_process_tree,
)
from astrolabe.cli.dev_wrapper import default_local_env_path_for_config_dir
from astrolabe.config.config_merge import merge_configs
from astrolabe.config.hydra_compose import (
    _compose_hydra_config,
    _default_config_dir,
    _get_by_dotted_key,
    _repo_root,
    _resolve_template_config,
    _set_by_dotted_key,
)


DoctorItem = namedtuple("DoctorItem", ["key", "value", "exists", "kind"])


def _iter_string_leaves(
    obj, prefix=""
):  # type: (Any, str) -> Iterable[Tuple[str, str]]
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_string_leaves(v, key)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            key = f"{prefix}[{i}]"
            yield from _iter_string_leaves(v, key)
    elif isinstance(obj, str):
        yield (prefix, obj)


def _looks_like_path(key: str, value: str) -> bool:
    if value.startswith(("${", "/", "./", "../", "~")):
        return True

    first_component, separator, _ = value.partition("/")
    if not separator or ":" in first_component:
        return False

    if _classify_env_key_kind(key) in {"file", "dir"}:
        return True
    field = key.rsplit(".", 1)[-1].split("[", 1)[0].lower()
    return field == "python_bin" or field.rsplit("_", 1)[-1] in {"path", "file", "dir"}


def _load_doctor_env(env_path: pathlib.Path) -> DictConfig:
    # OmegaConf.load can turn a null or string root into a mapping. Check the
    # original document before applying OmegaConf's usual YAML semantics.
    with env_path.open(encoding="utf-8") as stream:
        root = yaml.compose(stream, Loader=yaml.SafeLoader)
        if (
            not isinstance(root, yaml.MappingNode)
            or root.tag != yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG
        ):
            raise ValueError(
                f"{env_path}: expected a YAML mapping at the document root. Use key: value entries."
            )
        stream.seek(0)
        return OmegaConf.load(stream)


def _doctor_scan_env(env_path: pathlib.Path, cfg: DictConfig, resolve: bool) -> List[DoctorItem]:
    from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY

    as_obj = OmegaConf.to_container(cfg, resolve=resolve)
    items = []  # type: List[DoctorItem]

    for key, value in _iter_string_leaves(as_obj):
        if key != PROPKA_PYTHON_KEY and not _looks_like_path(key, value):
            continue
        if "${" in value:
            items.append(DoctorItem(key=key, value=value, exists=None, kind="unknown"))
            continue
        path = _resolve_existing_env_path(value, env_path=env_path)
        if path is None:
            items.append(DoctorItem(key=key, value=value, exists=False, kind="unknown"))
            continue
        if path.exists():
            kind = "dir" if path.is_dir() else "file" if path.is_file() else "path"
            items.append(DoctorItem(key=key, value=value, exists=True, kind=kind))
        else:
            items.append(DoctorItem(key=key, value=value, exists=False, kind="unknown"))

    return items


def _probe_rapidock_imports(*, python_bin: str, repo_path: str) -> None:
    cmd = [
        str(python_bin),
        "-c",
        (
            "import sys; "
            "sys.path.insert(0, sys.argv[1]); "
            "import RAPiDock, MDAnalysis, torch_geometric, e3nn, esm, PeptideBuilder"
        ),
        str(repo_path),
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"RAPiDock subprocess import probe failed with exit code {proc.returncode}: {detail}"
        )


def _probe_meeko_imports(*, python_bin: str, pythonpath: str | None = None) -> None:
    cmd = [
        str(python_bin),
        "-c",
        "import meeko, rdkit, gemmi",
    ]
    env = None
    if pythonpath:
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(pythonpath) if not existing else str(pythonpath) + os.pathsep + existing
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Meeko subprocess import probe failed with exit code {proc.returncode}: {detail}"
        )


def _format_exception_with_notes(exc: BaseException) -> str:
    base = str(exc)
    notes = getattr(exc, "__notes__", None)
    if not notes:
        return base
    joined = "; ".join(str(note) for note in notes)
    return f"{base} [{joined}]" if base else joined


def _probe_rapidock_daemon(
    *, python_bin: str, repo_path: str, model_dir: str, ckpt: str
) -> None:
    from astrolabe.structure_processors.wrappers import default_rapidock_daemon_script_path

    daemon_path = default_rapidock_daemon_script_path()
    if not daemon_path.exists():
        raise FileNotFoundError(f"RAPiDock daemon script not found: {daemon_path}")

    proc = spawn_managed_process(
        [
            str(python_bin),
            "-u",
            str(daemon_path),
            "--repo-path",
            str(pathlib.Path(repo_path).expanduser()),
            "--model-dir",
            str(model_dir),
            "--ckpt",
            str(ckpt),
        ],
        cwd=str(pathlib.Path(repo_path).expanduser()),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    with managed_process_scope(
        proc,
        timeout=5.0,
        process_group=True,
        terminator=terminate_process_tree,
    ):
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write(json.dumps({"type": "ping", "id": "doctor"}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            stderr = ""
            if proc.stderr is not None:
                stderr = proc.stderr.read().strip()
            raise RuntimeError(
                f"RAPiDock daemon ping failed to return output. stderr={stderr}"
            )
        response = json.loads(line)
        if response.get("type") != "pong" or response.get("id") != "doctor":
            raise RuntimeError(f"Unexpected RAPiDock daemon ping response: {response}")
        proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()


def _classify_env_key_kind(key: str) -> str:
    if key.startswith("weight_path."):
        # Most weights are directories, but some are single checkpoint files.
        if key in {
            "weight_path.protenix",
            "weight_path.protenix_constraint",
            "weight_path.mol1_base",
            "weight_path.mol1_constraint",
        }:
            return "file"
        return "dir"
    if key.endswith(".python_bin"):
        return "file"
    if key.endswith(".repo_path") or key.endswith("repo_path"):
        return "dir"
    if key.isupper() and key.endswith("_PATH"):
        return "path"
    if key.endswith("_file") or key.endswith("_ckpt") or key.endswith("_config") or key.endswith("_features"):
        return "file"
    if key.endswith("_path") or key in {"dssp_path", "usalign_path", "obabel_path", "molfile_to_params"}:
        return "file"
    return "path"


def _get_doctor_env_value(env_obj: Any, key: str) -> Any:
    value = _get_by_dotted_key(env_obj, key)
    if value is None and "." not in str(key) and str(key).isupper():
        return os.environ.get(str(key))
    return value


def _expand_user_vars(raw: str) -> str:
    return os.path.expanduser(os.path.expandvars(raw))


def _candidate_env_paths(
    value: str, *, env_path: pathlib.Path | None = None, preserve_final_symlink: bool = False,
) -> list[pathlib.Path]:
    expanded = _expand_user_vars(value)
    raw_path = pathlib.Path(expanded)
    if raw_path.is_absolute():
        return [raw_path]

    def resolve_candidate(path: pathlib.Path) -> pathlib.Path:
        return (path.parent.resolve() / path.name) if preserve_final_symlink else path.resolve()

    candidates: list[pathlib.Path] = []
    if env_path is not None:
        candidates.append(resolve_candidate(env_path.expanduser().resolve().parent / raw_path))
    repo_candidate = resolve_candidate(_repo_root() / raw_path)
    if repo_candidate not in candidates:
        candidates.append(repo_candidate)
    cwd_candidate = resolve_candidate(pathlib.Path.cwd() / raw_path)
    if cwd_candidate not in candidates:
        candidates.append(cwd_candidate)
    return candidates


def _resolve_existing_env_path(
    value: str, *, env_path: pathlib.Path | None = None, preserve_final_symlink: bool = False,
) -> pathlib.Path | None:
    for candidate in _candidate_env_paths(value, env_path=env_path, preserve_final_symlink=preserve_final_symlink):
        if candidate.exists():
            return candidate
    return None


def _extract_oc_env_name(value: str) -> str | None:
    match = re.search(r"\$\{oc\.env:([^,}]+)", str(value or ""))
    if not match:
        return None
    return match.group(1).strip() or None


def _validate_path_value(
    key: str,
    value: str,
    *,
    env_path: pathlib.Path | None = None,
) -> tuple[bool, str]:
    kind = _classify_env_key_kind(key)
    if not value:
        return False, "empty"
    if "${" in value:
        return True, "interpolated"

    first_existing = _resolve_existing_env_path(value, env_path=env_path)
    if first_existing is None:
        return False, "missing"
    path = first_existing
    if kind == "file" and not path.is_file():
        return False, "not_a_file"
    if kind == "dir" and not path.is_dir():
        return False, "not_a_dir"
    if kind == "file" and (key.endswith("_path") or key.endswith(".python_bin")):
        # Best-effort executable check.
        if not os.access(str(path), os.X_OK):
            return False, "not_executable"
    return True, "ok"


def _doctor_env_repo_file_items(
    req: dict,
    env_obj: Any,
    *,
    env_path: pathlib.Path,
) -> List[DoctorItem]:
    items: List[DoctorItem] = []
    for spec in req.get("required_env_repo_files", []) or []:
        if not isinstance(spec, dict):
            continue
        base_key = str(spec.get("base_env_key") or "").strip()
        repo_rel = str(spec.get("path") or "").strip()
        label = str(spec.get("label") or pathlib.Path(repo_rel).name or "repo_file")
        if not repo_rel:
            continue

        item_key = f"repo_file::{label}"
        if not base_key:
            # Selected backends may supply their own asset path instead of
            # using a site environment key.
            if "${" in repo_rel:
                items.append(DoctorItem(key=item_key, value=repo_rel, exists=None, kind="unknown"))
            else:
                path = pathlib.Path(_expand_user_vars(repo_rel))
                items.append(DoctorItem(key=item_key, value=str(path), exists=path.is_file(), kind="file"))
            continue
        base_value = _get_doctor_env_value(env_obj, base_key)
        if base_value is None:
            items.append(
                DoctorItem(
                    key=item_key,
                    value=f"{base_key}/{repo_rel}",
                    exists=False,
                    kind="missing_base",
                )
            )
            continue
        if not isinstance(base_value, str):
            items.append(
                DoctorItem(
                    key=item_key,
                    value=f"{base_value}/{repo_rel}",
                    exists=False,
                    kind="not_a_path",
                )
            )
            continue
        if "${" in base_value or "${" in repo_rel:
            items.append(
                DoctorItem(
                    key=item_key,
                    value=f"{base_value}/{repo_rel}",
                    exists=None,
                    kind="unknown",
                )
            )
            continue

        rel_path = pathlib.Path(_expand_user_vars(repo_rel))
        if rel_path.is_absolute():
            path = rel_path
        else:
            repo_path = _resolve_existing_env_path(base_value, env_path=env_path)
            if repo_path is None:
                repo_path = _candidate_env_paths(base_value, env_path=env_path)[0]
            path = (repo_path / rel_path).resolve()
        items.append(
            DoctorItem(
                key=item_key,
                value=str(path),
                exists=path.exists(),
                kind="file" if path.exists() and path.is_file() else "unknown",
            )
        )
    return items


def _resolve_doctor_path(value: str | pathlib.Path, option: str) -> pathlib.Path:
    try:
        return pathlib.Path(value).expanduser().resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Cannot resolve {option} {str(value)!r}: {exc} Use a valid absolute path.") from exc


def _doctor_env_path(config_dir: pathlib.Path, ns: argparse.Namespace) -> tuple[pathlib.Path, str]:
    if ns.env is not None:
        env_path = _resolve_doctor_path(ns.env, "--env")
        source = "--env"
    else:
        source = "--config-dir" if ns.config_dir else "default config directory"
        env_path = default_local_env_path_for_config_dir(config_dir)
        if not env_path.exists():
            source += f", fallback because {env_path} was not found"
            env_path = _resolve_doctor_path(config_dir / "env.yaml", "env.yaml")
    if not env_path.exists():
        raise FileNotFoundError(
            f"env.yaml not found: {env_path} ({source}). Use --env FILE to select an existing YAML file."
        )
    if not env_path.is_file():
        raise ValueError(f"Expected an environment YAML file, not {env_path} ({source}). Use --env FILE.")
    return env_path, source


def _cmd_doctor(ns: argparse.Namespace) -> int:
    config_dir = _resolve_doctor_path(ns.config_dir, "--config-dir") if ns.config_dir else _default_config_dir()
    env_path, source = _doctor_env_path(config_dir, ns)
    resolve = bool(getattr(ns, "resolve", False) or getattr(ns, "strict", False))
    task_name = getattr(ns, "task", None)
    python_deps = bool(getattr(ns, "python_deps", False) or getattr(ns, "strict", False))

    if ns.format != "json":
        print(f"env: {env_path}")
        print(f"env source: {source}")
        if task_name:
            print(f"task: {task_name}")
            print(f"task config: {config_dir / (task_name + '.yaml')}")

    env_cfg = _load_doctor_env(env_path)
    req = getattr(ns, "task_requirements", None)
    rapidock_ckpt = "rapidock_global.pt"
    if task_name:
        from astrolabe.config.environment_plan import selected_configuration

        task_cfg = _compose_hydra_config(
            config_dir=config_dir, config_name=_resolve_template_config(config_dir, task_name), overrides=[],
        )
        # Doctor also accepts task templates that omit the base environment group.
        with open_dict(task_cfg):
            task_cfg = merge_configs(task_cfg, env_cfg)
        if task_cfg.get("explicit_core") is not None:
            from astrolabe.config.startup_validation import validate_startup_config

            validate_startup_config(task_cfg, check_dependencies=False, resolve_environment=False)
        task_cfg = selected_configuration(task_cfg)
        req = runtime_requirements.task_requirements(task_cfg)
        rapidock_cfg = ((task_cfg.get("predocker") or {}).get("RAPiDock") or {})
        if isinstance(rapidock_cfg, dict):
            rapidock_ckpt = str(rapidock_cfg.get("ckpt") or rapidock_ckpt)

    items: List[DoctorItem] = []
    if req is None:
        items = _doctor_scan_env(env_path, env_cfg, resolve=resolve)
    else:
        env_obj = OmegaConf.to_container(env_cfg, resolve=False)
        if resolve:
            keys = set(req.get("required_env_keys") or ())
            keys.update(
                spec["base_env_key"] for spec in req.get("required_env_repo_files") or ()
                if spec["base_env_key"]
            )
            if "subprocess_envs.meeko.python_bin" in keys:
                keys.add("subprocess_envs.meeko.pythonpath")
            for key in sorted(keys):
                try:
                    value = OmegaConf.select(env_cfg, key)
                except OmegaConfBaseException:
                    # Preserve the unresolved expression so --strict names the
                    # missing dependency, rather than resolving unrelated keys.
                    continue
                if value is not None:
                    _set_by_dotted_key(env_obj, key, value)
        for key in req.get("required_env_keys", []) or []:
            value = _get_doctor_env_value(env_obj, key)
            if value is None:
                items.append(DoctorItem(key=key, value=None, exists=False, kind="missing"))
                continue
            if not isinstance(value, str):
                items.append(DoctorItem(key=key, value=str(value), exists=True, kind="value"))
                continue
            if "${" in value:
                items.append(DoctorItem(key=key, value=value, exists=None, kind="unknown"))
                continue
            ok, reason = _validate_path_value(key, value, env_path=env_path)
            resolved = _resolve_existing_env_path(value, env_path=env_path)
            if ok and resolved is not None:
                kind = "dir" if resolved.is_dir() else "file" if resolved.is_file() else "path"
                items.append(DoctorItem(key=key, value=value, exists=True, kind=kind))
            else:
                items.append(DoctorItem(key=key, value=value, exists=False, kind=reason))

        # Derived checks: LigandMPNN checkpoint files
        if "weight_path.ligandmpnn" in set(req.get("required_env_keys") or []):
            base = _get_by_dotted_key(env_obj, "weight_path.ligandmpnn")
            if isinstance(base, str) and "${" not in base:
                base_p = pathlib.Path(_expand_user_vars(base))
                ckpts = [
                    "global_label_membrane_mpnn_v_48_020.pt",
                    "ligandmpnn_v_32_020_25.pt",
                    "per_residue_label_membrane_mpnn_v_48_020.pt",
                    "proteinmpnn_v_48_020.pt",
                    "solublempnn_v_48_020.pt",
                ]
                for fn in ckpts:
                    p = base_p / fn
                    items.append(
                        DoctorItem(
                            key=f"weight_path.ligandmpnn::{fn}",
                            value=str(p),
                            exists=p.exists(),
                            kind="file" if p.exists() else "unknown",
                        )
                    )

        if "weight_path.rapidock" in set(req.get("required_env_keys") or []):
            base = _get_by_dotted_key(env_obj, "weight_path.rapidock")
            if isinstance(base, str) and "${" not in base:
                base_p = pathlib.Path(_expand_user_vars(base))
                for fn in ("model_parameters.yml", rapidock_ckpt):
                    p = base_p / fn
                    items.append(
                        DoctorItem(
                            key=f"weight_path.rapidock::{fn}",
                            value=str(p),
                            exists=p.exists(),
                            kind="file" if p.exists() else "unknown",
                        )
                    )

        if resolve and req.get("required_dalphaball"):
            from astrolabe.config.startup_dependencies import StartupDependencyError, probe_dalphaball

            try:
                binary = probe_dalphaball(req["required_dalphaball"])
                items.append(DoctorItem("dalphaball", str(binary), True, "protocol probe passed"))
            except StartupDependencyError as exc:
                items.append(DoctorItem("dalphaball", str(exc), False, "protocol probe failed"))

        for key, command in req.get("required_commands", {}).items():
            command = runtime_requirements.resolve_required_command(key, command, env_cfg, resolve=resolve)
            if not isinstance(command, str) or "${" in command:
                items.append(DoctorItem(key, str(command), None, "unresolved executable"))
                continue
            executable = which(command)
            items.append(DoctorItem(key=key, value=command, exists=executable is not None,
                                    kind="executable" if executable else "not executable"))

        for key, path in req.get("required_paths", {}).items():
            if isinstance(path, str) and "${" in path and resolve:
                try:
                    path = OmegaConf.merge(env_cfg, {"_required_path": path})._required_path
                except OmegaConfBaseException:
                    pass
            if not isinstance(path, str) or "${" in path:
                items.append(DoctorItem(key, str(path), None, "unresolved site path"))
                continue
            exists = pathlib.Path(path).exists()
            items.append(DoctorItem(key, path, exists, "site path" if exists else "missing site path"))

        for asset in req.get("backend_resources", ()):
            path = pathlib.Path(asset["path"])
            key = f"{asset['scope']}.{asset['field']}"
            kind = asset["kind"]
            exists = path.is_file() if kind == "file" else path.is_dir() if kind == "dir" else path.exists()
            if asset["executable"]:
                exists = exists and os.access(path, os.X_OK)
                kind = "executable"
            items.append(DoctorItem(key, str(path), exists, kind if exists else f"missing {kind}"))

        from astrolabe.structure_processors.hole_assets import inspect_hole_asset

        for requirement in req.get("required_hole_assets", ()):
            for field, asset in requirement["assets"].items():
                value, exists, kind = inspect_hole_asset(field, asset)
                items.append(DoctorItem(f"{requirement['consumer']}.{field}", value, exists, kind))

        for service in req.get("attached_services", ()):
            from astrolabe.evaluators.inference_service import probe_socket

            key = f"evaluator.evaluator_terms.{service['alias']}.service_socket"
            endpoint = service["socket"]
            if "${" in endpoint:
                items.append(DoctorItem(key, endpoint, None, "unresolved endpoint"))
                continue
            try:
                probe_socket(endpoint)
            except OSError as exc:
                items.append(DoctorItem(key, endpoint, False, str(exc)))
            else:
                items.append(DoctorItem(key, endpoint, True, "reachable Unix socket"))

        # Repo-local artifacts (e.g. AF3 pickles)
        for p_str in req.get("required_repo_files", []) or []:
            p = pathlib.Path(p_str)
            if getattr(ns, "task_requirements", None) and p.name in {
                "ccd.pickle", "chemical_component_sets.pickle",
            }:
                p = runtime_requirements.af3_data_file(p.name)
            items.append(
                DoctorItem(
                    key=f"repo_file::{p.name}",
                    value=str(p),
                    exists=p.exists(),
                    kind="file" if p.exists() else "unknown",
                )
            )
        items.extend(
            _doctor_env_repo_file_items(req, env_obj, env_path=env_path)
        )

    if resolve:
        from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY
        from astrolabe.structure_processors.propka_runtime import probe_propka_python

        for index, item in enumerate(items):
            if item.key == PROPKA_PYTHON_KEY and item.exists is True:
                python = _resolve_existing_env_path(
                    item.value, env_path=env_path, preserve_final_symlink=True,
                ) or item.value
                try:
                    path = probe_propka_python(python)
                except ValueError as exc:
                    items[index] = DoctorItem(item.key, item.value, False, str(exc))
                else:
                    items[index] = DoctorItem(item.key, path, True, "PROPKA 3.5.1 worker imports passed")

    items_sorted = sorted(items, key=lambda it: str(it.key))

    missing = [it for it in items_sorted if it.exists is False]
    interpolated = [it for it in items_sorted if it.exists is None]
    ok = [it for it in items_sorted if it.exists is True]

    py_missing = []
    py_ok = []
    if python_deps:
        dep_mods = ["absl", "pyrosetta", "prody", "meeko"]
        if req is not None:
            dep_mods = [m for m in req.get("required_imports", []) or []]
        from astrolabe.selectors.requirements import selector_import_reasons
        from astrolabe.config.startup_dependencies import selector_module_error

        selector_reasons = selector_import_reasons((req or {}).get("selector_backends") or ())
        for mod in dep_mods:
            if mod in selector_reasons:
                error = selector_module_error(mod, selector_reasons[mod])
                if error:
                    py_missing.append({"type": "module", "name": mod, "error": error})
                    continue
                if mod != "pyrosetta" or not req.get("pyrosetta_required_without_selectors"):
                    py_ok.append({"type": "module", "name": mod})
                    continue
            if mod.startswith("__"):
                py_missing.append({"type": "config", "name": mod})
                continue
            try:
                importlib.import_module(mod)
                py_ok.append({"type": "import", "name": mod})
            except Exception as exc:
                py_missing.append({"type": "import", "name": mod, "error": str(exc)})

        if req is not None and "rapidock" in {
            str(t).lower() for t in (req.get("predocker_types") or [])
        }:
            rapidock_python = _get_by_dotted_key(env_obj, "subprocess_envs.rapidock.python_bin")
            rapidock_repo = _get_by_dotted_key(env_obj, "subprocess_envs.rapidock.repo_path")
            rapidock_model_dir = _get_by_dotted_key(env_obj, "weight_path.rapidock")
            if (
                isinstance(rapidock_python, str)
                and isinstance(rapidock_repo, str)
                and isinstance(rapidock_model_dir, str)
                and "${" not in rapidock_python
                and "${" not in rapidock_repo
                and "${" not in rapidock_model_dir
            ):
                try:
                    _probe_rapidock_imports(
                        python_bin=str(_expand_user_vars(rapidock_python)),
                        repo_path=str(_expand_user_vars(rapidock_repo)),
                    )
                    py_ok.append({"type": "rapidock_subprocess", "name": "imports"})
                except Exception as exc:
                    py_missing.append(
                        {
                            "type": "rapidock_subprocess",
                            "name": "imports",
                            "error": str(exc),
                        }
                    )
                try:
                    _probe_rapidock_daemon(
                        python_bin=str(_expand_user_vars(rapidock_python)),
                        repo_path=str(_expand_user_vars(rapidock_repo)),
                        model_dir=str(_expand_user_vars(rapidock_model_dir)),
                        ckpt=rapidock_ckpt,
                    )
                    py_ok.append({"type": "rapidock_daemon", "name": "ping"})
                except Exception as exc:
                    py_missing.append(
                        {
                            "type": "rapidock_daemon",
                            "name": "ping",
                            "error": _format_exception_with_notes(exc),
                        }
                    )

        if req is not None and any(
            str(t).lower() in {"autodock_gpu", "autodock_vina"}
            for t in (req.get("predocker_types") or [])
        ):
            meeko_python = _get_by_dotted_key(env_obj, "subprocess_envs.meeko.python_bin")
            meeko_pythonpath = _get_by_dotted_key(env_obj, "subprocess_envs.meeko.pythonpath")
            if isinstance(meeko_python, str) and "${" not in meeko_python:
                try:
                    _probe_meeko_imports(
                        python_bin=str(_expand_user_vars(meeko_python)),
                        pythonpath=str(_expand_user_vars(meeko_pythonpath))
                        if isinstance(meeko_pythonpath, str) and "${" not in meeko_pythonpath
                        else None,
                    )
                    py_ok.append({"type": "meeko_subprocess", "name": "imports"})
                except Exception as exc:
                    py_missing.append(
                        {
                            "type": "meeko_subprocess",
                            "name": "imports",
                            "error": str(exc),
                        }
                    )

    from astrolabe.selectors.requirements import selector_conditional_software

    conditional_software = selector_conditional_software((req or {}).get("selector_backends") or ())
    if ns.format == "json":
        payload = {
            "env": str(env_path),
            "task": task_name,
            "requirements": req,
            "conditional_software": conditional_software,
            "ok": [it._asdict() for it in ok],
            "missing": [it._asdict() for it in missing],
            "interpolated": [it._asdict() for it in interpolated],
            "python_deps": {"ok": py_ok, "missing": py_missing},
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        reason_map = {}
        if isinstance(req, dict):
            reason_map = dict(req.get("env_key_reasons") or {})

        def _doctor_hint(item: DoctorItem) -> str:
            env_var = _extract_oc_env_name(str(item.value or ""))
            if item.exists is None:
                base_hint = "set env vars or use --resolve"
                if env_var:
                    base_hint = f"set env var {env_var} (shell or .env) or use --resolve"
            elif resolve and item.key == PROPKA_PYTHON_KEY and item.kind.startswith(f"{PROPKA_PYTHON_KEY}:"):
                base_hint = item.kind.removeprefix(f"{PROPKA_PYTHON_KEY}: ")
            else:
                base_hint = f"mount the path or edit {env_path.name}"
            reason = reason_map.get(str(item.key))
            if reason:
                return f"{base_hint}; {reason}"
            return base_hint

        for it in ok:
            if ns.show_ok:
                print(f"OK        {it.key} = {it.value}")
        for it in interpolated:
            print(f"UNRESOLVED {it.key} = {it.value}  ({_doctor_hint(it)})")
        for it in missing:
            print(f"MISSING   {it.key} = {it.value}  ({_doctor_hint(it)})")
        for component in conditional_software:
            print(f"CONDITIONAL {component['name']}  ({component['reason']})")
        print(
            f"summary: ok={len(ok)} missing={len(missing)} unresolved={len(interpolated)}"
        )
        if python_deps:
            for it in py_ok:
                if ns.show_ok:
                    kind = "module found" if it["type"] == "module" else "import"
                    print(f"PY OK    {kind} {it['name']}")
            for it in py_missing:
                if it["type"] == "config":
                    print("PY MISS  config: enable_pyrosetta=false but task requires PyRosetta-based terms")
                else:
                    kind = "module" if it["type"] == "module" else "import"
                    print(f"PY MISS  {kind} {it['name']}  ({it.get('error')})")

    strict = bool(getattr(ns, "strict", False))
    if (missing or (strict and interpolated) or py_missing) and not ns.soft_fail:
        return 2
    return 0

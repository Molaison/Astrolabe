from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from astrolabe.component_contracts import (
    PROTENIX_CONSTRAINT_CHECKPOINT_KEY, PROTENIX_CONSTRAINT_CHECKPOINT_REFERENCE,
    af3_service_socket, opendde_python_path, protenix_uses_constraint_checkpoint,
)
from astrolabe.hole_assets import DIRECT_HOLE_LOSSES, direct_hole_requirements
from astrolabe.loss_config import BINDCRAFT_DSSP_LOSSES, DSSP_LOSSES, TMSCORE_LOSSES, odesign_tmscore_cache
from astrolabe.ph_protocol import PROPKA_PYTHON_KEY, PROPKA_PYTHON_REFERENCE, propka_python_path
from astrolabe.predocker_config import AUTODOCK_METHODS, fpocket_command, predocker_implementation
from astrolabe.runtime_usage import analyze_runtime_usage


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _source_segment(lines: list[bytes], node: ast.FunctionDef) -> str:
    """Read AST UTF-8 byte offsets from source split once on CR/LF.

    bytes.splitlines preserves the parser's line boundaries (unlike str's,
    which also splits form feeds and other Unicode separators).
    """
    first, last = node.lineno - 1, node.end_lineno - 1
    if first == last:
        return lines[first][node.col_offset:node.end_col_offset].decode("utf-8")
    return b"".join([
        lines[first][node.col_offset:],
        *lines[first + 1:last],
        lines[last][:node.end_col_offset],
    ]).decode("utf-8")


@lru_cache(maxsize=1)
def _pyrosetta_loss_types_from_source() -> set[str]:
    """
    Infer which loss names are PyRosetta-based without importing PyRosetta.
    Heuristic: losses declared in modules that import/use PyRosetta.
    """
    losses_dir = _repo_root() / "astrolabe" / "losses"
    if not losses_dir.exists():
        return set()

    out: set[str] = set()
    skip = {"__init__.py", "base.py", "utils.py"}
    for path in sorted(losses_dir.glob("*.py")):
        if path.name in skip:
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        if "pyrosetta" not in src and ".rosetta." not in src:
            continue
        tree = ast.parse(src, filename=str(path))
        lines = src.encode("utf-8").splitlines(keepends=True)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                fn = dec.func
                if not (isinstance(fn, ast.Attribute) and fn.attr == "register"):
                    continue
                if not (isinstance(fn.value, ast.Name) and fn.value.id == "loss_registry"):
                    continue
                loss_name = None
                for kw in dec.keywords:
                    if kw.arg == "name":
                        v = _ast_literal(kw.value)
                        if isinstance(v, str) and v.strip():
                            loss_name = v.strip()
                node_src = _source_segment(lines, node)
                arg_names = [a.arg for a in list(node.args.args) + list(node.args.kwonlyargs)]
                uses_pyrosetta = (
                    path.name in {"interaction.py", "ph_sensitive.py", "ph_core.py", "ph_binding_endpoint.py"}
                    or "pyrosetta_init" in arg_names
                    or "_ensure_pyrosetta" in node_src
                    or "_bindcraft_interface_field" in node_src
                    or "_sap_score_single" in node_src
                    or "_align_chain" in node_src
                    or "_chain_rmsd" in node_src
                    or "_bindcraft_binder_alone_score_single" in node_src
                    or "pyrosetta." in node_src
                    or "pr.rosetta" in node_src
                )
                if not uses_pyrosetta:
                    break
                out.add(loss_name or node.name)
                break
    return out


def _ast_literal(node: Any) -> Any:
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError, SyntaxError):
        return None


def resolve_required_command(key: str, command: str, config: Any, *, resolve: bool):
    """Resolve a deferred command in the environment where it will be checked."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    if not resolve or "${" not in command:
        return command
    try:
        command = OmegaConf.merge(config, {"_required_command": command})._required_command
    except OmegaConfBaseException:
        return command
    if key.endswith(".python_bin"):
        return opendde_python_path(command) or sys.executable
    if key.endswith(".datapipeline.jackhmmer_binary_path"):
        return command or "jackhmmer"
    if key.endswith(".wyman_python") and isinstance(command, str):
        return str(Path(command).expanduser().absolute()) if command.strip() else command
    if key.endswith(".tmscore_bin") and isinstance(command, str):
        return str(Path(command).expanduser().absolute())
    if key.endswith(".fpocket_path") and isinstance(command, str) and command.strip():
        return fpocket_command({"fpocket_path": command})
    return command


def _opendde_config_path(value: Any) -> str | None:
    if value is None:
        return None
    text = os.fspath(value).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    if "${" in text:
        return text
    return os.path.abspath(os.path.expandvars(os.path.expanduser(text)))


def task_requirements(task_cfg: Any, *, inspect_installation: bool = True) -> dict:
    from copy import deepcopy
    from astrolabe.initializers.config import normalize_construction_config
    task_cfg = deepcopy(task_cfg)
    normalize_construction_config(task_cfg)
    req_env_keys: set[str] = set()
    req_repo_files: set[str] = set()
    req_env_repo_files: set[tuple[str, str, str]] = set()
    req_imports: set[str] = set()
    required_commands: dict[str, str] = {}
    required_software: dict[str, list[str]] = {}
    attached_services: list[dict[str, str]] = []

    def require_software(name, scope):
        required_software.setdefault(name, []).append(scope)

    def _as_bool(value: Any, *, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off", "none", "null"}:
                return False
        return bool(value)

    # Always needed by `run.py` (used for logging control).
    req_imports.add("absl")
    # Native operation descriptors validate selected options before execution.
    req_imports.add("jsonschema")

    from astrolabe.configuration import selects_repeat_design
    if selects_repeat_design(task_cfg):
        from astrolabe.design.configured_repeat_design import uses_rosetta_transform

        req_imports.add("gemmi")
        require_software("gemmi", "repeat_design reads its input coordinate archive")
        task_cfg = {"enable_pyrosetta": uses_rosetta_transform(task_cfg)}

    enable_pyrosetta = bool(task_cfg.get("enable_pyrosetta", True)) if isinstance(task_cfg, dict) else True
    post_eval_hooks = (task_cfg.get("post_eval_hooks") or {}) if isinstance(task_cfg, dict) else {}
    binding_site_cfg = task_cfg.get("binding_site") if isinstance(task_cfg, dict) else None
    protenix_constraint_cfg = task_cfg.get("protenix_constraint") if isinstance(task_cfg, dict) else None
    dynamic_binding_site_cfg = (
        task_cfg.get("dynamic_binding_site_enabled") if isinstance(task_cfg, dict) else None
    )
    initializer_cfg = task_cfg.get("initializer") if isinstance(task_cfg, dict) else {}
    initializer_mode = (
        str((initializer_cfg or {}).get("generator") or "").strip().lower()
        if isinstance(initializer_cfg, dict)
        else ""
    )

    from astrolabe.startup_dependencies import dalphaball_required_by

    dalphaball_reasons = dalphaball_required_by(task_cfg)
    usage = analyze_runtime_usage(task_cfg)
    evaluator_terms_used = usage.evaluator_terms
    mutator_terms_used = usage.mutator_terms
    predocker_terms_used = usage.predocker_terms
    for alias, definition in usage.loss_terms.items():
        if definition.get("_type") != "ph_binding_endpoint" or definition.get("metric") != "wyman":
            continue
        scope = f"loss.loss_terms.{alias}.wyman_python"
        require_software("propka", scope)
        python = definition.get("wyman_python")
        if python in (None, PROPKA_PYTHON_REFERENCE):
            req_env_keys.add(PROPKA_PYTHON_KEY)
        elif isinstance(python, str) and python.strip():
            required_commands[scope] = (
                python if "${" in python else propka_python_path(python, check_executable=False)
            )
    tool_loss_types = TMSCORE_LOSSES | DIRECT_HOLE_LOSSES | DSSP_LOSSES | BINDCRAFT_DSSP_LOSSES | {
        "odesign_tmscore", "ananas_rmsd_raw", "ananas_rmsd_norm",
        "ph_core_network", "interface_shape_complementarity", "interface_hbond_count",
        "interface_polar_satisfaction", "short_range_interface_pair_energy",
    }
    loss_types = usage.loss_types | (
        usage.implicit_loss_names & (_pyrosetta_loss_types_from_source() | tool_loss_types)
    )
    evaluator_types_used = usage.evaluator_types
    mutator_types_used = usage.mutator_types
    predocker_types_used = usage.predocker_types
    predocker_implementations = set()
    for alias, conf in predocker_terms_used.items():
        implementation = predocker_implementation(str(conf.get("_type") or "").strip(), conf)
        predocker_implementations.add(implementation)
        if implementation == "all_alanine" or (
            implementation in AUTODOCK_METHODS and conf.get("all_alanine")
        ):
            req_imports.add("biotite")
            require_software("biotite", f"predocker.predocker_terms.{alias} (all_alanine)")
        if implementation == "ligand_fpocket_alignment":
            required_commands[f"predocker.predocker_terms.{alias}.fpocket_path"] = fpocket_command(conf)

    if initializer_mode in {"rfd3", "rfd-3"}:
        req_env_keys |= {
            "weight_path.rfd3",
            "rfd3.repo_path",
            "rfd3.ckpt_path",
            "subprocess_envs.rf3.python_bin",
        }

    # Evaluator requirements
    af3_defaults = (task_cfg.get("evaluator") or {}).get("alphafold3") or {}
    af3_terms_used = []
    for alias, conf in evaluator_terms_used.items():
        if str(conf.get("_type") or "").strip().lower() != "alphafold3":
            continue
        if conf.get("turboab", af3_defaults.get("turboab")) is not None:
            defaults = af3_defaults.get("datapipeline") or {}
            datapipeline = conf.get("datapipeline") or {}
            command = datapipeline.get("jackhmmer_binary_path", defaults.get("jackhmmer_binary_path"))
            required_commands[f"evaluator.evaluator_terms.{alias}.datapipeline.jackhmmer_binary_path"] = (
                command or "jackhmmer"
            )
        socket = af3_service_socket(conf.get("service_socket", af3_defaults.get("service_socket")))
        if socket is None:
            af3_terms_used.append(conf)
        else:
            attached_services.append({"alias": alias, "socket": str(socket)})
    af3_data_pipeline_used = any(
        _as_bool(conf.get("run_data_pipeline", af3_defaults.get("run_data_pipeline")), default=False)
        for conf in af3_terms_used
    )

    if af3_terms_used:
        selected_models = [conf.get("model_dir", af3_defaults.get("model_dir")) for conf in af3_terms_used]
        if any(not path or "weight_path.alphafold3" in str(path) for path in selected_models):
            req_env_keys.add("weight_path.alphafold3")
        if af3_data_pipeline_used:
            req_env_keys |= {
                "hmmer.jackhmmer",
                "hmmer.nhmmer",
                "hmmer.hmmalign",
                "hmmer.hmmsearch",
                "hmmer.hmmbuild",
            }
    if any(kind.lower() == "alphafold3" for kind in evaluator_types_used):
        # Attached AF3 still tokenizes input locally. Only model assets and
        # search executables belong exclusively to the remote service.
        # Validate the package Python will actually import, not a fresh vendor
        # checkout that can hide the container's already-built data files.
        spec = importlib.util.find_spec("alphafold3") if inspect_installation else None
        af3_root = (
            Path(next(iter(spec.submodule_search_locations)))
            if spec is not None and spec.submodule_search_locations
            else _repo_root() / "vendor" / "alphafold3" / "src" / "alphafold3"
        )
        for name in ("ccd.pickle", "chemical_component_sets.pickle"):
            req_repo_files.add(str(af3_root / "constants" / "converters" / name))
        # AlphaFold3 python deps (we install vendor/alphafold3 with --no-deps).
        # These imports are cheap and catch missing deps before a long run.
        req_imports |= {
            "jax",
            "jaxlib",
            "jax_triton",
            "haiku",
            "tree",
            "jaxtyping",
            "typeguard",
            "zstandard",
        }

    if any(t.lower() == "alphafold2" for t in evaluator_types_used):
        req_env_keys.add("weight_path.alphafold")
        # AF2 still imports TensorFlow in-process through the vendored stack.
        req_imports.add("tensorflow")

    rf3_defaults = (task_cfg.get("evaluator") or {}).get("rf3") or {}
    for term in evaluator_terms_used.values():
        if str(term.get("_type") or "").strip().lower() != "rf3":
            continue
        options = {**rf3_defaults, **term}
        for field, key in (
            ("repo_path", "rf3.repo_path"),
            ("ckpt_path", "rf3.ckpt_path"),
            ("python_bin", "subprocess_envs.rf3.python_bin"),
        ):
            ref = "${" + key + "}"
            if options.get(field, ref) == ref:
                req_env_keys.add(key)
                if field == "ckpt_path":
                    req_env_keys.add("weight_path.rf3")
    protenix_site_paths = {}
    if any(t.lower() == "protenix" for t in evaluator_types_used):
        defaults = (task_cfg.get("evaluator") or {}).get("protenix") or {}
        base_ref = "${weight_path.protenix}"
        for alias, term in evaluator_terms_used.items():
            if str(term.get("_type") or "").strip().lower() != "protenix":
                continue
            scope = f"evaluator.evaluator_terms.{alias}"
            options = {**defaults, **term}
            data = {**(defaults.get("data") or {}), **(term.get("data") or {})}
            for field in ("ccd_components_file", "ccd_components_rdkit_mol_file"):
                key = f"protenix.{field}"
                ref = "${" + key + "}"
                path = data.get(field, ref)
                if path == ref:
                    req_env_keys.add(key)
                elif path:
                    protenix_site_paths[f"{scope}.data.{field}"] = (path, None)
            if protenix_uses_constraint_checkpoint(
                options, binding_site=binding_site_cfg, constraint=protenix_constraint_cfg,
                dynamic_binding_site_enabled=dynamic_binding_site_cfg,
            ):
                req_env_keys.add(PROTENIX_CONSTRAINT_CHECKPOINT_KEY)
            else:
                checkpoint = options.get(
                    "load_checkpoint_path", None if options.get("load_checkpoint_dir") else base_ref,
                )
                if checkpoint in (base_ref, PROTENIX_CONSTRAINT_CHECKPOINT_REFERENCE):
                    req_env_keys.add(checkpoint[2:-1])
                elif checkpoint:
                    protenix_site_paths[f"{scope}.load_checkpoint_path"] = (checkpoint, None)
                elif directory := options.get("load_checkpoint_dir"):
                    model = options.get("model_name")
                    if not isinstance(model, str) or not model.strip():
                        model = "protenix-v2"
                    protenix_site_paths[f"{scope}.load_checkpoint_dir"] = (directory, f"{model}.pt")
                else:
                    protenix_site_paths[f"{scope}.load_checkpoint_path"] = (None, None)
            triangle_attention = str(options.get("triangle_attention") or "").lower()
            triangle_multiplicative = str(options.get("triangle_multiplicative") or "").lower()
            if _as_bool(options.get("use_deepspeed_evo_attention")) or triangle_attention == "deepspeed":
                req_env_keys.add("CUTLASS_PATH")
                req_imports.add("deepspeed")
            if triangle_attention == "cuequivariance" or triangle_multiplicative == "cuequivariance":
                req_imports.add("cuequivariance_torch")

    if any(t.lower() in {"mol1", "mol-1"} for t in evaluator_types_used):
        req_env_keys |= {"weight_path.mol1", "weight_path.mol1_constraint",
                         "subprocess_envs.mol1.repo_path", "subprocess_envs.mol1.python_bin"}
        mol1_defaults = (task_cfg.get("evaluator") or {}).get("mol1") or {}
        for term in evaluator_terms_used.values():
            if str(term.get("_type") or "").lower() in {"mol1", "mol-1"}:
                mode = term.get("model_name", mol1_defaults.get("model_name", "auto"))
                if mode != "mol-1-constraint":
                    req_env_keys.add("weight_path.mol1_base")
        # Dependencies belong to the selected external interpreter, not the host.

    if any(t.lower() == "boltz" for t in evaluator_types_used):
        req_env_keys.add("weight_path.boltz")
        req_imports |= {"boltz", "pytorch_lightning"}

    if any(t.lower() == "opendde" for t in evaluator_types_used):
        from astrolabe.provider_runtime import uses_opendde_served_runner

        opendde_defaults = (task_cfg.get("evaluator") or {}).get("opendde") or {}
        if not isinstance(opendde_defaults, dict):
            opendde_defaults = {}
        v1_served = uses_opendde_served_runner()
        root_key = "weight_path.opendde"
        for alias, conf in evaluator_terms_used.items():
            if str(conf.get("_type") or "").strip().lower() != "opendde":
                continue
            options = {**opendde_defaults, **conf}
            path = opendde_python_path(options.get("python_bin"))
            if path is not None:
                required_commands[f"evaluator.evaluator_terms.{alias}.python_bin"] = str(path)

            v2 = options.get("model_name") == "opendde_v2"
            if not v2 and not v1_served:
                req_env_keys.add("subprocess_envs.opendde.repo_path")
                if options.get("execution_mode") != "subprocess":
                    required_commands[f"evaluator.evaluator_terms.{alias}.git"] = "git"
            root = _opendde_config_path(options.get("opendde_root_dir"))
            site_root = root is None or root == "${weight_path.opendde}"
            if site_root:
                req_env_keys.add(root_key)
            label = "opendde_v2_checkpoint" if v2 else "opendde_checkpoint"
            checkpoint = _opendde_config_path(options.get("load_checkpoint_path"))
            if checkpoint is None:
                relative = "checkpoint/opendde_v2.pt" if v2 else "checkpoint/opendde.pt"
                if site_root:
                    req_env_repo_files.add((root_key, relative, label))
                else:
                    req_env_repo_files.add(("", str(Path(root) / relative), label))
            elif v2:
                req_env_repo_files.add(("", checkpoint, label))

            if _as_bool(options.get("use_template"), default=False):
                req_env_keys |= {"hmmer.hmmsearch", "hmmer.hmmbuild"}
            if _as_bool(options.get("use_rna_msa"), default=False):
                req_env_keys |= {"hmmer.nhmmer", "hmmer.hmmalign", "hmmer.hmmbuild"}

    if any(t.lower() == "chai1" for t in evaluator_types_used):
        req_imports.add("chai_lab")

    if any(t.lower() == "rosetta_crystal" for t in evaluator_types_used):
        req_imports.add("pyrosetta")

    # These backends own their explicit interpreter/assets in selected term
    # settings, checked by backend_startup, not in a synthetic global env block.
    if any(t.lower() == "bioemu2" for t in evaluator_types_used):
        req_repo_files.add("astrolabe/evaluators/wrappers/bioemu2_worker.py")
    if any(t.lower() == "generated_structure" for t in evaluator_types_used):
        req_repo_files.add("astrolabe/evaluators/generated_structure.py")
    if any(t.lower() == "rfd4" for t in mutator_types_used):
        req_repo_files |= {
            "astrolabe/mutators/wrappers/rfd4_worker.py",
            "astrolabe/mutators/wrappers/rfd4_unindexed_worker.py",
            "astrolabe/mutators/rfd4_reconstruction.py",
        }
        if any(_as_bool((conf.get("feedback") or {}).get("enabled"), default=False)
               for conf in mutator_terms_used.values()
               if str(conf.get("_type") or "").lower() == "rfd4"):
            req_imports.add("pyrosetta")
    if any(t.lower() == "vdm_ligand" for t in mutator_types_used):
        req_repo_files.add("astrolabe/mutators/vdm_ligand.py")
    if any(t.lower() == "vdm_pair" for t in mutator_types_used):
        req_repo_files.add("astrolabe/mutators/vdm_geometry.py")
    dynamicmpnn_defaults = (task_cfg.get("mutator") or {}).get("DynamicMPNN") or {}
    for alias, term in mutator_terms_used.items():
        if str(term.get("_type") or "").strip().lower() != "dynamicmpnn":
            continue
        factory = term.get("backend_factory", dynamicmpnn_defaults.get("backend_factory"))
        pinned = "astrolabe.mutators.wrappers.dynamicmpnn_multichain:create_backend"
        if factory in (pinned, pinned.replace(":", ".")):
            required_commands[f"mutator.mutator_terms.{alias}.git"] = "git"

    if any(t.lower() == "esmfold2" for t in evaluator_types_used):
        req_env_keys |= {
            "subprocess_envs.esmfold2.python_bin",
            "subprocess_envs.esmfold2.esm_repo_path",
            "subprocess_envs.esmfold2.transformers_repo_path",
        }
    if any(t.lower() == "esmfold" for t in evaluator_types_used):
        req_imports |= {"esm2", "torch"}

    if any(t.lower() == "rhofold" for t in evaluator_types_used):
        req_env_keys.add("rhofold.checkpoint")
        req_imports |= {"rhofold", "torch"}
        defaults = (task_cfg.get("evaluator") or {}).get("rhofold") or {}
        for alias, term in evaluator_terms_used.items():
            if str(term.get("_type") or "").lower() != "rhofold":
                continue
            relax_steps = term.get("relax_steps", defaults.get("relax_steps"))
            if isinstance(relax_steps, str) and "${" in relax_steps:
                continue  # Raw saved-config views only need the environment keys.
            if relax_steps is not None and int(relax_steps) > 0:
                require_software("openmm", f"evaluator.evaluator_terms.{alias}.relax_steps")
                req_imports.add("simtk.openmm.app")

    # Mutator requirements
    if any(
        t.lower()
        in {
            "mpnn",
            "ligandmpnn",
            "grouped_ligandmpnn",
            "proteinmpnn",
            "multistateproteinmpnn",
            "multistate_proteinmpnn",
            "faraparttiedmultitargetligandmpnn",
            "far_apart_tied_multitarget_ligandmpnn",
        }
        for t in mutator_types_used
    ):
        req_env_keys.add("weight_path.ligandmpnn")
        req_imports.add("prody")

    dplm_defaults = (task_cfg.get("mutator") or {}).get("DPLM") or {}
    dplm_options = [
        {**dplm_defaults, **term} for term in mutator_terms_used.values()
        if str(term.get("_type") or "").strip().lower() == "dplm"
    ]
    if initializer_mode == "dplm":
        from astrolabe.initializers.config import dplm_runner_configuration
        dplm_options.append(dplm_runner_configuration(task_cfg, resolve=False))
    for options in dplm_options:
        for field in ("python_bin", "repo_path"):
            key = f"subprocess_envs.dplm.{field}"
            ref = "${" + key + "}"
            if options.get(field, ref) == ref:
                req_env_keys.add(key)

    if any(t.lower() == "surfdesign" for t in mutator_types_used):
        req_env_keys |= {
            "weight_path.surfdesign",
            "subprocess_envs.surfdesign.python_bin",
            "subprocess_envs.surfdesign.repo_path",
        }
        req_env_repo_files.add(
            ("weight_path.surfdesign", ".hydra/config.yaml", "surfdesign_config")
        )
        surfdesign_cfg = (task_cfg.get("mutator") or {}).get("SurfDesign") or {}
        checkpoint = next(
            (
                conf.get("checkpoint")
                for conf in mutator_terms_used.values()
                if str(conf.get("_type") or "").strip().lower() == "surfdesign"
                and conf.get("checkpoint")
            ),
            None,
        ) or (
            surfdesign_cfg.get("checkpoint", "best.ckpt")
            if isinstance(surfdesign_cfg, dict)
            else "best.ckpt"
        )
        req_env_repo_files.add(
            (
                "weight_path.surfdesign",
                f"checkpoints/{checkpoint}",
                "surfdesign_checkpoint",
            )
        )

    if any(t.lower() == "surfpro" for t in mutator_types_used):
        req_env_keys |= {
            "weight_path.surfpro",
            "subprocess_envs.surfpro.python_bin",
            "subprocess_envs.surfpro.repo_path",
            "subprocess_envs.surfpro.msms_bin",
            "subprocess_envs.surfpro.pdb_to_xyzrn_bin",
        }
        req_repo_files.add("vendor/sru/sru/__init__.py")
        req_repo_files.add(
            "vendor/protein_sequence_models/sequence_models/structure.py"
        )
        req_env_repo_files.add(
            (
                "subprocess_envs.surfpro.repo_path",
                "fairseq/models/surface_protein_model.py",
                "surfpro_source",
            )
        )
        surfpro_cfg = (task_cfg.get("mutator") or {}).get("SurfPro") or {}
        checkpoint = next(
            (
                conf.get("checkpoint")
                for conf in mutator_terms_used.values()
                if str(conf.get("_type") or "").strip().lower() == "surfpro"
                and conf.get("checkpoint")
            ),
            None,
        ) or (
            surfpro_cfg.get("checkpoint", "checkpoint_best.pt")
            if isinstance(surfpro_cfg, dict)
            else "checkpoint_best.pt"
        )
        checkpoint_path = Path(str(checkpoint))
        if not checkpoint_path.is_absolute():
            req_env_repo_files.add(
                (
                    "weight_path.surfpro",
                    str(checkpoint_path),
                    "surfpro_checkpoint",
                )
            )

    proton_defaults = (
        (task_cfg.get("mutator") or {}).get("ProtonPottsMPNN") or {}
        if isinstance(task_cfg, dict) else {}
    )
    shared_proton_scopes = [
        f"mutator.mutator_terms.{alias} via mutator.ProtonPottsMPNN.runtime_key"
        for alias, term in mutator_terms_used.items()
        if str(term.get("_type") or "").lower() == "vdm_pair" and proton_defaults.get("runtime_key")
    ]
    release_terms = {
        alias: term for alias, term in usage.loss_terms.items()
        if term.get("_type") == "ph_core_network" and str(term.get("metric") or "").strip().lower() == "release"
    }
    for scope in shared_proton_scopes:
        require_software("proton_pottsmpnn", scope)
    for alias in release_terms:
        require_software("proton_pottsmpnn", f"loss.loss_terms.{alias} (metric: release)")
    from astrolabe.rna_secondary_backends import RNA_SECONDARY_MODULES, selected_rna_secondary_backends

    for alias, backend in selected_rna_secondary_backends(usage.loss_terms):
        require_software(backend, f"loss.loss_terms.{alias}")
        req_imports.add(RNA_SECONDARY_MODULES[backend])
    proton_used = bool(shared_proton_scopes or any(
        t.lower() in {"proton_pottsmpnn", "proton-pottsmpnn", "vdm_proton"} for t in mutator_types_used
    ))
    if proton_used:
        req_env_keys |= {
            "weight_path.proton_pottsmpnn",
            "subprocess_envs.proton_pottsmpnn.python_bin",
            "subprocess_envs.proton_pottsmpnn.repo_path",
            "subprocess_envs.proton_pottsmpnn.hbplus_bin",
        }
        req_env_repo_files.add(
            (
                "subprocess_envs.proton_pottsmpnn.repo_path",
                "foundry/models/mpnn/src/mpnn/inference_engines/potts_mpnn_ph.py",
                "proton_pottsmpnn_source",
            )
        )

    if any(t.lower() == "nampnn" for t in mutator_types_used):
        req_env_keys |= {"subprocess_envs.nampnn.python_bin", "subprocess_envs.nampnn.repo_path"}
        mutator_cfg = task_cfg.get("mutator") if isinstance(task_cfg, dict) else {}
        nampnn_cfg = (mutator_cfg or {}).get("NAMPNN") if isinstance(mutator_cfg, dict) else {}
        checkpoint = None
        if isinstance(nampnn_cfg, dict):
            checkpoint = nampnn_cfg.get("checkpoint")
        checkpoint_path = str(checkpoint or "models/design_model/s_19137.pt")
        req_env_repo_files.add(
            (
                "subprocess_envs.nampnn.repo_path",
                checkpoint_path,
                "nampnn_checkpoint",
            )
        )

    if any(t.lower() == "carbondesign" for t in mutator_types_used):
        req_env_keys |= {
            "carbondesign.repo_path",
            "carbondesign.model_ckpt",
            "carbondesign.model_config",
            "carbondesign.model_features",
        }

    if any(t.lower() == "esm3" for t in mutator_types_used):
        # Vendored ESM3 pulls weights via huggingface_hub (import-time dependency).
        req_imports |= {
            "huggingface_hub",
            "zstd",
            "transformers",
            "tenacity",
            "cloudpathlib",
            "msgpack_numpy",
        }

    # Predocker requirements
    if "autodock_gpu" in predocker_implementations:
        req_env_keys |= {
            "obabel_path",
            "autodock.autodock_gpu_path",
            "autodock.autogrid4_path",
            "autodock.mk_prepare_receptor",
            "autodock.mk_prepare_ligand",
            "subprocess_envs.meeko.python_bin",
        }

    if "autodock_vina" in predocker_implementations:
        req_env_keys |= {
            "obabel_path",
            "autodock.vina_path",
            "autodock.mk_prepare_ligand",
            "subprocess_envs.meeko.python_bin",
        }

    if predocker_implementations & {"ligand_centroid_alignment", "ligand_fpocket_alignment"}:
        req_env_keys.add("obabel_path")
    if predocker_implementations & (AUTODOCK_METHODS | {
        "ligand_centroid_alignment", "ligand_fpocket_alignment",
    }):
        # All four implementations import the same AutoDock module.
        req_imports.add("prody")

    if "haddock3" in predocker_implementations:
        req_env_keys.add("subprocess_envs.haddock3.haddock3_bin")

    if "symmetry_canonicalizer" in predocker_implementations:
        symmetry_terms = [
            conf for conf in predocker_terms_used.values()
            if isinstance(conf, dict) and str(conf.get("_type") or "").lower() == "symmetry_canonicalizer"
        ]
        if any(str(conf.get("backend") or "").lower() == "rpxdock" for conf in symmetry_terms):
            req_env_keys |= {
                "subprocess_envs.rpxdock.python_bin",
                "subprocess_envs.rpxdock.repo_path",
                "subprocess_envs.rpxdock.willutil_repo_path",
            }

    # Loss requirements (external tools)
    reference_selection = task_cfg.get("reference_selection") or {}
    if reference_selection and reference_selection.get("hotspot_gate", {}).get("enabled", False):
        req_imports.add("pyrosetta")
    if (reference_selection and reference_selection.get("reference_tmscore", {}).get("enabled", True)) or loss_types & TMSCORE_LOSSES or any(
        isinstance(stage, dict) and stage.get("transition_consistency_gate") is not None
        for stage in (task_cfg.get("stages") or {}).values()
    ):
        req_env_keys.add("usalign_path")
    if loss_types & DSSP_LOSSES:
        req_env_keys.add("dssp_path")
    for kind in sorted(loss_types & BINDCRAFT_DSSP_LOSSES):
        require_software("dssp", f"loss.{kind} uses mkdssp or dssp")
    if loss_types & BINDCRAFT_DSSP_LOSSES:
        required_commands["loss.bindcraft_dssp"] = (
            "dssp" if inspect_installation and not shutil.which("mkdssp") and shutil.which("dssp")
            else "mkdssp"
        )
    if "odesign_tmscore" in loss_types:
        for alias, definition in usage.loss_terms.items():
            if definition.get("_type") != "odesign_tmscore":
                continue
            scope = f"loss.loss_terms.{alias}"
            require_software("odesign-tmscore", scope)
            command = definition.get("tmscore_bin")
            if isinstance(command, str) and command.strip():
                required_commands[f"{scope}.tmscore_bin"] = (
                    command if "${" in command else str(Path(command).expanduser().absolute())
                )
            elif not inspect_installation or not odesign_tmscore_cache().exists():
                required_commands[f"{scope}.tmscore_cpp.compiler"] = "g++"
    if loss_types & {"ananas_rmsd_raw", "ananas_rmsd_norm"}:
        req_env_keys.add("ananas_path")

    # PyRosetta requirement inference
    pyro_losses = _pyrosetta_loss_types_from_source() | {
        "interface_shape_complementarity", "interface_hbond_count",
        "interface_polar_satisfaction", "short_range_interface_pair_energy",
    }
    needs_pyrosetta = any(t in pyro_losses for t in loss_types)
    for conf in mutator_terms_used.values():
        if str(conf.get("_type") or "").lower() in {"proton_pottsmpnn", "proton-pottsmpnn", "vdm_proton"}:
            if any(_as_bool(conf.get(flag, proton_defaults.get(flag)), default=False)
                   for flag in ("preserve_disulfides", "protect_gly_pro")):
                needs_pyrosetta = True
            network_proposal = conf.get("network_proposal", proton_defaults.get("network_proposal")) or {}
            if isinstance(network_proposal, dict) and _as_bool(network_proposal.get("enabled"), default=False):
                needs_pyrosetta = True
    if isinstance(post_eval_hooks, dict):
        rosetta_hook = post_eval_hooks.get("rosetta_minimize") or post_eval_hooks.get("rosetta_repack")
        if isinstance(rosetta_hook, dict) and bool(rosetta_hook.get("enabled", False)):
            needs_pyrosetta = True
    from astrolabe.selectors.requirements import selected_selector_backends, selector_import_reasons

    pyrosetta_required_without_selectors = bool(
        needs_pyrosetta or dalphaball_reasons or enable_pyrosetta or "pyrosetta" in req_imports
    )
    selector_backends = selected_selector_backends(task_cfg, task_cfg)
    req_imports.update(selector_import_reasons(selector_backends))

    if pyrosetta_required_without_selectors or "pyrosetta" in req_imports:
        req_imports.add("pyrosetta")
        types = task_cfg.get("types") or {}
        if (isinstance(types, dict) and any(str(kind).lower() in {"s", "smiles", "c", "ccd"}
                                           for kind in types.values())
                or task_cfg.get("nonstandard_residues")):
            req_env_keys.add("molfile_to_params")

    env_key_reasons: dict[str, str] = {}

    def _note_env(keys: Iterable[str], reason: str) -> None:
        for key in keys:
            if key in req_env_keys and key not in env_key_reasons:
                env_key_reasons[key] = reason

    if PROPKA_PYTHON_KEY in req_env_keys:
        _note_env([PROPKA_PYTHON_KEY], "isolated PROPKA 3.5.1 interpreter for Wyman endpoint scoring")

    if any(t.lower() == "alphafold3" for t in evaluator_types_used):
        _note_env(["weight_path.alphafold3"], "required by Alphafold3 evaluator")
        if af3_data_pipeline_used:
            _note_env(
                [
                    "hmmer.jackhmmer",
                    "hmmer.nhmmer",
                    "hmmer.hmmalign",
                    "hmmer.hmmsearch",
                    "hmmer.hmmbuild",
                ],
                "required by explicit Alphafold3 MSA/data pipeline",
            )
    if any(t.lower() == "alphafold2" for t in evaluator_types_used):
        _note_env(["weight_path.alphafold"], "required by Alphafold2 evaluator")
    if any(t.lower() == "rf3" for t in evaluator_types_used):
        _note_env(
            ["weight_path.rf3", "rf3.repo_path", "rf3.ckpt_path", "subprocess_envs.rf3.python_bin"],
            "required by the selected Foundry RF3 evaluator",
        )
    if any(t.lower() == "protenix" for t in evaluator_types_used):
        _note_env(["weight_path.protenix"], "required by Protenix evaluator checkpoint")
        _note_env(
            ["weight_path.protenix_constraint"],
            "required by Protenix binding-site/constraint guidance checkpoint",
        )
        _note_env(
            ["protenix.ccd_components_file", "protenix.ccd_components_rdkit_mol_file"],
            "required by Protenix chemical component lookup",
        )
        _note_env(["CUTLASS_PATH"], "required by Protenix DeepSpeed Evoformer attention")
    if any(t.lower() == "boltz" for t in evaluator_types_used):
        _note_env(["weight_path.boltz"], "required by Boltz evaluator cache/models")
    if any(t.lower() == "esmfold2" for t in evaluator_types_used):
        _note_env(
            ["subprocess_envs.esmfold2.python_bin"],
            "required by Biohub ESMFold2 subprocess runtime",
        )
        _note_env(
            [
                "subprocess_envs.esmfold2.esm_repo_path",
                "subprocess_envs.esmfold2.transformers_repo_path",
            ],
            "required by vendored Biohub ESMFold2 source",
        )
    if any(t.lower() in {"mol1", "mol-1"} for t in evaluator_types_used):
        _note_env(["weight_path.mol1", "weight_path.mol1_base", "weight_path.mol1_constraint"],
                  "Mol-1 local references and switchable base/Constraint weights (Constraint-only needs no base)")
        _note_env(["subprocess_envs.mol1.repo_path", "subprocess_envs.mol1.python_bin"], "pinned Mol-1 native child source and interpreter")
    if any(t.lower() == "opendde" for t in evaluator_types_used):
        _note_env(["weight_path.opendde"], "required by OpenDDE OPENDDE_ROOT_DIR assets")
        if "subprocess_envs.opendde.repo_path" in req_env_keys:
            _note_env(
                ["subprocess_envs.opendde.repo_path"],
                "required by the native OpenDDE runner",
            )
        _note_env(
            ["hmmer.hmmsearch", "hmmer.hmmbuild"],
            "required by OpenDDE template preprocessing",
        )
        _note_env(
            ["hmmer.nhmmer", "hmmer.hmmalign"],
            "required by OpenDDE RNA MSA preprocessing",
        )
    if any(t.lower() == "rhofold" for t in evaluator_types_used):
        _note_env(["rhofold.checkpoint"], "required by RhoFold evaluator")
    if initializer_mode in {"rfd3", "rfd-3"}:
        _note_env(
            [
                "rfd3.repo_path",
                "rfd3.ckpt_path",
                "weight_path.rfd3",
                "subprocess_envs.rf3.python_bin",
            ],
            "required by RFD3 initializer subprocess",
        )
    if any(
        t.lower() in {"mpnn", "ligandmpnn", "grouped_ligandmpnn"}
        for t in mutator_types_used
    ):
        _note_env(["weight_path.ligandmpnn"], "required by MPNN mutator checkpoints")
    if any(t.lower() == "dplm" for t in mutator_types_used):
        _note_env(
            ["subprocess_envs.dplm.python_bin", "subprocess_envs.dplm.repo_path"],
            "required by DPLM mutator subprocess",
        )
    if any(t.lower() == "surfdesign" for t in mutator_types_used):
        _note_env(
            [
                "weight_path.surfdesign",
                "subprocess_envs.surfdesign.python_bin",
                "subprocess_envs.surfdesign.repo_path",
            ],
            "required by SurfDesign persistent mutator",
        )
    if any(t.lower() == "surfpro" for t in mutator_types_used):
        _note_env(
            [
                "weight_path.surfpro",
                "subprocess_envs.surfpro.python_bin",
                "subprocess_envs.surfpro.repo_path",
                "subprocess_envs.surfpro.msms_bin",
                "subprocess_envs.surfpro.pdb_to_xyzrn_bin",
            ],
            "required by SurfPro persistent mutator and MSMS preprocessing",
        )
    if proton_used:
        _note_env(
            [
                "weight_path.proton_pottsmpnn",
                "subprocess_envs.proton_pottsmpnn.python_bin",
                "subprocess_envs.proton_pottsmpnn.repo_path",
                "subprocess_envs.proton_pottsmpnn.hbplus_bin",
            ],
            "required by Proton-PottsMPNN persistent mutator and v6 HBPLUS featurisation",
        )
    if any(t.lower() == "nampnn" for t in mutator_types_used):
        _note_env(
            ["subprocess_envs.nampnn.python_bin", "subprocess_envs.nampnn.repo_path"],
            "required by NAMPNN mutator subprocess",
        )
    if any(t.lower() == "carbondesign" for t in mutator_types_used):
        _note_env(
            [
                "carbondesign.repo_path",
                "carbondesign.model_ckpt",
                "carbondesign.model_config",
                "carbondesign.model_features",
            ],
            "required by CarbonDesign mutator",
        )
    if "autodock_gpu" in predocker_implementations:
        _note_env(
            [
                "obabel_path",
                "autodock.autodock_gpu_path",
                "autodock.autogrid4_path",
                "autodock.mk_prepare_receptor",
                "autodock.mk_prepare_ligand",
                "subprocess_envs.meeko.python_bin",
            ],
            "required by AutoDock-GPU predocker",
        )
    if "autodock_vina" in predocker_implementations:
        _note_env(
            [
                "obabel_path",
                "autodock.vina_path",
                "autodock.mk_prepare_ligand",
                "subprocess_envs.meeko.python_bin",
            ],
            "required by AutoDock Vina predocker",
        )
    if predocker_implementations & {"ligand_centroid_alignment", "ligand_fpocket_alignment"}:
        _note_env(["obabel_path"], "required by ligand centroid/fpocket placement")
    if "haddock3" in predocker_implementations:
        _note_env(
            ["subprocess_envs.haddock3.haddock3_bin"],
            "required by HADDOCK3 nucleic-acid predocker",
        )
    if any(t.lower() == "symmetry_canonicalizer" for t in predocker_types_used):
        _note_env(
            [
                "subprocess_envs.rpxdock.python_bin",
                "subprocess_envs.rpxdock.repo_path",
                "subprocess_envs.rpxdock.willutil_repo_path",
            ],
            "required by symmetry_canonicalizer rpxdock backend",
        )
    if "usalign_path" in req_env_keys:
        reason = "required by TM-score style loss terms" if loss_types & TMSCORE_LOSSES else (
            "required by transition_consistency_gate"
        )
        _note_env(["usalign_path"], reason)
    if loss_types & DSSP_LOSSES:
        _note_env(["dssp_path"], "required by DSSP-based loss terms")
    if loss_types & {"ananas_rmsd_raw", "ananas_rmsd_norm"}:
        _note_env(["ananas_path"], "required by AnAnaS symmetry RMSD loss terms")

    return {
        "enable_pyrosetta": enable_pyrosetta,
        "pyrosetta_required_without_selectors": pyrosetta_required_without_selectors,
        "evaluator_types": sorted([t for t in evaluator_types_used if t]),
        "mutator_types": sorted([t for t in mutator_types_used if t]),
        "predocker_types": sorted([t for t in predocker_types_used if t]),
        "loss_types": sorted([t for t in loss_types if t]),
        "env_key_reasons": env_key_reasons,
        "required_env_keys": sorted(req_env_keys),
        "protenix_site_paths": protenix_site_paths,
        "required_commands": required_commands,
        "required_software": required_software,
        "attached_services": attached_services,
        "required_env_repo_files": [
            {
                "base_env_key": base_env_key,
                "path": path,
                "label": label,
            }
            for base_env_key, path, label in sorted(req_env_repo_files)
        ],
        "required_repo_files": sorted(req_repo_files),
        "required_imports": sorted(req_imports),
        "required_hole_assets": direct_hole_requirements(
            task_cfg, usage.loss_terms, usage.implicit_loss_names,
        ),
        "selector_backends": selector_backends,
        "required_dalphaball": list(dalphaball_reasons),
    }

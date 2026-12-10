"""Map selected trajectory components to installation owners without loading models."""
from __future__ import annotations

import os
from pathlib import Path
import re

from astrolabe.evaluators.af3_turboab_assets import DATABASE_ENV
from astrolabe.evaluators.backend_catalog import BACKENDS, get_backend, normalize_initializer_mode
from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY
from astrolabe.config.predocker_config import predocker_implementation
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.runtime.runtime_usage import (
    _used_evaluator_aliases, analyze_runtime_usage, selected_mutator_aliases,
)
from astrolabe.config.software_catalog import SOFTWARE, resolve_software, selected_host_envs, selected_submodules

# Build features with concrete recipes. Names absent here either use a host
# environment, explicit site resources, or source/checkpoints already in-tree.
IMAGE_SOFTWARE = frozenset({
    "alphafold3", "alphafold2", "protenix", "rhofold", "chai1", "boltz",
    "esm2-runtime", "esm2", "esmif", "esmfold", "esm3", "ligandmpnn", "nampnn",
    "dssp", "openbabel", "autodock-vina", "meeko", "hmmer", "usalign",
    "pyrosetta", "ananas", "rosetta", "gemmi", "biotite",
    "anarcii", "abnumber", "prody", "kalign", "cxx", "viennarna", "openmm",
})
LICENSED_IMAGE_SOFTWARE = frozenset({"pyrosetta", "ananas", "rosetta"})
# Software aliases are case-insensitive just as the owning model factories are.
_MODEL_SOFTWARE = {
    (backend.component, alias.lower()): backend.software
    for backend in BACKENDS
    if backend.component in {"evaluator", "mutator"}
    for alias in (backend.name, *backend.aliases)
}
_PROCESSOR_SOFTWARE = {
    alias: backend.software
    for backend in BACKENDS
    if backend.component == "processor"
    for alias in backend.aliases
}
_OPENDDE_SEARCH_FILES = {
    "use_template": {
        "seqres_database_path": "pdb_seqres_2022_09_28.fasta",
    },
    "use_rna_msa": {
        "ntrna_database_path": "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta",
        "rfam_database_path": "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta",
        "rna_central_database_path": "rnacentral_active_seq_id_90_cov_80_linclust.fasta",
    },
}


def _absolute_site_path(value):
    if isinstance(value, str) and value.strip() and "${" not in value and value != "???":
        return str(Path(os.path.expandvars(value)).expanduser().absolute())
    return value


def selected_environment_paths(cfg, keys):
    """Resolve only environment values used by this task, leaving missing paths visible."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    paths = {}
    for key in keys:
        try:
            value = OmegaConf.select(cfg, key)
        except OmegaConfBaseException:
            value = None
        paths[key] = _absolute_site_path(value) if isinstance(value, str) else None
    return paths


def _uses_runner_env(expression, variable):
    return isinstance(expression, str) and re.fullmatch(
        rf"\$\{{oc\.env:{variable}(?:,[^{{}}]*)?\}}", expression,
    ) is not None


def selected_configuration(cfg, *, runner_commands: dict[str, str] | None = None):
    """Select software and optionally retain command references rebound by the installer."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    from astrolabe.config.component_config import merge_component_config
    from astrolabe.config.mutator_config import MUTATOR_DEFAULTS
    from astrolabe.config.predocker_config import merge_predocker_config

    def planning_value(options, field):
        try:
            return options[field]
        except OmegaConfBaseException:
            return OmegaConf.to_container(options, resolve=False)[field]

    def protenix_path(options, field, reference):
        value = planning_value(options, field)
        return reference if value == "???" else value

    from astrolabe.config.run_config_lifecycle import resolve_construction_config
    resolve_construction_config(cfg)
    raw = OmegaConf.to_container(cfg, resolve=False)
    from astrolabe.config.configuration import selects_repeat_design
    if selects_repeat_design(raw):
        # These are typed coordinate operations, not ordinary trajectory models.
        return {key: raw[key] for key in ("stages", "components")}
    hook = (raw.get("pre_eval_hooks") or {}).get("af3_antibody_msa_cache")
    if isinstance(hook, dict):
        options = cfg.pre_eval_hooks.af3_antibody_msa_cache
        hook["enabled"] = planning_value(options, "enabled") if "enabled" in options else False
        if hook["enabled"] and hook.get("data_pipeline_command"):
            for field in ("af3_turboab_db_dir", "custom_msa_db_dir", "af3_turboab_db_subset"):
                if field in hook:
                    value = planning_value(options, field)
                    hook[field] = None if _uses_runner_env(value, DATABASE_ENV) else value
    site_envs = raw.get("subprocess_envs")
    site_opendde = site_envs.get("opendde") if isinstance(site_envs, dict) else None

    def command_value(options, family, alias, field):
        if runner_commands is not None:
            expression = OmegaConf.to_container(options, resolve=False)[field]
            # These site controls are rebound by the generated runner. Keep
            # literal and task-local commands at their effective values.
            if family == "predocker":
                rebound = expression == "${oc.env:GH_FPOCKET,fpocket}"
            else:
                rebound = _uses_runner_env(expression, "GH_OPENDDE_PYTHON") or (
                    expression == "${subprocess_envs.opendde.python_bin}"
                    and isinstance(site_opendde, dict)
                    and _uses_runner_env(site_opendde.get("python_bin"), "GH_OPENDDE_PYTHON")
                )
            if rebound:
                runner_commands[f"{family}.{family}_terms.{alias}.{field}"] = expression
        return planning_value(options, field)

    initializer = raw.get("initializer")
    if isinstance(initializer, dict):
        for field in ("kind", "generator", "mutator", "dplm_alias"):
            if field in initializer:
                initializer[field] = cfg.initializer[field]
    # Preserve unresolved site settings while resolving the switches that
    # actually select a native provider (a literal interpolation is truthy).
    def project_option(path):
        node, output = cfg, raw
        for key in path[:-1]:
            node = node.get(key)
            if not OmegaConf.is_dict(node):
                return
            if not isinstance(output.get(key), dict):
                output[key] = OmegaConf.to_container(node, resolve=False)
            output = output[key]
        if path[-1] in node:
            output[path[-1]] = node[path[-1]]

    for section, name in (("post_eval_hooks", "rosetta_minimize"), ("post_eval_hooks", "rosetta_repack"),
                          ("reference_selection", "hotspot_gate")):
        project_option((section, name, "enabled"))
    project_option(("per_residue_scores", "enabled"))
    if (raw.get("per_residue_scores") or {}).get("enabled"):
        for alias in cfg.per_residue_scores.get("terms") or {}:
            project_option(("per_residue_scores", "terms", alias, "_type"))
    if "enable_pyrosetta" in raw:
        raw["enable_pyrosetta"] = cfg.enable_pyrosetta
    if "dynamic_binding_site_enabled" in raw:
        raw["dynamic_binding_site_enabled"] = cfg.dynamic_binding_site_enabled
    expressions = (raw.get("loss") or {}).get("expression_terms")
    if isinstance(expressions, dict):
        for name in expressions:
            expressions[name] = planning_value(cfg.loss.expression_terms, name)
    for stage, options in (raw.get("stages") or {}).items():
        if not isinstance(options, dict):
            continue
        node = cfg.stages[stage]
        for field in (
            "evaluator", "mutators", "active_loss_terms", "transition_consistency_gate",
            "weighted_score_expression", "acceptance_threshold", "acceptance_gate",
            "early_stopping", "prefix_early_stopping", "_entrance",
        ):
            if field in options:
                value = node[field]
                if field == "transition_consistency_gate" and isinstance(options[field], dict):
                    options[field]["evaluator"] = value.get("evaluator")
                else:
                    options[field] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
    for family in ("evaluator", "mutator", "predocker", "loss"):
        section = raw.get(family) or {}
        terms_key = f"{family}_terms"
        field_selection = {
            "mutator": ("_type", "predocker"),
            "evaluator": ("_type",),
            "predocker": ("_type", "method", "backend"),
            "loss": ("_type", "backend"),
        }[family]
        # Resolve aliases/dispatch only for relevant terms. Inactive term
        # definitions can refer to site data that is not installed.
        if family == "evaluator":
            aliases = _used_evaluator_aliases(raw)
        elif family == "mutator":
            aliases = selected_mutator_aliases(raw)
        elif family == "predocker":
            aliases = analyze_runtime_usage(raw).used_predocker_aliases
        else:
            aliases = list(analyze_runtime_usage(raw).loss_terms)
        terms = section.get(terms_key) or {}
        if not raw.get("stages") and family == "evaluator":
            aliases = section.get("enabled_aliases", list(terms))
        for alias in aliases:
            if alias not in terms or terms[alias] is None:
                raise ValueError(f"{family}.{terms_key}.{alias}: selected alias has no definition")
            term = cfg[family][terms_key][alias]
            for field in field_selection:
                if field in term:
                    value = term[field]
                    terms[alias][field] = (
                        OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
                    )
            kind = str(terms[alias].get("_type") or "")
            if family == "loss" and kind == "ph_binding_endpoint" and "metric" in term:
                terms[alias]["metric"] = term.metric
            if family == "evaluator":
                key = "mol1" if kind.lower() == "mol-1" else kind.lower()
                merged = merge_component_config(cfg[family], (key,), term, resolve=False)
                fields = ["run_data_pipeline", "use_template", "use_rna_msa", "service_socket"]
                if key == "dummy":
                    fields.append("write_structure")
                if key == "rhofold":
                    fields.append("relax_steps")
                if key == "protenix":
                    fields.extend(("use_constraints", "dynamic_binding_site", "model_name"))
                    raw_options = OmegaConf.to_container(merged, resolve=False)
                    for field in ("load_checkpoint_path", "load_checkpoint_dir"):
                        reference = raw_options.get(field)
                        if field in raw_options and reference not in (
                            "${weight_path.protenix}", "${weight_path.protenix_constraint}",
                        ):
                            terms[alias][field] = protenix_path(merged, field, reference)
                    data = merged.get("data")
                    if OmegaConf.is_dict(data):
                        raw_data = OmegaConf.to_container(data, resolve=False)
                        for field in ("ccd_components_file", "ccd_components_rdkit_mol_file"):
                            if field in raw_data and raw_data[field] != "${protenix." + field + "}":
                                raw_data[field] = protenix_path(data, field, raw_data[field])
                        terms[alias]["data"] = raw_data
                if key == "opendde":
                    if "python_bin" in merged:
                        terms[alias]["python_bin"] = command_value(merged, family, alias, "python_bin")
                    fields.extend(("model_name", "load_checkpoint_path", "kalign_binary_path"))
                    for search_files in _OPENDDE_SEARCH_FILES.values():
                        fields.extend(search_files)
                    # Preserve the site's root as an environment requirement,
                    # but resolve an explicitly configured per-term root.
                    if "opendde_root_dir" in merged:
                        root = OmegaConf.to_container(merged, resolve=False)["opendde_root_dir"]
                        site_root = (raw.get("weight_path") or {}).get("opendde")
                        terms[alias]["opendde_root_dir"] = (
                            root if root == "${weight_path.opendde}" and (
                                not isinstance(site_root, str) or "${" in site_root
                            )
                            else planning_value(merged, "opendde_root_dir")
                        )
                for field in fields:
                    if field in merged:
                        terms[alias][field] = planning_value(merged, field)
                if key == "alphafold3" and "model_dir" in merged:
                    terms[alias]["model_dir"] = OmegaConf.to_container(
                        merged, resolve=False,
                    )["model_dir"]
                if key == "alphafold3" and "turboab" in merged:
                    turboab = planning_value(merged, "turboab")
                    terms[alias]["turboab"] = (
                        OmegaConf.to_container(turboab, resolve=True) if OmegaConf.is_config(turboab) else turboab
                    )
                    if turboab is None:
                        continue
                    datapipeline = merged.get("datapipeline")
                    if OmegaConf.is_dict(datapipeline):
                        for field in ("turboab_db_dir", "jackhmmer_binary_path"):
                            if field in datapipeline:
                                terms[alias].setdefault("datapipeline", {})[field] = planning_value(datapipeline, field)
                        expression = OmegaConf.to_container(datapipeline, resolve=False).get("jackhmmer_binary_path")
                        if runner_commands is not None and expression == "${hmmer.jackhmmer}":
                            runner_commands[
                                f"evaluator.evaluator_terms.{alias}.datapipeline.jackhmmer_binary_path"
                            ] = expression
            elif family == "mutator":
                merged = merge_component_config(cfg[family], MUTATOR_DEFAULTS.get(kind.lower(), ()), term, resolve=False)
                fields = ["predocker", "runtime_key"]
                if kind.lower() in {"proton_pottsmpnn", "proton-pottsmpnn", "vdm_proton"}:
                    fields.extend(("preserve_disulfides", "protect_gly_pro"))
                for field in ("feedback", "network_proposal"):
                    options = merged.get(field)
                    if OmegaConf.is_dict(options) and "enabled" in options:
                        raw_options = OmegaConf.to_container(options, resolve=False)
                        terms[alias][field] = {**raw_options, "enabled": options.enabled}
                for field in fields:
                    if field in merged:
                        value = merged[field]
                        terms[alias][field] = (
                            OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
                        )
            elif family == "predocker":
                merged = merge_predocker_config(cfg[family], term, resolve=False)
                if "backend" in merged:
                    terms[alias]["backend"] = merged.backend
                if "fpocket_path" in merged and predocker_implementation(kind, terms[alias]) == "ligand_fpocket_alignment":
                    terms[alias]["fpocket_path"] = command_value(merged, family, alias, "fpocket_path")
    return raw


def describe_software(roots):
    """Resolve shared dependencies and retain every reason for installing them."""
    required = {name: list(reasons) for name, reasons in roots.items()}
    selected = resolve_software(roots)
    for name in selected:
        for dependency in SOFTWARE[name].requires:
            required.setdefault(dependency, []).append(f"software.{name}")
    return {
        "software": list(selected),
        "software_roots": list(roots),
        "components": {
            name: {
                "required_by": required[name],
                "install": (
                    "container" if name in IMAGE_SOFTWARE else
                    "host-environment" if SOFTWARE[name].host_envs else "site"
                ),
                "recipe": SOFTWARE[name].asset_source,
                "asset_policy": SOFTWARE[name].asset_policy,
                "license_id": SOFTWARE[name].license_id,
                "requires": list(SOFTWARE[name].requires),
                "host_envs": list(SOFTWARE[name].host_envs),
                "sources": list(SOFTWARE[name].asset_urls),
            }
            for name in selected
        },
        "host_envs": list(selected_host_envs(selected)),
        "submodules": list(selected_submodules(selected)),
    }


def _unique_list_fields(records, fields):
    merged = {field: [] for field in fields}
    for record in records:
        for field in fields:
            values = merged[field]
            for value in record.get(field, ()):
                if value not in values:
                    values.append(value)
    return merged


def _merge_consumer_resources(records, field):
    merged = {}
    for index, record in enumerate(records, start=1):
        for key, value in record.get(field, {}).items():
            if key in merged and merged[key] != value:
                key = f"configurations.{index}.{key}"
            merged[key] = value
    return merged


def plan_command_environment(task_plans, command):
    """Combine command requirements and its effective configurations."""
    plans = [plan for plan, _, _ in task_plans]
    environment_paths = {}
    roots = {name: ["command"] for name in command.software}
    for plan in plans:
        for name in plan["software_roots"]:
            reasons = roots.setdefault(name, [])
            for reason in plan["components"][name]["required_by"]:
                if not reason.startswith("software.") and reason not in reasons:
                    reasons.append(reason)
        for key, path in plan["environment_paths"].items():
            previous = environment_paths.get(key)
            if previous and path and previous != path:
                raise ValueError(
                    f"Selected configurations specify different values for {key}: "
                    f"{previous} and {path}. Prepare a site profile for each value."
                )
            environment_paths[key] = previous or path
    merged = describe_software(roots)
    merged.update(_unique_list_fields(plans, (
        "attached_services", "required_env_keys", "required_env_repo_files",
        "required_repo_files", "required_imports", "required_hole_assets",
        "selector_backends", "conditional_software", "backend_resources",
    )))
    for field in ("turboab_databases", "opendde_databases", "opendde_model_assets"):
        merged[field] = _merge_consumer_resources(plans, field)
    commands = {}
    runner_commands = {}
    for index, (plan, _, rebound) in enumerate(task_plans, start=1):
        for key, value in plan["required_commands"].items():
            value = rebound.get(key, value)
            destination = key
            if destination in commands and commands[destination] != value:
                destination = f"configurations.{index}.{key}"
            commands[destination] = value
            if key in rebound:
                runner_commands[destination] = rebound[key]
    merged.update(
        environment_paths=environment_paths,
        required_commands=commands,
        command_requirements={
            "required_commands": {key: _command_path(value) for key, value in command.required_commands.items()},
            "required_paths": {key: _absolute_site_path(value) for key, value in command.required_paths.items()},
            "manual": list(command.manual),
            "unresolved": list(command.unresolved),
            "notes": list(command.notes),
            "python_extras": list(command.python_extras),
            "core_only": command.core_only,
            "configuration_count": len(plans),
        },
    )
    return merged, runner_commands


def _command_path(value):
    return _absolute_site_path(value) if isinstance(value, str) and "/" in value else value


def _backend_resource(resource):
    path = resource["path"]
    if resource["literal"].startswith("${") and "${" in path:
        path = resource["literal"]
    if not resource["executable"] or "/" in path:
        path = _absolute_site_path(path)
    return {**resource, "path": path}


def plan_environment(raw, *, requirements=None):
    from astrolabe.selectors.requirements import selector_conditional_software, selector_import_reasons

    usage = analyze_runtime_usage(raw)
    if requirements is None:
        requirements = task_requirements(raw, inspect_installation=False)
    required = {}
    turboab_databases = {}
    opendde_databases = {}
    opendde_model_assets = {}

    def add(name, reason):
        reasons = required.setdefault(name, [])
        if reason not in reasons:
            reasons.append(reason)

    for name, reasons in requirements.get("required_software", {}).items():
        for reason in reasons:
            add(name, reason)

    for family, terms in (("evaluator", usage.evaluator_terms), ("mutator", usage.mutator_terms)):
        for alias, definition in terms.items():
            kind = str(definition.get("_type") or "").lower()
            if (family, kind) not in _MODEL_SOFTWARE:
                raise ValueError(f"{family}.{family}_terms.{alias}: no software recipe for {kind!r}")
            names = _MODEL_SOFTWARE[family, kind]
            if family == "evaluator" and kind == "opendde":
                defaults = (raw.get("evaluator") or {}).get("opendde") or {}
                options = {**defaults, **definition}
                if options.get("model_name") == "opendde_v2":
                    names = ("opendde-v2",)
                else:
                    root = _absolute_site_path(options.get("opendde_root_dir")) or "${weight_path.opendde}"
                    opendde_model_assets[f"evaluator.evaluator_terms.{alias}"] = {
                        "opendde_root": root,
                        "checkpoint": _absolute_site_path(options.get("load_checkpoint_path")),
                    }
                    for flag, search_files in _OPENDDE_SEARCH_FILES.items():
                        if str(options.get(flag)).strip().lower() not in {"true", "1", "yes", "on"}:
                            continue
                        if flag == "use_template" and options.get("kalign_binary_path") in (None, "", "kalign"):
                            add("kalign", f"evaluator.evaluator_terms.{alias}.{flag}")
                        for field, filename in search_files.items():
                            opendde_databases[f"evaluator.evaluator_terms.{alias}.{field}"] = {
                                "path": _absolute_site_path(options.get(field)),
                                "opendde_root": root,
                                "relative_path": f"search_database/{filename}",
                            }
            for name in names:
                add(name, f"{family}.{family}_terms.{alias}")
            if family == "evaluator" and kind == "alphafold3" and definition.get("turboab") is not None:
                reason = f"evaluator.evaluator_terms.{alias}.turboab"
                turboab = definition["turboab"]
                if not isinstance(turboab, dict) or any(not isinstance(chains, dict) for chains in turboab.values()):
                    raise ValueError(f"{reason}: expected a mapping of folding states to antibody chains.")
                add("af3-turboab", reason)
                turboab_databases[reason] = {
                    "path": (definition.get("datapipeline") or {}).get("turboab_db_dir"),
                    "subsets": sorted({subset for chains in turboab.values() for subset in chains.values()}),
                }

    for alias, definition in usage.predocker_terms.items():
        kind = predocker_implementation(str(definition.get("_type") or ""), definition)
        if kind not in _PROCESSOR_SOFTWARE:
            raise ValueError(f"predocker.predocker_terms.{alias}: no software recipe for {kind!r}")
        names = _PROCESSOR_SOFTWARE[kind]
        if kind == "symmetry_canonicalizer" and str(definition.get("backend") or "").lower() == "rpxdock":
            names = (*names, "rpxdock")
        for name in names:
            add(name, f"predocker.predocker_terms.{alias} ({kind})")

    hook = (raw.get("pre_eval_hooks") or {}).get("af3_antibody_msa_cache")
    if "alphafold3" in required and isinstance(hook, dict) and hook.get("enabled") and hook.get("data_pipeline_command"):
        reason = "pre_eval_hooks.af3_antibody_msa_cache"
        add("af3-turboab", reason)
        turboab_databases[reason] = {
            "path": hook.get("af3_turboab_db_dir") or hook.get("custom_msa_db_dir"),
            "subsets": [str(hook.get("af3_turboab_db_subset") or "VHH")],
            "external_pipeline": True,
        }

    initializer = raw.get("initializer") or {}
    mode = normalize_initializer_mode(initializer.get("generator") or initializer.get("mode"))
    if mode in {"dplm", "rfd3"}:
        for name in get_backend(mode, component="initializer").software:
            add(name, "initializer.generator")
    tool_paths = {
        "rosetta": {"molfile_to_params"},
        "ananas": {"ananas_path"},
        "dssp": {"dssp_path"},
        "usalign": {"usalign_path"},
        "proton_pottsmpnn": {"subprocess_envs.proton_pottsmpnn.hbplus_bin"},
        "propka": {PROPKA_PYTHON_KEY},
        "hmmer": {key for key in requirements["required_env_keys"] if key.startswith("hmmer.")},
    }
    for name, keys in tool_paths.items():
        for key in sorted(keys.intersection(requirements["required_env_keys"])):
            add(name, requirements["env_key_reasons"].get(key, key))
    for key in requirements["required_commands"]:
        if key.endswith(".datapipeline.jackhmmer_binary_path"):
            add("hmmer", key)
        elif key.endswith(".tmscore_cpp.compiler"):
            add("cxx", key)
    selector_backends = requirements["selector_backends"]
    selector_imports = selector_import_reasons(selector_backends)
    for module, reasons in selector_imports.items():
        if module in SOFTWARE:  # Other imports (e.g. SciPy) belong to the locked foundation.
            for reason in reasons:
                add(module, reason)
    conditional_software = selector_conditional_software(selector_backends)
    for component in conditional_software:
        add(component["name"], component["reason"])
    for requirement in requirements["required_hole_assets"]:
        add("hole", f"{requirement['consumer']} ({requirement['loss']})")
    for reason in requirements["required_dalphaball"]:
        add("dalphaball", reason)
    return {
        **describe_software(required),
        "attached_services": requirements["attached_services"],
        "required_commands": requirements["required_commands"],
        "required_env_keys": requirements["required_env_keys"],
        "required_env_repo_files": requirements["required_env_repo_files"],
        "required_repo_files": requirements["required_repo_files"],
        "required_imports": requirements["required_imports"],
        "required_hole_assets": requirements["required_hole_assets"],
        "backend_resources": [
            _backend_resource(resource) for resource in requirements.get("backend_resources", ())
        ],
        "turboab_databases": turboab_databases,
        "opendde_databases": opendde_databases,
        "opendde_model_assets": opendde_model_assets,
        "selector_backends": selector_backends,
        "conditional_software": conditional_software,
    }

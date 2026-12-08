"""Public component controls and their native adapter spelling.

Normalize each configuration layer before merging it. A task override must not
conflict with a default merely because it uses the public spelling.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
import os

from astrolabe.config.software_catalog import ESMFOLD2_MODEL_REVISIONS


INFERENCE_FIELDS = {
    "alphafold2": {"recycles": "recycles"},
    "alphafold3": {"recycles": "num_recycles", "samples": "num_samples"},
    "rf3": {"recycles": "n_recycles", "samples": "diffusion_batch_size",
            "diffusion_steps": "num_steps"},
    "chai1": {"recycles": "num_trunk_recycles", "samples": "num_diffn_samples",
              "diffusion_steps": "num_diffn_timesteps"},
    "boltz": {"recycles": "recycling_steps", "samples": "diffusion_samples",
              "diffusion_steps": "sampling_steps"},
    "protenix": {"recycles": "model.N_cycle", "samples": "sample_diffusion.N_sample",
                 "diffusion_steps": "sample_diffusion.N_step"},
    "mol1": {"recycles": "num_cycles", "samples": "num_samples", "diffusion_steps": "num_steps"},
    "opendde": {"recycles": "num_cycles", "samples": "num_samples", "diffusion_steps": "num_steps"},
    "esmfold2": {"recycles": "num_loops", "samples": "num_diffusion_samples",
                 "diffusion_steps": "num_sampling_steps"},
}
_INFERENCE_NAMES = frozenset({"recycles", "samples", "diffusion_steps"})
ESMFOLD2_DEFAULT_MODEL = "biohub/ESMFold2.1"
ESMFOLD2_FAST_MODEL = "biohub/ESMFold2.1-Fast"
ESMFOLD2_FOLD_OVERRIDES = frozenset({
    "lm_dropout", "msa_max_depth", "msa_column_mask_rate", "lm_mask_pct",
    "noise_scale", "step_scale", "max_inference_sigma",
})
_ESMFOLD2_ARGUMENTS = frozenset({
    "python_bin", "esm_repo_path", "transformers_repo_path", "model_name",
    "cache_dir", "device", "esmc_precision", "seed", "chunk_size", "kernel_backend",
    "local_files_only", "timeout_seconds", "execution_mode", "early_exit",
    *INFERENCE_FIELDS["esmfold2"].values(), *ESMFOLD2_FOLD_OVERRIDES,
})
_ABSENT = object()
PROTENIX_CONSTRAINT_CHECKPOINT_KEY = "weight_path.protenix_constraint"
PROTENIX_CONSTRAINT_CHECKPOINT_REFERENCE = "${" + PROTENIX_CONSTRAINT_CHECKPOINT_KEY + "}"
_EXECUTION_FIELDS = frozenset({
    "execution", "execution_mode", "execution_python_bin", "execution_cwd",
    "execution_env", "execution_request_timeout", "execution_max_frame_bytes",
    "startup_timeout", "shutdown_timeout", "request_timeout", "python_bin",
})
_PROTENIX_FIELDS = frozenset({
    "_type", "model_name", "dynamic_binding_site", "use_constraints",
    "load_checkpoint_path", "load_checkpoint_dir", "load_strict", "seed", "seeds",
    "num_workers", "use_msa", "dtype", "triangle_multiplicative", "triangle_attention",
    "enable_tf32", "enable_efficient_fusion", "enable_diffusion_shared_vars_cache",
    "msa_pair_as_unpair", "use_template", "use_rna_msa", "use_seeds_in_json",
    "use_deepspeed_evo_attention", "infer_setting", "data", "model",
    "sample_diffusion", "need_atom_confidence", "sorted_by_ranking_score",
}) | _EXECUTION_FIELDS
_PROTENIX_NESTED_FIELDS = {
    "model": {"N_cycle"},
    "data": {"ccd_components_file", "ccd_components_rdkit_mol_file", "num_dl_workers", "msa", "template"},
    "data.msa": {"enable", "enable_rna_msa"},
    "data.template": {"enable"},
    "sample_diffusion": {"N_sample", "N_step",
                         "guidance", "gamma0", "gamma_min", "noise_scale_lambda", "step_scale_eta"},
    "skip_amp": {"confidence_head", "sample_diffusion"},
    "infer_setting": {"chunk_size", "lddt_metrics_chunk_size", "lddt_metrics_sparse_enable",
                      "sample_diffusion_chunk_size"},
}


def _get(options, path):
    value = options
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return _ABSENT
        value = value[key]
    return value


def af3_service_socket(value):
    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value)
        if text.strip().lower() in {"", "none", "null"}:
            return None
        if "${" not in text:
            return os.path.abspath(os.path.expandvars(os.path.expanduser(text)))
    return value


def opendde_python_path(value):
    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value).strip()
        if text.lower() in {"", "none", "null"}:
            return None
        if "${" not in text:
            return os.path.abspath(os.path.expandvars(os.path.expanduser(text)))
    return value


def protenix_uses_constraint_checkpoint(options, *, binding_site, constraint,
                                        dynamic_binding_site_enabled):
    """Match the Protenix factory's switch to the native Constraint preset."""
    from astrolabe.core.binding_site import has_binding_site_config

    return options.get("use_constraints", True) is True and (
        has_binding_site_config(binding_site)
        or bool(dynamic_binding_site_enabled)
        or bool(options.get("dynamic_binding_site", False))
        or constraint is not None
    )


def normalize_evaluator_options(kind, options, *, path="evaluator"):
    """Return native options without mutating the caller's public layer."""
    result = deepcopy(dict(options))
    kind = {"mol-1": "mol1"}.get(str(kind).lower(), str(kind).lower())
    if kind == "alphafold3" and "service_socket" in result:
        result["service_socket"] = af3_service_socket(result["service_socket"])
    if kind == "opendde" and "python_bin" in result:
        result["python_bin"] = opendde_python_path(result["python_bin"])
    names = INFERENCE_FIELDS.get(kind, {})
    for public in _INFERENCE_NAMES & result.keys():
        if public not in names:
            raise ValueError(f"{path}.{public}: {kind} does not expose this inference control")
        native = names[public]
        if native == public:
            continue
        value = result.pop(public)
        prior = _get(result, native)
        if prior is not _ABSENT and (type(prior) is not type(value) or prior != value):
            raise ValueError(f"{path}.{public}: conflicts with {path}.{native}; use only {public}")
        parent = result
        parts = native.split(".")
        for part in parts[:-1]:
            if part in parent and not isinstance(parent[part], Mapping):
                raise ValueError(f"{path}.{part}: expected mapping")
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = value
    return result


def esmfold2_request_errors(options, *, path):
    errors = []
    model = options.get("model_name", ESMFOLD2_DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        return [f"{path}.model_name: expected a nonempty checkpoint ID or local path"]
    native = model in ESMFOLD2_MODEL_REVISIONS
    for key in sorted(ESMFOLD2_FOLD_OVERRIDES & options.keys()):
        value = options[key]
        if value is None:
            continue
        if not native:
            errors.append(f"{path}.{key}: the legacy ESMFold2 evaluator does not apply this override")
        elif model == ESMFOLD2_FAST_MODEL and key in {"msa_max_depth", "msa_column_mask_rate"}:
            errors.append(f"{path}.{key}: {model} has no MSA encoder")
        elif key == "msa_max_depth":
            if type(value) is not int or value < 1:
                errors.append(f"{path}.{key}: expected a positive integer or null")
        elif type(value) not in (int, float) or not isfinite(value):
            errors.append(f"{path}.{key}: expected a finite number or null")
        elif key in {"lm_dropout", "lm_mask_pct", "msa_column_mask_rate"} and not 0 <= value <= 1:
            errors.append(f"{path}.{key}: expected a fraction in [0, 1]")
        elif value < 0 or (key == "max_inference_sigma" and value == 0):
            errors.append(f"{path}.{key}: invalid sampler scale {value}")
    if options.get("early_exit") is not None and options["early_exit"] is not False:
        errors.append(f"{path}.early_exit: this adapter requires false or null")
    for key in INFERENCE_FIELDS["esmfold2"].values():
        value = options.get(key)
        minimum = 0 if native and key == "num_loops" else 1
        if value is not None and (type(value) is not int or value < minimum):
            errors.append(f"{path}.{key}: expected an integer >= {minimum} or null")
    if native:
        seed = options.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            errors.append(f"{path}.seed: Biohub seeds NumPy as well as Torch; expected a uint32 or null")
        if options.get("esmc_precision", "bf16") not in ("bf16", "fp8", "fp32"):
            errors.append(f"{path}.esmc_precision: expected bf16, fp8 or fp32")
        chunk = options.get("chunk_size")
        if chunk is not None and (type(chunk) is not int or chunk <= 0):
            errors.append(f"{path}.chunk_size: expected a positive integer or null")
    return errors


def esmfold2_arguments(options):
    """Validate normalized component options before handing them to the runner."""
    errors = component_ownership_errors("evaluator", "esmfold2", options, path="evaluator.esmfold2")
    if errors:
        raise ValueError("\n".join(errors))
    return {k: v for k, v in options.items() if k in _ESMFOLD2_ARGUMENTS}


def component_ownership_errors(family, kind, options, *, path, runtime=False, allow_unresolved=False):
    """Reject fields that Astrolabe or a checkpoint owns, before model loading."""
    errors = []
    kind = str(kind).lower()
    if family == "evaluator" and kind == "esmfold2":
        unknown = options.keys() - _ESMFOLD2_ARGUMENTS - {"_type"}
        for key in sorted(unknown):
            errors.append(f"{path}.{key}: unknown ESMFold2 evaluator setting")
        known = options
        if allow_unresolved:
            known = {k: v for k, v in options.items() if not (isinstance(v, str) and "${" in v)}
        errors.extend(esmfold2_request_errors(known, path=path))
    if family == "evaluator" and kind == "protenix":
        allowed = _PROTENIX_FIELDS | ({"dump_dir", "input_json_path", "skip_amp"} if runtime else set())
        for key in options.keys() - allowed:
            errors.append(f"{path}.{key}: not a public Protenix inference control; model presets own training and architecture settings")
        for prefix, keys in _PROTENIX_NESTED_FIELDS.items():
            value = _get(options, prefix)
            if isinstance(value, Mapping):
                for key in value.keys() - keys:
                    errors.append(f"{path}.{prefix}.{key}: owned by the native model preset, not task configuration")
    if family == "evaluator" and kind == "alphafold3":
        for key in ("json_path", "input_dir", "output_dir"):
            if options.get(key) not in (None, "", "None"):
                errors.append(f"{path}.{key}: derived from the current input/output owner; remove this override")
    if family == "mutator" and kind in {"proton_pottsmpnn", "proton-pottsmpnn"}:
        if _get(options, "criteria.max_mutations") not in (_ABSENT, None):
            errors.append(f"{path}.criteria.max_mutations: derived per proposal; configure stages.*.mutation_num")
    return errors

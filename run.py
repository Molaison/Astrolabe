"""
Astrolabe closed-loop sequence–structure design for molecular systems.

This module orchestrates the mutation and evaluation process for protein design,
using configured structure predictors, sequence mutators and stage objectives.
"""

if __name__ == "__main__":
    import hydra
    from astrolabe.cli import _run_from_config

    @hydra.main(version_base=None)
    def _compatibility_main(cfg):
        _run_from_config(cfg, autoselect_gpu=False)

    _compatibility_main()
    raise SystemExit(0)

import functools
from contextlib import nullcontext
import hashlib
import json
import logging
import math
import copy
import os
import pathlib
import random
import shutil
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, Tuple
from uuid import uuid4

# Third-party imports
import hydra
import numpy as np
try:  # pragma: no cover - optional (should be installed via deps)
    from absl import logging as absl_logging
except Exception:  # pragma: no cover
    absl_logging = None
from omegaconf import OmegaConf, open_dict

if TYPE_CHECKING:  # pragma: no cover
    from astrolabe.core.folding_input import Input

# Local imports
from astrolabe import run_config_lifecycle
from astrolabe.core.folding_input import snapshot_folding_inputs
from astrolabe.evaluators.contract import EvaluationRequest
from astrolabe.evaluators.evidence import (
    attach_evaluation_records, merge_evidence_metadata, observe_evaluation_inputs,
)
from astrolabe.execution_audit import EvaluationJournal, write_execution_audit
from astrolabe.runtime_support import CloseReport, ResourceOwner, ordered_cpu_overlap
from astrolabe.argparser import parse_arguments
from astrolabe.configuration import (
    dispatch_selected_search,
    selects_proposal_only,
    validate_execution_selection,
)
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import (
    MutableTypes,
    Protomer,
    ProtomerTypes,
    SegmentManager,
)
from astrolabe.decision_context import passes_stage_entry_acceptance_gate
from astrolabe.decision_maker import Decisions
from astrolabe.design.native_flow import native_call, native_phase
from astrolabe.design.owner import scientific_session
from astrolabe.design.repeats import (
    RepeatRun,
    materialize_repeat,
    plan_repeat_runs,
)
from astrolabe.evaluators.utils import ComplexPoses, construct_evaluators
from astrolabe.evaluators.scores import Scores
from astrolabe.graceful_shutdown import install_handlers, stop_requested

from astrolabe.losses.base import LossEngine
from astrolabe.mutators.base import build_mutators
from astrolabe.mutators.utils import build_mutator_runtime_config
from astrolabe.mutators.wrappers.dplm_runner import DPLMRunner
from astrolabe.mutators.wrappers.dplm_quality_filter import (
    build_quality_filter_config,
    filter_dplm_sequences,
)
from astrolabe.structure_processors.base import (
    initialize_predockers,
)
from astrolabe.per_residue_scores import (
    attach_per_residue_scores,
    per_residue_scores_enabled,
    per_residue_scores_requires_complex_poses,
)
from astrolabe.score_contributions import normalize_score_contributions
from astrolabe.stage_manager import StageManager
from astrolabe.stage_transaction import (
    begin_active_transition_gate_attempt,
    begin_direct_stage_entry,
    begin_seed_transition_gate_attempt,
    begin_stage_entry_transaction,
    clear_transition_gate_runtime,
    finish_active_transition_gate_decision,
    finish_direct_stage_entry_decision,
    finish_seed_transition_gate_decision,
    preserve_seed_transition_source,
    resolve_active_transition_gate_decision,
    resolve_already_accepted_direct_stage_entry_decision,
    resolve_seed_transition_gate_decision,
)
from astrolabe.reference_selection import (
    build_reference_selection,
    select_reference_candidate,
)
from astrolabe.utils.base import (
    construct_standard_input,
    extract_secondary_structure_by_proto,
    log_mutator_sequence_changes,
    make_evaluation_runtime_config,
    snapshot_segment_mutation_site_metrics,
    summarize_sequence_changes,
)
from astrolabe.utils.log_events import (
    build_step_outcome_message,
    build_step_start_message,
    event_span,
    log_event,
    summarize_event_items,
)
from astrolabe.utils.logging_utils import (
    AnsiPolicyFormatter,
    normalize_logging_config,
    parse_log_level,
    should_strip_console_ansi,
    should_strip_file_ansi,
)
from astrolabe.utils.extra_residues import setup_extra_residues
from astrolabe.core.cyclization import (
    derive_aa_constraints,
    derive_locked_positions,
    parse_cyclization,
    resolve_cyclization_bonds,
 )
from astrolabe.core.nonstandard_residues import (
    build_nonstandard_aliases_and_user_ccd,
)


PYROSETTA_LOSS_TYPES = {
    "autodock",
    "binding_site_buried_ratio",
    "bindcraft_binder_score",
    "bindcraft_hotspot_rmsd",
    "bindcraft_binder_rmsd",
    "bindcraft_binder_loop_pct",
    "bindcraft_interface_dG",
    "bindcraft_interface_dSASA",
    "bindcraft_interface_delta_unsat_hbonds",
    "bindcraft_interface_interface_hbonds",
    "bindcraft_interface_nres",
    "bindcraft_interface_plddt_norm",
    "bindcraft_interface_sc",
    "bindcraft_ss_plddt_norm",
    "bindcraft_surface_hydrophobicity",
    "chain_pair_holes_diff",
    "chain_holes_diff",
    "contact_molecular_surface",
    "hotspot_buried_ratio",
    "hotspot_delta_sasa",
    "hotspot_dsasa",
    "hotspot_sasa",
    "interface_buried_unsatisfied_hbonds",
    "ligand_contact",
    "ligand_delta_sasa_fraction",
    "ligand_delta_sasa_ratio",
    "ligand_exposed_sasa",
    "ligand_pocket_occupancy",
    "ligand_reference_pose_rmsd",
    "ligand_unsat_polar",
    "ligand_unsat_polars",
    "one_sidechain_in",
    "one_sidechain_in_distance",
    "pairwise_interface_contacts",
    "physical_interface_score",
    "protomer_shape_complementarity",
    "sap_score",
    "shape_complementarity",
    "target_ligand_contact",
}


logger = logging.getLogger(__name__)

POST_EVAL_HOOK_LOSS_TYPES = {
    "bindcraft_binder_score",
    "bindcraft_interface_dG",
    "bindcraft_interface_dSASA",
    "bindcraft_interface_delta_unsat_hbonds",
    "bindcraft_interface_interface_hbonds",
    "bindcraft_interface_sc",
    "bindcraft_surface_hydrophobicity",
}


class RawModelResultsCleanupError(RuntimeError):
    pass


CANONICAL_AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")


def timer(name: str = ""):
    """Decorator that reports the execution time of a function."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed_time = time.perf_counter() - start_time
            logging.debug(
                f"{name or func.__name__} executed in {elapsed_time:.6f} seconds"
            )
            return result

        return wrapper

    return decorator


def setup_logging(outdir: pathlib.Path, logging_config: dict | None = None) -> None:
    """Configure logging handlers for the application."""
    logging_cfg = normalize_logging_config(logging_config or {})
    color_cfg = logging_cfg["color"]

    logger = logging.getLogger()
    # Keep root at DEBUG so debug.log can capture tracebacks + debug diagnostics,
    # while console output remains INFO via its handler level.
    logger.setLevel(logging.DEBUG)

    # Clear existing handlers (for repeated runs)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    base_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    console_format = "%(message)s"
    formatter_kwargs = {
        "fmt": base_format,
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }

    stream = logging.StreamHandler().stream
    console_strip_ansi = should_strip_console_ansi(color_cfg["console"], stream)
    file_strip_ansi = should_strip_file_ansi(color_cfg["file"])

    info_formatter = AnsiPolicyFormatter(
        **formatter_kwargs,
        strip_ansi_sequences=file_strip_ansi,
    )
    debug_formatter = AnsiPolicyFormatter(
        **formatter_kwargs,
        strip_ansi_sequences=file_strip_ansi,
    )
    console_formatter = AnsiPolicyFormatter(
        fmt=console_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        strip_ansi_sequences=console_strip_ansi,
    )

    # Create log directory if it doesn't exist
    log_dir = outdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # File handlers
    info_handler = logging.FileHandler(log_dir / "info.log", encoding="utf-8")
    info_handler.setLevel(parse_log_level(logging_cfg.get("info_file_level"), logging.INFO))
    info_handler.setFormatter(info_formatter)
    logger.addHandler(info_handler)

    debug_handler = logging.FileHandler(log_dir / "debug.log", encoding="utf-8")
    debug_handler.setLevel(parse_log_level(logging_cfg.get("debug_file_level"), logging.DEBUG))
    debug_handler.setFormatter(debug_formatter)
    logger.addHandler(debug_handler)

    # Console handler
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(parse_log_level(logging_cfg.get("console_level"), logging.INFO))
    stream_handler.setFormatter(console_formatter)
    logger.addHandler(stream_handler)

    # Suppress verbose external logging
    _suppress_external_logging()


def _suppress_external_logging() -> None:
    """Suppress verbose logging from external libraries."""
    if absl_logging is not None:
        absl_logging.set_verbosity(absl_logging.ERROR)

    jax_logger = logging.getLogger("jax._src.xla_bridge")
    jax_logger.setLevel(logging.WARNING)
    logging.getLogger("protenix").setLevel(logging.WARNING)
    logging.getLogger("protenix.data.constraint_featurizer").setLevel(logging.WARNING)
    logging.getLogger("pyrosetta").setLevel(logging.WARNING)
    logging.getLogger("pyrosetta.rosetta").setLevel(logging.WARNING)
    logging.getLogger("prody").setLevel(logging.ERROR)
    logging.getLogger(".prody").setLevel(logging.ERROR)

    import warnings

    warnings.filterwarnings(
        "ignore", category=UserWarning, module="hydra._internal.defaults_list"
    )
    warnings.filterwarnings("ignore", category=FutureWarning, module="networkx")
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="huggingface_hub.file_download",
    )

    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    os.environ["GLOG_minloglevel"] = "3"

    # Optional: make ProDy quiet if available (used by some docking utilities).
    from astrolabe.runtime.model_pool import (
        LifecycleDependencyError, import_lifecycle_dependency,
    )
    try:
        prody = import_lifecycle_dependency("prody")

        prody.utilities.logger.PackageLogger.verbosity = None
    except LifecycleDependencyError:
        raise
    except Exception:
        pass


def initialize_global_config(args) -> None:
    """Initialize global configuration constants."""
    nonstandard_aliases, user_ccd = build_nonstandard_aliases_and_user_ccd(
        getattr(args, "nonstandard_residues", None)
    )
    try:
        named_files = global_config.named_files
    except RuntimeError:
        named_files = {}
    direct_user_ccd = getattr(args, "user_ccd", None)
    if direct_user_ccd:
        direct_user_ccd = str(direct_user_ccd)
        direct_user_ccd_path = None
        if "\n" not in direct_user_ccd and not direct_user_ccd.lstrip().startswith("data_"):
            direct_user_ccd_path = pathlib.Path(direct_user_ccd).expanduser()
        if direct_user_ccd_path is not None and direct_user_ccd_path.exists():
            direct_user_ccd = direct_user_ccd_path.read_text(encoding="utf-8")
        user_ccd = (
            f"{str(user_ccd).rstrip()}\n{direct_user_ccd.strip()}\n"
            if user_ccd
            else direct_user_ccd
        )
    use_metropolis_acceptance = bool(
        getattr(args, "use_metropolis_acceptance", False)
    )
    initial_temperature = (
        args.initial_temperature if use_metropolis_acceptance else None
    )
    config_items = {
        "exclude_AA": args.exclude_AA,
        "covalent_bonds": getattr(args, "covalent_bonds", None),
        "protomers": {},
        "segments": {},
        "named_files": named_files,
        "mutable_protomers": {},
        "segment_manager": SegmentManager(),
        "initial_temperature": initial_temperature,
        "out_dir": args.out_dir,
        "raw_model_results_dir": args.raw_model_results_dir,
        "is_debug": getattr(args, "debug", False),
        "use_metropolis_acceptance": use_metropolis_acceptance,
        "enable_pyrosetta": getattr(args, "enable_pyrosetta", False),
        "skip_complex_poses": getattr(args, "skip_complex_poses", False),
        "allow_mmcif_pdb_fallback": getattr(args, "allow_mmcif_pdb_fallback", False),
        "per_residue_scores": getattr(args, "per_residue_scores", None),
        "pre_eval_hooks": getattr(args, "pre_eval_hooks", None),
        # Optional: Protenix per-run pocket/contact constraints (soft guidance).
        # Stored on global_config so evaluators can access without threading args through.
        "protenix_constraint": getattr(args, "protenix_constraint", None),
        # Optional: binder/target binding-site spec (used to generate backend constraints).
        "binding_site": getattr(args, "binding_site", None),
        # Optional: runtime-derived binder/target binding-site spec. Predockers can
        # update this after initialization, so evaluator setup uses the explicit
        # enable flag to select constraint-capable checkpoints up front.
        "dynamic_binding_site": None,
        "dynamic_binding_site_enabled": bool(
            getattr(args, "dynamic_binding_site_enabled", False)
        ),
        # Optional: explicit Chai pairwise restraint rows or per-oligomer row mapping.
        "chai_restraints": getattr(args, "chai_restraints", None),
        # Optional: channel-specific runtime metadata for RF3 / HOLE workflows.
        "channel": getattr(args, "channel", None),
        # Optional: cyclic peptide / bond constraints.
        "cyclization": getattr(args, "cyclization", None),
        # Optional: map ligand entity/protomer to Rosetta params name.
        "ligand_resnames": getattr(args, "ligand_resnames", None),
        # Optional: alias->[ccd_id,parent_aa] map for nonstandard PTM tokens.
        "nonstandard_aliases": nonstandard_aliases,
        # Optional: user-provided CCD mmCIF text injected into AF3 Ccd(user_ccd=...).
        "user_ccd": user_ccd,
    }

    for key in ("hole_path", "hole_radius_file"):
        config_items[key] = (
            OmegaConf.select(args, key, throw_on_resolution_failure=False)
            if OmegaConf.is_config(args)
            else getattr(args, key, None)
        )
    for key, value in config_items.items():
        global_config.init_const(key, value)
    try:
        global_config.get_const("named_files")
    except RuntimeError:
        global_config.init_const("named_files", {})


def setup_protomers(args) -> None:
    """Initialize protomers from sequence configurations."""
    for proto, statement in args.seqs.items():
        protomer = Protomer(
            proto,
            statement,
            args.types.get(proto, "protein"),
            args.homologies.get(proto),
        )
        global_config.protomers[proto] = protomer

        if protomer.type in MutableTypes:
            global_config.mutable_protomers[proto] = protomer


def _validate_nonstandard_backend_compat(args, stage_manager) -> None:
    try:
        aliases = getattr(global_config, "nonstandard_aliases")
    except Exception:
        aliases = {}
    if not aliases:
        return

    evaluator_terms = getattr(args.evaluator, "evaluator_terms", None) or {}
    default_alias = getattr(stage_manager.default_setting, "evaluator", None)
    used_aliases: set[str] = set()
    if default_alias:
        used_aliases.add(str(default_alias))
    for stage_name, stage_unit in stage_manager.stage_args.items():
        if stage_name == "default":
            continue
        alias = getattr(stage_unit, "evaluator", None) or default_alias
        if alias:
            used_aliases.add(str(alias))

    non_af3: list[str] = []
    for alias in sorted(used_aliases):
        conf = evaluator_terms.get(alias)
        if conf is None:
            non_af3.append(f"{alias}=<undefined>")
            continue
        try:
            typ = str(conf.get("_type") or "").strip().lower()
        except Exception:
            typ = str(getattr(conf, "_type", "") or "").strip().lower()
        if typ != "alphafold3":
            non_af3.append(f"{alias}={typ or '<unknown>'}")
    if non_af3:
        raise ValueError(
            "nonstandard_residues is configured, but stage evaluators are not AF3. "
            "Current evaluators: "
            + ", ".join(non_af3)
            + ". Nonstandard residues currently require evaluator _type=Alphafold3 only."
        )


def apply_cyclization(args) -> None:
    spec = parse_cyclization(getattr(args, "cyclization", None))
    if spec is None:
        return

    protomers = global_config.protomers
    protomer_lengths = {name: len(p.sequence) for name, p in protomers.items()}
    resolved = resolve_cyclization_bonds(spec, protomer_lengths=protomer_lengths)

    # Enforce optional residue identity constraints (e.g. disulfide requires Cys).
    aa_constraints = derive_aa_constraints(resolved)
    for proto, mapping in aa_constraints.items():
        if proto not in protomers:
            raise ValueError(f"cyclization references unknown protomer {proto!r}")
        p = protomers[proto]
        for pos1, aa in mapping.items():
            cur = p.sequence[int(pos1) - 1]
            if cur != aa:
                pos0 = int(pos1) - 1
                if p.type in MutableTypes and not bool(p.mutable_mask[pos0]):
                    raise ValueError(
                        f"cyclization requires {proto}:{pos1} to be {aa}, but that position is fixed ({cur})"
                    )
                p.set_residue(int(pos1), aa)

    # Lock endpoints so mutators (and DPLM init masking) do not change them.
    locked = derive_locked_positions(resolved)
    for proto, positions in locked.items():
        if proto not in protomers:
            raise ValueError(f"cyclization references unknown protomer {proto!r}")
        protomers[proto].add_locked_positions(sorted(positions))


def _to_plain_object(value):
    try:
        value = OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def _initializer_config(args):
    value = getattr(args, "initializer", None)
    if isinstance(value, dict) or OmegaConf.is_dict(value):
        return value.get("sampling", {}) if value.get("kind") == "sequence_sampling" else value
    return {}


def _collect_random_protein_segments():
    """Collect protein segments that were created from numeric random ranges."""
    plan = {}
    for proto_name, protomer in global_config.protomers.items():
        if protomer.type != ProtomerTypes.PROTEIN:
            continue

        mutable_mask = protomer.mutable_mask
        segment_plan = []
        for idx, segment_name in enumerate(protomer.components):
            segment = global_config.segments.get(segment_name)
            if segment is None:
                continue
            if not getattr(segment, "initialized_from_random", False):
                continue

            seg_slice = protomer.components_slices[idx]
            mutable_positions = [
                pos for pos in range(seg_slice.start, seg_slice.stop) if bool(mutable_mask[pos])
            ]
            if not mutable_positions:
                continue
            segment_plan.append((segment_name, seg_slice, mutable_positions))

        if segment_plan:
            plan[proto_name] = segment_plan
    return plan


def _collect_mutable_protein_segments():
    """Collect every mutable protein segment for structure-based initialization."""
    plan = {}
    for proto_name, protomer in global_config.protomers.items():
        if protomer.type != ProtomerTypes.PROTEIN:
            continue

        mutable_mask = protomer.mutable_mask
        segment_plan = []
        for idx, segment_name in enumerate(protomer.components):
            segment = global_config.segments.get(segment_name)
            if segment is None:
                continue
            segment_slice = protomer.components_slices[idx]
            mutable_positions = [
                position
                for position in range(segment_slice.start, segment_slice.stop)
                if bool(mutable_mask[position])
            ]
            if mutable_positions:
                segment_plan.append(
                    (segment_name, segment_slice, mutable_positions)
                )
        if segment_plan:
            plan[proto_name] = segment_plan
    return plan


def _resolve_initializer_mode(args) -> str:
    from astrolabe.initializers.config import normalize_construction_config
    return normalize_construction_config(args)["kind"]


def _normalize_aa_set(raw_values) -> list[str]:
    if raw_values is None:
        raise ValueError(
            "initializer.sampling.method='aa_set' requires `initializer.sampling.aa_set` (e.g. 'AGST' or ['A','G','S','T'])."
        )

    values = _to_plain_object(raw_values)
    if isinstance(values, dict):
        if "residues" in values:
            values = values.get("residues")
        else:
            raise ValueError("initializer.sampling.aa_set mapping must contain `residues`.")

    if isinstance(values, str):
        raw = values.strip()
        if not raw:
            raise ValueError("initializer.sampling.aa_set cannot be empty.")
        tokens = raw.replace(",", " ").split()
        residues = list(tokens[0]) if len(tokens) == 1 else tokens
    elif isinstance(values, (list, tuple, set)):
        residues = list(values)
    else:
        raise ValueError("initializer.sampling.aa_set must be a string, list, or dict with `residues`.")

    normalized = []
    seen = set()
    for residue in residues:
        aa = str(residue or "").strip().upper()
        if not aa:
            continue
        if len(aa) != 1 or aa not in CANONICAL_AMINO_ACIDS:
            raise ValueError(
                f"Invalid amino acid in initializer.sampling.aa_set: {residue!r}. "
                "Use one-letter canonical amino acids."
            )
        if aa in seen:
            continue
        seen.add(aa)
        normalized.append(aa)

    if not normalized:
        raise ValueError("initializer.sampling.aa_set has no valid amino acids after normalization.")
    return normalized


def _normalize_mask_fraction(raw_value) -> float:
    if raw_value is None:
        raise ValueError("initializer.sampling.method='mask_mix' requires `initializer.sampling.mask_fraction`.")
    try:
        mask_fraction = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"initializer.sampling.mask_fraction must be a number between 0 and 1, got {raw_value!r}."
        ) from exc
    if not math.isfinite(mask_fraction) or not 0.0 <= mask_fraction <= 1.0:
        raise ValueError(
            f"initializer.sampling.mask_fraction must be between 0 and 1 inclusive, got {raw_value!r}."
        )
    return mask_fraction


def _resolve_mask_mix_residue_set(args, init_cfg: dict[str, Any]) -> list[str]:
    raw_aa_set = init_cfg.get("aa_set")
    if raw_aa_set is not None:
        return _normalize_aa_set(raw_aa_set)

    excluded = {
        str(residue or "").strip().upper()
        for residue in (_to_plain_object(getattr(args, "exclude_AA", [])) or [])
        if str(residue or "").strip()
    }
    residues = [aa for aa in CANONICAL_AMINO_ACIDS if aa not in excluded]
    if not residues:
        raise ValueError(
            "initializer.sampling.method='mask_mix' has no available amino acids after applying exclude_AA."
        )
    return residues


def _resolve_aa_set_initializer_config(
    raw_values,
) -> tuple[list[str] | None, dict[int, list[str]]]:
    values = _to_plain_object(raw_values)
    if values is None:
        raise ValueError(
            "initializer.sampling.method='aa_set' requires `initializer.sampling.aa_set` (e.g. 'AGST' or {'segments': {'loop_1': 'GSTNQPD'}})."
        )

    if not isinstance(values, dict):
        return _normalize_aa_set(values), {}

    has_residues = "residues" in values and values.get("residues") is not None
    has_segments = "segments" in values and values.get("segments") is not None
    if not has_residues and not has_segments:
        raise ValueError(
            "initializer.sampling.aa_set mapping must contain `residues` and/or `segments`."
        )

    default_residues = (
        _normalize_aa_set(values.get("residues")) if has_residues else None
    )
    segment_overrides_raw = _to_plain_object(values.get("segments")) if has_segments else {}
    if segment_overrides_raw is None:
        segment_overrides_raw = {}
    if not isinstance(segment_overrides_raw, dict):
        raise ValueError("initializer.sampling.aa_set.segments must be a mapping of segment names to residue sets.")

    segment_residues_by_id: dict[int, list[str]] = {}
    for segment_ref, residues_raw in segment_overrides_raw.items():
        segment_name = str(segment_ref or "").strip()
        if not segment_name:
            raise ValueError("initializer.sampling.aa_set.segments contains an empty segment name.")
        segment = global_config.segments.get(segment_name)
        if segment is None:
            raise ValueError(
                f"initializer.sampling.aa_set.segments references unknown segment {segment_name!r}."
            )
        segment_residues_by_id[id(segment)] = _normalize_aa_set(residues_raw)

    return default_residues, segment_residues_by_id


def _collect_unique_random_protein_segments():
    plan = {}
    for proto_name, protomer in global_config.protomers.items():
        if protomer.type != ProtomerTypes.PROTEIN:
            continue

        locked = set(getattr(protomer, "locked_positions", frozenset()))
        segment_plan: dict[int, tuple[str, object, set[int]]] = {}
        for idx, segment_name in enumerate(protomer.components):
            segment = global_config.segments.get(segment_name)
            if segment is None:
                continue
            if not getattr(segment, "initialized_from_random", False):
                continue

            seg_slice = protomer.components_slices[idx]
            rel_mutable_positions = {
                int(pos - seg_slice.start)
                for pos in range(seg_slice.start, seg_slice.stop)
                if pos not in locked
            }
            if not rel_mutable_positions:
                continue

            segment_id = id(segment)
            if segment_id in segment_plan:
                prev_name, prev_segment, prev_positions = segment_plan[segment_id]
                segment_plan[segment_id] = (
                    prev_name,
                    prev_segment,
                    prev_positions & rel_mutable_positions,
                )
            else:
                segment_plan[segment_id] = (segment_name, segment, rel_mutable_positions)

        filtered = [
            (name, segment, sorted(rel_positions))
            for name, segment, rel_positions in segment_plan.values()
            if rel_positions
        ]
        if filtered:
            plan[proto_name] = filtered
    return plan


def _choose_weighted_amino_acid(weights_by_aa: dict[str, float]) -> str:
    residues = []
    weights = []
    for aa, weight in weights_by_aa.items():
        w = float(weight)
        if w <= 0:
            continue
        residues.append(aa)
        weights.append(w)
    if not residues:
        raise ValueError("PSSM row has no positive amino-acid weights.")
    return random.choices(residues, weights=weights, k=1)[0]


def _load_pssm_mapping(raw_pssm) -> dict[str, Any]:
    pssm_cfg = _to_plain_object(raw_pssm)
    if pssm_cfg is None:
        raise ValueError("initializer.sampling.method='pssm' requires `initializer.sampling.pssm`.")

    def _load_pssm_file(path_value) -> dict[str, Any]:
        p = pathlib.Path(str(path_value)).expanduser()
        if not p.exists():
            raise ValueError(f"initializer.sampling.pssm path does not exist: {p}")
        if p.suffix.lower() == ".json":
            payload = json.loads(p.read_text(encoding="utf-8"))
        else:
            payload = _to_plain_object(OmegaConf.load(str(p)))
        if not isinstance(payload, dict):
            raise ValueError(f"initializer.sampling.pssm file must contain a mapping: {p}")
        if isinstance(payload.get("protomers"), dict):
            return payload["protomers"]
        return payload

    if isinstance(pssm_cfg, str):
        return _load_pssm_file(pssm_cfg)

    if not isinstance(pssm_cfg, dict):
        raise ValueError("initializer.sampling.pssm must be a mapping, file path, or {'path': ...}.")

    loaded = {}
    if pssm_cfg.get("path"):
        loaded.update(_load_pssm_file(pssm_cfg["path"]))

    inline = pssm_cfg.get("protomers")
    if inline is None:
        inline = {
            k: v
            for k, v in pssm_cfg.items()
            if k not in {"path", "protomers", "format", "temperature"}
        }
    inline = _to_plain_object(inline)
    if isinstance(inline, dict):
        loaded.update(inline)

    if not loaded:
        raise ValueError("No protomer PSSM entries found in initializer.sampling.pssm.")
    return loaded


def _normalize_protomer_pssm_rows(rows_obj, *, protomer_name: str, expected_length: int):
    rows = _to_plain_object(rows_obj)
    if not isinstance(rows, list):
        raise ValueError(
            f"initializer.sampling.pssm[{protomer_name!r}] must be a list with one row per residue."
        )
    if len(rows) != expected_length:
        raise ValueError(
            f"initializer.sampling.pssm[{protomer_name!r}] length mismatch: expected {expected_length}, got {len(rows)}."
        )

    amino_acids = list(CANONICAL_AMINO_ACIDS)
    normalized_rows = []
    for idx, row in enumerate(rows):
        row = _to_plain_object(row)
        weights = {}
        if isinstance(row, dict):
            for aa, value in row.items():
                aa_norm = str(aa or "").strip().upper()
                if aa_norm not in amino_acids:
                    continue
                try:
                    weight = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid PSSM value at {protomer_name}[{idx}] for amino acid {aa_norm!r}: {value!r}"
                    ) from exc
                if weight > 0:
                    weights[aa_norm] = weight
        elif isinstance(row, (list, tuple)):
            if len(row) != len(amino_acids):
                raise ValueError(
                    f"initializer.sampling.pssm[{protomer_name!r}][{idx}] must have {len(amino_acids)} values "
                    f"(order: {''.join(amino_acids)})."
                )
            for aa, value in zip(amino_acids, row):
                try:
                    weight = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid PSSM value at {protomer_name}[{idx}] for amino acid {aa!r}: {value!r}"
                    ) from exc
                if weight > 0:
                    weights[aa] = weight
        else:
            raise ValueError(
                f"initializer.sampling.pssm[{protomer_name!r}][{idx}] must be dict or list, got {type(row).__name__}."
            )

        if not weights:
            raise ValueError(
                f"initializer.sampling.pssm[{protomer_name!r}][{idx}] has no positive amino-acid weights."
            )
        normalized_rows.append(weights)
    return normalized_rows


def _apply_aa_set_initializer(args) -> None:
    random_plan = _collect_unique_random_protein_segments()
    if not random_plan:
        logging.info("No randomly initialized protein segments detected for aa_set initialization.")
        return

    init_cfg = _initializer_config(args)
    if init_cfg.get("aa_set") is None:
        default_residues = [aa for aa in "ACDEFGHIKLMNPQRSTVWY" if aa not in global_config.exclude_AA]
        segment_residues_by_id = {}
    else:
        default_residues, segment_residues_by_id = _resolve_aa_set_initializer_config(init_cfg["aa_set"])
    if segment_residues_by_id:
        residues_label = "segment overrides"
        if default_residues is not None:
            residues_label = f"{''.join(default_residues)} + segment overrides"
    else:
        residues_label = "".join(default_residues or [])

    updated_segments = 0
    for _proto_name, segments in random_plan.items():
        for segment_name, segment, mutable_positions in segments:
            residues = segment_residues_by_id.get(id(segment), default_residues)
            if residues is None:
                continue
            tokens = list(segment.sequence)
            for rel in mutable_positions:
                masked = "x_fraction" in init_cfg and random.random() < float(init_cfg["x_fraction"])
                tokens[int(rel)] = "X" if masked else random.choice(residues)
            segment.sequence = "".join(tokens)
            segment.initialized_from_random = False
            updated_segments += 1

    logging.info(
        "Reinitialized %d protein segment(s) with aa_set initializer (%s).",
        updated_segments,
        residues_label,
    )


def _apply_mask_mix_initializer(args) -> None:
    random_plan = _collect_random_protein_segments()
    if not random_plan:
        logging.info("No randomly initialized protein segments detected for mask_mix initialization.")
        return

    init_cfg = _initializer_config(args)
    mask_fraction = _normalize_mask_fraction(init_cfg.get("mask_fraction"))
    residues = _resolve_mask_mix_residue_set(args, init_cfg)

    updated_segments = 0
    total_masked = 0
    for _proto_name, segments in random_plan.items():
        protomer_positions = [pos for _name, _slice, mutable_positions in segments for pos in mutable_positions]
        mask_count = round(len(protomer_positions) * mask_fraction)
        masked_positions = (
            set(random.sample(protomer_positions, k=mask_count)) if mask_count else set()
        )
        for segment_name, seg_slice, mutable_positions in segments:
            segment = global_config.segments.get(segment_name)
            if segment is None:
                continue
            tokens = list(segment.sequence)
            for pos in mutable_positions:
                rel = int(pos - seg_slice.start)
                tokens[rel] = "X" if pos in masked_positions else random.choice(residues)
            segment.sequence = "".join(tokens)
            segment.initialized_from_random = False
            updated_segments += 1
        total_masked += mask_count

    logging.info(
        "Reinitialized %d protein segment(s) with mask_mix initializer (%d masked positions, aa_set=%s).",
        updated_segments,
        total_masked,
        "".join(residues),
    )


def _apply_pssm_initializer(args) -> None:
    random_plan = _collect_random_protein_segments()
    if not random_plan:
        logging.info("No randomly initialized protein segments detected for PSSM initialization.")
        return

    init_cfg = _initializer_config(args)
    pssm_mapping = _load_pssm_mapping(init_cfg.get("pssm"))

    missing = [name for name in random_plan if name not in pssm_mapping]
    if missing:
        raise ValueError(
            "initializer.sampling.pssm is missing protomer entries for: " + ", ".join(sorted(missing))
        )

    updated_segments = 0
    for proto_name, segments in random_plan.items():
        protomer = global_config.protomers.get(proto_name)
        if protomer is None:
            continue
        rows = _normalize_protomer_pssm_rows(
            pssm_mapping[proto_name],
            protomer_name=proto_name,
            expected_length=protomer.length,
        )
        for segment_name, seg_slice, mutable_positions in segments:
            segment = global_config.segments.get(segment_name)
            if segment is None:
                continue
            tokens = list(segment.sequence)
            for pos in mutable_positions:
                rel = int(pos - seg_slice.start)
                tokens[rel] = _choose_weighted_amino_acid(rows[int(pos)])
            segment.sequence = "".join(tokens)
            segment.initialized_from_random = False
            updated_segments += 1

    logging.info("Reinitialized %d protein segment(s) with PSSM initializer.", updated_segments)


def _resolve_dplm_runner_config(args) -> dict[str, Any]:
    from astrolabe.initializers.config import dplm_runner_configuration
    return dplm_runner_configuration(args, resolve=True)


def _apply_dplm_initializer(args):
    """One seed-bound native bank per protomer, with no redraw or raw fallback."""
    runner_conf = _resolve_dplm_runner_config(args)
    if not runner_conf:
        raise ValueError("generator=dplm requires a configured DPLM runner")
    if runner_conf.get("quality_filter_fallback_to_raw") or int(runner_conf.get("quality_filter_max_rounds", 1)) > 1:
        raise ValueError("DPLM initialization does not support fallback or repeated quality-filter sampling")
    if int(runner_conf.get("quality_filter_attempt_num_samples", 0)):
        raise ValueError("Set DPLM num_samples explicitly; quality_filter_attempt_num_samples is unsupported")
    if not runner_conf.get("daemon", True):
        raise ValueError("DPLM initialization requires daemon=true for seed-bound request receipts")
    count = runner_conf.get("num_samples", 1)
    if type(count) is not int or count < 1:
        raise ValueError("DPLM initialization num_samples must be a positive integer")
    plan = _collect_random_protein_segments()
    if not plan:
        raise ValueError("DPLM initialization requires mutable protein segments declared with numeric lengths")
    runner_conf.setdefault("work_dir", str(pathlib.Path(args.raw_model_results_dir) / "DPLM_init"))
    q_cfg = build_quality_filter_config(runner_conf.get("quality_filter") or {})
    runner = DPLMRunner(runner_conf)
    updates = {}
    native = []
    path = pathlib.Path(args.out_dir) / "dplm_initialization.json"
    component = {"generator": "dplm", "status": "started", "requests": native}
    active_error = None
    try:
        for index, (proto_name, segments) in enumerate(plan.items()):
            protomer = global_config.protomers[proto_name]
            masked = list(protomer.sequence)
            for _name, _slice, positions in segments:
                for position in positions:
                    masked[position] = "<mask>"
            task = {"name": proto_name, "masked_sequence": "".join(masked), "num_samples": count}
            native_seed = int(args.seed) + index
            request = {"protomer": proto_name, "seed": native_seed, "sample_count": count,
                       "masked_sequence": task["masked_sequence"], "status": "started"}
            native.append(request)
            samples, receipts = runner.design_proposal_bank(task, seed=native_seed)
            request.update(status="received", samples=list(samples), receipts=list(receipts))
            if len(samples) != count:
                raise ValueError(f"DPLM {proto_name}: requested {count} samples, received {len(samples)}")
            accepted = samples
            if runner_conf.get("quality_filter_enable", True):
                accepted, _ = filter_dplm_sequences(samples, cfg=q_cfg, expected_length=protomer.length)
            if not accepted:
                raise ValueError(f"DPLM {proto_name}: no sample passed quality filtering; no redraw")
            selected = accepted[0]
            if len(selected) != protomer.length or set(selected) - set("ACDEFGHIKLMNPQRSTVWY"):
                raise ValueError(f"DPLM {proto_name}: invalid native sequence length/alphabet")
            mutable = {position for _name, _slice, positions in segments for position in positions}
            if any(selected[position] != residue for position, residue in enumerate(protomer.sequence) if position not in mutable):
                raise ValueError(f"DPLM {proto_name}: native output changed fixed/context residues")
            if any(len({selected[position] for position in group}) > 1 for group in protomer.tied_positions):
                raise ValueError(f"DPLM {proto_name}: native output violates tied positions")
            request.update(status="selected", selected_sample_index=samples.index(selected))
            for name, segment_slice, positions in segments:
                segment = global_config.segments[name]
                proposed = list(segment.sequence)
                for position in positions:
                    proposed[position - segment_slice.start] = selected[position]
                value = "".join(proposed)
                identity = id(segment)
                if identity in updates and updates[identity][1] != value:
                    raise ValueError(f"DPLM produced inconsistent values for shared segment {name!r}")
                updates[identity] = (name, value)
        component["status"] = "completed"
    except BaseException as error:
        from astrolabe.design.runtime import outcome_is_unknown
        active_error = error
        component.update(status="unknown" if outcome_is_unknown(error) else "failed",
                         error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            runner.shutdown()
        except BaseException as error:
            component["cleanup_error"] = f"{type(error).__name__}: {error}"
            if active_error is None:
                component["status"] = "failed"
                raise
            active_error.add_note(f"DPLM cleanup also failed: {error}")
        finally:
            path.write_text(json.dumps(component, indent=2) + "\n")
    for name, sequence in updates.values():
        segment = global_config.segments[name]
        segment.sequence = sequence
        segment.initialized_from_random = False
    from astrolabe.initializers.base import InitializerResult
    return InitializerResult(mode="generator", manifest_path=path)


def reinitialize_random_segments_with_dplm(args) -> None:
    if not getattr(args, "reinitialize_random_segments_with_dplm", False):
        return
    from astrolabe.initializers.config import normalize_construction_config
    normalize_construction_config(args)
    apply_initializer(args, mutators=global_config.mutators)


def build_initializer(args, *, mutators=None):
    """Build the configured initializer implementation."""
    mode = _resolve_initializer_mode(args)
    from astrolabe.initializers.registry import (
        InitializerRegistry,
        construct_initializer,
    )

    registration = InitializerRegistry.get(mode)
    if registration.requires_mutators_for(args) and mutators is None:
        raise ValueError(
            f"initializer.kind={mode!r} requires initialized mutators."
        )
    segment_plan = (
        _collect_mutable_protein_segments()
        if registration.uses_segment_plan
        else {}
    )
    return construct_initializer(
        mode,
        args=args,
        mutators=mutators,
        segment_plan=segment_plan,
        callbacks={
            "sequence_sampling": _apply_sequence_sampling_initializer,
            "dplm": _apply_dplm_initializer,
            "aa_set": _apply_aa_set_initializer,
            "mask_mix": _apply_mask_mix_initializer,
            "pssm": _apply_pssm_initializer,
        },
    )


def _apply_sequence_sampling_initializer(args):
    sampling = _initializer_config(args)
    method = sampling.get("method", "random")
    if method == "random":
        return  # Numeric Segment construction already consumed the run RNG.
    callbacks = {"aa_set": _apply_aa_set_initializer,
                 "mask_mix": _apply_mask_mix_initializer, "pssm": _apply_pssm_initializer}
    if method == "aa_set" and sampling.get("aa_set") is None and "x_fraction" not in sampling:
        return  # All permitted amino acids, as in numeric Segment sampling.
    return callbacks[method](args)


def apply_initializer(args, *, mutators=None):
    """Apply once; every construction attempt retains a bounded receipt."""
    mode = _resolve_initializer_mode(args)
    receipt = pathlib.Path(args.out_dir) / "initialization.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        raise RuntimeError(f"Initialization already has a receipt at {receipt}; it cannot authorize an automatic replay")
    before = {name: proto.sequence for name, proto in global_config.protomers.items()}
    run_id = global_config.build_runtime_context().run_id
    numeric_sampling = mode == "sequence_sampling" or args.initializer.get("generator") == "dplm"
    site_plan = (_collect_unique_random_protein_segments() if numeric_sampling
                 else _collect_mutable_protein_segments())
    if numeric_sampling:
        mutable_sites = sum(len(positions) for segments in site_plan.values()
                            for _name, _segment, positions in segments)
    else:
        sites = set()
        for segments in site_plan.values():
            for name, segment_slice, positions in segments:
                sites.update((id(global_config.segments[name]), int(position - segment_slice.start)) for position in positions)
        mutable_sites = len(sites)
    record = {
        "protocol": "astrolabe.initialization.v1", "kind": mode,
        "candidate_id": f"{run_id}:initial", "run_id": run_id,
        "seed": args.seed, "attempt": 0, "candidate_count": 1,
        "budget": {"initial_candidate_limit": 1, "mutable_site_count": mutable_sites,
                   "search_steps_charged": 0, "search_mutations_charged": 0,
                   "native_sample_budget_source": "effective initializer/Mutator settings in config.yaml and component receipts"},
        "configuration": OmegaConf.to_container(args.initializer, resolve=True),
        "input_sequences": before, "status": "started",
    }
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    try:
        initializer = build_initializer(args, mutators=mutators)
        with event_span(logger=logger, component="initializer", alias=mode,
                        stage="initialization", step=0, detail=initializer.__class__.__name__) as span:
            result = initializer.apply()
            sequences = {name: proto.sequence for name, proto in global_config.protomers.items()}
            result = replace(result, sequences=sequences)
            span.finish(artifact=result.structure_path or receipt, result=mode, sequence_count=len(sequences))
        record.update(status="completed", sequences=sequences,
                      structure_path=str(result.structure_path) if result.structure_path else None,
                      component_manifest=str(result.manifest_path) if result.manifest_path else None)
    except BaseException as error:
        from astrolabe.design.runtime import outcome_is_unknown
        record.update(status="unknown" if outcome_is_unknown(error) else "failed",
                      error=f"{type(error).__name__}: {error}",
                      partial_sequences={name: proto.sequence for name, proto in global_config.protomers.items()})
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        raise
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return replace(result, manifest_path=receipt)


def _uses_alphafold3_evaluator(args, stage_manager, *, current_only=False) -> bool:
    evaluator = getattr(args, "evaluator", None)
    if evaluator is None:
        return False

    if isinstance(evaluator, dict) or OmegaConf.is_dict(evaluator):
        terms = evaluator.get("evaluator_terms")
    else:
        terms = getattr(evaluator, "evaluator_terms", None)

    if terms is None:
        raise ValueError(
            "Invalid `evaluator` config: expected mapping with `evaluator_terms`."
        )
    if not (isinstance(terms, dict) or OmegaConf.is_dict(terms)):
        raise ValueError(
            "Invalid `evaluator.evaluator_terms`: expected mapping of alias -> config."
        )

    used_aliases: set[str] = set()
    default_alias = getattr(stage_manager.default_setting, "evaluator", None)

    units = (
        [stage_manager.current_setting]
        if current_only
        else getattr(stage_manager, "stage_args", {}).values()
    )
    for unit in units:
        alias = getattr(unit, "evaluator", None) or default_alias
        if alias:
            used_aliases.add(str(alias))
        gate = getattr(unit, "transition_consistency_gate", None)
        gate_alias = getattr(gate, "evaluator", None) if gate is not None else None
        if gate_alias:
            used_aliases.add(str(gate_alias))

    if not used_aliases:
        raise ValueError(
            "No evaluator aliases were selected by stages; expected at least one alias."
        )

    for alias in used_aliases:
        conf = terms.get(alias)
        if conf is None:
            available = sorted(str(k) for k, v in terms.items() if v is not None)
            raise ValueError(
                f"Stage-selected evaluator alias {alias!r} is not defined. "
                f"Available aliases: {available}."
            )
        if not (isinstance(conf, dict) or OmegaConf.is_dict(conf)):
            raise ValueError(
                f"Invalid evaluator term for alias {alias!r}: expected mapping, got {type(conf).__name__}."
            )
        if str(conf.get("_type") or "").lower() == "alphafold3":
            return True
    return False


def calculate_token_numbers(inputs: Dict[str, "Input"]) -> Dict[str, int]:
    """
    Calculate token numbers for each input oligomer.

    This is used as a best-effort fallback for evaluator bucket selection.

    We intentionally derive token counts from the same tokenization logic used by
    AF3 featurisation, because it accounts for non-polymer chains (e.g. small-
    molecule ligands) as well as polymers.

    NOTE: AF3's vendor cleaning drops chains whose sequence is entirely unknown
    (`X...X`). We treat that as an intentional masked initialization, so token
    counting uses the same compatibility patch as evaluator featurisation.
    """
    try:
        from alphafold3.constants import chemical_components
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "AlphaFold3 evaluator selected but AF3 featurisation deps are missing. "
            "Fix the env (recommended: `gh doctor --strict --task <task>`), or switch evaluator."
        ) from exc

    def count_tokens(*, fold_input, ccd) -> int:
        # Avoid calling the full AF3 pipeline (MSA/templates/etc). We only need
        # the token count used for bucketing, which is computed right after
        # structure cleaning and tokenization.
        from alphafold3.model import features
        from alphafold3.model.pipeline import inter_chain_bonds
        from alphafold3.model.pipeline import pipeline as pipeline_lib
        from alphafold3.model.pipeline import structure_cleaning

        config = pipeline_lib.WholePdbPipeline.Config()
        logging_name = getattr(fold_input, "name", "<input>")

        struct = fold_input.to_structure(ccd=ccd)
        cleaned_struc, _cleaning_metadata = structure_cleaning.clean_structure(
            struct,
            ccd=ccd,
            drop_non_standard_atoms=True,
            drop_missing_sequence=True,
            filter_clashes=config.filter_clashes,
            filter_crystal_aids=config.filter_crystal_aids,
            filter_waters=True,
            filter_hydrogens=True,
            filter_leaving_atoms=config.drop_ligand_leaving_atoms,
            only_glycan_ligands_for_leaving_atoms=True,
            covalent_bonds_only=True,
            remove_polymer_polymer_bonds=True,
            remove_bad_bonds=True,
            remove_nonsymmetric_bonds=config.remove_nonsymmetric_bonds,
        )
        if cleaned_struc.num_chains == 0:
            raise pipeline_lib.MmcifNumChainsError(f"{logging_name}: No chains in structure!")

        polymer_ligand_bonds, ligand_ligand_bonds = (
            inter_chain_bonds.get_polymer_ligand_and_ligand_ligand_bonds(
                cleaned_struc,
                only_glycan_ligands=False,
                allow_multiple_bonds_per_atom=True,
            )
        )
        if ligand_ligand_bonds is not None and not ligand_ligand_bonds.atom_name.size:
            ligand_ligand_bonds = None
        if polymer_ligand_bonds is not None and not polymer_ligand_bonds.atom_name.size:
            polymer_ligand_bonds = None

        _empty_output_struc, flat_output_layout = (
            structure_cleaning.create_empty_output_struc_and_layout(
                struc=cleaned_struc,
                ccd=ccd,
                polymer_ligand_bonds=polymer_ligand_bonds,
                ligand_ligand_bonds=ligand_ligand_bonds,
                drop_ligand_leaving_atoms=config.drop_ligand_leaving_atoms,
            )
        )
        all_tokens, _all_token_atoms_layout, _standard_token_idxs = features.tokenizer(
            flat_output_layout,
            ccd=ccd,
            max_atoms_per_token=config.max_atoms_per_token,
            flatten_non_standard_residues=config.flatten_non_standard_residues,
            logging_name=logging_name,
        )
        return int(len(all_tokens.atom_name))

    from astrolabe.utils.af3_compat import (
        allow_all_x_protein_chains_during_featurisation,
        to_af3_input,
    )

    num_tokens: dict[str, int] = {}
    for oligo_name, input_data in inputs.items():
        af3_input = to_af3_input(input_data)
        ccd = chemical_components.Ccd(user_ccd=af3_input.user_ccd)
        with allow_all_x_protein_chains_during_featurisation(af3_input):
            token_count = count_tokens(fold_input=af3_input, ccd=ccd)
        num_tokens[oligo_name] = int(token_count)

    return num_tokens


def _needs_molfile_to_params(args) -> bool:
    if not bool(getattr(args, "enable_pyrosetta", False)):
        return False
    has_smiles_or_ccd = any(
        p.type in (ProtomerTypes.SMILES, ProtomerTypes.CCD)
        for p in global_config.protomers.values()
    )
    has_nonstandard_aliases = bool(getattr(global_config, "nonstandard_aliases", {}) or {})
    return bool(has_smiles_or_ccd or has_nonstandard_aliases)


def _init_pyrosetta_runtime(structure_files=None) -> None:
    setup_extra_residues(structure_files=structure_files)
    try:
        from contextlib import redirect_stderr, redirect_stdout

        import pyrosetta  # type: ignore
        from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

        with open(os.devnull, "w") as fnull:
            with redirect_stdout(fnull), redirect_stderr(fnull):
                param_files = list(
                    pathlib.Path(global_config.out_dir).glob("raw_model_results/*.params")
                )
                extra_res = (
                    f" -extra_res_fa {' '.join(str(i) for i in param_files)}"
                    if param_files
                    else ""
                )
                init_opts = f"-ignore_zero_occupancy false -mute all -beta{extra_res}"

                from astrolabe.startup_dependencies import dalphaball_init_options

                init_opts = dalphaball_init_options(init_opts)

                ensure_pyrosetta_initialized(pyrosetta, init_opts, params=param_files)
    except Exception as exc:
        raise RuntimeError(f"PyRosetta init failed: {type(exc).__name__}: {exc}") from exc


def _loss_computer_needs_complex_poses(loss_computer: LossEngine | None) -> bool:
    """Return whether active loss specs require PyRosetta-backed poses."""
    if loss_computer is None:
        return False
    for spec_tuple in getattr(loss_computer, "loss_specs", {}).values():
        if not spec_tuple:
            continue
        spec_name = spec_tuple[0]
        if spec_name in PYROSETTA_LOSS_TYPES:
            return True
        loss_func = spec_tuple[1] if len(spec_tuple) > 1 else None
        code = getattr(loss_func, "__code__", None)
        if code is not None and "_require_pyrosetta" in code.co_names:
            return True
    return False


def _loss_computer_needs_pyrosetta_runtime(loss_computer: LossEngine | None) -> bool:
    return bool(
        _loss_computer_needs_complex_poses(loss_computer)
        or _loss_computer_needs_post_eval_hook(loss_computer)
    )


def _loss_computer_specs(loss_computer: LossEngine | None) -> set[str]:
    if loss_computer is None:
        return set()
    specs = set()
    for spec_tuple in getattr(loss_computer, "loss_specs", {}).values():
        if spec_tuple:
            specs.add(str(spec_tuple[0]))
    return specs


def _loss_computer_needs_post_eval_hook(loss_computer: LossEngine | None) -> bool:
    return bool(_loss_computer_specs(loss_computer).intersection(POST_EVAL_HOOK_LOSS_TYPES))


def _global_config_bool(name: str, default: bool = False) -> bool:
    try:
        return bool(getattr(global_config, name))
    except RuntimeError:
        return default


def _sync_enable_pyrosetta_from_loss_computer(
    args,
    loss_computer: LossEngine | None,
) -> bool:
    if not _loss_computer_needs_pyrosetta_runtime(loss_computer):
        return False
    if not bool(getattr(args, "enable_pyrosetta", False)):
        setattr(args, "enable_pyrosetta", True)
    if not _global_config_bool("enable_pyrosetta", False):
        try:
            global_config.update_const("enable_pyrosetta", True)
        except RuntimeError:
            pass
    return True


def _evaluation_result_needs_complex_poses(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
) -> bool:
    if bool(getattr(args, "skip_complex_poses", False)):
        return False
    if getattr(evaluation_result, "complex_poses", None) is not None:
        return False
    return bool(
        getattr(args, "enable_pyrosetta", False)
        or _global_config_bool("enable_pyrosetta", False)
        or per_residue_scores_requires_complex_poses(getattr(args, "per_residue_scores", None))
        or _loss_computer_needs_complex_poses(loss_computer)
    )


def _current_loss_computer(loss_computer: LossEngine | None) -> LossEngine | None:
    if loss_computer is not None:
        return loss_computer
    try:
        return global_config.get_const("loss_computer")
    except RuntimeError:
        return None


def _needs_sample_loss_evidence(loss_computer, inputs) -> bool:
    requires_evidence = getattr(_current_loss_computer(loss_computer), "needs_sample_loss_evidence", None)
    return callable(requires_evidence) and requires_evidence(inputs)


def _ensure_evaluation_complex_poses(
    args,
    evaluation_result,
    loss_computer: LossEngine | None = None,
):
    loss_computer = _current_loss_computer(loss_computer)
    _sync_enable_pyrosetta_from_loss_computer(args, loss_computer)
    if not _evaluation_result_needs_complex_poses(args, evaluation_result, loss_computer):
        return evaluation_result
    _init_pyrosetta_runtime(structure_files=evaluation_result.complex_paths)
    evaluation_result.complex_poses = ComplexPoses.construct_complex_poses(
        evaluation_result
    )
    return evaluation_result


def _attach_evaluation_per_residue_scores(args, evaluation_result):
    cfg = getattr(args, "per_residue_scores", None)
    if not per_residue_scores_enabled(cfg):
        return evaluation_result
    return attach_per_residue_scores(evaluation_result, cfg)


def _finalize_evaluation_result(args, evaluation_result, loss_computer: LossEngine | None = None):
    evaluation_result = _ensure_evaluation_complex_poses(
        args,
        evaluation_result,
        loss_computer,
    )
    return _attach_evaluation_per_residue_scores(args, evaluation_result)


def _post_eval_hook_config(args, loss_computer: LossEngine | None = None):
    raw = getattr(args, "post_eval_hooks", None)
    try:
        raw = OmegaConf.to_container(raw, resolve=True)
    except Exception:
        pass
    if raw in (None, {}, "null", "None"):
        raw = None
    if raw is None and _loss_computer_needs_post_eval_hook(loss_computer):
        return {"rosetta_minimize": {"enabled": True, "mode": "repack"}}
    if not isinstance(raw, dict):
        return None
    hook = raw.get("rosetta_minimize") or raw.get("rosetta_repack")
    if hook in (None, {}, "null", "None"):
        return None
    if not isinstance(hook, dict):
        raise ValueError("post_eval_hooks.rosetta_minimize must be a mapping.")
    if not bool(hook.get("enabled", False)):
        return None
    return {"rosetta_minimize": hook}


def _apply_post_eval_hooks(
    args,
    evaluation_result,
    *,
    runtime_config: Dict,
    loss_computer: LossEngine | None = None,
    evaluator=None,
):
    if getattr(evaluator, "preserves_generated_coordinates", False):
        return evaluation_result
    hook_config = _post_eval_hook_config(args, loss_computer)
    if hook_config is None:
        return evaluation_result
    hook = hook_config["rosetta_minimize"]
    from astrolabe.post_eval_hooks import rosetta_minimize

    scheduling = _evaluation_scheduling_config(args)
    if not bool(_config_get(scheduling, "overlap_cpu_postprocess", False)):
        _init_pyrosetta_runtime(structure_files=evaluation_result.complex_paths)
    step = int(runtime_config.get("step", getattr(global_config, "step", 0)) or 0)
    out_dir = global_config.out_dir / "structures" / "post_eval_hooks"
    evaluation_result = rosetta_minimize.apply_rosetta_minimize_hook(
        evaluation_result,
        hook,
        out_dir=out_dir,
        step=step,
    )
    # Paths changed; any old pose cache on this Scores object is stale.
    evaluation_result.complex_poses = None
    candidates = getattr(evaluation_result, "candidate_scores", None)
    if candidates:
        updated_candidates = []
        for idx, candidate in enumerate(candidates):
            candidate = rosetta_minimize.apply_rosetta_minimize_hook(
                candidate,
                hook,
                out_dir=out_dir / "candidates" / f"candidate_{idx:03d}",
                step=step,
            )
            candidate.complex_poses = None
            updated_candidates.append(candidate)
        evaluation_result.candidate_scores = updated_candidates
    return evaluation_result


def _standard_scores_field_names() -> set[str]:
    # Historical wire vocabulary, never the merge implementation.
    return Scores.score_field_names()


def _merge_standard_scores(results: list[Scores]) -> Scores:
    return Scores.merge(results)


def _should_evaluate_oligomers_incrementally(
    args,
    oligo_names: list[str] | None,
    loss_computer: LossEngine | None,
) -> bool:
    if not oligo_names or len(oligo_names) <= 1:
        return False
    return _post_eval_hook_config(args, loss_computer) is not None


@dataclass(frozen=True)
class PreparedPipelineState:
    """Model-free legacy preparation shared by both initialization paths."""

    runtime_context: Any
    initializer_mode: str
    mutators: Any = None
    initializer_result: Any = None
    initializer_pending: bool = False
    # The store identity already separates runs. This latch owns one attempt
    # to advance the prepared inputs, including failure after partial work.
    _progress: dict = field(default_factory=lambda: {"phase": "prepared"}, compare=False)

    @property
    def initialization_state(self):
        return self._progress["phase"]

    def begin_initialization(self):
        self.runtime_context.require_current()
        if self.initialization_state != "prepared":
            raise RuntimeError(f"Pipeline initialization is {self.initialization_state}")
        self._progress["phase"] = "initializing"

    def finish_initialization(self, error=None):
        self._progress["phase"] = "failed" if error is not None else "input_ready"
        if error is not None:
            self._progress["error"] = repr(error)


def prepare_pipeline_state(
    args,
    *,
    apply_initialization: bool = True,
) -> PreparedPipelineState:
    """Run the legacy prelude without constructing evaluators or predictors."""

    from astrolabe.initializers.config import normalize_construction_config
    normalize_construction_config(args)
    initialize_global_config(args)
    resource_owner = ResourceOwner()
    global_config.init_const("resource_owner", resource_owner)
    global_config.init_const(
        "evaluation_journal", EvaluationJournal(str(pathlib.Path(args.out_dir).resolve()))
    )
    runtime_context = global_config.build_runtime_context()
    setup_protomers(args)
    apply_cyclization(args)
    from astrolabe.structure_references import StructureReferences
    global_config.init_const("structure_references", StructureReferences(OmegaConf.to_container(args.structure_references, resolve=True)))
    if args.initializer.kind == "from_mutator":
        # Validate the selected reference before constructing its native Mutator.
        global_config.structure_references.resolve(args.initializer.structure).validate_sequences()

    mode = _resolve_initializer_mode(args)
    from astrolabe.initializers.registry import InitializerRegistry

    registration = InitializerRegistry.get(mode)
    if registration.requires_mutators_for(args):
        return PreparedPipelineState(
            runtime_context=runtime_context,
            initializer_mode=mode,
            initializer_pending=True,
        )

    initializer_result = (
        apply_initializer(args)
        if apply_initialization
        else None
    )
    global_config.init_const("initializer_result", initializer_result)
    return PreparedPipelineState(
        runtime_context=runtime_context,
        initializer_mode=mode,
        initializer_result=initializer_result,
    )


def _initialize_pipeline_math(args, prepared):
    """Build loss and stage math without constructing model owners."""
    loss_computer = LossEngine(
        args.loss,
        runtime_context=prepared.runtime_context,
    )
    global_config.init_const("loss_computer", loss_computer)
    stage_manager = StageManager(
        args.stages,
        loss_computer=loss_computer,
        runtime_context=prepared.runtime_context,
    )
    _sync_enable_pyrosetta_from_loss_computer(args, loss_computer)
    global_config.init_const("stage_manager", stage_manager)
    _validate_nonstandard_backend_compat(args, stage_manager)
    return loss_computer, stage_manager


def _initialize_pipeline_inputs(
    args, loss_computer, stage_manager, *, include_predockers=True
):
    """Initialize inputs and tool context after the selected scientific prelude."""
    inputs = construct_standard_input(stage_manager.current_oligo, args.seed)

    # Setup token numbers
    num_tokens = {}
    if _uses_alphafold3_evaluator(args, stage_manager, current_only=True):
        num_tokens = calculate_token_numbers(
            construct_standard_input(stage_manager.all_oligos, args.seed)
        )
    global_config.init_const("num_tokens", num_tokens)
    global_config.set_variable("step", 0)

    if include_predockers:
        initialize_predockers(args.predocker,
                              resource_owner=global_config.get_const("resource_owner"))
    else:
        global_config.init_const("predockers", {})
    # -------------------------
    global_config.init_const("obabel_path", args.obabel_path)
    needs_molfile_to_params = _needs_molfile_to_params(args)
    if needs_molfile_to_params:
        if OmegaConf.is_missing(args, "molfile_to_params") or not args.molfile_to_params:
            raise ValueError(
                "Missing `molfile_to_params`. This is required when `enable_pyrosetta=true` "
                "and the design includes SMILES/CCD protomers. Set GH_MOLFILE_TO_PARAMS to "
                "point to Rosetta's molfile_to_params.py, or disable PyRosetta / remove ligands."
            )
        global_config.init_const("molfile_to_params", args.molfile_to_params)
    else:
        # Avoid resolving missing mandatory values for tasks that don't need Rosetta.
        global_config.init_const("molfile_to_params", None)
    global_config.init_const("dssp_path", getattr(args, "dssp_path", None))
    global_config.init_const("usalign_path", getattr(args, "usalign_path", None))
    global_config.init_const("ananas_path", getattr(args, "ananas_path", None))
    selection = getattr(args, "reference_selection", None)
    if selection is not None and bool(selection.get("hotspot_gate", {}).get("enabled", False)):
        _init_pyrosetta_runtime()
    reference_selection = build_reference_selection(
        selection,
        loss_computer=loss_computer,
    )
    global_config.init_const("reference_selection", reference_selection)

    # Materialize standalone ligand files before the first RF3 evaluation so
    # fixed_ligand inputs can use a complete conformer source instead of a
    # truncated residue copied from the complex structure.
    if needs_molfile_to_params:
        setup_extra_residues(ligand_resnames=getattr(args, "ligand_resnames", None))

    return inputs


def prepare_pipeline_math(args, prepared):
    """Prepare static native math while model initialization remains deferred."""
    if prepared.initializer_pending:
        raise ValueError("Model-dependent initializer must finish before pipeline math")
    predocker = getattr(args, "predocker", None)
    if predocker is not None and predocker.get("predocker_terms"):
        raise ValueError("Deferred pipeline math requires an empty predocker selection")
    prepared.begin_initialization()
    try:
        loss_computer, stage_manager = _initialize_pipeline_math(args, prepared)
        inputs = _initialize_pipeline_inputs(
            args, loss_computer, stage_manager, include_predockers=False
        )
    except BaseException as error:
        prepared.finish_initialization(error)
        raise
    prepared.finish_initialization()
    return loss_computer, stage_manager, inputs


class LazyEvaluatorMap(Mapping):
    """Keep configured aliases available and construct each evaluator on demand."""

    def __init__(self, evaluator_conf, raw_model_results_dir, oligo_names, *, enabled_aliases=None):
        self._config = copy.deepcopy(evaluator_conf)
        self._runtime_context = global_config.build_runtime_context()
        self._output_dir = raw_model_results_dir
        self._oligo_names = oligo_names
        enabled = set(enabled_aliases) if enabled_aliases is not None else None
        self._aliases = tuple(
            alias
            for alias, conf in evaluator_conf.evaluator_terms.items()
            if conf is not None
            and conf.get("_type")
            and (enabled is None or alias in enabled)
        )
        self._instances = {}
        self._failed = {}
        self._constructing = set()
        self._construction_lock = threading.RLock()

    def __getitem__(self, alias):
        if alias not in self._aliases:
            raise KeyError(alias)
        with self._construction_lock:
            self._runtime_context.require_current()
            if alias not in self._instances:
                from astrolabe.evaluator_startup import initialization_options

                _workers, initialization_seed = initialization_options(self._config)
                selected = self._aliases if initialization_seed is not None else (alias,)
                for name in selected:
                    if name in self._failed:
                        raise RuntimeError(f"Evaluator {name!r} initialization failed; use a new owner") from self._failed[name]
                    if name in self._constructing:
                        raise RuntimeError(f"Evaluator {name!r} initialization is already in progress")
                try:
                    resource_owner = global_config.get_const("resource_owner")
                except RuntimeError:
                    resource_owner = None
                self._constructing.update(selected)
                try:
                    constructed = construct_evaluators(
                        self._config,
                        self._output_dir,
                        self._oligo_names,
                        enabled_aliases=list(selected),
                        resource_owner=resource_owner,
                    )
                    self._instances.update(constructed)
                except BaseException as error:
                    self._failed.update((name, error) for name in selected)
                    raise
                finally:
                    self._constructing.difference_update(selected)
            return self._instances[alias]

    def __iter__(self):
        return iter(self._aliases)

    def __len__(self):
        return len(self._aliases)

    def __contains__(self, alias):
        return alias in self._aliases

    def constructed_items(self):
        """Enumerate live resources without constructing unused evaluators."""
        with self._construction_lock:
            return tuple(self._instances.items())


def load_pipeline_components(
    args,
    prepared: PreparedPipelineState,
    *,
    evaluator_factory=None,
) -> Tuple[Any, Any, Any, Dict[str, "Input"]]:
    """Construct the remaining pipeline components in the legacy order."""

    if not isinstance(prepared, PreparedPipelineState):
        raise TypeError("prepared must be a PreparedPipelineState")
    prepared.begin_initialization()
    try:
        result = _load_pipeline_components(args, prepared, evaluator_factory=evaluator_factory)
    except BaseException as error:
        prepared.finish_initialization(error)
        raise
    prepared.finish_initialization()
    return result


def _load_pipeline_components(args, prepared, *, evaluator_factory=None):
    mutators = prepared.mutators
    if prepared.initializer_pending:
        mutators = build_mutators(args.mutator, args.raw_model_results_dir,
                                  resource_owner=global_config.get_const("resource_owner"))
        global_config.init_const("mutators", mutators)
        initializer_result = apply_initializer(args, mutators=mutators)
        global_config.init_const("initializer_result", initializer_result)

    # Initialize components
    if mutators is None:
        mutators = build_mutators(args.mutator, args.raw_model_results_dir,
                                  resource_owner=global_config.get_const("resource_owner"))
        global_config.init_const("mutators", mutators)
    loss_computer, stage_manager = _initialize_pipeline_math(args, prepared)
    evaluators = (evaluator_factory or LazyEvaluatorMap)(
        args.evaluator,
        args.raw_model_results_dir,
        stage_manager.all_oligos,
        enabled_aliases=getattr(args.evaluator, "enabled_aliases", None),
    )
    global_config.init_const("evaluators", evaluators)

    inputs = _initialize_pipeline_inputs(args, loss_computer, stage_manager)
    return loss_computer, stage_manager, inputs


def initialize_pipeline_components(args) -> Tuple[Any, Any, Any, Dict[str, "Input"]]:
    """Initialize all core pipeline components."""

    prepared = prepare_pipeline_state(args)
    return load_pipeline_components(args, prepared)


@native_phase("prepare")
def _prepare_reference_selection_runtime(
    evaluation_result,
    *,
    timing: str,
    loss_computer: LossEngine,
    runtime_config: Dict,
):
    runtime_config.pop("reference_gate_result", None)
    evaluation_result, result = select_reference_candidate(
        evaluation_result,
        timing=timing,
        loss_computer=loss_computer,
    )
    if result is not None:
        runtime_config["reference_gate_result"] = result
    return evaluation_result


def _current_stage_name() -> str | None:
    try:
        stage_manager = global_config.stage_manager
    except RuntimeError:
        return None
    if stage_manager is None:
        return None
    return getattr(stage_manager, "current_stage", None)


def _evaluator_event_alias(evaluator: Any) -> str:
    for attr in ("alias", "name", "_alias"):
        value = getattr(evaluator, attr, None)
        if value:
            return str(value)
    return evaluator.__class__.__name__


def _format_oligo_names(oligo_names: list[str] | None) -> str | None:
    if oligo_names is None:
        return None
    return ",".join(str(name) for name in oligo_names)


@dataclass(frozen=True)
class EvaluationWorkItem:
    """Main-loop evaluator work item with stable work/result mapping."""

    item_id: str
    step: int
    stage: str | None
    evaluator_alias: str
    evaluator: Any
    oligo_names: list[str] | None
    inputs: Dict
    runtime_config: Dict
    detail: str
    sample_loss: bool = False


@dataclass(frozen=True)
class EvaluationResultItem:
    work_item: EvaluationWorkItem
    evaluation_result: Any


def _evaluation_item_id(*, step: int, oligo_names: list[str] | None) -> str:
    label = _format_oligo_names(oligo_names) or "all"
    return f"step:{int(step)}:{label}"


def _build_evaluation_work_items(
    args,
    evaluator: Any,
    runtime_config: Dict,
    step: int,
    oligo_names: list[str] | None,
    loss_computer: LossEngine | None,
    *,
    sequence_overrides=None,
    stage_override=None,
) -> list[EvaluationWorkItem]:
    evaluator_alias = _evaluator_event_alias(evaluator)
    stage = _current_stage_name() if stage_override is None else stage_override
    if _should_evaluate_oligomers_incrementally(args, oligo_names, loss_computer):
        work_items = []
        for oligo_name in list(oligo_names or []):
            item_oligos = [str(oligo_name)]
            inputs = construct_standard_input(
                item_oligos, args.seed, sequence_overrides=sequence_overrides,
            )
            one_runtime = make_evaluation_runtime_config(
                step,
                inputs,
                dict(runtime_config),
            )
            work_items.append(
                EvaluationWorkItem(
                    item_id=_evaluation_item_id(step=step, oligo_names=item_oligos),
                    step=int(step),
                    stage=stage,
                    evaluator_alias=evaluator_alias,
                    evaluator=evaluator,
                    oligo_names=item_oligos,
                    inputs=inputs,
                    runtime_config=one_runtime,
                    detail="incremental",
                    sample_loss=_needs_sample_loss_evidence(loss_computer, inputs),
                )
            )
        return work_items

    inputs = construct_standard_input(
        oligo_names, args.seed, sequence_overrides=sequence_overrides,
    )
    work_runtime = make_evaluation_runtime_config(step, inputs, runtime_config)
    return [
        EvaluationWorkItem(
            item_id=_evaluation_item_id(step=step, oligo_names=oligo_names),
            step=int(step),
            stage=stage,
            evaluator_alias=evaluator_alias,
            evaluator=evaluator,
            oligo_names=None if oligo_names is None else list(oligo_names),
            inputs=inputs,
            runtime_config=work_runtime,
            detail="step",
            sample_loss=_needs_sample_loss_evidence(loss_computer, inputs),
        )
    ]


def _execute_evaluation_work_item(
    work_item: EvaluationWorkItem, *, capture=None, evaluate=None,
) -> EvaluationResultItem:
    evaluate = _evaluate_with_observability if evaluate is None else evaluate
    result = evaluate(
        work_item.evaluator,
        work_item.inputs,
        work_item.runtime_config,
        step=work_item.step,
        oligo_names=work_item.oligo_names,
        detail=work_item.detail,
        sample_loss=work_item.sample_loss,
        capture=capture,
    )
    return EvaluationResultItem(work_item=work_item, evaluation_result=result)


def _finalize_evaluation_result_item(
    args,
    result_item: EvaluationResultItem,
    loss_computer: LossEngine | None,
) -> EvaluationResultItem:
    evaluation_result = _apply_post_eval_hooks(
        args,
        result_item.evaluation_result,
        runtime_config=result_item.work_item.runtime_config,
        loss_computer=loss_computer,
        evaluator=result_item.work_item.evaluator,
    )
    evaluation_result = _finalize_evaluation_result(
        args,
        evaluation_result,
        loss_computer,
    )
    return EvaluationResultItem(
        work_item=result_item.work_item,
        evaluation_result=evaluation_result,
    )


def _merge_evaluation_result_items(result_items: list[EvaluationResultItem]) -> Any:
    results = [item.evaluation_result for item in result_items]
    if len(results) == 1:
        return results[0]
    return _merge_standard_scores(results)


def _config_get(node: Any, key: str, default: Any = None) -> Any:
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    try:
        if OmegaConf.is_config(node):
            return node.get(key, default)
    except Exception:
        pass
    return getattr(node, key, default)


def _evaluation_scheduling_config(args: Any) -> Any:
    return _config_get(_config_get(args, "evaluator", None), "scheduling", None)


def _overlap_cpu_postprocess_enabled(args: Any, work_items: list[EvaluationWorkItem]) -> bool:
    if len(work_items) <= 1:
        return False
    scheduling = _evaluation_scheduling_config(args)
    return bool(_config_get(scheduling, "overlap_cpu_postprocess", False))


def _cpu_postprocess_workers(args: Any, work_items: list[EvaluationWorkItem]) -> int:
    scheduling = _evaluation_scheduling_config(args)
    raw_workers = _config_get(scheduling, "cpu_postprocess_workers", 1)
    try:
        workers = int(raw_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError("evaluator.scheduling.cpu_postprocess_workers must be an integer >= 1") from exc
    if workers < 1:
        raise ValueError("evaluator.scheduling.cpu_postprocess_workers must be an integer >= 1")
    return min(workers, len(work_items))


def _execute_evaluation_work_items(
    args,
    work_items: list[EvaluationWorkItem],
    loss_computer: LossEngine | None,
    *,
    capture=None,
) -> list[EvaluationResultItem]:
    if capture is not None and len(work_items) != 1:
        raise ValueError("Durable frozen prediction requires one complete evaluation request")
    if not _overlap_cpu_postprocess_enabled(args, work_items):
        return [
            _finalize_evaluation_result_item(
                args,
                _execute_evaluation_work_item(work_item, capture=capture),
                loss_computer,
            )
            for work_item in work_items
        ]

    return ordered_cpu_overlap(
        work_items,
        _execute_evaluation_work_item,
        lambda item: _finalize_evaluation_result_item(args, item, loss_computer),
        max_workers=_cpu_postprocess_workers(args, work_items),
    )


def _evaluation_artifact_summary(evaluation_result: Any) -> str | None:
    complex_paths = getattr(evaluation_result, "complex_paths", None)
    if isinstance(complex_paths, dict) and complex_paths:
        parts = []
        for name in sorted(complex_paths):
            parts.append(f"{name}:{complex_paths[name]}")
            if len(parts) == 3:
                break
        if len(complex_paths) > len(parts):
            parts.append(f"+{len(complex_paths) - len(parts)}")
        return ",".join(parts)

    names = getattr(evaluation_result, "names", None)
    if names:
        return ",".join(str(name) for name in names)
    return None


def _standard_score_metric_mean(
    evaluation_result: Any,
    metric_name: str,
) -> float | None:
    values_by_oligomer = getattr(evaluation_result, metric_name, None)
    if not isinstance(values_by_oligomer, dict):
        return None

    run_means = []
    for values in values_by_oligomer.values():
        run_values = values if isinstance(values, (list, tuple)) else [values]
        for value in run_values:
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                if value.size == 0 or not np.issubdtype(value.dtype, np.number):
                    continue
                finite_values = value[np.isfinite(value)]
                if finite_values.size == 0:
                    continue
                scalar = float(np.mean(finite_values))
            elif isinstance(value, (int, float, np.integer, np.floating)):
                scalar = float(value)
            else:
                continue
            if math.isfinite(scalar):
                run_means.append(scalar)
    if not run_means:
        return None
    return sum(run_means) / len(run_means)


def _evaluation_result_event_fields(evaluation_result: Any) -> dict[str, Any]:
    names = list(getattr(evaluation_result, "names", None) or [])
    complex_paths = getattr(evaluation_result, "complex_paths", None)
    fields: dict[str, Any] = {
        "result": "standard_scores",
        "oligomer_count": len(names),
        "artifact_count": len(complex_paths) if isinstance(complex_paths, dict) else 0,
    }
    if names:
        fields["oligomers"] = summarize_event_items(names)
    for metric_name in ("plddt", "ptm", "iptm"):
        metric_mean = _standard_score_metric_mean(evaluation_result, metric_name)
        if metric_mean is not None:
            fields[f"{metric_name}_mean"] = metric_mean
    return fields


def _evaluation_journal():
    try:
        return global_config.get_const("evaluation_journal")
    except (RuntimeError, ValueError):
        return None


def _proposal_slot(runtime_config):
    slot = runtime_config.get("proposal_supply_slot") if isinstance(runtime_config, Mapping) else None
    return slot if isinstance(slot, Mapping) and slot.get("slot_id") else None


def _proposal_identity_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return _proposal_identity_value(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            content = _proposal_identity_value(value.tolist())
            return {"array_dtype": value.dtype.str, "array_shape": list(value.shape), "values": content}
        return {
            "array_dtype": value.dtype.str,
            "array_shape": list(value.shape),
            "array_sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
    if isinstance(value, Enum):
        return {"enum": f"{type(value).__module__}.{type(value).__qualname__}", "value": value.value}
    if isinstance(value, pathlib.Path):
        path_value = {"path": str(value)}
        try:
            if value.is_file():
                digest = hashlib.sha256()
                with value.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                path_value["sha256"] = digest.hexdigest()
            else:
                path_value["exists"] = value.exists()
        except OSError as exc:
            path_value["unreadable"] = f"{type(exc).__name__}:{exc.errno}"
        return path_value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {field.name: _proposal_identity_value(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, Mapping):
        return {str(key): _proposal_identity_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_proposal_identity_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_proposal_identity_value(item) for item in value), key=repr)
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest(), "length": len(value)}
    raise TypeError(f"Unsupported evaluator-input identity value: {type(value).__module__}.{type(value).__qualname__}")


def _proposal_input_identity(observations, inputs=None, *, evaluator=None, stage=None, step=None):
    if observations is None:
        return None
    payload = {
        "observations": [
            {"oligomer": item.oligomer, "chains": item.chains, "rng_seeds": item.rng_seeds}
            for item in observations
        ],
        "inputs": _proposal_identity_value(inputs) if inputs is not None else None,
        "evaluator": (
            f"{type(evaluator).__module__}.{type(evaluator).__qualname__}:{_evaluator_event_alias(evaluator)}"
            if evaluator is not None else None
        ),
        "stage": stage,
        "step": step,
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _proposal_work_item_identity(work_items):
    identities = _proposal_work_item_identities(work_items)
    return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()


def _proposal_work_item_identities(work_items):
    from astrolabe.evaluators.evidence import observe_evaluation_inputs

    return [
        _proposal_input_identity(
            observe_evaluation_inputs(item.inputs), item.inputs, evaluator=item.evaluator,
            stage=item.stage, step=item.step,
        )
        for item in work_items
    ]


def _record_proposal_evaluation(runtime_config, *, status, input_identity=None,
                                invocation_id=None, error=None):
    slot = _proposal_slot(runtime_config)
    if slot is None:
        return
    try:
        supply = global_config.get_const("proposal_supply")
    except RuntimeError:
        return
    complete = supply.record_evaluation(
        slot["slot_id"], status=status, input_identity=input_identity,
        invocation_id=invocation_id, error=error,
    )
    if status == "evaluated" and complete and isinstance(runtime_config, dict):
        # A stage-entry/reassessment can evaluate the unchanged parent again
        # after this candidate slot is complete. Do not attach that separate
        # execution to a consumed proposal permission.
        runtime_config.pop("proposal_supply_slot", None)


def _execution_stage_name():
    journal = _evaluation_journal()
    if journal is not None and journal.has_execution_stage:
        return journal.current_execution_stage
    try:
        manager = global_config.stage_manager
    except RuntimeError:
        return None
    gate = getattr(manager, "transition_consistency_gate_context", None)
    return getattr(gate, "target_stage", None) if gate is not None else _current_stage_name()


@native_phase("prediction")
def _evaluate_with_observability(*args, **kwargs):
    return _observe_evaluation(*args, **kwargs)


def _observe_evaluation(
    evaluator: Any,
    inputs: Dict,
    runtime_config: Dict,
    *,
    step: int,
    oligo_names: list[str] | None,
    detail: str,
    sample_loss: bool = False,
    capture=None,
    confidence_data=None,
) -> Any:
    outgoing = snapshot_folding_inputs(inputs)
    # The factory assigns the configured alias. Take it from this dispatch,
    # not from the active stage or the fallback event label.
    evaluator_alias = getattr(evaluator, "alias", None)
    committed_stage = _current_stage_name()
    execution_stage = _execution_stage_name()
    backend_alias = _evaluator_event_alias(evaluator)
    journal = _evaluation_journal()
    observations = None
    invocation = None
    slot = _proposal_slot(runtime_config)
    input_identity = None
    publish_hipae_pae = bool(runtime_config.get("publish_hipae_pae"))
    if journal is not None or evaluator_alias or publish_hipae_pae or slot is not None:
        try:
            observations = observe_evaluation_inputs(outgoing)
            if slot is not None:
                input_identity = _proposal_input_identity(
                    observations, outgoing, evaluator=evaluator, stage=committed_stage, step=step,
                )
                global_config.get_const("proposal_supply").verify_evaluator_input(
                    slot["slot_id"], input_identity,
                )
            if journal is not None:
                invocation = journal.begin(
                    step=step, committed_stage=committed_stage,
                    execution_stage=execution_stage,
                    backend_alias=backend_alias,
                    inputs=observations,
                    speculative=False,
                    proposal_slot_id=None if slot is None else slot["slot_id"],
                    proposal_input_identity=input_identity,
                )
        except Exception as exc:
            if journal is not None:
                journal.record_error("begin_evaluation_observation", exc)
            if slot is not None:
                _record_proposal_evaluation(
                    runtime_config, status="failed", input_identity=input_identity,
                    error=exc,
                )
                raise
            logger.exception("Could not observe evaluator input; evaluation continues")
    with event_span(
        logger=logger, component="evaluator", alias=backend_alias,
        stage=committed_stage, step=step,
        oligo=_format_oligo_names(oligo_names), detail=detail,
    ) as span:
        try:
            if capture is not None:
                if publish_hipae_pae:
                    raise ValueError("Durable frozen prediction cannot supply live HiPAE matrices")
                evaluation_result = capture(evaluator, outgoing, runtime_config)
            elif confidence_data is not None and not (sample_loss or publish_hipae_pae):
                from astrolabe.design.default_confidence import capture_trajectory_confidence

                evaluation_result = capture_trajectory_confidence(
                    evaluator, outgoing, runtime_config,
                    request_id=invocation.invocation_id if invocation is not None else uuid4().hex,
                    data=confidence_data,
                )
            elif sample_loss:
                evaluation_result = evaluator.evaluate_for_sample_loss(
                    EvaluationRequest(outgoing, runtime_config)
                )
            elif any(getattr(item, "conditions", ()) for item in outgoing.values()):
                evaluation_result = evaluator.evaluate_core(
                    EvaluationRequest(outgoing, runtime_config)
                ).scores
            else:
                evaluation_result = evaluator.evaluate(outgoing, runtime_config)
        except BaseException as exc:
            if invocation is not None:
                journal.finish(invocation, error=exc)
            _record_proposal_evaluation(
                runtime_config, status="failed", input_identity=input_identity,
                invocation_id=None if invocation is None else invocation.invocation_id,
                error=exc,
            )
            raise
        if isinstance(evaluation_result, Scores) and observations is not None:
            try:
                af3_module = sys.modules.get("astrolabe.evaluators.alphafold3") if publish_hipae_pae else None
                af3_evaluator = getattr(af3_module, "AlphaFold3Evaluator", ())
                af3_output_dir = pathlib.Path(evaluator.output_dir) if isinstance(evaluator, af3_evaluator) else None
                attach_evaluation_records(
                    evaluation_result, observations,
                    invocation_id=invocation.invocation_id if invocation is not None else uuid4().hex,
                    step=step, committed_stage=committed_stage, execution_stage=execution_stage,
                    backend_alias=backend_alias, evaluator_alias=evaluator_alias,
                    publish_hipae_pae=publish_hipae_pae, af3_output_dir=af3_output_dir,
                )
            except Exception as exc:
                if journal is not None:
                    journal.record_error("attach_evaluation_records", exc, invocation)
                logger.exception("Could not attach evaluator evidence; returning scientific result")
        if invocation is not None:
            journal.finish(invocation, result=evaluation_result)
        _record_proposal_evaluation(
            runtime_config, status="evaluated", input_identity=input_identity,
            invocation_id=None if invocation is None else invocation.invocation_id,
        )
        span.finish(
            artifact=_evaluation_artifact_summary(evaluation_result),
            **_evaluation_result_event_fields(evaluation_result),
        )
        return evaluation_result


@timer("evaluation")
def perform_evaluation(
    args,
    evaluator,
    runtime_config: Dict,
    step: int,
    oligo_names: list[str] = None,
    loss_computer: LossEngine | None = None,
    *,
    capture=None,
) -> Any:
    """Perform evaluation for a given step."""
    work_items = _build_evaluation_work_items(
        args,
        evaluator,
        runtime_config,
        step,
        oligo_names,
        loss_computer,
    )
    result_items = _execute_evaluation_work_items(args, work_items, loss_computer, capture=capture)
    return _merge_evaluation_result_items(result_items)


def _evaluate_trajectory_proposal(
    args, supply, stage_manager, runtime_config, step, loss_computer,
):
    from astrolabe.mutator_config import ProposalBatchConfig

    settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
    evaluator = stage_manager.current_evaluator
    oligos = stage_manager.current_oligo
    if settings.dispatch_count > 1 and not evaluator.supports_candidate_input_preparation:
        raise ValueError("Current Evaluator does not support mutator.proposal_batch.dispatch_count > 1")
    slot = _proposal_slot(runtime_config)
    if slot is None:
        raise RuntimeError("Trajectory Evaluator has no bound proposal supply slot")
    prepared = supply.evaluations.pop(step, None)
    if prepared is not None and prepared["slot_id"] == slot["slot_id"]:
        work_items = prepared["work_items"]
        if prepared["input_identity"] != _proposal_work_item_identity(work_items):
            raise RuntimeError(f"Prepared Evaluator slot changed before dispatch: {slot['slot_id']}")
    else:
        if prepared is not None:
            raise RuntimeError(f"Prepared Evaluator slot does not match current proposal: {slot['slot_id']}")
        work_items = _build_evaluation_work_items(
            args, evaluator, runtime_config, step, oligos, loss_computer,
        )
    input_identity = _proposal_work_item_identity(work_items)
    input_identities = _proposal_work_item_identities(work_items)
    supply.bind_evaluator_input(
        slot["slot_id"], input_identity=input_identity, input_identities=input_identities,
        stage=stage_manager.current_stage,
        evaluator=stage_manager.execution_setting.evaluator, step=step,
    )

    # dispatch_count bounds ready proposal/evaluator input slots, not calls to
    # the Evaluator. Only the current Trial step is evaluated here.
    pending = min(settings.dispatch_count - 1, args.steps - step - 1,
                  supply.ready_draws)
    capacity = 1 + pending
    ready_siblings = sum(
        step < sibling_step <= step + pending
        for sibling_step in supply.evaluations
    )
    supply.record_evaluator_handoff(
        step, ready_slots=1 + ready_siblings, dispatch_capacity=capacity,
        configured_dispatch_count=settings.dispatch_count,
    )

    preparation_intervals = []

    def prepare_siblings():
        for offset in range(pending):
            if not supply.inputs_current():
                break
            sibling_step = step + offset + 1
            if sibling_step in supply.evaluations:
                continue
            preparation_started_ns = time.monotonic_ns()
            sibling_slot = None
            try:
                sibling_runtime = dict(runtime_config)
                sibling_draw = supply.next_draw + offset
                rejected, candidate, sibling_slot = supply._prepare_draw(
                    stage_manager, sibling_runtime, sibling_step, sibling_draw,
                )
                if rejected is not None:
                    continue
                sibling_items = _build_evaluation_work_items(
                    args, evaluator, sibling_runtime, sibling_step, oligos, loss_computer,
                    sequence_overrides=candidate["sequences"],
                    stage_override=stage_manager.current_stage,
                )
                sibling_identity = _proposal_work_item_identity(sibling_items)
                sibling_input_identities = _proposal_work_item_identities(sibling_items)
                supply.bind_evaluator_input(
                    sibling_slot["slot_id"], input_identity=sibling_identity,
                    input_identities=sibling_input_identities,
                    stage=stage_manager.current_stage,
                    evaluator=stage_manager.execution_setting.evaluator, step=sibling_step,
                )
                supply.evaluations[sibling_step] = {
                    "slot_id": sibling_slot["slot_id"],
                    "input_identity": sibling_identity,
                    "work_items": sibling_items,
                }
            except Exception as exc:
                if sibling_slot is not None:
                    try:
                        supply.record_evaluation(
                            sibling_slot["slot_id"], status="failed", error=exc,
                        )
                    except BaseException as record_error:
                        exc.add_note(f"Could not record failed proposal slot: {record_error!r}")
                try:
                    supply.record_preparation_failure(
                        step=sibling_step, slot_id=None if sibling_slot is None else sibling_slot["slot_id"],
                        error=exc,
                    )
                except BaseException as record_error:
                    exc.add_note(f"Could not record proposal preparation failure: {record_error!r}")
                raise
            finally:
                preparation_intervals.append((preparation_started_ns, time.monotonic_ns()))

    started_ns = time.monotonic_ns()
    preparation_future = None
    executor = None
    if pending:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="proposal-inputs")
        preparation_future = executor.submit(prepare_siblings)
    evaluator_finished_ns = started_ns
    evaluation_error = None
    try:
        result_items = _execute_evaluation_work_items(args, work_items, loss_computer)
        return _merge_evaluation_result_items(result_items)
    except BaseException as exc:
        evaluation_error = exc
        raise
    finally:
        evaluator_finished_ns = time.monotonic_ns()
        deferred_error = None
        if preparation_future is not None:
            barrier_wait_started_ns = time.monotonic_ns()
            try:
                preparation_future.result()
            except BaseException as prep_error:
                if evaluation_error is None:
                    deferred_error = prep_error
                else:
                    evaluation_error.add_note(f"Lookahead input preparation failed: {prep_error!r}")
            try:
                executor.shutdown(wait=True)
            except BaseException as shutdown_error:
                target_error = evaluation_error or deferred_error
                if target_error is None:
                    deferred_error = shutdown_error
                else:
                    target_error.add_note(f"Could not join proposal-input preparation: {shutdown_error!r}")
            try:
                supply.record_preparation_barrier_wait(time.monotonic_ns() - barrier_wait_started_ns)
            except BaseException as metric_error:
                target_error = evaluation_error or deferred_error
                if target_error is None:
                    deferred_error = metric_error
                else:
                    target_error.add_note(f"Could not publish preparation barrier timing: {metric_error!r}")
        try:
            supply.record_evaluator_window(
                step, started_ns, evaluator_finished_ns, preparation_intervals,
            )
        except BaseException as metric_error:
            target_error = evaluation_error or deferred_error
            if target_error is None:
                deferred_error = metric_error
            else:
                target_error.add_note(f"Could not publish proposal readiness timing: {metric_error!r}")
        if evaluation_error is None and deferred_error is not None:
            raise deferred_error


def load_or_evaluate_initial(
    args, evaluator, inputs: Dict, runtime_config: Dict, task_name: str,
    loss_computer: LossEngine | None = None, *, capture=None,
):
    """Reuse only proven stateless raw results; hooks/finalization run normally."""
    cache = None
    sample_loss = _needs_sample_loss_evidence(loss_computer, inputs)
    if capture is not None and sample_loss:
        raise ValueError("explicit_core does not support live sample-level Loss")
    if (capture is None and os.getenv("DEBUG") == "1"
            and not sample_loss and not runtime_config.get("publish_hipae_pae")):
        from astrolabe.evaluators.debug_cache import InitialDebugCache
        cache = InitialDebugCache.prepare(task_name, evaluator, args, inputs, runtime_config)
    evaluation_result = cache.load() if cache is not None else None
    if evaluation_result is not None:
        eval_file = str(cache.path)
        logging.info(f"Loading validated debug evaluation results from {eval_file}")
        log_event(
            logger=logger,
            level=logging.INFO,
            event="span_end",
            component="evaluator",
            alias=_evaluator_event_alias(evaluator),
            stage=_current_stage_name(),
            step=0,
            status="cache_hit",
            artifact=eval_file,
            detail_level="summary",
            detail="initial_cache",
        )
        journal = _evaluation_journal()
        if journal is not None:
            try:
                journal.cache_reuses.append({
                    "kind": "debug_initial_evaluation_cache", "step": 0,
                    "artifact": str(pathlib.Path(eval_file).resolve()),
                    "backend_alias": _evaluator_event_alias(evaluator),
                    "origin_invocation_ids": list(dict.fromkeys(
                        record.invocation_id
                        for record in (getattr(evaluation_result, "evaluation_records", None) or ())
                    )),
                    "executed_backend": False,
                })
            except Exception as exc:
                journal.record_error("cache_origin_observation", exc)
                logger.exception("Could not observe cached evaluation origin")
    else:
        # Perform evaluation
        logging.info("Performing initial evaluation")
        evaluation_result = _evaluate_with_observability(
            evaluator,
            inputs,
            runtime_config,
            step=0,
            oligo_names=list(inputs.keys()) if isinstance(inputs, dict) else None,
            detail="initial",
            sample_loss=sample_loss,
            capture=capture,
        )
        if cache is not None:
            cache.publish(evaluation_result)
    evaluation_result = _apply_post_eval_hooks(
        args, evaluation_result, runtime_config=runtime_config,
        loss_computer=loss_computer, evaluator=evaluator,
    )
    return _finalize_evaluation_result(args, evaluation_result, loss_computer)


@timer("mutation step")
def execute_mutation_step(mutators, evaluation_result, runtime_config: Dict, step: int, *,
                          record_rejection=False, ordinary_proposals=None, accepted_revision=None):
    """Existing synchronous entrypoint; same ordered mutation implementation."""
    from astrolabe.design.continuation import complete
    return complete(execute_mutation_step_continuation(
        mutators, evaluation_result, runtime_config, step, cooperative=False,
        record_rejection=record_rejection, ordinary_proposals=ordinary_proposals,
        accepted_revision=accepted_revision,
    ))


def execute_mutation_step_continuation(
    mutators, evaluation_result, runtime_config: Dict, step: int, *,
    cooperative=True, record_rejection=False, ordinary_proposals=None, accepted_revision=None,
):
    """Execute mutation for all mutators."""
    from astrolabe.profiling import event as profile_event
    from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
    from astrolabe.mutators.native_daemons import NativeSequenceRunner
    from astrolabe.design.proposal_rejection import ProposalInfeasible
    from astrolabe.design.runtime import outcome_is_unknown
    from astrolabe.mutation_budget import exceeded_stack_reference_budget, stack_reference_constraints

    def invoke(mutator, slot):
        try:
            if ordinary_proposals is not None:
                return ordinary_proposals.mutate(
                    mutator, global_config.mutable_protomers, evaluation_result, runtime_config,
                    slot=slot, stage=_current_stage_name(), accepted_revision=accepted_revision,
                )
            return mutator.mutate(global_config.mutable_protomers, evaluation_result, runtime_config)
        except ProposalInfeasible as error:
            if outcome_is_unknown(error):
                raise
            return error

    eligible = (
        cooperative and ordinary_proposals is None and len(mutators) == 1
        and type(mutators[0]) is LigandMPNNMutator
        and type(mutators[0].runner) is NativeSequenceRunner
        and mutators[0].runner.supports_cooperative_transport
        and not runtime_config.get("mutator_stack_pre_update", False)
        and mutators[0].predocker is None
    )
    if cooperative:
        profile_event("proposal.staged" if eligible else "proposal.synchronous_fallback",
                      mutators=[type(item).__name__ for item in mutators],
                      staged_count=int(eligible), synchronous_fallback_count=int(not eligible),
                      step=step, reason=None if eligible else "unsupported_mutation_stack_or_remote_runner")
    # Never carry a prior proposal forward, including sequence-identical proposals.
    runtime_config["generated_structure_records"] = {}
    runtime_config.pop("vdm_pair_roles", None)
    runtime_config.pop("vdm_pair_preview", None)
    if len(mutators) > 1 and any(
        getattr(mutator, "requires_exclusive_mutation", False) for mutator in mutators
    ):
        raise ValueError("The selected joint mutator cannot run in a mutation stack")
    pre_update = bool(runtime_config.get("mutator_stack_pre_update", False))
    if len(mutators) > 1 and not pre_update and any(
        getattr(mutator, "requires_pre_update_stack", False) for mutator in mutators
    ):
        raise ValueError("Proton-PottsMPNN mutation stacks require explicit pre-update.")
    secondary_structure_by_proto = extract_secondary_structure_by_proto(evaluation_result)
    runtime_config["mutator_selector_score_contexts"] = []
    runtime_config.pop("mutator_stack_source_sequences", None)
    if pre_update:
        runtime_config["mutator_stack_source_sequences"] = {
            name: str(protomer.sequence) for name, protomer in global_config.protomers.items()
        }
        global_config.segment_manager.begin_pre_update_step()
    sequence_constraints = []
    rejection = None
    max_entropy = runtime_config.get("mutator_stack_pre_update_max_entropy")
    max_entropy = None if max_entropy in (None, "null", "None") else float(max_entropy)
    for index, mutator in enumerate(mutators):
        runtime_config = build_mutator_runtime_config(
            step=step,
            outprefix="test",
            former_config=runtime_config,
        )
        runtime_config["current_mutator_alias"] = (
            getattr(mutator, "alias", None)
            or getattr(mutator, "name", None)
            or type(mutator).__name__
        )
        before_sequences = {
            name: protomer.mutated_sequence
            for name, protomer in global_config.protomers.items()
        }
        with event_span(
            logger=logger,
            component="mutator",
            alias=getattr(mutator, "alias", getattr(mutator, "name", mutator.__class__.__name__)),
            stage=_current_stage_name(),
            step=step,
            detail=getattr(mutator, "name", mutator.__class__.__name__),
        ) as span:
            if eligible:
                mutation_result = yield from mutator.mutate_continuation(
                    global_config.mutable_protomers, evaluation_result, runtime_config,
                )
            elif ordinary_proposals is not None:
                # The prepared request is the native call. Its result is
                # applied to the request-local queue after terminal delivery.
                mutation_result = invoke(mutator, index)
            else:
                mutation_result = native_call("mutation", invoke, mutator, index)
            if isinstance(mutation_result, ProposalInfeasible):
                rejection = mutation_result
                span.finish(result="infeasible", reason=rejection.reason)
                break
            sequence_constraints.extend(stack_reference_constraints(mutator))
            if exceeded_stack_reference_budget(
                sequence_constraints, lambda binder: str(global_config.protomers[binder].mutated_sequence),
            ) is not None:
                raise ValueError("Mutation stack exceeds the original-parent reference mutation budget.")
            from astrolabe.design.native_flow import native_generated_publication
            from astrolabe.mutators.rfd4_types import GenerationResult

            attempt = f"{step}:{runtime_config['current_mutator_alias']}"
            generated_index = None
            if isinstance(mutation_result, GenerationResult):
                generated_index = native_generated_publication(
                    mutation_result, pathlib.Path(global_config.out_dir) / "generated_structures",
                    attempt=attempt,
                )
            if generated_index is not None:
                runtime_config["generated_structure_records"][mutation_result.assembly] = {
                    "step": int(step),
                    "attempt": attempt,
                    "index_path": str(generated_index.resolve()),
                    "request_digest": mutation_result.generated.request_digest,
                    "structure_digest": mutation_result.generated.structure_digest,
                }
            after_sequences = {
                name: protomer.mutated_sequence
                for name, protomer in global_config.protomers.items()
            }
            mutation_summary = summarize_sequence_changes(
                before_sequences,
                after_sequences,
            )
            span.finish(
                result=(
                    "changed"
                    if mutation_summary["changed_positions"] > 0
                    else "unchanged"
                ),
                **mutation_summary,
            )
        site_metrics_snapshot = snapshot_segment_mutation_site_metrics()
        telemetry = getattr(mutator, "last_mutation_telemetry", None)
        if telemetry is None or not isinstance(telemetry, dict):
            telemetry = {"metrics": {}}
        else:
            telemetry = dict(telemetry)
            telemetry["metrics"] = dict(telemetry.get("metrics", {}) or {})
        if site_metrics_snapshot:
            telemetry["site_metrics_by_proto"] = site_metrics_snapshot
        if secondary_structure_by_proto:
            telemetry["metrics"]["secondary_structure"] = "computed"
            telemetry["secondary_structure_by_proto"] = secondary_structure_by_proto
        else:
            telemetry["metrics"].setdefault("secondary_structure", "N/A")
        log_mutator_sequence_changes(
            mutator.name,
            before_sequences,
            after_sequences,
            telemetry=telemetry,
        )
        if pre_update and index < len(mutators) - 1:
            global_config.segment_manager.preapply_pending_mutations(
                max_entropy=max_entropy
            )
            if getattr(mutator, "requires_pre_update_stack", False):
                mutator._validate_input_contract(global_config.mutable_protomers)

    if rejection is not None and not record_rejection:
        raise rejection
    return rejection


def _finalize_mutator_stack_pre_update(runtime_config: Dict, accepted: bool) -> None:
    if not bool(runtime_config.get("mutator_stack_pre_update", False)):
        return
    global_config.segment_manager.finish_pre_update_step(accepted=bool(accepted))
    runtime_config.pop("mutator_stack_source_sequences", None)


def _make_native_decision(decisions, *args, **kwargs):
    return native_call("decision", decisions.make_mutation_decision, *args, **kwargs)


def _clone_eval_result(eval_result):
    if hasattr(eval_result, "clone"):
        return eval_result.clone()
    return eval_result


def _perform_stage_reevaluation(
    *,
    args,
    stage_manager,
    stage_unit,
    runtime_config: Dict,
    step: int,
    oligo: list[str],
    loss_computer: LossEngine | None = None,
):
    journal = _evaluation_journal()
    stage_name = next(
        (name for name, unit in getattr(stage_manager, "stage_args", {}).items()
         if unit is stage_unit),
        None,
    )
    scope = journal.execution_stage(stage_name) if journal is not None else nullcontext()
    with scope:
        return perform_evaluation(
            args,
            stage_manager.resolve_stage_evaluator_instance(stage_unit),
            runtime_config,
            step,
            oligo,
            loss_computer=loss_computer,
        )


def _handle_transition_gate_stage_entry(
    *,
    args,
    step: int,
    decisions: Decisions,
    loss_computer: LossEngine,
    runtime_config: Dict,
    stage_manager,
    stage_entry,
):
    transition_plan = stage_entry.plan
    previous_stage_result = stage_entry.previous_stage_result
    transition_runtime = stage_entry.decision_runtime(runtime_config)
    target_stage_name = transition_plan.target_stage_name

    preserved_source = preserve_seed_transition_source(
        transition_plan,
        previous_stage_result=previous_stage_result,
        out_dir=global_config.out_dir,
        step=step,
    )
    if transition_plan.needs_stage_reevaluation:
        journal = _evaluation_journal()
        scope = journal.execution_stage(target_stage_name) if journal is not None else nullcontext()
        with scope:
            evaluation_result = perform_evaluation(
                args,
                stage_manager.resolve_transition_consistency_gate_evaluator_instance(
                    target_stage_name
                ),
                transition_runtime,
                step,
                transition_plan.target_oligo,
            )
    else:
        evaluation_result = _clone_eval_result(previous_stage_result)

    gate_attempt = begin_seed_transition_gate_attempt(
        transition_runtime,
        stage_manager,
        transition_plan,
        previous_stage_result=preserved_source.previous_stage_result,
        gate_seed_scores=evaluation_result,
        artifact_root=preserved_source.artifact_root,
        step=step,
    )
    gate_result = gate_attempt.gate_result
    metadata = gate_attempt.metadata
    if gate_result.passed:
        if passes_stage_entry_acceptance_gate(
            eval_result=evaluation_result,
            runtime_config=transition_runtime,
            loss_computer=loss_computer,
        ):
            logging.info(
                "step=%s transition_consistency_gate seed_pass score=%.5f threshold=%.5f source_stage=%s target_stage=%s",
                step,
                float(getattr(gate_result, "score", 0.0)),
                float(getattr(gate_result, "threshold", 0.0)),
                metadata["source_stage"],
                metadata["target_stage"],
            )
            seed_decision = finish_seed_transition_gate_decision(
                transition_runtime,
                stage_manager,
                gate_attempt,
                evaluation_result=evaluation_result,
                is_accepted=True,
            )
            evaluation_result = resolve_seed_transition_gate_decision(
                transition_runtime,
                seed_decision,
                evaluate_target=lambda: _perform_stage_reevaluation(
                    args=args,
                    stage_manager=stage_manager,
                    stage_unit=transition_plan.target_stage_unit,
                    runtime_config=transition_runtime,
                    step=step,
                    oligo=transition_plan.target_oligo,
                    loss_computer=loss_computer,
                ),
                recompute_last_score=lambda target_result: decisions.recompute_last_score(
                    loss_computer,
                    transition_runtime,
                    target_result,
                ),
            )
        else:
            logging.info(
                "step=%s transition_consistency_gate seed_reject reason=acceptance_gate score=%.5f threshold=%.5f source_stage=%s target_stage=%s",
                step,
                float(getattr(gate_result, "score", 0.0)),
                float(getattr(gate_result, "threshold", 0.0)),
                metadata["source_stage"],
                metadata["target_stage"],
            )
            seed_decision = finish_seed_transition_gate_decision(
                transition_runtime,
                stage_manager,
                gate_attempt,
                evaluation_result=evaluation_result,
                is_accepted=False,
            )
            evaluation_result = seed_decision.evaluation_result
    else:
        seed_decision = finish_seed_transition_gate_decision(
            transition_runtime,
            stage_manager,
            gate_attempt,
            evaluation_result=evaluation_result,
            is_accepted=False,
        )
        evaluation_result = seed_decision.evaluation_result

    return evaluation_result


def _handle_direct_stage_entry(
    *,
    args,
    step: int,
    decisions: Decisions,
    loss_computer: LossEngine,
    runtime_config: Dict,
    stage_manager,
    stage_entry,
    source_evaluation_result,
):
    transition_plan = stage_entry.plan
    previous_stage_result = stage_entry.previous_stage_result
    transition_runtime = stage_entry.decision_runtime(runtime_config)
    direct_attempt = begin_direct_stage_entry(
        stage_manager,
        transition_plan,
        previous_stage_result=previous_stage_result,
        evaluate_target=lambda: _perform_stage_reevaluation(
            args=args,
            stage_manager=stage_manager,
            stage_unit=transition_plan.target_stage_unit,
            runtime_config=runtime_config,
            step=step,
            oligo=transition_plan.target_oligo,
            loss_computer=loss_computer,
        ),
        clone_result=_clone_eval_result,
    )
    evaluation_result = direct_attempt.evaluation_result
    direct_decision = finish_direct_stage_entry_decision(
        stage_manager,
        direct_attempt,
        previous_stage_result=previous_stage_result,
        evaluation_result=evaluation_result,
        is_accepted=passes_stage_entry_acceptance_gate(
            eval_result=evaluation_result,
            runtime_config=transition_runtime,
            loss_computer=loss_computer,
        ),
    )
    if not direct_decision.is_accepted:
        # The transaction cloned the source before trying the target. On
        # rollback that clone is not a new evaluation of the accepted parent.
        return source_evaluation_result
    return resolve_already_accepted_direct_stage_entry_decision(
        direct_decision,
        recompute_last_score=lambda result: decisions.recompute_last_score(
            loss_computer,
            transition_runtime,
            result,
        ),
    )


@native_phase("stage")
def _handle_stage_entry(
    *,
    args,
    step: int,
    evaluation_result,
    decisions: Decisions,
    loss_computer: LossEngine,
    runtime_config: Dict,
    stage_manager,
):
    journal = _evaluation_journal()
    source_stage = getattr(stage_manager, "current_stage", None)
    transaction = None
    error_type = None
    try:
        transaction = begin_stage_entry_transaction(
            stage_manager,
            evaluation_result,
            loss_computer,
            clone_result=_clone_eval_result,
        )
        if transaction is None:
            return None

        if transaction.target_stage_has_gate:
            return _handle_transition_gate_stage_entry(
                args=args,
                step=step,
                decisions=decisions,
                loss_computer=loss_computer,
                runtime_config=runtime_config,
                stage_manager=stage_manager,
                stage_entry=transaction,
            )

        return _handle_direct_stage_entry(
            args=args,
            step=step,
            decisions=decisions,
            loss_computer=loss_computer,
            runtime_config=runtime_config,
            stage_manager=stage_manager,
            stage_entry=transaction,
            source_evaluation_result=evaluation_result,
        )
    except BaseException as exc:
        error_type = type(exc).__name__
        raise
    finally:
        if journal is not None:
            try:
                assessments = getattr(decisions, "assessments", ()) or ()
                journal.transitions.append({
                    "step": int(step), "source_stage": source_stage,
                    "target_stage": getattr(transaction, "target_stage_name", None),
                    "committed_stage_after": getattr(stage_manager, "current_stage", None),
                    "gate_active_after": getattr(stage_manager, "transition_consistency_gate_context", None) is not None,
                    "accepted_step": getattr(decisions, "last_accepted", None),
                    "accepted_revision": assessments[-1].accepted_revision if assessments else None,
                    "error_type": error_type,
                })
            except Exception as exc:
                journal.record_error("stage_entry_observation", exc)
                logger.exception("Could not observe stage entry; scientific outcome is preserved")


def _initialize_optimization_state(
    args,
    loss_computer: LossEngine,
    initial_evaluation_result,
    stage_manager,
    runtime_config: Dict,
) -> Tuple[Decisions, Any]:
    """Initialize the root evaluation, decisions and step-zero stage state."""
    initial_evaluation_result = _prepare_reference_selection_runtime(
        initial_evaluation_result,
        timing="step0",
        loss_computer=loss_computer,
        runtime_config=runtime_config,
    )
    decisions = Decisions.create(
        initial_evaluation_result, runtime_config, loss_computer.compute_loss
    )
    global_config.init_const("decisions", decisions)
    step0_reference_gate = runtime_config.get("reference_gate_result")
    if bool(getattr(step0_reference_gate, "gate_active", False)):
        if not bool(getattr(step0_reference_gate, "passed", False)):
            decisions.row_history[-1]["accepted"] = False
            decisions.row_history[-1]["note"] = "reference gate failed"
            decisions.reject_initial_assessment()
            decisions.dump_results(global_config.out_dir, incremental=True)
            raise ValueError(
                "reference_selection step0 reference gate failed: "
                f"reference_tmscore={getattr(step0_reference_gate, 'score', None)} "
                f"threshold={getattr(step0_reference_gate, 'threshold', None)} "
                f"hotspot_score={getattr(step0_reference_gate, 'hotspot_score', None)} "
                f"hotspot_threshold={getattr(step0_reference_gate, 'hotspot_threshold', None)} "
                f"hotspot_passed={getattr(step0_reference_gate, 'hotspot_passed', None)}"
            )
        decisions.dump_results(global_config.out_dir, incremental=True)

    evaluation_result = initial_evaluation_result
    global_config.set_variable("step", 0)
    initial_stage_result = _handle_stage_entry(
        args=args,
        step=0,
        evaluation_result=evaluation_result,
        decisions=decisions,
        loss_computer=loss_computer,
        runtime_config=runtime_config,
        stage_manager=stage_manager,
    )
    if initial_stage_result is not None:
        evaluation_result = initial_stage_result
    runtime_config.pop("reference_gate_result", None)

    if int(args.steps) <= 1:
        decisions.dump_results(global_config.out_dir, incremental=False)

    return decisions, evaluation_result


def _decide_evaluated_optimization_state(
    args, loss_computer, evaluation_result, stage_manager, runtime_config, decisions, step,
    *, finalize_mutations: bool = True,
):
    """Apply native acceptance and stage entry to an already evaluated proposal."""
    is_accepted = False
    try:
        # Decision making
        gate_active = (
            getattr(stage_manager, "transition_consistency_gate_context", None)
            is not None
        )
        if gate_active:
            gate_attempt = begin_active_transition_gate_attempt(
                runtime_config,
                stage_manager,
                evaluation_result,
            )
            is_early_stop, evaluation_result, is_accepted = (
                _make_native_decision(
                    decisions,
                    step,
                    evaluation_result,
                    loss_computer,
                    runtime_config,
                )
            )
            active_decision = finish_active_transition_gate_decision(
                runtime_config,
                stage_manager,
                gate_attempt,
                step=step,
                evaluation_result=evaluation_result,
                is_accepted=is_accepted,
                decisions=decisions,
            )
            evaluation_result = resolve_active_transition_gate_decision(
                active_decision,
                evaluate_target=lambda: _perform_stage_reevaluation(
                    args=args,
                    stage_manager=stage_manager,
                    stage_unit=gate_attempt.plan.target_stage_unit,
                    runtime_config=runtime_config,
                    step=step,
                    oligo=gate_attempt.plan.target_oligo,
                    loss_computer=loss_computer,
                ),
                recompute_last_score=lambda target_result: decisions.recompute_last_score(
                    loss_computer,
                    runtime_config,
                    target_result,
                ),
                dump_results=lambda: decisions.dump_results(
                    global_config.out_dir,
                    incremental=False,
                ),
            )
        else:
            is_early_stop, evaluation_result, is_accepted = (
                _make_native_decision(
                    decisions,
                    step,
                    evaluation_result,
                    loss_computer,
                    runtime_config,
                )
            )
            prefix_early_stop = bool(
                (getattr(decisions, "scores_detail", {}) or {})
                .get(step, {})
                .get("prefix_early_stop_triggered", 0.0)
            )
            stage_entry_result = _handle_stage_entry(
                args=args,
                step=step,
                evaluation_result=evaluation_result,
                decisions=decisions,
                loss_computer=loss_computer,
                runtime_config=runtime_config,
                stage_manager=stage_manager,
            )
            if stage_entry_result is not None:
                evaluation_result = stage_entry_result
                if (
                    getattr(stage_manager, "transition_consistency_gate_context", None)
                    is not None
                ):
                    is_early_stop = prefix_early_stop
                else:
                    scores_detail = getattr(decisions, "scores_detail", {})
                    latest_detail = scores_detail.get(
                        getattr(decisions, "last_accepted", None),
                        {},
                    )
                    is_early_stop = bool(
                        prefix_early_stop
                        or getattr(
                            loss_computer,
                            "is_early_stopping",
                            lambda _detail: False,
                        )(
                            latest_detail
                        )
                    )
        return evaluation_result, is_accepted, is_early_stop
    finally:
        if finalize_mutations:
            _finalize_mutator_stack_pre_update(runtime_config, accepted=is_accepted)


def _advance_optimization_state(
    args,
    loss_computer: LossEngine,
    evaluation_result,
    stage_manager,
    runtime_config: Dict,
    decisions: Decisions,
    step: int,
) -> Tuple[Any, bool, bool]:
    """Advance one mutation, evaluation, decision and stage-entry step."""
    clear_transition_gate_runtime(runtime_config)
    runtime_config.pop("reference_gate_result", None)
    logging.info(
        build_step_start_message(
            step=step,
            total_steps=args.steps,
            stage_name=getattr(stage_manager, "current_stage", None),
        )
    )
    global_config.set_variable("step", step)
    mutation_input_scores = (
        stage_manager.current_transition_input_scores
        if getattr(stage_manager, "transition_consistency_gate_context", None)
        is not None
        and getattr(stage_manager, "current_transition_input_scores", None) is not None
        else evaluation_result
    )
    # Input preparation precedes native mutation: each proposal boundary
    # verifies the configured Predocker deliveries before building features.
    # Sequential composition repeats preparation for the current branch;
    # original evaluator evidence remains the Decision's accepted baseline.
    # Mutation phase
    is_accepted = False
    supply = None
    preceding_stage = stage_manager.current_stage
    try:
        if getattr(getattr(args, "mutator", None), "proposal_batch", None) is not None:
            supply = global_config.get_const("proposal_supply")
            runtime_config["generated_structure_records"] = {}
            runtime_config["mutator_selector_score_contexts"] = []
            runtime_config.pop("vdm_pair_roles", None)
            runtime_config.pop("vdm_pair_preview", None)
            rejection = supply.stage_next(
                args, stage_manager, mutation_input_scores, runtime_config,
                step=step, accepted_revision=decisions.last_accepted,
            )
        else:
            ordinary_proposals = global_config.build_runtime_context().get_const(
                "ordinary_mutation_proposals", None,
            )
            rejection = execute_mutation_step(
                stage_manager.current_mutators, mutation_input_scores, runtime_config, step,
                record_rejection=True, ordinary_proposals=ordinary_proposals,
                accepted_revision=decisions.last_accepted,
            )
        if rejection is not None:
            _finalize_mutator_stack_pre_update(runtime_config, accepted=False)
            native_call("decision", decisions.reject_infeasible_proposal, step, rejection)
            early_stop = False
            if stage_manager.transition_consistency_gate_context is None:
                stage_result = _handle_stage_entry(
                    args=args, step=step, evaluation_result=evaluation_result,
                    decisions=decisions, loss_computer=loss_computer,
                    runtime_config=runtime_config, stage_manager=stage_manager,
                )
                if stage_result is not None:
                    evaluation_result = stage_result
                    early_stop = bool(loss_computer.is_early_stopping(
                        decisions.scores_detail.get(decisions.last_accepted, {})
                    ))
            logging.info(build_step_outcome_message(
                step=step, accepted=False, early_stop=early_stop,
                stage_name=stage_manager.current_stage,
            ))
            if supply is not None and preceding_stage != stage_manager.current_stage:
                supply.invalidate("stage_changed")
            return evaluation_result, False, early_stop

        # Evaluation phase
        if supply is None:
            evaluation_result = perform_evaluation(
                args, stage_manager.current_evaluator, runtime_config, step,
                stage_manager.current_oligo, loss_computer=loss_computer,
            )
        else:
            evaluation_result = _evaluate_trajectory_proposal(
                args, supply, stage_manager, runtime_config, step, loss_computer,
            )
        evaluation_result = _prepare_reference_selection_runtime(
            evaluation_result,
            timing="pre_accept",
            loss_computer=loss_computer,
            runtime_config=runtime_config,
        )

    except BaseException:
        if supply is not None:
            global_config.segment_manager.clear_mutations()
            supply.invalidate()
        _finalize_mutator_stack_pre_update(runtime_config, accepted=False)
        raise

    # Decision owns finalization once it can accept the mutation. A later
    # stage-entry failure must not undo that already committed acceptance.
    try:
        evaluation_result, is_accepted, is_early_stop = _decide_evaluated_optimization_state(
            args, loss_computer, evaluation_result, stage_manager,
            runtime_config, decisions, step,
        )
    except BaseException:
        if supply is not None:
            # A committed Decision already moved the accepted sequence and
            # removed its queue; clearing here cannot undo that commit.
            global_config.segment_manager.clear_mutations()
            supply.invalidate()
        raise
    if supply is not None:
        assessments = getattr(decisions, "assessments", ()) or ()
        assessment_id = getattr(assessments[-1], "assessment_id", None) if assessments else None
        supply.consume_current(
            supply.active_slot_id, step=step, accepted=is_accepted,
            assessment_id=assessment_id,
        )
        if is_accepted:
            supply.invalidate("accepted")
        elif preceding_stage != stage_manager.current_stage:
            supply.invalidate("stage_changed")
        elif supply.prefetch is not None and mutation_input_scores is not evaluation_result:
            supply.invalidate("evidence_changed")

    if is_early_stop:
        logging.info("Metrics have converged. Early stopping triggered.")
        logging.info(
            build_step_outcome_message(
                step=step,
                accepted=is_accepted,
                early_stop=is_early_stop,
                stage_name=getattr(stage_manager, "current_stage", None),
            )
        )
    else:
        logging.info(
            build_step_outcome_message(
                step=step,
                accepted=is_accepted,
                early_stop=is_early_stop,
                stage_name=getattr(stage_manager, "current_stage", None),
            )
        )
    return evaluation_result, is_accepted, is_early_stop


def run_optimization_loop(
    args,
    loss_computer: LossEngine,
    initial_evaluation_result,
    stage_manager,
    runtime_config: Dict,
    *,
    initial_loader=None,
    trajectory=None,
) -> Any:
    """Delegate the canonical optimization lifecycle to the native flow owner."""
    if trajectory is not None:
        return trajectory.optimize(
            loss_computer, stage_manager, runtime_config, initial_loader=initial_loader,
            initialize=_initialize_optimization_state, advance=_advance_optimization_state,
        )
    from astrolabe.design.native_flow import run_native_optimization

    return run_native_optimization(
        args=args,
        loss_computer=loss_computer,
        stage_manager=stage_manager,
        runtime_config=runtime_config,
        initial_evaluation_result=initial_evaluation_result,
        initial_loader=initial_loader,
        initialize=_initialize_optimization_state,
        advance=_advance_optimization_state,
    )


def _shutdown_pipeline_resources() -> CloseReport:
    """Release explicitly owned component resources once per instance."""
    try:
        owner = global_config.get_const("resource_owner")
    except RuntimeError:
        owner = ResourceOwner()
        global_config.init_const("resource_owner", owner)
    for family in ("mutators", "evaluators", "predockers"):
        try:
            components = global_config.get_const(family)
        except RuntimeError:
            continue
        items = (components.constructed_items() if isinstance(components, LazyEvaluatorMap)
                 else (components or {}).items())
        for alias, component in items:
            owner.add(component, f"{family}.{alias}")
    return owner.close()


def _finish_run_provenance(
    args, state: str, *, error: BaseException | None = None
) -> None:
    """Record the terminal run state; never raises, so it cannot mask pipeline errors."""
    if args is None:
        return
    run_config_lifecycle.finish_run_provenance(args, state, error=error)
    try:
        decisions = global_config.get_const("decisions")
    except RuntimeError:
        decisions = None
    out_dir = getattr(args, "out_dir", None)
    if out_dir is not None:
        write_execution_audit(
            out_dir, status=state, decisions=decisions,
            journal=_evaluation_journal(),
        )


def _propose_from_initial(args, stage_manager, runtime_config, initial_loader):
    """Materialize the proposed genotype without evaluating or accepting it."""
    from astrolabe.runtime_support import atomic_text_writer

    if getattr(args.mutator, "proposal_batch", None) is not None:
        from astrolabe.mutators.proposal_batch import run_proposal_batch

        receipt = run_proposal_batch(args, stage_manager, initial_loader(), runtime_config)
        with atomic_text_writer(pathlib.Path(args.out_dir) / "proposals.json") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return
    term = args.evaluator.evaluator_terms[stage_manager.execution_setting.evaluator]
    if str(term["_type"]).lower() != "generated_structure":
        raise ValueError("--proposal-only requires the generated_structure evaluator.")
    scores = initial_loader()
    mutators = stage_manager.current_mutators
    initial = {name: str(proto.sequence) for name, proto in global_config.protomers.items()}
    global_config.set_variable("step", 1)
    try:
        rejection = execute_mutation_step(
            mutators, scores, runtime_config, step=1, record_rejection=True,
        )
        proposed = (None if rejection is not None else
                    {name: str(proto.mutated_sequence)
                     for name, proto in global_config.protomers.items()})
        receipt = dict(
            status="proposed" if rejection is None else "infeasible",
            reason=None if rejection is None else rejection.reason,
            seed=args.seed,
            before_sequences=initial,
            after_sequences=proposed,
            global_mutation_budget=global_config.mutation_num,
            stage_budgets={mutator.alias: mutator.n_mutations() for mutator in mutators},
            telemetry={mutator.alias: getattr(mutator, "last_mutation_telemetry", {})
                       for mutator in mutators},
        )
    finally:
        _finalize_mutator_stack_pre_update(runtime_config, accepted=False)
    with atomic_text_writer(pathlib.Path(args.out_dir) / "proposal.json") as stream:
        json.dump(receipt, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")


def _selects_hipae(args) -> bool:
    from astrolabe.selectors.requirements import selected_selector_backends

    usage = OmegaConf.to_container(args, resolve=False)
    if args.get("stages") is not None:
        usage["stages"] = OmegaConf.to_container(args.stages, resolve=True)
    if args.get("initializer") is not None:
        usage["initializer"] = OmegaConf.to_container(args.initializer, resolve=False)
    return any(
        record["selector"] == "hipae_interface"
        for record in selected_selector_backends(args, usage)
    )


def _run_pipeline(cfg, *, explicit_core=None) -> None:
    """Execute a single astrolabe run."""
    args = None
    recipe = None
    trajectory = None
    succeeded = False
    active_error = None

    def finish(state, error=None):
        if state == "completed" or trajectory is None or not trajectory.previously_completed:
            _finish_run_provenance(args, state, error=error)

    try:
        recovery = (
            cfg.get("recovery") if hasattr(cfg, "get")
            else getattr(cfg, "recovery", None)
        )
        from astrolabe.design.trajectory_recovery import selects_trajectory_recovery

        ordinary_recovery = selects_trajectory_recovery(cfg)
        if recovery is not None and not ordinary_recovery:
            evaluator_conf = _config_get(cfg, "evaluator", None)
            terms = _config_get(evaluator_conf, "evaluator_terms", {}) or {}
            if any(str(_config_get(term, "_type", "")).strip().lower() == "generated_structure"
                   for term in terms.values()):
                raise ValueError(
                    "generated_structure evaluator does not support recovery; "
                    "use the ordinary run path with explicit initial_structures"
                )
            mutator_conf = _config_get(cfg, "mutator", None)
            mutator_terms = _config_get(mutator_conf, "mutator_terms", {}) or {}
            if any(str(_config_get(term, "_type", "")).strip().lower() == "rfd4"
                   for term in mutator_terms.values()):
                raise ValueError("RFD4 CLI recovery is unsupported")
            from astrolabe.design.portable_native_builder import build_portable_native_recipe
            from astrolabe.design.portable_native_math import build_portable_native_math
            recipe = build_portable_native_recipe(
                cfg, math_factory=build_portable_native_math,
                run_module=sys.modules[__name__],
            )
            args = recipe.args
            setup_logging(args.out_dir, getattr(args, "logging", None))
            logging.info("Starting durable Astrolabe design pipeline")
            recipe.run()
        else:
            if ordinary_recovery:
                from astrolabe.design.trajectory_recovery import open_trajectory

                args, trajectory = open_trajectory(cfg, sys.modules[__name__])
            else:
                args = parse_arguments(cfg)
            setup_logging(args.out_dir, getattr(args, "logging", None))
            logging.info("Starting Astrolabe design pipeline")

            # Initialize components
            loss_computer, stage_manager, inputs = (
                initialize_pipeline_components(args) if trajectory is None
                else trajectory.prepare_pipeline(sys.modules[__name__])
            )
            proposal_only = selects_proposal_only(cfg)
            supply = None
            if getattr(args.mutator, "proposal_batch", None) is not None and not proposal_only:
                from astrolabe.mutator_config import ProposalBatchConfig
                from astrolabe.mutators.proposal_batch import TrajectoryProposalSupply

                prefetch = ProposalBatchConfig.parse(args.mutator.proposal_batch).prefetch
                supply = TrajectoryProposalSupply(prefetch=prefetch)
                global_config.init_const("proposal_supply", supply)
                if prefetch:
                    # ResourceOwner closes in registration order. The supply
                    # must join its dispatcher before its lazy CPU client.
                    global_config.get_const("resource_owner").add(supply, "mutator.proposal_prefetch")
            elif not proposal_only:
                from astrolabe.mutator_config import ordinary_mutation_mode

                if ordinary_mutation_mode(args.mutator) == "auto":
                    from astrolabe.mutators.trajectory_proposal import OrdinaryMutationProposals

                    global_config.init_const("ordinary_mutation_proposals", OrdinaryMutationProposals())
            # Retain an eligible parent evaluation for selectors in later stages.
            runtime_config = {"publish_hipae_pae": _selects_hipae(args)}
            runtime_config["mutator_stack_pre_update"] = bool(
                getattr(getattr(args, "mutator", None), "stack_pre_update", False)
            )
            runtime_config["state_conflict_diagnostics"] = getattr(
                getattr(args, "mutator", None),
                "state_conflict_diagnostics",
                None,
            )
            max_entropy = getattr(
                getattr(args, "mutator", None),
                "stack_pre_update_max_entropy",
                None,
            )
            if max_entropy not in (None, "null", "None"):
                runtime_config["mutator_stack_pre_update_max_entropy"] = float(max_entropy)

            if explicit_core is not None:
                inputs = explicit_core.bind_inputs(inputs)

            def initial_loader():
                evaluator = stage_manager.current_evaluator
                capture = None if explicit_core is None else explicit_core.capture(evaluator, args.out_dir)
                return load_or_evaluate_initial(
                    args, evaluator, inputs, runtime_config,
                    args.task_name, loss_computer=loss_computer,
                    capture=capture,
                )

            if proposal_only:
                _propose_from_initial(args, stage_manager, runtime_config, initial_loader)
            else:
                with supply.running() if supply is not None else nullcontext():
                    run_optimization_loop(
                        args, loss_computer, None, stage_manager, runtime_config,
                        initial_loader=initial_loader, trajectory=trajectory,
                    )
        logging.info("Pipeline completed successfully")
        succeeded = True

    except Exception as exc:
        # Include full traceback in debug/info logs.
        logging.exception("Pipeline failed")
        active_error = exc
        finish("failed", exc)
        raise
    except BaseException as exc:
        # Interruptions (KeyboardInterrupt/SystemExit) must never be recorded as
        # completion; provenance keeps the failure visible for the run directory.
        active_error = exc
        finish("interrupted", exc)
        raise
    else:
        finish("completed")
    finally:
        cleanup_error = None
        report = None
        try:
            if recipe is not None:
                recipe.close()
        except BaseException as error:
            cleanup_error = error
        try:
            report = _shutdown_pipeline_resources()
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
            else:
                cleanup_error.add_note(f"pipeline resource cleanup also failed: {error!r}")
        if report is not None and not report.complete:
            if cleanup_error is None:
                cleanup_error = RuntimeError("Pipeline resources have unresolved cleanup")
            cleanup_error.cleanup_report = report
            cleanup_error.cleanup_owner = global_config.get_const("resource_owner")
        try:
            _cleanup_auto_managed_raw_dir(
                args=args, succeeded=succeeded and cleanup_error is None)
        finally:
            if trajectory is not None:
                trajectory.close()
        if cleanup_error is not None:
            if active_error is not None:
                active_error.add_note(f"pipeline cleanup failed: {cleanup_error!r}")
                active_error.cleanup_error = cleanup_error
            else:
                finish("failed", cleanup_error)
                raise cleanup_error


def _cleanup_auto_managed_raw_dir(*, args, succeeded: bool) -> None:
    if args is None:
        return
    if not getattr(args, "_raw_model_results_dir_auto_managed", False):
        return
    if not succeeded:
        # Keep auto-managed raw results on failure to aid debugging.
        logging.info(
            "Keeping auto-managed raw_model_results_dir due to failure: %s",
            getattr(args, "raw_model_results_dir", None),
        )
        return
    raw_dir = getattr(args, "raw_model_results_dir", None)
    if raw_dir is None:
        return
    raw_dir = pathlib.Path(str(raw_dir))

    marker = getattr(args, "_raw_model_results_dir_marker", None)
    if not marker:
        raise RawModelResultsCleanupError(
            f"Refusing to delete auto-managed raw_model_results_dir without marker: {raw_dir}"
        )

    marker_path = pathlib.Path(str(marker))
    try:
        marker_exists = marker_path.exists()
    except OSError as exc:
        raise RawModelResultsCleanupError(
            f"Failed to verify cleanup marker for auto-managed raw_model_results_dir: {raw_dir}"
        ) from exc
    if not marker_exists:
        raise RawModelResultsCleanupError(
            f"Refusing to delete auto-managed raw_model_results_dir without marker: {raw_dir}"
        )

    try:
        shutil.rmtree(raw_dir)
        logging.info("Deleted auto-managed raw_model_results_dir: %s", raw_dir)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RawModelResultsCleanupError(
            f"Failed to delete auto-managed raw_model_results_dir: {raw_dir}"
        ) from exc



@scientific_session
def run_repeats(
    base_cfg: Any,
    *,
    planned_repeats: Sequence[RepeatRun] | None = None,
    on_stop_requested: Callable[[int, int], None] | None = None,
) -> None:
    """Validate first, then own resources around the scientific repeat lifecycle."""
    from astrolabe.startup_validation import validate_startup_config
    from astrolabe.runtime.session import resource_session
    from astrolabe.profiling.integration import configured_profile

    validate_startup_config(base_cfg, require_inputs=True)
    execution = base_cfg.get("execution") if hasattr(base_cfg, "get") else None
    if OmegaConf.is_config(execution):
        execution = OmegaConf.to_container(execution, resolve=True)
    with configured_profile(base_cfg), resource_session(execution):
        _run_repeats_owned(
            base_cfg, planned_repeats=planned_repeats, on_stop_requested=on_stop_requested,
        )


def _run_repeats_owned(
    base_cfg: Any,
    *,
    planned_repeats: Sequence[RepeatRun] | None = None,
    on_stop_requested: Callable[[int, int], None] | None = None,
) -> None:
    """Preserve configured repeats, seeds and graceful-stop boundaries."""
    search = base_cfg.get("search") if hasattr(base_cfg, "get") else None
    if search is not None:
        resume = search.get("resume", False)
        if type(resume) is not bool:
            raise ValueError("search.resume must be boolean")
        if resume:
            repeats = base_cfg.get("repeats", 1)
            repeat_plan = base_cfg.get("repeat_plan")
            planned = (
                repeat_plan.get("count")
                if repeat_plan is not None and hasattr(repeat_plan, "get")
                else None
            )
            if type(repeats) is not int or repeats != 1 or planned not in (None, 1):
                raise ValueError("search.resume=true requires exactly one repeat")
    validate_execution_selection(base_cfg)
    repeats = plan_repeat_runs(base_cfg) if planned_repeats is None else planned_repeats
    explicit_core = None
    if base_cfg.get("explicit_core") is not None:
        from astrolabe.explicit_core import parse_explicit_core

        explicit_core = parse_explicit_core(base_cfg)
        if len(repeats) != 1:
            raise ValueError("explicit_core requires exactly one repeat")

    install_handlers()

    for repeat in repeats:
        run_cfg = materialize_repeat(base_cfg, repeat)
        if planned_repeats is not None and repeat.total > 1 and run_cfg.get("recovery") is not None:
            # The durable owner receives one fresh trajectory with an already selected seed.
            with open_dict(run_cfg):
                run_cfg.repeats = 1
                run_cfg.pop("repeat_plan", None)
        validate_execution_selection(run_cfg)
        global_config.reset()
        print(f"=== Repeat {repeat.number}/{repeat.total} ===")
        from astrolabe.model_execution import model_run_scope
        from astrolabe.profiling import span
        with span("run.repeat", repeat=repeat.number, seed=repeat.seed), model_run_scope():
            if not dispatch_selected_search(run_cfg, repeat):
                _run_pipeline(run_cfg, explicit_core=explicit_core)
        if stop_requested():
            if on_stop_requested is None:
                logging.warning(
                    "Graceful stop requested; exiting after repeat %d/%d.",
                    repeat.number,
                    repeat.total,
                )
            else:
                on_stop_requested(repeat.number, repeat.total)
            break


@hydra.main(version_base=None)
def main(args) -> None:
    """Main entry point for the protein astrolabe pipeline."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    run_repeats(args)

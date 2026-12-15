"""Pipeline initialization, cyclization, backend compatibility, and token-counting helpers."""
from __future__ import annotations

from dataclasses import replace
import functools
import json
import logging
import math
import pathlib
import random
from typing import TYPE_CHECKING, Any, Dict

from omegaconf import OmegaConf

from astrolabe.config import run_config_lifecycle
from astrolabe.core.cyclization import (
    derive_aa_constraints,
    derive_locked_positions,
    parse_cyclization,
    resolve_cyclization_bonds,
)
from astrolabe.core.protomer_config_parser import MutableTypes, ProtomerTypes
from astrolabe.core.runtime_context import (
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.evaluators.aggregation import evaluator_aliases
from astrolabe.mutators.wrappers.dplm_quality_filter import (
    build_quality_filter_config,
    filter_dplm_sequences,
)
from astrolabe.mutators.wrappers.dplm_runner import DPLMInitializerLease, DPLMRunner
from astrolabe.utils.log_events import event_span

if TYPE_CHECKING:  # pragma: no cover
    from astrolabe.core.folding_input import Input


logger = logging.getLogger(__name__)

CANONICAL_AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")


def _validate_nonstandard_backend_compat(
    args, stage_manager, *, runtime_context=None
) -> None:
    ctx = resolve_runtime_context(runtime_context)
    try:
        aliases = (
            ctx.nonstandard_residues.ptm_aliases
            | ctx.nonstandard_residues.ligand_aliases
        )
    except AttributeError:
        aliases = {}
    if not aliases:
        return

    evaluator_terms = getattr(args.evaluator, "evaluator_terms", None) or {}
    used_aliases: set[str] = set()
    for stage_unit in (stage_manager.default_setting, *stage_manager.stage_args.values()):
        selection = stage_manager.resolve_stage_evaluator(stage_unit)
        if selection is not None:
            used_aliases.update(evaluator_aliases(selection))

    ligand_only = all(entry.get("kind") == "ligand" for entry in aliases.values())
    unsupported: list[str] = []
    for alias in sorted(used_aliases):
        conf = evaluator_terms.get(alias)
        if conf is None:
            unsupported.append(f"{alias}=<undefined>")
            continue
        try:
            typ = str(conf.get("_type") or "").strip().lower()
        except Exception:
            typ = str(getattr(conf, "_type", "") or "").strip().lower()
        if ligand_only and typ == "rf3":
            from astrolabe.config.component_config import merge_component_config

            settings = merge_component_config(args.evaluator, typ, conf, family="evaluator", resolve=False)
            fixed = settings.get("fixed_ligands") or {}
            overrides = {entry.get("ccd_id") for entry in fixed.values()
                         if entry.get("source") == "override" and entry.get("path")}
            ids = {entry.get("ccd_id") for entry in aliases.values()}
            if len(ids) == 1 and ids <= overrides and ctx.nonstandard_residues.custom_ccd:
                continue
        # The archive reader validates single-CCD ligand identity against the
        # supplied coordinates; it does not ask a non-AF3 model to encode CCD.
        if typ != "alphafold3" and not (ligand_only and typ == "generated_structure"):
            unsupported.append(f"{alias}={typ or '<unknown>'}")
    if unsupported:
        raise ValueError(
            "nonstandard_residues is not supported by these stage evaluators: "
            + ", ".join(unsupported)
            + ". Use AlphaFold3 for native input, RF3 with a matching single-ligand CCD override, or generated_structure for ligand-only coordinate replay."
        )


def apply_cyclization(args, *, runtime_context=None) -> None:
    spec = parse_cyclization(getattr(args, "cyclization", None))
    if spec is None:
        return

    with bind_runtime_context(runtime_context) as ctx:
        protomers = ctx.design_state.protomers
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


def _collect_random_protein_segments(*, runtime_context=None):
    """Collect protein segments that were created from numeric random ranges."""
    with bind_runtime_context(runtime_context) as ctx:
        design_state = ctx.design_state
        plan = {}
        for proto_name, protomer in design_state.protomers.items():
            if protomer.type != ProtomerTypes.PROTEIN:
                continue

            mutable_mask = protomer.mutable_mask
            segment_plan = []
            for idx, segment_name in enumerate(protomer.components):
                segment = design_state.segments.get(segment_name)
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


def _collect_mutable_protein_segments(*, runtime_context=None):
    """Collect every mutable protein segment for structure-based initialization."""
    with bind_runtime_context(runtime_context) as ctx:
        design_state = ctx.design_state
        plan = {}
        for proto_name, protomer in design_state.protomers.items():
            if protomer.type != ProtomerTypes.PROTEIN:
                continue

            mutable_mask = protomer.mutable_mask
            segment_plan = []
            for idx, segment_name in enumerate(protomer.components):
                segment = design_state.segments.get(segment_name)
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
    return run_config_lifecycle.resolve_construction_config(args)["kind"]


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
    *,
    runtime_context=None,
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
    if segment_overrides_raw:
        segments = resolve_runtime_context(runtime_context).design_state.segments
        for segment_ref, residues_raw in segment_overrides_raw.items():
            segment_name = str(segment_ref or "").strip()
            if not segment_name:
                raise ValueError("initializer.sampling.aa_set.segments contains an empty segment name.")
            segment = segments.get(segment_name)
            if segment is None:
                raise ValueError(
                    f"initializer.sampling.aa_set.segments references unknown segment {segment_name!r}."
                )
            segment_residues_by_id[id(segment)] = _normalize_aa_set(residues_raw)

    return default_residues, segment_residues_by_id


def _collect_unique_random_protein_segments(*, runtime_context=None):
    with bind_runtime_context(runtime_context) as ctx:
        design_state = ctx.design_state
        plan = {}
        for proto_name, protomer in design_state.protomers.items():
            if protomer.type != ProtomerTypes.PROTEIN:
                continue

            locked = set(getattr(protomer, "locked_positions", frozenset()))
            segment_plan: dict[int, tuple[str, object, set[int]]] = {}
            for idx, segment_name in enumerate(protomer.components):
                segment = design_state.segments.get(segment_name)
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


def _apply_aa_set_initializer(args, *, runtime_context=None) -> None:
    from astrolabe.core.sequence_sampling import sample_sequence

    ctx = resolve_runtime_context(runtime_context)
    random_plan = _collect_unique_random_protein_segments(runtime_context=ctx)
    if not random_plan:
        logging.info("No randomly initialized protein segments detected for aa_set initialization.")
        return

    init_cfg = _initializer_config(args)
    if init_cfg.get("aa_set") is None:
        default_residues = [
            aa
            for aa in "ACDEFGHIKLMNPQRSTVWY"
            if aa not in ctx.mutation_policy.excluded_amino_acids
        ]
        segment_residues_by_id = {}
    else:
        default_residues, segment_residues_by_id = _resolve_aa_set_initializer_config(
            init_cfg["aa_set"], runtime_context=ctx
        )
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
            sample = sample_sequence(
                segment.sequence,
                (int(rel) for rel in mutable_positions),
                residues,
                rng=random,
                x_fraction=float(init_cfg["x_fraction"]) if "x_fraction" in init_cfg else None,
            )
            segment.sequence = sample.sequence
            segment.initialized_from_random = False
            updated_segments += 1

    logging.info(
        "Reinitialized %d protein segment(s) with aa_set initializer (%s).",
        updated_segments,
        residues_label,
    )


def _apply_mask_mix_initializer(args, *, runtime_context=None) -> None:
    ctx = resolve_runtime_context(runtime_context)
    random_plan = _collect_random_protein_segments(runtime_context=ctx)
    if not random_plan:
        logging.info("No randomly initialized protein segments detected for mask_mix initialization.")
        return

    init_cfg = _initializer_config(args)
    mask_fraction = _normalize_mask_fraction(init_cfg.get("mask_fraction"))
    residues = _resolve_mask_mix_residue_set(args, init_cfg)

    updated_segments = 0
    total_masked = 0
    for _proto_name, segments in random_plan.items():
        protomer_positions = [
            pos for _name, _slice, mutable_positions in segments for pos in mutable_positions
        ]
        mask_count = round(len(protomer_positions) * mask_fraction)
        masked_positions = (
            set(random.sample(protomer_positions, k=mask_count)) if mask_count else set()
        )
        for segment_name, seg_slice, mutable_positions in segments:
            segment = ctx.design_state.segments.get(segment_name)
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


def _apply_pssm_initializer(args, *, runtime_context=None) -> None:
    with bind_runtime_context(runtime_context) as ctx:
        random_plan = _collect_random_protein_segments(runtime_context=ctx)
        if not random_plan:
            logging.info("No randomly initialized protein segments detected for PSSM initialization.")
            return

        init_cfg = _initializer_config(args)
        pssm_mapping = _load_pssm_mapping(init_cfg.get("pssm"))

        missing = [name for name in random_plan if name not in pssm_mapping]
        if missing:
            raise ValueError(
                "initializer.sampling.pssm is missing protomer entries for: "
                + ", ".join(sorted(missing))
            )

        updated_segments = 0
        for proto_name, segments in random_plan.items():
            protomer = ctx.design_state.protomers.get(proto_name)
            if protomer is None:
                continue
            rows = _normalize_protomer_pssm_rows(
                pssm_mapping[proto_name],
                protomer_name=proto_name,
                expected_length=protomer.length,
            )
            for segment_name, seg_slice, mutable_positions in segments:
                segment = ctx.design_state.segments.get(segment_name)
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


def _apply_dplm_initializer(args, *, runtime_context=None, dplm_runner_cls=None):
    """One seed-bound native bank per protomer, with no redraw or raw fallback."""
    with bind_runtime_context(runtime_context) as ctx:
        runner_conf = _resolve_dplm_runner_config(args)
        if not runner_conf:
            raise ValueError("generator=dplm requires a configured DPLM runner")
        if runner_conf.get("quality_filter_fallback_to_raw") or int(
            runner_conf.get("quality_filter_max_rounds", 1)
        ) > 1:
            raise ValueError(
                "DPLM initialization does not support fallback or repeated quality-filter sampling"
            )
        if int(runner_conf.get("quality_filter_attempt_num_samples", 0)):
            raise ValueError(
                "Set DPLM num_samples explicitly; quality_filter_attempt_num_samples is unsupported"
            )
        if not runner_conf.get("daemon", True):
            raise ValueError("DPLM initialization requires daemon=true for seed-bound request receipts")
        count = runner_conf.get("num_samples", 1)
        if type(count) is not int or count < 1:
            raise ValueError("DPLM initialization num_samples must be a positive integer")
        plan = _collect_random_protein_segments(runtime_context=ctx)
        if not plan:
            raise ValueError(
                "DPLM initialization requires mutable protein segments declared with numeric lengths"
            )
        runner_conf.setdefault("work_dir", str(pathlib.Path(args.raw_model_results_dir) / "DPLM_init"))
        q_cfg = build_quality_filter_config(runner_conf.get("quality_filter") or {})
        runner_cls = DPLMRunner if dplm_runner_cls is None else dplm_runner_cls
        runner = runner_cls(runner_conf)
        updates = {}
        native = []
        path = pathlib.Path(args.out_dir) / "dplm_initialization.json"
        component = {"generator": "dplm", "status": "started", "requests": native}
        active_error = None
        retained = False
        try:
            for index, (proto_name, segments) in enumerate(plan.items()):
                protomer = ctx.design_state.protomers[proto_name]
                masked = list(protomer.sequence)
                for _name, _slice, positions in segments:
                    for position in positions:
                        masked[position] = "<mask>"
                task = {"name": proto_name, "masked_sequence": "".join(masked), "num_samples": count}
                native_seed = int(args.seed) + index
                request = {
                    "protomer": proto_name,
                    "seed": native_seed,
                    "sample_count": count,
                    "masked_sequence": task["masked_sequence"],
                    "status": "started",
                }
                native.append(request)
                samples, receipts = runner.design_proposal_bank(task, seed=native_seed)
                request.update(status="received", samples=list(samples), receipts=list(receipts))
                if len(samples) != count:
                    raise ValueError(
                        f"DPLM {proto_name}: requested {count} samples, received {len(samples)}"
                    )
                accepted = samples
                if runner_conf.get("quality_filter_enable", True):
                    accepted, _ = filter_dplm_sequences(
                        samples, cfg=q_cfg, expected_length=protomer.length
                    )
                if not accepted:
                    raise ValueError(f"DPLM {proto_name}: no sample passed quality filtering; no redraw")
                selected = accepted[0]
                if len(selected) != protomer.length or set(selected) - set("ACDEFGHIKLMNPQRSTVWY"):
                    raise ValueError(f"DPLM {proto_name}: invalid native sequence length/alphabet")
                mutable = {position for _name, _slice, positions in segments for position in positions}
                if any(
                    selected[position] != residue
                    for position, residue in enumerate(protomer.sequence)
                    if position not in mutable
                ):
                    raise ValueError(f"DPLM {proto_name}: native output changed fixed/context residues")
                if any(
                    len({selected[position] for position in group}) > 1
                    for group in protomer.tied_positions
                ):
                    raise ValueError(f"DPLM {proto_name}: native output violates tied positions")
                request.update(status="selected", selected_sample_index=samples.index(selected))
                for name, segment_slice, positions in segments:
                    segment = ctx.design_state.segments[name]
                    proposed = list(segment.sequence)
                    for position in positions:
                        proposed[position - segment_slice.start] = selected[position]
                    value = "".join(proposed)
                    identity = id(segment)
                    if identity in updates and updates[identity][1] != value:
                        raise ValueError(
                            f"DPLM produced inconsistent values for shared segment {name!r}"
                        )
                    updates[identity] = (name, value)
            component["status"] = "completed"
            alias = args.initializer.get("dplm_alias")
            mutator_cfg = args.get("mutator") or {}
            enabled = mutator_cfg.get("enabled_aliases")
            if enabled is None:
                enabled = tuple((mutator_cfg.get("mutator_terms") or {}).keys())
            owner = ctx.components.resource_owner
            if alias and alias in enabled and runner.device == "cpu" and owner is not None:
                lease = DPLMInitializerLease(runner)
                owner.add(lease, "initializer.dplm")
                ctx.initializer_state.dplm_execution_owner = lease
                retained = True
        except BaseException as error:
            from astrolabe.design.runtime import outcome_is_unknown

            active_error = error
            component.update(
                status="unknown" if outcome_is_unknown(error) else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            try:
                if not retained:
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
            segment = ctx.design_state.segments[name]
            segment.sequence = sequence
            segment.initialized_from_random = False
        from astrolabe.initializers.base import InitializerResult

        return InitializerResult(mode="generator", manifest_path=path)


def reinitialize_random_segments_with_dplm(
    args, *, runtime_context=None, apply_initializer_fn=None
) -> None:
    if not getattr(args, "reinitialize_random_segments_with_dplm", False):
        return
    run_config_lifecycle.resolve_construction_config(args)
    ctx = resolve_runtime_context(runtime_context)
    if apply_initializer_fn is None or apply_initializer_fn is apply_initializer:
        apply_initializer(args, mutators=ctx.components.mutators, runtime_context=ctx)
    else:
        apply_initializer_fn(args, mutators=ctx.components.mutators)


def build_initializer(args, *, mutators=None, runtime_context=None, callbacks=None):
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
    with bind_runtime_context(runtime_context) as ctx:
        segment_plan = (
            _collect_mutable_protein_segments(runtime_context=ctx)
            if registration.uses_segment_plan
            else {}
        )
        if callbacks is None:
            resolved_callbacks = {
                "sequence_sampling": functools.partial(
                    _apply_sequence_sampling_initializer, runtime_context=ctx
                ),
                "dplm": functools.partial(_apply_dplm_initializer, runtime_context=ctx),
                "aa_set": functools.partial(_apply_aa_set_initializer, runtime_context=ctx),
                "mask_mix": functools.partial(_apply_mask_mix_initializer, runtime_context=ctx),
                "pssm": functools.partial(_apply_pssm_initializer, runtime_context=ctx),
            }
        else:
            resolved_callbacks = callbacks
        return construct_initializer(
            mode,
            args=args,
            mutators=mutators,
            segment_plan=segment_plan,
            callbacks=resolved_callbacks,
        )


def _apply_sequence_sampling_initializer(args, *, runtime_context=None):
    sampling = _initializer_config(args)
    method = sampling.get("method", "random")
    if method == "random":
        return  # Numeric Segment construction already consumed the run RNG.
    callbacks = {
        "aa_set": _apply_aa_set_initializer,
        "mask_mix": _apply_mask_mix_initializer,
        "pssm": _apply_pssm_initializer,
    }
    if method == "aa_set" and sampling.get("aa_set") is None and "x_fraction" not in sampling:
        return  # All permitted amino acids, as in numeric Segment sampling.
    return callbacks[method](args, runtime_context=runtime_context)


def apply_initializer(args, *, mutators=None, runtime_context=None, build_initializer_fn=None):
    """Apply once; every construction attempt retains a bounded receipt."""
    mode = _resolve_initializer_mode(args)
    receipt = pathlib.Path(args.out_dir) / "initialization.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        raise RuntimeError(
            f"Initialization already has a receipt at {receipt}; it cannot authorize an automatic replay"
        )
    with bind_runtime_context(runtime_context) as ctx:
        before = {name: proto.sequence for name, proto in ctx.design_state.protomers.items()}
        run_id = ctx.run_id
        numeric_sampling = mode == "sequence_sampling" or args.initializer.get("generator") == "dplm"
        site_plan = (
            _collect_unique_random_protein_segments(runtime_context=ctx)
            if numeric_sampling
            else _collect_mutable_protein_segments(runtime_context=ctx)
        )
        if numeric_sampling:
            mutable_sites = sum(
                len(positions)
                for segments in site_plan.values()
                for _name, _segment, positions in segments
            )
        else:
            sites = set()
            for segments in site_plan.values():
                for name, segment_slice, positions in segments:
                    sites.update(
                        (id(ctx.design_state.segments[name]), int(position - segment_slice.start))
                        for position in positions
                    )
            mutable_sites = len(sites)
        record = {
            "protocol": "astrolabe.initialization.v1",
            "kind": mode,
            "candidate_id": f"{run_id}:initial",
            "run_id": run_id,
            "seed": args.seed,
            "attempt": 0,
            "candidate_count": 1,
            "budget": {
                "initial_candidate_limit": 1,
                "mutable_site_count": mutable_sites,
                "search_steps_charged": 0,
                "search_mutations_charged": 0,
                "native_sample_budget_source": "effective initializer/Mutator settings in config.yaml and component receipts",
            },
            "configuration": OmegaConf.to_container(args.initializer, resolve=True),
            "input_sequences": before,
            "status": "started",
        }
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        try:
            if build_initializer_fn is None or build_initializer_fn is build_initializer:
                initializer = build_initializer(args, mutators=mutators, runtime_context=ctx)
            else:
                initializer = build_initializer_fn(args, mutators=mutators)
            with event_span(
                logger=logger,
                component="initializer",
                alias=mode,
                stage="initialization",
                step=0,
                detail=initializer.__class__.__name__,
            ) as span:
                result = initializer.apply()
                sequences = {
                    name: proto.sequence for name, proto in ctx.design_state.protomers.items()
                }
                result = replace(result, sequences=sequences)
                span.finish(
                    artifact=result.structure_path or receipt,
                    result=mode,
                    sequence_count=len(sequences),
                )
            record.update(
                status="completed",
                sequences=sequences,
                structure_path=str(result.structure_path) if result.structure_path else None,
                component_manifest=str(result.manifest_path) if result.manifest_path else None,
            )
        except BaseException as error:
            from astrolabe.design.runtime import outcome_is_unknown

            record.update(
                status="unknown" if outcome_is_unknown(error) else "failed",
                error=f"{type(error).__name__}: {error}",
                partial_sequences={
                    name: proto.sequence for name, proto in ctx.design_state.protomers.items()
                },
            )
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

    units = (
        [stage_manager.current_setting]
        if current_only
        else getattr(stage_manager, "stage_args", {}).values()
    )
    for unit in units:
        selection = stage_manager.resolve_stage_evaluator(unit)
        if selection is not None:
            used_aliases.update(evaluator_aliases(selection))
        gate = getattr(unit, "transition_consistency_gate", None)
        gate_alias = getattr(gate, "evaluator", None) if gate is not None else None
        if gate_alias is not None:
            used_aliases.update(evaluator_aliases(gate_alias))

    uses_alphafold3 = False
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
            uses_alphafold3 = True
    return uses_alphafold3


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


def _needs_molfile_to_params(args, *, runtime_context=None) -> bool:
    from astrolabe.config.mutator_config import (
        resolve_vdm_ligand_term,
        vdm_ligand_uses_builtin_native_adapter,
    )

    mutators = getattr(args, "mutator", {}) or {}
    terms = mutators.get("mutator_terms", {}) or {}
    enabled = mutators.get("enabled_aliases")
    native_vdm = any(
        str(term.get("_type", "")).lower() == "vdm_ligand"
        and vdm_ligand_uses_builtin_native_adapter(resolve_vdm_ligand_term(term, args, alias=alias))
        for alias, term in terms.items()
        if term is not None and (enabled is None or alias in enabled)
    )
    if not (bool(getattr(args, "enable_pyrosetta", False)) or native_vdm):
        return False
    ctx = resolve_runtime_context(runtime_context)
    has_smiles_or_ccd = any(
        p.type in (ProtomerTypes.SMILES, ProtomerTypes.CCD)
        for p in ctx.design_state.protomers.values()
    )
    has_nonstandard_aliases = bool(
        ctx.nonstandard_residues.ptm_aliases
        or ctx.nonstandard_residues.ligand_aliases
    )
    return bool(has_smiles_or_ccd or has_nonstandard_aliases)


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

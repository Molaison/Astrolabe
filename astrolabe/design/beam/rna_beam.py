"""Scientific adapters for archived NA-MPNN/AlphaFold 3 RNA refinement.

Search control is the generic branching coordinator. This module validates
the archived RNA protocol, supplies native proposal/evaluation/measurement
callbacks, and projects completed branch records into the historical output
files. It contains no search loop or second budget/frontier owner.

``search.prepare_only`` is a boolean execution control (default false). True
persists model-free preparation and returns without a final Beam. Its artifacts
are readable through ``rna_prepared.read_rna_prepared``; they are not a native
execution-resume checkpoint. Remote AF3 services and unverified daemon runtime
changes are outside this local prepared contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import copy
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from astrolabe.design.legacy import capture_legacy_candidate
from astrolabe.design.native_sequence import (
    finalize_pending_mutations,
    native_sequence_key as _sequence_key,
    restore_native_sequence as _restore_sequence,
)
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.retention import PersistenceLayout
from astrolabe.design.owner import scientific_session
from astrolabe.design.store import DataclassCodec
from astrolabe.design.types import Blob, Key


@dataclass(frozen=True)
class _RNAPreparedCheckpoint:
    protocol: Key
    candidate: Blob
    rng_before: Blob
    rng_after: Blob


@dataclass(frozen=True)
class _BivalentRawOutput:
    model_path: Path
    confidence_path: Path


_RNA_PREPARED_CODEC = DataclassCodec(
    _RNAPreparedCheckpoint,
    "astrolabe.rna-beam.prepared/v1",
    nested_types=(Blob, Key),
)


def _single_component(terms, expected_type: str) -> str:
    active = [(str(alias), term) for alias, term in terms.items() if term is not None]
    if len(active) != 1 or str(active[0][1].get("_type", "")).lower() != expected_type:
        raise ValueError(f"RNA beam search requires exactly one {expected_type} component")
    return active[0][0]


def _validate_sequence_statements(seqs) -> None:
    # The native RNA random-segment parser does not set initialized_from_random.
    for statement in seqs.values():
        for token in str(statement).split():
            segment = token.split("@", 1)[0].lstrip("+")
            if segment and set(segment) <= set("0123456789-+"):
                raise ValueError("RNA beam refinement requires a supplied candidate sequence, not random-length segments")


def _validate_shared_rna(protomers, segments, oligo: str | None = None) -> str:
    from astrolabe.core.protomer_config_parser import ProtomerTypes

    oligo = oligo or "".join(protomers)
    if oligo not in ("AAAA", "AAAAA", "ABCD", "ABCDE") or set(oligo) != set(protomers):
        raise ValueError("RNA oligomers require oligo: [AAAA]/[AAAAA], or shared protomers ABCD/ABCDE")
    first = protomers["A"]
    component_ids = [id(segments[name]) for name in first.components]
    if len(set(component_ids)) != len(component_ids):
        raise ValueError("This oligomer workflow requires interchain sharing, without intrachain repeats")
    for proto in protomers.values():
        if proto.type != ProtomerTypes.RNA or len(proto.sequence) != 87 or set(proto.sequence) - set("ACGU"):
            raise ValueError("Every oligomer chain must be an explicit, unmodified 87-nucleotide A/C/G/U RNA sequence")
        if [id(segments[name]) for name in proto.components] != component_ids:
            raise ValueError("All RNA chains must reference the same ordered segments (e.g. A: '<sequence>@shared'; B: shared)")
        if proto.ptm_dict or not proto.mutable_mask.all():
            raise ValueError("RNA oligomer refinement requires all 87 standard nucleotides to be mutable")
    return oligo


def _expand_repeated_protomer(oligo: str) -> str:
    """Map AF3's distinct chain IDs to native shared-segment protomer views.

    NAMPNN addresses physical chains by protomer name; repeating A directly
    would address only chain A of AF3's A/B/C/D[/E] structure.
    """
    if set(oligo) != {"A"}:
        return oligo
    from astrolabe.core.protomer_config_parser import Protomer
    from astrolabe.core.runtime_context import resolve_runtime_context

    design_state = resolve_runtime_context().design_state
    physical_oligo = "ABCDE"[:len(oligo)]
    statement = " ".join(design_state.protomers["A"].components)
    for name in physical_oligo[1:]:
        proto = Protomer(name, statement, "rna")
        design_state.protomers[name] = proto
        design_state.mutable_protomers[name] = proto
    return physical_oligo


_BIVALENT_REPEAT_NT = 20


def _validate_bivalent_layout(oligo, protomers):
    if oligo != "ABC" or list(protomers) != list("ABC"):
        raise ValueError("Bivalent RNA requires ordered RNA A and U1A proteins B/C, oligo: [ABC]")


def _validate_bivalent_rna(protomers, segments, oligo: str) -> str:
    from astrolabe.core.protomer_config_parser import ProtomerTypes

    _validate_bivalent_layout(oligo, protomers)
    rna = protomers["A"]
    if rna.type != ProtomerTypes.RNA or len(rna.components) != 2:
        raise ValueError("RNA A must contain two references to one shared 20nt segment")
    first, second = (segments[name] for name in rna.components)
    if first is not second or len(first.sequence) != _BIVALENT_REPEAT_NT or set(first.sequence) - set("ACGU"):
        raise ValueError("RNA A must contain two identical shared 20nt repeats, e.g. '20@repeat repeat'")
    if rna.ptm_dict or not rna.mutable_mask.all():
        raise ValueError("Both RNA repeats must be unmodified and mutable")
    for chain in ("B", "C"):
        proto = protomers[chain]
        if proto.type != ProtomerTypes.PROTEIN or proto.length != 96 or proto.mutable_mask.any():
            raise ValueError("Bivalent RNA requires fixed 96-residue U1A protein chains B/C")
    if protomers["B"].sequence != protomers["C"].sequence:
        raise ValueError("The two fixed U1A proteins must have identical sequences")
    return oligo


def _normalize_bivalent_sequence_statement(statement: str) -> str:
    """The native RNA random initializer expects a range, including fixed lengths."""
    tokens = statement.split()
    for index, token in enumerate(tokens):
        definition, *aliases = token.split("@")
        if definition == str(_BIVALENT_REPEAT_NT):
            tokens[index] = "@".join([f"{definition}-{definition}", *aliases])
    return " ".join(tokens)


def _bivalent_start_statement(initialization, seqs, start):
    if initialization == "archived":
        if start is None:
            raise ValueError("archived bivalent_geometry refinement requires start or archived_starts")
        return f"{start['sequence']}@repeat repeat"
    if initialization == "random":
        return f"{_BIVALENT_REPEAT_NT}@repeat repeat"
    if initialization == "configured":
        return seqs["A"]
    raise ValueError("Bivalent initialization must be archived, random, or configured")


def _preview_bivalent_statement(statement, seed, source):
    """Resolve only the repeat length. No bases or native RNG state are consumed."""
    from astrolabe.core.protomer_config_parser import clean_statement
    from astrolabe.core.sequence_ranges import parse_random_length_range

    tokens = statement.split() if isinstance(statement, str) else []
    if len(tokens) != 2:
        raise ValueError(f"{source}: expected two references to one shared 20nt RNA segment")
    definition, *aliases = tokens[0].split("@")
    reference = clean_statement(tokens[1].split("@", 1)[0])
    if reference not in ("A_1", *aliases) or not reference:
        raise ValueError(f"{source}: the second RNA segment must reference the first 20nt segment")
    if definition and set(definition) <= set("0123456789-"):
        minimum, maximum = parse_random_length_range(definition)
        length = minimum
        if minimum != maximum:
            # RNA A is the first protomer. Its first draw is RnaRandomHandler's
            # inclusive randint under the repeat seed.
            import numpy as np

            length = np.random.RandomState(seed).randint(minimum, maximum + 1)
        tokens[0] = "@".join([str(length), *aliases])
    else:
        if not definition or set(definition) - set("ACGU"):
            raise ValueError(f"{source}: bivalent repeats must be mutable, unmodified A/C/G/U RNA")
        length = len(definition)
    if length != _BIVALENT_REPEAT_NT:
        raise ValueError(f"{source}: bivalent RNA requires one shared 20nt segment repeated twice, got {length}nt")
    return " ".join(tokens)


def bivalent_preview_config(cfg):
    """Give startup the sequences and folding state consumed by this RNA search."""
    from omegaconf import OmegaConf
    from astrolabe.core.protomer_config_parser import ProtomerTypes
    from astrolabe.design.repeats import plan_repeat_runs

    search = cfg.search
    seqs = cfg.get("seqs") or {}
    oligos = cfg.get("oligo") or ["".join(seqs)]
    if len(oligos) != 1:
        raise ValueError("RNA beam search refines exactly one configured oligomer")
    oligo = oligos[0]
    _validate_bivalent_layout(oligo, seqs)
    if ProtomerTypes.from_alias((cfg.get("types") or {}).get("A", "protein")) != ProtomerTypes.RNA:
        raise ValueError("types.A: bivalent repeat segments require RNA")
    initialization = str(search.get("initialization", "configured")).strip().lower()
    preview = copy.deepcopy(cfg)
    # Dependency planning also accepts templates with no output directory.
    # Repeat seeds and starts do not depend on the output path.
    plan_cfg = cfg if cfg.get("out_dir") else OmegaConf.merge(cfg, {"out_dir": "."})
    for repeat in plan_repeat_runs(plan_cfg):
        starts, index = _archived_start_options(search, repeat, initialization)
        start = starts[int(index)] if initialization == "archived" and starts else None
        initial = repeat.initial_sequence
        configured = {"A": initial["value"]} if initial and initial["target"] == "A" else seqs
        statement = _bivalent_start_statement(initialization, configured, start)
        # Every accepted repeat has the same residue bounds. Keep its aliases
        # so that the common reference checker can resolve the shared segment.
        source = f"archived start for repeat {repeat.number}" if initialization == "archived" else "seqs.A"
        preview.seqs.A = _preview_bivalent_statement(statement, repeat.seed, source)

    site = cfg.get("binding_site")
    if isinstance(site, Mapping):
        if "binder" in site or "target" in site:
            preview.binding_site = {oligo: site}
        else:
            preview.binding_site = {oligo: site.get(oligo)}
        if cfg.get("stages"):
            # Trajectory stages can select other complexes. Check the RNA
            # search's selected site even when none of those stages uses ABC.
            from astrolabe.config.task_references import validate_references

            def fail(path, message):
                raise ValueError(f"{path}: {message}")

            fields = OmegaConf.masked_copy(preview, ["seqs", "types", "named_files", "binding_site"])
            validate_references(OmegaConf.to_container(fields), check_paths=False, fail=fail)
    return preview


def validate_bivalent_objective_weights(objective_weights) -> dict[str, float]:
    keys = {"weak_interface", "repeat_contacts", "repeat_plddt", "clashes"}
    if objective_weights is None or set(objective_weights) != keys:
        raise ValueError("objective_weights must explicitly provide weak_interface, repeat_contacts, repeat_plddt and clashes")
    weights = {key: float(objective_weights[key]) for key in sorted(keys)}
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("All objective weights must be finite and nonnegative; clashes is subtracted")
    return weights


def score_bivalent_rna(metrics: dict, objective_weights) -> float:
    """Archived contact/PAE objective; clash penalty saturates at one atom pair.

    Weight keys weak_interface/repeat_contacts/repeat_plddt multiply archived
    dual_interface/repeat_cohesion/weak_arm_plddt, respectively.
    """
    weights = validate_bivalent_objective_weights(objective_weights)
    values = {key: float(metrics[key]) for key in ("dual_interface", "repeat_cohesion", "weak_arm_plddt", "interchain_clashes")}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Bivalent objective metrics must be finite")
    return (weights["weak_interface"] * values["dual_interface"]
            + weights["repeat_contacts"] * values["repeat_cohesion"]
            + weights["repeat_plddt"] * values["weak_arm_plddt"]
            - weights["clashes"] * min(values["interchain_clashes"], 1))


def proposal_seed(run_seed: int, proposal_step: int) -> int:
    return (run_seed * 100003 + proposal_step) % 2147483647 or 1


def _same_structure_representation(left: Path, right: Path) -> bool:
    """Compare native structures except for canonical empty dummy metadata."""

    left_bytes = left.read_bytes()
    right_bytes = right.read_bytes()
    suffixes = {left.suffix.lower(), right.suffix.lower()}
    if suffixes & {".cif", ".mmcif"}:
        if suffixes != {".cif", ".mmcif"} and (
            left.suffix.lower() not in {".cif", ".mmcif"}
            or right.suffix.lower() not in {".cif", ".mmcif"}
        ):
            return False
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        left_fields = dict(MMCIF2Dict(str(left)))
        right_fields = dict(MMCIF2Dict(str(right)))
        for fields, path in ((left_fields, left), (right_fields, right)):
            marker = fields.pop("_dummy.title", None)
            if marker not in (None, [""]):
                raise ValueError(
                    f"non-empty _dummy.title serialization marker in {path}: {marker!r}"
                )
        return left_bytes == right_bytes or left_fields == right_fields
    return left_bytes == right_bytes


def _bind_bivalent_raw_output(
    scores, *, evaluator, evaluator_alias: str, candidate_id: str, step: int, assembly: str,
) -> None:
    """Retain this invocation's native ranking output before Score relocation."""

    if getattr(evaluator, "alias", None) != evaluator_alias:
        raise ValueError("bivalent raw output requires the selected evaluator's actual alias")
    # AlphaFold3Evaluator.prepare_output writes the ranking-selected model and
    # its confidence together under this invocation's step/assembly job. This
    # is a publication address, not a native SampleKey or request identity.
    identifier = f"step_{step:03d}_{assembly}"
    directory = Path(evaluator.output_dir) / identifier
    scores.bind_producer(evaluator_alias)
    scores.rna_beam_raw_outputs = {assembly: {
        "producer": evaluator_alias,
        "candidate_id": candidate_id,
        "model_path": str(directory / f"{identifier}_model.cif"),
        "confidence_path": str(directory / f"{identifier}_confidences.json"),
    }}


def _resolve_bivalent_raw_output(
    scores, *, assembly: str, evaluator_alias: str, candidate_id: str,
    raw_model_results_dir: Path,
) -> _BivalentRawOutput:
    """Validate the producer-bound raw publication of a restored Score."""

    from urllib.parse import quote

    bindings = getattr(scores, "rna_beam_raw_outputs", None)
    binding = bindings.get(assembly) if isinstance(bindings, Mapping) else None
    if (not isinstance(binding, Mapping)
            or set(binding) != {"producer", "candidate_id", "model_path", "confidence_path"}
            or binding["producer"] != evaluator_alias
            or binding["candidate_id"] != candidate_id):
        raise ValueError(f"{assembly}: missing or conflicting bivalent raw output binding")
    origin = scores.origins.get(assembly)
    if origin is None or origin.producer != evaluator_alias:
        raise ValueError(f"{assembly}: bivalent raw output does not match the Score producer")

    raw_model = Path(binding["model_path"])
    raw_confidence = Path(binding["confidence_path"])
    raw_root = (Path(raw_model_results_dir) / "evaluators"
                / ("alias-" + quote(evaluator_alias, safe="")) / "alphafold3")
    if (raw_model.parent.parent.resolve() != raw_root.resolve()
            or raw_confidence.parent != raw_model.parent
            or raw_model.name != f"{raw_model.parent.name}_model.cif"
            or raw_confidence.name != f"{raw_model.parent.name}_confidences.json"):
        raise ValueError(f"{assembly}: bivalent raw output is outside the selected evaluator publication")
    if not raw_model.is_file() or not raw_confidence.is_file():
        raise ValueError(f"{assembly}: bound AlphaFold 3 raw model or confidence is missing")
    if not _same_structure_representation(raw_model, Path(scores.complex_paths[assembly])):
        raise ValueError(f"{assembly}: bound AlphaFold 3 raw model differs from the restored structure")
    return _BivalentRawOutput(raw_model, raw_confidence)


def _measure_native_scores(
    *,
    scores,
    candidate_label: str,
    candidate_id: str,
    evaluator_alias: str,
    oligo: str,
    raw_model_results_dir: Path,
    objective_weights,
    bivalent: bool,
):
    """Run the complete RNA measurement body over restored native scores."""

    import shutil

    import numpy as np

    from astrolabe.analysis.rna_geometry import measure_bivalent_model
    from astrolabe.design.native_refinement import NativeMeasurement

    all_plddt = np.asarray(scores.plddt[oligo], dtype=float)
    metrics = {
        "mean_plddt": float(all_plddt.mean()),
        "rna_sequence": candidate_label,
    }
    score = metrics["mean_plddt"]
    if bivalent:
        model_path = Path(scores.complex_paths[oligo])
        raw_output = _resolve_bivalent_raw_output(
            scores, assembly=oligo, evaluator_alias=evaluator_alias,
            candidate_id=candidate_id, raw_model_results_dir=raw_model_results_dir,
        )
        metrics.update(
            measure_bivalent_model(
                raw_output.model_path,
                raw_output.confidence_path,
            )
        )
        sidecar = model_path.with_name(
            f"{model_path.stem.removesuffix('_model')}_confidences.json"
        )
        shutil.copy2(raw_output.confidence_path, sidecar)
        metrics["confidence_path"] = str(sidecar)
        score = score_bivalent_rna(metrics, objective_weights)
    return NativeMeasurement(
        score=score,
        metrics=metrics,
        structure_path=str(scores.complex_paths[oligo]),
    )


def _propose_native_candidate(
    mutator,
    candidate,
    scores,
    *,
    seed: int,
    step: int,
    generation: int,
    parent_id: int,
    proposal_index: int,
    assemblies: tuple[str, ...],
    state: str,
    data,
    label,
    diagnostics: dict | None = None,
):
    """Run one complete native mutation proposal and capture its candidate."""

    from astrolabe.cli.argparser import set_random_seeds
    from astrolabe.core.runtime_context import resolve_runtime_context
    from astrolabe.design.native_refinement import NativeProposal

    runtime_ctx = resolve_runtime_context()
    design_state = runtime_ctx.design_state
    set_random_seeds(seed)
    runtime_ctx.current_run_state.step = step
    mutator.runner.extra_args["seed"] = seed
    mutator.runner.job_name = (
        f"generation_{generation:04d}_parent_{parent_id:04d}"
        f"_proposal_{proposal_index:02d}"
    )
    if diagnostics is not None:
        diagnostics["before_sequences"] = {
            name: segment.sequence
            for name, segment in design_state.segments.items()
        }
    mutator.mutate(design_state.protomers, scores, {})
    if diagnostics is not None:
        diagnostics["pending_mutations"] = {
            name: list(segment.mutations or ())
            for name, segment in design_state.segments.items()
            if segment.mutations
        }
    finalize_pending_mutations()
    if diagnostics is not None:
        diagnostics["after_sequences"] = {
            name: segment.sequence
            for name, segment in design_state.segments.items()
        }
    child = capture_legacy_candidate(
        assemblies=assemblies,
        state=state,
        data=data,
    ).candidate
    return NativeProposal(child, label(child))


def beam_expansion_order(parents, proposals_per_parent):
    """Archived round-robin order keeps a partial final generation balanced."""
    return [(parent, index) for index in range(proposals_per_parent) for parent in parents]


def _rna_scientific_config(
    args,
    *,
    seed: int,
    beam_width: int,
    proposals_per_parent: int,
    max_evaluations: int,
    objective_weights,
    initialization: str,
    proposal_batch_size: int,
) -> dict:
    from omegaconf import OmegaConf

    raw = OmegaConf.to_container(args, resolve=False)
    if not isinstance(raw, dict):
        raise TypeError("RNA execution config must resolve to a mapping")
    for name in (
        "beam_search",
        "debug",
        "logging",
        "out_dir",
        "raw_model_results_dir",
        "repeat_index",
        "repeat_plan",
        "repeats",
        "resume",
        "search",
        "summary_format",
        "task_name",
    ):
        raw.pop(name, None)
    raw["seed"] = seed
    configured_search = args.get("search") or args.get("beam_search")
    proposal_request_budget = (
        configured_search.get("max_proposal_requests")
        if configured_search is not None
        else None
    )
    raw["search"] = {
        "algorithm": "rna_beam",
        "width": beam_width,
        "proposals_per_parent": proposals_per_parent,
        "max_evaluations": max_evaluations,
        "max_proposal_requests": proposal_request_budget,
        "proposal_batch_size": proposal_batch_size,
        "objective_weights": objective_weights,
        "initialization": initialization,
    }
    return raw


def _configured_path(value) -> Path | None:
    if value in (None, "", "null", "None"):
        return None
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def _selected_mapping(value) -> dict:
    from omegaconf import OmegaConf

    if value is None:
        return {}
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=False)
    return dict(value) if isinstance(value, Mapping) else {}


def _validate_rna_af3_context(effective) -> dict[str, str]:
    """Keep parent source/asset manifests within their attested local context."""
    import os
    import sys
    from astrolabe.core.component_contracts import af3_service_socket
    from astrolabe.evaluators.utils import _execution_controls
    from astrolabe.runtime.model_daemon import DaemonSpec
    from astrolabe.runtime.model_execution import execution_directory
    from astrolabe.runtime.provider_runtime import _provider_config

    if af3_service_socket(effective.get("service_socket")):
        raise ValueError(
            "RNA prepared provenance requires local AF3 execution; "
            "a local source/assets manifest cannot attest the remote service owner"
        )
    mode, options = _execution_controls(copy.deepcopy(effective))
    if mode.value != "daemon":
        return dict(mode=mode.value)  # The factory ignores child-only options.
    # Do not resolve interpreter symlinks: distinct virtual environments can
    # point at the same binary while importing different packages.
    if str(options.get("python_bin") or sys.executable) != sys.executable:
        raise ValueError(
            "RNA prepared provenance cannot attest AF3 execution_python_bin; "
            "use the current interpreter or omit this override"
        )
    if any(value != os.environ.get(key) for key, value in (options.get("env") or {}).items()):
        raise ValueError(
            "RNA prepared provenance cannot attest AF3 execution_env changes; "
            "omit overrides that differ from the current environment"
        )
    spec = DaemonSpec("alphafold3", "", {}, env=options.get("env"))
    if _provider_config(spec) is not None:
        raise ValueError(
            "RNA prepared provenance cannot attest an AF3 runtime provider; "
            "use the default local runtime without an AF3 provider"
        )
    child_cwd = Path(execution_directory(options.get("cwd")))
    if child_cwd != Path(execution_directory()):
        raise ValueError(
            "RNA prepared provenance cannot attest AF3 execution_cwd changes; "
            "use the default execution directory or omit this override"
        )
    if (not Path(str(effective.model_dir)).is_absolute()
            and child_cwd != Path.cwd().resolve()):
        raise ValueError(
            "RNA prepared provenance cannot bind relative AF3 model_dir across "
            "execution directories; use an absolute model_dir"
        )
    return dict(mode=mode.value, python_bin=sys.executable, cwd=str(child_cwd))


def _rna_selection_projection(
    scientific_config,
    *,
    config_root,
    evaluator_alias: str,
    mutator_alias: str,
):
    """Project the real RNA config into the selected-component helper schema.

    This copy exists only while computing scientific and asset identities. It
    never replaces or writes the configuration used to construct native models.
    """
    from astrolabe.config.component_config import merge_component_config
    from omegaconf import OmegaConf, open_dict

    # Every factory resolves against the original root. Resolve all selected
    # components before changing defaults OR the identity-only stage selection.
    resolved = []
    for family, alias, default_key in (
        ("mutator", mutator_alias, "NAMPNN"),
        ("evaluator", evaluator_alias, "alphafold3"),
    ):
        section = config_root[family]
        term = section[f"{family}_terms"][alias]
        effective = merge_component_config(section, default_key, term, family=family)
        resolved.append((family, alias, default_key, effective))

    projection = OmegaConf.create(copy.deepcopy(scientific_config))
    projection._set_flag("allow_objects", True)
    stages = _selected_mapping(projection.get("stages"))
    default = _selected_mapping(stages.get("default"))
    default["mutators"] = [mutator_alias]
    default["evaluator"] = evaluator_alias
    stages["default"] = default

    with open_dict(projection):
        projection.stages = stages
    for family, alias, default_key, effective in resolved:
        section = projection[family]
        if family == "mutator":
            repo_path = _configured_path(effective.get("repo_path"))
            if repo_path is None:
                raise ValueError("Selected RNA NA-MPNN repo_path is required")
            checkpoint = effective.get("checkpoint")
            checkpoint = (repo_path / "models" / "design_model" / "s_19137.pt"
                          if checkpoint is None else Path(str(checkpoint)).expanduser())
            if not checkpoint.is_absolute():
                checkpoint = repo_path / checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Selected RNA NA-MPNN checkpoint is not a file: {checkpoint}")
            effective.repo_path = str(repo_path)
            effective.checkpoint = str(checkpoint.resolve())
        else:
            context = _validate_rna_af3_context(effective)
            with open_dict(effective):
                effective.execution_mode = context["mode"]
                if context["mode"] == "daemon":
                    effective.execution_python_bin = context["python_bin"]
                    effective.execution_cwd = context["cwd"]
        with open_dict(section):
            section[default_key] = effective
            section[f"{family}_terms"] = {alias: {"_type": str(effective._type)}}
    return projection


def _rna_resource_content(
    scientific_config,
    *,
    projection,
) -> tuple[dict, tuple]:
    from astrolabe.design.configured_refinement import (
        _asset_manifest_record,
        _selected_asset_manifest,
    )
    from astrolabe.design.portable_native_builder import content_manifest

    manifest = _selected_asset_manifest(projection)
    if not manifest.complete:
        details = [
            f"{item.role}: {item.detail}"
            for item in manifest.components
            if item.state == "unsupported"
        ]
        raise ValueError(
            "RNA model assets cannot be content-verified: "
            + "; ".join(details)
        )

    supplemental_paths: dict[str, Path] = {}
    named_files = _selected_mapping(scientific_config.get("named_files"))
    for role, value in named_files.items():
        path = _configured_path(value)
        if path is not None:
            supplemental_paths[f"inputs/named-files/{role}"] = path
    homologies = _selected_mapping(scientific_config.get("homologies"))
    for role, value in homologies.items():
        # Inline homology specifications are already covered by the complete
        # scientific-config identity. Only external path-like values add file
        # content to the resource identity.
        if isinstance(value, Mapping):
            continue
        path = _configured_path(value)
        if path is not None:
            supplemental_paths[f"inputs/homologies/{role}"] = path
    supplemental = content_manifest(supplemental_paths, prefix="asset")
    return _asset_manifest_record(manifest), supplemental


def _rna_source_content(selected_config):
    from astrolabe.design.portable_native_builder import source_manifest

    root = Path(__file__).resolve().parents[2]
    design = root / "design"
    return source_manifest(
        None,
        {
            "source/extra/rna_beam": Path(__file__).resolve(),
            "source/extra/model_execution": root / "runtime" / "model_execution.py",
            "source/extra/runtime": design / "runtime.py",
            "source/extra/control_journal": design / "control_journal.py",
            "source/extra/branching": design / "branching.py",
            "source/extra/store": design / "store.py",
            "source/extra/legacy": design / "legacy.py",
            "source/extra/operations": design / "operations.py",
            "source/extra/native_support": design / "native_support.py",
            "source/extra/native_scores": design / "native_scores.py",
            "source/extra/native_refinement": design / "native_refinement.py",
            "source/extra/configured_refinement": (
                design / "configured_refinement.py"
            ),
            "source/components/mutator_registry": root / "mutators" / "base.py",
            "source/components/nampnn": root / "mutators" / "na_mpnn.py",
            "source/components/nampnn_runner": (
                root / "mutators" / "wrappers" / "na_mpnn_runner.py"
            ),
            "source/components/nampnn_daemon": (
                root / "mutators" / "wrappers" / "na_mpnn_daemon.py"
            ),
            "source/components/evaluator_registry": root / "evaluators" / "utils.py",
            "source/components/alphafold3": root / "evaluators" / "alphafold3.py",
            "source/components/alphafold3_wrapper": (
                root / "evaluators" / "wrappers" / "alphafold3.py"
            ),
            "source/core/protomer_config_parser": (
                root / "core" / "protomer_config_parser.py"
            ),
            "source/core/runtime_context": root / "core" / "runtime_context.py",
            "source/utils/base": root / "utils" / "base.py",
            "source/argparser": root / "cli" / "argparser.py",
        },
        args=selected_config,
    )


def _rna_provenance(
    args,
    *,
    seed: int,
    beam_width: int,
    proposals_per_parent: int,
    max_evaluations: int,
    objective_weights,
    initialization: str,
    evaluator_alias: str,
    mutator_alias: str,
    requested_oligo: str,
    oligo: str,
    proposal_batch_size: int,
):
    from astrolabe.design.configured_refinement import _scientific_config_payload
    from astrolabe.design.portable_native_builder import _selected_scientific_payload
    from astrolabe.design.beam.rna_prepared import RNAProvenance

    scientific_config = _rna_scientific_config(
        args,
        seed=seed,
        beam_width=beam_width,
        proposals_per_parent=proposals_per_parent,
        max_evaluations=max_evaluations,
        objective_weights=objective_weights,
        initialization=initialization,
        proposal_batch_size=proposal_batch_size,
    )
    projection = _rna_selection_projection(
        scientific_config, config_root=args,
        evaluator_alias=evaluator_alias, mutator_alias=mutator_alias,
    )
    assets, inputs = _rna_resource_content(
        scientific_config, projection=projection,
    )
    return RNAProvenance(
        scientific_config=scientific_config,
        selected_config=_scientific_config_payload(projection),
        selected_components=_selected_scientific_payload(projection),
        sources=_rna_source_content(projection),
        assets=assets,
        inputs=inputs,
        controls=dict(
            seed=seed, beam_width=beam_width, proposals_per_parent=proposals_per_parent,
            max_evaluations=max_evaluations, objective_weights=objective_weights,
            initialization=initialization, requested_oligo=requested_oligo, oligo=oligo,
            evaluator_alias=evaluator_alias, mutator_alias=mutator_alias,
            proposal_batch_size=proposal_batch_size,
        ),
    )


def _write_table(path: Path, records: list[dict]) -> None:
    metric_names = sorted({key for row in records for key in row["metrics"]})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "evaluation_id", "proposal_step", "sequence", "generation", "parent_id", "status",
            "score", "structure_path", "entered_beam", "in_final_beam",
        ] + metric_names)
        writer.writeheader()
        for row in records:
            writer.writerow({**{key: value for key, value in row.items() if key != "metrics"}, **row["metrics"]})


def _validate_archived_search(cfg):
    """Validate an explicitly selected scientific adapter on every entry."""
    search = cfg.get("search")
    if search is None:
        return
    from astrolabe.config.configuration import validate_execution_selection

    if validate_execution_selection(cfg) != "rna_beam":
        raise ValueError("archived refinement requires search.algorithm='rna_beam'")
    unknown = set(search) - {
        "algorithm", "policy", "width", "proposals_per_parent",
        "max_evaluations", "measurement", "initialization", "start",
        "archived_starts", "archived_start", "objective_weights", "summary_format",
        "resume", "max_proposal_requests", "prepare_only", "proposal_batch_size",
    }
    if unknown:
        raise ValueError(f"unsupported archived search fields: {sorted(unknown)!r}")
    if cfg.get("beam_search"):
        raise ValueError("legacy beam_search conflicts with explicit search")
    if (str(search.get("measurement", "")).strip().lower() == "confidence"
            and search.get("objective_weights") is not None):
        raise ValueError(
            "search.objective_weights is only supported by "
            "search.measurement='bivalent_geometry'. Confidence uses mean pLDDT; "
            "remove search.objective_weights or set it to null."
        )
    summary_format = search.get("summary_format")
    if summary_format is not None and str(summary_format).strip().lower() != "json":
        raise ValueError("search.summary_format must be null or 'json'")
    resume = search.get("resume", False)
    if type(resume) is not bool:
        raise ValueError("search.resume must be boolean")
    if type(search.get("prepare_only", False)) is not bool:
        raise ValueError("search.prepare_only must be boolean")
    proposal_request_budget = search.get("max_proposal_requests")
    if proposal_request_budget is not None and (
        type(proposal_request_budget) is not int
        or proposal_request_budget < 1
    ):
        raise ValueError(
            "search.max_proposal_requests must be a positive integer"
        )
    policy = search.get("policy")
    if policy is None:
        policy = {}
    if not hasattr(policy, "get"):
        raise TypeError("cfg.search.policy must be a mapping")
    controls = {"width", "proposals_per_parent", "max_evaluations", "proposal_batch_size"}
    if set(policy) - controls:
        raise ValueError("cfg.search.policy contains unsupported controls")
    for name in controls.intersection(search).intersection(policy):
        if search[name] != policy[name]:
            raise ValueError(f"conflicting cfg.search.{name} and policy.{name}")
    batch_size = search.get("proposal_batch_size", policy.get("proposal_batch_size", 1))
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("cfg.search proposal_batch_size must be a positive integer")


def run_rna_beam(
    cfg, *, out_dir, seed: int, beam_width: int = 8,
    proposals_per_parent: int = 4, max_evaluations: int = 1000,
) -> dict:
    """Run the paper's 4/5-chain, 87-nt RNA oligomer refinement.

    ``cfg`` is a composed Astrolabe DictConfig with ``seqs``, ``types``,
    ``homologies`` and exactly one enabled NA-MPNN/AF3 term in their respective
    component maps. ``oligo: [AAAA]``/``[AAAAA]`` repeats candidate protomer A;
    alternatively, A defines a shared segment alias and B--D/E reuse it.
    The archived protocol uses five diffusion samples per evaluation: its
    pLDDT objective averages samples/residues while the retained structure is
    selected by AF3 ranking_score. These distinct aggregation rules are
    recorded in the summary. No random initializer, cached initial score or
    structure-start acceptance rule is used. ``out_dir`` is the exact new run
    directory, not its parent; it must not already exist.

    One AF3 model and one mutator wrapper are reused. The existing NA-MPNN
    wrapper launches its native subprocess for each proposal. Seeds for both
    proposals/native sampling use (seed*100003+proposal_step)%2147483647 or 1;
    AF3 uses the unchanged run seed for every sequence.

    Returns the JSON-serializable final beam and budget summary. Artifacts are
    01_evaluations.jsonl (append-only events, including failed calls),
    02_evaluations.csv (scores in [0,1], entry/final selection flags),
    03_final_beam.json, 04_config.yaml and native structures/raw_model_results.
    Predictor and proposal failures propagate unchanged, without replacement.
    """
    return _run_rna_scientific_composition(
        cfg,
        out_dir=out_dir,
        seed=seed,
        beam_width=beam_width,
        proposals_per_parent=proposals_per_parent,
        max_evaluations=max_evaluations,
        objective_weights=None,
    )


def run_bivalent_rna_beam(
    cfg, *, out_dir, seed: int, beam_width: int, proposals_per_parent: int,
    objective_weights, max_evaluations: int = 200,
) -> dict:
    """Optimize RNA A='20@repeat repeat' with two fixed 96-aa U1A chains B/C.

    The shared 20nt unit is initialized once and is the sequence
    deduplication key; every prediction contains both copies. Explicit starting
    repeat sequences are also supported. ``beam_search.initialization`` selects
    ``archived`` (archived_starts[archived_start]), ``random`` (seeded 20nt), or
    ``configured`` (use seqs.A). The original 40nt run used three contact-guided
    shortened candidates; random is a distinct manuscript-described protocol.
    The initial AF3 prediction counts
    toward the 200-evaluation budget. Independent starts belong to the caller.

    Archived width/proposals are 8/4 and weights are 2/1/0.5/0.5. The first
    three terms are PAE-based weaker-interface quality, repeat cohesion and
    lower repeat pLDDT; the clash term is min(interchain_clashes,1).

    Native configuration/lifecycle match ``run_rna_beam``. With the archived
    five samples, the objective uses the ranking-selected CIF and its own PAE
    confidence JSON, not the five-sample mean. The sampled ensemble mean is
    retained as a separately named diagnostic.
    The output contains raw metrics, weights, score and separate geometry
    review flags; geometry flags do not silently reject evaluated candidates.
    """
    weights = validate_bivalent_objective_weights(objective_weights)
    return _run_rna_scientific_composition(
        cfg,
        out_dir=out_dir,
        seed=seed,
        beam_width=beam_width,
        proposals_per_parent=proposals_per_parent,
        max_evaluations=max_evaluations,
        objective_weights=weights,
    )


@scientific_session
def _run_rna_scientific_composition(
    cfg, *, out_dir, seed, beam_width, proposals_per_parent, max_evaluations,
    objective_weights, persisted_config=None, resume: bool = False, prepare_only: bool = False,
    proposal_batch_size: int = 1,
) -> dict:
    if type(resume) is not bool:
        raise TypeError("resume must be boolean")
    if type(prepare_only) is not bool:
        raise TypeError("prepare_only must be boolean")
    if type(proposal_batch_size) is not int or proposal_batch_size < 1:
        raise ValueError("proposal_batch_size must be a positive integer")
    bivalent = objective_weights is not None
    if type(proposals_per_parent) is not int or proposals_per_parent < 1:
        raise ValueError("proposals_per_parent must be a positive integer")
    if type(seed) is not int or not 1 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in 1..2**32-1")

    _validate_archived_search(cfg)
    if cfg.get("search") is not None and persisted_config is None:
        from omegaconf import open_dict

        selected = copy.deepcopy(cfg)
        expected = "bivalent_geometry" if bivalent else "confidence"
        if selected.search.get("measurement") != expected:
            raise ValueError(f"selected measurement must be {expected!r}")
        # Explicit public API controls override the corresponding config values;
        # initialization and scientific options use the same configured adapter.
        with open_dict(selected):
            if "policy" in selected.search:
                del selected.search.policy
            selected.search.width = beam_width
            selected.search.proposals_per_parent = proposals_per_parent
            selected.search.max_evaluations = max_evaluations
            if bivalent:
                selected.search.objective_weights = objective_weights
        return run_configured_refinement(
            selected,
            RepeatRun(index=0, total=1, seed=seed, output=Path(out_dir)),
        )

    import numpy as np
    from omegaconf import OmegaConf, open_dict
    from astrolabe.cli.argparser import set_random_seeds
    from astrolabe.core.runtime_context import reset_runtime_context, resolve_runtime_context
    from astrolabe.design.branching import BranchingPolicy
    from astrolabe.design.legacy import LegacyContext, capture_legacy_candidate
    from astrolabe.design.native_refinement import (
        NativeMeasurement,
        NativeProposal,
        NativeRefinementSpec,
        run_native_refinement,
    )
    from astrolabe.design.runtime import ContractConflict, Runtime
    from astrolabe.design.store import DataStore, design_codec
    from astrolabe.evaluators.utils import construct_evaluators
    from astrolabe.mutators.base import build_mutators
    from astrolabe.runtime import pipeline_setup
    from astrolabe.utils.base import construct_standard_input
    from astrolabe.design.beam.rna_prepared import (
        RNAPreparedCheckpoint, RNA_PREPARED_CODEC, RNA_PROVENANCE_CODEC,
        prepared_index, publish_rna_prepared, read_rna_prepared,
        resolve_verified_protocol,
    )

    args = copy.deepcopy(cfg)
    initialization = "configured"
    if bivalent:
        initialization = str(args.beam_search.get("initialization", "configured"))
        start = None
        if initialization == "archived":
            start = args.beam_search.archived_starts[int(args.beam_search.get("archived_start", 0))]
        args.seqs.A = _bivalent_start_statement(initialization, args.seqs, start)
    selection = _validate_static_inputs(args, bivalent=bivalent)
    evaluator_alias = selection["evaluator"]
    mutator_alias = selection["mutator"]

    output = Path(out_dir).expanduser().resolve()
    args._set_flag("allow_objects", True)
    with open_dict(args):
        args.out_dir = output
        args.raw_model_results_dir = output / "raw_model_results"
        args.seed = seed
        args.mutator.enabled_aliases = [mutator_alias]
        args.evaluator.enabled_aliases = [evaluator_alias]
        if bivalent:
            args.seqs.A = _normalize_bivalent_sequence_statement(str(args.seqs.A))
    requested_oligo = selection["requested_oligo"]
    oligo = selection["oligo"]
    cold_prepared = None
    if resume:
        # V1 has no original manifests; present-day files cannot fill that gap.
        cold_prepared, _, _ = read_rna_prepared(output)
        if not (output / "01_evaluations.jsonl").is_file():
            raise ContractConflict(
                "RNA preparation-only artifacts support cold provenance reads, "
                "not execution resume; select a fresh output for a native run"
            )
    provenance = _rna_provenance(
        args,
        seed=seed,
        beam_width=beam_width,
        proposals_per_parent=proposals_per_parent,
        max_evaluations=max_evaluations,
        objective_weights=objective_weights,
        initialization=initialization,
        evaluator_alias=evaluator_alias,
        mutator_alias=mutator_alias,
        requested_oligo=requested_oligo,
        oligo=oligo,
        proposal_batch_size=proposal_batch_size,
    )
    protocol = resolve_verified_protocol(
        provenance,
        cold_prepared.protocol if cold_prepared is not None else None,
    )

    if resume:
        if not output.is_dir():
            raise FileNotFoundError(f"RNA resume root does not exist: {output}")
        required = (
            output / "01_evaluations.jsonl",
            output / "04_config.yaml",
            PersistenceLayout.for_output(output).journal_path,
        )
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "RNA resume requires prior durable run files: "
                + ", ".join(str(path) for path in missing)
            )
    else:
        output.mkdir(parents=True, exist_ok=False)
    args.raw_model_results_dir.mkdir(exist_ok=resume)
    framework = PersistenceLayout.for_output(output).framework_root
    data = DataStore(framework / "data")
    data.register(RNA_PREPARED_CODEC)
    data.register(RNA_PROVENANCE_CODEC)
    runtime = Runtime(
        root=framework,
        data=data,
        scientific_contract=protocol,
    )

    if persisted_config is None:
        persisted_config = copy.deepcopy(args)
        legacy_search = args.get("beam_search", {})
        with open_dict(persisted_config):
            persisted_config.search = {
                "algorithm": "rna_beam",
                "width": beam_width,
                "proposals_per_parent": proposals_per_parent,
                "max_evaluations": max_evaluations,
                "measurement": "bivalent_geometry" if bivalent else "confidence",
                "initialization": initialization,
                "resume": resume,
                "prepare_only": prepare_only,
                "proposal_batch_size": proposal_batch_size,
            }
            if bivalent:
                persisted_config.search.objective_weights = objective_weights
                if initialization == "archived":
                    persisted_config.search.start = legacy_search.archived_starts[
                        int(legacy_search.get("archived_start", 0))
                    ]
            for name in ("beam_search", "repeat_plan"):
                if name in persisted_config:
                    del persisted_config[name]
            persisted_config.repeats = 1
            persisted_config.out_dir = str(output)
            persisted_config.raw_model_results_dir = str(args.raw_model_results_dir)
    if not resume:
        OmegaConf.save(persisted_config, output / "04_config.yaml")

    prepared = runtime.load("rna/prepared", RNA_PREPARED_CODEC)
    if resume and prepared is None:
        raise ContractConflict(
            "RNA durable resume has no prepared checkpoint"
        )
    if prepared is not None and prepared.protocol != protocol:
        raise ContractConflict(
            "RNA scientific config, source or model assets changed on resume"
        )

    reset_runtime_context()
    pipeline_setup.initialize_global_config(args)
    set_random_seeds(seed)
    rng_before = runtime._capture_rng()
    if prepared is not None:
        runtime._restore_rng(prepared.rng_before)
    pipeline_setup.setup_protomers(args)
    runtime_ctx = resolve_runtime_context()
    design_state = runtime_ctx.design_state
    if bivalent:
        validated_requested = _validate_bivalent_rna(
            design_state.protomers,
            design_state.segments,
            requested_oligo,
        )
        validated_oligo = validated_requested
    else:
        validated_requested = _validate_shared_rna(
            design_state.protomers,
            design_state.segments,
            requested_oligo,
        )
        validated_oligo = _expand_repeated_protomer(validated_requested)
    if requested_oligo != validated_requested or oligo != validated_oligo:
        raise ValueError("RNA structure-chain mapping changed during preparation")
    protomer = design_state.protomers["A"]
    initial_sequence = _sequence_key(protomer, design_state.segments)
    runtime_ctx.current_run_state.num_tokens = {oligo: sum(design_state.protomers[name].length for name in oligo)}
    runtime_ctx.initializer_state.reference_selection = None
    runtime_ctx.current_run_state.ignored_complexes = []
    runtime_ctx.current_run_state.negative_design_complexes = []
    runtime_ctx.current_run_state.mutation_num = sum(proto.mutable_length for proto in design_state.protomers.values())
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=(oligo,), data=data)
    if prepared is not None:
        saved_candidate = data.get(prepared.candidate, design_codec)
        if saved_candidate != translation.candidate:
            raise ContractConflict(
                "RNA prepared candidate differs from deterministic replay"
            )
        initial_candidate = saved_candidate
        runtime._restore_rng(prepared.rng_after)
    else:
        initial_candidate = translation.candidate
        candidate_ref = data.put(initial_candidate, design_codec)
        publish_rna_prepared(
            runtime,
            RNAPreparedCheckpoint(
                protocol,
                candidate_ref,
                rng_before,
                runtime._capture_rng(),
                data.put(provenance, RNA_PROVENANCE_CODEC),
            ),
        )
    stored_prepared, _, stored_candidate = read_rna_prepared(output)
    if stored_prepared != runtime.load("rna/prepared", RNA_PREPARED_CODEC):
        raise ContractConflict("RNA prepared index differs from its native checkpoint")
    if prepare_only:
        # Preparation stops before constructing the lazy model owner. No
        # evaluation/proposal budget is consumed and no final Beam is emitted.
        runtime.close()
        return dict(
            state="prepared", out_dir=str(output), protocol=protocol.digest,
            candidate_id=stored_candidate.identity.digest,
            prepared_index=str(prepared_index(output)),
            evaluations=0, proposals=0, prepare_only=True,
        )
    aliases = {
        alias: variable
        for variable in translation.variables
        for alias in variable.aliases
    }

    def label_candidate(candidate) -> str:
        assignments = {
            assignment.variable: assignment.value
            for assignment in candidate.assignments
        }
        seen = set()
        tokens = []
        for component in protomer.components:
            variable = aliases[str(component)]
            if variable.identity in seen:
                continue
            seen.add(variable.identity)
            value = assignments[variable.identity]
            polymer_tokens = getattr(value, "tokens", None)
            if polymer_tokens is None:
                raise ValueError("RNA beam candidate contains a non-polymer variable")
            tokens.extend(polymer_tokens)
        return "".join(tokens)

    def load_mutator():
        value = build_mutators(args.mutator, args.raw_model_results_dir)[mutator_alias]
        if value.position_selector not in (None, "None") or value.max_mutations_per_proto is not None:
            raise ValueError("RNA proposals require all mutable positions; remove selector and mutation limits")
        value.runner.batch_size = 1
        value.runner.number_of_batches = 1
        return value

    def load_evaluator():
        return construct_evaluators(
            args.evaluator,
            args.raw_model_results_dir,
            [oligo],
            enabled_aliases=[evaluator_alias],
        )[evaluator_alias]

    def propose(
        mutator,
        candidate,
        scores,
        *,
        seed,
        step,
        generation,
        parent_id,
        proposal_index,
        output,
    ):
        return _propose_native_candidate(
            mutator,
            candidate,
            scores,
            seed=seed,
            step=step,
            generation=generation,
            parent_id=parent_id,
            proposal_index=proposal_index,
            assemblies=(oligo,),
            state=translation.state,
            data=data,
            label=label_candidate,
        )

    def evaluate(
        evaluator,
        candidate,
        *,
        seed,
        step,
        assemblies,
        output,
        proposal_id,
    ):
        resolve_runtime_context().current_run_state.step = step
        scores = evaluator.evaluate(
            construct_standard_input(list(assemblies), seed),
            {},
        )
        if bivalent:
            _bind_bivalent_raw_output(
                scores, evaluator=evaluator, evaluator_alias=evaluator_alias,
                candidate_id=candidate.identity.digest, step=step, assembly=oligo,
            )
        return scores

    def measure(candidate, scores, job):
        return _measure_native_scores(
            scores=scores,
            candidate_label=label_candidate(candidate),
            candidate_id=candidate.identity.digest,
            evaluator_alias=evaluator_alias,
            oligo=oligo,
            raw_model_results_dir=args.raw_model_results_dir,
            objective_weights=objective_weights,
            bivalent=bivalent,
        )

    proposal_request_budget = args.get("beam_search", {}).get(
        "max_proposal_requests"
    )
    if proposal_request_budget is not None and (
        type(proposal_request_budget) is not int
        or proposal_request_budget < 1
    ):
        raise ValueError(
            "beam_search.max_proposal_requests must be a positive integer"
        )
    policy = BranchingPolicy(
        **_branching_policy_settings(beam_width, proposals_per_parent,
                                     max_evaluations, proposal_request_budget,
                                     proposal_batch_size),
        seed=seed,
        evaluation_seed=seed,
        proposal_seed=proposal_seed,
        quota_mode="attempts",
        expansion="round_robin",
        pipeline=False,
        immediate_evaluation=proposal_batch_size == 1,
        cap_error=True,
    )

    records: list[dict] = []
    journal_path = output / "01_evaluations.jsonl"
    prior_events = []
    if resume:
        prior_events = [
            json.loads(line)
            for line in journal_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    prior_event_names = {str(item.get("event")) for item in prior_events}
    with ExitStack() as stack:
        stack.callback(runtime.close)
        journal = stack.enter_context(
            journal_path.open("a" if resume else "x", encoding="utf-8")
        )
        def event(
            kind: str,
            fields: dict | None = None,
            **data,
        ) -> None:
            payload = {**(fields or {}), **data}
            journal.write(json.dumps({"event": kind, **payload}, allow_nan=False) + "\n")
            journal.flush()

        owner = None
        try:
            if "search_started" not in prior_event_names:
                event("search_started", seed=seed, beam_width=beam_width,
                      proposals_per_parent=proposals_per_parent, max_evaluations=max_evaluations,
                      oligo=requested_oligo, structure_chains=oligo, initial_sequence=initial_sequence,
                      workflow="bivalent_rna" if bivalent else "rna_oligomer", objective_weights=objective_weights)
            spec = NativeRefinementSpec(
                output=output,
                seed=seed,
                width=beam_width,
                proposals_per_parent=proposals_per_parent,
                max_evaluations=max_evaluations,
                evaluator_alias=evaluator_alias,
                mutator_alias=mutator_alias,
                assemblies=(oligo,),
                initial_candidate=initial_candidate,
                context=context,
                translation=translation,
                data=data,
                load_mutator=load_mutator,
                load_evaluator=load_evaluator,
                propose=propose,
                evaluate=evaluate,
                measure=measure,
                label=label_candidate,
                proposal_seed=proposal_seed,
                on_event=event,
            )
            run = run_native_refinement(
                spec,
                policy=policy,
                protocol=protocol,
                runtime=runtime,
            )
            owner = run.owner
            selected_ids = {member.id for member in run.selected}
            member_rows = []
            for evaluation_id, member in run.member_items():
                metrics = run.metrics(member)
                member_rows.append(
                    {
                        "evaluation_id": evaluation_id,
                        "proposal_step": member.proposal_step,
                        "sequence": member.label,
                        "generation": member.generation,
                        "parent_id": member.parent_id,
                        "status": "completed",
                        "score": member.score,
                        "structure_path": member.structure_path,
                        "entered_beam": evaluation_id in selected_ids,
                        "in_final_beam": evaluation_id in selected_ids,
                        "metrics": metrics,
                    }
                )
            records = member_rows
            _write_table(output / "02_evaluations.csv", records)
            state = run.state
            duplicates = int(getattr(state, "duplicates", 0))
            stop_reason = getattr(state, "stop_reason", None) or "budget_exhausted"
            selected = [
                {
                    "evaluation_id": member.id,
                    "sequence": record.label,
                    "score": member.score,
                    "structure_path": record.structure_path,
                    "generation": record.generation,
                    "parent_id": record.parent_id,
                    "metrics": run.metrics(record),
                }
                for member, record in zip(
                    run.selected,
                    run.members(),
                    strict=True,
                )
            ]
            if "search_completed" not in prior_event_names:
                event(
                    "search_completed",
                    evaluations=len(records),
                    proposals=run.proposals,
                    duplicate_proposals=duplicates,
                    budget_complete=len(records) >= max_evaluations,
                )
            result = {"out_dir": str(output), "seed": seed, "oligo": requested_oligo,
                      "structure_chains": oligo,
                      "beam_width": beam_width, "proposals_per_parent": proposals_per_parent,
                      "max_evaluations": max_evaluations, "evaluations": len(records),
                      "proposals": run.proposals, "duplicate_proposals": duplicates,
                      "stop_reason": stop_reason, "budget_complete": len(records) >= max_evaluations,
                      "score": "weighted_bivalent_score" if bivalent else "mean_plddt",
                      "score_scale": None if bivalent else [0, 1], "objective_weights": objective_weights,
                      "sequence_key_length": len(initial_sequence),
                      "initialization": initialization,
                      "af3_samples_per_evaluation": selection["af3_samples_per_evaluation"],
                      "score_aggregation": "ranking-selected sample contact/PAE objective" if bivalent else "mean pLDDT over all diffusion samples and residues",
                      "structure_selection": "AF3 ranking_score",
                      "proposal_order": "round_robin", "proposal_cap": 10 * max_evaluations,
                      "proposal_request_budget": proposal_request_budget,
                      "beam": selected}
            (output / "03_final_beam.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            if not selected:
                raise RuntimeError("generic branching search returned no selected members")
            _restore_sequence(selected[0]["sequence"], protomer, resolve_runtime_context().design_state.segments)
            return result
        except BaseException as exc:
            event(
                "search_failed",
                evaluations=len(records),
                budget_complete=False,
                error=repr(exc),
            )
            raise
        finally:
            _write_table(output / "02_evaluations.csv", records)
            if owner is not None:
                owner.shutdown()


def _archived_start_options(search, repeat, initialization):
    start = repeat.start if repeat is not None and repeat.start is not None else search.get("start")
    archived_starts = search.get("archived_starts")
    archived_start = search.get("archived_start", 0)
    if start is not None and initialization != "archived":
        raise ValueError("cfg.search.start is valid only for archived initialization")
    if start is not None:
        if isinstance(start, str):
            archived_starts = [{"sequence": start}]
        elif hasattr(start, "items"):
            record = dict(start)
            if "sequence" not in record and "seq" in record:
                record["sequence"] = record["seq"]
            if not isinstance(record.get("sequence"), str) or not record["sequence"]:
                raise ValueError("cfg.search.start mapping requires a sequence")
            archived_starts = [record]
        else:
            raise TypeError("cfg.search.start must be a sequence string or mapping")
        archived_start = 0
    if archived_starts is not None:
        if isinstance(archived_starts, str):
            archived_starts = [{"sequence": archived_starts}]
            archived_start = 0
        try:
            items = list(archived_starts)
        except TypeError as error:
            raise TypeError("cfg.search.archived_starts must be a sequence") from error
        if not items:
            raise ValueError("cfg.search.archived_starts must not be empty")
        archived_starts = []
        for item in items:
            if not hasattr(item, "items"):
                raise TypeError(
                    "cfg.search.archived_starts entries must be mappings"
                )
            record = dict(item)
            if "sequence" not in record and "seq" in record:
                record["sequence"] = record["seq"]
            if not isinstance(record.get("sequence"), str) or not record["sequence"]:
                raise ValueError(
                    "cfg.search.archived_starts entries require a sequence"
                )
            archived_starts.append(record)
    return archived_starts, archived_start


def _branching_policy_settings(
    width, proposals_per_parent, max_evaluations, request_budget, proposal_batch_size=1,
):
    return dict(width=width, proposals_per_parent=proposals_per_parent,
                max_evaluations=max_evaluations, proposal_cap=10 * max_evaluations,
                proposal_request_budget=request_budget,
                proposal_batch_size=proposal_batch_size, evaluation_width=1)


def _execution_selection(cfg):
    evaluator = _single_component(cfg.evaluator.evaluator_terms, "alphafold3")
    mutator = _single_component(cfg.mutator.mutator_terms, "nampnn")
    oligos = cfg.get("oligo") or ["".join(str(name) for name in cfg.seqs)]
    if len(oligos) != 1:
        raise ValueError("RNA beam search refines exactly one configured oligomer")
    requested = str(oligos[0])
    oligo = "ABCDE"[:len(requested)] if set(requested) == {"A"} else requested
    return dict(evaluator=evaluator, mutator=mutator, requested_oligo=requested, oligo=oligo)


def _validate_static_inputs(cfg, *, bivalent):
    """Check native RNA inputs without initializing sequences or models."""
    from astrolabe.config.component_config import merge_component_config

    _validate_sequence_statements({name: statement for name, statement in cfg.seqs.items()
                                   if not bivalent or name != "A"})
    selection = _execution_selection(cfg)
    alias = selection["evaluator"]
    # Only the seed constraint is needed here. Unrelated environment paths
    # remain lazy for read-only planning and resolve at the evaluator boundary.
    af3_conf = merge_component_config(cfg.evaluator, "alphafold3",
                                      cfg.evaluator.evaluator_terms[alias],
                                      resolve=False, family="evaluator")
    if int(af3_conf.num_seeds) != 1:
        raise ValueError("Archived RNA beam search uses exactly one fixed AF3 seed")
    if cfg.get("reference_selection") is not None:
        raise ValueError("RNA beam search re-predicts its starting sequence; remove reference_selection")
    return dict(selection, af3_samples_per_evaluation=int(af3_conf.num_samples))


def execution_plan_settings(cfg, *, repeat=None) -> dict:
    """Resolve the configured controls shared by preview and execution."""
    if cfg is None or not hasattr(cfg, "get"):
        raise TypeError("cfg must be a composed configuration")
    search = cfg.get("search")
    if search is None:
        raise ValueError("configured refinement requires cfg.search")
    _validate_archived_search(cfg)

    policy = search.get("policy", {})
    if policy is None:
        policy = {}
    width = search.get("width", policy.get("width"))
    proposals_per_parent = search.get(
        "proposals_per_parent",
        policy.get("proposals_per_parent"),
    )
    max_evaluations = search.get(
        "max_evaluations",
        policy.get("max_evaluations"),
    )
    proposal_request_budget = search.get("max_proposal_requests")
    proposal_batch_size = search.get(
        "proposal_batch_size", policy.get("proposal_batch_size", 1),
    )
    for name, value in (
        ("width", width),
        ("proposals_per_parent", proposals_per_parent),
        ("max_evaluations", max_evaluations),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"cfg.search {name} must be a positive integer")

    measurement = str(search.get("measurement", "")).strip().lower()
    initialization = str(search.get("initialization", "configured")).strip().lower()
    if initialization not in {"configured", "random", "archived"}:
        raise ValueError(
            "cfg.search.initialization must be configured, random, or archived"
        )
    if measurement == "confidence":
        if initialization != "configured":
            raise ValueError("RNA confidence refinement supports configured initialization only")
        objective_weights = None
    elif measurement == "bivalent_geometry":
        objective_weights = validate_bivalent_objective_weights(search.get("objective_weights"))
    else:
        raise ValueError("cfg.search.measurement must be confidence or bivalent_geometry")

    starts, index = _archived_start_options(search, repeat, initialization)
    if measurement == "bivalent_geometry":
        start = starts[int(index)] if initialization == "archived" and starts else None
        _bivalent_start_statement(initialization, cfg.seqs, start)
    if repeat is not None:
        if repeat.output is None:
            raise ValueError("RepeatRun.output is required for configured refinement")
        if search.get("resume", False) and (repeat.total != 1 or repeat.index != 0):
            raise ValueError("search.resume=true requires exactly one repeat")
    selection = _validate_static_inputs(cfg, bivalent=measurement == "bivalent_geometry")

    return dict(**_branching_policy_settings(width, proposals_per_parent,
                                             max_evaluations, proposal_request_budget,
                                             proposal_batch_size),
                measurement=measurement, initialization=initialization,
                objective_weights=objective_weights,
                **selection)


def run_configured_refinement(cfg, repeat: RepeatRun) -> dict:
    """Configured assembly adapter from canonical search fields to RNA science.

    Routing/configuration owns selection of this factory. This function only
    translates the fixed canonical RNA refinement fields into the existing
    scientific adapter and invokes the same generic ``NativeRefinementSpec`` +
    ``BranchingPolicy`` path as the legacy public entry points.
    """

    if not isinstance(repeat, RepeatRun):
        raise TypeError("repeat must be a design.repeats.RepeatRun")
    controls = execution_plan_settings(cfg, repeat=repeat)
    search = cfg.search
    width = controls["width"]
    proposals_per_parent = controls["proposals_per_parent"]
    max_evaluations = controls["max_evaluations"]
    proposal_request_budget = controls["proposal_request_budget"]
    measurement = controls["measurement"]
    initialization = controls["initialization"]

    translated = copy.deepcopy(cfg)
    legacy_search = {"initialization": initialization}
    if proposal_request_budget is not None:
        legacy_search["max_proposal_requests"] = proposal_request_budget
    archived_starts, archived_start = _archived_start_options(search, repeat, initialization)
    if archived_starts is not None:
        legacy_search["archived_starts"] = archived_starts
        legacy_search["archived_start"] = archived_start

    from omegaconf import OmegaConf, open_dict
    from astrolabe.config.component_config import merge_component_config

    with open_dict(translated):
        translated.seed = repeat.seed
        translated.out_dir = str(repeat.output)
        translated.raw_model_results_dir = str(repeat.output / "raw_model_results")
        if repeat.initial_sequence is not None:
            target = str(repeat.initial_sequence.get("target", ""))
            value = repeat.initial_sequence.get("value")
            if not target or not isinstance(value, str):
                raise ValueError(
                    "RepeatRun.initial_sequence requires target and string value"
                )
            if translated.get("seqs") is None:
                translated.seqs = {}
            translated.seqs[target] = value
        # Keep the original root available until the selected factories have
        # resolved their interpolations. The archived bridge removes search
        # below, but must not change what those factories would consume.
        for family, alias, default_key in (
            ("mutator", controls["mutator"], "NAMPNN"),
            ("evaluator", controls["evaluator"], "alphafold3"),
        ):
            section = translated[family]
            effective = merge_component_config(
                section, default_key, section[f"{family}_terms"][alias], family=family,
            )
            section[f"{family}_terms"][alias] = effective
        if "search" in translated:
            del translated.search
        translated.beam_search = OmegaConf.create(legacy_search)

    objective_weights = controls["objective_weights"]

    output = repeat.output
    resume = search.get("resume", False)
    prepare_only = search.get("prepare_only", False)

    persisted = copy.deepcopy(cfg)
    selected_start = None
    if initialization == "archived" and archived_starts is not None:
        selected_start = dict(archived_starts[int(archived_start)])
    with open_dict(persisted):
        persisted.seed = repeat.seed
        persisted.repeats = 1
        persisted.repeat_index = repeat.index
        persisted.out_dir = str(output)
        if "repeat_plan" in persisted:
            del persisted.repeat_plan
        persisted.search.algorithm = "rna_beam"
        if selected_start is not None:
            persisted.search.start = selected_start
            persisted.search.archived_start = 0
            persisted.search.archived_starts = [selected_start]
        if repeat.initial_sequence is not None:
            target = str(repeat.initial_sequence.get("target", ""))
            value = repeat.initial_sequence.get("value")
            if not target or not isinstance(value, str):
                raise ValueError(
                    "RepeatRun.initial_sequence requires target and string value"
                )
            if persisted.get("seqs") is None:
                persisted.seqs = {}
            persisted.seqs[target] = value
    return _run_rna_scientific_composition(
        translated,
        out_dir=output,
        seed=repeat.seed,
        beam_width=width,
        proposals_per_parent=proposals_per_parent,
        max_evaluations=max_evaluations,
        objective_weights=objective_weights,
        persisted_config=persisted,
        resume=resume,
        prepare_only=prepare_only,
        proposal_batch_size=controls["proposal_batch_size"],
    )

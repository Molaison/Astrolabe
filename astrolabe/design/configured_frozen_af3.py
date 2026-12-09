"""Capture archive-free AF3 Raw for a configured native score envelope."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.evaluators.contract import CoreEvaluation, EvaluationRequest
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC, NAMED_CONTACT_PAE_RAW_CODEC,
    ConfidenceDomain, ConfidenceQuery, ConfidenceSample, ConfidenceState, MatrixFreePredictionRaw,
    NamedContactPAE, NamedContactPAERaw,
    _CONTACT_PLAN_VERSION, _PLAN_VERSION, _default_plan, _freeze_named_contacts,
    _freeze_states, _normalize_contact_plan, _validate_named_contact_rows, _validate_states,
)
from .native_core_prediction import (
    CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC, CoreAttachment, TypedFoldingInputs,
    _check_receipts, _load_folding_inputs, store_core_conditions,
)
from .native_ipsae2_prediction import (
    PROTEIN_IPSAE2_CODEC, FrozenProteinIPSAE2, _CUTOFF as _IPSAE2_CUTOFF,
    _METHOD as _IPSAE2_METHOD, _PLAN as _IPSAE2_PLAN, _pair_summary,
    _protein_sample_pairs, _valid_direction,
)
from .native_mixed_ipsae2 import (
    MIXED_IPSAE2_CODEC, FrozenMixedIPSAE2, MixedIPSAE2Query, freeze_mixed_ipsae2,
    normalize_mixed_plan, validate_mixed_folds, validate_mixed_ipsae2,
)
from .native_mixed_ipsae2_summary import (
    MIXED_SUMMARY_CODEC, FrozenMixedSummary, MixedSummaryQuery, freeze_mixed_summary,
    normalize_mixed_summary_plan, validate_mixed_summary, validate_mixed_summary_folds,
)
from .native_prediction import FOLDING_INPUT_CODEC
from .native_region_ipsae2 import (
    REGION_IPSAE2_CODEC, FrozenRegionIPSAE2, NamedProteinRegionIPSAE2,
    freeze_region_ipsae2, normalize_region_plan, validate_region_folds, validate_region_ipsae2,
)
from astrolabe.utils.atomic_io import publish_bytes_exclusive

from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from .portable_native_state import _plain_config
from .store import DataStore, DataclassCodec, JSONCodec
from .types import Blob, Key, key_for


@dataclass(frozen=True)
class ConfiguredFrozenAF3Evidence:
    """Verified configured confidence from one native response."""

    base: MatrixFreePredictionRaw
    named_contact_pae: NamedContactPAERaw | None = None
    protein_ipsae2: FrozenProteinIPSAE2 | None = None
    region_ipsae2: FrozenRegionIPSAE2 | None = None
    mixed_ipsae2: FrozenMixedIPSAE2 | None = None
    mixed_summary: FrozenMixedSummary | None = None


@dataclass(frozen=True)
class ConfiguredFrozenAF3Addendum:
    """References to the optional plans and their shared base Raw."""

    base: Blob
    plan_identity: Key
    named_contact_pae: Blob | None
    protein_ipsae2: Blob | None


CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC = DataclassCodec(
    ConfiguredFrozenAF3Addendum, "astrolabe.design.configured-frozen-af3-addendum/v1",
)

_JSON = JSONCodec()
_MIXED_PLAN_VERSION = "astrolabe.design.af3-configured-mixed-confidence/v1"
_SUMMARY_PLAN_VERSION = "astrolabe.design.af3-configured-mixed-summary-confidence/v1"
CONFIGURED_FROZEN_AF3_CODECS = (
    MATRIX_FREE_PREDICTION_RAW_CODEC,
    TYPED_FOLDING_INPUT_CODEC,
    FOLDING_INPUT_CODEC,
    CORE_CONDITIONS_CODEC,
    _JSON,
    NATIVE_STRUCTURE_BYTES_CODEC,
    NAMED_CONTACT_PAE_RAW_CODEC,
    PROTEIN_IPSAE2_CODEC,
    REGION_IPSAE2_CODEC,
    MIXED_IPSAE2_CODEC,
    MIXED_SUMMARY_CODEC,
    CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC,
)
FROZEN_AF3_REFERENCE_CODECS = CONFIGURED_FROZEN_AF3_CODECS


def _store_folds(data: DataStore, inputs: Mapping[str, Input]) -> Blob:
    if not inputs:
        raise ValueError("Frozen AF3 requires at least one folding state")
    base = data.put({state: replace(fold, conditions=()) for state, fold in inputs.items()},
                    FOLDING_INPUT_CODEC)
    conditions = store_core_conditions(data, {state: fold.conditions for state, fold in inputs.items()
                                              if fold.conditions})
    return data.put(TypedFoldingInputs(base, conditions), TYPED_FOLDING_INPUT_CODEC)


def _protein_only(fold):
    return bool(fold.chains) and all(
        type(chain) is ProteinChain and chain.sequence and not chain.ptms for chain in fold.chains
    )


def configured_confidence_plan(folds, *, mixed=False):
    """Preserve the default plan on unmodified protein states."""
    if not mixed:
        return _default_plan(folds)
    for state, fold in folds.items():
        ids = [chain.id for chain in fold.chains]
        if not ids or not all(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{state}: configured mixed AF3 requires unique physical chain IDs")
    proteins = _default_plan({state: fold for state, fold in folds.items() if _protein_only(fold)})
    return {state: proteins.get(state, ()) for state in folds}


def _validate_raw(data, raw, folds, plan, plan_version):
    if (not isinstance(raw.request_id, str) or not raw.request_id
            or raw.plan_version != plan_version
            or raw.plan_identity != key_for((plan_version, plan))):
        raise ValueError("Invalid frozen AF3 request or confidence plan")
    states = _validate_states(data, raw, folds, plan)
    for state in states:
        for sample in state.samples:
            expected = f"seed-{sample.key.seed}_{sample.key.native_id}.cif"
            if sample.coordinates is None or sample.coordinates.relative_path.parts != (expected,):
                raise ValueError(f"{state.state} {sample.key}: missing or invalid frozen AF3 coordinates")
    return replace(raw, states=states)


def read_frozen_af3_raw(
    reference: Blob, data: DataStore, *, request_id: str | None = None,
    inputs: Mapping[str, Input] | None = None, runtime_config: Mapping[str, Any] | None = None,
) -> MatrixFreePredictionRaw:
    """Validate stored folds, plan, sample coverage and every sample CIF.

    Pass the expected request ID to bind this evidence to a dispatch. An
    optional input/config comparison uses the originally issued folds, before
    Core condition projection. The stored attachment bytes support cold reads
    even when the original condition paths are unavailable.
    """
    raw = data.get(reference, MATRIX_FREE_PREDICTION_RAW_CODEC)
    if request_id is not None and raw.request_id != request_id:
        raise ValueError("Frozen AF3 Raw request ID differs from the issued request")
    if inputs is not None and raw.folding != _store_folds(DataStore(), inputs):
        raise ValueError("Frozen AF3 Raw folding inputs differ from the issued request")
    if runtime_config is not None and raw.runtime_config != DataStore().put(_plain_config(runtime_config), _JSON):
        raise ValueError("Frozen AF3 Raw runtime config differs from the issued request")
    folds = _load_folding_inputs(data, raw.folding)
    if not folds or not isinstance(data.get(raw.runtime_config, _JSON), dict):
        raise ValueError("Frozen AF3 Raw requires folding states and a runtime config mapping")
    mixed = raw.plan_version in (_MIXED_PLAN_VERSION, _SUMMARY_PLAN_VERSION)
    plan_version = raw.plan_version if mixed else _PLAN_VERSION
    return _validate_raw(data, raw, folds, configured_confidence_plan(folds, mixed=mixed), plan_version)


def read_configured_frozen_af3(
    scores: Scores, data: DataStore, *, request_id: str | None = None,
) -> MatrixFreePredictionRaw:
    """Read the frozen Raw bound to the original or restored representative scores.

    The score states and representative CIF bytes must match the selected
    sample of each Raw state. Pass the original dispatch ID when available.
    """
    if not isinstance(scores, Scores):
        raise TypeError("Configured frozen AF3 evidence requires Scores")
    reference = getattr(scores, "frozen_af3_raw", None)
    if not isinstance(reference, Blob):
        raise ValueError("Scores requires a frozen_af3_raw Blob")
    raw = read_frozen_af3_raw(reference, data, request_id=request_id)
    states = tuple(state.state for state in raw.states)
    paths = scores.complex_paths
    if tuple(scores.names) != states or not isinstance(paths, Mapping) or set(paths) != set(states):
        raise ValueError("Scores states do not match the frozen AF3 Raw states")
    for state in raw.states:
        selected = next(sample for sample in state.samples if sample.key == state.selected)
        expected = data.get(selected.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
        try:
            observed = Path(paths[state.state]).read_bytes()
        except (OSError, TypeError) as error:
            raise ValueError(f"{state.state}: representative CIF is unavailable for frozen AF3 Raw") from error
        if observed != expected:
            raise ValueError(f"{state.state}: representative CIF differs from the selected frozen AF3 sample")
    return raw


def _addendum_plan_identity(contact_plan, protein_ipsae2):
    return key_for((
        _CONTACT_PLAN_VERSION, contact_plan, _IPSAE2_PLAN if protein_ipsae2 else None,
    ))


def _check_protein_ipsae2(raw: FrozenProteinIPSAE2, reference: Blob, base: MatrixFreePredictionRaw):
    if raw.default_raw != reference or raw.method != _IPSAE2_METHOD or raw.cutoff != _IPSAE2_CUTOFF:
        raise ValueError("Configured frozen AF3 protein IPSAE2 does not match its plan and Raw")
    expected = {
        (state.state, sample.key, *row.query.chains): sample.domains.get("full_pae")
        for state in base.states for sample in state.samples for row in sample.coverage
        if row.query.quantity == "ipsae_min"
    }
    for pair in raw.pairs:
        address = (pair.state, pair.sample, pair.left_chain, pair.right_chain)
        if address not in expected:
            raise ValueError(f"Unexpected or duplicate protein IPSAE2 pair {address!r}")
        domain = expected.pop(address)
        if (not _valid_direction(pair.left_to_right, domain, pair.left_chain, pair.right_chain)
                or not _valid_direction(pair.right_to_left, domain, pair.right_chain, pair.left_chain)
                or (pair.ipsae, pair.ipsae_min) != _pair_summary(pair.left_to_right, pair.right_to_left)):
            raise ValueError(f"Invalid frozen protein IPSAE2 pair {address!r}")
    if expected:
        raise ValueError("Frozen protein IPSAE2 pair coverage is incomplete")


def read_configured_frozen_af3_evidence(
    scores: Scores, data: DataStore, *,
    request_id: str | None = None,
    required_contact_plan: tuple[NamedContactPAE, ...] = (),
    require_protein_ipsae2: bool = False,
    required_region_plan: tuple[NamedProteinRegionIPSAE2, ...] = (),
    required_mixed_plan: tuple[MixedIPSAE2Query, ...] = (),
    required_summary_plan: tuple[MixedSummaryQuery, ...] = (),
) -> ConfiguredFrozenAF3Evidence:
    """Read and validate the base and addenda, including requested plan coverage.

    Older configured scores have only a base. Requirements let callers reject
    absent addenda or a changed name, selection, cutoff, direction or reduction.
    """
    base = read_configured_frozen_af3(scores, data, request_id=request_id)
    states = {state.state for state in base.states}
    required = _normalize_contact_plan(required_contact_plan, states)
    reference = scores.frozen_af3_raw
    named, protein = None, None
    plan = ()
    if hasattr(scores, "frozen_af3_addendum"):
        addon = data.get(scores.frozen_af3_addendum, CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC)
        if addon.base != reference or (addon.named_contact_pae is None and addon.protein_ipsae2 is None):
            raise ValueError("Configured frozen AF3 addendum does not match its base Raw")
        if addon.named_contact_pae is not None:
            named = data.get(addon.named_contact_pae, NAMED_CONTACT_PAE_RAW_CODEC)
            plan = _normalize_contact_plan(named.plan, states)
            if (named.default_raw != reference or named.plan_version != _CONTACT_PLAN_VERSION
                    or not plan or named.plan != plan):
                raise ValueError("Configured named contact PAE does not match its plan and Raw")
            _validate_named_contact_rows(named.rows, plan, base)
        if addon.plan_identity != _addendum_plan_identity(plan, addon.protein_ipsae2 is not None):
            raise ValueError("Configured frozen AF3 addendum does not match its issued plan")
        if addon.protein_ipsae2 is not None:
            protein = data.get(addon.protein_ipsae2, PROTEIN_IPSAE2_CODEC)
            _check_protein_ipsae2(protein, reference, base)
    for entry in required:
        if entry not in plan:
            raise ValueError(f"{entry.state}/{entry.name}: named contact PAE coverage mismatch for {entry}")
    if require_protein_ipsae2 and protein is None:
        raise ValueError("Configured frozen AF3 evidence lacks protein IPSAE2 coverage")
    regions = None
    if hasattr(scores, "frozen_af3_region_ipsae2"):
        regions = data.get(scores.frozen_af3_region_ipsae2, REGION_IPSAE2_CODEC)
        validate_region_ipsae2(regions, reference, base, _load_folding_inputs(data, base.folding))
    for entry in normalize_region_plan(required_region_plan, states):
        if regions is None or entry not in regions.plan:
            raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this region IPSAE2 request")
    mixed = None
    mixed_reference = getattr(scores, "frozen_af3_mixed_ipsae2", None)
    summary = None
    summary_reference = getattr(scores, "frozen_af3_mixed_ipsae2_summary", None)
    if (summary_reference is not None) != (base.plan_version == _SUMMARY_PLAN_VERSION):
        raise ValueError("Configured frozen AF3 summary plan and evidence must be published together")
    if summary_reference is None and (mixed_reference is not None) != (base.plan_version == _MIXED_PLAN_VERSION):
        raise ValueError("Configured frozen AF3 mixed plan and evidence must be published together")
    if mixed_reference is not None or summary_reference is not None:
        folds = _load_folding_inputs(data, base.folding)
        if mixed_reference is not None:
            mixed = data.get(mixed_reference, MIXED_IPSAE2_CODEC)
            validate_mixed_ipsae2(mixed, reference, base, folds)
        if summary_reference is not None:
            summary = data.get(summary_reference, MIXED_SUMMARY_CODEC)
            validate_mixed_summary(summary, reference, base, folds)
        _require_mixed_coverage((mixed.plan if mixed else ()) + (summary.plan if summary else ()), folds)
    for entry in normalize_mixed_plan(required_mixed_plan, states):
        if mixed is None or entry not in mixed.plan:
            raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this mixed IPSAE2 request")
    for entry in normalize_mixed_summary_plan(required_summary_plan, states):
        if summary is None or entry not in summary.plan:
            raise ValueError(f"{entry.state}/{entry.name}: frozen AF3 Raw does not cover this mixed IPSAE2 summary")
    return ConfiguredFrozenAF3Evidence(base, named, protein, regions, mixed, summary)


def _require_mixed_coverage(plan, folds):
    required = {state for state, fold in folds.items() if not _protein_only(fold)}
    if missing := required - {entry.state for entry in plan}:
        raise ValueError(f"Configured mixed AF3 requires an explicit mixed IPSAE2 query for {sorted(missing)}")


@dataclass(frozen=True)
class _ValidatedConfidencePlan:
    defaults: dict[str, tuple[ConfidenceQuery, ...]]
    contacts: tuple[NamedContactPAE, ...]
    regions: tuple[NamedProteinRegionIPSAE2, ...]
    mixed: tuple[MixedIPSAE2Query, ...]
    summaries: tuple[MixedSummaryQuery, ...]
    mixed_states: set[str]


def validate_frozen_af3_inputs(
    folds: Mapping[str, Input], *,
    required_queries: Mapping[str, Sequence[ConfidenceQuery]] | None = None,
    contact_plan: tuple[NamedContactPAE, ...] = (),
    region_plan: tuple[NamedProteinRegionIPSAE2, ...] = (),
    mixed_plan: tuple[MixedIPSAE2Query, ...] = (),
    summary_plan: tuple[MixedSummaryQuery, ...] = (),
) -> _ValidatedConfidencePlan:
    """Check frozen coverage using only prepared folding inputs and declared queries."""
    contacts = _normalize_contact_plan(contact_plan, folds)
    regions = normalize_region_plan(region_plan, folds)
    mixed = normalize_mixed_plan(mixed_plan, folds)
    summaries = normalize_mixed_summary_plan(summary_plan, folds)
    mixed_states = {entry.state for entry in (*mixed, *summaries)}
    defaults = configured_confidence_plan(folds, mixed=bool(mixed_states))
    for state, queries in (required_queries or {}).items():
        for query in queries:
            if query not in defaults.get(state, ()):
                raise ValueError(f"{state}: af3_frozen_confidence does not cover {query}")
    _require_mixed_coverage((*mixed, *summaries), folds)
    validate_mixed_folds(mixed, folds)
    validate_mixed_summary_folds(summaries, folds)
    validate_region_folds(regions, folds)
    if mixed_states and any(not defaults[entry.state] for entry in (*contacts, *regions)):
        raise ValueError("Configured mixed AF3 states require the explicit mixed IPSAE2 query for PAE")
    return _ValidatedConfidencePlan(defaults, contacts, regions, mixed, summaries, mixed_states)


def read_configured_frozen_af3_queries(
    scores: Scores, data: DataStore, *, request_id: str | None = None,
) -> tuple[MatrixFreePredictionRaw, NamedContactPAERaw | None, FrozenProteinIPSAE2 | None]:
    """Return the base, named contacts, and protein IPSAE2 for one dispatch."""
    evidence = read_configured_frozen_af3_evidence(scores, data, request_id=request_id)
    return evidence.base, evidence.named_contact_pae, evidence.protein_ipsae2


def _freeze_addendum(data, reference, raw, folds, core, contact_plan, protein_ipsae2):
    named, protein = None, None
    if contact_plan:
        rows = _freeze_named_contacts(
            contact_plan, folds, core, resolve_runtime_context().design_state.protomers
        )
        _validate_named_contact_rows(rows, contact_plan, raw)
        named = data.put(NamedContactPAERaw(reference, _CONTACT_PLAN_VERSION, contact_plan, rows),
                         NAMED_CONTACT_PAE_RAW_CODEC)
    if protein_ipsae2:
        lengths = {state: {chain.id: len(chain.sequence) for chain in fold.chains}
                   for state, fold in folds.items() if _protein_only(fold)}
        pairs = tuple(
            pair for state in core.predictions for sample in state.samples
            if state.state in lengths
            for pair in _protein_sample_pairs(state.state, sample, lengths[state.state])
        )
        frozen = FrozenProteinIPSAE2(reference, _IPSAE2_METHOD, _IPSAE2_CUTOFF, pairs)
        _check_protein_ipsae2(frozen, reference, raw)
        protein = data.put(frozen, PROTEIN_IPSAE2_CODEC)
    return data.put(ConfiguredFrozenAF3Addendum(
        reference, _addendum_plan_identity(contact_plan, protein_ipsae2), named, protein,
    ), CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC)


def _freeze_configured_states(data, folds, plan, core, mixed_states):
    if not mixed_states:
        return _freeze_states(data, folds, plan, core)
    receipts = _check_receipts(folds, core.condition_receipts)
    predictions = {prediction.state: prediction for prediction in core.predictions}
    if len(predictions) != len(core.predictions) or predictions.keys() != folds.keys():
        raise ValueError("Configured AF3 Raw requires sample evidence for every issued state")
    protein_folds = {state: fold for state, fold in folds.items() if plan[state]}
    protein_core = replace(core, predictions=tuple(predictions[state] for state in protein_folds),
                           condition_receipts=tuple(row for row in core.condition_receipts if row.state in protein_folds))
    proteins = {state.state: state for state in _freeze_states(data, protein_folds, plan, protein_core)}
    states = []
    for name in folds:
        if name not in mixed_states:
            states.append(proteins[name])
            continue
        prediction = predictions[name]
        default_samples = {sample.key: sample for sample in proteins[name].samples} if name in proteins else {}
        samples = []
        for sample in prediction.samples:
            native = {metric.name: metric for metric in sample.metrics}
            if len(native) != len(sample.metrics):
                raise ValueError(f"{name} {sample.key}: duplicate native confidence observations")
            domains = {metric.name: ConfidenceDomain(metric.unit, metric.axes, np.shape(metric.values))
                       for field in ("atom_plddt", "full_pae") if (metric := native.get(field)) is not None}
            if sample.key in default_samples:
                original = default_samples[sample.key]
                samples.append(replace(original, domains={**original.domains, **domains}))
                continue
            coordinates = None
            if sample.structure is not None:
                coordinates = CoreAttachment(Path(sample.structure.name),
                                             data.put(sample.structure.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC))
            samples.append(ConfidenceSample(sample.key, coordinates, domains, ()))
        states.append(ConfidenceState(name, prediction.selected, tuple(samples), receipts[name]))
    return tuple(states)


def _legacy_projection(
    core, raw, folds, directory, data, *,
    deduplicate_structures: bool = False, sync_files: bool = True,
) -> Scores:
    from astrolabe.evaluators.wrappers.alphafold3 import extract_plddt

    plddt, ptm, iptm, paths = {}, {}, {}, {}
    per_proto_plddt = defaultdict(list)
    predictions = {prediction.state: prediction for prediction in core.predictions}
    try:
        runtime_context = resolve_runtime_context()
        protomers, num_tokens = (
            runtime_context.design_state.protomers,
            runtime_context.current_run_state.num_tokens,
        )
    except RuntimeError:
        protomers, num_tokens = {}, {}
    directory.mkdir(parents=True, exist_ok=True)
    for index, state in enumerate(raw.states):
        name = state.state
        prediction = predictions[name]
        first_seed = prediction.samples[0].key.seed
        plddt[name], ptm[name], iptm[name] = [], [], []
        first_seed_plddt = []
        for sample in prediction.samples:
            if sample.key.seed != first_seed:
                continue
            metrics = {metric.name: metric for metric in sample.metrics}
            atom_plddt = metrics["atom_plddt"]
            labels = atom_plddt.axes[0].labels
            by_chain = extract_plddt(
                (label.chain_id for label in labels),
                (label.residue_index for label in labels),
                atom_plddt.values,
            )
            first_seed_plddt.append(by_chain)
            plddt[name].append(np.array(list(chain.from_iterable(by_chain.values()))) / 100.0)
            ptm[name].append(metrics["ptm"].values)
            iptm[name].append(metrics["iptm"].values)
        chains = folds[name].chains
        if name in num_tokens and len(name) == len(chains) and all(proto in protomers for proto in name):
            for proto, fold_chain in zip(name, chains, strict=True):
                if not isinstance(fold_chain, ProteinChain):
                    continue
                values = [sample.get(fold_chain.id, ()) for sample in first_seed_plddt]
                if any(len(row) != len(fold_chain.sequence) for row in values):
                    raise ValueError(f"AF3 {name} chain {fold_chain.id}: incomplete residue pLDDT")
                per_proto_plddt[proto].append(np.mean(values, axis=0) / 100.0)
        selected = next(sample for sample in state.samples if sample.key == state.selected)
        content = selected.coordinates.content
        suffix = selected.coordinates.relative_path.suffix or ".cif"
        filename = (f"{content.identity.digest}{suffix}" if deduplicate_structures
                    else f"state-{index}-model.cif")
        path = directory / filename
        publish_bytes_exclusive(
            path,
            data.get(content, NATIVE_STRUCTURE_BYTES_CODEC),
            allow_identical=True,
            mode=0o600,
            sync=sync_files,
            sync_parent=False,
            conflict_message=f"restore destination already contains different data: {path}",
        )
        paths[name] = path
    overall_metrics: dict[str, dict[str, list[Any]]] = {}
    overall_units: dict[str, str] = {}
    if ptm:
        overall_metrics["ptm"] = ptm
        overall_units["ptm"] = "fraction"
    if iptm:
        overall_metrics["iptm"] = iptm
        overall_units["iptm"] = "fraction"
    protomer_plddt = dict(per_proto_plddt)
    return Scores(
        names=list(folds),
        overall=OverallScores(
            metrics=overall_metrics,
            units=overall_units,
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": plddt},
            units={"plddt": "fraction"} if (plddt or protomer_plddt) else {},
            protomer_plddt=protomer_plddt,
        ),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(structures=paths),
    )


def capture_frozen_af3(
    evaluator, inputs: Mapping[str, Input], runtime_config: Mapping[str, Any], *,
    request_id: str, directory: Path, data: DataStore,
    required_queries: Mapping[str, Sequence[ConfidenceQuery]] | None = None,
    contact_plan: tuple[NamedContactPAE, ...] = (), protein_ipsae2: bool = False,
    region_plan: tuple[NamedProteinRegionIPSAE2, ...] = (),
    mixed_plan: tuple[MixedIPSAE2Query, ...] = (),
    summary_plan: tuple[MixedSummaryQuery, ...] = (),
    sample_plan=None,
    deduplicate_structures: bool = False, sync_files: bool = True,
) -> Scores:
    """Capture AF3 Raw and project legacy scalar/residue scores from one call.

    Optional Cα contact PAE and protein IPSAE2 plans share that Core reply.
    The dispatch owns ``request_id`` and ``directory``. Selected CIFs remain
    there for native consumers. The caller commits the returned score envelope
    and its referenced Raw closure through the normal durability boundary.
    """
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

    if not isinstance(evaluator, AlphaFold3Evaluator):
        raise TypeError("Frozen AF3 capture requires an AlphaFold3Evaluator")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Frozen AF3 capture requires a request ID")
    if type(protein_ipsae2) is not bool:
        raise TypeError("protein_ipsae2 must be a boolean")
    folding = _store_folds(data, inputs)
    runtime = data.put(_plain_config(runtime_config), _JSON)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="frozen-af3-", dir=directory) as scratch:
        folds = _load_folding_inputs(data, folding, Path(scratch) / "conditions")
        plan = validate_frozen_af3_inputs(
            folds, required_queries=required_queries, contact_plan=contact_plan,
            region_plan=region_plan, mixed_plan=mixed_plan, summary_plan=summary_plan,
        )
        plan_version = _SUMMARY_PLAN_VERSION if plan.summaries else (_MIXED_PLAN_VERSION if plan.mixed else _PLAN_VERSION)
        if plan.mixed_states and protein_ipsae2:
            protein_ipsae2 = any(
                _protein_only(fold) and len(fold.chains) > 1 for fold in folds.values()
            )
        coordinates = Path(scratch) / "coordinates"
        coordinates.mkdir()
        request = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
        core = evaluator.evaluate_core_for_frozen_confidence(request, sample_directory=coordinates)
        if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                or tuple(core.scores.names) != tuple(folds)):
            raise ValueError("AF3 Core reply does not match the issued request")
        states = _freeze_configured_states(data, folds, plan.defaults, core, plan.mixed_states)
        raw = MatrixFreePredictionRaw(request_id, folding, runtime, plan_version,
                                     key_for((plan_version, plan.defaults)), states)
        raw = _validate_raw(data, raw, folds, plan.defaults, plan_version)
        reference = data.put(raw, MATRIX_FREE_PREDICTION_RAW_CODEC)
        addon = None
        if plan.contacts or protein_ipsae2:
            addon = _freeze_addendum(data, reference, raw, folds, core, plan.contacts, protein_ipsae2)
        region_reference = None
        if plan.regions:
            frozen_regions = freeze_region_ipsae2(reference, plan.regions, core)
            validate_region_ipsae2(frozen_regions, reference, raw, folds)
            region_reference = data.put(frozen_regions, REGION_IPSAE2_CODEC)
        mixed_reference = None
        if plan.mixed:
            frozen_mixed = freeze_mixed_ipsae2(reference, plan.mixed, folds, core)
            validate_mixed_ipsae2(frozen_mixed, reference, raw, folds)
            mixed_reference = data.put(frozen_mixed, MIXED_IPSAE2_CODEC)
        summary_reference = None
        if plan.summaries:
            frozen_summary = freeze_mixed_summary(reference, plan.summaries, folds, core)
            validate_mixed_summary(frozen_summary, reference, raw, folds)
            summary_reference = data.put(frozen_summary, MIXED_SUMMARY_CODEC)
        scores = _legacy_projection(
            core, raw, folds, directory if deduplicate_structures else directory / "frozen-af3-structures", data,
            deduplicate_structures=deduplicate_structures, sync_files=sync_files,
        )
        if sample_plan is not None:
            from .configured_sample_confidence import publish_sample_confidence

            publish_sample_confidence(core, folds, folding, sample_plan, data, scores=scores)
    scores.frozen_af3_raw = reference
    if addon is not None:
        scores.frozen_af3_addendum = addon
    if region_reference is not None:
        scores.frozen_af3_region_ipsae2 = region_reference
    if mixed_reference is not None:
        scores.frozen_af3_mixed_ipsae2 = mixed_reference
    if summary_reference is not None:
        scores.frozen_af3_mixed_ipsae2_summary = summary_reference
    return scores

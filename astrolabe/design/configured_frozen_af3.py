"""Capture archive-free AF3 Raw for a configured native score envelope."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input
from astrolabe.evaluators.contract import CoreEvaluation, EvaluationRequest
from astrolabe.evaluators.utils import StandardScores

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC, NAMED_CONTACT_PAE_RAW_CODEC,
    MatrixFreePredictionRaw, NamedContactPAE, NamedContactPAERaw,
    _CONTACT_PLAN_VERSION, _PLAN_VERSION, _default_plan, _freeze_named_contacts,
    _freeze_states, _normalize_contact_plan, _validate_named_contact_rows, _validate_states,
)
from .native_core_prediction import (
    CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC, TypedFoldingInputs,
    _load_folding_inputs, store_core_conditions,
)
from .native_ipsae2_prediction import (
    PROTEIN_IPSAE2_CODEC, FrozenProteinIPSAE2, _CUTOFF as _IPSAE2_CUTOFF,
    _METHOD as _IPSAE2_METHOD, _PLAN as _IPSAE2_PLAN, _pair_summary,
    _protein_sample_pairs, _valid_direction,
)
from .native_prediction import FOLDING_INPUT_CODEC
from .native_region_ipsae2 import (
    REGION_IPSAE2_CODEC, FrozenRegionIPSAE2, NamedProteinRegionIPSAE2,
    freeze_region_ipsae2, normalize_region_plan, validate_region_folds, validate_region_ipsae2,
)
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC, _write_exact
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


def _validate_raw(data, raw, folds, plan):
    if (not isinstance(raw.request_id, str) or not raw.request_id
            or raw.plan_version != _PLAN_VERSION
            or raw.plan_identity != key_for((_PLAN_VERSION, plan))):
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
    return _validate_raw(data, raw, folds, _default_plan(folds))


def read_configured_frozen_af3(
    scores: StandardScores, data: DataStore, *, request_id: str | None = None,
) -> MatrixFreePredictionRaw:
    """Read the frozen Raw bound to the original or restored representative scores.

    The score states and representative CIF bytes must match the selected
    sample of each Raw state. Pass the original dispatch ID when available.
    """
    if not isinstance(scores, StandardScores):
        raise TypeError("Configured frozen AF3 evidence requires StandardScores")
    reference = getattr(scores, "frozen_af3_raw", None)
    if not isinstance(reference, Blob):
        raise ValueError("StandardScores requires a frozen_af3_raw Blob")
    raw = read_frozen_af3_raw(reference, data, request_id=request_id)
    states = tuple(state.state for state in raw.states)
    paths = scores.complex_paths
    if tuple(scores.names) != states or not isinstance(paths, Mapping) or set(paths) != set(states):
        raise ValueError("StandardScores states do not match the frozen AF3 Raw states")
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
    scores: StandardScores, data: DataStore, *,
    request_id: str | None = None,
    required_contact_plan: tuple[NamedContactPAE, ...] = (),
    require_protein_ipsae2: bool = False,
    required_region_plan: tuple[NamedProteinRegionIPSAE2, ...] = (),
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
    return ConfiguredFrozenAF3Evidence(base, named, protein, regions)


def read_configured_frozen_af3_queries(
    scores: StandardScores, data: DataStore, *, request_id: str | None = None,
) -> tuple[MatrixFreePredictionRaw, NamedContactPAERaw | None, FrozenProteinIPSAE2 | None]:
    """Return the base, named contacts, and protein IPSAE2 for one dispatch."""
    evidence = read_configured_frozen_af3_evidence(scores, data, request_id=request_id)
    return evidence.base, evidence.named_contact_pae, evidence.protein_ipsae2


def _freeze_addendum(data, reference, raw, folds, core, contact_plan, protein_ipsae2):
    named, protein = None, None
    if contact_plan:
        rows = _freeze_named_contacts(contact_plan, folds, core, global_config.protomers)
        _validate_named_contact_rows(rows, contact_plan, raw)
        named = data.put(NamedContactPAERaw(reference, _CONTACT_PLAN_VERSION, contact_plan, rows),
                         NAMED_CONTACT_PAE_RAW_CODEC)
    if protein_ipsae2:
        lengths = {state: {chain.id: len(chain.sequence) for chain in fold.chains}
                   for state, fold in folds.items()}
        pairs = tuple(
            pair for state in core.predictions for sample in state.samples
            for pair in _protein_sample_pairs(state.state, sample, lengths[state.state])
        )
        frozen = FrozenProteinIPSAE2(reference, _IPSAE2_METHOD, _IPSAE2_CUTOFF, pairs)
        _check_protein_ipsae2(frozen, reference, raw)
        protein = data.put(frozen, PROTEIN_IPSAE2_CODEC)
    return data.put(ConfiguredFrozenAF3Addendum(
        reference, _addendum_plan_identity(contact_plan, protein_ipsae2), named, protein,
    ), CONFIGURED_FROZEN_AF3_ADDENDUM_CODEC)


def _legacy_projection(core, raw, folds, directory, data) -> StandardScores:
    from astrolabe.evaluators.wrappers.alphafold3 import extract_plddt

    plddt, ptm, iptm, paths = {}, {}, {}, {}
    per_proto_plddt = defaultdict(list)
    predictions = {prediction.state: prediction for prediction in core.predictions}
    try:
        protomers, num_tokens = global_config.protomers, global_config.num_tokens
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
                values = [sample.get(fold_chain.id, ()) for sample in first_seed_plddt]
                if any(len(row) != len(fold_chain.sequence) for row in values):
                    raise ValueError(f"AF3 {name} chain {fold_chain.id}: incomplete residue pLDDT")
                per_proto_plddt[proto].append(np.mean(values, axis=0) / 100.0)
        selected = next(sample for sample in state.samples if sample.key == state.selected)
        path = directory / f"state-{index}-model.cif"
        _write_exact(path, data.get(selected.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC))
        paths[name] = path
    return StandardScores(names=list(folds), plddt=plddt, ptm=ptm, iptm=iptm,
                          per_proto_scores=dict(per_proto_plddt), complex_paths=paths)


def capture_frozen_af3(
    evaluator, inputs: Mapping[str, Input], runtime_config: Mapping[str, Any], *,
    request_id: str, directory: Path, data: DataStore,
    contact_plan: tuple[NamedContactPAE, ...] = (), protein_ipsae2: bool = False,
    region_plan: tuple[NamedProteinRegionIPSAE2, ...] = (),
) -> StandardScores:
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
    contacts = _normalize_contact_plan(contact_plan, inputs)
    regions = normalize_region_plan(region_plan, inputs)
    runtime = data.put(_plain_config(runtime_config), _JSON)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="frozen-af3-", dir=directory) as scratch:
        folds = _load_folding_inputs(data, folding, Path(scratch) / "conditions")
        plan = _default_plan(folds)
        validate_region_folds(regions, folds)
        coordinates = Path(scratch) / "coordinates"
        coordinates.mkdir()
        request = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
        core = evaluator.evaluate_core_for_frozen_confidence(request, sample_directory=coordinates)
        if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                or tuple(core.scores.names) != tuple(folds)):
            raise ValueError("AF3 Core reply does not match the issued request")
        raw = MatrixFreePredictionRaw(request_id, folding, runtime, _PLAN_VERSION,
                                     key_for((_PLAN_VERSION, plan)), _freeze_states(data, folds, plan, core))
        raw = _validate_raw(data, raw, folds, plan)
        reference = data.put(raw, MATRIX_FREE_PREDICTION_RAW_CODEC)
        addon = None
        if contacts or protein_ipsae2:
            addon = _freeze_addendum(data, reference, raw, folds, core, contacts, protein_ipsae2)
        region_reference = None
        if regions:
            frozen_regions = freeze_region_ipsae2(reference, regions, core)
            validate_region_ipsae2(frozen_regions, reference, raw, folds)
            region_reference = data.put(frozen_regions, REGION_IPSAE2_CODEC)
        scores = _legacy_projection(core, raw, folds, directory / "frozen-af3-structures", data)
    scores.frozen_af3_raw = reference
    if addon is not None:
        scores.frozen_af3_addendum = addon
    if region_reference is not None:
        scores.frozen_af3_region_ipsae2 = region_reference
    return scores

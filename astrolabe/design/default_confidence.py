"""Freeze the confidence that a trajectory's native Core response can support."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from astrolabe.core.folding_input import ProteinChain
from astrolabe.evaluators.contract import Axis, ConditionReceipt, CoordinateLabel, CoreExecution, EvaluationRequest, SampleKey
from astrolabe.losses.ipsae2 import protein_direction
from astrolabe.runtime.runtime_support import atomic_text_writer
from astrolabe.selectors.spec import SelectorSpec

from .configured_frozen_af3 import CONFIGURED_FROZEN_AF3_CODECS, _store_folds
from .native_confidence_prediction import ConfidenceDomain, ConfidenceQuery
from .native_core_prediction import CoreAttachment, _check_receipts, _load_folding_inputs
from .native_mixed_ipsae2 import MixedIPSAE2Query, MolecularSelection, _freeze_direction
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from .retention import PersistenceLayout
from .store import DataStore, DataclassCodec
from .types import Blob, Key, key_for


DEFAULT_CONFIDENCE_SCHEMA = "astrolabe.design.default-confidence/v2"
_PAE_NAMES = ("full_pae", "pae", "token_pair_pae")
_PLDDT_NAMES = ("residue_plddt", "token_plddt", "plddt", "atom_plddt")
_CHAIN_NATIVE_NAMES = {
    "chain_ptm": ("chain_ptm", "iptm_ichain"),
    "chain_iptm": ("chain_iptm", "iptm_xchain"),
    "chain_pair_iptm": ("chain_pair_iptm",),
}
_COVERAGE_STATUSES = frozenset({
    "available", "missing_observation", "missing_axis", "not_applicable", "unavailable_domain",
})


@dataclass(frozen=True)
class DefaultConfidenceValue:
    query: ConfidenceQuery
    unit: str
    status: str
    value: float | None = None
    count: int | None = None
    source: str | None = None
    reason: str | None = None
    frame: CoordinateLabel | None = None
    d0: float | None = None
    reverse_value: float | None = None


@dataclass(frozen=True)
class ConfidenceRegion:
    name: str
    metric: str
    selectors: tuple[SelectorSpec, ...]


@dataclass(frozen=True)
class ConfidenceRegionValue:
    query: ConfidenceRegion
    unit: str
    status: str
    value: float | None = None
    selected_axes: tuple[Axis, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class DefaultConfidenceSample:
    key: SampleKey
    coordinates: CoreAttachment | None
    domains: dict[str, ConfidenceDomain]
    values: tuple[DefaultConfidenceValue, ...]
    regions: tuple[ConfidenceRegionValue, ...]


@dataclass(frozen=True)
class DefaultConfidenceState:
    name: str
    selected: SampleKey | None
    samples: tuple[DefaultConfidenceSample, ...]
    conditions: tuple[ConditionReceipt, ...]
    status: str
    missing_reason: str | None = None


@dataclass(frozen=True)
class DefaultConfidenceRaw:
    request_id: str
    backend: str
    folding: Blob
    plan_identity: Key
    regions: dict[str, tuple[ConfidenceRegion, ...]]
    legacy_queries: tuple[str, ...]
    states: tuple[DefaultConfidenceState, ...]
    configured_af3: dict[str, Blob]


DEFAULT_CONFIDENCE_RAW_CODEC = DataclassCodec(
    DefaultConfidenceRaw, "astrolabe.design.default-confidence-raw/v2",
    nested_types=(DefaultConfidenceState, DefaultConfidenceSample, DefaultConfidenceValue,
                  ConfidenceQuery, ConfidenceDomain, ConfidenceRegion, ConfidenceRegionValue,
                  SelectorSpec, CoreAttachment, SampleKey, ConditionReceipt, Axis, CoordinateLabel),
)
DEFAULT_CONFIDENCE_CODECS = (*CONFIGURED_FROZEN_AF3_CODECS, DEFAULT_CONFIDENCE_RAW_CODEC)


class _Unavailable(ValueError):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


def _queries(fold):
    chain_ids = tuple(chain.id for chain in fold.chains)
    queries = [ConfidenceQuery("ptm"), ConfidenceQuery("iptm"), ConfidenceQuery("overall_plddt"),
               ConfidenceQuery("pae_mean", reduction="mean")]
    for chain in chain_ids:
        queries.extend(ConfidenceQuery(name, (chain,))
                       for name in ("chain_ptm", "chain_iptm", "region_plddt"))
    for pair in combinations(sorted(chain_ids), 2):
        queries.extend((ConfidenceQuery("chain_pair_iptm", pair),
                        ConfidenceQuery("ipsae", pair, cutoff=10.0),
                        ConfidenceQuery("ipsae_min", pair, reduction="min", cutoff=10.0)))
        for ordered_pair in (pair, pair[::-1]):
            queries.extend(ConfidenceQuery("interchain_pae", ordered_pair, "row_to_column", reduction)
                           for reduction in ("mean", "min"))
            queries.extend(ConfidenceQuery(name, ordered_pair, "reference_to_scored", cutoff=10.0)
                           for name in ("ipsae", "ipae"))
    return tuple(queries)


def _metric(metrics, names, rank, units):
    observed = [metrics[name] for name in names if name in metrics]
    if not observed:
        raise _Unavailable("missing_observation", f"Core sample did not emit {', '.join(names)}")
    for metric in observed:
        if len(metric.axes) == rank and metric.unit in units:
            return metric
    raise _Unavailable("unavailable_domain", f"Core sample {observed[0].name} has an unsupported unit or rank")


def _chain_indices(axis, chain):
    if axis.labels is None:
        raise _Unavailable("missing_axis", f"Native {axis.kind} axis has no verified labels")
    indices = [index for index, label in enumerate(axis.labels) if label.chain_id == chain]
    labels = [axis.labels[index] for index in indices]
    if not indices or len(set(labels)) != len(labels):
        raise _Unavailable("missing_axis", f"Native {axis.kind} axis does not uniquely label chain {chain}")
    if axis.kind != "chain" and any(label.residue_index is None for label in labels):
        raise _Unavailable("missing_axis", f"Native {axis.kind} axis lacks physical position labels for chain {chain}")
    return indices


def _measure(values, reduction="mean"):
    values = np.asarray(values)
    if not values.size or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise _Unavailable("unavailable_domain", "The selected native observations are empty or non-finite")
    operation = np.min if reduction == "min" else np.mean
    return float(operation(values.astype(np.float64, copy=False))), int(values.size)


def _pae(metrics):
    return _metric(metrics, _PAE_NAMES, 2, {"angstrom"})


def _protein_direction(query, fold, pae, frames):
    left, right = query.chains
    rows, columns = [_chain_indices(axis, chain) for axis, chain in zip(pae.axes, query.chains, strict=True)]
    for axis, indices, chain in zip(pae.axes, (rows, columns), (left, right), strict=True):
        length = len(next(item.sequence for item in fold.chains if item.id == chain))
        expected = {CoordinateLabel(chain, position) for position in range(1, length + 1)}
        if {axis.labels[index] for index in indices} != expected:
            raise _Unavailable("missing_axis", f"Native {axis.kind} axis does not cover every residue of {chain}")
    return protein_direction(np.asarray(pae.values)[np.ix_(rows, columns)], frames[rows],
                             tuple(pae.axes[0].labels[index] for index in rows), query.cutoff)


def _direction(query, fold, sample, metrics, state):
    pae = _pae(metrics)
    for axis, chain in zip(pae.axes, query.chains, strict=True):
        _chain_indices(axis, chain)
    mask = _metric(metrics, ("reference_frame_mask",), 1, {"boolean"})
    frames = np.asarray(mask.values)
    if mask.axes != (pae.axes[0],) or frames.dtype != np.bool_:
        raise _Unavailable("missing_axis", "Native frame mask does not match the PAE reference axis")
    chains = {chain.id: chain for chain in fold.chains}
    if all(type(chains[name]) is ProteinChain and not chains[name].ptms for name in query.chains):
        result = _protein_direction(query, fold, pae, frames)
    else:
        left, right = ((MolecularSelection(chain),) for chain in query.chains)
        entry = MixedIPSAE2Query(state, "default", left, right, "ipsae", "left_to_right", query.cutoff)
        native = sample if pae.name == "full_pae" else replace(
            sample, metrics=tuple(replace(metric, name="full_pae") if metric is pae else metric
                                  for metric in sample.metrics),
        )
        try:
            result = _freeze_direction(entry, fold, native).result
        except ValueError as error:
            raise _Unavailable("unavailable_domain", str(error)) from error
    if result.score is None:
        raise _Unavailable("unavailable_domain", result.missing_reason or "No valid reference frame")
    return pae.name, result


def _value(query, fold, sample, metrics, state, directions):
    quantity = query.quantity
    unit = "angstrom" if quantity in {"pae_mean", "interchain_pae", "ipae"} else "fraction"
    source, frame, d0, reverse = None, None, None, None
    try:
        if quantity in {"iptm", "chain_iptm"} and len(fold.chains) == 1:
            raise _Unavailable("not_applicable", "Interface confidence requires multiple physical chains")
        if quantity in {"ipsae", "ipsae_min", "ipae"}:
            pair = query.chains
            if query.direction:
                result = directions[pair]
                if isinstance(result, _Unavailable):
                    raise result
                source, proof = result
                value, count, frame, d0 = (proof.ipae if quantity == "ipae" else proof.score,
                                           proof.count, proof.frame, proof.d0)
                if value is None:
                    return DefaultConfidenceValue(query, unit, "unavailable_domain", count=count, source=source,
                                                  reason="No scored unit satisfies the cutoff", frame=frame, d0=d0)
            else:
                results = [directions[key] for key in (pair, pair[::-1])]
                available = [row for row in results if not isinstance(row, _Unavailable)]
                if not available or (quantity == "ipsae_min" and len(available) != 2):
                    raise next(row for row in results if isinstance(row, _Unavailable))
                source, proof = (min if quantity == "ipsae_min" else max)(available, key=lambda row: row[1].score)
                value, count, frame, d0 = proof.score, proof.count, proof.frame, proof.d0
        elif quantity in {"ptm", "iptm"}:
            metric = _metric(metrics, (quantity,), 0, {unit})
            source = metric.name
            value, count = _measure(metric.values)
        elif quantity in {"pae_mean", "interchain_pae"}:
            metric = _pae(metrics)
            source = metric.name
            data = metric.values
            if query.chains:
                rows, columns = (_chain_indices(axis, chain) for axis, chain in zip(metric.axes, query.chains, strict=True))
                data = np.asarray(data)[np.ix_(rows, columns)]
            value, count = _measure(data, query.reduction)
        elif quantity in _CHAIN_NATIVE_NAMES:
            metric = _metric(metrics, _CHAIN_NATIVE_NAMES[quantity], len(query.chains), {unit})
            source = metric.name
            if any(axis.kind != "chain" for axis in metric.axes):
                raise _Unavailable("missing_axis", f"{source} lacks native physical chain axes")
            indices = tuple(_chain_indices(axis, chain)[0] for axis, chain in zip(metric.axes, query.chains, strict=True))
            array = np.asarray(metric.values)
            value, count = _measure(array[indices])
            if len(query.chains) == 2:
                indices = tuple(_chain_indices(axis, chain)[0] for axis, chain in zip(metric.axes, query.chains[::-1], strict=True))
                reverse, _ = _measure(array[indices])
        else:
            metric = None
            if not query.chains:
                try:
                    metric = _metric(metrics, ("plddt_mean", "overall_plddt", "complex_plddt", "plddt"), 0,
                                     {"percent", unit})
                except _Unavailable:
                    pass
            if metric is None:
                metric = _metric(metrics, _PLDDT_NAMES, 1, {"percent", unit})
            source = metric.name
            data = metric.values
            if query.chains:
                data = np.asarray(data)[_chain_indices(metric.axes[0], query.chains[0])]
            value, count = _measure(data)
            if metric.unit == "percent":
                value /= 100
        if not isfinite(value) or value < 0 or (unit == "fraction" and (value > 1 or (reverse is not None and not 0 <= reverse <= 1))):
            raise _Unavailable("unavailable_domain", "Native value is outside the declared unit range")
    except _Unavailable as error:
        return DefaultConfidenceValue(query, unit, error.status, reason=str(error), source=source)
    return DefaultConfidenceValue(query, unit, "available", value, count, source, frame=frame, d0=d0, reverse_value=reverse)


def _freeze_sample(data, state, fold, queries, sample):
    native = {metric.name: metric for metric in sample.metrics}
    if len(native) != len(sample.metrics):
        raise ValueError(f"{state} {sample.key}: duplicate Core observation names")
    directions = {}
    for query in queries:
        if query.quantity == "ipsae" and query.direction:
            try:
                directions[query.chains] = _direction(query, fold, sample, native, state)
            except _Unavailable as error:
                directions[query.chains] = error
            except ValueError as error:
                directions[query.chains] = _Unavailable("unavailable_domain", str(error))
    coordinates = None
    if sample.structure is not None:
        path = Path(sample.structure)
        coordinates = CoreAttachment(Path(path.name), data.put(path.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC))
    domains = {name: ConfidenceDomain(metric.unit, metric.axes, np.shape(metric.values)) for name, metric in native.items()}
    values = tuple(_value(query, fold, sample, native, state, directions) for query in queries)
    return DefaultConfidenceSample(sample.key, coordinates, domains, values, ())


def _attach_default_confidence(evaluator, inputs, core, data):
    """Attach the Raw before the trajectory commits the scores and their dependencies."""
    for codec in DEFAULT_CONFIDENCE_CODECS:
        data.register(codec)
    scores = core.scores
    plan = {name: _queries(fold) for name, fold in inputs.items()}
    conditions = _check_receipts(inputs, core.condition_receipts)
    predictions = {state.state: state for state in core.predictions}
    states = []
    for name, fold in inputs.items():
        prediction = predictions.get(name)
        samples = tuple(_freeze_sample(data, name, fold, plan[name], sample)
                        for sample in prediction.samples) if prediction else ()
        status = "available" if samples else (
            "not_applicable" if evaluator.core_contract.execution is CoreExecution.CONTROL else "missing_observation"
        )
        states.append(DefaultConfidenceState(
            name, prediction.selected if prediction else None, samples, conditions[name],
            status, None if samples else "Core evaluator did not publish native samples for this state",
        ))
    coverage = key_for((DEFAULT_CONFIDENCE_SCHEMA, plan, {}, ()))
    raw = DefaultConfidenceRaw(core.request_id, type(evaluator).__name__, _store_folds(data, inputs),
                               coverage, {}, (), tuple(states), {})
    reference = data.put(raw, DEFAULT_CONFIDENCE_RAW_CODEC)
    scores.default_confidence_raws = dict.fromkeys(inputs, reference)
    for candidate in scores.candidate_scores or ():
        candidate.default_confidence_raws = dict.fromkeys(candidate.names, reference)
    return scores


def write_default_confidence_pointer(run_directory, reference, raw, *, store="framework"):
    pointer = {"schema": DEFAULT_CONFIDENCE_SCHEMA, "request_id": raw.request_id,
               "coverage_identity": _coverage_identity(reference, raw),
               "raw": {"digest": reference.identity.digest, "codec": reference.codec}}
    if store == "trajectory":
        pointer["store"] = store
    elif store != "framework":
        raise ValueError(f"Unknown default confidence store: {store!r}")
    directory = PersistenceLayout.for_output(run_directory).framework_root / "default-confidence"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_pointer_name(raw.request_id)}.json"
    text = json.dumps(pointer, sort_keys=True) + "\n"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != pointer and existing != {**pointer, "coverage_identity": raw.plan_identity.digest}:
            raise FileExistsError(f"Different default confidence already published at {path}")
    else:
        with atomic_text_writer(path) as handle:
            handle.write(text)


def _pointer_name(request_id):
    encoded = quote(request_id, safe="")
    # Ordinary invocation IDs carry the absolute run path. Keep their
    # addressable ID in Raw without creating an overlong path component.
    return encoded if len(encoded) <= 120 else key_for((DEFAULT_CONFIDENCE_SCHEMA, request_id)).digest


def _coverage_identity(reference, raw):
    return key_for((DEFAULT_CONFIDENCE_SCHEMA, raw.plan_identity, reference)).digest


def read_default_confidence(pointer, *, required=None, required_regions=None):
    """Read the published request by path and check exact query coverage."""
    pointer = Path(pointer)
    receipt = json.loads(pointer.read_text())
    if receipt.get("schema") != DEFAULT_CONFIDENCE_SCHEMA:
        raise ValueError("Unsupported default confidence pointer schema")
    store = receipt.get("store", "framework")
    if store == "framework":
        store_root = pointer.parent.parent
    elif store == "trajectory":
        store_root = PersistenceLayout.for_output(pointer.parent.parent.parent).trajectory_root
    else:
        raise ValueError(f"Unknown default confidence store: {store!r}")
    data = DataStore(store_root / "data")
    for codec in DEFAULT_CONFIDENCE_CODECS:
        data.register(codec)
    identity = receipt["raw"]
    reference = Blob(Key(identity["digest"]), identity["codec"])
    raw = data.get(reference, DEFAULT_CONFIDENCE_RAW_CODEC)
    if (raw.request_id != receipt.get("request_id")
            or pointer.stem not in {_pointer_name(raw.request_id), quote(raw.request_id, safe="")}
            or receipt.get("coverage_identity") not in {_coverage_identity(reference, raw), raw.plan_identity.digest}):
        raise ValueError("Default confidence pointer does not identify this request and coverage")
    with TemporaryDirectory(prefix="astrolabe-confidence-inputs-") as directory:
        folds = _load_folding_inputs(data, raw.folding, Path(directory))
    plan = {name: _queries(fold) for name, fold in folds.items()}
    if (set(plan) != {state.name for state in raw.states} or len(plan) != len(raw.states)
            or set(raw.regions) - set(plan)
            or raw.plan_identity != key_for((DEFAULT_CONFIDENCE_SCHEMA, plan, raw.regions, raw.legacy_queries))):
        raise ValueError("Default confidence Raw coverage differs from the recorded inputs")
    _check_receipts(folds, tuple(condition for state in raw.states for condition in state.conditions))
    for state in raw.states:
        samples = {sample.key for sample in state.samples}
        if len(samples) != len(state.samples) or (state.selected is not None and state.selected not in samples):
            raise ValueError(f"{state.name}: invalid native sample selection")
        for sample in state.samples:
            if tuple(row.query for row in sample.values) != plan[state.name]:
                raise ValueError(f"{state.name}: inconsistent sample coverage")
            if tuple(row.query for row in sample.regions) != raw.regions.get(state.name, ()):
                raise ValueError(f"{state.name}: inconsistent named region coverage")
            for row in (*sample.values, *sample.regions):
                if (row.status not in _COVERAGE_STATUSES
                        or (row.value is None) != (row.status != "available")
                        or bool(row.reason) != (row.status != "available")
                        or (row.value is not None and not isfinite(row.value))):
                    raise ValueError(f"{state.name}: invalid confidence coverage row for {row.query}")
            if sample.coordinates is not None:
                data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
    for name, queries in (required or {}).items():
        if name not in plan or any(query not in plan[name] for query in queries):
            raise ValueError(f"{name}: default confidence Raw does not cover the requested query")
    for name, queries in (required_regions or {}).items():
        if any(query not in raw.regions.get(name, ()) for query in queries):
            raise ValueError(f"{name}: default confidence Raw does not cover the requested named region")
    return raw


def capture_trajectory_confidence(evaluator, inputs, runtime_config, *, request_id, data):
    """Dispatch one Core request on the existing evaluator and freeze its original response."""
    request = EvaluationRequest(inputs, runtime_config, request_id)
    with TemporaryDirectory(prefix="astrolabe-default-confidence-") as directory:
        core = evaluator.evaluate_core(request, sample_directory=Path(directory))
        if core.request_id != request_id or set(core.scores.names) != set(inputs):
            raise ValueError("Default confidence Core reply does not match the issued request")
        return _attach_default_confidence(evaluator, inputs, core, data)

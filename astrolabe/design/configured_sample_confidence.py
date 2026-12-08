"""Native sample confidence attached to configured refinement Raw."""

from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.evaluators.contract import (
    Axis, ConditionReceipt, CoordinateLabel, CoreEvaluation, EvaluationRequest, SampleKey,
    SamplePrediction, StatePrediction,
)
from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs
from astrolabe.losses.sample_confidence import (
    _sample_context, frozen_pde_score_context, measure_sample_confidence,
    retain_polymer_confidence, selected_sample_confidence,
)
from astrolabe.selectors import backends
from astrolabe.selectors.spec import SAMPLE, SelectorSpec, resolve_selector_spec
from astrolabe.selectors.utils import selector_backends

from .native_core_prediction import (
    CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC,
    CoreAttachment, CoreMetricRecord, CoreSampleRecord, CoreStateRecord,
    _check_receipts, _load_folding_inputs, _snapshot_predictions, bind_stored_sample_scores,
)
from .native_prediction import FOLDING_INPUT_CODEC
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from .store import ArrayCodec, DataclassCodec
from .types import Blob


@dataclass(frozen=True)
class SampleConfidenceQuery:
    state: str
    metric: str
    selectors: tuple[SelectorSpec, ...]

    @classmethod
    def from_specs(cls, state, metric, specs):
        return cls(state, metric, tuple(
            replace(resolve_selector_spec(spec), source=SAMPLE) for spec in specs
        ))


@dataclass(frozen=True)
class ConfiguredSamplePlan:
    metrics: frozenset[str]
    retain_pde_matrix: bool
    required: tuple[tuple[str, SampleConfidenceQuery], ...]
    retain_coordinates: bool = False


@dataclass(frozen=True)
class FrozenPDESample:
    key: SampleKey
    coordinate_digest: str | None
    selected_axes: tuple[Axis, ...]
    angstrom: float | None
    missing_reason: str | None


@dataclass(frozen=True)
class FrozenPDEQuery:
    query: SampleConfidenceQuery
    samples: tuple[FrozenPDESample, ...]


@dataclass(frozen=True)
class ConfiguredSampleRaw:
    request_id: str
    folding: Blob
    states: tuple[CoreStateRecord, ...]
    retain_pde_matrix: bool
    frozen_pde: tuple[FrozenPDEQuery, ...]


_SAMPLE_RAW_TYPES = (
    CoreStateRecord, CoreSampleRecord, CoreMetricRecord, CoreAttachment, ConditionReceipt,
    SampleKey, Axis, CoordinateLabel, FrozenPDEQuery, FrozenPDESample, SampleConfidenceQuery,
    SelectorSpec,
)
CONFIGURED_SAMPLE_RAW_CODEC, CONFIGURED_SAMPLE_RAW_V2_CODEC = (
    DataclassCodec(ConfiguredSampleRaw, f"astrolabe.design.configured-sample-confidence/v{version}",
                   nested_types=_SAMPLE_RAW_TYPES)
    for version in (1, 2)
)
CONFIGURED_SAMPLE_RAW_CODECS = (CONFIGURED_SAMPLE_RAW_CODEC, CONFIGURED_SAMPLE_RAW_V2_CODEC)
CONFIGURED_SAMPLE_REFERENCE_CODECS = (
    *CONFIGURED_SAMPLE_RAW_CODECS, TYPED_FOLDING_INPUT_CODEC, CORE_CONDITIONS_CODEC,
    FOLDING_INPUT_CODEC, NATIVE_STRUCTURE_BYTES_CODEC, ArrayCodec(),
)


def configured_sample_metrics(kind, *, options=None):
    if kind == "boltz":
        # V1 records physical token labels alongside its native CIF writer.
        # Matrix writers are independent; an omitted NPZ is not evidence.
        options = options or {}
        if options.get("output_format", "mmcif") != "mmcif":
            return frozenset()
        metrics = {"plddt"}
        if options.get("write_full_pae", True):
            metrics.add("pae")
        if options.get("write_full_pde", False):
            metrics.add("pde")
        return frozenset(metrics)
    if kind in {"chai1", "esmfold2", "mol1", "mol-1", "opendde", "protenix", "rf3"}:
        return frozenset({"plddt", "pae", "pde"})
    if kind in {"alphafold2", "esmfold"}:
        return frozenset({"plddt", "pae"})
    if kind == "alphafold3":
        return frozenset({"plddt", "pde"})
    if kind in {"numonomer", "rhofold"}:
        return frozenset({"plddt"})
    return frozenset()


def require_frozen_pde_selectors(selectors):
    """Frozen values can bind only the inputs archived with the sample."""
    sample_backends = {
        backends.SEQUENCE, backends.NATIVE_COORDINATES, backends.NATIVE_DISTANCES,
        backends.BIOTITE, backends.TMOL, backends.MEMBRANE_OUTER,
    }
    for spec in selectors:
        for name, backend in selector_backends(spec):
            if backend not in sample_backends:
                raise ValueError(
                    f"{name}() uses the {backend.name!r} backend outside frozen PDE coverage; "
                    "use a Selector bound to the sample, or set search.retain_pde_matrix: true "
                    "to recompute with its dependencies from a new Raw"
                )


def _freeze_pde_row(sample, query, context, digest, missing):
    axes, angstrom = (), None
    if context is not None:
        try:
            angstrom, axes = measure_sample_confidence(
                sample, "pde", tuple(asdict(spec) for spec in query.selectors), context,
            )
        except (OSError, RuntimeError, ValueError) as error:
            missing = str(error)
    return FrozenPDESample(sample.key, digest, axes, angstrom, missing)


def publish_sample_confidence(core, folds, folding, plan, data, *, scores=None):
    """Keep the sample set intact, even when some samples lack usable evidence."""
    receipts = _check_receipts(folds, core.condition_receipts)
    bound = bind_sample_loss_evidence(replace(core, scores=copy(core.scores)), observe_evaluation_inputs(folds))
    frozen = {
        query: [] for _, query in plan.required
        if query.metric == "pde" and not plan.retain_pde_matrix
    }
    retained = []
    for evidence in bound.sample_loss_evidence.values():
        state = evidence.prediction
        samples = []
        state_queries = tuple(query for query in frozen if query.state == state.state)
        retain_pae = any(query.metric == "pae" and query.state == state.state for _, query in plan.required)
        for sample in state.samples:
            context, digest, missing = None, None, None
            path = Path(sample.structure) if sample.structure is not None else None
            has_structure = path is not None and path.is_file()
            try:
                if not has_structure:
                    raise ValueError("missing original sample coordinates")
                if state_queries:
                    digest = sha256(path.read_bytes()).hexdigest()
                context = _sample_context(state.state, path, evidence.input,
                                          resolve_runtime_context().design_state.protomers, {})
            except (OSError, RuntimeError, ValueError) as error:
                missing = str(error)
            metrics = []
            if context is not None:
                for metric, rank, retain in (
                    ("plddt", 1, True), ("pae", 2, retain_pae), ("pde", 2, plan.retain_pde_matrix),
                ):
                    if metric not in plan.metrics or not retain:
                        continue
                    try:
                        metrics.append(retain_polymer_confidence(sample, metric, rank, context))
                    except ValueError:
                        # A backend's unlabelled or ambiguous native evidence
                        # does not confer a recomputable domain on this sample.
                        pass
            for query in state_queries:
                frozen[query].append(_freeze_pde_row(sample, query, context, digest, missing))
            retain_structure = bool(metrics) or (plan.retain_coordinates and has_structure)
            samples.append(replace(sample, structure=path if retain_structure else None,
                                   metrics=tuple(metrics)))
        retained.append(replace(state, samples=tuple(samples)))
    states = _snapshot_predictions(data, folds, tuple(retained), receipts)
    raw = ConfiguredSampleRaw(
        core.request_id, folding, states, plan.retain_pde_matrix,
        tuple(FrozenPDEQuery(query, tuple(rows)) for query, rows in frozen.items()),
    )
    envelope = core.scores if scores is None else scores
    codec = CONFIGURED_SAMPLE_RAW_V2_CODEC if plan.retain_coordinates else CONFIGURED_SAMPLE_RAW_CODEC
    envelope.configured_sample_raw = data.put(raw, codec)
    return envelope


def capture_sample_confidence(evaluator, inputs, runtime_config, *, request_id, plan, data, directory):
    from .configured_frozen_af3 import _store_folds

    folding = _store_folds(data, inputs)
    directory = Path(directory) / request_id
    directory.mkdir(parents=True, exist_ok=True)
    # Scores publishes these paths both as sample artifacts and inside native
    # observations. Their owner is the prediction request, not folding-input
    # scratch: snapshot_scores reads every reference after this capture returns
    # and the native runtime then persists the complete snapshot closure.
    samples = directory / "sample-coordinates"
    samples.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="astrolabe-configured-samples-", dir=directory) as scratch:
        root = Path(scratch)
        folds = _load_folding_inputs(data, folding, root / "conditions")
        core = evaluator.evaluate_core(
            EvaluationRequest(folds, runtime_config, request_id), sample_directory=samples,
        )
        if core.request_id != request_id or set(core.scores.names) != set(inputs):
            raise ValueError("Core sample reply does not match the issued request")
        return publish_sample_confidence(core, folds, folding, plan, data)


def read_configured_sample_confidence(scores, data, *, request_id, frozen_af3=None):
    """Read the configured attachment under the source dispatch and sample identities."""
    reference = getattr(scores, "configured_sample_raw", None)
    if reference is None:
        raise ValueError("Raw has no configured sample confidence evidence (pLDDT/PDE/PAE)")
    codec = next((codec for codec in CONFIGURED_SAMPLE_RAW_CODECS if codec.identity == reference.codec), None)
    if codec is None:
        raise ValueError(f"Unsupported configured sample Raw codec {reference.codec!r}")
    raw = data.get(reference, codec)
    legacy = codec is CONFIGURED_SAMPLE_RAW_CODEC
    folds = _load_folding_inputs(data, raw.folding)
    if (not request_id or raw.request_id != request_id
            or tuple(row.state for row in raw.states) != tuple(folds)
            or set(folds) != set(scores.names)
            or type(raw.retain_pde_matrix) is not bool
            or (raw.retain_pde_matrix and raw.frozen_pde)):
        raise ValueError("Configured sample Raw does not match the issued request or retention policy")
    receipts = _check_receipts(folds, tuple(row for state in raw.states for row in state.conditions))
    states = {state.state: state for state in raw.states}
    if frozen_af3 is not None and (frozen_af3.request_id != request_id or frozen_af3.folding != raw.folding
                                   or tuple(state.state for state in frozen_af3.states) != tuple(states)):
        raise ValueError("Configured sample Raw does not match the frozen AF3 dispatch")
    for index, state in enumerate(raw.states):
        if state.conditions != receipts[state.state]:
            raise ValueError(f"{state.state}: Core condition receipts are misbound")
        keys = {sample.key for sample in state.samples}
        if len(keys) != len(state.samples) or (state.selected is not None and state.selected not in keys):
            raise ValueError(f"{state.state}: invalid configured sample identities")
        for sample in state.samples:
            if (not isinstance(sample.key.native_id, str) or not sample.key.native_id
                    or (sample.key.seed is not None and type(sample.key.seed) is not int)
                    or (sample.metrics and sample.coordinates is None)
                    or (legacy and not sample.metrics and sample.coordinates is not None)):
                raise ValueError(f"{state.state} {sample.key}: invalid configured sample evidence")
            for metric in sample.metrics:
                if (metric.name in {"plddt", "residue_plddt", "token_plddt"} and len(metric.axes) == 1
                        and metric.axes[0].labels
                        and metric.unit in {"percent", "fraction"}):
                    continue
                pair_retained = (
                    (raw.retain_pde_matrix and metric.name in {"pde", "full_pde", "token_pair_pde"})
                    or (not legacy and metric.name in {"pae", "full_pae", "token_pair_pae"})
                )
                if (pair_retained
                        and len(metric.axes) == 2 and metric.unit == "angstrom"
                        and all(axis.labels for axis in metric.axes)):
                    continue
                raise ValueError(f"{state.state} {sample.key}: unexpected retained metric {metric.name}")
        if frozen_af3 is not None:
            base = frozen_af3.states[index]
            if (state.selected != base.selected
                    or tuple(sample.key for sample in state.samples) != tuple(sample.key for sample in base.samples)
                    or any(sample.coordinates is not None and sample.coordinates != original.coordinates
                           for sample, original in zip(state.samples, base.samples, strict=True))):
                raise ValueError(f"{state.state}: configured sample evidence differs from frozen AF3 samples")
    frozen = {row.query: row.samples for row in raw.frozen_pde}
    if len(frozen) != len(raw.frozen_pde):
        raise ValueError("Duplicate frozen PDE coverage")
    for query, rows in frozen.items():
        state = states.get(query.state)
        if (query.metric != "pde" or len(query.selectors) != 2 or state is None
                or tuple(row.key for row in rows) != tuple(sample.key for sample in state.samples)):
            raise ValueError(f"{query.state}: frozen PDE coverage differs from the issued sample set")
        for row, sample in zip(rows, state.samples, strict=True):
            if ((row.angstrom is None) != bool(row.missing_reason)
                    or (row.angstrom is not None and (
                        not isfinite(row.angstrom) or row.coordinate_digest is None
                        or len(row.selected_axes) != 2 or any(not axis.labels for axis in row.selected_axes)))
                    or (sample.coordinates is not None and row.coordinate_digest != sample.coordinates.content.identity.digest)):
                raise ValueError(f"{query.state} {row.key}: invalid frozen PDE observation")
    return raw, folds, frozen


def saved_sample_evidence(scores, data, *, request_id, plan, candidate_id, system_id,
                          comparison_context, producer):
    """Describe the existing Raw reference; do not create another metadata Blob.

    Coverage concerns the retained native sample fields, not reconstruction of
    every Loss or arbitrary future queries. Frozen scalar PDE queries are not
    a retained PDE matrix. Missing samples/fields remain explicit.
    """
    reference = getattr(scores, "configured_sample_raw", None)
    result = {
        "candidate_identity": candidate_id, "system_identity": system_id,
        "comparison_context": comparison_context, "producer": producer,
        "request_id": request_id, "availability": "unavailable",
        "raw": None if reference is None else {
            "identity": reference.identity.digest, "codec": reference.codec,
        },
        "samples": [],
    }
    if not all((candidate_id, system_id, comparison_context, producer, request_id)):
        result["reason"] = "explicit candidate, system, comparison context, producer and request required"
        return result
    if reference is None or data is None:
        result["reason"] = "no saved configured native sample evidence"
        return result
    try:
        raw, _, _ = read_configured_sample_confidence(scores, data, request_id=request_id)
        for state in raw.states:
            required = ({"plddt"} & plan.metrics) | {
                query.metric for _, query in plan.required if query.state == state.state
            }
            if plan.retain_pde_matrix:
                required.add("pde")
            for sample in state.samples:
                missing = []
                if sample.coordinates is None:
                    missing.append("original sample coordinates")
                else:
                    data.get(sample.coordinates.content)
                names = set()
                for metric in sample.metrics:
                    values = data.get(metric.values, ArrayCodec())
                    if tuple(values.shape) != tuple(len(axis.labels) for axis in metric.axes):
                        raise ValueError(f"{state.state} {sample.key}: retained metric axes differ from values")
                    names.add(next((name for name, aliases in (
                        ("plddt", {"plddt", "residue_plddt", "token_plddt"}),
                        ("pae", {"pae", "full_pae", "token_pair_pae"}),
                        ("pde", {"pde", "full_pde", "token_pair_pde"}),
                    ) if metric.name in aliases), metric.name))
                missing.extend(f"native {name} array" for name in sorted(required - names))
                result["samples"].append({
                    "state": state.state, "native_id": sample.key.native_id,
                    "seed": sample.key.seed, "metrics": sorted(names),
                    "availability": "unavailable" if missing else "present",
                    "missing": missing,
                })
            if not state.samples:
                raise ValueError(f"{state.state}: no native samples saved")
        samples = result["samples"]
        present = sum(row["availability"] == "present" for row in samples)
        result["availability"] = ("present" if samples and present == len(samples)
                                  else "partial" if present else "unavailable")
        if result["availability"] != "present":
            result["reason"] = "retained fields do not cover all declared native samples/arrays"
    except (OSError, KeyError, ValueError) as error:
        result["reason"] = str(error)
    return result


def _covered_pde(frozen, state, selectors):
    query = SampleConfidenceQuery.from_specs(state, "pde", selectors)
    rows = frozen.get(query)
    if not rows:
        raise ValueError(f"{state}: Raw does not cover this ordered PDE Selector query")
    for row in rows:
        if row.missing_reason:
            raise ValueError(f"{state} {row.key}: frozen PDE unavailable: {row.missing_reason}")
    return fsum(row.angstrom for row in rows) / len(rows)


@contextmanager
def configured_sample_score_view(scores, data, *, request_id, plan, frozen_af3=None):
    """Bind a private Score view only if the current Loss requests sample confidence."""
    if not plan.required:
        yield scores
        return
    try:
        raw, folds, frozen = read_configured_sample_confidence(
            scores, data, request_id=request_id, frozen_af3=frozen_af3,
        )
    except ValueError as error:
        raise ValueError(f"Loss {plan.required[0][0]!r}: {error}") from error
    requires_samples = raw.retain_pde_matrix or any(query.metric != "pde" for _, query in plan.required)
    view = _measurement_sample_scores(scores, raw, folds, data) if requires_samples else scores
    try:
        with frozen_pde_score_context(None if raw.retain_pde_matrix else partial(_covered_pde, frozen)):
            yield view
    finally:
        if view is not scores:
            view.sample_loss_evidence.clear()


def _measurement_sample_scores(scores, raw, folds, data):
    """Bind sample coordinates without replacing the restored score publication.

    The Raw attachment records recomputation coverage; its polymer-only arrays
    are not a replacement for the complete native observations in Scores.
    Restored ScoreArtifacts already have request-owned coordinate lifetimes.
    """
    predictions = []
    for state in raw.states:
        samples = []
        for sample in state.samples:
            artifacts = [artifact for artifact in scores.artifacts.samples
                         if artifact.assembly == state.state and artifact.sample == sample.key
                         and artifact.request_id == raw.request_id]
            if not artifacts:
                # Imported older Raw envelopes may lack a complete native view.
                return bind_stored_sample_scores(copy(scores), raw.request_id, folds, raw.states, data)
            if len(artifacts) != 1:
                raise ValueError("Configured sample has ambiguous restored coordinate publications")
            artifact, = artifacts
            if (sample.coordinates is None or artifact.path.read_bytes() !=
                    data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)):
                raise ValueError("Restored sample coordinates differ from the configured Raw")
            records = tuple(record for owner in scores.scopes.values() for record in owner.native
                            if record.subject == state.state and record.sample == sample.key
                            and record.request_id == raw.request_id
                            and record.producer == artifact.producer)
            if not records or any(record.artifact != artifact for record in records):
                raise ValueError("Restored native observations do not match their sample coordinates")
            samples.append(SamplePrediction(sample.key, artifact.path, tuple(row.metric for row in records)))
        predictions.append(StatePrediction(state.state, tuple(samples), state.selected))
    core = CoreEvaluation(raw.request_id, copy(scores), tuple(predictions),
                          tuple(receipt for state in raw.states for receipt in state.conditions))
    return bind_sample_loss_evidence(core, observe_evaluation_inputs(folds))


def require_configured_sample_queries(scores, data, *, request_id, plan, frozen_af3=None):
    """Check imported coverage before publishing a new root receipt or starting a worker."""
    with configured_sample_score_view(scores, data, request_id=request_id, plan=plan,
                                      frozen_af3=frozen_af3) as view:
        for alias, query in plan.required:
            try:
                selected_sample_confidence(
                    view.filter_by_oligomer([query.state]), query.metric,
                    tuple(asdict(spec) for spec in query.selectors),
                    protomers=resolve_runtime_context().design_state.protomers,
                )
            except ValueError as error:
                raise ValueError(f"Loss {alias!r}: {error}") from error

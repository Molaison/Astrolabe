"""Publish and read Core samples from completed posthoc refold slots."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import re
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

from astrolabe.design.native_core_prediction import (
    CoreAttachment,
    CoreMetricRecord,
    CoreSampleRecord,
    CoreStateRecord,
    _restore_sample_predictions,
    _snapshot_predictions,
)
from astrolabe.design.native_scores import NATIVE_STRUCTURE_BYTES_CODEC
from astrolabe.design.store import ArrayCodec, DataStore, DataclassCodec
from astrolabe.design.types import Blob, Key
from astrolabe.evaluators.contract import (
    Axis, ConditionReceipt, CoordinateLabel, CoreEvaluation, EvaluationRequest, SampleKey,
)
from astrolabe.evaluators.evidence import (
    InputObservation, _published_scalars, bind_sample_loss_evidence, observe_evaluation_inputs,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.posthoc.refold_receipts import (
    RefoldOutputContractConflict, RefoldReceiptSlot, _atomic_json, identity_sha256,
)


@dataclass(frozen=True)
class _RefoldSampleArchive:
    identity: str
    request_id: str
    observations: tuple[InputObservation, ...]
    states: tuple[CoreStateRecord, ...]


_SAMPLE_ARCHIVE_CODEC = DataclassCodec(
    _RefoldSampleArchive, "astrolabe.posthoc-refold.core-samples/v1",
    nested_types=(
        InputObservation, CoreStateRecord, CoreSampleRecord, CoreMetricRecord,
        CoreAttachment, ConditionReceipt, SampleKey, Axis, CoordinateLabel,
    ),
)
_LOG = logging.getLogger(__name__)
_ARRAY_CODEC = ArrayCodec()
_CONTENT_ID = re.compile(r"[a-f0-9]{64}")


def _unavailable(slot, error):
    detail = f"{type(error).__name__}: {error}"
    _LOG.warning("Refold sample evidence unavailable at %s: %s", slot.directory, detail)
    return {"status": "unavailable", "detail": detail}


def _publish_samples(core, request, observations, slot, identity):
    if core.request_id != request.request_id:
        raise ValueError("Core reply does not match the refold request")
    if not any(state.samples for state in core.predictions):
        return {"status": "unavailable", "detail": "No native Core samples"}
    data = DataStore(slot.sample_store)
    receipts = {
        state: tuple(receipt for receipt in core.condition_receipts if receipt.state == state)
        for state in request.inputs
    }
    states = _snapshot_predictions(data, request.inputs, core.predictions, receipts)
    archive = _RefoldSampleArchive(
        identity_sha256(identity), core.request_id, observations, states,
    )
    reference = data.put(archive, _SAMPLE_ARCHIVE_CODEC)
    data.persist((reference,))
    return {
        "status": "published",
        "schema": reference.codec,
        "content": reference.identity.digest,
        "request_id": core.request_id,
    }


def evaluate_core_refold(evaluator, inputs, *, runtime_config, slot, identity):
    """Evaluate a newly supported backend through its native Core contract."""
    request = EvaluationRequest(inputs, runtime_config)
    observations = observe_evaluation_inputs(request.inputs)
    with TemporaryDirectory(prefix="astrolabe-refold-core-") as directory:
        core = evaluator.evaluate_core(request, sample_directory=Path(directory))
        if core.request_id != request.request_id:
            raise ValueError("Core reply does not match the refold request")
        root = slot.directory / "outputs"
        root.mkdir()
        representative = core.scores.artifacts.structures.get(slot.oligo)
        structure = None
        if representative is not None:
            path = Path(representative)
            structure = f"model{path.suffix}"
            copyfile(path, root / structure)
        metrics = {f"{slot.backend}.{name}": value
                   for name, value in _published_scalars(core.scores, slot.oligo)}
        _atomic_json(root / "evaluation.json", {
            "schema": "astrolabe.posthoc-refold.core-output/v1",
            "request_id": request.request_id,
            "structure": structure,
            "metrics": metrics,
            "conditions": [asdict(receipt) for receipt in core.condition_receipts],
        })
        try:
            publication = _publish_samples(core, request, observations, slot, identity)
        except Exception as error:
            publication = _unavailable(slot, error)
        return publication


def evaluate_refold_samples(evaluator, inputs, *, slot: RefoldReceiptSlot, identity):
    """Observe the successful legacy call before its native response is released."""
    request = EvaluationRequest(inputs)
    observations = observe_evaluation_inputs(request.inputs)
    publication = None

    def observe(owner, output, effective_inputs, scores):
        nonlocal publication
        try:
            with TemporaryDirectory(prefix="astrolabe-refold-samples-") as directory:
                if slot.backend == "af3":
                    predictions = owner._confidence_samples(output, effective_inputs, Path(directory))
                else:
                    predictions = owner._core_predictions(output, sample_directory=Path(directory))
                core = CoreEvaluation(request.request_id, scores, tuple(predictions), ())
                publication = _publish_samples(core, request, observations, slot, identity)
        except Exception as error:
            # The legacy files are already produced. Evidence publication has
            # its own availability and cannot ask the paid backend to run again.
            publication = _unavailable(slot, error)

    scores = evaluator.evaluate(
        request.inputs, runtime_config=dict(request.runtime_config), observe_output=observe,
    )
    return scores, publication


def _read_archive(slot, receipt, publication):
    data = DataStore(slot.sample_store)
    if publication.get("schema") != _SAMPLE_ARCHIVE_CODEC.identity:
        raise ValueError("Unsupported refold sample archive schema")
    content_id = publication["content"]
    if not isinstance(content_id, str) or _CONTENT_ID.fullmatch(content_id) is None:
        raise ValueError("Invalid refold sample archive reference")
    reference = Blob(Key(content_id), _SAMPLE_ARCHIVE_CODEC.identity)
    archive = data.get(reference, _SAMPLE_ARCHIVE_CODEC)
    if (
        archive.identity != receipt["identity_sha256"]
        or archive.request_id != publication["request_id"]
        or tuple(state.state for state in archive.states) != (slot.oligo,)
        or tuple(row.oligomer for row in archive.observations) != (slot.oligo,)
    ):
        raise ValueError("Refold sample archive does not match the committed request and state")
    for member in _SAMPLE_ARCHIVE_CODEC.references(archive):
        if _CONTENT_ID.fullmatch(member.identity.digest) is None:
            raise ValueError("Invalid refold sample attachment reference")
    return data, archive


def _published_evidence(receipt):
    publication = receipt.get("sample_evidence")
    if publication is None:
        return None
    if not isinstance(publication, Mapping) or publication.get("status") not in {"published", "unavailable"}:
        raise ValueError("Invalid refold sample publication")
    return publication


def reuse_refold_samples(source: RefoldReceiptSlot, target: RefoldReceiptSlot):
    """Carry the original sample identity to a matching source-reuse receipt."""
    try:
        receipt = source.read_completed()
        publication = _published_evidence(receipt)
        if publication is not None and publication["status"] == "published":
            data, archive = _read_archive(source, receipt, publication)
            data.register(_ARRAY_CODEC)
            data.register(NATIVE_STRUCTURE_BYTES_CODEC)
            for member in _SAMPLE_ARCHIVE_CODEC.references(archive):
                data.get(member)
            copytree(source.sample_store, target.sample_store)
        return publication
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        return _unavailable(target, error)


def read_refold_sample_scores(
    run_dir: Path, *, backend: str, step: int, oligo: str,
) -> Scores | None:
    """Return a Core sample Loss view for a committed backend slot, without inference.

    A completed legacy or explicitly unavailable slot returns None. Missing
    receipts, issued requests, and incomplete published archives raise distinct
    errors. Keep the returned view alive while using its sample coordinates.
    """
    if not oligo or Path(oligo).name != oligo or "\\" in oligo or "\0" in oligo:
        raise ValueError("Refold oligomer must be one path component")
    slot = RefoldReceiptSlot(run_dir, backend, step, oligo)
    receipt = slot.read_completed()
    try:
        publication = _published_evidence(receipt)
        if publication is None or publication["status"] == "unavailable":
            return None
        data, archive = _read_archive(slot, receipt, publication)
        coordinates = TemporaryDirectory(prefix="astrolabe-refold-read-")
        try:
            predictions = _restore_sample_predictions(archive.states, data, Path(coordinates.name))
            scores = Scores(names=[oligo])
            scores.bind_producer(backend, archive.request_id)
            core = CoreEvaluation(archive.request_id, scores, predictions, ())
            return bind_sample_loss_evidence(core, archive.observations, coordinates=coordinates)
        except BaseException:
            coordinates.cleanup()
            raise
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RefoldOutputContractConflict(f"Incomplete refold sample archive at {slot.directory}") from error

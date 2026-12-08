"""Durable evidence export for one real initial EvaluatorGroup request.

The live NativeFlow owns the issued System/Candidate. This export retains native
identities and the actual Assessment; it does not transfer execution ownership
or make process-local Evidence/Resources into a recovery checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from astrolabe.evaluators.aggregation import EvaluatorScalarContract, SCALAR_CONTRACTS
from astrolabe.runtime.runtime_support import atomic_text_writer

from .native_prediction import FOLDING_INPUT_CODEC
from .native_scores import NATIVE_SCORES_REFERENCE_CODECS, restore_scores, snapshot_scores
from .reference_codecs import LEGACY_REFERENCE_CODECS
from .store import ArrayCodec, DataStore, DataclassCodec, JSONCodec
from .types import Assessment, Blob, Candidate, Key, System, make_candidate


@dataclass(frozen=True)
class NativeGroupScoresReceipt:
    system: System
    candidate: Candidate
    request_id: str
    stage: str
    folding: Blob
    runtime_config: Blob
    contracts: tuple[tuple[str, EvaluatorScalarContract], ...]
    members: tuple[tuple[str, Blob], ...]
    aggregate: Blob
    assessment: Assessment
    protocol: Blob


RECEIPT_CODEC = DataclassCodec(
    NativeGroupScoresReceipt, "astrolabe.design.native-group-scores/v1",
    nested_types=(EvaluatorScalarContract,),
)
_JSON = JSONCodec()
_POINTER_SCHEMA = "astrolabe.native-group-scores-pointer/v1"


def _freeze_json(value):
    """Freeze effective configuration values without mutating the live request.

    Resolve OmegaConf nodes in their original parent scope. Recreating their
    shallow dict can lose interpolation context and rejects Path/NumPy leaves.
    JSONCodec remains responsible for rejecting unsupported/nonfinite values.
    """
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True, throw_on_missing=True)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _freeze_json(value.item())
    if isinstance(value, np.ndarray):
        return _freeze_json(value.tolist())
    if isinstance(value, Mapping):
        return {key: _freeze_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_freeze_json(item) for item in value]
    return value


def _check_observations(scores, candidate_id, request_id):
    records = [record for owner in scores.scopes.values() for record in owner.native]
    if not records or any(record.candidate_id != candidate_id or record.request_id != request_id
                          for record in records):
        raise ValueError("Captured native observations do not match issued Candidate/request")


def _check_member(scores, alias, contract, candidate_id, request_id, assemblies):
    _check_observations(scores, candidate_id, request_id)
    if set(scores.names) != set(assemblies):
        raise ValueError("Captured member objects differ from the issued inputs")
    for assembly in assemblies:
        selection = scores.artifacts.selected_predictions.get(assembly)
        if (selection is None or selection[:2] != (alias, request_id)
                or selection[2].native_id != contract.sample_id):
            raise ValueError("Captured member selection differs from alias/request/native sample")
        artifacts = [row for row in scores.artifacts.samples if row.assembly == assembly]
        if not artifacts or any((row.producer, row.request_id, row.sample) !=
                                (alias, request_id, selection[2]) for row in artifacts):
            raise ValueError("Captured member artifacts differ from native sample selection")
    if any(record.producer != alias for owner in scores.scopes.values() for record in owner.native):
        raise ValueError("Captured member contains another Evaluator's observations")


class NativeGroupScoreCapture:
    """Called by the actual Group dispatch, then finalized by its NativeFlow."""

    def __init__(self, data, system, candidate, *, output, protocol):
        if make_candidate(system, candidate.assignments) != candidate:
            raise ValueError("Capture requires a valid formal Candidate belonging to System")
        self.data, self.system, self.candidate = data, system, candidate
        self.output, self.protocol = Path(output), _freeze_json(protocol)
        _JSON.encode(self.protocol)
        self.request = None
        self.members = {}
        self.aggregate = None
        self.published = False

    def issue(self, request, contracts, *, stage):
        if self.request is not None:
            raise ValueError("A capture owns exactly one issued native request")
        runtime = self.data.put(_freeze_json(request.runtime_config), _JSON)
        folding = self.data.put(dict(request.inputs), FOLDING_INPUT_CODEC)
        self.request, self.contracts, self.stage = request, dict(contracts), stage
        self.folding, self.runtime_config = folding, runtime

    def member(self, alias, scores):
        if alias not in self.contracts or alias in self.members:
            raise ValueError("Unexpected or duplicate captured Evaluator")
        scores.bind_candidate(self.candidate.identity.digest, request_id=self.request.request_id)
        _check_member(scores, alias, self.contracts[alias], self.candidate.identity.digest,
                      self.request.request_id, self.request.inputs)
        self.members[alias] = snapshot_scores(scores, self.data)

    def complete(self, scores):
        if set(self.members) != set(self.contracts) or self.aggregate is not None:
            raise ValueError("Capture requires every expected Evaluator exactly once")
        scores.bind_candidate(self.candidate.identity.digest, request_id=self.request.request_id)
        self.aggregate = snapshot_scores(scores, self.data)

    def publish(self, candidate, assessment):
        if candidate != self.candidate or self.aggregate is None or self.published:
            raise ValueError("Capture finalization differs from its issued Candidate/reply")
        receipt = NativeGroupScoresReceipt(
            self.system, self.candidate, self.request.request_id, self.stage,
            self.folding, self.runtime_config, tuple(self.contracts.items()),
            tuple(self.members.items()), self.aggregate, assessment,
            self.data.put(self.protocol, _JSON),
        )
        reference = self.data.put(receipt, RECEIPT_CODEC)
        destination = DataStore(self.output / "store")
        destination.import_references(self.data, (reference,))
        destination.persist((reference,))
        self.output.mkdir(parents=True, exist_ok=True)
        pointer = self.output / "receipt.json"
        if pointer.exists():
            raise FileExistsError("Native Scores capture already has a published receipt")
        with atomic_text_writer(pointer) as stream:
            json.dump({"schema": _POINTER_SCHEMA, "codec": reference.codec,
                       "digest": reference.identity.digest,
                       "request_id": self.request.request_id,
                       "candidate_id": self.candidate.identity.digest}, stream, indent=2)
            stream.write(chr(10))
        self.published = True


@dataclass(frozen=True)
class RestoredNativeGroupScores:
    receipt: NativeGroupScoresReceipt
    data: DataStore
    members: dict
    aggregate: object


def read_native_group_scores(pointer, destination, *, candidate_id=None, request_id=None):
    """Restore original Scores and verify the formal issued identity binding.

    Optional expected identities are caller constraints, never replacements.
    Native alias/SampleKey/request/candidate fields are never rewritten here.
    """
    pointer = Path(pointer)
    record = json.loads(pointer.read_text())
    if set(record) != {"schema", "codec", "digest", "request_id", "candidate_id"}:
        raise ValueError("Invalid native Group Scores pointer fields")
    if record["schema"] != _POINTER_SCHEMA or record["codec"] != RECEIPT_CODEC.identity:
        raise ValueError("Unsupported native Group Scores pointer")
    if ((candidate_id is not None and record["candidate_id"] != candidate_id)
            or (request_id is not None and record["request_id"] != request_id)):
        raise ValueError("Requested Candidate/request does not match captured evidence")
    data = DataStore(pointer.parent / "store")
    for codec in (*LEGACY_REFERENCE_CODECS, *NATIVE_SCORES_REFERENCE_CODECS,
                  FOLDING_INPUT_CODEC, RECEIPT_CODEC, _JSON, ArrayCodec()):
        data.register(codec)
    receipt = data.get(Blob(Key(record["digest"]), record["codec"]), RECEIPT_CODEC)
    if (receipt.request_id != record["request_id"]
            or receipt.candidate.identity.digest != record["candidate_id"]
            or make_candidate(receipt.system, receipt.candidate.assignments) != receipt.candidate):
        raise ValueError("Captured receipt has inconsistent formal identities")
    contracts, references = dict(receipt.contracts), dict(receipt.members)
    if (len(contracts) != len(receipt.contracts) or len(references) != len(receipt.members)
            or set(contracts) != set(references) or len(contracts) < 2):
        raise ValueError("Captured expected/member alias sets are inconsistent")
    if any(SCALAR_CONTRACTS.get(contract.backend) != contract for contract in contracts.values()):
        raise ValueError("Captured contract is not a verified native output contract")
    inputs = data.get(receipt.folding, FOLDING_INPUT_CODEC)
    members = {}
    for alias, reference in references.items():
        scores = restore_scores(reference, data, Path(destination) / alias)
        _check_member(scores, alias, contracts[alias], record["candidate_id"],
                      receipt.request_id, inputs)
        members[alias] = scores
    aggregate = restore_scores(receipt.aggregate, data, Path(destination) / "aggregate")
    _check_observations(aggregate, record["candidate_id"], receipt.request_id)
    if set(aggregate.names) != set(inputs):
        raise ValueError("Captured aggregate objects differ from issued inputs")
    return RestoredNativeGroupScores(receipt, data, members, aggregate)

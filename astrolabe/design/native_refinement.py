"""Generic serial, durable, and isolated-worker native refinement over the shared branching control contracts.

This module owns mutable native model objects, legacy globals activated for each
call, per-stage ``Runtime.call`` durable receipts, and isolated resident worker
prediction/scoring pools.  Search decisions, budget accounting, duplicate
handling and frontier selection remain in ``BranchingPolicy``.  Scientific
measurement is injected by the caller; this module has no RNA, protein, backend
or task-name branch.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import (
    ALL_COMPLETED,
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
import functools
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from astrolabe.evaluators.aggregation import ConfirmedMemberFailure
from astrolabe.evaluators.scores import Scores
from astrolabe.runtime.model_execution import register_model_owner
from astrolabe.profiling import event as profile_event, span

from .branch_execution import BranchExecutor
from .branch_owner import NativeBranchTrial
from .branch_types import (
    BranchAction,
    BranchEvent,
    BranchJob,
    BranchMember,
    BranchProposal,
    BranchTerminal,
    branch_codec,
)
from .legacy import LegacyContext, LegacyTranslation
from .native_scores import (
    NATIVE_SCORES_REFERENCE_CODECS,
    restore_scores,
    snapshot_scores,
)
from .native_support import LazyNativeOwner
from .operations import INVOKE, operation
from .proposal_rejection import PROPOSAL_INFEASIBILITY_REASONS, ProposalInfeasible
from .reference_codecs import LEGACY_REFERENCE_CODECS
from .retention import PersistenceLayout, RetentionPolicy, resolve_retention_policy
from .runtime import ContractConflict, OutcomeUnknown, Runtime, outcome_is_unknown
from .store import DataStore, DataclassCodec, JSONCodec, design_codec
from .types import (
    Assignment,
    Blob,
    Candidate,
    Chemical,
    History,
    Key,
    Reconciliation,
    Requirement,
    RNGReceipt,
    SequenceEntity,
    System,
    key_for,
)


@dataclass(frozen=True)
class RefinementMemberRecord:
    """Restart-safe member payload referenced by ``BranchMember.value``."""

    candidate: Candidate
    scores: Blob
    score: float
    structure_path: str
    metrics: Blob
    label: str
    generation: int
    parent_id: int | None
    proposal_step: int


@dataclass(frozen=True)
class RefinementProposalRecord:
    """Proposal payload. It contains candidate state, never a live model value."""

    candidate: Candidate
    label: str
    generation: int
    parent_id: int
    proposal_index: int
    proposal_step: int
    proposal_seed: int
    protocol: Key


@dataclass(frozen=True)
class NativeMeasurement:
    """Caller-owned scientific interpretation of one native score result."""

    score: float
    metrics: Mapping[str, Any]
    structure_path: str


@dataclass(frozen=True)
class NativeProposal:
    """Caller-owned complete proposal result."""

    candidate: Candidate
    label: str


_MEMBER_CODEC = DataclassCodec(
    RefinementMemberRecord,
    "astrolabe.design.native-refinement-member/v1",
    nested_types=(
        RefinementProposalRecord,
        NativeMeasurement,
        NativeProposal,
        Candidate,
        Assignment,
        SequenceEntity,
        Chemical,
        System,
        Blob,
        Key,
    ),
)
_PROPOSAL_CODEC = DataclassCodec(
    RefinementProposalRecord,
    "astrolabe.design.native-refinement-proposal/v1",
    nested_types=(
        RefinementMemberRecord,
        NativeMeasurement,
        NativeProposal,
        Candidate,
        Assignment,
        SequenceEntity,
        Chemical,
        System,
        Blob,
        Key,
    ),
)
_METRICS_CODEC = JSONCodec("astrolabe.design.native-refinement-metrics/v1")
REFINEMENT_REFERENCE_CODECS = NATIVE_SCORES_REFERENCE_CODECS + (
    _MEMBER_CODEC,
    _PROPOSAL_CODEC,
    _METRICS_CODEC,
)


def _finite_score(value: float) -> float:
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"native refinement score must be finite, got {score!r}")
    return score


def _json_metric(value: Any) -> Any:
    """Convert numeric/path metric leaves without importing scientific stacks."""

    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("native refinement metrics must be finite")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    item = getattr(value, "item", None)
    if callable(item):
        scalar = item()
        if scalar is not value:
            return _json_metric(scalar)
    if isinstance(value, Mapping):
        result = {}
        for name, item in value.items():
            if not isinstance(name, str):
                raise TypeError("native refinement metric names must be strings")
            result[name] = _json_metric(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_json_metric(item) for item in value]
    raise TypeError(
        "native refinement metrics must contain JSON scalar/list/mapping values; "
        f"got {type(value).__module__}.{type(value).__qualname__}"
    )


@dataclass(frozen=True)
class NativeRefinementSpec:
    """Model-neutral native owner configuration.

    ``load_mutator`` and ``load_evaluator`` are called once in that order.
    ``propose`` runs with the parent Candidate and restored Scores.
    ``evaluate`` runs with the proposed Candidate and must return the existing
    native Scores unchanged. ``measure`` is the only scientific scoring
    policy and is supplied by the owning workflow.
    """

    output: Path
    seed: int
    width: int
    proposals_per_parent: int
    max_evaluations: int
    evaluator_alias: str
    mutator_alias: str
    assemblies: tuple[str, ...]
    initial_candidate: Candidate
    context: LegacyContext
    translation: LegacyTranslation
    data: DataStore
    load_mutator: Callable[[], Any]
    load_evaluator: Callable[[], Any]
    propose: Callable[..., NativeProposal]
    evaluate: Callable[..., Any]
    measure: Callable[[Candidate, Any, BranchJob], NativeMeasurement]
    label: Callable[[Candidate], str]
    proposal_seed: Callable[[int, int], int]
    on_event: Callable[[str, Mapping[str, Any]], None] | None = None
    retention_policy: RetentionPolicy | None = None
    required_pair_metrics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "output", Path(self.output))
        object.__setattr__(
            self,
            "assemblies",
            tuple(str(name) for name in self.assemblies),
        )
        if self.retention_policy is not None and not isinstance(
            self.retention_policy, RetentionPolicy
        ):
            raise TypeError("retention_policy must be a RetentionPolicy or None")
        object.__setattr__(
            self,
            "required_pair_metrics",
            tuple(str(name) for name in self.required_pair_metrics),
        )
        if type(self.seed) is not int or not 1 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in 1..2**32-1")
        for name, value in (
            ("width", self.width),
            ("proposals_per_parent", self.proposals_per_parent),
            ("max_evaluations", self.max_evaluations),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.evaluator_alias or not self.mutator_alias:
            raise ValueError("evaluator_alias and mutator_alias must be non-empty")
        if self.evaluator_alias == self.mutator_alias:
            raise ValueError("evaluator and mutator aliases must be distinct")
        if not self.assemblies or len(set(self.assemblies)) != len(self.assemblies):
            raise ValueError("assemblies must be non-empty and unique")
        known = {occurrence.assembly for occurrence in self.translation.system.occurrences}
        unknown = set(self.assemblies) - known
        if unknown:
            raise ValueError(f"unknown assemblies: {sorted(unknown)!r}")
        if self.initial_candidate.system != self.translation.system.identity:
            raise ValueError("initial candidate belongs to another translated System")
        if not isinstance(self.data, DataStore):
            raise TypeError("data must be a design DataStore")
        from .types import make_candidate

        if make_candidate(
            self.translation.system,
            self.initial_candidate.assignments,
        ) != self.initial_candidate:
            raise ValueError("initial candidate identity does not match its state")
        for codec in REFINEMENT_REFERENCE_CODECS:
            self.data.register(codec)

    def event(self, name: str, **fields: Any) -> None:
        if self.on_event is not None:
            self.on_event(name, fields)


class _SerialFuturePool:
    """Concrete Future adapter that intentionally provides no parallelism."""

    def submit(self, worker: Callable[[BranchJob], BranchTerminal], job: BranchJob):
        future = Future()
        try:
            future.set_result(worker(job))
        except BaseException as error:
            future.set_exception(error)
        return future


class NativeRefinementOwner:
    """Serial mutable-model owner used by one generic branching control run."""

    attached = False

    def __init__(self, spec: NativeRefinementSpec) -> None:
        if not isinstance(spec, NativeRefinementSpec):
            raise TypeError("spec must be a NativeRefinementSpec")
        self.spec = spec
        self.layout = PersistenceLayout.for_output(spec.output)
        self.retention_policy = (
            spec.retention_policy
            if spec.retention_policy is not None
            else resolve_retention_policy("durable")
        )
        self.required_pair_metrics = tuple(spec.required_pair_metrics)
        self.snapshot_options = {
            "retain_legacy_projection": self.retention_policy.retain_legacy_score_projection,
            "retain_pair_matrices": self.retention_policy.retain_all_pair_matrices,
            "required_pair_metrics": self.required_pair_metrics,
        }
        self._mutator = spec.load_mutator()
        try:
            self._evaluator = spec.load_evaluator()
        except BaseException:
            close = getattr(self._mutator, "shutdown", None)
            if close is not None:
                close()
            raise
        self._shutdown = False
        self.member_blobs: dict[int, Blob] = {}
        self.proposal_count = 0
        self.duplicate_count = 0
        self.evaluations = 0
        self.controller_state = None
        self._observed_proposals: set[int] = set()
        self._protocol: Key | None = None
        self._branch_executor = BranchExecutor(
            _SerialFuturePool(),
            worker=self.execute,
        )
        register_model_owner(self)

    def _activate(self, candidate: Candidate):
        return self.spec.context.activate(
            candidate,
            translation=self.spec.translation,
            data=self.spec.data,
        )

    def _activate_score_destination(self, identifier: int | str) -> Path:
        destination = self.layout.native_refinement_root / f"evaluation_{identifier}"
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    @staticmethod
    def _member_blob(job: BranchJob) -> Blob:
        if job.parent is None or job.parent.value.codec != _MEMBER_CODEC.identity:
            raise ValueError("branch job parent is not a native refinement member")
        return job.parent.value

    @staticmethod
    def _proposal_blob(job: BranchJob) -> Blob:
        if (
            job.proposal is None
            or job.proposal.value.codec != _PROPOSAL_CODEC.identity
        ):
            raise ValueError("branch job does not carry a native refinement proposal")
        return job.proposal.value

    def _put_member(
        self,
        *,
        identifier: int,
        candidate: Candidate,
        scores: Any,
        label: str,
        generation: int,
        parent_id: int | None,
        proposal_step: int,
        measurement: NativeMeasurement,
    ) -> BranchMember:
        score_blob = snapshot_scores(scores, self.spec.data, **self.snapshot_options)
        metrics_blob = self.spec.data.put(
            _json_metric(dict(measurement.metrics)),
            _METRICS_CODEC,
        )
        record = RefinementMemberRecord(
            candidate=candidate,
            scores=score_blob,
            score=_finite_score(measurement.score),
            structure_path=str(measurement.structure_path),
            metrics=metrics_blob,
            label=label,
            generation=generation,
            parent_id=parent_id,
            proposal_step=proposal_step,
        )
        value = self.spec.data.put(record, _MEMBER_CODEC)
        member = BranchMember(
            id=identifier,
            key=label,
            value=value,
            score=record.score,
            eligible=True,
        )
        self.member_blobs[identifier] = value
        self.evaluations += 1
        return member

    def root_job(self, *, protocol: Key) -> BranchJob:
        """Build the initial evaluation job consumed by ``policy.start``."""

        if not isinstance(protocol, Key):
            raise TypeError("protocol must be a content Key")
        self._protocol = protocol
        proposal = RefinementProposalRecord(
            candidate=self.spec.initial_candidate,
            label=self.spec.label(self.spec.initial_candidate),
            generation=0,
            parent_id=-1,
            proposal_index=0,
            proposal_step=0,
            proposal_seed=self.spec.seed,
            protocol=protocol,
        )
        value = self.spec.data.put(proposal, _PROPOSAL_CODEC)
        return BranchJob(
            phase="evaluate",
            id=0,
            generation=0,
            seed=self.spec.seed,
            proposal=None,
            slot=0,
            source=value,
        )

    def _propose(self, job: BranchJob) -> BranchTerminal:
        if job.parent is None:
            raise ValueError("proposal job requires a parent member")
        parent_blob = self._member_blob(job)
        parent = self.spec.data.get(parent_blob, _MEMBER_CODEC)
        if not isinstance(parent, RefinementMemberRecord):
            raise TypeError("parent member did not decode to a refinement record")
        if parent.score != job.parent.score or parent.label != job.parent.key:
            raise ValueError("parent BranchMember does not match its owner record")
        if self.retention_policy.keep_ephemeral_inputs:
            destination = self._activate_score_destination(f"proposal_{job.id:08d}")
            scores = restore_scores(parent.scores, self.spec.data, destination)
        else:
            scores = restore_scores(
                parent.scores,
                self.spec.data,
                self.layout.dedup_structures_root,
                deduplicate_structures=True,
                sync_files=self.retention_policy.sync_worker_sidecars,
            )
        proposal_seed = self.spec.proposal_seed(self.spec.seed, job.id)
        if type(proposal_seed) is not int or not 0 <= proposal_seed <= 2**32 - 1:
            raise ValueError("proposal seed callback must return a valid uint32 seed")
        if job.seed != proposal_seed:
            raise ValueError("proposal job seed differs from the declared owner schedule")
        if self._protocol is None:
            raise RuntimeError("root_job(protocol=...) must be built before proposals")
        self.spec.event(
            "proposal_started",
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            seed=proposal_seed,
        )
        with self._activate(parent.candidate):
            try:
                proposed = self.spec.propose(
                    self._mutator,
                    parent.candidate,
                    scores,
                    seed=proposal_seed,
                    step=job.id,
                    generation=job.generation,
                    parent_id=job.parent.id,
                    proposal_index=job.slot,
                    output=self.spec.output,
                )
            except BaseException as error:
                self.spec.event(
                    "proposal_failed",
                    generation=job.generation,
                    parent_id=job.parent.id,
                    proposal_index=job.slot,
                    proposal_step=job.id,
                    seed=proposal_seed,
                    error=repr(error),
                )
                raise
        if not isinstance(proposed, NativeProposal):
            raise TypeError("propose callback must return NativeProposal")
        if proposed.candidate.system != self.spec.translation.system.identity:
            raise ValueError("propose callback returned a candidate from another System")
        record = RefinementProposalRecord(
            candidate=proposed.candidate,
            label=proposed.label,
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            proposal_seed=proposal_seed,
            protocol=self._protocol,
        )
        value = self.spec.data.put(record, _PROPOSAL_CODEC)
        self.proposal_count += 1
        self.spec.event(
            "proposal_completed",
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            sequence=proposed.label,
            seed=proposal_seed,
        )
        result = BranchProposal(
            id=job.id,
            parent_id=job.parent.id,
            key=proposed.label,
            value=value,
            valid=True,
            particle_parent_id=job.particle_parent_id,
        )
        return BranchTerminal(job=job, status="completed", value=result)

    def _evaluate(self, job: BranchJob) -> BranchTerminal:
        if job.seed != self.spec.seed:
            raise ValueError("evaluation job seed differs from the fixed prediction seed")
        proposal_blob = (
            self._proposal_blob(job)
            if job.proposal is not None
            else job.source
        )
        if (
            proposal_blob is None
            or proposal_blob.codec != _PROPOSAL_CODEC.identity
        ):
            raise ValueError("evaluation job does not carry a native proposal")
        proposal = self.spec.data.get(proposal_blob, _PROPOSAL_CODEC)
        if not isinstance(proposal, RefinementProposalRecord):
            raise TypeError("proposal did not decode to a refinement record")
        self.spec.event(
            "evaluation_started",
            evaluation_id=job.id,
            generation=proposal.generation,
            parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            proposal_index=proposal.proposal_index,
            proposal_step=proposal.proposal_step,
            sequence=proposal.label,
            seed=self.spec.seed,
        )
        with self._activate(proposal.candidate):
            try:
                scores = self.spec.evaluate(
                    self._evaluator,
                    proposal.candidate,
                    seed=self.spec.seed,
                    step=proposal.proposal_step,
                    assemblies=self.spec.assemblies,
                    output=self.spec.output,
                    proposal_id=job.id,
                )
                measurement = self.spec.measure(proposal.candidate, scores, job)
            except BaseException as error:
                self.spec.event(
                    "evaluation_failed",
                    evaluation_id=job.id,
                    generation=proposal.generation,
                    parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
                    proposal_index=proposal.proposal_index,
                    proposal_step=proposal.proposal_step,
                    sequence=proposal.label,
                    seed=self.spec.seed,
                    error=repr(error),
                )
                raise
        if not isinstance(measurement, NativeMeasurement):
            raise TypeError("measure callback must return NativeMeasurement")
        member = self._put_member(
            identifier=job.id,
            candidate=proposal.candidate,
            scores=scores,
            label=proposal.label,
            generation=proposal.generation,
            parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            proposal_step=proposal.proposal_step,
            measurement=measurement,
        )
        self.spec.event(
            "evaluation_completed",
            evaluation_id=job.id,
            generation=proposal.generation,
            parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            proposal_index=proposal.proposal_index,
            proposal_step=proposal.proposal_step,
            sequence=proposal.label,
            seed=self.spec.seed,
            score=member.score,
            structure_path=measurement.structure_path,
        )
        return BranchTerminal(job=job, status="completed", value=member)

    def execute(self, job: BranchJob) -> BranchTerminal:
        """Execute one typed branch job; inference is serialized by construction."""

        if self._shutdown:
            raise RuntimeError("native refinement owner is shut down")
        if not isinstance(job, BranchJob):
            raise TypeError("job must be a BranchJob")
        if job.phase == "propose":
            return self._propose(job)
        if job.phase == "evaluate":
            return self._evaluate(job)
        raise ValueError(f"unsupported branch phase {job.phase!r}")

    def perform(self, action: BranchAction) -> BranchEvent:
        """Serial BranchAction trial with the shared coordinator contract."""

        if not isinstance(action, BranchAction):
            raise TypeError("native refinement trial expects BranchAction")
        return self._branch_executor.perform(action)

    def checkpoint(self, state: Any, *, request: Any) -> None:
        """Observe the generic policy checkpoint without owning its transitions."""

        self.controller_state = state
        duplicates = int(getattr(state, "duplicates", self.duplicate_count))
        self.duplicate_count = duplicates
        admitted = set()
        for job in tuple(getattr(state, "queued", ())) + tuple(
            getattr(state, "pending", ())
        ):
            if job.proposal is not None:
                admitted.add(job.proposal.id)
        for terminal in getattr(state, "batch_results", ()):
            identifier = terminal.job.id
            if identifier in self._observed_proposals:
                continue
            self._observed_proposals.add(identifier)
            if terminal.status != "completed":
                self._report_proposal_terminal(terminal, "refused")
                continue
            proposal = terminal.value
            if not proposal.valid:
                self._report_proposal_terminal(terminal, "rejected")
            elif (
                proposal.id not in admitted
                and proposal.key in tuple(getattr(state, "seen", ()))
            ):
                self._report_proposal_terminal(terminal, "duplicate")

    def _report_proposal_terminal(
        self,
        terminal: BranchTerminal,
        outcome: str,
    ) -> None:
        proposal = terminal.value
        if not isinstance(proposal, BranchProposal):
            raise TypeError("proposal terminal must carry BranchProposal")
        record = self.proposal(proposal)
        self.spec.event(
            f"{outcome}_proposal",
            generation=record.generation,
            parent_id=record.parent_id,
            proposal_index=record.proposal_index,
            proposal_step=record.proposal_step,
            sequence=record.label,
            seed=record.proposal_seed,
        )

    def member(self, value: BranchMember) -> RefinementMemberRecord:
        if value.value.codec != _MEMBER_CODEC.identity:
            raise ValueError("member is not a native refinement member")
        result = self.spec.data.get(value.value, _MEMBER_CODEC)
        if not isinstance(result, RefinementMemberRecord):
            raise TypeError("member did not decode to a refinement record")
        return result

    def proposal(self, value: BranchProposal) -> RefinementProposalRecord:
        if value.value.codec != _PROPOSAL_CODEC.identity:
            raise ValueError("proposal is not a native refinement proposal")
        result = self.spec.data.get(value.value, _PROPOSAL_CODEC)
        if not isinstance(result, RefinementProposalRecord):
            raise TypeError("proposal did not decode to a refinement record")
        return result

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        first_error = None
        for owner in (self._evaluator, self._mutator):
            close = getattr(owner, "shutdown", None)
            if close is None:
                continue
            try:
                close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


@dataclass(frozen=True)
class NativeRefinementResult:
    """Policy result plus restart-safe records owned by the native boundary."""

    selected: tuple[BranchMember, ...]
    state: Any
    owner: Any

    @property
    def evaluations(self) -> int:
        if hasattr(self.state, "records"):
            return len(self.state.records)
        return self.owner.evaluations

    @property
    def proposals(self) -> int:
        if hasattr(self.state, "proposals"):
            return self.state.proposals
        return self.owner.proposal_count

    def members(self) -> tuple[RefinementMemberRecord, ...]:
        return tuple(self.owner.member(member) for member in self.selected)

    def member_items(self) -> tuple[tuple[int, RefinementMemberRecord], ...]:
        records = getattr(self.state, "records", None)
        if isinstance(records, tuple):
            return tuple(
                (member.id, self.owner.member(member))
                for member in sorted(records, key=lambda item: item.id)
            )
        return tuple(
            (
                identifier,
                self.owner.member(BranchMember(identifier, "", blob, 0.0)),
            )
            for identifier, blob in sorted(self.owner.member_blobs.items())
        )

    def all_members(self) -> tuple[RefinementMemberRecord, ...]:
        return tuple(record for _, record in self.member_items())

    def metrics(self, member: RefinementMemberRecord) -> dict[str, Any]:
        if not isinstance(member, RefinementMemberRecord):
            raise TypeError("member must be a RefinementMemberRecord")
        result = self.owner.spec.data.get(member.metrics, _METRICS_CODEC)
        if not isinstance(result, dict):
            raise TypeError("refinement metrics did not decode to a mapping")
        return result


_CODE_VERSION = "astrolabe.native-refinement-recovery/v3"
_BOOTSTRAP_WORK = "native-refinement/bootstrap/v1"
_PROPOSAL_ALIAS = "native-refinement/propose"
_PREDICTION_ALIAS = "native-refinement/predict"
_SCORING_ALIAS = "native-refinement/score"
_MEASUREMENT_ALIAS = "native-refinement/measure"


@dataclass(frozen=True)
class DurableProposalRequest:
    job: BranchJob
    protocol: Key
    output: str


@dataclass(frozen=True)
class DurablePredictionRequest:
    job: BranchJob
    protocol: Key
    output: str


@dataclass(frozen=True)
class RawPredictionReceipt:
    """The exact native result committed before any CPU measurement runs."""

    job: BranchJob
    proposal: Blob
    candidate: Candidate
    scores: Blob


@dataclass(frozen=True)
class ScoreReceipt:
    request_identity: Key
    raw_scores: Blob
    scoring_identity: Key
    measured_scores: Blob
    measurement: NativeMeasurement
    after_rng: Blob


@dataclass(frozen=True)
class DurableMeasurementRequest:
    job: BranchJob
    prediction: Blob
    protocol: Key
    output: str
    score: Blob | None = None


@dataclass(frozen=True)
class BufferedTerminal:
    """A completed inner terminal awaiting collection by a later action."""

    origin_action: Key
    position: int
    terminal: BranchTerminal
    after_rng: Blob


@dataclass(frozen=True)
class TerminalBuffer:
    """Ordered terminal delivery buffer persisted before its outer action."""

    entries: tuple[BufferedTerminal, ...] = ()
    delivery_action: Key | None = None


_BRANCH_MEMBER_RESULT_CODEC = branch_codec(BranchMember)
_BRANCH_PROPOSAL_RESULT_CODEC = branch_codec(BranchProposal)
_TERMINAL_BUFFER_CODEC = DataclassCodec(
    TerminalBuffer,
    "astrolabe.design.native-refinement.terminal-buffer/v1",
    nested_types=(
        BufferedTerminal,
        BranchTerminal,
        BranchJob,
        BranchMember,
        BranchProposal,
        Blob,
        Key,
    ),
)
_PROPOSAL_REQUEST_CODEC = DataclassCodec(
    DurableProposalRequest,
    "astrolabe.design.native-refinement.proposal-request/v1",
    nested_types=(BranchJob, BranchMember, BranchProposal, Blob, Key),
)
_PREDICTION_REQUEST_CODEC = DataclassCodec(
    DurablePredictionRequest,
    "astrolabe.design.native-refinement.prediction-request/v1",
    nested_types=(BranchJob, BranchMember, BranchProposal, Blob, Key),
)
_RAW_PREDICTION_CODEC = DataclassCodec(
    RawPredictionReceipt,
    "astrolabe.design.native-refinement.raw-prediction/v1",
    nested_types=(
        BranchJob,
        BranchMember,
        BranchProposal,
        Blob,
        Candidate,
        Assignment,
        SequenceEntity,
        Chemical,
        System,
        Key,
    ),
)
_MEASUREMENT_REQUEST_CODEC = DataclassCodec(
    DurableMeasurementRequest,
    "astrolabe.design.native-refinement.measurement-request/v1",
    nested_types=(BranchJob, BranchMember, BranchProposal, Blob, Key),
)
_SCORE_RECEIPT_CODEC = DataclassCodec(
    ScoreReceipt,
    "astrolabe.design.native-refinement.score-receipt/v1",
    nested_types=(Blob, Key, NativeMeasurement),
)
_JSON = JSONCodec()
_TERMINAL_BUFFER_NAME = "native-refinement/terminal-buffer"


def _unique_codecs(*groups):
    result = []
    seen = set()
    for group in groups:
        for codec in group:
            if codec.identity not in seen:
                seen.add(codec.identity)
                result.append(codec)
    return tuple(result)


_REFERENCE_CODECS = _unique_codecs(
    LEGACY_REFERENCE_CODECS,
    NATIVE_SCORES_REFERENCE_CODECS,
    (_MEMBER_CODEC, _PROPOSAL_CODEC, _METRICS_CODEC, _JSON),
    (
        _PROPOSAL_REQUEST_CODEC,
        _PREDICTION_REQUEST_CODEC,
        _RAW_PREDICTION_CODEC,
        _MEASUREMENT_REQUEST_CODEC,
        _SCORE_RECEIPT_CODEC,
        _BRANCH_MEMBER_RESULT_CODEC,
        _BRANCH_PROPOSAL_RESULT_CODEC,
        _TERMINAL_BUFFER_CODEC,
    ),
)


def _source_identity(value: Any) -> str:
    try:
        return inspect.getsource(value)
    except (OSError, TypeError):
        module = getattr(value, "__module__", type(value).__module__)
        qualname = getattr(value, "__qualname__", type(value).__qualname__)
        return f"{module}.{qualname}"


class _LoadedModels:
    def __init__(self, mutator: Any, evaluator: Any) -> None:
        from astrolabe.runtime.runtime_support import ResourceOwner
        self.mutator = mutator
        self.evaluator = evaluator
        self._shutdown = False
        self._cleanup = ResourceOwner()
        self._cleanup.add(evaluator, "refinement.evaluator")
        self._cleanup.add(mutator, "refinement.mutator")

    def shutdown(self) -> None:
        from astrolabe.runtime.runtime_support import cleanup_retry_allowed
        if self._shutdown:
            return
        # Each explicit shutdown may retry failed native lifecycle operations;
        # successfully closed children are never called again.
        report = self._cleanup.close(retry_failed=cleanup_retry_allowed())
        self._shutdown = report.complete
        if report.failed:
            raise report.failed[0].error
        if not report.complete:
            raise RuntimeError("Refinement model cleanup is still in progress")


class DurableNativeRefinementOwner:
    """A restartable serial owner with independent native-stage receipts."""

    request_type = BranchAction
    result_type = BranchEvent

    def __init__(
        self,
        spec: NativeRefinementSpec,
        runtime: Runtime,
        *,
        protocol: Key,
        retention_policy: RetentionPolicy | None = None,
        required_pair_metrics: tuple[str, ...] | None = None,
    ) -> None:
        if not isinstance(spec, NativeRefinementSpec):
            raise TypeError("spec must be a NativeRefinementSpec")
        if not isinstance(runtime, Runtime):
            raise TypeError("runtime must be an astrolabe.design.Runtime")
        if runtime.root is None and runtime.retention_mode != "normal":
            raise ValueError("recoverable native refinement requires a rooted Runtime")
        if runtime.data is not spec.data:
            raise ValueError("Runtime.data must be the exact DataStore owned by spec.data")
        if not isinstance(protocol, Key):
            raise TypeError("protocol must be a content Key")
        if retention_policy is not None and not isinstance(retention_policy, RetentionPolicy):
            raise TypeError("retention_policy must be a RetentionPolicy or None")

        self.spec = spec
        self.runtime = runtime
        from .branch_checkpoint import BranchCheckpointStore
        from .control_journal import _CHECKPOINT
        checkpoint = runtime.load("control/state", _CHECKPOINT)
        self.control_store = BranchCheckpointStore(spec.data)
        if checkpoint is not None and checkpoint.state.codec != self.control_store.codec.identity:
            # Preserve the issued request identity when reopening legacy runs.
            self.control_store = spec.data
        self.data = spec.data
        self.protocol = protocol
        self.layout = PersistenceLayout.for_output(spec.output)
        self.retention_policy = (
            retention_policy
            if retention_policy is not None
            else spec.retention_policy
            if spec.retention_policy is not None
            else resolve_retention_policy("durable")
        )
        self.required_pair_metrics = tuple(
            spec.required_pair_metrics if required_pair_metrics is None else required_pair_metrics
        )
        self.snapshot_options = {
            "retain_legacy_projection": self.retention_policy.retain_legacy_score_projection,
            "retain_pair_matrices": self.retention_policy.retain_all_pair_matrices,
            "required_pair_metrics": self.required_pair_metrics,
        }
        self.controller_state = None
        self.member_blobs: dict[int, Blob] = {}
        self._observed_proposals: set[int] = set()
        self._state = None
        self._request = None
        self._shutdown = False
        self._partial_cleanup = None

        model_sources = tuple(
            _source_identity(callback)
            for callback in (
                spec.load_mutator,
                spec.load_evaluator,
                spec.propose,
                getattr(spec.propose, "continuation", None),
                spec.evaluate,
                spec.measure,
            )
        )
        self.model_identity = key_for(
            (
                _CODE_VERSION,
                protocol,
                spec.mutator_alias,
                spec.evaluator_alias,
                spec.output.as_posix(),
                spec.translation.system.identity,
                spec.initial_candidate.identity,
                model_sources,
            )
        )
        self.models = LazyNativeOwner(
            self._load_models,
            self.data,
            self.model_identity,
            alias="native-refinement/models",
        )
        self.initialization = self.models.initialization
        self.initialization_request = self.models.initialization_request

        common = dict(
            version=_CODE_VERSION,
            model_identity=self.model_identity,
            reference_codecs=_REFERENCE_CODECS,
        )
        self.proposal_operation = operation(
            _PROPOSAL_ALIAS,
            DurableProposalRequest,
            BranchProposal,
            self._propose,
            request_codec=_PROPOSAL_REQUEST_CODEC,
            result_codec=_BRANCH_PROPOSAL_RESULT_CODEC,
            paid_boundary="propose",
            reconciler=self._reconcile_rejection,
            **common,
        )
        self.proposal_operation._invoke_continuation = self._propose_continuation
        self.prediction_operation = operation(
            _PREDICTION_ALIAS,
            DurablePredictionRequest,
            RawPredictionReceipt,
            self._predict,
            request_codec=_PREDICTION_REQUEST_CODEC,
            result_codec=_RAW_PREDICTION_CODEC,
            paid_boundary="predict",
            terminal_errors=(ConfirmedMemberFailure,),
            **common,
        )
        self.measurement_operation = operation(
            _MEASUREMENT_ALIAS,
            DurableMeasurementRequest,
            BranchMember,
            self._measure,
            request_codec=_MEASUREMENT_REQUEST_CODEC,
            result_codec=_BRANCH_MEMBER_RESULT_CODEC,
            paid_boundary="measure",
            reconciler=self._reconcile_member,
            **common,
        )
        self.scoring_operation = operation(
            _SCORING_ALIAS,
            DurableMeasurementRequest,
            ScoreReceipt,
            self._score,
            request_codec=_MEASUREMENT_REQUEST_CODEC,
            result_codec=_SCORE_RECEIPT_CODEC,
            paid_boundary="score",
            **common,
        )
        self.operations = (
            self.initialization,
            self.proposal_operation,
            self.prediction_operation,
            self.scoring_operation,
            self.measurement_operation,
        )
        self.identity = key_for(
            (
                _CODE_VERSION,
                inspect.getsource(type(self)),
                inspect.getsource(_LoadedModels),
                inspect.getsource(LazyNativeOwner),
                inspect.getsource(DurableProposalRequest),
                inspect.getsource(DurablePredictionRequest),
                inspect.getsource(RawPredictionReceipt),
                inspect.getsource(DurableMeasurementRequest),
                self.model_identity,
                self.spec.seed,
                self.spec.width,
                self.spec.proposals_per_parent,
                self.spec.max_evaluations,
                tuple(item.descriptor.identity for item in self.operations),
            )
        )
        self.requirements = tuple(
            Requirement(item.descriptor.alias, INVOKE, "required")
            for item in self.operations
        )
        self.attach()

    def _load_models(self):
        mutator = self.spec.load_mutator()
        try:
            evaluator = self.spec.load_evaluator()
        except BaseException as error:
            from astrolabe.runtime.runtime_support import ResourceOwner
            self._partial_cleanup = ResourceOwner()
            self._partial_cleanup.add(mutator, "partial-refinement.mutator")
            report = self._partial_cleanup.close()
            if not report.complete:
                error.cleanup_report = report
                error.cleanup_owner = self
                error.add_note("Partial refinement model cleanup is unresolved")
            raise
        return _LoadedModels(mutator, evaluator)

    def attach(self) -> None:
        """Attach this owner's typed operations to the caller's Runtime."""

        for component in self.operations:
            existing = self.runtime.operations.get(component.descriptor.alias)
            if existing is not None and (
                existing.descriptor.identity != component.descriptor.identity
            ):
                raise ContractConflict(
                    f"Runtime operation {component.descriptor.alias!r} belongs "
                    "to another scientific implementation"
                )
            self.runtime.operations[component.descriptor.alias] = component
            self.runtime.data.register(component.descriptor.request_codec)
            self.runtime.data.register(component.descriptor.result_codec)
            for codec in component.reference_codecs:
                self.runtime.data.register(codec)
        self.data.register(_JSON)

    def bootstrap(self) -> None:
        """Load models once under a work ID independent of branch transitions."""

        register_model_owner(self)
        self.runtime.preflight(self.requirements)
        history = History(key_for(()), ())
        with self.runtime.bind(_BOOTSTRAP_WORK, history):
            self.runtime.call(
                "models/initialize",
                self.initialization,
                self.initialization_request,
            )
        register_model_owner(self)

    @property
    def ready(self) -> bool:
        return self.models.ready

    def root_job(self, *, protocol: Key) -> BranchJob:
        if protocol != self.protocol:
            raise ValueError("root protocol differs from the durable owner contract")
        proposal = RefinementProposalRecord(
            candidate=self.spec.initial_candidate,
            label=self.spec.label(self.spec.initial_candidate),
            generation=0,
            parent_id=-1,
            proposal_index=0,
            proposal_step=0,
            proposal_seed=self.spec.seed,
            protocol=protocol,
        )
        value = self.data.put(proposal, _PROPOSAL_CODEC)
        return BranchJob(
            phase="evaluate",
            id=0,
            generation=0,
            seed=self.spec.seed,
            proposal=None,
            slot=0,
            source=value,
        )

    @staticmethod
    def _proposal_blob(job: BranchJob) -> Blob:
        value = job.proposal.value if job.proposal is not None else job.source
        if value is None or value.codec != _PROPOSAL_CODEC.identity:
            raise ValueError("branch job does not carry a refinement proposal record")
        return value

    def _proposal_record(self, job: BranchJob) -> RefinementProposalRecord:
        proposal = self.data.get(self._proposal_blob(job), _PROPOSAL_CODEC)
        if not isinstance(proposal, RefinementProposalRecord):
            raise TypeError("proposal blob did not decode to a refinement proposal")
        return proposal

    def _member_record(self, job: BranchJob) -> RefinementMemberRecord:
        if job.parent is None or job.parent.value.codec != _MEMBER_CODEC.identity:
            raise ValueError("branch job parent is not a refinement member")
        member = self.data.get(job.parent.value, _MEMBER_CODEC)
        if not isinstance(member, RefinementMemberRecord):
            raise TypeError("member blob did not decode to a refinement member")
        if member.score != job.parent.score or member.label != job.parent.key:
            raise ValueError("parent BranchMember does not match its owner record")
        return member

    def _activate(self, candidate: Candidate):
        return self.spec.context.activate(
            candidate,
            translation=self.spec.translation,
            data=self.data,
        )

    def _score_destination(self, job: BranchJob, stage: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{job.phase}_{job.id}")
        destination = self.layout.native_refinement_root / f"{stage}_{safe}"
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    def _restore_scores(self, blob: Blob, job: BranchJob, stage: str):
        if self.retention_policy.keep_ephemeral_inputs:
            return restore_scores(blob, self.data, self._score_destination(job, stage))
        return restore_scores(
            blob,
            self.data,
            self.layout.dedup_structures_root,
            deduplicate_structures=True,
            sync_files=self.retention_policy.sync_worker_sidecars,
        )

    def _propose(self, request: DurableProposalRequest) -> BranchProposal:
        from .continuation import complete
        return complete(self._propose_continuation(request))

    def _propose_continuation(self, request: DurableProposalRequest):
        from astrolabe.profiling import span
        with span("mutate.propose", proposal_id=request.job.id,
                  generation=request.job.generation, parent_id=None if request.job.parent is None else request.job.parent.id,
                  slot=request.job.slot, seed=request.job.seed):
            return (yield from self._propose_steps(request))

    def _propose_steps(self, request: DurableProposalRequest):
        if request.protocol != self.protocol:
            raise ValueError("proposal request protocol differs from the owner contract")
        job = request.job
        if job.phase != "propose" or job.parent is None:
            raise ValueError("proposal operation requires a proposal job with a parent")
        parent = self._member_record(job)
        proposal_seed = self.spec.proposal_seed(self.spec.seed, job.id)
        if type(proposal_seed) is not int or not 0 <= proposal_seed <= 2**32 - 1:
            raise ValueError("proposal seed callback must return a valid uint32 seed")
        if job.seed != proposal_seed:
            raise ValueError("proposal job seed differs from the declared owner schedule")

        self.spec.event(
            "proposal_started",
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            seed=proposal_seed,
        )
        scores = self._restore_scores(parent.scores, job, "proposal-input")
        loaded = self.models.get()
        try:
            arguments = dict(
                seed=proposal_seed, step=job.id, generation=job.generation,
                parent_id=job.parent.id, proposal_index=job.slot,
                output=Path(request.output),
            )
            continuation = getattr(self.spec.propose, "continuation", None)
            if continuation is None:
                with self._activate(parent.candidate):
                    proposed = self.spec.propose(
                        loaded.mutator, parent.candidate, scores, **arguments,
                    )
            else:
                from .continuation import activated
                proposed = yield from activated(
                    continuation(loaded.mutator, parent.candidate, scores, **arguments),
                    lambda: self._activate(parent.candidate), self.spec.context,
                )
        except ProposalInfeasible as error:
            if outcome_is_unknown(error):
                raise
            return self._reject_proposal(request, error.reason)
        except BaseException as error:
            self.spec.event(
                "proposal_failed",
                generation=job.generation,
                parent_id=job.parent.id,
                proposal_index=job.slot,
                proposal_step=job.id,
                seed=proposal_seed,
                error=repr(error),
            )
            raise
        if not isinstance(proposed, NativeProposal):
            raise TypeError("propose callback must return NativeProposal")
        if proposed.candidate.system != self.spec.translation.system.identity:
            raise ValueError("propose callback returned a candidate from another System")
        record = RefinementProposalRecord(
            candidate=proposed.candidate,
            label=proposed.label,
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            proposal_seed=proposal_seed,
            protocol=self.protocol,
        )
        value = self.data.put(record, _PROPOSAL_CODEC)
        self.spec.event(
            "proposal_completed",
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            sequence=proposed.label,
            seed=proposal_seed,
        )
        return BranchProposal(
            id=job.id,
            parent_id=job.parent.id,
            key=proposed.label,
            value=value,
            valid=True,
            particle_parent_id=job.particle_parent_id,
        )

    def _reject_proposal(self, request: DurableProposalRequest, reason: str) -> BranchProposal:
        """Commit a rejected outcome, with no invented child or model result."""
        if reason not in PROPOSAL_INFEASIBILITY_REASONS:
            raise ValueError("Unsupported proposal rejection reason")
        job = request.job
        parent = self._member_record(job)
        record = RefinementProposalRecord(
            candidate=parent.candidate,
            label=parent.label,
            generation=job.generation,
            parent_id=job.parent.id,
            proposal_index=job.slot,
            proposal_step=job.id,
            proposal_seed=job.seed,
            protocol=self.protocol,
        )
        proposal = BranchProposal(
            job.id, job.parent.id, parent.label,
            self.data.put(record, _PROPOSAL_CODEC),
            valid=False, reasons=(reason,),
            particle_parent_id=job.particle_parent_id,
        )
        # A rejection is a completed operation, never a successful candidate.
        # Its receipt also closes the validate-before-result-commit window.
        slot = key_for((self._job_work_id(job),
                        f"native-refinement/propose/{job.id}/proposal")).digest
        row = self.runtime._read("attempt", slot)
        if row is None or row["status"] != "issued":
            raise ContractConflict("Rejection must belong to an issued proposal")
        before = Blob(Key(row["before"]["identity"]), row["before"]["codec"])
        result = self.data.put(proposal, _BRANCH_PROPOSAL_RESULT_CODEC)
        rng = self.data.put(RNGReceipt(before, self.runtime._capture_rng(),
                                       self.runtime.scientific_contract), design_codec)
        self.runtime.save("native-refinement/rejection/" + slot, {
            "binding": row["binding"], "request": row["request"],
            "result": result, "rng": rng, "reason": reason,
        })
        return proposal

    def _reconcile_rejection(self, attempt: str, row: dict, data) -> Reconciliation:
        """Only owner-created, request-bound rejection receipts can resolve unknown."""
        receipt = self.runtime.load("native-refinement/rejection/" + attempt)
        if receipt is None:
            return Reconciliation(attempt, "unknown", data.put({
                "binding": row["binding"], "reason": "no owner rejection receipt",
            }, _JSON))
        if (receipt["binding"] != row["binding"]
                or receipt["request"] != row["request"]):
            raise ContractConflict("Rejection receipt belongs to another proposal")
        request_ref = Blob(Key(row["request"]["identity"]), row["request"]["codec"])
        request = data.get(request_ref, _PROPOSAL_REQUEST_CODEC)
        proposal = data.get(receipt["result"], _BRANCH_PROPOSAL_RESULT_CODEC)
        if (request.protocol != self.protocol or proposal.valid
                or proposal.id != request.job.id
                or proposal.parent_id != request.job.parent.id
                or receipt["reason"] not in PROPOSAL_INFEASIBILITY_REASONS
                or proposal.reasons != (receipt["reason"],)):
            raise ContractConflict("Rejection terminal does not match the issued job")
        proof = data.put({
            "binding": row["binding"],
            "result": {"identity": receipt["result"].identity.digest,
                       "codec": receipt["result"].codec},
            "rng": {"identity": receipt["rng"].identity.digest,
                    "codec": receipt["rng"].codec},
            "outcome": "proposal_rejected", "reasons": list(proposal.reasons),
        }, _JSON)
        return Reconciliation(attempt, "completed", proof)

    def _predict(self, request: DurablePredictionRequest) -> RawPredictionReceipt:
        if request.protocol != self.protocol:
            raise ValueError("prediction request protocol differs from the owner contract")
        job = request.job
        if job.phase != "evaluate" or job.seed != self.spec.seed:
            raise ValueError("prediction operation requires the fixed evaluation seed")
        proposal_blob = self._proposal_blob(job)
        proposal = self._proposal_record(job)
        self.spec.event(
            "evaluation_started",
            evaluation_id=job.id,
            generation=proposal.generation,
            parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            proposal_index=proposal.proposal_index,
            proposal_step=proposal.proposal_step,
            sequence=proposal.label,
            seed=self.spec.seed,
        )
        loaded = self.models.get()
        try:
            from astrolabe.runtime.evaluator_journal import executing
            with executing(self.spec.output, job.identity, job.id, "local"), self._activate(proposal.candidate):
                scores = self.spec.evaluate(
                    loaded.evaluator,
                    proposal.candidate,
                    seed=self.spec.seed,
                    step=proposal.proposal_step,
                    assemblies=self.spec.assemblies,
                    output=Path(request.output),
                    proposal_id=job.id,
                )
                if type(scores) is not Scores:
                    raise TypeError("native evaluator must return Scores unchanged")
                scores_blob = snapshot_scores(scores, self.data, **self.snapshot_options)
                if self.runtime.root is not None:
                    self.data.persist((scores_blob,))
        except BaseException as error:
            self.spec.event(
                "evaluation_failed",
                evaluation_id=job.id,
                generation=proposal.generation,
                parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
                proposal_index=proposal.proposal_index,
                proposal_step=proposal.proposal_step,
                sequence=proposal.label,
                seed=self.spec.seed,
                stage="prediction",
                error=repr(error),
            )
            raise
        return RawPredictionReceipt(
            job=job,
            proposal=proposal_blob,
            candidate=proposal.candidate,
            scores=scores_blob,
        )

    def _scoring_identity(self, request: DurableMeasurementRequest) -> Key:
        return key_for((request.job, request.prediction, request.protocol, request.output))

    def _score(self, request: DurableMeasurementRequest) -> ScoreReceipt:
        """Measure a private restored raw result, without committing a member."""
        if request.protocol != self.protocol or request.score is not None:
            raise ContractConflict("Score request differs from its prediction contract")
        prediction = self.data.get(request.prediction, _RAW_PREDICTION_CODEC)
        if prediction.job != request.job:
            raise ContractConflict("Score request belongs to another prediction job")
        proposal = self.data.get(prediction.proposal, _PROPOSAL_CODEC)
        scores = self._restore_scores(
            prediction.scores, request.job, "measurement-input",
        )
        self.models.get()
        try:
            with self._activate(prediction.candidate):
                measurement = self.spec.measure(prediction.candidate, scores, request.job)
            if not isinstance(measurement, NativeMeasurement):
                raise TypeError("measure callback must return NativeMeasurement")
            measurement = NativeMeasurement(
                score=_finite_score(measurement.score),
                metrics=_json_metric(dict(measurement.metrics)),
                structure_path=str(measurement.structure_path),
            )
            measured_scores = snapshot_scores(scores, self.data, **self.snapshot_options)
            after_rng = self.runtime._capture_rng()
            if self.runtime.root is not None:
                self.data.persist((measured_scores, after_rng))
            return ScoreReceipt(
                self._scoring_identity(request), prediction.scores, self.protocol,
                measured_scores, measurement, after_rng,
            )
        except BaseException as error:
            self.spec.event(
                "evaluation_failed", evaluation_id=request.job.id,
                generation=proposal.generation,
                parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
                proposal_index=proposal.proposal_index,
                proposal_step=proposal.proposal_step, sequence=proposal.label,
                seed=self.spec.seed, stage="measurement", error=repr(error),
            )
            raise

    def _measure(self, request: DurableMeasurementRequest) -> BranchMember:
        if request.protocol != self.protocol:
            raise ValueError("measurement request protocol differs from the owner contract")
        prediction = self.data.get(request.prediction, _RAW_PREDICTION_CODEC)
        if not isinstance(prediction, RawPredictionReceipt):
            raise TypeError("prediction blob did not decode to a raw prediction receipt")
        if prediction.job != request.job:
            raise ValueError("measurement request belongs to another prediction job")
        proposal = self.data.get(prediction.proposal, _PROPOSAL_CODEC)
        if not isinstance(proposal, RefinementProposalRecord):
            raise TypeError("raw prediction proposal did not decode")
        try:
            if request.score is not None:
                receipt = self.data.get(request.score, _SCORE_RECEIPT_CODEC)
                if (receipt.scoring_identity != self.protocol
                        or receipt.raw_scores != prediction.scores
                        or receipt.request_identity != self._scoring_identity(request)):
                    raise ContractConflict("Score receipt differs from its prediction contract")
                measurement = receipt.measurement
                measured_scores_blob = receipt.measured_scores
                self.runtime._restore_rng(receipt.after_rng)
            else:
                receipt = self._score(request)
                measurement, measured_scores_blob = receipt.measurement, receipt.measured_scores
            if not isinstance(measurement, NativeMeasurement):
                raise TypeError("measure callback must return NativeMeasurement")
        except BaseException as error:
            self.spec.event(
                "evaluation_failed",
                evaluation_id=request.job.id,
                generation=proposal.generation,
                parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
                proposal_index=proposal.proposal_index,
                proposal_step=proposal.proposal_step,
                sequence=proposal.label,
                seed=self.spec.seed,
                stage="measurement",
                error=repr(error),
            )
            raise

        metrics_blob = self.data.put(
            _json_metric(dict(measurement.metrics)),
            _METRICS_CODEC,
        )
        if self.runtime.root is not None:
            self.data.persist((measured_scores_blob,))
        record = RefinementMemberRecord(
            candidate=prediction.candidate,
            scores=measured_scores_blob,
            score=_finite_score(measurement.score),
            structure_path=str(measurement.structure_path),
            metrics=metrics_blob,
            label=proposal.label,
            generation=proposal.generation,
            parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            proposal_step=proposal.proposal_step,
        )
        value = self.data.put(record, _MEMBER_CODEC)
        member = BranchMember(
            id=request.job.id,
            key=proposal.label,
            value=value,
            score=record.score,
            eligible=True,
        )
        if request.score is not None:
            self._record_member_checkpoint(request, member, receipt)
        self.spec.event(
            "evaluation_completed",
            evaluation_id=request.job.id,
            generation=proposal.generation,
            parent_id=record.parent_id,
            proposal_index=proposal.proposal_index,
            proposal_step=proposal.proposal_step,
            sequence=proposal.label,
            seed=self.spec.seed,
            score=member.score,
            structure_path=record.structure_path,
        )
        return member

    def _record_member_checkpoint(self, request, member, score):
        """Publish a bound member and RNG before reporting the evaluation complete."""
        job = request.job
        slot = key_for((self._job_work_id(job),
                        f"native-refinement/{job.phase}/{job.id}/measurement")).digest
        row = self.runtime._read("attempt", slot)
        if row is None or row["status"] != "issued":
            raise ContractConflict("Member checkpoint requires its issued measurement")
        before = Blob(Key(row["before"]["identity"]), row["before"]["codec"])
        result = self.data.put(member, _BRANCH_MEMBER_RESULT_CODEC)
        rng = self.data.put(RNGReceipt(before, score.after_rng,
                                      self.runtime.scientific_contract), design_codec)
        self.runtime.save("native-refinement/member/" + slot, {
            "binding": row["binding"], "request": row["request"],
            "score": request.score, "result": result, "rng": rng,
        })

    def _reconcile_member(self, attempt, row, data):
        checkpoint = self.runtime.load("native-refinement/member/" + attempt)
        if checkpoint is None:
            proof = data.put({"binding": row["binding"], "reason": "no owner member checkpoint"}, _JSON)
            return Reconciliation(attempt, "unknown", proof)
        if checkpoint["binding"] != row["binding"] or checkpoint["request"] != row["request"]:
            raise ContractConflict("Member checkpoint belongs to another measurement")
        request_ref = Blob(Key(row["request"]["identity"]), row["request"]["codec"])
        request = data.get(request_ref, _MEASUREMENT_REQUEST_CODEC)
        if request.protocol != self.protocol or request.score is None or checkpoint["score"] != request.score:
            raise ContractConflict("Member checkpoint has a different score contract")
        raw = data.get(request.prediction, _RAW_PREDICTION_CODEC)
        score = data.get(request.score, _SCORE_RECEIPT_CODEC)
        member = data.get(checkpoint["result"], _BRANCH_MEMBER_RESULT_CODEC)
        record = data.get(member.value, _MEMBER_CODEC)
        rng = data.get(checkpoint["rng"], design_codec)
        if (raw.job != request.job or score.scoring_identity != self.protocol
                or score.raw_scores != raw.scores or score.request_identity != self._scoring_identity(request)
                or member.id != request.job.id or member.score != score.measurement.score
                or record.candidate != raw.candidate or record.scores != score.measured_scores
                or record.structure_path != score.measurement.structure_path or rng.after != score.after_rng):
            raise ContractConflict("Member checkpoint disagrees with its original prediction, score or RNG receipt")
        paths = score.measurement.metrics.get("structure_paths") or {"member": record.structure_path}
        if any(not Path(path).is_file() for path in paths.values()):
            raise ContractConflict("A checkpoint coordinate is no longer present")
        proof = data.put({
            "binding": row["binding"],
            "result": {"identity": checkpoint["result"].identity.digest, "codec": checkpoint["result"].codec},
            "rng": {"identity": checkpoint["rng"].identity.digest, "codec": checkpoint["rng"].codec},
        }, _JSON)
        return Reconciliation(attempt, "completed", proof)

    @staticmethod
    def _job_key(job: BranchJob) -> tuple[str, int]:
        return job.phase, job.id

    @staticmethod
    def _job_work_id(job: BranchJob) -> str:
        return f"native-refinement/job/{job.identity}"

    def _outstanding_jobs(self, request: BranchAction) -> tuple[BranchJob, ...]:
        values = {}
        for job in (
            *request.jobs,
            *request.state.batch,
            *request.state.pending,
        ):
            values[job.identity] = job
        return tuple(values.values())

    def _action_identity(self, request: BranchAction) -> Key:
        return key_for(
            (
                "astrolabe.native-refinement.action/v1",
                self.protocol,
                request,
            )
        )

    def _load_terminal_buffer(self) -> TerminalBuffer:
        value = self.runtime.load(
            _TERMINAL_BUFFER_NAME,
            _TERMINAL_BUFFER_CODEC,
        )
        if value is None:
            return TerminalBuffer()
        if not isinstance(value, TerminalBuffer):
            raise TypeError("native refinement terminal buffer has the wrong type")
        return value

    def _save_terminal_buffer(
        self,
        entries: tuple[BufferedTerminal, ...],
        *,
        delivery_action: Key | None = None,
    ) -> None:
        self.runtime.save(
            _TERMINAL_BUFFER_NAME,
            TerminalBuffer(entries, delivery_action),
            _TERMINAL_BUFFER_CODEC,
        )

    def _restore_entry_rng(
        self,
        entries: tuple[BufferedTerminal, ...],
    ) -> None:
        for entry in entries:
            self.runtime._restore_rng(entry.after_rng)

    def _restore_same_origin_rng(
        self,
        action: Key,
        entries: tuple[BufferedTerminal, ...],
    ) -> tuple[BufferedTerminal, ...]:
        selected = tuple(entry for entry in entries if entry.origin_action == action)
        if not selected:
            return ()
        if entries[-len(selected) :] != selected:
            raise ContractConflict(
                "A reentered action's buffered terminals are not a suffix"
            )
        previous = -1
        for entry in selected:
            if entry.position <= previous:
                raise ContractConflict(
                    "A reentered action's terminals are not in execution order"
                )
            previous = entry.position
        self._restore_entry_rng(selected)
        return selected

    def _rounds_for(self, job: BranchJob):
        base = f"native-refinement/{job.phase}/{job.id}"
        if job.phase == "propose":
            return ((base + "/proposal", self.proposal_operation),)
        return (
            (base + "/prediction", self.prediction_operation),
            (base + "/score", self.scoring_operation),
            (base + "/measurement", self.measurement_operation),
        )

    def _terminal(self, job: BranchJob) -> BranchTerminal:
        base = f"native-refinement/{job.phase}/{job.id}"
        if job.phase == "propose":
            proposal = self.runtime.call(
                base + "/proposal",
                self.proposal_operation,
                DurableProposalRequest(job, self.protocol, self.spec.output.as_posix()),
                work_id=self._job_work_id(job),
            )
            return BranchTerminal(job, "completed", proposal)
        prediction = self.runtime.call(
            base + "/prediction",
            self.prediction_operation,
            DurablePredictionRequest(job, self.protocol, self.spec.output.as_posix()),
            work_id=self._job_work_id(job),
        )
        prediction_ref = self.data.put(prediction, _RAW_PREDICTION_CODEC)
        score = self.runtime.call(
            base + "/score",
            self.scoring_operation,
            DurableMeasurementRequest(
                job, prediction_ref, self.protocol, self.spec.output.as_posix(),
            ),
            work_id=self._job_work_id(job),
        )
        score_ref = self.data.put(score, _SCORE_RECEIPT_CODEC)
        member = self.runtime.call(
            base + "/measurement",
            self.measurement_operation,
            DurableMeasurementRequest(
                job,
                prediction_ref,
                self.protocol,
                self.spec.output.as_posix(),
                score_ref,
            ),
            work_id=self._job_work_id(job),
        )
        return BranchTerminal(job, "completed", member)

    def perform(self, request: BranchAction) -> BranchEvent:
        if type(request) is not BranchAction:
            raise TypeError("durable native refinement expects BranchAction")
        if request.wait not in ("any", "all", "none"):
            raise ValueError(f"unsupported wait mode {request.wait!r}")
        register_model_owner(self)
        self._state, self._request = request.state, request
        action = self._action_identity(request)
        buffer = self._load_terminal_buffer()
        if buffer.delivery_action is not None:
            if buffer.delivery_action == action:
                self._restore_entry_rng(buffer.entries)
                return BranchEvent(
                    tuple(entry.terminal for entry in buffer.entries)
                )
            # The delivering action completed before a different action started.
            # Its RNG is already represented by the caller's later checkpoint.
            self._save_terminal_buffer(())

        buffered = () if buffer.delivery_action is not None else buffer.entries
        self._restore_same_origin_rng(action, buffered)

        jobs = tuple(sorted(self._outstanding_jobs(request), key=self._job_key))
        positions = {job.identity: index for index, job in enumerate(jobs)}
        entries = list(buffered)
        unknown_buffered = {
            entry.terminal.job.identity for entry in entries
        } - set(positions)
        if unknown_buffered:
            raise ContractConflict(
                "Buffered native terminals are no longer outstanding: "
                f"{sorted(unknown_buffered)!r}"
            )
        completed = {entry.terminal.job.identity for entry in entries}
        for job in jobs:
            if job.identity in completed:
                continue
            if job.identity not in positions:
                raise ContractConflict(
                    f"Buffered native job {job.identity!r} is not outstanding"
                )
            entries.append(
                BufferedTerminal(
                    origin_action=action,
                    position=positions[job.identity],
                    terminal=self._terminal(job),
                    after_rng=self.runtime._capture_rng(),
                )
            )
            completed.add(job.identity)
            self._save_terminal_buffer(tuple(entries))

        if request.wait == "none" or not entries:
            if request.wait == "none":
                self._save_terminal_buffer(tuple(entries))
            return BranchEvent(())
        terminals = tuple(entry.terminal for entry in entries)
        self._save_terminal_buffer(entries, delivery_action=action)
        return BranchEvent(terminals)

    def recover(self, request: BranchAction):
        """Permit reentry only when every inner paid call is definitely free."""

        if type(request) is not BranchAction:
            raise TypeError("durable native refinement recovery expects BranchAction")
        expected = {}
        for job in self._outstanding_jobs(request):
            for named_round, component in self._rounds_for(job):
                expected[named_round] = component
        for attempt in self.runtime.attempts():
            component = expected.get(attempt.key.named_round)
            if component is None:
                continue
            if attempt.status in ("issued", "unknown"):
                if component in (self.proposal_operation, self.measurement_operation):
                    terminal = self.runtime.reconcile(attempt.identity)
                    if terminal.status == "completed":
                        if component is self.measurement_operation:
                            self.spec.event("measurement_reconciled", attempt=attempt.identity,
                                            operation=attempt.key.named_round)
                        continue
                raise OutcomeUnknown(attempt.identity)
            if attempt.status == "completed":
                if attempt.result is None or attempt.rng is None:
                    raise ContractConflict(
                        f"Completed native refinement receipt {attempt.identity} is incomplete"
                    )
                self.data.get(attempt.result, component.descriptor.result_codec)
                if attempt.rng.protocol != self.runtime.scientific_contract:
                    raise ContractConflict(
                        f"Native refinement receipt {attempt.identity} has another RNG contract"
                    )
                self.data.get(attempt.rng.after, design_codec)
            elif attempt.status == "failed":
                # Reentry raises Runtime's recorded failure without invoking the
                # failed callback again.
                continue
            elif attempt.status not in ("reserved",):
                raise ContractConflict(
                    f"Unknown native refinement receipt state {attempt.status!r}"
                )
        self._state, self._request = request.state, request
        return None

    def checkpoint(self, state: Any, *, request: Any, report: bool = True) -> None:
        self.controller_state = state
        self._state, self._request = state, request
        if not report:
            self._rehydrate_observed_proposals(state)
            return
        admitted = {
            job.proposal.id
            for job in (
                *tuple(getattr(state, "queued", ())),
                *tuple(getattr(state, "pending", ())),
            )
            if job.proposal is not None
        }
        for terminal in tuple(getattr(state, "batch_results", ())):
            if terminal.job.phase != "propose":
                continue
            identifier = terminal.job.id
            if identifier in self._observed_proposals:
                continue
            self._observed_proposals.add(identifier)
            if terminal.status != "completed":
                self._report_proposal_terminal(terminal, "refused")
                continue
            proposal = terminal.value
            if not proposal.valid:
                self._report_proposal_terminal(terminal, "rejected")
            elif (
                proposal.id not in admitted
                and proposal.key in tuple(getattr(state, "seen", ()))
            ):
                self._report_proposal_terminal(terminal, "duplicate")

    def _rehydrate_observed_proposals(self, state: Any) -> None:
        """Mark checkpointed proposal outcomes as already reported."""

        self._observed_proposals.update(
            terminal.job.id
            for terminal in tuple(getattr(state, "batch_results", ()))
            if terminal.job.phase == "propose"
        )

    def _report_proposal_terminal(
        self,
        terminal: BranchTerminal,
        outcome: str,
    ) -> None:
        proposal = terminal.value
        if not isinstance(proposal, BranchProposal):
            raise TypeError("proposal terminal must carry BranchProposal")
        record = self.proposal(proposal)
        self.spec.event(
            f"{outcome}_proposal",
            generation=record.generation,
            parent_id=record.parent_id,
            proposal_index=record.proposal_index,
            proposal_step=record.proposal_step,
            sequence=record.label,
            seed=record.proposal_seed,
        )

    def member(self, value: BranchMember) -> RefinementMemberRecord:
        if value.value.codec != _MEMBER_CODEC.identity:
            raise ValueError("member is not a native refinement member")
        record = self.data.get(value.value, _MEMBER_CODEC)
        if not isinstance(record, RefinementMemberRecord):
            raise TypeError("member did not decode to a refinement record")
        return record

    def proposal(self, value: BranchProposal) -> RefinementProposalRecord:
        if value.value.codec != _PROPOSAL_CODEC.identity:
            raise ValueError("proposal is not a native refinement proposal")
        record = self.data.get(value.value, _PROPOSAL_CODEC)
        if not isinstance(record, RefinementProposalRecord):
            raise TypeError("proposal did not decode to a refinement record")
        return record

    def metrics(self, member: RefinementMemberRecord) -> dict[str, Any]:
        result = self.data.get(member.metrics, _METRICS_CODEC)
        if not isinstance(result, dict):
            raise TypeError("refinement metrics did not decode to a mapping")
        return result

    def shutdown(self) -> None:
        from astrolabe.runtime.runtime_support import cleanup_retry_allowed
        if self._shutdown:
            return
        self.models.shutdown()
        partial = getattr(self, "_partial_cleanup", None)
        if partial is not None:
            report = partial.close(retry_failed=cleanup_retry_allowed())
            if report.failed:
                raise report.failed[0].error
            if not report.complete:
                raise RuntimeError("Partial refinement cleanup is still in progress")
        self._shutdown = True


def _drive_refinement(policy, owner, initial, runtime, codec):
    from astrolabe.cli.app import Astrolabe
    from .composition import ControlRun

    if runtime.root is None:
        # The operation owner still needs a work binding for attempt identity.
        # Do not serialize growing BranchActions for a run that cannot resume.
        with runtime.bind("native-refinement/live", History(key_for(()), ())):
            return Astrolabe(ControlRun(policy, owner, initial)).run()
    return Astrolabe(ControlRun(
        policy, owner, initial, runtime, codec,
        branch_codec(BranchAction), branch_codec(BranchEvent), owner.control_store,
    )).run()


def run_durable_native_refinement(
    spec: NativeRefinementSpec,
    *,
    policy: Any,
    protocol: Key,
    runtime: Runtime,
    retention_policy: RetentionPolicy | None = None,
    required_pair_metrics: tuple[str, ...] | None = None,
) -> NativeRefinementResult:


    owner = DurableNativeRefinementOwner(
        spec,
        runtime,
        protocol=protocol,
        retention_policy=retention_policy,
        required_pair_metrics=required_pair_metrics,
    )
    try:
        owner.bootstrap()
        initial = policy.start(owner.root_job(protocol=protocol))
        state_codec = branch_codec(type(initial))
        from .control_journal import _CHECKPOINT

        runtime.data.register(state_codec)
        persisted = runtime.load("control/state", _CHECKPOINT)
        if persisted is not None:
            owner.checkpoint(
                owner.control_store.get(persisted.state, state_codec),
                request=None,
                report=False,
            )
        final = _drive_refinement(policy, owner, initial, runtime, state_codec)
        selected = getattr(final, "frontier", None)
        if not isinstance(selected, tuple):
            raise TypeError("BranchingPolicy.selected must return branching state")
        if any(not isinstance(member, BranchMember) for member in selected):
            raise TypeError("selected branch members must be BranchMember values")
        owner.checkpoint(final, request=None, report=False)
        return NativeRefinementResult(selected, final, owner)
    except BaseException as error:
        # The run scope also sees this owner. Use a registry drain here so the
        # same unwind never implicitly retries a failed inner cleanup.
        from astrolabe.runtime.runtime_support import ResourceOwner
        cleanup = ResourceOwner()
        cleanup.add(owner, "refinement")
        report = cleanup.close()
        if not report.complete:
            error.add_note("Refinement cleanup is unresolved")
            error.cleanup_report = report
            error.cleanup_owner = cleanup
        raise


def run_native_refinement(
    spec: NativeRefinementSpec,
    *,
    policy: Any,
    protocol: Key,
    runtime: Any = None,
) -> NativeRefinementResult:
    """Run one caller-owned BranchingPolicy through ``ControlRun``.

    The policy remains the sole budget/frontier/duplicate owner.  This function
    only supplies a serial typed trial and the root evaluation job.
    """

    if policy is None:
        raise TypeError("policy is required")
    if not hasattr(policy, "start"):
        raise TypeError("policy must provide start(rootjob)")
    if runtime is not None:
        return run_durable_native_refinement(
            spec,
            policy=policy,
            protocol=protocol,
            runtime=runtime,
            retention_policy=spec.retention_policy,
            required_pair_metrics=spec.required_pair_metrics,
        )
    from astrolabe.cli.app import Astrolabe

    from .composition import ControlRun

    owner = NativeRefinementOwner(spec)
    try:
        initial = policy.start(owner.root_job(protocol=protocol))
        final = Astrolabe(ControlRun(policy, owner, initial)).run()
        selected = getattr(final, "frontier", None)
        if not isinstance(selected, tuple):
            raise TypeError("BranchingPolicy.selected must return branching state")
        if any(not isinstance(member, BranchMember) for member in selected):
            raise TypeError("selected branch members must be BranchMember values")
        return NativeRefinementResult(selected, final, owner)
    except BaseException:
        owner.shutdown()
        raise


def _blob(record):
    return Blob(Key(record["identity"]["digest"]), record["codec"])


class DeferredEvaluator:
    """Parent-side marker; prediction is owned by isolated workers."""

    def __init__(self, alias):
        self.alias = alias

    def evaluate(self, *args, **kwargs):
        raise RuntimeError("Isolated refinement prediction must run in its worker")

    def shutdown(self):
        pass


@contextmanager
def _shared_models(owner, enabled):
    if not enabled:
        yield
        return
    from contextlib import ExitStack
    from tempfile import NamedTemporaryFile

    from astrolabe.runtime.model_execution import NativeModelClient
    from astrolabe.evaluators.dummy import DummyEvaluator

    loaded = owner.models.get()
    wrapped = loaded.evaluator
    evaluator = getattr(wrapped, "value", wrapped)
    seen, clients, lifecycle = set(), {}, {}

    def collect(value, depth=0):
        if value is None or id(value) in seen or depth > 4:
            return
        seen.add(id(value))
        if isinstance(value, NativeModelClient):
            identity = value.owner.identity
            entry = value.resident_registry_entry()
            if identity in clients and clients[identity] != entry:
                raise ValueError(f"Conflicting resident endpoints for model identity {identity!r}")
            clients[identity] = entry
            lifecycle[identity] = (
                {"endpoints": entry["endpoints"]} if "endpoints" in entry
                else value.metadata.get("runtime_lifecycle", {})
            )
            return
        if isinstance(value, Mapping):
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        elif value is evaluator:
            prepare = getattr(value, "prepare_shared_model", None)
            if callable(prepare):
                collect(prepare(), depth + 1)
            children = vars(value).values()
        else:
            prepare = getattr(value, "prepare_shared_model", None)
            prepared = prepare() if callable(prepare) else None
            client = prepared if isinstance(prepared, NativeModelClient) else getattr(value, "_client", None)
            children = () if client is None else (client,)
        for child in children:
            collect(child, depth + 1)

    collect(evaluator)
    if not clients and evaluator is not None and not isinstance(evaluator, DummyEvaluator):
        raise ValueError(
            "Selected evaluator has no shareable native model client; use a "
            "daemon adapter or explicit replicated workers"
        )
    root = owner.worker_output
    root.mkdir(parents=True, exist_ok=True)
    # Workers inherit this pointer at spawn. Publish a complete private file;
    # never replace an outer publisher's live manifest or a previous run's file.
    broker = os.environ.get("ASTROLABE_RESOURCE_SOCKET")
    registry_env = "ASTROLABE_RESIDENT_MODEL_REGISTRY"
    with ExitStack() as scope:
        temporary = scope.enter_context(NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, prefix="resident_models-", suffix=".json",
        ))
        json.dump({
            "schema": "astrolabe.resident-model-registry/v1",
            "broker_socket": str(Path(broker).expanduser().resolve()) if broker else None,
            "models": clients,
        }, temporary, sort_keys=True)
        temporary.flush()
        registry = root / "resident_models.json"
        try:
            os.link(temporary.name, registry)
        except FileExistsError:
            registry = Path(temporary.name)
        else:
            scope.callback(registry.unlink)
        previous = os.environ.get(registry_env)
        os.environ[registry_env] = str(registry.resolve())
        try:
            owner.spec.event(
                "resident_models_shared", model_count=len(clients),
                endpoint_count=sum(len(entry["endpoints"]) if "endpoints" in entry else 1
                                   for entry in clients.values()),
                models=list(clients), lifecycle=lifecycle,
            )
            # On an error the process-pool join is outside this environment
            # scope. Already-spawned workers may still need to attach. Retire
            # their file with the loaded residents, after that join.
            loaded._cleanup.add(scope.pop_all(), "refinement.resident_registry")
            yield
        finally:
            if previous is None:
                os.environ.pop(registry_env, None)
            else:
                os.environ[registry_env] = previous



class _PredictionPool:
    def __init__(self, owner, pool, *, asynchronous=False):
        self.owner, self.pool = owner, pool
        self.asynchronous = asynchronous
        self._proposals = deque()
        self._live = None
        self._action = None
        self._transport = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mutator-wait")

    def submit(self, worker, task):
        if task["kind"] == "evaluate":
            from astrolabe.runtime.evaluator_journal import record
            record(self.owner.spec.output, task["_request_hash"], task["id"], "worker",
                   task["_request_hash"], "issued")
            if self.owner.root_prediction_import is not None and task["id"] == 0:
                from .refinement_worker import import_root_prediction
                imported = import_root_prediction(
                    **self.owner.root_prediction_import, task=task,
                    data=self.owner.data, output_root=self.owner.worker_output,
                )
                self.owner.spec.event(
                    "root_prediction_imported", evaluation_id=0,
                    **imported["root_prediction_import"],
                )
                if isinstance(self.pool, _ScoreHandoff):
                    return self.pool.submit_score(task)
                # Combined worker sees the imported raw receipt; never infers.
            return self.pool.submit(worker, task)
        future = Future()
        future.set_running_or_notify_cancel()
        runtime = self.owner.runtime
        self._proposals.append((future, task, runtime._work, runtime.history))
        return future

    def advance(self, action):
        self._action = action
        if action.wait == "none":
            return
        limit = len(self._proposals) + int(self._live is not None) if action.wait == "all" else 1
        for _ in range(limit):
            if not self._advance_one():
                break

    def _advance_one(self):
        from .continuation import TransportWait
        runtime = self.owner.runtime
        if self._live is None:
            if not self._proposals:
                return False
            future, task, work, history = self._proposals.popleft()
            job = self.owner.data.get(_blob(task["job"]), self.owner.job_codec)
            self._live = dict(future=future, task=task, work=work, history=history,
                              job=job, iterator=None, waiting=None, rng=None)
        live = self._live
        if live["waiting"] is not None and not live["waiting"].done():
            return False
        previous = runtime._work, runtime.history
        try:
            if live["work"] is None or runtime._work is None:
                raise RuntimeError("Queued proposals require a bound Runtime work entry")
            runtime._work, runtime.history = live["work"], live["history"]
            if not self.asynchronous:
                proposal = self.owner._terminal(live["job"]).value
            else:
                if live["iterator"] is None:
                    job = live["job"]
                    live["iterator"] = runtime.call_continuation(
                        f"native-refinement/propose/{job.id}/proposal",
                        self.owner.proposal_operation,
                        DurableProposalRequest(job, self.owner.protocol, self.owner.spec.output.as_posix()),
                        work_id=self.owner._job_work_id(job),
                    )
                value, error = None, None
                if live["waiting"] is not None:
                    # Intermediate continuation RNG is private to this proposal;
                    # Score/control publication must never replace it.
                    runtime._restore_rng(live["rng"])
                    try:
                        value = live["waiting"].result()
                    except BaseException as failure:
                        error = failure
                try:
                    pending = (live["iterator"].throw(error) if error is not None
                               else live["iterator"].send(value))
                except StopIteration as done:
                    proposal = done.value
                else:
                    if not isinstance(pending, TransportWait):
                        raise TypeError("Proposal yielded work other than frozen transport")
                    if self.owner.spec.context._active:
                        raise RuntimeError("Remote wait cannot retain LegacyContext activation")
                    live["rng"] = runtime._capture_rng()
                    context = copy_context()
                    live["waiting"] = self._transport.submit(context.run, pending.transport)
                    return False
            reference = self.owner.data.put(proposal, self.owner.proposal_codec)
            rng = runtime._capture_rng()
            if self.owner.runtime.root is not None:
                self.owner.data.persist((reference, rng))
            live["future"].set_result({
                **live["task"], "proposal": asdict(reference), "after_rng": asdict(rng),
            })
            self._live = None
            return True
        except BaseException as error:
            # Closing a suspended call records unknown through the exact same
            # Runtime error path; never prepare/reenter the operation again.
            if live["iterator"] is not None:
                try:
                    live["iterator"].close()
                except BaseException as close_error:
                    error.add_note(f"Continuation close also failed: {close_error!r}")
            live["future"].set_exception(error)
            self._live = None
            return True
        finally:
            runtime._work, runtime.history = previous

    def progress(self, action):
        if isinstance(self.pool, _ScoreHandoff):
            return self.pool.progress(action)
        return BranchEvent(())

    def wait(self, futures, *, return_when):
        while True:
            if return_when == ALL_COMPLETED:
                if all(future.done() for future in futures):
                    return set(futures), set()
            elif any(future.done() for future in futures):
                return {f for f in futures if f.done()}, {f for f in futures if not f.done()}
            extra = []
            if isinstance(self.pool, _ScoreHandoff) and self.pool.capacity:
                # Snapshot signal before checking progress to avoid a lost wake.
                extra.append(self.pool.wakeup())
                progress = self.progress(self._action)
                if (progress.prediction_done or progress.score_admitted or progress.score_done
                        or progress.credit_epoch is not None):
                    return set(), set(futures)
            if self._live is not None and self._live["waiting"] is not None:
                extra.append(self._live["waiting"])
            ready, _ = wait([*futures, *extra], return_when=FIRST_COMPLETED)
            if self._live is not None and self._live["waiting"] in ready:
                self.advance(self._action)
            if self._live is None and self._proposals and return_when == ALL_COMPLETED:
                self.advance(self._action)

    def close(self):
        # Own the transport lifetime even when control failed or was cancelled.
        self._transport.shutdown(wait=True)
        if self._live is not None:
            live = self._live
            runtime = self.owner.runtime
            previous = runtime._work, runtime.history
            try:
                runtime._work, runtime.history = live["work"], live["history"]
                if live["rng"] is not None:
                    runtime._restore_rng(live["rng"])
                if live["iterator"] is not None:
                    live["iterator"].close()
            finally:
                runtime._work, runtime.history = previous
                self._live = None


class _ScoreHandoff:
    """Bounded producer/raw-holding lane and independent waiting+running Score.

    Callbacks never wait for credits: a full Score lane leaves verified raw in
    the already reserved producer slot. Only immutable receipts cross threads.
    """

    def __init__(self, prediction_pool, score_pool, score_worker, *,
                 prediction_width=None, capacity=0, verify=None):
        self.prediction_pool, self.score_pool = prediction_pool, score_pool
        self.score_worker = score_worker
        self.prediction_width, self.capacity = prediction_width, capacity
        self.verify = verify
        self._lock = threading.RLock()
        self._entries = {}
        self._raw = deque()
        self._scores = 0
        self._wake = Future()
        self._recovery_epoch = None
        self.finals, self.scores = set(), set()

    def _changed(self, transition, task):
        profile_event("pipeline.credit", transition=transition, evaluation_id=task["id"],
                      predicting=sum(e["stage"] == "predicting" for e in self._entries.values()),
                      raw_ready_held=len(self._raw), score_pending_running=self._scores,
                      producer_capacity=self.prediction_width, score_capacity=self.capacity)
        wake, self._wake = self._wake, Future()
        wake.set_result(None)

    def wakeup(self):
        with self._lock:
            return self._wake

    def begin_recovery(self, state):
        with self._lock:
            if self.capacity and self._recovery_epoch is None:
                self._recovery_epoch = state.credit_epoch + 1

    def progress(self, action):
        if not self.capacity:
            return BranchEvent(())
        with self._lock:
            ids = {job.id for job in action.state.pending}
            # Completed observations carry no retained model result/future.
            for identity in tuple(self._entries):
                if identity not in ids and self._entries[identity]["stage"] == "done":
                    del self._entries[identity]
            reset = (self._recovery_epoch if self._recovery_epoch is not None
                     and self._recovery_epoch > action.state.credit_epoch else None)
            def delta(name, field):
                return tuple(sorted(identity for identity in ids
                                    if identity in self._entries and self._entries[identity][field]
                                    and (reset is not None or identity not in getattr(action.state, name))))
            return BranchEvent((), delta("prediction_done", "raw_verified"),
                               delta("score_admitted", "score_admitted"),
                               delta("score_done", "score_done"), reset)

    def _entry(self, task, stage):
        if task["id"] in self._entries:
            raise ContractConflict("Evaluation already owns pipeline credits")
        if self.capacity:
            producers = sum(e["stage"] in {"predicting", "raw"} for e in self._entries.values())
            if producers >= self.prediction_width:
                raise RuntimeError("Prediction/raw-holding producer capacity exceeded")
        final = Future()
        final.set_running_or_notify_cancel()
        entry = dict(task=task, final=final, stage=stage,
                     raw_verified=False, score_admitted=False, score_done=False)
        self._entries[task["id"]] = entry
        self.finals.add(final)
        self._changed("producer_reserved", task)
        return entry

    def submit_score(self, task):
        # Recovery can resume Score only from freshly verified raw evidence.
        if self.verify is not None:
            self.verify(task, None)
        with self._lock:
            entry = self._entry(task, "raw")
            entry["raw_verified"] = True
            self._raw.append(entry)
            self._changed("raw_verified_recovery", task)
            self._pump()
            return entry["final"]

    def submit(self, worker, task):
        with self._lock:
            entry = self._entry(task, "predicting")
        try:
            prediction = self.prediction_pool.submit(worker, task)
        except BaseException as error:
            with self._lock:
                self._failed(entry, error)
            return entry["final"]

        def predicted(done):
            try:
                raw = done.result()
                if self.verify is not None:
                    self.verify(task, raw)
                with self._lock:
                    entry.update(stage="raw", raw_verified=True)
                    self._raw.append(entry)
                    self._changed("prediction_released_raw_verified", task)
                    self._pump()
            except BaseException as error:
                with self._lock:
                    self._failed(entry, error)
        context = copy_context()
        prediction.add_done_callback(lambda done: context.run(predicted, done))
        return entry["final"]

    def _failed(self, entry, error):
        entry["stage"] = "done"
        self._changed("failure_release", entry["task"])
        entry["final"].set_exception(error)
        self.finals.discard(entry["final"])
        if not self.capacity:
            self._entries.pop(entry["task"]["id"], None)

    def _pump(self):
        # The manager callback must never block on a credit that only another
        # callback can release. Submission is nonblocking; raw remains bounded.
        while self._raw and (not self.capacity or self._scores < self.capacity):
            entry = self._raw.popleft()
            entry.update(stage="scoring", score_admitted=True)
            self._scores += 1
            self._changed("raw_to_score_admitted", entry["task"])
            try:
                future = self.score_pool.submit(self.score_worker, entry["task"])
            except BaseException as error:
                self._scores -= 1
                self._failed(entry, error)
                continue
            self.scores.add(future)

            def scored(done, entry=entry):
                try:
                    value, error = done.result(), None
                except BaseException as failure:
                    value, error = None, failure
                with self._lock:
                    self._scores -= 1
                    self.scores.discard(done)
                    entry.update(stage="done", score_done=error is None)
                    self._changed("score_released", entry["task"])
                    if error is None:
                        entry["final"].set_result(value)
                    else:
                        entry["final"].set_exception(error)
                    self.finals.discard(entry["final"])
                    if not self.capacity:
                        self._entries.pop(entry["task"]["id"], None)
                    self._pump()
            context = copy_context()
            future.add_done_callback(lambda done, context=context, scored=scored: context.run(scored, done))

    def drain(self):
        while True:
            with self._lock:
                pending = tuple(self.finals | self.scores)
            if not pending:
                return
            wait(pending)


class ParallelRefinementOwner(DurableNativeRefinementOwner):
    """Single-writer proposal/measurement with bounded resident predictors."""

    def __init__(self, spec, runtime, *, protocol, pool, worker, worker_output,
                 loss_order=None, score_context=None, async_mutator=False,
                 root_prediction_import=None, retention_policy: RetentionPolicy | None = None,
                 required_pair_metrics: tuple[str, ...] | None = None):
        super().__init__(
            spec, runtime, protocol=protocol,
            retention_policy=retention_policy,
            required_pair_metrics=required_pair_metrics,
        )
        from .refinement_worker import initialize
        from . import continuation

        self.job_codec = branch_codec(BranchJob)
        self.proposal_codec = branch_codec(BranchProposal)
        self.data.register(self.job_codec)
        self.data.register(self.proposal_codec)
        self.worker_output = Path(worker_output)
        self.pool, self.worker = pool, worker
        self.loss_order = loss_order
        self.score_context = score_context
        self.root_prediction_import = root_prediction_import
        from .configured_refinement import measure_configured_scores
        from astrolabe.losses.base import LossEngine, loss_registry
        self.identity = key_for((
            "astrolabe.parallel-refinement/v1", self.identity,
            inspect.getsource(sys.modules[__name__]),
            inspect.getsource(sys.modules[initialize.__module__]),
            inspect.getsource(NativeBranchTrial),
            inspect.getsource(continuation),
            inspect.getsource(type(runtime)),
            inspect.getsource(sys.modules[measure_configured_scores.__module__]),
            inspect.getsource(sys.modules[LossEngine.__module__]),
            tuple((name, _source_identity(loss_registry.get_function(name)))
                  for name in sorted(loss_registry.valid_losses)),
            loss_order,
        ))
        prediction_pool = _PredictionPool(self, pool, asynchronous=async_mutator)
        self.proposal_pool = prediction_pool
        self.trial = NativeBranchTrial(
            prediction_pool, runtime, identity=self.identity,
            worker=worker, task_factory=self._task, result_factory=self._result,
            probe=self._probe, terminal_proposal_errors=False,
            report=self._report,
            before_wait=prediction_pool.advance, ordered_results=True,
            waiter=prediction_pool.wait, progress=prediction_pool.progress,
            confirmed_failure=self._confirmed_failure,
        )

    def _task(self, job):
        reference = self.data.put(job, self.job_codec)
        if self.runtime.root is not None:
            self.data.persist((reference,))
        task = dict(
            id=job.id, kind=job.phase, generation=job.generation,
            parent_id=None if job.parent is None else job.parent.id,
            seed=job.seed, job=asdict(reference),
        )
        if job.phase == "evaluate":
            proposal = self._proposal_record(job)
            candidate = self.data.put(proposal.candidate, design_codec)
            self.data.persist((candidate,))
            task.update(
                candidate_blob=asdict(candidate),
                candidate_identity=proposal.candidate.identity.digest,
                system_identity=proposal.candidate.system.digest,
                sequence=proposal.label, step=proposal.proposal_step,
                scoring_identity=self.protocol.digest,
                loss_order=None if self.loss_order is None else list(self.loss_order),
                score_context=(None if self.score_context is None else
                               asdict(self.score_context(proposal.proposal_step))),
                parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
            )
            self.spec.event(
                "evaluation_started", evaluation_id=job.id,
                generation=proposal.generation,
                parent_id=None if proposal.parent_id < 0 else proposal.parent_id,
                proposal_index=proposal.proposal_index,
                proposal_step=proposal.proposal_step, sequence=proposal.label,
                seed=job.seed,
            )
        return task

    def _confirmed_failure(self, task):
        from astrolabe.runtime.evaluator_journal import worker_failure
        return worker_failure(self.spec.output, task["_request_hash"])

    def _probe(self, job, task):
        if job.phase == "propose":
            # Runtime.call below can recover a completed proposal and refuses
            # issued/unknown work. The native bridge itself never resubmits it.
            rounds = dict(self._rounds_for(job))
            name, _component = next(iter(rounds.items()))
            attempts = [item for item in self.runtime.attempts()
                        if item.key.named_round == name]
            if not attempts or attempts[-1].status != "completed":
                return None
            attempt = attempts[-1]
            proposal = self.data.get(attempt.result, self.proposal_codec)
            if not isinstance(proposal, BranchProposal):
                raise TypeError("Recovered proposal has another type")
            receipt = attempt.rng
            reference = self.data.put(proposal, self.proposal_codec)
            self.data.persist((reference, receipt.after))
            return {
                **task, "proposal": asdict(reference),
                "after_rng": asdict(receipt.after),
            }
        failure = self._confirmed_failure(task)
        if failure is not None:
            from .runtime import RecordedFailure
            raise RecordedFailure(f"{task['_request_hash']}: {failure}")
        path = self.worker_output / "receipts" / (task["_request_hash"] + ".score.json")
        if not path.is_file():
            raw_path = path.with_name(task["_request_hash"] + ".json")
            if not raw_path.is_file():
                return None
            # execute verifies immutable raw evidence before doing Score only.
            # It never falls through to inference when raw evidence is damaged.
            if isinstance(self.pool, _ScoreHandoff):
                return self.pool.submit_score(task)
            return self.pool.submit(self.worker, task)
        raw = json.loads(path.read_text(encoding="utf-8"))
        for name, value in task.items():
            if raw.get(name) != value:
                raise ContractConflict(f"Prediction receipt changed {name}")
        return raw

    def _result(self, job, raw):
        if job.phase == "propose":
            self.runtime._restore_rng(_blob(raw["after_rng"]))
            return self.data.get(_blob(raw["proposal"]), self.proposal_codec)
        task = self.trial.task_record(job)
        if task is None or any(raw.get(name) != value for name, value in task.items()):
            raise ContractConflict("Score result differs from its admitted task")
        # Recovery can load a completed Score directly, without a worker read.
        from .refinement_worker import _sidecars, validate_root_import_proof
        worker_root = self.worker_output.resolve()
        validate_root_import_proof(worker_root, task, raw)
        proposal = self._proposal_record(job)
        scores = _blob(raw["raw_scores"])
        # Decode and validate before a paid prediction is treated as complete.
        self._restore_scores(scores, job, "worker-check")
        prediction = RawPredictionReceipt(
            job, self._proposal_blob(job), proposal.candidate, scores,
        )
        reference = self.data.put(prediction, _RAW_PREDICTION_CODEC)
        self.data.persist((reference,))
        wrapped_evaluator = self.models.get().evaluator
        evaluator = getattr(wrapped_evaluator, "value", wrapped_evaluator)
        self.spec.event(
            "prediction_import_received" if "root_prediction_import" in raw else "prediction_received",
            evaluation_id=job.id,
            worker_pid=raw["worker_pid"],
            worker_constructor_count=raw["constructor_count"],
            prediction_wall_s=raw["prediction_wall_s"],
            inference_count=0 if "root_prediction_import" in raw or evaluator is None else 1,
        )
        raw_dir = Path(raw["job_raw_dir"]).resolve()
        if not raw_dir.is_relative_to(worker_root):
            raise ContractConflict("Prediction raw directory escapes its worker output")
        for item in raw["sidecars"]:
            path = Path(item["path"]).resolve()
            if not path.is_relative_to(raw_dir):
                raise ContractConflict("Prediction sidecar escapes its request output")
            content = path.read_bytes()
            if (len(content) != item["size_bytes"]
                    or hashlib.sha256(content).hexdigest() != item["sha256"]):
                raise ContractConflict("Prediction sidecar changed after completion")
        if _sidecars(raw_dir) != raw["sidecars"]:
            raise ContractConflict("Prediction sidecar set changed after completion")
        score_reference = _blob(raw["score_receipt"])
        score = self.data.get(score_reference, _SCORE_RECEIPT_CODEC)
        if (score.request_identity != Key(raw["_request_hash"])
                or score.scoring_identity != self.protocol
                or score.raw_scores != scores):
            raise ContractConflict("Score receipt differs from its admitted request")
        score_raw = Path(raw["score_raw_dir"]).resolve()
        if not score_raw.is_relative_to(worker_root):
            raise ContractConflict("Score directory escapes its worker output")
        if _sidecars(score_raw) != raw["score_sidecars"]:
            raise ContractConflict("Score sidecars changed after completion")
        self._restore_scores(score.measured_scores, job, "worker-score-check")
        self.data.get(score.after_rng, design_codec)
        # Worker receipts identify the admitted transport request; the durable
        # member operation identifies job + prediction + protocol + output.
        # Translate only after validating the complete worker evidence above.
        # Both immutable receipts remain durable, without repeating Score.
        measurement_request = DurableMeasurementRequest(
            job, reference, self.protocol, self.spec.output.as_posix(),
        )
        durable_score = replace(
            score, request_identity=self._scoring_identity(measurement_request),
        )
        score_reference = self.data.put(durable_score, _SCORE_RECEIPT_CODEC)
        self.data.persist((score_reference,))
        return self.runtime.call(
            f"native-refinement/evaluate/{job.id}/measurement",
            self.measurement_operation,
            replace(measurement_request, score=score_reference),
            work_id=self._job_work_id(job),
        )

    def _report(self, state, *, request):
        super().checkpoint(state, request=request)

    def checkpoint(self, state, *, request, report=True):
        super().checkpoint(state, request=request, report=report)
        self.trial._state, self.trial._request = state, request

    def perform(self, request):
        if isinstance(self.pool, _ScoreHandoff):
            known = {job.identity for job in self.trial.executor.one_pending.values()}
            fresh = {job.identity for job in request.jobs}
            if any(job.identity not in known | fresh for job in request.state.pending):
                self.pool.begin_recovery(request.state)
        return self.trial.perform(request)

    def shutdown(self):
        self.proposal_pool.close()
        super().shutdown()

    def recover(self, request):
        # Control recovery precedes the outer action's bind. A checkpoint may
        # have admitted, but not issued, a proposal; its queued submission
        # must therefore carry an explicit valid Runtime work scope.
        action = self._action_identity(request)
        if isinstance(self.pool, _ScoreHandoff):
            self.pool.begin_recovery(request.state)
        with self.runtime.bind(
            "parallel-refinement/recovery/" + action.digest,
            History(key_for(()), ()),
        ):
            return self.trial.recover(request)


def _score_startup_watch(warm, deadline):
    """Remember readiness by its deadline while model bootstrap continues."""
    result = Future()
    lock = threading.Lock()
    remaining = len(warm)

    def expire():
        with lock:
            if not result.done():
                result.set_exception(TimeoutError("CPU Score initialization deadline expired"))

    def completed(future):
        nonlocal remaining
        with lock:
            if result.done():
                return
            if time.monotonic() > deadline:
                result.set_exception(TimeoutError("CPU Score initialization deadline expired"))
                return
            try:
                future.result()
            except BaseException as error:
                result.set_exception(error)
                return
            remaining -= 1
            if not remaining:
                result.set_result(None)

    timer = threading.Timer(max(0.0, deadline - time.monotonic()), expire)
    timer.daemon = True
    timer.start()
    for future in warm:
        future.add_done_callback(completed)
    return result, timer


def _stop_unready_score_pool(pool):
    """Stop only CPU residents that have not accepted candidate work.

    Python 3.11 has no public ProcessPoolExecutor termination method. Keep the
    executor's process inventory access here; signals use Process APIs. The pool
    manager owns waitpid/reaping: wait on sentinels here instead of racing its
    Process.join(). A stopped initializer may require escalation to SIGKILL.
    """
    from multiprocessing.connection import wait as wait_connections

    processes = tuple((pool._processes or {}).copy().values())
    pending = {process.sentinel: process for process in processes}

    def wait_exits(timeout):
        deadline = time.monotonic() + timeout
        while pending:
            ready = wait_connections(tuple(pending), timeout=max(0.0, deadline - time.monotonic()))
            for sentinel in ready:
                pending.pop(sentinel, None)
            if not ready or time.monotonic() >= deadline:
                break

    for process in processes:
        process.terminate()
    wait_exits(2.0)
    for process in tuple(pending.values()):
        process.kill()
    wait_exits(2.0)
    unconfirmed = [process.pid for process in pending.values()]
    profile_event(
        "pipeline.score_startup_cleanup",
        workers=[process.pid for process in processes],
        exit_confirmed=[process.pid for process in processes if process.sentinel not in pending],
        exit_unconfirmed=unconfirmed,
    )
    if unconfirmed:
        raise RuntimeError(
            f"CPU Score startup cleanup is blocked; worker exit is unconfirmed {unconfirmed}"
        )


def run_parallel_native_refinement(
    spec, *, policy, protocol, runtime, config_yaml, workers, worker_output,
    score_workers=None,
    score_startup_timeout_s=None,
    model_sharing="replicated", score_queue_size=0, prediction_width=None,
    async_mutator=False,
    loss_order=None,
    score_context=None,
    root_prediction_import=None,
    root_score_only=False,
    retention_policy: RetentionPolicy | None = None,
    required_pair_metrics: tuple[str, ...] | None = None,
):
    """Run the same branching policy with spawn-isolated resident evaluators.

    score_startup_timeout_s is an optional execution deadline in seconds. None
    preserves the existing unbounded readiness wait; a finite positive value
    opts in for the separate shared CPU Score pool only. It does not change a
    request's scientific identity, authorize retries, bound model bootstrap,
    or support the root_score_only pool. Cleanup confirms only these resident
    process sentinels, not arbitrary descendant processes or external jobs.
    """
    from .control_journal import _CHECKPOINT
    from .refinement_worker import execute, initialize, ready

    if spec.data.root is None:
        raise ValueError("Isolated refinement requires a shared worker data store")
    effective_retention = (
        retention_policy
        if retention_policy is not None
        else spec.retention_policy
        if spec.retention_policy is not None
        else resolve_retention_policy()
    )
    effective_pair_metrics = tuple(
        spec.required_pair_metrics if required_pair_metrics is None else required_pair_metrics
    )
    layout = PersistenceLayout.for_output(spec.output)
    worker_initializer = functools.partial(
        initialize,
        sync_sidecars=effective_retention.sync_worker_sidecars,
        deduplicate_structures=not effective_retention.keep_ephemeral_inputs,
        structure_store=layout.dedup_structures_root,
        retain_legacy_projection=effective_retention.retain_legacy_score_projection,
        retain_pair_matrices=effective_retention.retain_all_pair_matrices,
        required_pair_metrics=effective_pair_metrics,
    )
    initargs = (config_yaml, str(spec.data.root), spec.assemblies,
                spec.translation.state, str(worker_output))
    score_workers = workers if score_workers is None else score_workers
    if type(score_workers) is not int or score_workers < 1:
        raise ValueError("score_workers must be a positive integer")
    if score_startup_timeout_s is not None and (type(score_startup_timeout_s) not in (int, float)
            or not math.isfinite(score_startup_timeout_s)
            or score_startup_timeout_s <= 0):
        raise ValueError("score_startup_timeout_s must be None or finite and positive")
    if score_startup_timeout_s is not None and (root_score_only or model_sharing != "shared"):
        raise ValueError(
            "score_startup_timeout_s requires a separate shared CPU Score pool; "
            "root_score_only and replicated execution do not support this deadline"
        )
    context = mp.get_context("spawn")
    score_pool = None
    score_readiness = None
    score_ready = False
    score_startup_deadline = None
    score_startup = None
    score_timer = None
    handoff = None
    owner = None
    try:
        role = "score" if root_score_only else "combined"
        share_models = model_sharing == "shared" and not root_score_only
        if share_models:
            role = "prediction"
            score_startup_deadline = (None if score_startup_timeout_s is None
                                      else time.monotonic() + score_startup_timeout_s)
            score_readiness = context.Barrier(score_workers)
            score_pool = ProcessPoolExecutor(
                max_workers=score_workers, mp_context=context, initializer=worker_initializer,
                initargs=(*initargs, "score", score_readiness),
            )
            # Spawn every CPU resident before bootstrap/model load, but do not
            # wait for readiness on the GPU critical path.
            previous = {name: os.environ.get(name) for name in
                        ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "GH_CUDA_PREINITIALIZE")}
            try:
                os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                                  GH_CUDA_PREINITIALIZE="0")
                warm = [score_pool.submit(ready) for _ in range(score_workers)]
                if score_startup_deadline is not None:
                    score_startup, score_timer = _score_startup_watch(warm, score_startup_deadline)
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        with ProcessPoolExecutor(
            max_workers=1 if root_score_only else workers,
            mp_context=context, initializer=worker_initializer, initargs=(*initargs, role),
        ) as worker_pool:
            pool = worker_pool
            if score_pool is not None:
                from .refinement_worker import read_raw_receipt
                def verify(task, returned):
                    with span("pipeline.raw_verified", evaluation_id=task["id"]):
                        raw = read_raw_receipt(spec.data.root, worker_output, task)
                        if returned is not None and raw != returned:
                            raise ContractConflict("Returned prediction differs from durable raw receipt")
                        return raw
                handoff = _ScoreHandoff(
                    worker_pool, score_pool, execute,
                    prediction_width=prediction_width or workers,
                    capacity=score_queue_size, verify=verify,
                )
                pool = handoff
            owner = ParallelRefinementOwner(
                spec, runtime, protocol=protocol, pool=pool, worker=execute,
                worker_output=worker_output,
                score_context=score_context, async_mutator=async_mutator,
                root_prediction_import=root_prediction_import,
                retention_policy=effective_retention,
                required_pair_metrics=effective_pair_metrics,
            )
            owner.bootstrap()
            if loss_order is not None:
                # A replayed bootstrap receipt does not rebuild process-local
                # pipeline math. Rehydrate its owner before reading the plan.
                owner.models.get()
                current_order = tuple(loss_order())
                saved_order = runtime.load("parallel-refinement/loss-order")
                if saved_order is None:
                    saved_order = current_order
                    runtime.save("parallel-refinement/loss-order", saved_order)
                if set(saved_order) != set(current_order):
                    raise ContractConflict("Persisted Score loss plan differs from the configured terms")
                owner.loss_order = tuple(saved_order)
            initial = policy.start(owner.root_job(protocol=protocol))
            codec = branch_codec(type(initial))
            runtime.data.register(codec)
            persisted = runtime.load("control/state", _CHECKPOINT)
            if persisted is not None:
                owner.checkpoint(
                    owner.control_store.get(persisted.state, codec), request=None, report=False,
                )
            with _shared_models(owner, share_models):
                if score_pool is not None:
                    # Keep CPU initialization parallel with model bootstrap, but
                    # never issue candidates into an unusable Score pool. The
                    # initializer barrier covers every resident, even if one
                    # process consumes several of these short readiness tasks.
                    try:
                        with span("pipeline.score_ready", workers=score_workers,
                                  timeout_s=score_startup_timeout_s):
                            if score_startup is None:
                                for future in warm:
                                    future.result()
                            else:
                                score_startup.result()
                        score_ready = True
                    except TimeoutError as error:
                        raise RuntimeError(
                            f"CPU Score initialization exceeded {score_startup_timeout_s:g}s "
                            "before candidate dispatch; inspect worker startup and repair "
                            "the runtime or increase search.execution.score_startup_timeout_s"
                        ) from error
                    except Exception as error:
                        raise RuntimeError(
                            "CPU Score initialization failed before candidate dispatch; "
                            "inspect the worker startup traceback and repair its runtime"
                        ) from error
                final = _drive_refinement(policy, owner, initial, runtime, codec)
            owner.checkpoint(final, request=None, report=False)
            return NativeRefinementResult(final.frontier, final, owner)
    finally:
        primary = sys.exception()
        cleanup_errors = []

        def cleanup(operation):
            try:
                operation()
            except BaseException as error:
                cleanup_errors.append(error)

        if score_timer is not None:
            score_timer.cancel()
        # A paused worker may own the barrier lock. Never acquire it while
        # aborting startup: stop this CPU-only pool directly before joining it.
        score_stop_failed = False
        if score_pool is not None and not score_ready:
            cleanup(lambda: _stop_unready_score_pool(score_pool))
            score_stop_failed = bool(cleanup_errors)
        if owner is not None:
            cleanup(owner.proposal_pool.close)
        if handoff is not None:
            cleanup(handoff.drain)
        if score_pool is not None:
            cleanup(lambda: score_pool.shutdown(wait=not score_stop_failed, cancel_futures=not score_ready))
        if owner is not None:
            cleanup(owner.shutdown)
        if cleanup_errors:
            if primary is not None:
                for error in cleanup_errors:
                    primary.add_note(f"Parallel refinement cleanup failed: {error!r}")
            else:
                error = cleanup_errors[0]
                for additional in cleanup_errors[1:]:
                    error.add_note(f"Additional cleanup failure: {additional!r}")
                raise error


__all__ = [
    "DeferredEvaluator",
    "DurableMeasurementRequest",
    "DurableNativeRefinementOwner",
    "DurablePredictionRequest",
    "DurableProposalRequest",
    "NativeMeasurement",
    "NativeProposal",
    "NativeRefinementOwner",
    "NativeRefinementResult",
    "NativeRefinementSpec",
    "ParallelRefinementOwner",
    "REFINEMENT_REFERENCE_CODECS",
    "RawPredictionReceipt",
    "RefinementMemberRecord",
    "RefinementProposalRecord",
    "ScoreReceipt",
    "run_durable_native_refinement",
    "run_native_refinement",
    "run_parallel_native_refinement",
]

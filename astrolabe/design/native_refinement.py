"""Generic serial and durable native refinement over the shared branching control contracts.

This module owns mutable native model objects, legacy globals activated for each
call, and per-stage ``Runtime.call`` durable receipts.  Search decisions, budget
accounting, duplicate handling and frontier selection remain in
``BranchingPolicy``.  Scientific measurement is injected by the caller; this
module has no RNA, protein, backend or task-name branch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import re
from typing import Any

from astrolabe.evaluators.scores import Scores
from astrolabe.model_execution import register_model_owner

from .branch_execution import BranchExecutor
from .branch_types import (
    BranchAction,
    BranchEvent,
    BranchJob,
    BranchMember,
    BranchProposal,
    BranchTerminal,
    branch_codec,
)
from .legacy import LEGACY_REFERENCE_CODECS, LegacyContext, LegacyTranslation
from .native_scores import (
    NATIVE_SCORES_REFERENCE_CODECS,
    restore_scores,
    snapshot_scores,
)
from .native_support import LazyNativeOwner
from .operations import INVOKE, operation
from .proposal_rejection import PROPOSAL_INFEASIBILITY_REASONS, ProposalInfeasible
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
        from astrolabe.runtime_support import ResourceOwner
        self.mutator = mutator
        self.evaluator = evaluator
        self._shutdown = False
        self._cleanup = ResourceOwner()
        self._cleanup.add(evaluator, "refinement.evaluator")
        self._cleanup.add(mutator, "refinement.mutator")

    def shutdown(self) -> None:
        from astrolabe.runtime_support import cleanup_retry_allowed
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
        if runtime.root is None:
            raise ValueError("durable native refinement requires a rooted Runtime")
        if runtime.data is not spec.data:
            raise ValueError("Runtime.data must be the exact DataStore owned by spec.data")
        if not isinstance(protocol, Key):
            raise TypeError("protocol must be a content Key")
        if retention_policy is not None and not isinstance(retention_policy, RetentionPolicy):
            raise TypeError("retention_policy must be a RetentionPolicy or None")

        self.spec = spec
        self.runtime = runtime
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
            from astrolabe.runtime_support import ResourceOwner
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
            with self._activate(proposal.candidate):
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
        from astrolabe.runtime_support import cleanup_retry_allowed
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


def run_durable_native_refinement(
    spec: NativeRefinementSpec,
    *,
    policy: Any,
    protocol: Key,
    runtime: Runtime,
    retention_policy: RetentionPolicy | None = None,
    required_pair_metrics: tuple[str, ...] | None = None,
) -> NativeRefinementResult:
    from astrolabe.app import Astrolabe

    from .composition import ControlRun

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
                runtime.data.get(persisted.state, state_codec),
                request=None,
                report=False,
            )
        final = Astrolabe(
            ControlRun(
                policy,
                owner,
                initial,
                runtime,
                state_codec,
                branch_codec(BranchAction),
                branch_codec(BranchEvent),
            )
        ).run()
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
        from astrolabe.runtime_support import ResourceOwner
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
    from astrolabe.app import Astrolabe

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


__all__ = [
    "DurableMeasurementRequest",
    "DurableNativeRefinementOwner",
    "DurablePredictionRequest",
    "DurableProposalRequest",
    "NativeMeasurement",
    "NativeProposal",
    "NativeRefinementOwner",
    "NativeRefinementResult",
    "NativeRefinementSpec",
    "REFINEMENT_REFERENCE_CODECS",
    "RawPredictionReceipt",
    "RefinementMemberRecord",
    "RefinementProposalRecord",
    "ScoreReceipt",
    "run_durable_native_refinement",
    "run_native_refinement",
]

"""Deterministic proposal/evaluation branching control.

The policy owns admission, parent quotas, stable seeds, deduplication and beam
selection. A trial supplies proposal and evaluation outcomes; it never owns
search control.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
from itertools import combinations
import math
import re
from typing import Literal

from astrolabe.config.configuration import BeamOptions, BeamSelection
from astrolabe.profiling import event as profile_event, span

from .branch_types import (
    BeamGeneration,
    BranchAction,
    BranchEvent,
    BranchJob,
    BranchMember,
    BranchProposal,
    BranchTerminal,
    BranchingState,
)
from .search import (
    FeynmanKacParticle,
    FeynmanKacState,
    MCTSTreeNode,
    MCTSTreeState,
    feynman_kac_weights,
    mcts_uct_score,
    systematic_resample,
)
from .types import Blob, Key, key_for


QuotaMode = Literal["admitted", "attempts"]
Expansion = Literal["balanced", "round_robin"]
ProposalSeed = Callable[[int, int], int]
SequenceParts = Mapping[str, Sequence[str]]
MemberSequences = Callable[[BranchMember], SequenceParts | None]
Selection = Callable[
    [tuple[BranchMember, ...], int], tuple[BranchMember, ...]
]

_CONTROL_SCHEMA = "astrolabe.design.branching.Control/v1"
_DEFAULT_SELECTION_IDENTITY = "score-desc-member-id/v1"
_DEFAULT_PROPOSAL_SEED_IDENTITY = "linear-proposal-seed/v1"


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _seed(name: str, value: object) -> int:
    if type(value) is not int or not 0 <= value <= 2**32 - 1:
        raise ValueError(f"{name} must be an integer in 0..2**32-1")
    return value


def _callback_identity(
    name: str,
    callback: Callable[..., object] | None,
    explicit: str | Key | None,
    *,
    default: str,
) -> str:
    if callback is None:
        if explicit is not None:
            raise ValueError(f"{name}_identity does not apply to the default")
        return default
    if explicit is not None:
        if isinstance(explicit, Key):
            identity = explicit.digest
        elif isinstance(explicit, str):
            identity = explicit
        else:
            raise TypeError(f"{name}_identity must be a string or Key")
        if not identity:
            raise ValueError(f"{name}_identity must not be empty")
        return identity
    declared = getattr(callback, "identity", None)
    if isinstance(declared, Key):
        return declared.digest
    if isinstance(declared, str) and declared:
        return declared
    try:
        closure = inspect.getclosurevars(callback)
        source = inspect.getsource(callback)
    except (OSError, TypeError, ValueError):
        raise ValueError(
            f"{name}_identity is required for a non-inspectable callable"
        ) from None
    if closure.nonlocals or closure.globals or vars(callback):
        raise ValueError(
            f"{name}_identity is required for a capturing callable"
        )
    return key_for(
        (
            f"{name}-callable/v1",
            getattr(callback, "__module__", type(callback).__module__),
            getattr(callback, "__qualname__", type(callback).__qualname__),
            source,
        )
    ).digest


def _default_proposal_seed(seed: int, proposal_id: int) -> int:
    return (seed * 100003 + proposal_id) % 2147483647 or 1


def _default_selection(
    members: tuple[BranchMember, ...],
    width: int,
) -> tuple[BranchMember, ...]:
    return tuple(sorted(members, key=lambda item: (-item.score, item.id))[:width])


def _sequence_key_parts(member: BranchMember) -> SequenceParts:
    # Protein/RNA adapters use sequence keys. Opaque labels need a projection.
    return {str(index): chain for index, chain in enumerate(re.split(r"[:/|]", member.key))}


def _required_sequences(member: BranchMember, extract: MemberSequences) -> SequenceParts:
    parts = extract(member)
    if not parts:
        raise ValueError(f"Beam member {member.id} has no extractable sequence for Hamming distance")
    return parts


def _hamming(left: SequenceParts, right: SequenceParts) -> int:
    """Compare aligned tokens per variable. Unpaired suffix tokens each cost one."""
    distance = 0
    for name in left.keys() | right.keys():
        a, b = left.get(name, ()), right.get(name, ())
        distance += abs(len(a) - len(b)) + sum(x != y for x, y in zip(a, b))
    return distance


def _frontier_distances(
    members: tuple[BranchMember, ...], extract: MemberSequences,
) -> list[int]:
    sequences = []
    for member in members:
        parts = extract(member)
        if not parts:
            return []
        sequences.append(parts)
    return [_hamming(a, b) for a, b in combinations(sequences, 2)]


def _diverse_selection(
    members: tuple[BranchMember, ...], width: int, options: BeamOptions,
    sequences: MemberSequences,
) -> tuple[BranchMember, ...]:
    ranked = sorted(members, key=lambda item: (-item.score, item.id))
    parts = {member.id: _required_sequences(member, sequences) for member in ranked}
    if options.min_beam_hamming == 0:
        return tuple(ranked[:width])
    remaining = set(parts)
    leaders = []
    for member in ranked:
        if member.id not in remaining:
            continue
        leaders.append(member)
        if len(leaders) == width:
            return tuple(leaders)
        remaining.remove(member.id)
        # Niching removes only the leader's neighbours. Single linkage also
        # visits their neighbours, so a lower-scoring bridge can join clusters.
        pending = [member.id]
        while pending:
            source = parts[pending.pop()]
            neighbours = {i for i in remaining
                          if _hamming(source, parts[i]) < options.min_beam_hamming}
            remaining.difference_update(neighbours)
            if options.selection_rule == "cluster_top1":
                pending.extend(neighbours)
    chosen = {item.id for item in leaders}
    backfill = [item for item in ranked if item.id not in chosen]
    return tuple(leaders + backfill[:width - len(leaders)])


def _proposal_seed(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 2**32 - 1:
        raise ValueError("proposal seed must be an integer in 0..2**32-1")
    return value


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_blob(name: str, value: object) -> Blob:
    if not isinstance(value, Blob):
        raise TypeError(f"{name} must be a Blob")
    _check_text(f"{name}.codec", value.codec)
    if not isinstance(value.identity, Key):
        raise TypeError(f"{name}.identity must be a Key")
    _check_text(f"{name}.identity.digest", value.identity.digest)
    return value


def _check_member(value: object, *, label: str = "BranchMember") -> BranchMember:
    if not isinstance(value, BranchMember):
        raise TypeError(f"{label} must be a BranchMember")
    if type(value.id) is not int or value.id < 0:
        raise ValueError(f"{label}.id must be a non-negative integer")
    _check_text(f"{label}.key", value.key)
    _check_blob(f"{label}.value", value.value)
    if type(value.score) is not float and type(value.score) is not int:
        raise TypeError(f"{label}.score must be numeric")
    if not math.isfinite(float(value.score)):
        raise ValueError(f"{label}.score must be finite")
    if type(value.eligible) is not bool:
        raise TypeError(f"{label}.eligible must be boolean")
    if value.comparison_context is not None:
        if not isinstance(value.comparison_context, Key):
            raise TypeError(f"{label}.comparison_context must be a Key or None")
        _check_text(
            f"{label}.comparison_context.digest",
            value.comparison_context.digest,
        )
    for name in ("parent_id", "generation", "particle_parent_id"):
        item = getattr(value, name)
        if item is not None and (type(item) is not int or item < 0):
            raise ValueError(f"{label}.{name} must be non-negative or null")
    return value


def _check_proposal(value: object) -> BranchProposal:
    if not isinstance(value, BranchProposal):
        raise TypeError("completed proposal terminal requires BranchProposal")
    if type(value.id) is not int or value.id < 1:
        raise ValueError("BranchProposal.id must be a positive integer")
    if type(value.parent_id) is not int or value.parent_id < 0:
        raise ValueError("BranchProposal.parent_id must be a non-negative integer")
    _check_text("BranchProposal.key", value.key)
    _check_blob("BranchProposal.value", value.value)
    if type(value.valid) is not bool:
        raise TypeError("BranchProposal.valid must be boolean")
    if not isinstance(value.reasons, tuple) or any(
        not isinstance(reason, str) or not reason for reason in value.reasons
    ):
        raise TypeError("BranchProposal.reasons must contain non-empty strings")
    if value.particle_parent_id is not None and (
        type(value.particle_parent_id) is not int or value.particle_parent_id < 0
    ):
        raise ValueError("BranchProposal.particle_parent_id must be non-negative or null")
    return value


def _check_job(value: object) -> BranchJob:
    if not isinstance(value, BranchJob):
        raise TypeError("BranchJob expected")
    if value.phase not in ("propose", "evaluate"):
        raise ValueError("BranchJob.phase must be 'propose' or 'evaluate'")
    if type(value.id) is not int or value.id < 0:
        raise ValueError("BranchJob.id must be a non-negative integer")
    if type(value.generation) is not int or value.generation < 0:
        raise ValueError("BranchJob.generation must be a non-negative integer")
    if type(value.seed) is not int or not 0 <= value.seed <= 2**32 - 1:
        raise ValueError("BranchJob.seed must be in 0..2**32-1")
    if type(value.slot) is not int or value.slot < 0:
        raise ValueError("BranchJob.slot must be a non-negative integer")
    if value.phase == "propose":
        if not isinstance(value.parent, BranchMember):
            raise TypeError("proposal jobs require a BranchMember parent")
        _check_member(value.parent, label="BranchJob.parent")
        if value.proposal is not None:
            raise ValueError("proposal jobs cannot carry a proposal result")
    else:
        if value.parent is not None:
            _check_member(value.parent, label="BranchJob.parent")
        if value.proposal is not None:
            _check_proposal(value.proposal)
    if value.source is not None:
        _check_blob("BranchJob.source", value.source)
    if value.particle_parent_id is not None and (
        type(value.particle_parent_id) is not int or value.particle_parent_id < 0
    ):
        raise ValueError("BranchJob.particle_parent_id must be non-negative or null")
    return value


def _check_terminal(value: object) -> BranchTerminal:
    if not isinstance(value, BranchTerminal):
        raise TypeError("BranchEvent.terminals must contain BranchTerminal values")
    _check_job(value.job)
    if value.status not in ("completed", "refused"):
        raise ValueError("terminal status must be 'completed' or 'refused'")
    if value.status == "refused":
        if value.value is not None:
            raise ValueError("refused terminals cannot carry a result")
    elif value.job.phase == "propose":
        proposal = _check_proposal(value.value)
        if (value.job.parent is None
                or proposal.parent_id != value.job.parent.id
                or proposal.particle_parent_id != value.job.particle_parent_id):
            raise ValueError("proposal terminal ancestry differs from its admitted job")
    else:
        _check_member(value.value, label="evaluation terminal value")
    return value


@dataclass(frozen=True)
class _ProposalPlan:
    jobs: tuple[BranchJob, ...]
    state: BranchingState


class BranchingPolicy:
    """One generic state machine for beam, population and serial branching."""

    request_type = BranchAction
    result_type = BranchEvent

    def __init__(
        self,
        *,
        width: int,
        proposals_per_parent: int,
        max_evaluations: int,
        proposal_cap: int,
        proposal_request_budget: int | None = None,
        seed: int,
        evaluation_seed: int,
        proposal_seed: ProposalSeed | None = None,
        proposal_seed_identity: str | Key | None = None,
        quota_mode: QuotaMode = "admitted",
        expansion: Expansion = "round_robin",
        proposal_batch_size: int = 1,
        evaluation_width: int = 1,
        score_queue_size: int = 0,
        pipeline: bool = False,
        immediate_evaluation: bool = False,
        selection: Selection | None = None,
        selection_identity: str | Key | None = None,
        archive_selection: bool = False,
        max_generations: int | None = None,
        cap_error: bool = False,
        algorithm: Literal["beam", "feynman_kac", "mcts"] = "beam",
        inverse_temperature: float | None = None,
        resampling: Literal["systematic"] | None = None,
        selection_rule: BeamSelection | Literal["uct"] | None = None,
        exploration_constant: float | None = None,
        min_beam_hamming: int = 0,
        elitist_archive_size: int | None = None,
        max_stagnant_generations: int | None = None,
        stagnation_min_delta: float = 0.0,
        stagnation_anneal_after: int | None = None,
        stagnation_ancestor_rescue: bool = False,
        member_sequences: MemberSequences | None = None,
        member_sequences_identity: str | Key | None = None,
    ) -> None:
        self.width = _positive_int("width", width)
        self.proposals_per_parent = _positive_int(
            "proposals_per_parent", proposals_per_parent
        )
        self.max_evaluations = _positive_int(
            "max_evaluations", max_evaluations
        )
        self.proposal_cap = _positive_int("proposal_cap", proposal_cap)
        if proposal_request_budget is not None:
            proposal_request_budget = _positive_int(
                "proposal_request_budget",
                proposal_request_budget,
            )
        self.proposal_request_budget = proposal_request_budget
        self.seed = _seed("seed", seed)
        self.evaluation_seed = _seed("evaluation_seed", evaluation_seed)
        self.proposal_batch_size = _positive_int(
            "proposal_batch_size", proposal_batch_size
        )
        self.evaluation_width = _positive_int(
            "evaluation_width", evaluation_width
        )
        self.score_queue_size = _nonnegative_int("score_queue_size", score_queue_size)
        if score_queue_size and not pipeline:
            raise ValueError("Separate Score credits require pipeline execution")
        if quota_mode not in ("admitted", "attempts"):
            raise ValueError("quota_mode must be 'admitted' or 'attempts'")
        if expansion not in ("balanced", "round_robin"):
            raise ValueError("expansion must be 'balanced' or 'round_robin'")
        if type(pipeline) is not bool:
            raise TypeError("pipeline must be boolean")
        if type(immediate_evaluation) is not bool:
            raise TypeError("immediate_evaluation must be boolean")
        if immediate_evaluation and pipeline:
            raise ValueError(
                "immediate_evaluation and pipeline are separate execution modes"
            )
        if immediate_evaluation and (
            self.proposal_batch_size != 1 or self.evaluation_width != 1
        ):
            raise ValueError(
                "immediate_evaluation requires proposal_batch_size=1 "
                "and evaluation_width=1"
            )
        if type(archive_selection) is not bool:
            raise TypeError("archive_selection must be boolean")
        if type(cap_error) is not bool:
            raise TypeError("cap_error must be boolean")
        if algorithm not in ("beam", "feynman_kac", "mcts"):
            raise ValueError("algorithm must be beam, feynman_kac or mcts")
        self.beam = BeamOptions(
            selection_rule=selection_rule if algorithm == "beam" and selection_rule is not None else "score",
            min_beam_hamming=min_beam_hamming,
            elitist_archive_size=elitist_archive_size,
            max_stagnant_generations=max_stagnant_generations,
            stagnation_min_delta=stagnation_min_delta,
            stagnation_anneal_after=stagnation_anneal_after,
            stagnation_ancestor_rescue=stagnation_ancestor_rescue,
        )
        self.member_sequences = member_sequences or _sequence_key_parts
        sequence_identity = _callback_identity(
            "member_sequences", member_sequences, member_sequences_identity,
            default="sequence-key-parts/v1",
        )
        if algorithm != "beam" and (self.beam != BeamOptions() or member_sequences is not None):
            raise ValueError("Beam options require algorithm='beam'")
        if algorithm == "beam":
            selection_rule = self.beam.selection_rule
            if selection is not None and selection_rule != "score":
                raise ValueError("custom selection conflicts with diversity selection_rule")
            if any(value is not None for value in (
                inverse_temperature, resampling, exploration_constant,
            )):
                raise ValueError("beam does not accept Feynman-Kac or MCTS fields")
        elif algorithm == "feynman_kac":
            if (type(inverse_temperature) not in (int, float)
                    or not math.isfinite(float(inverse_temperature))
                    or inverse_temperature <= 0.0):
                raise ValueError("Feynman-Kac inverse_temperature must be positive and finite")
            if resampling != "systematic":
                raise ValueError("Feynman-Kac requires resampling='systematic'")
            if selection_rule is not None or exploration_constant is not None:
                raise ValueError("Feynman-Kac does not accept MCTS fields")
            if selection is not None:
                raise ValueError("Feynman-Kac owns weighted population selection")
            if quota_mode != "attempts" or expansion != "round_robin":
                raise ValueError(
                    "Feynman-Kac requires attempt quotas and the native population traversal"
                )
            if archive_selection:
                raise ValueError("Feynman-Kac does not use beam archive selection")
        else:
            if selection_rule != "uct":
                raise ValueError("MCTS requires selection_rule='uct'")
            if (type(exploration_constant) not in (int, float)
                    or not math.isfinite(float(exploration_constant))
                    or exploration_constant <= 0.0):
                raise ValueError("MCTS exploration_constant must be positive and finite")
            if inverse_temperature is not None or resampling is not None:
                raise ValueError("MCTS does not accept Feynman-Kac fields")
            if selection is not None or archive_selection:
                raise ValueError("MCTS owns UCT selection and tree recommendation")
            if quota_mode != "attempts" or expansion != "round_robin":
                raise ValueError("MCTS requires attempt quotas and native UCT traversal")
            if (pipeline or not immediate_evaluation or self.proposal_batch_size != 1
                    or self.evaluation_width != 1 or self.score_queue_size):
                raise ValueError(
                    "MCTS requires serial one-at-a-time proposal/evaluation with no Score queue"
                )
        if max_generations is not None:
            max_generations = _nonnegative_int(
                "max_generations", max_generations
            )

        self.proposal_seed = proposal_seed or _default_proposal_seed
        self.proposal_seed_identity = _callback_identity(
            "proposal_seed",
            proposal_seed,
            proposal_seed_identity,
            default=_DEFAULT_PROPOSAL_SEED_IDENTITY,
        )
        self.selection = selection or _default_selection
        self.selection_identity = _callback_identity(
            "selection",
            selection,
            selection_identity,
            default=_DEFAULT_SELECTION_IDENTITY,
        )
        self.quota_mode = quota_mode
        self.expansion = expansion
        self.pipeline = pipeline
        self.immediate_evaluation = immediate_evaluation
        self.archive_selection = archive_selection
        self.max_generations = max_generations
        self.cap_error = cap_error
        self.algorithm = algorithm
        self.inverse_temperature = (
            None if inverse_temperature is None else float(inverse_temperature)
        )
        self.resampling = resampling
        self.selection_rule = selection_rule
        self.exploration_constant = (
            None if exploration_constant is None else float(exploration_constant)
        )
        self.identity = key_for(
            (
                _CONTROL_SCHEMA,
                inspect.getsource(BranchingPolicy),
                inspect.getsource(type(self)),
                self.width,
                self.proposals_per_parent,
                self.max_evaluations,
                self.proposal_cap,
                self.proposal_request_budget,
                self.seed,
                self.evaluation_seed,
                self.proposal_seed_identity,
                self.quota_mode,
                self.expansion,
                self.proposal_batch_size,
                self.evaluation_width,
                self.score_queue_size,
                self.pipeline,
                self.immediate_evaluation,
                self.selection_identity,
                self.archive_selection,
                self.max_generations,
                self.cap_error,
                self.algorithm,
                self.inverse_temperature,
                self.resampling,
                self.selection_rule,
                self.exploration_constant,
                self.beam,
                sequence_identity,
            )
        )

    def _validate_state(self, state: BranchingState) -> BranchingState:
        if not isinstance(state, BranchingState):
            raise TypeError("BranchingPolicy requires BranchingState")
        for name in (
            "generation",
            "proposals",
            "next_evaluation",
            "duplicates",
            "rejected",
        ):
            if type(getattr(state, name)) is not int or getattr(state, name) < 0:
                raise ValueError(f"BranchingState.{name} must be non-negative")
        if state.next_evaluation < 1:
            raise ValueError("BranchingState.next_evaluation must be positive")
        for name in ("records", "frontier", "parents"):
            values = getattr(state, name)
            if not isinstance(values, tuple):
                raise TypeError(f"BranchingState.{name} must be a tuple")
            for value in values:
                _check_member(value, label=f"BranchingState.{name} item")
            if len({value.id for value in values}) != len(values):
                raise ValueError(f"BranchingState.{name} has duplicate IDs")
        if not isinstance(state.counts, tuple):
            raise TypeError("BranchingState.counts must be a tuple")
        parent_ids: set[int] = set()
        for item in state.counts:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or type(item[0]) is not int
                or item[0] < 0
                or type(item[1]) is not int
                or item[1] < 0
            ):
                raise ValueError(
                    "BranchingState.counts must contain (parent_id, count) pairs"
                )
            if item[0] in parent_ids:
                raise ValueError("BranchingState.counts has duplicate parent IDs")
            parent_ids.add(item[0])
        for name, phase in (
            ("batch", "propose"),
            ("queued", "evaluate"),
            ("pending", "evaluate"),
        ):
            values = getattr(state, name)
            if not isinstance(values, tuple):
                raise TypeError(f"BranchingState.{name} must be a tuple")
            for job in values:
                _check_job(job)
                if job.phase != phase:
                    raise ValueError(
                        f"BranchingState.{name} must contain {phase} jobs"
                    )
            if len({job.identity for job in values}) != len(values):
                raise ValueError(f"BranchingState.{name} has duplicate jobs")
        if set(job.identity for job in state.queued) & set(
            job.identity for job in state.pending
        ):
            raise ValueError("an evaluation job cannot be queued and pending")
        _nonnegative_int("credit_epoch", state.credit_epoch)
        pending_ids = {job.id for job in state.pending}
        for name in ("prediction_done", "score_admitted", "score_done"):
            values = getattr(state, name)
            if (not isinstance(values, tuple) or any(type(item) is not int for item in values)
                    or tuple(sorted(set(values))) != values or not set(values) <= pending_ids):
                raise ValueError(f"Invalid {name} admission acknowledgement")
        if not set(state.score_done) <= set(state.score_admitted) <= set(state.prediction_done):
            raise ValueError("Score admission/completion requires verified raw completion")
        if not isinstance(state.batch_results, tuple):
            raise TypeError("BranchingState.batch_results must be a tuple")
        proposal_ids: set[int] = set()
        for terminal in state.batch_results:
            _check_terminal(terminal)
            if terminal.job.phase != "propose":
                raise ValueError("batch_results must contain proposal terminals")
            if terminal.job.id in proposal_ids:
                raise ValueError("batch_results has duplicate proposal IDs")
            proposal_ids.add(terminal.job.id)
        if not isinstance(state.seen, tuple) or any(
            not isinstance(key, str) or not key for key in state.seen
        ):
            raise TypeError("BranchingState.seen must contain non-empty strings")
        if len(set(state.seen)) != len(state.seen):
            raise ValueError("BranchingState.seen contains duplicates")
        if not isinstance(state.refused, tuple):
            raise TypeError("BranchingState.refused must be a tuple")
        seen_refusals: set[str] = set()
        for job in state.refused:
            _check_job(job)
            if job.identity in seen_refusals:
                raise ValueError("BranchingState.refused contains duplicate jobs")
            seen_refusals.add(job.identity)
        if state.stop_reason is not None:
            _check_text("BranchingState.stop_reason", state.stop_reason)
        if type(state.finished) is not bool:
            raise TypeError("BranchingState.finished must be boolean")
        if state.finished and state.stop_reason is None:
            raise ValueError("a finished branching state requires a stop reason")
        if self.algorithm == "beam":
            if state.feynman_kac is not None or state.mcts is not None:
                raise ValueError("beam checkpoint contains another algorithm's state")
            archive = state.elitist_archive
            if archive:
                capacity = self.beam.elitist_archive_size or self.width
                if len(archive) > capacity:
                    raise ValueError(f"Beam elitist_archive exceeds capacity {capacity}")
                if len({item.id for item in archive}) != len(archive):
                    raise ValueError("Beam elitist_archive contains duplicate member IDs")
                if archive != _default_selection(archive, capacity):
                    raise ValueError("Beam elitist_archive must be sorted by (-score, id)")
                by_id = {member.id: member for member in state.records}
                if any(by_id.get(item.id) != item for item in archive):
                    raise ValueError("Beam archive refers to an unknown evaluation")
        elif self.algorithm == "feynman_kac":
            if state.feynman_kac is None or state.mcts is not None:
                raise ValueError("Feynman-Kac checkpoint has invalid algorithm state")
            self._validate_particles(state.feynman_kac)
            record_ids = {member.id for member in state.records}
            if any(particle.member_id not in record_ids for particle in (
                *state.feynman_kac.particles,
                *state.feynman_kac.weighted_particles,
            )):
                raise ValueError("Feynman-Kac particle refers to a missing member")
            if any(
                member.particle_parent_id is not None
                and member.particle_parent_id >= state.feynman_kac.next_particle_id
                for member in state.records
            ):
                raise ValueError("Feynman-Kac member ancestry exceeds the particle ID range")
        else:
            if state.mcts is None or state.feynman_kac is not None:
                raise ValueError("MCTS checkpoint has invalid algorithm state")
            self._validate_tree(state.mcts)
            record_by_id = {member.id: member for member in state.records}
            for node in state.mcts.nodes:
                member = record_by_id.get(node.member_id)
                if member is None or member.parent_id != node.parent_id:
                    raise ValueError("MCTS tree node does not match evaluated member lineage")
        return state

    @staticmethod
    def _validate_particles(state: FeynmanKacState) -> None:
        if not isinstance(state, FeynmanKacState):
            raise TypeError("Feynman-Kac state has the wrong type")
        if type(state.next_particle_id) is not int or state.next_particle_id < 0:
            raise ValueError("Feynman-Kac next_particle_id must be non-negative")
        for name in ("particles", "weighted_particles"):
            particles = getattr(state, name)
            if not isinstance(particles, tuple) or any(
                not isinstance(item, FeynmanKacParticle) for item in particles
            ):
                raise TypeError(f"Feynman-Kac {name} must contain particles")
            if len({item.id for item in particles}) != len(particles):
                raise ValueError(f"Feynman-Kac {name} has duplicate IDs")
            for item in particles:
                if type(item.id) is not int or item.id < 0:
                    raise ValueError("Feynman-Kac particle ID must be non-negative")
                if type(item.member_id) is not int or item.member_id < 0:
                    raise ValueError("Feynman-Kac member ID must be non-negative")
                if (not math.isfinite(item.weight) or item.weight < 0.0
                        or (name == "particles" and item.weight == 0.0)):
                    raise ValueError("Feynman-Kac particle weight is invalid")
                if item.ancestor_id is not None and (
                    type(item.ancestor_id) is not int or item.ancestor_id < 0
                ):
                    raise ValueError("Feynman-Kac ancestor ID must be non-negative or null")
        if state.particles and not math.isclose(
            math.fsum(item.weight for item in state.particles), 1.0,
            rel_tol=1e-12, abs_tol=1e-12,
        ):
            raise ValueError("Feynman-Kac population weights must sum to one")
        if not isinstance(state.resampling_ancestry, tuple):
            raise TypeError("Feynman-Kac ancestry must be a tuple")
        if any(
            not isinstance(item, tuple) or len(item) != 2
            or any(type(value) is not int or value < 0 for value in item)
            for item in state.resampling_ancestry
        ):
            raise ValueError("Feynman-Kac ancestry must contain non-negative ID pairs")
        all_particles = (*state.particles, *state.weighted_particles)
        if all_particles and max(item.id for item in all_particles) >= state.next_particle_id:
            raise ValueError("Feynman-Kac next_particle_id is not monotonic")
        if any(
            child >= state.next_particle_id or parent >= state.next_particle_id
            for child, parent in state.resampling_ancestry
        ):
            raise ValueError("Feynman-Kac resampling ancestry is outside the ID range")
        if state.weighted_particles and not math.isclose(
            math.fsum(item.weight for item in state.weighted_particles), 1.0,
            rel_tol=1e-12, abs_tol=1e-12,
        ):
            raise ValueError("Feynman-Kac weighted pool must sum to one")

    @staticmethod
    def _validate_tree(state: MCTSTreeState) -> None:
        if not isinstance(state, MCTSTreeState):
            raise TypeError("MCTS state has the wrong type")
        if not isinstance(state.nodes, tuple) or any(
            not isinstance(node, MCTSTreeNode) for node in state.nodes
        ):
            raise TypeError("MCTS nodes must be a tuple of tree nodes")
        by_id = {node.member_id: node for node in state.nodes}
        if len(by_id) != len(state.nodes):
            raise ValueError("MCTS tree contains duplicate node IDs")
        if state.nodes and sum(node.parent_id is None for node in state.nodes) != 1:
            raise ValueError("MCTS tree must contain exactly one root")
        for node in state.nodes:
            if type(node.member_id) is not int or node.member_id < 0:
                raise ValueError("MCTS member IDs must be non-negative")
            if node.parent_id is not None and node.parent_id not in by_id:
                raise ValueError("MCTS node parent is missing")
            if (type(node.visits) is not int or node.visits < 0
                    or type(node.expansion_attempts) is not int or node.expansion_attempts < 0
                    or not math.isfinite(node.value_sum)):
                raise ValueError("MCTS visit/value statistics are invalid")
            if (not isinstance(node.children, tuple)
                    or len(set(node.children)) != len(node.children)
                    or any(child not in by_id for child in node.children)):
                raise ValueError("MCTS node children are invalid")
            if node.parent_id is not None and node.member_id not in by_id[node.parent_id].children:
                raise ValueError("MCTS parent/child links disagree")
            if any(by_id[child].parent_id != node.member_id for child in node.children):
                raise ValueError("MCTS child/parent links disagree")
        if state.nodes:
            root = next(node.member_id for node in state.nodes if node.parent_id is None)
            reached = set()
            stack = [root]
            while stack:
                member_id = stack.pop()
                if member_id in reached:
                    raise ValueError("MCTS tree contains a cycle")
                reached.add(member_id)
                stack.extend(by_id[member_id].children)
            if reached != set(by_id):
                raise ValueError("MCTS tree contains disconnected nodes")

    @staticmethod
    def _counts(state: BranchingState) -> dict[int, int]:
        return dict(state.counts)

    def _evaluation_load(self, state: BranchingState) -> int:
        return len(state.records) + len(state.queued) + len(state.pending)

    def _evaluation_room(self, state: BranchingState) -> int:
        return max(0, self.max_evaluations - state.next_evaluation)

    def _proposal_request_limit(self) -> int:
        if self.proposal_request_budget is None:
            return self.proposal_cap
        return min(self.proposal_cap, self.proposal_request_budget)

    def _proposal_request_budget_reached(self, state: BranchingState) -> bool:
        return (
            self.proposal_request_budget is not None
            and state.proposals >= self._proposal_request_limit()
        )

    def _proposal_batch_capacity(self, state: BranchingState) -> int:
        return min(
            self.proposal_batch_size,
            self._proposal_request_limit() - state.proposals,
            self._evaluation_room(state),
        )

    def _proposal_phase_complete(self, state: BranchingState) -> bool:
        if state.generation == 0:
            return bool(state.records or state.refused)
        if state.stop_reason is not None:
            return True
        if self.algorithm == "mcts":
            if state.batch or state.queued or state.pending:
                return False
            # MCTS admits one evaluated expansion per search generation. A
            # rejected/refused attempt does not advance the tree frontier, so
            # keep trying while this budget and an expandable node remain.
            if any(member.generation == state.generation for member in state.records):
                return True
            if (
                self._evaluation_room(state) == 0
                or self._proposal_request_budget_reached(state)
                or state.proposals >= self.proposal_cap
            ):
                return True
            return self._mcts_parent(state) is None
        if not state.parents:
            return True
        if state.stop_reason is not None:
            return True
        if self._proposal_request_budget_reached(state):
            return True
        if state.proposals >= self.proposal_cap:
            return True
        if self._evaluation_room(state) == 0:
            return True
        counts = self._counts(state)
        if self.algorithm == "feynman_kac":
            population = state.feynman_kac
            if population is None or not population.particles:
                return True
            return all(
                counts.get(particle.id, 0) >= self.proposals_per_parent
                for particle in population.particles
            )
        return all(
            counts.get(parent.id, 0) >= self.proposals_per_parent
            for parent in state.parents
        )

    def _can_dispatch_evaluations(self, state: BranchingState) -> bool:
        if not state.queued:
            return False
        if state.generation == 0:
            return True
        return (
            self.immediate_evaluation
            or self.pipeline
            or self._proposal_phase_complete(state)
        )

    def _can_issue_proposals(self, state: BranchingState) -> bool:
        # A pipeline may stage one proposal batch ahead of running evaluations.
        # Refill a Beam batch with one dispatch window still ready. The
        # generation barrier continues to own changes to the parent set.
        watermark = self.evaluation_width if self.algorithm == "beam" else 0
        return (
            state.generation > 0
            and not state.batch
            and (not self.pipeline or len(state.queued) <= watermark)
            and self._proposal_batch_capacity(state) > 0
            and not self._proposal_phase_complete(state)
        )

    def _proposal_plan(self, state: BranchingState) -> _ProposalPlan:
        planned = self._counts(state)
        jobs: list[BranchJob] = []
        if self.algorithm == "mcts":
            parent = self._mcts_parent(state)
            if parent is None:
                return _ProposalPlan((), state)
            proposal_id = state.proposals + 1
            job = BranchJob(
                phase="propose", id=proposal_id, generation=state.generation,
                seed=_proposal_seed(self.proposal_seed(self.seed, proposal_id)),
                parent=parent,
                slot=next(
                    node.expansion_attempts for node in state.mcts.nodes
                    if node.member_id == parent.id
                ),
                source=parent.value,
            )
            jobs.append(job)
        elif self.algorithm == "feynman_kac":
            population = state.feynman_kac
            by_id = {member.id: member for member in state.records}
            if population is None:
                return _ProposalPlan((), state)
            target = self._proposal_batch_capacity(state)
            while len(jobs) < target:
                feasible = [
                    particle for particle in population.particles
                    if planned.get(particle.id, 0) < self.proposals_per_parent
                ]
                if not feasible:
                    break
                particle = min(
                    feasible, key=lambda item: (planned.get(item.id, 0), item.id),
                )
                try:
                    parent = by_id[particle.member_id]
                except KeyError:
                    raise ValueError("Feynman-Kac particle refers to a missing member") from None
                proposal_id = state.proposals + len(jobs) + 1
                jobs.append(BranchJob(
                    phase="propose", id=proposal_id, generation=state.generation,
                    seed=_proposal_seed(self.proposal_seed(self.seed, proposal_id)),
                    parent=parent, slot=planned.get(particle.id, 0),
                    source=parent.value, particle_parent_id=particle.id,
                ))
                planned[particle.id] = planned.get(particle.id, 0) + 1
        else:
            return self._beam_proposal_plan(state, planned)

        if self.algorithm == "mcts":
            planned[jobs[0].parent.id] = planned.get(jobs[0].parent.id, 0) + 1
        return self._reserve_proposals(state, jobs, planned)

    def _beam_proposal_plan(
        self, state: BranchingState, planned: dict[int, int],
    ) -> _ProposalPlan:
        jobs: list[BranchJob] = []
        parent_order = {parent.id: index for index, parent in enumerate(state.parents)}
        target = self._proposal_batch_capacity(state)
        while len(jobs) < target:
            feasible = [
                parent
                for parent in state.parents
                if planned.get(parent.id, 0) < self.proposals_per_parent
            ]
            if not feasible:
                break
            parent = min(
                feasible,
                key=lambda item: (planned.get(item.id, 0), parent_order[item.id]),
            )
            slot = planned.get(parent.id, 0)
            proposal_id = state.proposals + len(jobs) + 1
            seed = _proposal_seed(self.proposal_seed(self.seed, proposal_id))
            jobs.append(
                BranchJob(
                    phase="propose",
                    id=proposal_id,
                    generation=state.generation,
                    seed=seed,
                    parent=parent,
                    slot=slot,
                    source=parent.value,
                )
            )
            planned[parent.id] = slot + 1

        return self._reserve_proposals(state, jobs, planned)

    def _reserve_proposals(
        self, state: BranchingState, jobs: list[BranchJob], planned: dict[int, int],
    ) -> _ProposalPlan:
        if not jobs:
            return _ProposalPlan((), state)
        frozen_jobs = tuple(jobs)
        mcts = state.mcts
        if self.algorithm == "mcts":
            if mcts is None or len(frozen_jobs) != 1:
                raise ValueError("MCTS must reserve exactly one tree expansion")
            parent_id = frozen_jobs[0].parent.id
            nodes = tuple(
                replace(node, expansion_attempts=node.expansion_attempts + 1)
                if node.member_id == parent_id else node
                for node in mcts.nodes
            )
            if nodes == mcts.nodes:
                raise ValueError("MCTS expansion parent is absent from its tree")
            mcts = MCTSTreeState(nodes)
        counts = state.counts
        if self.quota_mode == "attempts":
            updated = self._counts(state)
            for job in frozen_jobs:
                key = self._proposal_count_key(job)
                updated[key] = updated.get(key, 0) + 1
            counts = tuple(sorted(updated.items()))
        reserved = replace(
            state,
            proposals=state.proposals + len(frozen_jobs),
            counts=counts,
            batch=frozen_jobs,
            mcts=mcts,
        )
        return _ProposalPlan(frozen_jobs, reserved)

    def _proposal_count_key(self, job: BranchJob) -> int:
        if self.algorithm == "feynman_kac":
            if job.particle_parent_id is None:
                raise ValueError("Feynman-Kac proposal has no parent particle identity")
            return job.particle_parent_id
        if job.parent is None:
            raise ValueError("proposal job has no parent")
        return job.parent.id

    def _mcts_parent(self, state: BranchingState) -> BranchMember | None:
        tree = state.mcts
        if tree is None or not tree.nodes:
            return None
        members = {member.id: member for member in state.records}
        by_id = {node.member_id: node for node in tree.nodes}
        expandable = {
            node.member_id for node in tree.nodes
            if (members.get(node.member_id) is not None
                and members[node.member_id].eligible
                and node.expansion_attempts < self.proposals_per_parent)
        }
        expandable_subtree = set(expandable)
        for member_id in tuple(expandable):
            parent_id = by_id[member_id].parent_id
            while parent_id is not None and parent_id not in expandable_subtree:
                expandable_subtree.add(parent_id)
                parent_id = by_id[parent_id].parent_id
        node = next((item for item in tree.nodes if item.parent_id is None), None)
        while node is not None:
            member = members.get(node.member_id)
            # A node with untried proposal capacity is expanded before choosing
            # among its existing children. Once exhausted, UCT selects a viable
            # descendant subtree.
            if node.member_id in expandable:
                return member
            children = [
                by_id[child_id] for child_id in node.children
                if child_id in by_id and child_id in expandable_subtree
            ]
            if not children:
                return None
            node = min(children, key=lambda child: (
                -mcts_uct_score(child, parent_visits=node.visits,
                                exploration=float(self.exploration_constant)),
                child.member_id,
            ))
        return None

    def _dispatch_plan(
        self,
        state: BranchingState,
    ) -> tuple[tuple[BranchJob, ...], BranchingState]:
        if not self._can_dispatch_evaluations(state):
            return (), state
        if self.score_queue_size:
            # Each producer reserves one bounded raw-handoff slot. Score
            # admission transfers that reservation into its independent pool.
            producers = len(state.pending) - len(state.score_admitted)
            available = min(self.evaluation_width - producers,
                            self.evaluation_width + self.score_queue_size - len(state.pending))
        else:
            available = self.evaluation_width - len(state.pending)
        if available <= 0:
            return (), state
        jobs = state.queued[:available]
        if not jobs:
            return (), state
        return jobs, replace(
            state,
            queued=state.queued[len(jobs):],
            pending=state.pending + jobs,
        )

    def _wait_action(self, state: BranchingState) -> BranchAction:
        if state.pending:
            wait: Literal["any", "all"] = (
                "any" if self.pipeline or state.batch else "all"
            )
        elif state.batch:
            wait = "any" if self.pipeline else "all"
        else:
            raise RuntimeError("branching policy has no outstanding work")
        return BranchAction(state=state, wait=wait)

    def start(self, root: BranchJob) -> BranchingState:
        _check_job(root)
        if (
            root.phase != "evaluate"
            or root.id != 0
            or root.generation != 0
            or root.parent is not None
            or root.proposal is not None
            or root.slot != 0
            or root.seed != self.evaluation_seed
        ):
            raise ValueError(
                "root must be evaluation job 0 in generation 0 "
                "with the configured evaluation seed"
            )
        return self._validate_state(
            BranchingState(
                next_evaluation=1,
                queued=(root,),
                generations=() if self.algorithm == "beam" else None,
                elitist_archive=() if self.algorithm == "beam" else None,
                feynman_kac=(FeynmanKacState() if self.algorithm == "feynman_kac" else None),
                mcts=(MCTSTreeState() if self.algorithm == "mcts" else None),
            )
        )

    def ask(self, state: BranchingState) -> BranchAction:
        self._validate_state(state)
        if state.finished:
            raise ValueError("cannot ask a finished branching policy")

        jobs, reserved = self._dispatch_plan(state)
        if jobs:
            wait: Literal["any", "all", "none"]
            if self.pipeline and self._can_issue_proposals(reserved):
                # Submit this lane without consuming the complete ready set so
                # the next control turn can fill the independent proposal lane.
                wait = "none"
            elif self.pipeline or state.pending or state.batch:
                wait = "any"
            else:
                wait = "all"
            return BranchAction(state=reserved, jobs=jobs, wait=wait)

        if self._can_issue_proposals(state):
            plan = self._proposal_plan(state)
            if plan.jobs:
                return BranchAction(
                    state=plan.state,
                    jobs=plan.jobs,
                    wait="any" if state.pending or self.pipeline else "all",
                )

        if state.pending or state.batch:
            return self._wait_action(state)
        if state.queued:
            # Evaluations are held explicitly until the non-pipeline proposal
            # phase has committed its complete generation.
            if self._can_dispatch_evaluations(state):
                raise RuntimeError("dispatchable evaluation jobs were not returned")
            return BranchAction(state=state, wait="any")
        if (
            self.cap_error
            and state.generation > 0
            and state.proposals >= self.proposal_cap
            and len(state.records) < self.max_evaluations
            and any(
                self._counts(state).get(parent.id, 0)
                < self.proposals_per_parent
                for parent in state.parents
            )
        ):
            raise ValueError(
                f"proposal cap {self.proposal_cap} would be exceeded"
            )
        return BranchAction(state=self._advance_generation(state), wait="none")

    def admit(
        self,
        state: BranchingState,
        action: BranchAction,
    ) -> BranchingState:
        self._validate_state(state)
        if not isinstance(action, BranchAction):
            raise TypeError("BranchingPolicy.admit requires BranchAction")
        self._validate_state(action.state)
        if state.finished:
            raise ValueError("cannot admit work after the policy finished")

        jobs = action.jobs
        if not jobs:
            if self.pipeline and action.wait != "none":
                profile_event(
                    "pipeline.branch_wait",
                    generation=state.generation,
                    proposals_outstanding=len(state.batch),
                    evaluations_ready=len(state.queued),
                    evaluations_pending=len(state.pending),
                    prediction_holding=len(state.pending) - len(state.score_admitted),
                    score_pending=len(state.score_admitted) - len(state.score_done),
                )
            return action.state
        if len({job.identity for job in jobs}) != len(jobs):
            raise ValueError("BranchAction contains duplicate job identities")
        phases = {job.phase for job in jobs}
        if len(phases) != 1:
            raise ValueError("BranchAction cannot mix proposal and evaluation jobs")
        phase = next(iter(phases))

        if phase == "propose":
            if not self._can_issue_proposals(state):
                raise ValueError("proposal action has no available staging capacity")
            if action.state.batch != jobs:
                raise ValueError("proposal action did not reserve its exact batch")
            if len(jobs) > self._proposal_batch_capacity(state):
                raise ValueError("proposal action exceeds batch or budget capacity")
            if action.state.generation != state.generation:
                raise ValueError("proposal action changed generation")
            expected_ids = tuple(
                range(state.proposals + 1, state.proposals + len(jobs) + 1)
            )
            if tuple(job.id for job in jobs) != expected_ids:
                raise ValueError("proposal IDs are not contiguous and ordered")
            if any(
                job.generation != state.generation
                or job.parent is None
                for job in jobs
            ):
                raise ValueError("proposal job belongs to another branch state")
            if self.algorithm == "mcts":
                known = {node.member_id for node in state.mcts.nodes}
                if any(job.parent.id not in known for job in jobs):
                    raise ValueError("MCTS proposal parent is absent from the search tree")
            elif self.algorithm == "feynman_kac":
                particles = {item.id: item for item in state.feynman_kac.particles}
                if any(
                    job.particle_parent_id not in particles
                    or particles[job.particle_parent_id].member_id != job.parent.id
                    for job in jobs
                ):
                    raise ValueError("Feynman-Kac proposal parent is not an active particle")
            elif any(job.parent not in state.parents for job in jobs):
                raise ValueError("proposal job belongs to another beam frontier")
            if action.state.proposals != state.proposals + len(jobs):
                raise ValueError("proposal action has invalid proposal accounting")
            if self.quota_mode == "attempts":
                counts = self._counts(state)
                for job in jobs:
                    key = self._proposal_count_key(job)
                    counts[key] = counts.get(key, 0) + 1
                if action.state.counts != tuple(sorted(counts.items())):
                    raise ValueError("attempt quota was not reserved exactly")
            elif action.state.counts != state.counts:
                raise ValueError("admitted quota changed before evaluation")
            if self.pipeline:
                profile_event(
                    "pipeline.proposal_batch",
                    generation=state.generation,
                    proposal_ids=tuple(job.id for job in jobs),
                    parent_ids=tuple(job.parent.id for job in jobs),
                    evaluations_pending=len(state.pending), evaluations_ready=len(state.queued),
                    capacity=self.proposal_batch_size,
                )
        else:
            jobs = tuple(jobs)
            if action.state.queued != state.queued[len(jobs):]:
                raise ValueError("evaluation action removed another queued job")
            if jobs != state.queued[:len(jobs)]:
                raise ValueError("evaluation jobs are not the next queued jobs")
            if action.state.pending != state.pending + jobs:
                raise ValueError("evaluation dispatch accounting changed")
            producers = len(action.state.pending) - len(state.score_admitted)
            if producers > self.evaluation_width:
                raise ValueError("prediction/handoff dispatch exceeds configured width")
            capacity = self.evaluation_width + self.score_queue_size
            if len(action.state.pending) > capacity:
                raise ValueError("evaluation dispatch exceeds bounded reorder capacity")
        return action.state

    def _proposal_terminal_state(
        self,
        state: BranchingState,
        terminals: tuple[BranchTerminal, ...],
    ) -> BranchingState:
        active = {job.identity: job for job in state.batch}
        completed = {
            terminal.job.id: terminal for terminal in state.batch_results
        }
        if not active:
            raise ValueError("no proposal batch is awaiting terminals")
        for terminal in terminals:
            job = active.get(terminal.job.identity)
            if job is None:
                raise ValueError(
                    f"proposal terminal {terminal.job.identity!r} "
                    "does not belong to the active batch"
                )
            if terminal.job != job:
                raise ValueError("proposal terminal does not match its job")
            if terminal.job.id in completed:
                raise ValueError("proposal terminal was already delivered")
            completed[terminal.job.id] = terminal

        batch_results = tuple(
            sorted(completed.values(), key=lambda item: item.job.id)
        )
        batch = tuple(sorted(state.batch, key=lambda item: item.id))
        if not self.pipeline and any(job.id not in completed for job in batch):
            return replace(
                state, batch_results=batch_results
            )

        # Only the remaining batch participates: results include earlier
        # committed batches as well as terminals buffered beyond a gap.
        ordered: list[BranchTerminal] = []
        for job in batch:
            if job.id not in completed:
                break
            ordered.append(completed[job.id])
        if not ordered:
            return replace(state, batch_results=batch_results)
        seen = list(state.seen)
        counts = self._counts(state)
        queued = list(state.queued)
        refused = list(state.refused)
        next_evaluation = state.next_evaluation
        # A refusal may have committed in an earlier prefix (or evaluation).
        # Drain admitted work, but never restart the cleared evaluation queue.
        stopped = state.stop_reason == "native_call_budget"
        rejected = state.rejected
        duplicates = state.duplicates
        load = self._evaluation_load(state)
        stop_reason = state.stop_reason

        for terminal in ordered:
            job = terminal.job
            if terminal.status == "refused":
                refused.append(job)
                stopped = True
                continue
            proposal = _check_proposal(terminal.value)
            if (
                proposal.id != job.id
                or proposal.parent_id != job.parent.id
                or proposal.particle_parent_id != job.particle_parent_id
            ):
                raise ValueError(
                    "proposal result identity does not match its proposal job"
                )
            if not proposal.valid:
                rejected += 1
                continue
            if proposal.key in seen:
                duplicates += 1
                continue
            if load >= self.max_evaluations:
                stop_reason = "evaluation_budget"
                continue
            evaluation = BranchJob(
                phase="evaluate",
                id=next_evaluation,
                generation=state.generation,
                seed=self.evaluation_seed,
                parent=job.parent,
                proposal=proposal,
                slot=job.slot,
                source=proposal.value,
                particle_parent_id=job.particle_parent_id,
            )
            queued.append(evaluation)
            seen.append(proposal.key)
            next_evaluation += 1
            load += 1
            if self.quota_mode == "admitted":
                count_key = self._proposal_count_key(job)
                counts[count_key] = counts.get(count_key, 0) + 1

        if stopped:
            stop_reason = "native_call_budget"
            queued.clear()
        return replace(
            state,
            next_evaluation=next_evaluation,
            counts=tuple(sorted(counts.items())),
            batch=batch[len(ordered):],
            batch_results=batch_results,
            queued=tuple(queued),
            refused=tuple(refused),
            seen=tuple(seen),
            duplicates=duplicates,
            rejected=rejected,
            stop_reason=stop_reason,
        )

    def _evaluation_terminal_state(
        self,
        state: BranchingState,
        terminals: tuple[BranchTerminal, ...],
    ) -> BranchingState:
        pending = {job.identity: job for job in state.pending}
        observed: dict[str, BranchTerminal] = {}
        for terminal in terminals:
            job = pending.get(terminal.job.identity)
            if job is None:
                raise ValueError(
                    f"evaluation terminal {terminal.job.identity!r} "
                    "is not pending"
                )
            if terminal.job != job:
                raise ValueError("evaluation terminal does not match its job")
            if terminal.job.identity in observed:
                raise ValueError("evaluation terminal was delivered twice")
            observed[terminal.job.identity] = terminal

        ordered = tuple(
            sorted(observed.values(), key=lambda item: item.job.id)
        )
        remain = tuple(
            job for job in state.pending if job.identity not in observed
        )
        records = list(state.records)
        frontier = list(state.frontier)
        refused = list(state.refused)
        seen = list(state.seen)
        completed_ids = {member.id for member in records}
        stop_reason = state.stop_reason
        stopped = False
        mcts = state.mcts
        feynman_kac = state.feynman_kac

        for terminal in ordered:
            job = terminal.job
            if terminal.status == "refused":
                refused.append(job)
                stopped = True
                continue
            member = _check_member(
                terminal.value, label="completed evaluation value"
            )
            if member.id != job.id:
                raise ValueError(
                    "evaluation result ID does not match its evaluation job"
                )
            if self.algorithm in ("feynman_kac", "mcts"):
                member = replace(
                    member,
                    parent_id=None if job.parent is None else job.parent.id,
                    generation=job.generation,
                    particle_parent_id=job.particle_parent_id,
                )
            if self.algorithm == "mcts":
                expected_parent = None if job.parent is None else job.parent.id
                if member.parent_id != expected_parent:
                    raise ValueError("MCTS evaluated member lost its tree parent identity")
                mcts = self._mcts_record_evaluation(mcts, job, member)
            elif self.algorithm == "feynman_kac":
                expected_parent = None if job.parent is None else job.parent.id
                if (member.parent_id != expected_parent
                        or member.particle_parent_id != job.particle_parent_id):
                    raise ValueError("Feynman-Kac evaluated member lost particle ancestry")
                if job.proposal is None:
                    if feynman_kac is None or feynman_kac.particles:
                        raise ValueError("Feynman-Kac root population was already initialized")
                    feynman_kac = FeynmanKacState(
                        particles=tuple(
                            FeynmanKacParticle(
                                id=index, member_id=member.id,
                                weight=1.0 / self.width, ancestor_id=None,
                            )
                            for index in range(self.width)
                        ),
                        next_particle_id=self.width,
                    )
            if job.proposal is not None:
                if member.key != job.proposal.key:
                    raise ValueError(
                        "evaluation result key differs from its admitted proposal"
                    )
                if member.key not in state.seen:
                    raise ValueError("evaluation result was not admitted")
            else:
                if job.id != 0 or member.key in state.seen:
                    raise ValueError("invalid root evaluation identity")
                seen.append(member.key)
            if member.id in completed_ids:
                raise ValueError("evaluation result ID was already recorded")
            records.append(member)
            frontier.append(member)
            completed_ids.add(member.id)

        if stopped:
            stop_reason = "native_call_budget"
        archive = state.elitist_archive
        if self.algorithm == "beam":
            # Rank observations, not the selected parents. Hard gates still
            # apply to selection and rescue, including for archived members.
            pool = tuple(records) if archive is None else (*archive, *records[len(state.records):])
            archive = _default_selection(pool, self.beam.elitist_archive_size or self.width)
        return replace(
            state,
            elitist_archive=archive,
            records=tuple(sorted(records, key=lambda member: member.id)),
            frontier=tuple(sorted(frontier, key=lambda member: member.id)),
            pending=remain,
            prediction_done=tuple(item for item in state.prediction_done
                                  if item in {job.id for job in remain}),
            score_admitted=tuple(item for item in state.score_admitted
                                 if item in {job.id for job in remain}),
            score_done=tuple(item for item in state.score_done
                             if item in {job.id for job in remain}),
            queued=() if stopped else state.queued,
            seen=tuple(seen),
            refused=tuple(refused),
            stop_reason=stop_reason,
            mcts=mcts,
            feynman_kac=feynman_kac,
        )

    @staticmethod
    def _mcts_record_evaluation(
        state: MCTSTreeState | None, job: BranchJob, member: BranchMember,
    ) -> MCTSTreeState:
        if state is None:
            raise ValueError("MCTS evaluation has no tree state")
        nodes = list(state.nodes)
        by_id = {node.member_id: index for index, node in enumerate(nodes)}
        if member.id in by_id:
            raise ValueError("MCTS evaluation duplicates a tree node")
        parent_id = None if job.parent is None else job.parent.id
        if parent_id is not None:
            try:
                index = by_id[parent_id]
            except KeyError:
                raise ValueError("MCTS evaluation parent is absent from the tree") from None
            parent = nodes[index]
            nodes[index] = replace(parent, children=parent.children + (member.id,))
        nodes.append(MCTSTreeNode(member_id=member.id, parent_id=parent_id))
        cursor: int | None = member.id
        while cursor is not None:
            index = by_id.get(cursor)
            if index is None:
                index = len(nodes) - 1
                if nodes[index].member_id != cursor:
                    raise ValueError("MCTS backpropagation reached a missing node")
                by_id[cursor] = index
            node = nodes[index]
            nodes[index] = replace(
                node, visits=node.visits + 1,
                value_sum=node.value_sum + float(member.score),
            )
            cursor = node.parent_id
        return MCTSTreeState(tuple(nodes))

    def tell(
        self,
        state: BranchingState,
        event: BranchEvent,
    ) -> BranchingState:
        self._validate_state(state)
        if not isinstance(event, BranchEvent):
            raise TypeError("BranchingPolicy.tell requires BranchEvent")
        if (event.prediction_done or event.score_admitted or event.score_done
                or event.credit_epoch is not None):
            if not self.score_queue_size:
                raise ValueError("Stage acknowledgements require separate Score credits")
            pending_ids = {job.id for job in state.pending}
            for values in (event.prediction_done, event.score_admitted, event.score_done):
                if (not isinstance(values, tuple) or any(type(item) is not int for item in values)
                        or tuple(sorted(set(values))) != values or not set(values) <= pending_ids):
                    raise ValueError("Stage acknowledgement does not match pending evaluation")
            if event.credit_epoch is not None:
                if type(event.credit_epoch) is not int or event.credit_epoch != state.credit_epoch + 1:
                    raise ValueError("Credit recovery must advance exactly one live epoch")
                # Admission is process-local occupancy, not paid completion.
                # Reconstructed Score may admit raw jobs in a different order.
                predicted, admitted, scored = event.prediction_done, event.score_admitted, event.score_done
            else:
                predicted = tuple(sorted(set(state.prediction_done) | set(event.prediction_done)))
                admitted = tuple(sorted(set(state.score_admitted) | set(event.score_admitted)))
                scored = tuple(sorted(set(state.score_done) | set(event.score_done)))
            if not set(scored) <= set(admitted) <= set(predicted):
                raise ValueError("Score admission/completion requires verified raw prediction")
            if len(admitted) - len(scored) > self.score_queue_size:
                raise ValueError("Score acknowledgement exceeds capacity")
            state = replace(state, prediction_done=predicted, score_admitted=admitted, score_done=scored,
                            credit_epoch=state.credit_epoch if event.credit_epoch is None else event.credit_epoch)
        terminals = tuple(event.terminals)
        for terminal in terminals:
            _check_terminal(terminal)
        if not terminals:
            return state
        if len({item.job.identity for item in terminals}) != len(terminals):
            raise ValueError("BranchEvent contains duplicate job identities")
        proposals = tuple(
            sorted(
                (
                    terminal
                    for terminal in terminals
                    if terminal.job.phase == "propose"
                ),
                key=lambda terminal: terminal.job.id,
            )
        )
        evaluations = tuple(
            sorted(
                (
                    terminal
                    for terminal in terminals
                    if terminal.job.phase == "evaluate"
                ),
                key=lambda terminal: terminal.job.id,
            )
        )
        if proposals:
            state = self._proposal_terminal_state(state, proposals)
        if evaluations:
            if not state.pending:
                raise ValueError("no evaluation jobs are pending")
            state = self._evaluation_terminal_state(state, evaluations)
        return state

    def _select(self, members: tuple[BranchMember, ...]) -> tuple[BranchMember, ...]:
        eligible = tuple(member for member in members if member.eligible)
        if not eligible:
            return ()
        with span("beam.selection", candidates=len(eligible), width=self.width):
            if self.selection_rule != "score":
                selected = _diverse_selection(eligible, self.width, self.beam, self.member_sequences)
            else:
                selected = self.selection(eligible, self.width)
        if not isinstance(selected, tuple):
            raise TypeError("selection callback must return a tuple")
        by_id = {member.id: member for member in eligible}
        if not selected:
            raise ValueError("selection callback returned no members")
        if len({member.id for member in selected}) != len(selected):
            raise ValueError("selection callback returned duplicate member IDs")
        if len(selected) > self.width:
            raise ValueError("selection callback exceeded beam width")
        if any(
            not isinstance(member, BranchMember)
            or by_id.get(member.id) != member
            for member in selected
        ):
            raise ValueError(
                "selection callback returned a member outside its candidate set"
            )
        return tuple(selected)

    def _finish_beam_generation(
        self, state: BranchingState, selected: tuple[BranchMember, ...], reason: str | None,
    ) -> tuple[BranchingState, tuple[BranchMember, ...], str | None]:
        options = self.beam
        history = state.generations or ()
        archive = state.elitist_archive
        if archive is None:  # v1 checkpoint from before archive tracking
            archive = _default_selection(state.records, options.elitist_archive_size or self.width)
        best = archive[0].score if archive else None
        previous = history[-1].best_score if history else None
        stagnant = 0
        if previous is not None and (best is None or best <= previous + options.stagnation_min_delta):
            stagnant = state.stagnant_generations + 1
        if (selected and reason is None and options.max_stagnant_generations is not None
                and stagnant >= options.max_stagnant_generations):
            reason = "stagnant_generations_exhausted"

        anneal = options.stagnation_anneal_after
        # Advisory only: the mutation owner still enforces stages.*.mutation_num.
        hint = 1 if anneal is not None and stagnant >= anneal else None
        rescue_reason = rescued_id = None
        if (reason is None and options.stagnation_ancestor_rescue
                and stagnant == (anneal or 1)):
            active = {item.id for item in selected}
            historical = (
                item for item in state.records
                if item.eligible and item.id not in active and item.id < history[-1].next_evaluation
            )
            frontier = None
            rescue_reason = "no_diverse_ancestor"
            for ancestor in sorted(historical, key=lambda item: (-item.score, item.id)):
                if frontier is None:
                    frontier = [_required_sequences(item, self.member_sequences) for item in selected]
                parts = _required_sequences(ancestor, self.member_sequences)
                if all(_hamming(parts, other) >= max(1, options.min_beam_hamming) for other in frontier):
                    # Backfilled parents need not be in score order.
                    if len(selected) == self.width:
                        worst = min(selected, key=lambda item: (item.score, -item.id))
                        selected = tuple(item for item in selected if item.id != worst.id)
                    selected += (ancestor,)
                    rescued_id = ancestor.id
                    rescue_reason = "ancestor_rescued"
                    break

        distances = _frontier_distances(selected, self.member_sequences)
        row = BeamGeneration(
            generation=state.generation,
            next_evaluation=state.next_evaluation,
            frontier_ids=tuple(item.id for item in selected),
            frontier_pairwise_hamming_mean=sum(distances) / len(distances) if distances else None,
            frontier_pairwise_hamming_min=min(distances, default=None),
            best_score=best,
            stagnant_generations=stagnant,
            elitist_archive=tuple((item.id, item.score) for item in archive),
            proposal_step_hint=hint,
            rescue_reason=rescue_reason,
            rescued_member_id=rescued_id,
            stop_reason=reason,
        )
        return replace(state, generations=history + (row,), elitist_archive=archive), selected, reason

    def _advance_generation(self, state: BranchingState) -> BranchingState:
        if self.algorithm == "feynman_kac":
            state = self._resample_feynman_kac(state)
            selected = tuple(
                next(member for member in state.records if member.id == particle.member_id)
                for particle in state.feynman_kac.particles
            )
            selected = tuple({member.id: member for member in selected}.values())
        elif self.algorithm == "mcts":
            tree = state.mcts
            by_id = {node.member_id: node for node in tree.nodes}
            members = {member.id: member for member in state.records}
            leaves = tuple(
                members[node.member_id] for node in tree.nodes
                if not node.children and members[node.member_id].eligible
            )
            selected = tuple(sorted(
                leaves, key=lambda item: (
                    -by_id[item.id].visits,
                    -(by_id[item.id].value_sum / by_id[item.id].visits
                      if by_id[item.id].visits else item.score),
                    item.id,
                ),
            )[:self.width])
        else:
            contexts = {item.comparison_context for item in (*state.records, *state.frontier)
                        if item.comparison_context is not None}
            if len(contexts) > 1:
                raise ValueError("comparison_context mismatch requires explicit reassessment")
            candidates = (
                state.records if self.archive_selection else state.frontier
            )
            selected = self._select(candidates)
        reason = state.stop_reason
        if not selected:
            reason = reason or "no_feasible_parent"
        elif reason is None:
            if (
                self.max_generations is not None
                and state.generation >= self.max_generations
            ):
                reason = "generation_limit"
            elif self._evaluation_load(state) >= self.max_evaluations:
                reason = "evaluation_budget"
            elif self._proposal_request_budget_reached(state):
                reason = "native_call_budget"
            elif state.proposals >= self.proposal_cap:
                reason = "proposal_cap"
            elif self.algorithm == "mcts" and self._mcts_parent(state) is None:
                reason = "no_expandable_mcts_node"
        if self.algorithm == "beam":
            state, selected, reason = self._finish_beam_generation(state, selected, reason)
        if reason is not None:
            return replace(
                state,
                frontier=selected,
                stop_reason=reason,
                finished=True,
            )
        return replace(
            state,
            generation=state.generation + 1,
            records=state.records,
            frontier=selected,
            parents=selected,
            counts=(),
            batch=(),
            batch_results=(),
            queued=(),
            pending=(),
            prediction_done=(),
            score_admitted=(),
            score_done=(),
            duplicates=state.duplicates,
            rejected=state.rejected,
            stop_reason=None,
            finished=False,
        )

    def _resample_feynman_kac(self, state: BranchingState) -> BranchingState:
        population = state.feynman_kac
        if population is None:
            raise ValueError("Feynman-Kac generation has no particle population")
        members = {member.id: member for member in state.records}
        children_by_particle: dict[int, list[BranchMember]] = {
            particle.id: [] for particle in population.particles
        }
        for member in state.frontier:
            if (member.generation == state.generation
                    and member.particle_parent_id in children_by_particle):
                children_by_particle[member.particle_parent_id].append(member)
        candidates: list[tuple[FeynmanKacParticle, BranchMember]] = []
        for particle in population.particles:
            member = members.get(particle.member_id)
            if member is None:
                raise ValueError("Feynman-Kac particle refers to a missing evaluated member")
            children = [child for child in children_by_particle[particle.id] if child.eligible]
            if children:
                candidates.extend((
                    FeynmanKacParticle(
                        id=population.next_particle_id + len(candidates),
                        member_id=child.id, weight=1.0,
                        ancestor_id=particle.id,
                    ),
                    child,
                ) for child in children)
            elif member.eligible:
                candidates.append((particle, member))
        if not candidates:
            return replace(
                state,
                feynman_kac=FeynmanKacState(
                    resampling_ancestry=population.resampling_ancestry,
                    next_particle_id=population.next_particle_id,
                ),
            )
        if not state.records:
            raise ValueError("Feynman-Kac resampling has no evaluated evidence")
        old_population = {particle.id: particle for particle in population.particles}
        if not any(particle.id not in old_population for particle, _ in candidates):
            # A root-only population, or a generation without any accepted new
            # offspring, is already represented by its existing equal-mass
            # particles. Do not manufacture resampling ancestry for a no-op.
            return state
        log_weights = []
        for particle, member in candidates:
            source_id = (
                particle.id if particle.id in old_population
                else particle.ancestor_id
            )
            source = old_population.get(source_id)
            if source is None:
                raise ValueError("Feynman-Kac candidate has no parent particle")
            source_member = members[source.member_id]
            offspring = children_by_particle.get(source.id, ())
            split = len([child for child in offspring if child.eligible])
            if split > 1 and particle.member_id != source.member_id:
                base_log_weight = math.log(source.weight) - math.log(split)
            else:
                base_log_weight = math.log(source.weight)
            log_weights.append(
                base_log_weight + float(self.inverse_temperature)
                * (member.score - source_member.score)
            )
        peak = max(log_weights)
        log_weights = tuple(value - peak for value in log_weights)
        weights = feynman_kac_weights(log_weights)
        weighted = tuple(
            replace(particle, weight=weight)
            for (particle, _member), weight in zip(candidates, weights, strict=True)
        )
        candidate_ancestry = tuple(
            (particle.id, particle.ancestor_id)
            for particle, _member in candidates
            if particle.id not in old_population
        )
        ancestry_indices = systematic_resample(
            weights, size=self.width, seed=self.seed, generation=state.generation,
        )
        resampled = []
        ancestry = []
        next_id = max(
            population.next_particle_id + len(candidates),
            max((item.id for item in population.particles), default=-1) + 1,
        )
        for index in ancestry_indices:
            ancestor = weighted[index]
            member = candidates[index][1]
            particle_id = next_id + len(resampled)
            resampled.append(FeynmanKacParticle(
                id=particle_id, member_id=member.id, weight=1.0 / len(ancestry_indices),
                ancestor_id=ancestor.id,
            ))
            ancestry.append((particle_id, ancestor.id))
        next_id += len(resampled)
        next_population = FeynmanKacState(
            particles=tuple(resampled), weighted_particles=weighted,
            resampling_ancestry=(
                population.resampling_ancestry + candidate_ancestry + tuple(ancestry)
            ),
            next_particle_id=next_id,
        )
        return replace(state, feynman_kac=next_population)

    def finished(self, state: BranchingState) -> bool:
        self._validate_state(state)
        return state.finished

    def selected(self, state: BranchingState) -> BranchingState:
        self._validate_state(state)
        if not state.finished:
            raise ValueError("branching policy has not finished")
        return state


__all__ = ["BranchingPolicy"]

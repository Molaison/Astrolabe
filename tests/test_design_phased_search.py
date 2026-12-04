from __future__ import annotations

import random

import pytest

from astrolabe.design.phased_search import PhasedBeamSearchPolicy
from astrolabe.design.store import DataStore
from astrolabe.design.types import (
    Assessment,
    Assignment,
    Blob,
    Domain,
    Evidence,
    History,
    InputManifest,
    Polymer,
    Proposal,
    Scored,
    TrialOutcome,
    key_for,
    make_candidate,
    make_system,
)


INPUTS = InputManifest(key_for(("phased-test-input/v1",)), ())
HISTORY = History(key_for(("phased-test-history/v1",)), ())
TOPOLOGY = Blob(key_for(("phased-test-topology/v1",)), "phased-test-topology/v1")
SYSTEM = make_system(
    variables=("chain",),
    occurrences=(),
    topology=TOPOLOGY,
    domains=(Domain("chain", (0,), (), None),),
)


def candidate(*tokens: str):
    return make_candidate(
        SYSTEM,
        (Assignment("chain", Polymer("protein", tuple(tokens), ())),),
    )


def scored(value: candidate, objective: float, *, gate: bool = True) -> Scored:
    evidence = Evidence(
        identity=key_for(("phased-test-evidence/v1", value.identity)),
        evaluated_candidate=value.identity,
        artifacts=(),
        measurements=(),
        inputs=INPUTS,
    )
    assessment = Assessment(
        evidence=evidence.identity,
        objective_revision=key_for(("phased-test-objective/v1",)),
        history_revision=HISTORY.revision,
        values=(float(objective),),
        gates=(("valid", gate),),
        inputs=INPUTS,
    )
    return Scored(value, evidence, assessment)


ROOT_CANDIDATE = candidate("A", "C", "D")
ROOT = scored(ROOT_CANDIDATE, 1.0)


def proposal(parent: Scored, child) -> Proposal:
    return Proposal(
        identity=key_for(
            ("phased-test-proposal/v1", parent.candidate.identity, child.identity)
        ),
        parents=(parent.candidate.identity,),
        base=parent.candidate.identity,
        candidate=child,
        used_evidence=(parent.evidence.identity,),
        protocol=key_for(("phased-test-proposal-protocol/v1",)),
    )


def outcome(work, *, proposals=(), children=(), status="completed") -> TrialOutcome:
    return TrialOutcome(
        work.identity,
        status,
        tuple(proposals),
        tuple(children),
        (),
    )


def policy(**overrides) -> PhasedBeamSearchPolicy:
    options = dict(
        width=2,
        proposals_per_parent=2,
        max_evaluations=8,
        proposal_cap=8,
        seed=71,
        evaluation_seed=19,
        directions=("max",),
        expansion="round_robin",
    )
    options.update(overrides)
    return PhasedBeamSearchPolicy(**options)


def test_replicate_parent_label_uses_global_admission_not_frontier_index() -> None:
    current = policy(
        width=2,
        proposals_per_parent=2,
        max_evaluations=4,
        proposal_cap=20,
    )
    state = current.start((ROOT,))
    children = (
        scored(candidate("A", "C", "E"), 1.0),
        scored(candidate("A", "D", "E"), 2.0),
    )

    for child in children:
        proposal_work = current.ask(state, HISTORY, capacity=1)[0]
        state = current.tell(
            state,
            (
                outcome(
                    proposal_work,
                    proposals=(proposal(proposal_work.parents[0], child.candidate),),
                ),
            ),
        )
        evaluation_work = current.ask(state, HISTORY, capacity=1)[0]
        state = current.tell(
            state,
            (outcome(evaluation_work, children=(child,)),),
        )

    assert state.generation == 2
    assert state.frontier[0] == children[1]
    assert state.admission_ordinals == (
        (ROOT_CANDIDATE.identity.digest, 0),
        (children[0].candidate.identity.digest, 1),
        (children[1].candidate.identity.digest, 2),
    )

    proposal_work = current.ask(state, HISTORY, capacity=1)[0]
    assert proposal_work.parents[0] == children[1]
    assert proposal_work.sample.replicate == (
        "generation_0002_parent_0002_proposal_00"
    )
    next_candidate = candidate("C", "D", "E")
    state = current.tell(
        state,
        (
            outcome(
                proposal_work,
                proposals=(proposal(children[1], next_candidate),),
            ),
        ),
    )
    evaluation_work = current.ask(state, HISTORY, capacity=1)[0]
    assert evaluation_work.parents[0] == children[1]
    assert evaluation_work.sample.replicate == (
        "generation_0002_parent_0002_proposal_00_evaluate"
    )

    store = DataStore()
    restored = store.get(store.put(state, current.codec), current.codec)
    assert restored.admission_ordinals == state.admission_ordinals


def test_interrupted_evaluation_resumes_same_work_and_does_not_reissue() -> None:
    current = policy()
    state = current.start((ROOT,))
    proposal_work = current.ask(state, HISTORY, capacity=1)[0]
    child_candidate = candidate("A", "C", "E")
    state = current.tell(
        state,
        (outcome(proposal_work, proposals=(proposal(ROOT, child_candidate),)),),
    )

    store = DataStore()
    checkpoint = store.put(state, current.codec)
    pending = current.ask(store.get(checkpoint, current.codec), HISTORY, capacity=1)[0]
    resumed_state = store.get(checkpoint, current.codec)
    assert current.ask(resumed_state, HISTORY, capacity=1) == (pending,)

    resumed_state = current.tell(
        resumed_state,
        (outcome(pending, children=(scored(child_candidate, 2.0),)),),
    )
    next_work = current.ask(resumed_state, HISTORY, capacity=1)[0]
    assert next_work.identity != pending.identity
    assert next_work.stage == "propose"


def test_wrong_stale_and_duplicate_outcome_ids_are_rejected() -> None:
    current = policy()
    state = current.start((ROOT,))
    proposal_work = current.ask(state, HISTORY, capacity=1)[0]
    wrong = TrialOutcome("wrong", "completed", (), (), ())
    with pytest.raises(ValueError, match="outside"):
        current.tell(state, (wrong,))

    child_candidate = candidate("A", "C", "E")
    state = current.tell(
        state,
        (outcome(proposal_work, proposals=(proposal(ROOT, child_candidate),)),),
    )
    evaluation_work = current.ask(state, HISTORY, capacity=1)[0]
    state = current.tell(
        state,
        (outcome(evaluation_work, children=(scored(child_candidate, 2.0),)),),
    )
    with pytest.raises(ValueError, match="more than once"):
        current.tell(
            state,
            (outcome(proposal_work, proposals=(proposal(ROOT, child_candidate),)),),
        )


def test_failed_evaluation_does_not_increment_completed_count_or_retry() -> None:
    current = policy()
    state = current.start((ROOT,))
    proposal_work = current.ask(state, HISTORY, capacity=1)[0]
    child_candidate = candidate("A", "C", "E")
    state = current.tell(
        state,
        (outcome(proposal_work, proposals=(proposal(ROOT, child_candidate),)),),
    )
    evaluation_work = current.ask(state, HISTORY, capacity=1)[0]
    before = state
    state = current.tell(
        state,
        (outcome(evaluation_work, status="failed"),),
    )

    assert state.evaluations == before.evaluations == 1
    next_work = current.ask(state, HISTORY, capacity=1)[0]
    assert next_work.stage == "propose"
    assert next_work.identity != evaluation_work.identity
    with pytest.raises(ValueError, match="more than once"):
        current.tell(state, (outcome(evaluation_work, status="failed"),))


def test_policy_transitions_do_not_mutate_global_random_state() -> None:
    current = policy()
    before = random.getstate()
    state = current.start((ROOT,))
    proposal_work = current.ask(state, HISTORY, capacity=1)[0]
    child_candidate = candidate("A", "C", "E")
    state = current.tell(
        state,
        (outcome(proposal_work, proposals=(proposal(ROOT, child_candidate),)),),
    )
    evaluation_work = current.ask(state, HISTORY, capacity=1)[0]
    state = current.tell(
        state,
        (outcome(evaluation_work, children=(scored(child_candidate, 2.0),)),),
    )
    current.finished(state)
    current.selected(state)

    assert random.getstate() == before

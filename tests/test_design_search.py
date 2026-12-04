from __future__ import annotations

import pytest

from astrolabe.design.search import (
    BeamSearchPolicy,
    PopulationSearchPolicy,
    TrajectorySearchPolicy,
)
from astrolabe.design.types import (
    Assessment,
    Candidate,
    Evidence,
    History,
    InputManifest,
    Scored,
    TrialOutcome,
    key_for,
)


INPUTS = InputManifest(key_for(("test-input/v1",)), ())
HISTORY = History(key_for(("empty-history/v1",)), ())


def _scored(
    label: str,
    values: tuple[float, ...],
    *,
    gates: tuple[tuple[str, bool], ...] = (),
) -> Scored:
    system = key_for(("system/v1", "search-test"))
    candidate = Candidate(
        identity=key_for(("candidate/v1", system, label)),
        system=system,
        assignments=(),
    )
    evidence = Evidence(
        identity=key_for(("evidence/v1", candidate.identity)),
        evaluated_candidate=candidate.identity,
        artifacts=(),
        measurements=(),
        inputs=INPUTS,
    )
    assessment = Assessment(
        evidence=evidence.identity,
        objective_revision=key_for(("objective/v1", len(values))),
        history_revision=HISTORY.revision,
        values=tuple(float(value) for value in values),
        gates=tuple(gates),
        inputs=INPUTS,
    )
    return Scored(candidate, evidence, assessment)


def _outcome(work_id: str, *children: Scored, status: str = "completed") -> TrialOutcome:
    return TrialOutcome(work_id, status, (), tuple(children), ())


def test_explicit_directions_gate_rejection_and_stable_ties() -> None:
    policy = PopulationSearchPolicy(
        rounds=1,
        width=3,
        offspring=1,
        max_work=10,
        seed=7,
        directions=("max", "min"),
    )
    low_first = _scored("low-first", (1.0, 9.0))
    better_second = _scored("better-second", (2.0, 9.0))
    tied = _scored("tied", (3.0, 8.0))
    best_second = _scored("best-second", (3.0, 8.0))
    gated_high = _scored("gated-high", (99.0, 0.0), gates=(("pose", False),))

    selected = policy.start((low_first, gated_high, tied, best_second, better_second)).frontier

    assert selected == (tied, best_second, better_second)
    reversed_state = policy.start((best_second, tied))
    assert reversed_state.frontier[:2] == (best_second, tied)


def test_partial_tell_keeps_frozen_batch_and_recharges_each_work_once() -> None:
    policy = TrajectorySearchPolicy(
        rounds=2,
        offspring=4,
        max_work=6,
        seed=5,
        directions=("max",),
    )
    state = policy.start((_scored("root", (0.0,)),))
    first_two = policy.ask(state, HISTORY, capacity=2)
    assert state.round_target == 4

    state = policy.tell(
        state,
        (
            _outcome(first_two[0].identity, _scored("one", (1.0,))),
            _outcome(first_two[1].identity, _scored("two", (2.0,))),
        ),
    )
    assert state.used == 3
    assert state.round == 0
    remaining = policy.ask(state, HISTORY, capacity=10)
    assert len(remaining) == 2
    assert {work.identity for work in remaining}.isdisjoint(
        {work.identity for work in first_two}
    )
    with pytest.raises(ValueError, match="more than once"):
        policy.tell(
            state,
            (_outcome(first_two[0].identity, _scored("again", (9.0,))),),
        )


def test_failure_and_duplicate_children_consume_work_not_prediction_budget() -> None:
    policy = BeamSearchPolicy(
        rounds=1,
        width=2,
        offspring=2,
        max_work=4,
        seed=13,
        directions=("max",),
        root_counts_budget=False,
    )
    root = _scored("root", (1.0,))
    state = policy.start((root,))
    works = policy.ask(state, HISTORY, capacity=10)

    state = policy.tell(
        state,
        (
            _outcome(works[0].identity, _scored("duplicate", (2.0,))),
            _outcome(works[1].identity, _scored("duplicate", (2.0,))),
        ),
    )

    assert state.used == 2
    assert state.deduplicated_children == 1
    assert len(state.frontier) == 2  # retained root plus one unique child
    assert state.status_counts == (
        ("completed", 2),
        ("failed", 0),
        ("unknown", 0),
        ("refused", 0),
    )
    failed_policy = TrajectorySearchPolicy(
        rounds=1,
        offspring=1,
        max_work=1,
        seed=17,
        directions=("max",),
        root_counts_budget=False,
    )
    failed_state = failed_policy.start((root,))
    work = failed_policy.ask(failed_state, HISTORY, capacity=1)[0]
    failed_state = failed_policy.tell(
        failed_state,
        (_outcome(work.identity, status="failed"),),
    )
    assert failed_state.used == 1
    assert failed_policy.finished(failed_state)
    assert dict(failed_state.status_counts)["failed"] == 1


def test_unknown_is_terminal_for_the_policy_and_never_auto_retried() -> None:
    policy = BeamSearchPolicy(
        rounds=2,
        width=1,
        offspring=1,
        max_work=2,
        seed=19,
        directions=("max",),
        root_counts_budget=False,
    )
    state = policy.start((_scored("root", (1.0,)),))
    work = policy.ask(state, HISTORY, capacity=1)[0]
    state = policy.tell(state, (_outcome(work.identity, status="unknown"),))
    next_work = policy.ask(state, HISTORY, capacity=1)[0]

    assert state.used == 1
    assert state.round == 1
    assert next_work.identity != work.identity
    assert dict(state.status_counts)["unknown"] == 1

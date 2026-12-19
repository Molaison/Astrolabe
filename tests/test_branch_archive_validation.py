"""Archive validation remains exact for long, tied and out-of-order histories."""
from dataclasses import replace
from random import Random

import pytest

from astrolabe.design.branch_types import BranchMember, BranchingState, branch_codec
from astrolabe.design.branching import BranchingPolicy
from astrolabe.design.types import Blob, Key


def _state(width):
    policy = BranchingPolicy(
        width=width, proposals_per_parent=1, max_evaluations=512,
        proposal_cap=512, seed=7, evaluation_seed=11,
    )
    ids = list(range(257))
    Random(304).shuffle(ids)
    records = tuple(
        BranchMember(i, str(i), Blob(Key(str(i)), "data"), i % 9 - 4, eligible=i % 2 == 0)
        for i in ids
    )
    archive = tuple(sorted(records, key=lambda item: (-item.score, item.id))[:width])
    state = BranchingState(next_evaluation=len(records), records=records, elitist_archive=archive)
    codec = branch_codec(BranchingState)
    return policy, codec.decode(codec.encode(state))


@pytest.mark.parametrize("width", [1, 8, 128, 129, 300])
def test_restored_archive_matches_exact_full_ranking(width):
    policy, state = _state(width)
    assert not policy.finished(state)
    assert not policy.finished(replace(state, elitist_archive=None))
    best, *tail = state.elitist_archive
    # A matching score and identifier alone do not prove member identity.
    wrong_payload = replace(best, value=Blob(Key("wrong"), "data"))
    with pytest.raises(ValueError, match="elitist_archive"):
        policy.finished(replace(state, elitist_archive=(wrong_payload, *tail)))


def test_reused_archive_rechecks_changed_history():
    policy, state = _state(8)
    assert not policy.finished(state)
    rows = list(state.records)
    index = next(i for i, member in enumerate(rows) if member not in state.elitist_archive)
    rows[index] = replace(rows[index], score=100)
    with pytest.raises(ValueError, match="elitist_archive"):
        policy.finished(replace(state, records=tuple(rows)))


@pytest.mark.parametrize("field", ["parent_id", "generation", "particle_parent_id"])
@pytest.mark.parametrize("invalid", [True, -1, 0.0])
def test_invalid_history_metadata_is_rejected_even_outside_archive(field, invalid):
    policy, state = _state(8)
    outside = next(m for m in state.records if m not in state.elitist_archive)
    rest = tuple(m for m in state.records if m != outside)
    row = replace(outside, **{field: invalid})
    with pytest.raises(ValueError, match=field):
        policy.finished(replace(state, records=(row, *rest)))

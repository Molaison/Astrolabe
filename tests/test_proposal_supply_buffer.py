"""Tests for framework-wide anti-starvation proposal buffering & generalized prefetch."""

from __future__ import annotations

import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.mutators.proposal_batch import (
    TrajectoryProposalSupply,
    _prefetch_capability,
    _prefetch_compatible,
)
from astrolabe.mutators.proposal_contract import AliasProposal
from astrolabe.mutators.proposal_prefetch import (
    FrozenCpuProposal, FrozenGenericProposal, ProposalPrefetch,
)
from astrolabe.mutators.proposal_supply_buffer import (
    AsyncProposalPrefetcher,
    SameParentProposalBuffer,
    derive_proposal_seed,
)


def test_derive_proposal_seed_is_deterministic_and_isolated_from_global_rng():
    py_state = random.getstate()
    np_state = np.random.get_state()

    s0_a = derive_proposal_seed(42, ("parent-A", 1), 0)
    s1_a = derive_proposal_seed(42, ("parent-A", 1), 1)
    s0_b = derive_proposal_seed(42, ("parent-B", 1), 0)

    # Mutate global RNG and verify identical derivation
    random.seed(999999)
    np.random.seed(999999)
    assert derive_proposal_seed(42, ("parent-A", 1), 0) == s0_a
    assert derive_proposal_seed(42, ("parent-A", 1), 1) == s1_a
    assert derive_proposal_seed(42, ("parent-B", 1), 0) == s0_b
    assert len({s0_a, s1_a, s0_b}) == 3

    # Verify pure seed derivation itself does not touch global RNG state
    random.setstate(py_state)
    np.random.set_state(np_state)
    _ = derive_proposal_seed(123, {"seq": "ACDEF"}, 7)
    assert random.getstate() == py_state
    after_np = np.random.get_state()
    assert after_np[0] == np_state[0]
    assert np.array_equal(after_np[1], np_state[1])
    assert after_np[2:] == np_state[2:]


def test_same_parent_buffer_fifo_batch_and_invalidation_on_accept():
    batch_calls = []

    def batch_producer(parent_key, count, seed):
        batch_calls.append((parent_key, count, seed))
        rng = np.random.default_rng(seed)
        return [(parent_key, int(rng.integers(0, 10**9)), i) for i in range(count)]

    buf = SameParentProposalBuffer(batch_producer=batch_producer, batch_size=4, base_seed=7)

    # Reject streak on parent P1: 1 batch call serves 4 FIFO proposals
    seen_p1 = [buf.next_proposal("P1") for _ in range(4)]
    assert len(batch_calls) == 1
    assert [item[0] for item in seen_p1] == ["P1"] * 4
    assert [item[2] for item in seen_p1] == [0, 1, 2, 3]
    tel = buf.telemetry()
    assert tel.buffer_misses == 1
    assert tel.buffer_hits == 3
    assert tel.refill_count == 1
    assert tel.invalidations == 0

    # Start second batch on P1, consume 1, leaving 3 buffered
    fifth = buf.next_proposal("P1")
    assert fifth[0] == "P1" and fifth[2] == 0
    assert buf.peek_depth("P1") == 3
    assert buf.peek_depth("P2") == 0

    # ACCEPT -> parent switches to P2: all 3 stale P1 proposals discarded immediately
    first_p2 = buf.next_proposal("P2")
    assert first_p2[0] == "P2"
    assert first_p2[2] == 0
    tel2 = buf.telemetry()
    assert tel2.invalidations == 1
    assert tel2.proposals_wasted_on_accept == 3
    assert tel2.refill_count == 3


def test_same_parent_buffer_rng_stepper_matches_serial_chain():
    def stepper(parent_key, state):
        rng = random.Random(state)
        value = rng.randint(0, 10**9)
        next_state = rng.getrandbits(64)
        return (parent_key, value), next_state

    # Reference serial chain
    state = derive_proposal_seed(11, "P1", 0)
    expected = []
    for _ in range(6):
        item, state = stepper("P1", state)
        expected.append(item)

    sync_buf = SameParentProposalBuffer(rng_stepper=stepper, batch_size=3, base_seed=11)
    assert [sync_buf.next_proposal("P1") for _ in range(6)] == expected

    with AsyncProposalPrefetcher(rng_stepper=stepper, batch_size=3, max_buffer_size=6, base_seed=11) as async_buf:
        assert [async_buf.next_proposal("P1") for _ in range(6)] == expected


def test_async_prefetcher_eliminates_starvation_on_slow_batch_mutator():
    """50ms batch mutator (4 proposals/batch) + 30ms evaluator -> ~0ms starvation on reject streak."""
    mutator_s = 0.050
    evaluator_s = 0.030
    steps = 10

    def slow_batch_mutator(parent_key, count, seed):
        time.sleep(mutator_s)
        return [(parent_key, seed, i) for i in range(count)]

    # Baseline: synchronous K=1 generation (50ms mutator + 30ms evaluator every step)
    baseline_starvation_ns = 0
    t0 = time.monotonic()
    for step in range(steps):
        w0 = time.monotonic_ns()
        _ = slow_batch_mutator("P1", 1, step)
        baseline_starvation_ns += time.monotonic_ns() - w0
        time.sleep(evaluator_s)
    baseline_elapsed_ms = (time.monotonic() - t0) * 1000.0
    baseline_starvation_ms = baseline_starvation_ns / 1_000_000.0

    # Prefetched: async batch prefetcher overlaps 50ms refill with 4 x 30ms = 120ms evaluation
    t1 = time.monotonic()
    with AsyncProposalPrefetcher(
        batch_producer=slow_batch_mutator,
        batch_size=4,
        low_watermark=2,
        max_buffer_size=8,
        base_seed=101,
    ) as prefetcher:
        seen = []
        for _ in range(steps):
            proposal = prefetcher.next_proposal("P1")
            seen.append(proposal)
            time.sleep(evaluator_s)
        tel = prefetcher.telemetry()
    prefetch_elapsed_ms = (time.monotonic() - t1) * 1000.0

    assert len(seen) == steps
    assert all(item[0] == "P1" for item in seen)
    # Only the initial cold miss pays the 50ms mutator cost; all subsequent draws hit!
    assert tel.buffer_misses == 1
    assert tel.buffer_hits == steps - 1
    assert tel.starvation_wait_ms < baseline_starvation_ms * 0.25
    assert prefetch_elapsed_ms < baseline_elapsed_ms * 0.65


def test_async_prefetcher_parallel_lookahead_preserves_strict_fifo_and_hides_latency():
    """50ms single-item mutator + 30ms evaluator with 2 workers still delivers strict FIFO order."""
    call_order = []
    call_lock = threading.Lock()

    def slow_out_of_order_mutator(parent_key, seed):
        # Deliberately make even seeds slower than odd seeds to stress FIFO reorder buffer
        delay = 0.055 if (seed & 1) == 0 else 0.035
        time.sleep(delay)
        with call_lock:
            call_order.append((parent_key, seed))
        return (parent_key, seed)

    steps = 8
    expected_seeds = [derive_proposal_seed(55, "P1", i) for i in range(steps)]

    with AsyncProposalPrefetcher(
        producer=slow_out_of_order_mutator,
        batch_size=4,
        low_watermark=2,
        max_buffer_size=6,
        prefetch_workers=2,
        base_seed=55,
    ) as prefetcher:
        got = []
        for _ in range(steps):
            got.append(prefetcher.next_proposal("P1"))
            time.sleep(0.030)
        tel = prefetcher.telemetry()

    # Exact deterministic FIFO seed sequence despite out-of-order completion!
    assert [seed for _, seed in got] == expected_seeds
    # Initial miss + near-zero starvation on remaining steps (compared to 8 * ~45ms = 360ms)
    assert tel.buffer_hits >= steps - 2
    assert tel.starvation_wait_ms < 160.0


def test_async_prefetcher_invalidates_inflight_on_accept_and_never_leaks_stale():
    p1_entered = threading.Event()
    release_p1 = threading.Event()
    produced_parents = []

    def producer(parent_key, seed):
        produced_parents.append(parent_key)
        if parent_key == "P1":
            p1_entered.set()
            release_p1.wait(timeout=3.0)
        return (parent_key, seed)

    with AsyncProposalPrefetcher(
        producer=producer,
        batch_size=2,
        low_watermark=1,
        max_buffer_size=4,
        prefetch_workers=2,
        base_seed=9,
    ) as prefetcher:
        prefetcher.warm("P1")
        assert p1_entered.wait(timeout=2.0)

        # ACCEPT happens while P1 speculative generation is still in-flight!
        prefetcher.on_accept("P2", warm=True)

        # P2 proposal arrives cleanly with zero P1 leakage
        p2_first = prefetcher.next_proposal("P2")
        assert p2_first[0] == "P2"
        assert p2_first[1] == derive_proposal_seed(9, "P2", 0)

        # Release the stale P1 worker and wait briefly for it to finish and be discarded
        release_p1.set()
        deadline = time.monotonic() + 2.0
        while prefetcher.telemetry().in_flight_discards == 0 and time.monotonic() < deadline:
            time.sleep(0.005)

        # Next proposals must STILL belong exclusively to P2 in FIFO order
        p2_second = prefetcher.next_proposal("P2")
        assert p2_second[0] == "P2"
        assert p2_second[1] == derive_proposal_seed(9, "P2", 1)

        tel = prefetcher.telemetry()
        assert tel.invalidations >= 1
        assert tel.in_flight_discards >= 1
        assert tel.proposals_wasted_on_accept >= 1


def test_proposal_buffers_propagate_mutator_exceptions_cleanly():
    def failing_sync(parent_key, seed):
        raise RuntimeError(f"mutator boom on {parent_key}:{seed}")

    sync_buf = SameParentProposalBuffer(producer=failing_sync, batch_size=2, base_seed=1)
    with pytest.raises(RuntimeError, match="mutator boom on P1"):
        sync_buf.next_proposal("P1")

    # Async prefetcher: draw 0 succeeds, draw 1 fails -> consumer gets draw 0, then exact exception
    seen_calls = 0

    def fail_on_second(parent_key, seed):
        nonlocal seen_calls
        seen_calls += 1
        if seen_calls == 2:
            raise ValueError("second draw infeasible")
        return (parent_key, seed)

    with AsyncProposalPrefetcher(
        producer=fail_on_second,
        batch_size=2,
        max_buffer_size=2,
        prefetch_workers=1,
        base_seed=3,
    ) as async_buf:
        first = async_buf.next_proposal("P1")
        assert first == ("P1", derive_proposal_seed(3, "P1", 0))
        with pytest.raises(ValueError, match="second draw infeasible"):
            async_buf.next_proposal("P1")


def test_generalized_prefetch_compatibility_and_safety_blockers(monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROPOSAL_PREFETCH_ALL", raising=False)

    mpnn_mut = SimpleNamespace(alias="mpnn_a", proposal_kind="mpnn", position_selector=None)
    vdm_pair_mut = SimpleNamespace(
        alias="vdm_a", proposal_kind="vdm_pair", position_selector=None,
        prepare_proposal=lambda *a, **kw: None,
    )
    vdm_lig_mut = SimpleNamespace(alias="vdm_lig", proposal_kind="vdm_ligand", position_selector=None)
    coupled_mut = SimpleNamespace(alias="potts", proposal_kind="proton_pottsmpnn", position_selector=None)
    custom_declared = SimpleNamespace(
        alias="custom_batch", proposal_kind="custom", supports_batch_proposal=True, position_selector=None,
    )
    custom_isolated = SimpleNamespace(
        alias="custom_iso", proposal_kind="custom", isolated_seed_mode=True, position_selector=None,
    )
    uncertified = SimpleNamespace(alias="mystery", proposal_kind="unknown_kind", position_selector=None)
    opted_out = SimpleNamespace(
        alias="mpnn_optout", proposal_kind="mpnn", supports_proposal_prefetch=False, position_selector=None,
    )
    feedback_blocked = SimpleNamespace(
        alias="vdm_fb", proposal_kind="vdm_pair",
        feedback={"repair_unsatisfied_attempts": True}, position_selector=None,
    )

    assert _prefetch_capability(mpnn_mut) == "generic_isolated"
    assert _prefetch_compatible(mpnn_mut)
    assert _prefetch_compatible(vdm_pair_mut)
    assert _prefetch_compatible(vdm_lig_mut)
    assert _prefetch_compatible(coupled_mut)
    assert _prefetch_compatible(custom_declared)
    assert _prefetch_compatible(custom_isolated)

    assert not _prefetch_compatible(uncertified)
    assert not _prefetch_compatible(opted_out)
    assert not _prefetch_compatible(feedback_blocked)

    # ASTROLABE_PROPOSAL_PREFETCH_ALL=1 enables registered/propose mutators without blockers,
    # while STILL rejecting explicit opt-outs and safety blockers.
    monkeypatch.setenv("ASTROLABE_PROPOSAL_PREFETCH_ALL", "1")
    custom_propose = SimpleNamespace(
        alias="custom_propose", proposal_kind="custom", propose=lambda *a: None, position_selector=None,
    )
    assert _prefetch_compatible(custom_propose)
    assert not _prefetch_compatible(opted_out)
    assert not _prefetch_compatible(feedback_blocked)


def test_proposal_prefetch_supports_frozen_generic_proposal_and_supply_telemetry(tmp_path):
    published = []
    prefetch = ProposalPrefetch(lambda path, payload: published.append((path, payload)))
    calls = []

    def runner(seed, request_id):
        time.sleep(0.03)
        calls.append((seed, request_id))
        return AliasProposal(
            alias="mpnn_slow",
            budget=2,
            samples=({("A", 0): "G"},),
            requests=({"request_id": request_id or "req-1", "seed": seed},),
        )

    frozen = FrozenGenericProposal.prepare(
        "mpnn_slow", 2, 1, 100, {"parent": "P1", "seq": "AAAA"}, runner,
    )
    # Rebuilt with identical inputs equals original even with a new closure
    frozen_same = FrozenGenericProposal.prepare(
        "mpnn_slow", 2, 1, 100, {"parent": "P1", "seq": "AAAA"}, lambda s, r: None,
    )
    assert frozen == frozen_same
    assert frozen.input_digest == frozen_same.input_digest

    scores_obj = object()
    try:
        prefetch.start(
            path=tmp_path / "prefetch-000002.json",
            parent=("P1",),
            scores=scores_obj,
            parent_receipt={"parent_digest": "digest-p1"},
            step=2,
            requests=(frozen,),
        )
        # Non-CPU generic closures are omitted from checkpoints rather than crashing
        assert prefetch.checkpoint() is None
        # Simulate GPU evaluation overlapping with background mutator call
        ev_start = time.monotonic_ns()
        time.sleep(0.04)
        prefetch.record_evaluator_window(1, ev_start, time.monotonic_ns())

        claimed = prefetch.claim(step=2, parent=("P1",), scores=scores_obj, requests=(frozen_same,))
        assert "mpnn_slow" in claimed
        assert claimed["mpnn_slow"].samples == ({("A", 0): "G"},)
        assert len(calls) == 1
        assert published[-1][1]["status"] == "ready"
        assert published[-1][1]["timing"]["evaluator_overlap_sample_ns"] > 0

        # Start another prefetch and verify parent change immediately discards it
        next_frozen = frozen.with_seed(200)
        prefetch.start(
            path=tmp_path / "prefetch-000003.json",
            parent=("P1",),
            scores=scores_obj,
            parent_receipt={"parent_digest": "digest-p1"},
            step=3,
            requests=(next_frozen,),
        )
        discarded = prefetch.claim(step=3, parent=("P2",), scores=scores_obj, requests=(next_frozen,))
        assert discarded == {}
        assert published[-1][1]["status"] == "discarded"
        assert published[-1][1]["reason"] == "parent_changed"
    finally:
        prefetch.close("test_done")

    # Verify TrajectoryProposalSupply exposes starvation telemetry cleanly
    supply = TrajectoryProposalSupply(prefetch=False)
    supply.receipt = {"draw_attempts": [{}, {}, {}]}
    supply.next_draw = 1  # 2 ready draws remaining
    supply.readiness["ready_hits"] = 5
    supply.readiness["refill_count"] = 2
    supply.readiness["starvation_wait_ns"] = 12_500_000
    supply.invalidate("parent_changed")

    stel = supply.starvation_telemetry()
    assert stel["starvation_wait_ns"] == 12_500_000
    assert stel["starvation_wait_ms"] == pytest.approx(12.5)
    assert stel["ready_hits"] == 5
    assert stel["refill_count"] == 2
    assert stel["discarded_on_parent_change"] == 2


# ---------------------------------------------------------------------------
# Review 2 regressions: error-cursor promotion, stale reject fencing,
# durable-journal generic rejection, and explicit isolation contracts.
# ---------------------------------------------------------------------------

def test_async_prefetcher_promotes_ready_draws_after_head_error():
    base_seed = 77
    parent = "P1"
    index_by_seed = {
        derive_proposal_seed(base_seed, parent, index): index for index in range(6)
    }

    def producer(parent_key, seed):
        index = index_by_seed[seed]
        if index == 0:
            raise RuntimeError("draw-0 failed")
        return (parent_key, index, seed)

    with AsyncProposalPrefetcher(
        producer=producer,
        batch_size=3,
        low_watermark=1,
        max_buffer_size=3,
        prefetch_workers=2,
        base_seed=base_seed,
    ) as prefetcher:
        prefetcher.warm(parent)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with prefetcher._cv:
                settled = 0 in prefetcher._errors_by_index and 1 in prefetcher._ready_by_index
            if settled:
                break
            time.sleep(0.005)
        assert settled

        with pytest.raises(RuntimeError, match="draw-0 failed"):
            prefetcher.next_proposal(parent)

        # Consuming the head error must immediately promote contiguous ready
        # draws instead of stranding them behind the advanced cursor.
        assert prefetcher.peek_depth(parent) >= 1
        first = prefetcher.next_proposal(parent)
        second = prefetcher.next_proposal(parent)
        assert [first[1], second[1]] == [1, 2]


def test_sync_buffer_stale_reject_never_rolls_back_newer_parent():
    def producer(parent_key, seed):
        return (parent_key, seed)

    buffer = SameParentProposalBuffer(producer=producer, batch_size=2, base_seed=5)
    buffer.next_proposal("P1")
    buffer.on_accept("P2")
    assert buffer.parent_key == "P2"

    assert buffer.on_reject("P1") == 0
    assert buffer.parent_key == "P2"
    assert buffer.next_proposal("P2")[0] == "P2"


def test_async_prefetcher_stale_reject_never_rolls_back_newer_parent():
    def producer(parent_key, seed):
        return (parent_key, seed)

    with AsyncProposalPrefetcher(
        producer=producer,
        batch_size=2,
        max_buffer_size=2,
        base_seed=5,
    ) as prefetcher:
        prefetcher.on_accept("P2", warm=True)
        assert prefetcher.parent_key == "P2"
        assert prefetcher.on_reject("P1") == 0
        assert prefetcher.parent_key == "P2"
        assert prefetcher.next_proposal("P2")[0] == "P2"


def test_durable_journal_rejects_generic_proposals(tmp_path):
    class _Journal:
        def __init__(self):
            self.plans = 0

        def plan(self, step, digest, requests):
            self.plans += 1
            return tmp_path / "journal", tuple(
                f"id-{index}" for index in range(len(requests))
            )

        def execute(self, path, index, request, client, dispatch, proposal_id, send=True):
            return AliasProposal(
                request.alias, request.budget, (),
                requests=({"request_id": proposal_id},),
            )

    journal = _Journal()
    prefetcher = ProposalPrefetch(lambda path, payload: None)
    prefetcher.journal = journal
    cpu = FrozenCpuProposal.prepare("cpu", 1, 1, 4, {"sequence": "ACD"})

    def runner(seed, request_id):
        return AliasProposal("generic", 1, ())

    generic = FrozenGenericProposal.prepare(
        "generic", 1, 1, 4, {"parent": "P1"}, runner,
    )
    with pytest.raises(ValueError, match="FrozenGenericProposal"):
        prefetcher.start(
            path=tmp_path / "mixed.json",
            parent=("P1",),
            scores=object(),
            parent_receipt={"parent_digest": "digest"},
            step=2,
            requests=(cpu, generic),
        )
    assert journal.plans == 0

    # CPU-only batches still use the durable journal.
    prefetcher.start(
        path=tmp_path / "cpu.json",
        parent=("P1",),
        scores=object(),
        parent_receipt={"parent_digest": "digest"},
        step=3,
        requests=(cpu,),
    )
    assert journal.plans == 1
    prefetcher.close("test_done")


def test_generic_prefetch_requires_explicit_isolation_contract(monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROPOSAL_PREFETCH_ALL", raising=False)

    bare = SimpleNamespace(
        alias="bare", proposal_kind="unknown_kind", position_selector=None,
        prepare_frozen_prefetch=lambda request: None,
        prepare_proposal=lambda *args, **kwargs: None,
    )
    assert not _prefetch_compatible(bare)

    declared = SimpleNamespace(
        alias="declared", proposal_kind="unknown_kind", position_selector=None,
        isolated_seed_mode=True,
        prepare_frozen_prefetch=lambda request: None,
    )
    assert _prefetch_capability(declared) == "generic_isolated"
    assert _prefetch_compatible(declared)

"""Tests for parallel/asynchronous loss scoring in LossEngine."""

from __future__ import annotations

import contextvars
import logging
import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import astrolabe.losses.ph_binding_endpoint  # noqa: F401 - ensures registrations are loaded
from astrolabe.evaluators.scores import OverallScores, Scores
from astrolabe.losses.base import LossEngine, loss_registry
from astrolabe.losses.utils import LossRegistry
from astrolabe.profiling.stages import StageRecorder
from astrolabe.selectors.selection import SelectionContext


def _make_scores(names=("AB", "CD")):
    return Scores(
        names=list(names),
        overall=OverallScores(metrics={"plddt": {name: [85.0] for name in names}}),
    )


def _make_engine(registry: LossRegistry, *, protomers=None):
    engine = LossEngine.__new__(LossEngine)
    engine.registry = registry
    engine.stage_state = None
    engine.runtime_context = SimpleNamespace(
        design_state=SimpleNamespace(protomers=protomers or {}),
        selector_preparation=None,
        current_run_state=SimpleNamespace(step=3),
        components=SimpleNamespace(stage_manager=SimpleNamespace(current_stage="stage_a")),
    )
    engine._last_loss_measurements = {}
    engine._last_loss_measurement_records = {}
    return engine


def test_loss_registry_thread_safe_metadata_and_ph_binding_endpoint_marked_unsafe():
    reg = LossRegistry()

    @reg.register(name="safe_default", result_scope="object")
    def safe_default(eval_result):
        return {name: 1.0 for name in eval_result.names}

    @reg.register(name="unsafe_explicit", result_scope="object", thread_safe=False)
    def unsafe_explicit(eval_result):
        return {name: 2.0 for name in eval_result.names}

    assert reg.get_metadata("safe_default").thread_safe is True
    assert reg.get_metadata("unsafe_explicit").thread_safe is False

    with pytest.raises(ValueError, match="thread_safe must be a boolean"):
        @reg.register(name="bad_flag", thread_safe="no")  # type: ignore[arg-type]
        def bad_flag(eval_result):
            return 0.0

    # Real framework registrations in ph_binding_endpoint.py must be marked thread_safe=False.
    assert loss_registry.get_metadata("ph_binding_endpoint").thread_safe is False
    assert loss_registry.get_metadata("proton_state_gap").thread_safe is False


def test_parallel_loss_scoring_exact_parity_with_sequential(monkeypatch):
    reg = LossRegistry()

    @reg.register(name="term_obj_a", result_scope="object", unit="score")
    def term_obj_a(eval_result, offset=0.0):
        time.sleep(0.015)
        return {name: float(idx + 1) + offset for idx, name in enumerate(eval_result.names)}

    @reg.register(name="term_obj_b", result_scope="object", unit="distance")
    def term_obj_b(eval_result, scale=1.0):
        time.sleep(0.015)
        return {name: (10.0 * scale if name == "AB" else None) for name in eval_result.names}

    @reg.register(name="term_agg", result_scope="aggregate", unit="energy")
    def term_agg(eval_result):
        time.sleep(0.015)
        return -4.25

    @reg.register(name="term_unsafe", result_scope="object", unit="kcal", thread_safe=False)
    def term_unsafe(eval_result):
        assert threading.current_thread() is threading.main_thread()
        return {name: 0.5 for name in eval_result.names}

    scores = _make_scores(("AB", "CD"))
    loss_specs = {
        "z_first": ("term_obj_a", reg.get_function("term_obj_a"), {"offset": 0.25}),
        "a_second": ("term_obj_b", reg.get_function("term_obj_b"), {"scale": 2.0}),
        "m_agg": ("term_agg", reg.get_function("term_agg"), {}),
        "u_unsafe": ("term_unsafe", reg.get_function("term_unsafe"), {}),
        "skip_missing": ("term_obj_a", reg.get_function("term_obj_a"), {"oligomer_specific": "ZZ"}),
    }

    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "1")
    eng_seq = _make_engine(reg)
    per_oligo_seq, per_terms_seq = eng_seq._extract_scores_from_specs(scores, loss_specs)
    meas_seq = eng_seq._last_loss_measurements
    recs_seq = eng_seq._last_loss_measurement_records

    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")
    eng_par = _make_engine(reg)
    per_oligo_par, per_terms_par = eng_par._extract_scores_from_specs(scores, loss_specs)
    meas_par = eng_par._last_loss_measurements
    recs_par = eng_par._last_loss_measurement_records

    assert list(per_terms_par.keys()) == list(per_terms_seq.keys()) == list(loss_specs.keys())
    assert dict(per_terms_par) == dict(per_terms_seq)
    assert list(per_oligo_par.keys()) == list(per_oligo_seq.keys())
    for oligo in per_oligo_seq:
        assert list(per_oligo_par[oligo].keys()) == list(per_oligo_seq[oligo].keys())
        assert dict(per_oligo_par[oligo]) == dict(per_oligo_seq[oligo])
    assert list(meas_par.keys()) == list(meas_seq.keys()) == list(loss_specs.keys())
    assert meas_par == meas_seq
    assert list(recs_par.keys()) == list(recs_seq.keys()) == list(loss_specs.keys())
    assert recs_par == recs_seq


def test_parallel_loss_scoring_achieves_real_wall_clock_speedup(monkeypatch):
    reg = LossRegistry()
    seen_threads: dict[str, int] = {}
    lock = threading.Lock()
    sleep_s = 0.08

    for idx in range(4):
        name = f"slow_term_{idx}"

        def _make_fn(term_name, val):
            @reg.register(name=term_name, result_scope="object")
            def _fn(eval_result):
                with lock:
                    seen_threads[term_name] = threading.get_ident()
                time.sleep(sleep_s)
                return {oligo: float(val) for oligo in eval_result.names}
            return _fn

        _make_fn(name, idx + 1)

    scores = _make_scores(("AB",))
    loss_specs = {
        f"slow_term_{i}": (f"slow_term_{i}", reg.get_function(f"slow_term_{i}"), {})
        for i in range(4)
    }

    # Sequential baseline (ASTROLABE_LOSS_WORKERS=1)
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "1")
    seen_threads.clear()
    eng_seq = _make_engine(reg)
    t0 = time.perf_counter()
    _, terms_seq = eng_seq._extract_scores_from_specs(scores, loss_specs)
    t_seq = time.perf_counter() - t0
    assert set(seen_threads.values()) == {threading.get_ident()}

    # Parallel execution (ASTROLABE_LOSS_WORKERS=4)
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")
    seen_threads.clear()
    eng_par = _make_engine(reg)
    t1 = time.perf_counter()
    _, terms_par = eng_par._extract_scores_from_specs(scores, loss_specs)
    t_par = time.perf_counter() - t1

    assert dict(terms_par) == dict(terms_seq)
    assert len(set(seen_threads.values())) >= 2
    assert t_seq >= 4 * sleep_s * 0.85
    assert t_par < t_seq * 0.55, f"Expected real speedup: seq={t_seq:.3f}s, par={t_par:.3f}s"


def test_thread_unsafe_losses_run_sequentially_on_main_thread_without_overlap(monkeypatch):
    reg = LossRegistry()
    active_safe = 0
    active_unsafe = 0
    overlap_detected = False
    unsafe_order: list[str] = []
    unsafe_threads: list[bool] = []
    guard = threading.Lock()

    @reg.register(name="safe_a", result_scope="aggregate")
    def safe_a(eval_result):
        nonlocal active_safe, overlap_detected
        with guard:
            active_safe += 1
            if active_unsafe > 0:
                overlap_detected = True
        try:
            time.sleep(0.03)
            return 1.0
        finally:
            with guard:
                active_safe -= 1

    @reg.register(name="safe_b", result_scope="aggregate")
    def safe_b(eval_result):
        nonlocal active_safe, overlap_detected
        with guard:
            active_safe += 1
            if active_unsafe > 0:
                overlap_detected = True
        try:
            time.sleep(0.03)
            return 2.0
        finally:
            with guard:
                active_safe -= 1

    @reg.register(name="unsafe_1", result_scope="aggregate", thread_safe=False)
    def unsafe_1(eval_result):
        nonlocal active_unsafe, overlap_detected
        unsafe_threads.append(threading.current_thread() is threading.main_thread())
        with guard:
            if active_safe > 0 or active_unsafe > 0:
                overlap_detected = True
            active_unsafe += 1
        try:
            random.seed(123)
            np.random.seed(123)
            val = float(random.random() + np.random.rand())
            unsafe_order.append("unsafe_1")
            return val
        finally:
            with guard:
                active_unsafe -= 1

    @reg.register(name="unsafe_2", result_scope="aggregate", thread_safe=False)
    def unsafe_2(eval_result):
        nonlocal active_unsafe, overlap_detected
        unsafe_threads.append(threading.current_thread() is threading.main_thread())
        with guard:
            if active_safe > 0 or active_unsafe > 0:
                overlap_detected = True
            active_unsafe += 1
        try:
            unsafe_order.append("unsafe_2")
            return float(random.random() + np.random.rand())
        finally:
            with guard:
                active_unsafe -= 1

    loss_specs = {
        "u1": ("unsafe_1", reg.get_function("unsafe_1"), {}),
        "sa": ("safe_a", reg.get_function("safe_a"), {}),
        "u2": ("unsafe_2", reg.get_function("unsafe_2"), {}),
        "sb": ("safe_b", reg.get_function("safe_b"), {}),
    }

    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")
    engine = _make_engine(reg)
    _, terms = engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)

    assert overlap_detected is False
    assert unsafe_threads == [True, True]
    assert unsafe_order == ["unsafe_1", "unsafe_2"]
    assert list(terms.keys()) == ["u1", "sa", "u2", "sb"]


def test_deterministic_error_propagation_in_spec_order(monkeypatch):
    reg = LossRegistry()

    @reg.register(name="slow_fail_first", result_scope="aggregate")
    def slow_fail_first(eval_result):
        time.sleep(0.06)
        raise ValueError("first-in-spec-order")

    @reg.register(name="ok_middle", result_scope="aggregate")
    def ok_middle(eval_result):
        return 1.0

    @reg.register(name="fast_fail_last", result_scope="aggregate")
    def fast_fail_last(eval_result):
        raise RuntimeError("last-in-spec-order")

    unsafe_called = False

    @reg.register(name="trailing_unsafe", result_scope="aggregate", thread_safe=False)
    def trailing_unsafe(eval_result):
        nonlocal unsafe_called
        unsafe_called = True
        return 9.0

    loss_specs = {
        "first": ("slow_fail_first", reg.get_function("slow_fail_first"), {}),
        "middle": ("ok_middle", reg.get_function("ok_middle"), {}),
        "last": ("fast_fail_last", reg.get_function("fast_fail_last"), {}),
        "after": ("trailing_unsafe", reg.get_function("trailing_unsafe"), {}),
    }

    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")
    engine = _make_engine(reg)
    with pytest.raises(ValueError, match="first-in-spec-order"):
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)

    assert unsafe_called is False


def test_selector_context_prematerialized_once_on_main_thread(monkeypatch):
    reg = LossRegistry()
    received_contexts: list[object] = []
    ctx_lock = threading.Lock()

    for idx in range(4):
        name = f"sel_loss_{idx}"

        def _make_sel(term_name, val):
            @reg.register(name=term_name, result_scope="object")
            def _fn(eval_result, selector=None, selector_context=None):
                time.sleep(0.02)
                with ctx_lock:
                    received_contexts.append(selector_context)
                return {oligo: float(val) for oligo in eval_result.names}
            return _fn

        _make_sel(name, idx)

    call_count = 0
    called_on_main = []
    sentinel_ctx = object()

    def fake_from_evaluation(cls, evaluation_result, protomers, *, preparation=None):
        nonlocal call_count
        call_count += 1
        called_on_main.append(threading.current_thread() is threading.main_thread())
        return sentinel_ctx

    monkeypatch.setattr(SelectionContext, "from_evaluation", classmethod(fake_from_evaluation))
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")

    loss_specs = {
        f"sel_loss_{i}": (f"sel_loss_{i}", reg.get_function(f"sel_loss_{i}"), {"selector": "chain A"})
        for i in range(4)
    }
    engine = _make_engine(reg, protomers={"A": object()})
    engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)

    assert call_count == 1
    assert called_on_main == [True]
    assert len(received_contexts) == 4
    assert all(ctx is sentinel_ctx for ctx in received_contexts)


def test_loss_engine_records_shallow_stage_spans_automatically(monkeypatch):
    reg = LossRegistry()

    @reg.register(name="l1", result_scope="aggregate")
    def l1(eval_result):
        time.sleep(0.01)
        return 1.0

    @reg.register(name="l2", result_scope="aggregate")
    def l2(eval_result):
        time.sleep(0.01)
        return 2.0

    loss_specs = {
        "alpha": ("l1", reg.get_function("l1"), {}),
        "beta": ("l2", reg.get_function("l2"), {}),
    }
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "2")
    engine = _make_engine(reg)

    with StageRecorder() as rec:
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)

    summary = rec.summary()
    assert summary["stages"]["loss.total"]["count"] == 1
    assert summary["stages"]["loss.term"]["count"] == 2
    assert "loss.term:alpha" in summary["by_alias"]
    assert "loss.term:beta" in summary["by_alias"]


@pytest.mark.parametrize("bad_value", ["0", "-2", "abc"])
def test_invalid_loss_workers_env_raises(monkeypatch, bad_value):
    reg = LossRegistry()

    @reg.register(name="a", result_scope="aggregate")
    def a(eval_result):
        return 1.0

    @reg.register(name="b", result_scope="aggregate")
    def b(eval_result):
        return 2.0

    loss_specs = {
        "a": ("a", reg.get_function("a"), {}),
        "b": ("b", reg.get_function("b"), {}),
    }
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", bad_value)
    engine = _make_engine(reg)
    with pytest.raises(ValueError, match="ASTROLABE_LOSS_WORKERS"):
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)


# ---------------------------------------------------------------------------
# ContextVar propagation and per-submission Context isolation
# ---------------------------------------------------------------------------


def test_parallel_loss_workers_receive_fresh_copies_of_caller_context(monkeypatch):
    reg = LossRegistry()
    marker = contextvars.ContextVar("loss_marker", default="default")
    barrier = threading.Barrier(2)
    observed: list[str] = []
    lock = threading.Lock()

    for name in ("ctx_one", "ctx_two"):
        def _make_ctx(term_name):
            @reg.register(name=term_name, result_scope="aggregate")
            def _fn(eval_result):
                # Both terms run concurrently; a shared Context would raise
                # RuntimeError before reaching the barrier.
                barrier.wait(timeout=5.0)
                with lock:
                    observed.append(marker.get())
                return 1.0
            return _fn

        _make_ctx(name)

    loss_specs = {
        name: (name, reg.get_function(name), {})
        for name in ("ctx_one", "ctx_two")
    }
    token = marker.set("frozen")
    try:
        monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "2")
        engine = _make_engine(reg)
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)
    finally:
        marker.reset(token)

    assert sorted(observed) == ["frozen", "frozen"]


def test_single_worker_executes_earlier_term_before_later_preparation(monkeypatch):
    reg = LossRegistry()

    @reg.register(name="compute_first", result_scope="aggregate")
    def compute_first(eval_result):
        raise ValueError("compute-first")

    @reg.register(name="needs_selector", result_scope="aggregate")
    def needs_selector(eval_result, selector=None, selector_context=None):
        return 1.0

    def _late_preparation_failure(cls, *args, **kwargs):
        raise RuntimeError("prep-late")

    monkeypatch.setattr(
        SelectionContext, "from_evaluation", classmethod(_late_preparation_failure),
    )
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "1")
    loss_specs = {
        "first": ("compute_first", reg.get_function("compute_first"), {}),
        "second": (
            "needs_selector", reg.get_function("needs_selector"), {"selector": "chain A"},
        ),
    }
    engine = _make_engine(reg, protomers={"A": object()})

    # The earlier term's compute error must win over the later term's
    # preparation error.
    with pytest.raises(ValueError, match="compute-first"):
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)


def test_multi_worker_emits_events_in_spec_order_and_stops_after_failure(
    monkeypatch, caplog,
):
    caplog.set_level(logging.INFO)
    reg = LossRegistry()

    @reg.register(name="slow_ok", result_scope="aggregate")
    def slow_ok(eval_result):
        time.sleep(0.04)
        return 1.0

    @reg.register(name="fast_ok", result_scope="aggregate")
    def fast_ok(eval_result):
        return 2.0

    @reg.register(name="fast_fail", result_scope="aggregate")
    def fast_fail(eval_result):
        raise ValueError("ordered-failure")

    @reg.register(name="after_fail", result_scope="aggregate")
    def after_fail(eval_result):
        return 4.0

    loss_specs = {
        "slow_ok": ("slow_ok", reg.get_function("slow_ok"), {}),
        "fast_ok": ("fast_ok", reg.get_function("fast_ok"), {}),
        "fast_fail": ("fast_fail", reg.get_function("fast_fail"), {}),
        "after_fail": ("after_fail", reg.get_function("after_fail"), {}),
    }
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "4")
    engine = _make_engine(reg)
    with pytest.raises(ValueError, match="ordered-failure"):
        engine._extract_scores_from_specs(_make_scores(("AB",)), loss_specs)

    ending_aliases = []
    for record in caplog.records:
        message = record.getMessage()
        if "event=span_end" not in message and "event=span_error" not in message:
            continue
        for part in message.split():
            if part.startswith("alias="):
                ending_aliases.append(part.split("=", 1)[1])
                break
    assert ending_aliases == ["slow_ok", "fast_ok", "fast_fail"]
    assert "after_fail" not in ending_aliases


# ---------------------------------------------------------------------------
# Shared Pose protection in ligand–protein H-bond scoring
# ---------------------------------------------------------------------------


def test_ligand_protein_hbond_clones_shared_pose_before_neighbor_update(monkeypatch):
    from astrolabe.losses import interaction

    class FakePose:
        def __init__(self, *, cloned_from=None):
            self._cloned_from = cloned_from
            self.cloned = False
            self.mutated_original = False
            self.neighbors_updated = False

        def clone(self):
            self.cloned = True
            return FakePose(cloned_from=self)

        def update_residue_neighbors(self):
            if self._cloned_from is None:
                self.mutated_original = True
            self.neighbors_updated = True

        def total_residue(self):
            return 2

        def pdb_info(self):
            return SimpleNamespace(chain=lambda i: "L" if i == 1 else "A")

        def residue(self, index):
            return SimpleNamespace(is_protein=lambda: index > 1)

    class FakeHBondSet:
        def nhbonds(self):
            return 0

    monkeypatch.setattr(interaction, "_require_pyrosetta", lambda: None)
    monkeypatch.setattr(
        interaction,
        "rosetta_hbonds",
        SimpleNamespace(
            HBondSet=FakeHBondSet,
            fill_hbond_set=lambda pose, legacy, hb_set: None,
        ),
    )
    monkeypatch.setattr(
        interaction,
        "_resolve_ligand_chains",
        lambda oligo_name, ligand_targets: ([("L", "L")], {}),
    )

    pose = FakePose()
    eval_result = SimpleNamespace(
        artifacts=SimpleNamespace(poses=SimpleNamespace(poses={"AB": pose})),
    )
    scores = interaction.ligand_protein_hbond(eval_result)

    assert scores == {"AB": 0.0}
    assert pose.cloned is True
    assert pose.mutated_original is False

from __future__ import annotations

from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import threading
import time
from types import SimpleNamespace

import pytest

from astrolabe.design import (
    Assignment,
    Candidate,
    Continuation,
    DataStore,
    Evidence,
    History,
    JSONCodec,
    Measurement,
    Runtime,
    Scored,
    SequenceEntity,
    Subject,
    TrialOutcome,
    key_for,
    make_candidate,
    make_system,
    manifest,
    operation,
    run,
)
from astrolabe.design.coordinator import (
    _HISTORY_NODE_SCHEMA,
    _make_history_node,
    _unpack_checkpoint,
    history_node_codec,
)
from astrolabe.design.native_flow import _write_execution_summary
from astrolabe.design.operations import Components
from astrolabe.design.runtime import ContractConflict
from astrolabe.design.store import DataclassCodec, design_codec
from astrolabe.design.successor_search import AcceptedSuccessorPolicy
from astrolabe.design.types import Assessment, Blob, CallKey, Key


_TOKENS = ("A", "C", "D", "E", "F", "G", "H", "I", "K", "L")


def _make_system_and_initial(data: DataStore):
    topology = data.put({"bonds": []}, JSONCodec())
    system = make_system(("chain",), (), topology, ())
    initial = make_candidate(
        system,
        (Assignment("chain", SequenceEntity("protein", ("A",) * 16, ())),),
    )
    return system, initial


class ScalingTrial:
    """Continuation trial producing realistic ~50 KB TrialOutcome payloads."""

    def __init__(
        self,
        system,
        *,
        outcome_pad_bytes: int = 48_000,
        use_runtime_call: bool = False,
        draws: list[float] | None = None,
    ):
        self.system = system
        self.outcome_pad = "P" * outcome_pad_bytes
        self.use_runtime_call = use_runtime_call
        self.draws = draws
        self.calls = {"root": 0, "perform": 0, "score": 0}

        def score(request: tuple[Candidate, int]) -> Scored:
            candidate, step = request
            self.calls["score"] += 1
            draw = random.random()
            if self.draws is not None:
                self.draws.append(draw)
            return self._build_scored(candidate, step, draw=draw, provenance=f"step={step};draw={draw:.12f}")

        self.score_op = operation(
            "score",
            object,
            Scored,
            score,
            version="scaling/v1",
            paid_boundary="assessment",
        )
        self.parts = Components({"score": self.score_op})
        self.requirements = self.parts.requirements(("score",))
        self.identity = key_for(
            ("scaling-trial/v1", outcome_pad_bytes, use_runtime_call, self.score_op.descriptor.identity)
        )

    @staticmethod
    def _build_scored(
        candidate: Candidate,
        step: int,
        *,
        draw: float,
        provenance: str,
        quantity: str = "composite_score",
        offset: float = 0.0,
    ) -> Scored:
        inputs = manifest(())
        measurement = Measurement(
            identity=key_for(("scaling-measurement/v1", quantity, candidate.identity, step)),
            quantity=quantity,
            definition=key_for("scaling-def/v1"),
            units="score",
            producer=key_for("scaling-producer/v1"),
            subjects=(Subject(candidate.identity, "state", "complex", (), None, None),),
            axes=(),
            values=None,
            missing="present",
            valid_mask=None,
            inputs=inputs,
            provenance=provenance,
        )
        evidence = Evidence(
            key_for(("scaling-evidence/v1", quantity, candidate.identity, step, measurement.identity)),
            candidate.identity,
            (),
            (measurement,),
            inputs,
        )
        assessment = Assessment(
            evidence.identity,
            key_for("scaling-objective/v1"),
            key_for(()),
            (float(step) + draw + offset,),
            (),
            inputs,
        )
        return Scored(candidate, evidence, assessment)

    def root(self, candidate: Candidate, runtime: Runtime) -> Scored:
        self.calls["root"] += 1
        return runtime.call("root/score", self.score_op, (candidate, 0))

    def perform(self, work, runtime: Runtime) -> TrialOutcome:
        self.calls["perform"] += 1
        step = int(work.sample.index)
        parent = work.parents[0].candidate
        entity = parent.assignments[0].value
        tokens = list(entity.tokens)
        tokens[step % len(tokens)] = _TOKENS[(step // len(tokens) + step) % len(_TOKENS)]
        next_candidate = self.system.edit(
            parent,
            (Assignment("chain", replace(entity, tokens=tuple(tokens))),),
        )
        if self.use_runtime_call:
            scored = runtime.call("step/score", self.score_op, (next_candidate, step))
        else:
            scored = self._build_scored(
                next_candidate,
                step,
                draw=0.0,
                provenance=f"step={step}",
            )
        # Attach ~48 KB of per-step evaluated evidence inside TrialOutcome
        # (matching large per-step trajectory payloads stored in History).
        child = self._build_scored(
            next_candidate,
            step,
            draw=0.0,
            provenance=f"trace={step};{self.outcome_pad}",
            quantity="trajectory_trace",
            offset=-1.0,
        )
        return TrialOutcome(
            work.identity,
            "completed",
            (),
            (child,),
            (),
            Continuation(scored, None),
        )


def _run_timed_steps(
    steps: int,
    *,
    root: Path | None,
    out_dir: Path | None = None,
    use_runtime_call: bool = False,
):
    data = DataStore(root / "data" if root is not None else None)
    system, initial = _make_system_and_initial(data)
    trial = ScalingTrial(system, use_runtime_call=use_runtime_call)
    policy = AcceptedSuccessorPolicy(rounds=steps, seed=17)
    random.seed(12345)

    gc.collect()
    step_times_ms: list[float] = []
    checkpoint_refs: list = []
    last_step_boundary = [0.0]

    with Runtime(trial.parts, root=root, data=data) as runtime:
        original_save = runtime.save

        def timed_save(name, value, *args, **kwargs):
            ref = original_save(name, value, *args, **kwargs)
            if name == "run/state" and isinstance(value, dict) and not value.get("pending"):
                now = time.perf_counter()
                checkpoint_refs.append(ref)
                count = value.get("history_count", 0)
                if count == 0:
                    last_step_boundary[0] = now
                else:
                    step_times_ms.append((now - last_step_boundary[0]) * 1000.0)
                    last_step_boundary[0] = now
            return ref

        runtime.save = timed_save
        result = run(system, initial, trial, policy, runtime)
        history = runtime.history
        memory_bytes = runtime.data.memory_bytes
        active_memory_keys = set(runtime.data._memory.keys())
        if out_dir is not None:
            _write_execution_summary(
                SimpleNamespace(out_dir=out_dir),
                runtime,
                state="completed",
            )
    return {
        "result": result,
        "history": history,
        "step_times_ms": step_times_ms,
        "memory_bytes": memory_bytes,
        "checkpoint_refs": checkpoint_refs,
        "active_memory_keys": active_memory_keys,
        "trial": trial,
    }


def test_500_step_scaling_memory_only(tmp_path: Path) -> None:
    steps = 500
    summary = _run_timed_steps(steps, root=None, out_dir=tmp_path)

    history = summary["history"]
    step_times_ms = summary["step_times_ms"]
    assert len(history.records) == steps
    assert len(step_times_ms) == steps

    # Confirm serialized TrialOutcome really is ~50 KB.
    sample_outcome_bytes = len(design_codec.encode(history.records[0]))
    assert 45_000 <= sample_outcome_bytes <= 65_000

    early_mean = statistics.mean(step_times_ms[:50])
    late_mean = statistics.mean(step_times_ms[400:500])
    overall_mean = statistics.mean(step_times_ms)
    ratio = late_mean / early_mean
    assert ratio < 2.5, (
        f"Non-constant step scaling in memory-only mode: "
        f"steps 1-50={early_mean:.3f}ms, steps 401-500={late_mean:.3f}ms, ratio={ratio:.2f}x"
    )
    assert overall_mean < 5.0, f"Mean step time too high: {overall_mean:.3f}ms"

    # Linear memory retention (~30-40 MiB for 500 x ~55 KB outcomes, not ~18+ GiB O(k^2)).
    assert summary["memory_bytes"] < 80 * 1024 * 1024, (
        f"Excessive memory retention: {summary['memory_bytes'] / (1024 * 1024):.1f} MiB"
    )
    # Superseded run/state checkpoint blobs must have been released, while final stays live.
    checkpoint_refs = summary["checkpoint_refs"]
    assert len(checkpoint_refs) == steps + 1
    assert checkpoint_refs[-1] in summary["active_memory_keys"]
    retained_superseded = sum(
        ref in summary["active_memory_keys"] for ref in checkpoint_refs[:-1]
    )
    # ``Runtime.save`` no longer auto-releases a superseded checkpoint name:
    # the old blob can still be live through another key. The retained
    # superseded checkpoints are tiny chained nodes, so the bound above holds.
    assert retained_superseded == len(checkpoint_refs) - 1

    # Verify native_flow._write_execution_summary reads compact run/state cleanly.
    execution_json = json.loads((tmp_path / "execution.json").read_text())
    assert execution_json["state"] == "completed"
    assert execution_json["advances"] == steps


def test_500_step_scaling_durable(tmp_path: Path) -> None:
    steps = 500
    summary = _run_timed_steps(steps, root=tmp_path / "durable")

    history = summary["history"]
    step_times_ms = summary["step_times_ms"]
    assert len(history.records) == steps
    assert len(step_times_ms) == steps

    sample_outcome_bytes = len(design_codec.encode(history.records[0]))
    assert 45_000 <= sample_outcome_bytes <= 65_000

    early_mean = statistics.mean(step_times_ms[:50])
    late_mean = statistics.mean(step_times_ms[400:500])
    overall_mean = statistics.mean(step_times_ms)
    ratio = late_mean / early_mean
    assert ratio < 2.5, (
        f"Non-constant step scaling in durable mode: "
        f"steps 1-50={early_mean:.3f}ms, steps 401-500={late_mean:.3f}ms, ratio={ratio:.2f}x"
    )
    # Durable mode executes 4 synchronous=FULL SQLite commits + blob/directory
    # fsyncs per step; host filesystem fsync latency dominates wall time on ext3,
    # while O(1) ratio < 2.5x proves quadratic serialization/closure growth is gone.
    assert overall_mean < 40.0, f"Durable mean step time too high: {overall_mean:.3f}ms"
    assert summary["memory_bytes"] <= DataStore._DEFAULT_MEMORY_BUDGET_BYTES


def test_500_step_scaling_with_runtime_call_attempts_index() -> None:
    steps = 200
    summary = _run_timed_steps(steps, root=None, use_runtime_call=True)
    step_times_ms = summary["step_times_ms"]
    assert len(summary["history"].records) == steps
    early_mean = statistics.mean(step_times_ms[:30])
    late_mean = statistics.mean(step_times_ms[150:200])
    ratio = late_mean / early_mean
    assert ratio < 2.5, (
        f"Non-constant step scaling with runtime.call: "
        f"early={early_mean:.3f}ms, late={late_mean:.3f}ms, ratio={ratio:.2f}x"
    )


def test_durable_crash_and_resume_preserves_history_records_and_revision(
    tmp_path: Path,
) -> None:
    steps = 15

    # 1. Continuous reference run.
    cont_root = tmp_path / "continuous"
    cont_data = DataStore(cont_root / "data")
    system, initial = _make_system_and_initial(cont_data)
    cont_draws: list[float] = []
    cont_trial = ScalingTrial(
        system,
        outcome_pad_bytes=2_000,
        use_runtime_call=True,
        draws=cont_draws,
    )
    policy = AcceptedSuccessorPolicy(rounds=steps, seed=31)
    random.seed(909)
    with Runtime(cont_trial.parts, root=cont_root, data=cont_data) as runtime:
        cont_result = run(system, initial, cont_trial, policy, runtime)
        cont_history = runtime.history
    assert len(cont_history.records) == steps

    # 2. Interrupted run crashing after step 5 run/state AND after step 10 outcome save.
    res_root = tmp_path / "resumed"
    res_data = DataStore(res_root / "data")
    res_system, res_initial = _make_system_and_initial(res_data)
    assert res_system == system and res_initial == initial
    res_draws: list[float] = []
    res_trial = ScalingTrial(
        res_system,
        outcome_pad_bytes=2_000,
        use_runtime_call=True,
        draws=res_draws,
    )
    random.seed(909)

    with Runtime(res_trial.parts, root=res_root, data=res_data) as runtime:
        original_save = runtime.save

        def crash_at_step_5(name, value, *args, **kwargs):
            ref = original_save(name, value, *args, **kwargs)
            if name == "run/state" and isinstance(value, dict) and value.get("history_count") == 5:
                raise KeyboardInterrupt("simulated crash after step 5 state commit")
            return ref

        runtime.save = crash_at_step_5
        with pytest.raises(KeyboardInterrupt, match="step 5"):
            run(res_system, res_initial, res_trial, policy, runtime)

    # Corrupt active RNG before resuming to prove checkpoint RNG restoration works.
    random.seed(77777)
    outcome_saves = [0]
    with Runtime(res_trial.parts, root=res_root) as runtime:
        runtime.data.register(JSONCodec())
        original_save = runtime.save

        def crash_at_outcome_10(name, value, *args, **kwargs):
            ref = original_save(name, value, *args, **kwargs)
            if name.startswith("outcome/"):
                outcome_saves[0] += 1
                if outcome_saves[0] == 5:
                    raise KeyboardInterrupt("simulated crash after step 10 outcome commit")
            return ref

        runtime.save = crash_at_outcome_10
        with pytest.raises(KeyboardInterrupt, match="step 10"):
            run(res_system, res_initial, res_trial, policy, runtime)

    random.seed(88888)
    with Runtime(res_trial.parts, root=res_root) as runtime:
        runtime.data.register(JSONCodec())
        res_result = run(res_system, res_initial, res_trial, policy, runtime)
        res_history = runtime.history

    assert res_result.selected == cont_result.selected
    assert res_history.records == cont_history.records
    assert res_history.revision == cont_history.revision
    assert res_draws == cont_draws
    assert res_trial.calls == cont_trial.calls

    # 3. Completed resume must perform zero additional science calls and keep identical history.
    calls_before = dict(res_trial.calls)
    with Runtime(res_trial.parts, root=res_root) as runtime:
        runtime.data.register(JSONCodec())
        again = run(res_system, res_initial, res_trial, policy, runtime)
        again_history = runtime.history
    assert again.selected == cont_result.selected
    assert again_history.records == cont_history.records
    assert again_history.revision == cont_history.revision
    assert res_trial.calls == calls_before


def test_durable_resume_supports_legacy_inline_history_checkpoint(tmp_path: Path) -> None:
    data = DataStore(tmp_path / "data")
    system, initial = _make_system_and_initial(data)
    trial = ScalingTrial(system, outcome_pad_bytes=512, use_runtime_call=True)
    policy = AcceptedSuccessorPolicy(rounds=2, seed=5)
    random.seed(42)

    with Runtime(trial.parts, root=tmp_path, data=data) as runtime:
        original_save = runtime.save

        def stop_after_step_1(name, value, *args, **kwargs):
            ref = original_save(name, value, *args, **kwargs)
            if name == "run/state" and isinstance(value, dict) and value.get("history_count") == 1:
                raise KeyboardInterrupt("stop after step 1")
            return ref

        runtime.save = stop_after_step_1
        with pytest.raises(KeyboardInterrupt):
            run(system, initial, trial, policy, runtime)

        # Rewrite run/state into the legacy inline History format.
        current_ckpt = runtime.load("run/state")
        assert current_ckpt is not None
        node = runtime.data.get(current_ckpt["history_node"])
        outcome_ref = node["outcomes"][0]
        first_outcome = runtime.data.get(
            Blob(Key(outcome_ref["identity"]), outcome_ref["codec"]),
            design_codec,
        )
        legacy_history = History(key_for((first_outcome,)), (first_outcome,))
        runtime.save(
            "run/state",
            {
                "state": current_ckpt["state"],
                "history": legacy_history,
                "pending": (),
                "finished": False,
                "rng": current_ckpt["rng"],
            },
        )

    with Runtime(trial.parts, root=tmp_path) as runtime:
        runtime.data.register(JSONCodec())
        resumed = run(system, initial, trial, policy, runtime)
        resumed_history = runtime.history
    assert len(resumed_history.records) == 2
    assert resumed_history.records[0] == first_outcome
    assert len(resumed.selected) == 1


@pytest.mark.parametrize("reuse_durable_closures", [False, True])
def test_durable_datastore_lru_eviction_and_disk_reload(
    tmp_path: Path,
    reuse_durable_closures: bool,
) -> None:
    budget = 200 * 1024  # 200 KiB
    data = DataStore(
        tmp_path / "data",
        reuse_durable_closures=reuse_durable_closures,
        memory_budget_bytes=budget,
    )
    codec = JSONCodec()

    # 1. Unpersisted dirty blobs exceeding budget must NOT be evicted before persist().
    dirty_refs = []
    for index in range(6):
        payload = {"kind": "dirty", "index": index, "body": "D" * 50_000}
        dirty_refs.append((data.put(payload, codec), payload))
    assert data.memory_bytes > budget
    for ref, payload in dirty_refs:
        assert ref in data._memory
        assert data.get(ref, codec) == payload

    # Once persisted, LRU evicts persisted entries down to <= budget.
    data.persist(tuple(ref for ref, _ in dirty_refs))
    assert data.memory_bytes <= budget
    assert dirty_refs[0][0] not in data._memory
    assert dirty_refs[-1][0] in data._memory

    # 2. Persist 20 more ~50 KB blobs (~1 MiB total) and verify cache stays bounded.
    all_refs = list(dirty_refs)
    for index in range(20):
        payload = {"kind": "stream", "index": index, "body": "S" * 50_000}
        ref = data.put(payload, codec)
        data.persist((ref,))
        all_refs.append((ref, payload))
        assert data.memory_bytes <= budget

    # 3. Evicted entries transparently reload from disk and preserve byte budget.
    oldest_ref, oldest_payload = all_refs[0]
    assert oldest_ref not in data._memory
    assert data.get(oldest_ref, codec) == oldest_payload
    assert oldest_ref in data._memory
    assert data.memory_bytes <= budget

    # 4. Every persisted blob remains readable across the full set.
    for ref, payload in all_refs:
        assert data.get(ref, codec) == payload
        assert data.memory_bytes <= budget


def test_runtime_bind_uses_history_revision_and_preserves_work_entry(tmp_path: Path) -> None:
    data = DataStore(tmp_path / "data")
    system, initial = _make_system_and_initial(data)
    trial = ScalingTrial(system, outcome_pad_bytes=256)
    policy = AcceptedSuccessorPolicy(rounds=1, seed=7)

    with Runtime(trial.parts, root=tmp_path, data=data) as runtime:
        runtime.preflight(trial.requirements)
        root_scored = Scored(
            initial,
            Evidence(key_for("ev0"), initial.identity, (), (), manifest(())),
            Assessment(key_for("ev0"), key_for("obj"), key_for(()), (0.0,), (), manifest(())),
        )
        state = policy.start((root_scored,))
        work = policy.ask(state, History(key_for(()), ()), 1)[0]

        rev_a = History(key_for(("rev", "a")), ())
        rev_b = History(key_for(("rev", "b")), ())
        with runtime.bind(work.identity, rev_a, entry=work):
            assert runtime.history == rev_a
        assert runtime.work_entry(work.identity) == work

        # Re-entering with same revision and entry succeeds.
        with runtime.bind(work.identity, rev_a, entry=work):
            assert runtime.history == rev_a

        # Re-entering with a different history revision raises ContractConflict.
        with pytest.raises(ContractConflict, match="entry changed"):
            with runtime.bind(work.identity, rev_b, entry=work):
                pass


# ---------------------------------------------------------------------------
# Review 1 regression coverage
# ---------------------------------------------------------------------------


def _blob_record(blob: Blob) -> dict[str, str]:
    return {"identity": blob.identity.digest, "codec": blob.codec}


def test_memory_only_runtime_save_does_not_evict_live_blob() -> None:
    """Finding 1: overwriting a checkpoint name must not release a live blob."""
    with Runtime() as runtime:
        first = {"phase": "first", "value": 1}
        old = runtime.save("run/state", first)
        # The old checkpoint is now referenced only by another checkpoint value.
        assert runtime.save("keep", old) is not None
        runtime.save("run/state", {"phase": "second", "value": 2})

        assert runtime.data.get(old, design_codec) == first
        assert runtime.load("keep") == old


@dataclass(frozen=True)
class _EncodeOnlyValue:
    value: int = 0
    derived: int = field(init=False, default=0)


def test_persist_rejects_codec_that_cannot_decode_its_own_bytes(tmp_path: Path) -> None:
    """Finding 2: put() must not vouch for bytes that decode() rejects."""
    data = DataStore(tmp_path / "data")
    codec = DataclassCodec(_EncodeOnlyValue, "test/encode-only/v1")
    reference = data.put(_EncodeOnlyValue(7), codec)

    # Encoding succeeds (init=False fields are serialized), decoding raises
    # TypeError because the generated constructor cannot accept the field.
    with pytest.raises(TypeError):
        data.persist((reference,))


def test_datastore_concurrent_reads_survive_lru_eviction(tmp_path: Path) -> None:
    """Finding 3: reads racing LRU eviction must not corrupt the cache."""
    budget = 64 * 1024
    data = DataStore(tmp_path / "data", memory_budget_bytes=budget)
    codec = JSONCodec()
    originals = {
        index: {"body": f"{index}-" + "x" * 20_000} for index in range(6)
    }
    references = {
        index: data.put(payload, codec) for index, payload in originals.items()
    }
    data.persist(tuple(references.values()))

    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        for _ in range(150):
            if stop.is_set():
                return
            for index, reference in references.items():
                try:
                    if data.get(reference, codec) != originals[index]:
                        errors.append(AssertionError("read returned stale bytes"))
                        stop.set()
                        return
                except BaseException as error:  # pragma: no cover - failure path
                    errors.append(error)
                    stop.set()
                    return

    def writer() -> None:
        for index in range(60):
            payload = {"body": f"new-{index}-" + "y" * 20_000}
            reference = data.put(payload, codec)
            data.persist((reference,))

    threads = [threading.Thread(target=reader) for _ in range(3)]
    threads.append(threading.Thread(target=writer))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []


def test_datastore_relative_root_is_frozen_at_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: os.chdir() must not move a relative durable root."""
    monkeypatch.chdir(tmp_path)
    data = DataStore("relative-data")
    assert data.root == (tmp_path / "relative-data").resolve()

    reference = data.put({"value": 1}, JSONCodec())
    data.persist((reference,))

    moved = tmp_path / "moved"
    moved.mkdir()
    monkeypatch.chdir(moved)
    # Drop the in-memory copy so get() must reload through the frozen root.
    data.release((reference,))
    assert data.get(reference, JSONCodec()) == {"value": 1}


def test_json_codec_decode_rejects_non_finite_float() -> None:
    """Finding 5: reload enforces the same finite-float contract as encode."""
    codec = JSONCodec()
    raw = b'{"value":1e999}'
    with pytest.raises(ValueError, match="non-finite"):
        codec.decode(raw)

    data = DataStore()
    data.register(codec)
    reference = Blob(Key(hashlib.sha256(raw).hexdigest()), codec.identity)
    # Simulate bytes written by an older codec that let the overflow through.
    data._memory[reference] = raw
    with pytest.raises(ValueError, match="non-finite"):
        data.get(reference, codec)


def test_bind_accepts_legacy_v1_work_entry_key() -> None:
    """Finding 6: the v1 entry key hashed the full History, not its revision."""
    with Runtime() as runtime:
        runtime.preflight(())
        history = History(key_for(("legacy-history/v1",)), ())
        entry = ("legacy-entry", 1)
        payload = runtime.data.put((history, entry), design_codec)
        rng = runtime._capture_rng()
        runtime._write("work", "legacy-work", {
            "entry": key_for(("legacy-work", history, entry)).digest,
            "payload": _blob_record(payload),
            "rng": _blob_record(rng),
        })

        with runtime.bind("legacy-work", history, entry=entry) as bound:
            assert bound.history == history

        other = History(key_for(("other-history/v1",)), ())
        with pytest.raises(ContractConflict, match="entry changed"):
            with runtime.bind("legacy-work", other, entry=entry):
                pass


def test_restore_rng_clears_capture_cache() -> None:
    """Finding 7: a restored (possibly partial) blob must not satisfy capture."""
    with Runtime() as runtime:
        captured = runtime._capture_rng()
        assert runtime._last_rng_blob == captured
        assert runtime._last_rng_snapshot is not None

        partial = runtime.data.put({}, design_codec)
        runtime._restore_rng(partial)
        assert runtime._last_rng_blob is None
        assert runtime._last_rng_snapshot is None

        recaptured = runtime._capture_rng()
        assert recaptured != partial
        assert runtime._last_rng_blob == recaptured


def test_attempts_are_sorted_by_slot_identity() -> None:
    """Finding 8: completion order must not change TrialOutcome.attempts."""
    data = DataStore()
    key_a = CallKey("work-1", "a", key_for("component"), key_for("inputs-a"))
    key_b = CallKey("work-1", "b", key_for("component"), key_for("inputs-b"))
    row_a = {
        "key": _blob_record(data.put(key_a, design_codec)),
        "status": "completed", "result": None, "rng": None,
    }
    row_b = {
        "key": _blob_record(data.put(key_b, design_codec)),
        "status": "completed", "result": None, "rng": None,
    }
    # Registration order is reversed relative to slot identity.
    rows = {"slot-b": row_b, "slot-a": row_a}

    attempts = Runtime._decode_attempts(data, rows, "work-1")
    assert [attempt.identity for attempt in attempts] == ["slot-a", "slot-b"]
    assert [attempt.key.named_round for attempt in attempts] == ["a", "b"]


def test_history_node_codec_copies_ancestor_chain() -> None:
    """Finding 9: importing a head node must copy parents and outcomes."""
    source = DataStore()
    source.register(JSONCodec())
    payloads = ({"step": 1}, {"step": 2})
    outcomes = tuple(source.put(payload, JSONCodec()) for payload in payloads)

    runtime = Runtime(data=source)
    try:
        revision_1 = key_for(("history/v2", key_for(()), outcomes[0]))
        node_1 = _make_history_node(runtime, None, revision_1, 1, (outcomes[0],))
        revision_2 = key_for(("history/v2", revision_1, outcomes[1]))
        node_2 = _make_history_node(runtime, node_1, revision_2, 2, (outcomes[1],))
    finally:
        runtime.close()

    assert node_2.codec == history_node_codec.identity
    assert source.get(node_2, history_node_codec)["parent"]["identity"] == node_1.identity.digest

    destination = DataStore()
    destination.import_references(source, (node_2,))
    assert destination.get(node_1, history_node_codec)["count"] == 1
    assert destination.get(outcomes[0], JSONCodec()) == payloads[0]
    assert destination.get(outcomes[1], JSONCodec()) == payloads[1]


def test_unpack_checkpoint_reads_legacy_json_history_node() -> None:
    """Finding 9: legacy JSON-coded nodes remain readable."""
    data = DataStore()
    runtime = Runtime(data=data)
    try:
        records = (
            TrialOutcome("work-a", "completed", (), (), ()),
            TrialOutcome("work-b", "completed", (), (), ()),
        )
        blobs = tuple(data.put(record, design_codec) for record in records)
        revision = key_for(())
        for blob in blobs:
            revision = key_for(("history/v2", revision, blob))
        legacy_node = {
            "schema": _HISTORY_NODE_SCHEMA,
            "revision": revision.digest,
            "count": len(blobs),
            "parent": None,
            "outcomes": [_blob_record(blob) for blob in blobs],
        }
        node_blob = data.put(legacy_node, JSONCodec())
        raw = {
            "state": None,
            "history_revision": revision,
            "history_count": len(blobs),
            "history_node": node_blob,
            "pending": (),
            "finished": False,
            "rng": None,
        }
        unpacked = _unpack_checkpoint(runtime, raw)
        assert unpacked["history"].revision == revision
        assert unpacked["history"].records == records
    finally:
        runtime.close()

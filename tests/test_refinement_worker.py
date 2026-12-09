"""CPU-only acceptance of resident evaluator workers and durable raw receipts."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import time

import numpy as np
from omegaconf import OmegaConf
import pytest

import run
from astrolabe.cli import app
from astrolabe.core import global_config
from astrolabe.design import refinement_worker as worker
from astrolabe.design.legacy import LegacyContext
from astrolabe.design.native_scores import restore_scores
from astrolabe.design.native_refinement import _SCORE_RECEIPT_CODEC
from astrolabe.design.runtime import ContractConflict, OutcomeUnknown
from astrolabe.design.store import BlobUnavailable, DataStore, design_codec
from astrolabe.design.types import Assignment, Blob, Key, SequenceEntity
from astrolabe.evaluators.registry import EvaluatorRegistry
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, EvaluatorContract
from astrolabe.evaluators.scores import Scores
from astrolabe.losses.base import LossEngine


STATE = "worker-test-state"
ASSEMBLIES = ("AB", "C")


def _config():
    return OmegaConf.to_yaml(OmegaConf.create({
        "task_name": "worker_cpu", "seed": 71, "out_dir": "/unused",
        "raw_model_results_dir": "/unused", "seqs": {"A": "AC", "B": "GG", "C": "+GG"},
        "types": {"A": "protein", "B": "protein", "C": "protein"},
        "homologies": {}, "named_files": {}, "debug": False,
        "exclude_AA": "", "initializer": {"kind": "sequence_sampling", "sampling": {"method": "random"}},
        "enable_pyrosetta": False, "skip_complex_poses": True,
        "per_residue_scores": None, "post_eval_hooks": None,
        "structure_start": None, "obabel_path": None, "predocker": {"predocker_terms": {}},
        "mutator": {"mutator_terms": {"unused": {"_type": "never_construct"}},
                    "selector_expression": None},
        "evaluator": {"evaluator_terms": {"fold": {"_type": "worker_fake"}}},
        "stages": {"default": {"oligo": list(ASSEMBLIES),
                               "weighted_score_expression": "0",
                               "mutators": ["unused"], "mutation_num": 1,
                               "evaluator": "fold"}},
        "loss": {"loss_terms": {}, "expression_terms": {}},
    }))


class _Evaluator(Evaluator):
    core_contract = EvaluatorContract(frozenset(), CoreExecution.LOCAL)

    def __init__(self, output_dir, calls):
        self.output_dir = Path(output_dir)
        self.calls = calls
        self.fail = False
        self.shutdown_calls = 0
        # Constructor randomness must not affect per-request prediction RNG.
        random.random()
        np.random.random(13)

    def evaluate(self, inputs, runtime_config):
        sequences = {name: [chain.sequence for chain in value.chains]
                     for name, value in inputs.items()}
        draw = [random.random(), float(np.random.random())]
        self.calls.append({"sequences": sequences, "step": global_config.current_run_state.step,
                           "seeds": {name: list(value.rng_seeds) for name, value in inputs.items()},
                           "output": str(self.output_dir), "draw": draw})
        if self.fail:
            raise RuntimeError("injected native prediction failure")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        content = json.dumps(sequences, sort_keys=True)
        (self.output_dir / "confidence.json").write_text(content)
        structure = Path(global_config.runtime_resources.out_dir) / "structures" / f"step_{global_config.current_run_state.step}.cif"
        structure.write_text(content)
        # Exercise restoration even when an evaluator mutates legacy state.
        global_config.design_state.protomers["A"].sequence  # real native projection above
        next(iter(global_config.design_state.segments.values())).sequence = "YY"
        scores = Scores(
            names=list(inputs),
            plddt={name: [np.asarray(draw, dtype=np.float32)] for name in inputs},
            complex_paths={next(iter(inputs)): structure},
        )
        scores.worker_test_extension = {"draw": draw, "sequences": sequences}
        return scores

    def shutdown(self):
        self.shutdown_calls += 1


def _install(monkeypatch, calls):
    import astrolabe.mutators.base as mutator_base
    from astrolabe.runtime import pipeline_init, pipeline_setup

    def factory(term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf):
        return _Evaluator(Path(raw_model_results_dir) / "fake", calls)

    monkeypatch.setitem(EvaluatorRegistry._registry, "worker_fake", factory)

    def forbidden(*args, **kwargs):
        raise AssertionError("worker must not construct mutators or replay initialization")

    monkeypatch.setattr(mutator_base, "build_mutators", forbidden)
    monkeypatch.setattr(pipeline_init, "apply_initializer", forbidden)
    monkeypatch.setattr(pipeline_setup, "load_pipeline_components", forbidden)
    monkeypatch.setattr(run, "build_mutators", forbidden)
    monkeypatch.setattr(run, "apply_initializer", forbidden)
    monkeypatch.setattr(run, "load_pipeline_components", forbidden)


@pytest.fixture(autouse=True)
def _isolate_worker(monkeypatch):
    monkeypatch.setattr(worker, "_WORKER", None)
    global_config.reset()
    yield
    if worker._WORKER is not None:
        worker._WORKER.shutdown()
        worker._WORKER.finalizer.cancel()
        worker.atexit.unregister(worker._WORKER.shutdown)
    global_config.reset()


@pytest.fixture
def session(tmp_path, monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    args = (_config(), str(tmp_path / "data"), ASSEMBLIES, STATE, str(tmp_path / "worker"))
    worker.initialize(*args)
    return worker._WORKER, calls, args


def _task(session, *, request="request-one", replacements=None, seed=71, step=3):
    owner, _calls, _args = session
    translation = owner.translation
    candidate = translation.candidate
    assignments = tuple(
        Assignment(assignment.variable, replace(assignment.value, tokens=tuple(replacements[assignment.variable])))
        for assignment in candidate.assignments
        if replacements and assignment.variable in replacements
    )
    if assignments:
        candidate = translation.system.edit(candidate, assignments, data=owner.data)
    blob = owner.data.put(candidate, design_codec)
    owner.data.persist((blob,))
    return {"id": 0, "kind": "evaluate", "generation": 1, "parent_id": 9,
            "seed": seed, "sequence": "opaque-parent-label", "step": step,
            "_request_hash": request, "candidate_blob": asdict(blob),
            "candidate_identity": candidate.identity.digest,
            "system_identity": candidate.system.digest,
            "scoring_identity": "a" * 64,
            "loss_order": list(owner.loss.loss_specs),
            "job": {"identity": {"digest": "parent-job-digest"}, "codec": "parent-job/v1"}}


def _fresh_data(owner):
    data = DataStore(owner.data.root)
    for codec in owner.codecs.values():
        data.register(codec)
    return data


def _replace_worker(owner, args, role):
    owner.shutdown()
    owner.finalizer.cancel()
    worker.atexit.unregister(owner.shutdown)
    worker._WORKER = None
    worker.initialize(*args, role=role)
    return worker._WORKER


@pytest.fixture
def import_source(session, tmp_path):
    owner, calls, args = session
    source = tmp_path / "source"
    args = (args[0], str(source / ".framework" / "data"), *args[2:4],
            str(source / ".prediction_workers"))
    owner = _replace_worker(owner, args, "prediction")
    task = {**_task((owner, calls, args), step=0), "generation": 0, "parent_id": None}
    raw = worker.execute(task)
    path = owner.receipts / (task["_request_hash"] + ".json")
    calls.clear()
    return owner, calls, args, task, raw, path


@pytest.mark.parametrize("damage", [
    "candidate",
    "seed",
    "child",
    "missing_blob",
    "corrupt_blob",
    "missing_sidecar",
    "corrupt_sidecar",
    "unfinished",
    "missing_rng",
    "missing_rng_blob",
    "corrupted_digest",
])
def test_root_import_rejects_invalid_evidence_before_prediction(import_source, tmp_path, damage):
    owner, calls, _args, task, raw, path = import_source
    source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    task = {**task, "_request_hash": "new-root"}
    expected_exc: type[Exception] = ContractConflict
    expected_cause: type[Exception] | None = None
    expected_match: str | None = None
    if damage == "candidate":
        task["candidate_identity"] = "f" * 64
        expected_match = "candidate_identity"
    elif damage == "seed":
        task["seed"] += 1
        expected_match = "seed"
    elif damage == "child":
        task["parent_id"] = 2
        expected_match = "root"
    elif damage in {"missing_blob", "corrupt_blob", "missing_rng_blob"}:
        blob = worker._blob(
            raw["prediction_after_rng"] if damage == "missing_rng_blob" else raw["raw_scores"]
        )
        if owner.data._checkpoint_db is not None:
            import sqlite3

            with sqlite3.connect(owner.data._checkpoint_db) as conn:
                if damage in {"missing_blob", "missing_rng_blob"}:
                    cursor = conn.execute(
                        "DELETE FROM objects WHERE codec=? AND digest=?",
                        (blob.codec, blob.identity.digest),
                    )
                else:
                    cursor = conn.execute(
                        "UPDATE objects SET payload=? WHERE codec=? AND digest=?",
                        (b"corrupt", blob.codec, blob.identity.digest),
                    )
                assert cursor.rowcount == 1
                conn.commit()
        else:
            blob_path = owner.data._path_for(blob)
            assert blob_path.is_file()
            blob_path.unlink() if damage != "corrupt_blob" else blob_path.write_bytes(b"corrupt")
        expected_exc = OutcomeUnknown
        expected_cause = ValueError if damage == "corrupt_blob" else BlobUnavailable
    elif damage in {"missing_sidecar", "corrupt_sidecar"}:
        sidecar = Path(raw["sidecars"][0]["path"])
        sidecar.unlink() if damage == "missing_sidecar" else sidecar.write_bytes(b"corrupt")
        expected_exc = OutcomeUnknown
    elif damage == "unfinished":
        path = path.with_suffix(".issued.json")
        expected_match = "completed raw receipt"
    elif damage == "missing_rng":
        damaged = dict(raw)
        del damaged["prediction_after_rng"]
        path.write_text(json.dumps(damaged), encoding="utf-8")
        # Recompute preflight digest so this case tests missing RNG rather than digest drift.
        source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_exc = OutcomeUnknown
        expected_cause = KeyError
    elif damage == "corrupted_digest":
        source_sha256 = "0" * 64
        expected_exc = ContractConflict
        expected_match = "source root receipt changed after preflight"
    with pytest.raises(expected_exc) as exc_info:
        worker.import_root_prediction(
            path, source_sha256=source_sha256, task=task,
            data=DataStore(tmp_path / "target-data"), output_root=tmp_path / "target",
        )
    if expected_cause is not None:
        assert isinstance(exc_info.value.__cause__, expected_cause)
        if damage == "missing_rng":
            assert exc_info.value.__cause__.args == ("prediction_after_rng",)
        elif damage == "corrupt_blob":
            assert "digest" in str(exc_info.value.__cause__).lower()
    if expected_match is not None:
        assert expected_match in str(exc_info.value)
    assert calls == []
    assert not (tmp_path / "target" / "receipts").exists()


def test_split_roles_reuse_raw_without_score_model_or_prediction_replay(session, monkeypatch):
    owner, calls, args = session
    task = _task(session)
    raw = worker.execute(task)
    (owner.receipts / "request-one.score.json").unlink()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Score must not construct or evaluate a model")

    import astrolabe.evaluators.utils as evaluator_utils
    from astrolabe.runtime import pipeline_eval

    monkeypatch.setattr(evaluator_utils, "construct_evaluators", forbidden)
    monkeypatch.setattr(pipeline_eval, "perform_evaluation", forbidden)
    monkeypatch.setattr(run, "construct_evaluators", forbidden)
    monkeypatch.setattr(run, "perform_evaluation", forbidden)
    scorer = _replace_worker(owner, args, "score")
    assert scorer.constructor_count == 0
    assert scorer.evaluators == {}
    scored = worker.execute(task)
    assert scored["raw_scores"] == raw["raw_scores"]
    assert scored["score_worker_pid"] == os.getpid()
    assert len(calls) == 1
    assert worker.ready() == json.loads((scorer.session_root / "ready.json").read_text())
    with pytest.raises(OutcomeUnknown):
        worker.execute({**task, "_request_hash": "missing-raw"})
    Path(raw["sidecars"][0]["path"]).write_text("damaged")
    with pytest.raises(OutcomeUnknown):
        worker.execute(task)
    assert len(calls) == 1




@pytest.mark.parametrize("phase", ["evaluation", "snapshot", "persist", "commit"])
def test_unknown_never_replays_and_preserves_issued(session, monkeypatch, phase):
    owner, calls, _ = session
    task = _task(session)

    def fail(*args, **kwargs):
        raise RuntimeError(f"injected {phase} failure")

    if phase == "evaluation":
        owner.evaluator.fail = True
    elif phase == "snapshot":
        monkeypatch.setattr(worker, "snapshot_scores", fail)
    elif phase == "persist":
        monkeypatch.setattr(owner.data, "persist", fail)
    else:
        monkeypatch.setattr(worker, "_complete", fail)
    with pytest.raises(OutcomeUnknown):
        worker.execute(task)
    assert (owner.receipts / "request-one.issued.json").exists()
    assert not (owner.receipts / "request-one.json").exists()
    owner.evaluator.fail = False
    with pytest.raises(OutcomeUnknown):
        worker.execute(task)
    with pytest.raises(ContractConflict):
        worker.execute({**task, "sequence": "changed"})
    assert len(calls) == 1
    assert global_config.design_state.protomers["A"].sequence == "AC"


@pytest.mark.parametrize("damage", ["truncated", "missing-score", "sidecar", "missing-rng"])
def test_incomplete_completed_receipt_is_unknown(session, damage):
    owner, calls, _ = session
    task = _task(session)
    result = worker.execute(task)
    receipt = owner.receipts / "request-one.json"
    if damage == "truncated":
        receipt.write_text('{"request":')
    elif damage == "missing-score":
        owner.data._path_for(worker._blob(result["raw_scores"])).unlink()
    elif damage == "missing-rng":
        owner.data._path_for(worker._blob(result["prediction_after_rng"])).unlink()
    else:
        Path(result["sidecars"][0]["path"]).write_text("modified")
    with pytest.raises(OutcomeUnknown):
        worker.execute(task)
    assert len(calls) == 1


@pytest.mark.parametrize("record", ["{", "{}", '{"request":null}'])
def test_incomplete_issued_receipt_cannot_replay(session, record):
    owner, calls, _ = session
    task = _task(session)
    (owner.receipts / "request-one.issued.json").write_text(record)
    with pytest.raises((OutcomeUnknown, ContractConflict)):
        worker.execute(task)
    assert not calls


@pytest.mark.parametrize("field", ["candidate_identity", "system_identity"])
def test_candidate_identity_mismatch_is_rejected_before_issue(session, field):
    owner, calls, _ = session
    task = _task(session)
    task[field] = "not-the-persisted-candidate"
    with pytest.raises(ContractConflict):
        worker.execute(task)
    assert not list(owner.receipts.iterdir())
    assert not calls




def _spawn_initialize(*args):
    # Monkeypatch inside the child, rather than relying on inherited globals.
    patches = pytest.MonkeyPatch()
    _install(patches, [])
    worker.initialize(*args)


def _spawn_recovery_initialize(*args):
    _spawn_initialize(*args)
    worker._WORKER.evaluator.fail = True


def _spawn_scoring_initialize(args, barrier, parent_pid):
    _spawn_initialize(*args)
    owner = worker._WORKER
    original = owner.loss.compute_loss

    def compute(scores, runtime_config, **identities):
        assert os.getpid() != parent_pid
        request = Path(global_config.runtime_resources.out_dir).name
        assert (owner.receipts / f"{request}.json").is_file()
        assert not (owner.receipts / f"{request}.score.json").exists()
        started = time.monotonic()
        barrier.wait(timeout=30)
        value = sum(index * index for index in range(200000))
        result = original(scores, runtime_config, **identities)
        (global_config.runtime_resources.raw_model_results_dir / "derived.txt").write_text(str(value))
        scores.score_test_extension = {
            "pid": os.getpid(), "started": started, "finished": time.monotonic(),
            "draw": [random.random(), float(np.random.random())],
            "active": global_config.design_state.protomers["A"].mutated_sequence,
            "term_order": list(owner.loss.loss_specs),
            "context": runtime_config,
        }
        return result

    owner.loss.compute_loss = compute


def test_spawn_cpu_scores_overlap_and_raw_only_recovery_never_predicts(session):
    owner, _calls, args = session
    first = _task(session)
    second = _task(session, request="request-two")
    config = OmegaConf.to_container(OmegaConf.create(args[0]), resolve=True)
    config["loss"]["loss_terms"] = {
        "left": {"_type": "plddt", "oligomer_specific": ["AB"]},
        "right": {"_type": "plddt", "oligomer_specific": ["C"]},
    }
    config["stages"]["default"]["weighted_score_expression"] = "2 * left - right"
    args = (OmegaConf.to_yaml(OmegaConf.create(config)), *args[1:])
    from astrolabe.design.configured_refinement import snapshot_score_context
    score_context = {
        "state_conflict_diagnostics": OmegaConf.create({"enabled": False, "terms": ["left"]}),
        "score_catalog": [{"source": "mutator.dplm", "name": "entropy_norm", "entity": "AB"}],
        "score_queries": {"entropy": {"source": "mutator.dplm", "name": "entropy_norm", "snapshot": "producer:DPLM"}},
        "strict_score_contributions": [{"source": "mutator.dplm", "name": "entropy_norm", "value": .7,
                                         "snapshot": "producer-snapshot", "input_snapshot": "accepted-snapshot",
                                         "subject": "proposal", "relation": "proposal_on_reference"}],
        "score_snapshots": {"last_accepted": "accepted-snapshot", "producer:DPLM": "producer-snapshot"},
    }
    context_blob = snapshot_score_context(score_context, owner.data)
    frozen_context = restore_scores(context_blob, owner.data, owner.root / "context-view")
    assert frozen_context.configured_runtime_config["state_conflict_diagnostics"] == {
        "enabled": False, "terms": ["left"],
    }
    for task in (first, second):
        task["loss_order"] = ["right", "left"]
        task["score_context"] = asdict(context_blob)
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    with ProcessPoolExecutor(max_workers=2, mp_context=context,
                             initializer=_spawn_scoring_initialize,
                             initargs=(args, barrier, os.getpid())) as pool:
        futures = [pool.submit(worker.execute, task) for task in (first, second)]
        receipts = [future.result(timeout=90) for future in futures]
    score_receipts = [_fresh_data(owner).get(worker._blob(item["score_receipt"]), _SCORE_RECEIPT_CODEC)
                      for item in receipts]
    views = [restore_scores(item.measured_scores, _fresh_data(owner), owner.root / f"view-{index}")
             for index, item in enumerate(score_receipts)]
    assert receipts[0]["score_worker_pid"] != receipts[1]["score_worker_pid"]
    assert all(item["score_worker_pid"] != os.getpid() for item in receipts)
    raw_scores = restore_scores(score_receipts[0].raw_scores, _fresh_data(owner), owner.root / "serial-input")
    engine = LossEngine(config["loss"], validate_config=False)
    engine.setup("2 * left - right", None, None, validate_config=False)
    engine.loss_specs = {name: engine.loss_specs[name] for name in first["loss_order"]}
    engine.loss_names = first["loss_order"]
    from astrolabe.design.configured_refinement import measure_configured_scores
    serial = measure_configured_scores(
        engine, raw_scores, {}, ASSEMBLIES,
        candidate_id=first["candidate_identity"],
        system_id=first["system_identity"],
        request_id=first["_request_hash"],
    )
    assert score_receipts[0].measurement.score == score_receipts[1].measurement.score == serial.score
    assert score_receipts[0].measurement.metrics["loss"] == score_receipts[1].measurement.metrics["loss"] == serial.metrics["loss"]
    assert all(view.score_test_extension["term_order"] == ["right", "left"] for view in views)
    assert all(view.score_test_extension["context"] == score_context for view in views)
    assert score_receipts[0].after_rng == score_receipts[1].after_rng
    assert views[0].score_test_extension["draw"] == views[1].score_test_extension["draw"]
    intervals = [view.score_test_extension for view in views]
    assert max(row["started"] for row in intervals) < min(row["finished"] for row in intervals)
    assert [view.score_test_extension["active"] for view in views] == ["AC", "AC"]
    assert all(not (Path(item["job_raw_dir"]) / "derived.txt").exists() for item in receipts)
    assert all((Path(item["score_raw_dir"]) / "derived.txt").is_file() for item in receipts)
    # Removing only the CPU receipt preserves the paid raw prediction. A fresh
    # worker with an evaluator that fails must still complete Score recovery.
    (owner.receipts / "request-one.score.json").unlink()
    owner.evaluator.fail = True
    owner.loss = engine
    recovered = worker.execute(first)
    assert not owner.evaluator.calls
    recovered_score = _fresh_data(owner).get(worker._blob(recovered["score_receipt"]), _SCORE_RECEIPT_CODEC)
    assert recovered_score.raw_scores == score_receipts[0].raw_scores
    assert recovered_score.measurement.score == score_receipts[0].measurement.score

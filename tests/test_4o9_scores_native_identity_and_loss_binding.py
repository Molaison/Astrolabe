"""CPU contracts only: real score/Loss/decision owners, no GPU qualification."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, ProteinChain
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.decision_context import DecisionCandidateContext
from astrolabe.design.legacy import translate_legacy_state
from astrolabe.design.reference_codecs import LEGACY_REFERENCE_CODECS
from astrolabe.design.native_core_prediction import evaluate_live_core
from astrolabe.design.native_flow import NativeFlow, run_native_optimization
from astrolabe.design.native_score_capture import NativeGroupScoreCapture, read_native_group_scores
from astrolabe.design.runtime import ContractConflict, Runtime
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import Assessment, Assignment, key_for, manifest
from astrolabe.evaluators.evaluation_metric_reference import EvaluatorMetricReferenceError, resolve_score_scalar
from astrolabe.evaluators.aggregation import SCALAR_CONTRACTS
from astrolabe.evaluators.contract import EvaluationRequest, Metric, SampleKey, SamplePrediction, StatePrediction
from astrolabe.evaluators.dummy import DummyEvaluator
from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
from astrolabe.evaluators.scores import Scores
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_manager import StageManager
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config


@pytest.fixture(autouse=True)
def clean_owners():
    global_config.reset()
    yield
    global_config.reset()


def molecular_state(tmp_path):
    state = global_config.design_state
    state.segment_manager = SegmentManager()
    protomer = Protomer("A", "AAAA", "p")
    state.protomers["A"] = protomer
    state.mutable_protomers["A"] = protomer
    global_config.runtime_resources.out_dir = tmp_path
    global_config.decision_policy.initial_temperature = 0.05
    data = DataStore()
    for codec in LEGACY_REFERENCE_CODECS:
        data.register(codec)
    translation = translate_legacy_state(assemblies=["A"], data=data)
    return data, translation


def folds():
    return {"A": CoreInput(name="A", chains=[ProteinChain(id="A", sequence="AAAA", ptms=[])], rng_seeds=[17])}


def native_member(tmp_path, request, alias, value, *, include_ptm=True):
    """A declared native reply fixture; no model inference is asserted."""
    path = tmp_path / f"{alias}-{request.request_id}.pdb"
    path.write_text("END\n")
    sample = SampleKey("diffusion:0", 17)
    metrics = (Metric("plddt_mean", np.float32(0.8), "fraction"),)
    if include_ptm:
        metrics += (Metric("ptm", np.float64(value), "fraction"),)
    result = Scores(names=["A"], plddt={"A": [0.8]},
                    ptm={"A": [value]} if include_ptm else None, complex_paths={"A": path})
    result.bind_producer(alias, request.request_id)
    result.bind_predictions((StatePrediction("A", (SamplePrediction(sample, path, metrics),), sample),),
                            producer=alias, request_id=request.request_id)
    attach_evaluation_records(result, observe_evaluation_inputs(request.inputs),
                              invocation_id=request.request_id, step=0, committed_stage="default",
                              execution_stage="default", backend_alias="esmfold2", evaluator_alias=alias)
    return result


def group_capture(tmp_path, runtime=None, *, missing_metric=False):
    data, translation = molecular_state(tmp_path)
    capture = NativeGroupScoreCapture(data, translation.system, translation.candidate,
                                     output=tmp_path / "native_scores",
                                     protocol={"seed": np.int64(17), "output": tmp_path})
    request = EvaluationRequest(folds(), runtime or {}, "native-request")
    contracts = {alias: SCALAR_CONTRACTS["esmfold2"] for alias in ("E1", "E2")}
    capture.issue(request, contracts, stage="default")
    members = {alias: native_member(tmp_path, request, alias, value,
                                   include_ptm=not (missing_metric and alias == "E2"))
               for alias, value in (("E1", 0.3), ("E2", 0.7))}
    for alias, scores in members.items():
        capture.member(alias, scores)
    aggregate = Scores.aggregate_evaluators(members, contracts=contracts, assemblies=("A",),
                                          request_id=request.request_id, stage="default")
    capture.complete(aggregate)
    return capture, aggregate, translation


def test_nested_effective_runtime_is_json_native_and_frozen(tmp_path):
    config = OmegaConf.create({"seed": 17, "nested": {"seeds": ["${seed}", 19],
                                                        "options": [{"count": 2}]}})
    runtime = {"nested": config.nested, "path": tmp_path, "count": np.int64(3),
               "enabled": np.bool_(True), "rate": np.float32(0.5), "shape": (2, 3),
               "array": np.array([4, 5], dtype=np.int32)}
    capture, _, _ = group_capture(tmp_path, runtime)
    frozen = capture.data.get(capture.runtime_config, JSONCodec())
    assert frozen == {"nested": {"seeds": [17, 19], "options": [{"count": 2}]},
                      "path": str(tmp_path), "count": 3, "enabled": True, "rate": 0.5,
                      "shape": [2, 3], "array": [4, 5]}
    json.dumps(frozen, allow_nan=False)
    config.seed = 23
    assert runtime["nested"].seeds[0] == 23
    assert capture.data.get(capture.runtime_config, JSONCodec()) == frozen
    second = NativeGroupScoreCapture(capture.data, capture.system, capture.candidate,
                                    output=tmp_path / "second", protocol={})
    second.issue(EvaluationRequest(folds(), frozen), capture.contracts, stage="default")
    assert capture.data.get(second.runtime_config, JSONCodec()) == frozen


@pytest.mark.parametrize("bad", [object(), np.float64(float("nan"))])
def test_capture_rejects_unsupported_runtime_before_issuing(tmp_path, bad):
    data, translation = molecular_state(tmp_path)
    capture = NativeGroupScoreCapture(data, translation.system, translation.candidate,
                                     output=tmp_path / "capture", protocol={})
    with pytest.raises((TypeError, ValueError)):
        capture.issue(EvaluationRequest(folds(), {"nested": {"bad": bad}}),
                      {"E1": SCALAR_CONTRACTS["esmfold2"]}, stage="default")
    assert capture.request is None


def test_native_evidence_cold_process_resolves_qualified_loss(tmp_path):
    capture, _, translation = group_capture(tmp_path, OmegaConf.create({"nested": {"values": [1, 2]}}))
    inputs = manifest(())
    assessment = Assessment(key_for("evidence"), key_for("objective"), key_for("history"), (1.0,), (), inputs)
    capture.publish(translation.candidate, assessment)
    pointer = tmp_path / "native_scores/receipt.json"
    code = dedent("""
        import json, sys
        from astrolabe.design.native_score_capture import read_native_group_scores
        from astrolabe.losses.base import LossEngine
        from astrolabe.evaluators.evaluation_metric_reference import resolve_score_scalar
        restored = read_native_group_scores(sys.argv[1], sys.argv[2], candidate_id=sys.argv[3], request_id='native-request')
        scores = restored.aggregate
        engine = LossEngine({'loss_terms': {}}, validate_config=False)
        engine.setup('evaluator.E1.A.ptm + evaluator.E2.A.ptm', None, None, validate_config=False)
        value, terms = engine.compute_loss(scores, {}, candidate_id=sys.argv[3],
                                          system_id=restored.receipt.system.identity.digest, request_id='native-request')
        assert abs(value - 1.0) < 1e-7
        assert terms.loss_publication['published'] > 0
        records = [r for owner in scores.scopes.values() for r in owner.native]
        assert {r.producer for r in records if r.producer_kind == 'evaluator'} == {'E1', 'E2'}
        assert all(r.candidate_id == sys.argv[3] and r.request_id == 'native-request' for r in records)
        print(json.dumps({'value': value, 'members': sorted(restored.members), 'loss_publications': terms.loss_publication['published']}))
    """)
    result = subprocess.run([sys.executable, "-c", code, str(pointer), str(tmp_path / "cold"),
                             translation.candidate.identity.digest], text=True, capture_output=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "value": 1.0, "members": ["E1", "E2"], "loss_publications": 1}
    with pytest.raises(ValueError, match="does not match"):
        read_native_group_scores(pointer, tmp_path / "wrong", candidate_id="another-candidate")


def test_missing_e2_metric_is_unavailable_and_never_falls_back(tmp_path):
    _, scores, translation = group_capture(tmp_path, missing_metric=True)
    engine = LossEngine({"loss_terms": {}}, validate_config=False)
    engine.setup("evaluator.E2.A.ptm", None, None, validate_config=False)
    with pytest.raises(EvaluatorMetricReferenceError, match="unavailable|no published"):
        engine.compute_loss(scores, {}, candidate_id=translation.candidate.identity.digest,
                            system_id=translation.system.identity.digest, request_id="native-request")
    assert scores.availability["ptm", "A"] == "missing"
    assert resolve_score_scalar(scores, "A", "E1", "ptm", producer_kind="evaluator") == pytest.approx(0.3)


def test_missing_e2_member_cannot_finalize(tmp_path):
    data, translation = molecular_state(tmp_path)
    capture = NativeGroupScoreCapture(data, translation.system, translation.candidate,
                                     output=tmp_path / "incomplete", protocol={})
    request = EvaluationRequest(folds(), {}, "request")
    capture.issue(request, {alias: SCALAR_CONTRACTS["esmfold2"] for alias in ("E1", "E2")}, stage="default")
    scores = native_member(tmp_path, request, "E1", 0.3)
    capture.member("E1", scores)
    with pytest.raises(ValueError, match="every expected Evaluator"):
        capture.complete(scores)
    assert not (tmp_path / "incomplete/receipt.json").exists()


def test_short_reference_qualifies_actual_metric_publication(tmp_path):
    _, scores, _ = group_capture(tmp_path)
    assert resolve_score_scalar(scores, "A", "E2", "ptm") == pytest.approx(0.7)
    # A same-alias invocation lacking the metric cannot become a competing producer.
    request = EvaluationRequest(folds(), {}, "empty-request")
    no_metric = native_member(tmp_path, request, "E2", 0.9, include_ptm=False)
    scores.evaluation_records += no_metric.evaluation_records
    assert resolve_score_scalar(scores, "A", "E2", "ptm") == pytest.approx(0.7)
    with pytest.raises(EvaluatorMetricReferenceError, match="no published"):
        resolve_score_scalar(no_metric, "A", "E2", "ptm")
    second = native_member(tmp_path, EvaluationRequest(folds(), {}, "second"), "E2", 0.9)
    scores.evaluation_records += second.evaluation_records
    with pytest.raises((EvaluatorMetricReferenceError, ValueError), match="ambiguous|multiple|2"):
        resolve_score_scalar(scores, "A", "E2", "ptm")


@pytest.mark.parametrize("expression", ["A.E2.ptm", "evaluator.E2.A.ptm"])
def test_loss_consumer_resolves_the_unique_publishing_evaluator(tmp_path, expression):
    _, scores, translation = group_capture(tmp_path)
    engine = LossEngine({"loss_terms": {}}, validate_config=False)
    engine.setup(expression, None, None, validate_config=False)
    value, terms = engine.compute_loss(
        scores, {}, candidate_id=translation.candidate.identity.digest,
        system_id=translation.system.identity.digest, request_id="native-request",
    )
    assert value == pytest.approx(0.7)
    assert terms.loss_publication["published"] == 1
    assert resolve_score_scalar(scores, "system", "objective", "weighted_score",
                                producer_kind="loss") == pytest.approx(0.7)


def test_loss_consumer_rejects_ambiguous_evaluator_invocations(tmp_path):
    _, scores, translation = group_capture(tmp_path)
    other = native_member(tmp_path, EvaluationRequest(folds(), {}, "another-request"), "E2", 0.9)
    scores.evaluation_records += other.evaluation_records
    engine = LossEngine({"loss_terms": {}}, validate_config=False)
    engine.setup("A.E2.ptm", None, None, validate_config=False)
    with pytest.raises(EvaluatorMetricReferenceError, match="ambiguous"):
        engine.compute_loss(
            scores, {}, candidate_id=translation.candidate.identity.digest,
            system_id=translation.system.identity.digest, request_id="native-request",
        )
    assert not any(row.producer == "objective" for row in scores.overall.native)


def startup_config(expression="loss.fraction.system.value"):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "config"), version_base=None):
        base = compose(config_name="base")
    OmegaConf.set_struct(base, False)
    return OmegaConf.merge(base, {"seed": 17, "steps": 1, "seqs": {"A": "AAAA"},
        "evaluator": {"evaluator_terms": {"cpu": {"_type": "dummy"}}},
        "mutator": {"mutator_terms": {"m": {"_type": "mcmc"}}},
        "stages": {"default": {"oligo": ["A"], "evaluator": "cpu", "mutators": ["m"],
                               "mutation_num": 1, "weighted_score_expression": expression}},
        "loss": {"loss_terms": {"fraction": {"_type": "sequence_residue_fraction",
                                               "included_protomers": "A", "residues": "A"}}}})


@pytest.mark.parametrize("expression", ["loss.fraction.system.value", "system.fraction.value"])
def test_startup_accepts_bound_ordinary_loss_reference(expression):
    validate_startup_config(startup_config(expression), check_dependencies=False, resolve_environment=False)


@pytest.mark.parametrize("capture", [False, True])
def test_public_multi_evaluator_gate_stays_closed(capture):
    cfg = startup_config("0")
    cfg.evaluator.evaluator_terms = {"E1": {"_type": "esmfold2"}, "E2": {"_type": "esmfold2"}}
    cfg.stages.default.evaluator = ["E1", "E2"]
    cfg.native_scores_capture = capture
    with pytest.raises(StartupValidationError, match="multiple Evaluators are disabled.*qualification has not passed"):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


@pytest.mark.parametrize("expression", ["A.fold.iptm", "evaluator.fold.A.iptm"])
def test_startup_rejects_known_nonpublishing_evaluator(expression):
    cfg = startup_config(expression)
    cfg.evaluator.evaluator_terms = {"fold": {"_type": "esmfold"}}
    cfg.stages.default.evaluator = "fold"
    with pytest.raises(StartupValidationError, match="does not publish|unverified metric publication"):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


def trajectory_setup(tmp_path, *, steps=2, stage_transition=False):
    data, translation = molecular_state(tmp_path)
    engine = LossEngine({"loss_terms": {"fraction": {"_type": "sequence_residue_fraction",
                                                        "included_protomers": "A", "residues": "A"}}},
                        runtime_context=global_config.build_runtime_context(), validate_config=False)
    evaluator = DummyEvaluator()
    evaluator.alias = "cpu"
    global_config.components.evaluators = {"cpu": evaluator}
    stage_config = {"default": {"oligo": ["A"], "evaluator": "cpu",
        "mutators": ["m"], "mutation_num": 1, "weighted_score_expression": "loss.fraction.system.value",
        "acceptance_threshold": "1"}}
    if stage_transition:
        stage_config["next"] = {"_entrance": "step == 0 and loss.fraction.system.value == 1",
                                "weighted_score_expression": "2 * loss.fraction.system.value"}
    stages = StageManager(OmegaConf.create(stage_config), loss_computer=engine)
    global_config.components.stage_manager = stages
    global_config.components.loss_computer = engine
    args = SimpleNamespace(steps=steps, seed=17, out_dir=tmp_path, task_name="4o9-cpu",
                           post_eval_hooks=None, enable_pyrosetta=False, skip_complex_poses=True,
                           per_residue_scores=None, evaluator=None, search=None, mutator=None)
    return data, translation, engine, evaluator, stages, args


def test_real_ordinary_cpu_trajectory_publishes_bound_losses(tmp_path, record_property):
    import run
    from astrolabe.mutators.random_substitution import RandomSubstitutionMutator

    _, translation, engine, evaluator, stages, args = trajectory_setup(tmp_path)
    mutator = RandomSubstitutionMutator("uniform", "random", avoid_current_residue=True)
    mutator.alias = "m"
    mutator.proposal_kind = "mcmc"
    mutator.see_previous_mutations = False
    global_config.components.mutators = {"m": mutator}
    random_state = np.random.get_state()
    try:
        np.random.seed(17)
        run_native_optimization(args, engine, stages, {},
            initial_loader=lambda: run.perform_evaluation(args, evaluator, {}, 0, ["A"], loss_computer=engine),
            evaluate=run.perform_evaluation, evaluate_proposal=run._evaluate_trajectory_proposal)
    finally:
        np.random.set_state(random_state)
    decisions = global_config.components.decisions
    count = 0
    candidates = set()
    for step, scores in decisions.evaluation_results.items():
        bound = scores.loss_input_binding
        expected = translation.system.edit(translation.candidate, tuple(
            Assignment(row.variable, replace(row.value, tokens=tuple(decisions.sequences[step]["pA"])))
            for row in translation.candidate.assignments
        ))
        assert bound["candidate_id"] == expected.identity.digest
        records = [r for r in scores.overall.native if r.producer_kind == "loss"]
        assert records
        assert all(r.candidate_id == bound["candidate_id"] and r.request_id == bound["request_id"] for r in records)
        assert all(r.sample is None for r in records)
        candidates.add(bound["candidate_id"])
        assert resolve_score_scalar(scores, "system", "fraction", "value") == decisions.scores[step]
        count += len(records)
    assert len(decisions.evaluation_results) == 2
    assert count > 0
    assert len(candidates) == 2
    print(f"ordinary canonical Loss publications={count}; candidates={len(candidates)}")
    record_property("canonical_loss_publications", count)
    record_property("admitted_candidates", len(candidates))


def test_real_stage_entry_uses_current_loss_definition_and_keeps_history(tmp_path):
    import run

    _, translation, engine, evaluator, stages, args = trajectory_setup(tmp_path, steps=1, stage_transition=True)
    result = run_native_optimization(args, engine, stages, {},
        initial_loader=lambda: run.perform_evaluation(args, evaluator, {}, 0, ["A"], loss_computer=engine),
        evaluate=run.perform_evaluation, evaluate_proposal=run._evaluate_trajectory_proposal)
    assert stages.current_stage == "next"
    bound = result.loss_input_binding
    assert bound["candidate_id"] == translation.candidate.identity.digest
    records = [record for record in result.overall.native if record.producer_kind == "loss"]
    assert records and all(record.candidate_id == bound["candidate_id"] for record in records)
    objectives = {json.loads(record.metric.definition)["stage"]: record
                  for record in records if record.producer == "objective"}
    assert set(objectives) == {"default", "next"}
    objective = objectives["next"]
    assert objective.metric.values == 2.0
    assert json.loads(objective.metric.definition)["stage"] == "next"
    assert objective.request_id == bound["request_id"]


@pytest.mark.parametrize("identity", ["candidate_id", "system_id", "request_id"])
def test_ordinary_binding_rejects_unbound_and_mismatched_inputs(tmp_path, identity):
    data, translation, engine, evaluator, stages, args = trajectory_setup(tmp_path, steps=1)
    flow = NativeFlow(args, engine, stages, {}, initial_evaluation_result=None, initial_loader=None,
                      evaluate=lambda: None, evaluate_proposal=lambda: None, data=data)
    try:
        with Runtime(flow.parts, data=data) as runtime, flow.active(runtime):
            with pytest.raises(ContractConflict, match="no admitted"):
                engine.compute_loss(Scores(names=["A"]), {})
            scores = evaluate_live_core(evaluator, EvaluationRequest(folds(), {}, "live-request")).scores
            assert scores.loss_input_binding["candidate_id"] == translation.candidate.identity.digest
            assert engine.compute_loss(scores, {})[1].loss_publication["published"] > 0
            supplied = dict(scores.loss_input_binding)
            supplied[identity] = "wrong"
            with pytest.raises(ValueError, match="differ"):
                engine.compute_loss(scores, {}, **supplied)
            scores.loss_input_binding = {**scores.loss_input_binding, "candidate_id": "wrong"}
            with pytest.raises(ContractConflict, match="another Candidate"):
                engine.compute_loss(scores, {})
    finally:
        flow.close()


def test_isolated_score_owner_uses_fresh_real_poses_then_cleans_them(tmp_path):
    """Two actual CPU Rosetta structures pass through the isolated Score owner."""
    import pyrosetta
    from astrolabe.design.refinement_worker import _Worker
    from astrolabe.design.native_refinement import _SCORE_RECEIPT_CODEC
    from astrolabe.design.native_scores import restore_scores, snapshot_scores
    from astrolabe.design.store import design_codec
    from astrolabe.runtime.model_execution import capture_random_state

    cfg = startup_config("distance")
    cfg.task_name = "4o9-pose-lifetime"
    cfg.seqs = {"A": "AA", "B": "AA"}
    cfg.stages.default.oligo = ["AB"]
    cfg.loss.loss_terms = {"distance": {"_type": "com_distance", "buried_protomer": "A"}}
    cfg.enable_pyrosetta = True
    cfg.skip_complex_poses = False
    cfg.search = {"algorithm": "beam", "execution": {"mode": "isolated"}}
    owner = _Worker(OmegaConf.to_yaml(cfg), str(tmp_path / "store"), ("AB",),
                    "pose-lifetime", str(tmp_path / "worker"), role="score")
    try:
        candidate = owner.translation.candidate
        candidate_blob = owner.data.put(candidate, design_codec)
        values = []
        for index, separation in enumerate((10.0, 40.0), 1):
            raw = tmp_path / f"input-{index}"
            raw.mkdir()
            pose = pyrosetta.pose_from_sequence("AA")
            pyrosetta.rosetta.core.pose.append_pose_to_pose(pose, pyrosetta.pose_from_sequence("AA"), True)
            for residue in range(pose.chain_begin(2), pose.chain_end(2) + 1):
                for atom in range(1, pose.residue(residue).natoms() + 1):
                    atom_id = pyrosetta.rosetta.core.id.AtomID(atom, residue)
                    pose.set_xyz(atom_id, pose.xyz(atom_id) +
                                 pyrosetta.rosetta.numeric.xyzVector_double_t(separation, 0.0, 0.0))
            pose.pdb_info(pyrosetta.rosetta.core.pose.PDBInfo(pose))
            path = raw / "input.pdb"
            pose.dump_pdb(str(path))
            # Independent CA-centroid answer detects reuse of the first Pose.
            centers = [np.mean([[pose.residue(i).xyz("CA").x, pose.residue(i).xyz("CA").y,
                                pose.residue(i).xyz("CA").z]
                               for i in range(pose.chain_begin(chain), pose.chain_end(chain) + 1)], axis=0)
                       for chain in (1, 2)]
            expected = float(np.linalg.norm(centers[0] - centers[1]))
            scores = Scores(names=["AB"], complex_paths={"AB": path})
            reference = snapshot_scores(scores, owner.data)
            rng = owner.data.put(capture_random_state(), design_codec)
            request_id = str(index) * 64
            task = {"_request_hash": request_id, "candidate_blob": asdict(candidate_blob),
                    "scoring_identity": "a" * 64, "seed": 17, "step": index,
                    "loss_order": list(owner.loss.loss_specs)}
            receipt = owner._compute_score(task, {"_request_hash": request_id,
                "raw_scores": asdict(reference), "job_raw_dir": str(raw),
                "prediction_after_rng": asdict(rng)}, owner.receipts / f"{request_id}.score.json")
            encoded = receipt["score_receipt"]
            from astrolabe.design.types import Blob, Key
            result = owner.data.get(Blob(Key(encoded["identity"]["digest"]), encoded["codec"]), _SCORE_RECEIPT_CODEC)
            restored = restore_scores(result.measured_scores, owner.data, tmp_path / f"restored-{index}")
            assert restored.complex_poses is None
            assert result.measurement.score == pytest.approx(expected, abs=0.002)
            assert any(record.producer_kind == "loss" for record in restored.overall.native)
            values.append(result.measurement.score)
        assert values[1] - values[0] > 20.0
    finally:
        owner.shutdown()
        owner.finalizer.cancel()

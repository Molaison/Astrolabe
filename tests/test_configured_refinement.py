from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf, open_dict

import run
from astrolabe.cli import app as app_module
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.configured_refinement import (
    _search_settings,
    _validate_static_preflight,
    run_configured_refinement,
)
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.runtime import OutcomeUnknown
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, CoreInputField, EvaluatorContract
from astrolabe.evaluators.scores import Scores
from astrolabe.design.stage_manager import StageManager


@pytest.fixture(autouse=True)
def _clean_globals():
    global_config.reset()
    yield
    global_config.reset()


def _base_config(root: Path) -> dict:
    return {
        "task_name": "generic_refinement",
        "out_dir": str(root / "outputs"),
        "raw_model_results_dir": str(root / "raw"),
        "seed": 71,
        "repeats": 1,
        "seqs": {"A": "AC", "B": "GG", "C": "+GG"},
        "types": {"A": "protein", "B": "protein", "C": "protein"},
        "homologies": {},
        "named_files": {},
        "debug": False,
        "structure_start": None,
        "enable_pyrosetta": False,
        "skip_complex_poses": True,
        "use_metropolis_acceptance": False,
        "per_residue_scores": None,
        "post_eval_hooks": None,
        "initializer": None,
        "mutator": {
            "MCMC": yaml.safe_load(
                (Path(__file__).resolve().parents[1] / "config/components/mutator/MCMC.yaml").read_text()
            ),
            "mutator_terms": {
                "first": {"_type": "fake"},
                "second": {"_type": "fake"},
            },
            "selector_expression": None,
            "stack_pre_update": False,
            "stack_pre_update_max_entropy": None,
            "state_conflict_diagnostics": None,
        },
        "evaluator": {
            "evaluator_terms": {"fold": {"_type": "fake"}},
        },
        "stages": {
            "default": {
                "oligo": ["AB", "C"],
                "weighted_score_expression": "mean_plddt",
                "mutators": ["first", "second"],
                "mutation_num": 1,
                "evaluator": "fold",
                "acceptance_gate": None,
                "acceptance_threshold": None,
                "early_stopping": None,
                "prefix_early_stopping": None,
                "transition_consistency_gate": None,
            }
        },
        "loss": {"loss_terms": {}, "expression_terms": {}},
        "search": {
            "algorithm": "beam",
            "width": 1,
            "proposals_per_parent": 1,
            "max_evaluations": 2,
            "measurement": "weighted_score",
            "summary_format": "json",
            # Recovery fixtures need a journal and retained per-proposal inputs.
            "execution": {"mode": "serial", "retention": "durable"},
        },
    }


def _cfg(raw: dict):
    cfg = OmegaConf.create(raw)
    cfg._set_flag("allow_objects", True)
    return cfg


class _FakeLoss:
    def __init__(self, *, loss_specs=None) -> None:
        self.loss_specs = dict(loss_specs or {})
        self.loss_names = ["mean_plddt"]

    def setup(
        self,
        weighted_score_expression,
        early_stopping,
        acceptance_threshold,
        acceptance_gate=None,
        validate_config=True,
        prefix_early_stopping=None,
        active_loss_terms=None,
        stage_state=None,
    ) -> None:
        self.stage_state = stage_state
        del validate_config
        self.weighted_score_expression = weighted_score_expression
        self.early_stopping = early_stopping
        self.acceptance_threshold = acceptance_threshold
        self.acceptance_gate = acceptance_gate
        self.prefix_early_stopping = prefix_early_stopping
        self.active_loss_terms = active_loss_terms

    def compute_loss(self, eval_result, runtime_config, *, candidate_id=None,
                     proposal_id=None, system_id=None, request_id=None):
        del runtime_config
        values = []
        for assembly_values in eval_result.plddt.values():
            for value in assembly_values:
                values.append(float(np.asarray(value, dtype=float).mean()))
        score = float(np.mean(values))
        return score, {
            "mean_plddt": score,
            "AB": {"mean_plddt": score},
            "C": {"mean_plddt": score},
        }


class _FakeMutator:
    see_previous_mutations = None

    def __init__(self, alias: str, probe: "_Probe") -> None:
        self.alias = alias
        self.name = alias
        self.probe = probe
        self.probe.mutator_constructor_calls += 1

    def mutate(self, protomers, scores, runtime_config):
        del scores, runtime_config
        self.probe.mutator_calls.append(
            {
                "alias": self.alias,
                "instance_id": id(self),
                "A": protomers["A"].mutated_sequence,
                "B": protomers["B"].mutated_sequence,
            }
        )
        if self.alias == "first":
            segment = global_config.design_state.segments[protomers["A"].components[0]]
            target = _next_residue(segment.sequence[0])
            mutation = (0, segment.sequence[0], target, 0.0, 1.0)
        else:
            segment = global_config.design_state.segments[protomers["B"].components[0]]
            target = _next_residue(segment.sequence[0])
            mutation = (0, segment.sequence[0], target, 0.0, 1.0)
        global_config.design_state.segment_manager.add_mutations(
            [(segment_name_for(segment), mutation)],
            1,
        )

    def shutdown(self) -> None:
        self.probe.mutator_shutdowns += 1


def segment_name_for(segment) -> str:
    for name, candidate in global_config.design_state.segments.items():
        if candidate is segment:
            return name
    raise AssertionError("segment is not registered")


def _next_residue(value: str) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    return alphabet[(alphabet.index(value) + 1) % len(alphabet)]


class _FakeEvaluator(Evaluator):
    core_contract = EvaluatorContract(
        conditions=frozenset(),
        execution=CoreExecution.CONTROL,
        inputs=frozenset({CoreInputField.PROTEIN}),
    )

    def __init__(self, root: Path, probe: "_Probe") -> None:
        self.alias = "fold"
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.probe = probe
        self.probe.evaluator_constructor_calls += 1

    def evaluate(self, inputs, runtime_config):
        self.probe.evaluation_attempts += 1
        del runtime_config
        if self.probe.fail_evaluation:
            raise RuntimeError("fake evaluator failure")
        sequences = {
            assembly: [chain.sequence for chain in value.chains]
            for assembly, value in inputs.items()
        }
        self.probe.evaluator_calls.append(
            {
                "sequences": sequences,
                "seed": 71,
                "instance_id": id(self),
            }
        )
        score = 0.25
        if sequences["AB"][0].startswith("C"):
            score += 0.25
        elif sequences["AB"][0].startswith("D"):
            score += 0.5
        if sequences["AB"][1].startswith("T"):
            score += 0.25
        elif sequences["AB"][1].startswith("V"):
            score += 0.5
        paths = {}
        for assembly in inputs:
            path = self.root / f"model_{len(self.probe.evaluator_calls):02d}_{assembly}.cif"
            path.write_text(f"model {assembly}\n", encoding="ascii")
            paths[assembly] = path
        return Scores(
            names=list(inputs),
            plddt={
                assembly: [np.asarray([score, score], dtype=np.float32)]
                for assembly in inputs
            },
            complex_paths=paths,
        )

    def shutdown(self) -> None:
        self.probe.evaluator_shutdowns += 1


class _Probe:
    def __init__(self, root: Path, *, fail_evaluation=False, loss_specs=None) -> None:
        self.root = root
        self.fail_evaluation = fail_evaluation
        self.loss_specs = loss_specs or {}
        self.prepare_calls = 0
        self.prepare_apply_flags = []
        self.component_load_calls = 0
        self.loader_calls = 0
        self.mutator_calls = []
        self.evaluator_calls = []
        self.evaluation_attempts = 0
        self.mutator_constructor_calls = 0
        self.evaluator_constructor_calls = 0
        self.mutator_shutdowns = 0
        self.evaluator_shutdowns = 0
        self.mutators = {}
        self.evaluator = None
        self.stage_manager = None

    def prepare(self, args, *, apply_initialization=True):
        self.prepare_calls += 1
        self.prepare_apply_flags.append(apply_initialization)
        manager = SegmentManager()
        global_config.design_state.segments = {}
        global_config.design_state.segment_manager = manager
        global_config.initializer_state.named_files = {}
        global_config.runtime_resources.out_dir = args.out_dir
        global_config.runtime_resources.raw_model_results_dir = args.raw_model_results_dir
        global_config.runtime_resources.skip_complex_poses = bool(args.skip_complex_poses)
        global_config.runtime_resources.enable_pyrosetta = bool(args.enable_pyrosetta)
        global_config.components.pre_eval_hooks = None

        protomers = {}
        mutable_protomers = {}
        for name, statement in args.seqs.items():
            protomer = Protomer(
                name,
                str(statement),
                str(args.types.get(name, "protein")),
                getattr(args, "homologies", {}).get(name),
            )
            protomers[name] = protomer
            if protomer.type.value in {"p", "r", "d"}:
                mutable_protomers[name] = protomer
        global_config.design_state.protomers = protomers
        global_config.design_state.mutable_protomers = mutable_protomers

        return run.PreparedPipelineState(
            runtime_context=global_config.build_runtime_context(),
            initializer_mode="random",
            initializer_result=None if not apply_initialization else object(),
        )

    def load(self, args, prepared):
        self.component_load_calls += 1
        if prepared.initializer_mode != "random":
            raise AssertionError("unexpected prepared initializer")
        loss = _FakeLoss(loss_specs=self.loss_specs)
        stage_manager = StageManager(
            args.stages,
            loss_computer=loss,
            runtime_context=prepared.runtime_context,
        )
        self.mutators = {
            alias: _FakeMutator(alias, self)
            for alias in args.mutator.enabled_aliases
        }
        self.evaluator = _FakeEvaluator(self.root, self)
        self.stage_manager = stage_manager
        global_config.components.loss_computer = loss
        global_config.components.stage_manager = stage_manager
        global_config.components.mutators = self.mutators
        global_config.components.evaluators = {"fold": self.evaluator}
        return loss, stage_manager, {}


def _install_probe(monkeypatch, probe: _Probe) -> None:
    from astrolabe.runtime import pipeline_setup

    monkeypatch.setattr(
        pipeline_setup,
        "prepare_pipeline_state",
        probe.prepare,
    )
    monkeypatch.setattr(
        pipeline_setup,
        "load_pipeline_components",
        probe.load,
    )


def _events(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_stateful_mutator_resume_restores_next_proposal_without_reconsumption(tmp_path, monkeypatch):
    from astrolabe.design.native_refinement import DurableNativeRefinementOwner

    original_mutate = _FakeMutator.mutate
    def mutate(self, protomers, scores, runtime_config):
        self.cursor = getattr(self, "cursor", 0) + 1
        original_mutate(self, protomers, scores, runtime_config)
        self.probe.mutator_calls[-1]["cursor"] = self.cursor
        # Make subsequent proposals depend on the restored cursor.
        name = "A" if self.alias == "first" else "B"
        segment = global_config.design_state.segments[protomers[name].components[0]]
        old = segment.mutations[0]
        segment.mutations[0] = (old[0], old[1], "ACDEFGHIK"[self.cursor], old[3], old[4])
    monkeypatch.setattr(_FakeMutator, "mutate", mutate)
    monkeypatch.setattr(_FakeMutator, "export_state",
                        lambda self: {"cursor": getattr(self, "cursor", 0)}, raising=False)
    monkeypatch.setattr(_FakeMutator, "restore_state",
                        lambda self, state: setattr(self, "cursor", state["cursor"]), raising=False)

    def config(root):
        raw = _base_config(root)
        raw["search"]["max_evaluations"] = 4
        for term in raw["mutator"]["mutator_terms"].values():
            term["_type"] = "pore_blocker_mcmc"
        return _cfg(raw)

    baseline_root = tmp_path / "baseline"
    baseline_probe = _Probe(baseline_root / "raw/models")
    _install_probe(monkeypatch, baseline_probe)
    baseline = run_configured_refinement(config(baseline_root),
        RepeatRun(index=0, total=1, seed=71, output=baseline_root / "outputs"))
    original_terminal = DurableNativeRefinementOwner._terminal
    def cut(owner, job):
        terminal = original_terminal(owner, job)
        if job.phase == "propose" and job.id == 1:
            raise RuntimeError("cut after proposal receipt")
        return terminal
    monkeypatch.setattr(DurableNativeRefinementOwner, "_terminal", cut)
    broken_root = tmp_path / "interrupted"
    before_probe = _Probe(broken_root / "raw/models")
    _install_probe(monkeypatch, before_probe)
    with pytest.raises(RuntimeError, match="cut after proposal receipt"):
        run_configured_refinement(config(broken_root),
            RepeatRun(index=0, total=1, seed=71, output=broken_root / "outputs"))
    [output] = (broken_root / "outputs").glob("*/001_run")
    resume_cfg = OmegaConf.load(output / "config.yaml")
    with open_dict(resume_cfg):
        resume_cfg.out_dir = str(output)
        resume_cfg.search.resume = True
    monkeypatch.setattr(DurableNativeRefinementOwner, "_terminal", original_terminal)
    after_probe = _Probe(broken_root / "raw/models")
    _install_probe(monkeypatch, after_probe)
    resumed = run_configured_refinement(resume_cfg,
        RepeatRun(index=0, total=1, seed=71, output=output))
    expected = [(call["alias"], call["cursor"]) for call in baseline_probe.mutator_calls]
    observed = [(call["alias"], call["cursor"]) for call in before_probe.mutator_calls + after_probe.mutator_calls]
    assert observed == expected
    assert after_probe.mutator_calls[0]["cursor"] == 2
    assert [item["candidate_identity"] for item in resumed["evaluations"]] == [
        item["candidate_identity"] for item in baseline["evaluations"]]






def _asset_config(root: Path) -> dict:
    raw = _base_config(root)
    model_dir = root / "af3-model"
    (model_dir / "nested").mkdir(parents=True)
    (model_dir / "params.npz").write_bytes(b"af3-params-v1")
    (model_dir / "nested" / "confidence.npz").write_bytes(b"af3-confidence-v1")
    raw["mutator"]["mutator_terms"] = {"first": {"_type": "MCMC"}}
    raw["stages"]["default"]["mutators"] = ["first"]
    raw["evaluator"]["evaluator_terms"]["fold"]["_type"] = "Alphafold3"
    raw["evaluator"]["alphafold3"] = {"model_dir": str(model_dir)}
    return raw


def test_resume_rejects_same_path_asset_content_change_before_parse_or_models(
    tmp_path,
    monkeypatch,
):
    import astrolabe.design.configured_refinement as configured_refinement

    raw = _asset_config(tmp_path)
    # Test the AF3 asset manifest with a legacy-score fake, not the Core export.
    monkeypatch.setattr(configured_refinement, "_prediction_capture", lambda *args, deduplicate_structures=False, sync_files=True: {})
    first_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, first_probe)
    first = run_configured_refinement(
        _cfg(raw),
        RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
    )

    output = Path(first["out_dir"])
    resume_cfg = OmegaConf.load(output / "config.yaml")
    with open_dict(resume_cfg):
        resume_cfg.out_dir = str(output)
    with open_dict(resume_cfg.search):
        resume_cfg.search.resume = True

    resumed_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, resumed_probe)
    resumed = run_configured_refinement(
        resume_cfg,
        RepeatRun(index=0, total=1, seed=71, output=output),
    )
    assert resumed == first
    assert resumed_probe.prepare_calls == 1
    assert resumed_probe.component_load_calls == 0

    config_bytes = (output / "config.yaml").read_bytes()
    provenance_bytes = (output / "provenance.json").read_bytes()
    (tmp_path / "af3-model" / "params.npz").write_bytes(b"af3-params-v2")

    changed_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, changed_probe)
    with pytest.raises(ValueError, match="asset content changed"):
        run_configured_refinement(
            resume_cfg,
            RepeatRun(index=0, total=1, seed=71, output=output),
        )

    assert changed_probe.prepare_calls == 0
    assert changed_probe.component_load_calls == 0
    assert (output / "config.yaml").read_bytes() == config_bytes
    assert (output / "provenance.json").read_bytes() == provenance_bytes


def test_resume_rejects_asset_manifest_that_cannot_prove_model_weights(
    tmp_path,
    monkeypatch,
):
    raw = _asset_config(tmp_path)
    raw["evaluator"]["alphafold3"] = {}
    probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, probe)

    with pytest.raises(ValueError, match="alphafold3 model_dir"):
        run_configured_refinement(
            _cfg(raw),
            RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
        )

    assert probe.prepare_calls == 0
    assert probe.component_load_calls == 0


def test_resume_rejects_saved_incomplete_asset_manifest_before_parse(
    tmp_path,
    monkeypatch,
):
    raw = _base_config(tmp_path)
    raw["evaluator"]["evaluator_terms"]["fold"]["_type"] = "unverified_model"
    first_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, first_probe)
    first = run_configured_refinement(
        _cfg(raw),
        RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
    )

    output = Path(first["out_dir"])
    resume_cfg = OmegaConf.load(output / "config.yaml")
    with open_dict(resume_cfg):
        resume_cfg.out_dir = str(output)
    with open_dict(resume_cfg.search):
        resume_cfg.search.resume = True

    resumed_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, resumed_probe)
    with pytest.raises(ValueError, match="selected assets cannot be content-verified"):
        run_configured_refinement(
            resume_cfg,
            RepeatRun(index=0, total=1, seed=71, output=output),
        )

    assert resumed_probe.prepare_calls == 0
    assert resumed_probe.component_load_calls == 0


def test_outdir_resume_after_completed_child_measurement_does_not_replay_models(
    tmp_path,
    monkeypatch,
):
    from astrolabe.design.native_refinement import DurableNativeRefinementOwner

    original_terminal = DurableNativeRefinementOwner._terminal
    crashed = False

    def crash_after_child_measurement(owner, job):
        nonlocal crashed
        terminal = original_terminal(owner, job)
        if not crashed and job.phase == "evaluate" and job.id == 1:
            crashed = True
            raise RuntimeError("injected configured-refinement cut")
        return terminal

    monkeypatch.setattr(
        DurableNativeRefinementOwner,
        "_terminal",
        crash_after_child_measurement,
    )
    first_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, first_probe)
    with pytest.raises(RuntimeError, match="injected configured-refinement cut"):
        run_configured_refinement(
            _cfg(_base_config(tmp_path)),
            RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
        )

    [output] = list((tmp_path / "outputs").glob("*/001_run"))
    resume_cfg = OmegaConf.load(output / "config.yaml")
    with open_dict(resume_cfg):
        resume_cfg.out_dir = str(output)
    with open_dict(resume_cfg.search):
        resume_cfg.search.resume = True

    resumed_probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, resumed_probe)
    resumed = run_configured_refinement(
        resume_cfg,
        RepeatRun(index=0, total=1, seed=71, output=output),
    )

    assert resumed_probe.prepare_calls == 1
    assert resumed_probe.prepare_apply_flags == [False]
    assert resumed_probe.component_load_calls == 0
    assert resumed_probe.mutator_constructor_calls == 0
    assert resumed_probe.evaluator_constructor_calls == 0
    assert resumed_probe.evaluator_calls == []
    assert resumed["search"]["evaluations"] == 2
    assert resumed["search"]["proposals"] == 1
    assert json.loads((output / "provenance.json").read_text())["state"] == "completed"




def test_prediction_failure_propagates_without_retry_and_resources_close(
    tmp_path,
    monkeypatch,
):
    probe = _Probe(tmp_path / "raw" / "models", fail_evaluation=True)
    _install_probe(monkeypatch, probe)

    with pytest.raises(OutcomeUnknown) as raised:
        run_configured_refinement(
            _cfg(_base_config(tmp_path)),
            RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
        )
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "fake evaluator failure" in str(raised.value.__cause__)

    assert probe.prepare_calls == 1
    assert probe.component_load_calls == 1
    assert probe.evaluation_attempts == 1
    assert probe.evaluator_calls == []
    assert probe.mutator_shutdowns == 2
    assert probe.evaluator_shutdowns == 1
    [output] = list((tmp_path / "outputs").glob("*/001_run"))
    events = _events(output / "01_evaluations.jsonl")
    assert [item["event"] for item in events] == [
        "search_started",
        "evaluation_started",
        "evaluation_failed",
        "search_failed",
    ]
    assert not (output / "03_final_beam.json").exists()
    assert json.loads((output / "provenance.json").read_text())["state"] == "failed"








@pytest.mark.parametrize("retention", ["normal", "durable"])
def test_parent_receipt_pose_view_is_ready_before_mutation_without_rescoring(
    tmp_path, monkeypatch, retention,
):
    from types import SimpleNamespace

    raw = _base_config(tmp_path)
    raw["search"]["max_evaluations"] = 3
    raw["search"]["execution"]["retention"] = retention
    probe = _Probe(tmp_path / "raw" / "models")
    _install_probe(monkeypatch, probe)
    from astrolabe.runtime import pipeline_eval, pipeline_outputs

    ensure = pipeline_eval._ensure_evaluation_complex_poses
    mutate = _FakeMutator.mutate
    compute_loss = _FakeLoss.compute_loss
    initialized = []
    parent_views = []
    mutations = []
    loss_calls = []

    def init(structure_files=None, *, runtime_context=None):
        initialized.append(dict(structure_files))

    def construct(scores):
        assert initialized[-1] == scores.complex_paths
        return run.ComplexPoses(poses={name: object() for name in scores.names})

    def ensure_parent(args, scores, loss_computer=None):
        prefix = "proposal-input_" if retention == "durable" else "by-sha256"
        if all(path.parent.name.startswith(prefix)
               for path in scores.complex_paths.values()):
            # Model a Score receipt: transport has no live poses, while the
            # parent's selector requires them. Other evaluator views stay raw.
            assert scores.complex_poses is None
            before = {path: path.read_bytes() for path in scores.complex_paths.values()}
            losses_before = len(loss_calls)
            out = ensure(SimpleNamespace(enable_pyrosetta=True, skip_complex_poses=False),
                         scores, loss_computer)
            assert out is scores
            assert len(loss_calls) == losses_before
            assert all(path.read_bytes() == content for path, content in before.items())
            assert set(scores.complex_poses.poses) == set(scores.names)
            parent_views.append(scores)
            return out
        return ensure(args, scores, loss_computer)

    def require_pose(self, protomers, scores, runtime_config):
        assert any(scores is view for view in parent_views)
        assert set(scores.complex_poses.poses) == set(scores.names)
        mutations.append(scores)
        return mutate(self, protomers, scores, runtime_config)

    def counted_loss(self, scores, runtime_config, **identity):
        loss_calls.append(scores)
        return compute_loss(self, scores, runtime_config, **identity)

    monkeypatch.setattr(pipeline_outputs, "init_pyrosetta_runtime", init)
    monkeypatch.setattr(run.ComplexPoses, "construct_complex_poses", construct)
    monkeypatch.setattr(pipeline_eval, "_ensure_evaluation_complex_poses", ensure_parent)
    monkeypatch.setattr(_FakeMutator, "mutate", require_pose)
    monkeypatch.setattr(_FakeLoss, "compute_loss", counted_loss)
    summary = run_configured_refinement(
        _cfg(raw), RepeatRun(index=0, total=1, seed=71, output=tmp_path / "outputs"),
    )

    assert summary["search"]["evaluations"] == len(probe.evaluator_calls) == len(loss_calls) == 3
    assert len(parent_views) == len(initialized) == 2
    assert parent_views[0] is not parent_views[1]
    assert len(mutations) == 4
    assert all(scores.complex_poses is None for scores in loss_calls)

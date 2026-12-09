"""Phase 6C-3 verification for extracted astrolabe.runtime.pipeline_eval module."""
from __future__ import annotations

import ast
import pathlib
import re
from types import SimpleNamespace

import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    use_runtime_context,
)
from astrolabe.evaluators.contract import CoreEvaluation
from astrolabe.evaluators.scores import OverallScores, Scores
from astrolabe.runtime import pipeline_eval
from astrolabe.runtime.execution_audit import EvaluationJournal


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PIPELINE_EVAL_PATH = REPO_ROOT / "astrolabe" / "runtime" / "pipeline_eval.py"


def _isolated_context() -> ActiveRuntimeContext:
    state = global_config.RuntimeState()
    return ActiveRuntimeContext.from_runtime_context(state)


def _poison_global_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def _input(name: str = "A") -> Input:
    return Input(
        name=name,
        chains=[ProteinChain(id="A", sequence="ACDE", ptms=[])],
        rng_seeds=[7],
    )


def _scores(name: str = "A", value: float = 0.8, path: pathlib.Path | None = None) -> Scores:
    scores = Scores(
        names=[name],
        overall=OverallScores(
            metrics={"plddt": {name: [value]}},
            units={"plddt": "fraction"},
        ),
    )
    if path is not None:
        scores.artifacts.structures[name] = path
    return scores


def test_pipeline_eval_has_zero_global_config_references() -> None:
    source = PIPELINE_EVAL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PIPELINE_EVAL_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "global_config" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "global_config" not in module
            for alias in node.names:
                assert alias.name != "global_config"
    assert re.search(r"\bglobal_config\b", source) is None


def test_pipeline_eval_exports_and_run_reexports() -> None:
    expected = (
        "_ensure_evaluation_complex_poses",
        "_finalize_evaluation_result",
        "_apply_post_eval_hooks",
        "_should_evaluate_oligomers_incrementally",
        "EvaluationWorkItem",
        "EvaluationResultItem",
        "_evaluation_item_id",
        "_build_evaluation_work_items",
        "_execute_evaluation_work_item",
        "_finalize_evaluation_result_item",
        "_merge_evaluation_result_items",
        "_execute_evaluation_work_items",
        "_evaluate_with_observability",
        "_predict_with_observability",
        "_observe_evaluation",
        "perform_evaluation",
        "_evaluate_trajectory_proposal",
        "load_or_evaluate_initial",
    )
    for name in expected:
        assert hasattr(pipeline_eval, name), name
        assert hasattr(run, name), name

    assert run.EvaluationWorkItem is pipeline_eval.EvaluationWorkItem
    assert run.EvaluationResultItem is pipeline_eval.EvaluationResultItem
    assert run._evaluation_item_id is pipeline_eval._evaluation_item_id
    assert hasattr(run, "publish_source_structures")


def test_work_item_helpers_and_merge_under_isolated_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _isolated_context()
    ctx.components.stage_manager = SimpleNamespace(current_stage="stage_one")
    _poison_global_context(monkeypatch)

    assert pipeline_eval._evaluation_item_id(step=3, oligo_names=["A", "B"]) == "step:3:A,B"
    assert pipeline_eval._evaluation_item_id(step=3, oligo_names=None) == "step:3:all"

    args_no_hook = SimpleNamespace(seed=13, post_eval_hooks=None, evaluator=None)
    assert (
        pipeline_eval._should_evaluate_oligomers_incrementally(args_no_hook, ["A"], None)
        is False
    )
    assert (
        pipeline_eval._should_evaluate_oligomers_incrementally(args_no_hook, ["A", "B"], None)
        is False
    )

    args_hook = SimpleNamespace(
        seed=13,
        post_eval_hooks={"rosetta_minimize": {"enabled": True, "mode": "repack"}},
        evaluator=None,
    )
    assert (
        pipeline_eval._should_evaluate_oligomers_incrementally(args_hook, ["A", "B"], None)
        is True
    )

    built_calls: list[tuple[list[str] | None, int]] = []

    def fake_construct(oligos, seed, sequence_overrides=None):
        built_calls.append((None if oligos is None else list(oligos), seed))
        return {name: _input(name) for name in (oligos or ["A"])}

    def fake_runtime_cfg(step, inputs, base):
        return {**base, "step": step, "oligos": list(inputs)}

    loss = SimpleNamespace(needs_sample_loss_evidence=lambda inputs: "B" in inputs)
    evaluator = SimpleNamespace(alias="eval_alpha")
    hooks = {
        "construct_standard_input": fake_construct,
        "make_evaluation_runtime_config": fake_runtime_cfg,
    }

    single_items = pipeline_eval._build_evaluation_work_items(
        args_no_hook,
        evaluator,
        {"base": True},
        step=2,
        oligo_names=["A", "B"],
        loss_computer=loss,
        runtime_context=ctx,
        hooks=hooks,
    )
    assert len(single_items) == 1
    assert single_items[0].item_id == "step:2:A,B"
    assert single_items[0].stage == "stage_one"
    assert single_items[0].evaluator_alias == "eval_alpha"
    assert single_items[0].detail == "step"
    assert single_items[0].sample_loss is True

    inc_items = pipeline_eval._build_evaluation_work_items(
        args_hook,
        evaluator,
        {"base": True},
        step=4,
        oligo_names=["A", "B"],
        loss_computer=loss,
        stage_override="override_stage",
        runtime_context=ctx,
        hooks=hooks,
    )
    assert [item.item_id for item in inc_items] == ["step:4:A", "step:4:B"]
    assert [item.detail for item in inc_items] == ["incremental", "incremental"]
    assert [item.stage for item in inc_items] == ["override_stage", "override_stage"]
    assert [item.sample_loss for item in inc_items] == [False, True]

    res_a = pipeline_eval.EvaluationResultItem(inc_items[0], _scores("A", 0.7))
    res_b = pipeline_eval.EvaluationResultItem(inc_items[1], _scores("B", 0.9))
    assert pipeline_eval._merge_evaluation_result_items([res_a]) is res_a.evaluation_result
    merged = pipeline_eval._merge_evaluation_result_items([res_a, res_b])
    assert set(merged.names) == {"A", "B"}
    assert merged.overall.metrics["plddt"]["A"] == [0.7]
    assert merged.overall.metrics["plddt"]["B"] == [0.9]


def test_finalize_and_post_eval_hooks_and_overlap_under_isolated_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    ctx.runtime_resources.out_dir = tmp_path
    ctx.runtime_resources.enable_pyrosetta = False
    ctx.current_run_state.step = 5
    _poison_global_context(monkeypatch)

    init_calls: list[dict] = []
    construct_calls: list[Scores] = []

    class FakePoses:
        @staticmethod
        def construct_complex_poses(result):
            construct_calls.append(result)
            return "poses-ok"

    hooks = {
        "_init_pyrosetta_runtime": lambda structure_files=None: init_calls.append(
            dict(structure_files or {})
        ),
        "ComplexPoses": FakePoses,
    }
    args = SimpleNamespace(
        enable_pyrosetta=True,
        skip_complex_poses=False,
        per_residue_scores=None,
        post_eval_hooks={"rosetta_minimize": {"enabled": True, "mode": "repack"}},
        evaluator=SimpleNamespace(
            scheduling=SimpleNamespace(
                overlap_cpu_postprocess=True, cpu_postprocess_workers=2
            )
        ),
    )

    from astrolabe.post_eval_hooks import rosetta_minimize

    hook_steps: list[tuple[pathlib.Path, int]] = []

    def fake_minimize(res, hook, *, out_dir, step):
        hook_steps.append((out_dir, step))
        return res

    monkeypatch.setattr(rosetta_minimize, "apply_rosetta_minimize_hook", fake_minimize)

    scores = _scores("A", 0.85, path=tmp_path / "a.pdb")
    scores.complex_poses = "stale"
    after_hook = pipeline_eval._apply_post_eval_hooks(
        args,
        scores,
        runtime_config={"step": 9},
        loss_computer=None,
        evaluator=SimpleNamespace(preserves_generated_coordinates=False),
        runtime_context=ctx,
        hooks=hooks,
    )
    assert after_hook is scores
    assert scores.complex_poses is None
    assert hook_steps == [(tmp_path / "structures" / "post_eval_hooks", 9)]

    finalized = pipeline_eval._finalize_evaluation_result(
        args,
        scores,
        loss_computer=None,
        runtime_context=ctx,
        hooks=hooks,
    )
    assert finalized is scores
    assert scores.complex_poses == "poses-ok"
    assert len(construct_calls) == 1
    assert len(init_calls) == 1

    item_a = pipeline_eval.EvaluationWorkItem(
        item_id="step:1:A",
        step=1,
        stage="s1",
        evaluator_alias="eval",
        evaluator=SimpleNamespace(preserves_generated_coordinates=True),
        oligo_names=["A"],
        inputs={"A": _input("A")},
        runtime_config={"step": 1},
        detail="incremental",
    )
    item_b = pipeline_eval.EvaluationWorkItem(
        item_id="step:1:B",
        step=1,
        stage="s1",
        evaluator_alias="eval",
        evaluator=SimpleNamespace(preserves_generated_coordinates=True),
        oligo_names=["B"],
        inputs={"B": _input("B")},
        runtime_config={"step": 1},
        detail="incremental",
    )
    with pytest.raises(ValueError, match="one complete evaluation request"):
        pipeline_eval._execute_evaluation_work_items(
            args, [item_a, item_b], None, capture=lambda *a: None, runtime_context=ctx
        )

    exec_hooks = {
        "_evaluate_with_observability": lambda ev, inp, rc, **kw: _scores(
            next(iter(inp)), 0.6, path=tmp_path / f"{next(iter(inp))}.pdb"
        ),
        "_init_pyrosetta_runtime": lambda structure_files=None: None,
        "ComplexPoses": FakePoses,
    }
    results = pipeline_eval._execute_evaluation_work_items(
        args,
        [item_a, item_b],
        None,
        runtime_context=ctx,
        hooks=exec_hooks,
    )
    assert [r.work_item.item_id for r in results] == ["step:1:A", "step:1:B"]
    assert all(r.evaluation_result.complex_poses == "poses-ok" for r in results)


def test_observe_evaluation_and_candidate_source_under_isolated_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    journal = EvaluationJournal(str(tmp_path))
    ctx.runtime_resources.out_dir = tmp_path
    ctx.components.evaluation_journal = journal
    ctx.components.stage_manager = SimpleNamespace(
        current_stage="stage_src",
        transition_consistency_gate_context=SimpleNamespace(target_stage="stage_dst"),
    )

    verified: list[tuple[str, str]] = []
    recorded: list[tuple[str, dict]] = []

    class FakeSupply:
        def verify_evaluator_input(self, slot_id, identity):
            verified.append((slot_id, identity))

        def record_evaluation(self, slot_id, **kwargs):
            recorded.append((slot_id, kwargs))
            return True

    ctx.components.proposal_supply = FakeSupply()
    _poison_global_context(monkeypatch)

    class Backend:
        alias = "isolated_backend"

        def evaluate_core(self, request):
            return CoreEvaluation(
                request.request_id,
                _scores("A", 0.91, path=tmp_path / "a.pdb"),
                (),
                (),
            )

    runtime_cfg = {"proposal_supply_slot": {"slot_id": "slot-42"}}
    result = pipeline_eval._evaluate_with_observability(
        Backend(),
        {"A": _input("A")},
        runtime_cfg,
        step=3,
        oligo_names=["A"],
        detail="unit",
        runtime_context=ctx,
    )
    assert result.overall.metrics["plddt"]["A"] == [0.91]
    assert len(verified) == 1 and verified[0][0] == "slot-42"
    assert len(recorded) == 1 and recorded[0][0] == "slot-42"
    assert recorded[0][1]["status"] == "evaluated"
    assert "proposal_supply_slot" not in runtime_cfg
    assert journal.invocations[0].status == "completed"
    assert journal.invocations[0].committed_stage == "stage_src"
    assert journal.invocations[0].execution_stage == "stage_dst"


def test_run_monkeypatches_propagate_through_eval_orchestration(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    ctx.runtime_resources.out_dir = tmp_path
    ctx.components.stage_manager = SimpleNamespace(
        current_stage="s_patch",
        transition_consistency_gate_context=None,
    )
    _poison_global_context(monkeypatch)

    # 1) monkeypatch run._execute_evaluation_work_item -> propagates from run.perform_evaluation
    exec_seen: list[str] = []
    monkeypatch.setattr(
        run,
        "construct_standard_input",
        lambda oligos, seed, sequence_overrides=None: {
            name: _input(name) for name in (oligos or ["A"])
        },
    )
    monkeypatch.setattr(
        run,
        "make_evaluation_runtime_config",
        lambda step, inputs, rc: {**rc, "step": step},
    )
    monkeypatch.setattr(
        run,
        "_execute_evaluation_work_item",
        lambda work_item, capture=None: exec_seen.append(work_item.item_id)
        or pipeline_eval.EvaluationResultItem(work_item, _scores("A", 0.55)),
    )
    monkeypatch.setattr(run, "_apply_post_eval_hooks", lambda args, res, **kw: res)
    monkeypatch.setattr(run, "_finalize_evaluation_result", lambda args, res, loss: res)

    args = SimpleNamespace(seed=5, post_eval_hooks=None, evaluator=None)
    with use_runtime_context(ctx):
        res = run.perform_evaluation(
            args, SimpleNamespace(alias="stub"), {}, step=2, oligo_names=["A"]
        )
    assert exec_seen == ["step:2:A"]
    assert res.overall.metrics["plddt"]["A"] == [0.55]

    # 2) monkeypatch run._observe_evaluation -> propagates from run._evaluate_with_observability
    observed_calls: list[tuple[int, str]] = []
    monkeypatch.setattr(
        run,
        "_observe_evaluation",
        lambda evaluator, inputs, rc, **kw: observed_calls.append((kw["step"], kw["detail"]))
        or _scores("A", 0.77),
    )
    with use_runtime_context(ctx):
        res_obs = run._evaluate_with_observability(
            SimpleNamespace(alias="stub"),
            {"A": _input("A")},
            {},
            step=6,
            oligo_names=["A"],
            detail="via_predict",
        )
    assert observed_calls == [(6, "via_predict")]
    assert res_obs.overall.metrics["plddt"]["A"] == [0.77]

    # 3) monkeypatch run.publish_source_structures -> propagates on candidate_source path
    published: list[tuple[pathlib.Path, int]] = []
    from astrolabe.design import native_core_prediction

    monkeypatch.setattr(
        native_core_prediction,
        "evaluate_candidate_source",
        lambda source, request, *, step: _scores("A", 0.88),
    )
    monkeypatch.setattr(
        run,
        "publish_source_structures",
        lambda scores, out_dir, *, step: published.append((pathlib.Path(out_dir), step)),
    )
    src_eval = SimpleNamespace(candidate_source=SimpleNamespace(producer="src_prod"))
    with use_runtime_context(ctx):
        res_src = run._evaluate_with_observability(
            src_eval,
            {"A": _input("A")},
            {},
            step=4,
            oligo_names=["A"],
            detail="source_test",
        )
    assert published == [(tmp_path, 4)]
    assert res_src.overall.metrics["plddt"]["A"] == [0.88]

    # 4) monkeypatch run._evaluate_with_observability -> propagates from run.load_or_evaluate_initial
    init_eval_calls: list[str] = []
    monkeypatch.setattr(
        run,
        "_evaluate_with_observability",
        lambda ev, inp, rc, **kw: init_eval_calls.append(kw["detail"]) or _scores("A", 0.99),
    )
    with use_runtime_context(ctx):
        res_init = run.load_or_evaluate_initial(
            args, SimpleNamespace(alias="stub"), {"A": _input("A")}, {}, "task_x"
        )
    assert init_eval_calls == ["initial"]
    assert res_init.overall.metrics["plddt"]["A"] == [0.99]


def test_evaluate_trajectory_proposal_lookahead_and_reuse_under_isolated_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _isolated_context()
    ctx.components.stage_manager = SimpleNamespace(current_stage="stage_traj")
    _poison_global_context(monkeypatch)

    class FakeEvaluator:
        alias = "traj_eval"
        supports_candidate_input_preparation = True
        preserves_generated_coordinates = True

        def __init__(self):
            self.seen_sequences: list[str] = []

        def evaluate_core(self, request):
            seq = request.inputs["A"].chains[0].sequence
            self.seen_sequences.append(seq)
            score = 0.91 if seq == "GGGG" else 0.83
            return CoreEvaluation(request.request_id, _scores("A", score), (), ())

    class FakeSupply:
        def __init__(self):
            self.evaluations: dict[int, dict] = {}
            self.ready_draws = 1
            self.next_draw = 10
            self.bound: list[tuple[str, int]] = []
            self.handoffs: list[tuple[int, int, int, int]] = []
            self.windows: list[int] = []
            self.barrier_waits: list[int] = []
            self.verified: list[str] = []
            self.recorded: list[tuple[str, str]] = []

        def inputs_current(self) -> bool:
            return True

        def _prepare_draw(self, stage_manager, sibling_runtime, sibling_step, sibling_draw):
            sibling_slot = {"slot_id": f"slot-{sibling_step}"}
            sibling_runtime["proposal_supply_slot"] = sibling_slot
            return None, {"sequences": {"A": "GGGG"}}, sibling_slot

        def bind_evaluator_input(self, slot_id, *, step, **_kwargs):
            self.bound.append((slot_id, step))

        def record_evaluator_handoff(
            self, step, *, ready_slots, dispatch_capacity, configured_dispatch_count
        ):
            self.handoffs.append(
                (step, ready_slots, dispatch_capacity, configured_dispatch_count)
            )

        def record_preparation_barrier_wait(self, duration_ns: int):
            self.barrier_waits.append(duration_ns)

        def record_evaluator_window(self, step, started_ns, finished_ns, intervals):
            self.windows.append(step)

        def verify_evaluator_input(self, slot_id, _identity):
            self.verified.append(slot_id)

        def record_evaluation(self, slot_id, *, status, **_kwargs):
            self.recorded.append((slot_id, status))
            return True

    supply = FakeSupply()
    ctx.components.proposal_supply = supply
    evaluator = FakeEvaluator()
    stage_manager = SimpleNamespace(
        current_evaluator=evaluator,
        current_oligo=["A"],
        current_stage="stage_traj",
        execution_setting=SimpleNamespace(evaluator="traj_eval"),
    )
    args = SimpleNamespace(
        seed=19,
        steps=5,
        post_eval_hooks=None,
        enable_pyrosetta=False,
        skip_complex_poses=True,
        per_residue_scores=None,
        evaluator=None,
        mutator=SimpleNamespace(
            proposal_batch={"count": 2, "dispatch_count": 2}
        ),
    )
    construct_calls: list[tuple[tuple[str, ...], int, dict | None]] = []

    def _construct_input(oligos, seed, sequence_overrides=None):
        construct_calls.append((tuple(oligos or ["A"]), seed, sequence_overrides))
        overrides = sequence_overrides or {}
        return {
            name: Input(
                name=name,
                chains=[
                    ProteinChain(
                        id="A",
                        sequence=overrides.get(name, "ACDE"),
                        ptms=[],
                    )
                ],
                rng_seeds=[seed],
            )
            for name in (oligos or ["A"])
        }

    hooks = {
        "construct_standard_input": _construct_input,
        "make_evaluation_runtime_config": lambda step, inputs, rc: {**rc, "step": step},
    }

    runtime_cfg = {"proposal_supply_slot": {"slot_id": "slot-1"}}
    res1 = pipeline_eval._evaluate_trajectory_proposal(
        args,
        supply,
        stage_manager,
        runtime_cfg,
        step=1,
        loss_computer=None,
        runtime_context=ctx,
        hooks=hooks,
    )
    assert res1.overall.metrics["plddt"]["A"] == [0.83]
    assert evaluator.seen_sequences == ["ACDE"]
    assert construct_calls == [
        (("A",), 19, None),
        (("A",), 19, {"A": "GGGG"}),
    ]
    assert 2 in supply.evaluations
    assert supply.evaluations[2]["slot_id"] == "slot-2"
    assert ("slot-1", 1) in supply.bound
    assert ("slot-2", 2) in supply.bound
    assert supply.handoffs == [(1, 1, 2, 2)]
    assert supply.windows == [1]
    assert len(supply.barrier_waits) == 1
    assert supply.verified == ["slot-1"]
    assert supply.recorded == [("slot-1", "evaluated")]

    # Step 2 reuses the prepared slot built during step 1 lookahead.
    supply.ready_draws = 0
    runtime_cfg_2 = {"proposal_supply_slot": {"slot_id": "slot-2"}}
    res2 = pipeline_eval._evaluate_trajectory_proposal(
        args,
        supply,
        stage_manager,
        runtime_cfg_2,
        step=2,
        loss_computer=None,
        runtime_context=ctx,
        hooks=hooks,
    )
    assert res2.overall.metrics["plddt"]["A"] == [0.91]
    assert evaluator.seen_sequences == ["ACDE", "GGGG"]
    assert len(construct_calls) == 2
    assert 2 not in supply.evaluations
    assert supply.verified == ["slot-1", "slot-2"]
    assert supply.recorded == [("slot-1", "evaluated"), ("slot-2", "evaluated")]


"""Phase 6C-1 verification for extracted runtime pipeline logging and outputs modules."""
from __future__ import annotations

import ast
import logging
import pathlib
import re
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.runtime_context import use_runtime_context
from astrolabe.runtime import pipeline_logging, pipeline_outputs


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXTRACTED_MODULES = (
    REPO_ROOT / "astrolabe" / "runtime" / "pipeline_logging.py",
    REPO_ROOT / "astrolabe" / "runtime" / "pipeline_outputs.py",
)


@pytest.mark.parametrize("path", EXTRACTED_MODULES)
def test_extracted_runtime_modules_have_zero_global_config_references(path: pathlib.Path) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "global_config" not in alias.name, f"{path}: imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "global_config" not in module, f"{path}: imports from {module}"
            for alias in node.names:
                assert alias.name != "global_config", f"{path}: imports global_config"
    assert re.search(r"\bglobal_config\b", source) is None, f"{path} mentions global_config"


def test_run_reexports_pipeline_logging_and_outputs_symbols() -> None:
    logging_reexports = (
        "RawModelResultsCleanupError",
        "timer",
        "_suppress_external_logging",
        "_cleanup_auto_managed_raw_dir",
        "_current_stage_name",
        "_evaluator_event_alias",
        "_format_oligo_names",
        "_evaluation_journal",
        "_proposal_slot",
        "_proposal_identity_value",
        "_proposal_input_identity",
        "_proposal_work_item_identity",
        "_proposal_work_item_identities",
        "_record_proposal_evaluation",
        "_execution_stage_name",
    )
    for name in logging_reexports:
        assert getattr(run, name) is getattr(pipeline_logging, name), name

    outputs_reexports = (
        "POST_EVAL_HOOK_LOSS_TYPES",
        "_config_get",
        "_evaluation_scheduling_config",
        "_overlap_cpu_postprocess_enabled",
        "_cpu_postprocess_workers",
        "_loss_computer_needs_complex_poses",
        "_loss_computer_specs",
        "_loss_computer_needs_post_eval_hook",
        "_loss_computer_needs_pyrosetta_runtime",
        "_attach_evaluation_per_residue_scores",
        "_post_eval_hook_config",
        "_standard_scores_field_names",
        "_merge_standard_scores",
        "_evaluation_artifact_summary",
        "_standard_score_metric_mean",
        "_evaluation_result_event_fields",
    )
    for name in outputs_reexports:
        assert getattr(run, name) is getattr(pipeline_outputs, name), name

    assert run._init_pyrosetta_runtime is pipeline_outputs.init_pyrosetta_runtime
    assert run._global_config_bool is pipeline_outputs._runtime_bool
    assert (
        run._sync_enable_pyrosetta_from_loss_computer
        is pipeline_outputs.sync_enable_pyrosetta_from_loss_computer
    )
    assert (
        run._evaluation_result_needs_complex_poses
        is pipeline_outputs.evaluation_result_needs_complex_poses
    )
    assert run._current_loss_computer is pipeline_outputs.current_loss_computer
    assert run._needs_sample_loss_evidence is pipeline_outputs.needs_sample_loss_evidence


def test_setup_logging_monkeypatch_suppress_external_propagates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = []
    monkeypatch.setattr(run, "_suppress_external_logging", lambda: called.append("suppressed"))

    root_logger = logging.getLogger()
    saved_handlers = list(root_logger.handlers)
    saved_level = root_logger.level
    try:
        run.setup_logging(tmp_path)
        assert called == ["suppressed"]
        assert (tmp_path / "logs" / "info.log").exists()
        assert (tmp_path / "logs" / "debug.log").exists()
    finally:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()
        root_logger.setLevel(saved_level)
        for handler in saved_handlers:
            root_logger.addHandler(handler)


def test_finish_run_provenance_propagates_run_evaluation_journal_monkeypatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel_journal = object()
    recorded = {}

    monkeypatch.setattr(run, "_evaluation_journal", lambda: sentinel_journal)
    monkeypatch.setattr(
        pipeline_logging.run_config_lifecycle,
        "finish_run_provenance",
        lambda args, state, error=None: recorded.update(lifecycle=(args, state, error)),
    )
    monkeypatch.setattr(
        pipeline_logging,
        "write_execution_audit",
        lambda out_dir, *, status, decisions=None, journal=None: recorded.update(
            audit=(out_dir, status, decisions, journal)
        ),
    )

    args = SimpleNamespace(out_dir=tmp_path)
    run._finish_run_provenance(args, "completed")
    assert recorded["lifecycle"] == (args, "completed", None)
    assert recorded["audit"][0] == tmp_path
    assert recorded["audit"][1] == "completed"
    assert recorded["audit"][3] is sentinel_journal


def test_ensure_and_finalize_complex_poses_propagate_run_monkeypatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls = []
    construct_calls = []

    def fake_init(structure_files=None):
        init_calls.append(structure_files)

    class FakeComplexPoses:
        @staticmethod
        def construct_complex_poses(result):
            construct_calls.append(result)
            return "constructed-poses"

    monkeypatch.setattr(run, "_init_pyrosetta_runtime", fake_init)
    monkeypatch.setattr(run, "ComplexPoses", FakeComplexPoses)

    args = SimpleNamespace(enable_pyrosetta=True, skip_complex_poses=False, per_residue_scores=None)
    scores = SimpleNamespace(complex_paths={"AB": pathlib.Path("ab.pdb")}, complex_poses=None)
    out = run._ensure_evaluation_complex_poses(args, scores, loss_computer=None)
    assert out is scores
    assert init_calls == [{"AB": pathlib.Path("ab.pdb")}]
    assert construct_calls == [scores]
    assert scores.complex_poses == "constructed-poses"

    ensure_calls = []

    def fake_ensure(a, res, loss=None):
        ensure_calls.append((a, res, loss))
        return res

    monkeypatch.setattr(run, "_ensure_evaluation_complex_poses", fake_ensure)
    finalized = run._finalize_evaluation_result(args, scores, loss_computer=None)
    assert finalized is scores
    assert ensure_calls == [(args, scores, None)]


def test_post_eval_hooks_and_incremental_propagate_run_monkeypatches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook_calls = []
    init_calls = []

    monkeypatch.setattr(
        run,
        "_post_eval_hook_config",
        lambda args, loss=None: hook_calls.append((args, loss))
        or {"rosetta_minimize": {"enabled": True, "mode": "repack"}},
    )
    monkeypatch.setattr(
        run,
        "_init_pyrosetta_runtime",
        lambda structure_files=None: init_calls.append(structure_files),
    )

    args = SimpleNamespace(evaluator=None)
    assert run._should_evaluate_oligomers_incrementally(args, ["A", "B"], None) is True
    assert len(hook_calls) == 1

    from astrolabe.post_eval_hooks import rosetta_minimize

    applied = []

    def fake_apply(res, hook, *, out_dir, step):
        applied.append((res, hook, out_dir, step))
        return res

    monkeypatch.setattr(rosetta_minimize, "apply_rosetta_minimize_hook", fake_apply)

    state = global_config.RuntimeState()
    state.get_owner("runtime_resources").out_dir = tmp_path
    state.get_owner("current_run_state").step = 4
    ctx = global_config.build_runtime_context(state)
    scores = SimpleNamespace(
        complex_paths={"A": tmp_path / "a.pdb"},
        complex_poses="stale",
        candidate_scores=None,
    )
    with use_runtime_context(ctx):
        updated = run._apply_post_eval_hooks(
            args,
            scores,
            runtime_config={"step": 7},
            loss_computer=None,
            evaluator=SimpleNamespace(preserves_generated_coordinates=False),
        )
    assert updated is scores
    assert scores.complex_poses is None
    assert init_calls == [{"A": tmp_path / "a.pdb"}]
    assert len(applied) == 1
    assert applied[0][2] == tmp_path / "structures" / "post_eval_hooks"
    assert applied[0][3] == 7


def test_scoped_runtime_context_isolation_for_logging_and_outputs(tmp_path: pathlib.Path) -> None:
    state = global_config.RuntimeState()
    state.get_owner("runtime_resources").out_dir = tmp_path
    state.get_owner("runtime_resources").enable_pyrosetta = False
    state.get_owner("components").stage_manager = SimpleNamespace(
        current_stage="stage_alpha",
        transition_consistency_gate_context=SimpleNamespace(target_stage="stage_beta"),
    )
    recorded_evals = []

    class FakeSupply:
        def record_evaluation(self, slot_id, **kwargs):
            recorded_evals.append((slot_id, kwargs))
            return True

    state.get_owner("components").proposal_supply = FakeSupply()
    sentinel_loss = SimpleNamespace(loss_specs={"e": ("bindcraft_interface_dG", None)})
    state.get_owner("components").loss_computer = sentinel_loss
    ctx = global_config.build_runtime_context(state)

    assert pipeline_logging._current_stage_name(runtime_context=ctx) == "stage_alpha"
    assert pipeline_logging._execution_stage_name(runtime_context=ctx) == "stage_beta"

    runtime_cfg = {"proposal_supply_slot": {"slot_id": "slot-1"}}
    pipeline_logging._record_proposal_evaluation(
        runtime_cfg,
        status="evaluated",
        input_identity="abc",
        invocation_id="inv-1",
        runtime_context=ctx,
    )
    assert "proposal_supply_slot" not in runtime_cfg
    assert recorded_evals == [
        ("slot-1", {"status": "evaluated", "input_identity": "abc", "invocation_id": "inv-1", "error": None})
    ]

    assert pipeline_outputs.current_loss_computer(None, runtime_context=ctx) is sentinel_loss
    args = SimpleNamespace(enable_pyrosetta=False, skip_complex_poses=False, per_residue_scores=None)
    assert (
        pipeline_outputs.sync_enable_pyrosetta_from_loss_computer(
            args, sentinel_loss, runtime_context=ctx
        )
        is True
    )
    assert args.enable_pyrosetta is True
    assert state.get_owner("runtime_resources").enable_pyrosetta is True


def test_cleanup_and_identity_and_event_field_helpers(tmp_path: pathlib.Path) -> None:
    raw_dir = tmp_path / "raw_dir"
    raw_dir.mkdir()
    missing_marker = tmp_path / "no_marker"
    args = SimpleNamespace(
        _raw_model_results_dir_auto_managed=True,
        raw_model_results_dir=raw_dir,
        _raw_model_results_dir_marker=missing_marker,
    )
    with pytest.raises(run.RawModelResultsCleanupError):
        run._cleanup_auto_managed_raw_dir(args=args, succeeded=True)
    assert raw_dir.exists()

    missing_marker.write_text("ok", encoding="utf-8")
    run._cleanup_auto_managed_raw_dir(args=args, succeeded=True)
    assert not raw_dir.exists()

    class Color(Enum):
        RED = "red"

    @dataclass
    class Payload:
        arr: np.ndarray
        color: Color

    normalized = run._proposal_identity_value(
        Payload(arr=np.array([1.0, 2.0], dtype=np.float32), color=Color.RED)
    )
    assert normalized["fields"]["color"]["value"] == "red"
    assert "array_sha256" in normalized["fields"]["arr"]

    result = SimpleNamespace(
        names=["A", "B"],
        complex_paths={"A": tmp_path / "a.pdb", "B": tmp_path / "b.pdb"},
        plddt={"A": [np.array([80.0, 90.0])], "B": [70.0]},
        ptm={"A": 0.8},
        iptm=None,
    )
    fields = run._evaluation_result_event_fields(result)
    assert fields["oligomer_count"] == 2
    assert fields["artifact_count"] == 2
    assert fields["plddt_mean"] == pytest.approx(77.5)
    assert fields["ptm_mean"] == pytest.approx(0.8)
    assert "iptm_mean" not in fields

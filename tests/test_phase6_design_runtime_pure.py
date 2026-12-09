"""Phase 6: non-refinement design/runtime modules resolve live state via astrolabe.core.runtime_context."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import SegmentManager
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    resolve_runtime_context,
    use_runtime_context,
)


REPO_ROOT = Path(__file__).resolve().parents[1]

# 13 migrated non-refinement production modules.
# Note: astrolabe/config/planning.py is intentionally excluded because it constructs
# an isolated blank RuntimeContext(RuntimeState()) for read-only StagePlanView
# inspection, which is not exposed on ActiveRuntimeContext / reset_runtime_context.
MIGRATED_FILES = (
    "astrolabe/cli/argparser.py",
    "astrolabe/design/configured_frozen_af3.py",
    "astrolabe/design/configured_sample_confidence.py",
    "astrolabe/design/native_archive_free_prediction.py",
    "astrolabe/design/native_confidence_prediction.py",
    "astrolabe/design/native_flow.py",
    "astrolabe/design/native_mutation.py",
    "astrolabe/design/native_mutation_state.py",
    "astrolabe/design/portable_native_math.py",
    "astrolabe/design/trajectory_recovery.py",
    "astrolabe/posthoc/hipae.py",
    "astrolabe/design/beam/protein_beam.py",
    "astrolabe/config/run_config_lifecycle.py",
)


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _forbid_global_config(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError(
            "global_config process fallback must not be called inside use_runtime_context"
        )

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)
    monkeypatch.setattr(global_config, "get_owner", _boom)
    monkeypatch.setattr(global_config, "register_owner", _boom)
    monkeypatch.setattr(global_config, "reset", _boom)


def _new_scoped_context(tmp_path: Path):
    state = global_config.RuntimeState()
    state.get_owner("runtime_resources").out_dir = tmp_path
    state.get_owner("design_state").segment_manager = SegmentManager()
    return state, global_config.build_runtime_context(state)


# ---------------------------------------------------------------------------
# 1. Static AST / source boundary checks
# ---------------------------------------------------------------------------


def test_all_13_migrated_modules_have_zero_global_config_references():
    """All 13 migrated modules have zero global_config tokens or AST references."""
    token_re = re.compile(r"\bglobal_config\b")
    for rel in MIGRATED_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Expected migrated module missing: {rel}"
        source = path.read_text(encoding="utf-8")
        assert not token_re.search(source), f"Unexpected global_config token in {rel}"

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "global_config" not in alias.name, f"Import of global_config in {rel}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "global_config" not in module, f"ImportFrom global_config in {rel}"
                for alias in node.names:
                    assert alias.name != "global_config", f"Import of global_config in {rel}"
            elif isinstance(node, ast.Name):
                assert node.id != "global_config", f"Name global_config in {rel}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "global_config", f"Attribute global_config in {rel}"


def test_no_duplicate_runtime_context_vars_introduced():
    """None of the 13 migrated modules defines a duplicate runtime ContextVar."""
    for rel in MIGRATED_FILES:
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name == "ContextVar" and node.args and isinstance(node.args[0], ast.Constant):
                label = str(node.args[0].value).lower()
                assert "runtime_context" not in label, (
                    f"Duplicate runtime_context ContextVar in {rel}: {label!r}"
                )


# ---------------------------------------------------------------------------
# 2. Live scoped use_runtime_context(...) behavioral verification
# ---------------------------------------------------------------------------


def test_argparser_sets_is_debug_on_scoped_runtime_resources(monkeypatch, tmp_path):
    from astrolabe.cli import argparser

    run_dir = tmp_path / "run_out"
    run_dir.mkdir()
    global_config.runtime_resources.is_debug = False
    scoped, ctx = _new_scoped_context(tmp_path)
    scoped.get_owner("runtime_resources").is_debug = False

    monkeypatch.delenv("DEBUG", raising=False)

    cfg = OmegaConf.create(
        {
            "task_name": "scoped_debug_test",
            "out_dir": str(run_dir),
            "raw_model_results_dir": str(tmp_path / "raw_out"),
            "debug": True,
            "seed": 42,
            "seqs": {"A": "ACDE"},
            "types": {"A": "p"},
            "initializer": {"kind": "sequence_sampling"},
            "evaluator": {
                "enabled_aliases": ["dummy"],
                "evaluator_terms": {"dummy": {"_type": "dummy"}},
            },
            "mutator": {
                "enabled_aliases": ["random"],
                "mutator_terms": {"random": {"_type": "random"}},
                "selector_expression": None,
            },
            "stages": {
                "default": {
                    "evaluator": "dummy",
                    "mutators": ["random"],
                    "mutation_num": 1,
                }
            },
            "logging": None,
            "named_files": None,
        }
    )

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            argparser.parse_arguments(cfg, existing_run_dir=run_dir, persist_config=False)

    assert scoped.get_owner("runtime_resources").is_debug is True
    assert global_config.runtime_resources.is_debug is False


def test_run_config_lifecycle_reads_scoped_evaluation_journal(monkeypatch, tmp_path):
    from astrolabe.config import run_config_lifecycle

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    scoped, ctx = _new_scoped_context(run_dir)
    scoped.get_owner("components").evaluation_journal = SimpleNamespace(
        run_id=str(run_dir.resolve()),
        esmfold2_fold_counts={"A": 7},
    )
    global_config.components.evaluation_journal = SimpleNamespace(
        run_id=str(run_dir.resolve()),
        esmfold2_fold_counts={"A": 999},
    )
    args = OmegaConf.create({"out_dir": str(run_dir), "task_name": "scoped_prov"})

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            provenance_path = run_config_lifecycle.finish_run_provenance(args, state="completed")

    assert provenance_path is not None
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert payload["esmfold2_fold_counts"] == {"A": 7}


def test_portable_native_math_writes_scoped_decisions_and_step(monkeypatch, tmp_path):
    from astrolabe.design import portable_native_math

    scoped, ctx = _new_scoped_context(tmp_path)
    global_config.components.decisions = "GLOBAL_DECISIONS"
    global_config.current_run_state.step = 999

    sentinel_decisions = object()
    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            portable_native_math._set_decisions(sentinel_decisions)
            assert portable_native_math._set_global_step(5) == 5

    assert scoped.get_owner("components").decisions is sentinel_decisions
    assert scoped.get_owner("current_run_state").step == 5
    assert global_config.components.decisions == "GLOBAL_DECISIONS"
    assert global_config.current_run_state.step == 999


def test_native_mutation_state_and_native_mutation_use_scoped_design_state(monkeypatch, tmp_path):
    from astrolabe.core.protomer_config_parser import ProtomerTypes
    from astrolabe.design import native_mutation, native_mutation_state

    scoped, ctx = _new_scoped_context(tmp_path)
    finished_calls: list[bool] = []

    class _FakeSeg:
        type = ProtomerTypes.PROTEIN
        sequence = "ACDE"
        mutated_sequence = "ACDE"
        mutable_mask = np.array([True, True, True, True])
        mutations = None

    seg = _FakeSeg()
    fake_manager = SimpleNamespace(
        unique_segments={id(seg): seg},
        segments={"segA": seg},
        primary_names={id(seg): "segA"},
        _pre_update_snapshot=None,
        finish_pre_update_step=lambda *, accepted: finished_calls.append(accepted),
    )
    scoped.get_owner("design_state").segment_manager = fake_manager
    scoped_all = {"A": SimpleNamespace(sequence="ACDE"), "B": SimpleNamespace(sequence="FGHI")}
    scoped_mutable = {"A": scoped_all["A"]}
    scoped.get_owner("design_state").protomers = scoped_all
    scoped.get_owner("design_state").mutable_protomers = scoped_mutable

    op_all = object.__new__(native_mutation.NativeMutationOperation)
    op_all.options = {"protomer_scope": "all"}
    op_mut = object.__new__(native_mutation.NativeMutationOperation)
    op_mut.options = {"protomer_scope": "mutable"}

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            segments = native_mutation_state.native_mutation_segments()
            assert segments == (("segA", seg),)
            assert op_all._scope_mapping() is scoped_all
            assert op_mut._scope_mapping() is scoped_mutable
            rt = {"mutator_stack_source_sequences": {"A": "ACDE"}}
            native_mutation.finalize_mutation_stack(rt, accepted=True)
            assert "mutator_stack_source_sequences" not in rt

    assert finished_calls == [True]


def test_native_flow_uses_scoped_journal_decisions_step_and_out_dir(monkeypatch, tmp_path):
    from astrolabe.design import native_flow
    from astrolabe.evaluators.scores import ScoreArtifacts, Scores

    scoped_out = tmp_path / "scoped_flow_out"
    scoped_out.mkdir()
    scoped, ctx = _new_scoped_context(scoped_out)
    scoped_journal = SimpleNamespace(tag="scoped-journal")
    scoped.get_owner("components").evaluation_journal = scoped_journal
    global_config.components.evaluation_journal = SimpleNamespace(tag="global-journal")
    global_config.current_run_state.step = 777

    dumped: list[tuple[Path, bool]] = []

    class _FakeDecisions:
        row_history = [{}]

        def dump_results(self, out_dir, *, incremental):
            dumped.append((Path(out_dir), incremental))

    fake_decisions = _FakeDecisions()
    monkeypatch.setattr(native_flow, "_prepare_reference_selection_runtime", lambda ev, **_kw: ev)
    monkeypatch.setattr(native_flow.Decisions, "create", classmethod(lambda cls, *_a, **_kw: fake_decisions))
    monkeypatch.setattr(native_flow, "_stage_entry", lambda *_a, **_kw: None)

    req = native_flow.NativeInitializationRequest(
        context=native_flow.NativeScientificContext(
            args=SimpleNamespace(steps=1),
            loss=SimpleNamespace(compute_loss=lambda *_a, **_kw: (0.0, {})),
            stages=SimpleNamespace(),
            runtime_config={},
            evaluate=lambda *_a, **_kw: None,
            evaluate_proposal=lambda *_a, **_kw: None,
        ),
        scores=Scores(names=["A"], artifacts=ScoreArtifacts()),
    )

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            assert native_flow._evaluation_journal() is scoped_journal
            res = native_flow.initialize_optimization(req)
            assert res.decisions is fake_decisions

    assert scoped.get_owner("components").decisions is fake_decisions
    assert scoped.get_owner("current_run_state").step == 0
    assert dumped == [(scoped_out, False)]
    assert global_config.current_run_state.step == 777


def test_configured_frozen_af3_and_sample_confidence_read_scoped_protomers(monkeypatch, tmp_path):
    from astrolabe.design import configured_frozen_af3, configured_sample_confidence

    scoped, ctx = _new_scoped_context(tmp_path)
    scoped_protomers = {"A": SimpleNamespace(sequence="ACDE", length=4)}
    scoped.get_owner("design_state").protomers = scoped_protomers
    scoped.get_owner("current_run_state").num_tokens = {"A": 4}
    global_config.design_state.protomers = {"GLOBAL": SimpleNamespace(sequence="ZZZZ", length=4)}

    seen_protomers = []

    def _fake_freeze_contacts(plan, folds, core, protomers):
        seen_protomers.append(protomers)
        raise RuntimeError("stop-after-protomers-check")

    monkeypatch.setattr(configured_frozen_af3, "_freeze_named_contacts", _fake_freeze_contacts)

    seen_sample_protomers = []

    class _FakeView:
        def filter_by_oligomer(self, _states):
            return self

    class _FakeCM:
        def __enter__(self):
            return _FakeView()

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(
        configured_sample_confidence,
        "configured_sample_score_view",
        lambda *_a, **_kw: _FakeCM(),
    )

    def _fake_selected_sample_confidence(_view, _metric, _specs, *, protomers):
        seen_sample_protomers.append(protomers)

    monkeypatch.setattr(
        configured_sample_confidence,
        "selected_sample_confidence",
        _fake_selected_sample_confidence,
    )

    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        with pytest.raises(RuntimeError, match="stop-after-protomers-check"):
            configured_frozen_af3._freeze_addendum(
                data=None,
                reference=None,
                raw=None,
                folds={},
                core=None,
                contact_plan=(object(),),
                protein_ipsae2=False,
            )

        plan = SimpleNamespace(
            required=(
                (
                    "loss_a",
                    SimpleNamespace(state="A", metric="plddt", selectors=()),
                ),
            )
        )
        configured_sample_confidence.require_configured_sample_queries(
            scores=None,
            data=None,
            request_id="req-1",
            plan=plan,
        )

    assert seen_protomers == [scoped_protomers]
    assert seen_sample_protomers == [scoped_protomers]


def test_trajectory_recovery_reads_scoped_components(monkeypatch, tmp_path):
    from astrolabe.design.trajectory_recovery import DurableTrajectory

    scoped, ctx = _new_scoped_context(tmp_path)
    restored_predockers = []
    restored_mutators = []

    fake_predocker = SimpleNamespace(
        snapshot_trajectory_state=lambda *, binding: {"binding": binding, "kind": "predocker"},
        restore_trajectory_state=lambda state, *, binding: restored_predockers.append((state, binding)),
    )
    fake_mutator = SimpleNamespace(
        proposal_kind="rfd4",
        snapshot_state=lambda *, binding: SimpleNamespace(to_dict=lambda: {"binding": binding, "kind": "rfd4"}),
        restore_state=lambda state, *, binding: restored_mutators.append((state, binding)),
    )
    scoped.get_owner("components").predockers = {"p1": fake_predocker}
    scoped.get_owner("components").mutators = {"m1": fake_mutator}

    traj = object.__new__(DurableTrajectory)
    traj.identity = SimpleNamespace(digest="traj-digest-1")

    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        banks = traj._bank_states()
        assert banks == {"p1": {"binding": "traj-digest-1", "kind": "predocker"}}
        traj._restore_banks(banks)
        mutators = traj._mutator_states()
        assert mutators == {"m1": {"binding": "traj-digest-1", "kind": "rfd4"}}
        traj._restore_mutators(mutators)

    assert restored_predockers == [({"binding": "traj-digest-1", "kind": "predocker"}, "traj-digest-1")]
    assert restored_mutators == [({"binding": "traj-digest-1", "kind": "rfd4"}, "traj-digest-1")]


def test_hipae_initialize_protomers_returns_scoped_active_runtime_context(monkeypatch, tmp_path):
    from astrolabe.cli import app as app_module
    from astrolabe.posthoc import hipae

    scoped, ctx = _new_scoped_context(tmp_path)

    class _FakeProtomer:
        def __init__(self, seq: str, mutable: bool):
            self.sequence = seq
            self.length = len(seq)
            self.mutable_mask = np.array([mutable] * len(seq), dtype=bool)

        def add_locked_positions(self, positions):
            for idx in positions:
                self.mutable_mask[idx] = False

    binder = _FakeProtomer("ACDE", True)
    partner = _FakeProtomer("FGHI", False)
    scoped.get_owner("design_state").protomers = {"A": binder, "B": partner}

    fake_run_module = SimpleNamespace(
        initialize_global_config=lambda _cfg: None,
        setup_protomers=lambda _cfg: None,
    )
    monkeypatch.setattr(app_module, "_load_run_module", lambda: fake_run_module)

    row = {
        "binder": "A",
        "partner": "B",
        "chains": [{"id": "A", "sequence": "ACDE"}, {"id": "B", "sequence": "FGHI"}],
        "mutable_positions": [0, 2],
    }
    cfg = OmegaConf.create({})

    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        returned = hipae._initialize_protomers(row, tmp_path, cfg)
        assert isinstance(returned, ActiveRuntimeContext)
        assert returned.state is scoped
        assert set(np.flatnonzero(returned.design_state.protomers["A"].mutable_mask)) == {0, 2}


def test_protein_beam_worker_task_resolves_scoped_runtime_context(monkeypatch, tmp_path):
    import pickle
    from astrolabe.design.beam import protein_beam
    from astrolabe.design import native_sequence as design_native_sequence

    scoped, ctx = _new_scoped_context(tmp_path)

    class _FakeProto:
        def __init__(self, seq: str, mutable: bool):
            self.sequence = seq
            self.mutated_sequence = seq
            self.mutable_mask = np.array([mutable] * len(seq), dtype=bool)

    proto_a = _FakeProto("ACDE", True)
    proto_b = _FakeProto("FGHI", False)
    scoped.get_owner("design_state").protomers = {"A": proto_a, "B": proto_b}
    scoped.get_owner("design_state").segments = {"A": proto_a, "B": proto_b}
    global_config.current_run_state.step = 555

    snapshot_path = tmp_path / "parent_scores.pkl"
    with snapshot_path.open("wb") as handle:
        pickle.dump({"parent": True}, handle)

    class _FakeMutator:
        runner = SimpleNamespace(seed=0)

        def mutate(self, protomers, _scores, mutation_context):
            assert protomers is scoped.get_owner("design_state").protomers
            protomers["A"].mutated_sequence = "VCDE"
            mutation_context["mutator_selector_score_contexts"] = [{"positions": {"A": [0, 1]}}]

    cfg = OmegaConf.create(
        {
            "task_name": "scoped_beam",
            "seqs": {"A": "ACDE", "B": "+FGHI"},
            "exclude_AA": [],
            "stages": {"default": {"mutation_num": 1}},
            "protein_beam": {},
        }
    )
    monkeypatch.setattr(protein_beam, "_RUNTIME", (cfg, None, _FakeMutator(), None, tmp_path))
    monkeypatch.setattr(design_native_sequence, "restore_native_sequence", lambda *_a, **_kw: None)
    monkeypatch.setattr(design_native_sequence, "native_sequence_key", lambda proto, _segs, mutated=True: proto.mutated_sequence)

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        with use_runtime_context(ctx):
            result = protein_beam.worker_task(
                {
                    "id": 7,
                    "kind": "proposal",
                    "sequence": "ACDE",
                    "seed": 123,
                    "snapshot": str(snapshot_path),
                }
            )

    assert result["sequence"] == "VCDE"
    assert result["changed_positions"] == [0]
    assert scoped.get_owner("current_run_state").step == 7
    assert global_config.current_run_state.step == 555


def test_native_prediction_operations_invoke_reads_scoped_protomers(monkeypatch, tmp_path):
    from astrolabe.design import native_archive_free_prediction, native_confidence_prediction
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator
    from astrolabe.evaluators.contract import CoreEvaluation

    scoped, ctx = _new_scoped_context(tmp_path)
    scoped_protomers = {"A": SimpleNamespace(sequence="ACDE", length=4)}
    scoped.get_owner("design_state").protomers = scoped_protomers

    captured_archive_free = []
    captured_confidence = []

    class _NullLock:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _FakeAF3(AlphaFold3Evaluator):
        def __init__(self):
            pass

        def evaluate_core(self, request):
            return CoreEvaluation(request.request_id, SimpleNamespace(names=["A"]), (), ())

        def evaluate_core_for_frozen_confidence(self, request, *, sample_directory):
            return CoreEvaluation(request.request_id, SimpleNamespace(names=["A"]), (), ())

    fake_bindings = SimpleNamespace(
        data=SimpleNamespace(get=lambda *_a, **_kw: {}),
        activate=lambda _cand: _NullLock(),
    )
    fake_prepared = SimpleNamespace(
        request=SimpleNamespace(candidate=None, contact_pae=(), system=SimpleNamespace(occurrences=()), assemblies=("A",), samples=(None,), sources=()),
        inputs=SimpleNamespace(identity=SimpleNamespace(digest="req-digest")),
    )

    monkeypatch.setattr(native_archive_free_prediction, "_load_folding_inputs", lambda *_a, **_kw: {"A": object()})
    monkeypatch.setattr(native_archive_free_prediction, "_default_plan", lambda _f: {})
    monkeypatch.setattr(native_archive_free_prediction, "_freeze_states", lambda *_a, **_kw: ())
    monkeypatch.setattr(
        native_archive_free_prediction,
        "_freeze_named_contacts",
        lambda _p, _f, _c, protomers: (captured_archive_free.append(protomers), (_ for _ in ()).throw(RuntimeError("stop-af")))[1],
    )

    monkeypatch.setattr(native_confidence_prediction, "_load_folding_inputs", lambda *_a, **_kw: {"A": object()})
    monkeypatch.setattr(native_confidence_prediction, "_default_plan", lambda _f: {})
    monkeypatch.setattr(native_confidence_prediction, "_freeze_states", lambda *_a, **_kw: ())
    monkeypatch.setattr(
        native_confidence_prediction,
        "_freeze_named_contacts",
        lambda _p, _f, _c, protomers: (captured_confidence.append(protomers), (_ for _ in ()).throw(RuntimeError("stop-nc")))[1],
    )

    op_af = object.__new__(native_archive_free_prediction.NativeArchiveFreeNamedPAEPredictionOperation)
    op_af.bindings = fake_bindings
    op_af._execution_lock = _NullLock()
    op_af.owner = SimpleNamespace(get=lambda: _FakeAF3())
    op_af._blob_for_role = lambda *_a, **_kw: None

    op_nc = object.__new__(native_confidence_prediction.NativeNamedPAEPredictionOperation)
    op_nc.bindings = fake_bindings
    op_nc._execution_lock = _NullLock()
    op_nc.owner = SimpleNamespace(get=lambda: _FakeAF3())
    op_nc._blob_for_role = lambda *_a, **_kw: None

    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        with pytest.raises(RuntimeError, match="stop-af"):
            op_af.invoke(fake_prepared)
        with pytest.raises(RuntimeError, match="stop-nc"):
            op_nc.invoke(fake_prepared)

    assert captured_archive_free == [scoped_protomers]
    assert captured_confidence == [scoped_protomers]

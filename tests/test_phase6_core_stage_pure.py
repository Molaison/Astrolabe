"""Phase 6: core/stage/decision/structure/utils modules resolve runtime state via astrolabe.core.runtime_context."""
from __future__ import annotations

import ast
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import (
    Protomer,
    ProtomerTypes,
    SegmentManager,
    parse_predefined_statement,
    register_files,
)
from astrolabe.core.runtime_context import resolve_runtime_context, use_runtime_context
from astrolabe.design.decision_policy import RejectionPenalty, rejection_supply_binding
from astrolabe.design.decision_maker import Decisions
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine
from astrolabe.evaluators.per_residue_scores import (
    _chain2proto_for_oligo,
    _protein_score_protomer,
    _score_config,
)
from astrolabe.core.reference_selection import (
    ReferenceSelectionState,
    evaluate_reference_gate,
)
from astrolabe.design.stage_manager import StageManager
from astrolabe.config.structure_references import NamedStructureReference
from astrolabe.utils import base as utils_base
from astrolabe.utils import extra_residues
from astrolabe.utils import pyrosetta_init


REPO_ROOT = Path(__file__).resolve().parents[1]

MIGRATED_FILES = (
    "astrolabe/core/mutation_budget.py",
    "astrolabe/core/protomer_config_parser.py",
    "astrolabe/core/repeat_symmetry.py",
    "astrolabe/design/decision_policy.py",
    "astrolabe/design/decision_maker.py",
    "astrolabe/evaluators/per_residue_scores.py",
    "astrolabe/post_eval_hooks/rosetta_minimize.py",
    "astrolabe/core/reference_selection.py",
    "astrolabe/design/stage_manager.py",
    "astrolabe/design/stage_transaction.py",
    "astrolabe/core/structure_chemistry.py",
    "astrolabe/config/structure_references.py",
    "astrolabe/utils/base.py",
    "astrolabe/utils/extra_residues.py",
    "astrolabe/utils/pyrosetta_init.py",
)


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _forbid_global_config(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config process fallback must not be called inside use_runtime_context")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)
    monkeypatch.setattr(global_config, "get_owner", _boom)
    monkeypatch.setattr(global_config, "register_owner", _boom)


def _new_scoped_context(tmp_path: Path):
    state = global_config.RuntimeState()
    state.get_owner("runtime_resources").out_dir = tmp_path
    state.get_owner("design_state").segment_manager = SegmentManager()
    return state, global_config.build_runtime_context(state)


# ---------------------------------------------------------------------------
# 1. Static AST / source boundary checks
# ---------------------------------------------------------------------------


def test_all_15_migrated_modules_have_zero_global_config_references():
    """All 15 migrated modules have zero global_config tokens or AST references."""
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
    """None of the 15 migrated modules defines a duplicate runtime ContextVar."""
    for rel in MIGRATED_FILES:
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name == "ContextVar":
                    assert rel == "astrolabe/core/mutation_budget.py", (
                        f"Unexpected ContextVar in {rel}"
                    )
                    assert node.args and isinstance(node.args[0], ast.Constant)
                    assert node.args[0].value == "astrolabe_proposal_allocation"


# ---------------------------------------------------------------------------
# 2. Live scoped use_runtime_context(...) behavioral verification
# ---------------------------------------------------------------------------


def test_protomer_parser_mutation_budget_and_repeat_symmetry_use_scoped_context(monkeypatch, tmp_path):
    from astrolabe.core.mutation_budget import current_mutation_count, resolve_mutation_num
    from astrolabe.core.repeat_symmetry import (
        build_internal_repeat_residue_groups,
        protomer_component_occurrences,
    )

    # Poison process-global state with distinct sentinel values.
    global_config.design_state.segments = {"GLOBAL_ONLY": object()}
    global_config.design_state.protomers = {"G": SimpleNamespace(sequence="GGGG", length=4)}

    scoped, ctx = _new_scoped_context(tmp_path)
    scoped.get_owner("mutation_policy").excluded_amino_acids = ["C"]
    scoped.get_owner("current_run_state").mutation_num = "50%"

    _forbid_global_config(monkeypatch)

    with use_runtime_context(ctx):
        parse_predefined_statement(OmegaConf.create({"predefined_statement": {"seed_motif": "ACDE"}}))
        assert scoped.get_owner("design_state").predefined_statement["seed_motif"] == ("ACDE", {})
        assert global_config._current_state.get_owner("design_state").predefined_statement == {}

        proto = Protomer("A", "ACDE@rep rep", "protein")
        scoped.get_owner("design_state").protomers["A"] = proto

        assert proto.sequence == "ACDEACDE"
        assert proto.length == 8
        assert "rep" in scoped.get_owner("design_state").segments
        assert "A_1" in scoped.get_owner("design_state").segments
        assert "A_1" not in global_config._current_state.get_owner("design_state").segments

        mask = proto.select_residues_by_alias("rep:1-2")
        assert mask.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

        # Repeat symmetry resolves protomer components from scoped context.
        occs = protomer_component_occurrences("A")
        assert len(occs) == 2
        groups = build_internal_repeat_residue_groups("A")
        assert [g.tolist() for g in groups] == [[0, 1, 2, 3], [4, 5, 6, 7]]

        # Mutation budget counts shared Segment positions once (4 unique sites, 50% -> 2).
        assert resolve_mutation_num("50%") == 2
        assert current_mutation_count() == 2

        # Segment mutation + apply_mutations + refresh_protomers mutate scoped state only.
        seg_mgr = scoped.get_owner("design_state").segment_manager
        seg_mgr.add_mutations([("A_1", (0, "A", "W", 0.25, 0.9))], num_mutations=1)
        assert proto.mutated_sequence == "WCDEWCDE"
        snap = utils_base.snapshot_segment_mutation_site_metrics()
        assert snap["A"][0]["to"] == "W"
        assert utils_base._find_segment_site_scores("A", 0, "W") == (0.25, 0.9)

        seg_mgr.apply_mutations()
        assert proto.sequence == "WCDEWCDE"

        # register_files binds named_files on scoped initializer_state.
        register_files({})
        assert scoped.get_owner("initializer_state").named_files == {}


def test_decisions_stage_manager_and_decision_policy_use_scoped_context(monkeypatch, tmp_path):
    global_out = tmp_path / "global_out"
    scoped_out = tmp_path / "scoped_out"
    global_config.runtime_resources.out_dir = global_out

    from astrolabe.mutators.random_substitution import RandomSubstitutionMutator

    scoped, ctx = _new_scoped_context(scoped_out)
    scoped.get_owner("current_run_state").step = 3
    scoped.get_owner("decision_policy").use_metropolis_acceptance = False
    scoped.get_owner("decision_policy").initial_temperature = 0.25
    dummy_mut = object.__new__(RandomSubstitutionMutator)
    dummy_mut.alias = "MCMC"
    dummy_mut.mutation_weight = 1.0
    scoped.get_owner("components").mutators = {"MCMC": dummy_mut}

    _forbid_global_config(monkeypatch)

    with use_runtime_context(ctx):
        proto = Protomer("A", "ACDE", "protein")
        scoped.get_owner("design_state").protomers["A"] = proto
        loss = LossEngine({"loss_terms": {}}, validate_config=False)
        stage_mgr = StageManager(
            OmegaConf.create(
                {
                    "default": {
                        "oligo": ["A"],
                        "mutation_num": 1,
                        "weighted_score_expression": "A.score",
                        "evaluator": "Eval0",
                        "mutators": ["MCMC"],
                    }
                }
            ),
            loss_computer=loss,
        )
        scoped.get_owner("components").stage_manager = stage_mgr
        assert stage_mgr.runtime_context.state is scoped

        eval0 = Scores(names=["A"], overall=OverallScores(metrics={"score": {"A": [1.0]}}))
        decisions = Decisions.create(
            eval0,
            {"step": 0},
            score_func=lambda ev, _rt: (
                float(ev.overall.metrics["score"]["A"][0]),
                {"A": {"score": float(ev.overall.metrics["score"]["A"][0])}},
            ),
        )
        scoped.get_owner("components").decisions = decisions
        assert decisions.sequences[0] == {"pA": "ACDE"}

        # Queue a mutation and accept it via Decisions.make_mutation_decision.
        seg_mgr = scoped.get_owner("design_state").segment_manager
        seg_mgr.add_mutations([("A_1", (0, "A", "W", 0.1, 0.5))], num_mutations=1)
        eval1 = Scores(names=["A"], overall=OverallScores(metrics={"score": {"A": [2.0]}}))

        class _StubLoss:
            prefix_early_stopping = None

            def compute_loss(self, ev, _rt):
                val = float(ev.overall.metrics["score"]["A"][0])
                return val, {"A": {"score": val}}

            def eval_condition(self, _ctx, _expr):
                return False

            def weighted_score(self, _ctx, _expr):
                return False

        early_stop, _accepted_eval, accepted = decisions.make_mutation_decision(
            step=1,
            eval_result=eval1,
            loss_computer=_StubLoss(),
            runtime_config={"step": 1},
        )
        assert accepted is True
        assert early_stop is False
        assert proto.sequence == "WCDE"
        assert (scoped_out / "scores.csv").is_file()
        assert not (global_out / "scores.csv").exists()

        # rejection_supply_binding reads scoped decision_policy and components.decisions.
        assert rejection_supply_binding() is None
        scoped.get_owner("decision_policy").rejection_penalty = RejectionPenalty(
            enabled=True, decay=0.5, window=2
        )
        binding = rejection_supply_binding()
        assert binding is not None
        assert binding["policy"]["decay"] == 0.5
        assert binding["policy"]["window"] == 2

        # calculate_temperature and construct_standard_input read scoped state.
        assert utils_base.calculate_temperature(0) == pytest.approx(0.25)
        scoped.get_owner("nonstandard_residues").custom_ccd = "data_CUSTOM\n"
        inputs = utils_base.construct_standard_input(["A"], seed=42)
        assert inputs["A"].user_ccd == "data_CUSTOM\n"
        assert inputs["A"].chains[0].sequence == "WCDE"


def test_per_residue_reference_extra_residues_rosetta_and_chemistry_use_scoped_context(
    monkeypatch, tmp_path
):
    from astrolabe.post_eval_hooks import rosetta_minimize
    from astrolabe.core.structure_chemistry import verify_declared_source_consumer

    scoped, ctx = _new_scoped_context(tmp_path)
    scoped.get_owner("input_factory").per_residue_scores = {"enabled": True, "terms": {"sasa": {}}}
    scoped.get_owner("input_factory").ligand_resnames = {"L": "LIG"}
    scoped.get_owner("runtime_resources").allow_mmcif_pdb_fallback = True
    scoped.get_owner("runtime_resources").molfile_to_params = None
    scoped.get_owner("design_state").protomers = {
        "A": SimpleNamespace(type=ProtomerTypes.PROTEIN, sequence="ACDE", length=4),
        "L": SimpleNamespace(type=ProtomerTypes.CCD, sequence="ATP", length=1),
    }

    class _FakeParsedFile:
        file_path = str(tmp_path / "ref.pdb")

        def __getitem__(self, chain):
            return ([1, 2, 3, 4], "ACDE") if chain == "A" else ([], "")

    scoped.get_owner("initializer_state").named_files = {"ref_alias": _FakeParsedFile()}
    scoped.get_owner("initializer_state").reference_selection = ReferenceSelectionState(
        config=SimpleNamespace(
            mode="repredict_gate",
            gate_timing=("mutation",),
            reference_tmscore=SimpleNamespace(enabled=False, threshold=0.5),
            hotspot_gate=SimpleNamespace(enabled=False),
        ),
        reference_scores=Scores(names=["A"], artifacts=ScoreArtifacts()),
        manifest_path=tmp_path / "selection.json",
    )

    _forbid_global_config(monkeypatch)

    with use_runtime_context(ctx):
        # per_residue_scores reads scoped input_factory and design_state.protomers.
        assert _score_config() == {"enabled": True, "terms": {"sasa": {}}}
        assert _chain2proto_for_oligo("AL") == {"A": "A", "B": "L"}
        assert _protein_score_protomer("A") is True
        assert _protein_score_protomer("L") is False

        # structure_references validates sequences against scoped named_files & protomers.
        ref = NamedStructureReference(name="r1", file="ref_alias", chain_map={"A": "A"}, oligo="A")
        ref.validate_sequences()

        # reference_selection reads scoped initializer_state.reference_selection.
        gate_res = evaluate_reference_gate(
            Scores(names=["A"], artifacts=ScoreArtifacts()),
            timing="mutation",
        )
        assert gate_res is not None
        assert gate_res.gate_active is True
        assert gate_res.passed is True

        # extra_residues reads scoped input_factory.ligand_resnames and runtime_resources.
        assert extra_residues.get_merged_ligand_resnames() == {"L": "LIG"}
        assert extra_residues._get_runtime_rosetta_builtin_residue_names() is None

        # rosetta_minimize._pose_from_path reads scoped allow_mmcif_pdb_fallback.
        captured = {}
        monkeypatch.setattr(rosetta_minimize, "_ensure_pyrosetta_initialized", lambda: object())
        from astrolabe.utils import mmcif_fallback

        def _fake_load(_pyro, path_str, *, allow_mmcif_pdb_fallback, fallback_builder):
            captured["path"] = path_str
            captured["allow_mmcif_pdb_fallback"] = allow_mmcif_pdb_fallback
            return "POSE"

        monkeypatch.setattr(mmcif_fallback, "load_pose_with_optional_mmcif_pdb_fallback", _fake_load)
        assert rosetta_minimize._pose_from_path(tmp_path / "x.cif") == "POSE"
        assert captured["allow_mmcif_pdb_fallback"] is True

        # structure_chemistry.verify_declared_source_consumer handles empty bindings cleanly.
        verify_declared_source_consumer(
            Scores(names=["A"], artifacts=ScoreArtifacts()),
            mutator=object(),
            protomers=scoped.get_owner("design_state").protomers,
        )

        # pyrosetta_init owner remains intact and decoupled from global_config.
        assert hasattr(pyrosetta_init, "ensure_pyrosetta_initialized")
        assert resolve_runtime_context().state is scoped


def test_stage_transaction_transition_gate_uses_scoped_out_dir(monkeypatch, tmp_path):
    from astrolabe.design import stage_transaction

    global_out = tmp_path / "global_tx"
    scoped_out = tmp_path / "scoped_tx"
    global_config.runtime_resources.out_dir = global_out
    scoped, ctx = _new_scoped_context(scoped_out)

    captured_out_dir = {}

    def _fake_preserve(plan, *, previous_stage_result, out_dir, step):
        captured_out_dir["out_dir"] = out_dir
        raise RuntimeError("stop-after-out-dir-check")

    monkeypatch.setattr(stage_transaction, "preserve_seed_transition_source", _fake_preserve)
    _forbid_global_config(monkeypatch)

    dummy_plan = SimpleNamespace(
        source_stage_name="default",
        target_stage_name="stage2",
        needs_stage_reevaluation=False,
        target_oligo=["A"],
    )
    dummy_entry = SimpleNamespace(
        plan=dummy_plan,
        previous_stage_result=Scores(names=["A"], artifacts=ScoreArtifacts()),
        decision_runtime=lambda rt: dict(rt),
    )

    with use_runtime_context(ctx):
        with pytest.raises(RuntimeError, match="stop-after-out-dir-check"):
            stage_transaction._handle_transition_gate_stage_entry(
                args=SimpleNamespace(),
                evaluate=lambda *a, **kw: None,
                step=1,
                decisions=SimpleNamespace(),
                loss_computer=SimpleNamespace(),
                runtime_config={},
                stage_manager=SimpleNamespace(),
                stage_entry=dummy_entry,
            )

    assert captured_out_dir["out_dir"] == scoped_out


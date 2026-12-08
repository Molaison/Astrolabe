"""Phase 6 / T6.2: evaluator modules resolve runtime state via astrolabe.core.runtime_context."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, ProteinChain
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    resolve_runtime_context,
    use_runtime_context,
)
from astrolabe.evaluators import utils as eval_utils
from astrolabe.evaluators.dummy import DummyEvaluator
from astrolabe.evaluators.esmfold import ESMFoldEvaluator
from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATORS_DIR = REPO_ROOT / "astrolabe" / "evaluators"

MIGRATED_EVALUATOR_FILES = (
    "alphafold2.py",
    "alphafold3.py",
    "boltz.py",
    "chai1.py",
    "dummy.py",
    "esmfold.py",
    "esmfold2.py",
    "mol1.py",
    "opendde.py",
    "protenix.py",
    "rf3.py",
    "rhofold.py",
    "rosetta_crystal.py",
    "utils.py",
    "wrappers/boltz.py",
    "wrappers/opendde.py",
    "wrappers/protenix.py",
)

# Model-internal JAX/AF config attributes (.global_config) — never astrolabe.core.global_config.
MODEL_CONFIG_ATTR_ONLY_FILES = (
    "af3_pipeline.py",
    "wrappers/alphafold3.py",
    "wrappers/alphafold.py",
)


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _forbid_global_config(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def _make_context(tmp_path: Path, protomers: dict[str, str], *, step: int = 0) -> global_config.RuntimeContext:
    state = global_config.RuntimeState()
    state.get_owner("runtime_resources").out_dir = tmp_path
    state.get_owner("current_run_state").step = step
    state.get_owner("design_state").protomers = {
        key: SimpleNamespace(
            type=ProtomerTypes.PROTEIN,
            sequence=seq,
            mutated_sequence=seq,
            length=len(seq),
            length_for_segments=lambda _segments, _n=len(seq): _n,
        )
        for key, seq in protomers.items()
    }
    return global_config.build_runtime_context(state)


# ---------------------------------------------------------------------------
# 1. Static AST / source boundary checks
# ---------------------------------------------------------------------------


def test_migrated_evaluator_modules_have_zero_global_config_references():
    """All 17 migrated evaluator modules have zero global_config tokens or AST references."""
    token_re = re.compile(r"\bglobal_config\b")
    for rel in MIGRATED_EVALUATOR_FILES:
        path = EVALUATORS_DIR / rel
        assert path.is_file(), f"Expected evaluator module missing: {rel}"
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


def test_no_evaluator_module_imports_astrolabe_global_config_or_adds_wrapper_context():
    """No module under astrolabe/evaluators imports global_config or defines a *RuntimeContext wrapper."""
    for path in sorted(EVALUATORS_DIR.rglob("*.py")):
        rel = path.relative_to(EVALUATORS_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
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
                assert node.id != "global_config", f"Bare Name global_config in {rel}"
            elif isinstance(node, ast.ClassDef):
                assert not node.name.endswith("RuntimeContext"), (
                    f"Unexpected per-package RuntimeContext wrapper {node.name} in {rel}"
                )
        if rel not in MODEL_CONFIG_ATTR_ONLY_FILES:
            assert not re.search(r"\bglobal_config\b", source), (
                f"Unexpected global_config reference in {rel}"
            )


# ---------------------------------------------------------------------------
# 2. Live use_runtime_context(...) end-to-end evaluator behavior
# ---------------------------------------------------------------------------


def test_dummy_evaluator_reads_scoped_runtime_context(tmp_path: Path, monkeypatch):
    # Global state has a different protomer length than the scoped state.
    global_config.design_state.protomers = {
        "A": SimpleNamespace(type=ProtomerTypes.PROTEIN, sequence="GG", length=2),
    }

    scoped_ctx = _make_context(tmp_path / "scoped", {"A": "ACDEF", "B": "GHIK"}, step=5)
    _forbid_global_config(monkeypatch)

    inputs = {
        "AB": CoreInput(
            name="AB",
            chains=[
                ProteinChain(id="A", sequence="ACDEF", ptms=[]),
                ProteinChain(id="B", sequence="GHIK", ptms=[]),
            ],
            rng_seeds=[1],
        )
    }
    evaluator = DummyEvaluator(plddt=0.85)
    with use_runtime_context(scoped_ctx):
        scores = evaluator.evaluate(inputs, {})

    assert set(scores.per_proto_scores.keys()) == {"A", "B"}
    assert len(scores.per_proto_scores["A"][0]) == 5
    assert len(scores.per_proto_scores["B"][0]) == 4
    assert scores.plddt["AB"] == [pytest.approx(0.85)]


def test_esmfold_evaluator_honors_scoped_and_explicit_runtime_context(tmp_path: Path, monkeypatch):
    class _FakeDaemon:
        _client = object()

        def infer_with_outputs(self, sequences):
            assert sequences == ["ACD:EFG"]
            return {
                "output": {
                    "chain_index": torch.tensor([[0, 0, 0, 1, 1, 1]]),
                    "plddt": torch.full((1, 6, 1), 82.0),
                    "mean_plddt": torch.tensor([82.0]),
                    "ptm": torch.tensor([0.74]),
                    "predicted_aligned_error": torch.full((1, 6, 6), 2.5),
                },
                "residue_plddt": None,
                "pdbs": [
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 82.00           C\nEND\n"
                ],
            }

    scoped_dir = tmp_path / "esmfold_scoped"
    scoped_dir.mkdir()
    scoped_ctx = _make_context(scoped_dir, {"A": "ACD", "B": "EFG"}, step=7)

    explicit_dir = tmp_path / "esmfold_explicit"
    explicit_dir.mkdir()
    explicit_ctx = ActiveRuntimeContext.from_runtime_context(
        _make_context(explicit_dir, {"A": "ACD", "B": "EFG"}, step=11)
    )

    _forbid_global_config(monkeypatch)

    inputs = {
        "AB": CoreInput(
            name="AB",
            chains=[
                ProteinChain(id="A", sequence="ACD", ptms=[]),
                ProteinChain(id="B", sequence="EFG", ptms=[]),
            ],
            rng_seeds=[1],
        )
    }

    with use_runtime_context(scoped_ctx):
        ev_scoped = ESMFoldEvaluator(model=_FakeDaemon())
        prepared = ev_scoped.prepare_input(inputs, {})
        scores_scoped = ev_scoped.run_function(prepared)

    expected_scoped_pdb = scoped_dir / "structures" / "step_007_AB_model.pdb"
    assert scores_scoped.artifacts.structures["AB"] == expected_scoped_pdb
    assert expected_scoped_pdb.is_file()
    assert len(scores_scoped.per_proto_scores["A"][0]) == 3
    assert len(scores_scoped.per_proto_scores["B"][0]) == 3

    # Explicit ActiveRuntimeContext beats the active scope.
    with use_runtime_context(scoped_ctx):
        ev_explicit = ESMFoldEvaluator(model=_FakeDaemon(), runtime_context=explicit_ctx)
        prepared_exp = ev_explicit.prepare_input(inputs, {})
        scores_explicit = ev_explicit.run_function(prepared_exp)

    expected_explicit_pdb = explicit_dir / "structures" / "step_011_AB_model.pdb"
    assert scores_explicit.artifacts.structures["AB"] == expected_explicit_pdb
    assert expected_explicit_pdb.is_file()


def test_esmfold2_evaluator_honors_scoped_and_explicit_runtime_context(tmp_path: Path, monkeypatch):
    scoped_dir = tmp_path / "esmfold2_scoped"
    scoped_dir.mkdir()
    scoped_ctx = _make_context(scoped_dir, {"A": "AC", "B": "DE"}, step=4)
    scoped_journal = SimpleNamespace(esmfold2_fold_counts={})
    scoped_ctx.components.evaluation_journal = scoped_journal

    src_cif = tmp_path / "esmfold2_src.cif"
    src_cif.write_text("data_test\n", encoding="utf-8")

    explicit_dir = tmp_path / "esmfold2_explicit"
    explicit_dir.mkdir()
    explicit_ctx = _make_context(explicit_dir, {"A": "AC", "B": "DE"}, step=9)

    fake_runner = SimpleNamespace(execution_mode="daemon", model_name="esmfold2")
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        evaluator = ESMFold2Evaluator(runner=fake_runner)

    output = {
        "jobs": [
            {
                "name": "AB",
                "structure_path": str(src_cif),
                "plddt": [80.0, 84.0, 78.0, 86.0],
                "plddt_mean": 82.0,
                "residue_plddt": [80.0, 84.0, 78.0, 86.0],
                "ptm": 0.77,
                "iptm": 0.66,
                "pae": np.full((4, 4), 2.0),
                "pde": np.full((4, 4), 1.1),
                "fold_counts": {"recycles": 3},
            }
        ]
    }
    scores = evaluator.prepare_output(output, {}, {})

    expected_cif = scoped_dir / "structures" / "step_004_AB_model.cif"
    assert scores.artifacts.structures["AB"] == expected_cif
    assert expected_cif.is_file()
    assert scoped_journal.esmfold2_fold_counts["esmfold2"]["AB"] == {"recycles": 3}

    # Explicit RuntimeContext also works outside use_runtime_context.
    ev_explicit = ESMFold2Evaluator(
        runner=fake_runner,
        runtime_context=resolve_runtime_context(explicit_ctx),
    )
    scores_explicit = ev_explicit.prepare_output(output, {}, {})
    expected_explicit_cif = explicit_dir / "structures" / "step_009_AB_model.cif"
    assert scores_explicit.artifacts.structures["AB"] == expected_explicit_cif
    assert expected_explicit_cif.is_file()


def test_evaluator_utils_helpers_honor_scoped_runtime_context(tmp_path: Path, monkeypatch):
    # Global state disagrees with scoped state on both input_factory and runtime_resources.
    global_config.input_factory.dynamic_binding_site_enabled = False
    global_config.input_factory.binding_site = None
    global_config.runtime_resources.allow_mmcif_pdb_fallback = False

    scoped_dir = tmp_path / "utils_scoped"
    params_dir = scoped_dir / "raw_model_results"
    params_dir.mkdir(parents=True)
    param_file = params_dir / "LIG.params"
    param_file.write_text("NAME LIG\n", encoding="utf-8")

    scoped_ctx = _make_context(scoped_dir, {"A": "AC"}, step=2)
    scoped_ctx.input_factory.dynamic_binding_site_enabled = True
    scoped_ctx.runtime_resources.allow_mmcif_pdb_fallback = True

    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        assert eval_utils._protenix_constraint_checkpoint_required({}) is True

        captured: list[dict] = []

        def _fake_loader(pyrosetta_mod, path_str, *, allow_mmcif_pdb_fallback, fallback_builder, extra_residue_params):
            captured.append(
                {
                    "path": path_str,
                    "allow_mmcif_pdb_fallback": allow_mmcif_pdb_fallback,
                    "extra_residue_params": list(extra_residue_params),
                }
            )
            return SimpleNamespace(path=path_str)

        monkeypatch.setattr(eval_utils, "load_pose_with_optional_mmcif_pdb_fallback", _fake_loader)
        monkeypatch.setitem(sys.modules, "pyrosetta", ModuleType("pyrosetta"))

        struct_path = scoped_dir / "ab.cif"
        struct_path.write_text("data_test\n", encoding="utf-8")
        eval_result = Scores(
            names=["AB"],
            overall=OverallScores(),
            artifacts=ScoreArtifacts(structures={"AB": struct_path}),
        )
        poses = eval_utils.ComplexPoses.construct_complex_poses(eval_result)

    assert "AB" in poses.poses
    assert len(captured) == 1
    assert captured[0]["allow_mmcif_pdb_fallback"] is True
    assert captured[0]["extra_residue_params"] == [param_file]


def test_rf3_and_opendde_wrapper_helpers_honor_scoped_runtime_context(tmp_path: Path, monkeypatch):
    from astrolabe.evaluators import rf3 as rf3_mod
    from astrolabe.evaluators.wrappers import opendde as opendde_wrapper

    scoped_dir = tmp_path / "helper_scoped"
    raw_dir = scoped_dir / "raw_model_results"
    raw_dir.mkdir(parents=True)
    conformer = raw_dir / "LIG_0001.cif"
    conformer.write_text("data_lig\n", encoding="utf-8")

    scoped_ctx = _make_context(scoped_dir, {"A": "AC"}, step=13)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        assert rf3_mod._get_current_step() == 13
        msa_path = rf3_mod._materialize_msa(
            chain_id="A",
            jobname="step_013_A",
            unpaired_msa=">q\nAC\n",
            paired_msa=None,
        )
        assert msa_path is not None
        assert Path(msa_path) == scoped_dir / "sequences" / "rf3" / "step_013_A" / "A.a3m"
        assert Path(msa_path).is_file()
        assert rf3_mod._generated_standalone_conformer_path("LIG") == conformer.resolve()
        assert opendde_wrapper._msa_dir(oligo_name="AB", entity_id=1) == (
            scoped_dir / "sequences" / "opendde_msa" / "AB" / "1"
        )


def test_af3_and_protenix_context_helpers_honor_scoped_runtime_context(tmp_path: Path, monkeypatch):
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator
    from astrolabe.evaluators.protenix import ProtenixEvaluator

    scoped_dir = tmp_path / "af3_protenix_scoped"
    scoped_dir.mkdir()
    scoped_ctx = _make_context(scoped_dir, {"A": "ACDE"}, step=6)
    scoped_ctx.current_run_state.num_tokens = {"A": 4}
    scoped_ctx.initializer_state.reference_selection = SimpleNamespace(
        config=SimpleNamespace(mode="soft_select")
    )

    _forbid_global_config(monkeypatch)

    af3_ev = object.__new__(AlphaFold3Evaluator)
    with use_runtime_context(scoped_ctx):
        ctx = af3_ev._context
        assert ctx.step == 6
        assert ctx.out_dir == scoped_dir
        assert ctx.num_tokens == {"A": 4}
        assert "A" in ctx.protomers
        assert AlphaFold3Evaluator._reference_soft_select_enabled() is True
        assert AlphaFold3Evaluator._reference_soft_select_enabled(ctx) is True
        assert ProtenixEvaluator._reference_soft_select_enabled() is True


"""Phase 3 Wave A regression tests: canonical scoped Scores construction and confidence truthfulness."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, ProteinChain, RnaChain
from astrolabe.core.protomer_config_parser import Protomer, ProtomerTypes, SegmentManager
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SCOPED_FILES = (
    "astrolabe/evaluators/alphafold3.py",
    "astrolabe/evaluators/bioemu2.py",
    "astrolabe/evaluators/chai1.py",
    "astrolabe/evaluators/dummy.py",
    "astrolabe/evaluators/esmfold.py",
    "astrolabe/evaluators/esmfold2.py",
    "astrolabe/evaluators/mol1.py",
    "astrolabe/evaluators/opendde.py",
    "astrolabe/evaluators/protenix.py",
    "astrolabe/evaluators/rf3.py",
    "astrolabe/evaluators/rhofold.py",
    "astrolabe/evaluators/rna.py",
    "astrolabe/evaluators/rosetta_crystal.py",
    "astrolabe/posthoc/hipae.py",
)

LEGACY_SCORES_KWARGS = frozenset({
    "plddt",
    "ptm",
    "iptm",
    "pae",
    "pde",
    "complex_paths",
    "complex_poses",
    "per_proto_scores",
    "per_proto_score_terms",
    "chain_pair_scores",
    "score_contributions",
})


def _load_ratchet_module():
    path = REPO_ROOT / "scripts" / "validation" / "architecture_ratchet.py"
    spec = importlib.util.spec_from_file_location("architecture_ratchet_phase3_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _clean_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _init_runtime(tmp_path: Path, protomers: dict[str, str], *, step: int = 0) -> None:
    global_config.runtime_resources.out_dir = tmp_path
    global_config.current_run_state.step = step
    global_config.design_state.segment_manager = SegmentManager()
    for name, seq in protomers.items():
        prot = Protomer(name, seq, "p")
        global_config.design_state.protomers[name] = prot


def test_ratchet_excludes_all_14_migrated_files() -> None:
    ratchet = _load_ratchet_module()
    metrics, details = ratchet.collect_metrics()
    flagged = set(details["scores_legacy_flat_ctor_files"])
    assert not (flagged & set(SCOPED_FILES)), (
        f"Migrated files still flagged as legacy flat Scores constructors: "
        f"{sorted(flagged & set(SCOPED_FILES))}"
    )
    flagged_alias = set(details["standard_scores_prod_files"])
    assert not (flagged_alias & set(SCOPED_FILES)), (
        f"Migrated files still reference deprecated scores alias: "
        f"{sorted(flagged_alias & set(SCOPED_FILES))}"
    )
    assert metrics["scores_legacy_flat_ctor_files"] == len(flagged)
    assert metrics["scores_legacy_flat_ctor_files"] <= 5


@pytest.mark.parametrize("rel_path", SCOPED_FILES)
def test_every_scores_call_in_scoped_files_is_canonical(rel_path: str) -> None:
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (
            func.id if isinstance(func, ast.Name)
            else func.attr if isinstance(func, ast.Attribute)
            else None
        )
        if name == "Scores":
            calls.append(node)
    assert calls, f"Expected at least one Scores(...) call in {rel_path}"
    for node in calls:
        assert len(node.args) == 0, f"Found positional Scores args in {rel_path}:{node.lineno}"
        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        has_splat = any(kw.arg is None for kw in node.keywords)
        assert not has_splat, f"Found untyped **kwargs splat in Scores(...) at {rel_path}:{node.lineno}"
        assert not (kw_names & LEGACY_SCORES_KWARGS), (
            f"Found legacy flat kwargs {sorted(kw_names & LEGACY_SCORES_KWARGS)} "
            f"at {rel_path}:{node.lineno}"
        )
        assert {"overall", "per_residue", "residue_pair", "artifacts"} & kw_names, (
            f"Scores(...) call at {rel_path}:{node.lineno} does not pass canonical scopes"
        )


def test_bioemu2_canonical_scores_marks_confidence_unsupported(tmp_path: Path) -> None:
    from astrolabe.evaluators.bioemu2 import BioEmu2Evaluator

    evaluator = object.__new__(BioEmu2Evaluator)
    cif = tmp_path / "representative.cif"
    cif.write_text("data_test\n", encoding="utf-8")
    inputs = {"A": CoreInput(name="A", chains=[ProteinChain(id="A", sequence="ACDE", ptms=[])], rng_seeds=[1])}

    scores = evaluator.prepare_output({"A": cif}, inputs, {})

    assert scores.names == ["A"]
    assert scores.plddt == {}
    assert scores.ptm is None and scores.iptm is None and scores.pae is None and scores.pde is None
    assert scores.complex_paths == {"A": cif}
    for metric in ("plddt", "ptm", "iptm", "pae", "pde"):
        result = scores.confidence.read(metric, "A")
        assert result.status == "unsupported"
        with pytest.raises(ValueError, match="unsupported confidence"):
            scores.confidence.values(metric, "A")


def test_dummy_evaluator_canonical_scores_omits_fake_zero_ptm_iptm(tmp_path: Path) -> None:
    from astrolabe.evaluators.dummy import DummyEvaluator

    _init_runtime(tmp_path, {"A": "ACDE"})
    inputs = {"A": CoreInput(name="A", chains=[ProteinChain(id="A", sequence="ACDE", ptms=[])], rng_seeds=[1])}

    scores = DummyEvaluator(plddt=85.0).prepare_output(inputs, inputs, {})

    assert scores.names == ["A"]
    assert scores.overall.units == {"plddt": "fraction"}
    assert scores.plddt == {"A": [pytest.approx(0.85)]}
    assert scores.confidence.mean("plddt", "A") == pytest.approx(0.85)
    assert len(scores.per_proto_scores["A"]) == 1
    assert np.allclose(scores.per_proto_scores["A"][0], np.full(4, 0.85))
    assert scores.ptm is None
    assert scores.iptm is None
    assert scores.pae is None
    assert scores.pde is None
    for metric in ("ptm", "iptm", "pae", "pde"):
        assert scores.confidence.read(metric, "A").status == "unsupported"
        with pytest.raises(ValueError, match="unsupported confidence"):
            scores.confidence.values(metric, "A")


def test_rosetta_crystal_canonical_scores_omits_fake_zero_confidence(tmp_path: Path) -> None:
    from astrolabe.evaluators.rosetta_crystal import RosettaCrystalEvaluator

    _init_runtime(tmp_path, {"A": "ACDE", "B": "FGHI"}, step=2)

    class _FakePose:
        def dump_pdb(self, path: str) -> None:
            Path(path).write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n", encoding="utf-8")

    evaluator = object.__new__(RosettaCrystalEvaluator)
    evaluator.primary_state = "bound"
    evaluator.protein_chains = ("A", "B")

    output = {
        "AB": {
            "bound": {
                "pose": _FakePose(),
                "metrics": {
                    "paired_interaction_dde": -2.5,
                    "paired_total_de": -10.5,
                    "interface_dg": -4.2,
                    "shape_complementarity": 0.72,
                    "contact_molecular_surface": 310.0,
                    "interface_hbonds": 3.0,
                    "buried_unsat_hbonds": 1.0,
                    "packstat": 0.65,
                    "interface_dsasa": 850.0,
                    "ligand_heavy_rmsd": 0.4,
                    "protein_ca_rmsd": 0.3,
                    "interaction_energy_median": -6.0,
                    "interaction_energy_std": 0.2,
                    "chosen_replicate": 0,
                },
                "replicates": [{
                    "replicate": 0,
                    "seed": 7,
                    "protein_ca_rmsd": 0.3,
                    "ligand_heavy_rmsd": 0.4,
                    "ligand_heavy_atoms": 12.0,
                    "total_score": -10.5,
                    "interaction_energy": -6.0,
                }],
                "protein_ca_pairs": 8,
                "reference_replicates": 1,
                "per_chain_interface_dg": {
                    "A": np.array([-1.0, -0.5, 0.0, 0.2]),
                    "B": np.array([-0.8, 0.1, 0.0, -0.3]),
                },
            }
        }
    }
    scores = evaluator.prepare_output(output, {}, {"step": 2})

    assert scores.names == ["AB"]
    assert scores.complex_paths["AB"].is_file()
    assert scores.plddt == {}
    assert scores.ptm is None and scores.iptm is None and scores.pae is None and scores.pde is None
    for metric in ("plddt", "ptm", "iptm", "pae", "pde"):
        assert scores.confidence.read(metric, "AB").status == "unsupported"
        with pytest.raises(ValueError, match="unsupported confidence"):
            scores.confidence.values(metric, "AB")
    assert "rosetta_interface_dg" in scores.per_proto_score_terms["A"]
    assert np.allclose(scores.per_proto_score_terms["A"]["rosetta_interface_dg"][0], [-1.0, -0.5, 0.0, 0.2])
    assert scores.rosetta_metrics["AB"]["robust_interface_dg"] == pytest.approx(-4.2)


def test_protenix_canonical_scores_and_missing_confidence_truthfulness(tmp_path: Path) -> None:
    import torch

    from astrolabe.evaluators.protenix import ProtenixEvaluator

    _init_runtime(tmp_path, {"A": "AC", "B": "DE"}, step=1)
    dump_dir = tmp_path / "protenix_raw"
    evaluator = object.__new__(ProtenixEvaluator)
    evaluator.output_dir = dump_dir
    evaluator.model_runner = SimpleNamespace(configs=SimpleNamespace(seed=42, dump_dir=str(dump_dir)))
    evaluator._reference_soft_select_enabled = lambda: False

    def _write_cif(oligo: str) -> Path:
        cif_dir = dump_dir / "step_001" / oligo / "seed_42" / "predictions"
        cif_dir.mkdir(parents=True, exist_ok=True)
        cif = cif_dir / f"{oligo}_seed_42_sample_0.cif"
        cif.write_text("data_test\n", encoding="utf-8")
        return cif

    _write_cif("AB")
    _write_cif("A")
    _write_cif("B")

    inputs = {
        "AB": CoreInput(name="AB", chains=[ProteinChain(id="A", sequence="AC", ptms=[]), ProteinChain(id="B", sequence="DE", ptms=[])], rng_seeds=[42]),
        "A": CoreInput(name="A", chains=[ProteinChain(id="A", sequence="AC", ptms=[])], rng_seeds=[42]),
        "B": CoreInput(name="B", chains=[ProteinChain(id="B", sequence="DE", ptms=[])], rng_seeds=[42]),
    }
    output = {
        # Complete sample with percent-scale atom_plddt and both ptm/iptm
        "AB": {
            "atom_to_residue": torch.tensor([0, 0, 1, 2, 3]),
            "summary_confidence": [{"ptm": 0.72, "iptm": 0.68, "chain_ptm": [0.7, 0.75]}],
            "full_data": [{
                "atom_plddt": np.array([80.0, 90.0, 70.0, 60.0, 50.0]),
                "token_pair_pae": np.full((4, 4), 2.5),
                "token_pair_pde": np.full((4, 4), 1.5),
            }],
        },
        # Monomer summary missing iptm -> must NOT fabricate 0.0
        "A": {
            "atom_to_residue": torch.tensor([0, 1]),
            "summary_confidence": [{"ptm": 0.81}],
            "full_data": [{
                "atom_plddt": np.array([0.85, 0.90]),
                "token_pair_pae": np.full((2, 2), 1.2),
                "token_pair_pde": np.full((2, 2), 0.9),
            }],
        },
        # Missing full_data -> must NOT fabricate 0.0 ptm/iptm or empty plddt
        "B": {
            "atom_to_residue": torch.tensor([0, 1]),
            "summary_confidence": [],
            "full_data": [],
        },
    }

    scores = evaluator.prepare_output(output, inputs, {})

    # AB: full canonical scopes
    assert scores.per_residue.units == {"plddt": "fraction"}
    assert np.allclose(scores.plddt["AB"][0], [0.85, 0.70, 0.60, 0.50])
    assert scores.ptm["AB"] == [pytest.approx(0.72)]
    assert scores.iptm["AB"] == [pytest.approx(0.68)]
    assert scores.residue_pair.units == {"pae": "angstrom", "pde": "angstrom"}
    assert scores.pae["AB"][0].shape == (4, 4)
    assert scores.pde["AB"][0].shape == (4, 4)
    assert "chain_ptm" in scores.chain_pair_scores["AB"]

    # A: ptm present, iptm truthfully missing (never 0.0)
    assert scores.ptm["A"] == [pytest.approx(0.81)]
    assert "A" not in (scores.iptm or {})
    assert scores.confidence.read("iptm", "A").status == "missing"

    # B: all confidence truthfully missing (never 0.0 or empty array)
    assert "B" not in scores.plddt
    assert "B" not in (scores.ptm or {})
    assert "B" not in (scores.iptm or {})
    for metric in ("plddt", "ptm", "iptm", "pae", "pde"):
        assert scores.confidence.read(metric, "B").status == "missing"


def test_esmfold_canonical_scores_and_core_predictions(tmp_path: Path) -> None:
    import torch

    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    _init_runtime(tmp_path, {"A": "AC", "B": "DE"}, step=3)

    class _FakeDaemon:
        _client = object()

        def infer_with_outputs(self, sequences):
            assert sequences == ["AC:DE"]
            return {
                "output": {
                    "chain_index": torch.tensor([[0, 0, 1, 1]]),
                    "plddt": torch.full((1, 4, 1), 80.0),
                    "mean_plddt": torch.tensor([80.0]),
                    "ptm": torch.tensor([0.73]),
                    "predicted_aligned_error": torch.full((1, 4, 4), 3.0),
                },
                "residue_plddt": None,
                "pdbs": ["ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\nEND\n"],
            }

    evaluator = ESMFoldEvaluator(model=_FakeDaemon())
    core_inputs = {
        "AB": CoreInput(
            name="AB",
            chains=[ProteinChain(id="A", sequence="AC", ptms=[]), ProteinChain(id="B", sequence="DE", ptms=[])],
            rng_seeds=[1],
        )
    }
    scores, predictions = evaluator.run_function({"AB": "AC:DE"}, core_inputs=core_inputs)

    assert scores.overall.units == {"plddt": "fraction", "ptm": "fraction"}
    assert scores.plddt["AB"][0] == pytest.approx(0.80)
    assert scores.ptm["AB"][0] == pytest.approx(0.73)
    assert scores.residue_pair.units == {"pae": "angstrom"}
    assert scores.pae["AB"][0].shape == (4, 4)
    assert scores.iptm is None and scores.pde is None
    assert scores.confidence.read("iptm", "AB").status == "unsupported"
    assert scores.confidence.read("pde", "AB").status == "unsupported"
    assert np.allclose(scores.per_proto_scores["A"][0], [0.8, 0.8])
    assert np.allclose(scores.per_proto_scores["B"][0], [0.8, 0.8])
    assert len(predictions) == 1
    assert predictions[0].state == "AB"


def test_esmfold2_canonical_scores(tmp_path: Path) -> None:
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    _init_runtime(tmp_path, {"A": "AC", "B": "DE"}, step=0)
    src_cif = tmp_path / "src.cif"
    src_cif.write_text("data_test\n", encoding="utf-8")

    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator._runtime_context = global_config.build_runtime_context()

    output = {
        "jobs": [{
            "name": "AB",
            "structure_path": str(src_cif),
            "plddt": [80.0, 84.0, 78.0, 86.0],
            "plddt_mean": 82.0,
            "residue_plddt": [80.0, 84.0, 78.0, 86.0],
            "ptm": 0.77,
            "iptm": 0.66,
            "pae": np.full((4, 4), 2.0),
            "pde": np.full((4, 4), 1.1),
            "chain_ptm": [0.75, 0.79],
        }]
    }
    scores = evaluator.prepare_output(output, {}, {})

    assert scores.overall.units == {"plddt": "fraction", "ptm": "fraction", "iptm": "fraction"}
    assert scores.plddt["AB"] == [pytest.approx(0.82)]
    assert scores.ptm["AB"] == [pytest.approx(0.77)]
    assert scores.iptm["AB"] == [pytest.approx(0.66)]
    assert scores.residue_pair.units == {"pae": "angstrom", "pde": "angstrom"}
    assert scores.pae["AB"][0].shape == (4, 4)
    assert scores.pde["AB"][0].shape == (4, 4)
    assert np.allclose(scores.per_proto_scores["A"][0], [0.80, 0.84])
    assert np.allclose(scores.per_proto_scores["B"][0], [0.78, 0.86])
    assert "chain_ptm" in scores.chain_pair_scores["AB"]


def test_chai1_canonical_scores_scales_protomer_plddt(tmp_path: Path) -> None:
    from astrolabe.evaluators.chai1 import Chai1Evaluator

    _init_runtime(tmp_path, {"A": "AC", "B": "DE"}, step=1)
    cif = tmp_path / "chai_best.cif"
    cif.write_text("data_test\n", encoding="utf-8")

    evaluator = object.__new__(Chai1Evaluator)
    inputs = {
        "AB": CoreInput(
            name="AB",
            chains=[ProteinChain(id="A", sequence="AC", ptms=[]), ProteinChain(id="B", sequence="DE", ptms=[])],
            rng_seeds=[1],
        )
    }
    ranking_item = SimpleNamespace(
        aggregate_score=0.9,
        ptm_scores=SimpleNamespace(
            complex_ptm=np.array([0.75]),
            interface_ptm=np.array([0.62]),
            per_chain_ptm=np.array([0.71, 0.78]),
            per_chain_pair_iptm=np.array([[0.71, 0.62], [0.62, 0.78]]),
        ),
        plddt_scores=SimpleNamespace(per_chain_plddt=np.array([0.85, 0.90])),
    )
    output = {
        "AB": SimpleNamespace(
            plddt=np.array([[0.80, 0.90, 0.70, 0.60]]),
            ranking_data=[ranking_item],
            pae=np.full((1, 4, 4), 2.2),
            pde=np.full((1, 4, 4), 1.4),
            cif_paths=[cif],
        )
    }

    scores = evaluator.prepare_output(output, inputs, {})

    assert scores.overall.units == {"plddt": "fraction", "ptm": "fraction", "iptm": "fraction"}
    assert scores.plddt["AB"] == [pytest.approx(0.75)]
    assert scores.ptm["AB"] == [pytest.approx(0.75)]
    assert scores.iptm["AB"] == [pytest.approx(0.62)]
    # Chai1 multiplies per_chain_plddt by 100; canonical construction must normalize back to [0, 1].
    assert np.allclose(scores.per_proto_scores["A"][0], [0.80, 0.90])
    assert np.allclose(scores.per_proto_scores["B"][0], [0.70, 0.60])
    assert scores.residue_pair.units == {"pae": "angstrom", "pde": "angstrom"}
    assert scores.pae["AB"][0].shape == (4, 4)
    assert scores.pde["AB"][0].shape == (4, 4)
    assert set(scores.chain_pair_scores["AB"]) == {"chain_ptm", "chain_pair_iptm", "chain_plddt"}


def test_opendde_canonical_scores_scales_percent_plddt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import astrolabe.evaluators.opendde as opendde_mod
    from astrolabe.evaluators.opendde import OpenDDEEvaluator

    _init_runtime(tmp_path, {"A": "ACDE"}, step=0)
    cif = tmp_path / "opendde_model.cif"
    cif.write_text("data_test\n", encoding="utf-8")

    monkeypatch.setattr(
        opendde_mod,
        "collect_opendde_outputs",
        lambda prepared, *, structures_dir, core=False: {
            "plddt": [88.0],
            "ptm": [0.79],
            "iptm": [0.64],
            "pde": [1.3],
            "per_proto_scores": {"A": [np.array([88.0, 88.0, 88.0, 88.0])]},
            "chain_pair_scores": {"chain_pair_iptm": [np.array([[0.79]])]},
            "complex_path": cif,
        },
    )

    evaluator = object.__new__(OpenDDEEvaluator)
    scores = evaluator.prepare_output({"A": SimpleNamespace()}, {}, {})

    assert scores.overall.units == {"plddt": "fraction", "ptm": "fraction", "iptm": "fraction", "pde": "angstrom"}
    assert scores.plddt["A"] == [pytest.approx(0.88)]
    assert scores.ptm["A"] == [pytest.approx(0.79)]
    assert scores.iptm["A"] == [pytest.approx(0.64)]
    assert scores.pde["A"] == [pytest.approx(1.3)]
    assert np.allclose(scores.per_proto_scores["A"][0], [0.88, 0.88, 0.88, 0.88])
    assert scores.pae is None


def test_mol1_canonical_scores_and_unsupported_pae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import astrolabe.evaluators.mol1 as mol1_mod
    from astrolabe.evaluators.mol1 import Mol1Evaluator

    _init_runtime(tmp_path, {"A": "ACDE"}, step=0)
    cif = tmp_path / "mol1_sample0.cif"
    cif.write_text("data_test\n", encoding="utf-8")

    monkeypatch.setattr(
        mol1_mod,
        "output_samples",
        lambda output_dir, job, num_samples: [(1, 0, tmp_path / "s.json", tmp_path / "f.json", cif)],
    )
    monkeypatch.setattr(
        mol1_mod,
        "collect_sample",
        lambda job, summary, full, cif_path, *, core=False: {
            "plddt": 0.91,
            "ptm": 0.84,
            "iptm": 0.55,
            "pde": 1.1,
            "per_chain": {"A": np.array([0.91, 0.90, 0.92, 0.91])},
            "chain_pairs": {"chain_pair_iptm": np.array([[0.84]])},
        },
    )

    evaluator = object.__new__(Mol1Evaluator)
    evaluator.model_runner = SimpleNamespace(settings={"num_samples": 1})
    prepared = {"A": SimpleNamespace(output_dir=tmp_path, job={"name": "step_000_A"})}

    scores = evaluator.prepare_output(prepared, {}, {})

    assert scores.overall.units == {"plddt": "fraction", "ptm": "fraction", "iptm": "fraction", "pde": "angstrom"}
    assert scores.plddt["A"] == [pytest.approx(0.91)]
    assert scores.ptm["A"] == [pytest.approx(0.84)]
    assert scores.iptm["A"] == [pytest.approx(0.55)]
    assert scores.pde["A"] == [pytest.approx(1.1)]
    assert scores.pae is None
    assert scores.confidence.read("pae", "A").status == "unsupported"
    assert np.allclose(scores.per_proto_scores["A"][0], [0.91, 0.90, 0.92, 0.91])


def test_rf3_canonical_scores_scales_bfactor_plddt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import astrolabe.evaluators.rf3 as rf3_mod
    from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator

    _init_runtime(tmp_path, {"A": "ACDE"}, step=0)
    cif = tmp_path / "rf3_native.cif"
    cif.write_text("data_test\n", encoding="utf-8")

    monkeypatch.setattr(
        rf3_mod,
        "_extract_per_residue_plddt_from_structure",
        lambda path: {
            "overall": np.array([90.0, 85.0, 80.0, 95.0]),
            "by_chain": {"A": np.array([90.0, 85.0, 80.0, 95.0])},
        },
    )

    evaluator = object.__new__(RoseTTAFold3Evaluator)
    evaluator.rf3_conf = {}
    inputs = {"A": CoreInput(name="A", chains=[ProteinChain(id="A", sequence="ACDE", ptms=[])], rng_seeds=[1])}
    response = SimpleNamespace(
        request_id="req_A",
        predicted_structure_path=cif,
        summary_confidences={"ptm": 0.74, "iptm": 0.61, "chain_ptm": [0.74]},
        summary_confidence_path=None,
    )

    scores = evaluator.prepare_output({"A": response}, inputs, {"step": 0})

    assert scores.per_residue.units == {"plddt": "fraction"}
    assert np.allclose(scores.plddt["A"][0], [0.90, 0.85, 0.80, 0.95])
    assert np.allclose(scores.per_proto_scores["A"][0], [0.90, 0.85, 0.80, 0.95])
    assert scores.ptm["A"] == [pytest.approx(0.74)]
    assert scores.iptm["A"] == [pytest.approx(0.61)]
    assert "chain_ptm" in scores.chain_pair_scores["A"]


def test_rhofold_canonical_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import astrolabe.evaluators.rhofold as rhofold_mod
    from astrolabe.evaluators.rhofold import RhoFoldEvaluator

    _init_runtime(tmp_path, {}, step=0)
    monkeypatch.setattr(rhofold_mod, "save_ss2ct", lambda ss, seq, path, threshold=0.5: Path(path).write_text("", encoding="utf-8"))

    class _FakeRunner:
        def export_pdb_file(self, *, sequence, coordinates, path, chain_id, confidence):
            Path(path).write_text("ATOM      1  P     A A   1       0.000   0.000   0.000  1.00  0.90           P\nEND\n", encoding="utf-8")

    evaluator = object.__new__(RhoFoldEvaluator)
    evaluator.output_dir = tmp_path / "rhofold_raw"
    evaluator.config = SimpleNamespace(relax_steps=0)
    evaluator.model_runner = _FakeRunner()

    inputs = {"A": CoreInput(name="A", chains=[RnaChain(id="A", sequence="ACGU", modifications=[])], rng_seeds=[1])}
    output = {
        "A": {
            "ss": torch.zeros((1, 1, 4, 4)),
            "n": torch.zeros((1, 2, 4, 4)),
            "p": torch.zeros((1, 2, 4, 4)),
            "c4_": torch.zeros((1, 2, 4, 4)),
            "plddt": (torch.tensor([[0.80, 0.85, 0.90, 0.95]]), torch.tensor([0.875])),
            "cord_tns_pred": [torch.zeros((1, 4, 3))],
        }
    }

    scores = evaluator.prepare_output(output, inputs, {"step": 0})

    assert scores.per_residue.units == {"plddt": "fraction"}
    assert np.allclose(scores.plddt["A"][0], [0.80, 0.85, 0.90, 0.95])
    assert np.allclose(scores.per_proto_scores["A"][0], [0.80, 0.85, 0.90, 0.95])
    for metric in ("ptm", "iptm", "pae", "pde"):
        assert scores.confidence.read(metric, "A").status == "unsupported"


def test_rna_evaluator_canonical_scores_with_and_without_plddt(tmp_path: Path) -> None:
    from astrolabe.evaluators.rna import RnaEvaluator

    evaluator = object.__new__(RnaEvaluator)
    evaluator.backend = "zfold"
    evaluator.model_runner = SimpleNamespace(metadata={"backend": "zfold"})

    out_with = tmp_path / "with_plddt"
    out_without = tmp_path / "without_plddt"
    out_with.mkdir()
    out_without.mkdir()
    pdb1 = out_with / "model.pdb"
    pdb2 = out_without / "model.pdb"
    pdb1.write_text("END\n", encoding="utf-8")
    pdb2.write_text("END\n", encoding="utf-8")

    inputs = {
        "A": CoreInput(name="A", chains=[RnaChain(id="A", sequence="ACGU", modifications=[])], rng_seeds=[1]),
        "B": CoreInput(name="B", chains=[RnaChain(id="B", sequence="GGCC", modifications=[])], rng_seeds=[1]),
    }
    output = {
        "A": {
            "request": {"output_dir": str(out_with), "sequence": "ACGU"},
            "prediction": {"structure_path": str(pdb1), "plddt": [80.0, 85.0, 90.0, 95.0]},
        },
        "B": {
            "request": {"output_dir": str(out_without), "sequence": "GGCC"},
            "prediction": {"structure_path": str(pdb2)},
        },
    }

    scores = evaluator.prepare_output(output, inputs)

    assert np.allclose(scores.plddt["A"][0], [0.80, 0.85, 0.90, 0.95])
    assert np.allclose(scores.per_proto_scores["A"][0], [0.80, 0.85, 0.90, 0.95])
    assert "B" not in scores.plddt
    assert scores.confidence.read("plddt", "B").status == "unsupported"
    for name in ("A", "B"):
        for metric in ("ptm", "iptm", "pae", "pde"):
            assert scores.confidence.read(metric, name).status == "unsupported"


def test_alphafold3_canonical_scores_and_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import astrolabe.evaluators.alphafold3 as af3_mod
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

    _init_runtime(tmp_path, {"A": "AC", "B": "DE"}, step=0)
    raw_dir = tmp_path / "af3_raw"
    raw_dir.mkdir()

    fake_scores = {
        "per_res_scores": {
            "per_res_plddt": [[80.0, 90.0, 70.0, 60.0]],
            "per_chain_plddt": [{"A": [80.0, 90.0], "B": [70.0, 60.0]}],
        },
        "per_str_scores": {
            "ptm": [0.76],
            "iptm": [0.63],
            "predicted_distance_error": [1.8],
        },
        "inter_o_cross_scores": {
            "pae_xchain": [np.array([4.0, 4.5])],
        },
        "chain_pair_scores": {
            "chain_ptm": [np.array([0.75, 0.77])],
            "chain_pair_iptm": [np.array([[0.75, 0.63], [0.63, 0.77]])],
        },
    }

    def _fake_write_outputs(*, all_inference_results, output_dir, job_name, save_all_samples=False):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cif = out_dir / f"{job_name}_model.cif"
        cif.write_text("data_af3\n", encoding="utf-8")
        return SimpleNamespace(samples={(1, 0): cif}, selected=(1, 0))

    monkeypatch.setattr(af3_mod, "get_af3_scores", lambda results: fake_scores)
    monkeypatch.setattr(af3_mod, "write_outputs", _fake_write_outputs)

    evaluator = object.__new__(AlphaFold3Evaluator)
    evaluator.output_dir = raw_dir
    evaluator.save_all_samples = False
    evaluator._request_context = SimpleNamespace(
        out_dir=tmp_path,
        step=0,
        protomers=global_config.design_state.protomers,
        num_tokens={"AB": 4},
        pre_eval_hooks=[],
    )
    evaluator._pre_eval_hook_reports = {}
    evaluator._core_evaluation = False
    evaluator._reference_soft_select_enabled = lambda ctx=None: True
    evaluator.query_residue_index_jumps = None

    inputs = {
        "AB": SimpleNamespace(
            name="AB",
            chains=[
                af3_mod.ProteinChain(id="A", sequence="AC", ptms=[]),
                af3_mod.ProteinChain(id="B", sequence="DE", ptms=[]),
            ],
            rng_seeds=[1],
        )
    }
    single_sample = SimpleNamespace(metadata={"ranking_score": 0.8})
    outputs = {
        "AB": [
            SimpleNamespace(
                seed=1,
                inference_results=[single_sample],
                full_fold_input=inputs["AB"],
                embeddings=None,
            )
        ]
    }

    scores = evaluator.prepare_output(outputs, inputs, {})

    assert scores.per_residue.units == {"plddt": "fraction"}
    assert np.allclose(scores.plddt["AB"][0], [0.80, 0.90, 0.70, 0.60])
    assert np.allclose(scores.per_proto_scores["A"][0], [0.80, 0.90])
    assert np.allclose(scores.per_proto_scores["B"][0], [0.70, 0.60])
    assert scores.overall.units == {"ptm": "fraction", "iptm": "fraction", "pde": "angstrom", "pae": "angstrom"}
    assert scores.ptm["AB"] == [pytest.approx(0.76)]
    assert scores.iptm["AB"] == [pytest.approx(0.63)]
    assert scores.pde["AB"] == [pytest.approx(1.8)]
    assert np.allclose(scores.pae["AB"][0], [4.0, 4.5])
    assert scores.candidate_scores is not None and len(scores.candidate_scores) == 1
    assert np.allclose(scores.candidate_scores[0].plddt["AB"][0], [0.80, 0.90, 0.70, 0.60])


def test_posthoc_hipae_selection_scores_canonical_scope(tmp_path: Path) -> None:
    from astrolabe.evaluators.evidence import PublishedPAEFile
    from astrolabe.posthoc.hipae import _selection_scores

    cif = tmp_path / "pair.cif"
    cif.write_text("data_pair\n", encoding="utf-8")
    matrix = np.array([[0.5, 4.0], [3.5, 0.4]], dtype=float)
    prediction = SimpleNamespace(
        matrix=matrix,
        positions=[("A", 1), ("B", 1)],
        coordinate_source=PublishedPAEFile.read(cif),
    )
    row = {
        "id": "cand1",
        "cif": str(cif),
        "chains": [{"id": "A", "sequence": "A"}, {"id": "B", "sequence": "G"}],
    }

    scores = _selection_scores(
        prediction, row, "AB", round_number=1, arm="hipae", parent_task=None,
    )

    assert scores.plddt == {}
    assert scores.residue_pair.units == {"pae": "angstrom"}
    assert np.allclose(scores.pae["AB"][0], matrix)
    assert scores.complex_paths == {"AB": cif}
    assert scores.evaluation_records is not None and len(scores.evaluation_records) == 1
    assert scores.evaluation_records[0].pae_publication is not None

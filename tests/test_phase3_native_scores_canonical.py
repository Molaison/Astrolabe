"""Phase 3A regression tests: canonical scoped Scores in native design owners and v1/v2/v3 envelope compatibility."""

from __future__ import annotations

import ast
from dataclasses import fields, is_dataclass, replace
import importlib.util
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.configured_frozen_af3 import _legacy_projection
from astrolabe.design.configured_refinement import snapshot_score_context
from astrolabe.design.native_confidence_prediction import (
    ConfidenceSample,
    ConfidenceState,
    MatrixFreePredictionRaw,
)
from astrolabe.design.native_core_prediction import CoreAttachment
from astrolabe.design.native_scores import (
    NATIVE_SCORES_ENVELOPE_CODEC,
    NATIVE_SCORES_FIELD_CODEC,
    NATIVE_SCORES_REFERENCE_CODECS,
    NATIVE_STRUCTURE_BYTES_CODEC,
    NativeScoreField,
    _SCOPED_FIELD,
    _encode_value,
    restore_scores,
    snapshot_scores,
)
from astrolabe.design.store import DataStore
from astrolabe.design.types import key_for
from astrolabe.evaluators.contract import (
    Axis,
    CoordinateLabel,
    CoreEvaluation,
    Metric,
    SampleKey,
    SamplePrediction,
    StatePrediction,
)
from astrolabe.evaluators.evidence import DerivedStructure, StructureCoordinate
from astrolabe.evaluators.scores import (
    LEGACY_SCORE_FIELDS,
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifact,
    ScoreArtifacts,
    ScoreObservation,
    ScoreOrigin,
    Scores,
    SourceStructure,
)
from astrolabe.evaluators.score_contributions import ScoreContribution


REPO_ROOT = Path(__file__).resolve().parents[1]

PHASE3A_FILES = (
    "astrolabe/design/configured_frozen_af3.py",
    "astrolabe/design/configured_refinement.py",
    "astrolabe/design/native_scores.py",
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
    spec = importlib.util.spec_from_file_location("architecture_ratchet_phase3a_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_exact(actual, expected) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif is_dataclass(expected):
        for member in fields(expected):
            _assert_exact(getattr(actual, member.name), getattr(expected, member.name))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_exact(left, right)
    elif isinstance(expected, (float, np.floating)) and np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert actual == expected


@pytest.fixture(autouse=True)
def _clean_global_config():
    global_config.reset()
    yield
    global_config.reset()


def test_ratchet_reports_zero_legacy_flat_scores_ctor_files() -> None:
    ratchet = _load_ratchet_module()
    metrics, details = ratchet.collect_metrics()
    assert details["scores_legacy_flat_ctor_files"] == []
    assert metrics["scores_legacy_flat_ctor_files"] == 0
    assert details["standard_scores_prod_files"] == []
    assert metrics["standard_scores_prod_files"] == 0


@pytest.mark.parametrize("rel_path", PHASE3A_FILES)
def test_every_scores_call_in_phase3a_files_is_canonical(rel_path: str) -> None:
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
        assert len(node.args) == 0, f"Positional Scores args in {rel_path}:{node.lineno}"
        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        has_splat = any(kw.arg is None for kw in node.keywords)
        assert not has_splat, f"Unchecked **kwargs splat in Scores(...) at {rel_path}:{node.lineno}"
        assert not (kw_names & LEGACY_SCORES_KWARGS), (
            f"Legacy flat Scores kwargs {sorted(kw_names & LEGACY_SCORES_KWARGS)} "
            f"in {rel_path}:{node.lineno}"
        )
        assert {"overall", "per_residue", "residue_pair", "artifacts"} <= kw_names, (
            f"Scores(...) in {rel_path}:{node.lineno} must pass canonical scopes explicitly"
        )


def test_snapshot_score_context_uses_canonical_scores_and_round_trips(tmp_path: Path) -> None:
    data = DataStore(tmp_path / "blobs")
    runtime_config = {
        "state_conflict_diagnostics": OmegaConf.create({"enabled": True, "terms": ["plddt"]}),
        "threshold": 0.0,
        "optional": None,
        "tuple_val": (1, "two", 0.0),
    }
    blob = snapshot_score_context(runtime_config, data)
    cold = DataStore(tmp_path / "blobs")
    for codec in NATIVE_SCORES_REFERENCE_CODECS:
        cold.register(codec)
    restored = restore_scores(blob, cold, tmp_path / "restored")

    assert restored.names == []
    assert restored.overall.metrics == {}
    assert restored.per_residue.metrics == {}
    assert restored.residue_pair.metrics == {}
    assert restored.complex_paths == {}
    assert restored.configured_runtime_config == {
        "state_conflict_diagnostics": {"enabled": True, "terms": ["plddt"]},
        "threshold": 0.0,
        "optional": None,
        "tuple_val": (1, "two", 0.0),
    }


def test_configured_frozen_af3_legacy_projection_emits_canonical_scores(tmp_path: Path) -> None:
    global_config.design_state.segment_manager = SegmentManager()
    global_config.design_state.protomers["A"] = Protomer("A", "AC", "p")
    global_config.current_run_state.num_tokens = {"A": 2}

    data = DataStore(tmp_path / "blobs")
    cif_bytes = b"data_model\n# selected frozen AF3 sample\n"
    cif_blob = data.put(cif_bytes, NATIVE_STRUCTURE_BYTES_CODEC)
    folds = {"A": Input(name="A", chains=(ProteinChain(id="A", sequence="AC", ptms=()),), rng_seeds=(7,))}
    atom_axis = Axis(
        "atom",
        (
            CoordinateLabel("A", 1, "N"),
            CoordinateLabel("A", 1, "CA"),
            CoordinateLabel("A", 2, "CA"),
        ),
    )
    sample_key_0 = SampleKey("sample-0", seed=7)
    sample_key_1 = SampleKey("sample-1", seed=7)
    sample_key_other_seed = SampleKey("sample-0", seed=9)
    prediction = StatePrediction(
        state="A",
        samples=(
            SamplePrediction(
                key=sample_key_0,
                metrics=(
                    Metric("atom_plddt", np.asarray([0.0, 0.0, 80.0], dtype=np.float64), "percent", (atom_axis,)),
                    Metric("ptm", 0.0, "fraction", ()),
                    Metric("iptm", 0.5, "fraction", ()),
                ),
            ),
            SamplePrediction(
                key=sample_key_1,
                metrics=(
                    Metric("atom_plddt", np.asarray([60.0, 60.0, 100.0], dtype=np.float64), "percent", (atom_axis,)),
                    Metric("ptm", 0.75, "fraction", ()),
                    Metric("iptm", 0.0, "fraction", ()),
                ),
            ),
            SamplePrediction(
                key=sample_key_other_seed,
                metrics=(
                    Metric("atom_plddt", np.asarray([10.0, 10.0, 10.0], dtype=np.float64), "percent", (atom_axis,)),
                    Metric("ptm", 0.1, "fraction", ()),
                    Metric("iptm", 0.1, "fraction", ()),
                ),
            ),
        ),
        selected=sample_key_0,
    )
    core = CoreEvaluation(
        request_id="req-1",
        scores=Scores(
            names=["A"],
            overall=OverallScores(),
            per_residue=PerResidueScores(),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(),
        ),
        predictions=(prediction,),
        condition_receipts=(),
    )
    raw = MatrixFreePredictionRaw(
        request_id="req-1",
        folding=cif_blob,
        runtime_config=cif_blob,
        plan_version="test/v1",
        plan_identity=key_for("test"),
        states=(
            ConfidenceState(
                state="A",
                selected=sample_key_0,
                samples=(
                    ConfidenceSample(
                        key=sample_key_0,
                        coordinates=CoreAttachment(Path("seed-7_sample-0.cif"), cif_blob),
                        domains={},
                        coverage=(),
                    ),
                ),
                conditions=(),
            ),
        ),
    )

    scores = _legacy_projection(core, raw, folds, tmp_path / "out", data, sync_files=False)

    assert scores.names == ["A"]
    assert scores.overall.units == {"ptm": "fraction", "iptm": "fraction"}
    assert scores.overall.metrics == {"ptm": {"A": [0.0, 0.75]}, "iptm": {"A": [0.5, 0.0]}}
    assert scores.per_residue.units == {"plddt": "fraction"}
    assert len(scores.per_residue.metrics["plddt"]["A"]) == 2
    np.testing.assert_allclose(scores.per_residue.metrics["plddt"]["A"][0], [0.0, 0.8])
    np.testing.assert_allclose(scores.per_residue.metrics["plddt"]["A"][1], [0.6, 1.0])
    assert scores.per_residue.protomer_plddt is not None
    np.testing.assert_allclose(scores.per_residue.protomer_plddt["A"][0], [0.3, 0.9])
    assert scores.residue_pair.metrics == {}
    assert scores.pae is None
    assert scores.pde is None
    assert scores.complex_paths["A"].read_bytes() == cif_bytes
    assert scores.confidence.values("ptm", "A") == [pytest.approx(0.0), pytest.approx(0.75)]
    assert scores.confidence.values("iptm", "A") == [pytest.approx(0.5), pytest.approx(0.0)]
    assert scores.confidence.read("pae", "A").status == "missing"
    assert scores.confidence.read("pde", "A").status == "missing"

    blob = snapshot_scores(scores, data, retain_legacy_projection=False)
    restored = restore_scores(blob, data, tmp_path / "restored", sync_files=False)
    assert restored.overall.metrics == scores.overall.metrics
    assert restored.overall.units == scores.overall.units
    np.testing.assert_allclose(restored.per_residue.metrics["plddt"]["A"], scores.per_residue.metrics["plddt"]["A"])
    np.testing.assert_allclose(restored.per_residue.protomer_plddt["A"], scores.per_residue.protomer_plddt["A"])
    assert restored.pae is None
    assert restored.pde is None
    assert restored.complex_paths["A"].read_bytes() == cif_bytes


def test_restore_legacy_unscoped_v2_envelope_preserves_exact_semantics(tmp_path: Path) -> None:
    src_a = tmp_path / "a.cif"
    src_b = tmp_path / "b.cif"
    src_a.write_bytes(b"data_a\n")
    src_b.write_bytes(b"data_b\n")

    nested = Scores(
        names=["A"],
        overall=OverallScores(
            metrics={"ptm": {"A": [0.0]}, "iptm": None},
            units={"ptm": "fraction"},
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": {"A": [np.asarray([0.0, 25.0], dtype=np.float64)]}},
            units={"plddt": "fraction"},
        ),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(structures={"A": src_a}),
    )
    scores = Scores(
        names=["A", "AB"],
        overall=OverallScores(
            metrics={
                "plddt": {"A": [0.0]},
                "ptm": {"A": [0.0], "AB": [0.85]},
                "iptm": {},
                "pae": {"A": [0.0]},
                "pde": None,
            },
            units={"plddt": "fraction", "ptm": "fraction", "pae": "angstrom"},
            chain_pair_metrics={"AB": {"chain_pair_iptm": [np.asarray([[0.9, 0.4], [0.4, 0.9]], dtype=np.float32)]}},
            contributions=[ScoreContribution(source="eval", metric_name="bonus", value=0.0)],
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": {"AB": [np.asarray([0.25, 25.0], dtype=np.float64)]}},
            units={"plddt": "fraction"},
            protomer_plddt={"A": [np.asarray([0.5, 0.75], dtype=np.float32)]},
            protomer_metrics={"A": {"plddt": [np.asarray([0.5, 0.75], dtype=np.float32)]}},
        ),
        residue_pair=ResiduePairScores(
            metrics={"pae": {"AB": [np.asarray([[0.0, 1.5], [1.5, 0.0]], dtype=np.float32)]}, "pde": None},
            units={"pae": "angstrom"},
        ),
        artifacts=ScoreArtifacts(structures={"A": src_a, "AB": src_b}, poses={}),
        candidate_scores=[nested],
        post_eval_hook_reports={"AB": {"ran": True, "delta": 0.0, "missing": None}},
    )
    scores.custom_meta = {"zero": 0.0, "missing": None, "empty": {}}

    data = DataStore(tmp_path / "blobs")
    v2_blob = snapshot_scores(scores, data, retain_legacy_projection=True)
    v2_env = data.get(v2_blob, NATIVE_SCORES_ENVELOPE_CODEC)
    assert tuple(row.name for row in v2_env.fields[: len(LEGACY_SCORE_FIELDS)]) == LEGACY_SCORE_FIELDS

    # Strip scoped_score_contract to simulate an historical pre-scoped v2 envelope on disk.
    unscoped_env = replace(
        v2_env,
        fields=tuple(row for row in v2_env.fields if row.name != _SCOPED_FIELD),
    )
    unscoped_blob = data.put(unscoped_env, NATIVE_SCORES_ENVELOPE_CODEC)
    restored = restore_scores(unscoped_blob, data, tmp_path / "restored-legacy", sync_files=False)

    assert restored.names == ["A", "AB"]
    # Publication IDs stay unknown (None) rather than acquiring a fresh UUID.
    assert restored.origins == {"A": ScoreOrigin(), "AB": ScoreOrigin()}
    assert all(origin.publication_id is None for origin in restored.origins.values())
    assert restored.artifacts.origins == {"A": ScoreOrigin(), "AB": ScoreOrigin()}
    assert restored.availability == {}

    # Scalar vs 1D pLDDT and scalar vs 2D PAE split into the canonical scopes without rescaling.
    assert restored.overall.metrics["plddt"] == {"A": [0.0]}
    np.testing.assert_array_equal(restored.per_residue.metrics["plddt"]["AB"][0], np.asarray([0.25, 25.0]))
    assert restored.overall.metrics["ptm"] == {"A": [0.0], "AB": [0.85]}
    assert restored.overall.metrics["iptm"] == {}
    assert restored.iptm == {}
    assert restored.overall.metrics["pae"] == {"A": [0.0]}
    np.testing.assert_array_equal(
        restored.residue_pair.metrics["pae"]["AB"][0],
        np.asarray([[0.0, 1.5], [1.5, 0.0]], dtype=np.float32),
    )
    assert restored.overall.metrics["pde"] is None
    assert restored.residue_pair.metrics["pde"] is None
    assert restored.pde is None
    assert restored.overall.units == {"plddt": "fraction", "ptm": "fraction", "pae": "angstrom"}
    assert restored.per_residue.units == {"plddt": "fraction"}
    assert restored.residue_pair.units == {"pae": "angstrom"}
    assert restored.overall.contributions == [ScoreContribution(source="eval", metric_name="bonus", value=0.0)]
    np.testing.assert_array_equal(
        restored.overall.chain_pair_metrics["AB"]["chain_pair_iptm"][0],
        np.asarray([[0.9, 0.4], [0.4, 0.9]], dtype=np.float32),
    )
    np.testing.assert_array_equal(restored.per_residue.protomer_plddt["A"][0], np.asarray([0.5, 0.75], dtype=np.float32))
    np.testing.assert_array_equal(
        restored.per_residue.protomer_metrics["A"]["plddt"][0],
        np.asarray([0.5, 0.75], dtype=np.float32),
    )
    assert restored.complex_paths["A"].read_bytes() == b"data_a\n"
    assert restored.complex_paths["AB"].read_bytes() == b"data_b\n"
    assert restored.complex_poses == {}
    assert restored.post_eval_hook_reports == {"AB": {"ran": True, "delta": 0.0, "missing": None}}
    assert restored.custom_meta == {"zero": 0.0, "missing": None, "empty": {}}
    assert restored.candidate_scores is not None and len(restored.candidate_scores) == 1
    np.testing.assert_array_equal(restored.candidate_scores[0].plddt["A"][0], np.asarray([0.0, 25.0]))
    assert restored.candidate_scores[0].ptm == {"A": [0.0]}
    assert restored.candidate_scores[0].iptm is None


def test_restore_scoped_v1_v2_and_compact_v3_envelopes(tmp_path: Path) -> None:
    src = tmp_path / "model.cif"
    src.write_bytes(b"data_model\n")
    derived = tmp_path / "relaxed.cif"
    derived.write_bytes(b"data_relaxed\n")

    origin = ScoreOrigin("af3", "req-v", "native prediction", "pub-v")
    sample = SampleKey("diffusion:0", 11)
    artifact = ScoreArtifact("A", src, "af3", "req-v", sample)
    axis = Axis("residue", (CoordinateLabel("A", 1), CoordinateLabel("A", 2)))
    pae_mat = np.asarray([[0.0, 2.5], [2.5, 0.0]], dtype=np.float32)
    pde_mat = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    pae_obs = ScoreObservation(
        Metric("pae", pae_mat, "angstrom", (axis, axis), definition="native pae"),
        "A", "assembly", "af3", "req-v", sample,
        artifact=artifact, producer_kind="evaluator", candidate_id="cand-1",
        availability="present", input_origins=(origin,),
    )
    pde_obs = ScoreObservation(
        Metric("pde", pde_mat, "angstrom", (axis, axis), definition="native pde"),
        "A", "assembly", "af3", "req-v", sample,
        artifact=artifact, producer_kind="evaluator", candidate_id="cand-1",
        availability="present", input_origins=(origin,),
    )
    scores = Scores(
        names=["A"],
        overall=OverallScores(
            metrics={"ptm": {"A": [0.0]}, "iptm": None},
            units={"ptm": "fraction"},
            origins={"ptm": {"A": origin}},
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": {"A": [np.asarray([0.0, 0.9], dtype=np.float32)]}},
            units={"plddt": "fraction"},
            axes={"plddt": {"A": (axis,)}},
            origins={"plddt": {"A": origin}},
        ),
        residue_pair=ResiduePairScores(
            metrics={"pae": {"A": [pae_mat]}, "pde": {"A": [pde_mat]}},
            units={"pae": "angstrom", "pde": "angstrom"},
            axes={"pae": {"A": (axis, axis)}, "pde": {"A": (axis, axis)}},
            origins={"pae": {"A": origin}, "pde": {"A": origin}},
            native=(pae_obs, pde_obs),
        ),
        origins={"A": origin},
        availability={("iptm", "A"): "unsupported"},
        artifacts=ScoreArtifacts(
            structures={"A": src},
            poses={},
            samples=(artifact,),
            selected_predictions={"A": ("af3", "req-v", sample)},
            origins={"A": origin},
            sources=(SourceStructure(artifact, StructureCoordinate.read(src), "generated"),),
        ),
        derived_structures=[DerivedStructure(src, derived, "relax", assembly="A")],
    )

    data = DataStore(tmp_path / "blobs")

    # 1. scoped-v2 inside v2 envelope
    v2_blob = snapshot_scores(scores, data, retain_legacy_projection=True)
    v2_restored = restore_scores(v2_blob, data, tmp_path / "unused-v2", preserve_paths=True)
    _assert_exact(vars(v2_restored), vars(scores))

    # 2. Historical scoped-v1 payload inside v2 envelope (no structure_origins/structure_sources)
    v2_env = data.get(v2_blob, NATIVE_SCORES_ENVELOPE_CODEC)
    scoped_v1_payload = {
        "schema": "astrolabe.scores/scoped-v1",
        "overall": scores.overall,
        "per_residue": scores.per_residue,
        "residue_pair": scores.residue_pair,
        "origins": scores.origins,
        "availability": tuple((m, s, st) for (m, s), st in scores.availability.items()),
        "sample_artifacts": scores.artifacts.samples,
        "selected_predictions": scores.artifacts.selected_predictions,
    }
    encoded_v1 = _encode_value(scoped_v1_payload, data, set())
    v1_field_blob = data.put(encoded_v1, NATIVE_SCORES_FIELD_CODEC)
    v1_env = replace(
        v2_env,
        fields=tuple(
            NativeScoreField(row.name, v1_field_blob) if row.name == _SCOPED_FIELD else row
            for row in v2_env.fields
        ),
    )
    v1_blob = data.put(v1_env, NATIVE_SCORES_ENVELOPE_CODEC)
    v1_restored = restore_scores(v1_blob, data, tmp_path / "unused-v1", preserve_paths=True)
    assert v1_restored.overall.metrics == scores.overall.metrics
    assert v1_restored.availability == {("iptm", "A"): "unsupported"}
    assert v1_restored.origins == {"A": origin}
    assert v1_restored.artifacts.origins == {}
    assert v1_restored.artifacts.sources == ()
    assert v1_restored.artifacts.selected_predictions == {"A": ("af3", "req-v", sample)}

    # 3. Compact v3 envelope with pair-matrix filtering
    v3_blob = snapshot_scores(
        scores,
        data,
        retain_legacy_projection=False,
        retain_pair_matrices=False,
        required_pair_metrics=("pae",),
    )
    v3_env = data.get(v3_blob, NATIVE_SCORES_ENVELOPE_CODEC)
    assert v3_env.schema == "astrolabe.design.native-scores-envelope/v3"
    v3_restored = restore_scores(v3_blob, data, tmp_path / "unused-v3", preserve_paths=True)
    assert set(v3_restored.residue_pair.metrics) == {"pae"}
    assert tuple(obs.metric.name for obs in v3_restored.residue_pair.native) == ("pae",)
    assert v3_restored.pde is None
    assert v3_restored.overall.metrics["ptm"] == {"A": [0.0]}
    assert v3_restored.overall.metrics["iptm"] is None
    assert v3_restored.availability == {("iptm", "A"): "unsupported"}
    assert v3_restored.derived_structures == scores.derived_structures
    # Original Scores was not mutated by pair filtering.
    assert set(scores.residue_pair.metrics) == {"pae", "pde"}


def test_restore_legacy_unscoped_rejects_mixed_metric_ranks(tmp_path: Path) -> None:
    data = DataStore(tmp_path / "blobs")
    scores = Scores(
        names=["A"],
        overall=OverallScores(),
        per_residue=PerResidueScores(
            metrics={"plddt": {"A": [np.asarray([0.5, 0.6], dtype=np.float32)]}},
            units={"plddt": "fraction"},
        ),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(),
    )
    v2_blob = snapshot_scores(scores, data, retain_legacy_projection=True)
    v2_env = data.get(v2_blob, NATIVE_SCORES_ENVELOPE_CODEC)
    bad_plddt = _encode_value({"A": [0.5, np.asarray([0.5, 0.6], dtype=np.float32)]}, data, set())
    bad_plddt_blob = data.put(bad_plddt, NATIVE_SCORES_FIELD_CODEC)
    bad_env = replace(
        v2_env,
        fields=tuple(
            NativeScoreField(row.name, bad_plddt_blob) if row.name == "plddt" else row
            for row in v2_env.fields
            if row.name != _SCOPED_FIELD
        ),
    )
    bad_blob = data.put(bad_env, NATIVE_SCORES_ENVELOPE_CODEC)
    with pytest.raises(ValueError, match="mixed or invalid score ranks"):
        restore_scores(bad_blob, data, tmp_path / "bad", sync_files=False)


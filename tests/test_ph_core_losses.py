from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.evaluators.utils import StandardScores
from astrolabe.core import global_config
from astrolabe.losses import ph_core


class _FakePose:
    def __init__(self, content: str, apo_path: Path):
        self.content = content
        self.apo_path = apo_path


class _FakeBackend:
    def __init__(self, gap=2.0):
        self.gap = gap
        self.calls = []

    def score_states(self, **kwargs):
        self.calls.append(dict(kwargs))
        return {
            "gap": self.gap,
            "neutral_energy": -3.0,
            "protonated_energy": -1.0,
            "center_states": {str(index): "C" for index in kwargs["histidine_positions"]},
        }


@pytest.fixture
def runtime_context(monkeypatch):
    state = global_config.RuntimeState()
    monkeypatch.setattr(global_config, "_current_state", state)
    state.init_const("stage_manager", SimpleNamespace(current_stage="test"))
    state.init_const("protomers", {})
    state.set_variable("step", 1)
    return global_config.build_runtime_context(state)


@pytest.fixture(autouse=True)
def _clear_ph_core_caches():
    ph_core._clear_network_cache()
    ph_core._release_cached.cache_clear()
    yield
    ph_core._clear_network_cache()
    ph_core._release_cached.cache_clear()


def _eval_result(
    tmp_path: Path,
    content: str = "complex-v1",
    filename: str = "prediction.cif",
):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    result = StandardScores(names=["AB"], plddt={}, complex_paths={"AB": path})
    return result, path


def _fake_evidence(pose: _FakePose, *, centers, quality, unpaired=0, status="network"):
    selected = None
    edges = []
    if status == "network":
        edges = [
            {
                "histidine_residue": centers[0],
                "partner_residue": centers[1] if len(centers) > 1 else 3,
                "partner_type": "HIS" if len(centers) > 1 else "ARG",
                "histidine_ring_atom": "ND1",
                "partner_heavy_atom": "ND1" if len(centers) > 1 else "NH1",
                "energy": -0.7,
                "mean_atomic_depth": 3.0,
                "energy_quality": 1.0,
                "depth_quality": 0.75,
                "quality": quality,
                "histidine_original_index": centers[0] + 10,
                "partner_original_index": (centers[1] if len(centers) > 1 else 3) + 10,
            }
        ]
        selected = {
            "quality": quality,
            "n_centers": len(centers),
            "histidine_positions": list(centers),
            "histidine_original_indices": [index + 10 for index in centers],
            "min_energy": -0.7,
            "edges": edges,
        }
    return {
        "schema": "ph_core_network_v1",
        "source_path": str(pose.content),
        "source_sha256": pose.content,
        "normalized_apo_path": str(pose.apo_path),
        "binder_chain": "A",
        "binder_sequence": "AHHAARG",
        "binder_length": 7,
        "histidine_positions_apo": list(centers),
        "histidine_positions_zero_based": [index - 1 for index in centers],
        "original_residue_mapping": [
            {
                "apo_index": index,
                "original_pose_index": index + 10,
                "original_chain": "D",
                "original_number": index + 10,
                "original_insertion_code": "",
            }
            for index in range(1, 8)
        ],
        "parameters": {},
        "neutral_histidine_protocol": "test",
        "status": status,
        "neutral": float(quality) if status == "network" else 0.0,
        "unpaired": unpaired,
        "selected_component": selected,
        "all_components": [selected] if selected else [],
        "unpaired_histidines": [],
        "edge_count": len(edges),
    }


def _patch_fake_network(monkeypatch, tmp_path: Path, builder):
    monkeypatch.setattr(
        ph_core,
        "_load_pose",
        lambda path: _FakePose(
            Path(path).read_text(encoding="utf-8"),
            tmp_path
            / (
                "normalized-apo-"
                + Path(path).read_text(encoding="utf-8").replace("/", "_")
                + ".pdb"
            ),
        ),
    )
    monkeypatch.setattr(ph_core, "_build_network_evidence", builder)


def test_metrics_share_network_and_release_cache(monkeypatch, tmp_path):
    result, _path = _eval_result(tmp_path)
    build_calls = []

    def builder(pose, **_kwargs):
        build_calls.append(pose.content)
        return _fake_evidence(pose, centers=[2, 5], quality=0.8, unpaired=1)

    backend = _FakeBackend(gap=1.5)
    _patch_fake_network(monkeypatch, tmp_path, builder)
    monkeypatch.setattr(
        ph_core,
        "_get_shared_proton_runner",
        lambda **_kwargs: backend,
    )

    assert ph_core.ph_core_network(result, "A", metric="neutral")["AB"] == pytest.approx(0.8)
    assert ph_core.ph_core_network(result, "A", metric="unpaired")["AB"] == 1.0
    first = ph_core.ph_core_network(result, "A", metric="release")["AB"]
    second = ph_core.ph_core_network(result, "A", metric="release")["AB"]

    assert first == pytest.approx(second)
    assert len(build_calls) == 1
    assert len(backend.calls) == 1


def test_content_change_recomputes_network_and_migrates_centres(monkeypatch, tmp_path):
    result, path = _eval_result(tmp_path, "complex-v1")
    observed = []

    def builder(pose, **_kwargs):
        observed.append(pose.content)
        centers = [2, 5] if pose.content == "complex-v1" else [4]
        return _fake_evidence(
            pose,
            centers=centers,
            quality=0.8 if len(centers) == 2 else 0.6,
        )

    backend = _FakeBackend()
    _patch_fake_network(monkeypatch, tmp_path, builder)
    monkeypatch.setattr(
        ph_core,
        "_get_shared_proton_runner",
        lambda **_kwargs: backend,
    )
    ph_core.ph_core_network(result, "A", metric="release")
    path.write_text("complex-v2", encoding="utf-8")
    ph_core.ph_core_network(result, "A", metric="release")

    assert observed == ["complex-v1", "complex-v2"]
    assert backend.calls[0]["histidine_positions"] == [1, 4]
    assert backend.calls[1]["histidine_positions"] == [3]


def test_arg_lys_bridge_joins_histidines_into_one_component():
    edges = [
        {
            "histidine_residue": 2,
            "partner_residue": 8,
            "energy": -0.8,
            "quality": 0.8,
        },
        {
            "histidine_residue": 5,
            "partner_residue": 8,
            "energy": -0.6,
            "quality": 0.6,
        },
    ]

    components = ph_core._component_candidates(None, {2, 5}, edges)

    assert len(components) == 1
    assert components[0]["histidine_positions"] == [2, 5]
    assert components[0]["partner_positions"] == [8]
    assert components[0]["component_positions"] == [2, 5, 8]
    assert components[0]["n_centers"] == 2
    assert components[0]["quality"] == pytest.approx(0.6)


def test_unpaired_survives_no_network_branch(monkeypatch, tmp_path):
    result, _path = _eval_result(tmp_path)

    def builder(pose, **_kwargs):
        return _fake_evidence(pose, centers=[], quality=0.0, unpaired=2, status="no_network")

    _patch_fake_network(monkeypatch, tmp_path, builder)
    monkeypatch.setattr(
        ph_core,
        "_get_shared_proton_runner",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("unpaired must not call Proton")
        ),
    )

    assert ph_core.ph_core_network(result, "A", metric="unpaired")["AB"] == 2.0
    assert ph_core.ph_core_network(result, "A", metric="neutral")["AB"] == 0.0
    assert ph_core.ph_core_network(result, "A", metric="release")["AB"] == 0.0


def test_nonfinite_backend_gap_raises(monkeypatch, tmp_path):
    result, _path = _eval_result(tmp_path)
    _patch_fake_network(
        monkeypatch,
        tmp_path,
        lambda pose, **_kwargs: _fake_evidence(pose, centers=[2, 5], quality=0.8),
    )
    monkeypatch.setattr(
        ph_core,
        "_get_shared_proton_runner",
        lambda **_kwargs: _FakeBackend(gap=float("nan")),
    )

    with pytest.raises(ValueError, match="non-finite gap"):
        ph_core.ph_core_network(result, "A", metric="release")


def test_real_pyrosetta_no_histidine_is_evidence_based_and_backend_free(tmp_path):
    pr = pytest.importorskip("pyrosetta")
    from astrolabe.losses.design_screening import _ensure_pyrosetta

    _ensure_pyrosetta()
    pose = pr.pose_from_sequence("AAA")
    pr.rosetta.core.pose.append_pose_to_pose(pose, pr.pose_from_sequence("AAA"), True)
    info = pr.rosetta.core.pose.PDBInfo(pose)
    for index in range(1, 7):
        info.chain(index, "A" if index <= 3 else "B")
        info.number(index, index + 20)
    pose.pdb_info(info)
    path = tmp_path / "no_his.pdb"
    pose.dump_pdb(str(path))
    result = StandardScores(names=["AB"], plddt={}, complex_paths={"AB": path})

    def forbidden_backend(**_kwargs):
        raise AssertionError("no-histidine release must not call Proton")

    original_getter = ph_core._get_shared_proton_runner
    ph_core._get_shared_proton_runner = forbidden_backend
    try:
        assert ph_core.ph_core_network(result, "B", metric="neutral")["AB"] == 0.0
        assert ph_core.ph_core_network(result, "B", metric="release")["AB"] == 0.0
    finally:
        ph_core._get_shared_proton_runner = original_getter

    audit = result.ph_core_network_audits["AB"]
    assert audit["status"] == "no_network"
    assert audit["histidine_positions_apo"] == []
    assert audit["original_residue_mapping"][0]["original_chain"] == "B"
    assert audit["original_residue_mapping"][0]["original_number"] == 24
    normalized = ph_core._load_pose(audit["normalized_apo_path"])
    assert normalized.pdb_info().chain(1) == "A"
    assert normalized.pdb_info().number(1) == 1


def test_apo_preserves_internal_disulfide_and_reduces_cut_bond():
    pr = pytest.importorskip("pyrosetta")
    ph_core._pyrosetta()
    pose = pr.pose_from_sequence("ACA")
    pr.rosetta.core.pose.append_pose_to_pose(pose, pr.pose_from_sequence("ACACACA"), True)
    conformation = pr.rosetta.core.conformation
    conformation.form_disulfide(pose.conformation(), 2, 7)
    conformation.form_disulfide(pose.conformation(), 5, 9)

    apo = ph_core._binder_apo_pose(pose, list(range(4, 11)))

    assert conformation.is_disulfide_bond(apo.conformation(), 2, 6)
    assert not apo.residue(4).type().is_disulfide_bonded()
    assert conformation.is_disulfide_bond(pose.conformation(), 2, 7)
    for index in (2, 4, 6):
        assert tuple(apo.residue(index).xyz("SG")) == pytest.approx(
            tuple(pose.residue(index + 3).xyz("SG"))
        )
    assert np.isfinite(pr.create_score_function("ref2015")(apo))

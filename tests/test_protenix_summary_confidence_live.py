from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
import torch

from astrolabe.core import global_config
from astrolabe.evaluators.protenix import ProtenixEvaluator


def _build_prediction(
    summary_confidence: dict | list[dict],
    *,
    atom_plddt=None,
) -> dict:
    summaries = summary_confidence if isinstance(summary_confidence, list) else [summary_confidence]
    full_data = []
    for sample_idx, _summary in enumerate(summaries):
        offset = float(sample_idx) * 0.01
        sample_atom_plddt = (
            atom_plddt
            if atom_plddt is not None
            else torch.tensor(
                [0.8 + offset, 0.7 + offset, 0.9 + offset, 0.85 + offset],
                dtype=torch.float32,
            )
        )
        full_data.append(
            {
                "atom_plddt": sample_atom_plddt,
                "token_pair_pae": torch.tensor(
                    [
                        [0.0, 1.0, 2.0, 3.0],
                        [1.0, 0.0, 0.5, 4.0],
                        [2.0, 0.5, 0.0, 1.5],
                        [3.0, 4.0, 1.5, 0.0],
                    ],
                    dtype=torch.float32,
                ),
                "token_pair_pde": torch.tensor(
                    [
                        [0.0, 2.0, 3.0, 4.0],
                        [2.0, 0.0, 1.0, 5.0],
                        [3.0, 1.0, 0.0, 2.5],
                        [4.0, 5.0, 2.5, 0.0],
                    ],
                    dtype=torch.float32,
                ),
            }
        )
    return {
        "summary_confidence": summaries,
        "atom_to_residue": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "full_data": full_data,
    }


def _run_prepare_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    summary_confidence: dict,
    atom_plddt=None,
):
    global_config.reset()
    global_config.init_const("out_dir", tmp_path / "out")
    global_config.set_variable("step", 0)

    raw_cif = tmp_path / "input_model.cif"
    raw_cif.write_text("data_dummy\n#\n", encoding="utf-8")

    evaluator = ProtenixEvaluator(
        model_runner=types.SimpleNamespace(
            configs=types.SimpleNamespace(seed=7, dump_dir=tmp_path / "dump")
        )
    )
    monkeypatch.setattr(
        evaluator,
        "_find_raw_prediction_cif",
        lambda **_kwargs: raw_cif,
    )
    output = {"AB": _build_prediction(summary_confidence, atom_plddt=atom_plddt)}
    inputs = {"AB": types.SimpleNamespace(name="AB", chains=[])}
    try:
        return evaluator.prepare_output(output, inputs, runtime_config={})
    finally:
        global_config.reset()


@pytest.mark.parametrize(
    "atom_plddt",
    [
        np.array([0.8, 0.7, 0.9, 0.85], dtype=np.float32),
        [0.8, 0.7, 0.9, 0.85],
    ],
)
def test_prepare_output_normalizes_atom_plddt_array_like_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    atom_plddt,
) -> None:
    result = _run_prepare_output(
        tmp_path,
        monkeypatch,
        summary_confidence={"ptm": 0.71, "iptm": 0.31},
        atom_plddt=atom_plddt,
    )

    assert np.allclose(result.plddt["AB"][0], np.array([0.8, 0.7, 0.9, 0.85]))


def test_prepare_output_exposes_structure_start_soft_select_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_config.reset()
    global_config.init_const("out_dir", tmp_path / "out")
    global_config.init_const(
        "structure_start",
        types.SimpleNamespace(config=types.SimpleNamespace(mode="soft_select")),
    )
    global_config.set_variable("step", 0)
    raw_cifs = []
    for sample_idx in range(2):
        raw_cif = tmp_path / f"sample_{sample_idx}.cif"
        raw_cif.write_text(f"data_sample_{sample_idx}\n#\n", encoding="utf-8")
        raw_cifs.append(raw_cif)
    evaluator = ProtenixEvaluator(
        model_runner=types.SimpleNamespace(
            configs=types.SimpleNamespace(seed=7, dump_dir=tmp_path / "dump")
        )
    )

    def _fake_find_raw_prediction_cif(**kwargs):
        return raw_cifs[int(kwargs.get("sample_idx", 0))]

    monkeypatch.setattr(evaluator, "_find_raw_prediction_cif", _fake_find_raw_prediction_cif)
    output = {
        "AB": _build_prediction(
            [
                {"ptm": 0.71, "iptm": 0.31},
                {"ptm": 0.82, "iptm": 0.44},
            ]
        )
    }
    inputs = {"AB": types.SimpleNamespace(name="AB", chains=[])}
    try:
        result = evaluator.prepare_output(output, inputs, runtime_config={})
    finally:
        global_config.reset()

    candidates = getattr(result, "candidate_scores", None)
    assert candidates is not None
    assert len(candidates) == 2
    assert candidates[0].ptm["AB"] == pytest.approx([0.71])
    assert candidates[1].iptm["AB"] == pytest.approx([0.44])
    assert candidates[1].complex_paths["AB"].name.endswith("candidate_001_model.cif")
    assert candidates[1].complex_paths["AB"].exists()


def test_prediction_lookup_requires_requested_step(tmp_path: Path):
    filename = "AB_seed_7_sample_0.cif"
    old_path = tmp_path / "step_001/AB/seed_7/predictions" / filename
    old_path.parent.mkdir(parents=True)
    old_path.write_text("data_previous\n")
    options = dict(dump_dir=tmp_path, dataset_name="step_002", oligo_name="AB", seed=7)
    assert ProtenixEvaluator._find_raw_prediction_cif(**options) is None

    evaluator = ProtenixEvaluator(model_runner=types.SimpleNamespace(
        configs=types.SimpleNamespace(seed=7, dump_dir=tmp_path),
    ))
    global_config.reset()
    global_config.init_const("out_dir", tmp_path / "out")
    global_config.set_variable("step", 2)
    try:
        with pytest.raises(FileNotFoundError, match="step_002/AB, seed 7, sample 0"):
            evaluator.prepare_output({"AB": {}}, {"AB": None}, runtime_config={})
    finally:
        global_config.reset()

    current_path = tmp_path / "step_002/AB/seed_7/predictions" / filename
    current_path.parent.mkdir(parents=True)
    current_path.write_text("data_current\n")
    assert ProtenixEvaluator._find_raw_prediction_cif(**options) == current_path

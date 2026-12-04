from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.decision_maker import Decisions
from astrolabe.evaluators.utils import StandardScores
from astrolabe.stage_transition import TransitionConsistencyGateResult


def test_decisions_keep_ipae_distinct_from_pae_min_with_af3_confidence_fallback(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.init_const(
        "protomers",
        {"A": SimpleNamespace(type=SimpleNamespace(value="p"), sequence="A")},
    )
    global_config.init_const(
        "stage_manager",
        SimpleNamespace(current_stage="default"),
    )
    global_config.init_const("raw_model_results_dir", tmp_path / "raw_model_results")
    global_config.set_variable("step", 0)

    structure_path = tmp_path / "ab_fallback.pdb"
    structure_path.write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C",
                "ATOM      2  CA  SER B   1       5.000   0.000   0.000  1.00 88.00           C",
                "TER",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    step_dir = tmp_path / "raw_model_results" / "alphafold3" / "step_000_AB"
    step_dir.mkdir(parents=True)
    (step_dir / "step_000_AB_confidences.json").write_text(
        json.dumps(
            {
                "token_chain_ids": ["A", "B"],
                "token_res_ids": [1, 1],
                "pae": [[0.0, 5.0], [3.0, 0.0]],
            }
        ),
        encoding="utf-8",
    )

    decisions = Decisions.create(
        StandardScores(
            names=["AB"],
            plddt={"AB": [0.81]},
            ptm={"AB": [0.72]},
            iptm={"AB": [0.63]},
            pae={"AB": [np.array([8.0, 9.0], dtype=float)]},
            chain_pair_scores={
                "AB": {
                    "chain_pair_pae_min": [
                        np.array([[0.0, 7.0], [9.0, 0.0]], dtype=float)
                    ]
                }
            },
            complex_paths={"AB": structure_path},
        ),
        runtime_config={},
        score_func=lambda _eval_result, _runtime_config: (1.0, {}),
    )

    detail = decisions.scores_detail[0]
    assert detail["ipae"] == pytest.approx(4.0)
    assert detail["AB"]["ipae"] == pytest.approx(4.0)
    assert detail["ipae_min"] == pytest.approx(3.0)
    assert detail["AB"]["ipae_min"] == pytest.approx(3.0)
    assert detail["ipae_minimal"] == pytest.approx(3.0)
    assert detail["AB"]["ipae_minimal"] == pytest.approx(3.0)
    assert detail["ipae_max"] == pytest.approx(5.0)
    assert detail["AB"]["ipae_max"] == pytest.approx(5.0)
    assert detail["pae_min"] == pytest.approx(7.0)
    assert detail["AB"]["pae_min"] == pytest.approx(7.0)
    assert detail["ipsae"] == pytest.approx(0.1)
    assert detail["AB"]["ipsae"] == pytest.approx(0.1)


def test_recompute_last_score_preserves_transition_consistency_gate_fields(
    tmp_path: Path,
) -> None:
    global_config.reset()
    stage_manager = SimpleNamespace(
        current_stage="af3_final",
        transition_consistency_gate_attempts=0,
        transition_consistency_gate_context=SimpleNamespace(
            source_stage="target_protenix",
            target_stage="af3_final",
        ),
    )
    global_config.init_const("stage_manager", stage_manager)
    global_config.init_const("out_dir", tmp_path)

    decisions = Decisions(
        sequences={
            1: {"pA": "AAAT"},
        },
        scores={1: 2.5},
        evaluation_results={1: object()},
        scores_detail={
            1: {
                "iptm": 0.71,
                "hotspot_support": 0.33,
                "iteration": 1.0,
            },
        },
        accepted_steps=[1],
        last_accepted=1,
        stage_history={1: "target_protenix"},
    )

    class _Loss:
        def compute_loss(self, _eval_result, _runtime_config):
            return 3.25, {
                "iptm": 0.91,
                "hotspot_support": 0.41,
                "iteration": 1.0,
            }

    decisions.recompute_last_score(
        _Loss(),
        {
            "transition_consistency_gate_result": TransitionConsistencyGateResult(
                gate_active=True,
                score=0.87,
                threshold=0.8,
                passed=True,
                comparisons={"AB~AB": 0.87},
            ),
            "transition_consistency_gate_metadata": {
                "source_stage": "target_protenix",
                "target_stage": "af3_final",
                "attempt": 1,
            },
        },
        eval_result=object(),
    )

    rows = list(csv.DictReader((tmp_path / "scores.csv").open("r", encoding="utf-8")))
    reevaluate_row = rows[-1]
    assert reevaluate_row["note"] == "re-evaluate due to stage change"
    assert reevaluate_row["stage"] == "af3_final"
    assert reevaluate_row["transition_consistency_gate_score"] == "0.87"
    assert reevaluate_row["transition_consistency_gate_threshold"] == "0.8"
    assert reevaluate_row["transition_consistency_gate_passed"] == "1.0"
    assert reevaluate_row["transition_consistency_gate_source_stage"] == "target_protenix"
    assert reevaluate_row["transition_consistency_gate_target_stage"] == "af3_final"
    assert float(reevaluate_row["transition_consistency_gate_attempt"]) == pytest.approx(1.0)

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine
from astrolabe.stage_manager import StageManager


@pytest.mark.parametrize("entrance, terms", [
    ("min(AB.iptm, AC.iptm) > 0.5", {}),
    ("pair_min_iptm > 0.5", {"pair_min_iptm": "min(AB.iptm, AC.iptm)"}),
])
def test_decide_entrance_skips_future_stage_when_scores_are_missing(entrance, terms):
    global_config.reset()
    loss_computer = LossEngine(
        {"loss_terms": {}, "expression_terms": terms}, validate_config=False,
    )
    global_config.init_const("loss_computer", loss_computer)
    global_config.init_const("protomers", {})
    stage_manager = StageManager(OmegaConf.create({
        "default": dict(oligo=["A"], mutation_num=1, weighted_score_expression="plddt",
                        evaluator="Dummy", mutators=["MCMC"], mutator_weights=[1.0]),
        "dual_af3": {"oligo": ["AB", "AC"], "_entrance": entrance},
    }), loss_computer=loss_computer)
    global_config.init_const("stage_manager", stage_manager)
    result = StandardScores(names=["A"], plddt={"A": [1.0]}, complex_paths={"A": Path("a.pdb")})

    assert stage_manager.decide_entrance(result, loss_computer) is None
    assert stage_manager.current_stage == "default"

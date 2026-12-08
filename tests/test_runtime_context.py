from __future__ import annotations

import pytest

from astrolabe.core import global_config


@pytest.fixture(autouse=True)
def reset_runtime():
    global_config.reset()
    yield
    global_config.reset()


def test_reset_keeps_old_context_on_old_run_and_new_context_on_new_run():
    global_config.reset()
    old = global_config.build_runtime_context()
    global_config.design_state.protomers = {"old": object()}
    global_config.current_run_state.step = 5
    global_config.reset()
    new = global_config.build_runtime_context()
    assert new.run_id != old.run_id
    assert new.design_state.protomers == {}
    assert new.current_run_state.step == 0
    with pytest.raises(RuntimeError, match="not the active run"):
        old.require_current()
    new.require_current()
    global_config.design_state.protomers = {"new": object()}
    global_config.current_run_state.step = 9
    assert list(old.design_state.protomers) == ["old"]
    assert old.current_run_state.step == 5
    old.current_run_state.step = 6
    assert old.current_run_state.step == 6
    assert new.current_run_state.step == global_config.current_run_state.step == 9
    assert list(new.design_state.protomers) == ["new"]


def test_explicit_store_drives_real_stage_and_loss_consumers_and_thread():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from astrolabe.losses.base import LossEngine
    from astrolabe.design.stage_manager import StageManager

    global_config.reset()
    global_config.current_run_state.step = 100
    state = global_config.RuntimeState()
    state.get_owner("design_state").protomers = {"A": SimpleNamespace(sequence="AAAA")}
    state.get_owner("current_run_state").step = 7
    ctx = global_config.build_runtime_context(state)
    loss = LossEngine({"loss_terms": {}}, runtime_context=ctx, validate_config=False)
    manager = StageManager(OmegaConf.create({"default": {
        "oligo": ["A", "~AB"], "mutation_num": 1, "weighted_score_expression": "step",
        "evaluator": "Eval0", "mutators": ["MCMC"],
    }}), loss_computer=loss, runtime_context=ctx)
    ctx.components.stage_manager = manager
    manager._sync_design_complexes()
    assert ctx.current_run_state.ignored_complexes == ["AB"]
    assert global_config.current_run_state.ignored_complexes == []
    assert loss._default_expression_symbols()["step"] == 7
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(
            lambda: (ctx.current_run_state.step, global_config.current_run_state.step)
        ).result() == (7, 100)
    global_config.reset()
    assert loss._default_expression_symbols()["step"] == 7
    assert manager.runtime_context.state is state

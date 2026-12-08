"""Focused unit tests for the canonical astrolabe.core.runtime_context owner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    _ACTIVE_RUNTIME_CONTEXT,
    resolve_runtime_context,
    use_runtime_context,
)
from astrolabe.losses import base as loss_base
from astrolabe.selectors.utils import SelectorRuntimeContext, resolve_selector_runtime


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def test_active_runtime_context_exposes_all_live_owners_without_caching(tmp_path):
    state = global_config.RuntimeState()
    raw_ctx = global_config.build_runtime_context(state)
    active = ActiveRuntimeContext.from_runtime_context(raw_ctx)

    assert active.state is state
    assert active.run_id == state.run_id
    assert active.design_state is state.get_owner("design_state")
    assert active.runtime_resources is state.get_owner("runtime_resources")
    assert active.current_run_state is state.get_owner("current_run_state")
    assert active.input_factory is state.get_owner("input_factory")
    assert active.initializer_state is state.get_owner("initializer_state")
    assert active.components is state.get_owner("components")
    assert active.decision_policy is state.get_owner("decision_policy")
    assert active.mutation_policy is state.get_owner("mutation_policy")
    assert active.nonstandard_residues is state.get_owner("nonstandard_residues")
    assert active.selector_state is state.get_owner("selector_state")
    assert active.selector_preparation is state.get_owner("selector_state").preparation
    assert active.get_owner("design_state") is state.get_owner("design_state")

    # Mutating underlying owners is immediately observed through the same wrapper.
    protomer = SimpleNamespace(sequence="ACDE", mutated_sequence="ACDE", length=4)
    segment = SimpleNamespace(sequence="ACDE")
    state.get_owner("design_state").protomers = {"A": protomer}
    state.get_owner("design_state").segments = {"S1": segment}
    state.get_owner("current_run_state").step = 7
    state.get_owner("runtime_resources").out_dir = tmp_path / "run"

    assert active.protomers == {"A": protomer}
    assert active.segments == {"S1": segment}
    assert active.current_run_state.step == 7
    assert active.runtime_resources.out_dir == tmp_path / "run"

    # Mutating again reflects the newest state without re-wrapping.
    state.get_owner("current_run_state").step = 8
    assert active.current_run_state.step == 8

    # require_current forwards cleanly to the underlying RuntimeContext.
    with pytest.raises(RuntimeError, match="not the active run"):
        active.require_current()
    resolve_runtime_context().require_current()


def test_from_runtime_context_idempotent_and_avoids_global_fallback_for_explicit(monkeypatch):
    state = global_config.RuntimeState()
    raw_ctx = global_config.build_runtime_context(state)
    wrapped = ActiveRuntimeContext.from_runtime_context(raw_ctx)

    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)

    assert ActiveRuntimeContext.from_runtime_context(wrapped) is wrapped
    assert resolve_runtime_context(wrapped) is wrapped
    assert resolve_runtime_context(raw_ctx).runtime_context is raw_ctx

    duck = SimpleNamespace(
        protomers={"P": SimpleNamespace(length=3)},
        segments={"S": SimpleNamespace(length=3)},
        selector_preparation="prep",
    )
    duck_ctx = resolve_runtime_context(duck)
    assert duck_ctx.protomers is duck.protomers
    assert duck_ctx.segments is duck.segments
    assert duck_ctx.selector_preparation == "prep"


def test_precedence_nesting_exception_restore_and_context_isolation(monkeypatch):
    global_config.current_run_state.step = 1
    assert _ACTIVE_RUNTIME_CONTEXT.get() is None
    assert resolve_runtime_context().current_run_state.step == 1

    global_config.current_run_state.step = 2
    assert resolve_runtime_context().current_run_state.step == 2

    global_config.reset()
    assert resolve_runtime_context().current_run_state.step == 0

    patched = global_config.RuntimeState()
    patched.get_owner("current_run_state").step = 15
    monkeypatch.setattr(global_config, "_current_state", patched)
    assert resolve_runtime_context().current_run_state.step == 15

    outer = global_config.RuntimeState()
    outer.get_owner("current_run_state").step = 20
    inner = global_config.RuntimeState()
    inner.get_owner("current_run_state").step = 30
    explicit = global_config.RuntimeState()
    explicit.get_owner("current_run_state").step = 40

    with use_runtime_context(outer) as bound_outer:
        assert bound_outer is not None
        assert resolve_runtime_context() is bound_outer
        assert resolve_runtime_context().current_run_state.step == 20
        assert resolve_runtime_context(explicit).current_run_state.step == 40

        with use_runtime_context(inner) as bound_inner:
            assert resolve_runtime_context() is bound_inner
            assert resolve_runtime_context().current_run_state.step == 30

            # Binding None temporarily re-enables process fallback inside the block.
            with use_runtime_context(None) as bound_none:
                assert bound_none is None
                assert resolve_runtime_context().current_run_state.step == 15

            assert resolve_runtime_context() is bound_inner

        # Exceptions unwind the ContextVar token cleanly.
        with pytest.raises(ValueError, match="boom"):
            with use_runtime_context(inner):
                assert resolve_runtime_context().current_run_state.step == 30
                raise ValueError("boom")
        assert resolve_runtime_context() is bound_outer

        # Copied contextvars.Context and worker threads stay isolated.
        copied = contextvars.copy_context()

        def _mutate_in_copy():
            with use_runtime_context(inner):
                return resolve_runtime_context().current_run_state.step

        assert copied.run(_mutate_in_copy) == 30
        assert resolve_runtime_context() is bound_outer

        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(lambda: resolve_runtime_context().current_run_state.step).result() == 15

    assert _ACTIVE_RUNTIME_CONTEXT.get() is None
    assert resolve_runtime_context().current_run_state.step == 15


def test_losses_and_selectors_share_single_canonical_runtime_context_owner(monkeypatch, tmp_path):
    assert loss_base.LossRuntimeContext is ActiveRuntimeContext
    assert loss_base.resolve_loss_runtime_context is resolve_runtime_context
    assert loss_base.use_loss_runtime_context is use_runtime_context
    assert not hasattr(loss_base, "_ACTIVE_LOSS_RUNTIME_CONTEXT")

    global_config.current_run_state.step = 1
    global_config.design_state.protomers = {"G": SimpleNamespace(length=1)}

    scoped = global_config.RuntimeState()
    scoped.get_owner("design_state").protomers = {"S": SimpleNamespace(length=5)}
    scoped.get_owner("current_run_state").step = 9
    scoped.get_owner("current_run_state").pore_bottleneck_activation_index = 4
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "scoped"

    with use_runtime_context(scoped):
        loss_ctx = loss_base.resolve_loss_runtime_context()
        sel_ctx = resolve_selector_runtime()

        assert list(loss_ctx.protomers) == ["S"]
        assert loss_ctx.current_run_state.step == 9
        assert list(sel_ctx.protomers) == ["S"]
        assert sel_ctx.step == 9
        assert sel_ctx.pore_bottleneck_activation_index == 4
        assert sel_ctx.out_dir == tmp_path / "scoped"

        # Live mutation in scoped state is immediately visible to both losses and selectors.
        scoped.get_owner("current_run_state").step = 12
        assert loss_base.resolve_loss_runtime_context().current_run_state.step == 12
        assert resolve_selector_runtime().step == 12

    # Scoped SelectorRuntimeContext resolves cleanly without hitting global_config.
    explicit_sel = SelectorRuntimeContext(
        protomers={"X": SimpleNamespace(length=2)},
        step=6,
        pore_bottleneck_activation_index=3,
        out_dir=tmp_path / "explicit_sel",
    )
    monkeypatch.setattr(
        global_config,
        "build_runtime_context",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not touch global_config")),
    )
    with use_runtime_context(explicit_sel):
        assert resolve_selector_runtime() is explicit_sel

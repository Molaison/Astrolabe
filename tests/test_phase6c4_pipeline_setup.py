"""Phase 6C-4 verification for extracted pipeline_setup and pipeline_driver modules."""
from __future__ import annotations

import ast
import pathlib
import re
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    use_runtime_context,
)
from astrolabe.design.repeats import RepeatRun
from astrolabe.runtime import pipeline_driver, pipeline_setup
from astrolabe.runtime.runtime_support import ResourceOwner


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ZERO_GLOBAL_CONFIG_FILES = (
    REPO_ROOT / "astrolabe" / "runtime" / "pipeline_setup.py",
    REPO_ROOT / "astrolabe" / "runtime" / "pipeline_driver.py",
    REPO_ROOT / "run.py",
)


def _isolated_context() -> ActiveRuntimeContext:
    state = global_config.RuntimeState()
    return ActiveRuntimeContext.from_runtime_context(state)


def _poison_global_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


@pytest.mark.parametrize("path", ZERO_GLOBAL_CONFIG_FILES)
def test_extracted_modules_and_run_have_zero_global_config_references(
    path: pathlib.Path,
) -> None:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "global_config" not in alias.name, f"{path}: imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "global_config" not in module, f"{path}: imports from {module}"
            for alias in node.names:
                assert alias.name != "global_config", f"{path}: imports global_config"
    assert re.search(r"\bglobal_config\b", source) is None, f"{path} mentions global_config"


def test_pipeline_setup_and_driver_exports_and_run_reexports() -> None:
    setup_exports = (
        "initialize_global_config",
        "setup_protomers",
        "PreparedPipelineState",
        "prepare_pipeline_state",
        "_initialize_pipeline_math",
        "_initialize_pipeline_inputs",
        "prepare_pipeline_math",
        "LazyEvaluatorMap",
        "load_pipeline_components",
        "_load_pipeline_components",
        "initialize_pipeline_components",
        "_prepare_reference_selection_runtime",
        "_shutdown_pipeline_resources",
    )
    for name in setup_exports:
        assert hasattr(pipeline_setup, name), name
        assert hasattr(run, name), name

    assert run.PreparedPipelineState is pipeline_setup.PreparedPipelineState
    assert run.LazyEvaluatorMap is pipeline_setup.LazyEvaluatorMap
    assert run.initialize_global_config is pipeline_setup.initialize_global_config
    assert run.setup_protomers is pipeline_setup.setup_protomers
    assert run._shutdown_pipeline_resources is pipeline_setup._shutdown_pipeline_resources
    assert (
        run._prepare_reference_selection_runtime
        is pipeline_setup._prepare_reference_selection_runtime
    )

    driver_exports = (
        "run_optimization_loop",
        "_finish_run_provenance",
        "_propose_from_initial",
        "_run_pipeline",
        "run_repeats",
        "_run_repeats_owned",
    )
    for name in driver_exports:
        assert hasattr(pipeline_driver, name), name
        assert hasattr(run, name), name


def test_initialize_global_config_and_setup_protomers_under_isolated_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    _poison_global_context(monkeypatch)

    ccd_file = tmp_path / "custom.cif"
    ccd_file.write_text("data_CUSTOM\n_chem_comp.id CUSTOM\n", encoding="utf-8")

    args = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "raw_model_results_dir": str(tmp_path / "raw"),
            "debug": True,
            "enable_pyrosetta": False,
            "skip_complex_poses": True,
            "allow_mmcif_pdb_fallback": True,
            "exclude_AA": ["C", "M"],
            "use_metropolis_acceptance": True,
            "initial_temperature": 0.25,
            "seed": 42,
            "user_ccd": str(ccd_file),
            "obabel_path": "/usr/bin/obabel",
            "dssp_path": "/usr/bin/dssp",
            "seqs": {"A": "ACDEF", "L": "CCO"},
            "types": {"A": "protein", "L": "smiles"},
            "homologies": {},
        }
    )

    pipeline_setup.initialize_global_config(args, runtime_context=ctx)

    assert ctx.runtime_resources.out_dir == str(tmp_path / "out")
    assert ctx.runtime_resources.raw_model_results_dir == str(tmp_path / "raw")
    assert ctx.runtime_resources.is_debug is True
    assert ctx.runtime_resources.skip_complex_poses is True
    assert ctx.runtime_resources.allow_mmcif_pdb_fallback is True
    assert ctx.runtime_resources.obabel_path == "/usr/bin/obabel"
    assert ctx.runtime_resources.dssp_path == "/usr/bin/dssp"
    assert ctx.mutation_policy.excluded_amino_acids == ["C", "M"]
    assert ctx.decision_policy.use_metropolis_acceptance is True
    assert ctx.decision_policy.initial_temperature == pytest.approx(0.25)
    assert ctx.current_run_state.seed == 42
    assert ctx.current_run_state.step == 0
    assert "data_CUSTOM" in (ctx.nonstandard_residues.custom_ccd or "")
    assert ctx.components.evaluators == {}
    assert ctx.components.mutators == {}

    pipeline_setup.setup_protomers(args, runtime_context=ctx)
    assert set(ctx.design_state.protomers.keys()) == {"A", "L"}
    assert set(ctx.design_state.mutable_protomers.keys()) == {"A"}
    with use_runtime_context(ctx):
        assert str(ctx.design_state.protomers["A"].sequence) == "ACDEF"


def test_prepared_pipeline_state_and_lazy_evaluator_map_and_shutdown_under_isolated_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    owner = ResourceOwner()
    ctx.components.resource_owner = owner
    _poison_global_context(monkeypatch)

    # PreparedPipelineState latch checks require_current() and phase transitions.
    class _ActiveCtxProxy:
        def __init__(self, inner: ActiveRuntimeContext):
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def require_current(self) -> None:
            return None

    active_proxy = _ActiveCtxProxy(ctx)
    prepared = pipeline_setup.PreparedPipelineState(active_proxy, "random")
    assert prepared.initialization_state == "prepared"
    prepared.begin_initialization()
    assert prepared.initialization_state == "initializing"
    with pytest.raises(RuntimeError, match="initialization is initializing"):
        prepared.begin_initialization()
    prepared.finish_initialization()
    assert prepared.initialization_state == "input_ready"

    # LazyEvaluatorMap constructs only requested aliases and records failures.
    built_calls: list[tuple[list[str], object]] = []
    closed: list[str] = []

    class _FakeResource:
        def __init__(self, name: str):
            self.name = name

        def close(self) -> None:
            closed.append(self.name)

    def _fake_construct(conf, out_dir, oligos, *, enabled_aliases=None, resource_owner=None):
        built_calls.append((list(enabled_aliases or []), resource_owner))
        result = {}
        for alias in enabled_aliases or []:
            if alias == "broken":
                raise OSError("weights missing")
            result[alias] = _FakeResource(alias)
        return result

    eval_conf = OmegaConf.create(
        {
            "evaluator_terms": {
                "ev_a": {"_type": "af3"},
                "ev_b": {"_type": "boltz"},
                "broken": {"_type": "af3"},
            }
        }
    )
    lazy = pipeline_setup.LazyEvaluatorMap(
        eval_conf,
        tmp_path,
        ["A"],
        runtime_context=active_proxy,
        construct_evaluators_fn=_fake_construct,
    )
    assert list(lazy) == ["ev_a", "ev_b", "broken"]
    assert len(lazy) == 3
    assert "ev_a" in lazy
    assert lazy.constructed_items() == ()

    ev_a = lazy["ev_a"]
    assert ev_a.name == "ev_a"
    assert lazy["ev_a"] is ev_a
    assert built_calls == [(["ev_a"], owner)]
    assert [k for k, _ in lazy.constructed_items()] == ["ev_a"]

    with pytest.raises(OSError, match="weights missing"):
        _ = lazy["broken"]
    with pytest.raises(RuntimeError, match="initialization failed"):
        _ = lazy["broken"]

    with pytest.raises(KeyError):
        _ = lazy["unknown"]
    with pytest.raises(ValueError, match="unknown/disabled evaluator alias"):
        lazy.select_evaluators(["unknown"], stage="s1")

    # _shutdown_pipeline_resources closes only constructed evaluators + mutators/predockers.
    ctx.components.evaluators = lazy
    ctx.components.mutators = {"m1": _FakeResource("m1")}
    ctx.components.predockers = {"p1": _FakeResource("p1")}
    report = pipeline_setup._shutdown_pipeline_resources(runtime_context=ctx)
    assert report.complete is True
    assert set(closed) == {"ev_a", "m1", "p1"}
    assert "ev_b" not in closed


def test_run_monkeypatches_propagate_through_setup_and_driver(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    _poison_global_context(monkeypatch)

    class _ActiveCtxProxy:
        def __init__(self, inner: ActiveRuntimeContext):
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def require_current(self) -> None:
            return None

    active_proxy = _ActiveCtxProxy(ctx)

    # 1) monkeypatch run.build_mutators & run.construct_evaluators -> propagate through run.load_pipeline_components
    events: list[str] = []
    monkeypatch.setattr(
        run,
        "build_mutators",
        lambda conf, raw_dir, resource_owner=None: events.append("build_mutators") or {},
    )
    monkeypatch.setattr(
        run,
        "_initialize_pipeline_math",
        lambda args, prepared: (
            events.append("math") or SimpleNamespace(),
            SimpleNamespace(all_oligos=["A"], current_oligo=["A"]),
        ),
    )
    monkeypatch.setattr(
        run,
        "_initialize_pipeline_inputs",
        lambda args, loss, stage, **kw: events.append("inputs") or {"A": "inp"},
    )
    monkeypatch.setattr(
        run,
        "construct_evaluators",
        lambda conf, raw_dir, oligos, enabled_aliases=None, resource_owner=None: (
            events.append(f"construct:{','.join(enabled_aliases or [])}")
            or {alias: f"ev:{alias}" for alias in (enabled_aliases or [])}
        ),
    )

    prepared = run.PreparedPipelineState(active_proxy, "random")
    args = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "raw_model_results_dir": str(tmp_path / "raw"),
            "task_name": "smoke",
            "mutator": {"trajectory_mode": "legacy"},
            "evaluator": {"evaluator_terms": {"alpha": {"_type": "af3"}}},
            "_raw_model_results_dir_auto_managed": False,
        }
    )
    with use_runtime_context(active_proxy):
        _loss, _stage, inputs = run.load_pipeline_components(args, prepared)
        assert inputs == {"A": "inp"}
        assert isinstance(ctx.components.evaluators, run.LazyEvaluatorMap)
        assert ctx.components.evaluators["alpha"] == "ev:alpha"

    assert events == ["build_mutators", "math", "inputs", "construct:alpha"]

    # 2) monkeypatch run.parse_arguments / setup_logging / initialize_pipeline_components /
    #    run_optimization_loop / _shutdown_pipeline_resources / _finish_run_provenance
    driver_events: list[str] = []
    monkeypatch.setattr(run, "parse_arguments", lambda _cfg: driver_events.append("parse") or args)
    monkeypatch.setattr(run, "setup_logging", lambda *_a, **_k: driver_events.append("logging"))
    monkeypatch.setattr(
        run,
        "initialize_pipeline_components",
        lambda _args: (
            driver_events.append("init_components") or object(),
            SimpleNamespace(current_evaluator="ev"),
            {},
        ),
    )
    monkeypatch.setattr(
        run,
        "run_optimization_loop",
        lambda *_a, **_k: driver_events.append("optimize"),
    )
    monkeypatch.setattr(
        run,
        "_finish_run_provenance",
        lambda _args, state, error=None: driver_events.append(f"provenance:{state}"),
    )
    monkeypatch.setattr(
        run,
        "_shutdown_pipeline_resources",
        lambda: driver_events.append("shutdown") or None,
    )
    monkeypatch.setattr(
        run,
        "_cleanup_auto_managed_raw_dir",
        lambda **_k: driver_events.append("cleanup"),
    )

    with use_runtime_context(active_proxy):
        run._run_pipeline(OmegaConf.create({}))

    assert driver_events == [
        "parse",
        "logging",
        "init_components",
        "optimize",
        "provenance:completed",
        "shutdown",
        "cleanup",
    ]

    # 3) monkeypatch run._run_pipeline -> propagates through run._run_repeats_owned
    repeat_runs: list[tuple[int, int]] = []
    monkeypatch.setattr(run, "validate_execution_selection", lambda _cfg: None)
    monkeypatch.setattr(run, "install_handlers", lambda: None)
    monkeypatch.setattr(run, "dispatch_selected_search", lambda _cfg, _rep: False)
    monkeypatch.setattr(run, "stop_requested", lambda: False)
    monkeypatch.setattr(
        run,
        "materialize_repeat",
        lambda base, rep: OmegaConf.create({"seed": rep.seed, "repeat": rep.number}),
    )
    monkeypatch.setattr(
        run,
        "_run_pipeline",
        lambda cfg, explicit_core=None: repeat_runs.append((cfg.repeat, cfg.seed)),
    )

    planned = [
        RepeatRun(index=0, total=2, seed=11, output=tmp_path / "r1"),
        RepeatRun(index=1, total=2, seed=22, output=tmp_path / "r2"),
    ]
    with use_runtime_context(active_proxy):
        run._run_repeats_owned(OmegaConf.create({}), planned_repeats=planned)

    assert repeat_runs == [(1, 11), (2, 22)]

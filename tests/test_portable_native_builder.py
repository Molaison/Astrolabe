from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf, open_dict
from omegaconf.errors import ConfigAttributeError
import pytest

import run as run_module
from astrolabe import run_config_lifecycle
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design import portable_native_builder as builder_module
from astrolabe.design.native_mutation_state import (
    NATIVE_MUTATION_CONTEXT_SCHEMA,
    MutationContextPolicy,
)
from astrolabe.design.native_registry import (
    NativeOperationHooks,
)
from astrolabe.design.portable_native_builder import (
    UnsupportedPortableNativeProfile,
    build_portable_native_recipe,
    validate_portable_native_profile,
)
from astrolabe.design.portable_native_flow import PortableNativeMath
from astrolabe.design.runtime import ContractConflict
from astrolabe.design.types import key_for
from astrolabe.evaluators.registry import EvaluatorRegistry
from astrolabe.initializers.base import InitializerResult
from astrolabe.mutators.registry import MutatorRegistry


@pytest.fixture(autouse=True)
def _clean_global_config():
    global_config.reset()
    yield
    global_config.reset()


class _ColdFailureEvaluator:
    def __init__(self) -> None:
        self.loads = 0

    def evaluate(self, *_args, **_kwargs):
        raise AssertionError("builder tests must not evaluate")

    def shutdown(self):
        pass


class _ColdFailureMutator:
    def __init__(self) -> None:
        self.loads = 0

    def mutate(self, *_args, **_kwargs):
        raise AssertionError("builder tests must not mutate")

    def shutdown(self):
        pass


def _evaluator_hook(_model, _request):
    return None


def _mutator_hook(
    _model,
    runtime_config,
    *,
    request,
    sample,
    step,
    work_root,
):
    del request, sample, step, work_root
    return runtime_config


def _math_factory(context):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("builder tests must not execute decision math")

    return PortableNativeMath(
        identity=key_for(
            (
                "test/portable-native-builder/math/v1",
                context.contract.config_identity,
            )
        ),
        finalize_root=forbidden,
        decide_step=forbidden,
    )


def _args(tmp_path: Path, *, recovery_resume: bool = False):
    return OmegaConf.create(
        {
            "task_name": "portable-builder-test",
            "out_dir": str(tmp_path / "run"),
            "raw_model_results_dir": str(tmp_path / "raw"),
            "seed": 17,
            "repeats": 1,
            "steps": 2,
            "types": {"A": "p"},
            "seqs": {"A": "AAAA"},
            "named_files": {},
            "structure_start": None,
            "initial_temperature": 0.05,
            "use_metropolis_acceptance": False,
            "enable_pyrosetta": False,
            "skip_complex_poses": True,
            "allow_mmcif_pdb_fallback": False,
            "obabel_path": None,
            "molfile_to_params": None,
            "dssp_path": None,
            "usalign_path": None,
            "ananas_path": None,
            "ligand_resnames": None,
            "predocker": {"predocker_terms": {}},
            "per_residue_scores": {
                "enabled": False,
                "terms": {},
                "mutator_score_terms": {},
                "allow_missing_mutator_score_terms": False,
            },
            "pre_eval_hooks": {},
            "post_eval_hooks": {},
            "initializer": {"mode": "random", "pssm": None},
            "evaluator": {
                "enabled_aliases": ["fold"],
                "evaluator_terms": {
                    "fold": {"_type": "portable_builder_evaluator"},
                },
            },
            "mutator": {
                "enabled_aliases": ["mutate"],
                "selector_expression": None,
                "selectors": {"mutate": "None"},
                "state_conflict_diagnostics": {
                    "enabled": False,
                    "output_dir": None,
                },
                "stack_pre_update": False,
                "stack_pre_update_max_entropy": None,
                "mutator_terms": {
                    "mutate": {"_type": "MCMC"},
                },
            },
            "loss": {
                "loss_terms": {},
                "expression_terms": {},
            },
            "stages": {
                "default": {
                    "evaluator": "fold",
                    "oligo": ["A"],
                    "mutators": ["mutate"],
                    "mutation_num": 1,
                    "weighted_score_expression": "plddt",
                    "acceptance_threshold": None,
                    "early_stopping": None,
                }
            },
            "repeat_plan": {"count": 1},
            "search": None,
            "unused_rf3": {},
            "rf3": {
                "repo_path": "${unused_rf3.repo_path}",
            },
            "recovery": {
                "mode": "durable",
                "resume": recovery_resume,
            },
        }
    )


def _initialize_legacy() -> None:
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("mutable_protomers", {})
    global_config.init_const("named_files", {})
    manager = SegmentManager()
    global_config.init_const("segment_manager", manager)
    protomer = Protomer("A", "AAAA", "p")
    global_config.protomers["A"] = protomer
    global_config.mutable_protomers["A"] = protomer


def _install_run_module(
    monkeypatch,
    tmp_path: Path,
    *,
    calls: list,
    initializer_calls: list,
    forbidden_calls: list | None = None,
):
    forbidden_calls = [] if forbidden_calls is None else forbidden_calls
    evaluator_loads = _ColdFailureEvaluator()
    mutator_loads = _ColdFailureMutator()

    def evaluator_factory():
        evaluator_loads.loads += 1
        return evaluator_loads

    def mutator_factory():
        mutator_loads.loads += 1
        return mutator_loads

    monkeypatch.setitem(EvaluatorRegistry._registry, "portable_builder_evaluator", evaluator_factory)
    MutatorRegistry.register("portable_builder_mutator", mutator_factory)

    def parse_arguments(
        cfg,
        *,
        existing_run_dir=None,
        persist_config=True,
    ):
        calls.append(
            (
                "parse_arguments",
                existing_run_dir,
                persist_config,
            )
        )
        return cfg

    def prepare_pipeline_state(args, *, apply_initialization=True):
        calls.append(("prepare_pipeline_state", apply_initialization))
        initializer_calls.append(apply_initialization)
        _initialize_legacy()
        result = (
            InitializerResult(mode="random", sequences={"A": "AAAA"})
            if apply_initialization
            else None
        )
        if apply_initialization:
            global_config.init_const("initializer_result", result)
        return run_module.PreparedPipelineState(
            runtime_context=global_config.build_runtime_context(),
            initializer_mode="random",
            initializer_result=result,
            initializer_pending=False,
        )

    original_prepare_pipeline_math = run_module.prepare_pipeline_math

    def prepare_pipeline_math(args, prepared):
        calls.append(("prepare_pipeline_math",))
        return original_prepare_pipeline_math(args, prepared)

    def forbidden(name):
        def fail(*_args, **_kwargs):
            forbidden_calls.append(name)
            raise AssertionError(f"cold builder called {name}")

        return fail

    monkeypatch.setattr(run_module, "build_mutators", forbidden("build_mutators"))
    monkeypatch.setattr(
        run_module,
        "construct_evaluators",
        forbidden("construct_evaluators"),
    )
    monkeypatch.setattr(
        run_module,
        "initialize_predockers",
        forbidden("initialize_predockers"),
    )
    monkeypatch.setattr(run_module, "parse_arguments", parse_arguments)
    monkeypatch.setattr(
        run_module,
        "prepare_pipeline_state",
        prepare_pipeline_state,
    )
    monkeypatch.setattr(
        run_module,
        "prepare_pipeline_math",
        prepare_pipeline_math,
    )
    return evaluator_loads, mutator_loads


def _hooks():
    mutation_context = MutationContextPolicy(
        "test/portable-builder/mutation-context/v1",
        NATIVE_MUTATION_CONTEXT_SCHEMA,
    )
    return {
        "fold": NativeOperationHooks(
            configure=_evaluator_hook,
            identity="test/portable-builder/fold/v1",
        ),
        "mutate": NativeOperationHooks(
            configure=_mutator_hook,
            identity="test/portable-builder/mutate/v1",
            mutation_context=mutation_context,
        ),
    }


def _build(
    monkeypatch,
    tmp_path: Path,
    *,
    cfg=None,
    calls=None,
    initializer_calls=None,
    source_paths=None,
    asset_paths=None,
    operation_hooks=None,
    math_factory=_math_factory,
    forbidden_calls=None,
):
    calls = [] if calls is None else calls
    initializer_calls = [] if initializer_calls is None else initializer_calls
    cfg = _args(tmp_path) if cfg is None else cfg
    loads = _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
        forbidden_calls=forbidden_calls,
    )
    recipe = build_portable_native_recipe(
        cfg,
        math_factory=math_factory,
        operation_hooks=operation_hooks,
        source_paths=source_paths,
        asset_paths=asset_paths,
        run_module=run_module,
    )
    return recipe, loads


def _select_asset(cfg, path: Path):
    cfg.evaluator.evaluator_terms.fold.checkpoint = str(path)
    return cfg


def _af3_source_args(tmp_path: Path):
    cfg = _args(tmp_path)
    cfg.evaluator.evaluator_terms.fold._type = "alphafold3"
    return cfg


def test_selected_af3_without_runtime_fails_before_state_or_models(
    tmp_path: Path,
    monkeypatch,
):
    cfg = _af3_source_args(tmp_path)
    calls = []
    initializer_calls = []
    forbidden = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
        forbidden_calls=forbidden,
    )
    monkeypatch.setattr(
        builder_module.importlib.util,
        "find_spec",
        lambda name: None,
    )
    with pytest.raises(
        UnsupportedPortableNativeProfile,
        match="runtime alphafold3 source package has no directory origin",
    ):
        build_portable_native_recipe(
            cfg,
            math_factory=_math_factory,
            run_module=run_module,
        )
    assert calls == [("parse_arguments", None, True)]
    assert initializer_calls == []
    assert forbidden == []


@pytest.mark.parametrize(
    "changed_source",
    (
        "utils/base.py",
        "losses/confidence.py",
    ),
)
def test_resume_rejects_coarse_source_change_before_state_or_models(
    monkeypatch,
    tmp_path: Path,
    changed_source: str,
):
    project = tmp_path / "source"
    run_path = project / "run.py"
    run_path.parent.mkdir(parents=True)
    run_path.write_text("RUN = 1\n", encoding="utf-8")
    source_root = project / "astrolabe"
    for relative in (
        "utils/base.py",
        "losses/confidence.py",
    ):
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"VALUE = {relative!r}\n", encoding="utf-8")
    monkeypatch.setattr(run_module, "__file__", str(run_path))

    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"weights")
    first_cfg = _select_asset(_args(tmp_path), asset)
    first, _ = _build(
        monkeypatch,
        tmp_path,
        cfg=first_cfg,
        asset_paths={"weights": asset},
    )
    root = Path(first.args.out_dir)
    OmegaConf.save(
        run_config_lifecycle.build_persisted_run_config(first.args),
        root / "config.yaml",
    )
    (root / "provenance.json").write_text(
        '{"state":"failed"}\n',
        encoding="utf-8",
    )
    first.close()
    global_config.reset()

    (source_root / changed_source).write_text(
        f"VALUE = 'changed {changed_source}'\n",
        encoding="utf-8",
    )
    resume_cfg = OmegaConf.create(
        OmegaConf.to_container(first.args, resolve=False)
    )
    resume_cfg.out_dir = str(root)
    resume_cfg.recovery.resume = True
    calls = []
    initializer_calls = []
    forbidden = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
        forbidden_calls=forbidden,
    )
    with pytest.raises(
        ContractConflict,
        match="selected source changed",
    ):
        build_portable_native_recipe(
            resume_cfg,
            math_factory=_math_factory,
            asset_paths={"weights": asset},
            run_module=run_module,
        )
    assert calls == [("parse_arguments", root, False)]
    assert initializer_calls == []
    assert forbidden == []


def _selected_file_cfg(
    tmp_path: Path,
    *,
    kind: str,
    path: Path,
):
    cfg = _args(tmp_path)
    if kind == "homology":
        cfg.homologies = {"A": f"{path}:A"}
    elif kind == "loss":
        cfg.loss.loss_terms.source_tm = {
            "_type": "tmscore",
            "template_files": [str(path)],
        }
        cfg.stages.default.weighted_score_expression = "source_tm"
    elif kind == "user-ccd":
        cfg.user_ccd = str(path)
    elif kind == "evaluator-reference":
        cfg.evaluator.evaluator_terms.fold.initial_guess = {
            "enabled": True,
            "references": {
                "AAAA": {"path": str(path)},
            },
        }
    elif kind == "evaluator-constraint":
        cfg.evaluator.evaluator_terms.fold.constraint_path = str(path)
    else:
        raise AssertionError(kind)
    return cfg


@pytest.mark.parametrize(
    ("kind", "filename"),
    (
        ("homology", "selected.json"),
        ("loss", "selected.pdb"),
        ("user-ccd", "selected.cif"),
        ("evaluator-reference", "reference.pdb"),
        ("evaluator-constraint", "constraints.json"),
    ),
)
def test_resume_rejects_same_path_selected_file_content_change(
    monkeypatch,
    tmp_path: Path,
    kind: str,
    filename: str,
):
    selected_file = tmp_path / filename
    selected_file.write_bytes(b"selected-v1")
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"weights")
    cfg = _selected_file_cfg(
        tmp_path,
        kind=kind,
        path=selected_file,
    )
    cfg = _select_asset(cfg, asset)
    first, _ = _build(
        monkeypatch,
        tmp_path,
        cfg=cfg,
        asset_paths={"weights": asset},
    )
    root = Path(first.args.out_dir)
    OmegaConf.save(
        run_config_lifecycle.build_persisted_run_config(first.args),
        root / "config.yaml",
    )
    (root / "provenance.json").write_text(
        '{"state":"failed"}\n',
        encoding="utf-8",
    )
    first.close()
    global_config.reset()

    selected_file.write_bytes(b"selected-v2")
    resume_cfg = OmegaConf.create(
        OmegaConf.to_container(first.args, resolve=False)
    )
    resume_cfg.out_dir = str(root)
    resume_cfg.recovery.resume = True
    calls = []
    initializer_calls = []
    forbidden = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
        forbidden_calls=forbidden,
    )
    with pytest.raises(
        ContractConflict,
        match="selected asset content changed",
    ):
        build_portable_native_recipe(
            resume_cfg,
            math_factory=_math_factory,
            asset_paths={"weights": asset},
            run_module=run_module,
        )
    assert calls == [
        ("parse_arguments", root, False),
        ("prepare_pipeline_state", False),
    ]
    assert initializer_calls == [False]
    assert forbidden == []


def test_missing_selected_file_fails_before_state_preparation(
    monkeypatch,
    tmp_path: Path,
):
    missing = tmp_path / "missing.a3m"
    cfg = _args(tmp_path)
    cfg.homologies = {"A": str(missing)}
    calls = []
    initializer_calls = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
    )
    with pytest.raises(
        UnsupportedPortableNativeProfile,
        match="selected input dependency is missing",
    ):
        build_portable_native_recipe(
            cfg,
            math_factory=_math_factory,
            run_module=run_module,
        )
    assert calls == [("parse_arguments", None, True)]
    assert initializer_calls == []


def test_active_metropolis_temperature_remains_required(tmp_path: Path):
    cfg = _args(tmp_path)
    with open_dict(cfg):
        cfg.use_metropolis_acceptance = True
        del cfg.initial_temperature
    with pytest.raises(ConfigAttributeError, match="initial_temperature"):
        run_module.initialize_global_config(cfg)


def _tool_loss_cfg(tmp_path: Path, loss_type: str):
    cfg = _args(tmp_path)
    cfg.stages.default.weighted_score_expression = "plddt"
    if loss_type == "tmscore":
        template = tmp_path / "template.pdb"
        template.write_bytes(b"template\n")
        cfg.loss.loss_terms.explicit_tool = {
            "_type": "tmscore",
            "template_files": [str(template)],
        }
    elif loss_type == "min_dssp_fractions":
        cfg.loss.loss_terms.explicit_tool = {
            "_type": "min_dssp_fractions",
            "EHL_fractions": "0.2,0.2,0.2",
        }
    elif loss_type == "ananas_rmsd_raw":
        cfg.loss.loss_terms.explicit_tool = {
            "_type": "ananas_rmsd_raw",
            "point_group": "C",
            "order": 2,
        }
    else:
        raise AssertionError(loss_type)
    return cfg


@pytest.mark.parametrize(
    ("loss_type", "tool_key"),
    (
        ("tmscore", "usalign_path"),
        ("min_dssp_fractions", "dssp_path"),
        ("ananas_rmsd_raw", "ananas_path"),
    ),
)
def test_unbound_active_loss_executable_fails_before_state_or_models(
    monkeypatch,
    tmp_path: Path,
    loss_type: str,
    tool_key: str,
):
    cfg = _tool_loss_cfg(tmp_path, loss_type)
    setattr(cfg, tool_key, None)
    calls = []
    initializer_calls = []
    forbidden = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
        forbidden_calls=forbidden,
    )
    monkeypatch.setattr(
        builder_module.shutil,
        "which",
        lambda _name: None,
    )
    monkeypatch.delenv("GH_USALIGN", raising=False)
    monkeypatch.delenv("GH_DSSP", raising=False)
    monkeypatch.delenv("GH_ANANAS", raising=False)

    with pytest.raises(
        UnsupportedPortableNativeProfile,
        match=tool_key,
    ):
        build_portable_native_recipe(
            cfg,
            math_factory=_math_factory,
            run_module=run_module,
        )
    assert calls == [("parse_arguments", None, True)]
    assert initializer_calls == []
    assert forbidden == []


def test_selected_interpolation_failure_remains_actionable(
    monkeypatch,
    tmp_path: Path,
):
    cfg = _args(tmp_path)
    cfg.evaluator.evaluator_terms.fold.checkpoint = (
        "${missing_selected.asset.path}"
    )
    calls = []
    initializer_calls = []
    _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
    )
    with pytest.raises(
        UnsupportedPortableNativeProfile,
        match="selected|resolve",
    ):
        build_portable_native_recipe(
            cfg,
            math_factory=_math_factory,
            operation_hooks=_hooks(),
            run_module=run_module,
        )
    assert initializer_calls == []


def test_portable_decisions_require_typed_mutation_context_before_model_load(
    monkeypatch,
    tmp_path: Path,
):
    asset = tmp_path / "selected.pt"
    asset.write_bytes(b"selected-asset")
    cfg = _select_asset(_args(tmp_path), asset)
    calls = []
    initializer_calls = []
    evaluator_loads, mutator_loads = _install_run_module(
        monkeypatch,
        tmp_path,
        calls=calls,
        initializer_calls=initializer_calls,
    )
    hooks = _hooks()
    hooks["mutate"] = NativeOperationHooks(
        configure=_mutator_hook,
        identity="test/portable-builder/mutate-without-context/v1",
    )

    with pytest.raises(
        UnsupportedPortableNativeProfile,
        match="MutationContextPolicy",
    ):
        build_portable_native_recipe(
            cfg,
            operation_hooks=hooks,
            asset_paths={"weights": asset},
            run_module=run_module,
        )

    assert evaluator_loads.loads == 0
    assert mutator_loads.loads == 0


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda args: args.stages.default.update(
                {"transition_consistency_gate": {"enabled": True}}
            ),
            "transition controls",
        ),
        (
            lambda args: setattr(args, "enable_pyrosetta", True),
            "PyRosetta",
        ),
        (
            lambda args: setattr(args, "skip_complex_poses", False),
            "skip_complex_poses",
        ),
        (
            lambda args: args.initializer.update({"mode": "dplm"}),
            "paid-initializer",
        ),
        (
            lambda args: args.mutator.update({"stack_pre_update": True}),
            "stack_pre_update",
        ),
        (
            lambda args: setattr(
                args,
                "search",
                {"algorithm": "branching", "owner": "other"},
            ),
            "search controls",
        ),
    ],
)
def test_unsupported_capabilities_fail_static_preflight(
    tmp_path: Path,
    mutation,
    message: str,
):
    args = _args(tmp_path)
    mutation(args)
    with pytest.raises(UnsupportedPortableNativeProfile, match=message):
        validate_portable_native_profile(args, run_module)

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.native_registry import (
    NativeComponentContext,
    NativeOperationHooks,
)
from astrolabe.design.runtime import ContractConflict, Runtime
from astrolabe.design.native_support import NativeBindings
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import (
    Assignment,
    Polymer,
    SamplingPolicy,
    key_for,
    make_candidate,
    make_system,
)
from astrolabe.evaluators.registry import EvaluatorRegistry
from astrolabe.mutators.registry import MutatorRegistry


JSON = JSONCodec()


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch):
    monkeypatch.setattr(EvaluatorRegistry, "_registry", dict(EvaluatorRegistry._registry))
    monkeypatch.setattr(MutatorRegistry, "_registry", dict(MutatorRegistry._registry))
    monkeypatch.setattr(
        EvaluatorRegistry,
        "_operation_factories",
        dict(EvaluatorRegistry._operation_factories or {}),
    )
    monkeypatch.setattr(
        MutatorRegistry,
        "_operation_factories",
        dict(MutatorRegistry._operation_factories or {}),
    )
    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("mutable_protomers", {})
    global_config.init_const("named_files", {})
    global_config.init_const("segment_manager", SegmentManager())
    yield
    global_config.reset()


def _sampling(data: DataStore) -> SamplingPolicy:
    return SamplingPolicy(
        key_for("sampling/policy"),
        data.put({"mutation_count": 1}, JSON),
    )


def _minimal_bindings(tmp_path: Path) -> NativeBindings:
    data = DataStore(tmp_path / "data")
    topology = data.put({"topology": "single"}, JSON)
    system = make_system(("A",), (), topology)
    candidate = make_candidate(
        system,
        (Assignment("A", Polymer("protein", ("A",), ())),),
    )
    return NativeBindings(
        SimpleNamespace(),
        SimpleNamespace(system=system, candidate=candidate),
        data,
        tmp_path / "work",
    )


def _context(
    bindings: NativeBindings,
    *,
    evaluator_terms=None,
    mutator_terms=None,
    schemas=None,
    operation_hooks=None,
) -> NativeComponentContext:
    evaluator_conf = (
        OmegaConf.create({"evaluator_terms": evaluator_terms})
        if evaluator_terms is not None
        else None
    )
    mutator_conf = (
        OmegaConf.create({"mutator_terms": mutator_terms})
        if mutator_terms is not None
        else None
    )
    return NativeComponentContext(
        bindings=bindings,
        validated_evaluator_conf=evaluator_conf,
        validated_mutator_conf=mutator_conf,
        raw_model_results_dir=bindings.work_root / "raw",
        sampling_policy=_sampling(bindings.data),
        options_schemas=schemas or {},
        operation_hooks=operation_hooks or {},
    )


def test_unknown_registry_name_and_untyped_options_fail_before_load(tmp_path, monkeypatch):
    bindings = _minimal_bindings(tmp_path)
    loads = []

    def fake_factory(*args, **kwargs):
        loads.append("load")
        raise AssertionError("factory must not run")

    monkeypatch.setitem(EvaluatorRegistry._registry, "native_fake", fake_factory)
    context = _context(
        bindings,
        evaluator_terms={"fold": {"_type": "native_fake"}},
    )
    with pytest.raises(ValueError, match="Unknown EvaluatorRegistry"):
        EvaluatorRegistry.build_operation(
            "missing",
            alias="fold",
            options={},
            context=context,
        )
    with pytest.raises(ValueError, match="explicit options schema"):
        EvaluatorRegistry.build_operation(
            "native_fake",
            alias="fold",
            options={"unknown": True},
            context=context,
        )
    assert loads == []


def test_explicit_options_schema_is_required_and_validated_before_load(tmp_path, monkeypatch):
    bindings = _minimal_bindings(tmp_path)
    loads = []

    def fake_factory(*args, **kwargs):
        loads.append("load")
        raise AssertionError("factory must not run during build")

    monkeypatch.setitem(EvaluatorRegistry._registry, "native_schema", fake_factory)
    context = _context(
        bindings,
        evaluator_terms={"fold": {"_type": "native_schema"}},
        schemas={
            "fold": {
                "type": "object",
                "properties": {"temperature": {"type": "number"}},
                "required": ["temperature"],
                "additionalProperties": False,
            }
        },
    )
    operation = EvaluatorRegistry.build_operation(
        "native_schema",
        alias="fold",
        options={"temperature": 0.25},
        context=context,
    )
    assert operation.descriptor.options_schema.effective_options_json == (
        '{"temperature":0.25}'
    )
    with pytest.raises(Exception, match="unknown|Additional properties"):
        EvaluatorRegistry.build_operation(
            "native_schema",
            alias="fold",
            options={"temperature": 0.25, "unexpected": True},
            context=context,
        )
    assert loads == []


def test_registered_families_stay_unloaded_and_reject_missing_required_assets(
    tmp_path, monkeypatch,
):
    from astrolabe.configuration import load_composed_config

    monkeypatch.chdir(tmp_path)
    bindings = _minimal_bindings(tmp_path)
    import astrolabe.evaluators.utils  # noqa: F401
    import astrolabe.mutators.base  # noqa: F401

    cfg = load_composed_config(Path(__file__).resolve().parents[1] / "config/base.yaml")
    assets = tmp_path / "assets"
    assets.mkdir()
    # Path-only fixtures satisfy cold asset hashing, never native model loading.
    for relative in (
        "weights.bin", "af3.bin", "params/params_model_3_multimer_v3.npz",
        "global_label_membrane_mpnn_v_48_020.pt", "ligandmpnn_v_32_020_25.pt",
        "per_residue_label_membrane_mpnn_v_48_020.pt", "proteinmpnn_v_48_020.pt",
        "solublempnn_v_48_020.pt", "checkpoints/best.ckpt", ".hydra/config.yaml", "checkpoint_best.pt",
        "potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt",
        "params/carbondesign_default.ckpt",
        "config/config_model_mrf_pair_enable_esm_sc.json", "config/config_data_mrf2.json",
    ):
        path = assets / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake CPU registry asset; never loaded")
    for key in (
        "alphafold", "alphafold3", "boltz", "opendde", "ligandmpnn",
        "proton_pottsmpnn", "surfdesign", "surfpro", "rfd4",
    ):
        cfg.weight_path[key] = str(assets)
    cfg.weight_path.rf3 = cfg.weight_path.protenix = str(assets / "weights.bin")
    cfg.rhofold.checkpoint = str(assets / "weights.bin")
    cfg.carbondesign.repo_path = str(assets)
    cfg.subprocess_envs.rfd4.repo_path = str(assets)
    missing_source = tmp_path / "missing-mol1-source"
    cfg.evaluator.mol1.repo_path = str(missing_source)
    context = NativeComponentContext(
        bindings=bindings,
        validated_evaluator_conf=cfg.evaluator,
        validated_mutator_conf=cfg.mutator,
        raw_model_results_dir=bindings.work_root / "raw",
        sampling_policy=_sampling(bindings.data),
    )
    for name in EvaluatorRegistry.list_available():
        cfg.evaluator.evaluator_terms = {"selected": {"_type": name}}
        if name.casefold() in {"mol1", "mol-1"}:
            with pytest.raises(FileNotFoundError) as error:
                EvaluatorRegistry.build_operation(
                    name, alias="selected", options={}, context=context,
                )
            assert Path(error.value.filename) == missing_source
            continue
        operation = EvaluatorRegistry.build_operation(
            name,
            alias="selected",
            options={},
            context=context,
        )
        assert operation.descriptor.alias == "selected"
        assert operation.owner._value is None

    for name in MutatorRegistry.list_available():
        cfg.mutator.mutator_terms = {"selected": {"_type": name}}
        operation = MutatorRegistry.build_operation(
            name,
            alias="selected",
            options={},
            context=context,
        )
        assert operation.descriptor.alias == "selected"
        assert operation.owner._value is None


def _evaluator_configure(_model, _request):
    return {"hook": "evaluator"}


def _mutator_configure(
    _model,
    runtime_config,
    *,
    request,
    sample,
    step,
    work_root,
):
    del request, sample, step, work_root
    return {**runtime_config, "hook": "mutator"}


def _changed_evaluator_configure(_model, _request):
    return {"hook": "evaluator", "revision": 2}


def test_hook_identity_and_source_changes_descriptors_and_block_old_resume(
    tmp_path, monkeypatch,
):
    bindings = _minimal_bindings(tmp_path)

    def fake_evaluator(*args, **kwargs):
        raise AssertionError("descriptor checks must not construct models")

    def fake_mutator(*args, **kwargs):
        raise AssertionError("descriptor checks must not construct models")

    monkeypatch.setitem(EvaluatorRegistry._registry, "native_resume_evaluator", fake_evaluator)
    MutatorRegistry.register("native_resume_mutator", fake_mutator)

    def build(evaluator_hook, mutator_hook):
        context = _context(
            bindings,
            evaluator_terms={
                "fold": {"_type": "native_resume_evaluator"},
            },
            mutator_terms={
                "mutate": {"_type": "native_resume_mutator"},
            },
            operation_hooks={
                "fold": evaluator_hook,
                "mutate": mutator_hook,
            },
        )
        return (
            EvaluatorRegistry.build_operation(
                "native_resume_evaluator",
                alias="fold",
                options={},
                context=context,
            ),
            MutatorRegistry.build_operation(
                "native_resume_mutator",
                alias="mutate",
                options={},
                context=context,
            ),
        )

    original = build(
        NativeOperationHooks(
            configure=_evaluator_configure,
            identity="test/resume/evaluator/v1",
        ),
        NativeOperationHooks(
            configure=_mutator_configure,
            identity="test/resume/mutator/v1",
        ),
    )
    changed_identity = build(
        NativeOperationHooks(
            configure=_evaluator_configure,
            identity="test/resume/evaluator/v2",
        ),
        NativeOperationHooks(
            configure=_mutator_configure,
            identity="test/resume/mutator/v2",
        ),
    )
    changed_source = build(
        NativeOperationHooks(
            configure=_changed_evaluator_configure,
            identity="test/resume/evaluator/v1",
        ),
        NativeOperationHooks(
            configure=_mutator_configure,
            identity="test/resume/mutator/v1",
        ),
    )

    assert (
        changed_identity[0].descriptor.identity
        != original[0].descriptor.identity
    )
    assert (
        changed_source[0].descriptor.identity
        != original[0].descriptor.identity
    )
    assert (
        changed_identity[1].descriptor.identity
        != original[1].descriptor.identity
    )

    runtime_root = tmp_path / "runtime"
    runtime = Runtime((original[0],), root=runtime_root, data=bindings.data)
    runtime.close()
    for changed in (
        changed_identity[0],
        changed_source[0],
    ):
        with pytest.raises(ContractConflict, match="scientific contract"):
            Runtime((changed,), root=runtime_root, data=bindings.data)

    mutator_runtime_root = tmp_path / "mutator-runtime"
    mutator_runtime = Runtime(
        (original[1],),
        root=mutator_runtime_root,
        data=bindings.data,
    )
    mutator_runtime.close()
    with pytest.raises(ContractConflict, match="scientific contract"):
        Runtime(
            (changed_identity[1],),
            root=mutator_runtime_root,
            data=bindings.data,
        )


def test_hook_without_source_fails_before_model_construction(tmp_path, monkeypatch):
    bindings = _minimal_bindings(tmp_path)
    loads = []

    def fake_evaluator(*args, **kwargs):
        loads.append("load")
        raise AssertionError("source validation must precede construction")

    monkeypatch.setitem(EvaluatorRegistry._registry, "native_builtin_hook", fake_evaluator)
    context = _context(
        bindings,
        evaluator_terms={"fold": {"_type": "native_builtin_hook"}},
        operation_hooks={
            "fold": NativeOperationHooks(
                configure=len,
                identity="test/hook/builtin/v1",
            )
        },
    )
    with pytest.raises(ValueError, match="source is unavailable"):
        EvaluatorRegistry.build_operation(
            "native_builtin_hook",
            alias="fold",
            options={},
            context=context,
        )
    assert loads == []


def test_invoker_hook_identity_is_required_with_callback():
    with pytest.raises(ValueError, match="invoke and invoke_identity"):
        NativeOperationHooks(
            configure=_evaluator_configure,
            identity="test/invoker/configure/v1",
            invoke=lambda evaluator, inputs, runtime_config: None,
        )
    with pytest.raises(ValueError, match="invoke and invoke_identity"):
        NativeOperationHooks(
            configure=_evaluator_configure,
            identity="test/invoker/configure/v1",
            invoke_identity="test/invoker/v1",
        )

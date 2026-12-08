from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap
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
    SequenceEntity,
    SamplingPolicy,
    key_for,
    make_candidate,
    make_system,
)
from astrolabe.evaluators.registry import EvaluatorRegistry
from astrolabe.mutators.registry import MutatorRegistry


JSON = JSONCodec()


def test_structure_initialization_metadata_matches_cold_and_registered_factories():
    # A fresh interpreter exercises startup before any test imports base.py.
    script = textwrap.dedent("""
        import ast
        import sys
        from unittest.mock import patch

        from astrolabe.config.mutator_config import mpnn_mutator_variant
        from astrolabe.mutators.registry import MutatorRegistry

        cases = [
            ("ligandmpnn", {}, True),
            (" GROUPED_LIGANDMPNN ", {}, True),
            ("mpnn", {}, True),
            ("mpnn", {"multistate": "logits"}, True),
            ("mpnn", {"backend": "proteinmpnn"}, True),
            ("mpnn", {"backend": "proteinmpnn", "multistate": "far_apart"}, False),
            ("mpnn", {"backend": "proteinmpnn", "multistate": "tied"}, False),
            ("mpnn", {"backend": "nemo"}, False),
            ("mpnn", {"backend": "membranempnn", "membrane_reference": "ref"}, False),
            ("proteinmpnn", {}, False),
            ("mpnn_logits", {}, False),
            ("mcmc", {}, False),
            ("rfd4", {}, False),
            ("unknown", {}, False),
        ]

        def check_queries():
            with patch.object(ast, "parse", side_effect=AssertionError("source parsing is forbidden")):
                for name, options, expected in cases:
                    assert MutatorRegistry.supports_structure_initialization(name, options) is expected, (name, options)

        assert "astrolabe.mutators.base" not in sys.modules
        check_queries()
        assert "astrolabe.mutators.base" not in sys.modules

        import astrolabe.mutators.base

        check_queries()
        for name, factory in MutatorRegistry._registry.items():
            if factory.__module__ == "astrolabe.mutators.base" and name != "mpnn":
                assert MutatorRegistry.supports_structure_initialization(name) is factory.initialization_from_structure, name
        for name, options, expected in cases:
            if name != "mpnn":
                continue
            variant = mpnn_mutator_variant(options)
            if variant == "mpnn_logits":
                variant = "ligandmpnn"
            assert MutatorRegistry.get(variant).initialization_from_structure is expected
        for backend in ("ligandmpnn", "mpnn_logits", "proteinmpnn", "rfd4"):
            assert f"astrolabe.mutators.{backend}" not in sys.modules, backend
    """)
    result = subprocess.run([sys.executable, "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name, declared", [("ligandmpnn", False), ("mcmc", True)])
def test_builtin_structure_initialization_metadata_cannot_drift(name, declared):
    from astrolabe.mutators.registry import register_mutator_factory

    def factory():
        raise AssertionError("metadata checks must not construct a model")

    factory.__module__ = "astrolabe.mutators.base"
    with pytest.raises(ValueError, match="does not match registry startup metadata"):
        register_mutator_factory(name, initialization_from_structure=declared)(factory)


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
    global_config.design_state.segment_manager = SegmentManager()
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
        (Assignment("A", SequenceEntity("protein", ("A",), ())),),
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

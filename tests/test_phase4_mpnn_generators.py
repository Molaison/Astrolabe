"""Phase 4 Wave A: MPNN mutator consolidation, registry safety, and NativeGenerator contracts."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.core.generation import GENERATOR_CAPABILITIES, NativeGenerator, generator_capabilities
from astrolabe.mutators.dplm import DPLMMutator
from astrolabe.mutators.dynamicmpnn import DynamicMPNNMutator
from astrolabe.mutators.ligandmpnn import GroupedLigandMPNNMutator, LigandMPNNMutator
from astrolabe.mutators.mpnn_common import (
    group_shared_protomer_features,
    preserve_selector_score_ledger,
    primary_features,
    resolve_single_designable_protein_chain,
    safe_group_name,
    segment_use_counts,
    split_residue_tokens,
    strip_private_features,
)
from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator, ProteinMPNNMutator
from astrolabe.mutators.registry import (
    DuplicateMutatorRegistrationError,
    MutatorRegistry,
    register_mutator_factory,
)
from astrolabe.mutators.rfd4 import RFD4Mutator
from astrolabe.mutators.rfd4_backend import RFD4Backend
from astrolabe.mutators.rfd4_types import GenerationRequest
from astrolabe.mutators.wrappers.dplm_runner import DPLMGenerationRequest, DPLMRunner


class _DummyRunner:
    def __init__(self):
        self.calls = []
        self.builtin_multichain = False

    def design_sequences(self, **kwargs):
        self.calls.append(kwargs)
        return {"sampling_probs": [[[1.0] + [0.0] * 19]]}

    def shutdown(self):
        return None


@pytest.mark.parametrize(
    "module_name",
    [
        "astrolabe.mutators.wrappers.surfdesign_daemon",
        "astrolabe.mutators.wrappers.surfdesign_runner",
        "astrolabe.mutators.wrappers.surfpro_daemon",
        "astrolabe.mutators.wrappers.surfpro_runner",
        "astrolabe.mutators.far_apart_tied_multitarget_ligandmpnn",
    ],
)
def test_dead_surf_and_far_apart_modules_removed(module_name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


def test_mpnn_factories_collapse_redundant_subclasses():
    runner = _DummyRunner()

    grouped = GroupedLigandMPNNMutator(runner)
    assert type(grouped) is LigandMPNNMutator
    assert grouped.grouped is True
    assert grouped.name == "GroupedLigandMPNN"

    protein = ProteinMPNNMutator(runner, enforce_mutation_num=True)
    assert type(protein) is LigandMPNNMutator
    assert protein.grouped is False
    assert protein.name == "ProteinMPNN"
    assert protein.enforce_mutation_num is True

    assert MultistateProteinMPNNMutator.__bases__ == (LigandMPNNMutator,)
    assert MultistateProteinMPNNMutator.multistate == "tied"

    dyn = DynamicMPNNMutator(runner)
    assert not hasattr(dyn, "_group_helper")
    assert isinstance(dyn._feature_helper, LigandMPNNMutator)

    dynamic_src = Path(sys.modules[DynamicMPNNMutator.__module__].__file__).read_text(encoding="utf-8")
    tree = ast.parse(dynamic_src)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        f"{node.module}.{alias.name}" if node.module else alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert not any("global_config" in name for name in imported)


def test_mpnn_common_helpers_pure_behavior():
    assert strip_private_features({"a": 1, "_hidden": 2}) == {"a": 1}
    assert primary_features({"pdb_path": "x.pdb", "supplemental_inputs": [1]}) == {"pdb_path": "x.pdb"}
    assert split_residue_tokens("A1 A2") == ["A1", "A2"]
    assert split_residue_tokens("") == []
    assert split_residue_tokens(None) == []
    assert split_residue_tokens(["B3", "B4"]) == ["B3", "B4"]
    assert safe_group_name("AB / CD", step=7) == "step_007_AB_CD"

    outer = {"record_mutator_selector_scores": True, "other": 1}
    merged = preserve_selector_score_ledger(outer, extra={"extra_key": 2})
    assert merged["extra_key"] == 2
    assert merged["mutator_selector_score_contexts"] is outer["mutator_selector_score_contexts"]

    global_config.reset()
    try:
        global_config.design_state.segment_manager = SegmentManager()
        a = Protomer("A", "ACDE", "p")
        b = Protomer("B", "A_1", "p")
        c = Protomer("C", "GGGG", "p")
        global_config.design_state.protomers.update(A=a, B=b, C=c)
        all_protomers = global_config.design_state.protomers
        segments = global_config.design_state.segments

        uses = segment_use_counts(all_protomers, segments)
        assert uses[id(segments["A_1"])] == 2
        assert uses[id(segments["C_1"])] == 1

        groups = group_shared_protomer_features(
            {
                "A": {"pdb_path": "a.pdb"},
                "C": {"pdb_path": "c.pdb"},
                "B": {"pdb_path": "b.pdb"},
            },
            protomers=all_protomers,
            segments=segments,
        )
        assert [[name for name, _ in group] for group in groups] == [["A", "B"], ["C"]]

        assert resolve_single_designable_protein_chain(
            "A",
            all_protomers=all_protomers,
            mutable_protomers={"A": a},
            error_message="single protein required",
        ) == ("A", "A")
        with pytest.raises(ValueError, match="single protein required"):
            resolve_single_designable_protein_chain(
                "AC",
                all_protomers=all_protomers,
                mutable_protomers={"A": a, "C": c},
                error_message="single protein required",
            )
    finally:
        global_config.reset()


def test_mutator_registry_rejects_duplicates_unless_overridden():
    key = "__phase4_test_mutator__"
    saved = dict(MutatorRegistry._registry)
    try:
        def factory_a():
            return "a"

        def factory_b():
            return "b"

        MutatorRegistry.register(key, factory_a)
        # Re-registering the exact same factory object is idempotent.
        MutatorRegistry.register(key.upper(), factory_a)

        with pytest.raises(DuplicateMutatorRegistrationError) as exc_info:
            MutatorRegistry.register(key.upper(), factory_b)
        assert isinstance(exc_info.value, ValueError)
        assert MutatorRegistry.get(key) is factory_a

        with pytest.raises(DuplicateMutatorRegistrationError):
            @register_mutator_factory(key)
            def factory_c():
                return "c"

        MutatorRegistry.register(key, factory_b, override=True)
        assert MutatorRegistry.get(key) is factory_b
    finally:
        MutatorRegistry._registry.clear()
        MutatorRegistry._registry.update(saved)


def test_rfd4_backend_adopts_native_generator_contract():
    assert issubclass(RFD4Backend, NativeGenerator)
    assert RFD4Backend.generation_backend == "rfd4"
    assert RFD4Backend.generation_request_type is GenerationRequest

    caps = generator_capabilities("rfd4", role="mutator")
    assert caps == GENERATOR_CAPABILITIES["rfd4"]
    assert caps.native_owner == "astrolabe.mutators.rfd4_backend.RFD4Backend"

    backend = RFD4Backend.__new__(RFD4Backend)
    assert backend.generation_capabilities == caps
    with pytest.raises(TypeError, match="GenerationRequest"):
        backend.generate({"not": "a request"})

    mutator = RFD4Mutator.__new__(RFD4Mutator)
    mutator.backend = backend
    assert mutator.generation_capabilities == caps


def test_dplm_runner_and_mutator_native_generator_contract(tmp_path, monkeypatch):
    assert issubclass(DPLMRunner, NativeGenerator)
    assert DPLMRunner.generation_backend == "dplm"
    assert DPLMRunner.generation_request_type is DPLMGenerationRequest
    assert not hasattr(DPLMRunner, "_load_cached_samples")
    assert not hasattr(DPLMRunner, "_store_cached_samples")

    mutator = DPLMMutator(
        python_bin=sys.executable,
        repo_path=str(tmp_path),
        work_dir=str(tmp_path / "work"),
        response_cache=False,
        response_cache_dir=str(tmp_path / "cache"),
        num_samples=2,
        daemon=True,
        prefetch_save=False,
        quality_filter_enable=False,
    )
    mutator.alias = "dplm"
    assert mutator.generation_capabilities == GENERATOR_CAPABILITIES["dplm"]
    assert mutator.runner.generation_capabilities == GENERATOR_CAPABILITIES["dplm"]

    with pytest.raises(TypeError, match="DPLMGenerationRequest"):
        mutator.runner.generate({"name": "A"})
    with pytest.raises(TypeError, match="mapping"):
        mutator.runner.generate(DPLMGenerationRequest(task="bad", seed=1))
    with pytest.raises(ValueError, match="name"):
        mutator.runner.generate(DPLMGenerationRequest(task={"masked_sequence": "A<mask>"}, seed=1))
    with pytest.raises(ValueError, match="masked_sequence"):
        mutator.runner.generate(DPLMGenerationRequest(task={"name": "A"}, seed=1))
    with pytest.raises(ValueError, match="integer"):
        mutator.runner.generate(
            DPLMGenerationRequest(task={"name": "A", "masked_sequence": "A<mask>"}, seed=True)
        )

    seen_requests = []

    def fake_daemon_infer(tasks, *, seed=None, receipts=None):
        seen_requests.append((tasks, seed))
        receipt = {"request_id": "req-1", "seed": seed, "samples": {tasks[0]["name"]: 2}}
        if receipts is not None:
            receipts.append(receipt)
        return {tasks[0]["name"]: ["ACDE", "AGDE"]}

    monkeypatch.setattr(mutator.runner, "_daemon_infer", fake_daemon_infer)

    retained, receipts, meta = mutator.compute_proposal_bank(
        assembly="A",
        sequence="AADE",
        mask_positions=[1],
        seed=42,
    )
    assert retained == [(0, "ACDE"), (1, "AGDE")]
    assert len(receipts) == 1 and receipts[0]["seed"] == 42
    assert meta["native_sample_count"] == 2
    assert seen_requests[-1][0][0]["masked_sequence"] == "A<mask>DE"
    assert seen_requests[-1][1] == 42

    # Legacy alias delegates through NativeGenerator.generate.
    raw, bank_receipts = mutator.runner.design_proposal_bank(
        {"name": "A", "masked_sequence": "A<mask>DE", "num_samples": 2},
        seed=99,
    )
    assert raw == ["ACDE", "AGDE"]
    assert bank_receipts[0]["seed"] == 99

    mutator.runner.daemon = False
    with pytest.raises(ValueError, match="daemon=true"):
        mutator.runner.generate(
            DPLMGenerationRequest(task={"name": "A", "masked_sequence": "A<mask>DE"}, seed=7)
        )

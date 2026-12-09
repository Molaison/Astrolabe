"""Systemic regression suite for Classes 4 and 5 (RuntimeContext isolation & process lifetime).

Covers audit items:
  - Class 4: AUD-P1-5, AUD-P1-7, AUD-P1-8, AUD-P1-9, AUD-P2-1..AUD-P2-13
  - Class 5: AUD-P2-14, AUD-P2-15
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.nonstandard_residues import NonstandardResidueDefinitions
from astrolabe.core.protomer_config_parser import Protomer, ProtomerTypes, SegmentManager
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    RuntimeState,
    bind_runtime_context,
    isolated_runtime_context,
    resolve_runtime_context,
    use_runtime_context,
)
from astrolabe.design.legacy import LegacyContext
from astrolabe.evaluators.scores import OverallScores, Scores
from astrolabe.initializers.structure import PreparedStructure, StructureSequenceInitializer
from astrolabe.losses.base import LossEngine, loss_registry
from astrolabe.losses.utils import LossMetadata
from astrolabe.mutators.wrappers import ligandmpnn_run, ligandmpnn_utils, proton_pottsmpnn_runner
from astrolabe.posthoc import refold as refold_mod
from astrolabe.runtime import (
    doctor,
    pipeline_driver,
    pipeline_eval,
    pipeline_init,
    pipeline_logging,
    pipeline_outputs,
    pipeline_setup,
)
from astrolabe.runtime.execution_audit import EvaluationJournal
from astrolabe.runtime.process_lifetime import (
    managed_process_scope,
    owned_process_group,
    spawn_managed_process,
    terminate_process_tree,
)
from astrolabe.design.repeats import RepeatRun
from astrolabe.selectors.hole import _HolePositionSelector
from astrolabe.selectors.hotspot import HotspotAliasPositionSelector
from astrolabe.selectors.utils import SelectorRuntimeContext
from astrolabe.structure_processors import autodock
from astrolabe.structure_processors import base as sp_base
from astrolabe.structure_processors.haddock3 import HADDOCK3NucleicDockingProcessor
from astrolabe.structure_processors.peptide_docker import create_hotspot_mask


REPO_ROOT = Path(__file__).resolve().parents[1]


def _new_isolated_context(tmp_path: Path, name: str) -> ActiveRuntimeContext:
    state = RuntimeState()
    ctx = ActiveRuntimeContext.from_runtime_context(state)
    out_dir = tmp_path / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx.runtime_resources.out_dir = out_dir
    ctx.runtime_resources.is_debug = False
    ctx.runtime_resources.enable_pyrosetta = False
    ctx.runtime_resources.skip_complex_poses = True
    ctx.mutation_policy.excluded_amino_acids = []
    ctx.decision_policy.initial_temperature = 0.0
    ctx.decision_policy.use_metropolis_acceptance = False
    ctx.design_state.protomers = {}
    ctx.design_state.segments = {}
    ctx.design_state.mutable_protomers = {}
    ctx.design_state.segment_manager = SegmentManager()
    ctx.initializer_state.named_files = {}
    ctx.current_run_state.step = 0
    ctx.current_run_state.dynamic_binding_site = None
    return ctx


def _poison_global_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def _scores(name: str = "A", value: float = 0.8) -> Scores:
    return Scores(
        names=[name],
        overall=OverallScores(
            metrics={"plddt": {name: [value]}},
            units={"plddt": "fraction"},
        ),
    )


def _wait_for_pid(path: Path, *, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for pid file {path}")


def _wait_pid_dead(pid: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    raise AssertionError(f"Process {pid} still alive after cleanup")


# ---------------------------------------------------------------------------
# AUD-P1-5: pipeline_driver runner proxy is a real ModuleType anchored to run.py
# ---------------------------------------------------------------------------


def test_aud_p1_5_runner_proxy_is_module_anchored_to_run_py() -> None:
    from astrolabe.design.portable_native_builder import source_manifest

    hook_called: list[str] = []
    proxy = pipeline_driver._resolve_runner_proxy(
        None, {"parse_arguments": lambda: hook_called.append("ok")}
    )
    assert isinstance(proxy, ModuleType)
    source_path = Path(inspect.getsourcefile(proxy) or "").resolve()
    assert source_path.samefile(REPO_ROOT / "run.py")
    manifest = source_manifest(proxy)
    assert manifest
    proxy.parse_arguments()
    assert hook_called == ["ok"]


# ---------------------------------------------------------------------------
# AUD-P1-7: LossEngine binds self.runtime_context for both cache key & callback
# ---------------------------------------------------------------------------


def test_aud_p1_7_loss_engine_binds_own_context_for_cache_and_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.design_state.protomers = {
        "A": SimpleNamespace(sequence="AAAA", mutated_sequence="AAAA"),
    }
    ctx_b.design_state.protomers = {
        "A": SimpleNamespace(sequence="GGGG", mutated_sequence="GGGG"),
    }
    _poison_global_context(monkeypatch)

    seen_contexts: list[str] = []

    def _probe_loss(_scores, label="p"):
        active = resolve_runtime_context()
        seq = active.protomers["A"].mutated_sequence
        seen_contexts.append(f"{label}:{seq}")
        return 1.0 if seq == "GGGG" else 99.0

    monkeypatch.setitem(loss_registry._loss_functions, "_test_ctx_probe", _probe_loss)
    monkeypatch.setitem(
        loss_registry._metadata,
        "_test_ctx_probe",
        LossMetadata(name="_test_ctx_probe", optional_params=["label"]),
    )
    engine_b = LossEngine(
        {
            "loss_terms": {
                "p1": {"_type": "_test_ctx_probe", "label": "p1"},
                "p2": {"_type": "_test_ctx_probe", "label": "p2"},
            }
        },
        runtime_context=ctx_b,
        validate_config=False,
    )
    engine_b.setup(
        "p1 + p2",
        early_stopping=None,
        acceptance_threshold=None,
        validate_config=False,
    )
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", "2")
    scores = _scores("A", 0.5)

    with use_runtime_context(ctx_a):
        token_1 = engine_b._score_cache_token(scores)
        total_1, per_term_1 = engine_b.compute_loss(scores, {})
        assert total_1 == pytest.approx(2.0)
        assert per_term_1["p1"] == pytest.approx(1.0)
        assert per_term_1["p2"] == pytest.approx(1.0)
        assert sorted(seen_contexts) == ["p1:GGGG", "p2:GGGG"]

        # Mutate ctx_a sequence: must NOT change ctx_b cache token.
        ctx_a.design_state.protomers["A"].mutated_sequence = "WWWW"
        assert engine_b._score_cache_token(scores) == token_1

        # Mutate ctx_b sequence: MUST invalidate ctx_b cache token.
        ctx_b.design_state.protomers["A"].mutated_sequence = "CCCC"
        assert engine_b._score_cache_token(scores) != token_1
        total_2, per_term_2 = engine_b.compute_loss(scores, {})
        assert total_2 == pytest.approx(198.0)
        assert per_term_2["p1"] == pytest.approx(99.0)
        assert per_term_2["p2"] == pytest.approx(99.0)


# ---------------------------------------------------------------------------
# AUD-P1-8: isolated_runtime_context & nested run_refold leave outer state intact
# ---------------------------------------------------------------------------


def test_aud_p1_8_isolated_context_and_nested_refold_preserve_outer_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = _new_isolated_context(tmp_path, "outer")
    outer.current_run_state.step = 42
    outer.design_state.protomers = {"OUTER": SimpleNamespace(sequence="MMMM")}
    _poison_global_context(monkeypatch)

    with use_runtime_context(outer):
        with isolated_runtime_context() as inner:
            assert inner.state is not outer.state
            assert inner.run_id != outer.run_id
            inner.current_run_state.step = 7
            inner.design_state.protomers = {"INNER": SimpleNamespace(sequence="AAAA")}
            assert resolve_runtime_context().state is inner.state

        assert resolve_runtime_context().state is outer.state
        assert outer.current_run_state.step == 42
        assert list(outer.design_state.protomers) == ["OUTER"]

        # Nested refold slot execution must also leave outer untouched.
        src_dir = tmp_path / "src_run"
        src_dir.mkdir(parents=True, exist_ok=True)
        model_dir = tmp_path / "af3_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "params.bin").write_bytes(b"ok")
        src_cfg = src_dir / "config.yaml"
        src_cfg.write_text(
            "seed: 1\n"
            "evaluator:\n"
            "  evaluator_terms:\n"
            "    AF3Alias:\n"
            "      _type: alphafold3\n"
            "  alphafold3:\n"
            f"    model_dir: {model_dir}\n",
            encoding="utf-8",
        )
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "task": "t1",
                    "run": "r1",
                    "step": 3,
                    "oligo": "A",
                    "seqs": {"A": "ACDE"},
                    "types": {"A": "protein"},
                    "homologies": {"A": None},
                    "src_run_dir": str(src_dir),
                    "src_config": str(src_cfg),
                    "needed_evaluators": ["af3"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        observed_slot_states: list[object] = []

        def _fake_construct_input(oligo_names, seed):
            active = resolve_runtime_context()
            observed_slot_states.append(active.state)
            assert active.state is not outer.state
            assert "A" in active.protomers
            assert "OUTER" not in active.protomers
            return {"A": SimpleNamespace(name="A", chains=[], rng_seeds=[seed])}

        def _fake_construct_evaluators(_cfg, out_root, oligo_names):
            class _FakeAF3:
                def evaluate(self, _inp, runtime_config=None, *, observe_output=None):
                    step_dir = Path(out_root) / "alphafold3" / "step_003_A"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    (step_dir / "a_model.cif").write_text("data_A\n", encoding="utf-8")
                    struct_dir = Path(out_root).parent / "structures"
                    struct_dir.mkdir(parents=True, exist_ok=True)
                    (struct_dir / "step_003_A_model.cif").write_text("data_A\n", encoding="utf-8")
                    return SimpleNamespace(
                        iptm={"A": [0.8]}, ptm={"A": [0.7]}, plddt={"A": [0.9]}
                    )

            return {"Alphafold3": _FakeAF3()}

        monkeypatch.setattr(refold_mod, "construct_standard_input", _fake_construct_input)
        monkeypatch.setattr(refold_mod, "_merge_backend_metrics_into_rows", lambda **_kw: None)
        monkeypatch.setattr(refold_mod, "construct_evaluators", _fake_construct_evaluators)

        summary = refold_mod.run_refold(
            manifest_jsonl=manifest,
            out_root=tmp_path / "refold_out",
            evaluators=["af3"],
        )
        assert summary["failed"] == 0, summary
        assert len(observed_slot_states) == 1
        assert outer.current_run_state.step == 42
        assert list(outer.design_state.protomers) == ["OUTER"]


# ---------------------------------------------------------------------------
# AUD-P1-9: Predockers & HADDOCK3 capture/bind owning context B, never leak to A
# ---------------------------------------------------------------------------


def test_aud_p1_9_predockers_and_haddock3_bind_owning_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.current_run_state.dynamic_binding_site = {"KEEP": {"binder": "A:1", "target": "B:1"}}
    ctx_b.current_run_state.dynamic_binding_site = None
    _poison_global_context(monkeypatch)

    seen_in_transform: list[object] = []

    class _FakeHaddock(HADDOCK3NucleicDockingProcessor):
        def __init__(self, **kwargs):
            sp_base.StructureProcessor.__init__(self, cache_enabled=False, **kwargs)
            self.update_dynamic_binding_site = True
            self._last_binding_site_specs_by_path = {}
            self._runtime_oligo_name = None

        def run(self, input_file: str, *, _on_dispatch=None) -> str:
            seen_in_transform.append(resolve_runtime_context().state)
            self._publish_dynamic_binding_site_spec(
                {"binder": "A:2", "target": "B:3", "mode": "contact"}
            )
            return input_file

    monkeypatch.setitem(sp_base.StructureProcessorRegistry._registry, "_test_haddock_ctx", _FakeHaddock)
    with use_runtime_context(ctx_a):
        sp_base.initialize_predockers(
            OmegaConf.create({"predocker_terms": {"h3": {"_type": "_test_haddock_ctx"}}}),
            runtime_context=ctx_b,
        )
        assert ctx_b.components.predockers["h3"]._runtime_context.state is ctx_b.state

        pdb_path = tmp_path / "in.pdb"
        pdb_path.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C\nEND\n")
        _paths, _result = sp_base._transform_structure_chain(
            ["h3"], {"AB": pdb_path}, runtime_context=ctx_b
        )

    assert seen_in_transform == [ctx_b.state]
    assert ctx_b.current_run_state.dynamic_binding_site == {
        "AB": {"binder": "A:2", "target": "B:3", "mode": "contact"}
    }
    assert ctx_a.current_run_state.dynamic_binding_site == {
        "KEEP": {"binder": "A:1", "target": "B:1"}
    }


# ---------------------------------------------------------------------------
# AUD-P2-1: Selectors (HOLE & Hotspot) bind one unified runtime context
# ---------------------------------------------------------------------------


def test_aud_p2_1_hole_and_hotspot_selectors_use_unified_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.current_run_state.step = 11
    ctx_b.current_run_state.step = 77
    ctx_a.runtime_resources.out_dir = tmp_path / "out_a"
    ctx_b.runtime_resources.out_dir = tmp_path / "out_b"
    _poison_global_context(monkeypatch)

    # 1. HotspotAliasPositionSelector binds its explicit runtime_context
    seen_alias_states: list[object] = []

    class _FakeProtomer:
        length = 4

        def select_residues_by_alias(self, alias: str):
            seen_alias_states.append(resolve_runtime_context().state)
            return np.array([1, 0, 1, 0], dtype=int)

    ctx_b.design_state.protomers = {"A": _FakeProtomer()}
    ctx_a.design_state.protomers = {"A": SimpleNamespace(length=4)}
    with use_runtime_context(ctx_a):
        hs = HotspotAliasPositionSelector(None, "site", runtime_context=ctx_b)
        sites = hs.select_positions()
    assert sites["A"].tolist() == [True, False, True, False]
    assert seen_alias_states == [ctx_b.state, ctx_b.state]

    # 2. _HolePositionSelector passes bound runtime_context into bound_selector_scan & out_dir
    captured_scan_calls: list[dict] = []

    def _fake_bound_selector_scan(step_dir, **kwargs):
        captured_scan_calls.append(
            {
                "step_dir": step_dir,
                "active_state": resolve_runtime_context().state,
                "runtime_context": kwargs.get("runtime_context"),
            }
        )
        return step_dir, step_dir / "aligned.pdb"

    monkeypatch.setattr("astrolabe.selectors.hole.bound_selector_scan", _fake_bound_selector_scan)
    monkeypatch.setattr("astrolabe.selectors.hole.load_channel_scan_summary", lambda _p: [])
    monkeypatch.setattr(
        "astrolabe.selectors.hole.channel_hole_metrics_from_scan_rows",
        lambda _rows, **_kw: {"best_channel_scan_id": "scan_1", "best_channel_min_radius": 2.0},
    )
    monkeypatch.setattr(
        "astrolabe.selectors.hole._load_reference_spheres",
        lambda _p: (np.zeros((1, 3), dtype=float), np.array([2.0], dtype=float)),
    )
    monkeypatch.setattr(
        "astrolabe.selectors.hole.PDBParser",
        lambda **_kw: SimpleNamespace(
            get_structure=lambda *_a: [
                {
                    "A": SimpleNamespace(
                        get_residues=lambda: [
                            SimpleNamespace(id=(" ", i + 1, " "), get_atoms=lambda: ())
                            for i in range(4)
                        ]
                    )
                }
            ]
        ),
    )

    sel = _HolePositionSelector(
        None,
        str(tmp_path / "ref.pdb"),
        str(tmp_path / "ref.sph"),
        ["A"],
        "best_channel",
        10.0,
        "hole",
        str(tmp_path / "rad.rad"),
        "any",
        runtime_context=SelectorRuntimeContext(
            protomers=ctx_b.protomers,
            out_dir=ctx_b.runtime_resources.out_dir,
            step=77,
            runtime_context=ctx_b,
        ),
    )
    fake_chain = SimpleNamespace(
        complex="AB",
        name="A",
        polymer_type="p",
        sequence="AAAA",
        key=("AB", "A"),
    )
    fake_context = SimpleNamespace(
        source="direct",
        evaluation_result=None,
        observed_chains=lambda: (fake_chain,),
        structures={"AB": tmp_path / "s.pdb"},
        complex_poses=None,
        _coordinate_source=lambda _asm: SimpleNamespace(path=tmp_path / "s.pdb", contents=b"END\n"),
    )
    sel._chain_mask = lambda residues, *_a: np.zeros(len(residues), dtype=bool)
    with use_runtime_context(ctx_a):
        sel._occurrence_masks(fake_context)
    assert len(captured_scan_calls) == 1
    assert captured_scan_calls[0]["active_state"] is ctx_b.state
    assert captured_scan_calls[0]["runtime_context"].state is ctx_b.state
    assert str(ctx_b.runtime_resources.out_dir) in str(captured_scan_calls[0]["step_dir"])
    assert "step_077" in str(captured_scan_calls[0]["step_dir"])


# ---------------------------------------------------------------------------
# AUD-P2-2: pipeline_init & StructureSequenceInitializer preserve runtime_context
# ---------------------------------------------------------------------------


def test_aud_p2_2_pipeline_init_preserves_explicit_runtime_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    _poison_global_context(monkeypatch)

    with bind_runtime_context(ctx_b):
        proto_b = Protomer(name="A", config="5-5", type="protein")
        ctx_b.design_state.protomers = {"A": proto_b}
        ctx_b.design_state.segments = dict(ctx_b.design_state.segment_manager.segments)
    with bind_runtime_context(ctx_a):
        proto_a = Protomer(name="A", config="3-3", type="protein")
        ctx_a.design_state.protomers = {"A": proto_a}
        ctx_a.design_state.segments = dict(ctx_a.design_state.segment_manager.segments)

    seen_states: list[object] = []

    class _DummyInit(StructureSequenceInitializer):
        def prepare_structure(self) -> PreparedStructure:
            seen_states.append(resolve_runtime_context().state)
            return PreparedStructure(path=tmp_path / "dummy.pdb", details={})

    with use_runtime_context(ctx_a):
        init_args = OmegaConf.create(
            {
                "out_dir": str(tmp_path / "init_out"),
                "initializer": {"kind": "rfd3", "rfd3": {"chain_map": {"A": "A"}}},
            }
        )
        init = _DummyInit(
            mode="rfd3",
            args=init_args,
            mutators={},
            segment_plan={"A": [("A_1", slice(0, 5), [0, 1, 2, 3, 4])]},
            mode_config={"chain_map": {"A": "A"}},
            runtime_context=ctx_b,
        )
        assert init._runtime_context.state is ctx_b.state
        assert init.segment_plan["A"][0][1] == slice(0, 5)

        summary = pipeline_init.apply_initializer(
            OmegaConf.create(
                {
                    "seed": 7,
                    "out_dir": str(tmp_path / "init_out"),
                    "initializer": {
                        "kind": "sequence_sampling",
                        "sampling": {"method": "aa_set", "aa_set": "W"},
                    },
                }
            ),
            runtime_context=ctx_b,
        )
        assert summary.mode == "sequence_sampling"
        assert ctx_b.design_state.segments["A_1"].sequence == "WWWWW"
        assert ctx_a.design_state.segments["A_1"].sequence != "WWWWW"


# ---------------------------------------------------------------------------
# AUD-P2-3 & AUD-P2-4: ligandmpnn_utils & proton_pottsmpnn_runner use scoped context
# ---------------------------------------------------------------------------


def test_aud_p2_3_ligandmpnn_reads_scoped_custom_ccd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_b.register_owner(
        "nonstandard_residues",
        NonstandardResidueDefinitions.from_aliases_and_ccd({}, "data_SCOPED_CCD"),
    )
    _poison_global_context(monkeypatch)

    seen_user_ccd: list[str | None] = []

    def _fake_cached_ccd(*, user_ccd=None):
        seen_user_ccd.append(user_ccd)
        return {"XAA": {"_chem_comp.type": ["L-PEPTIDE LINKING"]}}

    monkeypatch.setattr(ligandmpnn_utils, "cached_ccd", _fake_cached_ccd)
    with use_runtime_context(ctx_b):
        resnames = ligandmpnn_utils._peptide_linking_ccd_resnames()
        assert resnames == {"XAA"}
        assert ligandmpnn_run.LigandMPNN._resolve_user_ccd() == "data_SCOPED_CCD"
    assert seen_user_ccd == ["data_SCOPED_CCD"]


def test_aud_p2_4_proton_runner_registers_into_scoped_resource_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    registered: list[tuple[object, str]] = []
    ctx_b.components.resource_owner = SimpleNamespace(
        add=lambda obj, label: registered.append((obj, label))
    )
    _poison_global_context(monkeypatch)

    runner = SimpleNamespace()
    with use_runtime_context(ctx_b):
        proton_pottsmpnn_runner._register_runtime_owner(runner)
    assert registered == [(runner, "proton_pottsmpnn")]
    assert runner._runtime_owner is ctx_b.components.resource_owner


# ---------------------------------------------------------------------------
# AUD-P2-5 & AUD-P2-6: peptide_docker & autodock bind/pass owning runtime context
# ---------------------------------------------------------------------------


def test_aud_p2_5_peptide_docker_create_hotspot_mask_binds_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    _poison_global_context(monkeypatch)

    seen_states: list[object] = []

    class _FakeProto:
        length = 3

        def select_residues_by_alias(self, _alias):
            seen_states.append(resolve_runtime_context().state)
            return np.array([1, 0, 1], dtype=int)

    ctx_b.design_state.protomers = {"A": _FakeProto(), "B": _FakeProto()}
    ctx_a.design_state.protomers = {"A": SimpleNamespace(length=1), "B": SimpleNamespace(length=1)}

    with use_runtime_context(ctx_a):
        mask = create_hotspot_mask("AB", "site", runtime_context=ctx_b)
    assert mask.tolist() == [True, False, True, True, False, True]
    assert seen_states == [ctx_b.state, ctx_b.state]


def test_aud_p2_6_autodock_reads_step_from_self_runtime_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.current_run_state.step = 1
    ctx_b.current_run_state.step = 88
    _poison_global_context(monkeypatch)

    with use_runtime_context(ctx_a):
        assert autodock._current_step(ctx_b) == 88
        # Verify the exact callsite in autodock.py passes self._runtime_context
        source = (REPO_ROOT / "astrolabe/structure_processors/autodock.py").read_text(encoding="utf-8")
        assert '"step": _current_step(self._runtime_context)' in source


# ---------------------------------------------------------------------------
# AUD-P2-7: LegacyContext binds self.runtime_context for refresh_protomers & snapshots
# ---------------------------------------------------------------------------


def test_aud_p2_7_legacy_context_binds_own_context_during_apply_and_activate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")

    for ctx, seq in ((ctx_a, "AAAA"), (ctx_b, "CCCC")):
        with bind_runtime_context(ctx):
            proto = Protomer(name="A", config=seq, type="protein")
            ctx.design_state.protomers = {"A": proto}
            ctx.design_state.mutable_protomers = {"A": proto}
            ctx.design_state.segments = dict(ctx.design_state.segment_manager.segments)
            ctx.input_factory.covalent_bonds = None
            ctx.input_factory.cyclization = None
            ctx.input_factory.binding_site = None
            ctx.input_factory.chai_restraints = None
            ctx.input_factory.backend_constraint_ir = None
            ctx.register_owner(
                "nonstandard_residues",
                NonstandardResidueDefinitions.from_aliases_and_ccd({}, None),
            )
            ctx.current_run_state.num_tokens = {}

    refresh_states: list[object] = []
    orig_refresh = ctx_b.design_state.segment_manager.refresh_protomers

    def _tracked_refresh():
        refresh_states.append(resolve_runtime_context().state)
        return orig_refresh()

    ctx_b.design_state.segment_manager.refresh_protomers = _tracked_refresh
    _poison_global_context(monkeypatch)

    legacy_b = LegacyContext(runtime_context=ctx_b)
    with use_runtime_context(ctx_a):
        tr = legacy_b.capture_candidate(assemblies=["A"])
        var = tr.variables[0].identity
        from astrolabe.design.types import Assignment, SequenceEntity

        new_cand = tr.system.edit(
            tr.candidate,
            (Assignment(var, SequenceEntity(kind="protein", tokens=("G", "G", "G", "G"), modifications=())),),
        )
        with legacy_b.activate(new_cand, translation=tr):
            assert resolve_runtime_context().state is ctx_b.state
            assert ctx_b.design_state.protomers["A"].sequence == "GGGG"
            assert ctx_a.design_state.segments["A_1"].sequence == "AAAA"
        # Restored cleanly on exit without touching ctx_a
        assert ctx_b.design_state.segments["A_1"].sequence == "CCCC"
        assert ctx_a.design_state.protomers["A"].sequence == "AAAA"
    assert refresh_states == [ctx_b.state]


# ---------------------------------------------------------------------------
# AUD-P2-8: pipeline_setup works end-to-end on a non-global explicit RuntimeState
# ---------------------------------------------------------------------------


def test_aud_p2_8_pipeline_setup_succeeds_on_non_global_runtime_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated = RuntimeState()
    ctx = ActiveRuntimeContext.from_runtime_context(isolated)
    _poison_global_context(monkeypatch)

    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "run_iso"),
            "raw_model_results_dir": str(tmp_path / "run_iso" / "raw"),
            "seed": 13,
            "steps": 2,
            "is_debug": False,
            "enable_pyrosetta": False,
            "skip_complex_poses": True,
            "exclude_AA": [],
            "initial_temperature": 0.0,
            "use_metropolis_acceptance": False,
            "covalent_bonds": None,
            "binding_site": None,
            "chai_restraints": None,
            "cyclization": None,
            "homologies": {},
            "seqs": {"A": "ACDE"},
            "types": {"A": "protein"},
            "mutator": {"mutator_terms": {"rand": {"_type": "random"}}},
            "evaluator": {"evaluator_terms": {"stub": {"_type": "esmfold"}}},
            "loss": {"loss_terms": {"plddt": {"_type": "plddt"}}},
            "stages": {
                "default": {
                    "mutators": {"rand": 1.0},
                    "evaluator": "stub",
                    "oligo": ["A"],
                    "mutation_num": 1,
                    "weighted_score_expression": "plddt",
                }
            },
        }
    )

    prepared = pipeline_setup.prepare_pipeline_state(cfg, runtime_context=ctx)
    assert prepared.runtime_context.state is isolated
    # Previously raised "not the active run" on non-global RuntimeState.
    with bind_runtime_context(ctx):
        prepared.begin_initialization()
    assert prepared.initialization_state == "initializing"


# ---------------------------------------------------------------------------
# AUD-P2-9: Multi-repeat inside use_runtime_context isolates run_id/candidate_id
# ---------------------------------------------------------------------------


def test_aud_p2_9_multi_repeat_isolates_each_repeat_and_rejects_shared_explicit_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = _new_isolated_context(tmp_path, "outer")
    outer.current_run_state.step = 99
    _poison_global_context(monkeypatch)

    seen: list[tuple[int, int]] = []
    planned = [
        RepeatRun(index=0, total=2, seed=11, output=tmp_path / "r1"),
        RepeatRun(index=1, total=2, seed=22, output=tmp_path / "r2"),
    ]
    def _record_repeat(_cfg, explicit_core=None):
        active = resolve_runtime_context()
        initial_step = active.current_run_state.step
        active.current_run_state.step = 55
        seen.append((active.run_id, initial_step))

    hooks = {
        "validate_execution_selection": lambda _cfg: None,
        "install_handlers": lambda: None,
        "dispatch_selected_search": lambda _cfg, _rep: False,
        "stop_requested": lambda: False,
        "materialize_repeat": lambda _base, rep: OmegaConf.create(
            {"seed": rep.seed, "repeat": rep.number}
        ),
        "_run_pipeline": _record_repeat,
    }

    with use_runtime_context(outer):
        pipeline_driver._run_repeats_owned(
            OmegaConf.create({}),
            planned_repeats=planned,
            hooks=hooks,
        )

    assert len(seen) == 2
    assert seen[0][0] != seen[1][0]
    assert seen[0][0] != outer.run_id
    assert seen[1][0] != outer.run_id
    assert seen[0][1] == 0 and seen[1][1] == 0
    assert outer.current_run_state.step == 99

    # Explicit shared runtime_context across multiple repeats must fail closed.
    with pytest.raises(ValueError, match="cannot be shared across multiple repeats"):
        pipeline_driver._run_repeats_owned(
            OmegaConf.create({}),
            planned_repeats=planned,
            runtime_context=outer,
            hooks=hooks,
        )


# ---------------------------------------------------------------------------
# AUD-P2-10 & AUD-P2-11: Unified hook ContextVar & finish_run_provenance binding
# ---------------------------------------------------------------------------


def test_aud_p2_10_and_p2_11_unified_hooks_and_provenance_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert pipeline_eval._ACTIVE_EVAL_HOOKS is pipeline_setup._ACTIVE_PIPELINE_HOOKS

    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.components.decisions = SimpleNamespace(tag="a")
    ctx_a.components.evaluation_journal = EvaluationJournal(run_id="a")
    decisions_b = SimpleNamespace(tag="b")
    journal_b = EvaluationJournal(run_id="b")
    ctx_b.components.decisions = decisions_b
    ctx_b.components.evaluation_journal = journal_b
    _poison_global_context(monkeypatch)

    audited: list[dict] = []
    monkeypatch.setattr(
        pipeline_logging.run_config_lifecycle,
        "finish_run_provenance",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        pipeline_logging,
        "write_execution_audit",
        lambda out_dir, *, status, decisions, journal: audited.append(
            {
                "out_dir": out_dir,
                "status": status,
                "decisions": decisions,
                "journal": journal,
            }
        ),
    )

    args = SimpleNamespace(out_dir=tmp_path / "ctx_b")
    with use_runtime_context(ctx_a):
        pipeline_driver._finish_run_provenance(args, "completed", runtime_context=ctx_b)
    assert len(audited) == 1
    assert audited[0]["status"] == "completed"
    assert audited[0]["decisions"] is decisions_b
    assert audited[0]["journal"] is journal_b


# ---------------------------------------------------------------------------
# AUD-P2-12 & AUD-P2-13: ensure_evaluation_complex_poses binds B & honors run hook
# ---------------------------------------------------------------------------


def test_aud_p2_12_and_p2_13_complex_poses_binds_context_and_honors_run_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_a = _new_isolated_context(tmp_path, "ctx_a")
    ctx_b = _new_isolated_context(tmp_path, "ctx_b")
    ctx_a.runtime_resources.enable_pyrosetta = False
    ctx_b.runtime_resources.enable_pyrosetta = True
    _poison_global_context(monkeypatch)

    hook_states: list[object] = []

    def _custom_needs(_args, _result, _loss_computer):
        hook_states.append(resolve_runtime_context().state)
        return False

    monkeypatch.setattr(run, "_evaluation_result_needs_complex_poses", _custom_needs)
    args = SimpleNamespace(enable_pyrosetta=True, skip_complex_poses=False)
    scores = _scores("A", 0.5)

    with use_runtime_context(ctx_a):
        # Via run wrapper -> pipeline_eval -> pipeline_outputs
        out = pipeline_eval._ensure_evaluation_complex_poses(
            args,
            scores,
            runtime_context=ctx_b,
            hooks={"_evaluation_result_needs_complex_poses": run._evaluation_result_needs_complex_poses},
        )
    assert out is scores
    assert hook_states == [ctx_b.state]

    # Direct pipeline_outputs call binds ctx_b around setup_extra_residues and ComplexPoses
    setup_states: list[object] = []
    pose_states: list[object] = []
    monkeypatch.setattr(
        pipeline_outputs,
        "setup_extra_residues",
        lambda **_kw: setup_states.append(resolve_runtime_context().state),
    )

    class _FakeComplexPoses:
        @staticmethod
        def construct_complex_poses(_eval_result):
            pose_states.append(resolve_runtime_context().state)
            return SimpleNamespace(poses={})

    pdb_file = tmp_path / "x.pdb"
    pdb_file.write_text("END\n", encoding="utf-8")
    scores.artifacts.structures["A"] = pdb_file
    with use_runtime_context(ctx_a):
        pipeline_outputs.ensure_evaluation_complex_poses(
            args,
            scores,
            runtime_context=ctx_b,
            complex_poses_cls=_FakeComplexPoses,
            needs_complex_poses_fn=lambda _a, _r, _lc: True,
        )
    assert setup_states == [ctx_b.state]
    assert pose_states == [ctx_b.state]


# ---------------------------------------------------------------------------
# AUD-P2-14: Process-group ownership & leader-exited descendant cleanup
# ---------------------------------------------------------------------------


def test_aud_p2_14_leader_exited_still_kills_owned_group_and_refuses_unowned(
    tmp_path: Path,
) -> None:
    # 1. start_new_session=False records no owned PGID and refuses killpg
    child_no_session = spawn_managed_process(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=False,
    )
    try:
        assert owned_process_group(child_no_session) is None
        with pytest.raises(RuntimeError, match="start_new_session=False"):
            terminate_process_tree(child_no_session, timeout=0.5, process_group=True)
    finally:
        terminate_process_tree(child_no_session, timeout=2.0)

    # 2. start_new_session=True records owned PGID and kills live grandchild even after leader exits
    grandchild_pid_file = tmp_path / "gc.pid"
    leader_script = (
        "import signal, subprocess, sys\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(gc.pid))\n"
        "sys.exit(0)\n"
    )
    leader = spawn_managed_process(
        [sys.executable, "-c", leader_script, str(grandchild_pid_file)],
        start_new_session=True,
    )
    gc_pid = None
    try:
        assert owned_process_group(leader) == leader.pid
        gc_pid = _wait_for_pid(grandchild_pid_file)
        # Reap the leader completely BEFORE calling terminate_process_tree
        assert leader.wait(timeout=5.0) == 0
        assert leader.poll() == 0
        os.kill(gc_pid, 0)  # grandchild is still alive!

        rc = terminate_process_tree(leader, timeout=0.25, process_group=True)
        assert rc == 0
        _wait_pid_dead(gc_pid)
        # Idempotent second call
        assert terminate_process_tree(leader, timeout=0.25, process_group=True) == 0
    finally:
        if gc_pid is not None:
            try:
                os.kill(gc_pid, 9)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------------------
# AUD-P2-15: Cleanup failure never masks primary RAPiDock probe error
# ---------------------------------------------------------------------------


def test_aud_p2_15_doctor_probe_preserves_primary_error_when_cleanup_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon_script = tmp_path / "bad_rapidock_daemon.py"
    daemon_script.write_text(
        "import json, sys, time\n"
        "sys.stdin.readline()\n"
        "print(json.dumps({'type': 'unexpected', 'id': 'wrong'}), flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "astrolabe.structure_processors.wrappers.default_rapidock_daemon_script_path",
        lambda: daemon_script,
    )

    real_terminate = doctor.terminate_process_tree
    spawned_procs: list[object] = []
    real_spawn = doctor.spawn_managed_process

    def _recording_spawn(*args, **kwargs):
        proc = real_spawn(*args, **kwargs)
        spawned_procs.append(proc)
        return proc

    def _failing_terminate(proc, **kwargs):
        # Simulate cleanup TimeoutExpired after real process cleanup
        real_terminate(proc, timeout=1.0, process_group=True)
        raise subprocess.TimeoutExpired(cmd="rapidock-daemon", timeout=5.0)

    monkeypatch.setattr(doctor, "spawn_managed_process", _recording_spawn)
    monkeypatch.setattr(doctor, "terminate_process_tree", _failing_terminate)

    with pytest.raises(RuntimeError, match="Unexpected RAPiDock daemon ping response") as exc_info:
        doctor._probe_rapidock_daemon(
            python_bin=sys.executable,
            repo_path=str(tmp_path),
            model_dir=str(tmp_path),
            ckpt="ckpt.pt",
        )

    notes = getattr(exc_info.value, "__notes__", [])
    assert any("TimeoutExpired" in note for note in notes)
    formatted = doctor._format_exception_with_notes(exc_info.value)
    assert "Unexpected RAPiDock daemon ping response" in formatted
    assert "TimeoutExpired" in formatted
    assert len(spawned_procs) == 1

    # Also verify managed_process_scope DOES surface cleanup failure when there is no primary error.
    dummy_proc = SimpleNamespace(stdin=None, stdout=None, stderr=None)
    with pytest.raises(subprocess.TimeoutExpired):
        with managed_process_scope(
            dummy_proc,  # type: ignore[arg-type]
            terminator=lambda *_a, **_kw: (_ for _ in ()).throw(
                subprocess.TimeoutExpired("dummy", 1.0)
            ),
        ):
            pass

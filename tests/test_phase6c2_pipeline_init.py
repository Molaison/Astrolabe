"""Phase 6C-2 verification for extracted astrolabe.runtime.pipeline_init module."""
from __future__ import annotations

import ast
import json
import pathlib
import re
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    use_runtime_context,
)
from astrolabe.initializers.base import InitializerResult
from astrolabe.runtime import pipeline_init


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PIPELINE_INIT_PATH = REPO_ROOT / "astrolabe" / "runtime" / "pipeline_init.py"


class _FakeSegment:
    def __init__(self, sequence: str, *, initialized_from_random: bool = True):
        self.sequence = sequence
        self.initialized_from_random = initialized_from_random


class _FakeProtomer:
    def __init__(
        self,
        name: str,
        segment_name: str,
        segment: _FakeSegment,
        *,
        protomer_type: ProtomerTypes = ProtomerTypes.PROTEIN,
        mutable_mask: list[bool] | None = None,
    ):
        self.name = name
        self.type = protomer_type
        self.components = [segment_name]
        self._segment = segment
        self.components_slices = [slice(0, len(segment.sequence))]
        self.mutable_mask = (
            list(mutable_mask)
            if mutable_mask is not None
            else [True] * len(segment.sequence)
        )
        self.locked_positions: set[int] = set()
        self.tied_positions: tuple[tuple[int, ...], ...] = ()

    @property
    def sequence(self) -> str:
        return self._segment.sequence

    @property
    def length(self) -> int:
        return len(self._segment.sequence)

    def set_residue(self, pos1: int, aa: str) -> None:
        chars = list(self._segment.sequence)
        chars[int(pos1) - 1] = aa
        self._segment.sequence = "".join(chars)

    def add_locked_positions(self, positions) -> None:
        for pos in positions:
            idx = int(pos)
            self.locked_positions.add(idx)
            if 0 <= idx < len(self.mutable_mask):
                self.mutable_mask[idx] = False


def _isolated_context() -> ActiveRuntimeContext:
    state = global_config.RuntimeState()
    return ActiveRuntimeContext.from_runtime_context(state)


def _poison_global_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def test_pipeline_init_has_zero_global_config_references() -> None:
    source = PIPELINE_INIT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PIPELINE_INIT_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "global_config" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "global_config" not in module
            for alias in node.names:
                assert alias.name != "global_config"
    assert re.search(r"\bglobal_config\b", source) is None


def test_pipeline_init_exports_all_extracted_helpers_and_run_compatibility() -> None:
    expected_helpers = (
        "_validate_nonstandard_backend_compat",
        "apply_cyclization",
        "_to_plain_object",
        "_initializer_config",
        "_collect_random_protein_segments",
        "_collect_mutable_protein_segments",
        "_resolve_initializer_mode",
        "_normalize_aa_set",
        "_normalize_mask_fraction",
        "_resolve_mask_mix_residue_set",
        "_resolve_aa_set_initializer_config",
        "_collect_unique_random_protein_segments",
        "_choose_weighted_amino_acid",
        "_load_pssm_mapping",
        "_normalize_protomer_pssm_rows",
        "_apply_aa_set_initializer",
        "_apply_mask_mix_initializer",
        "_apply_pssm_initializer",
        "_resolve_dplm_runner_config",
        "_apply_dplm_initializer",
        "reinitialize_random_segments_with_dplm",
        "build_initializer",
        "_apply_sequence_sampling_initializer",
        "apply_initializer",
        "_uses_alphafold3_evaluator",
        "calculate_token_numbers",
        "_needs_molfile_to_params",
        "_selects_hipae",
    )
    for name in expected_helpers:
        assert callable(getattr(pipeline_init, name)), name

    direct_reexports = (
        "_validate_nonstandard_backend_compat",
        "apply_cyclization",
        "_resolve_initializer_mode",
        "build_initializer",
        "_uses_alphafold3_evaluator",
        "calculate_token_numbers",
        "_needs_molfile_to_params",
        "_selects_hipae",
    )
    for name in direct_reexports:
        assert getattr(run, name) is getattr(pipeline_init, name), name
    assert callable(run.apply_initializer)
    assert callable(run.reinitialize_random_segments_with_dplm)


def test_validate_nonstandard_backend_compat_and_needs_molfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _isolated_context()
    ctx.nonstandard_residues.ptm_aliases = {"SEP": {"kind": "ptm", "ccd": "SEP"}}
    ctx.nonstandard_residues.ligand_aliases = {}
    _poison_global_context(monkeypatch)

    stage_unit = SimpleNamespace(evaluator="boltz_eval")
    stage_manager = SimpleNamespace(
        default_setting=stage_unit,
        stage_args={"stage1": stage_unit},
        resolve_stage_evaluator=lambda unit: unit.evaluator,
    )
    args_bad = SimpleNamespace(
        enable_pyrosetta=True,
        evaluator=SimpleNamespace(evaluator_terms={"boltz_eval": {"_type": "boltz"}}),
    )
    with pytest.raises(ValueError, match="nonstandard_residues is not supported"):
        pipeline_init._validate_nonstandard_backend_compat(
            args_bad, stage_manager, runtime_context=ctx
        )

    args_ok = SimpleNamespace(
        enable_pyrosetta=True,
        evaluator=SimpleNamespace(evaluator_terms={"boltz_eval": {"_type": "alphafold3"}}),
    )
    pipeline_init._validate_nonstandard_backend_compat(
        args_ok, stage_manager, runtime_context=ctx
    )
    assert pipeline_init._needs_molfile_to_params(args_ok, runtime_context=ctx) is True
    assert (
        pipeline_init._needs_molfile_to_params(
            SimpleNamespace(enable_pyrosetta=False), runtime_context=ctx
        )
        is False
    )


def test_apply_cyclization_and_sequence_initializers_use_explicit_runtime_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _isolated_context()
    seg = _FakeSegment("AAAAA", initialized_from_random=True)
    proto = _FakeProtomer("A", "seg_a", seg)
    ctx.design_state.segments = {"seg_a": seg}
    ctx.design_state.protomers = {"A": proto}
    ctx.mutation_policy.excluded_amino_acids = []
    _poison_global_context(monkeypatch)

    args_cyc = OmegaConf.create(
        {
            "cyclization": {
                "bonds": [
                    {
                        "a": {"proto": "A", "pos": 1, "atom": "SG", "aa": "C"},
                        "b": {"proto": "A", "pos": 5, "atom": "SG", "aa": "C"},
                    }
                ],
            }
        }
    )
    pipeline_init.apply_cyclization(args_cyc, runtime_context=ctx)
    assert proto.sequence[0] == "C"
    assert proto.sequence[4] == "C"
    assert {0, 4}.issubset(proto.locked_positions)

    args_aa = OmegaConf.create(
        {"initializer": {"kind": "sequence_sampling", "sampling": {"method": "aa_set", "aa_set": "G"}}}
    )
    pipeline_init._apply_aa_set_initializer(args_aa, runtime_context=ctx)
    assert seg.sequence == "CGGGC"
    assert seg.initialized_from_random is False

    seg.initialized_from_random = True
    args_mask = OmegaConf.create(
        {
            "initializer": {
                "kind": "sequence_sampling",
                "sampling": {"method": "mask_mix", "mask_fraction": 1.0, "aa_set": "G"},
            }
        }
    )
    pipeline_init._apply_mask_mix_initializer(args_mask, runtime_context=ctx)
    assert seg.sequence == "CXXXC"

    seg.initialized_from_random = True
    args_pssm = OmegaConf.create(
        {
            "initializer": {
                "kind": "sequence_sampling",
                "sampling": {
                    "method": "pssm",
                    "pssm": {"A": [{"W": 1.0}] * 5},
                },
            }
        }
    )
    pipeline_init._apply_pssm_initializer(args_pssm, runtime_context=ctx)
    assert seg.sequence == "CWWWC"


def test_apply_dplm_initializer_isolated_context_and_receipt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    seg = _FakeSegment("AAAAA", initialized_from_random=True)
    proto = _FakeProtomer("A", "seg_a", seg)
    ctx.design_state.segments = {"seg_a": seg}
    ctx.design_state.protomers = {"A": proto}
    ctx.components.resource_owner = None
    _poison_global_context(monkeypatch)

    events: list[str] = []

    class _FakeDPLMRunner:
        device = "cpu"

        def __init__(self, conf):
            self.conf = conf

        def design_proposal_bank(self, task, *, seed):
            events.append(f"bank:{task['name']}:{seed}")
            return ["ACDEF"], [{"seed": seed}]

        def shutdown(self):
            events.append("shutdown")

    args = OmegaConf.create(
        {
            "seed": 7,
            "out_dir": str(tmp_path),
            "raw_model_results_dir": str(tmp_path / "raw"),
            "initializer": {
                "kind": "generator",
                "generator": "dplm",
                "dplm": {"daemon": True, "num_samples": 1, "quality_filter_enable": False},
            },
            "mutator": {"DPLM": {}, "mutator_terms": {}},
        }
    )
    result = pipeline_init._apply_dplm_initializer(
        args, runtime_context=ctx, dplm_runner_cls=_FakeDPLMRunner
    )
    assert result.mode == "generator"
    assert seg.sequence == "ACDEF"
    assert seg.initialized_from_random is False
    assert events == ["bank:A:7", "shutdown"]
    manifest = json.loads((tmp_path / "dplm_initialization.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"


def test_uses_alphafold3_evaluator_and_selects_hipae() -> None:
    stage_unit = SimpleNamespace(evaluator="af3_eval", transition_consistency_gate=None)
    stage_manager = SimpleNamespace(
        current_setting=stage_unit,
        stage_args={"stage1": stage_unit},
        resolve_stage_evaluator=lambda unit: unit.evaluator,
    )
    args = OmegaConf.create(
        {
            "evaluator": {"evaluator_terms": {"af3_eval": {"_type": "alphafold3"}}},
            "stages": {},
            "initializer": {"kind": "sequence_sampling"},
        }
    )
    assert pipeline_init._uses_alphafold3_evaluator(args, stage_manager, current_only=True) is True
    assert pipeline_init._selects_hipae(args) is False


def test_run_apply_initializer_monkeypatch_build_initializer_propagates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _isolated_context()
    seg = _FakeSegment("AAAAA", initialized_from_random=True)
    proto = _FakeProtomer("A", "seg_a", seg)
    ctx.design_state.segments = {"seg_a": seg}
    ctx.design_state.protomers = {"A": proto}
    _poison_global_context(monkeypatch)

    seen: list[str] = []

    class _StubInitializer:
        def apply(self):
            seen.append("applied")
            seg.sequence = "GGGGG"
            return InitializerResult(mode="sequence_sampling")

    def _fake_build(args, *, mutators=None):
        seen.append(f"built:{mutators}")
        return _StubInitializer()

    monkeypatch.setattr(run, "build_initializer", _fake_build)
    args = OmegaConf.create(
        {
            "seed": 11,
            "out_dir": str(tmp_path),
            "initializer": {"kind": "sequence_sampling", "sampling": {"method": "random"}},
        }
    )
    with use_runtime_context(ctx):
        result = run.apply_initializer(args, mutators={"m": 1})

    assert seen == ["built:{'m': 1}", "applied"]
    assert result.sequences == {"A": "GGGGG"}
    receipt = json.loads((tmp_path / "initialization.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "completed"
    assert receipt["sequences"] == {"A": "GGGGG"}

@pytest.mark.parametrize(("mutator", "expected"), [
    ({"mutator_terms": {"disabled": None}}, False),
    ({"enabled_aliases": [], "mutator_terms": {"vdm": {"_type": "vdm_ligand"}}}, False),
    ({"enabled_aliases": ["vdm"], "mutator_terms": {"vdm": {"_type": "vdm_ligand"}}}, False),
    ({"enabled_aliases": ["vdm"], "mutator_terms": {"vdm": {"_type": "vdm_ligand", "interaction_validation": {"mode": "fast_physical"}}}}, False),
    ({"enabled_aliases": [], "mutator_terms": {"vdm": {"_type": "vdm_ligand", "interaction_validation": {"mode": "external"}}}}, False),
    ({"enabled_aliases": ["vdm"], "mutator_terms": {"vdm": {"_type": "vdm_ligand", "interaction_validation": {"mode": "external"}}}}, True),
    ({"enabled_aliases": ["vdm"], "mutator_terms": {"vdm": {"_type": "vdm_ligand", "interaction_validation": {"command": ["python", "-m", "vdm_design.native_worker"]}}}}, False),
])
def test_native_vdm_params_only_for_enabled_term(mutator, expected):
    ctx = _isolated_context()
    ctx.nonstandard_residues.ptm_aliases = {"SEP": {"kind": "ptm", "ccd": "SEP"}}
    args = SimpleNamespace(enable_pyrosetta=False, mutator=mutator)
    assert pipeline_init._needs_molfile_to_params(args, runtime_context=ctx) is expected

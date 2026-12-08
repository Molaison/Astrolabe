"""Phase 6 boundary and live-context tests for initializers, structure_processors, and refold."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    reset_runtime_context,
    resolve_runtime_context,
    use_runtime_context,
)
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.initializers.mapping import ChainMapEntry
from astrolabe.initializers.rfd3_spec import RFD3SpecificationBuilder
from astrolabe.initializers.structure import (
    ExistingStructureInitializer,
    resolve_structure_path,
)
from astrolabe.posthoc import refold as refold_mod
from astrolabe.structure_processors import base as sp_base
from astrolabe.structure_processors.alignment import AlignmentProcessor
from astrolabe.structure_processors.autodock import AutoDockProcessorBase
from astrolabe.structure_processors.haddock3 import HADDOCK3NucleicDockingProcessor
from astrolabe.structure_processors.hotspot_reference import (
    HotspotReferenceAlignmentProcessor,
)
from astrolabe.structure_processors.peptide_docker import (
    RAPiDockPeptideDockingProcessor,
    create_hotspot_mask,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
INITIALIZERS_DIR = REPO_ROOT / "astrolabe" / "initializers"
STRUCTURE_PROCESSORS_DIR = REPO_ROOT / "astrolabe" / "structure_processors"
REFOLD_PATH = REPO_ROOT / "astrolabe" / "posthoc" / "refold.py"


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _ctx(state: global_config.RuntimeState) -> ActiveRuntimeContext:
    return ActiveRuntimeContext.from_runtime_context(state)


def _forbid_global_config(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def _write_simple_pdb(path: Path, *, chain_id: str = "A", residues: tuple[str, ...] = ("ALA", "GLY", "VAL"), shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Path:
    dx, dy, dz = shift
    lines = []
    for idx, resname in enumerate(residues, start=1):
        x = float(idx) * 3.8 + dx
        y = float(idx % 2) * 1.5 + dy
        z = float(idx % 3) * 0.7 + dz
        lines.append(
            f"ATOM  {idx:5d}  CA  {resname:>3s} {chain_id}{idx:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 80.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fake_segment(seq: str, *, is_fixed: bool = False):
    return SimpleNamespace(
        sequence=seq,
        is_fixed=is_fixed,
        initialized_from_random=True,
    )


def _fake_protomer(segments_map: dict[str, SimpleNamespace], components: tuple[str, ...], *, ptype=ProtomerTypes.PROTEIN, tied_positions=(), alias_mask=None):
    class _Protomer:
        def __init__(self):
            self.type = ptype
            self.components = list(components)
            self.tied_positions = list(tied_positions)

        @property
        def sequence(self) -> str:
            return "".join(segments_map[name].sequence for name in self.components)

        @property
        def length(self) -> int:
            return len(self.sequence)

        def select_residues_by_alias(self, alias: str):
            if alias_mask is None:
                return np.ones(self.length, dtype=bool)
            return np.asarray(alias_mask, dtype=bool)

    return _Protomer()


def test_target_packages_have_zero_global_config_references_and_no_wrapper_classes():
    """AST and regex boundary check across initializers/, structure_processors/, and posthoc/refold.py."""
    token_re = re.compile(r"\bglobal_config\b")
    target_paths = sorted(
        list(INITIALIZERS_DIR.rglob("*.py"))
        + list(STRUCTURE_PROCESSORS_DIR.rglob("*.py"))
        + [REFOLD_PATH]
    )
    assert len(target_paths) >= 10

    regex_offenders: list[str] = []
    ast_offenders: list[str] = []
    wrapper_offenders: list[str] = []

    for path in target_paths:
        rel = str(path.relative_to(REPO_ROOT))
        source = path.read_text(encoding="utf-8")
        if token_re.search(source):
            regex_offenders.append(rel)

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "astrolabe.core.global_config" or alias.name.endswith(".global_config"):
                        ast_offenders.append(f"{rel}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.endswith("global_config") or any(alias.name == "global_config" for alias in node.names):
                    ast_offenders.append(f"{rel}:{node.lineno}:from {mod}")
            elif isinstance(node, ast.Name) and node.id == "global_config":
                ast_offenders.append(f"{rel}:{node.lineno}:name global_config")
            elif isinstance(node, ast.ClassDef) and node.name.endswith("RuntimeContext"):
                wrapper_offenders.append(f"{rel}:{node.lineno}:{node.name}")

    assert regex_offenders == [], f"Unexpected global_config token hits: {regex_offenders}"
    assert ast_offenders == [], f"Unexpected global_config AST hits: {ast_offenders}"
    assert wrapper_offenders == [], f"Unexpected local RuntimeContext wrapper classes: {wrapper_offenders}"


def test_rfd3_spec_builder_uses_scoped_and_explicit_runtime_context(monkeypatch):
    scoped = global_config.RuntimeState()
    seg1 = _fake_segment("AAAA", is_fixed=False)
    scoped_segments = {"S1": seg1}
    scoped_protomers = {"A": _fake_protomer(scoped_segments, ("S1",))}
    scoped.get_owner("design_state").segments = scoped_segments
    scoped.get_owner("design_state").protomers = scoped_protomers

    explicit = global_config.RuntimeState()
    seg_exp = _fake_segment("GGGGGG", is_fixed=False)
    exp_segments = {"SE": seg_exp}
    exp_protomers = {"A": _fake_protomer(exp_segments, ("SE",))}
    explicit.get_owner("design_state").segments = exp_segments
    explicit.get_owner("design_state").protomers = exp_protomers

    scoped_ctx = _ctx(scoped)
    explicit_ctx = _ctx(explicit)
    _forbid_global_config(monkeypatch)
    chain_entries = {"A": ChainMapEntry(structure_chain="A", protomer="A")}

    with use_runtime_context(scoped_ctx):
        builder = RFD3SpecificationBuilder(
            mode_config={},
            chain_entries=chain_entries,
            resolve_path=lambda value: Path(str(value)),
        )
        plan = builder.build()
        assert plan.specification["length"] == "4"

        # Mutating the live scoped segment is immediately observed.
        seg1.sequence = "AAAAAAA"
        assert builder.build().specification["length"] == "7"

        # Explicit runtime_context overrides scoped context.
        explicit_builder = RFD3SpecificationBuilder(
            mode_config={},
            chain_entries=chain_entries,
            resolve_path=lambda value: Path(str(value)),
            runtime_context=explicit_ctx,
        )
        assert explicit_builder.build().specification["length"] == "6"


def test_structure_initializer_and_resolve_path_use_scoped_runtime_context(tmp_path, monkeypatch):
    pdb_path = _write_simple_pdb(tmp_path / "scaffold.pdb", chain_id="A", residues=("ALA", "GLY", "VAL"))

    scoped = global_config.RuntimeState()
    seg = _fake_segment("AGV", is_fixed=False)
    scoped_segments = {"S1": seg}
    scoped_protomers = {"A": _fake_protomer(scoped_segments, ("S1",))}
    scoped.get_owner("design_state").segments = scoped_segments
    scoped.get_owner("design_state").protomers = scoped_protomers
    scoped.get_owner("initializer_state").named_files = {
        "ref": SimpleNamespace(file_path=str(pdb_path))
    }

    fake_ref = SimpleNamespace(
        name="ref",
        file="ref",
        source_path=pdb_path,
        mutator_path=pdb_path,
        chain_map={"A": "A"},
    )
    scoped.get_owner("initializer_state").structure_references = SimpleNamespace(
        resolve=lambda name: fake_ref if name == "ref" else (_ for _ in ()).throw(KeyError(name))
    )

    class _FakeDesigner:
        capabilities = SimpleNamespace(supports_initialization_from_structure=True)

        def design_initial_sequences(self, *, structure_path, **_kwargs):
            assert Path(structure_path) == pdb_path
            return {"A": "WYF"}

    args = SimpleNamespace(
        out_dir=tmp_path / "out",
        initializer=OmegaConf.create({"structure": "ref", "mutator": "mpnn"}),
    )
    segment_plan = {"A": [("S1", slice(0, 3), [0, 1, 2])]}

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        assert resolve_structure_path("ref", field="input") == pdb_path

        initializer = ExistingStructureInitializer(
            args=args,
            mutators={"mpnn": _FakeDesigner()},
            segment_plan=segment_plan,
        )
        result = initializer.apply()
        assert result.sequences == {"A": "WYF"}
        assert seg.sequence == "WYF"
        assert seg.initialized_from_random is False
        assert global_config.design_state.segments == {}


def test_structure_processor_base_live_state_and_fallback(tmp_path, monkeypatch):
    class _EchoProcessor(sp_base.StructureProcessor):
        def _run_impl(self, input_file):
            out = Path(self._get_output_path("echo.pdb"))
            out.write_text(Path(input_file).read_text(encoding="utf-8"), encoding="utf-8")
            return str(out)

    monkeypatch.setattr(
        sp_base.StructureProcessorRegistry,
        "get",
        classmethod(lambda cls, name, *, options=None: _EchoProcessor),
    )

    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "scoped_out"
    scoped.get_owner("runtime_resources").is_debug = True
    scoped.get_owner("current_run_state").step = 5
    scoped.get_owner("components").stage_manager = SimpleNamespace(current_stage="stage_b")
    scoped.get_owner("components").decisions = SimpleNamespace(
        evaluation_results={"0": {"score": 1.0}},
        last_accepted="0",
    )
    scoped.get_owner("components").loss_computer = SimpleNamespace(
        score_context=lambda res: dict(res),
        eval_condition=lambda env, cond: env["score"] > 0.5 and cond == "score > 0.5",
    )

    src_pdb = _write_simple_pdb(tmp_path / "in.pdb")

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        assert sp_base._current_stage_name() == "stage_b"
        assert sp_base._current_step() == 5

        sp_base.initialize_predockers(
            OmegaConf.create({"predocker_terms": {"echo": {"_type": "fake", "_condition": "score > 0.5"}}})
        )
        assert "echo" in scoped.get_owner("components").predockers
        assert global_config.components.predockers == {}

        proc = scoped.get_owner("components").predockers["echo"]
        assert proc.debug is True
        assert proc.out_dir == tmp_path / "scoped_out"
        assert proc.eval_condition() is True

        delivered = sp_base.run_nested_predocker_on_structures("echo", {"A": src_pdb})
        assert delivered["A"].exists()
        assert delivered["A"].is_relative_to(tmp_path / "scoped_out" / "predocker")

        # Live step mutation is observed without re-binding.
        scoped.get_owner("current_run_state").step = 9
        assert sp_base._current_step() == 9


def test_alignment_processor_reads_initializer_state_from_scoped_context(tmp_path, monkeypatch):
    ref_pdb = _write_simple_pdb(tmp_path / "ref.pdb", chain_id="A", shift=(0.0, 0.0, 0.0))
    mob_pdb = _write_simple_pdb(tmp_path / "mob.pdb", chain_id="A", shift=(5.0, -3.0, 2.0))

    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "align_out"
    scoped.get_owner("initializer_state").named_files = {
        "ref_frame": SimpleNamespace(file_path=ref_pdb)
    }
    scoped.get_owner("initializer_state").structure_references = None

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        proc = AlignmentProcessor(expression="align(ref_frame, A, by={A,A})")
        result = proc.transform_result({"A": mob_pdb})
        delivered = result.verified_paths(input_role="structures")
        assert delivered["A"].exists()
        assert delivered["A"] != mob_pdb


def test_autodock_reads_protomers_and_step_from_scoped_context(tmp_path, monkeypatch):
    class _DummyAutoDock(AutoDockProcessorBase):
        def _run_impl(self, input_file):
            return input_file

    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "autodock_out"
    scoped.get_owner("current_run_state").step = 11
    scoped.get_owner("design_state").protomers = {
        "A": SimpleNamespace(type=ProtomerTypes.PROTEIN, sequence="ACDE", name="A"),
        "L": SimpleNamespace(type=ProtomerTypes.SMILES, sequence="CCO", name="L"),
    }

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        proc = _DummyAutoDock.__new__(_DummyAutoDock)
        proc.debug_dir = tmp_path / "autodock_out" / "predocker"
        proc.penalty_metadata_prefix = "autodock_penalty"
        proc.binding_site_metadata_prefix = "autodock_binding_site"
        proc.binding_site_strategy = "reference_pocket"
        proc.current_structure_sequence = None
        proc._last_binding_site_debug = {"pocket": "ref"}

        chain_id, proto_id, _protomer = proc._configured_ligand_protomer_for_oligo("AL")
        assert (chain_id, proto_id) == ("B", "L")

        dummy_residues = [SimpleNamespace(get_resname=lambda: "ALA") for _ in range(4)]
        seq, source = proc._current_design_sequence_for_chain("A", dummy_residues, oligo_name="AL")
        assert seq == "ACDE"
        assert "global_config" not in source
        assert "protomers['A'].sequence" in source

        proc._write_penalty_metadata(
            input_file_path="step_011_AL_model.pdb",
            penalty_active=True,
            reason="test_reason",
        )
        penalty_path = proc._penalty_metadata_path(step=11, oligo_name="AL")
        assert json.loads(penalty_path.read_text(encoding="utf-8"))["step"] == 11

        proc._write_binding_site_metadata(
            input_file_path="step_011_AL_model.pdb",
            binding_site={
                "center_x": 1.0,
                "center_y": 2.0,
                "center_z": 3.0,
                "size_x": 10.0,
                "size_y": 10.0,
                "size_z": 10.0,
            },
        )
        bs_path = proc._binding_site_metadata_path(step=11, oligo_name="AL")
        assert json.loads(bs_path.read_text(encoding="utf-8"))["step"] == 11


def test_haddock3_mutates_live_dynamic_binding_site_in_scoped_context(monkeypatch):
    scoped = global_config.RuntimeState()
    scoped.get_owner("current_run_state").dynamic_binding_site = None

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        proc = HADDOCK3NucleicDockingProcessor.__new__(HADDOCK3NucleicDockingProcessor)
        proc.update_dynamic_binding_site = True
        proc._runtime_oligo_name = "AB"
        spec = {"binder": "A:1-3", "target": "B:4-6", "mode": "contact"}
        proc._publish_dynamic_binding_site_spec(spec)

    assert scoped.get_owner("current_run_state").dynamic_binding_site == {"AB": spec}
    assert global_config.current_run_state.dynamic_binding_site is None


def test_hotspot_reference_processor_uses_scoped_context(tmp_path, monkeypatch):
    pdb1 = _write_simple_pdb(tmp_path / "o1.pdb", chain_id="A", shift=(0.0, 0.0, 0.0))
    pdb2 = _write_simple_pdb(tmp_path / "o2.pdb", chain_id="A", shift=(4.0, 5.0, 6.0))

    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "hotspot_out"
    scoped.get_owner("current_run_state").step = 7
    scoped.get_owner("input_factory").binding_site = None
    scoped.get_owner("components").loss_computer = SimpleNamespace(
        score_context=lambda _scores: {"O1": {"hs": 0.9}, "O2": {"hs": 0.2}},
    )

    scores = Scores(
        names=["O1", "O2"],
        overall=OverallScores(),
        artifacts=ScoreArtifacts(structures={"O1": pdb1, "O2": pdb2}),
    )

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        proc = HotspotReferenceAlignmentProcessor(
            hotspot_scores={"O1": "hs", "O2": "hs"},
            target_hotspots={"O1": "A:1-3", "O2": "A:1-3"},
            binder_chain="A",
        )
        updated = proc.transform_scores(scores)
        assert proc.last_reference_oligo == "O1"
        assert proc.last_reference_reason == "hotspot_score"
        assert "step_007_O2" in Path(updated.complex_paths["O2"]).name
        assert Path(updated.complex_paths["O2"]).exists()


def test_peptide_docker_uses_scoped_context(tmp_path, monkeypatch):
    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "pep_out"
    seg_a = _fake_segment("ACDE")
    seg_b = _fake_segment("FG")
    segs = {"SA": seg_a, "SB": seg_b}
    scoped.get_owner("design_state").protomers = {
        "A": _fake_protomer(segs, ("SA",), alias_mask=[True, False, True, False]),
        "B": _fake_protomer(segs, ("SB",), alias_mask=[False, True]),
    }

    monkeypatch.setattr(
        "astrolabe.structure_processors.peptide_docker.RAPiDockRunner",
        lambda kwargs: SimpleNamespace(kwargs=kwargs, shutdown=lambda: None),
    )
    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        mask = create_hotspot_mask("AB", "hotspot")
        assert mask.tolist() == [True, False, True, False, False, True]

        proc = RAPiDockPeptideDockingProcessor(model_dir="/tmp/m", ckpt="/tmp/c")
        assert proc.output_dir == tmp_path / "pep_out" / "predocker"


def test_refold_init_supports_scoped_isolation_and_process_reset(tmp_path, monkeypatch):
    # 1. Scoped context configures owners in place without clobbering global_config.
    global_config.current_run_state.step = 99
    scoped = global_config.RuntimeState()

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(scoped_ctx):
        ctx = refold_mod._init_refold_global_config(
            out_dir=tmp_path / "scoped_refold",
            binding_site={"AB": {"binder": "A:1", "target": "B:1"}},
            user_ccd="data_TEST",
        )
        assert isinstance(ctx, ActiveRuntimeContext)
        assert ctx.runtime_resources.out_dir == tmp_path / "scoped_refold"
        assert ctx.input_factory.binding_site == {"AB": {"binder": "A:1", "target": "B:1"}}
        assert ctx.nonstandard_residues.custom_ccd == "data_TEST"
        assert scoped.get_owner("nonstandard_residues").custom_ccd == "data_TEST"

    # Global process state was untouched by the scoped call.
    assert global_config.current_run_state.step == 99

    # 2. Unscoped process fallback resets global_config cleanly.
    monkeypatch.undo()
    ctx_global = reset_runtime_context()
    assert ctx_global.current_run_state.step == 0
    ctx_refold = refold_mod._init_refold_global_config(
        out_dir=tmp_path / "global_refold",
        user_ccd="data_GLOBAL",
    )
    assert global_config.runtime_resources.out_dir == tmp_path / "global_refold"
    assert global_config.nonstandard_residues.custom_ccd == "data_GLOBAL"
    refold_mod._build_protomers(
        seqs={"A": "ACDE"},
        types={"A": "protein"},
        homologies={"A": None},
        runtime_context=ctx_refold,
    )
    assert "A" in global_config.design_state.protomers
    assert "A" in global_config.design_state.mutable_protomers
    assert resolve_runtime_context().protomers["A"].sequence == "ACDE"

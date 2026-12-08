"""Phase 6 T6.2 Wave 1: selector runtime boundary purity and behavioral parity."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.expression_typecheck import ExpressionTypeError
from astrolabe.selectors.selection import SelectionContext, Site
from astrolabe.selectors.utils import (
    SelectorRuntimeContext,
    construct_position_selector,
    resolve_selector_runtime,
    select,
    validate_selector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SELECTORS_DIR = REPO_ROOT / "astrolabe" / "selectors"
LEAF_SELECTOR_FILES = (
    "sse.py",
    "measurement.py",
    "ligand.py",
    "hotspot.py",
    "protein_quality.py",
    "hole.py",
)


@pytest.fixture(autouse=True)
def isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _forbid_global_config(monkeypatch):
    """Fail immediately if the global_config boundary is invoked."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


def _fake_protomer(sequence: str, *, ptype=ProtomerTypes.PROTEIN, alias_mask=None):
    mask = np.zeros(len(sequence), dtype=bool) if alias_mask is None else np.asarray(alias_mask, dtype=bool)

    def _select_by_alias(_alias: str):
        return mask

    return SimpleNamespace(
        sequence=sequence,
        length=len(sequence),
        type=ptype,
        select_residues_by_alias=_select_by_alias,
    )


def _write_two_chain_pdb(path: Path) -> Path:
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C",
        "ATOM      2  CA  CYS A   2       3.800   0.000   0.000  1.00 80.00           C",
        "ATOM      3  CA  ASP A   3       7.600   0.000   0.000  1.00 80.00           C",
        "ATOM      4  CA  GLY B   1       0.000   4.000   0.000  1.00 80.00           C",
        "ATOM      5  CA  GLY B   2       3.800   4.000   0.000  1.00 80.00           C",
        "END",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Static AST / source boundary checks
# ---------------------------------------------------------------------------


def test_leaf_selector_modules_contain_zero_global_config_references():
    token_re = re.compile(r"\bglobal_config\b")
    for filename in LEAF_SELECTOR_FILES:
        path = SELECTORS_DIR / filename
        source = path.read_text(encoding="utf-8")
        assert not token_re.search(source), f"Unexpected global_config token in {path}"

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "global_config" not in alias.name, f"Import of global_config in {path}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "global_config" not in module, f"ImportFrom global_config in {path}"
                for alias in node.names:
                    assert alias.name != "global_config", f"Import of global_config in {path}"
            elif isinstance(node, ast.Name):
                assert node.id != "global_config", f"Name global_config in {path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "global_config", f"Attribute global_config in {path}"


def test_only_utils_references_global_config_under_selectors():
    token_re = re.compile(r"\bglobal_config\b")
    referencing = sorted(
        path.name
        for path in SELECTORS_DIR.glob("*.py")
        if token_re.search(path.read_text(encoding="utf-8"))
    )
    assert referencing == ["utils.py"]


def test_expression_typechecker_hides_internal_runtime_context_kwarg():
    validate_selector("sse('H')", default_identity="chain")
    validate_selector("long_helix_core(min_length=8, core_length=4)", default_identity="chain")
    validate_selector("surface_high_sap(threshold=1.0)", default_identity="chain")
    validate_selector("ligand_unsat()", default_identity="chain")
    validate_selector("membrane_outer_surface()", default_identity="chain")
    validate_selector("hole_surface('ref.pdb', 'spheres.pdb')", default_identity="complex")
    validate_selector("pore_bottleneck('ref.pdb', 'spheres.pdb')", default_identity="complex")

    for bad_expr in (
        "sse('H', runtime_context=None)",
        "long_helix_core(runtime_context=None)",
        "surface_high_sap(runtime_context=None)",
        "ligand_unsat(runtime_context=None)",
        "membrane_outer_surface(runtime_context=None)",
        "hole_surface('ref.pdb', 'spheres.pdb', runtime_context=None)",
        "pore_bottleneck('ref.pdb', 'spheres.pdb', runtime_context=None)",
    ):
        with pytest.raises(ExpressionTypeError):
            validate_selector(bad_expr, default_identity="chain")


# ---------------------------------------------------------------------------
# 2. resolve_selector_runtime boundary behavior
# ---------------------------------------------------------------------------


def test_resolve_selector_runtime_explicit_and_isolated_runtime_state(monkeypatch, tmp_path):
    global_config.design_state.protomers = {"G": _fake_protomer("GG")}
    global_config.current_run_state.step = 99
    global_config.current_run_state.pore_bottleneck_activation_index = 88
    global_config.runtime_resources.out_dir = tmp_path / "global_out"

    explicit = SelectorRuntimeContext(
        protomers={"A": _fake_protomer("AAA")},
        step=3,
        pore_bottleneck_activation_index=2,
        out_dir=tmp_path / "explicit_out",
    )
    state = global_config.RuntimeState()
    state.get_owner("design_state").protomers = {"B": _fake_protomer("BBBB")}
    state.get_owner("current_run_state").step = 7
    state.get_owner("current_run_state").pore_bottleneck_activation_index = 4
    state.get_owner("runtime_resources").out_dir = tmp_path / "state_out"
    ctx = global_config.build_runtime_context(state)

    _forbid_global_config(monkeypatch)

    resolved_explicit = resolve_selector_runtime(explicit)
    assert resolved_explicit is explicit
    assert list(resolved_explicit.protomers) == ["A"]
    assert resolved_explicit.step == 3
    assert resolved_explicit.pore_bottleneck_activation_index == 2
    assert resolved_explicit.out_dir == tmp_path / "explicit_out"

    resolved_ctx = resolve_selector_runtime(ctx)
    assert list(resolved_ctx.protomers) == ["B"]
    assert resolved_ctx.step == 7
    assert resolved_ctx.pore_bottleneck_activation_index == 4
    assert resolved_ctx.out_dir == tmp_path / "state_out"

    # Mutating the isolated RuntimeState is seen live without touching global_config.
    state.get_owner("current_run_state").step = 11
    assert resolve_selector_runtime(ctx).step == 11


def test_resolve_selector_runtime_legacy_tracks_live_global_config_across_steps(tmp_path):
    global_config.design_state.protomers = {"A": _fake_protomer("AAA")}
    global_config.current_run_state.step = 1
    global_config.current_run_state.pore_bottleneck_activation_index = 2
    global_config.runtime_resources.out_dir = tmp_path / "step1"

    rt1 = resolve_selector_runtime()
    assert list(rt1.protomers) == ["A"]
    assert rt1.step == 1
    assert rt1.pore_bottleneck_activation_index == 2
    assert rt1.out_dir == tmp_path / "step1"

    global_config.design_state.protomers = {"A": _fake_protomer("AAAAA"), "B": _fake_protomer("BB")}
    global_config.current_run_state.step = 5
    global_config.current_run_state.pore_bottleneck_activation_index = 9
    global_config.runtime_resources.out_dir = tmp_path / "step5"

    rt2 = resolve_selector_runtime()
    assert rt2.protomers["A"].length == 5
    assert "B" in rt2.protomers
    assert rt2.step == 5
    assert rt2.pore_bottleneck_activation_index == 9
    assert rt2.out_dir == tmp_path / "step5"

    global_config.reset()
    rt3 = resolve_selector_runtime()
    assert rt3.protomers == {}
    assert rt3.step == 0
    assert rt3.pore_bottleneck_activation_index == 0
    assert rt3.out_dir is None


# ---------------------------------------------------------------------------
# 3. Explicit runtime context injection on all 6 leaf selector modules
# ---------------------------------------------------------------------------


def test_hotspot_selector_explicit_runtime_and_legacy_live_fallback(monkeypatch):
    from astrolabe.selectors.hotspot import HotspotAliasPositionSelector

    global_config.design_state.protomers = {
        "G": _fake_protomer("GGGG", alias_mask=[True, True, True, True])
    }
    explicit = SelectorRuntimeContext(
        protomers={"A": _fake_protomer("ACD", alias_mask=[False, True, False])}
    )

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        sel = HotspotAliasPositionSelector(None, alias="A_1:2", runtime_context=explicit)
        assert list(sel.sites) == ["A"]
        assert sel.sites["A"].tolist() == [False, True, False]

    # Legacy fallback tracks live changes across steps on the same selector instance.
    legacy = HotspotAliasPositionSelector(None, alias="G_1:1")
    assert legacy.sites["G"].tolist() == [True, True, True, True]

    global_config.design_state.protomers = {
        "G": _fake_protomer("GG", alias_mask=[False, True])
    }
    legacy.select_positions()
    assert legacy.sites["G"].tolist() == [False, True]


def test_sse_selectors_explicit_runtime_and_legacy_live_fallback(monkeypatch):
    from astrolabe.selectors import sse

    global_config.design_state.protomers = {"G": _fake_protomer("GG")}
    explicit = SelectorRuntimeContext(
        protomers={"A": _fake_protomer("AAAAAA"), "B": _fake_protomer("BBBB")}
    )

    monkeypatch.setattr(
        sse,
        "_proto_secstruct_map",
        lambda _poses: {"A": ["HHHHHH"], "B": ["LLLL"]},
    )
    fake_poses = ComplexPoses({})

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        helix = sse.LongHelixCorePositionSelector(
            fake_poses, min_length=4, core_length=2, runtime_context=explicit
        )
        assert helix.sites["A"].tolist() == [False, False, True, True, False, False]
        assert helix.sites["B"].tolist() == [False, False, False, False]

        loop = sse.LongLoopPositionSelector(
            fake_poses, min_length=4, runtime_context=explicit
        )
        assert loop.sites["A"].tolist() == [False] * 6
        assert loop.sites["B"].tolist() == [True] * 4

        loop_term = sse.LongLoopTerminalPositionSelector(
            fake_poses, min_length=4, terminal_span=2, runtime_context=explicit
        )
        assert loop_term.sites["B"].tolist() == [False, True, True, False]

        # Direct make_protomer_ss(sec_struct_sign=None) honors runtime_context.
        ss_selector = object.__new__(sse.SecondaryStructurePositionSelector)
        ss_selector.runtime_context = explicit
        ranges = ss_selector.make_protomer_ss({}, sec_struct_sign=None)
        assert list(ranges["A"]) == list(range(6))
        assert list(ranges["B"]) == list(range(4))

        # Bound SelectionContext forwards runtime_context through _SelectionEvaluation._legacy.
        ctx = SelectionContext.from_sequences({"A": "AAAAAA", "B": "BBBB"}, runtime_context=explicit)
        ctx.evaluation_result = SimpleNamespace(complex_poses=ComplexPoses({"AB": object()}))
        result = select("long_helix_core(min_length=4, core_length=2)", ctx, identity="chain")
        assert result.sites == {Site("A", "A", 3), Site("A", "A", 4)}

    # Legacy fallback tracks live global_config.design_state.protomers updates.
    global_config.design_state.protomers = {"B": _fake_protomer("BBBB")}
    legacy_loop = sse.LongLoopPositionSelector(fake_poses, min_length=4)
    assert legacy_loop.sites["B"].tolist() == [True, True, True, True]

    global_config.design_state.protomers = {"B": _fake_protomer("BBBBBB")}
    monkeypatch.setattr(sse, "_proto_secstruct_map", lambda _poses: {"B": ["LLLLLL"]})
    legacy_loop.select_positions()
    assert legacy_loop.sites["B"].tolist() == [True] * 6


def test_protein_quality_selectors_explicit_runtime_and_legacy_fallback(monkeypatch):
    from astrolabe.selectors import protein_quality as pq

    class _FakeResidue:
        def __init__(self, is_protein: bool, name1: str):
            self._is_protein = is_protein
            self._name1 = name1

        def is_protein(self):
            return self._is_protein

        def name1(self):
            return self._name1

    class _FakePose:
        def __init__(self):
            self._residues = [
                _FakeResidue(True, "F"),
                _FakeResidue(True, "D"),
                _FakeResidue(False, "X"),
            ]

        def total_residue(self):
            return len(self._residues)

        def num_chains(self):
            return 2

        def chain(self, idx: int):
            return 1 if idx <= 2 else 2

        def chain_begin(self, chain_idx: int):
            return 1 if chain_idx == 1 else 3

        def chain_end(self, chain_idx: int):
            return 2 if chain_idx == 1 else 3

        def residue(self, idx: int):
            return self._residues[idx - 1]

    class _FakeLayerSelector:
        def set_layers(self, *_args):
            pass

        def set_use_sc_neighbors(self, *_args):
            pass

        def apply(self, pose):
            return [True] * pose.total_residue()

    class _FakeResidueIndexSelector:
        def __init__(self, indices: str):
            self.indices = indices

    class _FakeNeighborhoodSelector:
        def __init__(self, focus, _dist, _include_focus):
            self.selected = {int(i) for i in focus.indices.split(",") if i}

        def apply(self, pose):
            return [idx in self.selected for idx in range(1, pose.total_residue() + 1)]

    fake_res_sel_mod = ModuleType("pyrosetta.rosetta.core.select.residue_selector")
    fake_res_sel_mod.LayerSelector = _FakeLayerSelector
    fake_res_sel_mod.ResidueIndexSelector = _FakeResidueIndexSelector
    fake_res_sel_mod.NeighborhoodResidueSelector = _FakeNeighborhoodSelector

    fake_pyrosetta = ModuleType("pyrosetta")
    fake_pyrosetta.rosetta = SimpleNamespace(
        core=SimpleNamespace(select=SimpleNamespace(residue_selector=fake_res_sel_mod))
    )
    monkeypatch.setitem(sys.modules, "pyrosetta", fake_pyrosetta)
    monkeypatch.setitem(
        sys.modules, "pyrosetta.rosetta.core.select.residue_selector", fake_res_sel_mod
    )
    monkeypatch.setattr(pq, "_per_residue_sap_scores", lambda _pose: {1: 2.5, 2: 0.2, 3: 5.0})
    monkeypatch.setattr(pq, "_compute_residue_packstat_scores", lambda _pose: {1: 0.1, 2: 0.9, 3: 0.0})

    global_config.design_state.protomers = {"G": _fake_protomer("GGGG")}
    explicit = SelectorRuntimeContext(
        protomers={
            "A": _fake_protomer("FD", ptype=ProtomerTypes.PROTEIN),
            "L": _fake_protomer("X", ptype=ProtomerTypes.SMILES),
        }
    )
    poses = ComplexPoses({"AL": _FakePose()})

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        assert pq._chain2proto_for_oligo("AL", protomers=explicit.protomers) == {"A": "A", "B": "L"}
        assert list(pq._empty_masks(protomers=explicit.protomers)) == ["A", "L"]

        sap = pq.SurfaceHighSAPPositionSelector(poses, threshold=1.0, runtime_context=explicit)
        assert set(sap.sites) == {"A", "L"}
        assert sap.sites["A"].tolist() == [True, False]

        unsat = pq.BuriedUnsatPositionSelector(
            poses, method="buried_polar_proxy", runtime_context=explicit
        )
        assert unsat.sites["A"].tolist() == [False, True]

        cavity = pq.CavityNeighborPositionSelector(
            poses, method="packstat", packstat_cutoff=0.5, runtime_context=explicit
        )
        assert cavity.sites["A"].tolist() == [True, False]
        assert cavity.sites["L"].tolist() == [False]

    # Legacy fallback reads live global_config.design_state.protomers.
    global_config.design_state.protomers = explicit.protomers
    legacy_sap = pq.SurfaceHighSAPPositionSelector(poses, threshold=1.0)
    assert legacy_sap.sites["A"].tolist() == [True, False]


def test_ligand_selectors_explicit_runtime_and_legacy_live_fallback(monkeypatch, tmp_path):
    from astrolabe.selectors import ligand

    class _FakeAtomType:
        def __init__(self, element: str):
            self._element = element

        def element(self):
            return self._element

    class _FakeResidue:
        def __init__(self, is_protein: bool, atoms: list[tuple[str, str, tuple[float, float, float]]]):
            self._is_protein = is_protein
            self._atoms = atoms

        def is_protein(self):
            return self._is_protein

        def natoms(self):
            return len(self._atoms)

        def atom_type(self, idx: int):
            return _FakeAtomType(self._atoms[idx - 1][1])

        def atom_name(self, idx: int):
            return self._atoms[idx - 1][0]

        def xyz(self, idx: int):
            return np.asarray(self._atoms[idx - 1][2], dtype=float)

    class _FakePose:
        def __init__(self):
            self.dumped_paths: list[str] = []
            self._residues = [
                _FakeResidue(True, [("CA", "C", (0.0, 0.0, 0.0))]),
                _FakeResidue(True, [("CA", "C", (20.0, 0.0, 0.0))]),
                _FakeResidue(False, [("O1", "O", (3.0, 0.0, 0.0))]),
            ]

        def chain(self, idx: int):
            return 1 if idx <= 2 else 2

        def chain_begin(self, chain_idx: int):
            return 1 if chain_idx == 1 else 3

        def chain_end(self, chain_idx: int):
            return 2 if chain_idx == 1 else 3

        def residue(self, idx: int):
            return self._residues[idx - 1]

        def dump_pdb(self, path: str):
            self.dumped_paths.append(path)
            Path(path).write_text("END\n", encoding="utf-8")

    class _FakeLigandHBondFilter:
        def __init__(self, pose, ligand_chain, **_kwargs):
            self.pose = pose
            self.ligand_chain = ligand_chain
            self.ligand_residues = [3] if ligand_chain == "B" else []
            self.hbond_satisfied_atoms = set()

        def get_eligible_residues_for_group(self, _atom_name, ligand_res_idx):
            assert ligand_res_idx == 3
            return [{"residue_num": 1}]

    fake_filter_mod = ModuleType("resources.ligand_hbond_filter")
    fake_filter_mod.LigandHBondFilter = _FakeLigandHBondFilter
    monkeypatch.setitem(sys.modules, "resources.ligand_hbond_filter", fake_filter_mod)

    global_config.design_state.protomers = {"G": _fake_protomer("GGGG")}
    global_config.runtime_resources.out_dir = tmp_path / "global_out"
    global_config.current_run_state.step = 99

    explicit = SelectorRuntimeContext(
        protomers={
            "A": _fake_protomer("AA", ptype=ProtomerTypes.PROTEIN),
            "L": _fake_protomer("X", ptype=ProtomerTypes.SMILES),
        },
        step=4,
        out_dir=tmp_path / "explicit_out",
    )
    pose = _FakePose()
    poses = ComplexPoses({"AL": pose})

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)

        cfg = ligand._LigandSelectionConfig.from_user_input(
            ["L", "Z"], (ProtomerTypes.SMILES,), runtime_context=explicit
        )
        assert cfg.protomer_names == {"L"}
        assert cfg.chain_ids == {"Z"}

        contact = ligand.LigandContactPositionSelector(
            poses, distance_max=5.0, runtime_context=explicit
        )
        assert set(contact.sites) == {"A", "L"}
        assert contact.sites["A"].tolist() == [True, False]

        unsat = ligand.LigandUnsatisfiedPolarPositionSelector(
            poses, runtime_context=explicit
        )
        assert unsat.sites["A"].tolist() == [True, False]

        dumped = ligand.MembraneOuterSurfacePositionSelector._dump_pose_for_selector(
            "AL", pose, runtime_context=explicit
        )
        assert dumped == tmp_path / "explicit_out" / "raw_model_results" / "membrane_selector_step_004_AL.pdb"
        assert dumped.exists()

        # Empty-slab fallback on MembraneOuterSurfacePositionSelector uses explicit protomers.
        membrane = ligand.MembraneOuterSurfacePositionSelector(None, runtime_context=explicit)
        mp.setattr(membrane, "_select_occurrence_positions", lambda _structure, _oligo: ([], None))
        empty_masks = membrane._select_from_structure("AA", object())
        assert list(empty_masks) == ["A"]
        assert empty_masks["A"].tolist() == [False, False]

    # Legacy fallback on _dump_pose_for_selector tracks live out_dir and step changes.
    global_config.runtime_resources.out_dir = tmp_path / "legacy_run_1"
    global_config.current_run_state.step = 2
    p1 = ligand.MembraneOuterSurfacePositionSelector._dump_pose_for_selector("AL", pose)
    assert p1 == tmp_path / "legacy_run_1" / "raw_model_results" / "membrane_selector_step_002_AL.pdb"

    global_config.runtime_resources.out_dir = tmp_path / "legacy_run_2"
    global_config.current_run_state.step = 7
    p2 = ligand.MembraneOuterSurfacePositionSelector._dump_pose_for_selector("AL", pose)
    assert p2 == tmp_path / "legacy_run_2" / "raw_model_results" / "membrane_selector_step_007_AL.pdb"


def test_hole_selectors_explicit_runtime_and_legacy_live_step_activation(monkeypatch):
    from astrolabe.selectors import hole

    regions = [np.array([0]), np.array([10]), np.array([20])]

    global_config.current_run_state.step = 0
    global_config.current_run_state.pore_bottleneck_activation_index = 0
    global_config.design_state.protomers = {"G": _fake_protomer("GG")}

    # Explicit SelectorRuntimeContext drives step & activation without global_config.
    explicit_step = SelectorRuntimeContext(
        protomers={"A": _fake_protomer("AAA")},
        step=2,
        pore_bottleneck_activation_index=1,
    )
    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        sel_step = hole.PoreBottleneckPositionSelector(
            None,
            "ref.pdb",
            "spheres.pdb",
            region_stride=3,
            region_offset_source="step",
            runtime_context=explicit_step,
        )
        staged = sel_step._staged_bottleneck_regions(regions)
        assert [int(r[0]) for r in staged] == [20]

        sel_act = hole.PoreBottleneckPositionSelector(
            None,
            "ref.pdb",
            "spheres.pdb",
            region_stride=3,
            region_offset_source="activation",
            runtime_context=explicit_step,
        )
        staged_act = sel_act._staged_bottleneck_regions(regions)
        assert [int(r[0]) for r in staged_act] == [10]

        # pore_bottleneck() leaf forwards evaluator.context.runtime_context.
        captured = {}

        def _fake_occurrence_sites(self, context, identity):
            captured["runtime_context"] = self.runtime_context
            captured["staged"] = [int(r[0]) for r in self._staged_bottleneck_regions(regions)]
            return set()

        mp.setattr(hole.PoreBottleneckPositionSelector, "occurrence_sites", _fake_occurrence_sites)
        ctx = SelectionContext.from_sequences({"A": "AAA"}, runtime_context=explicit_step)
        evaluator = SimpleNamespace(context=ctx, identity="complex")
        hole.pore_bottleneck(
            evaluator, "ref.pdb", "spheres.pdb", region_stride=3, region_offset_source="step"
        )
        assert captured["runtime_context"] is explicit_step
        assert captured["staged"] == [20]

        # Direct _HolePositionSelector.select_positions uses explicit protomers without global_config.
        seen_context = {}

        def _fake_occurrence_masks(self, context):
            seen_context["protomers"] = context.protomers
            seen_context["runtime_context"] = context.runtime_context
            return {("A", "A"): np.array([True, False, True], dtype=bool)}

        mp.setattr(hole._HolePositionSelector, "_occurrence_masks", _fake_occurrence_masks)
        surface = hole.HoleSurfacePositionSelector(
            ComplexPoses({"A": object()}),
            "ref.pdb",
            "spheres.pdb",
            runtime_context=explicit_step,
        )
        assert seen_context["protomers"] == explicit_step.protomers
        assert seen_context["runtime_context"] is explicit_step
        assert surface.sites["A"].tolist() == [True, False, True]

    # Legacy fallback tracks live changes to step and pore_bottleneck_activation_index across calls.
    legacy_step = hole.PoreBottleneckPositionSelector(
        None, "ref.pdb", "spheres.pdb", region_stride=3, region_offset_source="step"
    )
    legacy_act = hole.PoreBottleneckPositionSelector(
        None, "ref.pdb", "spheres.pdb", region_stride=3, region_offset_source="activation"
    )
    for step_val, expected in ((0, 0), (1, 10), (2, 20), (3, 0)):
        global_config.current_run_state.step = step_val
        assert [int(r[0]) for r in legacy_step._staged_bottleneck_regions(regions)] == [expected]
    for act_val, expected in ((0, 0), (1, 10), (2, 20), (4, 10)):
        global_config.current_run_state.pore_bottleneck_activation_index = act_val
        assert [int(r[0]) for r in legacy_act._staged_bottleneck_regions(regions)] == [expected]


def test_measurement_coordinate_selection_explicit_runtime_and_legacy_fallback(monkeypatch, tmp_path):
    from astrolabe.selectors.measurement import CoordinateSelection

    pdb_path = _write_two_chain_pdb(tmp_path / "complex.pdb")
    evaluation = SimpleNamespace(names=["AB"], complex_paths={"AB": pdb_path})

    global_config.design_state.protomers = {
        "A": _fake_protomer("Z"),
        "B": _fake_protomer("ZZZZ"),
    }
    explicit = SelectorRuntimeContext(
        protomers={
            "A": _fake_protomer("ACD"),
            "B": _fake_protomer("GG"),
        }
    )

    with monkeypatch.context() as mp:
        _forbid_global_config(mp)
        selection = CoordinateSelection.from_evaluation(
            evaluation,
            "AB",
            {"identity": "chain", "expression": "positions(protomer='A')"},
            runtime_context=explicit,
        )
        assert selection.context.runtime_context is explicit
        assert set(selection.residues) == {"A"}
        assert sorted(selection.residues["A"].values()) == [1, 2, 3]

        # construct_position_selector also honors explicit runtime_context without global_config.
        masks = construct_position_selector(
            "positions(protomer='A')",
            evaluation,
            explicit.protomers,
            runtime_context=explicit,
        )
        assert masks["A"].tolist() == [True, True, True]
        assert masks["B"].tolist() == [False, False]

    # Legacy fallback resolves live global_config.design_state.protomers when runtime_context is None.
    global_config.design_state.protomers = explicit.protomers
    legacy_selection = CoordinateSelection.from_evaluation(
        evaluation,
        "AB",
        {"identity": "chain", "expression": "positions(protomer='B')"},
    )
    assert set(legacy_selection.residues) == {"B"}
    assert sorted(legacy_selection.residues["B"].values()) == [1, 2]

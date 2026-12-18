"""Behavior tests for pure-geometry ligand losses in astrolabe.losses.ligand_geometry."""
from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.config.loss_metadata import LIVE_POSE_LOSS_TYPES, PYROSETTA_LOSS_TYPES, loss_index
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine, loss_registry, use_loss_runtime_context
from astrolabe.losses.ligand_geometry import (
    ligand_geometric_shape_complementarity,
    ligand_pocket_cavity,
    ligand_ring_orientation,
)


def _protein_protomer(seq: str = "AAAAAAAA") -> SimpleNamespace:
    return SimpleNamespace(
        type=ProtomerTypes.PROTEIN,
        sequence=seq,
        mutated_sequence=seq,
        length=len(seq),
    )


def _ligand_protomer() -> SimpleNamespace:
    return SimpleNamespace(
        type=ProtomerTypes.CCD,
        sequence="ZBV",
        mutated_sequence="ZBV",
        length=1,
    )


def _runtime_state(protomers: dict[str, SimpleNamespace]) -> global_config.RuntimeState:
    state = global_config.RuntimeState()
    state.get_owner("design_state").protomers = protomers
    return state


def _scores_with_structure(name: str, structure_path: Path) -> Scores:
    return Scores(
        names=[name],
        overall=OverallScores(),
        artifacts=ScoreArtifacts(structures={name: structure_path}),
    )


def _fibonacci_sphere(n_points: int, radius: float, center: np.ndarray | None = None) -> np.ndarray:
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_points, dtype=float)
    y = 1.0 - (2.0 * (idx + 0.5) / float(n_points))
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    pts = np.column_stack([r * np.cos(theta), y, r * np.sin(theta)]) * float(radius)
    if center is not None:
        pts = pts + np.asarray(center, dtype=float)
    return pts


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    ax = ax / np.linalg.norm(ax)
    kx, ky, kz = ax
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    return np.eye(3) + math.sin(angle_rad) * k_mat + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)


def _format_pdb_atom(
    serial: int,
    record: str,
    atom_name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    coord: np.ndarray,
    element: str,
    *,
    altloc: str = " ",
    occupancy: float = 1.0,
) -> str:
    padded = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
    alt = (altloc or " ")[:1]
    x_txt = f"{coord[0]:8.3f}" if np.isfinite(coord[0]) else f"{str(coord[0]):>8s}"
    y_txt = f"{coord[1]:8.3f}" if np.isfinite(coord[1]) else f"{str(coord[1]):>8s}"
    z_txt = f"{coord[2]:8.3f}" if np.isfinite(coord[2]) else f"{str(coord[2]):>8s}"
    elem_txt = f"{element:>2s}" if element else "  "
    return (
        f"{record:<6s}{serial:5d} {padded:4s}{alt:1s}{resname:>3s} {chain_id:1s}{resseq:4d}    "
        f"{x_txt}{y_txt}{z_txt}{occupancy:6.2f}  0.00          {elem_txt}"
    )


def _write_pdb_records(
    path: Path,
    models: list[list[tuple[str, str, str, str, int, np.ndarray, str, str, float]]],
) -> Path:
    lines: list[str] = []
    multi = len(models) > 1
    for m_idx, atoms in enumerate(models, start=1):
        if multi:
            lines.append(f"MODEL     {m_idx:4d}")
        for serial, item in enumerate(atoms, start=1):
            rec, name, resname, chain, resseq, coord, elem, alt, occ = item
            lines.append(
                _format_pdb_atom(
                    serial, rec, name, resname, chain, resseq, coord, elem,
                    altloc=alt, occupancy=occ,
                )
            )
        if multi:
            lines.append("ENDMDL")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_mmcif_records(
    path: Path,
    models: list[list[tuple[str, str, str, str, int, np.ndarray, str, str, float]]],
) -> Path:
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 1
    for m_idx, atoms in enumerate(models, start=1):
        for rec, name, resname, chain, resseq, coord, elem, alt, occ in atoms:
            alt_cif = alt.strip() or "."
            entity_id = 1 if rec == "ATOM" else 2
            label_seq = str(resseq) if rec == "ATOM" else "."
            x_txt = f"{coord[0]:.3f}" if np.isfinite(coord[0]) else str(coord[0])
            y_txt = f"{coord[1]:.3f}" if np.isfinite(coord[1]) else str(coord[1])
            z_txt = f"{coord[2]:.3f}" if np.isfinite(coord[2]) else str(coord[2])
            lines.append(
                f"{rec} {serial} {elem} {name} {alt_cif} {resname} {chain} {entity_id} "
                f"{label_seq} ? {x_txt} {y_txt} {z_txt} {occ:.2f} 0.00 {resseq} {chain} {m_idx}"
            )
            serial += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_atoms_from_coords(
    coords: np.ndarray,
    *,
    record: str,
    resname: str,
    chain: str,
    element: str = "C",
    start_resseq: int = 1,
    single_residue: bool = False,
) -> list[tuple[str, str, str, str, int, np.ndarray, str, str, float]]:
    out = []
    for idx, pt in enumerate(coords):
        resseq = start_resseq if single_residue else start_resseq + idx
        name = f"C{idx + 1}" if single_residue else "CA"
        out.append((record, name, resname, chain, resseq, np.asarray(pt, dtype=float), element, " ", 1.0))
    return out


# ---------------------------------------------------------------------------
# Loss 1: ligand_pocket_cavity
# ---------------------------------------------------------------------------


def test_pocket_cavity_enclosed_void_vs_solid_packed_and_open_groove(tmp_path):
    # Single ligand atom at the origin surrounded by a hollow spherical protein shell at R=6.2 A:
    # Water-accessible inner void annulus spans r in [3.1, 3.1] -> let's place shell at R=8.0 A,
    # ligand at (0, 0, 0) with radius=6.5 A -> void annulus r in [3.1, 4.9] A (volume ~ 368 A^3).
    lig_atoms = _make_atoms_from_coords(
        np.array([[0.0, 0.0, 0.0]]),
        record="HETATM", resname="ZBV", chain="B", single_residue=True,
    )
    hollow_shell = _fibonacci_sphere(260, radius=8.0)
    hollow_records = _make_atoms_from_coords(hollow_shell, record="ATOM", resname="ALA", chain="A") + lig_atoms
    hollow_pdb = _write_pdb_records(tmp_path / "hollow.pdb", [hollow_records])
    hollow_cif = _write_mmcif_records(tmp_path / "hollow.cif", [hollow_records])

    # Solid-packed shell filling concentric layers r = 3.2, 5.2, 7.2 A around the ligand -> 0 void.
    solid_pts = np.vstack([
        _fibonacci_sphere(60, radius=3.2),
        _fibonacci_sphere(140, radius=5.2),
        _fibonacci_sphere(220, radius=7.2),
    ])
    solid_records = _make_atoms_from_coords(solid_pts, record="ATOM", resname="ALA", chain="A") + lig_atoms
    solid_pdb = _write_pdb_records(tmp_path / "solid.pdb", [solid_records])

    # Open solvent-exposed surface: flat protein slab below the ligand (z = -5.0 A) so all
    # upper and lateral rays escape freely to bulk solvent -> 0 buried void.
    gx, gy = np.meshgrid(np.linspace(-10.0, 10.0, 11), np.linspace(-10.0, 10.0, 11))
    groove_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -5.0)])
    groove_records = _make_atoms_from_coords(groove_pts, record="ATOM", resname="ALA", chain="A") + lig_atoms
    groove_pdb = _write_pdb_records(tmp_path / "groove.pdb", [groove_records])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        hollow_vol_pdb = ligand_pocket_cavity(_scores_with_structure("AB", hollow_pdb))["AB"]
        hollow_vol_cif = ligand_pocket_cavity(_scores_with_structure("AB", hollow_cif))["AB"]
        solid_vol = ligand_pocket_cavity(_scores_with_structure("AB", solid_pdb))["AB"]
        groove_vol = ligand_pocket_cavity(_scores_with_structure("AB", groove_pdb))["AB"]

    # Analytical void volume of annulus 3.1 <= r <= 4.9 is 4/3*pi*(4.9^3 - 3.1^3) ~= 368 A^3.
    expected_annulus = (4.0 / 3.0) * math.pi * (4.9 ** 3 - 3.1 ** 3)
    assert hollow_vol_pdb == pytest.approx(expected_annulus, rel=0.18)
    assert hollow_vol_cif == pytest.approx(hollow_vol_pdb, abs=1e-6)
    assert solid_vol == pytest.approx(0.0, abs=1e-9)
    assert groove_vol == pytest.approx(0.0, abs=1e-9)


def test_pocket_cavity_total_vs_largest_cluster_on_two_disconnected_cavities(tmp_path):
    # Two ligand atoms far apart (-12, 0, 0) and (+12, 0, 0), each inside its own enclosed
    # spherical protein shell of different radius (R1=8.2 A -> larger void; R2=7.2 A -> smaller void).
    lig_coords = np.array([[-12.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
    lig_atoms = _make_atoms_from_coords(
        lig_coords, record="HETATM", resname="ZBV", chain="B", single_residue=True,
    )
    shell_big = _fibonacci_sphere(260, radius=8.2, center=np.array([-12.0, 0.0, 0.0]))
    shell_small = _fibonacci_sphere(200, radius=7.2, center=np.array([12.0, 0.0, 0.0]))
    both_records = (
        _make_atoms_from_coords(np.vstack([shell_big, shell_small]), record="ATOM", resname="ALA", chain="A")
        + lig_atoms
    )
    big_only_records = (
        _make_atoms_from_coords(shell_big, record="ATOM", resname="ALA", chain="A")
        + _make_atoms_from_coords(lig_coords[:1], record="HETATM", resname="ZBV", chain="B", single_residue=True)
    )
    small_only_records = (
        _make_atoms_from_coords(shell_small, record="ATOM", resname="ALA", chain="A")
        + _make_atoms_from_coords(lig_coords[1:], record="HETATM", resname="ZBV", chain="B", single_residue=True)
    )

    both_pdb = _write_pdb_records(tmp_path / "two_cav.pdb", [both_records])
    big_pdb = _write_pdb_records(tmp_path / "big_cav.pdb", [big_only_records])
    small_pdb = _write_pdb_records(tmp_path / "small_cav.pdb", [small_only_records])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        tot_both = ligand_pocket_cavity(_scores_with_structure("AB", both_pdb), metric="total_volume")["AB"]
        max_both = ligand_pocket_cavity(_scores_with_structure("AB", both_pdb), metric="largest_cluster_volume")["AB"]
        tot_big = ligand_pocket_cavity(_scores_with_structure("AB", big_pdb), metric="total_volume")["AB"]
        tot_small = ligand_pocket_cavity(_scores_with_structure("AB", small_pdb), metric="total_volume")["AB"]

    assert tot_big > tot_small > 50.0
    assert tot_both > max_both > 50.0
    assert max_both == pytest.approx(tot_big, rel=0.10)
    assert tot_both == pytest.approx(tot_big + tot_small, rel=0.10)


def test_pocket_cavity_multimodel_altloc_and_hydrogen_exclusion(tmp_path):
    lig_atoms = _make_atoms_from_coords(
        np.array([[0.0, 0.0, 0.0]]),
        record="HETATM", resname="ZBV", chain="B", single_residue=True,
    )
    shell = _fibonacci_sphere(240, radius=8.0)
    base_records = _make_atoms_from_coords(shell, record="ATOM", resname="ALA", chain="A") + lig_atoms
    base_pdb = _write_pdb_records(tmp_path / "base.pdb", [base_records])

    # Convert 30 existing shell atoms into disordered residues: primary altloc A (occ 0.70) at the
    # exact original shell position and minor altloc B (occ 0.30) inside the void at r=4.0 A.
    # Also add H and D atoms directly inside the cavity.
    extra_records = []
    for idx, rec in enumerate(base_records):
        if idx < 30 and rec[0] == "ATOM":
            r_type, name, resname, chain, resseq, coord, elem, _alt, _occ = rec
            pt_inner = coord * (4.0 / 8.0)
            extra_records.append((r_type, name, resname, chain, resseq, pt_inner, elem, "B", 0.30))
            extra_records.append((r_type, name, resname, chain, resseq, coord, elem, "A", 0.70))
        else:
            extra_records.append(rec)
    next_res = len(shell) + 1
    for i, pt in enumerate(_fibonacci_sphere(40, radius=4.0)):
        elem = "H" if i % 2 == 0 else "D"
        extra_records.append(("ATOM", f"{elem}1", "ALA", "A", next_res + i, pt, elem, " ", 1.0))

    # Model 2 has all protein atoms shifted +50 A away (would give 0 volume if read).
    model2_records = (
        _make_atoms_from_coords(shell + np.array([50.0, 0.0, 0.0]), record="ATOM", resname="ALA", chain="A")
        + lig_atoms
    )
    mm_pdb = _write_pdb_records(tmp_path / "mm_alt_hd.pdb", [extra_records, model2_records])
    mm_cif = _write_mmcif_records(tmp_path / "mm_alt_hd.cif", [extra_records, model2_records])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        v_base = ligand_pocket_cavity(_scores_with_structure("AB", base_pdb))["AB"]
        v_pdb = ligand_pocket_cavity(_scores_with_structure("AB", mm_pdb))["AB"]
        v_cif = ligand_pocket_cavity(_scores_with_structure("AB", mm_cif))["AB"]

    assert v_base > 200.0
    assert v_pdb == pytest.approx(v_base, abs=1e-6)
    assert v_cif == pytest.approx(v_base, abs=1e-6)


def test_pocket_cavity_multi_ligand_averaging_and_protein_chain_selection(tmp_path):
    # Two ligand chains: B sits inside an enclosed shell (chain A), C sits inside a solid-packed
    # shell (chain A) far away -> average volume across [B, C] is half of B alone.
    lig_b = _make_atoms_from_coords(
        np.array([[-15.0, 0.0, 0.0]]), record="HETATM", resname="ZBV", chain="B", single_residue=True
    )
    lig_c = _make_atoms_from_coords(
        np.array([[15.0, 0.0, 0.0]]), record="HETATM", resname="ZBV", chain="C", single_residue=True
    )
    hollow_b = _fibonacci_sphere(240, radius=8.0, center=np.array([-15.0, 0.0, 0.0]))
    solid_c = np.vstack([
        _fibonacci_sphere(60, radius=3.2, center=np.array([15.0, 0.0, 0.0])),
        _fibonacci_sphere(140, radius=5.2, center=np.array([15.0, 0.0, 0.0])),
        _fibonacci_sphere(200, radius=7.2, center=np.array([15.0, 0.0, 0.0])),
    ])
    recs = (
        _make_atoms_from_coords(np.vstack([hollow_b, solid_c]), record="ATOM", resname="ALA", chain="A")
        + lig_b
        + lig_c
    )
    pdb = _write_pdb_records(tmp_path / "multi_lig.pdb", [recs])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer(), "C": _ligand_protomer()})
    with use_loss_runtime_context(state):
        v_b = ligand_pocket_cavity(_scores_with_structure("ABC", pdb), ligand_targets="B", protein_chains="A")["ABC"]
        v_c = ligand_pocket_cavity(_scores_with_structure("ABC", pdb), ligand_targets="C", protein_chains="A")["ABC"]
        v_avg = ligand_pocket_cavity(_scores_with_structure("ABC", pdb), protein_chains=["A"])["ABC"]
        assert v_b > 200.0
        assert v_c == pytest.approx(0.0, abs=1e-9)
        assert v_avg == pytest.approx(0.5 * (v_b + v_c), abs=1e-6)

        with pytest.raises(ValueError, match="overlaps"):
            ligand_pocket_cavity(_scores_with_structure("ABC", pdb), ligand_targets="B", protein_chains=["A", "B"])


# ---------------------------------------------------------------------------
# Loss 2: ligand_geometric_shape_complementarity
# ---------------------------------------------------------------------------


def test_geometric_sc_tight_complementary_pocket_beats_loose_and_wide_gap(tmp_path):
    # Convex spherical ligand cluster (radius 1.8 A) nestled inside a concave spherical
    # protein shell at tight van der Waals contact (R=5.55 A -> atom-atom gap ~3.75 A,
    # surface-surface dot gap ~0.05 A).
    lig_pts = np.vstack([np.array([[0.0, 0.0, 0.0]]), _fibonacci_sphere(12, radius=1.8)])
    lig_atoms = _make_atoms_from_coords(
        lig_pts, record="HETATM", resname="ZBV", chain="B", single_residue=True,
    )
    tight_shell = _fibonacci_sphere(90, radius=5.6)
    loose_shell = _fibonacci_sphere(90, radius=7.5)
    wide_shell = _fibonacci_sphere(90, radius=12.0)

    tight_records = _make_atoms_from_coords(tight_shell, record="ATOM", resname="ALA", chain="A") + lig_atoms
    loose_records = _make_atoms_from_coords(loose_shell, record="ATOM", resname="ALA", chain="A") + lig_atoms
    wide_records = _make_atoms_from_coords(wide_shell, record="ATOM", resname="ALA", chain="A") + lig_atoms

    tight_pdb = _write_pdb_records(tmp_path / "tight.pdb", [tight_records])
    tight_cif = _write_mmcif_records(tmp_path / "tight.cif", [tight_records])
    loose_pdb = _write_pdb_records(tmp_path / "loose.pdb", [loose_records])
    wide_pdb = _write_pdb_records(tmp_path / "wide.pdb", [wide_records])

    # Rigidly rotate and translate the tight complex -> SC should remain high and near-identical.
    rot = _rotation_matrix(np.array([1.0, 2.0, -0.5]), 1.15)
    shift = np.array([17.0, -9.5, 4.25])
    rot_tight_records = (
        _make_atoms_from_coords(tight_shell @ rot.T + shift, record="ATOM", resname="ALA", chain="A")
        + _make_atoms_from_coords(lig_pts @ rot.T + shift, record="HETATM", resname="ZBV", chain="B", single_residue=True)
    )
    rot_tight_pdb = _write_pdb_records(tmp_path / "tight_rot.pdb", [rot_tight_records])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        sc_tight_1 = ligand_geometric_shape_complementarity(_scores_with_structure("AB", tight_pdb))["AB"]
        sc_tight_2 = ligand_geometric_shape_complementarity(_scores_with_structure("AB", tight_pdb))["AB"]
        sc_tight_cif = ligand_geometric_shape_complementarity(_scores_with_structure("AB", tight_cif))["AB"]
        sc_tight_rot = ligand_geometric_shape_complementarity(_scores_with_structure("AB", rot_tight_pdb))["AB"]
        sc_loose = ligand_geometric_shape_complementarity(_scores_with_structure("AB", loose_pdb))["AB"]
        sc_wide = ligand_geometric_shape_complementarity(_scores_with_structure("AB", wide_pdb))["AB"]

    assert sc_tight_1 > 0.45
    assert sc_tight_1 == sc_tight_2  # strictly deterministic
    assert sc_tight_cif == pytest.approx(sc_tight_1, abs=1e-6)
    assert sc_tight_rot == pytest.approx(sc_tight_1, abs=0.05)
    assert sc_tight_1 > sc_loose
    assert sc_wide == pytest.approx(0.0, abs=1e-9)


def test_geometric_sc_multimodel_altloc_and_hydrogen_exclusion(tmp_path):
    lig_pts = np.vstack([np.array([[0.0, 0.0, 0.0]]), _fibonacci_sphere(10, radius=1.7)])
    lig_atoms = _make_atoms_from_coords(
        lig_pts, record="HETATM", resname="ZBV", chain="B", single_residue=True,
    )
    tight_shell = _fibonacci_sphere(80, radius=5.6)
    base_records = _make_atoms_from_coords(tight_shell, record="ATOM", resname="ALA", chain="A") + lig_atoms
    base_pdb = _write_pdb_records(tmp_path / "sc_base.pdb", [base_records])

    # Add hydrogens + minor altloc B far away, while primary altloc A matches tight_shell[0].
    mod_records = list(base_records[1:])
    mod_records.append(("ATOM", "CA", "ALA", "A", 1, tight_shell[0] + np.array([20.0, 0.0, 0.0]), "C", "B", 0.25))
    mod_records.append(("ATOM", "CA", "ALA", "A", 1, tight_shell[0], "C", "A", 0.75))
    mod_records.append(("ATOM", "H1", "ALA", "A", 999, np.array([2.5, 0.0, 0.0]), "H", " ", 1.0))
    mod_records.append(("ATOM", "D1", "ALA", "A", 1000, np.array([-2.5, 0.0, 0.0]), "D", " ", 1.0))

    model2 = (
        _make_atoms_from_coords(tight_shell + np.array([40.0, 0.0, 0.0]), record="ATOM", resname="ALA", chain="A")
        + lig_atoms
    )
    mm_pdb = _write_pdb_records(tmp_path / "sc_mm.pdb", [mod_records, model2])
    mm_cif = _write_mmcif_records(tmp_path / "sc_mm.cif", [mod_records, model2])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        sc_base = ligand_geometric_shape_complementarity(_scores_with_structure("AB", base_pdb))["AB"]
        sc_pdb = ligand_geometric_shape_complementarity(_scores_with_structure("AB", mm_pdb))["AB"]
        sc_cif = ligand_geometric_shape_complementarity(_scores_with_structure("AB", mm_cif))["AB"]

    assert sc_base > 0.4
    assert sc_pdb == pytest.approx(sc_base, abs=1e-6)
    assert sc_cif == pytest.approx(sc_base, abs=1e-6)


# ---------------------------------------------------------------------------
# Loss 3: ligand_ring_orientation
# ---------------------------------------------------------------------------


def _synthetic_ligand_rings() -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    # Non-coplanar 3D frame moiety (rings A+B+C proxy) + planar 5-atom target D-ring in xy-plane
    # centered at (6.0, 0.0, 0.0) so rotating D-ring about the x-axis changes its normal cleanly.
    frame = {
        "F1": np.array([0.0, 0.0, 0.0]),
        "F2": np.array([2.5, 0.0, 0.0]),
        "F3": np.array([1.2, 2.2, 0.4]),
        "F4": np.array([-1.0, 1.5, -0.8]),
        "F5": np.array([0.5, -1.8, 0.7]),
    }
    ring_center = np.array([6.0, 0.0, 0.0])
    target_names = ["D1", "D2", "D3", "D4", "D5"]
    target = {}
    for idx, name in enumerate(target_names):
        ang = 2.0 * math.pi * idx / 5.0
        target[name] = ring_center + np.array([1.2 * math.cos(ang), 1.2 * math.sin(ang), 0.0])
    atoms = {**frame, **target}
    return list(frame.keys()), target_names, atoms


def _rotate_target_ring(
    atoms: dict[str, np.ndarray],
    target_names: list[str],
    angle_deg: float,
) -> dict[str, np.ndarray]:
    center = np.mean([atoms[n] for n in target_names], axis=0)
    rot = _rotation_matrix(np.array([1.0, 0.0, 0.0]), math.radians(angle_deg))
    out = dict(atoms)
    for name in target_names:
        out[name] = (rot @ (atoms[name] - center)) + center
    return out


def _rigid_transform_atom_map(
    atoms: dict[str, np.ndarray],
    *,
    axis: np.ndarray,
    angle_rad: float,
    shift: np.ndarray,
) -> dict[str, np.ndarray]:
    rot = _rotation_matrix(axis, angle_rad)
    return {name: (rot @ coord) + shift for name, coord in atoms.items()}


def _ligand_records(
    atoms: dict[str, np.ndarray],
    *,
    chain: str = "B",
    resseq: int = 1,
    resname: str = "ZBV",
    altloc: str = " ",
    extra_atoms: list[tuple[str, str, np.ndarray, str]] | None = None,
) -> list[tuple[str, str, str, str, int, np.ndarray, str, str, float]]:
    recs = [
        ("HETATM", name, resname, chain, resseq, coord, "C", altloc, 1.0)
        for name, coord in atoms.items()
    ]
    if extra_atoms:
        for name, elem, coord, alt in extra_atoms:
            recs.append(("HETATM", name, resname, chain, resseq, coord, elem, alt, 1.0))
    return recs


def _protein_stub_records() -> list[tuple[str, str, str, str, int, np.ndarray, str, str, float]]:
    return [
        ("ATOM", "CA", "ALA", "A", i + 1, np.array([20.0 + i, 0.0, 0.0]), "C", " ", 1.0)
        for i in range(4)
    ]


def test_ring_orientation_0_90_135_180_signed_unsigned_and_rigid_invariance(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref_lig.pdb", [_ligand_records(ref_atoms, chain="L", resseq=99)])
    ref_cif = _write_mmcif_records(tmp_path / "ref_lig.cif", [_ligand_records(ref_atoms, chain="L", resseq=99)])

    state = _runtime_state({"A": _protein_protomer("AAAA"), "B": _ligand_protomer()})

    for ref_path in (ref_pdb, ref_cif):
        for true_deg in (0.0, 90.0, 135.0, 180.0):
            rot_ring = _rotate_target_ring(ref_atoms, target_names, true_deg)
            # Apply an arbitrary rigid 3D rotation + translation to the whole ligand and add H/D atoms.
            moved = _rigid_transform_atom_map(
                rot_ring,
                axis=np.array([0.4, -1.2, 0.9]),
                angle_rad=1.37,
                shift=np.array([-11.2, 8.4, 5.1]),
            )
            extras = [
                ("H1", "H", moved["D1"] + np.array([1.0, 0.0, 0.0]), " "),
                ("D9", "D", moved["D2"] + np.array([0.0, 1.0, 0.0]), " "),
            ]
            recs = _protein_stub_records() + _ligand_records(moved, chain="B", extra_atoms=extras)
            cur_pdb = _write_pdb_records(tmp_path / f"cur_{int(true_deg)}.pdb", [recs])
            cur_cif = _write_mmcif_records(tmp_path / f"cur_{int(true_deg)}.cif", [recs])

            expected_unsigned = min(true_deg, 180.0 - true_deg)
            with use_loss_runtime_context(state):
                for cur_path in (cur_pdb, cur_cif):
                    signed_val = ligand_ring_orientation(
                        _scores_with_structure("AB", cur_path),
                        reference_ligand_path=str(ref_path),
                        frame_atoms=frame_names,
                        target_atoms=target_names,
                        signed_orientation=True,
                    )["AB"]
                    unsigned_val = ligand_ring_orientation(
                        _scores_with_structure("AB", cur_path),
                        reference_ligand_path=str(ref_path),
                        frame_atoms=frame_names,
                        target_atoms=target_names,
                        signed_orientation=False,
                    )["AB"]
                    assert signed_val == pytest.approx(true_deg, abs=0.1)
                    assert unsigned_val == pytest.approx(expected_unsigned, abs=0.1)


def test_ring_orientation_multimodel_reads_model0_only(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])
    flipped = _rotate_target_ring(ref_atoms, target_names, 180.0)

    model1 = _protein_stub_records() + _ligand_records(ref_atoms)
    # Model 2 is 180 deg flipped and also has a duplicate atom to confirm model 2 is never parsed.
    model2 = _protein_stub_records() + _ligand_records(
        flipped, extra_atoms=[("D1", "C", flipped["D1"] + np.array([1.0, 0.0, 0.0]), " ")]
    )
    mm_pdb = _write_pdb_records(tmp_path / "mm_ring.pdb", [model1, model2])
    mm_cif = _write_mmcif_records(tmp_path / "mm_ring.cif", [model1, model2])

    state = _runtime_state({"A": _protein_protomer("AAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        for p in (mm_pdb, mm_cif):
            ang = ligand_ring_orientation(
                _scores_with_structure("AB", p),
                reference_ligand_path=str(ref_pdb),
                frame_atoms=frame_names,
                target_atoms=target_names,
            )["AB"]
            assert ang == pytest.approx(0.0, abs=1e-3)


def test_ring_orientation_rejects_missing_duplicate_altloc_multires_nonfinite_and_degenerate(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    # 1. Missing target atom.
    missing_atoms = {k: v for k, v in ref_atoms.items() if k != "D5"}
    missing_pdb = _write_pdb_records(tmp_path / "missing.pdb", [_protein_stub_records() + _ligand_records(missing_atoms)])

    # 2. Duplicate heavy-atom name.
    dup_recs = _protein_stub_records() + _ligand_records(
        ref_atoms, extra_atoms=[("D1", "C", ref_atoms["D1"] + np.array([0.5, 0.0, 0.0]), " ")]
    )
    dup_pdb = _write_pdb_records(tmp_path / "dup.pdb", [dup_recs])
    dup_cif = _write_mmcif_records(tmp_path / "dup.cif", [dup_recs])

    # 3. Conflicting altlocs across atoms.
    alt_recs = _protein_stub_records() + [
        ("HETATM", name, "ZBV", "B", 1, coord, "C", "A" if name == "D1" else ("B" if name == "D2" else " "), 1.0)
        for name, coord in ref_atoms.items()
    ]
    alt_pdb = _write_pdb_records(tmp_path / "alt.pdb", [alt_recs])
    alt_cif = _write_mmcif_records(tmp_path / "alt.cif", [alt_recs])

    # 4. Multi-residue ligand chain.
    multi_recs = (
        _protein_stub_records()
        + _ligand_records(ref_atoms, chain="B", resseq=1)
        + _ligand_records(ref_atoms, chain="B", resseq=2)
    )
    multi_pdb = _write_pdb_records(tmp_path / "multi.pdb", [multi_recs])

    # 5. Non-finite coordinate.
    nan_atoms = dict(ref_atoms)
    nan_atoms["D1"] = np.array([float("nan"), 0.0, 0.0])
    nan_pdb = _write_pdb_records(tmp_path / "nan.pdb", [_protein_stub_records() + _ligand_records(nan_atoms)])

    # 6. Collinear frame atoms.
    collinear_frame = dict(ref_atoms)
    for idx, name in enumerate(frame_names):
        collinear_frame[name] = np.array([float(idx), 0.0, 0.0])
    collinear_frame_pdb = _write_pdb_records(
        tmp_path / "collinear_frame.pdb", [_protein_stub_records() + _ligand_records(collinear_frame)]
    )

    # 7. Collinear target atoms (degenerate plane normal).
    collinear_target = dict(ref_atoms)
    for idx, name in enumerate(target_names):
        collinear_target[name] = np.array([6.0 + float(idx), 0.0, 0.0])
    collinear_target_pdb = _write_pdb_records(
        tmp_path / "collinear_target.pdb", [_protein_stub_records() + _ligand_records(collinear_target)]
    )

    # 8. Isotropic 3D target atoms (singular value ambiguity s1 == s2).
    iso_target = dict(ref_atoms)
    oct_pts = [
        np.array([6.0, 0.0, 0.0]),
        np.array([8.0, 0.0, 0.0]),
        np.array([6.0, 2.0, 0.0]),
        np.array([6.0, 0.0, 2.0]),
    ]
    for name, pt in zip(target_names[:4], oct_pts):
        iso_target[name] = pt
    iso_target["D5"] = np.array([6.0, 2.0, 2.0])
    # Regular tetrahedron centered at (6, 0, 0) has s0 == s1 == s2.
    tet_target = dict(ref_atoms)
    tet_pts = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]], dtype=float
    )
    for name, pt in zip(target_names[:4], tet_pts):
        tet_target[name] = np.array([6.0, 0.0, 0.0]) + pt
    tet_pdb = _write_pdb_records(
        tmp_path / "tet_target.pdb", [_protein_stub_records() + _ligand_records(tet_target)]
    )

    state = _runtime_state({"A": _protein_protomer("AAAA"), "B": _ligand_protomer()})
    kwargs = dict(reference_ligand_path=str(ref_pdb), frame_atoms=frame_names, target_atoms=target_names)
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="missing"):
            ligand_ring_orientation(_scores_with_structure("AB", missing_pdb), **kwargs)
        for bad_dup in (dup_pdb, dup_cif):
            with pytest.raises(ValueError, match="duplicate heavy-atom name"):
                ligand_ring_orientation(_scores_with_structure("AB", bad_dup), **kwargs)
        for bad_alt in (alt_pdb, alt_cif):
            with pytest.raises(ValueError, match="altloc"):
                ligand_ring_orientation(_scores_with_structure("AB", bad_alt), **kwargs)
        with pytest.raises(ValueError, match="single ligand residue"):
            ligand_ring_orientation(_scores_with_structure("AB", multi_pdb), **kwargs)
        with pytest.raises(ValueError, match="non-finite"):
            ligand_ring_orientation(_scores_with_structure("AB", nan_pdb), **kwargs)
        with pytest.raises(ValueError, match="degenerate or collinear"):
            ligand_ring_orientation(_scores_with_structure("AB", collinear_frame_pdb), **kwargs)
        with pytest.raises(ValueError, match="degenerate or collinear"):
            ligand_ring_orientation(_scores_with_structure("AB", collinear_target_pdb), **kwargs)
        with pytest.raises(ValueError, match="ambiguous or degenerate"):
            ligand_ring_orientation(
                _scores_with_structure("AB", tet_pdb),
                reference_ligand_path=str(ref_pdb),
                frame_atoms=frame_names,
                target_atoms=target_names[:4],
            )


# ---------------------------------------------------------------------------
# Registration, LossEngine, and Config / Startup Validation
# ---------------------------------------------------------------------------


def test_metadata_registration_and_loss_engine_end_to_end(tmp_path):
    idx = loss_index()
    for name in (
        "ligand_pocket_cavity",
        "ligand_geometric_shape_complementarity",
        "ligand_ring_orientation",
    ):
        assert name in idx
        assert name in loss_registry.valid_losses
        assert name not in PYROSETTA_LOSS_TYPES
        assert name not in LIVE_POSE_LOSS_TYPES
        assert idx[name].result_scope == "object"
        assert idx[name].supports_oligomer_specific is True

    assert idx["ligand_ring_orientation"].required_params == (
        "reference_ligand_path", "frame_atoms", "target_atoms",
    )

    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])
    shell = _fibonacci_sphere(120, radius=7.5, center=np.array([3.0, 0.0, 0.0]))
    cur_recs = (
        _make_atoms_from_coords(shell, record="ATOM", resname="ALA", chain="A")
        + _ligand_records(_rotate_target_ring(ref_atoms, target_names, 90.0))
    )
    cur_pdb = _write_pdb_records(tmp_path / "complex.pdb", [cur_recs])

    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "cav": {
                        "_type": "ligand_pocket_cavity",
                        "metric": "largest_cluster_volume",
                    },
                    "sc": {
                        "_type": "ligand_geometric_shape_complementarity",
                    },
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": str(ref_pdb),
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                        "signed_orientation": True,
                    },
                }
            },
        }
    )
    validate_startup_config(cfg, check_dependencies=False)

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    ctx = global_config.build_runtime_context(state)
    engine = LossEngine(OmegaConf.to_container(cfg.loss, resolve=True), runtime_context=ctx)
    engine.setup("cav + sc + ring", None, None)
    _weighted, env = engine.compute_loss(_scores_with_structure("AB", cur_pdb), runtime_config={})
    assert env["cav"] >= 0.0
    assert -1.0 <= env["sc"] <= 1.0
    assert env["ring"] == pytest.approx(90.0, abs=0.1)


@pytest.mark.parametrize(
    "bad_opts,match",
    [
        ({"metric": "bad_metric"}, "metric"),
        ({"metric": 123}, "metric"),
        ({"radius": 0.0}, "radius"),
        ({"radius": -2.0}, "radius"),
        ({"radius": True}, "radius"),
        ({"probe_radius": 0.0}, "probe_radius"),
        ({"grid_spacing": -0.5}, "grid_spacing"),
        ({"enclosure_min_rays": 0}, "enclosure_min_rays"),
        ({"enclosure_min_rays": 27}, "enclosure_min_rays"),
        ({"enclosure_min_rays": True}, "enclosure_min_rays"),
        ({"enclosure_min_rays": 18.5}, "enclosure_min_rays"),
        ({"ray_max_distance": 0.0}, "ray_max_distance"),
        ({"ray_hit_radius": -1.0}, "ray_hit_radius"),
        ({"protein_chains": []}, "protein_chains"),
        ({"ligand_targets": ""}, "ligand_targets"),
    ],
)
def test_pocket_cavity_config_validation_rejects_invalid_options(bad_opts, match):
    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "cav": {"_type": "ligand_pocket_cavity", **bad_opts},
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match=match):
        validate_startup_config(cfg, check_dependencies=False)


@pytest.mark.parametrize(
    "bad_opts,match",
    [
        ({"interface_cutoff": 0.0}, "interface_cutoff"),
        ({"distance_weight": -0.1}, "distance_weight"),
        ({"distance_weight": True}, "distance_weight"),
        ({"probe_radius": -1.0}, "probe_radius"),
        ({"n_sphere_points": 11}, "n_sphere_points"),
        ({"n_sphere_points": 162.5}, "n_sphere_points"),
        ({"n_sphere_points": False}, "n_sphere_points"),
        ({"neighbor_cutoff": 0.0}, "neighbor_cutoff"),
    ],
)
def test_geometric_sc_config_validation_rejects_invalid_options(bad_opts, match):
    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "sc": {"_type": "ligand_geometric_shape_complementarity", **bad_opts},
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match=match):
        validate_startup_config(cfg, check_dependencies=False)


def test_ring_orientation_config_and_disk_path_validation(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])
    missing_path = str(tmp_path / "does_not_exist.pdb")

    # Nonexistent reference_ligand_path on disk must fail startup validation.
    cfg_missing_file = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": missing_path,
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                    }
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="does not exist"):
        validate_startup_config(cfg_missing_file, check_dependencies=False)

    bad_cases = [
        ({"reference_ligand_path": ""}, "reference_ligand_path"),
        ({"reference_ligand_path": 123}, "reference_ligand_path"),
        ({"frame_atoms": "F1,F2,F3"}, "frame_atoms"),
        ({"frame_atoms": ["F1", "F2"]}, "frame_atoms"),
        ({"frame_atoms": ["F1", "F2", "F1"]}, "frame_atoms"),
        ({"frame_atoms": ["F1", "", "F3"]}, "frame_atoms"),
        ({"target_atoms": ["D1", "D2"]}, "target_atoms"),
        ({"target_atoms": ["D1", "D2", "D2"]}, "target_atoms"),
        ({"signed_orientation": "yes"}, "signed_orientation"),
        ({"signed_orientation": 1}, "signed_orientation"),
    ]
    for override, match in bad_cases:
        term = {
            "_type": "ligand_ring_orientation",
            "reference_ligand_path": str(ref_pdb),
            "frame_atoms": frame_names,
            "target_atoms": target_names,
            **override,
        }
        cfg = OmegaConf.create({"enable_pyrosetta": False, "loss": {"loss_terms": {"ring": term}}})
        with pytest.raises(StartupValidationError, match=match):
            validate_startup_config(cfg, check_dependencies=False)


def test_omegaconf_unresolved_templates_allowed_in_preview_and_rejected_when_literal(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    # Genuinely unresolved env vars pass preview (resolve_environment=False) and fail strict.
    cfg_env = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "cav": {
                        "_type": "ligand_pocket_cavity",
                        "metric": "${oc.env:ASTROLABE_TEST_UNSET_CAV_METRIC}",
                        "radius": "${oc.env:ASTROLABE_TEST_UNSET_CAV_RADIUS}",
                    },
                    "sc": {
                        "_type": "ligand_geometric_shape_complementarity",
                        "n_sphere_points": "${oc.env:ASTROLABE_TEST_UNSET_SC_NPTS}",
                    },
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": "${oc.env:ASTROLABE_TEST_UNSET_RING_REF}",
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                    },
                }
            },
        }
    )
    validate_startup_config(cfg_env, check_dependencies=False, resolve_environment=False)
    with pytest.raises(StartupValidationError):
        validate_startup_config(cfg_env, check_dependencies=False, resolve_environment=True)

    # Plain dict with literal "${...}" or "???" must be rejected even in preview mode.
    plain_cfg = {
        "enable_pyrosetta": False,
        "loss": {
            "loss_terms": {
                "cav": {
                    "_type": "ligand_pocket_cavity",
                    "metric": "${bad_metric}",
                },
                "ring": {
                    "_type": "ligand_ring_orientation",
                    "reference_ligand_path": "???",
                    "frame_atoms": frame_names,
                    "target_atoms": target_names,
                },
            }
        },
    }
    with pytest.raises(StartupValidationError, match="metric"):
        validate_startup_config(plain_cfg, check_dependencies=False, resolve_environment=False)

    # OmegaConf escaped literal resolving to "${bad}" must also fail preview mode.
    cfg_escaped = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "lit": r"\${bad}",
            "loss": {
                "loss_terms": {
                    "cav": {
                        "_type": "ligand_pocket_cavity",
                        "metric": "${lit}",
                    },
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": str(ref_pdb),
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                    },
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="metric"):
        validate_startup_config(cfg_escaped, check_dependencies=False, resolve_environment=False)


# ---------------------------------------------------------------------------
# Regression tests covering all 16 independent review findings
# ---------------------------------------------------------------------------


def _atom_rec(
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    coord: tuple[float, float, float],
    element: str = "C",
    *,
    record: str = "ATOM",
    altloc: str = " ",
    occupancy: float = 1.0,
) -> tuple[str, str, str, str, int, np.ndarray, str, str, float]:
    return (record, name, resname, chain, resseq, np.asarray(coord, dtype=float), element, altloc, occupancy)


def _write_chem_comp_cif(
    path: Path,
    atoms: dict[str, tuple[float, float, float]],
    *,
    comp_id: str = "LIG",
    use_ideal: bool = True,
    use_model: bool = True,
    include_hydrogens: bool = True,
    extra_rows: list[str] | None = None,
    extra_block: str = "",
) -> Path:
    lines = [
        f"data_{comp_id}",
        f"_chem_comp.id {comp_id}",
        "loop_",
        "_chem_comp_atom.comp_id",
        "_chem_comp_atom.atom_id",
        "_chem_comp_atom.type_symbol",
        "_chem_comp_atom.model_Cartn_x",
        "_chem_comp_atom.model_Cartn_y",
        "_chem_comp_atom.model_Cartn_z",
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal",
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
    ]
    for name, (x, y, z) in atoms.items():
        mx = f"{x:.3f}" if use_model else "?"
        my = f"{y:.3f}" if use_model else "?"
        mz = f"{z:.3f}" if use_model else "?"
        ix = f"{x:.3f}" if use_ideal else "?"
        iy = f"{y:.3f}" if use_ideal else "?"
        iz = f"{z:.3f}" if use_ideal else "?"
        lines.append(f"{comp_id} {name} C {mx} {my} {mz} {ix} {iy} {iz}")
    if include_hydrogens:
        lines.append(f"{comp_id} H1 H 99.000 99.000 99.000 99.000 99.000 99.000")
        lines.append(f"{comp_id} D1 D 98.000 98.000 98.000 98.000 98.000 98.000")
    if extra_rows:
        lines.extend(extra_rows)
    if extra_block:
        lines.append(extra_block)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_finding1_ring_orientation_supports_chem_comp_atom_and_rejects_malformed(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_coords = {name: (float(pt[0]), float(pt[1]), float(pt[2])) for name, pt in ref_atoms.items()}

    # Ideal coordinates present (with H and D ignored).
    ccd_ideal = _write_chem_comp_cif(tmp_path / "lig_ideal.cif", ref_coords, use_ideal=True, use_model=False)
    # Fallback to model_Cartn_* when ideal coords are "?".
    ccd_model = _write_chem_comp_cif(tmp_path / "lig_model.cif", ref_coords, use_ideal=False, use_model=True)
    # Target structure with 90 deg rotated target ring.
    rot90_atoms = _rotate_target_ring(ref_atoms, target_names, 90.0)
    pred_pdb = _write_pdb_records(
        tmp_path / "pred.pdb",
        [_protein_stub_records() + _ligand_records(rot90_atoms)],
    )

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        angle_ideal = ligand_ring_orientation(
            _scores_with_structure("AB", pred_pdb),
            reference_ligand_path=str(ccd_ideal),
            frame_atoms=frame_names,
            target_atoms=target_names,
        )["AB"]
        angle_model = ligand_ring_orientation(
            _scores_with_structure("AB", pred_pdb),
            reference_ligand_path=str(ccd_model),
            frame_atoms=frame_names,
            target_atoms=target_names,
        )["AB"]

    assert angle_ideal == pytest.approx(90.0, abs=1e-4)
    assert angle_model == pytest.approx(90.0, abs=1e-4)

    # Reject multi-datablock, multi-comp_id, missing coords, duplicate atom, non-finite coords.
    multi_block = _write_chem_comp_cif(
        tmp_path / "multi_block.cif",
        ref_coords,
        extra_block="data_SECOND\n_chem_comp.id SECOND\n",
    )
    multi_comp = _write_chem_comp_cif(
        tmp_path / "multi_comp.cif",
        ref_coords,
        extra_rows=["OTHER X1 C 1.0 2.0 3.0 1.0 2.0 3.0"],
    )
    missing_coords = _write_chem_comp_cif(
        tmp_path / "missing_coords.cif",
        ref_coords,
        use_ideal=False,
        use_model=False,
    )
    dup_atom = _write_chem_comp_cif(
        tmp_path / "dup_atom.cif",
        ref_coords,
        extra_rows=["LIG F1 C 0.0 0.0 0.0 0.0 0.0 0.0"],
    )
    nonfinite = _write_chem_comp_cif(
        tmp_path / "nonfinite.cif",
        ref_coords,
        extra_rows=["LIG X9 C NaN 0.0 0.0 NaN 0.0 0.0"],
    )
    with use_loss_runtime_context(state):
        for bad_cif in (multi_block, multi_comp, missing_coords, dup_atom, nonfinite):
            with pytest.raises(ValueError):
                ligand_ring_orientation(
                    _scores_with_structure("AB", pred_pdb),
                    reference_ligand_path=str(bad_cif),
                    frame_atoms=frame_names,
                    target_atoms=target_names,
                )


def test_finding2_sc_neighbor_cutoff_default_and_occlusion_safety(tmp_path):
    sig = inspect.signature(ligand_geometric_shape_complementarity)
    assert sig.parameters["neighbor_cutoff"].default == 10.0

    # Place ligand at origin, interface protein atom at (4.0, 0, 0), and an occluding
    # protein atom at (6.8, 0, 0) (distance 6.8 A from ligand, 2.8 A from interface atom).
    # Even if user sets neighbor_cutoff=5.0, effective_neighbor_cutoff must still retain
    # the occluding atom at 6.8 A so its SAS occlusion matches neighbor_cutoff=20.0 exactly.
    records = [
        _atom_rec("CA", "ALA", "A", 1, (4.0, 0.0, 0.0), "C"),
        _atom_rec("CA", "ALA", "A", 2, (6.8, 0.0, 0.0), "C"),
        _atom_rec("CA", "ALA", "A", 3, (-4.0, 0.0, 0.0), "C"),
        _atom_rec("CA", "ALA", "A", 4, (0.0, 4.0, 0.0), "C"),
        _atom_rec("C1", "LIG", "B", 1, (0.0, 0.0, 0.0), "C", record="HETATM"),
    ]
    pdb_path = _write_pdb_records(tmp_path / "sc_occ.pdb", [records])
    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        sc_small_nbr = ligand_geometric_shape_complementarity(
            _scores_with_structure("AB", pdb_path),
            interface_cutoff=3.5,
            probe_radius=1.4,
            neighbor_cutoff=5.0,
        )["AB"]
        sc_large_nbr = ligand_geometric_shape_complementarity(
            _scores_with_structure("AB", pdb_path),
            interface_cutoff=3.5,
            probe_radius=1.4,
            neighbor_cutoff=20.0,
        )["AB"]
    assert sc_small_nbr == pytest.approx(sc_large_nbr, abs=1e-12)


def test_finding3_mmcif_label_vs_auth_asym_id_isolation_and_ambiguity(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    # Polymer has (label=A, auth=A) and ligand has (label=B, auth=A) -- common RCSB mmCIF pattern!
    cif_lines = [
        "data_dual_asym",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 1
    for res_idx, pt in enumerate(_fibonacci_sphere(36, 5.2), start=1):
        cif_lines.append(
            f"ATOM {serial} C CA . ALA A {res_idx} ? {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 {res_idx} ALA A CA 1"
        )
        serial += 1
    for name, pt in ref_atoms.items():
        cif_lines.append(
            f"HETATM {serial} C {name} . LIG B . ? {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 501 LIG A {name} 1"
        )
        serial += 1
    cif_path = tmp_path / "dual_asym.cif"
    cif_path.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        cav = ligand_pocket_cavity(_scores_with_structure("AB", cif_path))["AB"]
        sc = ligand_geometric_shape_complementarity(_scores_with_structure("AB", cif_path))["AB"]
        ring = ligand_ring_orientation(
            _scores_with_structure("AB", cif_path),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
        )["AB"]
    assert math.isfinite(cav) and cav >= 0.0
    assert math.isfinite(sc) and sc > 0.0
    assert ring == pytest.approx(0.0, abs=1e-4)

    # Genuine ambiguity: swapped label_asym_id vs auth_asym_id must raise ValueError.
    swapped_cif = tmp_path / "swapped_asym.cif"
    swapped_cif.write_text(
        "\n".join(
            [
                "data_swapped",
                "loop_",
                "_atom_site.group_PDB",
                "_atom_site.id",
                "_atom_site.type_symbol",
                "_atom_site.label_atom_id",
                "_atom_site.label_alt_id",
                "_atom_site.label_comp_id",
                "_atom_site.label_asym_id",
                "_atom_site.label_seq_id",
                "_atom_site.pdbx_PDB_ins_code",
                "_atom_site.Cartn_x",
                "_atom_site.Cartn_y",
                "_atom_site.Cartn_z",
                "_atom_site.occupancy",
                "_atom_site.auth_seq_id",
                "_atom_site.auth_comp_id",
                "_atom_site.auth_asym_id",
                "_atom_site.auth_atom_id",
                "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 C CA . ALA A 1 ? 4.0 0.0 0.0 1.00 1 ALA B CA 1",
                "HETATM 2 C C1 . LIG B . ? 0.0 0.0 0.0 1.00 1 LIG A C1 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="ambiguous"):
            ligand_geometric_shape_complementarity(_scores_with_structure("AB", swapped_cif))


def test_finding4_default_protein_chains_exclude_other_ligands_and_explicit_missing_rejected(tmp_path):
    # Oligo "ABC": A=protein, B=ligand, C=second ligand sitting right next to B.
    prot_shell = _fibonacci_sphere(30, 5.5)
    base_records = [
        _atom_rec("CA", "ALA", "A", i + 1, tuple(pt), "C")
        for i, pt in enumerate(prot_shell)
    ] + [
        _atom_rec("C1", "LIG", "B", 1, (0.0, 0.0, 0.0), "C", record="HETATM"),
    ]
    with_second_lig = base_records + [
        _atom_rec("C1", "COF", "C", 1, (3.2, 0.0, 0.0), "C", record="HETATM"),
        _atom_rec("C2", "COF", "C", 1, (3.2, 1.5, 0.0), "C", record="HETATM"),
    ]
    pdb_ab = _write_pdb_records(tmp_path / "ab.pdb", [base_records])
    pdb_abc = _write_pdb_records(tmp_path / "abc.pdb", [with_second_lig])

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer(), "C": _ligand_protomer()})
    with use_loss_runtime_context(state):
        sc_ab = ligand_geometric_shape_complementarity(
            _scores_with_structure("AB", pdb_ab), ligand_targets="B"
        )["AB"]
        sc_abc = ligand_geometric_shape_complementarity(
            _scores_with_structure("ABC", pdb_abc), ligand_targets="B"
        )["ABC"]
        cav_ab = ligand_pocket_cavity(
            _scores_with_structure("AB", pdb_ab), ligand_targets="B"
        )["AB"]
        cav_abc = ligand_pocket_cavity(
            _scores_with_structure("ABC", pdb_abc), ligand_targets="B"
        )["ABC"]

    # Selecting ligand_targets="B" with default protein_chains=None must exclude ligand C from protein!
    assert sc_abc == pytest.approx(sc_ab, abs=1e-12)
    assert cav_abc == pytest.approx(cav_ab, abs=1e-12)

    # Explicit protein_chains requesting a chain missing heavy atoms in model 0 must raise ValueError.
    state_abc_prot = _runtime_state(
        {"A": _protein_protomer(), "B": _ligand_protomer(), "C": _protein_protomer()}
    )
    with use_loss_runtime_context(state_abc_prot):
        with pytest.raises(ValueError, match="no heavy atoms"):
            ligand_pocket_cavity(
                _scores_with_structure("ABC", pdb_ab),
                ligand_targets="B",
                protein_chains=["A", "C"],
            )
        with pytest.raises(ValueError, match="no heavy atoms"):
            ligand_geometric_shape_complementarity(
                _scores_with_structure("ABC", pdb_ab),
                ligand_targets="B",
                protein_chains=["A", "C"],
            )


def test_finding5_cavity_prefilter_radius_covers_probe_exclusion():
    from astrolabe.losses.ligand_geometry import _compute_pocket_cavity_volume

    # radius = 6.0, ray_max_distance = 4.0, ray_hit_radius = 2.0 ->
    #   radius + ray_max_distance + ray_hit_radius = 12.0
    # max_prot_vdw = 3.5, probe_radius = 4.0 ->
    #   radius + max_prot_vdw + probe_radius = 13.5
    # Protein atom at x = 12.2 lies strictly between 12.0 and 13.5:
    # it would be wrongly pre-cropped if prefilter_radius ignored max_prot_vdw + probe_radius,
    # yet it MUST exclude void voxels near x = 5.5..6.0 (distance <= 6.7 < 3.5 + 4.0 = 7.5).
    lig_coords = np.array([[0.0, 0.0, 0.0]])
    lig_radii = np.array([1.5])
    far_prot = np.array([[12.2, 0.0, 0.0]])
    far_prot_r = np.array([3.5])

    vol_without_far = _compute_pocket_cavity_volume(
        lig_coords,
        lig_radii,
        np.empty((0, 3), dtype=float),
        np.empty((0,), dtype=float),
        metric="total_volume",
        radius=6.0,
        probe_radius=4.0,
        grid_spacing=0.5,
        enclosure_min_rays=1,
        ray_max_distance=4.0,
        ray_hit_radius=2.0,
    )
    vol_with_far = _compute_pocket_cavity_volume(
        lig_coords,
        lig_radii,
        far_prot,
        far_prot_r,
        metric="total_volume",
        radius=6.0,
        probe_radius=4.0,
        grid_spacing=0.5,
        enclosure_min_rays=1,
        ray_max_distance=4.0,
        ray_hit_radius=2.0,
    )
    assert vol_without_far > 0.0
    assert vol_with_far < vol_without_far


def test_finding6_exact_finite_ray_segment_vs_sphere_intersection():
    from astrolabe.losses.ligand_geometry import _RAY_26_DIRECTIONS, _compute_pocket_cavity_volume

    plus_x_idx = next(
        i for i, d in enumerate(_RAY_26_DIRECTIONS) if np.allclose(d, [1.0, 0.0, 0.0])
    )
    # Place 25 blocker atoms at 9.5 A along all 25 rays EXCEPT +X (distance from +X ray >= 6.72 > 2.6),
    # plus 5 atoms occupying the other grid points around lig=(-3.5, 0, 0) so (0, 0, 0) is the SOLE void point.
    wall_25 = np.asarray(
        [9.5 * d for i, d in enumerate(_RAY_26_DIRECTIONS) if i != plus_x_idx],
        dtype=float,
    )
    mask_other_grid = np.asarray(
        [
            [-7.0, 0.0, 0.0],
            [-3.5, 3.5, 0.0],
            [-3.5, -3.5, 0.0],
            [-3.5, 0.0, 3.5],
            [-3.5, 0.0, -3.5],
        ],
        dtype=float,
    )
    base_prot = np.vstack([wall_25, mask_other_grid])
    lig = np.array([[-3.5, 0.0, 0.0]])
    lig_r = np.array([1.7])

    def _run_with_extra(extra_atom: np.ndarray | None) -> float:
        prot = base_prot if extra_atom is None else np.vstack([base_prot, extra_atom])
        prot_r = np.full(prot.shape[0], 1.7, dtype=float)
        return _compute_pocket_cavity_volume(
            lig,
            lig_r,
            prot,
            prot_r,
            metric="total_volume",
            radius=3.5,
            probe_radius=1.4,
            grid_spacing=3.5,
            enclosure_min_rays=26,
            ray_max_distance=10.5,
            ray_hit_radius=2.6,
        )

    assert _run_with_extra(None) == 0.0
    # Atom at (3.5, 2.5, 0.0): perpendicular distance to +X ray segment [0, 10.5] is 2.5 < 2.6 -> HIT!
    assert _run_with_extra(np.array([[3.5, 2.5, 0.0]])) > 0.0
    # Atom at (3.15, 2.5, 0.0): midpoint between old 2.1 and 4.2 discrete samples -> STILL HIT!
    assert _run_with_extra(np.array([[3.15, 2.5, 0.0]])) > 0.0
    # Atom at (3.5, 2.7, 0.0): perpendicular distance to +X ray is 2.7 > 2.6 -> MISS!
    assert _run_with_extra(np.array([[3.5, 2.7, 0.0]])) == 0.0
    # Atom beyond ray_max_distance at (13.5, 0.0, 0.0): distance from endpoint 10.5 is 3.0 > 2.6 -> MISS!
    assert _run_with_extra(np.array([[13.5, 0.0, 0.0]])) == 0.0


def test_finding7_cavity_omits_oligo_with_zero_protein_heavy_atoms(tmp_path):
    lig_only_pdb = _write_pdb_records(
        tmp_path / "lig_only.pdb",
        [[_atom_rec("C1", "LIG", "B", 1, (0.0, 0.0, 0.0), "C", record="HETATM")]],
    )
    state_ab = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_ab):
        scores = ligand_pocket_cavity(_scores_with_structure("AB", lig_only_pdb))
    assert scores == {}

    state_b = _runtime_state({"B": _ligand_protomer()})
    with use_loss_runtime_context(state_b):
        scores_b = ligand_pocket_cavity(_scores_with_structure("B", lig_only_pdb))
    assert scores_b == {}


def test_finding8_sc_registration_description_is_accurate():
    meta = loss_registry.get_metadata("ligand_geometric_shape_complementarity")
    assert meta.description == (
        "Lawrence-Colman-style approximate geometric shape complementarity score "
        "on united-atom VDW surface dots"
    )


def test_finding9_residue_level_consistent_altloc_and_duplicate_rejection(tmp_path):
    from astrolabe.losses.ligand_geometry import _load_model0_heavy_atoms

    # Residue A:1 has shared blank-altloc backbone CA plus altloc A (mean occ = 0.70)
    # and altloc B (mean occ = 0.50, even though one atom CG in B has individual occ 0.90!).
    # Residue-level selection MUST pick altloc A consistently for the whole residue.
    pdb_consistent = _write_pdb_records(
        tmp_path / "consistent_altloc.pdb",
        [[
            _atom_rec("CA", "VAL", "A", 1, (0.0, 0.0, 0.0), "C", altloc=" ", occupancy=1.00),
            _atom_rec("CB", "VAL", "A", 1, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.70),
            _atom_rec("CG", "VAL", "A", 1, (2.0, 0.0, 0.0), "C", altloc="A", occupancy=0.70),
            _atom_rec("CB", "VAL", "A", 1, (10.0, 0.0, 0.0), "C", altloc="B", occupancy=0.10),
            _atom_rec("CG", "VAL", "A", 1, (20.0, 0.0, 0.0), "C", altloc="B", occupancy=0.90),
        ]],
    )
    loaded = _load_model0_heavy_atoms(pdb_consistent)
    assert loaded["coords"].shape == (3, 3)
    assert sorted(float(x) for x in loaded["coords"][:, 0]) == [0.0, 1.0, 2.0]

    # Equal mean occupancy tie-break selects alphabetical altloc ("A" over "B").
    pdb_tie = _write_pdb_records(
        tmp_path / "tie_altloc.pdb",
        [[
            _atom_rec("CA", "ALA", "A", 1, (10.0, 0.0, 0.0), "C", altloc="B", occupancy=0.50),
            _atom_rec("CA", "ALA", "A", 1, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.50),
        ]],
    )
    loaded_tie = _load_model0_heavy_atoms(pdb_tie)
    assert loaded_tie["coords"].shape == (1, 3)
    assert float(loaded_tie["coords"][0, 0]) == pytest.approx(1.0)

    # Duplicate heavy-atom name within the same residue+altloc raises ValueError.
    pdb_dup = _write_pdb_records(
        tmp_path / "dup_in_altloc.pdb",
        [[
            _atom_rec("CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C", altloc="A", occupancy=0.60),
            _atom_rec("CA", "ALA", "A", 1, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.40),
        ]],
    )
    with pytest.raises(ValueError, match="duplicate heavy-atom"):
        _load_model0_heavy_atoms(pdb_dup)

    # Conflicting atom present in both blank altloc and selected non-blank altloc raises ValueError.
    pdb_blank_conflict = _write_pdb_records(
        tmp_path / "blank_conflict.pdb",
        [[
            _atom_rec("CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C", altloc=" ", occupancy=1.00),
            _atom_rec("CA", "ALA", "A", 1, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.60),
        ]],
    )
    with pytest.raises(ValueError, match="conflicting duplicate"):
        _load_model0_heavy_atoms(pdb_blank_conflict)


def test_finding10_non_numeric_mmcif_auth_seq_id_in_ring_orientation(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    cif_lines = [
        "data_nonnumeric_seq",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA . ALA A 1 ? 20.0 20.0 20.0 1.00 1A ALA A CA 1",
    ]
    for serial, (name, pt) in enumerate(ref_atoms.items(), start=2):
        cif_lines.append(
            f"HETATM {serial} C {name} . LIG B . ? {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 LIG1A LIG B {name} 1"
        )
    cif_path = tmp_path / "nonnumeric_seq.cif"
    cif_path.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        angle = ligand_ring_orientation(
            _scores_with_structure("AB", cif_path),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
        )["AB"]
    assert angle == pytest.approx(0.0, abs=1e-4)


def test_finding11_ring_orientation_decouples_svd_plane_from_collinear_first_three_atoms(tmp_path):
    frame_names = ["F1", "F2", "F3"]
    target_names = ["T1", "T2", "T3", "T4"]
    base_frame = {
        "F1": np.array([0.0, 0.0, 5.0]),
        "F2": np.array([2.0, 0.0, 5.0]),
        "F3": np.array([0.0, 2.0, 5.0]),
    }
    # First 3 target atoms are strictly collinear along X; 4th atom defines the XY plane.
    ref_target = {
        "T1": np.array([0.0, 0.0, 0.0]),
        "T2": np.array([1.0, 0.0, 0.0]),
        "T3": np.array([2.0, 0.0, 0.0]),
        "T4": np.array([0.0, 1.0, 0.0]),
    }
    # Rotated 90 deg around X -> XZ plane.
    rot_target = {
        "T1": np.array([0.0, 0.0, 0.0]),
        "T2": np.array([1.0, 0.0, 0.0]),
        "T3": np.array([2.0, 0.0, 0.0]),
        "T4": np.array([0.0, 0.0, 1.0]),
    }
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records({**base_frame, **ref_target})])
    pred_pdb = _write_pdb_records(
        tmp_path / "pred.pdb",
        [_protein_stub_records() + _ligand_records({**base_frame, **rot_target})],
    )

    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        angle_unsigned = ligand_ring_orientation(
            _scores_with_structure("AB", pred_pdb),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
            signed_orientation=False,
        )["AB"]
        assert angle_unsigned == pytest.approx(90.0, abs=1e-4)

        with pytest.raises(ValueError, match="collinear"):
            ligand_ring_orientation(
                _scores_with_structure("AB", pred_pdb),
                reference_ligand_path=str(ref_pdb),
                frame_atoms=frame_names,
                target_atoms=target_names,
                signed_orientation=True,
            )


def test_finding12_ligand_targets_validates_every_selector(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])
    complex_pdb = _write_pdb_records(
        tmp_path / "complex.pdb",
        [_protein_stub_records() + _ligand_records(ref_atoms)],
    )
    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="chain:Z"):
            ligand_pocket_cavity(
                _scores_with_structure("AB", complex_pdb),
                ligand_targets=["chain:B", "chain:Z"],
            )
        with pytest.raises(ValueError, match="chain:Z"):
            ligand_geometric_shape_complementarity(
                _scores_with_structure("AB", complex_pdb),
                ligand_targets=["chain:B", "chain:Z"],
            )
        with pytest.raises(ValueError, match="chain:Z"):
            ligand_ring_orientation(
                _scores_with_structure("AB", complex_pdb),
                reference_ligand_path=str(ref_pdb),
                frame_atoms=frame_names,
                target_atoms=target_names,
                ligand_targets=["chain:B", "chain:Z"],
            )


def test_finding13_cavity_grid_size_guard_fails_before_meshgrid(tmp_path):
    pdb_path = _write_pdb_records(
        tmp_path / "tiny.pdb",
        [[
            _atom_rec("CA", "ALA", "A", 1, (4.0, 0.0, 0.0), "C"),
            _atom_rec("C1", "LIG", "B", 1, (0.0, 0.0, 0.0), "C", record="HETATM"),
        ]],
    )
    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="safety limit"):
            ligand_pocket_cavity(
                _scores_with_structure("AB", pdb_path),
                radius=100.0,
                grid_spacing=0.1,
            )


def test_finding14_structure_cache_inode_and_mid_parse_mutation_safety(tmp_path):
    from astrolabe.losses.structure_cache import StructureCache

    cache = StructureCache(maxsize=16)
    target = tmp_path / "sample.txt"
    target.write_text("AAAA", encoding="utf-8")
    orig_st = os.stat(target)

    calls = 0

    def _loader(p: Path) -> str:
        nonlocal calls
        calls += 1
        return p.read_text(encoding="utf-8")

    assert cache.get_or_load(target, "test_kind", _loader, freeze=False) == "AAAA"
    assert calls == 1

    # Atomic replace with same byte length and identical mtime_ns -> different inode must miss cache!
    replacement = tmp_path / "sample.tmp"
    replacement.write_text("BBBB", encoding="utf-8")
    os.utime(replacement, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    os.replace(replacement, target)

    assert cache.get_or_load(target, "test_kind", _loader, freeze=False) == "BBBB"
    assert calls == 2

    # Mid-parse mutation must NOT poison the cache under the stale pre-parse fingerprint.
    mutating = tmp_path / "mutating.txt"
    mutating.write_text("V111", encoding="utf-8")
    mut_calls = 0

    def _mutating_loader(p: Path) -> str:
        nonlocal mut_calls
        mut_calls += 1
        content = p.read_text(encoding="utf-8")
        if mut_calls == 1:
            tmp_swap = tmp_path / "mut_swap.txt"
            tmp_swap.write_text("V222", encoding="utf-8")
            os.replace(tmp_swap, p)
        return content

    assert cache.get_or_load(mutating, "mut_kind", _mutating_loader, freeze=False) == "V222"
    assert cache.get_or_load(mutating, "mut_kind", _mutating_loader, freeze=False) == "V222"
    assert mut_calls == 2


def test_findings15_16_preview_path_normalization_expanduser_and_partial_list_validation(
    tmp_path, monkeypatch
):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])
    pred_pdb = _write_pdb_records(
        tmp_path / "pred.pdb",
        [_protein_stub_records() + _ligand_records(ref_atoms)],
    )

    # 1. Plain dict with literal "${not_a_resolved_path}" MUST be rejected in preview mode.
    plain_literal_path = {
        "enable_pyrosetta": False,
        "loss": {
            "loss_terms": {
                "ring": {
                    "_type": "ligand_ring_orientation",
                    "reference_ligand_path": "${not_a_resolved_path}",
                    "frame_atoms": frame_names,
                    "target_atoms": target_names,
                }
            }
        },
    }
    with pytest.raises(StartupValidationError, match="reference_ligand_path"):
        validate_startup_config(plain_literal_path, check_dependencies=False, resolve_environment=False)

    # 2. Unresolved "~${oc.env:UNSET_USER}/ref.cif" passes preview WITHOUT calling Path.expanduser().
    orig_expanduser = Path.expanduser

    def _guarded_expanduser(self: Path) -> Path:
        if "${" in str(self):
            raise AssertionError(f"expanduser() must not be called on unresolved path: {self}")
        return orig_expanduser(self)

    monkeypatch.setattr(Path, "expanduser", _guarded_expanduser)
    cfg_tilde_env = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": "~${oc.env:ASTROLABE_TEST_UNSET_USER}/ref.cif",
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                    }
                }
            },
        }
    )
    validate_startup_config(cfg_tilde_env, check_dependencies=False, resolve_environment=False)

    # 3. Leading/trailing whitespace in reference_ligand_path is stripped consistently
    #    in both startup validation and runtime ligand_ring_orientation.
    padded_ref = f"  {ref_pdb}  "
    cfg_padded = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": padded_ref,
                        "frame_atoms": frame_names,
                        "target_atoms": target_names,
                    }
                }
            },
        }
    )
    validate_startup_config(cfg_padded, check_dependencies=False, resolve_environment=True)
    state = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        angle = ligand_ring_orientation(
            _scores_with_structure("AB", pred_pdb),
            reference_ligand_path=padded_ref,
            frame_atoms=frame_names,
            target_atoms=target_names,
        )["AB"]
    assert angle == pytest.approx(0.0, abs=1e-4)

    # 4. Mixed list [42, "${oc.env:UNSET}", "Z"] fails immediately on concrete invalid entry 42
    #    in preview mode, while ["F1", "${oc.env:UNSET}", "F3"] passes preview and fails strict.
    cfg_mixed_bad = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": str(ref_pdb),
                        "frame_atoms": [42, "${oc.env:ASTROLABE_TEST_UNSET_ATOM}", "Z"],
                        "target_atoms": target_names,
                    }
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="frame_atoms"):
        validate_startup_config(cfg_mixed_bad, check_dependencies=False, resolve_environment=False)

    cfg_mixed_dup = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": str(ref_pdb),
                        "frame_atoms": frame_names,
                        "target_atoms": ["D1", "${oc.env:ASTROLABE_TEST_UNSET_ATOM}", "D1"],
                    }
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="duplicate"):
        validate_startup_config(cfg_mixed_dup, check_dependencies=False, resolve_environment=False)

    cfg_mixed_ok = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "ring": {
                        "_type": "ligand_ring_orientation",
                        "reference_ligand_path": str(ref_pdb),
                        "frame_atoms": ["F1", "${oc.env:ASTROLABE_TEST_UNSET_ATOM}", "F3"],
                        "target_atoms": target_names,
                    }
                }
            },
        }
    )
    validate_startup_config(cfg_mixed_ok, check_dependencies=False, resolve_environment=False)
    with pytest.raises(StartupValidationError):
        validate_startup_config(cfg_mixed_ok, check_dependencies=False, resolve_environment=True)


def test_rereview1_atom_mask_overlap_rejected_and_default_excludes_ligand_atoms(tmp_path):
    # mmCIF where protein is (label=A, auth=A) and ligand is aliased as (label=B, auth=X).
    # Selecting ligand_targets="chain:B" and protein_chains="X" selects the exact same atoms!
    cif_header = [
        "data_alias_overlap",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    rows = [
        "ATOM 1 C CA . ALA A 1 ? 4.000 0.000 0.000 1.00 1 ALA A CA 1",
        "ATOM 2 C CA . ALA A 2 ? -4.000 0.000 0.000 1.00 2 ALA A CA 1",
        "HETATM 3 C C1 . LIG B . ? 0.000 0.000 0.000 1.00 501 LIG X C1 1",
        "HETATM 4 C C2 . LIG B . ? 1.400 0.000 0.000 1.00 501 LIG X C2 1",
    ]
    alias_cif = tmp_path / "alias_overlap.cif"
    alias_cif.write_text("\n".join(cif_header + rows) + "\n", encoding="utf-8")

    state_ab = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_ab):
        with pytest.raises(ValueError, match="overlaps"):
            ligand_pocket_cavity(
                _scores_with_structure("AB", alias_cif),
                ligand_targets="chain:B",
                protein_chains="X",
            )
        with pytest.raises(ValueError, match="overlaps"):
            ligand_geometric_shape_complementarity(
                _scores_with_structure("AB", alias_cif),
                ligand_targets="chain:B",
                protein_chains="X",
            )

    # Multiple ligand targets aliasing the same atoms (label=B, auth=C in oligo ABC) must fail.
    multi_lig_cif = tmp_path / "multi_lig_alias.cif"
    multi_lig_cif.write_text(
        "\n".join(
            cif_header
            + [
                "ATOM 1 C CA . ALA A 1 ? 4.000 0.000 0.000 1.00 1 ALA A CA 1",
                "HETATM 2 C C1 . LIG B . ? 0.000 0.000 0.000 1.00 501 LIG C C1 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    state_abc = _runtime_state(
        {"A": _protein_protomer(), "B": _ligand_protomer(), "C": _ligand_protomer()}
    )
    with use_loss_runtime_context(state_abc):
        with pytest.raises(ValueError, match="overlaps"):
            ligand_pocket_cavity(
                _scores_with_structure("ABC", multi_lig_cif),
                ligand_targets=["chain:B", "chain:C"],
            )
        with pytest.raises(ValueError, match="overlaps"):
            ligand_geometric_shape_complementarity(
                _scores_with_structure("ABC", multi_lig_cif),
                ligand_targets=["chain:B", "chain:C"],
            )

    # Default protein mask excludes ligand atoms by atom mask: ligand-only mmCIF with
    # (label=B, auth=A) on oligo "AB" must NOT treat ligand as protein (must omit oligo).
    lig_only_alias_cif = tmp_path / "lig_only_alias.cif"
    lig_only_alias_cif.write_text(
        "\n".join(
            cif_header
            + [
                "HETATM 1 C C1 . LIG B . ? 0.000 0.000 0.000 1.00 501 LIG A C1 1",
                "HETATM 2 C C2 . LIG B . ? 1.400 0.000 0.000 1.00 501 LIG A C2 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with use_loss_runtime_context(state_ab):
        assert ligand_pocket_cavity(_scores_with_structure("AB", lig_only_alias_cif)) == {}
        assert (
            ligand_geometric_shape_complementarity(_scores_with_structure("AB", lig_only_alias_cif))
            == {}
        )


def test_rereview2_bare_ligand_targets_matches_physical_chain_first(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    rot90_atoms = _rotate_target_ring(ref_atoms, target_names, 90.0)
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    # Oligo "BA" with two ligand protomers A and B:
    #   physical chain "A" -> protomer "B" (0 deg rotation)
    #   physical chain "B" -> protomer "A" (90 deg rotation)
    ba_pdb = _write_pdb_records(
        tmp_path / "ba.pdb",
        [[*_ligand_records(ref_atoms, chain="A"), *_ligand_records(rot90_atoms, chain="B")]],
    )
    state_ba = _runtime_state({"A": _ligand_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_ba):
        angle_bare_a = ligand_ring_orientation(
            _scores_with_structure("BA", ba_pdb),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
            ligand_targets="A",
        )["BA"]
        angle_chain_a = ligand_ring_orientation(
            _scores_with_structure("BA", ba_pdb),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
            ligand_targets="chain:A",
        )["BA"]
        angle_proto_a = ligand_ring_orientation(
            _scores_with_structure("BA", ba_pdb),
            reference_ligand_path=str(ref_pdb),
            frame_atoms=frame_names,
            target_atoms=target_names,
            ligand_targets="protomer:A",
        )["BA"]
    assert angle_bare_a == pytest.approx(0.0, abs=1e-4)
    assert angle_chain_a == pytest.approx(0.0, abs=1e-4)
    assert angle_proto_a == pytest.approx(90.0, abs=1e-4)

    # Also verify cavity and SC on oligo "BAC" (A=ligand, B=ligand, C=protein):
    # physical chain "A" is enclosed by protein chain "C"; physical chain "B" is far away.
    shell = _fibonacci_sphere(80, 6.8)
    bac_records = [
        _atom_rec("C1", "LIG", "A", 1, (0.0, 0.0, 0.0), "C", record="HETATM"),
        _atom_rec("C1", "LIG", "B", 1, (60.0, 0.0, 0.0), "C", record="HETATM"),
        *[_atom_rec("CA", "ALA", "C", i + 1, tuple(pt), "C") for i, pt in enumerate(shell)],
    ]
    bac_pdb = _write_pdb_records(tmp_path / "bac.pdb", [bac_records])
    state_bac = _runtime_state(
        {"A": _ligand_protomer(), "B": _ligand_protomer(), "C": _protein_protomer()}
    )
    with use_loss_runtime_context(state_bac):
        sc_bare_a = ligand_geometric_shape_complementarity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="A"
        )["BAC"]
        sc_chain_a = ligand_geometric_shape_complementarity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="chain:A"
        )["BAC"]
        sc_proto_a = ligand_geometric_shape_complementarity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="protomer:A"
        )["BAC"]
        cav_bare_a = ligand_pocket_cavity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="A"
        )["BAC"]
        cav_chain_a = ligand_pocket_cavity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="chain:A"
        )["BAC"]
        cav_proto_a = ligand_pocket_cavity(
            _scores_with_structure("BAC", bac_pdb), ligand_targets="protomer:A"
        )["BAC"]
    assert sc_bare_a == pytest.approx(sc_chain_a, abs=1e-12)
    assert sc_bare_a > 0.0
    assert sc_proto_a == pytest.approx(0.0, abs=1e-12)
    assert cav_bare_a == pytest.approx(cav_chain_a, abs=1e-12)
    assert cav_bare_a > 0.0
    assert cav_proto_a == pytest.approx(0.0, abs=1e-12)


def test_rereview3_sc_omits_oligo_with_zero_protein_heavy_atoms(tmp_path):
    lig_only_pdb = _write_pdb_records(
        tmp_path / "lig_only_sc.pdb",
        [[_atom_rec("C1", "LIG", "B", 1, (0.0, 0.0, 0.0), "C", record="HETATM")]],
    )
    state_ab = _runtime_state({"A": _protein_protomer(), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_ab):
        assert ligand_geometric_shape_complementarity(_scores_with_structure("AB", lig_only_pdb)) == {}

    state_b = _runtime_state({"B": _ligand_protomer()})
    with use_loss_runtime_context(state_b):
        assert ligand_geometric_shape_complementarity(_scores_with_structure("B", lig_only_pdb)) == {}


def test_rereview4_cavity_chunked_queries_preserve_exact_volume_across_chunks(monkeypatch):
    import astrolabe.losses.ligand_geometry as lg

    # Create a shell with mixed radii (triggering both maybe_void and ray-casting chunks)
    # and > 4096 void points at grid_spacing=0.45, radius=6.0.
    prot_coords = _fibonacci_sphere(64, 7.2)
    prot_radii = np.where(np.arange(prot_coords.shape[0]) % 2 == 0, 1.52, 1.98)
    lig_coords = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    lig_radii = np.array([1.70, 1.55])

    vol_default_chunk = lg._compute_pocket_cavity_volume(
        lig_coords,
        lig_radii,
        prot_coords,
        prot_radii,
        metric="total_volume",
        radius=6.0,
        probe_radius=1.4,
        grid_spacing=0.45,
        enclosure_min_rays=18,
        ray_max_distance=10.5,
        ray_hit_radius=2.6,
    )
    monkeypatch.setattr(lg, "_CAVITY_QUERY_CHUNK_SIZE", 137)
    vol_small_chunk = lg._compute_pocket_cavity_volume(
        lig_coords,
        lig_radii,
        prot_coords,
        prot_radii,
        metric="total_volume",
        radius=6.0,
        probe_radius=1.4,
        grid_spacing=0.45,
        enclosure_min_rays=18,
        ray_max_distance=10.5,
        ray_hit_radius=2.6,
    )
    assert vol_default_chunk > 0.0
    assert vol_small_chunk == pytest.approx(vol_default_chunk, abs=1e-12)


def test_rereview5_altloc_groups_across_atom_and_hetatm_record_types(tmp_path):
    from astrolabe.losses.ligand_geometry import _load_model0_heavy_atoms

    # PDB: ATOM MET altloc A (occ 0.70) and HETATM MSE altloc B (occ 0.30) at A:10
    pdb_met_wins = _write_pdb_records(
        tmp_path / "met_mse_a.pdb",
        [[
            _atom_rec("CA", "MET", "A", 10, (0.0, 0.0, 0.0), "C", altloc=" ", occupancy=1.00, record="ATOM"),
            _atom_rec("CB", "MET", "A", 10, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.70, record="ATOM"),
            _atom_rec("SD", "MET", "A", 10, (2.0, 0.0, 0.0), "S", altloc="A", occupancy=0.70, record="ATOM"),
            _atom_rec("CB", "MSE", "A", 10, (10.0, 0.0, 0.0), "C", altloc="B", occupancy=0.30, record="HETATM"),
            _atom_rec("SE", "MSE", "A", 10, (20.0, 0.0, 0.0), "SE", altloc="B", occupancy=0.30, record="HETATM"),
        ]],
    )
    loaded_pdb_a = _load_model0_heavy_atoms(pdb_met_wins)
    assert loaded_pdb_a["coords"].shape == (3, 3)
    assert sorted(float(x) for x in loaded_pdb_a["coords"][:, 0]) == [0.0, 1.0, 2.0]
    assert "S" in loaded_pdb_a["elements"] and "SE" not in loaded_pdb_a["elements"]

    # PDB reversed occupancy: HETATM MSE altloc B (occ 0.80) beats ATOM MET altloc A (occ 0.20)
    pdb_mse_wins = _write_pdb_records(
        tmp_path / "met_mse_b.pdb",
        [[
            _atom_rec("CA", "MET", "A", 10, (0.0, 0.0, 0.0), "C", altloc=" ", occupancy=1.00, record="ATOM"),
            _atom_rec("CB", "MET", "A", 10, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.20, record="ATOM"),
            _atom_rec("SD", "MET", "A", 10, (2.0, 0.0, 0.0), "S", altloc="A", occupancy=0.20, record="ATOM"),
            _atom_rec("CB", "MSE", "A", 10, (10.0, 0.0, 0.0), "C", altloc="B", occupancy=0.80, record="HETATM"),
            _atom_rec("SE", "MSE", "A", 10, (20.0, 0.0, 0.0), "SE", altloc="B", occupancy=0.80, record="HETATM"),
        ]],
    )
    loaded_pdb_b = _load_model0_heavy_atoms(pdb_mse_wins)
    assert loaded_pdb_b["coords"].shape == (3, 3)
    assert sorted(float(x) for x in loaded_pdb_b["coords"][:, 0]) == [0.0, 10.0, 20.0]
    assert "SE" in loaded_pdb_b["elements"] and "S" not in loaded_pdb_b["elements"]

    # mmCIF: ATOM MET altloc A (occ 0.70) and HETATM MSE altloc B (occ 0.30) at same residue site
    cif_met_mse = _write_mmcif_records(
        tmp_path / "met_mse.cif",
        [[
            _atom_rec("CA", "MET", "A", 10, (0.0, 0.0, 0.0), "C", altloc=" ", occupancy=1.00, record="ATOM"),
            _atom_rec("CB", "MET", "A", 10, (1.0, 0.0, 0.0), "C", altloc="A", occupancy=0.70, record="ATOM"),
            _atom_rec("SD", "MET", "A", 10, (2.0, 0.0, 0.0), "S", altloc="A", occupancy=0.70, record="ATOM"),
            _atom_rec("CB", "MSE", "A", 10, (10.0, 0.0, 0.0), "C", altloc="B", occupancy=0.30, record="HETATM"),
            _atom_rec("SE", "MSE", "A", 10, (20.0, 0.0, 0.0), "SE", altloc="B", occupancy=0.30, record="HETATM"),
        ]],
    )
    loaded_cif = _load_model0_heavy_atoms(cif_met_mse)
    assert loaded_cif["coords"].shape == (3, 3)
    assert sorted(float(x) for x in loaded_cif["coords"][:, 0]) == [0.0, 1.0, 2.0]
    assert "S" in loaded_cif["elements"] and "SE" not in loaded_cif["elements"]


def test_rereview6_structure_cache_retries_and_rejects_persistent_mid_parse_mutation(tmp_path):
    from astrolabe.losses.structure_cache import StructureCache

    cache = StructureCache(maxsize=16)

    # Mutates on attempts 1 and 2, stabilizes on attempt 3 -> succeeds and caches attempt 3.
    flaky = tmp_path / "flaky.txt"
    flaky.write_text("v1", encoding="utf-8")
    flaky_calls = 0

    def _flaky_loader(p: Path) -> str:
        nonlocal flaky_calls
        flaky_calls += 1
        data = p.read_text(encoding="utf-8")
        if flaky_calls < 3:
            p.write_text(f"v{flaky_calls + 1}" + ("x" * flaky_calls), encoding="utf-8")
        return data

    assert cache.get_or_load(flaky, "flaky_kind", _flaky_loader, freeze=False) == "v3xx"
    assert flaky_calls == 3
    # Cached hit on subsequent call.
    assert cache.get_or_load(flaky, "flaky_kind", _flaky_loader, freeze=False) == "v3xx"
    assert flaky_calls == 3

    # Continuously mutated across all 3 attempts -> raises RuntimeError, does not cache.
    always_mut = tmp_path / "always_mut.txt"
    always_mut.write_text("m0", encoding="utf-8")
    always_calls = 0

    def _always_mutating_loader(p: Path) -> str:
        nonlocal always_calls
        always_calls += 1
        data = p.read_text(encoding="utf-8")
        p.write_text(f"m{always_calls}" + ("y" * always_calls), encoding="utf-8")
        return data

    with pytest.raises(RuntimeError, match="changed during parsing"):
        cache.get_or_load(always_mut, "always_kind", _always_mutating_loader, freeze=False)
    assert always_calls == 3
    assert cache.stats()["currsize"] == 1  # only flaky_kind was cached


def test_rereview7_preview_rejects_nonscalar_containers_with_unresolved_children(tmp_path):
    frame_names, target_names, ref_atoms = _synthetic_ligand_rings()
    ref_pdb = _write_pdb_records(tmp_path / "ref.pdb", [_ligand_records(ref_atoms)])

    cases = [
        (
            {
                "frame_atoms": ["F1", {"bad": "${oc.env:ASTROLABE_TEST_UNSET_ATOM}"}, "F3"],
                "target_atoms": target_names,
            },
            "frame_atoms",
        ),
        (
            {
                "frame_atoms": frame_names,
                "target_atoms": ["T1", ["${oc.env:ASTROLABE_TEST_UNSET_ATOM}"], "T3"],
            },
            "target_atoms",
        ),
        (
            {
                "frame_atoms": frame_names,
                "target_atoms": target_names,
                "ligand_targets": ["chain:B", {"bad": "${oc.env:ASTROLABE_TEST_UNSET_ATOM}"}],
            },
            "ligand_targets",
        ),
        (
            {
                "frame_atoms": {"bad": "${oc.env:ASTROLABE_TEST_UNSET_ATOM}"},
                "target_atoms": target_names,
            },
            "frame_atoms",
        ),
    ]
    for overrides, expected_field in cases:
        cfg = OmegaConf.create(
            {
                "enable_pyrosetta": False,
                "loss": {
                    "loss_terms": {
                        "ring": {
                            "_type": "ligand_ring_orientation",
                            "reference_ligand_path": str(ref_pdb),
                            **overrides,
                        }
                    }
                },
            }
        )
        with pytest.raises(StartupValidationError, match=expected_field):
            validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)



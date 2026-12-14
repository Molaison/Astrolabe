import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from astrolabe.posthoc.interface_audit import _bound_feedback


AUDIT_PROTOCOL_FIELDS = (
    "burial_definition",
    "buried_sasa_cutoff",
    "hbond_energy_cutoff",
    "hbond_method",
    "interface_definition",
    "interface_distance",
    "pair_energy_method",
    "polar_role_definition",
    "residue_identity",
    "sasa_method",
    "sasa_probe_radius",
    "satisfaction_definition",
    "scorefunction",
    "source_chain_namespace",
    "extra_residue_params",
    "pyrosetta_version",
    "decompose_bb_hb_into_pair_energies",
    "shape_method",
)

PNL_CCD = """data_PNL
_chem_comp.id PNL
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1  C 0 N -3.040  0.000  0.000
C2  C 0 N -1.520  0.000  0.000
C3  C 0 N -0.760  1.320  0.000
C4  C 0 N  0.760  1.320  0.000
C5  C 0 N  1.520  2.640  0.000
O1  O 0 N  2.950  2.640  0.000
H11 H 0 N -3.400  1.030  0.000
H12 H 0 N -3.400 -0.510  0.890
H13 H 0 N -3.400 -0.510 -0.890
H21 H 0 N -1.160 -0.510  0.890
H22 H 0 N -1.160 -0.510 -0.890
H31 H 0 N -1.120  1.830  0.890
H32 H 0 N -1.120  1.830 -0.890
H41 H 0 N  1.120  0.810  0.890
H42 H 0 N  1.120  0.810 -0.890
H51 H 0 Y  1.160  3.150  0.890
H52 H 0 N  1.160  3.150 -0.890
HO1 H 0 N  3.310  3.540  0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2  SING N
C2 C3  SING N
C3 C4  SING N
C4 C5  SING N
C5 O1  SING N
C1 H11 SING N
C1 H12 SING N
C1 H13 SING N
C2 H21 SING N
C2 H22 SING N
C3 H31 SING N
C3 H32 SING N
C4 H41 SING N
C4 H42 SING N
C5 H51 SING N
C5 H52 SING N
O1 HO1 SING N
"""


def _molfile_to_params_path() -> Path:
    candidates = [
        os.environ.get("GH_MOLFILE_TO_PARAMS"),
        "/rosetta/molfile_to_params.py",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    pytest.skip("molfile_to_params.py is not available in this environment")


def _write_covalent_fixtures(tmp_path):
    pyrosetta = pytest.importorskip("pyrosetta")
    import numpy as np
    from Bio.PDB import MMCIFIO, PDBParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    r = pyrosetta.rosetta
    if not r.basic.was_init_called():
        pyrosetta.init("-ignore_zero_occupancy false -mute all -beta")
    pose = pyrosetta.pose_from_sequence("AC")
    pose.pdb_info(r.core.pose.PDBInfo(pose))
    for i in (1, 2):
        pose.pdb_info().chain(i, "A")
        pose.pdb_info().number(i, 100 + i)

    cys = pose.residue(2)
    cb = np.array(tuple(cys.xyz("CB")), dtype=float)
    sg = np.array(tuple(cys.xyz("SG")), dtype=float)
    u = sg - cb
    u /= np.linalg.norm(u)
    ref_axis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(u, ref_axis)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)

    c5 = sg + 1.82 * u
    c4 = c5 + 1.52 * (0.33 * u + 0.94 * v)
    c3 = c4 + 1.52 * (0.85 * u - 0.35 * v + 0.39 * w)
    c2 = c3 + 1.52 * (0.33 * u + 0.94 * v)
    c1 = c2 + 1.52 * (0.85 * u - 0.35 * v + 0.39 * w)
    o1 = c5 + 1.43 * (0.33 * u - 0.47 * v + 0.81 * w)

    def hetatm_lines(chain_id, start_serial):
        atoms = (
            ("C1", "C", c1),
            ("C2", "C", c2),
            ("C3", "C", c3),
            ("C4", "C", c4),
            ("C5", "C", c5),
            ("O1", "O", o1),
        )
        return "".join(
            f"HETATM{start_serial + idx:5d}  {name:<3} PNL {chain_id}{201:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2}\n"
            for idx, (name, elem, xyz) in enumerate(atoms)
        )

    raw_pdb = tmp_path / "protein_raw.pdb"
    pose.dump_pdb(str(raw_pdb))
    protein_lines = [
        line for line in raw_pdb.read_text().splitlines()
        if line.startswith("ATOM  ") and line[76:78].strip() not in {"H", "D"}
    ]
    pdb_path = tmp_path / "bound.pdb"
    link_line = (
        f"LINK        {'SG':>4} CYS A{102:4d}                "
        f"{'C5':>4} PNL B{201:4d}     1555   1555  1.82\n"
    )
    pdb_path.write_text(
        link_line
        + "\n".join(protein_lines)
        + "\nTER\n"
        + hetatm_lines("B", len(protein_lines) + 1)
        + "END\n"
    )

    author_pdb = tmp_path / "bound_author_xy.pdb"
    author_lines = [line[:21] + "X" + line[22:] for line in protein_lines]
    author_pdb.write_text(
        "\n".join(author_lines)
        + "\nTER\n"
        + hetatm_lines("Y", len(author_lines) + 1)
        + "END\n"
    )
    cif_path = tmp_path / "bound.cif"
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True, PERMISSIVE=False).get_structure("bound", str(author_pdb)))
    writer.save(str(cif_path))
    data = MMCIF2Dict(str(cif_path))
    assert set(zip(data["_atom_site.label_asym_id"], data["_atom_site.auth_asym_id"])) == {
        ("A", "X"),
        ("B", "Y"),
    }
    cif_path.write_text(
        cif_path.read_text()
        + "\nloop_\n"
        + "_struct_conn.id\n"
        + "_struct_conn.conn_type_id\n"
        + "_struct_conn.ptnr1_label_asym_id\n"
        + "_struct_conn.ptnr1_label_seq_id\n"
        + "_struct_conn.ptnr1_label_atom_id\n"
        + "_struct_conn.ptnr2_label_asym_id\n"
        + "_struct_conn.ptnr2_label_seq_id\n"
        + "_struct_conn.ptnr2_label_atom_id\n"
        + "covale1 covale A 2 SG B . C5\n"
    )

    ccd_path = tmp_path / "PNL.cif"
    ccd_path.write_text(PNL_CCD)
    return cif_path, pdb_path, ccd_path


def test_bound_feedback_provenance_records_truthful_chain_namespace_for_mmcif_and_pdb(tmp_path):
    molfile_to_params = _molfile_to_params_path()
    cif_path, pdb_path, ccd_path = _write_covalent_fixtures(tmp_path)

    task_config = {
        "seqs": {"A": None, "B": None},
        "covalent_bonds": [
            {
                "atom1": {"chain_id": "A", "resseq": 2, "atom_name": "SG"},
                "atom2": {"chain_id": "B", "resseq": 1, "atom_name": "C5"},
            }
        ],
    }

    def run_audit(structure_path, label):
        args = SimpleNamespace(
            structure=str(structure_path),
            binder_chains=["A"],
            target_chains=["B"],
            covalent_ccd=str(ccd_path),
            molfile_to_params=str(molfile_to_params),
            output=str(tmp_path / f"{label}.json"),
        )
        return _bound_feedback(args, task_config, {}).to_dict()

    mmcif_audit = run_audit(cif_path, "mmcif")
    pdb_audit = run_audit(pdb_path, "pdb")

    for audit_dict, expected_namespace in (
        (mmcif_audit, "mmCIF _atom_site.label_asym_id"),
        (pdb_audit, "PDB chainID"),
    ):
        provenance = audit_dict["provenance"]
        missing = [key for key in AUDIT_PROTOCOL_FIELDS if not provenance.get(key)]
        assert missing == [], f"Missing audit protocol fields: {missing}"
        assert provenance["source_chain_namespace"] == expected_namespace
        params_meta = json.loads(provenance["extra_residue_params"])
        assert len(params_meta) == 1
        assert params_meta[0]["name"] == "PNL.params"
        assert len(params_meta[0]["sha256"]) == 64
        assert provenance["decompose_bb_hb_into_pair_energies"] == "true"

    assert json.loads(mmcif_audit["provenance"]["physical_chain_author_ids"]) == {
        "A": ["X"],
        "B": ["Y"],
    }
    assert "rosetta_chain_normalization" in mmcif_audit["provenance"]
    assert "physical_chain_author_ids" not in pdb_audit["provenance"]
    assert "rosetta_chain_normalization" not in pdb_audit["provenance"]

    try:
        from vdm_design.diagnostics import AUDIT_PROTOCOL_FIELDS as vdm_fields, compare_audits
    except ImportError:
        return
    assert set(vdm_fields) == set(AUDIT_PROTOCOL_FIELDS)
    assert compare_audits(mmcif_audit, mmcif_audit)["interface"]["net_buns_reduction"] == 0
    assert compare_audits(pdb_audit, pdb_audit)["interface"]["net_buns_reduction"] == 0
    with pytest.raises(ValueError, match="protocols"):
        compare_audits(mmcif_audit, pdb_audit)


def test_analyze_interface_records_chain_namespace_for_pdb_and_mmcif(tmp_path):
    pyrosetta = pytest.importorskip("pyrosetta")
    from Bio.PDB import MMCIFIO, PDBParser
    from astrolabe.mutators.rfd4_feedback import analyze_interface

    r = pyrosetta.rosetta
    if not r.basic.was_init_called():
        pyrosetta.init("-ignore_zero_occupancy false -mute all -beta")
    pose = pyrosetta.pose_from_sequence("AS")
    other = pose.clone()
    for i in range(1, other.total_residue() + 1):
        for j in range(1, other.residue(i).natoms() + 1):
            other.set_xyz(
                r.core.id.AtomID(j, i),
                other.residue(i).xyz(j) + r.numeric.xyzVector_double_t(40.0, 0.0, 0.0),
            )
    r.core.pose.append_pose_to_pose(pose, other, True)
    pose.pdb_info(r.core.pose.PDBInfo(pose))
    for i in range(1, 5):
        pose.pdb_info().chain(i, "A" if i <= 2 else "B")

    pdb_path = tmp_path / "pair.pdb"
    pose.dump_pdb(str(pdb_path))
    cif_path = tmp_path / "pair.cif"
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True, PERMISSIVE=False).get_structure("pair", str(pdb_path)))
    writer.save(str(cif_path))

    pdb_audit = analyze_interface(pdb_path, ("A",), ("B",), extra_residue_params=()).to_dict()
    cif_audit = analyze_interface(cif_path, ("A",), ("B",), extra_residue_params=()).to_dict()

    for audit_dict, expected_namespace in (
        (pdb_audit, "PDB chainID"),
        (cif_audit, "mmCIF _atom_site.label_asym_id"),
    ):
        provenance = audit_dict["provenance"]
        missing = [key for key in AUDIT_PROTOCOL_FIELDS if not provenance.get(key)]
        assert missing == []
        assert provenance["source_chain_namespace"] == expected_namespace

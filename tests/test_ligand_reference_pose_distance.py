"""Behavior tests for ligand_aligned_reference_pose_distance (centroid and atom_rmsd)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.config.loss_metadata import loss_index
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine, loss_registry, use_loss_runtime_context
from astrolabe.losses.interaction import ligand_aligned_reference_pose_distance


def _protein_protomer(seq: str) -> SimpleNamespace:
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


def _scores_with_pose(name: str, pose: object) -> Scores:
    return Scores(
        names=[name],
        overall=OverallScores(),
        artifacts=ScoreArtifacts(poses=SimpleNamespace(poses={name: pose})),
    )


def _helix_ca_coords(n_res: int = 8) -> np.ndarray:
    coords = []
    for idx in range(n_res):
        angle = idx * 1.1
        coords.append([3.2 * np.cos(angle), 3.2 * np.sin(angle), 1.5 * idx])
    return np.asarray(coords, dtype=float)


def _asymmetric_macrocycle_atoms() -> list[tuple[str, str, np.ndarray]]:
    # Symmetric centroid at (10.0, 0.0, 4.0) with asymmetric atom identities across x.
    center = np.array([10.0, 0.0, 4.0], dtype=float)
    offsets = [
        ("C1A", "C", np.array([-3.0, -1.0, 0.0])),
        ("O1A", "O", np.array([-4.0, 0.5, 0.5])),
        ("C2B", "C", np.array([3.0, 1.0, 0.0])),
        ("O2B", "O", np.array([4.0, -0.5, -0.5])),
        ("N1C", "N", np.array([0.0, 2.0, 0.0])),
        ("N2D", "N", np.array([0.0, -2.0, 0.0])),
    ]
    return [(name, elem, center + delta) for name, elem, delta in offsets]


def _rigid_transform(coords: np.ndarray, *, theta: float, shift: np.ndarray) -> np.ndarray:
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return coords @ rot + shift


def _flip_180_about_z(atoms: list[tuple[str, str, np.ndarray]]) -> list[tuple[str, str, np.ndarray]]:
    coords = np.vstack([coord for _, _, coord in atoms])
    centroid = coords.mean(axis=0)
    flip = np.diag([-1.0, -1.0, 1.0])
    return [
        (name, elem, (coord - centroid) @ flip + centroid)
        for name, elem, coord in atoms
    ]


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
    icode: str = " ",
    occupancy: float = 1.0,
) -> str:
    padded_name = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
    alt = (altloc or " ")[:1]
    ic = (icode or " ")[:1]
    x_txt = f"{coord[0]:8.3f}" if np.isfinite(coord[0]) else f"{str(coord[0]):>8s}"
    y_txt = f"{coord[1]:8.3f}" if np.isfinite(coord[1]) else f"{str(coord[1]):>8s}"
    z_txt = f"{coord[2]:8.3f}" if np.isfinite(coord[2]) else f"{str(coord[2]):>8s}"
    elem_txt = f"{element:>2s}" if element else "  "
    return (
        f"{record:<6s}{serial:5d} {padded_name:4s}{alt:1s}{resname:>3s} {chain_id:1s}{resseq:4d}{ic:1s}   "
        f"{x_txt}{y_txt}{z_txt}{occupancy:6.2f}  0.00          {elem_txt}"
    )


def _write_pdb(
    path: Path,
    protein_ca: np.ndarray | None,
    ligand_residues: list[tuple[str, int, str, list[tuple[str, str, np.ndarray]]]],
) -> Path:
    lines: list[str] = []
    serial = 1
    if protein_ca is not None:
        for idx, coord in enumerate(protein_ca, start=1):
            lines.append(_format_pdb_atom(serial, "ATOM", "CA", "ALA", "A", idx, coord, "C"))
            serial += 1
        lines.append("TER")
    for chain_id, resseq, resname, atoms in ligand_residues:
        for atom in atoms:
            name, elem, coord = atom[:3]
            altloc = atom[3] if len(atom) > 3 else " "
            icode = atom[4] if len(atom) > 4 else " "
            lines.append(
                _format_pdb_atom(
                    serial,
                    "HETATM",
                    name,
                    resname,
                    chain_id,
                    resseq,
                    coord,
                    elem,
                    altloc=altloc,
                    icode=icode,
                )
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_mmcif(
    path: Path,
    protein_ca: np.ndarray,
    ligand_residues: list[tuple[str, int, str, list[tuple[str, str, np.ndarray]]]],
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
    for idx, coord in enumerate(protein_ca, start=1):
        x_txt = f"{coord[0]:.3f}" if np.isfinite(coord[0]) else str(coord[0])
        y_txt = f"{coord[1]:.3f}" if np.isfinite(coord[1]) else str(coord[1])
        z_txt = f"{coord[2]:.3f}" if np.isfinite(coord[2]) else str(coord[2])
        lines.append(
            f"ATOM {serial} C CA . ALA A 1 {idx} ? "
            f"{x_txt} {y_txt} {z_txt} 1.00 0.00 {idx} A 1"
        )
        serial += 1
    for chain_id, resseq, resname, atoms in ligand_residues:
        for atom in atoms:
            name, elem, coord = atom[:3]
            altloc = (atom[3].strip() if len(atom) > 3 else "") or "."
            icode = (atom[4].strip() if len(atom) > 4 else "") or "?"
            model_num = atom[5] if len(atom) > 5 else 1
            x_txt = f"{coord[0]:.3f}" if np.isfinite(coord[0]) else str(coord[0])
            y_txt = f"{coord[1]:.3f}" if np.isfinite(coord[1]) else str(coord[1])
            z_txt = f"{coord[2]:.3f}" if np.isfinite(coord[2]) else str(coord[2])
            lines.append(
                f"HETATM {serial} {elem} {name} {altloc} {resname} {chain_id} 2 . {icode} "
                f"{x_txt} {y_txt} {z_txt} 1.00 0.00 {resseq} {chain_id} {model_num}"
            )
            serial += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class _Vec3:
    x: float
    y: float
    z: float


class _FakeAtomType:
    def __init__(self, element: str, *, virtual: bool = False):
        self._element = element
        self._virtual = virtual

    def element(self) -> str:
        return self._element

    def is_virtual(self) -> bool:
        return self._virtual


class _FakePoseResidue:
    def __init__(self, atoms: list[tuple[str, str, np.ndarray, bool]]):
        self._atoms = atoms
        self._by_name = {name.strip(): coord for name, _elem, coord, _virt in atoms}

    def natoms(self) -> int:
        return len(self._atoms)

    def atom_type(self, idx: int) -> _FakeAtomType:
        _name, elem, _coord, virtual = self._atoms[idx - 1]
        return _FakeAtomType(elem, virtual=virtual)

    def atom_name(self, idx: int) -> str:
        return self._atoms[idx - 1][0]

    def has(self, name: str) -> bool:
        return name.strip() in self._by_name

    def xyz(self, key: int | str) -> _Vec3:
        coord = self._by_name[key.strip()] if isinstance(key, str) else self._atoms[key - 1][2]
        return _Vec3(float(coord[0]), float(coord[1]), float(coord[2]))


class _FakePose:
    def __init__(self, residues: list[tuple[str, int, str, _FakePoseResidue]]):
        self._chains = [chain for chain, _num, _icode, _res in residues]
        self._numbers = [num for _chain, num, _icode, _res in residues]
        self._icodes = [icode for _chain, _num, icode, _res in residues]
        self._residues = [res for _chain, _num, _icode, res in residues]

    def total_residue(self) -> int:
        return len(self._residues)

    def pdb_info(self):
        return self

    def chain(self, idx: int) -> str:
        return self._chains[idx - 1]

    def number(self, idx: int) -> int:
        return self._numbers[idx - 1]

    def icode(self, idx: int) -> str:
        return self._icodes[idx - 1]

    def residue(self, idx: int) -> _FakePoseResidue:
        return self._residues[idx - 1]


def _build_fake_pose(
    protein_ca: np.ndarray,
    ligand_residues: list[tuple],
) -> _FakePose:
    residues: list[tuple[str, int, str, _FakePoseResidue]] = []
    for idx, coord in enumerate(protein_ca, start=1):
        residues.append(("A", idx, " ", _FakePoseResidue([(" CA ", "C", coord, False)])))
    next_resseq_by_chain: dict[str, int] = {}
    for entry in ligand_residues:
        if len(entry) == 2:
            chain_id, atoms = entry
            resseq = next_resseq_by_chain.get(chain_id, 1)
            next_resseq_by_chain[chain_id] = resseq + 1
            icode = " "
        elif len(entry) == 3:
            chain_id, resseq, atoms = entry
            icode = " "
        else:
            chain_id, resseq, icode, atoms = entry
        residues.append((chain_id, int(resseq), str(icode), _FakePoseResidue(atoms)))
    return _FakePose(residues)


def test_default_centroid_unchanged_and_atom_rmsd_detects_in_place_180_flip(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_ligand.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Rigidly rotate and translate the entire complex: both modes must return ~0 A.
    shift = np.array([12.5, -7.25, 3.5])
    theta = 0.85
    cur_ca = _rigid_transform(ref_ca, theta=theta, shift=shift)
    cur_lig_native = [
        (name, elem, _rigid_transform(coord[None, :], theta=theta, shift=shift)[0])
        for name, elem, coord in ref_lig
    ]
    # Reverse atom order and include an extra hydrogen to verify name-based pairing and H filtering.
    cur_lig_native_with_h = list(reversed(cur_lig_native)) + [
        ("H1A", "H", cur_lig_native[0][2] + np.array([1.0, 0.0, 0.0]))
    ]
    native_pdb = _write_pdb(tmp_path / "native.pdb", cur_ca, [("B", 1, "ZBV", cur_lig_native_with_h)])
    native_cif = _write_mmcif(tmp_path / "native.cif", cur_ca, [("B", 1, "ZBV", cur_lig_native_with_h)])

    # 180-degree in-place flip around the ligand centroid (plus rigid body transform):
    # centroid stays identical (0.0 A), while matched heavy-atom RMSD is large.
    flipped_ref_lig = _flip_180_about_z(ref_lig)
    expected_flip_rmsd = float(
        np.sqrt(
            np.mean(
                [
                    np.sum((flipped[2] - orig[2]) ** 2)
                    for orig, flipped in zip(ref_lig, flipped_ref_lig)
                ]
            )
        )
    )
    assert expected_flip_rmsd > 5.0

    cur_lig_flipped = [
        (name, elem, _rigid_transform(coord[None, :], theta=theta, shift=shift)[0])
        for name, elem, coord in flipped_ref_lig
    ]
    flipped_pdb = _write_pdb(tmp_path / "flipped.pdb", cur_ca, [("B", 1, "ZBV", cur_lig_flipped)])
    flipped_cif = _write_mmcif(tmp_path / "flipped.cif", cur_ca, [("B", 1, "ZBV", cur_lig_flipped)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
    )

    with use_loss_runtime_context(state):
        for native_path, flipped_path in ((native_pdb, flipped_pdb), (native_cif, flipped_cif)):
            native_eval = _scores_with_structure("AB", native_path)
            flipped_eval = _scores_with_structure("AB", flipped_path)

            default_native = ligand_aligned_reference_pose_distance(native_eval, **common_kwargs)["AB"]
            centroid_native = ligand_aligned_reference_pose_distance(
                native_eval, distance_mode="centroid", **common_kwargs
            )["AB"]
            rmsd_native = ligand_aligned_reference_pose_distance(
                native_eval, distance_mode="atom_rmsd", **common_kwargs
            )["AB"]
            assert default_native == pytest.approx(0.0, abs=1e-2)
            assert centroid_native == pytest.approx(default_native, abs=1e-12)
            assert rmsd_native == pytest.approx(0.0, abs=1e-2)

            default_flipped = ligand_aligned_reference_pose_distance(flipped_eval, **common_kwargs)["AB"]
            rmsd_flipped = ligand_aligned_reference_pose_distance(
                flipped_eval, distance_mode="atom_rmsd", **common_kwargs
            )["AB"]
            assert default_flipped == pytest.approx(0.0, abs=1e-2)
            assert rmsd_flipped == pytest.approx(expected_flip_rmsd, abs=1e-2)


def test_pose_path_supports_centroid_and_atom_rmsd_and_skips_hydrogens_and_virtuals(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_ligand.pdb", None, [("B", 1, "ZBV", ref_lig)])

    shift = np.array([-4.0, 9.0, -2.0])
    theta = -1.2
    cur_ca = _rigid_transform(ref_ca, theta=theta, shift=shift)
    flipped_ref_lig = _flip_180_about_z(ref_lig)
    expected_flip_rmsd = float(
        np.sqrt(
            np.mean(
                [
                    np.sum((flipped[2] - orig[2]) ** 2)
                    for orig, flipped in zip(ref_lig, flipped_ref_lig)
                ]
            )
        )
    )

    native_pose_atoms = [
        (f" {name:<3s}", elem, _rigid_transform(coord[None, :], theta=theta, shift=shift)[0], False)
        for name, elem, coord in ref_lig
    ] + [
        (" H1A", "H", np.array([99.0, 99.0, 99.0]), False),
    ]
    native_pose_with_virtual_atoms = native_pose_atoms + [
        (" V1 ", "X", np.array([-99.0, -99.0, -99.0]), True),
    ]
    flipped_pose_atoms = [
        (f" {name:<3s}", elem, _rigid_transform(coord[None, :], theta=theta, shift=shift)[0], False)
        for name, elem, coord in flipped_ref_lig
    ]

    native_pose = _build_fake_pose(cur_ca, [("B", native_pose_atoms)])
    native_pose_with_virtual = _build_fake_pose(cur_ca, [("B", native_pose_with_virtual_atoms)])
    flipped_pose = _build_fake_pose(cur_ca, [("B", flipped_pose_atoms)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", native_pose), distance_mode="centroid", **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-2)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", native_pose), distance_mode="atom_rmsd", **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-2)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", native_pose_with_virtual),
            distance_mode="atom_rmsd",
            **common_kwargs,
        )["AB"] == pytest.approx(0.0, abs=1e-2)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", flipped_pose), distance_mode="centroid", **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-2)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", flipped_pose), distance_mode="atom_rmsd", **common_kwargs
        )["AB"] == pytest.approx(expected_flip_rmsd, abs=1e-2)


def test_multi_residue_ligand_keys_by_residue_ordinal_without_atom_name_collision(tmp_path):
    ref_ca = _helix_ca_coords(8)
    res1 = [("C1", "C", np.array([10.0, 0.0, 2.0])), ("O1", "O", np.array([11.0, 0.0, 2.0]))]
    res2 = [("C1", "C", np.array([10.0, 4.0, 2.0])), ("O1", "O", np.array([11.0, 4.0, 2.0]))]
    ref_complex = _write_pdb(
        tmp_path / "ref_multi.pdb", ref_ca, [("B", 1, "LG1", res1), ("B", 2, "LG2", res2)]
    )
    ref_ligand = _write_pdb(
        tmp_path / "ref_multi_lig.pdb", None, [("B", 1, "LG1", res1), ("B", 2, "LG2", res2)]
    )
    # Shift only residue 2 by +2.0 A along z -> mean squared diff = (0 + 0 + 4 + 4)/4 = 2.0 -> RMSD = sqrt(2).
    res2_shifted = [(name, elem, coord + np.array([0.0, 0.0, 2.0])) for name, elem, coord in res2]
    cur_pdb = _write_pdb(
        tmp_path / "cur_multi.pdb", ref_ca, [("B", 1, "LG1", res1), ("B", 2, "LG2", res2_shifted)]
    )
    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        rmsd = ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", cur_pdb),
            reference_structure_path=str(ref_complex),
            reference_ligand_path=str(ref_ligand),
            reference_structure_chain="A",
            current_structure_chain="A",
            min_ca_atoms=4,
            distance_mode="atom_rmsd",
        )["AB"]
    assert rmsd == pytest.approx(np.sqrt(2.0), abs=1e-3)


@pytest.mark.parametrize("bad_mode", ["", "rmsd", "heavy_atom_rmsd", "heavy", 123, None, True])
def test_invalid_distance_mode_rejected_at_runtime_and_startup(tmp_path, bad_mode):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_ligand.pdb", None, [("B", 1, "ZBV", ref_lig)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state), pytest.raises(ValueError, match="distance_mode"):
        ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", ref_complex),
            reference_structure_path=str(ref_complex),
            reference_ligand_path=str(ref_ligand),
            reference_structure_chain="A",
            current_structure_chain="A",
            min_ca_atoms=4,
            distance_mode=bad_mode,
        )

    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "pose_dist": {
                        "_type": "ligand_aligned_reference_pose_distance",
                        "reference_structure_path": str(ref_complex),
                        "reference_ligand_path": str(ref_ligand),
                        "reference_structure_chain": "A",
                        "current_structure_chain": "A",
                        "distance_mode": bad_mode,
                    }
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="distance_mode"):
        validate_startup_config(cfg, check_dependencies=False)


def test_atom_rmsd_rejects_missing_extra_and_duplicate_heavy_atoms(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_ligand.pdb", None, [("B", 1, "ZBV", ref_lig)])

    missing_pdb = _write_pdb(tmp_path / "missing.pdb", ref_ca, [("B", 1, "ZBV", ref_lig[:-1])])
    extra_pdb = _write_pdb(
        tmp_path / "extra.pdb",
        ref_ca,
        [("B", 1, "ZBV", ref_lig + [("X9Z", "C", ref_lig[0][2] + np.array([1.0, 0.0, 0.0]))])],
    )
    renamed = ref_lig[:-1] + [("X9Z", "C", ref_lig[-1][2])]
    renamed_pdb = _write_pdb(tmp_path / "renamed.pdb", ref_ca, [("B", 1, "ZBV", renamed)])
    duplicated = ref_lig + [(ref_lig[0][0], "C", ref_lig[0][2] + np.array([0.1, 0.0, 0.0]))]

    missing_pose = _build_fake_pose(
        ref_ca,
        [("B", [(name, elem, coord, False) for name, elem, coord in ref_lig[:-1]])],
    )
    extra_pose = _build_fake_pose(
        ref_ca,
        [
            (
                "B",
                [(name, elem, coord, False) for name, elem, coord in ref_lig]
                + [("X9Z", "C", ref_lig[0][2] + np.array([1.0, 0.0, 0.0]), False)],
            )
        ],
    )
    dup_pose = _build_fake_pose(
        ref_ca,
        [("B", [(name, elem, coord, False) for name, elem, coord in duplicated])],
    )

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )

    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="missing 1 reference heavy atom"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", missing_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="unexpected 1 current heavy atom"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", extra_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="ligand heavy-atom mismatch"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", renamed_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="missing 1 reference heavy atom"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", missing_pose), **common_kwargs)
        with pytest.raises(ValueError, match="unexpected 1 current heavy atom"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", extra_pose), **common_kwargs)
        with pytest.raises(ValueError, match="duplicate heavy-atom name"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", dup_pose), **common_kwargs)


def test_registry_loss_engine_and_startup_accept_distance_mode(tmp_path):
    assert "distance_mode" in loss_index()["ligand_aligned_reference_pose_distance"].optional_params
    assert "distance_mode" in loss_registry.get_metadata("ligand_aligned_reference_pose_distance").optional_params

    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    flipped_lig = _flip_180_about_z(ref_lig)
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_ligand.pdb", None, [("B", 1, "ZBV", ref_lig)])
    flipped_pdb = _write_pdb(tmp_path / "flipped.pdb", ref_ca, [("B", 1, "ZBV", flipped_lig)])

    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "pose_centroid": {
                        "_type": "ligand_aligned_reference_pose_distance",
                        "reference_structure_path": str(ref_complex),
                        "reference_ligand_path": str(ref_ligand),
                        "reference_structure_chain": "A",
                        "current_structure_chain": "A",
                        "min_ca_atoms": 4,
                    },
                    "pose_rmsd": {
                        "_type": "ligand_aligned_reference_pose_distance",
                        "reference_structure_path": str(ref_complex),
                        "reference_ligand_path": str(ref_ligand),
                        "reference_structure_chain": "A",
                        "current_structure_chain": "A",
                        "min_ca_atoms": 4,
                        "distance_mode": "atom_rmsd",
                    },
                }
            },
        }
    )
    validate_startup_config(cfg, check_dependencies=False)

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    ctx = global_config.build_runtime_context(state)
    engine = LossEngine(OmegaConf.to_container(cfg.loss, resolve=True), runtime_context=ctx)
    engine.setup("pose_centroid + pose_rmsd", None, None)

    _weighted, env = engine.compute_loss(_scores_with_structure("AB", flipped_pdb), runtime_config={})
    assert env["pose_centroid"] == pytest.approx(0.0, abs=1e-2)
    assert env["pose_rmsd"] > 5.0


def test_single_residue_standalone_reference_pairs_across_different_chain_and_resseq(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref_complex.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    # Standalone reference ligand uses a different chain ID ("L") and resseq (99).
    ref_ligand = _write_pdb(tmp_path / "ref_ligand_L.pdb", None, [("L", 99, "ZBV", ref_lig)])
    cur_pdb = _write_pdb(tmp_path / "cur.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        rmsd = ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", cur_pdb),
            reference_structure_path=str(ref_complex),
            reference_ligand_path=str(ref_ligand),
            reference_structure_chain="A",
            current_structure_chain="A",
            min_ca_atoms=4,
            distance_mode="atom_rmsd",
        )["AB"]
    assert rmsd == pytest.approx(0.0, abs=1e-3)


def test_multichain_canonical_pairing_handles_reordered_chains_and_rejects_mismatched_chains(tmp_path):
    ref_ca = _helix_ca_coords(8)
    lig_b = [("C1", "C", np.array([10.0, 0.0, 2.0])), ("O1", "O", np.array([11.0, 0.0, 2.0]))]
    lig_c = [("C1", "C", np.array([20.0, 0.0, 2.0])), ("O1", "O", np.array([21.0, 0.0, 2.0]))]

    ref_complex = _write_pdb(
        tmp_path / "ref_abc.pdb",
        ref_ca,
        [("B", 1, "LG1", lig_b), ("C", 1, "LG2", lig_c)],
    )
    ref_ligand = _write_pdb(
        tmp_path / "ref_bc_lig.pdb",
        None,
        [("B", 1, "LG1", lig_b), ("C", 1, "LG2", lig_c)],
    )
    # Reordered chains (C, B) in both PDB and mmCIF must still align to 0.0 A (not 10.0 A).
    reordered_pdb = _write_pdb(
        tmp_path / "cur_cb.pdb",
        ref_ca,
        [("C", 1, "LG2", lig_c), ("B", 1, "LG1", lig_b)],
    )
    reordered_cif = _write_mmcif(
        tmp_path / "cur_cb.cif",
        ref_ca,
        [("C", 1, "LG2", lig_c), ("B", 1, "LG1", lig_b)],
    )
    # Reordered chains on a Pose must also pair by canonical (chain, resseq, icode, atom_name).
    reordered_pose = _build_fake_pose(
        ref_ca,
        [
            ("C", 1, " ", [(n, e, c, False) for n, e, c in lig_c]),
            ("B", 1, " ", [(n, e, c, False) for n, e, c in lig_b]),
        ],
    )
    # Mismatched chain IDs (B, D) vs (B, C) must raise ValueError, never silently pair by order.
    mismatched_pdb = _write_pdb(
        tmp_path / "cur_bd.pdb",
        ref_ca,
        [("B", 1, "LG1", lig_b), ("D", 1, "LG2", lig_c)],
    )
    mismatched_pose = _build_fake_pose(
        ref_ca,
        [
            ("B", 1, " ", [(n, e, c, False) for n, e, c in lig_b]),
            ("D", 1, " ", [(n, e, c, False) for n, e, c in lig_c]),
        ],
    )

    state_abc = _runtime_state(
        {"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer(), "C": _ligand_protomer()}
    )
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state_abc):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("ABC", reordered_pdb), **common_kwargs
        )["ABC"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("ABC", reordered_cif), **common_kwargs
        )["ABC"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("ABC", reordered_pose), **common_kwargs
        )["ABC"] == pytest.approx(0.0, abs=1e-3)

    # For mismatched chain IDs, use oligo "ABCD" where B and D are selected as ligand_targets.
    state_abcd = _runtime_state(
        {
            "A": _protein_protomer("AAAAAAAA"),
            "B": _ligand_protomer(),
            "C": _protein_protomer("AAAAAAAA"),
            "D": _ligand_protomer(),
        }
    )
    with use_loss_runtime_context(state_abcd):
        with pytest.raises(ValueError, match="ligand heavy-atom mismatch"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("ABCD", mismatched_pdb),
                ligand_targets=["B", "D"],
                **common_kwargs,
            )
        with pytest.raises(ValueError, match="ligand heavy-atom mismatch"):
            ligand_aligned_reference_pose_distance(
                _scores_with_pose("ABCD", mismatched_pose),
                ligand_targets=["B", "D"],
                **common_kwargs,
            )


def test_duplicate_residue_identity_rejected_in_pdb_mmcif_and_pose(tmp_path):
    ref_ca = _helix_ca_coords(8)
    res1 = [("C1", "C", np.array([10.0, 0.0, 2.0])), ("O1", "O", np.array([11.0, 0.0, 2.0]))]
    res2 = [("C2", "C", np.array([12.0, 0.0, 2.0])), ("O2", "O", np.array([13.0, 0.0, 2.0]))]
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "LG1", res1)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "LG1", res1)])

    # Two distinct resnames sharing (B, 1, '') in PDB and mmCIF.
    dup_res_pdb = _write_pdb(
        tmp_path / "dup_res.pdb",
        ref_ca,
        [("B", 1, "LG1", res1), ("B", 1, "LG2", res2)],
    )
    dup_res_cif = _write_mmcif(
        tmp_path / "dup_res.cif",
        ref_ca,
        [("B", 1, "LG1", res1), ("B", 1, "LG2", res2)],
    )
    # Two separate pose residues sharing (B, 1, '').
    dup_res_pose = _build_fake_pose(
        ref_ca,
        [
            ("B", 1, " ", [(n, e, c, False) for n, e, c in res1]),
            ("B", 1, " ", [(n, e, c, False) for n, e, c in res2]),
        ],
    )

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="duplicate ligand residue identity"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", dup_res_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="duplicate ligand residue identity"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", dup_res_cif), **common_kwargs)
        with pytest.raises(ValueError, match="duplicate ligand residue identity"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", dup_res_pose), **common_kwargs)


def test_raw_parser_rejects_duplicate_blank_altloc_and_conflicting_altlocs_in_pdb_and_mmcif(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Duplicate blank-altloc C1A record (Bio.PDB PDBParser silently drops this!).
    dup_blank_atoms = ref_lig + [(ref_lig[0][0], "C", ref_lig[0][2] + np.array([2.5, 0.0, 0.0]))]
    dup_blank_pdb = _write_pdb(tmp_path / "dup_blank.pdb", ref_ca, [("B", 1, "ZBV", dup_blank_atoms)])
    dup_blank_cif = _write_mmcif(tmp_path / "dup_blank.cif", ref_ca, [("B", 1, "ZBV", dup_blank_atoms)])

    # Disordered single atom C1A(A) + C1A(B).
    disordered_atoms = [
        (ref_lig[0][0], ref_lig[0][1], ref_lig[0][2], "A"),
        (ref_lig[0][0], ref_lig[0][1], ref_lig[0][2] + np.array([1.0, 0.0, 0.0]), "B"),
        *ref_lig[1:],
    ]
    disordered_pdb = _write_pdb(tmp_path / "disordered.pdb", ref_ca, [("B", 1, "ZBV", disordered_atoms)])
    disordered_cif = _write_mmcif(tmp_path / "disordered.cif", ref_ca, [("B", 1, "ZBV", disordered_atoms)])

    # Conflicting altlocs across distinct atoms C1A(A) + O1A(B) (Bio.PDB stitches nonexistent conformer!).
    conflicting_atoms = [
        (ref_lig[0][0], ref_lig[0][1], ref_lig[0][2], "A"),
        (ref_lig[1][0], ref_lig[1][1], ref_lig[1][2], "B"),
        *ref_lig[2:],
    ]
    conflicting_pdb = _write_pdb(tmp_path / "conflicting.pdb", ref_ca, [("B", 1, "ZBV", conflicting_atoms)])
    conflicting_cif = _write_mmcif(tmp_path / "conflicting.cif", ref_ca, [("B", 1, "ZBV", conflicting_atoms)])

    # Single consistent non-blank altloc ("A") is unambiguous and accepted.
    consistent_alt_atoms = [(n, e, c, "A") for n, e, c in ref_lig]
    consistent_alt_pdb = _write_pdb(tmp_path / "consistent_alt.pdb", ref_ca, [("B", 1, "ZBV", consistent_alt_atoms)])
    consistent_alt_cif = _write_mmcif(tmp_path / "consistent_alt.cif", ref_ca, [("B", 1, "ZBV", consistent_alt_atoms)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="duplicate heavy-atom name"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", dup_blank_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="duplicate heavy-atom name"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", dup_blank_cif), **common_kwargs)
        with pytest.raises(ValueError, match="altloc"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", disordered_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="altloc"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", disordered_cif), **common_kwargs)
        with pytest.raises(ValueError, match="altloc"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", conflicting_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="altloc"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", conflicting_cif), **common_kwargs)

        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", consistent_alt_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", consistent_alt_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)


def test_multimodel_pdb_and_mmcif_read_first_model_only(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Multi-model PDB: model 1 matches reference, model 2 is shifted by +50 A.
    pdb_lines = ["MODEL        1"]
    serial = 1
    for idx, coord in enumerate(ref_ca, start=1):
        pdb_lines.append(_format_pdb_atom(serial, "ATOM", "CA", "ALA", "A", idx, coord, "C"))
        serial += 1
    pdb_lines.append("TER")
    for name, elem, coord in ref_lig:
        pdb_lines.append(_format_pdb_atom(serial, "HETATM", name, "ZBV", "B", 1, coord, elem))
        serial += 1
    pdb_lines.append("ENDMDL")
    pdb_lines.append("MODEL        2")
    for name, elem, coord in ref_lig:
        pdb_lines.append(
            _format_pdb_atom(serial, "HETATM", name, "ZBV", "B", 1, coord + np.array([50.0, 0.0, 0.0]), elem)
        )
        serial += 1
    pdb_lines.extend(["ENDMDL", "END"])
    multimodel_pdb = tmp_path / "multimodel.pdb"
    multimodel_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    # Multi-model mmCIF: model 1 matches reference, model 2 is shifted by +50 A.
    multimodel_atoms = [
        (n, e, c, ".", "?", 1) for n, e, c in ref_lig
    ] + [
        (n, e, c + np.array([50.0, 0.0, 0.0]), ".", "?", 2) for n, e, c in ref_lig
    ]
    multimodel_cif = _write_mmcif(tmp_path / "multimodel.cif", ref_ca, [("B", 1, "ZBV", multimodel_atoms)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", multimodel_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", multimodel_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)


def test_deuterium_excluded_consistently_in_pdb_mmcif_and_pose(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    lig_with_deuterium = ref_lig + [
        ("D1A", "D", ref_lig[0][2] + np.array([1.0, 0.0, 0.0])),
        ("D2A", "", ref_lig[0][2] + np.array([0.0, 1.0, 0.0])),  # blank element col in PDB
    ]
    cur_pdb = _write_pdb(tmp_path / "cur_d.pdb", ref_ca, [("B", 1, "ZBV", lig_with_deuterium)])
    cur_cif = _write_mmcif(
        tmp_path / "cur_d.cif",
        ref_ca,
        [("B", 1, "ZBV", ref_lig + [("D1A", "D", ref_lig[0][2] + np.array([1.0, 0.0, 0.0]))])],
    )
    cur_pose = _build_fake_pose(
        ref_ca,
        [
            (
                "B",
                1,
                " ",
                [(n, e, c, False) for n, e, c in ref_lig]
                + [(" D1A", "D", np.array([99.0, 99.0, 99.0]), False)],
            )
        ],
    )

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", cur_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", cur_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", cur_pose), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)


def test_nonfinite_coords_and_collinear_ca_rejected_with_value_error(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Non-finite ligand heavy-atom coordinates (NaN in PDB, Inf in mmCIF, NaN in Pose).
    nan_lig = [(ref_lig[0][0], ref_lig[0][1], np.array([float("nan"), 0.0, 0.0])), *ref_lig[1:]]
    inf_lig = [(ref_lig[0][0], ref_lig[0][1], np.array([float("inf"), 0.0, 0.0])), *ref_lig[1:]]
    nan_lig_pdb = _write_pdb(tmp_path / "nan_lig.pdb", ref_ca, [("B", 1, "ZBV", nan_lig)])
    inf_lig_cif = _write_mmcif(tmp_path / "inf_lig.cif", ref_ca, [("B", 1, "ZBV", inf_lig)])
    nan_lig_pose = _build_fake_pose(
        ref_ca,
        [("B", 1, " ", [(n, e, c, False) for n, e, c in nan_lig])],
    )

    # Non-finite protein CA coordinates in PDB and Pose.
    nan_ca = ref_ca.copy()
    nan_ca[2, 1] = float("nan")
    nan_ca_pdb = _write_pdb(tmp_path / "nan_ca.pdb", nan_ca, [("B", 1, "ZBV", ref_lig)])
    nan_ca_pose = _build_fake_pose(
        nan_ca,
        [("B", 1, " ", [(n, e, c, False) for n, e, c in ref_lig])],
    )

    # Degenerate collinear CA coordinates (all along the z-axis).
    collinear_ca = np.asarray([[0.0, 0.0, 1.5 * i] for i in range(8)], dtype=float)
    collinear_ref = _write_pdb(tmp_path / "collinear_ref.pdb", collinear_ca, [("B", 1, "ZBV", ref_lig)])
    collinear_cur = _write_pdb(tmp_path / "collinear_cur.pdb", collinear_ca, [("B", 1, "ZBV", ref_lig)])

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="non-finite.*C1A"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", nan_lig_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="non-finite.*C1A"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", inf_lig_cif), **common_kwargs)
        with pytest.raises(ValueError, match="non-finite.*C1A"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", nan_lig_pose), **common_kwargs)
        with pytest.raises(ValueError, match="CA coordinates contain non-finite"):
            ligand_aligned_reference_pose_distance(_scores_with_structure("AB", nan_ca_pdb), **common_kwargs)
        with pytest.raises(ValueError, match="CA coordinates contain non-finite"):
            ligand_aligned_reference_pose_distance(_scores_with_pose("AB", nan_ca_pose), **common_kwargs)
        with pytest.raises(ValueError, match="collinear"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", collinear_cur),
                reference_structure_path=str(collinear_ref),
                reference_ligand_path=str(ref_ligand),
                reference_structure_chain="A",
                current_structure_chain="A",
                min_ca_atoms=4,
                distance_mode="atom_rmsd",
            )


@pytest.mark.parametrize("literal_bad", ["${mode}", "???"])
def test_plain_dict_and_loss_engine_reject_literal_interpolation_and_missing_distance_mode(
    tmp_path, literal_bad
):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    plain_cfg = {
        "enable_pyrosetta": False,
        "loss": {
            "loss_terms": {
                "pose_dist": {
                    "_type": "ligand_aligned_reference_pose_distance",
                    "reference_structure_path": str(ref_complex),
                    "reference_ligand_path": str(ref_ligand),
                    "reference_structure_chain": "A",
                    "current_structure_chain": "A",
                    "distance_mode": literal_bad,
                }
            }
        },
    }
    with pytest.raises(StartupValidationError, match="distance_mode"):
        validate_startup_config(plain_cfg, check_dependencies=False, resolve_environment=True)
    with pytest.raises(StartupValidationError, match="distance_mode"):
        validate_startup_config(plain_cfg, check_dependencies=False, resolve_environment=False)

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    ctx = global_config.build_runtime_context(state)
    engine = LossEngine(plain_cfg["loss"], runtime_context=ctx)
    with pytest.raises(ValueError, match="distance_mode"):
        engine.setup("pose_dist", None, None)


def test_omegaconf_preview_allows_genuinely_unresolved_mode_and_rejects_resolved_literal(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # OmegaConf value that resolves to a literal "${mode}" must be rejected even in preview mode.
    cfg_resolved_literal = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "mode_literal": r"\${mode}",
            "loss": {
                "loss_terms": {
                    "pose_dist": {
                        "_type": "ligand_aligned_reference_pose_distance",
                        "reference_structure_path": str(ref_complex),
                        "reference_ligand_path": str(ref_ligand),
                        "reference_structure_chain": "A",
                        "current_structure_chain": "A",
                        "distance_mode": "${mode_literal}",
                    }
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="distance_mode"):
        validate_startup_config(cfg_resolved_literal, check_dependencies=False, resolve_environment=True)
    with pytest.raises(StartupValidationError, match="distance_mode"):
        validate_startup_config(cfg_resolved_literal, check_dependencies=False, resolve_environment=False)

    # Genuinely unresolved env interpolation passes preview (resolve_environment=False) and fails strict.
    cfg_unresolved_env = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "pose_dist": {
                        "_type": "ligand_aligned_reference_pose_distance",
                        "reference_structure_path": str(ref_complex),
                        "reference_ligand_path": str(ref_ligand),
                        "reference_structure_chain": "A",
                        "current_structure_chain": "A",
                        "distance_mode": "${oc.env:ASTROLABE_TEST_UNSET_DISTANCE_MODE}",
                    }
                }
            },
        }
    )
    validate_startup_config(cfg_unresolved_env, check_dependencies=False, resolve_environment=False)
    with pytest.raises(StartupValidationError):
        validate_startup_config(cfg_unresolved_env, check_dependencies=False, resolve_environment=True)


def test_interleaved_protein_atom_rows_preserve_residue_first_ca_order(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    shift = np.array([7.5, -4.0, 2.5], dtype=float)
    rot_ca = _rigid_transform(ref_ca, theta=0.8, shift=shift)
    rot_lig = [
        (name, elem, _rigid_transform(coord[None, :], theta=0.8, shift=shift)[0])
        for name, elem, coord in ref_lig
    ]
    n_offset = np.array([-1.2, 0.3, -0.4], dtype=float)

    # Interleave res 1 N, res 2 N, res 2 CA, res 1 CA so CA-row order disagrees with residue encounter order.
    interleaved_protein_rows = [
        (1, "ALA", "N", "N", rot_ca[0] + n_offset),
        (2, "GLY", "N", "N", rot_ca[1] + n_offset),
        (2, "GLY", "CA", "C", rot_ca[1]),
        (1, "ALA", "CA", "C", rot_ca[0]),
    ]
    for idx in range(3, len(rot_ca) + 1):
        interleaved_protein_rows.append((idx, "ALA", "N", "N", rot_ca[idx - 1] + n_offset))
        interleaved_protein_rows.append((idx, "ALA", "CA", "C", rot_ca[idx - 1]))

    pdb_lines: list[str] = []
    serial = 1
    for resseq, resname, atom_name, elem, coord in interleaved_protein_rows:
        pdb_lines.append(_format_pdb_atom(serial, "ATOM", atom_name, resname, "A", resseq, coord, elem))
        serial += 1
    pdb_lines.append("TER")
    for name, elem, coord in rot_lig:
        pdb_lines.append(_format_pdb_atom(serial, "HETATM", name, "ZBV", "B", 1, coord, elem))
        serial += 1
    pdb_lines.append("END")
    interleaved_pdb = tmp_path / "interleaved.pdb"
    interleaved_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    cif_lines = [
        "data_interleaved",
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
    for resseq, resname, atom_name, elem, coord in interleaved_protein_rows:
        cif_lines.append(
            f"ATOM {serial} {elem} {atom_name} . {resname} A 1 {resseq} ? "
            f"{coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} 1.00 0.00 {resseq} A 1"
        )
        serial += 1
    for name, elem, coord in rot_lig:
        cif_lines.append(
            f"HETATM {serial} {elem} {name} . ZBV B 2 . ? "
            f"{coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} 1.00 0.00 1 B 1"
        )
        serial += 1
    interleaved_cif = tmp_path / "interleaved.cif"
    interleaved_cif.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", interleaved_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", interleaved_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)


def test_distinct_hetatm_residues_sharing_chain_resseq_icode_do_not_merge_by_occupancy(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Chain A has 6 ATOM residues plus two distinct HETATM residues sharing (A, 100, '')
    # with different resnames (MSE and SEP). MSE also has altlocs A (occ 0.40, displaced)
    # and B (occ 0.60, exact), while SEP has higher occupancy (0.90). MSE and SEP must stay
    # distinct residues (8 CAs total), while MSE's own altlocs still pick highest occupancy.
    displaced_mse = ref_ca[6] + np.array([5.0, -3.0, 2.0], dtype=float)

    pdb_lines: list[str] = []
    serial = 1
    for idx in range(6):
        pdb_lines.append(_format_pdb_atom(serial, "ATOM", "CA", "ALA", "A", idx + 1, ref_ca[idx], "C"))
        serial += 1
    pdb_lines.append(
        _format_pdb_atom(serial, "HETATM", "CA", "MSE", "A", 100, displaced_mse, "C", altloc="A", occupancy=0.40)
    )
    serial += 1
    pdb_lines.append(
        _format_pdb_atom(serial, "HETATM", "CA", "MSE", "A", 100, ref_ca[6], "C", altloc="B", occupancy=0.60)
    )
    serial += 1
    pdb_lines.append(
        _format_pdb_atom(serial, "HETATM", "CA", "SEP", "A", 100, ref_ca[7], "C", occupancy=0.90)
    )
    serial += 1
    pdb_lines.append("TER")
    for name, elem, coord in ref_lig:
        pdb_lines.append(_format_pdb_atom(serial, "HETATM", name, "ZBV", "B", 1, coord, elem))
        serial += 1
    pdb_lines.append("END")
    het_pdb = tmp_path / "distinct_hetatm.pdb"
    het_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    cif_lines = [
        "data_distinct_hetatm",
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
    for idx in range(6):
        c = ref_ca[idx]
        cif_lines.append(
            f"ATOM {serial} C CA . ALA A 1 {idx + 1} ? "
            f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1.00 0.00 {idx + 1} A 1"
        )
        serial += 1
    cif_lines.append(
        f"HETATM {serial} C CA A MSE A 1 . ? "
        f"{displaced_mse[0]:.3f} {displaced_mse[1]:.3f} {displaced_mse[2]:.3f} 0.40 0.00 100 A 1"
    )
    serial += 1
    cif_lines.append(
        f"HETATM {serial} C CA B MSE A 1 . ? "
        f"{ref_ca[6][0]:.3f} {ref_ca[6][1]:.3f} {ref_ca[6][2]:.3f} 0.60 0.00 100 A 1"
    )
    serial += 1
    cif_lines.append(
        f"HETATM {serial} C CA . SEP A 1 . ? "
        f"{ref_ca[7][0]:.3f} {ref_ca[7][1]:.3f} {ref_ca[7][2]:.3f} 0.90 0.00 100 A 1"
    )
    serial += 1
    for name, elem, coord in ref_lig:
        cif_lines.append(
            f"HETATM {serial} {elem} {name} . ZBV B 2 . ? "
            f"{coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} 1.00 0.00 1 B 1"
        )
        serial += 1
    het_cif = tmp_path / "distinct_hetatm.cif"
    het_cif.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", het_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", het_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-3)



def _mmcif_header_lines() -> list[str]:
    return [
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


def _mmcif_atom_line(
    serial: int,
    *,
    group: str,
    elem: str,
    atom_name: str,
    resname: str,
    label_asym: str,
    entity_id: int,
    label_seq: str,
    coord: np.ndarray,
    auth_seq: int,
    auth_asym: str,
    altloc: str = ".",
    icode: str = "?",
    model_num: int = 1,
) -> str:
    return (
        f"{group} {serial} {elem} {atom_name} {altloc} {resname} {label_asym} {entity_id} "
        f"{label_seq} {icode} {coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} "
        f"1.00 0.00 {auth_seq} {auth_asym} {model_num}"
    )


def test_mmcif_distinct_label_asym_sharing_auth_key_rejected_even_with_disjoint_atoms(tmp_path):
    ref_ca = _helix_ca_coords(8)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_complex = _write_pdb(tmp_path / "ref.pdb", ref_ca, [("B", 1, "ZBV", ref_lig)])
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Split ref_lig into two disjoint atom subsets under distinct label_asym_id ("B" vs "C")
    # that both map to the same canonical output key (auth_asym_id="B", auth_seq_id=1, icode="")
    # and identical label_comp_id="ZBV".
    lines = _mmcif_header_lines()
    serial = 1
    for idx, coord in enumerate(ref_ca, start=1):
        lines.append(
            _mmcif_atom_line(
                serial,
                group="ATOM",
                elem="C",
                atom_name="CA",
                resname="ALA",
                label_asym="A",
                entity_id=1,
                label_seq=str(idx),
                coord=coord,
                auth_seq=idx,
                auth_asym="A",
            )
        )
        serial += 1
    for name, elem, coord in ref_lig[:3]:
        lines.append(
            _mmcif_atom_line(
                serial,
                group="HETATM",
                elem=elem,
                atom_name=name,
                resname="ZBV",
                label_asym="B",
                entity_id=2,
                label_seq=".",
                coord=coord,
                auth_seq=1,
                auth_asym="B",
            )
        )
        serial += 1
    for name, elem, coord in ref_lig[3:]:
        lines.append(
            _mmcif_atom_line(
                serial,
                group="HETATM",
                elem=elem,
                atom_name=name,
                resname="ZBV",
                label_asym="C",
                entity_id=3,
                label_seq=".",
                coord=coord,
                auth_seq=1,
                auth_asym="B",
            )
        )
        serial += 1
    colliding_cif = tmp_path / "colliding_label_asym.cif"
    colliding_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # PDB counterpart: same (B, 1, '') and same resname ZBV with disjoint atoms separated by TER.
    pdb_lines = []
    pserial = 1
    for idx, coord in enumerate(ref_ca, start=1):
        pdb_lines.append(_format_pdb_atom(pserial, "ATOM", "CA", "ALA", "A", idx, coord, "C"))
        pserial += 1
    pdb_lines.append("TER")
    for name, elem, coord in ref_lig[:3]:
        pdb_lines.append(_format_pdb_atom(pserial, "HETATM", name, "ZBV", "B", 1, coord, elem))
        pserial += 1
    pdb_lines.append("TER")
    for name, elem, coord in ref_lig[3:]:
        pdb_lines.append(_format_pdb_atom(pserial, "HETATM", name, "ZBV", "B", 1, coord, elem))
        pserial += 1
    pdb_lines.append("END")
    ter_split_pdb = tmp_path / "ter_split.pdb"
    ter_split_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="duplicate ligand residue identity"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", colliding_cif), **common_kwargs
            )
        with pytest.raises(ValueError, match="duplicate ligand residue identity"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", ter_split_pdb), **common_kwargs
            )


def test_interleaved_same_residue_rows_succeed_and_still_reject_duplicate_atom_and_altloc(tmp_path):
    ref_ca = _helix_ca_coords(8)
    res1 = [("C1", "C", np.array([10.0, 0.0, 2.0])), ("O1", "O", np.array([11.0, 0.0, 2.0]))]
    res2 = [("C1", "C", np.array([10.0, 4.0, 2.0])), ("O1", "O", np.array([11.0, 4.0, 2.0]))]
    ref_complex = _write_pdb(
        tmp_path / "ref_interleaved.pdb",
        ref_ca,
        [("B", 1, "LG1", res1), ("B", 2, "LG2", res2)],
    )
    ref_ligand = _write_pdb(
        tmp_path / "ref_interleaved_lig.pdb",
        None,
        [("B", 1, "LG1", res1), ("B", 2, "LG2", res2)],
    )

    # Interleave atom rows across res1 (B:1), protein chain A, and res2 (B:2) in mmCIF.
    lines = _mmcif_header_lines()
    serial = 1
    for idx, coord in enumerate(ref_ca[:4], start=1):
        lines.append(
            _mmcif_atom_line(
                serial, group="ATOM", elem="C", atom_name="CA", resname="ALA",
                label_asym="A", entity_id=1, label_seq=str(idx), coord=coord, auth_seq=idx, auth_asym="A",
            )
        )
        serial += 1
    lines.append(
        _mmcif_atom_line(
            serial, group="HETATM", elem="C", atom_name="C1", resname="LG1",
            label_asym="B", entity_id=2, label_seq=".", coord=res1[0][2], auth_seq=1, auth_asym="B",
        )
    )
    serial += 1
    lines.append(
        _mmcif_atom_line(
            serial, group="HETATM", elem="C", atom_name="C1", resname="LG2",
            label_asym="C", entity_id=3, label_seq=".", coord=res2[0][2], auth_seq=2, auth_asym="B",
        )
    )
    serial += 1
    for idx, coord in enumerate(ref_ca[4:], start=5):
        lines.append(
            _mmcif_atom_line(
                serial, group="ATOM", elem="C", atom_name="CA", resname="ALA",
                label_asym="A", entity_id=1, label_seq=str(idx), coord=coord, auth_seq=idx, auth_asym="A",
            )
        )
        serial += 1
    lines.append(
        _mmcif_atom_line(
            serial, group="HETATM", elem="O", atom_name="O1", resname="LG1",
            label_asym="B", entity_id=2, label_seq=".", coord=res1[1][2], auth_seq=1, auth_asym="B",
        )
    )
    serial += 1
    lines.append(
        _mmcif_atom_line(
            serial, group="HETATM", elem="O", atom_name="O1", resname="LG2",
            label_asym="C", entity_id=3, label_seq=".", coord=res2[1][2], auth_seq=2, auth_asym="B",
        )
    )
    interleaved_cif = tmp_path / "interleaved.cif"
    interleaved_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Interleaved mmCIF with a duplicate atom name C1 on B:1 must still fail.
    dup_interleaved_cif = tmp_path / "dup_interleaved.cif"
    dup_lines = list(lines) + [
        _mmcif_atom_line(
            serial + 1, group="HETATM", elem="C", atom_name="C1", resname="LG1",
            label_asym="B", entity_id=2, label_seq=".", coord=res1[0][2] + np.array([0.5, 0.0, 0.0]),
            auth_seq=1, auth_asym="B",
        )
    ]
    dup_interleaved_cif.write_text("\n".join(dup_lines) + "\n", encoding="utf-8")

    # Interleaved mmCIF with conflicting altlocs (A on C1, B on O1) for B:1 must still fail.
    alt_lines = _mmcif_header_lines()
    aserial = 1
    for idx, coord in enumerate(ref_ca, start=1):
        alt_lines.append(
            _mmcif_atom_line(
                aserial, group="ATOM", elem="C", atom_name="CA", resname="ALA",
                label_asym="A", entity_id=1, label_seq=str(idx), coord=coord, auth_seq=idx, auth_asym="A",
            )
        )
        aserial += 1
    alt_lines.append(
        _mmcif_atom_line(
            aserial, group="HETATM", elem="C", atom_name="C1", resname="LG1",
            label_asym="B", entity_id=2, label_seq=".", coord=res1[0][2], auth_seq=1, auth_asym="B",
            altloc="A",
        )
    )
    aserial += 1
    alt_lines.append(
        _mmcif_atom_line(
            aserial, group="HETATM", elem="C", atom_name="C1", resname="LG2",
            label_asym="C", entity_id=3, label_seq=".", coord=res2[0][2], auth_seq=2, auth_asym="B",
        )
    )
    aserial += 1
    alt_lines.append(
        _mmcif_atom_line(
            aserial, group="HETATM", elem="O", atom_name="O1", resname="LG1",
            label_asym="B", entity_id=2, label_seq=".", coord=res1[1][2], auth_seq=1, auth_asym="B",
            altloc="B",
        )
    )
    aserial += 1
    alt_lines.append(
        _mmcif_atom_line(
            aserial, group="HETATM", elem="O", atom_name="O1", resname="LG2",
            label_asym="C", entity_id=3, label_seq=".", coord=res2[1][2], auth_seq=2, auth_asym="B",
        )
    )
    conflicting_alt_interleaved_cif = tmp_path / "conflicting_alt_interleaved.cif"
    conflicting_alt_interleaved_cif.write_text("\n".join(alt_lines) + "\n", encoding="utf-8")

    # Interleaved PDB within the same chain segment (no TER between ligand rows) must also succeed.
    pdb_lines = []
    pserial = 1
    for idx, coord in enumerate(ref_ca, start=1):
        pdb_lines.append(_format_pdb_atom(pserial, "ATOM", "CA", "ALA", "A", idx, coord, "C"))
        pserial += 1
    pdb_lines.append("TER")
    pdb_lines.append(_format_pdb_atom(pserial, "HETATM", "C1", "LG1", "B", 1, res1[0][2], "C"))
    pserial += 1
    pdb_lines.append(_format_pdb_atom(pserial, "HETATM", "C1", "LG2", "B", 2, res2[0][2], "C"))
    pserial += 1
    pdb_lines.append(_format_pdb_atom(pserial, "HETATM", "O1", "LG1", "B", 1, res1[1][2], "O"))
    pserial += 1
    pdb_lines.append(_format_pdb_atom(pserial, "HETATM", "O1", "LG2", "B", 2, res2[1][2], "O"))
    pdb_lines.append("END")
    interleaved_pdb = tmp_path / "interleaved.pdb"
    interleaved_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    common_kwargs = dict(
        reference_structure_path=str(ref_complex),
        reference_ligand_path=str(ref_ligand),
        reference_structure_chain="A",
        current_structure_chain="A",
        min_ca_atoms=4,
        distance_mode="atom_rmsd",
    )
    with use_loss_runtime_context(state):
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", interleaved_cif), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-6)
        assert ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", interleaved_pdb), **common_kwargs
        )["AB"] == pytest.approx(0.0, abs=1e-6)
        with pytest.raises(ValueError, match="duplicate heavy-atom name"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", dup_interleaved_cif), **common_kwargs
            )
        with pytest.raises(ValueError, match="altloc"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", conflicting_alt_interleaved_cif), **common_kwargs
            )


def test_multimodel_mmcif_with_corrupt_model2_duplicate_atom_succeeds_using_model1(tmp_path):
    ref_ca = np.round(_helix_ca_coords(8), 3)
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Model 1 is valid and matches reference; model 2 has a duplicate ligand atom C1A
    # (which would crash Bio.PDB MMCIFParser with PDBConstructionException).
    multimodel_atoms = [
        (n, e, c, ".", "?", 1) for n, e, c in ref_lig
    ] + [
        (ref_lig[0][0], "C", ref_lig[0][2] + np.array([25.0, 0.0, 0.0]), ".", "?", 2),
        (ref_lig[0][0], "C", ref_lig[0][2] + np.array([26.0, 0.0, 0.0]), ".", "?", 2),
    ]
    corrupt_m2_cur_cif = _write_mmcif(
        tmp_path / "corrupt_m2_cur.cif", ref_ca, [("B", 1, "ZBV", multimodel_atoms)]
    )
    corrupt_m2_ref_cif = _write_mmcif(
        tmp_path / "corrupt_m2_ref.cif", ref_ca, [("B", 1, "ZBV", multimodel_atoms)]
    )
    clean_pose = _build_fake_pose(
        ref_ca,
        [("B", 1, " ", [(n, e, c, False) for n, e, c in ref_lig])],
    )

    state = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state):
        # Both structure_path and reference_structure_path have corrupt model 2.
        rmsd_file = ligand_aligned_reference_pose_distance(
            _scores_with_structure("AB", corrupt_m2_cur_cif),
            reference_structure_path=str(corrupt_m2_ref_cif),
            reference_ligand_path=str(ref_ligand),
            reference_structure_chain="A",
            current_structure_chain="A",
            min_ca_atoms=4,
            distance_mode="atom_rmsd",
        )["AB"]
        assert rmsd_file == pytest.approx(0.0, abs=1e-6)

        # Pose path with mmCIF reference_structure_path containing corrupt model 2.
        rmsd_pose = ligand_aligned_reference_pose_distance(
            _scores_with_pose("AB", clean_pose),
            reference_structure_path=str(corrupt_m2_ref_cif),
            reference_ligand_path=str(ref_ligand),
            reference_structure_chain="A",
            current_structure_chain="A",
            min_ca_atoms=4,
            distance_mode="atom_rmsd",
        )["AB"]
        assert rmsd_pose == pytest.approx(0.0, abs=1e-6)


def test_kabsch_so3_uniqueness_rejects_rank1_cross_covariance_and_reflection_tie(tmp_path):
    ref_lig = _asymmetric_macrocycle_atoms()
    ref_ligand = _write_pdb(tmp_path / "ref_lig.pdb", None, [("B", 1, "ZBV", ref_lig)])

    # Case 1: Both mobile and reference CA sets have rank 2 individually,
    # but their cross-covariance H = P0.T @ Q0 = diag(36, 0, 0) has rank 1.
    v1 = np.array([1.0, 1.0, -1.0, -1.0])
    v2 = np.array([1.0, -1.0, 1.0, -1.0])
    v3 = np.array([1.0, -1.0, -1.0, 1.0])
    rank2_mobile_ca = np.column_stack([3.0 * v1, 3.0 * v2, np.zeros(4)])
    rank2_ref_ca = np.column_stack([3.0 * v1, np.zeros(4), 3.0 * v3])
    assert np.linalg.matrix_rank(rank2_mobile_ca - rank2_mobile_ca.mean(axis=0)) == 2
    assert np.linalg.matrix_rank(rank2_ref_ca - rank2_ref_ca.mean(axis=0)) == 2
    assert np.linalg.matrix_rank(
        (rank2_mobile_ca - rank2_mobile_ca.mean(axis=0)).T
        @ (rank2_ref_ca - rank2_ref_ca.mean(axis=0))
    ) == 1

    rank1_h_ref = _write_pdb(tmp_path / "rank1_h_ref.pdb", rank2_ref_ca, [("B", 1, "ZBV", ref_lig)])
    rank1_h_cur = _write_pdb(tmp_path / "rank1_h_cur.pdb", rank2_mobile_ca, [("B", 1, "ZBV", ref_lig)])

    # Case 2: Reflection tie where both CA sets are full rank 3,
    # H = P0.T @ Q0 = diag(32, 8, -8), det(Vt.T @ U.T) = -1 < 0, and s1 == s2 == 8.
    box_mobile_ca = np.array(
        [
            [sx * 2.0, sy * 1.0, sz * 1.0]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=float,
    )
    box_ref_ca = box_mobile_ca @ np.diag([1.0, 1.0, -1.0])
    h_box = (box_mobile_ca - box_mobile_ca.mean(axis=0)).T @ (box_ref_ca - box_ref_ca.mean(axis=0))
    u_box, s_box, vt_box = np.linalg.svd(h_box)
    assert np.linalg.det(vt_box.T @ u_box.T) < 0.0
    assert s_box[1] == pytest.approx(s_box[2], abs=1e-12)

    refl_ref = _write_pdb(tmp_path / "refl_ref.pdb", box_ref_ca, [("B", 1, "ZBV", ref_lig)])
    refl_cur = _write_pdb(tmp_path / "refl_cur.pdb", box_mobile_ca, [("B", 1, "ZBV", ref_lig)])

    state_4 = _runtime_state({"A": _protein_protomer("AAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_4):
        with pytest.raises(ValueError, match="cross-covariance is degenerate"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", rank1_h_cur),
                reference_structure_path=str(rank1_h_ref),
                reference_ligand_path=str(ref_ligand),
                reference_structure_chain="A",
                current_structure_chain="A",
                min_ca_atoms=4,
                distance_mode="atom_rmsd",
            )

    state_8 = _runtime_state({"A": _protein_protomer("AAAAAAAA"), "B": _ligand_protomer()})
    with use_loss_runtime_context(state_8):
        with pytest.raises(ValueError, match="reflection-plane tie"):
            ligand_aligned_reference_pose_distance(
                _scores_with_structure("AB", refl_cur),
                reference_structure_path=str(refl_ref),
                reference_ligand_path=str(ref_ligand),
                reference_structure_chain="A",
                current_structure_chain="A",
                min_ca_atoms=4,
                distance_mode="atom_rmsd",
            )



from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.losses.interaction import ligand_protein_interface_ca90, protein_interface_ca_box
from astrolabe.structure_processors.autodock import AutoDockVinaLigandPoseRescue, DockingPenaltyError


def _pdb(path, *, two_chains=True, transform=None):
    points = np.array([[-4, -2, -1], [-2, 1, 0], [0, 0, 2], [2, -1, 0], [5, 2, -1]], dtype=float)
    records = []
    for chain, shift in [("A", np.zeros(3))] + ([("B", np.array([0, 3, 1]))] if two_chains else []):
        for i, coord in enumerate(points + shift, 1):
            records.extend([
                ("ATOM", "CA", "TRP", chain, i, coord),
                ("ATOM", "CB", "TRP", chain, i, coord + [0, 0, 1]),
                ("ATOM", "CG", "TRP", chain, i, coord + [10, 0, 0]),
            ])
    records.extend([
        ("HETATM", "C1", "LIG", "C", 1, np.array([0, 1, 0])),
        ("HETATM", "C2", "LIG", "C", 1, np.array([100, 100, 100])),
        ("HETATM", "CA", "LIG", "C", 1, np.array([200, 200, 200])),
    ])
    lines = []
    for serial, (kind, atom, residue, chain, index, coordinate) in enumerate(records, 1):
        if transform is not None:
            rotation, translation = transform
            coordinate = coordinate @ rotation + translation
        x, y, z = coordinate
        lines.append(f"{kind:<6}{serial:5d} {atom:^4s} {residue:3s} {chain}{index:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 80.00           C")
    path.write_text("\n".join(lines) + "\nEND\n")
    return points


def _init(tmp_path):
    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const("is_debug", False)
    global_config.init_const("protomers", {
        "A": SimpleNamespace(type=ProtomerTypes.PROTEIN),
        "B": SimpleNamespace(type=ProtomerTypes.PROTEIN),
        "C": SimpleNamespace(type=ProtomerTypes.SMILES),
    })


def _coordinates(path):
    from Bio.PDB import PDBParser
    return np.array([a.coord for a in PDBParser(QUIET=True).get_structure("s", path).get_atoms()])


def test_ca90_and_docking_share_box_and_coordinate_frame(tmp_path):
    _init(tmp_path)
    source = tmp_path / "complex.pdb"
    points = _pdb(source)
    result = SimpleNamespace(names=["ABC"], complex_paths={"ABC": str(source)})
    assert ligand_protein_interface_ca90(result, interface_chains=["A", "B"], ligand_targets="C")["ABC"] == pytest.approx(1 / 3)

    angle = 0.71
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = tmp_path / "moved.pdb"
    _pdb(moved, transform=(rotation, np.array([12, -8, 3])))
    result.complex_paths["ABC"] = str(moved)
    assert ligand_protein_interface_ca90(result, interface_chains=["A", "B"], ligand_targets="C")["ABC"] == pytest.approx(1 / 3)

    processor = AutoDockVinaLigandPoseRescue(obabel_path="unused", fail_on_error=True)
    protein, ligand = processor._separate_protein_ligand_with_prody(str(source))
    original_protein, original_ligand = _coordinates(protein), _coordinates(ligand)
    site = processor._calculate_binding_site_from_protein_interface(protein, coverage_percent=90, padding=1)
    box = protein_interface_ca_box(points, points + [0, 3, 1])
    assert [site[f"center_{axis}"] for axis in "xyz"] == pytest.approx(box["center"])
    assert [site[f"size_{axis}"] for axis in "xyz"] == pytest.approx(box["size"])
    assert _coordinates(protein) == pytest.approx(original_protein)
    transformed_protein, transformed_ligand = processor._coordinate_transformed_docking_inputs(protein, ligand)
    for path, original in [(transformed_protein, original_protein), (transformed_ligand, original_ligand)]:
        restored = tmp_path / (Path(path).stem + "_restored.pdb")
        processor._apply_coordinate_transform_to_pdb(path, str(restored), processor._last_binding_site_transform, inverse=True)
        assert _coordinates(restored) == pytest.approx(original, abs=0.002)


def test_vina_first_rank_survives_cache(tmp_path):
    _init(tmp_path)
    first, second = tmp_path / "first.pdb", tmp_path / "second.pdb"
    _pdb(first)
    _pdb(second)
    processor = AutoDockVinaLigandPoseRescue(obabel_path="unused", rank_vina_order=True, cache_first_pose_only=True)
    result = processor._filter_ranking({0: (str(first), "C"), 1: (str(second), "C")})
    processor._after_cache_store("key", str(first), result)
    assert {processor.take_cache("key") for _ in range(20)} == {str(first)}


def test_vina_unavailable_interface_fails_without_replacement(tmp_path):
    _init(tmp_path)
    source = tmp_path / "one_chain.pdb"
    _pdb(source, two_chains=False)
    strict = AutoDockVinaLigandPoseRescue(obabel_path="unused", fail_on_error=True)
    with pytest.raises(DockingPenaltyError, match="at least two chains"):
        strict._run_complete_vina_workflow(str(source))
    assert not list((tmp_path / "predocker").glob("*penalty*"))
    legacy = AutoDockVinaLigandPoseRescue(obabel_path="unused")
    replacement = legacy._run_complete_vina_workflow(str(source))
    assert Path(replacement).is_file()


def test_pocket_ordinal_mapping_does_not_realign_sequence():
    reference, current = "A" * 12 + "W" * 12, "W" * 12 + "A" * 12
    mapping, blocks, mismatches = AutoDockVinaLigandPoseRescue._align_reference_sequence_to_current(
        reference, current, allow_mismatches=True, ordinal=True,
    )
    assert mapping == {i: i for i in range(24)}
    assert blocks == [(0, 24)]
    assert len(mismatches) == 24
    with pytest.raises(DockingPenaltyError, match="lengths do not match"):
        AutoDockVinaLigandPoseRescue._align_reference_sequence_to_current(
            reference, current[:-1], allow_mismatches=True, ordinal=True,
        )

from __future__ import annotations

import numpy as np
import pytest

from astrolabe.evaluators.scores import Scores, ScoreArtifacts
from astrolabe.losses import ph_sensitive as ph


PUBLISHED_WEIGHTS = [1, 3, 2, 6, 3, 9, 6, 18, 1, 1, 3, 2, 2, 6, 3, 3, 9, 6, 6, 18]


def test_published_twenty_term_formula():
    assert list(ph.PH_SCORE_WEIGHTS.values()) == PUBLISHED_WEIGHTS
    for name, weight in ph.PH_SCORE_WEIGHTS.items():
        counts = dict.fromkeys(ph.PH_SCORE_WEIGHTS, 0)
        counts[name] = 2
        assert ph.ph_score_from_counts(counts) == 2 * weight
    assert ph.ph_score_from_counts(dict.fromkeys(ph.PH_SCORE_WEIGHTS, 1)) == 108.0






@pytest.fixture(scope="module")
def rosetta():
    return ph._pyrosetta()


@pytest.fixture
def network_pose(rosetta):
    """Construct a real Lys donor directed at the accepting His ring nitrogen."""
    pr = rosetta
    pose = pr.pose_from_sequence("AHA")
    pr.rosetta.core.pose.append_pose_to_pose(pose, pr.pose_from_sequence("AKA"), True)
    info = pr.rosetta.core.pose.PDBInfo(pose)
    for index in range(1, 7):
        info.chain(index, "A" if index <= 3 else "B")
        info.number(index, (index - 1) % 3 + 1)
    pose.pdb_info(info)
    his, lys = pose.residue(2), pose.residue(5)
    acceptor = np.array(his.xyz("ND1"))
    outward = acceptor - (np.array(his.xyz("CG")) + np.array(his.xyz("CE1"))) / 2
    outward /= np.linalg.norm(outward)
    nz = lys.atom_index("NZ")
    hydrogen = next(i for i in range(lys.nheavyatoms() + 1, lys.natoms() + 1)
                    if lys.atom_base(i) == nz)
    origin = np.array(lys.xyz(nz))
    direction = np.array(lys.xyz(hydrogen)) - origin
    direction /= np.linalg.norm(direction)
    target = -outward
    cross = np.cross(direction, target)
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    rotation = np.eye(3) + skew + (skew @ skew) / (1 + np.dot(direction, target))
    destination = acceptor + 2.8 * outward
    for index in range(4, 7):
        for atom in range(1, pose.residue(index).natoms() + 1):
            xyz = rotation @ (np.array(pose.residue(index).xyz(atom)) - origin) + destination
            pose.set_xyz(pr.rosetta.core.id.AtomID(atom, index),
                         pr.rosetta.numeric.xyzVector_double_t(*xyz))
    return pose


@pytest.fixture
def network_scores(network_pose, tmp_path):
    path = tmp_path / "network.pdb"
    network_pose.dump_pdb(str(path))
    return Scores(names=["AB"], artifacts=ScoreArtifacts(structures={"AB": path}))


def test_real_network_hbond_energy_and_depth(network_scores):
    energy = ph.ph_histidine_hbond_energy(network_scores, 2, 5)["AB"]
    assert energy < -0.5
    depth = ph.ph_histidine_hbond_depth(network_scores, 2, 5)["AB"]
    assert np.isfinite(depth) and depth > 0


def test_real_glycine_double_mutant_cycle(network_scores, rosetta):
    pose = ph._load_pose(network_scores.complex_paths["AB"])
    sf = rosetta.create_score_function("ref2015")
    expected = 0.0
    for mutated, sign in [((), 1), ((2,), -1), ((5,), -1), ((2, 5), 1)]:
        clone = pose.clone()
        for index in mutated:
            rosetta.rosetta.protocols.simple_moves.MutateResidue(index, "GLY").apply(clone)
        expected += sign * sf(clone)
    observed = ph.ph_histidine_pair_energy(network_scores, 2, 5)["AB"]
    assert observed == pytest.approx(expected)






def test_positive_charge_count_distinguishes_histidine_microstates(network_scores):
    assert ph.ph_positive_charge_count(network_scores, "A", phase="high")["AB"] == 0.0
    assert ph.ph_positive_charge_count(network_scores, "A", phase="low")["AB"] == 1.0
    assert ph.ph_positive_charge_count(network_scores, "B", phase="high")["AB"] == 1.0




def test_interface_backbone_rmsd_is_global_rigid_body_invariant(network_scores, network_pose, rosetta, tmp_path):
    from astrolabe.losses.structure import interface_backbone_rmsd

    reference = str(network_scores.complex_paths["AB"])
    assert interface_backbone_rmsd(network_scores, reference, "A", "B")["AB"] < 1e-6
    shifted = network_pose.clone()
    shift = rosetta.rosetta.numeric.xyzVector_double_t(10, -7, 12)
    for index in range(1, shifted.total_residue() + 1):
        # Numbering is irrelevant: the correspondence is chain-wise sequence position.
        shifted.pdb_info().number(index, 100 + index)
        for atom in range(1, shifted.residue(index).natoms() + 1):
            shifted.set_xyz(rosetta.rosetta.core.id.AtomID(atom, index), shifted.residue(index).xyz(atom) + shift)
    path = tmp_path / "shifted.pdb"
    shifted.dump_pdb(str(path))
    scores = Scores(names=["AB"], artifacts=ScoreArtifacts(structures={"AB": path}))
    assert interface_backbone_rmsd(scores, reference, "A", "B")["AB"] < 0.002
    # A displacement of the target relative to the binder is not a global transform.
    for index in range(4, 7):
        for atom in range(1, shifted.residue(index).natoms() + 1):
            shifted.set_xyz(rosetta.rosetta.core.id.AtomID(atom, index), shifted.residue(index).xyz(atom) + shift)
    shifted.dump_pdb(str(path))
    assert interface_backbone_rmsd(scores, reference, "A", "B")["AB"] > 0.1

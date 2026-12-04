import json
from dataclasses import replace
import pytest

from astrolabe.mutators.rfd4_feedback import (
    HBondObservation,
    InterfaceFeedback,
    PolarAtomObservation,
    ResidueObservation,
    plan_conditions,
)
from astrolabe.mutators.rfd4_types import AtomRef, ChainSpec, ResidueRef


CHAINS = (ChainSpec("A", "binder", "SSS"), ChainSpec("B", "target", "ST"))
GROUPS = {"binder_chains": ("A",), "target_chains": ("B",)}
ELIGIBLE = tuple(ResidueRef("A", i) for i in (1, 2, 3))


def feedback():
    xyz = (0.0, 0.0, 0.0)
    residues = tuple(
        ResidueObservation(ResidueRef(chain, pos), "THR" if (chain, pos) == ("B", 2) else "SER",
                           i, 100 + i, "", energy, 0, unsat)
        for i, (chain, pos, energy, unsat) in enumerate((
            ("A", 1, -3.0, 0), ("A", 2, 2.0, 1), ("A", 3, 1.0, 3),
            ("B", 1, -1.0, 0), ("B", 2, 1.0, 1),
        ), 1)
    )
    hb = HBondObservation(
        AtomRef("A", 1, "OG"), AtomRef("A", 1, "HG"), AtomRef("B", 1, "OG"),
        xyz, xyz, xyz, -0.5, 1.0, True, True, True,
    )
    atoms = (
        PolarAtomObservation(AtomRef("B", 1, "OG"), "SER", "OH", "BOTH", xyz, 0.0, 3.0, True, True, True, 1),
        PolarAtomObservation(AtomRef("B", 2, "N"), "THR", "Nbb", "DONOR", xyz, 0.2, 3.0, True, True, False, 0),
        PolarAtomObservation(AtomRef("A", 2, "OG"), "SER", "OH", "BOTH", xyz, 0.0, 3.0, True, True, False, 0),
    )
    return InterfaceFeedback(("A",), ("B",), residues, (hb,), atoms, (), 0.5, ())


def test_empty_masks_never_broaden_and_groups_cannot_be_inferred():
    plan = plan_conditions(CHAINS, (), 5, policy=GROUPS)
    assert not plan.released
    assert len(plan.fixed_coordinates) == 5
    with pytest.raises(ValueError, match="explicitly"):
        plan_conditions(CHAINS, (), 0)
    with pytest.raises(ValueError, match="Eligible"):
        plan_conditions(CHAINS, (ResidueRef("B", 1),), 1, policy=GROUPS)


def test_interfacial_hbond_count_counts_observations_not_residues_or_polar_atoms():
    fb = feedback()
    hb = fb.hbonds[0]
    second = replace(hb, hydrogen=AtomRef("A", 1, "H2"))
    same_group = replace(hb, acceptor=AtomRef("C", 1, "OG"), crossgroup=False)
    intra = replace(hb, acceptor=AtomRef("A", 2, "OG"), interchain=False, crossgroup=False)
    weak = replace(hb, energy=0.0, qualifying=False)
    fb = replace(fb, hbonds=(hb, second, same_group, intra, weak),
                 residues=tuple(replace(r, interface_hbond_count=2)
                                if r.residue in (ResidueRef("A", 1), ResidueRef("B", 1))
                                else r for r in fb.residues))
    assert fb.interfacial_hbonds == (hb, second)
    assert fb.interfacial_hbond_count == 2
    assert sum(r.interface_hbond_count for r in fb.residues) == 4
    assert fb.interface_polar_satisfaction == pytest.approx(1 / 3)
    assert fb.to_dict()["metrics"]["interfacial_hbond_count"] == 2
    assert replace(fb, hbonds=()).interfacial_hbond_count == 0


def test_plan_rejects_stale_chemistry_and_invalid_budget():
    with pytest.raises(ValueError, match="chemistry"):
        plan_conditions((ChainSpec("A", "binder", "AAA"), CHAINS[1]), ELIGIBLE, 1, feedback=feedback())
    with pytest.raises(ValueError, match="budget"):
        plan_conditions(CHAINS, ELIGIBLE, -1, policy=GROUPS)


def test_explicit_params_copy_exact_identity_and_reject_wrong_targets(tmp_path):
    from types import SimpleNamespace
    from astrolabe.core.protomer_config_parser import ProtomerTypes
    from astrolabe.utils.extra_residues import _reuse_explicit_residue_params

    # Metadata-only fixture for staging, not a chemical definition.
    source = tmp_path / "CFF.params"
    source.write_text("NAME CFF\nIO_STRING CFF Z\nTYPE LIGAND\n")
    protomers = {"B": SimpleNamespace(type=ProtomerTypes.CCD, sequence="CFF", name="caffeine")}
    output = tmp_path / "raw_model_results"
    staged = _reuse_explicit_residue_params([source], protomers, {}, {}, output)
    assert staged == {"CFF": str(output / "CFF.params")}
    assert (output / "CFF.params").read_bytes() == source.read_bytes()
    assert _reuse_explicit_residue_params([source], protomers, {}, {}, output) == staged
    with pytest.raises(ValueError, match="configured target"):
        _reuse_explicit_residue_params([source], {}, {}, {}, output)
    source.write_text(source.read_text() + "# different identity\n")
    with pytest.raises(ValueError, match="Refusing to replace"):
        _reuse_explicit_residue_params([source], protomers, {}, {}, output)


def test_source_import_cannot_silently_drop_a_target_ligand(tmp_path, monkeypatch):
    pyrosetta = pytest.importorskip("pyrosetta")
    from astrolabe.mutators.rfd4_feedback import analyze_interface

    if not pyrosetta.rosetta.basic.was_init_called():
        pyrosetta.init("-ignore_zero_occupancy false -mute all -beta")
    binder = pyrosetta.pose_from_sequence("AA")
    for index in range(1, binder.total_residue() + 1):
        binder.pdb_info().chain(index, "A")
    source = tmp_path / "ligand.pdb"
    binder.dump_pdb(str(source))
    # Emulate an importer initialized with -ignore_unrecognized_res: it returns
    # a perfectly valid protein pose while silently dropping the target chain.
    source.write_text(source.read_text().replace("END\n", "") +
                      "HETATM  100  O2  CFF B   1      50.000  50.000  50.000  1.00 20.00           O  \nEND\n")
    monkeypatch.setattr(pyrosetta, "pose_from_file", lambda *args: binder.clone())
    with pytest.raises(ValueError, match="dropped.*chains"):
        analyze_interface(source, ("A",), ("B",), extra_residue_params=())


def test_analysis_only_reconstructed_atoms_cannot_be_conditioned():
    fb = feedback()
    fb = replace(fb, polar_atoms=tuple(replace(a, source_present=False) for a in fb.polar_atoms))
    plan = plan_conditions(CHAINS, ELIGIBLE, 1, feedback=fb)
    assert not plan.hbonds
    assert json.loads(plan.feedback_json)["feedback"]["polar_atoms"]

    fb = feedback()
    oxt = replace(fb.polar_atoms[1], atom=AtomRef("B", 2, "OXT"), role="ACCEPTOR",
                  satisfied=True, qualifying_hbond_count=1)
    fb = replace(fb, hbonds=(replace(fb.hbonds[0], acceptor=oxt.atom),),
                 polar_atoms=fb.polar_atoms + (oxt,))
    original = fb.to_json()
    plan = plan_conditions(CHAINS, ELIGIBLE, 3, feedback=fb)
    report = json.loads(plan.feedback_json)
    assert plan.released == ELIGIBLE
    assert len(report["planning"]["native_unrepresented_hbond_retention_omissions"]) == 1
    assert report["feedback"] == json.loads(original)
    assert fb.to_json() == original and oxt.source_present

    fb = replace(fb, hbonds=(), polar_atoms=fb.polar_atoms[:-1] + (
        replace(oxt, satisfied=False, qualifying_hbond_count=0),
    ))
    original = fb.to_json()
    plan = plan_conditions(CHAINS, ELIGIBLE, 1, feedback=fb)
    report = json.loads(plan.feedback_json)
    assert plan.hbonds and all(condition.atom.atom != "OXT" for condition in plan.hbonds)
    omissions = report["planning"]["native_unrepresented_atom_condition_omissions"]
    assert len(omissions) == 1 and omissions[0]["atom"]["atom"] == "OXT"
    assert "not_represented" in omissions[0]["reason"]
    assert report["planning"]["native_unrepresented_atoms"][0]["source_present"] is True
    assert fb.to_json() == original


def local_feedback():
    fb = feedback()
    coordinates = ((0., 0., 0.), (4., 0., 0.), (5., 0., 0.),
                   (0., 3., 0.), (4., 3., 0.))
    return replace(
        fb, residues=tuple(replace(r, heavy_atom_coordinates=(xyz,),
                                   nearest_other_group_heavy_atom_distance=3.)
                           for r, xyz in zip(fb.residues, coordinates)),
        polar_atoms=tuple(replace(a, xyz=coordinates[3 if a.atom.position == 1 else 4])
                          if a.atom.chain == "B" else a for a in fb.polar_atoms),
    )


def test_local_mask_radius_boundary_missing_geometry_and_zero_budget():
    fb = local_feedback()
    fb = replace(fb, residues=tuple(
        replace(r, nearest_other_group_heavy_atom_distance=6. if r.residue == ELIGIBLE[1] else 6.01)
        if r.residue.chain == "A" else r for r in fb.residues))
    policy = {"local_repair": True, "energy_top_k": 0, "freeze_hbonds": False}
    plan = plan_conditions(CHAINS, ELIGIBLE[1:], 3, feedback=fb, policy=policy)
    assert plan.released == (ELIGIBLE[1],)
    details = json.loads(plan.feedback_json)["planning"]["local_residues"]
    assert details[0]["protected_reasons"] == ["outside_eligible_mask"]
    assert details[2]["protected_reasons"] == ["outside_interface_repair_radius"]
    assert not plan_conditions(CHAINS, ELIGIBLE, 3, feedback=feedback(), policy=policy).released
    assert not plan_conditions(CHAINS, ELIGIBLE, 3, policy={**GROUPS, **policy}).released
    assert not plan_conditions(CHAINS, (), 3, feedback=fb, policy=policy).released
    zero = plan_conditions(CHAINS, ELIGIBLE, 0, feedback=fb, policy=policy)
    assert not zero.released and not zero.hbonds and len(zero.fixed_coordinates) == 5


def test_local_goal_must_be_reachable_from_nonpreserved_allowed_residue():
    fb = local_feedback()
    goal = replace(fb.polar_atoms[1], xyz=(-4., 0., 0.))  # Only retained A1 is close.
    fb = replace(fb, polar_atoms=(goal,), hbonds=())
    plan = plan_conditions(CHAINS, ELIGIBLE, 1, feedback=fb, policy={"local_repair": True})
    assert plan.released == (ELIGIBLE[2],) and not plan.hbonds
    assert json.loads(plan.feedback_json)["planning"]["selected_goal"] is None
    tied = replace(fb, residues=tuple(replace(r, unsatisfied_interface_polar_count=1,
                                            short_range_interface_pair_energy=1.) for r in fb.residues))
    assert plan_conditions(CHAINS, tuple(reversed(ELIGIBLE)), 1, feedback=tied,
                           policy={"local_repair": True}).released == (ELIGIBLE[0],)


def test_contiguous_repair_never_crosses_protected_or_ineligible_sites():
    fb = local_feedback()
    fb = replace(fb, residues=tuple(
        replace(r, short_range_interface_pair_energy=-10.)
        if r.residue == ELIGIBLE[1] else r for r in fb.residues))
    policy = {"local_repair": True, "repair_segment_length": 2, "energy_top_k": 1}
    for eligible, sample in ((ELIGIBLE, fb), ((ELIGIBLE[0], ELIGIBLE[2]), local_feedback())):
        plan = plan_conditions(CHAINS, eligible, 3, feedback=sample, policy=policy)
        assert not plan.released and not plan.hbonds
        assert len(plan.fixed_coordinates) == 5
        assert json.loads(plan.feedback_json)["planning"]["repair_segment"]["status"] == \
            "no_complete_eligible_segment"


def test_nterminal_proline_hbond_uses_physical_donor_and_satisfaction():
    pyrosetta = pytest.importorskip("pyrosetta")
    import numpy as np
    from astrolabe.mutators.rfd4_feedback import analyze_pose_interface

    r = pyrosetta.rosetta
    if not r.basic.was_init_called():
        pyrosetta.init("-ignore_zero_occupancy false -mute all -beta")
    pose = pyrosetta.pose_from_sequence("PA")
    partner = pyrosetta.pose_from_sequence("A")
    # Rigid placement from the real-residue CPU probe: carbonyl O accepts
    # Pro 1H at 1.8 A. Internal residue geometry and chemistry are unchanged.
    rotation = np.array([
        [-0.7745318928699444, 0.6100438130812754, -0.16717324262141398],
        [-0.5413338736723102, -0.7760003125281154, -0.32369916924700065],
        [-0.32719716401923715, -0.16021879127469701, 0.9312743713751834],
    ])
    translation = np.array([-0.21610578546746528, 5.613141597034069, 0.798103470639479])
    for atom in range(1, partner.residue(1).natoms() + 1):
        xyz = rotation @ np.array(tuple(partner.residue(1).xyz(atom))) + translation
        partner.set_xyz(r.core.id.AtomID(atom, 1), r.numeric.xyzVector_double_t(*xyz))
    r.core.pose.append_pose_to_pose(pose, partner, True)
    pose.pdb_info(r.core.pose.PDBInfo(pose))
    for index in range(1, pose.total_residue() + 1):
        pose.pdb_info().chain(index, "A" if index <= 2 else "B")

    # HB observations and any-HB satisfaction are independent of this small
    # interface-neighborhood cutoff, which avoids invoking the SC backend.
    observed = analyze_pose_interface(pose, ("A",), ("B",), interface_distance=0.1)
    pro_bonds = [hb for hb in observed.hbonds
                 if hb.donor.chain == "A" and hb.donor.position == 1 and hb.qualifying]
    assert len(pro_bonds) == 1
    hb = pro_bonds[0]
    physical_donor = AtomRef("A", 1, "N")
    assert hb.donor == physical_donor
    assert hb.hydrogen == AtomRef("A", 1, "1H")
    assert hb.acceptor == AtomRef("B", 1, "O")
    polar = next(atom for atom in observed.polar_atoms if atom.atom == physical_donor)
    assert polar.role == "DONOR"
    assert hb.donor_xyz == pytest.approx(tuple(pose.residue(1).xyz("N")))
    assert hb.donor_xyz == pytest.approx(polar.xyz)
    # One bond satisfies this atom despite its two donor hydrogens.
    assert len(pose.residue(1).Hpos_polar()) == 2
    assert polar.satisfied and polar.qualifying_hbond_count == 1
    assert all(atom.atom != AtomRef("A", 1, "NV") for atom in observed.polar_atoms)


@pytest.mark.parametrize("omit_bfactor", [False, True])
def test_mmcif_loader_ignores_empty_nonatom_metadata(tmp_path, omit_bfactor):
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
            other.set_xyz(r.core.id.AtomID(j, i), other.residue(i).xyz(j)
                          + r.numeric.xyzVector_double_t(100, 0, 0))
    r.core.pose.append_pose_to_pose(pose, other, True)
    pose.pdb_info(r.core.pose.PDBInfo(pose))
    for i in range(1, 5):
        pose.pdb_info().chain(i, "X" if i <= 2 else "Y")
        pose.pdb_info().number(i, 100 + i)
    pdb = tmp_path / "source.pdb"
    pose.dump_pdb(str(pdb))
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("source", str(pdb)))
    cif = tmp_path / "accepted.cif"
    writer.save(str(cif))
    cif.write_text(cif.read_text() + "\n_dummy.title ''\n")
    original_feedback = analyze_interface(cif, ("A",), ("B",))
    if omit_bfactor:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        record = MMCIF2Dict(str(cif))
        del record["_atom_site.B_iso_or_equiv"]
        record.pop("_dummy.title")  # MMCIFIO itself cannot serialize an empty quoted value.
        writer.set_dict(record)
        writer.save(str(cif))
    copied = tmp_path / "copied.cif"
    copied.write_bytes(cif.read_bytes())

    feedback = analyze_interface(cif, ("A",), ("B",))
    assert replace(feedback, provenance=()) == replace(original_feedback, provenance=())
    assert feedback == analyze_interface(copied, ("A",), ("B",))
    assert json.loads(dict(feedback.provenance)["physical_chain_author_ids"]) == {"A": ["X"], "B": ["Y"]}
    assert [residue.author_number for residue in feedback.residues] == [101, 102, 103, 104]
    plan = plan_conditions(
        (ChainSpec("A", "binder", "AS"), ChainSpec("B", "target", "AS")),
        (ResidueRef("A", 1), ResidueRef("A", 2)), 1, feedback=feedback,
    )
    assert len(plan.released) == 1
    assert all(ref.chain == "A" for ref in plan.released)

    # Runtime output roots are not part of the scientific params/cache identity.
    with open(r.basic.database.full_name(
        "chemical/residue_type_sets/fa_standard/residue_types/protonation_states/HIS_P.params"
    ), "rb") as params_file:
        params_bytes = params_file.read()
    relocated = []
    for root in (tmp_path / "run_one", tmp_path / "run_two"):
        root.mkdir()
        params = root / "HIS_P.params"
        params.write_bytes(params_bytes)
        observed = analyze_interface(cif, ("A",), ("B",), extra_residue_params=[params])
        relocated.append(plan_conditions(
            (ChainSpec("A", "binder", "AS"), ChainSpec("B", "target", "AS")),
            (ResidueRef("A", 1), ResidueRef("A", 2)), 1, feedback=observed,
        ))
    assert relocated[0].feedback_json == relocated[1].feedback_json
    params_identity = json.loads(json.loads(relocated[0].feedback_json)["feedback"]["provenance"]["extra_residue_params"])
    assert params_identity[0]["name"] == "HIS_P.params"
    assert "path" not in params_identity[0]

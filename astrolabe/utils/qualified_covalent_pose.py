"""Qualified bound Cys--ligand Pose loading for atom-resolved observations.

The supported chemistry is deliberately the measured case: neutral ligand CCD,
one leaving H on a saturated CH2 carbon, replaced by the Cys SG connection.
The resulting thioether geometry is retained, not relaxed or energy calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class QualifiedCovalentConnection:
    """Bound chemistry evidence that must match the analyzed Pose exactly."""

    protein: tuple[str, int, str]
    ligand: tuple[str, int, str]
    source_heavy: tuple
    source_chains: tuple[str, ...]
    ligand_atoms: frozenset[tuple[str, str]]
    ligand_bonds: frozenset[tuple[str, str]]

    def validate_pose(self, pose) -> frozenset[int]:
        """Check actual connectivity, valence, polar roles, and source geometry."""
        info = pose.pdb_info()
        if info is None:
            raise ValueError("Qualified covalent Pose requires physical chain identities")
        chains = tuple(info.chain(pose.chain_begin(i)) for i in range(1, pose.num_chains() + 1))
        if chains != self.source_chains:
            raise ValueError("Qualified covalent Pose changed physical chains")
        expected = {(chain, number, name): (element, xyz)
                    for chain, number, name, element, xyz in self.source_heavy}
        observed = set()
        for index in range(1, pose.total_residue() + 1):
            residue = pose.residue(index)
            for atom in range(1, residue.nheavyatoms() + 1):
                if residue.atom_type(atom).is_virtual():
                    continue
                key = (info.chain(index), info.number(index), residue.atom_name(atom).strip())
                if key not in expected:
                    if key[2] == "OXT" and residue.is_upper_terminus():
                        continue
                    raise ValueError(f"Qualified covalent Pose added heavy atom {key}")
                element, xyz = expected[key]
                if (residue.atom_type(atom).element() != element
                        or tuple(residue.xyz(atom)) != xyz):
                    raise ValueError(f"Qualified covalent Pose changed source heavy atom {key}")
                observed.add(key)
        if observed != set(expected):
            raise ValueError("Qualified covalent Pose lost source heavy atoms")
        pi = info.pdb2pose(self.protein[0], self.protein[1])
        li = info.pdb2pose(self.ligand[0], self.ligand[1])
        if not pi or not li:
            raise ValueError("Qualified covalent endpoints are absent")
        protein, ligand = pose.residue(pi), pose.residue(li)
        if (protein.name3() != "CYS" or "SidechainConjugation" not in protein.type().name()
                or protein.has("HG") or not ligand.is_ligand()):
            raise ValueError("Qualified covalent endpoints changed chemistry")
        atoms, bonds = _residue_graph(ligand)
        if atoms != self.ligand_atoms or bonds != self.ligand_bonds:
            raise ValueError("Qualified covalent ligand atom or proton connectivity changed")
        links = _connections(ligand)
        if links != [(self.ligand[2], pi)]:
            raise ValueError("Qualified covalent ligand connection set differs from declared endpoints")
        sulfur_links = [(atom, other) for atom, other in _connections(protein) if atom == "SG"]
        if sulfur_links != [("SG", li)]:
            raise ValueError("Qualified covalent Cys connection is not reciprocal")
        from pyrosetta.rosetta.core.id import AtomID
        if not pose.conformation().is_bonded(
                AtomID(protein.atom_index("SG"), pi), AtomID(ligand.atom_index(self.ligand[2]), li)):
            raise ValueError("Qualified covalent bond is absent from native Conformation")
        sulfur_neighbors = [i for i in protein.bonded_neighbor(protein.atom_index("SG"))
                            if not protein.atom_type(i).is_virtual()]
        if [protein.atom_name(i).strip() for i in sulfur_neighbors] != ["CB"]:
            raise ValueError("Qualified Cys SG has an extra internal neighbor or hydrogen")
        donor_atoms = {protein.atom_base(h) for h in protein.Hpos_polar()}
        if protein.atom_index("SG") in donor_atoms | set(protein.accpt_pos()):
            raise ValueError("Qualified Cys SG has an unsupported native polar role")
        return frozenset({li})


@dataclass(frozen=True)
class QualifiedCovalentPose:
    pose: object
    qualification: QualifiedCovalentConnection
    params_path: Path
    provenance: tuple[tuple[str, str], ...]
    source_atoms: frozenset[tuple[str, int, str]]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _residue_graph(residue):
    atoms = frozenset((residue.atom_name(i).strip(), residue.atom_type(i).element())
                      for i in range(1, residue.natoms() + 1) if not residue.atom_type(i).is_virtual())
    bonds = frozenset(tuple(sorted((residue.atom_name(i).strip(), residue.atom_name(j).strip())))
                      for i in range(1, residue.natoms() + 1) if not residue.atom_type(i).is_virtual()
                      for j in residue.bonded_neighbor(i) if not residue.atom_type(j).is_virtual())
    return atoms, bonds


def _connections(residue):
    return [(residue.atom_name(residue.type().residue_connection(i).atomno()).strip(),
             residue.connected_residue_at_resconn(i))
            for i in range(1, residue.type().n_possible_residue_connections() + 1)
            if residue.connected_residue_at_resconn(i)]


def _source(path):
    from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    if path.suffix.lower() in {".cif", ".mmcif"}:
        record = MMCIF2Dict(str(path))
        author_ids = {}
        if "_atom_site.auth_asym_id" in record:
            for label, author in zip(record["_atom_site.label_asym_id"], record["_atom_site.auth_asym_id"], strict=True):
                author_ids.setdefault(label, set()).add(author)
        atom_record = {key: value for key, value in record.items()
                       if key == "data_" or key.startswith("_atom_site.")}
        atom_record["_atom_site.auth_asym_id"] = list(record["_atom_site.label_asym_id"])
        atom_record.setdefault("_atom_site.B_iso_or_equiv", ["0.0"] * len(record["_atom_site.id"]))
        writer = MMCIFIO(); writer.set_dict(atom_record)
        text = StringIO(); writer.save(text)
        models = list(MMCIFParser(QUIET=True).get_structure("bound", StringIO(text.getvalue())))
        rows = zip(record["_atom_site.label_asym_id"], record["_atom_site.auth_seq_id"],
                   record["_atom_site.label_atom_id"], record["_atom_site.type_symbol"],
                   record["_atom_site.Cartn_x"], record["_atom_site.Cartn_y"], record["_atom_site.Cartn_z"], strict=True)
        chain_provenance = (
            ("source_chain_namespace", "mmCIF _atom_site.label_asym_id"),
            *(
                (("physical_chain_author_ids", json.dumps(
                    {label: sorted(authors) for label, authors in author_ids.items()}, sort_keys=True,
                )),)
                if author_ids else ()
            ),
            ("rosetta_chain_normalization", "physical label-chain PDB import; source heavy atom coordinates restored after import; original author residue-number fields preserved"),
        )
    else:
        models = list(PDBParser(QUIET=True, PERMISSIVE=False).get_structure("bound", str(path)))
        rows = [(line[21], line[22:26], line[12:16].strip(), line[76:78].strip(),
                 line[30:38], line[38:46], line[46:54]) for line in path.read_text().splitlines()
                if line.startswith(("ATOM  ", "HETATM"))]
        chain_provenance = (("source_chain_namespace", "PDB chainID"),)
    if len(models) != 1:
        raise ValueError("Qualified covalent reader requires one source model")
    model = models[0]
    if any(len(c.id) != 1 or not c.id.strip() for c in model):
        raise NotImplementedError("Qualified covalent reader requires one-character physical chains")
    if any(residue.is_disordered() or residue.id[2].strip() for c in model for residue in c):
        raise NotImplementedError("Qualified covalent reader does not support alternate conformers or insertion codes")
    heavy = tuple((c, int(n), a, e, (float(x), float(y), float(z)))
                  for c, n, a, e, x, y, z in rows if e not in {"H", "D"})
    if len({(c, n, a) for c, n, a, e, xyz in heavy}) != len(heavy):
        raise ValueError("Source heavy atom identities are not unique")
    if any(not all(math.isfinite(x) for x in xyz) for c, n, a, e, xyz in heavy):
        raise ValueError("Source coordinates must be finite")
    source_atoms = frozenset((chain.id, ordinal, atom.name) for chain in model
                            for ordinal, residue in enumerate(chain, 1) for atom in residue)
    writer = PDBIO(); writer.set_structure(model)
    pdb = StringIO(); writer.save(pdb)
    return model, heavy, source_atoms, pdb.getvalue(), chain_provenance


def load_qualified_cys_ligand_pose(
        structure_path, *, ccd_path, protein_chain, protein_residue_number,
        ligand_chain, ligand_residue_number, ligand_atom, output_dir,
        molfile_to_params, protein_atom="SG") -> QualifiedCovalentPose:
    """Load one declared Cys-SG to ligand CH bond with authoritative CCD chemistry.

    Endpoints use physical label chains and source author residue numbers.
    The caller owns task/source connection agreement; this reader owns the bound
    chemistry, exact source heavy coordinates and actual native connection set.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.vectors import Vector, calc_angle, calc_dihedral
    from rdkit import Chem
    import numpy as np
    import pyrosetta
    from astrolabe.utils.extra_residues import _build_rdkit_mol_from_ccd_entry, _write_mol2_from_rdkit_mol
    from astrolabe.utils.mmcif_fallback import _generate_nonstandard_residue_set
    from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

    if protein_atom != "SG" or protein_chain == ligand_chain:
        raise NotImplementedError("Qualified reader supports one separate-chain Cys SG--ligand bond")
    path, ccd_path, parameterizer = (Path(p).resolve(strict=True)
                                  for p in (structure_path, ccd_path, molfile_to_params))
    model, heavy, source_atoms, pdb_text, chain_provenance = _source(path)
    chains = tuple(chain.id for chain in model)
    ligand_residues = list(model[ligand_chain])
    if len(ligand_residues) != 1 or ligand_residues[0].id[1] != ligand_residue_number:
        raise NotImplementedError("Qualified reader supports one ligand residue in its physical chain")
    protein = next((residue for residue in model[protein_chain]
                    if residue.id[1] == protein_residue_number), None)
    if protein is None or protein.resname != "CYS":
        raise ValueError("Declared protein endpoint is not source CYS")
    entry = MMCIF2Dict(str(ccd_path))
    code = entry["_chem_comp.id"][0]
    if code != ligand_residues[0].resname or len(code) > 3:
        raise ValueError("CCD identity must equal the source ligand residue name")
    names, elements = entry["_chem_comp_atom.atom_id"], entry["_chem_comp_atom.type_symbol"]
    elements = dict(zip(names, elements, strict=True))
    if any(int(charge) != 0 for charge in entry["_chem_comp_atom.charge"]):
        raise NotImplementedError("This qualified connection supports neutral CCD atoms only")
    leaving = [name for name, flag in zip(names, entry["_chem_comp_atom.pdbx_leaving_atom_flag"], strict=True) if flag == "Y"]
    if len(leaving) != 1 or elements[leaving[0]] != "H" or elements.get(ligand_atom) != "C":
        raise NotImplementedError("Qualified connection requires one CCD leaving H on carbon")
    edges = list(zip(entry["_chem_comp_bond.atom_id_1"], entry["_chem_comp_bond.atom_id_2"],
                     entry["_chem_comp_bond.value_order"], entry["_chem_comp_bond.pdbx_aromatic_flag"], strict=True))
    neighbors = [(b if a == ligand_atom else a, order) for a, b, order, aromatic in edges if ligand_atom in (a, b)]
    if (len(neighbors) != 4 or any(order != "SING" for _, order in neighbors)
            or leaving[0] not in {name for name, _ in neighbors}
            or sum(elements[name] == "H" for name, _ in neighbors) != 2):
        raise NotImplementedError("Qualified connection supports saturated CH2 losing one H to become connected CH")
    expected_atoms = frozenset((name, elements[name]) for name in names if name != leaving[0])
    expected_orders = {tuple(sorted((a, b))): ("4" if aromatic == "Y" else {"SING": "1", "DOUB": "2", "TRIP": "3"}[order])
                       for a, b, order, aromatic in edges if leaving[0] not in (a, b)}
    source_ligand = {(a, e) for c, n, a, e, xyz in heavy if c == ligand_chain and n == ligand_residue_number}
    if source_ligand != {(a, e) for a, e in expected_atoms if e != "H"}:
        raise ValueError("Source ligand heavy atoms differ from authoritative CCD")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    molecule = _build_rdkit_mol_from_ccd_entry(entry, code)
    rw = Chem.RWMol(molecule); rw.RemoveAtom(names.index(leaving[0]))
    molecule = rw.GetMol()
    next(atom for atom in molecule.GetAtoms() if atom.GetProp("atom_name") == ligand_atom).SetNoImplicit(True)
    mol2 = out / f"{code}_bound.mol2"
    _write_mol2_from_rdkit_mol(molecule, mol2, code)
    command = [sys.executable, str(parameterizer), "--keep-names", "--clobber", "-n", code, str(mol2)]
    result = subprocess.run(command, cwd=str(out), capture_output=True, text=True)
    (out / "parameterization.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Native molfile_to_params failed; see {out / 'parameterization.log'}")
    params = out / f"{code}.params"
    generated = params.read_text()
    observed_orders = {tuple(sorted(line.split()[1:3])): line.split()[3]
                       for line in generated.splitlines() if line.startswith("BOND_TYPE ")}
    observed_names = {line.split()[1] for line in generated.splitlines() if line.startswith("ATOM ")}
    if observed_orders != expected_orders or observed_names != {name for name, element in expected_atoms}:
        raise ValueError("Native params changed authoritative CCD atom names or bond orders")
    xyz = {(c, n, a): value for c, n, a, e, value in heavy}
    sg = np.array(xyz[(protein_chain, protein_residue_number, "SG")])
    carbon = np.array(xyz[(ligand_chain, ligand_residue_number, ligand_atom)])
    # Use the parameterizer's existing internal-coordinate atom tree as frame.
    frame = next(line.split()[-3:] for line in generated.splitlines()
                 if line.startswith("ICOOR_INTERNAL") and line.split()[1] == ligand_atom)
    parent, grandparent = frame[0], frame[1]
    p = np.array(xyz[(ligand_chain, ligand_residue_number, parent)])
    gp = np.array(xyz[(ligand_chain, ligand_residue_number, grandparent)])
    distance = float(np.linalg.norm(sg - carbon))
    if not 1.5 <= distance <= 2.5:
        raise ValueError("Source Cys--ligand bond is outside the existing task's qualified 1.5--2.5 A interval")
    theta = 180.0 - math.degrees(calc_angle(Vector(*sg), Vector(*carbon), Vector(*p)))
    phi = math.degrees(calc_dihedral(Vector(*gp), Vector(*p), Vector(*carbon), Vector(*sg)))
    params.write_text(generated + f"\nCONNECT {ligand_atom}\nICOOR_INTERNAL CONN1 {phi:.12f} {theta:.12f} {distance:.12f} {ligand_atom} {parent} {grandparent}\n")
    ensure_pyrosetta_initialized(pyrosetta, "-mute all")
    r = pyrosetta.rosetta
    pose = pyrosetta.Pose()
    _generate_nonstandard_residue_set(pyrosetta, pose, [str(params)])
    r.core.import_pose.pose_from_pdbstring(pose, pdb_text)
    info = pose.pdb_info()
    pi, li = info.pdb2pose(protein_chain, protein_residue_number), info.pdb2pose(ligand_chain, ligand_residue_number)
    r.core.pose.add_variant_type_to_pose_residue(pose, r.core.chemical.VariantType.SIDECHAIN_CONJUGATION, pi)
    pose.conformation().declare_chemical_bond(pi, "SG", li, ligand_atom)
    for chain, number, atom, element, point in heavy:
        index = info.pdb2pose(chain, number)
        if not index or not pose.residue(index).has(atom):
            raise ValueError(f"Native import dropped source heavy atom {chain}:{number}:{atom}")
        pose.set_xyz(r.core.id.AtomID(pose.residue(index).atom_index(atom), index), r.numeric.xyzVector_double_t(*point))
    qualification = QualifiedCovalentConnection((protein_chain, protein_residue_number, "SG"),
                    (ligand_chain, ligand_residue_number, ligand_atom), heavy, chains,
                    expected_atoms, frozenset(expected_orders))
    qualification.validate_pose(pose)
    connection = pose.residue(li).type().residue_connection(1).icoor().build(pose.residue(li), pose.conformation())
    if float(np.linalg.norm(np.array(tuple(connection)) - sg)) > 1e-6:
        raise ValueError("Native connection ICOOR failed to reconstruct source endpoint")
    provenance = chain_provenance + (
                  ("structure_sha256", _sha(path)), ("covalent_ccd_sha256", _sha(ccd_path)),
                  ("extra_residue_params", json.dumps([{"name": params.name, "sha256": _sha(params)}], sort_keys=True)),
                  ("covalent_parameterizer_sha256", _sha(parameterizer)),
                  ("qualified_covalent_connection", json.dumps({"protein": qualification.protein, "ligand": qualification.ligand,
                     "leaving_hydrogen": leaving[0], "cys_variant": "CYS:SidechainConjugation", "source_heavy_atoms": len(heavy),
                     "heavy_coordinate_delta_angstrom": 0.0, "scope": "Bound native polar roles; retained SH1/charge is not calibrated thioether energetics; no separated apo calculation"}, sort_keys=True)))
    return QualifiedCovalentPose(pose, qualification, params, provenance, source_atoms)

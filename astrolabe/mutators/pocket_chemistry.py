"""Explicit chemistry for pocket diagnostics; coordinates never determine bonds.

Protein templates use RDKit's standard peptide topology with declared common
ionization (Asp/Glu -, Lys/Arg +, neutral His NE2-H). Ligands retain the supplied
CCD charges, bond orders and hydrogen counts, minus explicitly linked leaving
hydrogens. This is one recorded assignment, not a pKa prediction.
"""
from __future__ import annotations

from pathlib import Path
from io import StringIO
import re
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

BACKBONE = frozenset(('N', 'CA', 'C', 'O', 'OXT'))
RADII = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80,
         'F': 1.47, 'CL': 1.75, 'BR': 1.85, 'I': 1.98, 'H': 1.20}


def atom_key(chain, residue, name, insertion=''):
    return f'{chain}:{residue}{insertion.strip()}:{name.strip()}'


def _columns(data, key):
    value = data.get(key, [])
    return [value] if isinstance(value, str) else value


def ccd_source(value):
    text = str(value)
    if text.lstrip().startswith('data_'):
        return text, 'inline CCD content'
    return Path(value).read_text(), str(Path(value).resolve())


def _ccd_molecule(path, residue, linked_names):
    from rdkit import Chem
    text, _ = ccd_source(path)
    blocks = re.split(r'(?m)(?=^data_)', text)
    matches = []
    for block in blocks:
        if not block.strip():
            continue
        parsed = MMCIF2Dict(StringIO(block))
        if residue.resname in _columns(parsed, '_chem_comp.id'):
            matches.append(parsed)
    if len(matches) != 1:
        raise ValueError(f'CCD source must contain one block for {residue.resname}')
    data = matches[0]
    names = _columns(data, '_chem_comp_atom.atom_id')
    elements = _columns(data, '_chem_comp_atom.type_symbol')
    charges = _columns(data, '_chem_comp_atom.charge')
    leaving = _columns(data, '_chem_comp_atom.pdbx_leaving_atom_flag')
    if not (names and len(names) == len(elements) == len(charges)):
        raise ValueError('CCD requires complete atom IDs, elements and formal charges')
    leaving = dict(zip(names, leaving or ['N'] * len(names)))
    atom_elements = dict(zip(names, elements))
    bonds = list(zip(_columns(data, '_chem_comp_bond.atom_id_1'),
                     _columns(data, '_chem_comp_bond.atom_id_2'),
                     _columns(data, '_chem_comp_bond.value_order')))
    if not bonds:
        raise ValueError('CCD requires an explicit bond table')
    h_count = dict.fromkeys(names, 0)
    removed = []
    for a, b, _ in bonds:
        for heavy, hydrogen in ((a, b), (b, a)):
            if atom_elements[heavy] != 'H' and atom_elements[hydrogen] == 'H':
                if heavy in linked_names and leaving[hydrogen].upper() == 'Y':
                    removed.append(hydrogen)
                else:
                    h_count[heavy] += 1
    if linked_names and len(removed) != len(linked_names):
        raise ValueError('Each ligand covalent endpoint must replace exactly one CCD leaving H')
    molecule = Chem.RWMol()
    mapping = {}
    for name, element, charge in zip(names, elements, charges):
        if element.upper() == 'H':
            continue
        if name not in residue:
            raise ValueError(f'CCD heavy atom missing from bound structure: {name}')
        atom = Chem.Atom(element)
        atom.SetFormalCharge(int(charge))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(h_count[name])
        mapping[name] = molecule.AddAtom(atom)
    orders = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE,
              'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}
    for a, b, order in bonds:
        if a in mapping and b in mapping:
            if order.upper() not in orders:
                raise ValueError(f'Unsupported CCD bond order {order}')
            molecule.AddBond(mapping[a], mapping[b], orders[order.upper()])
    extra = {a.name for a in residue if a.element.upper() not in ('H', 'D')} - mapping.keys()
    if extra:
        raise ValueError(f'Bound ligand has atoms absent from CCD: {sorted(extra)}')
    return molecule.GetMol(), mapping, removed


def covalent_geometry_evidence(atom_records, declared_bonds):
    """Independent distance evidence; this broad screen is not chemical validity."""
    from rdkit import Chem, rdBase
    periodic=Chem.GetPeriodicTable()
    by_id={a['id']:a for a in atom_records}
    records=[]
    for first,second in declared_bonds:
        atoms=[by_id[first],by_id[second]]
        elements=[a['element'].upper() for a in atoms]
        reference=sum(periodic.GetRcovalent(periodic.GetAtomicNumber(element.capitalize())) for element in elements)
        distance=float(np.linalg.norm(np.asarray(atoms[0]['coordinates'])-atoms[1]['coordinates']))
        ratio=distance/reference
        low,high=.8*reference,1.2*reference
        within=low<=distance<=high
        records.append(dict(atom_ids=[first,second],elements=elements,distance_A=distance,
            covalent_radii_sum_A=reference,distance_to_radii_sum_ratio=ratio,
            broad_radius_envelope_A=[low,high],radius_screen_pass=within,
            screen_status='inside_broad_radius_envelope' if within else 'gross_distance_outlier',
            screen_reference='RDKit PeriodicTable GetRcovalent sum; diagnostic envelope 0.8..1.2 times sum',
            rdkit_version=rdBase.rdkitVersion,geometry_validated=False,
            interpretation='independent coordinate sanity only; bond graph and radius screen do not establish chemically valid geometry'))
    return records


def bound_chemistry(structure_path, ligand_selection, ligand_ccd, covalent_bonds=()):
    """Return heavy atom records and an explicitly typed molecule with ideal H.

    Every record maps to an actual input atom. The absent terminal OXT in common
    prediction outputs is retained only inside the peptide chemistry template;
    it cannot occlude SASA, contribute contacts, or become a reported target.
    """
    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures
    from rdkit.Geometry import Point3D
    path = Path(structure_path)
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in ('.cif', '.mmcif') else PDBParser(QUIET=True)
    model = parser.get_structure('pocket', str(path))[0]
    if len(ligand_selection) != 3:
        raise ValueError('ligand_selection must be (chain, residue number, residue name)')
    ligand_chain, ligand_number, ligand_name = ligand_selection
    ligand_residues = [r for r in model[ligand_chain]
                       if r.id[1] == int(ligand_number) and r.resname == ligand_name]
    if len(ligand_residues) != 1:
        raise ValueError('Ligand selection must resolve to exactly one residue')
    ligand_residue = ligand_residues[0]
    declared = []
    for bond in covalent_bonds:
        endpoints = []
        for field in ('atom1', 'atom2'):
            endpoint = bond[field]
            endpoints.append(atom_key(endpoint['chain_id'], endpoint['resseq'], endpoint['atom_name']))
        declared.append(tuple(endpoints))
    linked = {endpoint.split(':')[-1] for bond in declared for endpoint in bond
              if endpoint.startswith(f'{ligand_chain}:{ligand_number}:')}
    parts, atom_records, positions, uncertainties = [], [], [], []
    index_by_key = {}
    offset = 0
    for chain in model:
        residues = [r for r in chain if r.id[0] == ' ']
        if not residues:
            continue
        sequence = ''.join(seq1(r.resname, custom_map={'UNK': 'X'}) for r in residues)
        if 'X' in sequence:
            raise ValueError(f'Untyped protein residue in chain {chain.id}')
        peptide = Chem.MolFromFASTA(sequence)
        for atom in peptide.GetAtoms():
            info = atom.GetPDBResidueInfo()
            residue = residues[info.GetResidueNumber()-1]
            name = info.GetName().strip()
            if residue.resname in ('ASP', 'GLU') and name in ('OD2', 'OE2'):
                atom.SetFormalCharge(-1)
                atom.SetNoImplicit(True)
            if (residue.resname == 'LYS' and name == 'NZ') or (residue.resname == 'ARG' and name == 'NH2'):
                atom.SetFormalCharge(1)
            if name not in residue:
                if name != 'OXT' or residue is not residues[-1]:
                    raise ValueError(f'Missing protein heavy atom {chain.id}:{residue.id[1]}:{name}')
                # Virtual terminal atom is only a topological cap, never evidence.
                c, o, ca = (residue[n].coord.astype(float) for n in ('C', 'O', 'CA'))
                vector = -(o-c)/np.linalg.norm(o-c)-(ca-c)/np.linalg.norm(ca-c)
                positions.append(c+1.25*vector/np.linalg.norm(vector))
                continue
            xyz = residue[name].coord.astype(float)
            key = atom_key(chain.id, residue.id[1], name, residue.id[2])
            index_by_key[key] = offset+atom.GetIdx()
            group = 'protein_backbone' if name in BACKBONE else 'protein_sidechain'
            uncertainty = []
            if residue.resname == 'HIS' and name in ('ND1', 'NE2'):
                uncertainty.append('His_NE2H_assignment_other_tautomers_unmeasured')
            if residue is residues[0] and name == 'N':
                uncertainty.append('N_terminal_neutral_template_assignment')
            atom_records.append(dict(id=key, chain=chain.id, residue_number=residue.id[1],
                insertion_code=residue.id[2].strip(), residue_name=residue.resname,
                position_one_based=info.GetResidueNumber(), atom_name=name, element=atom.GetSymbol(),
                group=group, coordinates=xyz.tolist(), molecule_index=offset+atom.GetIdx(),
                chemical_uncertainty=uncertainty))
            positions.append(xyz)
        parts.append(peptide)
        offset += peptide.GetNumAtoms()
    ligand, mapping, removed_hydrogens = _ccd_molecule(ligand_ccd, ligand_residue, linked)
    for name, index in mapping.items():
        atom = ligand.GetAtomWithIdx(index)
        xyz = ligand_residue[name].coord.astype(float)
        key = atom_key(ligand_chain, ligand_number, name, ligand_residue.id[2])
        index_by_key[key] = offset+index
        uncertainty = ['bound_state_CCD_protonation_not_experimentally_assigned']
        if name in ('O1A', 'O2D'):
            uncertainty.append('carboxylic_OH_in_supplied_CCD_alternative_carboxylate_unmeasured')
        atom_records.append(dict(id=key, chain=ligand_chain, residue_number=int(ligand_number),
            insertion_code=ligand_residue.id[2].strip(), residue_name=ligand_name,
            position_one_based=1, atom_name=name, element=atom.GetSymbol(), group='ligand',
            coordinates=xyz.tolist(), molecule_index=offset+index, chemical_uncertainty=uncertainty))
        positions.append(xyz)
    parts.append(ligand)
    actual_keys = {atom_key(c.id,r.id[1],a.name,r.id[2]) for c in model for r in c for a in r if a.element.upper() not in ('H','D')}
    if actual_keys != set(index_by_key):
        raise ValueError(f'Untyped bound-complex heavy atoms: {sorted(actual_keys-set(index_by_key))}')
    combined = parts[0]
    for part in parts[1:]:
        combined = Chem.CombineMols(combined, part)
    editable = Chem.RWMol(combined)
    for first, second in declared:
        if first not in index_by_key or second not in index_by_key:
            raise ValueError(f'Covalent endpoint missing: {first}, {second}')
        editable.AddBond(index_by_key[first], index_by_key[second], Chem.BondType.SINGLE)
    molecule = editable.GetMol()
    Chem.SanitizeMol(molecule)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    for index, xyz in enumerate(positions):
        conformer.SetAtomPosition(index, Point3D(*map(float, xyz)))
    molecule.AddConformer(conformer)
    molecule = Chem.AddHs(molecule, addCoords=True)
    factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir)/'BaseFeatures.fdef'))
    roles = {index: set() for index in range(molecule.GetNumAtoms())}
    features = (*factory.GetFeaturesForMol(molecule, includeOnly='Donor'),
                *factory.GetFeaturesForMol(molecule, includeOnly='Acceptor'))
    for feature in features:
        family = feature.GetFamily().lower()
        if family in ('donor', 'acceptor'):
            for index in feature.GetAtomIds():
                roles[index].add(family)
    coordinates = molecule.GetConformer().GetPositions()
    key_by_index = {a['molecule_index']:a['id'] for a in atom_records}
    for record in atom_records:
        index = record['molecule_index']
        atom = molecule.GetAtomWithIdx(index)
        visited = {index}
        frontier = {index}
        for _ in range(3):
            frontier = {n.GetIdx() for i in frontier for n in molecule.GetAtomWithIdx(i).GetNeighbors()} - visited
            visited.update(frontier)
        record['excluded_partner_ids'] = sorted(key_by_index[i] for i in visited if i in key_by_index)
        record['roles'] = sorted(roles[index])
        record['formal_charge'] = atom.GetFormalCharge()
        record['hydrogens'] = [coordinates[n.GetIdx()].tolist() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        record['heavy_neighbors'] = [coordinates[n.GetIdx()].tolist() for n in atom.GetNeighbors() if n.GetAtomicNum() != 1]
        if record['hydrogens']:
            record['chemical_uncertainty'].append('idealized_hydrogen_coordinates_no_energy_optimization')
    bond_geometry=covalent_geometry_evidence(atom_records,declared)
    provenance = dict(covalent_geometry=bond_geometry,
        covalent_geometry_validated=False,
        covalent_radius_screen_pass_count=sum(b['radius_screen_pass'] for b in bond_geometry),
        covalent_geometry_outlier_count=sum(not b['radius_screen_pass'] for b in bond_geometry),
        covalent_geometry_limitations=('gross declared-bond distance outliers; polar/cavity metrics remain descriptive of these coordinates'
            if any(not b['radius_screen_pass'] for b in bond_geometry) else
            'no constraint residual, bond-angle, torsion, strain-energy or chemical geometry validation'),
        protein_protonation='Asp/Glu -1; Lys/Arg +1; His neutral NE2-H; other residues neutral',
        ligand_protonation='supplied CCD formal charges and hydrogen counts',
        removed_leaving_hydrogens=removed_hydrogens, covalent_bonds=declared,
        hydrogen_coordinates='RDKit AddHs addCoords; heavy atoms fixed; no minimization',
        no_protonation_ensemble=True, no_energy_based_hbond_claim=True,
        covalent_distances_A=[float(np.linalg.norm(coordinates[index_by_key[a]]-coordinates[index_by_key[b]])) for a,b in declared])
    return atom_records, molecule, provenance

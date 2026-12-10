"""Geometry and polar obligations for complete sidechain repair nodes."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from Bio.SeqUtils import seq1

from astrolabe.mutators.pocket_chemistry import BACKBONE, RADII, atom_key
from astrolabe.mutators.pocket_targets import geometric_hbonds


@lru_cache(maxsize=20)
def _residue_template(aa):
    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures
    mol = Chem.MolFromFASTA('A'+aa+'A')
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        name, resname = info.GetName().strip(), info.GetResidueName().strip()
        if resname in ('ASP','GLU') and name in ('OD2','OE2'):
            atom.SetFormalCharge(-1)
            atom.SetNoImplicit(True)
        if (resname=='LYS' and name=='NZ') or (resname=='ARG' and name=='NH2'):
            atom.SetFormalCharge(1)
    Chem.SanitizeMol(mol)
    factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir)/'BaseFeatures.fdef'))
    roles = {}
    for family in ('Donor','Acceptor'):
        for feature in factory.GetFeaturesForMol(mol,includeOnly=family):
            for index in feature.GetAtomIds():
                roles.setdefault(index,set()).add(family.lower())
    return mol,roles


def sidechain_polar_atoms(aa, coordinates, residue, chain, position):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    template, roles = _residue_template(aa)
    mol = Chem.Mol(template)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        name = info.GetName().strip()
        if info.GetResidueNumber()==2:
            if name in coordinates:
                xyz = coordinates[name]
            elif name in residue:
                xyz = residue[name].coord
            else:
                raise ValueError(f'Incomplete {aa} sidechain, missing {name}')
        else:
            # Flanks are topology-only caps. No flank atom becomes a contact.
            delta = -5. if info.GetResidueNumber()==1 else 5.
            xyz = residue['CA'].coord+np.array([delta,atom.GetIdx()*.07,0.])
        conf.SetAtomPosition(atom.GetIdx(),Point3D(*map(float,xyz)))
    mol.AddConformer(conf)
    mol = Chem.AddHs(mol,addCoords=True)
    xyz = mol.GetConformer().GetPositions()
    records=[]
    for atom in mol.GetAtoms():
        info=atom.GetPDBResidueInfo()
        if info is None or info.GetResidueNumber()!=2:
            continue
        name=info.GetName().strip()
        if name in BACKBONE or atom.GetIdx() not in roles:
            continue
        visited={atom.GetIdx()}
        frontier=set(visited)
        for _ in range(3):
            frontier={n.GetIdx() for i in frontier for n in mol.GetAtomWithIdx(i).GetNeighbors()}-visited
            visited.update(frontier)
        excluded=[]
        for i in visited:
            info2=mol.GetAtomWithIdx(i).GetPDBResidueInfo()
            if info2 is not None and info2.GetResidueNumber()==2:
                excluded.append(atom_key(chain,residue.id[1],info2.GetName(),residue.id[2]))
        records.append(dict(excluded_partner_ids=excluded,id=atom_key(chain,residue.id[1],name,residue.id[2]),chain=chain,
            residue_number=residue.id[1],insertion_code=residue.id[2].strip(),
            residue_name=info.GetResidueName().strip(),position_one_based=position+1,
            atom_name=name,element=atom.GetSymbol(),group='protein_sidechain',roles=sorted(roles[atom.GetIdx()]),
            coordinates=xyz[atom.GetIdx()].tolist(),
            hydrogens=[xyz[a.GetIdx()].tolist() for a in atom.GetNeighbors() if a.GetAtomicNum()==1],
            heavy_neighbors=[xyz[a.GetIdx()].tolist() for a in atom.GetNeighbors() if a.GetAtomicNum()!=1],
            chemical_uncertainty=['declared_common_protonation_and_idealized_H']))
    return records


def attachment_exclusions(aa,name):
    if name=='CB':
        return {'N','CA','C'}
    if aa=='P' and name in ('CD','CG'):
        return {'N','CA'}
    if name in ('CG','CG1','CG2','OG','OG1','SG'):
        return {'CA'}
    return set()


class PocketEnvironment:
    def __init__(self, model, binder_chain, mutable_positions, diagnosis):
        self.binder_chain=binder_chain
        self.mutable=set(mutable_positions)
        self.residues=[r for r in model[binder_chain] if r.id[0]==' ']
        by_identity={id(r):i for i,r in enumerate(self.residues)}
        self.records=[]
        for chain in model:
            for residue in chain:
                for atom in residue:
                    if atom.element.upper() in ('H','D'):
                        continue
                    self.records.append((atom.coord.astype(float),atom.element.upper(),
                        by_identity.get(id(residue)) if chain.id==binder_chain else None,atom.name,chain.id))
        self.xyz=np.asarray([r[0] for r in self.records])
        self.tree=cKDTree(self.xyz)
        self.radii=np.asarray([RADII[r[1]] for r in self.records])
        # Removing all mutable old sidechains gives an upper bound on exposed
        # area for any completion. Fixed backbone/ligand atoms never disappear.
        self.fixed_indices=np.array([i for i,r in enumerate(self.records)
            if not (r[4]==binder_chain and r[2] in self.mutable and r[3] not in BACKBONE)],dtype=int)
        self.fixed_xyz=self.xyz[self.fixed_indices]
        self.fixed_radii=self.radii[self.fixed_indices]
        self.fixed_tree=cKDTree(self.fixed_xyz)
        points=diagnosis['protocol']['sphere_points']
        z=1.-2.*(np.arange(points)+.5)/points
        azimuth=np.arange(points)*np.pi*(3.-np.sqrt(5.))
        self.sasa_sphere=np.column_stack((np.sqrt(1-z*z)*np.cos(azimuth),
            np.sqrt(1-z*z)*np.sin(azimuth),z))
        self.diagnosis=diagnosis
        self.polar=diagnosis['atoms']
        self.polar_tree=cKDTree([a['coordinates'] for a in self.polar])
        self.target_ids=set(diagnosis['targets'])
        self.voxels=diagnosis['cavities']
        self.space_cache={}
        self.grid_space=None

    def clashes(self, position, aa, coordinates, *, simultaneously_replaced=()):
        required=set()
        simultaneous=set(simultaneously_replaced)
        for name,value in coordinates.items():
            xyz=np.asarray(value)
            element=name[0]
            for index in self.tree.query_ball_point(xyz,.75*(RADII[element]+self.radii.max())):
                other,element2,site,other_name,chain=self.records[index]
                if chain==self.binder_chain:
                    if site==position:
                        if other_name not in BACKBONE or other_name in attachment_exclusions(aa,name):
                            continue
                    elif site in simultaneous and other_name not in BACKBONE:
                        continue
                if np.linalg.norm(xyz-other) >= .75*(RADII[element]+RADII[element2]):
                    continue
                if chain==self.binder_chain and site in self.mutable and site!=position and other_name not in BACKBONE:
                    required.add(site)
                else:
                    return True,[]
        return False,sorted(required)

    def evidence(self, position, aa, coordinates):
        residue=self.residues[position]
        polar=sidechain_polar_atoms(aa,coordinates,residue,self.binder_chain,position)
        own={a['id'] for a in polar}
        nearby=set()
        for atom in polar:
            nearby.update(self.polar_tree.query_ball_point(atom['coordinates'],3.5))
        parent=[self.polar[i] for i in sorted(nearby) if not (self.polar[i]['chain']==self.binder_chain and self.polar[i]['position_one_based']==position+1 and self.polar[i]['group']=='protein_sidechain')]
        contacts,_=geometric_hbonds(polar+parent)
        contacts=[b for b in contacts if b['donor'] in own or b['acceptor'] in own]
        support=set()
        for bond in contacts:
            support.update({bond['donor'],bond['acceptor']}&self.target_ids)
        original=[a for a in self.polar if a['chain']==self.binder_chain and a['position_one_based']==position+1 and a['group']=='protein_sidechain']
        old_aa=seq1(residue.resname)
        removed=[a['id'] for a in original if a['id'] in self.target_ids and (aa!=old_aa or a['id'] not in own)]
        satisfied={b[k] for b in contacts for k in ('donor','acceptor')}
        obligations=[a for a in polar if a['id'] not in satisfied]
        proven=self.fixed_buried_obligations(coordinates,obligations)
        return dict(target_ids=sorted(support),removed_target_ids=removed,polar_atoms=polar,
            direct_hydrogen_bonds=contacts,unsatisfied_polar_obligations=obligations,
            fixed_environment_buried_obligations=proven)

    def fixed_buried_obligations(self, coordinates, polar_atoms):
        """Conservative burial proof under the diagnostic's sampled SASA protocol.

        Only immutable environment plus this complete candidate sidechain occludes
        the atom. Other mutable sidechains are absent. Area is thus an upper bound
        for every jointly selected completion on the same sampled sphere.
        """
        protocol=self.diagnosis['protocol']
        probe=protocol['sasa_probe_radius_A']
        fixed_radii=self.fixed_radii+probe
        own_names=list(coordinates)
        own_xyz=np.array([coordinates[name] for name in own_names])
        own_radii=np.array([RADII[name[0]]+probe for name in own_names])
        result=[]
        for atom in polar_atoms:
            xyz=np.asarray(atom['coordinates'])
            radius=RADII[atom['element'].upper()]+probe
            nearby=self.fixed_tree.query_ball_point(xyz,radius+fixed_radii.max())
            mask=np.array([name!=atom['atom_name'] for name in own_names],dtype=bool)
            occluders=np.concatenate((self.fixed_xyz[nearby],own_xyz[mask]),axis=0)
            radii=np.concatenate((fixed_radii[nearby],own_radii[mask]),axis=0)
            surface=xyz+radius*self.sasa_sphere
            exposed=np.ones(len(surface),dtype=bool)
            for center,other_radius in zip(occluders,radii):
                exposed &= np.sum((surface-center)**2,axis=1)>=other_radius**2
                if not exposed.any():
                    break
            area=float(exposed.mean()*4*np.pi*radius*radius)
            if area<=protocol['buried_sasa_A2']:
                result.append(dict(atom_id=atom['id'],sasa_upper_bound_A2=area,
                    proof='fixed_environment_and_own_sidechain_only',
                    conditional_on='same_heavy_atom_coordinates_and_declared_chemistry'))
        return result

    def _prepare_space(self):
        if self.grid_space is not None:
            return self.grid_space
        spacing=self.voxels['spacing_A']
        origin=np.asarray(self.voxels['grid_origin_A'])
        shape=tuple(self.voxels['grid_shape'])
        cells=np.stack(np.meshgrid(*(np.arange(n) for n in shape),indexing='ij'),axis=-1).reshape(-1,3)
        points=origin+cells*spacing
        selection=self.diagnosis['ligand_selection']
        ligand=np.array([r[0] for r in self.records if r[4]==selection[0]])
        selected=cKDTree(ligand).query(points)[0] <= self.voxels['shell_A']
        points=points[selected]
        ids=np.ravel_multi_index(cells[selected].T,shape)
        radii=self.radii+self.voxels['probe_radius_A']
        neighbors=self.tree.query_ball_point(points,radii.max())
        lengths=np.fromiter(map(len,neighbors),dtype=int,count=len(neighbors))
        rows=np.repeat(np.arange(len(points)),lengths)
        columns=np.concatenate(neighbors).astype(int) if rows.size else np.array([],dtype=int)
        inside=np.sum((points[rows]-self.xyz[columns])**2,axis=1)<radii[columns]**2
        rows,columns=rows[inside],columns[inside]
        total=np.bincount(rows,minlength=len(points))
        owners=np.array([r[2] if r[4]==self.binder_chain and r[2] is not None and r[3] not in BACKBONE else -1 for r in self.records])
        self.grid_space=(points,ids,cKDTree(points),total,rows,owners[columns])
        return self.grid_space

    def _local_space(self, position, coordinates):
        points,ids,tree,total,rows,owners=self._prepare_space()
        probe=self.voxels['probe_radius_A']
        if position not in self.space_cache:
            own_count=np.bincount(rows[owners==position],minlength=len(points))
            base=total==own_count
            old_indices=set()
            for xyz,element,site,name,chain in self.records:
                if chain==self.binder_chain and site==position and name not in BACKBONE:
                    old_indices.update(tree.query_ball_point(xyz,RADII[element]+probe))
            self.space_cache[position]=(base,old_indices)
        base,old_indices=self.space_cache[position]
        affected=set(old_indices)
        for name,xyz in coordinates.items():
            affected.update(tree.query_ball_point(xyz,RADII[name[0]]+probe))
        affected=np.array(sorted(affected),dtype=int)
        return points[affected],total[affected]==0,base[affected],ids[affected]

    def cavity_delta(self,position,coordinates):
        points,old,base,ids=self._local_space(position,coordinates)
        candidate=base.copy()
        for name,xyz in coordinates.items():
            radius=RADII[name[0]]+self.voxels['probe_radius_A']
            candidate &= np.sum((points-np.asarray(xyz))**2,axis=1) >= radius*radius
        filled=int(np.sum(old & ~candidate))
        freed=int(np.sum(~old & candidate))
        return dict(filled_voxel_ids=ids[old & ~candidate].tolist(),freed_voxel_ids=ids[~old & candidate].tolist(),
            filled_voxels=filled,freed_voxels=freed,net_filled_voxels=filled-freed,
            net_filled_volume_A3=(filled-freed)*self.voxels['spacing_A']**3,
            definition=self.voxels['definition'])

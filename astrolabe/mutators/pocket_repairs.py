"""Target-directed local nodes for the shared vdM proposal combinator.

This module generates complete sidechain options. It does not own sequence RNG,
search acceptance, mutation budgets, prediction calls or a second design loop.
Conditional old-sidechain collisions are obligations, never accepted clashes.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import time

import numpy as np
from scipy.spatial import cKDTree
from Bio.SeqUtils import seq1

from astrolabe.mutators import vdm_geometry as geometry
from astrolabe.mutators.pocket_chemistry import BACKBONE
from astrolabe.mutators.pocket_node_geometry import PocketEnvironment, _residue_template
from astrolabe.mutators.pocket_pair_index import pair_repair_options
from astrolabe.mutators.pocket_targets import geometric_hbonds


def _node_id(position, aa, coordinates):
    # Exact saved float coordinates: no rotamer clustering or arbitrary truncation.
    blob=json.dumps([position,aa,coordinates],sort_keys=True,separators=(',',':'))
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _sidechain(residue):
    return {a.name:a.coord.astype(float).tolist() for a in residue
            if a.name not in BACKBONE and a.element.upper() not in ('H','D')}


def _placed_unit(unit,residue):
    mobile=np.array([unit['backbone'][a] for a in geometry.BACKBONE])
    target=np.array([residue[a].coord for a in geometry.BACKBONE])
    rotation,translation,rmsd=geometry.fit(mobile,target)
    if rmsd>geometry.DEFAULTS['max_repack_backbone_rmsd']:
        return None
    coords={name:np.asarray(xyz)@rotation+translation for name,xyz in unit['sidechain'].items()}
    attachment=geometry._attachment(residue,unit,coords)
    if not geometry._attachment_ok(attachment,geometry.DEFAULTS):
        return None
    return {name:xyz.tolist() for name,xyz in coords.items()},dict(backbone_rmsd_A=rmsd,attachment=attachment)


def _as_placement(record):
    placement=record.get('placement',record)
    coordinates=record.get('coordinates',record.get('coords'))
    names=record.get('atom_names')
    if coordinates is None:
        coordinates=placement.get('coordinates',placement.get('coords'))
        names=placement.get('atom_names',names)
    if not isinstance(coordinates,dict):
        if names is None or len(names)!=len(coordinates):
            raise ValueError('Ligand placement requires atom_names matching complete sidechain coordinates')
        coordinates=dict(zip(names,coordinates))
    return placement,coordinates


def build_repair_nodes(*,structure_path,binder_chain,mutable_positions,diagnosis,library_path=None,
                       protected_positions=(),max_candidates=None,ligand_placements=(),index_cache=None,progress=None):
    """Return nodes, statistics and truthful finite-search status.

    Positions are polymer-order zero based. max_candidates is an explicit work
    quota, not a scientific top-k filter; hitting it leaves search_exhausted false.
    KEEP nodes are retained outside that quota. Natural pair options use the same
    six-anchor Kabsch and attachment kernels as the native pair mutator.
    """
    start=time.monotonic()
    phases={}
    def tick(stage):
        phases[stage]=time.monotonic()-start
        if progress is not None:
            progress(stage,phases[stage])
    tick('start')
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates<1):
        raise ValueError('max_candidates must be None or a positive integer')
    model,residues,sequence=geometry.read_structure(structure_path,binder_chain)
    if diagnosis['structure_sha256'] != hashlib.sha256(open(structure_path,'rb').read()).hexdigest():
        raise ValueError('Pocket diagnosis belongs to a different parent structure')
    mutable=set(mutable_positions)-set(protected_positions)
    if any(type(p) is not int or p<0 or p>=len(sequence) for p in mutable):
        raise ValueError('mutable_positions outside binder')
    # Every covalent protein endpoint is protected independently of caller masks.
    for bond in diagnosis['chemistry']['covalent_bonds']:
        for endpoint in bond:
            for position,residue in enumerate(residues):
                if endpoint.startswith(f'{binder_chain}:{residue.id[1]}{residue.id[2].strip()}:'):
                    mutable.discard(position)
    environment=PocketEnvironment(model,binder_chain,mutable,diagnosis)
    nodes={}
    stats=Counter()
    exhausted=True
    generated=0
    pending_pairs=[]

    def add(position,aa,coords,action,source,*,details=None,force=False):
        nonlocal generated,exhausted
        if position not in mutable:
            stats['rejected_outside_mutable']+=1
            return None
        coords={a:list(map(float,x)) for a,x in coords.items()}
        identity=_node_id(position,aa,coords)
        if identity in nodes:
            stats['duplicate_rotamer']+=1
            nodes[identity]['sources'].append(source)
            return nodes[identity]
        if not force and max_candidates is not None and generated>=max_candidates:
            exhausted=False
            stats['work_quota_reached']+=1
            return None
        clash,required=environment.clashes(position,aa,coords)
        if clash and not force:
            stats['rejected_fixed_collision']+=1
            return None
        if force:
            evidence=dict(target_ids=[],removed_target_ids=[],polar_atoms=[a for a in diagnosis['atoms'] if a['chain']==binder_chain and a['position_one_based']==position+1 and a['group']=='protein_sidechain'],direct_hydrogen_bonds=[],unsatisfied_polar_obligations=[])
            cavity=dict(filled_voxels=0,freed_voxels=0,net_filled_voxels=0,net_filled_volume_A3=0.,filled_voxel_ids=[],freed_voxel_ids=[])
        else:
            evidence=environment.evidence(position,aa,coords)
            cavity=environment.cavity_delta(position,coords)
        target_ids=set(evidence['target_ids'])|set(evidence['removed_target_ids'])
        if cavity['net_filled_voxels']>0:
            target_ids.add('cavity:net_filling')
        if not force and not target_ids and action not in ('pair_partner','repack'):
            stats['rejected_no_target_effect']+=1
            return None
        node=dict(node_id=identity,position=position,chain=binder_chain,residue_number=residues[position].id[1],
            residue_type=aa,original_residue_type=sequence[position],coordinates=coords,
            elements={a:a[0] for a in coords},action=action,target_ids=sorted(target_ids),
            removed_target_ids=evidence['removed_target_ids'],conditional_replacements=required,
            required_partner_sets=[],source=source,sources=[source],
            geometry=dict(**(details or {}),**evidence,cavity=cavity,filled_voxel_ids=cavity['filled_voxel_ids'],freed_voxel_ids=cavity['freed_voxel_ids'],
                new_bun_status='fixed_environment_burial_requires_partner; all_other_polar_obligations_require_joint_preview_diagnosis'))
        nodes[identity]=node
        if not force:
            generated+=1
        stats['nodes_'+action]+=1
        return node

    for position in sorted(mutable):
        add(position,sequence[position],_sidechain(residues[position]),'keep',{'kind':'parent_KEEP'},force=True)
    tick('keep_nodes')
    # Actual ligand-CG hits enter the same target/direction/collision inspection.
    author_to_position={r.id[1]:p for p,r in enumerate(residues)}
    for record in ligand_placements:
        placement,coords=_as_placement(record)
        position=placement.get('position')
        if position is None:
            position=author_to_position[int(placement.get('resnum',placement.get('residue_number')))]
        name=placement.get('resname',placement.get('residue_type'))
        aa=name if len(name)==1 else seq1(name)
        add(int(position),aa,coords,'ligand',{'kind':'ligand_CG','placement':placement})
    # Removing a sidechain polar atom is distinct from making a new H bond.
    target_positions={a['position_one_based']-1 for a in diagnosis['atoms']
        if a['id'] in diagnosis['targets'] and a['chain']==binder_chain and a['group']=='protein_sidechain'}
    for position in sorted(mutable&target_positions):
        if 'CB' in residues[position] and sequence[position] not in 'AGP':
            add(position,'A',{'CB':residues[position]['CB'].coord.tolist()},'depolarize',{'kind':'same_backbone_alanine_truncation'})
    tick('ligand_and_depolarization')
    # Observed nonpolar sidechains from this parent supply cavity rotamers without
    # a ligand anchor or another project's scientific structure.
    templates=[]
    for source_position,residue in enumerate(residues):
        aa=sequence[source_position]
        if aa not in 'AFILMV' or 'CB' not in residue:
            continue
        templates.append((source_position,dict(aa=aa,backbone={a:residue[a].coord.tolist() for a in geometry.BACKBONE},sidechain=_sidechain(residue))))
    for source_position,unit in templates:
        if not exhausted:
            break
        for position in sorted(mutable):
            if position==source_position:
                continue
            placed=_placed_unit(unit,residues[position])
            stats['parent_rotamer_fits']+=1
            if placed is None:
                continue
            coords,details=placed
            add(position,unit['aa'],coords,'cavity',{'kind':'parent_observed_nonpolar_rotamer','source_position':source_position},details=details)
    tick('nonpolar_rotamers')
    # Parent-observed polar rotamers supply single partners for backbone and
    # second-layer protein targets, independently of a ligand CG anchor.
    target_atoms=[a for a in diagnosis['atoms'] if a['id'] in diagnosis['targets']]
    role_cache={}
    def useful_distance(position,aa,coords):
        if position in target_positions and position in mutable:
            return True
        if aa not in role_cache:
            template,roles=_residue_template(aa)
            role_cache[aa]={template.GetAtomWithIdx(i).GetPDBResidueInfo().GetName().strip():value
                for i,value in roles.items() if template.GetAtomWithIdx(i).GetPDBResidueInfo().GetResidueNumber()==2}
        for name,xyz in coords.items():
            roles=role_cache[aa].get(name,())
            for target in target_atoms:
                complementary=('donor' in roles and 'acceptor' in target['roles']) or ('acceptor' in roles and 'donor' in target['roles'])
                if complementary and np.linalg.norm(np.asarray(xyz)-target['coordinates'])<=3.5+1e-8:
                    return True
        return False
    for source_position,residue in enumerate(residues):
        aa=sequence[source_position]
        if aa not in 'CDENQHKRSTWY' or 'CB' not in residue:
            continue
        unit=dict(aa=aa,backbone={a:residue[a].coord.tolist() for a in geometry.BACKBONE},sidechain=_sidechain(residue))
        for position in sorted(mutable):
            if position==source_position:
                continue
            placed=_placed_unit(unit,residues[position])
            stats['parent_polar_rotamer_fits']+=1
            if placed is None:
                continue
            coords,details=placed
            if not useful_distance(position,aa,coords):
                stats['rejected_single_target_distance']+=1
                continue
            add(position,aa,coords,'repack' if aa==sequence[position] else 'partner',
                {'kind':'parent_observed_polar_rotamer','source_position':source_position},details=details)
    tick('polar_rotamers')
    pair_reports=[]
    if library_path is not None:
        fixed_coordinates={p:geometry._heavy(r) for p,r in enumerate(residues) if p not in mutable}
        def placement_filter(keys,pair,roles,rotation,translation):
            useful=False
            placed=[]
            positions=[k[1] for k in keys]
            for key,role in zip(keys,roles):
                unit=pair[role]
                coords={a:np.asarray(x)@rotation+translation for a,x in unit['sidechain'].items()}
                if key[1] not in mutable:
                    actual=fixed_coordinates[key[1]]
                    matched=geometry._fixed_fit(unit,coords,actual)
                    if matched is None or matched[0]>geometry.DEFAULTS['max_fixed_sidechain_rmsd']:
                        return False
                    coords=actual
                clash,_=environment.clashes(key[1],unit['aa'],coords,simultaneously_replaced=positions)
                if clash:
                    return False
                useful |= useful_distance(key[1],unit['aa'],coords)
                placed.append(coords)
            if not useful:
                return False
            for name,x in placed[0].items():
                for name2,y in placed[1].items():
                    if np.linalg.norm(x-y)<.75*(geometry.RADII[name[0]]+geometry.RADII[name2[0]]):
                        return False
            return True
        def clash_checker(unused_environment,keys,options,identities,deferred):
            positions=[key[1] for key in keys if key[0]==binder_chain]
            for key,option,aa in zip(keys,options,identities):
                if key[0]!=binder_chain:
                    return True
                clash,required=environment.clashes(key[1],aa,option['coords'],simultaneously_replaced=positions)
                if clash:
                    return True
                deferred.extend((binder_chain,p) for p in required)
            for (name,x) in options[0]['coords'].items():
                for name2,y in options[1]['coords'].items():
                    if np.linalg.norm(x-y)<.75*(geometry.RADII[name[0]]+geometry.RADII[name2[0]]):
                        return True
            return False
        # Fixed targets retain their exact sequence and sidechain; mutable targets
        # can repack/change with a second native partner. Include ligand targets
        # via the all-mutable domain after direct protein-target searches.
        specifications=[]
        for position in sorted(target_positions):
            specifications.append(dict(chain=binder_chain,position=position+1,sequence='mutable' if position in mutable else 'fixed',
                sidechain='template' if position in mutable else 'fixed',residue_type=None))
        if any(a['group'] in ('ligand','protein_backbone') and a['id'] in diagnosis['targets'] for a in diagnosis['atoms']):
            specifications.append(dict(chain=binder_chain,position=None,sequence='mutable',sidechain='template',residue_type=None))
        for first in specifications:
            if max_candidates is not None and generated>=max_candidates:
                exhausted=False
                break
            remaining=None if max_candidates is None else max_candidates-generated
            tick('pair_search_start_'+str(first['position']))
            pairs=pair_repair_options(structure_path=structure_path,binder_chain=binder_chain,binder_sequence=sequence,
                mutable_positions=sorted(mutable),library_path=library_path,
                sites=[first,dict(chain=binder_chain,position=None,sequence='mutable',sidechain='template',residue_type=None)],
                max_candidates=remaining,clash_checker=clash_checker,placement_filter=placement_filter,
                index_cache=index_cache,
                target_atoms=target_atoms,removal_targets=[(binder_chain,first['position']-1)] if first['position'] is not None and first['sequence']=='mutable' else ())
            tick('pair_search_finished_'+str(first['position']))
            exhausted &= pairs['search_exhausted']
            pair_reports.append(dict(first_site=dict(first),returned_options=len(pairs['options']),
                **{k:v for k,v in pairs.items() if k!='options'}))
            stats['pair_options_returned']+=len(pairs['options'])
            if progress is not None:
                count=pairs['statistics'].get('backbone_fits',0)
                progress(f"pair_source_{first['position']}: fitted={count}, options={len(pairs['options'])}",
                    time.monotonic()-start)
            for pair in pairs['options']:
                made=[]
                for side in pair['metadata']['placed_sidechains']:
                    position=side['position_zero_based']
                    if position not in mutable:
                        made.append(None)
                        continue
                    action='repack' if side['residue_type']==sequence[position] else 'pair_partner'
                    made.append(add(position,side['residue_type'],side['coordinates'],action,
                        {'kind':'natural_pair','library_index':pair['metadata']['library_index'],'library_sha256':pairs['library_sha256'],
                         'source':pair['metadata']['source']},details={'six_anchor_backbone_rmsd_A':pair['metadata']['backbone_rmsd_A']}))
                if all(made):
                    pending_pairs.append(tuple(node['node_id'] for node in made))
    # Obligations belong to particular polar atoms. Expand every required edge
    # to all compatible available rotamers, so one center can support several
    # ligand/protein partners instead of being tied to one disjoint source pair.
    demands={identity:set() for identity in nodes}
    polar_by_node={identity:{a['id']:a for a in node['geometry']['polar_atoms']} for identity,node in nodes.items()}
    parent_by_id={a['id']:a for a in diagnosis['atoms']}
    fixed_support={identity:set() for identity in nodes}
    for identity,node in nodes.items():
        own=polar_by_node[identity]
        if node['action']!='keep':
            demands[identity].update(record['atom_id'] for record in
                node['geometry'].get('fixed_environment_buried_obligations',()))
        for bond in node['geometry']['direct_hydrogen_bonds']:
            for endpoint,other in (('donor','acceptor'),('acceptor','donor')):
                if bond[endpoint] not in own:
                    continue
                partner=parent_by_id.get(bond[other])
                variable=partner is not None and partner['group']=='protein_sidechain' and partner['chain']==binder_chain and partner['position_one_based']-1 in mutable
                if variable:
                    demands[identity].add(bond[endpoint])
                else:
                    fixed_support[identity].add(bond[endpoint])
    for first,second in pending_pairs:
        contacts,_=geometric_hbonds(nodes[first]['geometry']['polar_atoms']+nodes[second]['geometry']['polar_atoms'])
        if not contacts:
            stats['pair_rejected_hydrogen_direction']+=1
        for bond in contacts:
            for identity in (first,second):
                for endpoint in ('donor','acceptor'):
                    atom_id=bond[endpoint]
                    if atom_id in polar_by_node[identity]:
                        demands[identity].add(atom_id)
                        if atom_id in environment.target_ids:
                            nodes[identity]['target_ids']=sorted(set(nodes[identity]['target_ids'])|{atom_id})
    atom_bank=[(identity,atom) for identity,atoms in polar_by_node.items() for atom in atoms.values()]
    polar_tree=cKDTree([atom['coordinates'] for _,atom in atom_bank]) if atom_bank else None
    for identity,node in nodes.items():
        if node['action']=='keep':
            continue
        for atom_id in sorted(demands[identity]-fixed_support[identity]):
            atom=polar_by_node[identity][atom_id]
            support=set()
            for index in polar_tree.query_ball_point(atom['coordinates'],3.5):
                other_id,other_atom=atom_bank[index]
                if nodes[other_id]['position']==node['position']:
                    continue
                contacts,_=geometric_hbonds([atom,other_atom])
                if contacts:
                    support.add(other_id)
            node['required_partner_sets'].append(sorted(support))
        if node['action'] in ('pair_partner','repack') and not node['target_ids'] and not node['required_partner_sets']:
            node['required_partner_sets'].append([])
    tick('partner_support_graph')
    stats['non_keep_nodes']=generated
    return dict(schema_version=1,nodes=list(nodes.values()),statistics=dict(stats),search_exhausted=bool(exhausted),
        pair_searches=pair_reports,wall_seconds=time.monotonic()-start,phase_times_cumulative_seconds=phases,
        parent_sha256=diagnosis['structure_sha256'],effective_mutable_positions=sorted(mutable),
        targets=diagnosis['targets']+['cavity:net_filling'],
        interpretation='target effects and obligations require final joint-preview atom diagnostics')

"""Atom-resolved pocket defects under a recorded chemical/geometry protocol.

Geometric unsatisfied polar atoms are proposal targets, not a Rosetta energy or
experimentally established BUN count. Hydrogen placement, protonation and the
membrane frame remain explicit evidence boundaries.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.ndimage import binary_propagation, label
from scipy.spatial import cKDTree

from astrolabe.mutators.pocket_chemistry import RADII, bound_chemistry, ccd_source


def _angle(first, vertex, last):
    x, y = np.asarray(first)-vertex, np.asarray(last)-vertex
    denominator = np.linalg.norm(x)*np.linalg.norm(y)
    if denominator <= 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(x, y)/denominator, -1., 1.))))


def atom_sasa(atoms, *, probe_radius=1.4, sphere_points=960):
    """Shrake-Rupley area in A², using all actual heavy atoms as occluders."""
    if probe_radius < 0 or sphere_points < 60:
        raise ValueError('SASA requires probe_radius >= 0 and sphere_points >= 60')
    coordinates = np.array([a['coordinates'] for a in atoms], float)
    radii = np.array([RADII[a['element'].upper()] for a in atoms])+probe_radius
    indices = np.arange(sphere_points)
    z = 1.-2.*(indices+.5)/sphere_points
    azimuth = indices*np.pi*(3.-np.sqrt(5.))
    sphere = np.column_stack((np.sqrt(1-z*z)*np.cos(azimuth), np.sqrt(1-z*z)*np.sin(azimuth), z))
    tree = cKDTree(coordinates)
    areas = []
    for index, (xyz, radius) in enumerate(zip(coordinates, radii)):
        neighbors = np.array([j for j in tree.query_ball_point(xyz, radius+radii.max()) if j != index], int)
        surface = xyz+radius*sphere
        exposed = np.ones(sphere_points, bool)
        for neighbor in neighbors:
            exposed &= np.sum((surface-coordinates[neighbor])**2, axis=1) >= radii[neighbor]**2
            if not exposed.any():
                break
        areas.append(float(exposed.mean()*4*np.pi*radius*radius))
    return np.asarray(areas)


def geometric_hbonds(atoms, *, max_da_distance=3.5, max_ha_distance=2.6,
                     min_dha_angle=120., min_acceptor_angle=90.):
    """Return directional contacts and distance-only candidates separately."""
    donors = [a for a in atoms if 'donor' in a['roles']]
    acceptors = [a for a in atoms if 'acceptor' in a['roles']]
    if not acceptors:
        return [], []
    tree = cKDTree([a['coordinates'] for a in acceptors])
    contacts, potential = [], []
    for donor in donors:
        d = np.array(donor['coordinates'])
        for index in tree.query_ball_point(d, max_da_distance):
            acceptor = acceptors[index]
            # Exclude atoms separated by <=3 covalent bonds. Same-residue
            # sidechain/backbone contacts beyond that range remain eligible.
            if donor['id'] == acceptor['id'] or acceptor['id'] in donor.get('excluded_partner_ids',()) or donor['id'] in acceptor.get('excluded_partner_ids',()):
                continue
            a = np.array(acceptor['coordinates'])
            geometry = dict(donor=donor['id'], acceptor=acceptor['id'], distance_A=float(np.linalg.norm(d-a)))
            potential.append(dict(geometry))
            valid = []
            for hydrogen in donor['hydrogens']:
                h = np.array(hydrogen)
                angle = _angle(d, h, a)
                ha = float(np.linalg.norm(h-a))
                acceptor_angles = [_angle(n, a, h) for n in acceptor['heavy_neighbors']]
                if ha <= max_ha_distance and angle >= min_dha_angle and all(x >= min_acceptor_angle for x in acceptor_angles):
                    valid.append((angle, ha, min(acceptor_angles, default=180.)))
            if valid:
                angle, ha, aa = max(valid)
                geometry.update(dha_angle_degrees=angle, ha_distance_A=ha, acceptor_angle_degrees=aa,
                    evidence='directional_geometry_under_declared_protonation_and_ideal_H')
                contacts.append(geometry)
    return contacts, potential


def _boundary_connection_classes(grid, points, mask, membrane):
    """Local free-space reachability from water and membrane boundary seeds."""
    boundary=np.zeros(grid.shape,dtype=bool)
    boundary[[0,-1],:,:]=True
    boundary[:,[0,-1],:]=True
    boundary[:,:,[0,-1]]=True
    reachable=binary_propagation(boundary&grid,mask=grid)
    classes=np.where(reachable.ravel()[mask],'open_environment_unknown','enclosed').astype('U32')
    if membrane is None:
        return classes,reachable
    normal=np.asarray(membrane['normal'],dtype=float)
    origin=np.asarray(membrane['origin'],dtype=float)
    half_width=float(membrane['half_width_A'])
    if (normal.shape!=(3,) or origin.shape!=(3,) or not np.isfinite(normal).all()
            or not np.isfinite(origin).all() or np.linalg.norm(normal)<=0 or not np.isfinite(half_width) or not half_width>0):
        raise ValueError('membrane requires finite origin, nonzero normal and positive half_width_A')
    normal=normal/np.linalg.norm(normal)
    membrane_depth=(np.abs((points-origin)@normal)<=half_width).reshape(grid.shape)
    from_membrane=binary_propagation(boundary&grid&membrane_depth,mask=grid).ravel()[mask]
    from_water=binary_propagation(boundary&grid&~membrane_depth,mask=grid).ravel()[mask]
    classes[from_membrane&~from_water]='open_membrane_boundary_only'
    classes[from_water&~from_membrane]='open_water_boundary_only'
    classes[from_membrane&from_water]='open_both_boundaries'
    return classes,reachable


def pocket_voids(atoms, *, spacing=.6, shell=6., probe_radius=1.2, membrane=None):
    """Probe-center voxel volume; solvent/membrane labels require a declared plane.

    The finite ligand-centered box is a local domain. Boundary-connected space
    is open in that domain; no claim of a bulk solvent path outside it is made.
    """
    if not (0.25 <= spacing <= 2. and 2 <= shell <= 12 and 0 <= probe_radius <= 2.):
        raise ValueError('Unsupported voxel protocol: spacing [.25,2], shell [2,12], probe [0,2] A')
    coordinates = np.array([a['coordinates'] for a in atoms])
    ligand = np.array([a['coordinates'] for a in atoms if a['group'] == 'ligand'])
    radii = np.array([RADII[a['element'].upper()] for a in atoms])+probe_radius
    lower, upper = ligand.min(0)-shell, ligand.max(0)+shell
    axes = [np.arange(a, b+spacing*.5, spacing) for a,b in zip(lower,upper)]
    shape = tuple(map(len, axes))
    if np.prod(shape) > 2_000_000:
        raise ValueError('Pocket voxel domain exceeds 2,000,000 cells; increase spacing explicitly')
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    tree = cKDTree(coordinates)
    free = np.ones(len(points), bool)
    for start in range(0, len(points), 4096):
        batch = points[start:start+4096]
        nearby = tree.query_ball_point(batch, radii.max())
        free[start:start+len(batch)] = [not neighbors or np.all(np.sum((coordinates[neighbors]-point)**2, axis=1) >= radii[neighbors]**2) for point,neighbors in zip(batch,nearby)]
    grid = free.reshape(shape)
    pocket = cKDTree(ligand).query(points)[0] <= shell
    mask = free & pocket
    selected = points[mask]
    classes,reachable=_boundary_connection_classes(grid,points,mask,membrane)
    counts = Counter(classes.tolist())
    enclosed_labels, ncomponents = label(grid & ~reachable)
    component_sizes = np.bincount(enclosed_labels.ravel(),minlength=ncomponents+1)[1:]
    pocket_sizes=np.bincount(enclosed_labels.ravel()[mask],minlength=ncomponents+1)[1:]
    components=[]
    for index in np.flatnonzero(pocket_sizes):
        voxel_ids=np.flatnonzero(mask&(enclosed_labels.ravel()==index+1))
        components.append(dict(component_id=int(index+1),pocket_voxel_count=int(pocket_sizes[index]),
            pocket_volume_A3=float(pocket_sizes[index]*spacing**3),
            centroid_A=points[voxel_ids].mean(axis=0).tolist(),voxel_ids=voxel_ids.tolist(),
            local_domain_voxel_count=int(component_sizes[index])))
    return dict(definition='unoccupied probe-center volume within ligand shell, local boundary connectivity',
        spacing_A=spacing, probe_radius_A=probe_radius, shell_A=shell, grid_shape=shape, grid_origin_A=lower.tolist(),
        voxel_count=int(mask.sum()), volume_A3=float(mask.sum()*spacing**3),
        class_counts=dict(counts), class_volumes_A3={k:float(v*spacing**3) for k,v in counts.items()},
        enclosed_components=len(components), enclosed_component_volumes_A3=[c['pocket_volume_A3'] for c in components],
        enclosed_component_details=components,
        local_domain_enclosed_components=int(ncomponents),
        local_domain_enclosed_component_volumes_A3=(component_sizes*spacing**3).tolist(),
        membrane=membrane, environment_unresolved=membrane is None,
        coordinates=selected, classes=classes)


def diagnose_pocket(*, structure_path, ligand_selection, ligand_ccd, covalent_bonds=(),
                    buried_sasa_A2=.5, pocket_distance_A=8., sphere_points=960,
                    voxel_spacing_A=.6, void_probe_radius_A=1.2, membrane=None, progress=None):
    start = time.monotonic()
    phase_times = {}
    def completed(stage):
        phase_times[stage] = time.monotonic()-start
        if progress is not None:
            progress(stage, phase_times[stage])
    completed('start')
    atoms, molecule, chemistry = bound_chemistry(structure_path, ligand_selection, ligand_ccd, covalent_bonds)
    if buried_sasa_A2 < 0 or pocket_distance_A <= 0:
        raise ValueError('buried_sasa_A2 >= 0 and pocket_distance_A > 0 required')
    completed('chemistry')
    areas = atom_sasa(atoms, sphere_points=sphere_points)
    completed('sasa')
    contacts, potential = geometric_hbonds(atoms)
    completed('hydrogen_bonds')
    partners = {a['id']:[] for a in atoms}
    nearby = {a['id']:[] for a in atoms}
    for records, destination in ((contacts,partners),(potential,nearby)):
        for contact in records:
            for endpoint, other in (('donor','acceptor'),('acceptor','donor')):
                destination[contact[endpoint]].append(dict(partner=contact[other], role=endpoint, **contact))
    ligand = np.array([a['coordinates'] for a in atoms if a['group']=='ligand'])
    distances = cKDTree(ligand).query([a['coordinates'] for a in atoms])[0]
    polar_atoms = []
    for atom, area, distance in zip(atoms, areas, distances):
        if not atom['roles']:
            continue
        buried = area <= buried_sasa_A2
        satisfied = bool(partners[atom['id']])
        atom.update(sasa_A2=float(area), buried=bool(buried), pocket=bool(distance<=pocket_distance_A),
            ligand_distance_A=float(distance), partners=partners[atom['id']],
            distance_only_candidates=nearby[atom['id']], geometric_bun=bool(buried and not satisfied),
            unmet_reason=('not_buried' if not buried else 'satisfied_directional_geometry' if satisfied else
                          'no_complementary_atom_within_distance' if not nearby[atom['id']] else
                          'distance_candidates_fail_hydrogen_or_acceptor_direction'))
        polar_atoms.append(atom)
    voids = pocket_voids(atoms, spacing=voxel_spacing_A, probe_radius=void_probe_radius_A, membrane=membrane)
    completed('cavity_voxels')
    targets = [a for a in polar_atoms if a['geometric_bun'] and a['pocket']]
    ccd_text, ccd_name = ccd_source(ligand_ccd)
    source_hashes = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('pocket_targets.py','pocket_chemistry.py')}
    report = dict(schema_version=1, diagnostic_source_sha256=source_hashes, structure=str(Path(structure_path).resolve()),
        structure_sha256=hashlib.sha256(Path(structure_path).read_bytes()).hexdigest(),
        ligand_ccd=ccd_name, ligand_ccd_sha256=hashlib.sha256(ccd_text.encode()).hexdigest(),
        ligand_selection=list(ligand_selection), chemistry=chemistry,
        protocol=dict(burial='bound_complex_heavy_atom_Shrake_Rupley_SASA', buried_sasa_A2=buried_sasa_A2,
            sasa_probe_radius_A=1.4, sphere_points=sphere_points, pocket_distance_A=pocket_distance_A,
            excluded_covalent_bond_distance=3, max_da_distance_A=3.5, max_ha_distance_A=2.6, min_dha_angle_degrees=120., min_acceptor_angle_degrees=90.,
            interpretation='geometric BUN under declared chemistry; not energy or experimental validation'),
        atoms=polar_atoms, hydrogen_bonds=contacts,
        targets=[a['id'] for a in targets],
        counts=dict(all_heavy_atoms=len(atoms), polar_atoms=len(polar_atoms),
            whole_complex_geometric_buns=sum(a['geometric_bun'] for a in polar_atoms),
            pocket_geometric_buns=len(targets), pocket_buns_by_group=dict(Counter(a['group'] for a in targets)),
            unresolved_chemical_target_count=sum(bool(a['chemical_uncertainty']) for a in targets)),
        cavities=voids, wall_seconds=time.monotonic()-start, phase_times_cumulative_seconds=phase_times,
        runtime=dict(python=platform.python_version(), rdkit=__import__('rdkit').__version__))
    return report


def write_diagnosis(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    voxels = output.with_suffix('.voxels.npz')
    cavities = dict(report['cavities'])
    np.savez_compressed(voxels, coordinates=cavities.pop('coordinates'), classes=cavities.pop('classes'))
    cavities['voxel_artifact'] = str(voxels.resolve())
    serializable = dict(report, cavities=cavities)
    output.write_text(json.dumps(serializable, indent=2)+'\n')
    fields = ('id','chain','residue_number','insertion_code','residue_name','position_one_based','atom_name','group',
              'roles','formal_charge','sasa_A2','buried','pocket','ligand_distance_A','geometric_bun','unmet_reason',
              'chemical_uncertainty','partners','distance_only_candidates')
    with output.with_suffix('.tsv').open('w') as stream:
        writer = csv.DictWriter(stream, delimiter='\t', fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for atom in report['atoms']:
            writer.writerow({k:json.dumps(atom[k],ensure_ascii=False) if isinstance(atom.get(k),(list,dict)) else atom.get(k) for k in fields})
    return serializable


def compare_diagnoses(parent, candidate):
    """Separate target repair, chemical replacement and newly buried polar atoms."""
    old = {a['id']:a for a in parent['atoms']}
    new = {a['id']:a for a in candidate['atoms']}
    def retained_identity(key, atom):
        other=new.get(key)
        if other is None or other['roles']!=atom['roles']:
            return False
        if atom.get('group')=='protein_backbone' and other.get('group')=='protein_backbone':
            return atom.get('element')==other.get('element')
        return other['residue_name']==atom['residue_name']
    removed = sorted(k for k,a in old.items() if not retained_identity(k,a))
    removed_set=set(removed)
    repaired = sorted(k for k in parent['targets'] if k in new and k not in removed_set and not new[k]['geometric_bun'])
    original_contacts = {(b['donor'], b['acceptor']) for b in parent['hydrogen_bonds']}
    new_contacts = {(b['donor'], b['acceptor']) for b in candidate['hydrogen_bonds']}
    replaced_contacts={edge for edge in original_contacts&new_contacts if removed_set.intersection(edge)}
    new_buns=sorted(k for k,a in new.items() if a['geometric_bun'] and
        (k not in old or not old[k]['geometric_bun'] or k in removed_set))
    def same_value(first,second):
        # Reports loaded from JSON turn tuples into lists; compare data semantics.
        return json.dumps(first,sort_keys=True,separators=(',',':'))==json.dumps(second,sort_keys=True,separators=(',',':'))
    parent_frame=parent['cavities'].get('membrane')
    candidate_frame=candidate['cavities'].get('membrane')
    def frame_coordinates(frame):
        return None if frame is None else {k:frame.get(k) for k in ('origin','normal','half_width_A')}
    def frame_method(frame):
        if frame is None or not all(frame.get(k) is not None for k in ('reference_sha256','protocol','half_width_A')):
            return None
        return {k:frame.get(k) for k in ('reference_sha256','protocol','half_width_A','reference_chain',
            'coordinate_convention','range_definition')}
    frame_unchanged=same_value(frame_coordinates(parent_frame),frame_coordinates(candidate_frame))
    old_method,new_method=frame_method(parent_frame),frame_method(candidate_frame)
    membrane_protocol=(same_value(old_method,new_method) if old_method is not None and new_method is not None
                       else frame_unchanged)
    cavity_keys=('spacing_A','probe_radius_A','shell_A')
    checks=dict(
        membrane_protocol_unchanged=membrane_protocol,
        polar_protocol_unchanged=parent['protocol']==candidate['protocol'],
        cavity_protocol_unchanged=all(same_value(parent['cavities'].get(k),candidate['cavities'].get(k)) for k in cavity_keys),
        ligand_ccd_unchanged=parent.get('ligand_ccd_sha256')==candidate.get('ligand_ccd_sha256'),
        chemical_assignment_unchanged=all(same_value(parent.get('chemistry',{}).get(k),candidate.get('chemistry',{}).get(k))
            for k in ('protein_protonation','ligand_protonation','covalent_bonds')))
    grid_unchanged=all(same_value(parent['cavities'].get(k),candidate['cavities'].get(k))
        for k in ('grid_origin_A','grid_shape','spacing_A','shell_A','probe_radius_A'))
    return dict(repaired_original_targets=repaired, removed_polar_atoms=removed,
        removed_original_targets=sorted(removed_set&set(parent['targets'])),
        new_geometric_buns=new_buns,
        new_pocket_geometric_buns=sorted(set(new_buns)&set(candidate['targets'])),
        lost_old_hydrogen_bonds=sorted((original_contacts-new_contacts)|replaced_contacts),
        lost_geometric_hydrogen_bonds=sorted(original_contacts-new_contacts),
        retained_geometry_replaced_chemical_contacts=sorted(replaced_contacts),
        gained_hydrogen_bonds=sorted((new_contacts-original_contacts)|replaced_contacts),
        cavity_volume_change_A3=candidate['cavities']['volume_A3']-parent['cavities']['volume_A3'],
        protocol_unchanged=all(checks.values()),comparison_checks=checks,cavity_grid_unchanged=grid_unchanged,
        membrane_frame_unchanged=frame_unchanged,
        membrane_frame_source_binding=dict(
            parent=None if parent_frame is None or 'source_sha256' not in parent_frame else parent_frame['source_sha256']==parent.get('structure_sha256'),
            candidate=None if candidate_frame is None or 'source_sha256' not in candidate_frame else candidate_frame['source_sha256']==candidate.get('structure_sha256')),
        chemistry_interpretation=parent['protocol']['interpretation'])

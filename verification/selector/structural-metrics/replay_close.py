"""Replay registered structural Losses on the archived 9TP coordinates and small symmetry controls."""
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import traceback

from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
import numpy as np
from omegaconf import OmegaConf
import pyrosetta

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.scores import Scores
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.base import LossEngine
from astrolabe.config.startup_dependencies import dalphaball_init_options
from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

mode, repository, output, group = sys.argv[1:]
repository, output = Path(repository), Path(output)
output.mkdir(parents=True, exist_ok=True)
candidate = mode == 'candidate'


def retained_path(relative):
    archive = os.environ.get('ASTROLABE_STRUCTURE_REPLAY_ARCHIVE')
    if not archive:
        raise ValueError('Set ASTROLABE_STRUCTURE_REPLAY_ARCHIVE to the retained structural-metric fixture directory')
    return Path(archive) / relative


def report(**fields):
    print('RECEIPT ' + json.dumps(fields, default=str), flush=True)


def selection(expression, source='evaluation'):
    return dict(source=source, identity='complex', expression=expression)


def chain(chains, region=None):
    indices = repr(region) if region else ''
    label = repr(chains)
    return selection(f'positions({indices}{", " if region else ""}chain={label})')


def fixed(region):
    return {key: value for key, value in region.items() if key != 'source'}


def configured(file, alias, overrides=None):
    configuration = OmegaConf.load(repository / 'config' / (file + '.yaml'))
    if overrides:
        configuration.loss.loss_terms[alias] = OmegaConf.merge(
            configuration.loss.loss_terms[alias], OmegaConf.create(overrides),
        )
    term = OmegaConf.to_container(configuration.loss.loss_terms[alias], resolve=True)
    return term


def options_for(kind, options):
    if isinstance(kind, Mapping):
        return {**kind, **options}
    return {'_type': kind, **options}


def run(data, terms, objective=None, threshold=None, gate=None, early=None, expressions=None):
    random.seed(17)
    pyrosetta.rosetta.numeric.random.rg().set_seed(17)
    engine = LossEngine({'loss_terms': terms, 'expression_terms': expressions or {}})
    objective = objective or next(iter(terms))
    engine.setup(objective, early, threshold, acceptance_gate=gate)
    value, scores = engine.compute_loss(data, {})
    return dict(value=float(value), threshold=engine.is_soft_accepted(scores), gate=engine.passes_acceptance_gate(scores),
                python_rng_next=random.random(),
                early=engine.is_early_stopping(scores), terms={alias: scores.get(alias) for alias in terms})


def attempt(call):
    try:
        return {'status': 'scored', **call()}
    except Exception as error:
        return {'status': 'rejected', 'type': type(error).__name__, 'message': str(error),
                'location': traceback.extract_tb(error.__traceback__)[-1].name}


def measurement(name, data, options=None, whole=None, roi=None, negative=None, yaml=None, label=None):
    term = configured(*yaml, overrides=options) if yaml else options_for(name, options or {})
    scenarios = {'legacy': term}
    if candidate:
        for case, overrides in [('whole', whole), ('roi', roi), ('negative', negative)]:
            if overrides is not None:
                settings = {**term, **overrides}
                scenarios[case] = {key: value for key, value in settings.items() if value is not None}
    rows = {case: attempt(lambda current=current: run(data, {'metric': current}))
            for case, current in scenarios.items()}
    report(group=group, kind=term['_type'], label=label, yaml=yaml, options=scenarios, outcomes=rows)


def stage(file, stage_name, data, aliases, overrides=None, inputs=None):
    cfg = OmegaConf.load(repository / 'config' / (file + '.yaml'))
    if inputs:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(inputs))
    terms = {alias: OmegaConf.to_container(cfg.loss.loss_terms[alias], resolve=True) for alias in aliases}
    stage_cfg = cfg.stages[stage_name]
    args = dict(objective=stage_cfg.weighted_score_expression, threshold=stage_cfg.get('acceptance_threshold'),
                gate=stage_cfg.get('acceptance_gate'),
                early=stage_cfg.get('early_stopping'), expressions=OmegaConf.to_container(cfg.loss.expression_terms)
                if cfg.loss.get('expression_terms') is not None else {})
    rows = {'legacy': attempt(lambda: run(data, terms, **args))}
    if candidate and overrides:
        for case, updates in overrides.items():
            changed = {alias: {**term, **updates.get(alias, {})} for alias, term in terms.items()}
            rows[case] = attempt(lambda: run(data, changed, **args))
    report(group=group, stage=stage_name, yaml=file, options=terms, settings=args, outcomes=rows)


class Only(Select):
    def __init__(self, chain_ids):
        self.chain_ids = set(chain_ids)

    def accept_chain(self, chain_entry):
        return chain_entry.id in self.chain_ids

    def accept_residue(self, residue):
        return is_aa(residue) or residue.resname == '9TP'


def pdb_copy(structure, path, chain_ids):
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(path), Only(chain_ids))
    return path


def score(path, name, *, pose=False):
    data = Scores([name], {name: [0.8]}, {name: path}, ptm={name: [0.75]}, iptm={name: [0.7]})
    if pose:
        data.complex_poses = ComplexPoses({name: pyrosetta.pose_from_file(str(path))})
    return data


def ring(path, family, order, repeat=False, base=None):
    rows = []
    if base is None:
        base = np.array([(5.5, 0.2, 2.6), (6.8, 1.4, 4.0), (6.4, 3.3, 3.2), (5.2, 2.4, 5.3)])
    for index in range(order * (2 if family == 'D' else 1)):
        phase = 2 * math.pi * (index % order) / order
        rot = np.array([(math.cos(phase), -math.sin(phase), 0), (math.sin(phase), math.cos(phase), 0), (0, 0, 1)])
        for position, point in enumerate(base, 1):
            auth = index * len(base) + position if repeat else position
            letter = 'A' if repeat else chr(65 + index)
            for atom, delta in [('N', (-0.6, 0.1, 0.1)), ('CA', (0, 0, 0)), ('C', (0.5, 0.2, 0)), ('O', (0.55, 0.4, 0.1)), ('CB', (-0.1, -0.4, 0.7))]:
                xyz = point + delta
                if index >= order:
                    xyz = xyz * (1, -1, -1)
                x, y, z = (rot @ xyz) + (0.10 * (index == 1 and position == 4), 0, 0.10 * (index == 1))
                rows.append(f'ATOM  {len(rows)+1:5d} {atom:>4s} ALA {letter}{auth:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {atom[0]:>2s}')
        if not repeat:
            rows.append('TER')
    path.write_text('\n'.join([*rows, 'END', '']))
    return path


def install_protomers(path, name, aliases=None):
    global_config.update_const('segments', {})
    global_config.update_const('segment_manager', SegmentManager())
    parser = PDBParser(QUIET=True)
    model = parser.get_structure('case', str(path))[0]
    values = {}
    lengths = {}
    for source, protomer in zip(model, name, strict=True):
        if protomer in values:
            continue
        sequence = ''.join(seq1(residue.resname) for residue in source if is_aa(residue))
        if sequence:
            values[protomer] = Protomer(protomer, (aliases or {}).get(protomer, sequence), 'protein')
            lengths[protomer] = len(sequence)
        else:
            values[protomer] = Protomer(protomer, '9TP', 'ccd')
    global_config.update_const('protomers', values)
    return values, lengths


archive = repository / 'examples/input/9TP_cid.cif'
structure = MMCIFParser(QUIET=True).get_structure('archive', archive)
full = pdb_copy(structure, output / '9tp.pdb', 'ABC')
ppi = pdb_copy(structure, output / 'ppi.pdb', 'AB')
ligand = pdb_copy(structure, output / 'ligand.pdb', 'C')
for key, val in dict(out_dir=output, segments={}, segment_manager=SegmentManager(), named_files={},
                     protomers={}, raw_model_results_dir=output, ananas_path='/usr/local/bin/AnAnaS',
                     dssp_path=shutil.which('mkdssp') or shutil.which('dssp'),
                     usalign_path='/xcf26/zpzeng/.local/bin/USalign',
                     allow_mmcif_pdb_fallback=False, cyclization=None,
                     binding_site={'AB': {'binder': 'A:10-11', 'target': 'B:10-11'}},
                     dynamic_binding_site={'AB': {'binder': 'A:10-11', 'target': 'B:10-11'}}).items():
    global_config.init_const(key, val)
global_config.set_variable('step', 1)
ensure_pyrosetta_initialized(pyrosetta, dalphaball_init_options('-mute all -constant_seed -jran 17'))
report(environment=dict(pyrosetta=pyrosetta.version(), dssp=global_config.dssp_path, repository=str(repository)))
all_protein = selection('positions()')
wrong_source = selection('positions()', source='sample')
empty = selection('False')
A, B = chain('A'), chain('B')
Aroi, Broi = chain('A', '15-65'), chain('B', '15-65')
ABroi = chain(['A', 'B'], '15-65')
C = selection('ligand_atoms(chain="C")')
Croise = selection('ligand_atoms(chain="C", names=["C1", "C2", "C3"])')

if group == 'community':
    protomers, lengths = install_protomers(ppi, 'AB')
    data = score(ppi, 'AB', pose=True)
    for kind in ('single_chain_rog', 'single_chain_ca_rog'):
        measurement(kind, data, options={'included_protomers': 'A'}, whole={'included_protomers': None, 'selector': A}, roi={'included_protomers': None, 'selector': Aroi}, negative={'included_protomers': None, 'selector': empty})
    for kind in ('secondary_structure_fraction', 'longest_secondary_structure_run_fraction'):
        measurement(kind, data, options={'included_protomers': 'A', 'sse_type': 'H'}, whole={'included_protomers': None, 'selector': A}, roi={'included_protomers': None, 'selector': chain('A', '15-29,40-65')}, negative={'sse_type': 'X'})
    measurement('min_dssp_fractions', data, options={'EHL_fractions': '0.2,0.1,0.5'}, whole={'selector': all_protein}, roi={'selector': ABroi}, negative={'selector': wrong_source})
    for kind in ('binder_target_min_dist', 'contact_molecular_surface', 'contact_molecular_surface_norm', 'protomer_shape_complementarity', 'interface_buried_unsatisfied_hbonds', 'interface_holes', 'short_range_interface_pair_energy', 'interface_hbond_count', 'interface_polar_satisfaction', 'interface_shape_complementarity'):
        if kind == 'binder_target_min_dist':
            settings, clear = {'binder_chain': 'A', 'target_chains': 'B'}, {'binder_chain': None, 'target_chains': None}
        elif kind in {'contact_molecular_surface', 'contact_molecular_surface_norm', 'protomer_shape_complementarity', 'interface_buried_unsatisfied_hbonds', 'interface_holes'}:
            settings = {'protomer_a': 'A', 'protomer_b': 'B'}
            clear = {'protomer_a': None, 'protomer_b': None} if kind in {'contact_molecular_surface', 'contact_molecular_surface_norm', 'protomer_shape_complementarity'} else {}
        else:
            settings, clear = {'binder_chains': ['A'], 'target_chains': ['B']}, {}
        legacy_yaml = {
            'protomer_shape_complementarity': ('binder_interface_beam', 'interface_sc'),
            'interface_buried_unsatisfied_hbonds': ('binder_interface_beam', 'interface_buns'),
            'interface_holes': ('binder_interface_beam', 'interface_holes'),
        }.get(kind)
        left_roi, right_roi = (chain('A', '1-2'), chain('B', '1-2')) if kind == 'interface_buried_unsatisfied_hbonds' else (Aroi, Broi)
        measurement(kind, data, options=settings, yaml=legacy_yaml, whole={**clear, 'left': A, 'right': B}, roi={**clear, 'left': left_roi, 'right': right_roi}, negative={**clear, 'left': B, 'right': B})
    bindcraft = ('interface_sc', 'interface_dg', 'interface_dSASA', 'interface_hbonds', 'interface_unsat', 'binder_energy', 'surface_hydrophobicity')
    for alias in bindcraft:
        left_roi = B if alias in {'binder_energy', 'surface_hydrophobicity'} else Broi
        measurement(None, data, yaml=('benchmark_binder_omni_optimize_refine', alias), whole={'left': B, 'right': A}, roi={'left': left_roi, 'right': Aroi}, negative={'left': A, 'right': B})
    measurement('physical_interface_score', data, options={'chain_a': 'A', 'chain_b': 'B', 'baseline_sc': 0.5, 'baseline_dg': 0, 'sc_scale': 0.5, 'dg_scale': 10}, whole={'left': A, 'right': B}, roi={'left': Aroi, 'right': Broi}, negative={'left': B, 'right': B})
    for kind in ('hotspot_dsasa', 'hotspot_buried_ratio'):
        config = ('benchmark_multidomain_binder_v1', 'hotspot_target_global') if kind == 'hotspot_dsasa' else None
        measurement(kind, data, options={'select_expression': 'A_1'}, yaml=config, whole={'select_expression': None, 'selector': A},
                    roi={'select_expression': None, 'selector': Aroi},
                    negative={'select_expression': None, 'selector': wrong_source})
    for kind in ('binding_site_allowed_min_dist', 'dynamic_binding_site_allowed_min_dist', 'binding_site_framework_min_dist'):
        yaml = ('benchmark_multidomain_binder_v1', kind) if kind == 'binding_site_allowed_min_dist' else None
        subset = chain('A', '15-40') if kind.endswith('framework_min_dist') else chain('A', '10')
        measurement(kind, data, yaml=yaml, whole={'left': A, 'right': B},
                    roi={'left': subset, 'right': chain('B', '11')}, negative={'left': A, 'right': A})
    global_config.update_const('dynamic_binding_site', {'AB': {'binder': 'A:24-25', 'target': 'B:32-33'}})
    measurement('dynamic_binding_site_allowed_min_dist', data, label='changed dynamic residues',
                whole={'left': A, 'right': B}, roi={'left': chain('A', '25'), 'right': chain('B', '33')})
    global_config.update_const('dynamic_binding_site', None)
    measurement('dynamic_binding_site_allowed_min_dist', data, {'missing_value': 99.0},
                label='missing dynamic evidence', whole={'left': A, 'right': B})
    moved = PDBParser(QUIET=True).get_structure('moved', ppi)
    moved[0]['A'][(' ', 43, ' ')]['CA'].coord += np.array([0.0, 0.5, 0.0])
    moved_path = pdb_copy(moved, output / 'moved.pdb', 'AB')
    moved_scores = score(moved_path, 'AB')
    for kind in ('interface_backbone_rmsd', 'interface_motif_rmsd', 'interface_motif_rmsd_norm'):
        both = kind == 'interface_backbone_rmsd'
        opts = {'reference_complex': str(ppi), 'binder_chain': 'A'}
        opts.update({'target_chain': 'B'} if both else {'reference_target_chains': ['B']})
        measurement(kind, moved_scores, opts, whole={'selector': all_protein if both else A},
                    roi={'selector': ABroi if both else Aroi}, negative={'selector': B})
    measurement('tmscore', moved_scores, {'template_files': [str(ppi)], 'query_chain': 'A', 'reference_chain': 'A'},
                whole={'query_chain': None, 'reference_chain': None, 'query_selector': A, 'reference_selector': fixed(A)},
                roi={'query_chain': None, 'reference_chain': None, 'query_selector': Aroi, 'reference_selector': fixed(Aroi)},
                negative={'template_files': [str(output / 'missing-template.pdb')]})
    import gemmi

    two_names = gemmi.read_structure(str(ppi))
    two_names.setup_entities()
    for c, author in zip(two_names[0], ('X', 'Y'), strict=True):
        native_label = c.name
        c.name = author
        for residue in c:
            residue.subchain = native_label
    renamed = output / 'different-author-and-label.cif'
    two_names.make_mmcif_document().write_file(str(renamed))
    measurement('short_range_interface_pair_energy', score(renamed, 'AB'),
                {'binder_chains': ['A'], 'target_chains': ['B']}, label='mmCIF author X/Y, native label A/B',
                whole={'left': chain('X'), 'right': chain('Y')},
                roi={'left': chain('X', '15-65'), 'right': chain('Y', '15-65')},
                negative={'left': A, 'right': B})

if group == 'ligand':
    protomers, lengths = install_protomers(full, 'ABC')
    data = score(full, 'ABC', pose=True)
    for kind, alias in [('ligand_delta_sasa_fraction', 'ligand_burial'), ('ligand_protein_hbond', 'hbonds'), ('ligand_local_holes', 'holes')]:
        choices = ({'left': C, 'right': all_protein}, {'left': Croise, 'right': ABroi}, {'left': A, 'right': B}) if kind == 'ligand_protein_hbond' else ({'selector': C}, {'selector': Croise}, {'selector': A})
        measurement(kind, data, yaml=('benchmark_ligand_v1_refine', alias), whole=choices[0], roi=choices[1], negative=choices[2])
    measurement('ligand_delta_sasa_fraction', data, label='known and unknown ligand atom in one Selector',
                negative={'selector': selection('ligand_atoms(chain="C", names=["C1", "UNKNOWN"])')})
    measurement('ligand_buried_unsat_hbonds', data, whole={'selector': selection('positions() | ligand_atoms(chain="C")')}, roi={'selector': ABroi}, negative={'selector': Croise})
    measurement('ligand_shape_complementarity', data, whole={'selector': C}, roi={'selector': Croise}, negative={'selector': A})
    for kind in ('chain_buried_fraction', 'buried_fraction_allala', 'buried_contribution_diff', 'chain_holes_diff'):
        measurement(kind, data, options={'buried_protomer': 'A'}, whole={'selector': A}, roi={'selector': Aroi}, negative={'selector': B})
    for kind in ('ligand_protein_interface_occupancy', 'ligand_protein_interface_cb_alpha_shape_occupancy', 'ligand_protein_interface_ca90'):
        measurement(kind, data, options={'interface_chains': ['A', 'B']}, whole={'selector': all_protein}, roi={'selector': ABroi}, negative={'selector': empty})
    for kind in ('ligand_aligned_reference_pocket_box_occupancy', 'ligand_aligned_reference_pocket_cb_alpha_shape_occupancy'):
        measurement(kind, data, options={'reference_structure_path': str(ppi), 'reference_structure_chain': 'A', 'current_structure_chain': 'A', 'reference_pocket_positions': list(range(15, 66))}, whole={'selector': A}, roi={'selector': chain('A', '30-50')}, negative={'selector': B})
    measurement('ligand_aligned_reference_pose_distance', data, options={'reference_structure_path': str(ppi), 'reference_ligand_path': str(ligand), 'reference_structure_chain': 'A', 'current_structure_chain': 'A'})
    measurement('com_distance', data, {'buried_protomer': 'C'},
                whole={'left': C, 'right': all_protein}, roi={'left': C, 'right': ABroi},
                negative={'left': Croise, 'right': all_protein})
    stage('benchmark_ligand_v1_refine', 'default', data, ['ligand_burial', 'holes'], {'whole': {'ligand_burial': {'selector': C}, 'holes': {'selector': C}}})

if group == 'symmetry':
    for family in ('C', 'D'):
        name = 'AAA' if family == 'C' else 'AAAAAA'
        path = ring(output / f'{family}3.pdb', family, 3)
        install_protomers(path, name)
        data = score(path, name)
        roi = selection('positions("1-3")')
        wrong = selection('positions("1-3", chain="A") | positions("2-4", chain=' + repr([chr(66+i) for i in range(len(name)-1)]) + ')')
        names = ['point_group_orbit_rmsd_raw', 'point_group_orbit_rmsd_ratio', 'point_group_rotation_raw', 'point_group_symmetry_norm', 'ananas_rmsd_raw', 'ananas_rmsd_norm']
        if family == 'D':
            names.extend(['dihedral_ring_sep_cv_raw', 'dihedral_pair_sep_cv_raw', *[f'dihedral_pair_{metric}_{form}' for metric in ('contact_count', 'contact_fraction', 'min_distance') for form in ('raw', 'norm')]])
        for kind in names:
            settings = {'order': 3} if kind.startswith('dihedral_') else {'point_group': family, 'order': 3}
            yaml = (f'paper/symmetry_{family.lower()}3', f'{family.lower()}3_ananas') if kind == 'ananas_rmsd_norm' else None
            measurement(kind, data, settings, whole={'selector': all_protein}, roi={'selector': roi}, negative={'selector': wrong}, yaml=yaml, label=family)
        measurement('ananas_rmsd_raw', data, {'point_group': family, 'order': 3, 'ananas_path': str(output / 'missing-AnAnaS')}, label='missing executable')
        if family == 'D':
            stage('paper/symmetry_d3', 'oligomer', data,
                  ['binder_rog', 'binder_loop_frac', 'binder_longest_helix_run_frac', 'd3_point_group_symmetry', 'd3_ananas', 'd3_ring_sep_cv', 'd3_pair_sep_cv', 'd3_pair_contact', 'd3_pair_min_distance'],
                  {'whole': {alias: {'selector': all_protein} for alias in ('d3_point_group_symmetry', 'd3_ananas', 'd3_ring_sep_cv', 'd3_pair_sep_cv', 'd3_pair_contact', 'd3_pair_min_distance')}})
    path = ring(output / 'repeat.pdb', 'C', 3, repeat=True)
    install_protomers(path, 'A', {'A': 'AAAA@repeat repeat repeat'})
    data = score(path, 'A')
    repeat_types = [f'{metric}_{form}' for metric in ('repeat_unit_rmsd', 'pseudocycle_rotation', 'pseudocycle_rise', 'pseudocycle_closure') for form in ('raw', 'norm')]
    for kind in repeat_types:
        yaml = ('paper/tandem_repeat_3', kind) if kind != 'pseudocycle_closure_raw' else None
        measurement(kind, data, whole={'selector': all_protein}, roi={'selector': selection('positions("1-3,5-7,9-11")')}, negative={'selector': selection('positions("1-3,5-7,10-12")')}, yaml=yaml)
    stage('paper/tandem_repeat_3', 'default', data,
          ['A_single_chain_rog', 'repeat_unit_rmsd_norm', 'pseudocycle_rise_norm', 'pseudocycle_rotation_norm'],
          {'whole': {kind: {'selector': all_protein} for kind in ('repeat_unit_rmsd_norm', 'pseudocycle_rise_norm', 'pseudocycle_rotation_norm')}})

if group == 'stages':
    monomer = pdb_copy(structure, output / 'monomer.pdb', 'A')
    install_protomers(monomer, 'A')
    data = score(monomer, 'A', pose=True)
    stage('monomer', 'default', data, ['binder_rog'], {'whole': {'binder_rog': {'included_protomers': None, 'selector': A}}})
    stage('benchmark_binder_v1_4_hotspot', 'default', data, ['binder_rog', 'binder_loop_frac'],
          {'whole': {alias: {'included_protomers': None, 'selector': A} for alias in ('binder_rog', 'binder_loop_frac')}})
    path = ring(output / 'C3.pdb', 'C', 3)
    install_protomers(path, 'AAA')
    data = score(path, 'AAA')
    for kind in ('circle_dual_cyclic', 'cyclic_radius_cv', 'cyclic_plane_rms_norm', 'cyclic_edge_cv', 'cyclic_symmetry_composite', 'separation_std'):
        settings = {'target_radius': 4.0, 'exclude_terminal_residues': 1} if kind == 'circle_dual_cyclic' else {}
        measurement(kind, data, settings, whole={'selector': all_protein}, roi={'selector': selection('positions("1-3")')}, negative={'selector': selection('positions(chain="Z")')})
    stage('benchmark_oligomer_morphology_cyclic_v1', 'oligomer', data,
          ['A_single_chain_rog', 'cyclic_symmetry_composite', 'A_loop_frac', 'A_longest_helix_run_frac'],
          {'whole': {'cyclic_symmetry_composite': {'selector': all_protein}}})
    # The coordinates have no experimental covalent links. Supply two valid
    # configured bonds as a controlled legacy-YAML replay.
    install_protomers(ppi, 'AB')
    data = score(ppi, 'AB')
    residues = list(PDBParser(QUIET=True).get_structure('closure', ppi)[0]['A'])
    bonds = []
    for first, second in ((1, 2), (3, 4)):
        left, right = residues[first - 1], residues[second - 1]
        bonds.append({'a': {'proto': 'A', 'aa': seq1(left.resname), 'pos': first, 'atom': 'C'},
                      'b': {'proto': 'A', 'aa': seq1(right.resname), 'pos': second, 'atom': 'N'},
                      'order': 'single', 'target_distance': 1.4})
    global_config.update_const('cyclization', {'bonds': bonds, 'encoding': {'scope': 'all_bonds'}})
    scope = {'selector': A}
    for kind, alias in (('cyclic_closure_norm', 'cyclic_closure_norm'), ('cyclic_max_bond_error', 'closure_max_error'),
                        ('cyclic_all_bonds_within_error', 'closure_all_bonds'), ('cyclic_closure_max_excess', None),
                        ('cyclic_all_bonds_closed', None), ('cyclic_closure_distance_score', None)):
        yaml = ('paper/cyclic_peptide_bound', alias) if alias else None
        measurement(kind, data, yaml=yaml, whole=scope, roi={'selector': chain('A', '1-2')}, negative={'selector': chain('A', '1')})
    for file in ('paper/cyclic_peptide_bound', 'paper/cyclic_peptide_multiring'):
        stage(file, 'default', data, ['cyclic_closure_norm', 'closure_all_bonds', 'closure_max_error'],
              {'whole': {alias: scope for alias in ('cyclic_closure_norm', 'closure_all_bonds', 'closure_max_error')}})
    global_config.update_const('cyclization', None)
    measurement('cyclic_closure_norm', data, whole=scope, label='missing bond configuration')
    for kind in ('peptide_pore_occlusion', 'peptide_pore_occlusion_score', 'peptide_terminal_same_side', 'peptide_terminal_mouth_score', 'peptide_terminal_outward_score', 'peptide_scaffoldability', 'peptide_plug_score', 'peptide_terminal_distance'):
        peptide = score(path, 'AAA')
        occlusion = kind in {'peptide_pore_occlusion', 'peptide_pore_occlusion_score', 'peptide_plug_score'}
        roi = {'selector': chain('A', '1-3')} if occlusion else {
            'binder_chain': None, 'target_chains': None, 'left': chain('A', '1-3'), 'right': chain(['B', 'C']),
        }
        measurement(kind, peptide, {'binder_chain': 'A', 'target_chains': ['B', 'C']},
                    whole={'binder_chain': None, 'target_chains': None, 'left': A, 'right': chain(['B', 'C'])},
                    roi=roi,
                    negative={'binder_chain': None, 'target_chains': None, 'left': A, 'right': B})

if group == 'hole':
    from astrolabe.losses.channel_hole import _load_reference_spheres

    prior = retained_path('hole-candidate-v2/channel_hole/step_001_AAA/direct-scans')
    registered = [
        path for directory in prior.iterdir() if directory.is_dir()
        for path in (directory / 'AAA__exact_cyclic__dx+0_dy+0/AAA__exact_cyclic__dx+0_dy+0_spheres.pdb',)
        if path.is_file()
    ]
    if len(registered) != 1:
        raise ValueError(f"Prior HOLE reference did not resolve uniquely: {registered!r}")
    _load_reference_spheres(registered[0])
    reference = retained_path('metrics-candidate-final/c3.pdb')
    path = pdb_copy(PDBParser(QUIET=True).get_structure('channel', reference), output / 'c3.pdb', 'ABC')
    install_protomers(path, 'AAA')
    data = score(path, 'AAA')
    options = {'reference_structure_path': str(reference), 'reference_spheres_path': str(registered[0]),
               'alignment_chains': ['A', 'B', 'C'], 'hole_executable': '/xcfhome/tlwang/hole2/exe/hole',
               'hole_radius_file': '/xcfhome/tlwang/hole2/rad/simple.rad'}
    names = ['channel_hole', 'best_channel_effective_path_len', 'best_channel_min_radius', 'channel_softplus_radius']
    for alias in names:
        measurement(alias, data, options=options,
                    whole=None, roi={'selector': Aroi},
                    negative={'hole_radius_file': str(output / 'missing.rad')})
    stage('benchmark_channel_v1_refine', 'default', data, names,
          inputs={'loss': {'loss_terms': {'channel_hole': options,
                   **{alias: {'hole_executable': options['hole_executable'],
                              'hole_radius_file': options['hole_radius_file']} for alias in names[1:]}}}})

if group == 'screening':
    _, lengths = install_protomers(ppi, 'AB')
    data = score(ppi, 'AB', pose=True)
    for kind in ('clash_pairs', 'clash_pairs_ca'):
        measurement(kind, data, whole={'selector': all_protein}, roi={'selector': ABroi}, negative={'selector': empty})
    for kind in ('bindcraft_interface_nres', 'bindcraft_interface_hydrophobicity',
                 *(f'bindcraft_interface_aa_count_{aa}' for aa in 'ACDEFGHIKLMNPQRSTVWY')):
        measurement(kind, data, {'chain_a': 'B', 'chain_b': 'A'}, whole={'selector': A},
                    roi={'selector': Aroi}, negative={'selector': B})
    for kind in ('bindcraft_binder_loop_pct', 'bindcraft_interface_loop_pct'):
        measurement(kind, data, {'binder_chain': 'A', 'target_chain': 'B'},
                    whole={'selector': A}, roi={'selector': Aroi}, negative={'selector': B})
    # Bound confidence is fixed in both old and candidate structure scoring
    # replays. Only the three geometry terms change configuration here.
    n_residues = sum(lengths.values())
    data.pae = {'AB': [np.full((n_residues, n_residues), 5.0)]}
    stage('binder_interface_beam', 'default', data, ['interface_ipsae', 'interface_ipae', 'interface_sc', 'interface_buns', 'interface_holes'],
          {'whole': {'interface_sc': {'protomer_a': None, 'protomer_b': None, 'left': A, 'right': B},
                     'interface_buns': {'left': A, 'right': B},
                     'interface_holes': {'left': A, 'right': B}}})

if group == 'extra':
    from astrolabe.losses.peptide_plug import _pore_frame

    install_protomers(ppi, 'AB')
    changed = PDBParser(QUIET=True).get_structure('changed', ppi)
    changed[0]['A'][(' ', 43, ' ')]['CA'].coord += [0.0, 0.5, 0.0]
    moved_path = pdb_copy(changed, output / 'moved.pdb', 'AB')
    data = score(moved_path, 'AB')
    measurement('tmscore', data, {'template_files': [str(ppi)], 'query_chain': 'A', 'reference_chain': 'A'},
                whole={'query_chain': None, 'reference_chain': None, 'query_selector': A, 'reference_selector': fixed(A)},
                roi={'query_chain': None, 'reference_chain': None, 'query_selector': Aroi, 'reference_selector': fixed(Aroi)},
                negative={'reference_chain': None, 'reference_selector': B})
    pair = Scores(['AB', 'AC'], {'AB': [0.8], 'AC': [0.8]}, {'AB': moved_path, 'AC': ppi})
    measurement('binder_pair_tmscore', pair, {'oligo_a': 'AB', 'oligo_b': 'AC', 'binder_chain': 'A'},
                whole={'binder_chain': None, 'query_selector': A, 'reference_selector': A},
                roi={'binder_chain': None, 'query_selector': Aroi, 'reference_selector': Aroi},
                negative={'binder_chain': None, 'query_selector': empty, 'reference_selector': A})

    path = ring(output / 'D3.pdb', 'D', 3)
    install_protomers(path, 'AAAAAA')
    data = score(path, 'AAAAAA')
    for kind in ('dihedral_pair_contact_count_raw', 'dihedral_pair_contact_count_norm',
                 'dihedral_pair_contact_fraction_raw', 'dihedral_pair_contact_fraction_norm',
                 'dihedral_pair_min_distance_raw', 'dihedral_pair_min_distance_norm'):
        opts = {'order': 3}
        if 'contact' in kind:
            opts['contact_cutoff'] = 7.0
        measurement(kind, data, opts, whole={'selector': all_protein},
                    roi={'selector': selection('positions("2-4")')}, label='D3 second correspondence')

    path = ring(output / 'pore-input.pdb', 'C', 3)
    open_pore = PDBParser(QUIET=True).get_structure('pore', path)
    center, axis = _pore_frame([np.array([res['CA'].coord for res in open_pore[0][chain_id]])
                               for chain_id in ('B', 'C')])
    radial = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    radial /= np.linalg.norm(radial)
    for residue, axial, lateral in zip(open_pore[0]['A'], (1.5, 0.1, 0.3, 1.5), (-2.5, 1.5, -0.5, 2.5), strict=True):
        translation = center + axial * axis + lateral * radial - residue['CA'].coord
        for atom in residue:
            atom.coord += translation
    path = pdb_copy(open_pore, output / 'plug.pdb', 'ABC')
    install_protomers(path, 'AAA')
    data = score(path, 'AAA')
    for kind in ('peptide_pore_occlusion', 'peptide_pore_occlusion_score', 'peptide_plug_score'):
        measurement(kind, data, {'binder_chain': 'A', 'target_chains': ['B', 'C']},
                    whole={'selector': A}, roi={'selector': chain('A', '2')}, negative={'selector': B},
                    label='binder placed inside the native pore frame')

    path = pdb_copy(open_pore, output / 'shared-core.pdb', 'AB')
    install_protomers(path, 'AB', {'A': 'AAAA@core', 'B': 'core'})
    data = score(path, 'AB')
    for kind in ('protomer_rmsd_raw', 'protomer_rmsd_norm'):
        measurement(kind, data, yaml=('benchmark_heterooligomer_v1_refine', kind),
                    whole={'selector': all_protein}, roi={'selector': chain(['A', 'B'], '1-3')},
                    negative={'selector': selection('positions("1-3", chain="A") | positions("2-4", chain="B")')})

if group == 'bindcraft-native':
    install_protomers(ppi, 'AB')
    data = score(ppi, 'AB', pose=True)
    for alias in ('interface_dSASA', 'binder_energy', 'surface_hydrophobicity'):
        left_roi = Broi if alias == 'interface_dSASA' else B
        measurement(None, data, yaml=('benchmark_binder_omni_optimize_refine', alias),
                    whole={'left': B, 'right': A}, roi={'left': left_roi, 'right': Aroi},
                    negative={'left': A, 'right': B})
    for kind in ('bindcraft_binder_loop_pct', 'bindcraft_interface_loop_pct'):
        measurement(kind, data, {'binder_chain': 'A', 'target_chain': 'B'},
                    whole={'selector': A}, roi={'selector': Aroi}, negative={'selector': B})

if group == 'yaml':
    install_protomers(full, 'ABC')
    data = score(full, 'ABC', pose=True)
    cid = {'cid_ligand_burial': {'selector': C}, 'cid_ligand_com_distance': {'left': C, 'right': all_protein},
           'cid_buried_contribution_balance': {'selector': C}, 'cid_packing_delta': {'selector': C}}
    stage('benchmark_cid_generate_v1', 'default', data, [*cid, 'cid_sensor_rog'], {'whole': cid})
    ca90 = ['interface_box_occupancy', 'interface_alpha_occupancy', 'ca90']
    stage('paper/cid_iptm', 'default', data, ca90, {'whole': {alias: {'selector': all_protein} for alias in ca90}})
    parsed = PDBParser(QUIET=True).get_structure('AB', full)
    parsed[0].detach_child('B')
    parsed[0]['C'].id = 'B'
    paper = pdb_copy(parsed, output / 'protein-ligand-AB.pdb', 'AB')
    install_protomers(paper, 'AB')
    data = score(paper, 'AB', pose=True)
    pocket = 'target_ligand_in_target_pocket'
    stage('paper/pocket_iptm', 'default', data, [pocket], {'whole': {pocket: {'selector': A}}},
          inputs={'loss': {'loss_terms': {pocket: {'reference_structure_path': str(ppi),
                            'reference_structure_chain': 'A', 'reference_pocket_positions': list(range(1, 86))}}}})
    install_protomers(ppi, 'AB')
    data = score(ppi, 'AB', pose=True)
    n_residues = sum(len(proto.sequence) for proto in global_config.protomers.values())
    data.pae = {'AB': [np.full((n_residues, n_residues), 5.0)]}
    names = ['binder_rog', 'binder_loop_frac', 'binding_site_allowed_min_dist', 'hotspot_target_global',
             'binder_ptm', 'scaled_pae_min', 'contact_molecular_surface', 'contact_molecular_surface_norm']
    stage('benchmark_multidomain_binder_v1', 'target_complex', data, names,
          {'whole': {'binding_site_allowed_min_dist': {'left': A, 'right': B},
                     'hotspot_target_global': {'select_expression': None, 'selector': A}}},
          inputs={'loss': {'loss_terms': {
                'hotspot_target_global': {'select_expression': 'A_1'},
                'contact_molecular_surface': {'protomer_a': 'A', 'protomer_b': 'B'},
                'contact_molecular_surface_norm': {'protomer_a': 'A', 'protomer_b': 'B'},
          }}})

if group == 'chemistry':
    install_protomers(full, 'ABC')
    data = score(full, 'ABC', pose=True)
    measurement('ligand_buried_unsat_hbonds', data,
                whole={'selector': selection('positions() | ligand_atoms(chain="C")')},
                roi={'selector': ABroi}, negative={'selector': Croise})
    install_protomers(ppi, 'AB')
    data = score(ppi, 'AB', pose=True)
    measurement('bindcraft_interface_delta_unsat_hbonds', data, yaml=('benchmark_binder_omni_optimize_refine', 'interface_unsat'),
                whole={'left': B, 'right': A}, roi={'left': chain('B', '1-2'), 'right': chain('A', '1-2')},
                negative={'left': A, 'right': B})

if group == 'legacy-protocols':
    install_protomers(ppi, 'AB')
    moved = PDBParser(QUIET=True).get_structure('legacy-protocols', ppi)
    moved[0]['A'][(' ', 43, ' ')]['CA'].coord += [0.0, 0.9, 0.0]
    complex_path = pdb_copy(moved, output / 'moved.pdb', 'AB')
    binder_path = pdb_copy(moved, output / 'unbound.pdb', 'A')
    data = score(complex_path, 'AB')
    cases = {
        'complex_rmsd': {'reference_complex': str(ppi)},
        'binder_rmsd': {'reference_complex': str(ppi), 'binder_unbound_structure': str(binder_path), 'binder_chain': 'A'},
        'binder_bound_unbound_binder_rmsd': {'binder_unbound_structure': str(binder_path), 'binder_chain': 'A'},
        'bindcraft_hotspot_rmsd': {'bindcraft_trajectory_pdb': str(ppi), 'binder_chain': 'A'},
        'bindcraft_binder_rmsd': {'bindcraft_trajectory_pdb': str(ppi), 'bindcraft_binder_alone_pdb': str(binder_path), 'binder_chain': 'A'},
        'bindcraft_target_rmsd': {'bindcraft_starting_pdb': str(ppi), 'bindcraft_starting_target_chains': 'A'},
        'cd47_antibody_like_epitope_score': {},
        'sap_score': {'included_protomers': 'A'},
        'odesign_tmscore': {'reference_structure': str(ppi)},
    }
    for kind, options in cases.items():
        measurement(kind, data, options, roi={'selector': Aroi})

if group == 'boundaries':
    base = np.array([(5.1 + step * 0.26, 1.0 + step * 0.04, 1.1 + step * 1.2) for step in range(16)])
    path = ring(output / 'ring-16.pdb', 'C', 3, base=base)
    install_protomers(path, 'AAA')
    data = score(path, 'AAA')
    measurement('circle_dual_cyclic', data, {'target_radius': 4.0},
                whole={'selector': all_protein}, roi={'selector': selection('positions("3-14")')},
                negative={'selector': selection('positions("1-10")')})
    measurement('circle_dual_cyclic', data, {'target_radius': 4.0}, label='missing third ring chain',
                negative={'selector': chain(['A', 'B'])})
    data = score(full, 'ABC')
    install_protomers(full, 'ABC')
    clear = {'pocket_chain': None, 'pocket_residues': None}
    measurement('ligand_pocket_occupancy', data, {'pocket_chain': 'chain:A', 'pocket_residues': list(range(1, 21))},
                whole={**clear, 'pocket_selector': chain('A', '1-20')},
                roi={**clear, 'pocket_selector': chain('A', '5-7')},
                negative={**clear, 'pocket_selector': chain('Z')})
    parsed = PDBParser(QUIET=True).get_structure('endpoints', path)
    parsed[0]['A'][2].detach_child('N')
    broken_path = pdb_copy(parsed, output / 'missing-endpoint.pdb', 'A')
    install_protomers(broken_path, 'A')
    global_config.update_const('cyclization', {'bonds': [{'a': {'proto': 'A', 'aa': 'A', 'pos': 1, 'atom': 'C'},
                        'b': {'proto': 'A', 'aa': 'A', 'pos': 2, 'atom': 'N'}, 'target_distance': 1.4, 'order': 'single'}],
                        'encoding': {'scope': 'all_bonds'}})
    for kind in ('cyclic_closure_norm', 'cyclic_max_bond_error', 'cyclic_all_bonds_within_error'):
        measurement(kind, score(broken_path, 'A'), label='missing coordinate for configured endpoint', whole={'selector': A})

if group == 'odesign-native':
    retained = retained_path('close-last')
    native = retained / 'odesign-native' / 'TMscore'
    coords = retained / 'candidate-legacy-protocols'
    install_protomers(coords / 'moved.pdb', 'AB')
    measurement('odesign_tmscore', score(coords / 'moved.pdb', 'AB'),
                {'reference_structure': str(coords / 'ppi.pdb'), 'tmscore_bin': str(native)},
                negative={'tmscore_bin': str(output / 'missing-TMscore')},
                label='official ODesign TMscore output 0.9992')

if group == 'host-dssp':
    import subprocess

    binary = '/usr/local/bin/mkdssp-host'
    version = subprocess.run([binary, '--version'], text=True, capture_output=True, check=True)
    report(host_mkdssp=version.stdout.splitlines()[0])
    global_config.update_const('dssp_path', binary)
    install_protomers(ppi, 'AB')
    data = score(ppi, 'AB')
    measurement('min_dssp_fractions', data, {'EHL_fractions': '0.2,0.1,0.5'},
                whole={'selector': all_protein}, roi={'selector': Aroi},
                label='f102 host mkdssp 3.1.2 mounted read-only')

if group == 'formats':
    import gemmi

    pdb_path = ring(output / 'c3.pdb', 'C', 3)
    model = gemmi.read_structure(str(pdb_path))
    model.setup_entities()
    cif = output / 'c3.cif'
    model.make_mmcif_document().write_file(str(cif))
    install_protomers(pdb_path, 'AAA')
    measurement('ananas_rmsd_raw', score(pdb_path, 'AAA'), {'point_group': 'C3'},
                whole={'selector': all_protein}, roi={'selector': selection('positions("1-3")')},
                label='C3 PDB control for mmCIF')
    measurement('ananas_rmsd_raw', score(cif, 'AAA'), {'point_group': 'C3'},
                whole={'selector': all_protein}, roi={'selector': selection('positions("1-3")')},
                label='C3 mmCIF', negative={'selector': A})
    install_protomers(full, 'ABC')
    data = score(full, 'ABC')
    clear = {'pocket_chain': None, 'pocket_residues': None}
    measurement('ligand_pocket_occupancy', data, {'pocket_chain': 'chain:A', 'pocket_residues': list(range(1, 86))},
                whole={**clear, 'pocket_selector': A}, roi={**clear, 'pocket_selector': chain('A', '1-4')},
                label='complete A pocket box and localized alternate box')

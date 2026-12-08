"""CPU behavior at the actual cyclization and selector consumer boundaries."""
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, InputFactory, ProteinChain
from astrolabe.evaluators.contract import CoreProjectionRejected, EvaluationRequest
from astrolabe.evaluators.evidence import (
    DerivedStructure, InputObservation, attach_evaluation_records,
)
from astrolabe.selectors.preparation import CoordinateSource
from astrolabe.selectors.selection import SelectionContext, Site
from astrolabe.selectors.structure import UNMEASURED_BFACTOR_REMARK, require_bfactor_measurement
from astrolabe.selectors.utils import select
from astrolabe.core.structure_chemistry import validate_declared_source_config


@pytest.fixture(autouse=True)
def isolated_runtime():
    global_config.reset()
    yield
    global_config.reset()


def write_coordinates(path, *, unmeasured=False, bfactor_offset=0):
    """Two unequal chains; only A1/B1 and A2/B2 are within 5 angstrom."""
    import gemmi

    lines = [f'REMARK 999 {UNMEASURED_BFACTOR_REMARK}'] if unmeasured else []
    for serial, (chain, position, residue, x, y, bfactor) in enumerate([
        ('A', 1, 'ALA', 0, 0, 10), ('A', 2, 'CYS', 10, 0, 70),
        ('A', 3, 'ASP', 20, 0, 90), ('B', 1, 'GLY', 0, 3, 50),
        ('B', 2, 'GLY', 10, 3, 95),
    ], 1):
        lines.append(
            f'ATOM  {serial:5d}  CA  {residue} {chain}{position:4d}    '
            f'{x:8.3f}{y:8.3f}{0:8.3f}{1:6.2f}{bfactor + bfactor_offset:6.2f}           C'
        )
    text = '\n'.join([*lines, 'END', ''])
    if path.suffix == '.cif':
        structure = gemmi.read_pdb_string(text)
        structure.setup_entities()
        structure.assign_label_seq_id()
        document = structure.make_mmcif_document()
        if unmeasured:
            loop = document.sole_block().init_loop('_database_PDB_remark.', ['id', 'text'])
            loop.add_row(['999', gemmi.cif.quote(UNMEASURED_BFACTOR_REMARK)])
        document.write_file(str(path))
    else:
        path.write_text(text)
    return path


def bond(mode='none', *, first=1, last=-1):
    result = {
        'a': {'proto': 'A', 'pos': first, 'atom': 'N'},
        'b': {'proto': 'A', 'pos': last, 'atom': 'C'},
    }
    if mode is not ...:
        result['signal_mode'] = mode
    return result


def source_config(cyclization, **updates):
    return OmegaConf.create({'cyclization': cyclization, 'proposal_only': False, **updates})


def source_preflight(cfg):
    return validate_declared_source_config(
        cfg, [('source', 'generated_structure', {}, {})], [], {},
    )


def fold_for(cyclization, *, covalent_bonds=()):
    factory = InputFactory(cyclization=cyclization, covalent_bonds=covalent_bonds)
    return Input(
        name='A', chains=(ProteinChain(id='A', sequence='ACD', ptms=()),),
        rng_seeds=(17,), conditions=factory.project_conditions('A', {'A': 3}),
    )


@pytest.mark.parametrize('cyclization', [
    {'head_to_tail': True, 'signal_mode': 'none'},
    {'bonds': [bond(), bond(first=2)]},
    {'signal_mode': 'both', 'bonds': [bond()]},
    {'signal_mode': 'none', 'bonds': [bond(...)]},
    {'signal_mode': 'none', 'bonds': [bond(None)]},
    {'head_to_tail': True, 'head_to_tail_signal_mode': 'none'},
])
def test_measurement_only_source_and_input_have_no_prediction_condition(cyclization):
    assert source_preflight(source_config(cyclization)) == []
    fold = fold_for(cyclization)
    assert fold.conditions == ()
    assert not fold.bonded_atom_pairs
    assert not fold.cyclic_chain_ids
    assert not fold.cyclic_relative_patches


@pytest.mark.parametrize('mode', ['index_only', 'bond_only', 'both'])
@pytest.mark.parametrize('active_first', [False, True])
def test_mixed_modes_cannot_bypass_declared_source_guard(mode, active_first):
    bonds = [bond(), bond(mode)]
    if active_first:
        bonds.reverse()
    cyclization = {'signal_mode': 'none', 'bonds': bonds}
    with pytest.raises(ValueError, match='qualified only for --proposal-only'):
        source_preflight(source_config(cyclization))
    assert fold_for(cyclization).conditions


@pytest.mark.parametrize('cyclization', [
    {'head_to_tail': True},
    {'head_to_tail': True, 'signal_mode': None},
    {'bonds': [bond(...)]},
    {'signal_mode': 'none', 'head_to_tail': True, 'head_to_tail_signal_mode': 'both'},
])
def test_missing_mode_keeps_prediction_default_and_head_to_tail_override(cyclization):
    with pytest.raises(ValueError, match='qualified only for --proposal-only'):
        source_preflight(source_config(cyclization))
    assert fold_for(cyclization).conditions


@pytest.mark.parametrize('mode', ['', 'measurement_only', 'typo', False, 0, [], {}])
@pytest.mark.parametrize('location', ['global', 'bond', 'head_to_tail'])
def test_invalid_signal_modes_fail_before_measurement_shortcut(mode, location):
    cyclization = {'signal_mode': 'none', 'bonds': [bond()]}
    if location == 'global':
        cyclization['signal_mode'] = mode
    elif location == 'bond':
        cyclization['bonds'][0]['signal_mode'] = mode
    else:
        cyclization.update(head_to_tail=True, head_to_tail_signal_mode=mode)
    with pytest.raises(ValueError, match='Invalid cyclization.signal_mode'):
        source_preflight(source_config(cyclization))
    with pytest.raises(ValueError, match='Invalid cyclization.signal_mode'):
        fold_for(cyclization)


@pytest.mark.parametrize('field', ['a', 'b'])
@pytest.mark.parametrize('missing', ['proto', 'pos', 'atom'])
def test_missing_measurement_endpoint_fields_fail_at_preflight(field, missing):
    declaration = bond()
    del declaration[field][missing]
    with pytest.raises(ValueError, match='cyclization.*(endpoint|missing|must)'):
        source_preflight(source_config({'bonds': [declaration]}))


@pytest.mark.parametrize('endpoint', ['a', 'b'])
@pytest.mark.parametrize('field,value', [
    ('proto', None), ('proto', ''), ('proto', '  '), ('proto', False),
    ('atom', None), ('atom', ''), ('atom', '  '), ('atom', 7), ('pos', None),
])
def test_invalid_measurement_endpoint_fields_fail_at_preflight(endpoint, field, value):
    declaration = bond()
    declaration[endpoint][field] = value
    with pytest.raises(ValueError, match='cyclization.*endpoint missing valid'):
        source_preflight(source_config({'bonds': [declaration]}))
    with pytest.raises(ValueError, match='cyclization.*endpoint missing valid'):
        fold_for({'bonds': [declaration]})


@pytest.mark.parametrize('field,value', [
    ('covalent_bonds', [{'atom1': {}, 'atom2': {}}]), ('binding_site', {'chains': ['A']}),
    ('chai_restraints', {'restraint': 1}), ('protenix_constraint', {'contact': []}),
    ('dynamic_binding_site_enabled', True), ('user_ccd', 'data_test'),
    ('nonstandard_residues', {'X': {}}),
])
def test_measurement_only_does_not_hide_other_declared_source_conditions(field, value):
    with pytest.raises(ValueError, match='qualified only for --proposal-only'):
        source_preflight(source_config({'bonds': [bond()]}, **{field: value}))


def evaluator_without_model(backend):
    from astrolabe.evaluators.boltz import BoltzEvaluator
    from astrolabe.evaluators.chai1 import Chai1Evaluator
    from astrolabe.evaluators.mol1 import Mol1Evaluator
    from astrolabe.evaluators.protenix import ProtenixEvaluator

    cls = {'chai1': Chai1Evaluator, 'protenix': ProtenixEvaluator,
           'mol1': Mol1Evaluator, 'boltz': BoltzEvaluator}[backend]
    evaluator = object.__new__(cls)
    evaluator.model_config = {'fasta_names_as_cif_chains': True}
    evaluator.model_runner = SimpleNamespace(supports_constraints=True, supports_cyclic_encoding=False)
    return evaluator


@pytest.mark.parametrize('backend', ['chai1', 'protenix', 'mol1', 'boltz'])
@pytest.mark.parametrize('mixed', [False, True])
def test_prediction_cyclic_bonds_reject_before_native_dispatch(backend, mixed, monkeypatch):
    evaluator = evaluator_without_model(backend)
    monkeypatch.setattr(evaluator, '_evaluate_core_projected',
                        lambda *_: pytest.fail('unsupported condition dispatched'))
    bonds = [bond('bond_only')]
    if mixed:
        bonds.insert(0, bond())
    fold = fold_for({'signal_mode': 'none', 'bonds': bonds})
    with pytest.raises(CoreProjectionRejected, match='cyclic_bond'):
        evaluator.evaluate_core(EvaluationRequest({'A': fold}, request_id='cyclic-negative'))


@pytest.mark.parametrize('backend', ['chai1', 'protenix', 'mol1', 'boltz'])
def test_measurement_only_reaches_real_core_boundary_without_covalent_projection(backend, monkeypatch):
    from astrolabe.evaluators.scores import Scores

    evaluator = evaluator_without_model(backend)
    seen = []

    def capture(inputs, runtime_config):
        seen.append(inputs['A'])
        return Scores(names=['A']), ()

    monkeypatch.setattr(evaluator, '_evaluate_core_projected', capture)
    result = evaluator.evaluate_core(EvaluationRequest(
        {'A': fold_for({'bonds': [bond()]})}, request_id='measurement-positive',
    ))
    assert len(seen) == 1
    assert seen[0].conditions == ()
    assert not seen[0].bonded_atom_pairs
    assert result.condition_receipts == ()


@pytest.mark.parametrize('backend,order', [
    ('chai1', 'single'), ('chai1', 'double'), ('protenix', 'double'),
    ('mol1', 'single'), ('boltz', 'double'),
])
def test_explicit_unsupported_covalent_bonds_still_reject(backend, order, monkeypatch):
    evaluator = evaluator_without_model(backend)
    monkeypatch.setattr(evaluator, '_evaluate_core_projected',
                        lambda *_: pytest.fail('unsupported covalent bond dispatched'))
    covalent = {'atom1': {'chain_id': 'A', 'resseq': 1, 'atom_name': 'N'},
                'atom2': {'chain_id': 'A', 'resseq': 3, 'atom_name': 'C'}, 'order': order}
    fold = fold_for({'bonds': [bond()]}, covalent_bonds=[covalent])
    with pytest.raises(CoreProjectionRejected, match='covalent_bond'):
        evaluator.evaluate_core(EvaluationRequest({'A': fold}))


def test_measurement_only_passes_public_startup_without_model_load(tmp_path):
    from astrolabe.config.startup_validation import validate_startup_config

    path = write_coordinates(tmp_path / 'initial.pdb')
    cfg = OmegaConf.create({
        'seed': 17, 'steps': 0, 'seqs': {'A': 'ACD', 'B': 'GG'},
        'types': {'A': 'protein', 'B': 'protein'}, 'cyclization': {'bonds': [bond()]},
        'evaluator': {'evaluator_terms': {'source': {
            '_type': 'generated_structure', 'initial_structures': {'AB': str(path)},
        }}},
        'mutator': {'MCMC': {'mutation_method': 'frequency_adjusted'},
                    'mutator_terms': {'m': {'_type': 'mcmc'}}},
        'stages': {'default': {'evaluator': 'source', 'mutators': ['m'], 'oligo': ['AB'],
                               'weighted_score_expression': '0', 'mutation_num': 1}},
    })
    validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
@pytest.mark.parametrize('bound_unmeasured', [False, True])
@pytest.mark.parametrize('replacement', ['unchanged', 'opposite', 'deleted', 'corrupt'])
def test_bfactor_uses_bound_snapshot_after_path_changes(tmp_path, suffix, bound_unmeasured, replacement):
    path = write_coordinates(tmp_path / ('coordinates' + suffix), unmeasured=bound_unmeasured)
    context = SelectionContext.from_structures({'AB': path})
    if replacement == 'opposite':
        write_coordinates(path, unmeasured=not bound_unmeasured, bfactor_offset=100)
    elif replacement == 'deleted':
        path.unlink()
    elif replacement == 'corrupt':
        path.write_text('broken coordinate path')
    if bound_unmeasured:
        with pytest.raises(ValueError, match='B-factor measurement unavailable'):
            select('bfactor(60, 90)', context, identity='complex')
    else:
        result = select('bfactor(60, 90)', context, identity='complex')
        assert result.sites == {Site('AB', 'A', 2), Site('AB', 'A', 3)}


@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
@pytest.mark.parametrize('contents,format_name', [
    (None, None), (None, 'Pdb'), (b'', 'Pdb'),
    (b'broken snapshot', 'Pdb'), (b'broken snapshot', 'Mmcif'), (b'broken', 'Unknown'),
])
def test_invalid_bound_bfactor_snapshot_never_reads_valid_disk_path(tmp_path, suffix, contents, format_name):
    path = write_coordinates(tmp_path / ('coordinates' + suffix))
    context = SelectionContext.from_structures({'AB': path})
    context._local_snapshots.clear()
    context._coordinate_sources[path] = CoordinateSource(path, contents, format_name)
    with pytest.raises(ValueError, match='bound coordinate snapshot'):
        select('bfactor(60, 90)', context, identity='complex')


@pytest.mark.parametrize('source', [None, 'corrupt cached source'])
@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
def test_missing_bound_source_object_does_not_fall_back_to_disk(tmp_path, source, suffix):
    path = write_coordinates(tmp_path / ('coordinates' + suffix))
    context = SelectionContext.from_structures({'AB': path})
    context._local_snapshots.clear()
    context._coordinate_sources[path] = source
    with pytest.raises(ValueError, match='bound coordinate snapshot'):
        select('bfactor(60, 90)', context, identity='complex')


@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
def test_bfactor_path_only_compatibility_and_derived_lineage_guard(tmp_path, suffix):
    path = write_coordinates(tmp_path / ('coordinates' + suffix))
    require_bfactor_measurement(path)
    context = SelectionContext.from_structures({'AB': path})
    context.evaluation_result = SimpleNamespace(derived_structures={'AB': [
        DerivedStructure(tmp_path / 'parent.pdb', path, 'working_sequence_sync'),
    ]})
    with pytest.raises(ValueError, match='working_sequence_sync'):
        select('bfactor()', context, identity='complex')


def test_legacy_bfactor_adapter_rebuilds_stale_pose_from_bound_snapshot(tmp_path, monkeypatch):
    from astrolabe.evaluators.utils import ComplexPoses
    from astrolabe.selectors.registry import SelectorRegistry
    from astrolabe.selectors.utils import _SelectionEvaluation

    path = write_coordinates(tmp_path / 'coordinates.pdb')
    context = SelectionContext.from_structures({'AB': path})
    snapshot = context._coordinate_source('AB')
    old_pose, bound_pose = object(), object()
    context.evaluation_result = SimpleNamespace(complex_poses=ComplexPoses({'AB': old_pose}))
    write_coordinates(path, unmeasured=True)
    evaluator = _SelectionEvaluation(context, 'chain', atoms=False)
    calls = []

    def build():
        calls.append('rebuilt')
        assert context._coordinate_source('AB') is snapshot
        return ComplexPoses({'AB': bound_pose})

    def consume(poses, *args):
        assert poses.poses == {'AB': bound_pose}
        assert poses.coordinate_sources == {'AB': snapshot}
        return SimpleNamespace(sites={context.chains[0].protomer: [False, True, True]})

    monkeypatch.setattr(evaluator, '_build_legacy_poses', build)
    result = evaluator._legacy(
        'legacy_bfactor', SelectorRegistry.get('legacy_bfactor'), consume, (), {},
    )
    assert result == {Site('AB', 'A', 2), Site('AB', 'A', 3)}
    assert calls == ['rebuilt']


def protomer(sequence, mask):
    return SimpleNamespace(sequence=sequence, length=len(sequence),
                           mutable_mask=np.asarray(mask, dtype=bool))


def score_context(tmp_path):
    from astrolabe.evaluators.scores import Scores

    path = write_coordinates(tmp_path / 'complex.pdb')
    matrix = np.zeros((5, 5))
    matrix[0, 3], matrix[3, 0] = 20, 16
    matrix[1, 4], matrix[4, 1] = 12, 10
    order = (('A', 1), ('A', 2), ('A', 3), ('B', 1), ('B', 2))
    scores = Scores(
        names=['AB'], complex_paths={'AB': path}, complex_poses=None,
        pae={'AB': [matrix]},
        per_proto_score_terms={
            'A': {'rosetta_interface_dg': [np.array([100., 8., 1.])]},
            'B': {'rosetta_interface_dg': [np.array([7., 200.])]},
        },
    )
    scores.residue_order = {'AB': order}
    attach_evaluation_records(
        scores, (InputObservation(
            'AB', (('A', 'ProteinChain', 'ACD'), ('B', 'ProteinChain', 'GG')), (17,),
        ),), invocation_id='native-17', step=0, committed_stage='default',
        execution_stage='default', backend_alias='cpu-fixture', publish_hipae_pae=True,
    )
    current = {'A': protomer('ACD', [False, True, True]), 'B': protomer('GG', [True, False])}
    context = SelectionContext.from_evaluation(scores, current)
    context.design_state = SimpleNamespace(protomers={
        'A': protomer('W', [True]), 'B': protomer('YYYY', [True] * 4),
    })
    global_config.design_state.protomers = context.design_state.protomers
    return context


@pytest.mark.parametrize('stale_state', [True, False])
def test_hipae_uses_bound_mutation_mask_and_length(tmp_path, stale_state):
    context = score_context(tmp_path)
    if not stale_state:
        del context.design_state
    result = select(
        'hipae_interface(binder_chain="A", partner_chain="B", top_k=1)',
        context, identity='complex',
    )
    assert result.sites == {Site('AB', 'A', 2)}


@pytest.mark.parametrize('expression,first_sites,second_sites', [
    ('hipae_interface(binder_chain="A", partner_chain="B", top_k=1)',
     {Site('AB', 'A', 2)}, {Site('AB', 'A', 1)}),
    ('rosetta_interface_energy(top_k=2)',
     {Site('AB', 'A', 2), Site('AB', 'B', 1)},
     {Site('AB', 'A', 1), Site('AB', 'B', 1)}),
])
def test_score_contexts_with_different_masks_do_not_leak(tmp_path, expression, first_sites, second_sites):
    first = score_context(tmp_path)
    second = SelectionContext.from_evaluation(first.evaluation_result, {
        'A': protomer('ACD', [True, False, True]), 'B': first.protomers['B'],
    })
    identity = 'chain' if expression.startswith('rosetta_interface_energy(') else 'complex'
    assert select(expression, first, identity=identity).sites == first_sites
    assert select(expression, second, identity=identity).sites == second_sites
    assert select(expression, first, identity=identity).sites == first_sites


@pytest.mark.parametrize('stale_state', [True, False])
def test_legacy_score_selector_binds_all_context_protomers(tmp_path, stale_state):
    context = score_context(tmp_path)
    if not stale_state:
        del context.design_state
    result = select('rosetta_interface_energy(top_k=2)', context, identity='chain')
    assert result.sites == {Site('AB', 'A', 2), Site('AB', 'B', 1)}

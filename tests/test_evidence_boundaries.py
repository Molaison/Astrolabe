from pathlib import Path

import pytest

from astrolabe.core.folding_input import Input, ProteinChain, Template, snapshot_folding_inputs
from astrolabe.evaluators.evidence import (
    CandidateGroup,
    DerivedStructure,
    InputObservation,
    attach_evaluation_records,
    merge_evidence_metadata,
    observe_evaluation_inputs,
)
from astrolabe.evaluators.utils import StandardScores
from astrolabe.post_eval_hooks import rosetta_minimize


def scores(*names):
    return StandardScores(names=list(names), plddt={n: [0.8] for n in names},
                          complex_paths={n: Path(n + '.cif') for n in names})


def test_snapshot_isolates_nested_lists_and_preserves_backend_types():
    template = Template(mmcif='data', query_to_template_map={0: 1})
    chain = ProteinChain(id='A', sequence='AA', ptms=[('p', 1)], templates=[template])
    original = {'AB': Input(name='job', chains=[chain], rng_seeds=[1],
                            bonded_atom_pairs=[[['A', 1, 'C'], ['B', 2, 'N']]])}
    snapshot = snapshot_folding_inputs(original)
    assert isinstance(snapshot['AB'], Input)
    assert isinstance(snapshot['AB'].chains, list)
    assert isinstance(snapshot['AB'].chains[0].ptms, list)
    snapshot['AB'].chains[0].ptms.append(('x', 2))
    snapshot['AB'].chains[0].templates[0].query_to_template_map[0] = 9
    snapshot['AB'].bonded_atom_pairs[0][0][1] = 8
    original['AB'].rng_seeds.append(2)
    assert chain.ptms == [('p', 1)]
    assert template.query_to_template_map == {0: 1}
    assert original['AB'].bonded_atom_pairs[0][0][1] == 1
    assert snapshot['AB'].rng_seeds == [1]


def test_hook_failure_does_not_publish_partial_metadata(monkeypatch, tmp_path):
    result = scores('AB', 'AC')
    previous = {'AB': [DerivedStructure(Path('old'), Path('AB.cif'), 'previous')]}
    result.derived_structures = previous
    def minimize(source, output, **kwargs):
        if source.name == 'AC.cif':
            raise RuntimeError('failed')
        return output, {'ran': True, 'mode': kwargs['mode'],
                        'energy_before': 1., 'energy_after': 0.}
    monkeypatch.setattr(rosetta_minimize, '_minimize_path', minimize)
    with pytest.raises(RuntimeError, match='failed'):
        rosetta_minimize.apply_rosetta_minimize_hook(result, {}, out_dir=tmp_path, step=1)
    assert result.complex_paths == {'AB': Path('AB.cif'), 'AC': Path('AC.cif')}
    assert result.derived_structures is previous


def test_records_and_candidate_groups_merge_in_request_order_without_pairing():
    results = []
    for invocation, oligo in [(2, 'AB'), (3, 'AC')]:
        inputs = {oligo: Input(name=oligo, chains=[ProteinChain(id='A', sequence=oligo, ptms=[])],
                               rng_seeds=[invocation])}
        result = scores(oligo)
        result.candidate_scores = [scores(oligo), scores(oligo)]
        attach_evaluation_records(result, observe_evaluation_inputs(inputs), invocation_id=invocation,
                                  step=1, committed_stage=None, execution_stage=None, backend_alias='dummy')
        results.append(result)
    # Mirrors the old multi-result canonical output: no candidate list.
    merged = merge_evidence_metadata(scores('AB', 'AC'), results)
    assert merged.candidate_scores is None
    assert [r.invocation_id for r in merged.evaluation_records] == [2, 3]
    assert [g.invocation_ids for g in merged.candidate_groups] == [(2,), (3,)]
    assert all(g.alignment == 'unknown' and len(g.candidate_paths) == 2
               for g in merged.candidate_groups)
    filtered = merged.clone().filter_by_oligomer(['AC'])
    assert [r.invocation_id for r in filtered.evaluation_records] == [3]
    assert [g.invocation_ids for g in filtered.candidate_groups] == [(3,)]
    assert len(filtered.candidate_groups[0].candidate_paths) == 2
    # Single result remains the same canonical object/list as the old merge.
    candidate_list = results[0].candidate_scores
    assert merge_evidence_metadata(results[0], [results[0]]).candidate_scores is candidate_list


def test_single_dispatch_selected_candidate_keeps_all_original_sibling_paths(monkeypatch):
    from types import SimpleNamespace
    from astrolabe import structure_start
    from astrolabe.core import global_config

    first, second = scores('AB', 'AC'), scores('AB', 'AC')
    first.complex_paths = {'AB': Path('one-ab.cif'), 'AC': Path('one-ac.cif')}
    second.complex_paths = {'AB': Path('two-ab.cif'), 'AC': Path('two-ac.cif')}
    wrapper = scores('AB', 'AC')
    wrapper.candidate_scores = [first, second]
    candidates_before = wrapper.candidate_scores
    obs = tuple(InputObservation(name, (('A', 'ProteinChain', 'AA'),), (5,))
                for name in ('AB', 'AC'))
    attach_evaluation_records(wrapper, obs, invocation_id='run:1', step=0,
                              committed_stage='s', execution_stage='s', backend_alias='dummy')
    expected_paths = (
        (('AB', Path('one-ab.cif')), ('AC', Path('one-ac.cif'))),
        (('AB', Path('two-ab.cif')), ('AC', Path('two-ac.cif'))),
    )
    group = wrapper.candidate_groups[0]
    assert group.origin_id == 'run:1' and group.invocation_ids == ('run:1',)
    assert group.alignment == 'unknown' and group.candidate_paths == expected_paths
    assert first.candidate_groups == second.candidate_groups == (group,)
    assert wrapper.candidate_scores is candidates_before
    assert wrapper.candidate_scores == [first, second]

    def gate(candidate, **kwargs):
        return structure_start.ReferenceGateResult(
            gate_active=True, score=float(candidate is second), threshold=0,
            passed=True, comparisons={})
    monkeypatch.setattr(structure_start, 'evaluate_structure_start_gate', gate)
    global_config.reset()
    global_config.init_const('structure_start', SimpleNamespace(config=SimpleNamespace(mode='soft_select')))
    try:
        selected, decision = structure_start.select_structure_start_candidate(wrapper, timing='step0')
    finally:
        global_config.reset()
    assert selected is second and decision.selected_candidate_index == 1
    first.complex_paths['AB'] = Path('changed-after-attach.cif')
    selected.complex_paths['AB'] = Path('selected-post-eval.pdb')
    assert selected.clone().candidate_groups[0].candidate_paths == expected_paths
    filtered = selected.clone().filter_by_oligomer(['AB'])
    assert filtered.candidate_groups[0].candidate_paths == (
        (('AB', Path('one-ab.cif')),), (('AB', Path('two-ab.cif')),))
    assert filtered.candidate_groups[0].origin_id == 'run:1'
    assert all(record.sample_identity is None for record in selected.evaluation_records)


def test_conflicting_origin_rejected_before_merge_publishes_metadata():
    one, two, output = scores('AB'), scores('AB'), scores('AB')
    one.candidate_groups = (CandidateGroup(((('AB', Path('one')),),), (1,), origin_id=1),)
    two.candidate_groups = (CandidateGroup(((('AB', Path('two')),),), (1,), origin_id=1),)
    output.post_eval_hook_reports = {'AB': {'previous': True}}
    with pytest.raises(ValueError, match='Conflicting candidate path'):
        merge_evidence_metadata(output, [one, two])
    assert output.post_eval_hook_reports == {'AB': {'previous': True}}
    assert output.candidate_groups is None


def test_attach_rolls_back_if_metadata_publication_fails():
    class FailingScores(StandardScores):
        def __setattr__(self, name, value):
            if name == 'candidate_groups' and value is not None:
                raise RuntimeError('cannot publish groups')
            super().__setattr__(name, value)
    bad = FailingScores(names=['AB'], plddt={'AB': [0.8]},
                        complex_paths={'AB': Path('bad.cif')})
    first = scores('AB')
    wrapper = scores('AB')
    wrapper.candidate_scores = [first, bad]
    with pytest.raises(RuntimeError, match='cannot publish groups'):
        attach_evaluation_records(wrapper, (InputObservation('AB', (), (5,)),),
                                  invocation_id=10, step=1, committed_stage='s',
                                  execution_stage='s', backend_alias='dummy')
    for result in (wrapper, first, bad):
        assert result.evaluation_records is None
        assert result.candidate_groups is None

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
from astrolabe.evaluators.scores import Scores
from astrolabe.post_eval_hooks import rosetta_minimize


def scores(*names):
    return Scores(names=list(names), plddt={n: [0.8] for n in names},
                          complex_paths={n: Path(n + '.cif') for n in names})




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




def test_single_dispatch_selected_candidate_keeps_all_original_sibling_paths(monkeypatch):
    from types import SimpleNamespace
    from astrolabe.core import reference_selection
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
        return reference_selection.ReferenceGateResult(
            gate_active=True, score=float(candidate is second), threshold=0,
            passed=True, comparisons={})
    monkeypatch.setattr(reference_selection, 'evaluate_reference_gate', gate)
    global_config.reset()
    global_config.initializer_state.reference_selection = SimpleNamespace(
        config=SimpleNamespace(mode='soft_select', gate_timing=('step0',))
    )
    try:
        selected, decision = reference_selection.select_reference_candidate(wrapper, timing='step0')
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

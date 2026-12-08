"""Public terminal exports remain readable by the CPU recovery owner."""
import json
from types import SimpleNamespace

import pytest

from astrolabe.design.beam.protein_beam import METRICS, export_results
from astrolabe.design.beam.protein_beam_recovery import _verify_exports


def test_canonical_protein_beam_preserves_main_shared_controls(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from astrolabe.design.repeats import RepeatRun
    import astrolabe.design.beam.protein_beam as beam

    cfg = OmegaConf.create(dict(
        task_name='cpu-routing', seed=11, repeats=1, out_dir=str(tmp_path / 'configured'),
        raw_model_results_dir=None,
        protein_beam=dict(workers=2, in_flight=1, selection='pareto'),
        evaluator=dict(alphafold3=dict(service_socket=None)),
        search=dict(algorithm='protein_beam', width=3, proposals_per_parent=2,
                    max_evaluations=7, proposal_batch_size=4,
                    execution=dict(socket_path=str(tmp_path / 'af3.sock'), workers=2, in_flight=1,
                                   resume=False, retry_interrupted=False)),
    ))
    output = tmp_path / 'effective'

    def dispatch(actual, destination, socket, **execution):
        assert str(destination) == str(output)
        assert socket == str(tmp_path / 'af3.sock')
        assert actual.seed == 29
        assert actual.protein_beam.selection == 'pareto'
        assert {name: actual.protein_beam[name] for name in (
            'width', 'proposals_per_parent', 'max_evaluations', 'proposal_batch_size',
        )} == dict(width=3, proposals_per_parent=2, max_evaluations=7, proposal_batch_size=4)
        assert execution['workers'] == 2 and execution['in_flight'] == 1
        return dict(state='dispatched', controls='verified')

    monkeypatch.setattr(beam, 'run_beam', dispatch)
    result = beam.run_configured_branching(cfg, RepeatRun(index=0, total=1, seed=29, output=output))
    assert result == dict(state='dispatched', controls='verified')


@pytest.mark.parametrize('selection', ['weighted', 'pareto'])
def test_terminal_reporting_and_recovery_preserve_candidate_table(tmp_path, selection):
    record = dict(id=0, parent_id=None, generation=0, sequence='A', status='done', score=1.,
                  structure_path='delivered.pdb', metrics={name: .5 for name in METRICS})
    state = dict(config_hash='cpu-contract', status='complete', budget_complete=True,
                 wall_s=1., beam=[record], records=[record], pending=[])
    settings = {'selection': selection}
    export_results(state, tmp_path, settings, 'raw_sum')
    _verify_exports(SimpleNamespace(protein_beam=settings), tmp_path, state)
    final = json.loads((tmp_path / 'final_beam.json').read_text())
    assert final['beam'] == state['beam']
    if selection == 'pareto':
        assert final['raw_evidence_retention']['availability'] == 'unavailable'
        assert final['raw_evidence_retention']['raw_cleanup']['action'] == 'preserved'
    else:
        assert 'raw_evidence_retention' not in final
    (tmp_path / 'scores.csv').write_text('id,sequence\n')
    with pytest.raises(ValueError, match='exactly its candidates'):
        _verify_exports(SimpleNamespace(protein_beam=settings), tmp_path, state)

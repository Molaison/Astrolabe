"""CPU behavior at the assessment, publication and terminal Pareto boundaries."""
import csv
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.analysis.paper_scores import collect_records
from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.design.configured_sample_confidence import (
    CONFIGURED_SAMPLE_REFERENCE_CODECS,
    read_configured_sample_confidence,
)
from astrolabe.design.store import DataStore
from astrolabe.design.types import key_for
from astrolabe.evaluators.contract import (
    Axis, CoordinateLabel, CoreEvaluation, Metric, SampleKey, SamplePrediction, StatePrediction,
)
from astrolabe.evaluators.evidence import StructureCoordinate
from astrolabe.evaluators.scores import ScoreArtifact, Scores, SourceStructure
from astrolabe.evaluators.structure_output import publish_source_structures
from astrolabe.posthoc.collect import collect_scores
from astrolabe.posthoc.db import get_meta, iter_records, owned_db
from astrolabe.posthoc.filtering import filter_structures, iter_selected_rows
from astrolabe.design.beam.protein_beam import (
    METRICS, capture_pareto_native_samples, export_results, publish_pareto_sample_binding,
)
from astrolabe.design.beam.protein_beam_recovery import _verify_exports


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def collect_assessments(tmp_path, rows, *, structure=False):
    root = tmp_path / 'outputs'
    run = root / 'task' / '001_run'
    write_csv(run / 'scores.csv', rows)
    if structure:
        target = run / 'structures' / 'step_000_AB_model.pdb'
        target.parent.mkdir()
        target.write_text('unbound step-only coordinates\n')
    db = tmp_path / 'assessments.db'
    summary = collect_scores(out_root=root, db_path=db, workers=1, assessment_rows=True,
                             export_csv=tmp_path / 'assessments.csv')
    assert summary['schema_version'] == 4
    return run, db


def test_stage_maxima_keep_ties_and_repeated_reevaluation_rows(tmp_path):
    rows = [dict(step=0, stage='explore', weighted_score=5),
            dict(step=1, stage='explore', weighted_score=5),
            dict(step=1, stage='refine', weighted_score=2),
            dict(step=2, stage='refine', weighted_score=1)]
    run, db = collect_assessments(tmp_path, rows)
    with owned_db(db) as conn:
        observed = list(iter_records(conn, oligo='__step__', include_assessments=True))
        assert [row['source_row'] for row in observed] == [2, 3, 4, 5]
        assert len(list(iter_records(conn, oligo='__step__'))) == 3  # explicit legacy view
        selected = list(iter_selected_rows(conn, prefer_oligo='__step__',
                                          run_selection='best-per-stage-with-ties'))
        assert [row['source_row'] for row in selected] == [2, 3, 4]
    with (tmp_path / 'assessments.csv').open() as handle:
        exported = list(csv.DictReader(handle))
    assert [row['source_row'] for row in exported] == ['2', '3', '4', '5']
    planned = write_csv(tmp_path / 'planned.csv', [dict(unit_id='one', method='cpu', group='g', run_dir=run)])
    summary = collect_records(planned, tmp_path / 'paper.csv')
    assert summary['observed_records'] == 4
    with (tmp_path / 'paper.csv').open() as handle:
        paper = list(csv.DictReader(handle))
    assert [(r['step'], r['stage'], r['source_row']) for r in paper] == [
        ('0', 'explore', '2'), ('1', 'explore', '3'), ('1', 'refine', '4'), ('2', 'refine', '5')]
    assert len({row['record_id'] for row in paper}) == 4
    filtered = filter_structures(db_path=db, filter_expr='weighted_score > 0',
                                 dst_dir=tmp_path / 'selected', prefer_oligo='__step__',
                                 run_selection='best-per-stage-with-ties')
    assert filtered['selected'] == 3
    assert filtered['structure_missing'] == 3
    with owned_db(filtered['out_db']) as conn:
        assert [row['source_row'] for row in iter_records(conn, include_assessments=True)] == [2, 3, 4]


def test_stage_maxima_compare_each_physical_run_separately(tmp_path):
    root = tmp_path / 'outputs'
    original = root / 'task' / '001_run'
    refold = root / 'refold' / '001_run'
    write_csv(original / 'scores.csv', [dict(step=0, stage='s', weighted_score=10)])
    write_csv(refold / 'scores.csv', [dict(step=0, stage='s', weighted_score=1, src_run_dir=original)])
    db = tmp_path / 'assessment.db'
    collect_scores(out_root=root, db_path=db, workers=1, assessment_rows=True)
    with owned_db(db) as conn:
        selected = list(iter_selected_rows(conn, prefer_oligo='__step__',
                                          run_selection='best-per-stage-with-ties'))
        assert {row['run_dir'] for row in selected} == {str(original), str(refold)}


@pytest.mark.parametrize('mode', ['all-passing', 'representative-per-run', 'best-per-stage-with-ties'])
def test_step_only_records_fail_before_filter_can_silently_omit_them(tmp_path, mode):
    _, db = collect_assessments(tmp_path, [dict(step=0, stage='s', weighted_score=1)])
    with pytest.raises(ValueError, match='step-only numerical records'):
        filter_structures(db_path=db, filter_expr='weighted_score > 0', dst_dir=tmp_path / 'filtered',
                          prefer_oligo='AB', run_selection=mode)


def test_ambiguous_assessment_coordinates_never_bind_by_step(tmp_path):
    _, db = collect_assessments(tmp_path, [dict(step=0, stage='a', weighted_score=2),
                                          dict(step=0, stage='b', weighted_score=3)], structure=True)
    with owned_db(db) as conn:
        rows = list(iter_records(conn, include_assessments=True))
        assert len(rows) == 2
        assert all(row['oligo'] == '__step__' and row['structure_path'] is None for row in rows)
        assert all(json.loads(row['metrics_json'])['posthoc_structure_availability'] == 'unavailable'
                   for row in rows)
    with pytest.raises(ValueError, match='step-only'):
        filter_structures(db_path=db, filter_expr='weighted_score > 0', dst_dir=tmp_path / 'filtered')


def test_schema3_stays_readable_but_cannot_claim_lossless_assessments(tmp_path):
    root = tmp_path / 'outputs'
    write_csv(root / 'task' / '001_run' / 'scores.csv', [dict(step=0, stage='s', weighted_score=1)])
    db = tmp_path / 'legacy.db'
    summary = collect_scores(out_root=root, db_path=db, workers=1)
    assert summary['schema_version'] == 3
    with owned_db(db) as conn:
        assert len(list(iter_records(conn))) == 1
        with pytest.raises(ValueError, match='schema 3.*last assessment'):
            list(iter_selected_rows(conn, prefer_oligo='__step__', run_selection='best-per-stage-with-ties'))
    with pytest.raises(ValueError, match='NEW --db path'):
        collect_scores(out_root=root, db_path=db, workers=1, assessment_rows=True)
    with owned_db(db) as conn:
        assert get_meta(conn, key='schema_version') == '3'
        assert len(list(iter_records(conn))) == 1


@pytest.mark.parametrize('bad', [dict(stage='', weighted_score=1), dict(stage='s', weighted_score='nan')])
def test_stage_maxima_reject_missing_stage_or_nonfinite_score(tmp_path, bad):
    _, db = collect_assessments(tmp_path, [dict(step=0, **bad)])
    with owned_db(db) as conn, pytest.raises(ValueError, match='non-empty stage and finite'):
        list(iter_selected_rows(conn, prefer_oligo='__step__', run_selection='best-per-stage-with-ties'))


def test_source_publication_preserves_original_binding_and_rejects_changed_source(tmp_path):
    source = tmp_path / 'original.pdb'
    source.write_text('original source coordinates\n')
    scores = Scores(names=['AB'], complex_paths={'AB': source})
    scores.artifacts.sources = (SourceStructure(ScoreArtifact('AB', source, None, None, None),
                                               StructureCoordinate.read(source), 'imported'),)
    output = tmp_path / 'delivery'
    publish_source_structures(scores, output, step=3)
    assert (output / 'structures' / 'step_003_AB_model.pdb').read_bytes() == source.read_bytes()
    assert scores.artifacts.structures['AB'] == source
    source.write_text('changed source\n')
    with pytest.raises(ValueError, match='Original source coordinates changed'):
        publish_source_structures(scores, output, step=4)
    assert not (output / 'structures' / 'step_004_AB_model.pdb').exists()


PDB = ('ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C  \n'
       'ATOM      2  CA  GLY B   1       4.000   0.000   0.000  1.00 80.00           C  \nEND\n')


@pytest.fixture
def native_records(tmp_path):
    """Run the real sample capture/persistence with an explicit CPU Core producer."""
    global_config.reset()
    global_config.design_state.protomers.update({
        name: SimpleNamespace(sequence=seq, length=1, segment_refs=(SimpleNamespace(name=f'{name}_segment'),),
                              components_slices=(slice(0, 1),))
        for name, seq in [('A', 'A'), ('B', 'G')]})
    root = tmp_path / 'beam'
    context = key_for(('native-comparison/v1', 'fixture-contract')).digest
    folds = {'AB': Input(name='AB', chains=(ProteinChain(id='A', sequence='A', ptms=()),
                                           ProteinChain(id='B', sequence='G', ptms=())), rng_seeds=(7,))}
    axis = Axis('residue', (CoordinateLabel('A', 1), CoordinateLabel('B', 1)))
    records = []
    # A and B are incomparable; C is strictly dominated; D ties A even with the same sequence.
    objectives = [(2, .8, .8, 2, 2), (1, .6, .8, 2, 2), (3, .5, .5, 3, 3), (2, .8, .8, 2, 2)]
    for i, values in enumerate(objectives):
        directory = root / 'candidates' / f'{i:06d}'
        directory.mkdir(parents=True)
        delivered = directory / 'model.pdb'
        delivered.write_text(PDB)
        raw_root = root / 'workers' / 'cpu-owner' / 'raw_model_results'
        native_path = raw_root / 'af3' / f'step_{i:03d}_AB'
        native_path.mkdir(parents=True)
        (native_path / 'native.txt').write_text(f'original native output {i}')
        core_samples = raw_root / 'af3' / 'core_samples' / f'core-{i}'
        (core_samples / 'state-0').mkdir(parents=True)
        data = DataStore(directory / 'native_samples')
        task = dict(prediction_request_id=f'request-{i}', comparison_context=context)

        class CPUProducer:
            def evaluate_core(self, request):
                # No sample_directory override: preserve main's Core input path.
                assert request.request_id == task['prediction_request_id']
                coordinates = core_samples / 'state-0' / 'sample.pdb'
                coordinates.write_text(PDB)
                sample = SampleKey('native-0', 7)
                metrics = (Metric('plddt', np.array([80., 90.]), 'percent', (axis,)),
                           Metric('pae', np.array([[0., 2.], [3., 0.]]), 'angstrom', (axis, axis)))
                scores = Scores(names=['AB'], complex_paths={'AB': delivered})
                return CoreEvaluation(request.request_id, scores,
                                      (StatePrediction('AB', (SamplePrediction(sample, coordinates, metrics),), sample),), ())

        scores, sample_directories = capture_pareto_native_samples(CPUProducer(), folds, task, data)
        assert sample_directories == [str(core_samples)]
        candidate = SimpleNamespace(identity=key_for(('candidate', i)), system=key_for(('system', 'AB')))
        evidence = publish_pareto_sample_binding(scores, candidate, task, data, producer='af3')
        assert evidence['availability'] == 'present', (evidence.get('reason'), evidence['samples'])
        snapshot = directory / 'scores.pkl'
        snapshot.write_bytes(pickle.dumps(scores))
        records.append(dict(id=i, parent_id=None if i == 0 else 0, generation=0 if i == 0 else 1,
                            sequence='A', status='done', score=float(4-i), metrics=dict(zip(METRICS, values)),
                            snapshot=str(snapshot), structure_path=str(delivered),
                            candidate_identity=candidate.identity.digest, system_identity=candidate.system.digest,
                            producer='af3', raw_store_root=str(data.root), raw_directory=str(raw_root),
                            native_raw_path=str(native_path), native_sample_directories=sample_directories,
                            raw_evidence=evidence, **task))
    state = dict(config_hash='fixture-contract', status='complete', budget_complete=True, wall_s=1.,
                 records=records, beam=[records[0]], pending=[])
    yield root, state
    global_config.reset()


def test_pareto_incomparable_tied_frontier_and_selective_dominated_raw_cleanup(native_records):
    root, state = native_records
    export_results(state, root, {'selection': 'pareto'}, 'raw_sum')
    archive = json.loads((root / 'pareto_archive.json').read_text())
    assert {r['id'] for r in archive} == {0, 1, 3}
    final = json.loads((root / 'final_beam.json').read_text())
    assert final['raw_evidence_retention']['availability'] == 'present'
    assert final['raw_evidence_retention']['raw_cleanup']['action'] == 'pruned'
    for record in state['records']:
        kept = record['id'] != 2
        assert Path(record['native_raw_path']).exists() == kept
        assert Path(record['raw_store_root']).exists() == kept
        assert all(Path(path).exists() == kept for path in record['native_sample_directories'])
        assert Path(record['snapshot']).is_file() and Path(record['structure_path']).is_file()
        if kept:
            data = DataStore(Path(record['raw_store_root']))
            for codec in CONFIGURED_SAMPLE_REFERENCE_CODECS:
                data.register(codec)
            scores = pickle.loads(Path(record['snapshot']).read_bytes())
            raw, _, _ = read_configured_sample_confidence(scores, data, request_id=record['prediction_request_id'])
            assert raw.states[0].samples[0].key == SampleKey('native-0', 7)
            assert data.get(raw.states[0].samples[0].coordinates.content) == PDB.encode()
    # Re-export/recovery must consume the retained closure after dominated Raw is gone.
    export_results(state, root, {'selection': 'pareto'}, 'raw_sum')
    _verify_exports(SimpleNamespace(protein_beam={'selection': 'pareto'}), root, state)


@pytest.mark.parametrize('gap', ['missing', 'partial', 'request', 'coordinate'])
def test_pareto_incomplete_evidence_preserves_all_raw(native_records, gap):
    root, state = native_records
    first = state['records'][0]
    if gap == 'missing':
        first.pop('raw_evidence')
    elif gap == 'partial':
        first['raw_evidence']['availability'] = 'partial'
    elif gap == 'request':
        first['raw_evidence']['request_id'] = 'another-request'
    else:
        data = DataStore(Path(first['raw_store_root']))
        for codec in CONFIGURED_SAMPLE_REFERENCE_CODECS:
            data.register(codec)
        scores = pickle.loads(Path(first['snapshot']).read_bytes())
        raw, _, _ = read_configured_sample_confidence(scores, data, request_id=first['prediction_request_id'])
        # Targeted loss of a real persisted coordinate simulates an incomplete capture.
        data._path_for(raw.states[0].samples[0].coordinates.content).unlink()
    export_results(state, root, {'selection': 'pareto'}, 'raw_sum')
    final = json.loads((root / 'final_beam.json').read_text())
    assert final['raw_evidence_retention']['availability'] == 'partial'
    assert final['raw_evidence_retention']['raw_cleanup']['action'] == 'preserved'
    assert all(Path(r['native_raw_path']).exists() and Path(r['raw_store_root']).exists()
               for r in state['records'])


@pytest.mark.parametrize('boundary', ['pending', 'foreign_path'])
def test_pareto_cleanup_requires_terminal_state_and_explicit_owned_paths(native_records, boundary, tmp_path):
    root, state = native_records
    if boundary == 'pending':
        state['pending'] = [dict(id=4, status='unknown')]
    else:
        foreign = tmp_path / 'foreign'
        foreign.mkdir()
        (foreign / 'keep').write_text('unowned')
        state['records'][2]['raw_store_root'] = str(foreign)
    export_results(state, root, {'selection': 'pareto'}, 'raw_sum')
    final = json.loads((root / 'final_beam.json').read_text())
    assert final['raw_evidence_retention']['raw_cleanup']['action'] == 'preserved'
    assert all(Path(r['native_raw_path']).exists() for r in state['records'])

"""Original RF3 objective and retained-root contracts; no model inference."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, Ligand, ProteinChain
from astrolabe.core.runtime_context import ActiveRuntimeContext, use_runtime_context
from astrolabe.evaluators.contract import (
    Axis, CoordinateLabel, CoreEvaluation, EvaluationRequest, Metric, SampleKey, SamplePrediction, StatePrediction,
)
from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs
from astrolabe.evaluators.ligand_sample_metrics import ligand_sample_metrics, score_metrics, score_prediction
from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator
from astrolabe.evaluators.scores import OverallScores, PerResidueScores, ResiduePairScores, ScoreArtifacts, Scores
from astrolabe.losses.confidence import ligand_sample_weighted_score
from astrolabe.losses.interaction import _structure_model_from_file


class NoInference:
    def __init__(self):
        self.calls = 0

    def submit(self, request):
        self.calls += 1
        raise AssertionError("A retained initial sample must not invoke the model")


@pytest.fixture
def native_case(tmp_path):
    source = os.environ.get('ASTROLABE_TEST_ZBV_REQUEST')
    if not source:
        pytest.skip('Set ASTROLABE_TEST_ZBV_REQUEST to qualify the retained native sample')
    request = json.loads(Path(source).read_text())
    config = request['evaluator']['rf3']
    definition = Path(request['nonstandard_residues']['aliases']['ZBV']['source']['value']).read_text()
    fold = CoreInput(name='AB', chains=(ProteinChain(id='A', sequence=request['seqs']['A'], ptms=()),
                                       Ligand(id='B', ccd_ids=('ZBV',))),
                     rng_seeds=(request['seed'],), user_ccd=definition,
                     bonded_atom_pairs=((('A', 13, 'SG'), ('B', 1, 'CAB')),))
    state = global_config.RuntimeState()
    state.get_owner('current_run_state').step = 0
    state.get_owner('runtime_resources').out_dir = tmp_path / 'native'
    runner = NoInference()
    evaluator = RoseTTAFold3Evaluator(runner, tmp_path / 'rf3', config)
    with use_runtime_context(ActiveRuntimeContext.from_runtime_context(state)):
        yield request, config, fold, evaluator, runner


def test_real_retained_root_uses_public_sample_loss_entry(native_case, tmp_path):
    request, config, fold, evaluator, runner = native_case
    scores = evaluator.evaluate_for_sample_loss(EvaluationRequest({'AB': fold}))
    initial = config['initial_sample']
    records = json.loads((Path(initial['request_dir']) / 'ligand_sample_scores.json').read_text())
    row = next(row for row in records['samples'] if row['sample_id'] == initial['sample_id'])
    assert ligand_sample_weighted_score(scores) == {'AB': row['metrics']['weighted_score']}
    assert runner.calls == 0
    evidence = scores.sample_loss_evidence['AB'].prediction
    assert evidence.selected.native_id == initial['sample_id']
    assert len(evidence.samples) == 1
    assert evidence.samples[0].structure.read_bytes() == Path(initial['structure_path']).read_bytes()
    assert not any(metric.name == 'pae' for metric in evidence.samples[0].metrics)

    changed = replace(fold, chains=(replace(fold.protein_chains[0], sequence='A' + request['seqs']['A'][1:]), fold.ligands[0]))
    with pytest.raises(ValueError, match='protein sequences'):
        evaluator.evaluate_for_sample_loss(EvaluationRequest({'AB': changed}))
    wrong = tmp_path / 'changed.cif'
    wrong.write_bytes(Path(initial['structure_path']).read_bytes() + b'\n')
    changed_config = {**config, 'initial_sample': {**initial, 'structure_path': str(wrong)}}
    evaluator = RoseTTAFold3Evaluator(runner, tmp_path / 'wrong', changed_config)
    with pytest.raises(ValueError, match='differs from the recorded native sample'):
        evaluator.evaluate_for_sample_loss(EvaluationRequest({'AB': fold}))
    assert runner.calls == 0


def _score_input(samples):
    return SimpleNamespace(names=['AB'], sample_loss_evidence={
        'AB': SimpleNamespace(prediction=StatePrediction('AB', tuple(samples)))})


def test_original_valid_sample_mean_and_unavailable_are_distinct():
    samples = [SamplePrediction(SampleKey(str(i)), metrics=score_metrics({'weighted_score': value}, valid=valid))
               for i, (value, valid) in enumerate(((.2, True), (.9, False), (.6, True)))]
    assert ligand_sample_weighted_score(_score_input(samples)) == {'AB': pytest.approx(.4)}
    with pytest.raises(ValueError, match='No valid native'):
        ligand_sample_weighted_score(_score_input([samples[1]]))
    with pytest.raises(ValueError, match='requires native sample evidence'):
        ligand_sample_weighted_score(SimpleNamespace(names=['AB']))


def test_bound_scores_provenance_enforced_for_ligand_sample_weighted_score(tmp_path):
    fold = CoreInput(
        name='AB',
        chains=(ProteinChain(id='A', sequence='ACDEFGHIKLMNPQRSTVWY', ptms=()), Ligand(id='B', ccd_ids=('ATP',))),
        rng_seeds=(7,),
    )
    paths = []
    for index in range(3):
        cif = tmp_path / f'sample-{index}.cif'
        cif.write_text(f'# sample {index}\n')
        paths.append(cif)
    samples = tuple(
        SamplePrediction(SampleKey(f'seed-7_sample-{i}', 7), paths[i],
                         score_metrics({'weighted_score': value}, valid=valid))
        for i, (value, valid) in enumerate(((.25, True), (.95, False), (.75, True)))
    )
    prediction = StatePrediction('AB', samples, samples[0].key)
    scores = Scores(
        names=['AB'],
        overall=OverallScores(),
        per_residue=PerResidueScores(),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(structures={'AB': paths[0]}),
    )
    scores.bind_producer('rf3', 'req-1')
    bound = bind_sample_loss_evidence(
        CoreEvaluation('req-1', scores, (prediction,), ()),
        observe_evaluation_inputs({'AB': fold}),
    )
    assert ligand_sample_weighted_score(bound) == {'AB': pytest.approx(.5)}

    # Reject non-present status masquerading as valid observation.
    tampered = bound.clone()
    tampered.overall.native = tuple(
        replace(record, availability='partial') if record.metric.name == 'ligand_sample_weighted_score' else record
        for record in tampered.overall.native
    )
    with pytest.raises(ValueError, match='Missing qualified RF3 ligand score'):
        ligand_sample_weighted_score(tampered)

    # Reject score bound to a different artifact path.
    other = tmp_path / 'other.cif'
    other.write_text('# other\n')
    wrong_artifact = bound.clone()
    wrong_artifact.overall.native = tuple(
        replace(record, artifact=replace(record.artifact, path=other)) if record.artifact is not None else record
        for record in wrong_artifact.overall.native
    )
    with pytest.raises(ValueError, match='original sample coordinates'):
        ligand_sample_weighted_score(wrong_artifact)


def test_original_geometry_formula_on_real_pose_with_controlled_confidence(native_case, tmp_path):
    _, config, fold, _, _ = native_case
    source = Path(config['initial_sample']['structure_path'])
    model = _structure_model_from_file(source)
    atoms = tuple(CoordinateLabel('B', residue.id[1], atom.name)
                  for residue in model['B'] for atom in residue if atom.element not in {'H', 'D'})
    tokens = Axis('token', (CoordinateLabel('A', 1), CoordinateLabel('B', 1, 'CAB')))
    native = (Metric('atom_plddt', np.full(len(atoms), .8), 'fraction', (Axis('atom', atoms),)),
              Metric('pae', np.zeros((2, 2)), 'angstrom', (tokens, tokens)),
              Metric('reference_frame_mask', np.ones(2, dtype=bool), 'boolean', (tokens,)))
    sample = SamplePrediction(SampleKey('controlled-confidence'), source, native)
    metrics = ligand_sample_metrics(sample, config=config['sample_scoring'])
    assert metrics['ligand_plddt'] == pytest.approx(80.)
    assert metrics['ligand_ipsae_min'] == pytest.approx(1.)
    # Retained native receipt supplies independent expected geometry values.
    records = json.loads((Path(config['initial_sample']['request_dir']) / 'ligand_sample_scores.json').read_text())
    expected = next(row['metrics'] for row in records['samples'] if row['sample_id'] == config['initial_sample']['sample_id'])
    assert metrics['ligand_pose_rmsd'] == pytest.approx(expected['ligand_pose_rmsd'], abs=1e-10)
    assert metrics['protein_backbone_rmsd'] == pytest.approx(expected['protein_backbone_rmsd'], abs=1e-10)
    weighted = (.8 + 1. + 1/(1+(expected['ligand_pose_rmsd']/5)**2)
                + 1/(1+(expected['protein_backbone_rmsd']/2)**2))/4
    assert metrics['weighted_score'] == pytest.approx(weighted, abs=1e-12)
    bad = replace(sample, metrics=native[:-1] + (replace(native[-1], values=np.zeros(2, dtype=bool)),))
    with pytest.raises(ValueError, match='valid alignment frame'):
        ligand_sample_metrics(bad, config=config['sample_scoring'])
    samples = tuple(replace(sample, key=SampleKey(f'sample-{i}')) for i in range(3))
    result = score_prediction(StatePrediction('AB', samples),
        {sample.key: {'has_clash': i == 1} for i, sample in enumerate(samples)},
        fold, {**config['sample_scoring'], 'sample_count': 3}, tmp_path)
    assert ligand_sample_weighted_score(_score_input(result.samples)) == {'AB': pytest.approx(weighted)}
    receipt = json.loads((tmp_path / 'ligand_sample_scores.json').read_text())
    assert [row['valid'] for row in receipt['samples']] == [True, False, True]


def test_retained_metadata_stripped_from_both_rf3_engine_configs():
    from astrolabe.evaluators.wrappers import rf3, rf3_daemon

    cfg = {
        "samples": 5,
        "recycles": 10,
        "diffusion_steps": 50,
        "sample_scoring": {"reference_structure_path": "/tmp/ref.cif", "atom_mappings": [{"C1": "C1"}]},
        "initial_sample": {"structure_path": "/tmp/init.cif", "request_dir": "/tmp/req", "sample_id": "seed-1_sample-0"},
    }
    request_only = {"sample_scoring", "initial_sample"}
    engine = rf3._engine_config(cfg)
    assert not request_only.intersection(engine)
    assert request_only <= rf3_daemon._REQUEST_ONLY_META_KEYS
    assert engine["samples"] == 5 and engine["recycles"] == 10 and engine["diffusion_steps"] == 50
    assert request_only <= cfg.keys()


def test_rf3_evaluator_validates_sample_scoring_and_untemplated_guard(tmp_path):
    with pytest.raises(ValueError, match="reference_structure_path"):
        RoseTTAFold3Evaluator(object(), tmp_path, {"sample_scoring": {}})
    with pytest.raises(ValueError, match="sample_count must equal"):
        RoseTTAFold3Evaluator(object(), tmp_path, {
            "samples": 3,
            "sample_scoring": {
                "reference_structure_path": str(tmp_path / "ref.cif"),
                "atom_mappings": [{"C1": "C1"}],
                "sample_count": 5,
            },
        })
    evaluator = RoseTTAFold3Evaluator(object(), tmp_path, {
        "samples": 5,
        "require_untemplated_sequence": True,
        "template_selection": [],
        "sample_scoring": {
            "reference_structure_path": str(tmp_path / "ref.cif"),
            "atom_mappings": [{"C1": "C1"}],
            "sample_count": 5,
        },
    })
    fold = CoreInput(name="AB", chains=(ProteinChain(id="A", sequence="ACDE", ptms=()),), rng_seeds=(1,))
    with pytest.raises(ValueError, match="no sample_scoring"):
        evaluator.prepare_input({"AB": fold}, runtime_config={"step": 0})


def test_retained_metadata_does_not_reach_inference_engine():
    from astrolabe.evaluators.wrappers import rf3, rf3_daemon

    source = os.environ.get("ASTROLABE_TEST_ZBV_REQUEST")
    if not source:
        pytest.skip("Provide the retained ZBV request")
    cfg = json.loads(Path(source).read_text())["evaluator"]["rf3"]
    request_only = {"sample_scoring", "initial_sample"}
    assert request_only <= cfg.keys()
    engine = rf3._engine_config(cfg)
    assert not request_only.intersection(engine)
    assert request_only <= rf3_daemon._REQUEST_ONLY_META_KEYS
    assert engine["samples"] == 5 and engine["recycles"] == 10 and engine["diffusion_steps"] == 50
    assert request_only <= cfg.keys()


def test_weighted_ligand_score_requests_native_sample_evidence_only_for_its_states():
    from astrolabe.config.loss_config import loss_needs_sample_evidence
    from astrolabe.config.loss_metadata import loss_requires_pyrosetta

    loss = {"_type": "ligand_sample_weighted_score"}
    assert loss_needs_sample_evidence(loss, {"AB"})
    assert loss_needs_sample_evidence({**loss, "_for": "AB"}, {"A", "AB"})
    assert not loss_needs_sample_evidence({**loss, "_for": "AB"}, {"A"})
    assert not loss_needs_sample_evidence({"_type": "unrelated"}, {"AB"})
    assert not loss_requires_pyrosetta("ligand_sample_weighted_score", {})

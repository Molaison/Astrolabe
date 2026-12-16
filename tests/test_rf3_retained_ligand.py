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

    # Reject mixed producers across sample 0 vs sample 2 in the same assembly.
    mixed_producer = bound.clone()
    mixed_producer.overall.native = tuple(
        replace(
            record,
            producer='other_rf3',
            artifact=(
                replace(record.artifact, producer='other_rf3')
                if record.artifact is not None else None
            ),
        ) if record.sample == samples[2].key else record
        for record in mixed_producer.overall.native
    )
    with pytest.raises(ValueError, match='Mixed RF3 ligand sample producer'):
        ligand_sample_weighted_score(mixed_producer)

    # Reject mixed producer_kind across samples in the same assembly.
    mixed_kind = bound.clone()
    mixed_kind.overall.native = tuple(
        replace(record, producer_kind='posthoc') if record.sample == samples[2].key else record
        for record in mixed_kind.overall.native
    )
    with pytest.raises(ValueError, match='Mixed RF3 ligand sample producer'):
        ligand_sample_weighted_score(mixed_kind)

    # Reject duplicate ScoreObservation for the same (sample, metric_name) instead of overwriting.
    first_weighted = next(
        r for r in bound.overall.native
        if r.sample == samples[0].key and r.metric.name == 'ligand_sample_weighted_score'
    )
    dup_obs = bound.clone()
    dup_obs.overall.native = dup_obs.overall.native + (
        replace(first_weighted, metric=replace(first_weighted.metric, values=0.99)),
    )
    with pytest.raises(ValueError, match='Duplicate RF3 ligand observation'):
        ligand_sample_weighted_score(dup_obs)

    # Reject unbound sample with sample.structure is None on the Scores path.
    none_struct = bound.clone()
    item = none_struct.sample_loss_evidence['AB']
    broken_samples = (replace(item.prediction.samples[0], structure=None), *item.prediction.samples[1:])
    none_struct.sample_loss_evidence['AB'] = replace(
        item, prediction=replace(item.prediction, samples=broken_samples)
    )
    with pytest.raises(ValueError, match='requires bound sample coordinates'):
        ligand_sample_weighted_score(none_struct)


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
    samples = tuple(
        replace(sample, key=SampleKey(f'seed-{fold.rng_seeds[0]}_sample-{i}', fold.rng_seeds[0]))
        for i in range(3)
    )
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


_SYNTHETIC_CCD = """data_LIG
_chem_comp.id LIG
_chem_comp.name 'Synthetic test ligand'
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_leaving_atom_flag
LIG C1 C N
LIG C2 C N
LIG O1 O N
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C1 C2 SING
LIG C2 O1 SING
"""


def _write_synthetic_complex_cif(
    path: Path,
    *,
    n_res: int = 22,
    include_ligand: bool = True,
    ligand_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    lines = [
        "data_synth",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 1
    for i in range(1, n_res + 1):
        angle = i * 1.7453292519943295
        x = 2.3 * float(np.cos(angle))
        y = 2.3 * float(np.sin(angle))
        z = 1.5 * i
        lines.append(
            f"ATOM {serial} C CA . ALA A 1 {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {i} ALA A CA 1"
        )
        serial += 1
    if include_ligand:
        dx, dy, dz = ligand_shift
        for atom_id, elem, (lx, ly, lz) in (
            ("C1", "C", (6.0 + dx, 0.0 + dy, 10.0 + dz)),
            ("C2", "C", (7.5 + dx, 0.0 + dy, 10.0 + dz)),
            ("O1", "O", (8.2 + dx, 1.2 + dy, 10.0 + dz)),
        ):
            lines.append(
                f"HETATM {serial} {elem} {atom_id} . LIG B 2 1 ? {lx:.3f} {ly:.3f} {lz:.3f} 1.00 90.00 1 LIG B {atom_id} 1"
            )
            serial += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _synthetic_sample_metrics(structure_path: Path):
    atoms = tuple(CoordinateLabel("B", 1, name) for name in ("C1", "C2", "O1"))
    tokens = Axis("token", (CoordinateLabel("A", 1), CoordinateLabel("B", 1, "C1")))
    return (
        Metric("atom_plddt", np.full(len(atoms), 0.85), "fraction", (Axis("atom", atoms),)),
        Metric("pae", np.zeros((2, 2)), "angstrom", (tokens, tokens)),
        Metric("reference_frame_mask", np.ones(2, dtype=bool), "boolean", (tokens,)),
    )


def test_rf3_diffusion_batch_size_and_sample_identity_verification(tmp_path):
    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")
    scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 3,
    }

    # Canonicalized diffusion_batch_size is respected without requiring legacy 'samples'.
    ev = RoseTTAFold3Evaluator(object(), tmp_path / "ev_ok", {"diffusion_batch_size": 3, "sample_scoring": scoring})
    assert ev is not None

    with pytest.raises(ValueError, match="sample_count must equal"):
        RoseTTAFold3Evaluator(object(), tmp_path / "ev_bad", {"diffusion_batch_size": 2, "sample_scoring": scoring})

    with pytest.raises(ValueError, match="conflicts with samples"):
        RoseTTAFold3Evaluator(
            object(),
            tmp_path / "ev_conflict",
            {"diffusion_batch_size": 3, "samples": 5, "sample_scoring": scoring},
        )

    # score_prediction expects 1 executed seed (not len(fold.rng_seeds) * sample_count)
    # and enforces unique canonical (seed, index) sample identities.
    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7, 11),
    )
    sample_cif = _write_synthetic_complex_cif(tmp_path / "sample.cif")
    native = _synthetic_sample_metrics(sample_cif)
    good_samples = tuple(
        SamplePrediction(SampleKey(f"seed-7_sample-{i}", 7), sample_cif, native) for i in range(3)
    )
    summaries = {s.key: {"has_clash": False} for s in good_samples}
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    scored = score_prediction(
        StatePrediction("AB", good_samples, good_samples[0].key),
        summaries, fold, scoring, good_dir, expected_seed=7,
    )
    assert len(scored.samples) == 3

    # Reject duplicate (seed, index).
    dup_samples = (good_samples[0], good_samples[0], good_samples[1])
    with pytest.raises(ValueError, match="duplicate native sample"):
        score_prediction(
            SimpleNamespace(state="AB", samples=dup_samples),
            summaries, fold, scoring, tmp_path / "dup", expected_seed=7,
        )

    # Reject foreign seed.
    foreign_samples = tuple(
        SamplePrediction(SampleKey(f"seed-99_sample-{i}", 99), sample_cif, native) for i in range(3)
    )
    with pytest.raises(ValueError, match="expected seed 7, got 99"):
        score_prediction(
            StatePrediction("AB", foreign_samples, foreign_samples[0].key),
            {s.key: {"has_clash": False} for s in foreign_samples},
            fold, scoring, tmp_path / "foreign", expected_seed=7,
        )

    # Reject mixed seeds across samples.
    mixed_samples = (
        good_samples[0],
        SamplePrediction(SampleKey("seed-11_sample-1", 11), sample_cif, native),
        good_samples[2],
    )
    with pytest.raises(ValueError, match="one executed seed"):
        score_prediction(
            StatePrediction("AB", mixed_samples, mixed_samples[0].key),
            {s.key: {"has_clash": False} for s in mixed_samples},
            fold, scoring, tmp_path / "mixed", expected_seed=7,
        )

    # Reject non-contiguous/foreign sample index.
    bad_idx_samples = (
        good_samples[0],
        good_samples[1],
        SamplePrediction(SampleKey("seed-7_sample-5", 7), sample_cif, native),
    )
    with pytest.raises(ValueError, match="sample indices 0..2"):
        score_prediction(
            StatePrediction("AB", bad_idx_samples, bad_idx_samples[0].key),
            {s.key: {"has_clash": False} for s in bad_idx_samples},
            fold, scoring, tmp_path / "bad_idx", expected_seed=7,
        )


def test_rf3_sample_scoring_scoped_to_ligand_assemblies_only(tmp_path):
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerResponse

    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")

    class _MultiAssemblyRunner:
        def __init__(self, *, clash_complex: bool = False):
            self.clash_complex = clash_complex

        def submit(self, request):
            seed = request.rf3_overrides.get("seed", 7)
            job = request.request_id
            out_dir = request.output_dir
            is_complex = job.endswith("_AB")
            rows = ["seed,sample,ranking_score"]
            first_model = None
            first_summary = None
            first_conf = None
            for idx in range(2):
                sid = f"seed-{seed}_sample-{idx}"
                sdir = out_dir / job / sid
                sdir.mkdir(parents=True, exist_ok=True)
                model_cif = _write_synthetic_complex_cif(
                    sdir / f"{job}_{sid}_model.cif", include_ligand=is_complex,
                )
                summary_path = sdir / f"{job}_{sid}_summary_confidences.json"
                summary_path.write_text(
                    json.dumps({
                        "ranking_score": 0.9 - 0.1 * idx,
                        "ptm": 0.85,
                        "iptm": 0.8 if is_complex else 0.0,
                        "overall_plddt": 0.85,
                        "has_clash": bool(self.clash_complex and is_complex),
                    })
                )
                native_atoms = [["A", r, "CA"] for r in range(1, 23)]
                atom_plddts = [85.0 for _ in range(22)]
                native_tokens = [
                    {"chain_id": "A", "residue_id": r, "atom_ids": ["CA"]}
                    for r in range(1, 23)
                ]
                if is_complex:
                    for atom_name in ("C1", "C2", "O1"):
                        native_atoms.append(["B", 1, atom_name])
                        atom_plddts.append(90.0)
                        native_tokens.append({"chain_id": "B", "residue_id": 1, "atom_ids": [atom_name]})
                n_tok = len(native_tokens)
                conf_path = sdir / f"{job}_{sid}_confidences.json"
                conf_path.write_text(
                    json.dumps({
                        "atom_plddts": atom_plddts,
                        "atom_plddt_scale": 100.0,
                        "pae": [[0.5] * n_tok for _ in range(n_tok)],
                        "token_has_frame": [True] * n_tok,
                        "native_atoms": native_atoms,
                        "native_tokens": native_tokens,
                    })
                )
                if first_model is None:
                    first_model = model_cif
                    first_summary = summary_path
                    first_conf = conf_path
                rows.append(f"{seed},{idx},{0.9 - 0.1 * idx}")
            ranking = out_dir / job / f"{job}_ranking_scores.csv"
            ranking.write_text("\n".join(rows) + "\n")
            return RF3RunnerResponse(
                request_id=job,
                status="success",
                output_dir=out_dir,
                predicted_structure_path=first_model,
                summary_confidence_path=first_summary,
                confidences_path=first_conf,
                ranking_scores_path=ranking,
                summary_confidences={"ptm": 0.85, "overall_plddt": 0.85},
            )

    cfg = {
        "diffusion_batch_size": 2,
        "sample_scoring": {
            "reference_structure_path": str(ref_cif),
            "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
            "sample_count": 2,
            "ligand_ccd": "LIG",
        },
    }
    fold_a = CoreInput(name="A", chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()),), rng_seeds=(7,))
    fold_ab = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
    )
    evaluator = RoseTTAFold3Evaluator(_MultiAssemblyRunner(clash_complex=False), tmp_path / "rf3_multi", cfg)
    scores, predictions = evaluator._evaluate_core_projected({"A": fold_a, "AB": fold_ab}, {"step": 1})
    by_state = {pred.state: pred for pred in predictions}
    assert set(by_state) == {"A", "AB"}
    assert not any(m.name == "ligand_sample_weighted_score" for s in by_state["A"].samples for m in s.metrics)
    assert all(
        any(m.name == "ligand_sample_weighted_score" for m in s.metrics)
        for s in by_state["AB"].samples
    )

    # Target ligand assembly with 0 valid samples (all clashed) still fails loudly.
    failing_eval = RoseTTAFold3Evaluator(_MultiAssemblyRunner(clash_complex=True), tmp_path / "rf3_clash", cfg)
    with pytest.raises(ValueError, match="no valid native sample"):
        failing_eval._evaluate_core_projected({"A": fold_a, "AB": fold_ab}, {"step": 1})


def test_initial_sample_rejects_untemplated_bypass_and_stale_scoring_target(tmp_path):
    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref_r1.cif", ligand_shift=(0.0, 0.0, 0.0))
    shifted_ref_cif = _write_synthetic_complex_cif(tmp_path / "ref_r2.cif", ligand_shift=(4.0, 0.0, 0.0))

    req_dir = tmp_path / "step_000_AB"
    sample_id = "seed-7_sample-0"
    sample_dir = req_dir / req_dir.name / sample_id
    retained_cif = _write_synthetic_complex_cif(sample_dir / f"{req_dir.name}_{sample_id}_model.cif")

    # Recorded metrics computed against ref_r1 (0.0 RMSD on both backbone and ligand).
    plddt, ipsae, lig_rmsd, bb_rmsd = 85.0, 0.9, 0.0, 0.0
    weighted = (plddt / 100.0 + ipsae + 1.0 + 1.0) / 4.0
    (req_dir / "ligand_sample_scores.json").write_text(json.dumps({
        "oligo": "AB",
        "protein_sequences": {"A": "A" * 22},
        "definition": "rf3_ligand_four_term_911290ce",
        "samples": [{
            "sample_id": sample_id,
            "valid": True,
            "structure_path": str(retained_cif.resolve()),
            "metrics": {
                "ligand_plddt": plddt,
                "ligand_ipsae_min": ipsae,
                "ligand_pose_rmsd": lig_rmsd,
                "protein_backbone_rmsd": bb_rmsd,
                "weighted_score": weighted,
            },
        }],
    }))
    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        user_ccd=_SYNTHETIC_CCD,
    )
    base_cfg = {
        "diffusion_batch_size": 1,
        "sample_scoring": {
            "reference_structure_path": str(ref_cif),
            "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
            "sample_count": 1,
        },
        "initial_sample": {
            "structure_path": str(retained_cif),
            "request_dir": str(req_dir),
            "sample_id": sample_id,
        },
    }

    state = global_config.RuntimeState()
    state.get_owner("current_run_state").step = 0
    state.get_owner("runtime_resources").out_dir = tmp_path / "run_out"
    runner = NoInference()
    with use_runtime_context(ActiveRuntimeContext.from_runtime_context(state)):
        # Valid matching target succeeds with 0 inference calls.
        ok_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_ok", base_cfg)
        scores = ok_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert ligand_sample_weighted_score(scores) == {"AB": pytest.approx(weighted)}
        assert runner.calls == 0

        # require_untemplated_sequence + sample_scoring fails at step 0 instead of bypassing.
        bypass_cfg = {**base_cfg, "require_untemplated_sequence": True, "template_selection": []}
        bypass_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_bypass", bypass_cfg)
        with pytest.raises(ValueError, match="no sample_scoring"):
            bypass_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Changing reference_structure_path (stale target) rejects retained initial_sample at step 0.
        stale_ref_cfg = {
            **base_cfg,
            "sample_scoring": {**base_cfg["sample_scoring"], "reference_structure_path": str(shifted_ref_cif)},
        }
        stale_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_stale_ref", stale_ref_cfg)
        with pytest.raises(ValueError, match="do not match the current sample_scoring target"):
            stale_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Changing atom_mappings (swapping C1/C2 changes ligand pose RMSD) rejects retained initial_sample.
        swapped_map_cfg = {
            **base_cfg,
            "sample_scoring": {
                **base_cfg["sample_scoring"],
                "atom_mappings": [{"C1": "C2", "C2": "C1", "O1": "O1"}],
            },
        }
        swapped_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_swapped_map", swapped_map_cfg)
        with pytest.raises(ValueError, match="do not match the current sample_scoring target"):
            swapped_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Legacy receipt without scoring_target still enforces step-0 target filtering on ligand_ccd and assemblies.
        wrong_ccd_cfg = {
            **base_cfg,
            "sample_scoring": {**base_cfg["sample_scoring"], "ligand_ccd": "ATP"},
        }
        wrong_ccd_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_wrong_ccd", wrong_ccd_cfg)
        with pytest.raises(ValueError, match="does not match sample_scoring target filtering"):
            wrong_ccd_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        wrong_asm_cfg = {
            **base_cfg,
            "sample_scoring": {**base_cfg["sample_scoring"], "assemblies": ["AC"]},
        }
        wrong_asm_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_wrong_asm", wrong_asm_cfg)
        with pytest.raises(ValueError, match="does not match sample_scoring target filtering"):
            wrong_asm_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Receipt with scoring_target rejects changing ligand_ccd or assemblies even if live assembly still matches.
        from astrolabe.evaluators.ligand_sample_metrics import scoring_target_identity

        target_cfg = {
            **base_cfg["sample_scoring"],
            "ligand_ccd": "LIG",
            "assemblies": ["AB"],
        }
        receipt_with_target = json.loads((req_dir / "ligand_sample_scores.json").read_text())
        receipt_with_target["scoring_target"] = scoring_target_identity(target_cfg)
        (req_dir / "ligand_sample_scores.json").write_text(json.dumps(receipt_with_target))

        ok_target_eval = RoseTTAFold3Evaluator(
            runner, tmp_path / "rf3_ok_target", {**base_cfg, "sample_scoring": target_cfg}
        )
        assert ligand_sample_weighted_score(
            ok_target_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        ) == {"AB": pytest.approx(weighted)}

        changed_ccd_eval = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "rf3_changed_ccd",
            {**base_cfg, "sample_scoring": {**target_cfg, "ligand_ccd": None}},
        )
        with pytest.raises(ValueError, match="different sample_scoring target"):
            changed_ccd_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        changed_asm_eval = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "rf3_changed_asm",
            {**base_cfg, "sample_scoring": {**target_cfg, "assemblies": ["AB", "AC"]}},
        )
        with pytest.raises(ValueError, match="different sample_scoring target"):
            changed_asm_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Zero-padded sample_id in initial_sample is rejected.
        padded_eval = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "rf3_padded_id",
            {
                **base_cfg,
                "sample_scoring": target_cfg,
                "initial_sample": {**base_cfg["initial_sample"], "sample_id": "seed-07_sample-00"},
            },
        )
        with pytest.raises(ValueError, match="seed-N_sample-I"):
            padded_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert runner.calls == 0


def test_reference_regions_protein_does_not_alter_protein_backbone_rmsd(tmp_path):
    from astrolabe.evaluators.ligand_sample_metrics import ligand_sample_metrics

    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif", n_res=22)
    # Perturb residues 12..22 so region [1..5] has smaller RMSD than full-chain backbone.
    raw_lines = ref_cif.read_text(encoding="utf-8").splitlines()
    perturbed_lines = []
    for line in raw_lines:
        if line.startswith("ATOM "):
            parts = line.split()
            seq_id = int(parts[8])
            if seq_id >= 12:
                parts[10] = f"{float(parts[10]) + 3.0:.3f}"
            perturbed_lines.append(" ".join(parts))
        else:
            perturbed_lines.append(line)
    sample_cif = tmp_path / "perturbed.cif"
    sample_cif.write_text("\n".join(perturbed_lines) + "\n", encoding="utf-8")

    sample = SamplePrediction(SampleKey("seed-7_sample-0", 7), sample_cif, _synthetic_sample_metrics(sample_cif))
    base_scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
    }
    baseline = ligand_sample_metrics(sample, config=base_scoring)
    with_protein_region = ligand_sample_metrics(
        sample,
        config={
            **base_scoring,
            "reference_regions": {"protein": [1, 2, 3, 4, 5], "pocket": [1, 2, 3, 4, 5]},
        },
    )
    assert with_protein_region["protein_backbone_rmsd"] == baseline["protein_backbone_rmsd"]
    assert with_protein_region["weighted_score"] == baseline["weighted_score"]
    assert with_protein_region["pocket_backbone_rmsd"] < with_protein_region["protein_backbone_rmsd"]


def test_rf3_sample_count_null_and_strict_canonical_sample_keys(tmp_path):
    from astrolabe.evaluators.ligand_sample_metrics import score_prediction

    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")
    scoring_null = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": None,
    }
    ev = RoseTTAFold3Evaluator(object(), tmp_path / "ev_null", {"diffusion_batch_size": 5, "sample_scoring": scoring_null})
    assert ev is not None

    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
    )
    sample_cif = _write_synthetic_complex_cif(tmp_path / "sample.cif")
    native = _synthetic_sample_metrics(sample_cif)
    five_samples = tuple(
        SamplePrediction(SampleKey(f"seed-7_sample-{i}", 7), sample_cif, native) for i in range(5)
    )
    out_dir = tmp_path / "null_ok"
    out_dir.mkdir()
    scored = score_prediction(
        StatePrediction("AB", five_samples, five_samples[0].key),
        {s.key: {"has_clash": False} for s in five_samples},
        fold,
        scoring_null,
        out_dir,
        expected_seed=7,
    )
    assert len(scored.samples) == 5

    # Reject zero-padded seed/sample spellings like seed-07_sample-00.
    scoring_one = {**scoring_null, "sample_count": 1}
    for bad_id in ("seed-07_sample-00", "seed-7_sample-00", "seed-07_sample-0"):
        bad_sample = SamplePrediction(SampleKey(bad_id, 7), sample_cif, native)
        with pytest.raises(ValueError, match="canonical seed-N_sample-I"):
            score_prediction(
                StatePrediction("AB", (bad_sample,), bad_sample.key),
                {bad_sample.key: {"has_clash": False}},
                fold,
                scoring_one,
                tmp_path / f"bad_{bad_id}",
                expected_seed=7,
            )


def test_should_apply_sample_scoring_with_explicit_assemblies():
    from astrolabe.evaluators.rf3 import _should_apply_sample_scoring

    fold_a = CoreInput(name="A", chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()),), rng_seeds=(7,))
    fold_ab = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
    )

    # Explicit assemblies containing a monomer raises ValueError rather than silently scoring.
    with pytest.raises(ValueError, match="lacks protein chain .* or ligand chain"):
        _should_apply_sample_scoring("A", fold_a, {"assemblies": ["A"]})

    # Explicit assemblies with mismatched ligand_ccd raises ValueError.
    with pytest.raises(ValueError, match="does not contain ligand CCD"):
        _should_apply_sample_scoring("AB", fold_ab, {"assemblies": ["AB"], "ligand_ccd": "ATP"})

    # Explicit assemblies matching AB skips monomer A cleanly and scores AB.
    assert _should_apply_sample_scoring("A", fold_a, {"assemblies": ["AB"], "ligand_ccd": "LIG"}) is False
    assert _should_apply_sample_scoring("AB", fold_ab, {"assemblies": ["AB"], "ligand_ccd": "LIG"}) is True

    # Auto-detection (assemblies: None) skips monomer A and mismatched CCD cleanly.
    assert _should_apply_sample_scoring("A", fold_a, {"ligand_ccd": "LIG"}) is False
    assert _should_apply_sample_scoring("AB", fold_ab, {"ligand_ccd": "ATP"}) is False
    assert _should_apply_sample_scoring("AB", fold_ab, {"ligand_ccd": "LIG"}) is True


def test_bare_ligand_sample_weighted_score_in_stage_expression_enables_sample_evidence(tmp_path):
    from astrolabe.design.native_core_prediction import evaluate_live_core
    from astrolabe.design.stage_manager import StageManager
    from astrolabe.losses.base import LossEngine

    state = global_config.RuntimeState()
    ctx = ActiveRuntimeContext.from_runtime_context(state)
    with use_runtime_context(ctx):
        engine = LossEngine({"loss_terms": {}, "expression_terms": {}}, runtime_context=ctx)
        engine.setup("ligand_sample_weighted_score", None, None)
        assert engine.needs_sample_loss_evidence(["AB"]) is True

        # Non-sample expression does not request sample evidence.
        engine_plain = LossEngine({"loss_terms": {}, "expression_terms": {}}, runtime_context=ctx)
        engine_plain.setup("plddt", None, None)
        assert engine_plain.needs_sample_loss_evidence(["AB"]) is False

        # Bare ligand_sample_weighted_score in a later stage's _entrance also enables sample evidence.
        engine_staged = LossEngine({"loss_terms": {}, "expression_terms": {}}, runtime_context=ctx)
        stages = StageManager(
            {
                "default": {
                    "evaluator": "rf3",
                    "mutators": ["m"],
                    "oligo": ["AB"],
                    "mutation_num": 1,
                    "weighted_score_expression": "plddt",
                },
                "refine": {
                    "_entrance": "ligand_sample_weighted_score > 0.5",
                    "evaluator": "rf3",
                    "mutators": ["m"],
                    "oligo": ["AB"],
                    "weighted_score_expression": "ligand_sample_weighted_score",
                },
            },
            loss_computer=engine_staged,
            runtime_context=ctx,
        )
        ctx.components.stage_manager = stages
        engine_staged.setup("plddt", None, None)
        assert engine_staged.needs_sample_loss_evidence(["AB"]) is True

        # End-to-end: bare stage expression binds sample evidence via evaluate_live_core and computes loss.
        ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")
        req_dir = tmp_path / "step_000_AB"
        sample_id = "seed-7_sample-0"
        sample_dir = req_dir / req_dir.name / sample_id
        retained_cif = _write_synthetic_complex_cif(sample_dir / f"{req_dir.name}_{sample_id}_model.cif")
        plddt, ipsae, lig_rmsd, bb_rmsd = 85.0, 0.9, 0.0, 0.0
        weighted = (plddt / 100.0 + ipsae + 1.0 + 1.0) / 4.0
        (req_dir / "ligand_sample_scores.json").write_text(json.dumps({
            "oligo": "AB",
            "protein_sequences": {"A": "A" * 22},
            "definition": "rf3_ligand_four_term_911290ce",
            "samples": [{
                "sample_id": sample_id,
                "valid": True,
                "structure_path": str(retained_cif.resolve()),
                "metrics": {
                    "ligand_plddt": plddt,
                    "ligand_ipsae_min": ipsae,
                    "ligand_pose_rmsd": lig_rmsd,
                    "protein_backbone_rmsd": bb_rmsd,
                    "weighted_score": weighted,
                },
            }],
        }))
        fold = CoreInput(
            name="AB",
            chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
            rng_seeds=(7,),
            user_ccd=_SYNTHETIC_CCD,
        )
        cfg = {
            "diffusion_batch_size": 1,
            "sample_scoring": {
                "reference_structure_path": str(ref_cif),
                "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
                "sample_count": 1,
            },
            "initial_sample": {
                "structure_path": str(retained_cif),
                "request_dir": str(req_dir),
                "sample_id": sample_id,
            },
        }
        state.get_owner("current_run_state").step = 0
        state.get_owner("runtime_resources").out_dir = tmp_path / "run_out"
        evaluator = RoseTTAFold3Evaluator(NoInference(), tmp_path / "rf3_bare", cfg)
        request = EvaluationRequest({"AB": fold})
        core = evaluate_live_core(
            evaluator, request, sample_loss=engine.needs_sample_loss_evidence(request.inputs)
        )
        weighted_score, computed = engine.compute_loss(core.scores, {})
        assert weighted_score == pytest.approx(weighted)
        assert computed["AB"]["ligand_sample_weighted_score"] == pytest.approx(weighted)


def test_loss_engine_needs_sample_evidence_respects_for_scoping_and_pair_pae_params():
    from omegaconf import OmegaConf
    from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config
    from astrolabe.design.stage_manager import StageManager
    from astrolabe.losses.base import LossEngine

    state = global_config.RuntimeState()
    ctx = ActiveRuntimeContext.from_runtime_context(state)
    with use_runtime_context(ctx):
        # Explicit _for: [AB] ligand_sample_weighted_score only needs sample evidence for AB, not A.
        engine_scoped = LossEngine(
            {
                "loss_terms": {
                    "lig_ab": {"_type": "ligand_sample_weighted_score", "_for": ["AB"]},
                },
                "expression_terms": {},
            },
            runtime_context=ctx,
        )
        engine_scoped.setup("lig_ab", None, None)
        assert engine_scoped.needs_sample_loss_evidence(["A"]) is False
        assert engine_scoped.needs_sample_loss_evidence(["AB"]) is True

        # Explicit _for: [AB] interchain_pae does not crash when checking needs_sample_loss_evidence.
        engine_ipae = LossEngine(
            {
                "loss_terms": {
                    "ipae_ab": {
                        "_type": "interchain_pae",
                        "_for": ["AB"],
                        "left": {"expression": "chain A", "identity": "protomer", "source": "sample"},
                        "right": {"expression": "chain B", "identity": "protomer", "source": "sample"},
                        "direction": "both",
                        "reduction": "mean",
                    },
                },
                "expression_terms": {},
            },
            runtime_context=ctx,
        )
        engine_ipae.setup("ipae_ab", None, None)
        assert engine_ipae.needs_sample_loss_evidence(["A"]) is False
        assert engine_ipae.needs_sample_loss_evidence(["AB"]) is True

        # Interpolated stage expression containing bare ligand_sample_weighted_score is detected by
        # both LossEngine/StageManager and startup_validation under explicit_core.
        interp_stage_cfg = OmegaConf.create({
            "score_expr": "ligand_sample_weighted_score",
            "stages": {
                "default": {
                    "evaluator": "rf3",
                    "mutators": ["m"],
                    "oligo": ["AB"],
                    "mutation_num": 1,
                    "weighted_score_expression": "${score_expr}",
                },
            },
        })
        engine_interp = LossEngine({"loss_terms": {}, "expression_terms": {}}, runtime_context=ctx)
        stages = StageManager(interp_stage_cfg.stages, loss_computer=engine_interp, runtime_context=ctx)
        ctx.components.stage_manager = stages
        engine_interp.setup(stages.stage_args["default"].weighted_score_expression, None, None)
        assert engine_interp.needs_sample_loss_evidence(["AB"]) is True

    explicit_core_cfg = OmegaConf.create({
        "task_name": "explicit_core_interp_sample",
        "steps": 1,
        "repeats": 1,
        "seed": 17,
        "seqs": {"A": "ACDEFGHIKLMNPQRSTVWY"},
        "types": {"A": "protein"},
        "homologies": {},
        "skip_complex_poses": True,
        "score_expr": "ligand_sample_weighted_score",
        "explicit_core": {
            "schema": "astrolabe.af3-explicit-core/v1",
            "rng_seeds": [17],
            "conditions": [],
        },
        "evaluator": {
            "evaluator_terms": {
                "Alphafold3": {
                    "_type": "Alphafold3",
                    "execution_mode": "daemon",
                    "model_dir": "/models/alphafold3",
                    "num_seeds": 1,
                    "num_samples": 1,
                    "num_recycles": 1,
                    "flash_attention_implementation": "triton",
                    "buckets": [256],
                    "bucket_pad_tolerance": 256,
                    "run_data_pipeline": False,
                    "run_inference": True,
                    "save_all_samples": True,
                },
            },
        },
        "mutator": {"mutator_terms": {"MCMC": {"_type": "MCMC"}}},
        "stages": {
            "default": {
                "evaluator": "Alphafold3",
                "oligo": ["A"],
                "mutators": ["MCMC"],
                "mutation_num": 0,
                "weighted_score_expression": "${score_expr}",
            },
        },
    })
    with pytest.raises(StartupValidationError, match="explicit_core does not support live sample-level Loss"):
        validate_startup_config(explicit_core_cfg, check_dependencies=False, resolve_environment=False)

    # Also catch bare ligand_sample_weighted_score inside an interpolated loss.expression_terms entry.
    explicit_core_expr_term_cfg = OmegaConf.merge(
        explicit_core_cfg,
        {
            "loss": {"expression_terms": {"wrapped_score": "${score_expr}"}},
            "stages": {"default": {"weighted_score_expression": "wrapped_score"}},
        },
    )
    with pytest.raises(StartupValidationError, match="explicit_core does not support live sample-level Loss"):
        validate_startup_config(explicit_core_expr_term_cfg, check_dependencies=False, resolve_environment=False)


def test_evaluate_core_projected_validates_sample_scoring_before_running_inference(tmp_path):
    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")
    runner = NoInference()
    cfg = {
        "diffusion_batch_size": 1,
        "sample_scoring": {
            "reference_structure_path": str(ref_cif),
            "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
            "sample_count": 1,
            "assemblies": ["A"],
        },
    }
    fold_a = CoreInput(name="A", chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()),), rng_seeds=(7,))
    evaluator = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_fail_fast", cfg)
    with pytest.raises(ValueError, match="lacks protein chain .* or ligand chain"):
        evaluator._evaluate_core_projected({"A": fold_a}, {"step": 1})
    assert runner.calls == 0


def test_initial_sample_accepts_legacy_scoring_target_without_optional_filter_keys(tmp_path):
    from astrolabe.evaluators.ligand_sample_metrics import scoring_target_identity

    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref_legacy.cif")
    req_dir = tmp_path / "step_000_AB_legacy"
    sample_id = "seed-7_sample-0"
    sample_dir = req_dir / req_dir.name / sample_id
    retained_cif = _write_synthetic_complex_cif(sample_dir / f"{req_dir.name}_{sample_id}_model.cif")

    plddt, ipsae, lig_rmsd, bb_rmsd = 85.0, 0.9, 0.0, 0.0
    weighted = (plddt / 100.0 + ipsae + 1.0 + 1.0) / 4.0
    base_scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 1,
    }
    legacy_target = {
        k: v for k, v in scoring_target_identity(base_scoring).items()
        if k not in {"ligand_ccd", "assemblies"}
    }
    (req_dir / "ligand_sample_scores.json").write_text(json.dumps({
        "oligo": "AB",
        "protein_sequences": {"A": "A" * 22},
        "definition": "rf3_ligand_four_term_911290ce",
        "scoring_target": legacy_target,
        "samples": [{
            "sample_id": sample_id,
            "valid": True,
            "structure_path": str(retained_cif.resolve()),
            "metrics": {
                "ligand_plddt": plddt,
                "ligand_ipsae_min": ipsae,
                "ligand_pose_rmsd": lig_rmsd,
                "protein_backbone_rmsd": bb_rmsd,
                "weighted_score": weighted,
            },
        }],
    }))
    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        user_ccd=_SYNTHETIC_CCD,
    )
    base_cfg = {
        "diffusion_batch_size": 1,
        "sample_scoring": base_scoring,
        "initial_sample": {
            "structure_path": str(retained_cif),
            "request_dir": str(req_dir),
            "sample_id": sample_id,
        },
    }

    state = global_config.RuntimeState()
    state.get_owner("current_run_state").step = 0
    state.get_owner("runtime_resources").out_dir = tmp_path / "run_out"
    runner = NoInference()
    with use_runtime_context(ActiveRuntimeContext.from_runtime_context(state)):
        # Accepted when current config omits both ligand_ccd and assemblies.
        ok_eval = RoseTTAFold3Evaluator(runner, tmp_path / "rf3_legacy_ok", base_cfg)
        scores = ok_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert ligand_sample_weighted_score(scores) == {"AB": pytest.approx(weighted)}

        # Rejected when current config sets ligand_ccd.
        ccd_eval = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "rf3_legacy_ccd",
            {**base_cfg, "sample_scoring": {**base_scoring, "ligand_ccd": "LIG"}},
        )
        with pytest.raises(ValueError, match="different sample_scoring target"):
            ccd_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # Rejected when current config sets assemblies.
        asm_eval = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "rf3_legacy_asm",
            {**base_cfg, "sample_scoring": {**base_scoring, "assemblies": ["AB"]}},
        )
        with pytest.raises(ValueError, match="different sample_scoring target"):
            asm_eval.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert runner.calls == 0


def test_explicit_core_interpolated_bare_interchain_pae_raises_startup_validation_error():
    from omegaconf import OmegaConf
    from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config

    cfg = OmegaConf.create({
        "task_name": "explicit_core_interp_bare_ipae",
        "steps": 1,
        "repeats": 1,
        "seed": 17,
        "seqs": {"A": "ACDEFGHIKLMNPQRSTVWY"},
        "types": {"A": "protein"},
        "homologies": {},
        "skip_complex_poses": True,
        "score_expr": "interchain_pae",
        "explicit_core": {
            "schema": "astrolabe.af3-explicit-core/v1",
            "rng_seeds": [17],
            "conditions": [],
        },
        "evaluator": {
            "evaluator_terms": {
                "Alphafold3": {
                    "_type": "Alphafold3",
                    "execution_mode": "daemon",
                    "model_dir": "/models/alphafold3",
                    "num_seeds": 1,
                    "num_samples": 1,
                    "num_recycles": 1,
                    "flash_attention_implementation": "triton",
                    "buckets": [256],
                    "bucket_pad_tolerance": 256,
                    "run_data_pipeline": False,
                    "run_inference": True,
                    "save_all_samples": True,
                },
            },
        },
        "mutator": {"mutator_terms": {"MCMC": {"_type": "MCMC"}}},
        "stages": {
            "default": {
                "evaluator": "Alphafold3",
                "oligo": ["A"],
                "mutators": ["MCMC"],
                "mutation_num": 0,
                "weighted_score_expression": "${score_expr}",
            },
        },
    })
    with pytest.raises(StartupValidationError, match="interchain_pae"):
        validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)


def _write_synthetic_covalent_cif(
    path: Path,
    *,
    bond_distance: float,
    second_bond_distance: float | None = None,
    include_struct_conn: bool = False,
) -> Path:
    base_cif = _write_synthetic_complex_cif(path)
    sg_x = 6.0 - float(bond_distance)
    out = []
    for line in base_cif.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM 13 "):
            out.append(line.replace(" ALA ", " CYS "))
            out.append(
                f"ATOM 130 S SG . CYS A 1 13 ? {sg_x:.3f} 0.000 10.000 1.00 85.00 13 CYS A SG 1"
            )
        elif second_bond_distance is not None and line.startswith("ATOM 14 "):
            sg2_y = float(second_bond_distance)
            out.append(line.replace(" ALA ", " CYS "))
            out.append(
                f"ATOM 140 S SG . CYS A 1 14 ? 7.500 {sg2_y:.3f} 10.000 1.00 85.00 14 CYS A SG 1"
            )
        else:
            out.append(line)
    if include_struct_conn:
        out.extend([
            "loop_",
            "_struct_conn.id",
            "_struct_conn.conn_type_id",
            "_struct_conn.pdbx_value_order",
            "_struct_conn.ptnr1_label_asym_id",
            "_struct_conn.ptnr1_label_comp_id",
            "_struct_conn.ptnr1_label_seq_id",
            "_struct_conn.ptnr1_label_atom_id",
            "_struct_conn.ptnr2_label_asym_id",
            "_struct_conn.ptnr2_label_comp_id",
            "_struct_conn.ptnr2_label_seq_id",
            "_struct_conn.ptnr2_label_atom_id",
            "covale1 covale sing A CYS 13 SG B LIG 1 C1",
        ])
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def test_covalent_bond_distance_range_defaults_custom_bounds_and_receipt(tmp_path):
    from astrolabe.evaluators.ligand_sample_metrics import (
        DEFINITION,
        covalent_bond_distance_range,
        metric_definition,
        score_prediction,
    )

    ref_cif = _write_synthetic_covalent_cif(tmp_path / "ref.cif", bond_distance=1.63)
    short_cif = _write_synthetic_covalent_cif(tmp_path / "short.cif", bond_distance=1.45)
    ok_cif = _write_synthetic_covalent_cif(tmp_path / "ok.cif", bond_distance=1.80)
    too_short_cif = _write_synthetic_covalent_cif(tmp_path / "too_short.cif", bond_distance=1.25)
    too_long_cif = _write_synthetic_covalent_cif(tmp_path / "too_long.cif", bond_distance=2.70)

    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 12 + "C" + "A" * 9, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        bonded_atom_pairs=((("A", 13, "SG"), ("B", 1, "C1")),),
    )
    base_scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 4,
    }
    assert covalent_bond_distance_range(base_scoring) == (1.5, 2.5)
    assert covalent_bond_distance_range({**base_scoring, "covalent_bond_distance_range": None}) == (1.5, 2.5)
    assert covalent_bond_distance_range({**base_scoring, "covalent_bond_distance_range": [1.5, 10**20]}) == (1.5, 1e20)

    samples = (
        SamplePrediction(SampleKey("seed-7_sample-0", 7), short_cif, _synthetic_sample_metrics(short_cif)),
        SamplePrediction(SampleKey("seed-7_sample-1", 7), ok_cif, _synthetic_sample_metrics(ok_cif)),
        SamplePrediction(SampleKey("seed-7_sample-2", 7), too_short_cif, _synthetic_sample_metrics(too_short_cif)),
        SamplePrediction(SampleKey("seed-7_sample-3", 7), too_long_cif, _synthetic_sample_metrics(too_long_cif)),
    )
    summaries = {sample.key: {"has_clash": False} for sample in samples}

    # Default [1.5, 2.5] rejects 1.45 A, 1.25 A, and 2.70 A; accepts 1.80 A; records measured distances.
    default_dir = tmp_path / "default_bounds"
    default_dir.mkdir()
    default_scored = score_prediction(
        StatePrediction("AB", samples, samples[1].key),
        summaries,
        fold,
        base_scoring,
        default_dir,
        expected_seed=7,
    )
    default_receipt = json.loads((default_dir / "ligand_sample_scores.json").read_text())
    assert default_receipt["definition"] == DEFINITION
    assert default_receipt["covalent_bond_distance_range"] == [1.5, 2.5]
    assert default_receipt["scoring_target"]["covalent_bond_distance_range"] == [1.5, 2.5]
    assert [row["valid"] for row in default_receipt["samples"]] == [False, True, False, False]
    assert default_receipt["samples"][0]["covalent_bond_distances"] == [pytest.approx(1.45, abs=1e-3)]
    assert default_receipt["samples"][1]["covalent_bond_distances"] == [pytest.approx(1.80, abs=1e-3)]
    assert default_receipt["samples"][2]["covalent_bond_distances"] == [pytest.approx(1.25, abs=1e-3)]
    assert default_receipt["samples"][3]["covalent_bond_distances"] == [pytest.approx(2.70, abs=1e-3)]
    assert "outside 1.5-2.5 angstrom" in default_receipt["samples"][0]["reason"]
    assert "outside 1.5-2.5 angstrom" in default_receipt["samples"][3]["reason"]
    assert ligand_sample_weighted_score(_score_input(default_scored.samples))["AB"] == pytest.approx(
        default_receipt["samples"][1]["metrics"]["weighted_score"]
    )

    # Custom [1.35, 2.5] accepts 1.45 A and 1.80 A while still rejecting 1.25 A and 2.70 A.
    custom_dir = tmp_path / "custom_bounds"
    custom_dir.mkdir()
    custom_scoring = {**base_scoring, "covalent_bond_distance_range": [1.35, 2.5]}
    custom_scored = score_prediction(
        StatePrediction("AB", samples, samples[1].key),
        summaries,
        fold,
        custom_scoring,
        custom_dir,
        expected_seed=7,
    )
    custom_receipt = json.loads((custom_dir / "ligand_sample_scores.json").read_text())
    assert custom_receipt["definition"] == metric_definition((1.35, 2.5))
    assert custom_receipt["covalent_bond_distance_range"] == [1.35, 2.5]
    assert custom_receipt["scoring_target"]["covalent_bond_distance_range"] == [1.35, 2.5]
    assert [row["valid"] for row in custom_receipt["samples"]] == [True, True, False, False]
    assert custom_receipt["samples"][0]["covalent_bond_distances"] == [pytest.approx(1.45, abs=1e-3)]
    assert "outside 1.35-2.5 angstrom" in custom_receipt["samples"][2]["reason"]
    assert "outside 1.35-2.5 angstrom" in custom_receipt["samples"][3]["reason"]
    assert ligand_sample_weighted_score(_score_input(custom_scored.samples))["AB"] == pytest.approx(
        np.mean([
            custom_receipt["samples"][0]["metrics"]["weighted_score"],
            custom_receipt["samples"][1]["metrics"]["weighted_score"],
        ])
    )


@pytest.mark.parametrize(
    "bad_range",
    [
        "1.5-2.5",
        [1.5],
        [1.5, 2.0, 2.5],
        {"min": 1.5, "max": 2.5},
        [2.5, 1.5],
        [1.5, 1.5],
        [0, 2.5],
        [-1.0, 2.5],
        [True, 2.5],
        [1.5, False],
        [float("nan"), 2.5],
        [1.5, float("inf")],
        [10**20, 2.5],
        [-10**20, 2.5],
        [1.5, 10**400],
        [10**400, 10**401],
    ],
)
def test_covalent_bond_distance_range_rejects_invalid_config(tmp_path, bad_range):
    from astrolabe.evaluators.ligand_sample_metrics import covalent_bond_distance_range

    ref_cif = _write_synthetic_complex_cif(tmp_path / "ref.cif")
    scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 1,
        "covalent_bond_distance_range": bad_range,
    }
    with pytest.raises(ValueError, match="covalent_bond_distance_range"):
        covalent_bond_distance_range(scoring)
    with pytest.raises(ValueError, match="covalent_bond_distance_range"):
        RoseTTAFold3Evaluator(object(), tmp_path / "rf3_bad_bond", {"diffusion_batch_size": 1, "sample_scoring": scoring})


def test_covalent_bond_inclusive_bounds_multibond_missing_endpoint_and_nonfinite(tmp_path, monkeypatch):
    from astrolabe.evaluators import ligand_sample_metrics as lsm

    ref_cif = _write_synthetic_covalent_cif(tmp_path / "ref.cif", bond_distance=1.80)
    exact_min_cif = _write_synthetic_covalent_cif(tmp_path / "exact_min.cif", bond_distance=1.500)
    exact_max_cif = _write_synthetic_covalent_cif(tmp_path / "exact_max.cif", bond_distance=2.500)

    fold_single = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 12 + "C" + "A" * 9, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        bonded_atom_pairs=((("A", 13, "SG"), ("B", 1, "C1")),),
    )
    scoring_two = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 2,
    }
    exact_samples = (
        SamplePrediction(SampleKey("seed-7_sample-0", 7), exact_min_cif, _synthetic_sample_metrics(exact_min_cif)),
        SamplePrediction(SampleKey("seed-7_sample-1", 7), exact_max_cif, _synthetic_sample_metrics(exact_max_cif)),
    )
    exact_dir = tmp_path / "exact_bounds"
    exact_dir.mkdir()
    lsm.score_prediction(
        StatePrediction("AB", exact_samples, exact_samples[0].key),
        {s.key: {"has_clash": False} for s in exact_samples},
        fold_single,
        scoring_two,
        exact_dir,
        expected_seed=7,
    )
    exact_receipt = json.loads((exact_dir / "ligand_sample_scores.json").read_text())
    assert [row["valid"] for row in exact_receipt["samples"]] == [True, True]
    assert exact_receipt["samples"][0]["covalent_bond_distances"] == [pytest.approx(1.5, abs=1e-6)]
    assert exact_receipt["samples"][1]["covalent_bond_distances"] == [pytest.approx(2.5, abs=1e-6)]

    # Multi-bond: first bond valid (1.80 A), second bond out of range (2.75 A) -> rejected, both distances recorded.
    multi_bad_cif = _write_synthetic_covalent_cif(
        tmp_path / "multi_bad.cif", bond_distance=1.80, second_bond_distance=2.75
    )
    multi_ok_cif = _write_synthetic_covalent_cif(
        tmp_path / "multi_ok.cif", bond_distance=1.80, second_bond_distance=2.10
    )
    fold_multi = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 12 + "CC" + "A" * 8, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        bonded_atom_pairs=(
            (("A", 13, "SG"), ("B", 1, "C1")),
            (("A", 14, "SG"), ("B", 1, "C2")),
        ),
    )
    multi_samples = (
        SamplePrediction(SampleKey("seed-7_sample-0", 7), multi_bad_cif, _synthetic_sample_metrics(multi_bad_cif)),
        SamplePrediction(SampleKey("seed-7_sample-1", 7), multi_ok_cif, _synthetic_sample_metrics(multi_ok_cif)),
    )
    multi_dir = tmp_path / "multi_bond"
    multi_dir.mkdir()
    lsm.score_prediction(
        StatePrediction("AB", multi_samples, multi_samples[1].key),
        {s.key: {"has_clash": False} for s in multi_samples},
        fold_multi,
        scoring_two,
        multi_dir,
        expected_seed=7,
    )
    multi_receipt = json.loads((multi_dir / "ligand_sample_scores.json").read_text())
    assert [row["valid"] for row in multi_receipt["samples"]] == [False, True]
    assert multi_receipt["samples"][0]["covalent_bond_distances"] == [
        pytest.approx(1.80, abs=1e-3),
        pytest.approx(2.75, abs=1e-3),
    ]
    assert "outside 1.5-2.5 angstrom" in multi_receipt["samples"][0]["reason"]

    # Missing endpoint on second bond -> descriptive ValueError (not StopIteration) and first bond distance retained.
    fold_missing_atom = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 12 + "CC" + "A" * 8, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        bonded_atom_pairs=(
            (("A", 13, "SG"), ("B", 1, "C1")),
            (("A", 14, "SG"), ("B", 1, "C2")),
        ),
    )
    missing_samples = (
        SamplePrediction(SampleKey("seed-7_sample-0", 7), exact_min_cif, _synthetic_sample_metrics(exact_min_cif)),
        SamplePrediction(SampleKey("seed-7_sample-1", 7), multi_ok_cif, _synthetic_sample_metrics(multi_ok_cif)),
    )
    missing_dir = tmp_path / "missing_endpoint"
    missing_dir.mkdir()
    lsm.score_prediction(
        StatePrediction("AB", missing_samples, missing_samples[1].key),
        {s.key: {"has_clash": False} for s in missing_samples},
        fold_missing_atom,
        scoring_two,
        missing_dir,
        expected_seed=7,
    )
    missing_receipt = json.loads((missing_dir / "ligand_sample_scores.json").read_text())
    assert [row["valid"] for row in missing_receipt["samples"]] == [False, True]
    assert missing_receipt["samples"][0]["reason"].startswith("ValueError:")
    assert "A:14:SG" in missing_receipt["samples"][0]["reason"]
    assert "StopIteration" not in missing_receipt["samples"][0]["reason"]
    assert missing_receipt["samples"][0]["covalent_bond_distances"] == [pytest.approx(1.5, abs=1e-6)]

    # Direct endpoint error checks for missing chain and missing residue.
    model = _structure_model_from_file(exact_min_cif)
    with pytest.raises(ValueError, match="Missing covalent bond endpoint chain 'Z'"):
        lsm.measure_covalent_bond_distances(model, ((("Z", 1, "CA"), ("B", 1, "C1")),))
    with pytest.raises(ValueError, match="Missing covalent bond endpoint residue A:999"):
        lsm.measure_covalent_bond_distances(model, ((("A", 999, "SG"), ("B", 1, "C1")),))

    # Non-finite bond distance -> ValueError and receipt serializes cleanly with allow_nan=False.
    real_loader = lsm._structure_model_from_file

    class _NaNAtom:
        coord = np.array([np.nan, 0.0, 0.0])

    class _NaNResidue:
        id = (" ", 13, " ")

        def __contains__(self, name):
            return name == "SG"

        def __getitem__(self, name):
            return _NaNAtom()

    class _NaNModel:
        def __init__(self, real_model):
            self._real = real_model

        def __contains__(self, chain):
            return chain in self._real

        def __getitem__(self, chain):
            if chain == "A":
                return [_NaNResidue()]
            return self._real[chain]

    nan_cif = _write_synthetic_covalent_cif(tmp_path / "nan_bond.cif", bond_distance=1.80)
    real_model_for_nan = real_loader(nan_cif)
    nan_load_count = {"count": 0}

    def _patched_loader(path):
        if Path(path) == nan_cif:
            nan_load_count["count"] += 1
            if nan_load_count["count"] >= 2:
                return _NaNModel(real_model_for_nan)
        return real_loader(path)

    nan_samples = (
        SamplePrediction(SampleKey("seed-7_sample-0", 7), nan_cif, _synthetic_sample_metrics(nan_cif)),
        SamplePrediction(SampleKey("seed-7_sample-1", 7), exact_min_cif, _synthetic_sample_metrics(exact_min_cif)),
    )
    nan_dir = tmp_path / "nan_dir"
    nan_dir.mkdir()
    monkeypatch.setattr(lsm, "_structure_model_from_file", _patched_loader)
    lsm.score_prediction(
        StatePrediction("AB", nan_samples, nan_samples[1].key),
        {s.key: {"has_clash": False} for s in nan_samples},
        fold_single,
        scoring_two,
        nan_dir,
        expected_seed=7,
    )
    nan_receipt = json.loads((nan_dir / "ligand_sample_scores.json").read_text())
    assert [row["valid"] for row in nan_receipt["samples"]] == [False, True]
    assert "not finite" in nan_receipt["samples"][0]["reason"]
    assert "covalent_bond_distances" not in nan_receipt["samples"][0]


def test_initial_sample_enforces_covalent_bond_distance_range_and_legacy_compat(tmp_path):
    from astrolabe.evaluators.ligand_sample_metrics import metric_definition, score_prediction

    ref_cif = _write_synthetic_covalent_cif(
        tmp_path / "ref.cif", bond_distance=1.80, include_struct_conn=True
    )
    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 12 + "C" + "A" * 9, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
        user_ccd=_SYNTHETIC_CCD,
        bonded_atom_pairs=((("A", 13, "SG"), ("B", 1, "C1")),),
    )

    state = global_config.RuntimeState()
    state.get_owner("current_run_state").step = 0
    state.get_owner("runtime_resources").out_dir = tmp_path / "run_out"
    runner = NoInference()

    # 1. Legacy receipt (no covalent_bond_distance_range, no scoring_target) with a 2.20 A bond.
    legacy_req_dir = tmp_path / "step_000_AB_legacy"
    sample_id = "seed-7_sample-0"
    legacy_cif = _write_synthetic_covalent_cif(
        legacy_req_dir / legacy_req_dir.name / sample_id / f"{legacy_req_dir.name}_{sample_id}_model.cif",
        bond_distance=2.20,
        include_struct_conn=True,
    )
    plddt, ipsae, lig_rmsd, bb_rmsd = 85.0, 0.9, 0.0, 0.0
    weighted = (plddt / 100.0 + ipsae + 1.0 + 1.0) / 4.0
    (legacy_req_dir / "ligand_sample_scores.json").write_text(json.dumps({
        "oligo": "AB",
        "protein_sequences": {"A": "A" * 12 + "C" + "A" * 9},
        "definition": "rf3_ligand_four_term_911290ce",
        "samples": [{
            "sample_id": sample_id,
            "valid": True,
            "structure_path": str(legacy_cif.resolve()),
            "metrics": {
                "ligand_plddt": plddt,
                "ligand_ipsae_min": ipsae,
                "ligand_pose_rmsd": lig_rmsd,
                "protein_backbone_rmsd": bb_rmsd,
                "weighted_score": weighted,
            },
        }],
    }))
    legacy_scoring = {
        "reference_structure_path": str(ref_cif),
        "atom_mappings": [{"C1": "C1", "C2": "C2", "O1": "O1"}],
        "sample_count": 1,
    }
    legacy_cfg = {
        "diffusion_batch_size": 1,
        "sample_scoring": legacy_scoring,
        "initial_sample": {
            "structure_path": str(legacy_cif),
            "request_dir": str(legacy_req_dir),
            "sample_id": sample_id,
        },
    }

    with use_runtime_context(ActiveRuntimeContext.from_runtime_context(state)):
        # Default [1.5, 2.5] accepts the legacy receipt (2.20 A is inside [1.5, 2.5]).
        ev_default = RoseTTAFold3Evaluator(runner, tmp_path / "ev_legacy_ok", legacy_cfg)
        scores = ev_default.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert ligand_sample_weighted_score(scores) == {"AB": pytest.approx(weighted)}

        # Tighter [1.5, 2.0] rejects the legacy receipt even though it had no covalent_bond_distance_range field.
        tight_cfg = {
            **legacy_cfg,
            "sample_scoring": {**legacy_scoring, "covalent_bond_distance_range": [1.5, 2.0]},
        }
        ev_tight = RoseTTAFold3Evaluator(runner, tmp_path / "ev_legacy_tight", tight_cfg)
        with pytest.raises(ValueError, match="different covalent_bond_distance_range"):
            ev_tight.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # 2. New receipt produced via score_prediction under custom [1.35, 2.5] (1.45 A bond).
        custom_req_dir = tmp_path / "step_000_AB_custom"
        custom_cif = _write_synthetic_covalent_cif(
            custom_req_dir / custom_req_dir.name / sample_id / f"{custom_req_dir.name}_{sample_id}_model.cif",
            bond_distance=1.45,
            include_struct_conn=True,
        )
        custom_sample = SamplePrediction(SampleKey(sample_id, 7), custom_cif, _synthetic_sample_metrics(custom_cif))
        custom_scoring = {**legacy_scoring, "covalent_bond_distance_range": [1.35, 2.5]}
        score_prediction(
            StatePrediction("AB", (custom_sample,), custom_sample.key),
            {custom_sample.key: {"has_clash": False}},
            fold,
            custom_scoring,
            custom_req_dir,
            expected_seed=7,
        )
        custom_receipt = json.loads((custom_req_dir / "ligand_sample_scores.json").read_text())
        custom_weighted = custom_receipt["samples"][0]["metrics"]["weighted_score"]
        custom_cfg = {
            "diffusion_batch_size": 1,
            "sample_scoring": custom_scoring,
            "initial_sample": {
                "structure_path": str(custom_cif),
                "request_dir": str(custom_req_dir),
                "sample_id": sample_id,
            },
        }

        # Matching custom [1.35, 2.5] succeeds and propagates non-default Metric.definition.
        ev_custom_ok = RoseTTAFold3Evaluator(runner, tmp_path / "ev_custom_ok", custom_cfg)
        custom_scores = ev_custom_ok.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert ligand_sample_weighted_score(custom_scores) == {"AB": pytest.approx(custom_weighted)}
        emitted_defs = {
            m.definition for m in custom_scores.sample_loss_evidence["AB"].prediction.samples[0].metrics
        }
        assert emitted_defs == {metric_definition((1.35, 2.5))}

        # Importing the [1.35, 2.5] receipt under default [1.5, 2.5] fails loudly.
        ev_custom_as_default = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "ev_custom_as_default",
            {**custom_cfg, "sample_scoring": legacy_scoring},
        )
        with pytest.raises(ValueError, match="different covalent_bond_distance_range"):
            ev_custom_as_default.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))

        # 3. Receipt claiming valid=True under default [1.5, 2.5] whose CIF actually violates 2.5 A is rejected.
        bad_cif_req_dir = tmp_path / "step_000_AB_bad_cif"
        bad_cif = _write_synthetic_covalent_cif(
            bad_cif_req_dir / bad_cif_req_dir.name / sample_id / f"{bad_cif_req_dir.name}_{sample_id}_model.cif",
            bond_distance=2.80,
            include_struct_conn=True,
        )
        (bad_cif_req_dir / "ligand_sample_scores.json").write_text(json.dumps({
            "oligo": "AB",
            "protein_sequences": {"A": "A" * 12 + "C" + "A" * 9},
            "definition": "rf3_ligand_four_term_911290ce",
            "covalent_bond_distance_range": [1.5, 2.5],
            "samples": [{
                "sample_id": sample_id,
                "valid": True,
                "structure_path": str(bad_cif.resolve()),
                "metrics": {
                    "ligand_plddt": plddt,
                    "ligand_ipsae_min": ipsae,
                    "ligand_pose_rmsd": lig_rmsd,
                    "protein_backbone_rmsd": bb_rmsd,
                    "weighted_score": weighted,
                },
            }],
        }))
        ev_bad_cif = RoseTTAFold3Evaluator(
            runner,
            tmp_path / "ev_bad_cif",
            {
                "diffusion_batch_size": 1,
                "sample_scoring": legacy_scoring,
                "initial_sample": {
                    "structure_path": str(bad_cif),
                    "request_dir": str(bad_cif_req_dir),
                    "sample_id": sample_id,
                },
            },
        )
        with pytest.raises(ValueError, match="outside 1.5-2.5 angstrom"):
            ev_bad_cif.evaluate_for_sample_loss(EvaluationRequest({"AB": fold}))
        assert runner.calls == 0


def test_covalent_bond_policy_distinguishes_loss_history_and_rejects_mixed_definitions(tmp_path):
    from astrolabe.design.decision_context import history_conflicts, history_definitions
    from astrolabe.evaluators.ligand_sample_metrics import DEFINITION, metric_definition
    from astrolabe.losses.base import LossEngine
    from astrolabe.losses.confidence import ligand_sample_pass_fraction

    fold = CoreInput(
        name="AB",
        chains=(ProteinChain(id="A", sequence="A" * 22, ptms=()), Ligand(id="B", ccd_ids=("LIG",))),
        rng_seeds=(7,),
    )
    cif = _write_synthetic_complex_cif(tmp_path / "s.cif")

    def _bound_scores(definition: str, request_id: str) -> Scores:
        metrics = score_metrics(
            {"weighted_score": 0.75, "ligand_sample_geometry_pass": True},
            valid=True,
            definition=definition,
        )
        sample = SamplePrediction(SampleKey("seed-7_sample-0", 7), cif, metrics)
        prediction = StatePrediction("AB", (sample,), sample.key)
        scores = Scores(
            names=["AB"],
            overall=OverallScores(),
            per_residue=PerResidueScores(),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures={"AB": cif}),
        )
        scores.bind_producer("rf3", request_id)
        return bind_sample_loss_evidence(
            CoreEvaluation(request_id, scores, (prediction,), ()),
            observe_evaluation_inputs({"AB": fold}),
        )

    def _measure(definition: str, request_id: str):
        state = global_config.RuntimeState()
        ctx = ActiveRuntimeContext.from_runtime_context(state)
        with use_runtime_context(ctx):
            engine = LossEngine(
                {
                    "loss_terms": {
                        "lig_score": {"_type": "ligand_sample_weighted_score"},
                        "lig_pass": {"_type": "ligand_sample_pass_fraction"},
                    },
                    "expression_terms": {},
                },
                runtime_context=ctx,
            )
            engine.setup("lig_score", None, None)
            _, env = engine.compute_loss(_bound_scores(definition, request_id), {})
            return history_definitions(env)

    default_defs = _measure(DEFINITION, "req-default")
    default_defs_2 = _measure(DEFINITION, "req-default-2")
    loose_defs = _measure(metric_definition((1.35, 2.5)), "req-loose")
    loose_defs_2 = _measure(metric_definition((1.35, 2.5)), "req-loose-2")
    tight_defs = _measure(metric_definition((1.5, 2.0)), "req-tight")

    # Default policy keeps the historical definition payload (no native_definitions key) and never self-conflicts.
    assert "native_definitions" not in json.loads(default_defs["lig_score"])
    assert history_conflicts(default_defs, default_defs_2) == set()
    assert history_conflicts(loose_defs, loose_defs_2) == set()

    # Changing covalent_bond_distance_range triggers history conflicts for both loss terms.
    conflicts_default_vs_loose = history_conflicts(loose_defs, default_defs)
    assert {"lig_score", "lig_pass"} <= conflicts_default_vs_loose
    conflicts_loose_vs_tight = history_conflicts(tight_defs, loose_defs)
    assert {"lig_score", "lig_pass"} <= conflicts_loose_vs_tight

    # Mixed scoring definitions across samples within one assembly are rejected by both losses.
    mixed_samples = (
        SamplePrediction(
            SampleKey("seed-7_sample-0", 7),
            cif,
            score_metrics({"weighted_score": 0.7, "ligand_sample_geometry_pass": True}, valid=True, definition=DEFINITION),
        ),
        SamplePrediction(
            SampleKey("seed-7_sample-1", 7),
            cif,
            score_metrics(
                {"weighted_score": 0.8, "ligand_sample_geometry_pass": True},
                valid=True,
                definition=metric_definition((1.35, 2.5)),
            ),
        ),
    )
    with pytest.raises(ValueError, match="Mixed RF3 ligand scoring definition"):
        ligand_sample_weighted_score(_score_input(mixed_samples))
    with pytest.raises(ValueError, match="Mixed RF3 ligand scoring definition"):
        ligand_sample_pass_fraction(_score_input(mixed_samples))
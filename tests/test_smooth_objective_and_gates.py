"""CPU acceptance of interface scores, candidate gates and MPNN coordinate selection."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.config.expression_typecheck import validate_score_expressions
from astrolabe.config.loss_metadata import loss_index
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config
from astrolabe.config.structure_references import StructureReferences
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes, register_files
from astrolabe.core.runtime_context import bind_runtime_context
from astrolabe.evaluators.contract import Axis
from astrolabe.evaluators.scores import ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine, _clamp, loss_registry
from astrolabe.losses.confidence import ipsae_min, smooth_ipsae
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.structure_inputs import mutation_structure_input


def pdb(path, chains):
    lines = []
    for chain, sequence in chains.items():
        for pos, aa in enumerate(sequence, 1):
            residue = {"A": "ALA", "C": "CYS"}[aa]
            lines.append(f"ATOM  {len(lines)+1:5}  CA  {residue} {chain}{pos:4}    "
                         f"{float(pos):8.3f}{1.:8.3f}{2.:8.3f}  1.00 20.00           C  \n")
    path.write_text("".join(lines) + "END\n")
    return path


def prediction(path, assembly, matrix):
    result = Scores(names=[assembly], artifacts=ScoreArtifacts(structures={assembly: path}))
    result.residue_pair.publish("pae", assembly, [matrix], unit="angstrom",
                                axes=(Axis("residue"), Axis("residue")))
    return result


def test_continuous_dead_zone_and_positive_signal(tmp_path):
    path = pdb(tmp_path / "pair.pdb", {"A": "A", "B": "A"})

    def score(x, y=None):
        matrix = np.array([[0., x], [x if y is None else y, 0.]])
        result = prediction(path, "AB", matrix)
        return smooth_ipsae(result, "A", "B")["AB"]

    values = [score(x) for x in (20, 18, 12, 11, 10, 9.5, 8, 5)]
    assert all(0 < a < b for a, b in zip(values, values[1:]))
    assert score(10 + 1e-7) == pytest.approx(score(10 - 1e-7), abs=1.1e-8)
    assert score(18, 20) < score(11, 20) < score(9.5, 20)
    assert score(0) == 1
    assert score(20) == pytest.approx(0.2)
    assert score(10) == pytest.approx(0.5)
    assert score(5) == pytest.approx(0.8)
    assert score(8, 5) == pytest.approx(0.75 * 100/164 + 0.25 * 0.8)


def test_mixed_pae_improves_across_cutoff(tmp_path):
    path = pdb(tmp_path / "mixed.pdb", {"A": "A", "B": "AA"})
    values = []
    for x in (20, 12, 10, 9.75, 9.5, 8, 5):
        matrix = np.array([[0., 5., x], [2., 0., 0.], [3., 0., 0.]])
        values.append(smooth_ipsae(prediction(path, "AB", matrix), "A", "B")["AB"])
    assert all(0 < a < b <= 1 for a, b in zip(values, values[1:])), values


def test_random_single_pae_improvements_never_lower_score(tmp_path):
    path = pdb(tmp_path / "random.pdb", {"A": "AAA", "B": "AAAA"})
    rng = np.random.default_rng(42)

    def score(matrix):
        return smooth_ipsae(prediction(path, "AB", matrix), "A", "B")["AB"]

    for _ in range(8):
        matrix = rng.uniform(0, 25, (7, 7))
        baseline = score(matrix)
        for i, j in np.ndindex(matrix.shape):
            if (i < 3) == (j < 3):
                continue
            improved = matrix.copy()
            improved[i, j] *= rng.random()
            assert 0 < baseline <= score(improved) <= 1


def test_mixed_cutoff_continuity_and_registered_loss_engine(tmp_path):
    path = pdb(tmp_path / "mixed.pdb", {"A": "A", "B": "AA"})
    options = {"_type": "smooth_ipsae", "chain_a": "A", "chain_b": "B"}
    engine = LossEngine({"loss_terms": {"interface": options}}, runtime_context=context(A="A", B="AA"))
    engine.setup("interface + 0.5 * clamp(0.94, 0, 0.88)", None, None)
    observed = []
    for x in (10 - 1e-6, 10 + 1e-6):
        matrix = np.array([[0., 5., x], [2., 0., 0.], [3., 0., 0.]])
        result = prediction(path, "AB", matrix)
        weighted, env = engine.compute_loss(result, runtime_config={})
        # At x=10 the forward row averages 0.8 and 0.5; the best reverse row has PAE 2.
        assert weighted == pytest.approx(0.75 * 0.65 + 0.25 * 100/104 + .44, abs=2e-8)
        observed.append(env["interface"])
    assert 0 < observed[0] - observed[1] < 4e-8


@pytest.mark.parametrize("name", ["ipsae_min", "smooth_ipsae"])
def test_token_mode_requests_original_sample_evidence(name):
    term = {"_type": name, "chain_a": "A", "chain_b": "B", "pae_level": "native_token", "_for": "AB"}
    engine = LossEngine({"loss_terms": {"pair": term}}, runtime_context=context(A="A", B="A"))
    engine.setup("pair", None, None)
    assert engine.needs_sample_loss_evidence(["AB"])
    assert not engine.needs_sample_loss_evidence(["A"])
    with pytest.raises(ValueError, match="sample evidence"):
        engine.compute_loss(Scores(names=["AB"]), runtime_config={})


def reference_direction(block):
    scores = [0.]
    for row in block:
        selected = [float(x) for x in row if x < 10]
        if selected:
            d0 = max(1., 1.24 * (max(26, len(selected)) - 15)**(1/3) - 1.8)
            scores.append(sum(1 / (1 + (x/d0)**2) for x in selected) / len(selected))
    return max(scores)


def test_trimer_pool_is_one_block_and_legacy_pairs_unchanged(tmp_path):
    path = pdb(tmp_path / "trimer.pdb", {"A": "A"*12, "B": "A"*12, "C": "A"*12, "D": "AA"})
    matrix = np.full((38, 38), 24.)
    matrix[:36, 36:] = [2., 10.]
    matrix[36, :36] = np.repeat([4., 6., 8.], 12)
    result = prediction(path, "ABCD", matrix)
    left = ["A", "B", "C"]
    expected = min(reference_direction(matrix[:36, 36:]), reference_direction(matrix[36:, :36]))
    legacy = ipsae_min(result, left, "D")["ABCD"]
    assert legacy == pytest.approx(1 / 65)
    assert ipsae_min(result, "B", "D")["ABCD"] == pytest.approx(1 / 37)
    assert ipsae_min(result, ["B"], ["D"], pool_chains=True)["ABCD"] == pytest.approx(1 / 37)
    pooled = ipsae_min(result, left, "D", pool_chains=True)["ABCD"]
    assert pooled == pytest.approx(expected)
    assert pooled != pytest.approx(legacy)
    abc_to_d = (100/104 + 100/200) / 2
    d_to_abc = (100/116 + 100/136 + 100/164) / 3
    assert smooth_ipsae(result, "D", left, pool_chains=True)["ABCD"] == pytest.approx(
        0.75 * abc_to_d + 0.25 * d_to_abc
    )
    with pytest.raises(ValueError, match="disjoint"):
        ipsae_min(result, left, "C", pool_chains=True)
    with pytest.raises(ValueError, match="Unknown"):
        ipsae_min(result, ["A", "Z"], "D", pool_chains=True)


def protein(sequence):
    return SimpleNamespace(type=ProtomerTypes.PROTEIN, sequence=sequence,
                           mutated_sequence=sequence, length=len(sequence),
                           mutable_mask=np.ones(len(sequence), dtype=bool),
                           aggregate_bool=lambda mask: mask, tied_positions=[])


def context(**sequences):
    ctx = global_config.build_runtime_context(global_config.RuntimeState())
    ctx.design_state.protomers = {key: protein(seq) for key, seq in sequences.items()}
    return ctx


def test_clamp_expression_and_bad_bounds():
    engine = LossEngine({"loss_terms": {}}, runtime_context=context(A="AA"))
    engine.setup("1", None, None)
    expr = "smooth_ipsae + 0.5 * clamp(binder_ptm, 0.0, 0.88)"
    def errors(expression):
        return validate_score_expressions(
            stages={"test": {"weighted_score_expression": expression}},
            expression_terms={}, loss_names={"smooth_ipsae", "binder_ptm"},
            oligomers=[], protomers=[], metric_references={},
        )
    assert not errors(expr)
    assert errors("clamp(binder_ptm, 0.0)")
    assert errors("clamp(binder_ptm, 1.0, 0.0)")
    for ptm, expected in [(-1, .1), (.6, .4), (.94, .54)]:
        assert engine.weighted_score({"smooth_ipsae": .1, "binder_ptm": ptm}, expr) == pytest.approx(expected)
    assert engine.weighted_score({}, "clamp(5, lo=2, hi=2)") == 2
    with pytest.raises(RuntimeError, match="lo <= hi"):
        engine.weighted_score({}, "clamp(1, 3, 2)")


def test_clamp_rejects_nan():
    with pytest.raises(ValueError):
        _clamp(float("nan"), 0, 1)
    engine = LossEngine({"loss_terms": {}}, runtime_context=context(A="AA"))
    engine.setup("1", None, None, acceptance_gate="clamp(binder_ptm, 0, 1) != 0")
    with pytest.raises(RuntimeError, match="clamp"):
        engine.passes_acceptance_gate({"binder_ptm": float("nan")})


REFERENCE = "CAQAVCQD"
TERMS = {
    "charge": {"_type": "net_charge"},
    "acidic": {"_type": "net_charge", "ph": 3.0},
    "hydro": {"_type": "hydrophobic_fraction"},
    "patch": {"_type": "max_hydrophobic_patch"},
    "count": {"_type": "cys_count"},
    "kept": {"_type": "conserved_cys_preserved", "positions": "1,6"},
    "free": {"_type": "unpaired_cys_delta", "reference_sequence": REFERENCE, "pairs": [[1, 6]]},
}


@pytest.mark.parametrize("gate,violating", [
    ("charge < 1", "CKKKVCKK"),
    ("hydro <= 0.5", "CAAAACVA"),
    ("patch <= 2", "CAAAVCQD"),
    ("count == 2", "CAQAVCCD"),
    ("kept == 1", "ACQAVCQD"),
    ("free == 0", "AAQAVCQD"),
    ("free == 0", "CAQAVCCD"),
])
def test_candidate_metrics_gate_even_when_evaluation_is_reused(gate, violating):
    terms = {alias: {**term, "included_protomers": "A"} for alias, term in TERMS.items()}
    ctx = context(A=REFERENCE)
    engine = LossEngine({"loss_terms": terms}, runtime_context=ctx)
    engine.setup("clamp(charge, -1, 1) + acidic + hydro + patch + count + kept + free",
                 None, None, acceptance_gate=gate)
    result = Scores(names=["A"])
    _, env = engine.compute_loss(result, runtime_config={})
    assert env["charge"] < 0 < env["acidic"]
    assert (env["hydro"], env["patch"], env["count"], env["kept"], env["free"]) == (3/8, 2, 2, 1, 0)
    assert engine.passes_acceptance_gate(env)
    ctx.design_state.protomers["A"].mutated_sequence = violating
    _, after = engine.compute_loss(result, runtime_config={})
    assert not engine.passes_acceptance_gate(after)
    if violating == "ACQAVCQD":
        assert after["count"] == 2 and after["free"] == 2


def test_patch_stops_at_chain_boundary_and_registry_matches_preflight():
    for name in {"smooth_ipsae", "ipsae_min", *(term["_type"] for term in TERMS.values())}:
        assert name in loss_registry.valid_losses
        assert name in loss_index()
    engine = LossEngine({"loss_terms": {"patch": {"_type": "max_hydrophobic_patch",
                                                 "included_protomers": "A,B"}}},
                        runtime_context=context(A="QAA", B="AVQ"))
    engine.setup("patch", None, None)
    assert engine.compute_loss(Scores(names=["AB"]), runtime_config={})[0] == 2


def validate(**fields):
    cfg = OmegaConf.create({"enable_pyrosetta": False, **fields})
    messages = []
    validate_startup_config(cfg, check_dependencies=False, preview_messages=messages)
    return "\n".join(messages)


def test_sequence_gates_without_evaluator():
    terms = {alias: {**term, "included_protomers": "A"} for alias, term in TERMS.items()}
    validate(
        seqs={"A": REFERENCE}, loss={"loss_terms": terms},
        mutator={"MCMC": {"mutation_method": "random", "select_positions": "random"},
                 "mutator_terms": {"edit": {"_type": "mcmc"}}},
        stages={"default": {"oligo": ["A"], "evaluator": [], "mutators": ["edit"],
                            "mutation_num": 1, "weighted_score_expression": " + ".join(terms)}},
    )


def test_validation_warns_only_for_unlocked_cys(tmp_path, caplog):
    seq = "Q"*21 + "C" + "Q"*72 + "C"
    message = validate(seqs={"A": seq}, dry_run=True)
    assert "unlocked Cys" in caplog.text and "[22, 95]" in message and "+C" in message
    assert "unlocked Cys" not in validate(seqs={"A": "+" + seq})
    assert "unlocked Cys" not in validate(seqs={"A": "ACQ +C"})
    assert "unlocked Cys" not in validate(seqs={"A": "ACQ"})
    bonds = [{"a": {"proto": "A", "pos": 22, "atom": "SG"},
              "b": {"proto": "A", "pos": 95, "atom": "SG"}}]
    assert "unlocked Cys" not in validate(seqs={"A": seq}, cyclization={"bonds": bonds})
    source = pdb(tmp_path / "input.pdb", {"X": "CAAC"})
    assert "unlocked Cys" not in validate(seqs={"A": "file:X"}, named_files={"file": str(source)}, dry_run=True)


@pytest.mark.parametrize("term", [
    {"_type": "net_charge", "included_protomers": "A", "ph": 15.},
    {"_type": "unpaired_cys_delta", "included_protomers": "A", "reference_sequence": "CC", "pairs": [[1, 1]]},
    {"_type": "smooth_ipsae", "chain_a": "A", "chain_b": "B", "pool_chains": "false"},
])
def test_invalid_metric_options_rejected_before_dispatch(term):
    with pytest.raises(StartupValidationError):
        validate(loss={"loss_terms": {"metric": term}})


def test_step_one_reference_is_auditable_and_not_a_prediction(tmp_path, caplog):
    ref = pdb(tmp_path / "source.pdb", {"X": "CA", "Y": "A"})
    predicted = pdb(tmp_path / "eval.pdb", {"A": "CA", "B": "A"})
    scores = prediction(predicted, "AB", np.full((3, 3), 5.))
    ctx = context(A="CA", B="A")
    ctx.runtime_resources.out_dir = tmp_path
    spec = {"file": "template", "chain_map": {"X": "A", "Y": "B"}, "oligo": "AB"}
    mutator = LigandMPNNMutator(None, initial_structure_reference="seed")
    with bind_runtime_context(ctx), caplog.at_level(logging.INFO):
        register_files({"template": str(ref)})
        ctx.initializer_state.structure_references = StructureReferences({"seed": spec})
        for step in (0, 1, 2):
            runtime = {"step": step}
            with mutation_structure_input(mutator, scores, runtime) as prepared:
                features = mutator.prepare_mutation_input(ctx.design_state.protomers, prepared, runtime)
                path = Path(features["AB"]["pdb_path"])
                if step == 1:
                    assert path != predicted
                    assert not prepared.confidence.read("pae", "AB").observations
                    manifest = json.loads((path.parent / "manifest.json").read_text())
                    assert manifest["name"] == "seed" and manifest["source_path"] == str(ref)
                    assert manifest["normalized_path"] == str(path)
                else:
                    assert path == predicted
        assert "step=1 initial_structure_reference=seed" in caplog.text
        assert scores.artifacts.structures["AB"] == predicted
        assert ipsae_min(scores, "A", "B")["AB"] == pytest.approx(1/26)
        with pytest.raises(ValueError, match="active assembly"):
            with mutation_structure_input(mutator, Scores(names=["A"]), {"step": 1}):
                pytest.fail("wrong assembly was allowed")


def test_step_one_seed_does_not_replace_transition_reference(tmp_path, monkeypatch):
    source = pdb(tmp_path / "seed.pdb", {"X": "CA"})
    current = pdb(tmp_path / "current.pdb", {"A": "CA"})
    prior = pdb(tmp_path / "prior.pdb", {"A": "CA"})
    ctx = context(A="CA")
    ctx.runtime_resources.out_dir = tmp_path
    references = StructureReferences({"seed": {"file": "template", "chain_map": {"X": "A"}, "oligo": "A"}})
    ctx.initializer_state.structure_references = references
    gate = SimpleNamespace(weight=1., reference_scores=prediction(prior, "A", np.zeros((2, 2))))
    inputs = []

    def design_sequences(**features):
        inputs.append(Path(features["pdb_path"]))
        return {"sampling_probs": np.full((2, 20), 0.05)}

    runner = SimpleNamespace(design_sequences=design_sequences)
    mutator = LigandMPNNMutator(runner, initial_structure_reference="seed")
    monkeypatch.setattr(mutator, "prepare_mutation_output", lambda *args: None)
    with bind_runtime_context(ctx):
        register_files({"template": str(source)})
        mutator.mutate(ctx.design_state.protomers, prediction(current, "A", np.zeros((2, 2))),
                       {"step": 1, "transition_consistency_gate_context": gate})
        seed = references.resolve("seed").scores().artifacts.structures["A"]
        assert inputs == [Path(seed), prior]


@pytest.fixture
def seeded_config(tmp_path):
    defaults = OmegaConf.load(Path(__file__).parents[1] / "config/components/mutator/LigandMPNN.yaml")
    term = {"_type": "mpnn", "backend": "ligandmpnn", "initial_structure_reference": "seed"}
    return dict(
        mutator={"LigandMPNN": defaults, "mutator_terms": {"design": term}},
        weight_path={"ligandmpnn": str(tmp_path)}, dry_run=True, seed=1, exclude_AA=[],
        seqs={"A": "CA", "B": "A"}, named_files={"ref": str(tmp_path / "source.pdb")},
        structure_references={"seed": {"file": "ref", "chain_map": {"X": "A", "Y": "B"}, "oligo": "AB"}},
    )


def test_initial_reference_validation(seeded_config):
    config = seeded_config
    spec = config.pop("structure_references")["seed"]
    with pytest.raises(StartupValidationError, match="initial_structure_reference"):
        validate(**config)
    config["structure_references"] = {"seed": spec}
    assert "step=1 initial_structure_reference=seed" in validate(**config)
    spec["sequence_policy"] = "length_only"
    with pytest.raises(StartupValidationError, match="strict sequence identity"):
        validate(**config)


@pytest.mark.parametrize("algorithm", ["protein_beam", "beam", "sequential"])
def test_step_one_seed_rejects_explicit_search(seeded_config, algorithm):
    search = {"algorithm": algorithm}
    if algorithm == "protein_beam":
        search["execution"] = {
            "socket_path": None, "workers": 1, "in_flight": 1,
            "resume": False, "retry_interrupted": False,
        }
    with pytest.raises(StartupValidationError, match=r"initial_structure_reference.*search"):
        validate(**seeded_config, search=search)
    del seeded_config["mutator"]["mutator_terms"]["design"]["initial_structure_reference"]
    validate(**seeded_config, search=search)


@pytest.mark.parametrize("setting", ["see_previous_mutations", "stack_pre_update"])
def test_step_one_seed_rejects_pre_update(seeded_config, setting):
    mutator = seeded_config["mutator"]
    if setting == "stack_pre_update":
        mutator[setting] = True
    else:
        mutator["mutator_terms"]["design"][setting] = True
    with pytest.raises(StartupValidationError, match=rf"initial_structure_reference.*{setting}"):
        validate(**seeded_config)


@pytest.mark.parametrize("batch", [
    {"count": 2},
    {"count": 2, "mode": "pool"},
    {"count": 2, "prefetch": True},
    {"count": 1, "structure_refs": {"design": ".model.structure"}},
])
def test_step_one_seed_rejects_proposal_batch(seeded_config, batch):
    seeded_config["mutator"]["proposal_batch"] = batch
    seeded_config["stages"] = {"default": {
        "oligo": ["AB"], "mutators": ["design"], "evaluator": "model",
        "mutation_num": 1, "weighted_score_expression": "0",
    }}
    seeded_config["evaluator"] = {"evaluator_terms": {"model": {"_type": "dummy", "write_structure": True}}}
    with pytest.raises(StartupValidationError, match=r"initial_structure_reference.*proposal_batch"):
        validate(**seeded_config)


@pytest.mark.parametrize("kind, options", [
    ("net_charge", {"included_protomers": "A", "ph": "${settings.ph}"}),
    ("ipsae_min", {"chain_a": "A", "chain_b": "B",
                   "pool_chains": "${settings.pool}", "pae_level": "${settings.level}",
                   "pae_cutoff": "${settings.cutoff}"}),
    ("smooth_ipsae", {"chain_a": "A", "chain_b": "B",
                      "pool_chains": "${settings.pool}", "pae_level": "${settings.level}",
                      "pae_cutoff": "${settings.cutoff}"}),
    ("unpaired_cys_delta", {"included_protomers": "A",
                            "reference_sequence": "${settings.reference}", "pairs": [[1, 5]]}),
    ("unpaired_cys_delta", {"included_protomers": "A",
                            "reference_sequence": "CAAAC", "pairs": "${settings.pairs}"}),
    ("unpaired_cys_delta", {"included_protomers": "A",
                            "reference_sequence": "CAAAC", "pairs": [[1, "${settings.site}"]]}),
])
def test_metric_validation_defers_unresolved_fields_only_in_preview(kind, options):
    from astrolabe.config.loss_config import loss_parameter_errors

    metadata = loss_index()[kind]
    kwargs = dict(path="loss.loss_terms.metric", kind=kind,
                  required=metadata.required_params, optional=metadata.optional_params)
    assert not list(loss_parameter_errors(options, allow_unresolved=True, **kwargs))
    assert list(loss_parameter_errors(options, allow_unresolved=False, **kwargs))


def test_unresolved_metric_field_does_not_hide_invalid_sibling():
    from astrolabe.config.loss_config import loss_parameter_errors

    metadata = loss_index()["smooth_ipsae"]
    errors = list(loss_parameter_errors(
        {"chain_a": "A", "chain_b": "B", "pool_chains": "${settings.pool}",
         "pae_level": "invalid", "pae_cutoff": 0},
        path="loss.loss_terms.metric", kind="smooth_ipsae",
        required=metadata.required_params, optional=metadata.optional_params,
        allow_unresolved=True,
    ))
    assert len(errors) == 2
    assert any(".pae_level:" in error for error in errors)
    assert any(".pae_cutoff:" in error for error in errors)


def test_sequence_loss_fields_can_be_deferred_in_startup_preview():
    cfg = OmegaConf.create({
        "enable_pyrosetta": False,
        "seqs": {"A": "CAAAC"},
        "loss": {"loss_terms": {
            "kept": {"_type": "conserved_cys_preserved", "included_protomers": "A",
                     "positions": "${settings.positions}"},
            "charge": {"_type": "net_charge", "included_protomers": "A", "ph": "${settings.ph}"},
            "free": {"_type": "unpaired_cys_delta", "included_protomers": "A",
                     "reference_sequence": "${settings.reference}", "pairs": "${settings.pairs}"},
        }},
    })
    active = validate_startup_config(cfg, check_dependencies=False, resolve_environment=False)
    assert set(active) == {"kept", "charge", "free"}


def test_cys_preview_does_not_use_random_length_upper_bound_as_offset():
    from astrolabe.config.task_references import sequence_inventory

    seqs = {"A": "5-10 CAAAC", "B": "5-10@span", "C": "span CAAAC"}
    bounds, segments, _ = sequence_inventory(
        seqs, {}, {}, check_paths=False,
        fail=lambda path, message: pytest.fail(f"{path}: {message}"),
    )
    assert bounds == {"A": 15, "B": 10, "C": 15}
    assert not segments.mutable_cys
    assert "unlocked Cys positions" not in validate(seqs={"A": "5-10 CAAAC"})
    assert "[6, 10]" in validate(seqs={"A": "5-5 CAAAC"})
    assert "[1, 5]" in validate(seqs={"A": "CAAAC 5-10 CAAAC"})


def test_cys_preview_respects_check_paths_false(tmp_path, monkeypatch):
    from astrolabe.config.task_references import sequence_inventory

    source = pdb(tmp_path / "input.pdb", {"X": "CAAC"})
    files = {"file": str(source)}
    seqs = {"A": "file:X"}

    def unexpected_read(filename):
        pytest.fail(f"structure read with check_paths=False: {filename}")

    with monkeypatch.context() as patch:
        patch.setattr("astrolabe.core.structure_parser.create_structure_parser", unexpected_read)
        bounds, segments, structure = sequence_inventory(
            seqs, {}, files, check_paths=False,
            fail=lambda path, message: pytest.fail(f"{path}: {message}"),
        )
        assert bounds == {"A": None}
        assert not segments.mutable_cys
        assert structure("file") is None
        message = validate(seqs=seqs, named_files=files, dry_run=True)
        assert "unlocked Cys positions" not in message

    assert "[1, 4]" in validate(seqs=seqs, named_files=files)


@pytest.mark.parametrize("lo, hi", [
    (-float("inf"), float("inf")),
    (-float("inf"), 1.0),
    (0.0, float("inf")),
    (float("nan"), 1.0),
    (0.0, float("nan")),
])
def test_clamp_rejects_nonfinite_bounds(lo, hi):
    with pytest.raises(ValueError, match="finite"):
        _clamp(0.5, lo, hi)

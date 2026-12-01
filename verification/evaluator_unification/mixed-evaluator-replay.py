"""Replay named AF2/AF3 artifacts into the native adapters and LossEngine.

This is a CPU archive walkthrough, not an evaluator launcher or a unit suite.
Model returns are supplied only at the explicitly named replay boundaries.
"""
from collections import defaultdict
from dataclasses import replace
import json
import logging
from pathlib import Path
import re
import sys
from types import MethodType, SimpleNamespace

import gemmi
import numpy as np
from alphafold.common import protein
from alphafold.data import feature_processing
from alphafold.model.model import RunModel
from alphafold3.model.model import InferenceResult
from alphafold3.structure.parsing import from_mmcif
from omegaconf import OmegaConf

import alphafold
import alphafold3
import astrolabe
from astrolabe.evaluators import af2_stages
from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, ProteinChain
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.alphafold2 import AlphaFold2Evaluator
from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator
from astrolabe.evaluators.contract import CoordinateLabel, EvaluationRequest, SampleKey
from astrolabe.evaluators.dummy import DummyEvaluator
from astrolabe.evaluators.wrappers.alphafold3 import ResultsForSeed
from astrolabe.losses.base import LossEngine
from run import _merge_standard_scores

WORK = Path(sys.argv[1]).resolve(strict=True)
BASELINE = "--baseline" in sys.argv[2:]
AF2_PDB = Path("/tmp/astrolabe-evaluator-main-merge.6e59Pl/af2-replay/structures/step_002_A_model.pdb")
AF3_CATALOG = Path("/tmp/astrolabe-eval-unification.1R42jS0z/af3-native-2x2.catalog.json")


def configure(protomers):
    global_config.reset()
    global_config.set_variable("step", 2)
    global_config.init_const("out_dir", WORK)
    global_config.init_const("num_tokens", {})
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {
        name: SimpleNamespace(type=ProtomerTypes.PROTEIN, sequence=sequence,
                              mutated_sequence=sequence, components=[], homology={}, ptm_dict={})
        for name, sequence in protomers.items()
    })


def fold(state, sequences, seeds):
    return CoreInput(
        name=state, chains=[ProteinChain(id=chain, sequence=seq, ptms=[])
                            for chain, seq in sequences.items()], rng_seeds=seeds,
    )


def selector(positions, chain="A", *, sample=False):
    spec = {"identity": "complex", "expression": f"positions('{positions}', chain='{chain}')"}
    if sample and not BASELINE:
        spec["source"] = "sample"
    return spec


def score(result, *, pair=False, sample_mode=True, chain="A"):
    region = {"_type": "plddt", "selector": selector("1-2", chain, sample=sample_mode)}
    if sample_mode and BASELINE:
        region["selector_mode"] = "sample"
    terms = {"region": region}
    if pair:
        left, right = selector("1-2", sample=True), selector("4-6", sample=True)
        for name, row, col in (("forward", left, right), ("backward", right, left)):
            terms[name] = {"_type": "pae", "normalize_factor": 1,
                           "left": row, "right": col}
            if BASELINE:
                terms[name]["selector_mode"] = "sample"
    loss = LossEngine(OmegaConf.create({"loss_terms": terms}))
    loss.setup("region - forward - backward" if pair else "region", None, None)
    _, env = loss.compute_loss(result, {})
    return [env[name] for name in terms]


def compare(case, observed, expected):
    print(case, "Loss", observed, "reference", expected, flush=True)
    if not np.allclose(observed, expected, rtol=0, atol=3e-8):
        raise RuntimeError(f"{case}: archived label reference disagrees")


def rejection(case, operation, reason):
    try:
        operation()
    except ValueError as error:
        if reason in str(error):
            print(case, "rejected:", error, flush=True)
            return
        raise
    raise RuntimeError(f"{case}: expected rejection: {reason}")


def summarize(result, state="A"):
    evidence = result.sample_loss_evidence[state]
    print("request", evidence.request_id, "state", state, "seeds", evidence.input.rng_seeds,
          "selected", evidence.prediction.selected, "selected file", result.complex_paths[state])
    layouts = set()
    for sample in evidence.prediction.samples:
        print("sample", sample.key, "coordinate", sample.structure)
        for metric in sample.metrics:
            if metric.name in {"plddt", "residue_plddt", "full_pae"}:
                for dimension, axis in enumerate(metric.axes):
                    layout = (metric.name, dimension, axis.kind, axis.labels)
                    if layout not in layouts:
                        print("axis", metric.name, dimension, axis.kind,
                              " ".join(f"{label.chain_id}:{label.residue_index}" for label in axis.labels))
                        layouts.add(layout)
    return evidence


def af2_archive():
    # This four-residue PDB is the earlier CPU writer fixture, not a model run.
    native = protein.from_pdb_string(AF2_PDB.read_text())
    residue_type = protein.residue_constants.restypes
    sequence = "".join(residue_type[value] for value in native.aatype)
    configure({"A": sequence})
    request = EvaluationRequest({"A": fold("A", {"A": sequence}, [23])}, request_id="af2-writer-archive")
    evaluator = AlphaFold2Evaluator({"A": SimpleNamespace(multimer_mode=False)}, WORK / "af2")
    ca = protein.residue_constants.atom_order["CA"]
    evaluator.run_function = lambda inputs: {
        "A": [{"seed": 23, "prediction": {"plddt": native.b_factors[:, ca]}, "protein": native}]
    }
    result = evaluator.evaluate_for_sample_loss(request)
    evidence = summarize(result)
    pdb_ca = {(chain.name, residue.seqid.num): residue["CA"][0].b_iso
              for chain in gemmi.read_structure(str(AF2_PDB))[0] for residue in chain}
    labels = tuple(CoordinateLabel(*key) for key in pdb_ca)
    (sample,) = evidence.prediction.samples
    (metric,) = sample.metrics
    if sample.key != SampleKey("prediction-0", 23) or metric.axes[0].labels != labels:
        raise RuntimeError("AF2 native writer identity differs from the archived PDB and log")
    compare("AF2 PDB B-factor A:1-2", score(result), [np.mean([pdb_ca["A", n] for n in (1, 2)]) / 100])
    compare("AF2 legacy labelled residue score", score(result, sample_mode=False), [0.92])
    return result


def af3_archive():
    # Same archive reconstruction as /tmp/astrolabe-sample-loss.KJPljd/af3-replay.py.
    catalog = json.loads(AF3_CATALOG.read_text())
    (task,) = catalog["tasks"]
    native_input = json.loads(Path(task["source"]).read_text())
    (row,) = native_input["sequences"]
    sequence = row["protein"]["sequence"]
    seeds = native_input["modelSeeds"]
    root = Path(catalog["run_output"])
    returns = defaultdict(dict)
    reference = {}
    structures = {}
    print("AF3 public catalog run", catalog["run_id"])
    for row in task["coordinates"]:
        seed, index = map(int, re.search(r"/seed-(\d+)_sample-(\d+)/", row["sample"]).groups())
        structure = from_mmcif((root / row["path"]).read_text())
        sidecar = json.loads((root / row["artifacts"]["confidence"]["path"]).read_text())
        summary = json.loads((root / row["artifacts"]["scores"]["path"]).read_text())
        if not np.array_equal(structure.chain_id, sidecar["atom_chain_ids"]) or not np.allclose(
            structure.atom_b_factor, sidecar["atom_plddts"], atol=0.011, rtol=0,
        ):
            raise RuntimeError(f"CIF/confidence attachment for native key {(seed, index)} differs")
        metadata = {k: np.asarray(v, dtype=np.float32) if isinstance(v, list)
                    else (np.nan if v is None else v) for k, v in summary.items()}
        metadata.update(iptm_ichain=metadata["chain_ptm"], iptm_xchain=metadata["chain_iptm"],
                        predicted_distance_error=np.nan, pae_xchain=np.full(1, np.nan))
        for name in ("token_chain_ids", "token_res_ids"):
            metadata[name] = np.asarray(sidecar[name])
        pae = np.asarray(sidecar["pae"])
        numerical = {"full_pae": pae, "contact_probs": np.asarray(sidecar["contact_probs"])}
        returns[seed][index] = InferenceResult(structure, numerical, metadata, model_id=b"archive")
        token_a = metadata["token_chain_ids"] == "A"
        left = token_a & np.isin(metadata["token_res_ids"], [1, 2])
        right = token_a & np.isin(metadata["token_res_ids"], [4, 5, 6])
        a = structure.chain_id == "A"
        key = SampleKey(f"sample-{index}", seed)
        structures[key] = structure
        reference[key] = [
            np.mean([np.mean(structure.atom_b_factor[a & (structure.res_id == n)]) for n in (1, 2)]) / 100,
            np.mean(pae[np.ix_(left, right)]), np.mean(pae[np.ix_(right, left)]),
        ]
    configure({"A": sequence})
    request = EvaluationRequest({"A": fold("A", {"A": sequence}, seeds)}, request_id="af3-2x2-archive")
    def replay(alias, reverse_groups=False):
        evaluator = AlphaFold3Evaluator(SimpleNamespace(), WORK / alias)
        evaluator.alias = alias

        def native_return(*, fold_input, **kwargs):
            # Never reverse the within-seed list: AF3 assigns sample IDs here.
            order = reversed(fold_input.rng_seeds) if reverse_groups else fold_input.rng_seeds
            return [ResultsForSeed(seed=seed, full_fold_input=fold_input,
                                   inference_results=[returns[seed][i] for i in sorted(returns[seed])])
                    for seed in order]

        evaluator.predict_structure = native_return
        result = evaluator.evaluate_for_sample_loss(replace(request, request_id=alias))
        for sample in result.sample_loss_evidence["A"].prediction.samples:
            restored = from_mmcif(sample.structure.read_text())
            source = structures[sample.key]
            if (not np.array_equal(restored.coords, source.coords)
                    or not np.array_equal(restored.atom_b_factor, source.atom_b_factor)):
                raise RuntimeError(f"{alias}: sample coordinates did not come from {sample.key}")
        print(alias, "keyed coordinate and B-factor roundtrip exact")
        return result

    result = replay("af3-2x2-archive")
    evidence = summarize(result)
    if [sample.key for sample in evidence.prediction.samples] != list(reference):
        raise RuntimeError("AF3 archive order / sample keys differ")
    returned_reverse = replay("af3-reversed-native-seed-groups", reverse_groups=True)
    reversed_evidence = summarize(returned_reverse)
    expected_order = [key for seed in reversed(seeds) for key in reference if key.seed == seed]
    if ([sample.key for sample in reversed_evidence.prediction.samples] != expected_order
            or reversed_evidence.prediction.selected != evidence.prediction.selected):
        raise RuntimeError("AF3 group reversal changed sample identity or selection")
    for sample in reversed_evidence.prediction.samples:
        compare(f"AF3 reversed native groups {sample.key}",
                score(view(returned_reverse, reversed_evidence, [sample]), pair=True), reference[sample.key])
    compare("AF3 reversed native groups all samples", score(returned_reverse, pair=True),
            np.mean(list(reference.values()), axis=0))
    return result, reference


def view(result, evidence, samples):
    out = result.clone()
    selected = evidence.prediction.selected
    keys = {sample.key for sample in samples}
    out.sample_loss_evidence = {"A": replace(
        evidence, prediction=replace(evidence.prediction, samples=tuple(samples),
                                     selected=selected if selected in keys else None),
    )}
    return out


def permute(metric):
    # Only after the producer has bound labels and values. Permute by declared
    # labels (different permutations on the PAE row and column); not a join.
    values = metric.values
    axes = []
    for dimension, axis in enumerate(metric.axes):
        labels = axis.labels
        order = (labels[::-1] if dimension == 0 else (*labels[3:], *labels[:3]))
        positions = {label: index for index, label in enumerate(labels)}
        values = np.take(values, [positions[label] for label in order], axis=dimension)
        axes.append(replace(axis, labels=tuple(order)))
    return replace(metric, values=values, axes=tuple(axes))


def af3_reordered(result, reference):
    evidence = result.sample_loss_evidence["A"]
    samples = tuple(replace(sample, metrics=tuple(
        permute(metric) if metric.name in {"residue_plddt", "full_pae"} else metric
        for metric in sample.metrics
    )) for sample in reversed(evidence.prediction.samples))
    reordered = view(result, evidence, samples)
    print("ARTIFICIAL handoff: reversed keyed samples, reversed vector/row labels, rotated column labels")
    summarize(reordered)
    for sample in samples:
        compare(f"AF3 permuted {sample.key}", score(view(result, evidence, [sample]), pair=True),
                reference[sample.key])
    expected = np.mean(list(reference.values()), axis=0)
    compare("AF3 native all four samples", score(result, pair=True), expected)
    compare("AF3 perturbed all four samples", score(reordered, pair=True), expected)

    victim = samples[0]
    rejection("missing same-seed sample coordinate",
              lambda: score(view(result, evidence, [replace(victim, structure=None), *samples[1:]])),
              f"{victim.key} (request {evidence.request_id}): missing original sample coordinates")
    pae = next(metric for metric in victim.metrics if metric.name == "full_pae")
    left, right = pae.axes
    for case, invalid, expected_error in (
        ("missing PAE right-axis labels", replace(right, labels=None), "right: requires a verified residue/token axis"),
        ("wrong PAE right-axis chain", replace(right, labels=(replace(right.labels[0], chain_id="Z"),
                                                               *right.labels[1:])), "right: unmapped token axis label"),
    ):
        bad = replace(victim, metrics=tuple(
            replace(pae, axes=(left, invalid)) if metric is pae else metric for metric in victim.metrics
        ))
        rejection(case, lambda: score(view(result, evidence, [bad, *samples[1:]]), pair=True),
                  f"{victim.key} (request {evidence.request_id}): {expected_error}")
    return reordered, expected


def replacement(af2, af3, expected):
    # Sequential owners of the same state, not a correspondence of samples.
    for earlier, later, expected_value in ((af2, af3, expected[0]), (af3, af2, 0.92)):
        merged = _merge_standard_scores([earlier, later])
        latest = later.sample_loss_evidence["A"]
        if merged.sample_loss_evidence["A"] is not latest:
            raise RuntimeError("same-state merge carried forward the earlier request")
        compare(f"same-state owner {latest.request_id}", score(merged), [expected_value])

    input_a = af2.sample_loss_evidence["A"].input
    ((chain, _, sequence),) = input_a.chains
    dummy = DummyEvaluator(plddt=0.37).evaluate_for_sample_loss(
        EvaluationRequest({"A": fold("A", {chain: sequence}, list(input_a.rng_seeds))},
                          request_id="dummy-score-only-replacement")
    )
    for earlier in (af2, af3):
        merged = _merge_standard_scores([earlier, dummy])
        if (getattr(merged, "sample_loss_evidence", {}).get("A") is not None
                or getattr(merged, "residue_order", {}).get("A") is not None
                or merged.plddt["A"] != [0.37]):
            raise RuntimeError("unlabelled replacement inherited evidence or did not replace pLDDT")
        print("replacement numeric pLDDT", merged.plddt["A"], "no residue_order or sample evidence")
        rejection("unlabelled replacement / sample", lambda: score(merged),
                  "requires Core sample evidence for 'A'")
        rejection("unlabelled replacement / legacy", lambda: score(merged, sample_mode=False),
                  "requires a verified residue score axis for 'A'")


def af2_multimer_diagnostic():
    # Native prep and PDB writer; only the staged model return is synthetic.
    runner = SimpleNamespace(multimer_mode=True, pair_and_merge=feature_processing.pair_and_merge)
    runner.process_features = MethodType(RunModel.process_features, runner)
    dispatched_indices = []
    omit_atom_row = False

    def archived_shape(runner, features, **kwargs):
        native_ids = features["asym_id"].astype(int)
        dispatched_indices.append(features["residue_index"].tolist())
        ca = protein.residue_constants.atom_order["CA"]
        positions = np.zeros((len(native_ids), protein.residue_constants.atom_type_num, 3))
        mask = np.zeros(positions.shape[:2])
        mask[:, ca] = 1
        positions[:, ca, 0] = native_ids
        return {"plddt": 30.0 + 10 * native_ids, "structure_module": {
            "final_atom_positions": positions[:-1] if omit_atom_row else positions,
            "final_atom_mask": mask,
        }}

    def written_chains(path):
        return [
            (chain.name, "".join(gemmi.find_tabulated_residue(res.name).one_letter_code for res in chain),
             [res.seqid.num for res in chain], chain[0]["CA"][0].pos.x, chain[0]["CA"][0].b_iso)
            for chain in gemmi.read_structure(str(path))[0]
        ]

    original_staged_predict = af2_stages.staged_predict
    try:
        af2_stages.staged_predict = archived_shape
        for state, chain_c in (("ABC", "CGGG"), ("ABA", "AGGC")):
            configure({"A": "AGGC", "B": "AC", "C": chain_c})
            request = EvaluationRequest(
                {state: fold(state, {"A": "AGGC", "B": "AC", "C": chain_c}, [23])},
                request_id=f"af2-multimer-native-order-{state}",
            )
            evaluator = AlphaFold2Evaluator({state: runner}, WORK / "af2-multimer")
            out = evaluator.evaluate_for_sample_loss(request)
            evidence = summarize(out, state)
            (sample,) = evidence.prediction.samples
            (metric,) = sample.metrics
            native_rows = metric.values.tolist()
            expected_rows = [40.0] * 4 + ([50.0] * 4 + [60.0] * 2 if state == "ABA"
                                          else [50.0] * 2 + [60.0] * 4)
            compare(f"{state} untouched native confidence rows", native_rows, expected_rows)

            pdb_rows = written_chains(sample.structure)
            print(state, "Core PDB (ID, sequence, residue labels, CA x = asym_id, B-factor):", pdb_rows)
            native_chains = [("A", "AGGC", [1, 2, 3, 4], 1.0, 40.0)]
            if state == "ABC":
                expected_pdb = native_chains + [("B", "AC", [1, 2], 2.0, 50.0),
                                                ("C", "CGGG", [1, 2, 3, 4], 3.0, 60.0)]
                expected_scores = [0.40, 0.50, 0.60]
            else:
                expected_pdb = native_chains + [("C", "AGGC", [1, 2, 3, 4], 2.0, 50.0),
                                                ("B", "AC", [1, 2], 3.0, 60.0)]
                expected_scores = [0.40, 0.60, 0.50]
            legacy_expected = [(label, *row[1:]) for label, row in zip("ABC", expected_pdb, strict=True)]

            if state == "ABA" and BASELINE:
                if pdb_rows != legacy_expected:
                    raise RuntimeError("AF2 multimer baseline did not reproduce the native-label mismatch")
                rejection("AF2 ABA baseline B:1-2", lambda: score(out, chain="B"),
                          "for ('ABA', 'B') (4 vs 2 residues)")
            else:
                if pdb_rows != expected_pdb:
                    raise RuntimeError(f"AF2 {state}: writer changed physical chain labels or atom rows")
                compare(f"AF2 {state} physical A/B/C:1-2",
                        [score(out, chain=chain)[0] for chain in "ABC"], expected_scores)

            # The actual unconditioned, non-Core AF2 entry must not change.
            legacy = evaluator.evaluate(request.inputs, {"random_seed": 23})
            legacy_pdb = written_chains(legacy.complex_paths[state])
            print(state, "legacy PDB (same columns):", legacy_pdb)
            if legacy_pdb != legacy_expected or hasattr(legacy, "sample_loss_evidence"):
                raise RuntimeError(f"AF2 {state}: legacy coordinate release or evidence changed")
            compare(f"{state} legacy confidence rows", legacy.plddt[state][0], np.asarray(expected_rows) / 100)

        if not BASELINE:
            canonical = {"A": "AGGC", "B": "AC", "C": "CGGG"}
            evaluator = AlphaFold2Evaluator({"ABC": runner}, WORK / "af2-invalid")
            request = EvaluationRequest({"ABC": fold("ABC", canonical, [23])},
                                        request_id="af2-coordinate-rejection")
            runner._gh_initial_guess_cfg = {"query_residue_index_jumps": [{"after": 1, "offset": 9}]}
            rejection("shifted indices not rewritten by Core publication", lambda: evaluator.evaluate_core(request),
                      "Core PDB requires exact 1-based input residue labels")
            expected = [0, 10, 11, 12, 0, 10, 0, 10, 11, 12]
            print("offset residue_index reaching native inference seam:", dispatched_indices[-1])
            if dispatched_indices[-1] != expected:
                raise RuntimeError("AF2 publication changed the native input index offsets")
            del runner._gh_initial_guess_cfg
            invalid = replace(request, inputs={"ABC": fold(
                "ABC", {"A": "AGGC", "B": "AC", "AA": "CGGG"}, [23],
            )})
            rejection("multi-character Core chain label", lambda: evaluator.evaluate_core(invalid),
                      "cannot represent physical chain IDs")
            omit_atom_row = True
            rejection("truncated native atom-position tensor", lambda: evaluator.evaluate_core(request),
                      "Core PDB atom tensors do not match the native residue rows")
    finally:
        af2_stages.staged_predict = original_staged_predict


if __name__ == "__main__":
    # Expected rejections are printed with their full exception messages below.
    logging.getLogger("astrolabe.losses.base").setLevel(logging.CRITICAL)
    print("Replay mode", "baseline" if BASELINE else "fixed", "Astrolabe source", astrolabe.__file__, flush=True)
    print("Native libraries", alphafold.__file__, alphafold3.__file__, flush=True)
    af2 = af2_archive()
    af3, oracle = af3_archive()
    reordered, expected = af3_reordered(af3, oracle)
    replacement(af2, reordered, expected)
    af2_multimer_diagnostic()

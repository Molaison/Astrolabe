#!/usr/bin/env python3
"""Run bounded, real-coordinate score/Loss/stage acceptance, without inference.

This is an execution workflow on the bundled 9TP coordinates, not a unit-test
runner. The separate literal confidence example is explicitly not model data.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain
from astrolabe.decision_context import build_decision_score_context, passes_stage_entry_acceptance_gate
from astrolabe.design.legacy import scores_to_evidence
from astrolabe.design.native_scores import restore_scores, snapshot_scores
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import Assignment, Chemical, Occurrence, Polymer, key_for, make_candidate, make_system
from astrolabe.evaluators.contract import Axis, CoordinateLabel, EvaluationRequest, Metric
from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator
from astrolabe.evaluators.scores import ScoreObservation, ScoreOrigin, Scores
from astrolabe.losses.base import LossEngine
from astrolabe.stage_transition import snapshot_standard_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = root / "examples/input/9TP_cid.cif"
    if Path(inspect.getfile(Scores)).resolve() != root / "astrolabe/evaluators/scores.py":
        raise RuntimeError("The acceptance command imported a different checkout")
    model = MMCIFParser(QUIET=True).get_structure("9TP", str(source))[0]
    chains = []
    positions, coordinates, chain_labels = [], [], []
    for chain in model:
        residues = list(chain.get_residues())
        if all(residue.id[0] == " " for residue in residues):
            chains.append(ProteinChain(id=chain.id, sequence=seq1("".join(residue.resname for residue in residues)), ptms=[]))
            for residue in residues:
                positions.append(CoordinateLabel(chain.id, residue.id[1]))
                coordinates.append(residue["CA"].coord)
                chain_labels.append(chain.id)
        elif len(residues) == 1:
            chains.append(Ligand(id=chain.id, ccd_ids=[residues[0].resname]))
        else:
            raise ValueError("This workflow needs canonical protein chains or a single CCD per ligand chain")
    fold = Input(name="ABC", chains=chains, rng_seeds=[17])
    evaluator = GeneratedStructureEvaluator(initial_structures={"ABC": source})
    core = evaluator.evaluate_core(EvaluationRequest({"ABC": fold}, request_id="9tp-score-contract-cpu-17"))
    scores = core.scores

    # These are actual coordinate measurements. No distance is called PAE/PDE,
    # and stored B factors are not republished as prediction confidence.
    ca = np.asarray(coordinates, dtype=float)
    distances = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    different_chain = np.not_equal.outer(chain_labels, chain_labels)
    nearest_partner = np.min(np.where(different_chain, distances, np.inf), axis=1)
    axis = Axis("residue", tuple(positions))
    origin = ScoreOrigin("CPU CA-coordinate measurement", core.request_id, "Euclidean CA distances on the supplied coordinates")
    scores.overall.publish("ca_distance_mean", "ABC", [float(np.mean(distances))], unit="angstrom", origin=origin)
    scores.per_residue.publish("nearest_partner_ca_distance", "ABC", [nearest_partner], unit="angstrom", axes=(axis,), origin=origin)
    scores.residue_pair.publish("ca_distance", "ABC", [distances], unit="angstrom", axes=(axis, axis), origin=origin)
    original = scores.artifacts.samples[0]
    scores.residue_pair.native = (ScoreObservation(
        Metric("ca_distance", distances, "angstrom", (axis, axis)), "ABC", "assembly",
        origin.producer, core.request_id, original.sample, origin.definition, original,
    ),)
    scores.validate()

    global_config.reset()
    global_config.init_const("protomers", {})
    global_config.init_const("out_dir", output)
    engine = LossEngine({"loss_terms": {"stored_bfactor": {"_type": "bfactor_mean"}}})
    engine.setup("stored_bfactor", None, None, acceptance_gate="stored_bfactor > 80")
    first = build_decision_score_context(eval_result=scores, loss_computer=engine, runtime_config={})
    repeated, _ = engine.compute_loss(scores, {})
    cache_reuse = engine._extract_scores_with_registry_cached.cache_info()._asdict()
    if first.weighted_score != repeated or cache_reuse["hits"] < 1:
        raise RuntimeError("The real Loss did not reuse the unchanged score input")
    if not passes_stage_entry_acceptance_gate(eval_result=scores, loss_computer=engine, runtime_config={}):
        raise RuntimeError("The documented >80 stage gate rejected the measured B-factor mean")
    engine.setup("stored_bfactor", None, None, acceptance_gate="stored_bfactor > 90")
    rejected = not passes_stage_entry_acceptance_gate(eval_result=scores, loss_computer=engine, runtime_config={})
    if not rejected:
        raise RuntimeError("The documented >90 stage gate accepted the measured B-factor mean")
    stage = snapshot_standard_scores(scores, output_dir=output / "stage")
    stage_value, _ = engine.compute_loss(stage, {})
    if stage_value != first.weighted_score or scores.artifacts.structures["ABC"] != source:
        raise RuntimeError("Stage snapshot changed the source or the measured value")

    # Public durable snapshot -> fresh DataStore -> real Loss consumer.
    data = DataStore(output / "store")
    blob = snapshot_scores(scores, data)
    data.persist((blob,))
    restored = restore_scores(blob, DataStore(output / "store"), output / "restored")
    preserved = restore_scores(blob, DataStore(output / "store"), output / "preserve-paths", preserve_paths=True)
    if preserved.artifacts.samples[0].path != source or preserved.artifacts.structures["ABC"] != source:
        raise RuntimeError("preserve_paths retargeted the original sample or delivery")
    restored_value, _ = engine.compute_loss(restored, {})
    if restored_value != first.weighted_score:
        raise RuntimeError("Restored coordinates changed the real Loss result")
    if (not np.array_equal(restored.residue_pair.values("ca_distance", "ABC")[0], distances)
            or not np.array_equal(restored.per_residue.values("nearest_partner_ca_distance", "ABC")[0], nearest_partner)):
        raise RuntimeError("Round-trip changed the measured residue or residue-pair distances")
    if restored.artifacts.selected_predictions != scores.artifacts.selected_predictions:
        raise RuntimeError("Round-trip changed the original native selection")
    native = restored.residue_pair.native[0]
    if (native.sample != original.sample or native.metric.unit != "angstrom"
            or native.metric.axes != (axis, axis) or native.artifact is None
            or native.artifact.path.read_bytes() != source.read_bytes()):
        raise RuntimeError("Round-trip changed native sample, axes, units or original coordinates")

    # Translate actual measurements into the design Measurement contract.
    json_codec = JSONCodec()
    occurrences, assignments = [], []
    for chain in chains:
        mapping = data.put({"chain": chain.id, "positions": [label.residue_index for label in positions if label.chain_id == chain.id]}, json_codec)
        occurrences.append(Occurrence(key_for(("cpu-9tp", chain.id)), "cpu", "ABC", chain.id, chain.id, chain.id, mapping))
        value = (Polymer("protein", tuple(chain.sequence), ()) if isinstance(chain, ProteinChain)
                 else Chemical(data.put({"ccd": chain.ccd_ids[0]}, json_codec)))
        assignments.append(Assignment(chain.id, value))
    system = make_system(tuple(chain.id for chain in chains), tuple(occurrences), data.put({"assembly": "ABC"}, json_codec))
    candidate = make_candidate(system, tuple(assignments))
    evidence = scores_to_evidence(restored, system, candidate, data, state="cpu", producer_label="9tp-cpu")
    measured = [record for record in evidence.measurements if ".ca_distance." in record.quantity]
    if not measured or any(record.subjects[0].sample is not None for record in measured):
        raise RuntimeError("Measurement translation omitted distances or fabricated a design Sample binding")

    # Literal API example, explicitly separate from the real-coordinate run.
    literal = Scores(names=["literal-input"])
    literal.overall.publish("ptm", "literal-input", [0.0], unit="fraction", origin=ScoreOrigin("explicit contract input; not inference"))
    confidence_engine = LossEngine({"loss_terms": {"confidence": {"_type": "ptm"}}})
    confidence_engine.setup("confidence", None, None)
    zero, _ = confidence_engine.compute_loss(literal, {})
    literal.overall.publish("ptm", "literal-input", [1.0], unit="fraction")
    changed, _ = confidence_engine.compute_loss(literal, {})
    confidence_engine.compute_loss(literal, {})
    changed_cache = confidence_engine._extract_scores_with_registry_cached.cache_info()._asdict()
    if changed != 1.0 or changed_cache["misses"] != 2 or changed_cache["hits"] < 1:
        raise RuntimeError("A changed score value reused stale Loss output")
    try:
        literal.residue_pair.publish("ptm", "literal-input", [np.zeros((2, 2))], unit="fraction", axes=(Axis("residue"), Axis("residue")))
    except ValueError as error:
        scope_error = str(error)
    else:
        raise RuntimeError("A residue-pair scope accepted a global pTM metric")
    literal.availability[("pae", "literal-input")] = "unsupported"
    confidence_engine.setup("iptm", None, None)
    try:
        confidence_engine.compute_loss(literal, {})
    except ValueError as error:
        missing_error = str(error)
    else:
        raise RuntimeError("Missing ipTM was silently converted into a numerical score")
    if zero != 0.0 or scores.confidence.read("plddt", "ABC").status != "missing":
        raise RuntimeError("Missing confidence was confused with a numerical zero")

    receipt = {
        "status": "PASS", "input": str(source), "input_chains": {chain.id: len(chain.sequence) if isinstance(chain, ProteinChain) else chain.ccd_ids for chain in chains},
        "command": sys.argv, "cwd": str(Path.cwd()), "python": sys.executable, "host": platform.node(),
        "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "biopython", "omegaconf")},
        "evaluator": type(evaluator).__name__, "request_id": core.request_id,
        "native_sample": {"native_id": original.sample.native_id, "seed": original.sample.seed},
        "loss": {"type": "bfactor_mean", "value": first.weighted_score, "roundtrip_value": restored_value, "cache": cache_reuse},
        "stages": {"gt_80": first.hard_gate_passed, "gt_90_rejected": rejected, "snapshot_value": stage_value},
        "scopes": {"overall": "ca_distance_mean", "per_residue": list(nearest_partner.shape), "residue_pair": list(distances.shape)},
        "measured_zero_self_distance": float(distances[0, 0]), "zero_confidence_literal": zero, "missing_iptm_error": missing_error,
        "changed_confidence_literal": changed, "changed_metric_cache": changed_cache, "wrong_scope_error": scope_error,
        "unsupported_pae": literal.confidence.read("pae", "literal-input").status,
        "measurement_count": len(evidence.measurements), "native_request_sample_mapping": "retained; no fabricated design Sample",
        "preserve_paths": "original native sample and delivery retained",
        "artifacts": {"snapshot": str(output / "store"), "restored": str(output / "restored"), "stage": str(output / "stage")},
        "boundaries": "No model inference, GPU, mutator execution, throughput or scientific-equivalence claim. Literal confidence inputs are not model predictions.",
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

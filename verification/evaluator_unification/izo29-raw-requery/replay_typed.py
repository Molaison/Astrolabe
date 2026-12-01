"""Publish and cold-read an issued typed Raw through Runtime on CPU."""

import gc
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.evaluation_conditions import Condition, FocusSites, ResidueRef
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.legacy import LegacyContext
from astrolabe.design.native_core_prediction import (
    TypedPredictRequest, make_typed_evaluator_operation, read_typed_folding_inputs,
    read_typed_prediction, store_core_conditions,
)
from astrolabe.design.native_support import NativeBindings, native_score_artifact
from astrolabe.design.operations import INVOKE
from astrolabe.design.runtime import Runtime
from astrolabe.design.store import DataStore
from astrolabe.design.types import History, Requirement, Sample, key_for
from astrolabe.evaluators.contract import (
    Axis, CoordinateLabel, CoreEvaluation, Metric, SampleKey, SamplePrediction, StatePrediction,
)
from astrolabe.evaluators.dummy import DummyEvaluator
from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs
from astrolabe.losses.base import LossEngine


state = "AB"
sequences = {"A": "AG", "B": "G"}
a1, a2, b1 = (CoordinateLabel("A", 1), CoordinateLabel("A", 2), CoordinateLabel("B", 1))
labels = (a1, a2, b1)
contact_a = 'interface(4.0, source="chain:A", partner="chain:B", side="source")'
position_a1 = 'positions(1, chain="A")'
position_a2 = 'positions(2, chain="A")'
position_b1 = 'positions(1, chain="B")'


def write_pdb(path, xs):
    lines = [
        f"ATOM  {index:5d}  CA  {residue} {label.chain_id}{label.residue_index:4d}    "
        f"{x:8.3f}{0:8.3f}{0:8.3f}{1:6.2f}{20:6.2f}           C"
        for index, (label, residue, x) in enumerate(zip(labels, ("ALA", "GLY", "GLY"), xs), 1)
    ]
    path.write_text("\n".join((*lines, "END\n")))
    return path


def native_sample(path, index, plddt, pde, row_order, col_order):
    row, col = (Axis("residue", tuple(labels[i] for i in order))
                for order in (row_order, col_order))
    return SamplePrediction(SampleKey(f"dummy-{index}", 17), path, (
        Metric("plddt", np.asarray(plddt)[list(row_order)], "percent", (row,)),
        Metric("full_pde", np.asarray(pde)[np.ix_(row_order, col_order)], "angstrom", (row, col)),
    ))


def event(root, name):
    with (root / "dummy-events.txt").open("a") as log:
        print(name, file=log)


def construct_dummy(root):
    event(root, "constructor")

    class ArchiveDummy(DummyEvaluator):
        def _evaluate_core_projected(self, inputs, runtime_config):
            event(root, "evaluate")
            scores = self.evaluate(inputs, runtime_config)
            native = root / "native"
            native.mkdir()
            first = native_sample(
                write_pdb(native / "first.pdb", (0, 15, 3)), 0, (80, 40, 60),
                ((1, 4, 2), (5, 1, 8), (16, 10, 1)), (1, 2, 0), (2, 0, 1),
            )
            second = native_sample(
                write_pdb(native / "second.pdb", (15, 0, 3)), 1, (20, 100, 80),
                ((1, 13, 14), (17, 1, 6), (9, 12, 1)), (2, 0, 1), (1, 2, 0),
            )
            scores.complex_paths = {state: first.structure}
            scores.residue_order = {state: [("A", 1), ("A", 2), ("B", 1)]}
            scores.plddt = {state: [np.array([0.8, 0.4, 0.6]), np.array([0.2, 1.0, 0.8])]}
            scores.pde = {state: [3., 7.]}
            return scores, (StatePrediction(state, (first, second), first.key),)

    return ArchiveDummy()


def selector(expression, source="sample"):
    return {"source": source, "identity": "complex", "expression": expression}


def sample_terms(selection=contact_a, *, reverse=False):
    left, right = (position_b1, selection) if reverse else (selection, position_b1)
    return {
        "region": {"_type": "plddt", "selector": selector(selection)},
        "distance": {"_type": "pde", "left": selector(left), "right": selector(right)},
    }


def score(case, scores, terms, expression):
    loss = LossEngine(OmegaConf.create({"loss_terms": terms}))
    loss.setup(expression, None, None)
    objective, context = loss.compute_loss(scores, {})
    report = {"objective": float(objective), **{key: float(context[key]) for key in terms}}
    print(case, json.dumps(report, sort_keys=True))


def rejected(case, scores, term, reason):
    try:
        score(case, scores, {"term": term}, "term")
    except ValueError as error:
        if reason not in str(error):
            raise
        print(case, str(error))
        return
    raise RuntimeError(f"{case}: expected {reason}")


def requery(root, data, bindings, raw, envelope):
    folds = read_typed_folding_inputs(data, raw.folding)
    observations = observe_evaluation_inputs(folds)
    native_state, = raw.states
    scores = bindings.scores_for(envelope, root / "representative")
    print("restored envelope", native_score_artifact(envelope).content.codec,
          "representative", scores.complex_paths[state].name, "axis", scores.residue_order[state])
    terms = sample_terms()
    score("legacy aggregate", scores, {"distance": {"_type": "pde"}}, "distance")
    for name, selection in (("geometry", contact_a), ("A2", position_a2)):
        score(f"legacy pLDDT {name}", scores, {
            "region": {"_type": "plddt", "selector": selector(selection, "evaluation")},
        }, "region")
    rejected("legacy scalar PDE", scores, {"_type": "pde", "selector": selector(position_a1, "evaluation")},
             "does not match the score axis")
    for term in terms.values():
        rejected(f"restore alone {term['_type']}", scores, term, "requires Core sample evidence")

    with TemporaryDirectory(dir=root, prefix="rehydrated-") as staging:
        samples = []
        for index, record in enumerate(native_state.samples):
            attachment = record.coordinates
            path = Path(staging) / f"{index}-{attachment.relative_path.name}"
            path.write_bytes(data.get(attachment.content))
            model = gemmi.read_structure(str(path))[0]
            coordinates = [residue[0].pos.x for chain in model for residue in chain]
            metrics = tuple(Metric(item.name, data.get(item.values), item.unit, item.axes)
                            for item in record.metrics)
            print("sample", record.key, "A1/A2/B1 x", coordinates)
            for metric in metrics:
                print(metric.name, metric.unit, [list(axis.labels) for axis in metric.axes], metric.values.tolist())
            samples.append(SamplePrediction(record.key, path, metrics))
        prediction = StatePrediction(state, tuple(samples), native_state.selected)
        core = CoreEvaluation(raw.request_id, scores.clone(), (prediction,), native_state.conditions)
        live = bind_sample_loss_evidence(core, observations, coordinates=TemporaryDirectory(dir=root))
    clone = live.clone().filter_by_oligomer([state])
    owned_paths = tuple(sample.structure for sample in clone.sample_loss_evidence[state].prediction.samples)
    del core, live
    print("staged paths after release", [sample.structure.exists() for sample in samples],
          "bound paths while filtered clone lives", [path.exists() for path in owned_paths])
    score("baseline", clone, terms, "region - distance")
    score("weights only", clone, terms, "2 * region - distance")
    score("changed pLDDT only", clone, {**terms, "region": sample_terms(position_a1)["region"]},
          "region - distance")
    score("changed PDE only", clone, {**terms, "distance": sample_terms(position_a1)["distance"]},
          "region - distance")
    score("PDE reversed", clone, sample_terms(reverse=True), "region - distance")

    bound = clone.sample_loss_evidence[state]
    first, second = bound.prediction.samples
    plddt, pde = second.metrics
    for name, incomplete, term, reason in (
        ("missing sample coordinates", replace(second, structure=None),
         terms["region"], "missing original sample coordinates"),
        ("unlabelled PDE column", replace(second, metrics=(
            plddt, replace(pde, axes=(pde.axes[0], Axis("residue"))),
        )), terms["distance"], "right: requires a verified residue/token axis"),
    ):
        prediction = replace(bound.prediction, samples=(first, incomplete))
        partial = CoreEvaluation(raw.request_id, scores.clone(), (prediction,), native_state.conditions)
        rejected(name, bind_sample_loss_evidence(partial, observations), term, reason)
    del clone, bound
    gc.collect()
    print("bound paths after last view released", [path.exists() for path in owned_paths])


def main():
    action, directory = sys.argv[1:]
    logging.getLogger("astrolabe.losses.base").setLevel(logging.CRITICAL)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    global_config.reset()
    global_config.set_variable("step", 0)
    for name in ("segments", "protomers", "mutable_protomers", "named_files", "num_tokens"):
        global_config.init_const(name, {})
    for name in ("covalent_bonds", "cyclization", "user_ccd"):
        global_config.init_const(name, None)
    global_config.init_const("segment_manager", SegmentManager())
    global_config.init_const("out_dir", root)
    for name, sequence in sequences.items():
        global_config.protomers[name] = Protomer(name, sequence, "p")
    data = DataStore(root / "data")
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=(state,), data=data)
    bindings = NativeBindings(context, translation, data, root / "work")
    operation = make_typed_evaluator_operation(
        "dummy", lambda: construct_dummy(root), bindings, version="izo29-synthetic/v1",
        model_identity=key_for("izo29-dummy-cpu"),
    )
    with Runtime((operation, operation.initialization), data=data, root=root / "runtime") as runtime:
        runtime.preflight(tuple(Requirement(op.descriptor.alias, INVOKE, "required")
                                for op in (operation, operation.initialization)))
        with runtime.bind("work", History(key_for(()), ())):
            if action == "publish":
                conditions = store_core_conditions(data, {
                    state: (Condition(FocusSites((ResidueRef("A", 1),)), required=False),),
                })
                runtime.save("conditions", conditions)
            else:
                conditions = runtime.load("conditions")
            sample = Sample(key_for("izo29-two-sample-dummy"), state, 17, "0")
            request = TypedPredictRequest(translation.system, translation.candidate,
                                          (state,), (), (), (sample,), conditions)
            runtime.call("initialize", operation.initialization, operation.initialization_request)
            evidence = runtime.call("predict/0", operation, request)
            raw = read_typed_prediction(evidence, data)
            print(action, raw.request_id,
                  [(row.key.named_round, row.status) for row in runtime.attempts()],
                  [(item.state, len(item.samples), item.selected, item.conditions) for item in raw.states])
            if action == "requery":
                print("original producer paths present", (root / "native").exists())
                requery(root, data, bindings, raw, evidence)
    operation.shutdown()
    print("cumulative Dummy events", (root / "dummy-events.txt").read_text().splitlines())
    if action == "publish":
        (root / "native").rename(root / "producer-evidence-retained")


if __name__ == "__main__":
    main()

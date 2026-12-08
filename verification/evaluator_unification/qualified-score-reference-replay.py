"""CPU walkthrough of live evaluator dispatch, Loss and Predocker condition consumers."""
from dataclasses import replace
import logging
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.folding_input import CoreInput, ProteinChain
from astrolabe.design.decision_maker import Decisions
from astrolabe.evaluators.dummy import DummyEvaluator
from astrolabe.evaluators.utils import construct_evaluators
from astrolabe.losses.base import LossEngine
from astrolabe.mutators.proposal_batch import _structure_scores
from astrolabe.runtime.runtime_support import ResourceOwner
from astrolabe.structure_processors.base import initialize_predockers, proposal_condition_scores
from run import _evaluate_with_observability, _merge_standard_scores

root = Path(sys.argv[1])
archive = Path("/tmp/astrolabe-evaluator-main-merge.6e59Pl/af2-replay/structures/step_002_A_model.pdb")
logging.getLogger("astrolabe.losses.base").setLevel(logging.CRITICAL)

def inputs(assembly, **sequences):
    return {assembly: CoreInput(name=assembly, chains=[
        ProteinChain(id=chain, sequence=seq, ptms=[]) for chain, seq in sequences.items()
    ], rng_seeds=[17])}

def dispatch(evaluator, step, payload):
    return _evaluate_with_observability(
        evaluator, payload, {"step": step},
        step=step, oligo_names=list(payload), detail="qualified-reference-cpu-replay",
    )

def refused(label, action):
    try:
        result = action()
    except (ValueError, RuntimeError) as exc:
        print(label, type(exc).__name__, exc, flush=True)
    else:
        raise RuntimeError(f"{label} unexpectedly supplied {result!r}")

global_config.reset()
global_config.init_const("out_dir", root)
global_config.init_const("is_debug", False)
evaluation_cfg = OmegaConf.create({"evaluator_terms": {
    "First": {"_type": "dummy", "plddt": 0.65},
    "Second": {"_type": "dummy", "plddt": 0.82},
    "NoScores": {"_type": "sequence"},
    "Archive": {"_type": "generated_structure", "initial_structures": {"A": str(archive)}},
}})
owner = ResourceOwner()
evaluators = construct_evaluators(evaluation_cfg, root, ["AB", "A"], resource_owner=owner)
same_inputs = inputs("AB", A="ACDE", B="FGHI")
first = dispatch(evaluators["First"], 0, same_inputs)
second = dispatch(evaluators["Second"], 0, same_inputs)
no_scores = dispatch(evaluators["NoScores"], 0, same_inputs)
# Publisher's native fields remain ordinary mutable values. The record must
# already be bound, not defer reading any of these values until Loss executes.
first.plddt["AB"] = [0.13]
evaluators["First"].alias = "RenamedAfterDispatch"
evaluation = _merge_standard_scores([first, second, no_scores])
for record in evaluation.evaluation_records:
    print("DISPATCH", record.invocation_id, record.evaluator_alias,
          record.input.chains, record.scalar_scores, flush=True)

loss = LossEngine({
    "loss_terms": {"First": {"_type": "plddt"}},
    "expression_terms": {"bound_difference": "AB.Second.plddt - AB.First.plddt"},
})
loss.setup("bound_difference + AB.plddt", None, None,
           acceptance_gate="AB.First.plddt < 0.7 and AB.Second.plddt > 0.8")
global_config.init_const("loss_computer", loss)
weighted, scored = loss.compute_loss(evaluation, None)
print("MERGED LOSS / gate:", weighted, scored["bound_difference"], scored["First"],
      loss.passes_acceptance_gate(scored), flush=True)
if abs(weighted - 0.99) > 1e-12 or not loss.passes_acceptance_gate(scored):
    raise RuntimeError(f"Unexpected bound Loss/gate: {weighted}, {scored}")

def value(expression):
    return loss.eval_score(evaluation, expression)

for expression in ("AB.First.plddt", "AB.Second.plddt", "AB.plddt", "AB.First",
                   "AB.Second.ptm", "False and AB.Missing.plddt > 0.5"):
    print("LOSS", expression, value(expression), flush=True)
refused("missing-alias", lambda: value("AB.Missing.plddt"))
refused("missing-score", lambda: value("AB.NoScores.plddt"))
refused("unsupported-array", lambda: value("AB.First.pae"))

invalid_publication = evaluation.clone()
first_record, *other_records = invalid_publication.evaluation_records
invalid_publication.evaluation_records = (
    replace(first_record, scalar_scores=(("plddt", np.array([0.65])),)),
    *other_records,
)
refused("invalid-single-element-array", lambda: loss.eval_condition(
    loss.score_context(invalid_publication), "AB.First.plddt > 0.6 and True",
))

# A rejected later result publishes a different value at the same alias.
evaluators["Second"]._plddt = 0.25
latest = dispatch(evaluators["Second"], 1, same_inputs)
ambiguous = _merge_standard_scores([evaluation, latest])
refused("ambiguous-alias", lambda: loss.eval_score(ambiguous, "AB.Second.plddt"))
display_only = DummyEvaluator(0.95)
display_only.name = "First"
unqualified_dispatch = dispatch(display_only, 2, same_inputs)
refused("display-name-is-not-config", lambda: loss.eval_score(
    unqualified_dispatch, "AB.First.plddt",
))

decisions = Decisions(sequences={0: {"A": "ACDE", "B": "FGHI"}},
                      scores={0: weighted}, evaluation_results={0: evaluation, 1: latest},
                      scores_detail={0: scored}, accepted_steps=[0], last_accepted=0,
                      stage_history={0: "offline"})
global_config.init_const("decisions", decisions)
predocker_cfg = OmegaConf.create({"predocker_terms": {
    "Bound": {"_type": "all_alanine",
              "_condition": "bound_difference > 0.15 and AB.First.plddt < 0.7 and AB.Second.plddt > 0.8",
              "_condition_missing_defaults": {"fallback_marker": 123}},
    "Legacy": {"_type": "all_alanine", "_condition": "AB.plddt > 0.8 and fallback_marker == 123",
               "_condition_missing_defaults": {"fallback_marker": 123}},
    "Later": {"_type": "all_alanine", "_condition": "AB.Second.plddt < 0.8"},
    "MissingScore": {"_type": "all_alanine", "_condition": "AB.NoScores.plddt > 0.0"},
    "NotBoolean": {"_type": "all_alanine", "_condition": "AB.Second.plddt"},
}})
initialize_predockers(predocker_cfg, resource_owner=owner)
predockers = global_config.predockers
conditions = {name: predockers[name].eval_condition() for name in ("Bound", "Legacy", "Later")}
print("PREDOCKER last accepted:", decisions.last_accepted, conditions, flush=True)
if conditions != {"Bound": True, "Legacy": True, "Later": False}:
    raise RuntimeError(f"Unexpected last-accepted conditions: {conditions}")
refused("predocker-missing-score", predockers["MissingScore"].eval_condition)
refused("predocker-non-boolean", predockers["NotBoolean"].eval_condition)
with proposal_condition_scores(latest):
    refused("predocker-explicit-base", predockers["Bound"].eval_condition)

source = dispatch(evaluators["Archive"], 0, inputs("A", A="AGGC"))
for reference in ("Archive.structure", ".Archive.structure"):
    value_ = _structure_scores(source, reference)
    if value_.complex_paths["A"] != archive:
        raise RuntimeError(f"Unexpected archived structure: {value_.complex_paths}")
    print("MUTATOR selected", reference, value_.complex_paths["A"], flush=True)
owner.close()

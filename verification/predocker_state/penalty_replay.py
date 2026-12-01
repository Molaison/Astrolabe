"""Replay the archived Vina sidecars through the real LossEngine, without docking."""
from argparse import ArgumentParser
import io
import json
import logging
from pathlib import Path

from astrolabe.core import global_config
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine
from astrolabe.losses.predocker import _autodock_penalty_metadata_path, autodock_penalty

ASSEMBLY = "ABC"
PENALTY = "docking_cost"
CONFIG = {"loss_terms": {PENALTY: {"_type": "autodock_penalty"}}}
EXPRESSION = f"{ASSEMBLY}.plddt + {ASSEMBLY}.{PENALTY}"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="outputs/ from the prior Predocker CPU run")
    parser.add_argument("scratch", type=Path, help="new directory for writable copies of sidecars")
    args = parser.parse_args()
    archive = args.archive.resolve()
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True)
    global_config.init_const("out_dir", scratch)

    def metadata(out, step):
        return _autodock_penalty_metadata_path(out_dir=out, step=step, oligo_name=ASSEMBLY)

    if metadata(archive, 15).exists():
        raise ValueError("Expected no penalty sidecar at the archived strict-failure step 15")

    def publish(step, source_step):
        receipt = json.loads(metadata(archive, source_step).read_text(encoding="utf-8"))
        receipt["step"] = step
        path = metadata(scratch, step)
        path.parent.mkdir(parents=True, exist_ok=True)
        replacement = path.with_suffix(".new")
        replacement.write_text(json.dumps(receipt), encoding="utf-8")
        replacement.replace(path)

    def evidence():
        path = archive / "short" / "step_000_ABC_model.pdb"
        return StandardScores([ASSEMBLY], {ASSEMBLY: [0.8]}, {ASSEMBLY: path})

    unexpected = []

    def report(case, result, expected):
        print(json.dumps({"case": case, "result": result, "expected": expected}), flush=True)
        if result != expected:
            unexpected.append(case)

    engine = LossEngine(CONFIG)
    engine.setup(EXPRESSION, None, None, active_loss_terms=["plddt", PENALTY])

    def score(step, scores):
        global_config.set_variable("step", step)
        return [
            autodock_penalty(scores)[ASSEMBLY],
            engine.score_context(scores)[ASSEMBLY][PENALTY],
            round(float(engine.eval_score(scores, EXPRESSION)), 6),
        ]

    publish(10, 10)
    publish(11, 11)
    reused = evidence()
    report("cross-step, same StandardScores: registered / context / weighted",
           [score(10, reused), score(11, reused)], [[100, 100, 100.8], [0, 0, 0.8]])

    same_step = evidence()
    before = score(11, same_step)
    publish(11, 10)
    replaced = score(11, same_step)
    publish(11, 11)
    restored = score(11, same_step)
    report("same-step sidecar replacement, same StandardScores",
           [before, replaced, restored], [[0, 0, 0.8], [100, 100, 100.8], [0, 0, 0.8]])

    report("archived strict failure, absent sidecar; reuse previously penalized evidence",
           score(15, reused), [0, 0, 0.8])

    # Observe native loss spans, not the private cache counters. Defining an
    # alias without selecting it must not cause repeated pLDDT dispatch.
    confidence_engine = LossEngine(CONFIG)
    confidence_engine.setup(f"{ASSEMBLY}.plddt", None, None, active_loss_terms=["plddt"])
    logger = logging.getLogger("astrolabe.losses.base")
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        confidence = []
        for step in (10, 11):
            global_config.set_variable("step", step)
            confidence.append(float(confidence_engine.score_context(reused)[ASSEMBLY]["plddt"]))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    calls = [line for line in captured.getvalue().splitlines()
             if "event=span_start " in line and "component=loss alias=plddt " in line]
    report("pLDDT-only selection retains memoization with penalty alias inactive",
           {"values": confidence, "dispatches": len(calls)}, {"values": [0.8, 0.8], "dispatches": 1})
    if unexpected:
        raise SystemExit("Unexpected LossEngine output: " + "; ".join(unexpected))


if __name__ == "__main__":
    main()

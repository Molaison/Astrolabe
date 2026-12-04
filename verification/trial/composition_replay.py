"""Bounded public-CLI CPU replay; keeps effective configs, receipts and journals.

Run inside the declared Astrolabe runtime. This executes real MCMC/XMix daemon
requests and Sequence evaluations; it does not qualify a native folding model.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys


SOURCE = Path(__file__).resolve().parents[2]
TASK = SOURCE / "verification/trial/composition.yaml"


def inspect_trial_payload(run):
    """Read the retained batch and Runtime RNG through their owning codecs."""
    from astrolabe.design.portable_native_state import read_numeric_tree
    from astrolabe.design.store import DataStore, design_codec
    from astrolabe.design.types import Blob, Key, RNGReceipt

    root = run / ".trajectory"
    with sqlite3.connect(f"file:{root / 'journal.sqlite'}?mode=ro", uri=True) as connection:
        attempts = [json.loads(row[0]) for row in connection.execute(
            "SELECT value FROM records WHERE kind='attempt'")]
    data = DataStore(root / "data")

    def read(reference):
        return data.get(Blob(Key(reference["identity"]), reference["codec"]), design_codec)

    batches = []
    for attempt in attempts:
        if attempt["component"] != "native_proposal_batch" or attempt["status"] != "completed":
            continue
        result = data.get(read(attempt["result"]), design_codec)
        receipt = read_numeric_tree(data, result["batch"])[0]
        if "composition_rng" in receipt:
            raise RuntimeError("Trial recovery payload retained diagnostic composition_rng")
        rng = read(attempt["rng"])
        if not isinstance(rng, RNGReceipt):
            raise RuntimeError("Trial batch has no Runtime RNGReceipt")
        data.get(rng.before, design_codec)
        data.get(rng.after, design_codec)
        batches.append({"step": receipt["step"], "draws": len(receipt["draw_attempts"]),
                        "composition_rng_present": False, "runtime_rng_readable": True})
    if not batches:
        raise RuntimeError("No completed Trial proposal batch to inspect")
    return {"recovery_batches": batches}


def inspect_receipts(output):
    """Reconcile actual CLI inputs, budgets, supply cursors and daemon requests."""
    runs = json.loads((output / "runs.json").read_text())
    findings = {}
    proposals = {}
    for name, metadata in runs.items():
        if metadata["exit"] != metadata["expected_exit"]:
            raise RuntimeError(f"{name}: unexpected exit {metadata['exit']}")
        run = Path(metadata["run"])
        trace = output / name / "requests.jsonl"
        events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        starts = [event for event in events if event["event"] == "request_started"]
        if name in {"predocker-missing", "predocker-bypass"}:
            if starts or (run / "proposals.json").exists():
                raise RuntimeError(f"{name}: rejected input dispatched a proposal")
            findings[name] = {"proposal_requests": 0, "rejected_before_dispatch": True}
            continue
        receipt_path = run / "proposals.json"
        if receipt_path.exists():
            receipt = proposals[name] = json.loads(receipt_path.read_text())
            if len(receipt["draw_attempts"]) != 4:
                raise RuntimeError(f"{name}: wrong draw count")
            for candidate in receipt["candidates"]:
                if len(candidate["edits"]) > receipt["global_mutation_budget"]:
                    raise RuntimeError(f"{name}: shared-site budget exceeded")
                a, b = candidate["sequences"]["A"], candidate["sequences"]["B"]
                if not (a[:4] == "ACDE" and a[-4:] == "LMNP" and b[:4] == "QRST"
                        and b[-4:] == "TVWY" and a[4:9] == b[4:9]):
                    raise RuntimeError(f"{name}: fixed sequence/shared Segment changed")
                for row in candidate.get("pool_eligibility", ()):
                    expected = row["pool_size"] * math.exp(max(-700, -row["value"]))
                    if row["weight"] <= 0 or not math.isclose(row["weight"], expected):
                        raise RuntimeError(f"{name}: incorrect pool mass")
            if receipt["mode"] == "sequential":
                first, second = receipt["candidates"][0]["steps"]
                if second["before_sequences"] != first["sequences"]:
                    raise RuntimeError("Sequential Mutator did not receive the preceding proposal")
            findings[name] = {"proposal_requests": len(starts), "draws": 4,
                              "unique_candidates": len(receipt["candidates"]),
                              "composition_rng_recorded": bool(receipt["composition_rng"])}
        else:
            steps = [json.loads((run / f"proposal_steps/step-{step:06d}.json").read_text())
                     for step in range(1, 5)]
            audit = json.loads((run / "execution_audit.json").read_text())
            with (run / "scores.csv").open() as stream:
                assessments = list(csv.DictReader(stream))
            if len(audit["invocations"]) != 5 or len(assessments) != 5:
                raise RuntimeError(f"{name}: missing or repeated evaluation/assessment")
            if name in {"trial-sequential", "trial-pool"} and [
                (row["supply_step"], row["draw"]) for row in steps
            ] != [(1, 0), (1, 1), (1, 2), (1, 3)]:
                raise RuntimeError(f"{name}: ready siblings were not reused")
            if name in {"trial-supply-serial", "trial-supply-parallel",
                        "trial-predocker-serial", "trial-predocker-parallel"}:
                if len(audit["invocations"]) != 5 or len(assessments) != 5:
                    raise RuntimeError(f"{name}: supply changed the fixed five-step evaluation budget")
                if name.endswith("parallel"):
                    readiness = json.loads((run / "proposal_steps/readiness.json").read_text())
                    handoffs = readiness["handoffs"]
                    if not handoffs or handoffs[0]["configured_dispatch_count"] != 4:
                        raise RuntimeError(f"{name}: configured supply capacity is not recorded")
                    if (handoffs[0]["ready_slots"] < 1
                            or handoffs[0]["dispatch_capacity"] != 4):
                        raise RuntimeError(f"{name}: first evaluator handoff has invalid supply capacity")
            if name == "trial-supply-accept":
                if (steps[0]["supply_step"], steps[0]["draw"]) == (
                    steps[1]["supply_step"], steps[1]["draw"]
                ):
                    raise RuntimeError("accepted parent reused an old-parent proposal")
                slot_states = [json.loads(path.read_text()) for path in
                               (run / "proposal_steps/slots").glob("*.json")]
                if not any(row["state"] == "stale" and row.get("reason") == "accepted"
                           for row in slot_states):
                    raise RuntimeError("accepted parent did not revoke unused old-parent slots")
            predocker_summary = None
            for step, invocation in zip(steps, audit["invocations"][1:], strict=True):
                observed = {chain[0]: chain[2] for chain in invocation["inputs"][0]["chains"]}
                if observed != step["candidate"]["sequences"]:
                    raise RuntimeError(f"{name}: Evaluator consumed the wrong proposal")
                if name.startswith("trial-predocker-"):
                    slot_id = invocation.get("proposal_slot_id")
                    path = Path(invocation["records"][0]["original_complex_path"])
                    if not slot_id or path.parent.name != slot_id or path.parent.parent.name != "proposal_slots":
                        raise RuntimeError(f"{name}: candidate coordinates are not isolated by proposal slot")
                    if not path.is_file():
                        raise RuntimeError(f"{name}: candidate coordinate output is missing: {path}")
            if name.startswith("trial-predocker-"):
                delivery_receipts = list((run / "predocker").glob("delivery-*/receipt.json"))
                if len(delivery_receipts) != 1:
                    raise RuntimeError(f"{name}: expected one native Predocker delivery receipt")
                delivery = json.loads(delivery_receipts[0].read_text())
                if delivery.get("protocol") != "astrolabe.predocker.delivery.v1" or len(delivery["records"]) != 1:
                    raise RuntimeError(f"{name}: unexpected Predocker receipt protocol or record count")
                record = delivery["records"][0]
                output_path = Path(record["output_coordinate"]["path"])
                if record["status"] != "success" or not output_path.is_file():
                    raise RuntimeError(f"{name}: Predocker output is not a successful existing file")
                output_digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
                if output_digest != record["output_coordinate"]["sha256"]:
                    raise RuntimeError(f"{name}: Predocker output digest does not match its receipt")
                predocker_summary = {
                    "operation": record["operation"], "assembly": record["assembly"],
                    "input_sha256": record["input_coordinate"]["sha256"],
                    "output_sha256": output_digest,
                    "isolated_candidate_coordinate_files": len(steps),
                }
            findings[name] = {"proposal_requests": len(starts), "evaluations": 5,
                              "assessments": len(assessments),
                              "supply_draws": [[row["supply_step"], row["draw"]] for row in steps]}
            if predocker_summary is not None:
                findings[name]["predocker"] = predocker_summary
            if (run / ".trajectory/journal.sqlite").exists():
                findings[name].update(inspect_trial_payload(run))
    if {"pool", "pool-repeat"} <= proposals.keys():
        for field in ("candidates", "draw_attempts", "composition_rng"):
            if proposals["pool"][field] != proposals["pool-repeat"][field]:
                raise RuntimeError(f"Fixed-seed pool changed {field}")
        findings["fixed_seed_replay"] = "same candidate contents, draw accounting and RNG states"
    for serial_name, parallel_name in (
        ("trial-supply-serial", "trial-supply-parallel"),
        ("trial-predocker-serial", "trial-predocker-parallel"),
    ):
        if serial_name not in runs or parallel_name not in runs:
            continue
        serial_run, parallel_run = Path(runs[serial_name]["run"]), Path(runs[parallel_name]["run"])
        def read_steps(run):
            return [json.loads((run / f"proposal_steps/step-{step:06d}.json").read_text())
                    for step in range(1, 5)]
        serial_steps, parallel_steps = read_steps(serial_run), read_steps(parallel_run)
        comparable_steps = [(row["supply_step"], row["draw"], row["candidate"]["sequences"])
                            for row in serial_steps]
        if comparable_steps != [(row["supply_step"], row["draw"], row["candidate"]["sequences"])
                                for row in parallel_steps]:
            raise RuntimeError(f"{serial_name}/{parallel_name}: matched draws or sequences differ")
        def read_score_rows(run):
            with (run / "scores.csv").open() as stream:
                return list(csv.DictReader(stream))
        if read_score_rows(serial_run) != read_score_rows(parallel_run):
            raise RuntimeError(f"{serial_name}/{parallel_name}: matched score or Decision rows differ")
        findings[f"matched_{serial_name}_vs_{parallel_name}"] = {
            "same_draws_sequences_and_scores": True,
            "budget": len(read_score_rows(serial_run)),
        }
        if serial_name == "trial-predocker-serial":
            def read_delivery(run):
                path, = (run / "predocker").glob("delivery-*/receipt.json")
                record, = json.loads(path.read_text())["records"]
                return record["input_coordinate"]["sha256"], record["output_coordinate"]["sha256"]
            if read_delivery(serial_run) != read_delivery(parallel_run):
                raise RuntimeError("Matched Predocker serial/parallel coordinate deliveries differ")
    (output / "receipt-inspection.json").write_text(json.dumps(findings, indent=2) + "\n")
    print(json.dumps(findings, indent=2), flush=True)


def replay(output, selected_cases=None):
    output.mkdir(parents=True, exist_ok=False)
    cases = {
        "sequential": (True, [], 0),
        "pool": (True, ["mutator.proposal_batch.mode=pool"], 0),
        "pool-repeat": (True, ["mutator.proposal_batch.mode=pool"], 0),
        "pool-confidence": (True, ["mutator.proposal_batch.mode=pool",
                                   "++mutator.proposal_batch.rank_by=parent_plddt",
                                   "evaluator.evaluator_terms.Sequence._type=dummy"], 0),
        "trial-sequential": (False, ["++recovery.mode=durable", "++recovery.resume=false"], 0),
        "trial-pool": (False, ["mutator.proposal_batch.mode=pool",
                               "++mutator.proposal_batch.dispatch_count=2",
                               "++recovery.mode=durable", "++recovery.resume=false"], 0),
        "trial-supply-serial": (False, ["mutator.proposal_batch.mode=pool",
                                         "++mutator.proposal_batch.dispatch_count=1",
                                         "++recovery.mode=durable", "++recovery.resume=false"], 0),
        "trial-supply-parallel": (False, ["mutator.proposal_batch.mode=pool",
                                           "++mutator.proposal_batch.dispatch_count=4",
                                           "++recovery.mode=durable", "++recovery.resume=false"], 0),
        "trial-supply-accept": (False, ["mutator.proposal_batch.mode=pool",
                                         "++mutator.proposal_batch.dispatch_count=4",
                                         "stages.default.acceptance_gate=step == 1",
                                         "++recovery.mode=durable", "++recovery.resume=false"], 0),
        "trial-predocker-serial": (False, ["stages.default.mutators=[MCMC]",
                                            "mutator.proposal_batch.mode=unordered",
                                            "++mutator.proposal_batch.dispatch_count=1",
                                            "++mutator.mutator_terms.MCMC.predocker=[Prepare]",
                                            "++predocker.predocker_terms.Prepare._type=all_alanine",
                                            "evaluator.evaluator_terms.Sequence._type=dummy",
                                            "++evaluator.evaluator_terms.Sequence.write_structure=true"], 0),
        "trial-predocker-parallel": (False, ["stages.default.mutators=[MCMC]",
                                              "mutator.proposal_batch.mode=unordered",
                                              "++mutator.proposal_batch.dispatch_count=4",
                                              "++mutator.mutator_terms.MCMC.predocker=[Prepare]",
                                              "++predocker.predocker_terms.Prepare._type=all_alanine",
                                              "evaluator.evaluator_terms.Sequence._type=dummy",
                                              "++evaluator.evaluator_terms.Sequence.write_structure=true"], 0),
        "trial-accept": (False, ["mutator.proposal_batch.mode=pool",
                                 "stages.default.acceptance_gate=step == 1"], 0),
        "prefetch": (False, ["mutator.proposal_batch.mode=unordered", "mutator.proposal_batch.count=1",
                              "++mutator.proposal_batch.prefetch=true", "stages.default.mutators=[MCMC]",
                              "stages.default.mutation_num=1",
                              "++recovery.mode=durable", "++recovery.resume=false"], 0),
        "predocker": (True, ["stages.default.mutators=[MCMC]", "mutator.proposal_batch.mode=unordered",
                              "++mutator.mutator_terms.MCMC.predocker=[Prepare]",
                              "++predocker.predocker_terms.Prepare._type=all_alanine",
                              "evaluator.evaluator_terms.Sequence._type=dummy",
                              "++evaluator.evaluator_terms.Sequence.write_structure=true"], 0),
        "predocker-missing": (True, ["stages.default.mutators=[MCMC]",
                                      "++mutator.mutator_terms.MCMC.predocker=[Prepare]",
                                      "++predocker.predocker_terms.Prepare._type=all_alanine"], 2),
    }
    cases["predocker-bypass"] = (True, cases["predocker"][1], 2)
    if selected_cases:
        cases = {name: cases[name] for name in selected_cases}
    runs = {}
    for name, (proposal_only, overrides, expected_exit) in cases.items():
        directory = output / name
        directory.mkdir()
        command = [sys.executable, "-m", "astrolabe", "run", "--standalone", str(TASK), "--no-chdir"]
        if name == "predocker-bypass":
            command = [sys.executable, str(SOURCE / "verification/trial/predocker_fault.py"), *command[3:]]
        if proposal_only:
            command.append("--proposal-only")
        command += ["--", f"out_dir={directory / 'out'}", f"raw_model_results_dir={directory / 'raw'}",
                    "ananas_path=null", *overrides]
        environment = {
            **os.environ,
            "ASTROLABE_MODEL_REQUEST_TRACE_PATH": str(directory / "requests.jsonl"),
            "PYTHONPATH": str(SOURCE),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        (directory / "command.txt").write_text(shlex.join(command) + "\n")
        with (directory / "cli.log").open("w") as log:
            result = subprocess.run(command, cwd=directory, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120)
        run = directory / "out/mutator_composition/001_run"
        info = {"exit": result.returncode, "expected_exit": expected_exit, "run": str(run)}
        if (run / "proposals.json").exists():
            receipt = json.loads((run / "proposals.json").read_text())
            info.update(mode=receipt["mode"], draws=len(receipt["draw_attempts"]),
                        candidates=receipt["returned_candidates"], budget=receipt["global_mutation_budget"])
        journal = run / ".trajectory/journal.sqlite"
        if journal.exists():
            with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as connection:
                rows = [{"kind": kind, "name": key, "value": json.loads(value)} for kind, key, value in
                        connection.execute("SELECT kind,name,value FROM records ORDER BY kind,name")]
            (directory / "journal.json").write_text(json.dumps(rows, indent=2) + "\n")
            info["attempt_statuses"] = [row["value"]["status"] for row in rows if row["kind"] == "attempt"]
            info["attempt_fields"] = sorted({key for row in rows if row["kind"] == "attempt"
                                              for key in row["value"]})
        runs[name] = info
        print(name, json.dumps(info), flush=True)
    (output / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    if any(row["exit"] != row["expected_exit"] for row in runs.values()):
        raise RuntimeError(f"Unexpected CLI outcome; inspect {output / 'runs.json'} and per-case cli.log")
    inspect_receipts(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--inspect-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.inspect_only:
        inspect_receipts(arguments.output.resolve())
    else:
        replay(arguments.output.resolve(), arguments.cases)

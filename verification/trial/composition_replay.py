"""Bounded public-CLI CPU replay; keeps effective configs, receipts and journals.

Run inside the declared Astrolabe runtime. This executes real MCMC/XMix daemon
requests and Sequence evaluations; it does not qualify a native folding model.
"""

import argparse
import csv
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
PREDOCKER_STATUS_CASES = {
    "predocker-trial": ("none", "success"),
    "predocker-skipped": ("none", "skipped"),
    "predocker-fallback": ("fallback", "fallback"),
    "predocker-error": ("error", "error"),
    "predocker-unknown": ("unknown", "unknown"),
    "predocker-reference-change": ("reference-change", "success"),
    "predocker-assembly-change": ("assembly-change", "success"),
    "predocker-role-change": ("role-change", "success"),
}


def write_reference_structure(path):
    rows = []
    for serial, (residue, coords) in enumerate(zip(
        ("ALA", "GLY", "SER"),
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 1.0)),
        strict=True,
    ), 1):
        x, y, z = coords
        rows.append(
            f"ATOM  {serial:5d}  CA  {residue} A{serial:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{50.0:6.2f}           C\n"
        )
    path.write_text("".join(rows) + "TER\nEND\n")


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


def inspect_predocker_delivery(output, name, metadata, starts):
    from astrolabe.evaluators.evidence import DerivedStructure, StructureCoordinate

    expected = PREDOCKER_STATUS_CASES[name][1]
    capture = output / name / "captured-deliveries.json"
    captured = json.loads(capture.read_text())
    records = captured["records"]
    if not records or {record["status"] for record in records} != {expected}:
        raise RuntimeError(f"{name}: expected captured status {expected!r}, got {records!r}")
    if metadata["exit"] != 0 and starts:
        raise RuntimeError(f"{name}: Mutator dispatched after Predocker failure")
    if expected in {"error", "unknown"} and (starts or (Path(metadata["run"]) / "proposals.json").exists()):
        raise RuntimeError(f"{name}: failed delivery reached proposal execution")

    observed = []
    consumable = [fields for fields in records
                  if fields["status"] in {"success", "skipped", "fallback"}]
    checks = captured["producer_checks"]
    expected_checks = sorted(
        (fields["assembly"], fields["input_role"], fields["operation"], fields["status"], True)
        for fields in consumable
    )
    recorded_checks = sorted(
        (row["assembly"], row["input_role"], row["operation"], row["status"],
         row["verified_at_dispatch"])
        for row in checks
    )
    if recorded_checks != expected_checks:
        raise RuntimeError(f"{name}: consumable coordinate receipt was not verified at dispatch")
    for fields in records:
        record_path = Path(fields["receipt"])
        envelope = json.loads(record_path.read_text())
        if set(envelope) != {"records"}:
            raise RuntimeError(f"{name}: delivery receipt has an unconsumed envelope key")
        receipt_record, = [row for row in envelope["records"]
                           if row["assembly"] == fields["assembly"]]
        if receipt_record != fields:
            raise RuntimeError(f"{name}: captured record differs from the written receipt")
        def coordinate(value):
            if value is None:
                return None
            return StructureCoordinate(Path(value["path"]), value["sha256"])

        record = DerivedStructure(
            Path(fields["source_path"]),
            None if fields["output_path"] is None else Path(fields["output_path"]),
            fields["operation"],
            assembly=fields["assembly"], input_role=fields["input_role"],
            status=fields["status"], input_coordinate=coordinate(fields["input_coordinate"]),
            output_coordinate=coordinate(fields["output_coordinate"]),
            references=tuple(coordinate(value) for value in fields["references"]),
            receipt=record_path,
            native_receipt=None if fields["native_receipt"] is None else Path(fields["native_receipt"]),
        )
        if expected in {"success", "skipped", "fallback"}:
            if (record.input_coordinate.path != record.source_path.absolute()
                    or not record.input_coordinate.sha256):
                raise RuntimeError(f"{name}: input coordinate identity is incomplete")
            if (record.output_coordinate is None
                    or not record.output_coordinate.sha256
                    or Path(record.output_path).absolute() != record.output_coordinate.path):
                raise RuntimeError(f"{name}: output coordinate identity is incomplete")
            if expected == "skipped" and (
                    record.input_coordinate != record.output_coordinate
                    or record.source_path.absolute() != record.output_path.absolute()):
                raise RuntimeError("skipped record did not preserve the input coordinate")
            try:
                for reference in record.references:
                    reference.verify(reference.path)
            except ValueError:
                if name != "predocker-reference-change":
                    raise
                observed.append("changed reference rejected")
                continue
            if name == "predocker-reference-change":
                raise RuntimeError("changed reference was accepted")
            observed.append("verified and consumable")
        else:
            if fields["output_path"] is not None or fields["output_coordinate"] is not None:
                raise RuntimeError(f"{name}: failed status has a consumable output")
            try:
                record.verify_delivery(record.assembly, record.source_path, input_role=record.input_role)
            except ValueError:
                observed.append("written and rejected by verify_delivery")
            else:
                raise RuntimeError(f"{name}: failed status passed verify_delivery")
    if name == "predocker-reference-change" and (metadata["exit"] != 2 or starts):
        raise RuntimeError("changed reference did not block Mutator input preparation")
    if name in {"predocker-assembly-change", "predocker-role-change"} and (
            metadata["exit"] != 2 or starts):
        raise RuntimeError(f"{name}: mutated boundary fence did not block Mutator input preparation")
    if name in {"predocker-assembly-change", "predocker-role-change"}:
        log = (output / name / "cli.log").read_text()
        if "no derived coordinate bound to 'primary'" not in log:
            raise RuntimeError(f"{name}: rejection was not caused by the assembly/role fence")
        observed[:] = ["assembly/input-role fence rejected before daemon dispatch"]
    if name == "predocker-fallback":
        for fields in records:
            manifest = json.loads(Path(fields["native_receipt"]).read_text())
            if (manifest.get("fallback_from_backend") != "rpxdock"
                    or manifest.get("fallback_policy") != "input"):
                raise RuntimeError("fallback record lacks the real input-fallback manifest")
        observed.append("RPXDock dependency failure followed configured input fallback")
    return {"status": expected, "records": len(records), "behavior": observed,
            "mutator_requests": len(starts), "receipt_keys": sorted(receipt_record)}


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
        if name in PREDOCKER_STATUS_CASES:
            findings[name] = inspect_predocker_delivery(output, name, metadata, starts)
            continue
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
            for step, invocation in zip(steps, audit["invocations"][1:], strict=True):
                observed = {chain[0]: chain[2] for chain in invocation["inputs"][0]["chains"]}
                if observed != step["candidate"]["sequences"]:
                    raise RuntimeError(f"{name}: Evaluator consumed the wrong proposal")
            findings[name] = {"proposal_requests": len(starts), "evaluations": 5,
                              "assessments": len(assessments),
                              "supply_draws": [[row["supply_step"], row["draw"]] for row in steps]}
            if (run / ".trajectory/journal.sqlite").exists():
                findings[name].update(inspect_trial_payload(run))
    if {"pool", "pool-repeat"} <= proposals.keys():
        for field in ("candidates", "draw_attempts", "composition_rng"):
            if proposals["pool"][field] != proposals["pool-repeat"][field]:
                raise RuntimeError(f"Fixed-seed pool changed {field}")
        findings["fixed_seed_replay"] = "same candidate contents, draw accounting and RNG states"
    (output / "receipt-inspection.json").write_text(json.dumps(findings, indent=2) + "\n")
    print(json.dumps(findings, indent=2), flush=True)


def replay(output, selected_cases=None):
    output.mkdir(parents=True, exist_ok=False)
    predocker_trial = [
        "stages.default.mutators=[MCMC]", "mutator.proposal_batch.mode=unordered",
        "++mutator.mutator_terms.MCMC.predocker=[Prepare]",
        "++predocker.predocker_terms.Prepare._type=all_alanine",
        "evaluator.evaluator_terms.Sequence._type=dummy",
        "++evaluator.evaluator_terms.Sequence.write_structure=true",
    ]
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
        "predocker-trial": (False, predocker_trial, 0),
        "predocker-skipped": (False, [*predocker_trial,
                                          "++predocker.predocker_terms.Prepare._condition='0 == 1'"], 0),
        "predocker-fallback": (False, [value for value in predocker_trial
                                            if value != "++predocker.predocker_terms.Prepare._type=all_alanine"]
                                      + ["++predocker.predocker_terms.Prepare._type=symmetry_canonicalizer",
                                         "++predocker.predocker_terms.Prepare.mode=cyclic_oligomer",
                                         "++predocker.predocker_terms.Prepare.backend=rpxdock",
                                         "++predocker.predocker_terms.Prepare.rpxdock_failure_fallback=input"], 0),
        "predocker-error": (False, predocker_trial, 1),
        "predocker-unknown": (False, predocker_trial, 1),
    }
    reference_trial = [
        value for value in predocker_trial
        if value != "++predocker.predocker_terms.Prepare._type=all_alanine"
    ]
    cases["predocker-reference-change"] = (False, [
        *reference_trial,
        "++predocker.predocker_terms.Prepare._type=align",
        "++predocker.predocker_terms.Prepare.expression='align(<delivery_reference>, AB, by={A[1-3],A[1-3]})'",
    ], 2)
    cases["predocker-assembly-change"] = (False, predocker_trial, 2)
    cases["predocker-role-change"] = (False, predocker_trial, 2)
    cases["predocker-bypass"] = (True, cases["predocker"][1], 2)
    if selected_cases:
        cases = {name: cases[name] for name in selected_cases}
    runs = {}
    for name, (proposal_only, overrides, expected_exit) in cases.items():
        directory = output / name
        directory.mkdir()
        if name == "predocker-reference-change":
            reference_path = directory / "reference.pdb"
            write_reference_structure(reference_path)
            overrides = [*overrides, f"++named_files.delivery_reference={reference_path}"]
        command = [sys.executable, "-m", "astrolabe", "run", "--standalone", str(TASK), "--no-chdir"]
        fault = ("bypass" if name == "predocker-bypass" else
                 PREDOCKER_STATUS_CASES[name][0] if name in PREDOCKER_STATUS_CASES else None)
        if fault is not None:
            command = [sys.executable, str(SOURCE / "verification/trial/predocker_fault.py"), *command[3:]]
        if proposal_only:
            command.append("--proposal-only")
        command += ["--", f"out_dir={directory / 'out'}", f"raw_model_results_dir={directory / 'raw'}",
                    "ananas_path=null", *overrides]
        environment = {**os.environ, "ASTROLABE_MODEL_REQUEST_TRACE_PATH": str(directory / "requests.jsonl")}
        if fault is not None:
            environment["ASTROLABE_PREDOCKER_FAULT"] = fault
            environment["ASTROLABE_PREDOCKER_CAPTURE"] = str(directory / "captured-deliveries.json")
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

#!/usr/bin/env python3
"""Exercise Runtime attempt states, owner reconciliation and memory-only mode.

All work is small CPU-only typed operations. The interrupted case exits a real
child process after publishing its owner artifact and before Runtime commits a
terminal receipt. Output is written only to the caller-selected scratch folder.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from astrolabe.design.operations import INVOKE, operation
from astrolabe.design.runtime import (
    BudgetExhausted, ContractConflict, OutcomeUnknown, RecordedFailure, Runtime,
)
from astrolabe.design.store import JSONCodec, design_codec
from astrolabe.design.types import (
    Blob, History, Key, RNGReceipt, Reconciliation, Requirement, key_for,
)

REQUEST_CODEC = JSONCodec("astrolabe.runtime-journal-replay.request/v1")
RESULT_CODEC = JSONCodec("astrolabe.runtime-journal-replay.result/v1")
ARTIFACT_ROOT: Path | None = None
WRONG_BINDING = False


def _requirements(alias):
    return (Requirement(alias, INVOKE, "required"),)


def _history():
    return History(key_for(()), ())


def _random_evaluator(request):
    return {"value": request["value"], "draw": random.random()}


def _terminal_failure(_request):
    raise ValueError("verified CPU terminal rejection")


def _crash_after_owner_receipt(request):
    assert ARTIFACT_ROOT is not None
    receipt = ARTIFACT_ROOT / "owner-receipt.json"
    with receipt.open("w", encoding="utf-8") as stream:
        json.dump({"request": request,
                   "result": {"value": request["value"] + 1}}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os._exit(73)


def _owner_reconcile(attempt, row, data):
    assert ARTIFACT_ROOT is not None
    receipt_path = ARTIFACT_ROOT / "owner-receipt.json"
    if not receipt_path.is_file():
        evidence = data.put({"binding": row["binding"], "reason": "no owner receipt"}, JSONCodec())
        return Reconciliation(attempt, "unknown", evidence)

    original_request = data.get(Blob(Key(row["request"]["identity"]),
                                    row["request"]["codec"]), REQUEST_CODEC)
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt_data.get("request") != original_request:
        evidence = data.put({"binding": row["binding"],
                            "reason": "owner receipt request mismatch"}, JSONCodec())
        return Reconciliation(attempt, "unknown", evidence)
    before_record = row["before"]
    before = Blob(Key(before_record["identity"]), before_record["codec"])
    # The operation is RNG-pure, so its original post-call state is its before state.
    rng = data.put(RNGReceipt(before, before, ACTIVE_CONTRACT), design_codec)
    result_value = receipt_data["result"]
    if result_value != {"value": original_request["value"] + 1}:
        evidence = data.put({"binding": row["binding"],
                            "reason": "owner result does not match request"}, JSONCodec())
        return Reconciliation(attempt, "unknown", evidence)
    result = data.put(result_value, RESULT_CODEC)
    data.persist((result, rng))
    proof = {
        "binding": "different-request" if WRONG_BINDING else row["binding"],
        "result": {"identity": result.identity.digest, "codec": result.codec},
        "rng": {"identity": rng.identity.digest, "codec": rng.codec},
    }
    evidence = data.put(proof, JSONCodec())
    return Reconciliation(attempt, "completed", evidence)


ACTIVE_CONTRACT = None


def _component(case):
    if case == "completed":
        return operation(
            "cpu_evaluator", dict, dict, _random_evaluator,
            version="runtime-journal-replay/v1", request_codec=REQUEST_CODEC,
            result_codec=RESULT_CODEC, paid_boundary="predict",
        )
    if case == "failed":
        return operation(
            "cpu_evaluator", dict, dict, _terminal_failure,
            version="runtime-journal-replay/v1", request_codec=REQUEST_CODEC,
            result_codec=RESULT_CODEC, paid_boundary="predict",
            terminal_errors=(ValueError,),
        )
    return operation(
        "cpu_evaluator", dict, dict, _crash_after_owner_receipt,
        version="runtime-journal-replay/v1", request_codec=REQUEST_CODEC,
        result_codec=RESULT_CODEC, paid_boundary="predict",
        reconciler=_owner_reconcile,
    )


def _open(root, case, *, budget=3):
    global ACTIVE_CONTRACT
    component = _component(case)
    runtime = Runtime((component,), root=root, budgets={"predict": budget})
    ACTIVE_CONTRACT = runtime.scientific_contract
    runtime.preflight(_requirements(component.descriptor.alias))
    return runtime, component


def _call(runtime, component, request, *, work_id="cpu-work"):
    with runtime.bind(work_id, _history(), entry=request):
        return runtime.call("native_prediction/0", component, request)


def _crash_child(root):
    global ARTIFACT_ROOT
    ARTIFACT_ROOT = root
    runtime, component = _open(root, "unknown", budget=1)
    _call(runtime, component, {"value": 40})


def run(output):
    global ARTIFACT_ROOT, WRONG_BINDING
    output.mkdir(parents=True, exist_ok=False)
    results = {}

    completed_root = output / "completed"
    random.seed(17)
    runtime, component = _open(completed_root, "completed")
    result = _call(runtime, component, {"value": 7})
    continuation = random.random()
    runtime.close()
    random.seed(923)
    runtime, component = _open(completed_root, "completed")
    reused = _call(runtime, component, {"value": 7})
    assert reused == result and random.random() == continuation
    completed = Runtime.inspect_attempts(completed_root)
    assert len(completed) == 1 and completed[0].status == "completed"
    assert completed[0].rng is not None and completed[0].rng.before != completed[0].rng.after
    runtime.close()
    results["completed"] = {"status": completed[0].status, "result_reused": True,
                               "rng_restored": True}

    failed_root = output / "failed"
    runtime, component = _open(failed_root, "failed")
    try:
        _call(runtime, component, {"value": 9})
    except ValueError:
        pass
    else:
        raise AssertionError("expected declared terminal failure")
    try:
        _call(runtime, component, {"value": 9})
    except RecordedFailure:
        pass
    else:
        raise AssertionError("terminal failure was not reused")
    failed = Runtime.inspect_attempts(failed_root)
    assert len(failed) == 1 and failed[0].status == "failed"
    runtime.close()
    results["failed"] = {"status": failed[0].status, "retry_blocked": True}

    uncertain_root = output / "uncertain"
    ARTIFACT_ROOT = uncertain_root
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--crash-child", str(uncertain_root)], check=False)
    assert child.returncode == 73, f"unexpected crash-child result: {child.returncode}"
    issued = Runtime.inspect_attempts(uncertain_root)
    assert len(issued) == 1 and issued[0].status == "issued"
    runtime, component = _open(uncertain_root, "unknown", budget=1)
    try:
        _call(runtime, component, {"value": 40})
    except OutcomeUnknown:
        pass
    else:
        raise AssertionError("issued work was resent instead of fenced unknown")
    unknown = Runtime.inspect_attempts(uncertain_root)
    assert unknown[0].status == "unknown"
    try:
        _call(runtime, component, {"value": 41}, work_id="second-work")
    except BudgetExhausted:
        pass
    else:
        raise AssertionError("unknown request refunded its paid-boundary budget")
    WRONG_BINDING = True
    attempt_id = unknown[0].identity
    try:
        runtime.reconcile(attempt_id)
    except ContractConflict:
        pass
    else:
        raise AssertionError("mismatched owner proof was accepted")
    assert Runtime.inspect_attempts(uncertain_root)[0].status == "unknown"
    WRONG_BINDING = False
    assert runtime.reconcile(attempt_id).status == "completed"
    recovered = _call(runtime, component, {"value": 40})
    assert recovered == {"value": 41}
    assert len(Runtime.inspect_attempts(uncertain_root)) == 1
    assert json.loads((uncertain_root / "owner-receipt.json").read_text())["result"] == recovered
    runtime.close()
    results["issued_unknown_reconcile"] = {
        "statuses": [issued[0].status, unknown[0].status, "completed"],
        "mismatched_proof_rejected": True, "external_effect_count": 1,
        "result_reused": True, "budget_not_refunded": True,
    }

    memory_root = output / "memory-only"
    assert not memory_root.exists()
    ARTIFACT_ROOT = None
    runtime, component = _open(None, "completed")
    memory_result = _call(runtime, component, {"value": 13})
    memory_attempts = runtime.attempts()
    assert runtime.root is None and memory_result["value"] == 13
    assert len(memory_attempts) == 1 and memory_attempts[0].status == "completed"
    runtime.close()
    assert not memory_root.exists()
    results["memory_only"] = {"in_process_attempts": 1, "durable_root_created": False}

    report = {"status": "passed", "checks": results, "scratch": str(output)}
    (output / "result.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--crash-child", type=Path)
    args = parser.parse_args()
    if args.crash_child is not None:
        _crash_child(args.crash_child.resolve())
        raise AssertionError("crash child unexpectedly returned")
    if args.output is None:
        parser.error("output scratch directory is required")
    run(args.output.resolve())


if __name__ == "__main__":
    main()

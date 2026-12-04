"""Bounded CPU CLI crash/recovery acceptance with actual Sequence scores.

The child cuts the real journal, not a substitute Evaluator or search loop.
All damaged data is moved aside and restored after the rejection check.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import shlex
import sqlite3
import subprocess
import sys


SOURCE = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def child(cut, command):
    from astrolabe.design.runtime import Runtime

    original = Runtime._write

    def write(runtime, kind, name, value):
        original(runtime, kind, name, value)
        if cut == "boundary" and kind == "checkpoint" and name == "run/state":
            saved = runtime.load(name)
            policy = runtime.data.get(saved["state"])
            if policy.used == 1 and not saved["pending"]:
                os._exit(86)
        if (kind == "attempt" and value["component"] == "native_prediction"
                and runtime._work != "root"
                and value["status"] == ("issued" if cut == "issued" else "completed")
                and cut in {"issued", "result"}):
            os._exit(86)

    Runtime._write = write
    sys.argv = ["astrolabe", *command]
    runpy.run_module("astrolabe", run_name="__main__")


def records(run):
    journal = run / ".trajectory/journal.sqlite"
    with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as connection:
        return {(kind, name): json.loads(value) for kind, name, value in
                connection.execute("SELECT kind,name,value FROM records")}


def store(run):
    from astrolabe.design.portable_native_state import PORTABLE_NATIVE_REFERENCE_CODECS
    from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec, design_codec
    from astrolabe.design.successor_search import ACCEPTED_SUCCESSOR_STATE_CODEC

    data = DataStore(run / ".trajectory/data")
    for codec in (design_codec, JSONCodec(), ArrayCodec(), ACCEPTED_SUCCESSOR_STATE_CODEC,
                  *PORTABLE_NATIVE_REFERENCE_CODECS):
        data.register(codec)
    return data


def reference(row):
    from astrolabe.design.types import Blob, Key
    return Blob(Key(row["identity"]), row["codec"])


def snapshot(run):
    from astrolabe.design.portable_native_state import DECISION_STATE_CODEC, read_numeric_tree

    rows, data = records(run), store(run)
    saved = data.get(reference(rows["checkpoint", "run/state"]))
    policy = data.get(saved["state"])
    selected, = policy.frontier
    checkpoint, = (dep.identity for dep in selected.assessment.inputs.dependencies
                   if dep.role == "trajectory-state")
    state = data.get(reference(rows["checkpoint", f"trajectory/state/{checkpoint.digest}"]))
    decisions = data.get(state["decisions"], DECISION_STATE_CODEC)
    attempts = [{"id": name, "component": row["component"], "status": row["status"]}
                for (kind, name), row in rows.items() if kind == "attempt"]
    return {
        "used": policy.used, "rounds": policy.rounds, "seed": policy.seed,
        "step": state["step"], "stage": state["stage"],
        "candidate": {str(item.variable): list(item.value.tokens)
                      for item in selected.candidate.assignments},
        "accepted_steps": list(decisions.accepted_steps),
        "last_accepted": decisions.last_accepted,
        "scores": [[item.step, item.value] for item in decisions.scores],
        "assessment_count": len(decisions.assessments),
        "rng": data.get(saved["rng"]), "attempts": attempts,
        "checkpoint_fields": sorted(state),
        "runtime_config": (read_numeric_tree(data, state["runtime_config"])
                           if "runtime_config" in state else None),
        "supply": read_numeric_tree(data, state["supply"]),
    }


def execute(output, name, command, expected):
    env = dict(os.environ, ASTROLABE_RUNTIME_ACTIVE="1",
               ASTROLABE_MODEL_REQUEST_TRACE_PATH=str(output / f"{name}-requests.jsonl"))
    (output / f"{name}-command.txt").write_text(shlex.join(command) + "\n")
    with (output / f"{name}.log").open("w") as stream:
        completed = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    code = completed.returncode
    require(code == expected if expected is not None else code != 0, f"{name}: unexpected exit {code}")
    print(f"{name}: exit {code}", flush=True)
    return code


def trace_count(path):
    if not path.exists():
        return 0
    return sum(json.loads(line)["event"] == "request_started" for line in path.read_text().splitlines())


def evaluator_count(path):
    return sum("event=span_start " in line and "component=evaluator " in line
               for line in path.read_text().splitlines())


def compare(left, right):
    a, b = snapshot(left), snapshot(right)
    for field in ("used", "rounds", "seed", "step", "stage", "candidate",
                  "accepted_steps", "last_accepted", "scores", "assessment_count", "rng"):
        # Compare actual RNG words and observed values, not digests.
        require(a[field] == b[field], f"Recovery changed {field}")
    with (left / "scores.csv").open() as stream:
        left_rows = list(csv.DictReader(stream))
    with (right / "scores.csv").open() as stream:
        right_rows = list(csv.DictReader(stream))
    require(left_rows == right_rows, "Recovery changed score/assessment CSV rows")
    return {"same_accepted_state_scores_rng_and_csv": True, "score_rows": len(left_rows)}


def replay(output, old_baseline=None):
    from omegaconf import OmegaConf

    output.mkdir(parents=True, exist_ok=False)
    task = SOURCE / "verification/trial/composition.yaml"
    staged_task = output / "numeric-stage.yaml"
    staged = OmegaConf.load(task)
    staged.seqs.A = "+ACDE 5@shared +LMNP"
    staged.initializer = {"kind": "sequence_sampling", "sampling": {"method": "aa_set", "aa_set": "AG"}}
    staged.evaluator.evaluator_terms.Second = {"_type": "sequence"}
    staged.stages.next = {"_entrance": "step == 1", "evaluator": "Second"}
    OmegaConf.save(staged, staged_task)
    findings = {}

    def command(case, *, resume=False, cut=None, ordinary=False, numeric_stage=False):
        target = output / case
        target = target / "mutator_composition/001_run" if resume else target
        arguments = ["run", "--standalone", str(staged_task if numeric_stage else task), "--no-chdir", "--",
                     f"out_dir={target}", f"raw_model_results_dir={output / (case + '-raw')}",
                     "ananas_path=null", "mutator.proposal_batch.mode=pool",
                     "++recovery.mode=durable", f"++recovery.resume={str(resume).lower()}"]
        if ordinary:
            arguments.extend(["mutator.proposal_batch=null", "++recovery.owner=trajectory",
                              "stages.default.acceptance_gate=step == 1"])
        prefix = [sys.executable, str(SCRIPT), "child", cut] if cut else [sys.executable, "-m", "astrolabe"]
        return prefix + arguments

    def run_dir(case):
        return output / case / "mutator_composition/001_run"

    for mode in ("pool", "ordinary", "numeric-stage"):
        options = {"ordinary": mode != "pool", "numeric_stage": mode == "numeric-stage"}
        execute(output, f"{mode}-full", command(f"{mode}-full", **options), 0)
        full = snapshot(run_dir(f"{mode}-full"))
        write_json(output / f"{mode}-full-state.json", full)
        require(full["runtime_config"] is None, "Trajectory still persists runtime scratch config")
        execute(output, f"{mode}-cut", command(f"{mode}-cut", cut="boundary", **options), 86)
        write_json(output / f"{mode}-boundary.json", snapshot(run_dir(f"{mode}-cut")))
        execute(output, f"{mode}-resume", command(f"{mode}-cut", resume=True, **options), 0)
        findings[mode] = compare(run_dir(f"{mode}-full"), run_dir(f"{mode}-cut"))
        findings[mode]["proposal_requests"] = {
            name: trace_count(output / f"{mode}-{name}-requests.jsonl")
            for name in ("full", "cut", "resume")}
        findings[mode]["evaluations"] = {
            name: evaluator_count(output / f"{mode}-{name}.log")
            for name in ("full", "cut", "resume")}
        with (run_dir(f"{mode}-cut") / "initialization.json").open() as stream:
            initialization = json.load(stream)
        require(initialization["status"] == "completed", "Initializer receipt changed")
        require("component=initializer " not in (output / f"{mode}-resume.log").read_text(),
                "Recovery replayed initialization")
        findings[mode]["initializer_replayed"] = False
        if mode == "numeric-stage":
            require(full["stage"] == "next" and full["last_accepted"] == 1,
                    "Numeric/stage canary did not commit its intended boundary")
        write_json(output / f"{mode}-recovered-state.json", snapshot(run_dir(f"{mode}-cut")))
    if old_baseline is not None:
        findings["pre_change_baseline"] = compare(old_baseline, run_dir("pool-full"))
    execute(output, "terminal-resume", command("pool-full", resume=True), 0)
    require(evaluator_count(output / "terminal-resume.log") == 0
            and trace_count(output / "terminal-resume-requests.jsonl") == 0,
            "Terminal recovery performed new work")
    findings["terminal"] = {"new_evaluations": 0, "new_proposal_requests": 0}

    execute(output, "result-cut", command("result-cut", cut="result"), 86)
    execute(output, "result-resume", command("result-cut", resume=True), 0)
    findings["completed_result"] = compare(run_dir("pool-full"), run_dir("result-cut"))

    execute(output, "missing-cut", command("missing-cut", cut="result"), 86)
    damaged = run_dir("missing-cut")
    rows = records(damaged)
    attempt, row = next((name, row) for (kind, name), row in rows.items()
                        if kind == "attempt" and row["component"] == "native_prediction"
                        and row["status"] == "completed"
                        and store(damaged).get(reference(row["key"])).work_id != "root")
    # Use the owning store's exact reference path; never scan the blob directory.
    path = store(damaged)._path_for(reference(row["result"]))
    backup = output / "missing-original.blob"
    path.rename(backup)
    try:
        code = execute(output, "missing-resume", command("missing-cut", resume=True), None)
        log = (output / "missing-resume.log").read_text()
        require("Recovery data is missing" in log and attempt in log
                and "recovery.resume=false" in log, "Missing-result diagnostic lacks recovery action")
        require(records(damaged) == rows, "Missing result changed the original journal")
        require(trace_count(output / "missing-resume-requests.jsonl") == 0, "Missing result resent a proposal")
        require(evaluator_count(output / "missing-resume.log") == 0, "Missing result reran evaluation")
        findings["missing_result"] = {"exit": code, "original_attempt": attempt,
                                      "journal_unchanged": True, "new_requests": 0,
                                      "actionable_rejection": True}
    finally:
        backup.rename(path)
    execute(output, "restored-resume", command("missing-cut", resume=True), 0)
    findings["restored_original"] = compare(run_dir("pool-full"), damaged)

    execute(output, "unknown-cut", command("unknown-cut", cut="issued"), 86)
    unknown = run_dir("unknown-cut")
    before = records(unknown)
    code = execute(output, "unknown-resume", command("unknown-cut", resume=True), None)
    after = records(unknown)
    unknown_rows = [row for (kind, _), row in after.items()
                    if kind == "attempt" and row["status"] == "unknown"]
    require(len(unknown_rows) == 1, "Unknown request fence was lost")
    require(len([key for key in before if key[0] == "attempt"])
            == len([key for key in after if key[0] == "attempt"]), "Unknown created another attempt")
    require("automatic replay is blocked" in (output / "unknown-resume.log").read_text(),
            "Unknown call was not explicitly fenced")
    require(trace_count(output / "unknown-resume-requests.jsonl") == 0, "Unknown resent a proposal")
    require(evaluator_count(output / "unknown-resume.log") == 0, "Unknown reran evaluation")
    findings["unknown"] = {"exit": code, "unknown_calls": 1, "new_attempts": 0, "new_requests": 0}
    write_json(output / "receipt.json", findings)
    print(json.dumps(findings, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    child_parser = sub.add_parser("child")
    child_parser.add_argument("cut", choices=("boundary", "result", "issued"))
    child_parser.add_argument("command", nargs=argparse.REMAINDER)
    replay_parser = sub.add_parser("run")
    replay_parser.add_argument("output", type=Path)
    replay_parser.add_argument("--old-baseline", type=Path)
    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.action == "child":
        child(args.cut, args.command)
    elif args.action == "inspect":
        print(json.dumps(snapshot(args.run), indent=2))
    else:
        replay(args.output.resolve(), args.old_baseline)

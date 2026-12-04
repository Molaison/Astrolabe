"""Bounded CPU CLI crash/recovery acceptance with actual Sequence scores.

The child cuts the real journal, not a substitute Evaluator or search loop.
All damaged data is moved aside and retained until the recovery checks finish.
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
                and value["status"] == ("issued" if cut.endswith("issued") else "completed")
                and cut in {"issued", "result", "recovery-issued", "recovery-result"}
                and (not cut.startswith("recovery-") or "recovery" in value)):
            os._exit(86)

    Runtime._write = write
    sys.argv = ["astrolabe", *command]
    runpy.run_module("astrolabe", run_name="__main__")


def records(run):
    journal = run / ".trajectory/journal.sqlite"
    with sqlite3.connect(f"file:{journal}?mode=ro", uri=True) as connection:
        return {(kind, name): json.loads(value) for kind, name, value in
                connection.execute("SELECT kind,name,value FROM records")}


def inspect_attempts(run):
    from astrolabe.design.runtime import Runtime
    return Runtime.inspect_attempts(run / ".trajectory")


def completed_prediction(run, rows):
    views = {attempt.identity: attempt for attempt in inspect_attempts(run)}
    return next((name, row) for (kind, name), row in rows.items()
                if kind == "attempt" and row["component"] == "native_prediction"
                and name in views and views[name].status == "completed"
                and views[name].key.work_id != "root")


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
    attempts = [{"id": attempt.identity, "work": attempt.key.work_id,
                 "call": attempt.key.named_round, "status": attempt.status}
                for attempt in inspect_attempts(run)]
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

    def command(case, *, resume=False, cut=None, ordinary=False, numeric_stage=False,
                reevaluate=False, backend=None):
        target = output / case
        target = target / "mutator_composition/001_run" if resume else target
        arguments = ["run", "--standalone", str(staged_task if numeric_stage else task), "--no-chdir", "--",
                     f"out_dir={target}", f"raw_model_results_dir={output / (case + '-raw')}",
                     "ananas_path=null", "mutator.proposal_batch.mode=pool",
                     "++recovery.mode=durable", f"++recovery.resume={str(resume).lower()}"]
        if reevaluate:
            arguments.append("++recovery.reevaluate_missing=true")
        if backend is not None:
            arguments.append(f"evaluator.evaluator_terms.Sequence._type={backend}")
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
    attempt, row = completed_prediction(damaged, rows)
    # Use the owning store's exact reference path; never scan the blob directory.
    path = store(damaged)._path_for(reference(row["result"]))
    backup = output / "missing-original.blob"
    path.rename(backup)
    try:
        code = execute(output, "missing-resume", command("missing-cut", resume=True), None)
        log = (output / "missing-resume.log").read_text()
        require("Recovery data is missing" in log and attempt in log
                and "++recovery.reevaluate_missing=true" in log,
                "Missing-result diagnostic lacks explicit recovery action")
        require(records(damaged) == rows, "Missing result changed the original journal")
        require(trace_count(output / "missing-resume-requests.jsonl") == 0, "Missing result resent a proposal")
        require(evaluator_count(output / "missing-resume.log") == 0, "Missing result reran evaluation")
        findings["missing_result"] = {"exit": code, "original_attempt": attempt,
                                      "journal_unchanged": True, "new_requests": 0,
                                      "actionable_rejection": True}
        execute(output, "reevaluate-resume", command("missing-cut", resume=True, reevaluate=True), 0)
        findings["explicit_reevaluation"] = compare(run_dir("pool-full"), damaged)
        after = records(damaged)
        require(after["attempt", attempt] == row, "Recovery changed the original attempt")
        linked = [(name, item) for (kind, name), item in after.items()
                  if kind == "attempt" and item.get("recovery", {}).get("original_attempt") == attempt]
        require(len(linked) == 1, "Recovery did not create exactly one linked attempt")
        new_id, replacement = linked[0]
        statuses = {item.identity: item.status for item in inspect_attempts(damaged)}
        require(new_id != attempt and statuses[new_id] == "completed",
                "Recovery attempt is not a separate completed attempt")
        for field in ("key", "request", "inputs", "before", "boundary", "binding", "references"):
            require(replacement[field] == row[field], f"Recovery changed original {field}")
        data = store(damaged)
        original_rng = data.get(reference(row["rng"]))
        new_rng = data.get(reference(replacement["rng"]))
        require(data.get(original_rng.before) == data.get(new_rng.before)
                and data.get(original_rng.after) == data.get(new_rng.after), "Recovery changed RNG words")
        require(replacement["budget_charge"] == 0, "Recovery consumed a new scientific sample")
        payload = data.get(data.get(reference(replacement["result"])))
        require(payload["result_source"] == "explicit_reevaluation"
                and replacement["result"] != row["result"] and not path.exists(),
                "Recovery impersonated or restored the original response")
        with (damaged / "execution.json").open() as stream:
            execution = json.load(stream)
        published = next(item for item in execution["attempts"] if item["id"] == new_id)
        require(published["recovery"]["original_attempt"] == attempt
                and published["result_source"] == "explicit_reevaluation",
                "Public execution receipt lost recovery provenance")
        with (damaged / "execution_audit.json").open() as stream:
            audit = json.load(stream)
        recovered = [item for item in audit["invocations"] if "recovery" in item]
        require(len(recovered) == 1 and f"::reevaluation-of-{attempt}::" in recovered[0]["invocation_id"]
                and recovered[0]["recovery"]["result_source"] == "explicit_reevaluation",
                "Evaluation audit reused the original invocation identity")
        findings["explicit_reevaluation"].update(
            original_attempt=attempt, recovery_attempt=new_id, original_retained=True,
            same_input_seed_budget=True, result_source="explicit_reevaluation",
            original_response_restored=False,
            evaluations=evaluator_count(output / "reevaluate-resume.log"),
            proposal_requests=trace_count(output / "reevaluate-resume-requests.jsonl"))
        execute(output, "reevaluated-terminal", command("missing-cut", resume=True), 0)
        require(evaluator_count(output / "reevaluated-terminal.log") == 0
                and records(damaged) == after, "Terminal recovery repeated the explicit evaluation")
    finally:
        backup.rename(path)

    for backend in ("dummy", "alphafold3"):
        name = f"unsupported-{backend}"
        execute(output, name, command(name, reevaluate=True, backend=backend), 2)
        log = (output / f"{name}.log").read_text()
        require("deterministic recovery is unsupported" in log and backend in log,
                f"{backend} lacks a concrete recovery capability diagnostic")
        require(evaluator_count(output / f"{name}.log") == 0
                and trace_count(output / f"{name}-requests.jsonl") == 0,
                f"{backend} dispatched despite unsupported recovery")
        findings[name] = {"exit": 2, "new_evaluations": 0, "new_requests": 0}

    execute(output, "unknown-cut", command("unknown-cut", cut="issued"), 86)
    unknown = run_dir("unknown-cut")
    before = records(unknown)
    before_attempt_ids = {attempt.identity for attempt in inspect_attempts(unknown)}
    code = execute(output, "unknown-resume", command("unknown-cut", resume=True), None)
    after = records(unknown)
    resumed_attempts = inspect_attempts(unknown)
    unknown_rows = [attempt for attempt in resumed_attempts if attempt.status == "unknown"]
    require(len(unknown_rows) == 1, "Unknown request fence was lost")
    require(before_attempt_ids == {attempt.identity for attempt in resumed_attempts},
            "Unknown created another attempt")
    require("automatic replay is blocked" in (output / "unknown-resume.log").read_text(),
            "Unknown call was not explicitly fenced")
    require(trace_count(output / "unknown-resume-requests.jsonl") == 0, "Unknown resent a proposal")
    require(evaluator_count(output / "unknown-resume.log") == 0, "Unknown reran evaluation")
    findings["unknown"] = {"exit": code, "unknown_calls": 1, "new_attempts": 0, "new_requests": 0}
    execute(output, "unknown-policy", command("unknown-cut", resume=True, reevaluate=True), 1)
    require(records(unknown) == after and evaluator_count(output / "unknown-policy.log") == 0
            and trace_count(output / "unknown-policy-requests.jsonl") == 0,
            "Explicit policy crossed the unknown fence")
    findings["unknown"]["explicit_policy_still_fenced"] = True

    for cut in ("recovery-issued", "recovery-result"):
        execute(output, f"{cut}-initial", command(cut, cut="result"), 86)
        interrupted = run_dir(cut)
        initial_rows = records(interrupted)
        old_id, old = completed_prediction(interrupted, initial_rows)
        original_path = store(interrupted)._path_for(reference(old["result"]))
        original_backup = output / f"{cut}-original.blob"
        original_path.rename(original_backup)
        replacement_path = replacement_backup = None
        try:
            execute(output, f"{cut}-cut", command(cut, resume=True, cut=cut, reevaluate=True), 86)
            cut_rows = records(interrupted)
            new_id, replacement = next((name, item) for (kind, name), item in cut_rows.items()
                                       if kind == "attempt" and "recovery" in item)
            if cut == "recovery-result":
                replacement_path = store(interrupted)._path_for(reference(replacement["result"]))
                replacement_backup = output / f"{cut}-replacement.blob"
                replacement_path.rename(replacement_backup)
            code = execute(output, f"{cut}-resume", command(cut, resume=True, reevaluate=True), None)
            resumed = records(interrupted)
            require(resumed["attempt", old_id] == old and len(resumed) == len(cut_rows),
                    "Interrupted recovery replaced old evidence or created a second retry")
            require(evaluator_count(output / f"{cut}-resume.log") == 0
                    and trace_count(output / f"{cut}-resume-requests.jsonl") == 0,
                    "Interrupted recovery resent work")
            if cut == "recovery-issued":
                statuses = {attempt.identity: attempt.status for attempt in inspect_attempts(interrupted)}
                require(statuses[new_id] == "unknown",
                        "Issued recovery did not retain its unknown fence")
            findings[cut] = {"exit": code, "new_evaluations": 0, "second_retries": 0,
                             "original_attempt": old_id, "recovery_attempt": new_id}
        finally:
            original_backup.rename(original_path)
            if replacement_backup is not None:
                replacement_backup.rename(replacement_path)
    write_json(output / "receipt.json", findings)
    print(json.dumps(findings, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    child_parser = sub.add_parser("child")
    child_parser.add_argument("cut", choices=("boundary", "result", "issued",
                                              "recovery-issued", "recovery-result"))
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

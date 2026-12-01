"""Reconcile CLI Trial, native daemon and profile receipts; emit compact replay evidence."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import yaml


PREFIX = "replay_frame "
SELECTOR = "positions(8, chain='A') | positions(8, chain='B')"
ROOT = {"A": "ACDEFGHIKLMNP", "B": "QRSTFGHIKTVWY"}


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, context):
    if not condition:
        raise ValueError(context)


def interval(event):
    return event["ts_ns"], event["ts_ns"] + event["duration_ns"]


def intersection(start_a, end_a, start_b, end_b):
    return max(0, min(end_a, end_b) - max(start_a, start_b))


def ms(nanoseconds):
    return round(nanoseconds / 1_000_000, 3)


def normalize(value):
    """Compare actual counts/inputs/scores, not a different run's absolute ID prefix."""
    if isinstance(value, list):
        return [normalize(element) for element in value]
    if isinstance(value, dict):
        return {key: normalize(element) for key, element in value.items()}
    if isinstance(value, str) and "::evaluation-" in value:
        return value.rsplit("::", 1)[1]
    return value


def receipts(directory, kind):
    return {int(path.stem.split("-")[-1]): load(path)
            for path in sorted(directory.glob(f"{kind}-*.json"))}


def inspect_case(directory):
    meta = load(directory / "execution.json")
    mode, case = meta["mode"], meta["case"]
    unknown = case.startswith("unknown")
    changed = case in {"accept", "stage", "unknown-change"}
    last_step = 1 if unknown else 4
    scheduled = list(range(1, last_step + 1))
    count = 2 if unknown else (5 if changed and mode == "async" else 4)
    require(meta["exit"] == (1 if unknown else 0), f"exit: {meta}")
    cleanup = meta["cleanup"]
    require(len(cleanup["owners"]) == 1 and not cleanup["remaining_owned_socket_paths"]
            and all(t["epoch"] is not None and t["epoch_after_exit"] != t["epoch"]
                    for t in cleanup["owners"].values()), f"resident daemon cleanup: {cleanup}")

    run = directory / "out/trial_prefetch/001_run"
    task = yaml.safe_load((run / "config.yaml").read_text())
    batch = task["mutator"]["proposal_batch"]
    require(task["seed"] == 17 and task["steps"] == 5 and batch["count"] == 1
            and batch["mode"] == "unordered" and batch.get("prefetch", False) == (mode == "async")
            and task["stages"]["default"]["mutation_num"] == 1
            and task["stages"]["default"]["weighted_score_expression"] == "WFrac"
            and task["mutator"]["mutator_terms"]["MCMC"]["position_selector"]
            == {"identity": "segment", "expression": SELECTOR},
            "effective seed/K/budget/score/Selector")
    scenario = {field: task[field] for field in ("seed", "steps", "stages", "loss")}
    scenario["mutator"] = dict(task["mutator"], proposal_batch={
        key: value for key, value in batch.items() if key != "prefetch"})
    audit = load(run / "execution_audit.json")
    require(audit["terminal_status"] == ("failed" if unknown else "completed"), "terminal status")
    invocations = audit["invocations"]
    expected_calls = [(step, "Sequence") for step in range(last_step + 1)]
    if case == "stage":
        expected_calls = [(0, "Sequence"), (1, "Sequence")] + [
            (step, "DummyCPU") for step in range(1, 5)]
    root_input = invocations[0]["inputs"][0]
    require([(record["step"], record["backend_alias"]) for record in invocations] == expected_calls
            and all(record["status"] == "completed" for record in invocations)
            and root_input["rng_seeds"] == [17]
            and {key: seq for key, _, seq in root_input["chains"]} == ROOT,
            "native evaluator calls, steps, and aliases")

    steps = receipts(run / "proposal_steps", "step")
    supplies = receipts(run / "proposal_steps", "supply")
    speculative = receipts(run / "proposal_steps", "prefetch")
    require(list(steps) == list(supplies) == scheduled, "unexpected extra or missing dispatched draw")
    expected_speculation = []
    if mode == "async":
        expected_speculation = [2] if unknown else [2, 3, 4]
    require(list(speculative) == expected_speculation,
            "extra/missing prefetch receipt (including terminal bound)")
    observed = jsonl(directory / "requests.jsonl")
    ordered_ids = [item["request_id"] for item in observed if item["event"] == "request_started"]
    expected_events = ["client_ready"] + [
        event for _ in ordered_ids for event in ("request_started", "request_finished")]
    if unknown:
        expected_events[-1] = "request_error"
    require(len(ordered_ids) == len(set(ordered_ids)) == count
            and [item["event"] for item in observed] == expected_events
            and [item["request_id"] for item in observed[2::2]] == ordered_ids
            and len({item["model_pid"] for item in observed}) == 1
            and all(not item["attached"] for item in observed),
            f"request count, identity, single private owner, and sequencing: {ordered_ids}")
    for item in observed:
        if item["event"] == "request_finished":
            lifecycle = item["runtime"]["lifecycle"]
            require(item["ok"] and item["runtime"]["request_id"] == item["request_id"]
                    and lifecycle["device"] == "cpu" and lifecycle["backend"] == "mcmc_proposal"
                    and lifecycle["loader_count"] == 1, f"native CPU MCMC lifecycle: {item}")

    assessments = audit["assessments"]
    mutations = [item for item in assessments if item["kind"] == "mutation"]
    accepts_first = case in {"accept", "unknown-change"}
    require([(item["step"], item["accepted"], item["accepted_revision"]) for item in mutations] ==
            [(step, accepts_first and step == 1, int(accepts_first)) for step in scheduled]
            and math.isclose(mutations[0]["weighted_score"], 1 / 13)
            and assessments[0]["weighted_score"] == 0,
            "native decisions, parent revisions, and WFrac score")
    if case == "stage":
        require(invocations[0]["inputs"][0]["chains"] == invocations[2]["inputs"][0]["chains"]
                and invocations[1]["inputs"][0]["chains"] != invocations[2]["inputs"][0]["chains"]
                and any(item["step"] == 1 and item["committed_stage_after"] == "retry"
                        for item in audit["stage_entry_observations"])
                and all(item["weighted_score"] == 0.625 for item in mutations[1:]),
                "Dummy stage did not commit its new 0.625 evidence on the unchanged root sequence")

    matching = {}
    candidate_comparison = []
    for step, draw in steps.items():
        staged = supplies[step]
        native, = staged["mutators"]["MCMC"]["requests"]
        matching[step] = native["request_id"]
        candidate = draw["candidate"]
        current = mutations[step - 1]
        record, = current["evaluation_records"]
        one_edit, = candidate["edits"]
        require((draw["supply_step"], draw["draw"]) == (step, 0)
                and (staged["requested_candidates"], staged["returned_candidates"],
                     staged["global_mutation_budget"], staged["stage_budgets"]) == (1, 1, 1, {"MCMC": 1})
                and one_edit["position"] == 4 and one_edit["to"] in {"W", "Y"}
                and one_edit["from"] != one_edit["to"] and one_edit["sources"] == ["MCMC"]
                and record["step"] == step and record["input"]["rng_seeds"] == [17]
                and candidate["sequences"] == {key: sequence for key, _, sequence in record["input"]["chains"]},
                f"one selected shared edit at A/B:8 reached native evaluator in step {step}")
        for key in ROOT:
            before = staged["before_sequences"][key]
            sequence = candidate["sequences"][key]
            require(before[7] == one_edit["from"]
                    and sequence == before[:7] + one_edit["to"] + before[8:],
                    f"conserved prefixes, suffixes, and shared projection in {key}, step {step}")
        parent, = draw["parent_evaluation_invocation_ids"]
        require(draw["parent_evaluation_invocation_ids"] == staged["parent_evaluation_invocation_ids"],
                f"draw and supply parent evidence mismatch at {step}")
        owner, = [item for item in invocations if item["invocation_id"] == parent]
        require(staged["before_sequences"] == {key: seq for key, _, seq in owner["inputs"][0]["chains"]},
                f"parent evidence mismatch at {step}")
        actual_dispatch = {field: draw[field] for field in (
            "supply_step", "draw", "parent_revision", "stage", "parent_evaluation_invocation_ids", "candidate",
        )}
        candidate_comparison.append((normalize(actual_dispatch), native["seed"], staged["before_sequences"]))

    profile = directory / "out/profile"
    events = [item for path in profile.glob("*/events-*.jsonl") for item in jsonl(path)]
    ipc = {item["attrs"]["request_id"]: item for item in events if item["name"] == "ipc.model_request_wait"}
    evaluates = sorted((item for item in events if item["name"] == "evaluator.evaluate"),
                       key=lambda item: item["ts_ns"])
    require(set(ipc) == set(ordered_ids) and len(evaluates) == len(expected_calls)
            and [(item["attrs"]["step"], item["attrs"]["alias"]) for item in evaluates] == expected_calls
            and all(item["pid"] == evaluates[0]["pid"] for item in ipc.values()),
            "native request IDs and evaluator spans must be directly joinable in same process")
    trial_eval = {item["attrs"]["step"]: item for item in reversed(evaluates)}
    cli_lines = (directory / "cli.log").read_text().splitlines()
    frame_lines = [(index, json.loads(line.removeprefix(PREFIX)))
                   for index, line in enumerate(cli_lines) if line.startswith(PREFIX)]
    frame_evidence = [row for _, row in frame_lines]
    if meta["request_ms"]:
        require([(item["ordinal"], item["runtime_request_id"], item["event"]) for item in frame_evidence] ==
                [(ordinal, rid, event) for ordinal, rid in enumerate(ordered_ids, 1)
                 for event in ("read", "withheld" if unknown and ordinal == 2 else "returned")],
                "all actual native replies were read once; only selected reply may be withheld")
    else:
        require(not frame_evidence, "no replay hooks in native mode")

    prefetch_outcomes = {}
    for step, prepared in speculative.items():
        alias, = prepared["requests"]
        require(prepared["trigger_step"] == step - 1 and prepared["step"] == step
                and prepared["parent_revision"] == steps[step - 1]["parent_revision"]
                and prepared["stage"] == steps[step - 1]["stage"]
                and prepared["parent_evaluation_invocation_ids"]
                == steps[step - 1]["parent_evaluation_invocation_ids"]
                and alias["alias"] == "MCMC", f"old parent/evidence at speculative step {step}")
        if unknown:
            lost = observed[-1]
            frame = frame_evidence[-1]
            runtime_id = lost["request_id"]
            require(prepared["status"] == "unknown" and alias["outcome"] == "unknown"
                    and alias["proposal_request_id"] == frame["proposal_request_id"]
                    and alias["transport_request_id"] == frame["transport_request_id"]
                    and ipc[lost["request_id"]]["error"]
                    and (not accepts_first or prepared["reason"] == "accepted")
                    and trial_eval[1]["ts_ns"] < frame["ts_ns"]
                    and intersection(*interval(ipc[lost["request_id"]]), *interval(trial_eval[1])) > 0
                    and interval(ipc[lost["request_id"]])[1] > interval(trial_eval[1])[1],
                    "in-flight speculative request became unknown and was not resent")
            if accepts_first:
                require(any(line.startswith("event=span_end ") and "component=decision_maker " in line
                            and "step=1 " in line and "accepted=true " in line
                            for line in cli_lines[:frame_lines[-1][0]]),
                        "accepted the first draw while the old response was still withheld")
        else:
            old_id = alias["request_id"]
            runtime_id = old_id
            require(old_id in ordered_ids and old_id != matching[step - 1]
                    and ipc[old_id]["ts_ns"] < trial_eval[step]["ts_ns"]
                    and (case == "native" or intersection(*interval(ipc[old_id]),
                                                          *interval(trial_eval[step - 1])) > 0)
                    and alias["seed"] == candidate_comparison[step - 1][1],
                    f"real request for next step and its deterministic seed: {step}")
            if changed and step == 2:
                require(prepared["status"] == "discarded" and old_id not in matching.values()
                        and matching[2] != old_id
                        and not ipc[old_id]["error"]
                        and interval(ipc[old_id])[1] <= interval(trial_eval[1])[1]
                        and prepared["parent_evaluation_invocation_ids"]
                        != supplies[2]["parent_evaluation_invocation_ids"]
                        and (case != "stage" or prepared["stage"] != supplies[2]["stage"])
                        and (case != "accept" or prepared["parent_revision"] == 0
                             and supplies[2]["parent_revision"] == 1),
                        f"old successful output discarded instead of being fed to new parent: {case}")
            else:
                require(prepared["status"] == "consumed" and old_id == matching[step],
                        f"same-parent speculative result must be consumed at same draw: {step}")

        prior_eval = trial_eval[step - 1]
        prefetch_outcomes[step] = {
            "status": prepared["status"], "reason": prepared.get("reason"),
            "trigger_step": prepared["trigger_step"],
            "request_id": runtime_id, "proposal_request_id": alias["proposal_request_id"],
            "parent_revision": prepared["parent_revision"], "stage": prepared["stage"],
            "parent_evaluation_invocation_ids": normalize(prepared["parent_evaluation_invocation_ids"]),
            "previous_eval_overlap_ms": ms(intersection(*interval(ipc[runtime_id]), *interval(prior_eval))),
        }

    if unknown:
        require(observed[-1]["outcome_unknown"] and observed[-1]["error_type"] == "RequestOutcomeUnknown",
                "native exception must be recorded as RequestOutcomeUnknown")
    if not unknown and mode != "async":
        require(not any(intersection(*interval(request), *interval(evaluation))
                        for request in ipc.values() for evaluation in evaluates),
                "baseline/sync unexpectedly overlapped evaluation")

    timing = []
    if not unknown:
        for step in (2, 3, 4):
            request = ipc[matching[step]]
            previous, current = trial_eval[step - 1], trial_eval[step]
            _, previous_end = interval(previous)
            current_start, _ = interval(current)
            require(interval(request)[1] <= current_start, "cannot evaluate before obtaining input")
            timing.append({
                "step": step, "request_id": matching[step], "request_ms": ms(request["duration_ns"]),
                "previous_eval_alias": previous["attrs"]["alias"],
                "previous_eval_ms": ms(previous["duration_ns"]),
                "previous_eval_overlap_ms": ms(intersection(*interval(request), *interval(previous))),
                "ipc_after_previous_eval_ms": ms(intersection(*interval(request), previous_end, current_start)),
                "previous_to_next_eval_ms": ms(current_start - previous_end),
            })

    return {
        "profile": {
            "case": case, "mode": mode, "repetition": meta["repetition"], "source_revision": meta["revision"],
            "host": meta["host"],
            "injection": {key: meta[key] for key in ("request_ms", "evaluate_ms", "fault_reply")},
            "native_requests": count, "native_evaluations": len(evaluates), "timing": timing,
            "prefetch_receipts": prefetch_outcomes,
            "daemon_cleanup": cleanup,
        },
        "comparison": (scenario, normalize(invocations), normalize(assessments),
                       normalize(audit["stage_entry_observations"]), candidate_comparison),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.evidence.glob("*/execution.json")):
        try:
            result = inspect_case(path.parent)
        except (ValueError, KeyError, OSError) as error:
            raise SystemExit(f"{path.parent}: {error}") from error
        fields = result["profile"]
        runs[fields["mode"], fields["case"], fields["repetition"]] = result
    require(runs, "no completed run metadata found")

    pairs = []
    base_checks = []
    for (mode, case, rep), run in runs.items():
        if mode == "sync" and rep == 1 and (base := runs.get(("base", case, rep))):
            require(base["comparison"] == run["comparison"],
                    f"updated opt-out differs from baseline: {case}")
            base_checks.append(case)
        if mode != "async":
            continue
        sync = runs.get(("sync", case, rep))
        if sync is None:
            continue
        require(all(sync["profile"][field] == run["profile"][field]
                    for field in ("host", "source_revision", "injection")),
                f"sync/async host, source or injection differs: {case}/{rep}")
        require(sync["comparison"] == run["comparison"],
                f"sync/async actual assessment or candidate differs: {case}/{rep}")
        sync_timing, async_timing = sync["profile"]["timing"], run["profile"]["timing"]
        if case == "reject":
            require(all(row["previous_eval_overlap_ms"] > 0 for row in async_timing)
                    and all(sync_row["ipc_after_previous_eval_ms"] > async_row["ipc_after_previous_eval_ms"]
                            for sync_row, async_row in zip(sync_timing, async_timing)),
                    f"reject {rep}: matched evaluation-before IPC wait was not reduced")
        pairs.append({"case": case, "repetition": rep, "dispatch_and_scores_equal": True})

    reject_pairs = [pair["repetition"] for pair in pairs if pair["case"] == "reject"]
    performance = {}
    if reject_pairs:
        for mode in ("sync", "async"):
            runs_timing = [runs[(mode, "reject", rep)]["profile"]["timing"] for rep in reject_pairs]
            rows = [row for timing in runs_timing for row in timing]
            performance[mode] = {
                "runs": len(runs_timing), "matched_step_transitions": len(rows),
                **{f"median_{metric}": median(row[metric] for row in rows) for metric in
                   ("request_ms", "previous_eval_ms", "previous_eval_overlap_ms", "ipc_after_previous_eval_ms",
                    "previous_to_next_eval_ms")},
            }
    print(json.dumps({
        "runs": [value["profile"] for value in runs.values()],
        "paired_checks": pairs, "baseline_opt_out_parity": base_checks,
        "reject_performance": performance,
    }, indent=2))


if __name__ == "__main__":
    main()

"""Read a delivered step-1 group without the live process, model, or worker directory."""

import argparse
import csv
import io
import json
import math
import shlex
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "status", type=Path, help="JSON receipt from uplift status OUT --tasks --json"
)
status = json.loads(parser.parse_args().status.read_text())
output = Path(status["run_output"])
if status["delivered"] != 1 or status["tasks"] != 1:
    raise ValueError(f"Not exactly one delivered task: {status['counts']}")
(task,) = status["details"]
outputs = task["delivery"]["all"]["files"]


def read(name):
    (row,) = [row for row in outputs if row["native_path"].endswith("/001_run/" + name)]
    return (output / row["path"]).read_text()


def require(value, message):
    if not value:
        raise ValueError(message)


audit = json.loads(read("execution_audit.json"))
require(
    audit["terminal_status"] == "completed" and not audit["observation_errors"],
    "incomplete audit",
)
(group,) = audit["group_slots"]
request = group["binding"]["request_id"]
candidate = group["binding"]["candidate_id"]
require(group["aliases"] == ["E1", "E2"] and group["step"] == 1, "unexpected group")
step = json.loads(read("proposal_steps/step-000001.json"))
slot = step["proposal_slot_id"]
require(
    slot == group["slot_id"] and group["parent_identity"] == step["parent_identity"],
    "slot/parent mismatch",
)
sequence = step["candidate"]["sequences"]["A"]
(assessment,) = [a for a in audit["assessments"] if a["step"] == 1]
require(
    assessment["sequences"]["pA"] == sequence and assessment["weighted_score"] == 0,
    "candidate/score mismatch",
)
roots = [a for a in audit["assessments"] if a["step"] == 0]
require(
    len(audit["assessments"]) == 2
    and len(roots) == 1
    and roots[0]["sequences"]["pA"] == "ACDE",
    "root or budget mismatch",
)
members = [inv for inv in audit["invocations"] if inv["step"] == 1]
require(
    len(audit["invocations"]) == 4
    and len(members) == 2
    and {inv["backend_alias"] for inv in members} == set(group["aliases"]),
    "dispatch count mismatch",
)
log_events = []
for line in read("logs/info.log").splitlines():
    if "event=core_evaluation " in line:
        fields = dict(t.split("=", 1) for t in shlex.split(line) if "=" in t)
        log_events.append(fields)
require(
    len(log_events) == 4
    and {(int(r["step"]), r["alias"]) for r in log_events}
    == {(i, a) for i in (0, 1) for a in group["aliases"]},
    "native call counts",
)
values = {}
for r in group["scalars"]:
    require(
        r["candidate_id"] == candidate
        and r["request_id"] == request
        and r["availability"] == "present",
        "foreign/missing scalar",
    )
    require(
        r["subject"] == "A"
        and r["subject_kind"] == "assembly"
        and r["metric"]["unit"] == "fraction",
        "scalar scope/unit mismatch",
    )
    key = (r["producer"], r["metric"]["name"])
    require(
        key not in values and math.isfinite(r["metric"]["values"]),
        "duplicate/nonfinite scalar",
    )
    values[key] = r["metric"]["values"]
native = []
for inv in members:
    alias = inv["backend_alias"]
    require(
        inv["group_request_id"] == request
        and inv["proposal_slot_id"] == slot
        and inv["proposal_input_identity"] == group["input_identity"],
        "unbound member",
    )
    require(
        inv["status"] == "completed" and not inv["observation_errors"],
        "incomplete member",
    )
    (record,) = [
        r
        for r in assessment["evaluation_records"]
        if r["invocation_id"] == inv["invocation_id"] and r["evaluator_alias"] == alias
    ]
    require(
        record["input"]["chains"] == [["A", "ProteinChain", sequence]]
        and record["input"]["rng_seeds"] == [71],
        "unexpected member input",
    )
    (caller,) = [r for r in log_events if r["alias"] == alias and r["step"] == "1"]
    require(caller["request_id"] == request, "Core request differs from bound request")
    (sample,) = json.loads(caller["samples"])
    require(
        sample["state"] == "A"
        and sample["selected"] in sample["native_keys"]
        and len(sample["native_keys"]) == 1,
        "unqualified native sample",
    )
    for metric in ("plddt", "ptm"):
        require(
            dict(record["scalar_scores"])[metric] == values[alias, metric],
            "source reduction mismatch",
        )
    native.append(
        dict(
            alias=alias,
            invocation_id=inv["invocation_id"],
            slot=slot,
            request=request,
            sample=sample["selected"],
            plddt=values[alias, "plddt"],
            ptm=values[alias, "ptm"],
        )
    )
require(len({r["invocation_id"] for r in native}) == 2, "non-distinct invocations")
(csvrow,) = [
    row for row in csv.DictReader(io.StringIO(read("scores.csv"))) if row["step"] == "1"
]
for metric in ("plddt", "ptm"):
    require(
        values["evaluator_mean", metric]
        == sum(values[a, metric] for a in group["aliases"]) / 2,
        "wrong fixed mean",
    )
    require(
        values["evaluator_mean", metric] == float(csvrow["A." + metric]),
        "consumer mismatch",
    )
handoffs = json.loads(read("proposal_steps/readiness.json"))["handoffs"]
(handoff,) = handoffs
require(
    handoff["step"] == 1
    and handoff["supply_slot_id"] == slot
    and handoff["ready_slots"] == 1
    and handoff["dispatch_capacity"] == handoff["configured_dispatch_count"] == 1,
    "unexpected staged handoff",
)
print(
    json.dumps(
        dict(
            run=status["run_id"],
            attempt=task["active_attempt"],
            step=1,
            sequence=sequence,
            root="ACDE",
            seed=71,
            group=group,
            member_invocations=native,
            accepted=assessment["accepted"],
            objective=assessment["weighted_score"],
            core_calls=len(log_events),
            handoffs=handoffs,
        ),
        indent=2,
    )
)

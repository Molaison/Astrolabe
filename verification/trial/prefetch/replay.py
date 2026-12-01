"""Run immediate CPU Trial cases and preserve native receipts in a fresh scratch root."""

import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
APPTAINER = Path.home() / ".gh_container/envs/_gh_apptainer/bin/apptainer"
IMAGE = Path.home() / ".gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif"
CASE_DELAYS = {
    "native": (0, 0, None),
    "reject": (550, 650, None),
    "accept": (550, 650, None),
    "stage": (550, 650, None),
    "unknown": (1200, 250, 2),
    "unknown-change": (1200, 250, 2),
}


def observe_cleanup(output):
    trace = output / "requests.jsonl"
    owners = {}
    if trace.exists():
        for line in trace.read_text().splitlines():
            record = json.loads(line)
            if record["event"] != "client_ready":
                continue
            pid = record["model_pid"]
            try:
                epoch = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            except FileNotFoundError:
                epoch = None
            owners[pid] = {"epoch": record["model_epoch"], "epoch_after_exit": epoch}
    sockets = sorted(str(path) for path in (output / "tmp").glob("astrolabe-model-daemon-*/model.sock"))
    return {"owners": owners, "remaining_owned_socket_paths": sockets}


def run_case(source, evidence, mode, case, repetition):
    output = evidence / f"{mode}-{case}-{repetition}"
    output.mkdir()
    temporary = output / "tmp"
    temporary.mkdir()
    request_ms, evaluate_ms, fault = CASE_DELAYS[case]
    arguments = ["run", "--profile", "--standalone", str(HERE / "task.yaml"), "--no-chdir"]
    if case == "stage":
        arguments.extend(("--overlay", str(HERE / "stage.yaml")))
    arguments.extend(("--", f"out_dir={output / 'out'}", f"raw_model_results_dir={output / 'raw'}",
                      "ananas_path=null"))
    if mode != "base":
        arguments.append(f"++mutator.proposal_batch.prefetch={'true' if mode == 'async' else 'false'}")
    if case in {"accept", "unknown-change"}:
        arguments.append("stages.default.acceptance_gate=step == 1")
    if request_ms or evaluate_ms or fault is not None:
        entry = [str(HERE / "inject.py"), "--request-ms", str(request_ms),
                 "--evaluate-ms", str(evaluate_ms)]
        if fault is not None:
            entry.extend(("--withhold-reply", str(fault)))
        entry.append("--")
    else:
        entry = ["-m", "astrolabe"]

    environment = {
        "ASTROLABE_RUNTIME_ACTIVE": "1", "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "ASTROLABE_MODEL_REQUEST_TRACE_PATH": str(output / "requests.jsonl"),
        "PYTHONPATH": str(source),
        "TMPDIR": str(temporary),
    }
    binds = sorted({str(source), str(HERE), str(evidence)})
    command = [str(APPTAINER), "exec", "--bind", ",".join(binds), "--pwd", str(source),
               "--env", ",".join(f"{key}={value}" for key, value in environment.items()),
               str(IMAGE), "/alphafold3_venv/bin/python", *entry, *arguments]
    revision = subprocess.check_output(("git", "-C", str(source), "rev-parse", "HEAD"), text=True).strip()
    (output / "command.txt").write_text(shlex.join(command) + "\n")
    with (output / "cli.log").open("w") as log:
        completed = subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, check=False)
    record = {
        "source": str(source), "revision": revision, "host": socket.gethostname(),
        "case": case, "mode": mode, "repetition": repetition,
        "request_ms": request_ms, "evaluate_ms": evaluate_ms,
        "fault_reply": fault, "exit": completed.returncode,
        "cleanup": observe_cleanup(output),
    }
    (output / "execution.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{output}: exit {completed.returncode}", flush=True)
    return completed.returncode == (1 if fault is not None else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("base", "sync", "async", "paired"), required=True)
    parser.add_argument("--cases", choices=CASE_DELAYS, nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--start", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1 or args.start < 1:
        parser.error("--repeat and --start must both be positive")
    evidence = args.out or Path(tempfile.mkdtemp(prefix="apf.", dir="/tmp"))
    evidence = evidence.resolve()
    evidence.mkdir(exist_ok=True)
    print(f"replay evidence: {evidence}", flush=True)
    exits = []
    for repetition in range(args.start, args.start + args.repeat):
        # Alternate order to reduce bias from startup conditions or node load.
        modes = (args.mode,)
        if args.mode == "paired":
            modes = ("sync", "async") if repetition % 2 else ("async", "sync")
        for case in args.cases:
            for mode in modes:
                exits.append(run_case(args.source.resolve(), evidence, mode, case, repetition))
    return 0 if all(exits) else 1


if __name__ == "__main__":
    raise SystemExit(main())

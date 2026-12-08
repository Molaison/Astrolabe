"""Optional replay-only delays and client reply loss; invoke the real module CLI."""

import argparse
from functools import wraps
import json
import runpy
import sys
from threading import Lock
import time

from astrolabe.runtime import model_daemon
from astrolabe.design import native_core_prediction
from astrolabe.evaluators.dummy import DummyEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-ms", type=int, required=True)
    parser.add_argument("--evaluate-ms", type=int, required=True)
    parser.add_argument("--withhold-reply", type=int)
    parser.add_argument("cli", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cli[:1] != ["--"]:
        parser.error("use -- before the real Astrolabe CLI arguments")

    read_frame = model_daemon._read_frame
    lock = Lock()
    replies = 0

    @wraps(read_frame)
    def timed_read_frame(*positional, **keyword):
        nonlocal replies
        frame = read_frame(*positional, **keyword)
        envelope = frame.get("result")
        result = envelope.get("result") if isinstance(envelope, dict) else None
        if not isinstance(result, dict) or result.get("alias") != "MCMC" or "samples" not in result:
            return frame
        with lock:
            replies += 1
            ordinal = replies
        fields = {
            "ordinal": ordinal,
            "proposal_request_id": result["request_id"],
            "runtime_request_id": envelope["runtime"]["request_id"],
            "transport_request_id": frame["request_id"],
        }
        print("replay_frame " + json.dumps({
            **fields, "event": "read", "ts_ns": time.time_ns(),
        }), flush=True)
        time.sleep(args.request_ms / 1000)
        withheld = ordinal == args.withhold_reply
        print("replay_frame " + json.dumps({
            **fields, "event": "withheld" if withheld else "returned", "ts_ns": time.time_ns(),
        }), flush=True)
        if withheld:
            raise TimeoutError("replay withheld an already-read native MCMC reply")
        return frame

    def delay_evaluation(evaluate):
        @wraps(evaluate)
        def timed_evaluate(*positional, **keyword):
            # Keep the original dispatch, computation and returned Scores.
            result = evaluate(*positional, **keyword)
            time.sleep(args.evaluate_ms / 1000)
            return result

        return timed_evaluate

    evaluate_source = native_core_prediction.evaluate_candidate_source

    @wraps(evaluate_source)
    def delayed_source(source, request, *, step):
        scores = evaluate_source(source, request, step=step)
        if source is None:
            time.sleep(args.evaluate_ms / 1000)
        return scores

    model_daemon._read_frame = timed_read_frame
    native_core_prediction.evaluate_candidate_source = delayed_source
    DummyEvaluator.evaluate = delay_evaluation(DummyEvaluator.evaluate)
    sys.argv = ["astrolabe", *args.cli[1:]]
    runpy.run_module("astrolabe", run_name="__main__")


if __name__ == "__main__":
    main()

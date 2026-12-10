"""Single-dispatch recovery boundary for an ordinary, private CPU MCMC request."""
from contextlib import contextmanager
from dataclasses import fields
import hashlib
from pathlib import Path
import socket

from astrolabe.runtime.evaluator_journal import bind_daemon_issue, read_daemon_terminal
from .runtime import ContractConflict, _blob, _blob_record
from .store import JSONCodec
from .types import Reconciliation


def _native_input(owner, body):
    from astrolabe.runtime.model_daemon import _frame
    from astrolabe.core.protomer_config_parser import Segment
    from astrolabe.mutators.proposal_batch import TRAJECTORY_PROPOSAL_PROTOCOL, _TRAJECTORY_CPU_FACTORY

    payload = body.get("payload", {})
    if (owner._attached or owner.spec.factory != _TRAJECTORY_CPU_FACTORY
            or owner.spec.backend != "mcmc_proposal" or body.get("operation") != "infer"
            or set(body) != {"operation", "payload", "random_state", "runtime_request_id", "concurrency_certified"}
            or body["random_state"] != {} or payload.get("policy") != "mcmc"
            or payload.get("protocol") != TRAJECTORY_PROPOSAL_PROTOCOL
            or set(payload) != {"protocol", "request_id", "alias", "policy", "random_state", "segments"}):
        raise ContractConflict("Expected one private explicitly seeded ordinary CPU MCMC request")
    # Keep ordered Segment inputs and the complete request-local numpy state,
    # not a hash of the working sequence or a reconstruction from scores alone.
    segments = []
    for name, segment in payload["segments"]:
        if type(segment) is not Segment:
            raise ContractConflict("Unsupported ordinary MCMC Segment on the wire")
        values = {field.name: getattr(segment, field.name) for field in fields(segment)}
        values["type"] = segment.type.value
        if segment.ptm_dict is not None:
            values["ptm_dict"] = tuple(segment.ptm_dict.items())
        segments.append((name, values))
    scientific = {k: v for k, v in payload.items() if k != "request_id"}
    # The readable numeric projection canonicalizes arrays. Also bind the
    # transport encoding (including dtype/order and aliasing), excluding only
    # per-execution IDs. Never unpickle an archived payload.
    frame = _frame(scientific, owner.max_frame_bytes)
    return {**scientific, "segments": tuple(segments),
            "concurrency_certified": body["concurrency_certified"],
            "wire_sha256": hashlib.sha256(frame).hexdigest()}


@contextmanager
def issue_scope(runtime, attempt, row):
    """Persist the actual kernel input and unique transport identity *before* send."""
    from .portable_native_state import NUMERIC_TREE_CODEC

    original = (row.get("recovery") or {}).get("original_attempt")

    def record(owner, request, body):
        if "native_issue" in row:
            raise ContractConflict("A second native send under one ordinary attempt is forbidden")
        value = _native_input(owner, body)
        reference = runtime.data.put(value, NUMERIC_TREE_CODEC)
        path = owner.socket_path
        issue = dict(attempt=attempt, binding=row["binding"], input=_blob_record(reference),
                     identity=owner.identity, generation=owner.generation, request=request,
                     pid=owner.pid, host=socket.gethostname(),
                     outcomes=str(path.with_name(path.name + ".outcomes.sqlite")))
        if original is not None:
            prior = runtime._read("attempt", original)["native_issue"]
            if (prior["binding"] != issue["binding"] or prior["identity"] != issue["identity"]
                    or prior["input"] != issue["input"]):
                raise ContractConflict("Retry changed CPU MCMC input, RNG, or daemon identity")
        runtime._durable(reference)
        row["native_issue"] = issue
        runtime._write("attempt", attempt, row)

    with bind_daemon_issue(record):
        yield
    if original is not None and "native_issue" not in row:
        raise ContractConflict("Approved CPU MCMC retry returned without its native dispatch")


def reconcile(attempt, row, data):
    """Only the matching server-written failed terminal can authorize a retry."""
    issue = row.get("native_issue")
    evidence = dict(attempt=attempt, binding=row["binding"])
    if (issue is not None and issue["attempt"] == attempt and issue["binding"] == row["binding"]
            and issue["host"] == socket.gethostname() and row.get("rng") is not None):
        terminal = read_daemon_terminal(Path(issue["outcomes"]), issue["generation"],
                                        issue["request"], issue["pid"])
        if terminal is not None and terminal[0] == "failed":
            data.get(_blob(issue["input"]))
            evidence.update(native_issue=issue, native_status="failed", time_ns=terminal[1],
                            allows_explicit_retry=True, rng=row["rng"], error=row.get("error"))
            return Reconciliation(attempt, "failed", data.put(evidence, JSONCodec()))
    return Reconciliation(attempt, "unknown", data.put(evidence, JSONCodec()))

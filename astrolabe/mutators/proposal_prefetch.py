"""One speculative proposal batch, owned and reconciled by ordinary Trial."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import Context
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import pickle
from pathlib import Path
from threading import Event
import time
from typing import Any
import uuid

from astrolabe.mutators.native_daemons import proposal_daemon_receipt
from astrolabe.mutators.proposal_contract import AliasProposal
from astrolabe.design.runtime import outcome_is_unknown


@dataclass(frozen=True)
class FrozenCpuProposal:
    alias: str
    budget: int
    count: int
    seed: int
    body: bytes

    @classmethod
    def prepare(cls, alias, budget, count, seed, payload):
        # In-process serialization of our own detached array/string payload;
        # neither the bytes nor their decoder are an external input interface.
        return cls(alias, budget, count, seed, pickle.dumps(payload, protocol=5))

    @property
    def input_digest(self):
        identity = (self.alias, self.budget, self.count, self.seed, self.body)
        return hashlib.sha256(pickle.dumps(identity, protocol=5)).hexdigest()

    def with_seed(self, seed):
        return replace(self, seed=seed)

    def receipt(self, proposal_request_id):
        return {
            "alias": self.alias, "budget": self.budget, "count": self.count, "seed": self.seed,
            "input_digest": self.input_digest,
            "proposal_request_id": proposal_request_id,
        }

    def dispatch(self, client, dispatch, proposal_request_id=None):
        return dispatch(client, self.alias, self.budget, self.count, self.seed,
                        pickle.loads(self.body), proposal_request_id=proposal_request_id)


@dataclass(frozen=True, eq=False)
class FrozenGenericProposal:
    """Detached, mutator-agnostic frozen proposal task for background prefetch.

    Equality and ``input_digest`` depend only on immutable scientific inputs
    ``(alias, budget, count, seed, payload_digest)`` so deterministic re-checks
    at claim time succeed without comparing callable object identities.
    """

    alias: str
    budget: int
    count: int
    seed: int
    payload_digest: str
    runner: Callable[[int, str | None], AliasProposal]

    @classmethod
    def prepare(cls, alias, budget, count, seed, payload_identity, runner):
        encoded = json.dumps(
            payload_identity, sort_keys=True, separators=(",", ":"),
            default=str, allow_nan=False,
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        return cls(alias, int(budget), int(count), int(seed), digest, runner)

    @property
    def input_digest(self):
        encoded = json.dumps(
            (self.alias, self.budget, self.count, self.seed, self.payload_digest),
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _identity_tuple(self):
        return (self.alias, self.budget, self.count, self.seed, self.payload_digest)

    def __eq__(self, other):
        if not isinstance(other, FrozenGenericProposal):
            return NotImplemented
        return self._identity_tuple() == other._identity_tuple()

    def __hash__(self):
        return hash(self._identity_tuple())

    def with_seed(self, seed):
        return FrozenGenericProposal(
            self.alias, self.budget, self.count, int(seed), self.payload_digest, self.runner,
        )

    def receipt(self, proposal_request_id):
        return {
            "alias": self.alias, "budget": self.budget, "count": self.count, "seed": self.seed,
            "input_digest": self.input_digest,
            "proposal_request_id": proposal_request_id,
        }

    def dispatch(self, client, dispatch, proposal_request_id=None):
        del client, dispatch
        return self.runner(self.seed, proposal_request_id)


def _execute(client, dispatch, requests, request_ids, stop_sending, journal=None, path=None):
    """Dispatch frozen inputs until the coordinator revokes further sends."""
    producer_started_ns = time.monotonic_ns()
    results, outcomes = {}, []
    for index, (request, proposal_id) in enumerate(zip(requests, request_ids, strict=True)):
        send = not stop_sending.is_set()
        if not send and journal is None:
            outcomes.extend({"outcome": "not_sent"} for _ in requests[len(outcomes):])
            break
        previous_receipt = getattr(client, "last_runtime_receipt", None)
        try:
            if journal is None or not isinstance(request, FrozenCpuProposal):
                if not send:
                    result = None
                else:
                    result = request.dispatch(client, dispatch, proposal_id)
            else:
                result = journal.execute(path, index, request, client, dispatch, proposal_id, send=send)
        except BaseException as error:
            unknown = outcome_is_unknown(error)
            details = {}
            current_receipt = getattr(client, "last_runtime_receipt", None)
            if client is not None and current_receipt and current_receipt is not previous_receipt:
                try:
                    details = proposal_daemon_receipt(client)
                except BaseException as observation_error:
                    error.add_note(f"Could not read the failed native request receipt: {observation_error!r}")
                else:
                    details["runtime_request_id"] = details["request_id"]
            transport_id = getattr(error, "request_id", None)
            if transport_id is not None:
                details.setdefault("request_id", transport_id)
                details["transport_request_id"] = transport_id
            if getattr(error, "generation", None) is not None:
                details["transport_generation"] = error.generation
            outcomes.append({**details, "outcome": "unknown" if unknown else "failed",
                             "error_type": type(error).__name__, "error": str(error)})
            outcomes.extend({"outcome": "not_sent"} for _ in requests[len(outcomes):])
            return results, outcomes, error, producer_started_ns, time.monotonic_ns()
        if result is None:
            outcomes.append({"outcome": "not_sent"})
            continue
        results[request.alias] = result
        receipt = (
            result.requests[-1]
            if result.requests
            else {"request_id": proposal_id, "alias": request.alias, "seed": request.seed}
        )
        outcomes.append({**receipt, "runtime_request_id": receipt["request_id"], "outcome": "completed"})
    return results, outcomes, None, producer_started_ns, time.monotonic_ns()


@dataclass
class _Pending:
    path: Path
    receipt: dict
    parent: tuple
    scores: Any
    requests: tuple[FrozenCpuProposal | FrozenGenericProposal, ...]
    stop_sending: Event
    future: Future[tuple[dict[str, AliasProposal], list[dict], BaseException | None, int, int]]
    evaluator_windows: list[tuple[int, int, int]]
    discard_reason: str | None = None
    evaluator_windows_omitted: int = 0


class ProposalPrefetch:
    def __init__(self, publish):
        self.publish = publish
        self.executor = None
        self.pending = None
        self.journal = None

    def start(self, *, path, parent, scores, parent_receipt, step, requests, client=None, dispatch=None,
              dispatch_count=1, discard_reason=None):
        if self.pending is not None:
            raise RuntimeError("A speculative proposal batch is already outstanding")
        if not requests:
            return
        if self.journal is not None:
            # Durable mode must never silently drop journaling (terminal
            # fencing/stable IDs) for the whole batch just because one request
            # is a generic closure. Reject the unsupported mix instead.
            unsupported = [
                request.alias for request in requests
                if not isinstance(request, FrozenCpuProposal)
            ]
            if unsupported:
                raise ValueError(
                    "Durable proposal journaling does not support "
                    "FrozenGenericProposal requests: " + ", ".join(unsupported)
                )
            use_journal = True
            journal_path, request_ids = self.journal.plan(step, parent_receipt["parent_digest"], requests)
        else:
            use_journal = False
            journal_path = None
            request_ids = tuple(uuid.uuid4().hex for _ in requests)
        receipt = {
            **parent_receipt, "status": "pending", "trigger_step": step - 1, "step": step,
            "dispatch_count": dispatch_count,
            "requests": [{**request.receipt(proposal_id), "outcome": "pending"}
                         for request, proposal_id in zip(requests, request_ids, strict=True)],
        }
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trial-proposal-prefetch")
        self.publish(path, receipt)
        # Request profiling is process-local. Do not inherit scientific
        # allocation, mutation telemetry, or model startup contexts.
        stop_sending = Event()
        if discard_reason is not None:
            stop_sending.set()
        future = self.executor.submit(
            Context().run, _execute, client, dispatch, requests, request_ids, stop_sending,
            self.journal if use_journal else None, journal_path,
        )
        self.pending = _Pending(path, receipt, parent, scores, requests, stop_sending, future,
                                [], discard_reason)

    def checkpoint(self):
        if (pending := self.pending) is None:
            return None
        if not all(isinstance(request, FrozenCpuProposal) for request in pending.requests):
            return None
        return {
            "path": pending.path, "parent": pending.parent, "step": pending.receipt["step"],
            "dispatch_count": pending.receipt.get("dispatch_count", 1),
            "parent_receipt": {key: value for key, value in pending.receipt.items()
                               if key not in {"status", "trigger_step", "step", "requests"}},
            "requests": tuple(asdict(request) for request in pending.requests),
            "discard_reason": pending.discard_reason,
        }

    def restore(self, state, *, scores, client, dispatch, final=False):
        if state is None:
            return
        self.start(
            **{
                **state, "requests": tuple(FrozenCpuProposal(**request) for request in state["requests"]),
                "discard_reason": state["discard_reason"] or ("run_ended" if final else None),
            },
            scores=scores, client=client, dispatch=dispatch,
        )

    def discard(self, reason):
        if self.pending is not None and self.pending.discard_reason is None:
            self.pending.discard_reason = reason
            self.pending.stop_sending.set()

    def claim(self, *, step, parent, scores, requests):
        pending = self.pending
        if pending is None:
            return {}
        claim_started_ns = time.monotonic_ns()
        if step != pending.receipt["step"]:
            self.discard("step_changed")
        elif parent != pending.parent:
            self.discard("parent_changed")
        elif scores is not pending.scores:
            self.discard("evidence_changed")
        elif requests != pending.requests:
            self.discard("input_changed")
        return self._settle(claim_started_ns=claim_started_ns)

    def record_evaluator_window(self, step, started_ns, finished_ns):
        if self.pending is not None:
            if len(self.pending.evaluator_windows) < 128:
                self.pending.evaluator_windows.append((int(step), int(started_ns), int(finished_ns)))
            else:
                self.pending.evaluator_windows_omitted += 1

    def require_verified(self):
        """Surface known detached failures without waiting for unfinished supply.

        Ready siblings do not depend on the next refill. Unknown/failed work
        is fenced when observed, at claim, or during the owner's final drain.
        """
        pending = self.pending
        if pending is not None and pending.future.done() and pending.future.result()[2] is not None:
            self._settle()

    def _settle(self, *, claim_started_ns=None):
        pending = self.pending
        results, outcomes, error, producer_started_ns, producer_finished_ns = pending.future.result()
        self.pending = None
        reason = pending.discard_reason
        if error is not None:
            status = "unknown" if outcome_is_unknown(error) else "failed"
        else:
            status = "discarded" if reason is not None else "ready"
        terminal = {
            **pending.receipt, "status": status, "reason": reason,
            "requests": [{**planned, **actual} for planned, actual in
                         zip(pending.receipt["requests"], outcomes, strict=True)],
            "timing": {
                "producer_started_ns": producer_started_ns,
                "producer_finished_ns": producer_finished_ns,
                "producer_duration_ns": max(0, producer_finished_ns - producer_started_ns),
                "evaluator_windows": [
                    {"step": step, "started_ns": started, "finished_ns": finished}
                    for step, started, finished in pending.evaluator_windows
                ],
                "evaluator_overlap_sample_ns": sum(
                    max(0, min(producer_finished_ns, finished) - max(producer_started_ns, started))
                    for _, started, finished in pending.evaluator_windows
                ),
                "evaluator_windows_omitted": pending.evaluator_windows_omitted,
                "claim_wait_ns": (
                    max(0, producer_finished_ns - claim_started_ns)
                    if claim_started_ns is not None else 0
                ),
            },
        }
        try:
            self.publish(pending.path, terminal)
        except BaseException as publish_error:
            if error is None:
                raise
            error.add_note(f"Could not publish speculative proposal receipt: {publish_error!r}")
        if error is not None:
            error.add_note(f"Speculative proposal receipt: {pending.path}")
            raise error
        return {} if reason is not None else results

    def close(self, reason):
        first_error = None
        try:
            if self.pending is not None:
                self.discard(reason)
                self._settle()
        except BaseException as error:
            first_error = error
            raise
        finally:
            if self.executor is not None:
                try:
                    self.executor.shutdown(wait=True)
                except BaseException as shutdown_error:
                    if first_error is None:
                        raise
                    first_error.add_note(f"Could not join the proposal worker: {shutdown_error!r}")
                else:
                    self.executor = None

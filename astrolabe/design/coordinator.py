"""One search coordinator; scientific composition lives in Trial and policy.

Policy transitions are deterministic and checkpointed before work is dispatched
and after outcomes are delivered. Completed work is recovered independently of
the policy checkpoint, closing the result-before-tell crash window.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import json
from pathlib import Path

from astrolabe.runtime.model_execution import model_run_scope

from .runtime import (
    BudgetExhausted,
    ContractConflict,
    OutcomeUnknown,
    RecoveryDataUnavailable,
    _restore_rng_snapshot,
    _rng_snapshot,
)
from .store import BlobUnavailable, JSONCodec, design_codec
from .types import (
    Blob,
    History,
    Key,
    RunManifest,
    RunResult,
    TrialOutcome,
    key_for,
    make_candidate,
)

_HISTORY_NODE_SCHEMA = "astrolabe.design.history-node/v1"


class _HistoryNodeCodec:
    """Versioned history-node codec that exposes its real blob references.

    Legacy nodes were stored with the generic JSON codec, whose ``references``
    is empty, so a copied checkpoint could silently omit the ancestor chain and
    its outcomes. Encoding the same payload under this identity lets a
    ``DataStore.import_references`` closure follow ``parent`` and ``outcomes``
    while decoding legacy JSON nodes stays supported by codec selection.
    """

    identity = _HISTORY_NODE_SCHEMA

    def __init__(self) -> None:
        self._json = JSONCodec()

    def encode(self, value):
        return self._json.encode(value)

    def decode(self, data):
        return self._json.decode(data)

    def references(self, value):
        if not isinstance(value, dict):
            raise TypeError("history node must be a dictionary")
        references = []
        parent = value.get("parent")
        if parent is not None:
            references.append(_history_node_blob(parent))
        outcomes = value.get("outcomes")
        if not isinstance(outcomes, list):
            raise TypeError("history node outcomes must be a list")
        references.extend(_history_node_blob(item) for item in outcomes)
        return tuple(references)

    def persistence_references(self, value):
        # The coordinator persists each node's outcomes and parent in the step
        # that created them. Walking the whole chain on every checkpoint would
        # make durable persistence quadratic; import_references still follows
        # ``references`` to copy the complete closure.
        return ()

    def compatibility_key(self):
        return (type(self).__name__, self.identity)


def _history_node_blob(record) -> Blob:
    if not isinstance(record, dict):
        raise TypeError("history node reference must be a dictionary")
    return Blob(Key(record["identity"]), record["codec"])


history_node_codec = _HistoryNodeCodec()


def _history_node_decoder(reference: Blob):
    # Legacy checkpoints stored these nodes under the generic JSON codec.
    return history_node_codec if reference.codec == _HISTORY_NODE_SCHEMA else None


def drive(policy, trial, state, *, transition=None):
    """The sole control loop for typed scientific and collection compositions.

    Policies own decisions; trials execute one bounded request. A request may
    issue isolated jobs and collect an explicit window, but never contains a
    second search loop. Domain owners declare their concrete request/result
    types, rather than passing an untyped universal command dictionary.
    """
    def change(function, *args):
        if transition is not None:
            return transition(function, *args)
        before = _rng_snapshot()
        try:
            result = function(*args)
        except BaseException:
            if _rng_snapshot() != before:
                _restore_rng_snapshot(before)
            raise
        if _rng_snapshot() != before:
            _restore_rng_snapshot(before)
            raise ValueError("Control policy transitions must be pure; stochastic work belongs to the trial")
        return result

    while not change(policy.finished, state):
        request = change(policy.ask, state)
        if not isinstance(request, policy.request_type):
            raise TypeError("Control policy returned an undeclared request type")
        admit = getattr(policy, "admit", None)
        if admit is not None:
            state = change(admit, state, request)
        checkpoint = getattr(trial, "checkpoint", None)
        if checkpoint is not None:
            checkpoint(state, request=request)
        result = trial.perform(request)
        if not isinstance(result, policy.result_type):
            raise TypeError("Control trial returned an undeclared result type")
        state = change(policy.tell, state, result)
        if checkpoint is not None:
            checkpoint(state, request=None)
    return change(policy.selected, state)


@dataclass(frozen=True)
class _MolecularBatch:
    checkpoint: dict


@dataclass(frozen=True)
class _MolecularOutcomes:
    outcomes: tuple[TrialOutcome, ...]
    outcome_blobs: tuple[Blob, ...] = ()


def _transition(runtime, function, *arguments):
    before = _rng_snapshot()
    try:
        value = function(*arguments)
    except BaseException:
        if _rng_snapshot() != before:
            _restore_rng_snapshot(before)
        raise
    if _rng_snapshot() != before:
        _restore_rng_snapshot(before)
        raise ValueError("SearchPolicy transitions must be pure; put stochastic decisions in a named operation")
    return value


def _next_history_revision(prev_revision: Key, outcome_blobs: tuple[Blob, ...]) -> Key:
    revision = prev_revision
    for blob in outcome_blobs:
        revision = key_for(("history/v2", revision, blob))
    return revision


def _make_history_node(
    runtime,
    prev_node: Blob | None,
    revision: Key,
    count: int,
    outcome_blobs: tuple[Blob, ...],
    *,
    legacy_revision: Key | None = None,
) -> Blob:
    payload = {
        "schema": _HISTORY_NODE_SCHEMA,
        "revision": revision.digest,
        "count": count,
        "parent": (
            None
            if prev_node is None
            else {"identity": prev_node.identity.digest, "codec": prev_node.codec}
        ),
        "outcomes": [
            {"identity": blob.identity.digest, "codec": blob.codec}
            for blob in outcome_blobs
        ],
    }
    if legacy_revision is not None:
        payload["legacy_revision"] = legacy_revision.digest
    return runtime.data.put(payload, history_node_codec)


def _pack_checkpoint(current: dict) -> dict:
    history = current["history"]
    return {
        "state": current["state"],
        "history_revision": history.revision,
        "history_count": len(history.records),
        "history_node": current["history_node"],
        "pending": current["pending"],
        "finished": current["finished"],
        "rng": current["rng"],
    }


def _unpack_checkpoint(runtime, raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ContractConflict("Run checkpoint must be a dictionary")
    if "history_node" in raw:
        expected_revision = raw["history_revision"]
        expected_count = raw["history_count"]
        head = raw["history_node"]
        if head is None:
            revision = key_for(())
            records: tuple[TrialOutcome, ...] = ()
        else:
            nodes: list[dict] = []
            cursor: Blob | None = head
            seen_nodes: set[Blob] = set()
            while cursor is not None:
                if cursor in seen_nodes:
                    raise ContractConflict("History checkpoint chain contains a cycle")
                seen_nodes.add(cursor)
                try:
                    node = runtime.data.get(
                        cursor, _history_node_decoder(cursor) or runtime._json,
                    )
                except (BlobUnavailable, FileNotFoundError) as error:
                    raise RecoveryDataUnavailable(
                        f"history node {cursor.identity.digest}", error
                    ) from error
                if not isinstance(node, dict) or node.get("schema") != _HISTORY_NODE_SCHEMA:
                    raise ContractConflict("Invalid history checkpoint node")
                if not isinstance(node.get("outcomes"), list):
                    raise ContractConflict("Invalid history checkpoint outcomes")
                nodes.append(node)
                parent = node.get("parent")
                cursor = (
                    None
                    if parent is None
                    else Blob(Key(parent["identity"]), parent["codec"])
                )
            records_list: list[TrialOutcome] = []
            revision = key_for(())
            for node in reversed(nodes):
                legacy_rev = node.get("legacy_revision")
                chunk_blobs = tuple(
                    Blob(Key(item["identity"]), item["codec"])
                    for item in node["outcomes"]
                )
                for blob in chunk_blobs:
                    try:
                        outcome = runtime.data.get(blob, design_codec)
                    except (BlobUnavailable, FileNotFoundError) as error:
                        raise RecoveryDataUnavailable(
                            f"history outcome {blob.identity.digest}", error
                        ) from error
                    if not isinstance(outcome, TrialOutcome):
                        raise ContractConflict("History checkpoint outcome has wrong type")
                    records_list.append(outcome)
                if legacy_rev is not None:
                    revision = Key(legacy_rev)
                else:
                    revision = _next_history_revision(revision, chunk_blobs)
            records = tuple(records_list)
        if len(records) != expected_count or revision != expected_revision:
            raise ContractConflict("Recovered history does not match checkpoint revision or count")
        return {
            "state": raw["state"],
            "history": History(revision, records),
            "history_node": head,
            "pending": raw["pending"],
            "finished": raw["finished"],
            "rng": raw["rng"],
        }
    if "history" in raw and isinstance(raw["history"], History):
        legacy_history = raw["history"]
        history_node = None
        if legacy_history.records:
            outcome_blobs = tuple(
                runtime.data.put(record, design_codec)
                for record in legacy_history.records
            )
            history_node = _make_history_node(
                runtime,
                None,
                legacy_history.revision,
                len(legacy_history.records),
                outcome_blobs,
                legacy_revision=legacy_history.revision,
            )
            if runtime.root is not None:
                runtime._durable(*outcome_blobs, history_node)
        return {
            "state": raw["state"],
            "history": legacy_history,
            "history_node": history_node,
            "pending": raw["pending"],
            "finished": raw["finished"],
            "rng": raw["rng"],
        }
    raise ContractConflict("Run checkpoint is missing history state")


def _implementation(owner):
    identity = getattr(owner, "identity", None)
    if identity is not None:
        return identity
    try:
        source = inspect.getsource(type(owner))
    except (OSError, TypeError):
        raise ValueError("A custom Trial/SearchPolicy must declare a stable identity") from None
    # Instance options cannot be inferred from mutable closures or __dict__.
    if vars(owner):
        raise ValueError("A configured Trial/SearchPolicy must declare a stable identity")
    return key_for((type(owner).__module__, source))


def _validate_scored(scored, system, baseline, runtime):
    if make_candidate(system, scored.candidate.assignments) != scored.candidate:
        raise ValueError("Candidate identity does not match its complete assignments")
    system.edit(baseline, scored.candidate.assignments, data=runtime.data)
    if scored.evidence.evaluated_candidate != scored.candidate.identity:
        raise ValueError("Evidence belongs to another candidate")
    if scored.assessment.evidence != scored.evidence.identity:
        raise ValueError("Assessment belongs to another evidence record")
    if any(a.candidate != scored.candidate.identity for a in scored.evidence.artifacts):
        raise ValueError("Current evidence contains another candidate's artifact")


def _verified_attempts(runtime, work_id):
    attempts = runtime.attempts(work_id)
    for attempt in attempts:
        if attempt.status in ("unknown", "issued"):
            raise OutcomeUnknown(attempt.identity)
    return tuple(attempt.identity for attempt in attempts)


def run(system, initial, trial, policy, runtime, *, capacity=1):
    """Run a composition and release only the model owners created by it."""
    with model_run_scope():
        return _run(system, initial, trial, policy, runtime, capacity=capacity)


def _run(system, initial, trial, policy, runtime, *, capacity):
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if initial.system != system.identity:
        raise ValueError("Initial candidate belongs to another System")
    if make_candidate(system, initial.assignments) != initial:
        raise ValueError("Initial candidate identity does not match its assignments")
    system.edit(initial, initial.assignments, data=runtime.data)
    # No operation/model construction occurs before this cold preflight.
    preflight = runtime.preflight(trial.requirements)
    runtime.data.register(policy.codec)
    contract = key_for((system, initial, _implementation(trial), _implementation(policy),
                        policy.codec.identity, preflight, capacity))
    prior = runtime.load("run/contract")
    if prior is not None and prior != contract:
        raise ContractConflict("System, initial candidate, Trial or SearchPolicy changed on resume")
    runtime.save("run/contract", contract)
    bootstrap = getattr(trial, "bootstrap", None)
    if bootstrap is not None:
        empty = History(key_for(()), ())
        with runtime.bind("bootstrap", empty, entry=(system, initial, contract)):
            bootstrap(runtime)
            _verified_attempts(runtime, "bootstrap")
    raw_checkpoint = runtime.load("run/state")
    last_checkpoint_ref: Blob | None = None
    if raw_checkpoint is None:
        empty = History(key_for(()), ())
        root = runtime._load_completion("run/root")
        if root is None:
            with runtime.bind("root", empty, entry=(system, initial, contract)):
                root = trial.root(initial, runtime)
                if root.candidate.identity != initial.identity:
                    raise ValueError("Trial.root changed its input candidate")
                _validate_scored(root, system, initial, runtime)
                _verified_attempts(runtime, "root")
                runtime._save_completion("run/root", root)
        state = _transition(runtime, policy.start, (root,))
        checkpoint = dict(
            state=runtime.data.put(state, policy.codec),
            history=empty,
            history_node=None,
            pending=(),
            finished=False,
            rng=runtime._capture_rng(),
        )
        last_checkpoint_ref = runtime.save("run/state", _pack_checkpoint(checkpoint))
    else:
        checkpoint = _unpack_checkpoint(runtime, raw_checkpoint)
        record = runtime._read("checkpoint", "run/state")
        if record is not None:
            last_checkpoint_ref = Blob(Key(record["identity"]), record["codec"])
    runtime._restore_rng(checkpoint["rng"])
    delivered_works = {record.work for record in checkpoint["history"].records}
    cached_state_ref = None
    cached_state_value = None

    def _get_state(state_ref):
        nonlocal cached_state_ref, cached_state_value
        if state_ref == cached_state_ref and cached_state_value is not None:
            return cached_state_value
        value = runtime.data.get(state_ref, policy.codec)
        cached_state_ref = state_ref
        cached_state_value = value
        return value

    class MolecularSteps:
        request_type = _MolecularBatch
        result_type = _MolecularOutcomes

        def finished(self, current):
            if current["finished"]:
                return True
            state = _get_state(current["state"])
            return policy.finished(state)

        def ask(self, current):
            state = _get_state(current["state"])
            history = current["history"]
            pending = current["pending"]
            if not pending:
                pending = tuple(policy.ask(state, history, capacity))
                if not pending:
                    raise RuntimeError("SearchPolicy neither finished nor produced work")
                if len({work.identity for work in pending}) != len(pending):
                    raise ValueError("SearchPolicy produced duplicate work IDs")
                if any(work.identity in delivered_works for work in pending):
                    raise ContractConflict("SearchPolicy reissued already delivered work")
                if runtime.data.put(state, policy.codec) != current["state"]:
                    raise ValueError("SearchPolicy.ask mutated its checkpoint")
            return _MolecularBatch(dict(current, pending=pending))

        def admit(self, current, batch):
            return batch.checkpoint

        def perform(self, batch):
            current = batch.checkpoint
            pending, history = current["pending"], current["history"]
            outcomes = []
            outcome_blobs = []
            for work in pending:
                loaded = runtime._load_completion_with_ref(f"outcome/{work.identity}")
                if loaded is not None:
                    outcome, outcome_blob = loaded
                else:
                    with runtime.bind(work.identity, history, entry=work):
                        try:
                            outcome = trial.perform(work, runtime)
                        except (OutcomeUnknown, ContractConflict, KeyboardInterrupt, SystemExit):
                            raise
                        except BudgetExhausted:
                            outcome = TrialOutcome(work.identity, "refused", (), (), ())
                        except Exception:
                            if getattr(trial, "fail_fast", True):
                                raise
                            outcome = TrialOutcome(work.identity, "failed", (), (), ())
                        if outcome.work != work.identity:
                            raise ValueError("Trial returned another work's outcome")
                        if outcome.status == "unknown":
                            raise OutcomeUnknown(work.identity)
                        for child in outcome.children:
                            _validate_scored(child, system, initial, runtime)
                        if outcome.continuation is not None and not any(
                            child is outcome.continuation.successor for child in outcome.children
                        ):
                            _validate_scored(outcome.continuation.successor, system, initial, runtime)
                        outcome = replace(outcome, attempts=_verified_attempts(runtime, work.identity))
                        outcome_blob = runtime._save_completion(f"outcome/{work.identity}", outcome)
                        if outcome_blob is None:
                            outcome_blob = runtime.data.put(outcome, design_codec)
                outcomes.append(outcome)
                outcome_blobs.append(outcome_blob)
            return _MolecularOutcomes(tuple(outcomes), tuple(outcome_blobs))

        def tell(self, current, delivery):
            nonlocal cached_state_ref, cached_state_value
            state = _get_state(current["state"])
            state = policy.tell(state, delivery.outcomes)
            prev_history = current["history"]
            outcome_blobs = delivery.outcome_blobs or tuple(
                runtime.data.put(outcome, design_codec) for outcome in delivery.outcomes
            )
            revision = _next_history_revision(prev_history.revision, outcome_blobs)
            records = prev_history.records + delivery.outcomes
            history = History(revision, records)
            delivered_works.update(outcome.work for outcome in delivery.outcomes)
            history_node = _make_history_node(
                runtime,
                current["history_node"],
                revision,
                len(records),
                outcome_blobs,
            )
            state_ref = runtime.data.put(state, policy.codec)
            cached_state_ref = state_ref
            cached_state_value = state
            return dict(
                state=state_ref,
                history=history,
                history_node=history_node,
                pending=(),
                finished=policy.finished(state),
                rng=runtime._capture_rng(),
            )

        def checkpoint(self, current, *, request):
            nonlocal last_checkpoint_ref
            last_checkpoint_ref = runtime.save("run/state", _pack_checkpoint(current))

        def selected(self, current):
            return current

    steps = MolecularSteps()
    checkpoint = drive(
        steps,
        steps,
        checkpoint,
        transition=lambda fn, *args: _transition(runtime, fn, *args),
    )
    if not checkpoint["finished"]:
        checkpoint = dict(checkpoint, finished=True)
        last_checkpoint_ref = runtime.save("run/state", _pack_checkpoint(checkpoint))
    if last_checkpoint_ref is None:
        last_checkpoint_ref = runtime.data.put(_pack_checkpoint(checkpoint), design_codec)
    runtime.history = checkpoint["history"]
    selected = _transition(runtime, lambda: tuple(policy.selected(
        runtime.data.get(checkpoint["state"], policy.codec))))
    summary = runtime.root / "selected.json" if runtime.root else Path("<memory>")
    if runtime.root:
        # Compact projection. Natural metrics/arrays remain in typed evidence.
        rows = [{"candidate": item.candidate.identity.digest,
                 "objective": list(item.assessment.values),
                 "gates": dict(item.assessment.gates),
                 "evidence": item.evidence.identity.digest} for item in selected]
        temporary = summary.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(summary)
    manifest = RunManifest(contract, preflight.identity, policy.codec.identity,
        design_codec.identity, runtime.root / "journal.sqlite" if runtime.root else Path("<memory>"),
        last_checkpoint_ref, summary)
    runtime.save("run/manifest", manifest)
    return RunResult(selected, manifest)

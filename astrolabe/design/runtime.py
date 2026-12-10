"""Durable typed calls, with fenced uncertainty and explicit completed-call recovery.

Runtime is a scientific journal, not a device scheduler. An operation may use
the existing model owners/PipelineExecutor underneath its invocation boundary.
"""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
from concurrent.futures.process import BrokenProcessPool
from copy import deepcopy
from collections.abc import Iterable
import errno
import fcntl
import json
import os
from pathlib import Path
import random
import sqlite3
import stat
import sys
from threading import RLock

from astrolabe.profiling import profiled

from astrolabe.runtime import model_execution as _model_execution
from astrolabe.runtime.model_execution import capture_random_state, restore_random_state
from astrolabe.runtime.model_daemon import (
    DaemonChildExited,
    DaemonDisconnected,
    RequestOutcomeUnknown,
)
from . import checkpoint_blobs
from .operations import INVOKE
from .owner import SCIENTIFIC_OWNER
from .retention import PersistenceLayout, parse_retention_mode
from .store import ArrayCodec, BlobUnavailable, DataStore, JSONCodec, design_codec
from .types import (
    Attempt, Blob, CallKey, History, Key, Preflight, Reconciliation, RNGReceipt,
    key_for,
)

_SCIENTIFIC_OWNER = SCIENTIFIC_OWNER


class ContractConflict(ValueError):
    """A recorded call/work was reentered with a different scientific input."""


class RecoveryDataUnavailable(ContractConflict):
    """A committed boundary cannot be consumed without its original evidence."""

    def __init__(self, boundary: str, error: FileNotFoundError | BlobUnavailable, *,
                 attempt: str | None = None, result_missing: bool = False):
        self.boundary = boundary
        self.attempt = attempt
        self.result_missing = result_missing
        self.missing = error.path if isinstance(error, BlobUnavailable) else error.filename
        super().__init__(
            f"Recovery data is missing at {boundary}: {self.missing or error}. "
            "Automatic replay is blocked. Restore the missing original data from a verified "
            "backup and resume the same run. For a missing completed trajectory Evaluator "
            "result, ++recovery.reevaluate_missing=true explicitly permits one linked new "
            "attempt only when the evaluator declares deterministic_recovery; it does not "
            "recover the original response. Otherwise preserve this run and use a separate out_dir with "
            "recovery.resume=false, recording this boundary as its provenance."
        )


class OutcomeUnknown(RuntimeError):
    outcome_unknown = True

    def __init__(self, attempt: str):
        self.attempt = attempt
        super().__init__(f"Attempt {attempt} has no verified terminal outcome; automatic replay is blocked")


class RecordedFailure(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


class CallInProgress(RuntimeError):
    """This Runtime already owns a live invocation of the same slot."""


def exception_chain(error: BaseException):
    """Yield every explicit cause/context and ExceptionGroup member once."""
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(
            cause
            for cause in (getattr(current, "__cause__", None),
                          getattr(current, "__context__", None))
            if cause is not None
        )
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def outcome_is_unknown(error: BaseException) -> bool:
    uncertain_types = (
        OutcomeUnknown,
        RequestOutcomeUnknown,
        ContractConflict,
        BrokenProcessPool,
        DaemonDisconnected,
        DaemonChildExited,
        TimeoutError,
        ConnectionError,
        EOFError,
    )
    return any(
        isinstance(cause, uncertain_types)
        or bool(getattr(cause, "outcome_unknown", False))
        for cause in exception_chain(error)
    )


def _blob_record(blob):
    return {"identity": blob.identity.digest, "codec": blob.codec} if blob else None


def _blob(record):
    return Blob(Key(record["identity"]), record["codec"]) if record else None


def _extract_record_blobs(kind, value):
    if not isinstance(value, dict):
        return ()
    if kind == "checkpoint":
        ref = _blob(value)
        return (ref,) if ref is not None else ()
    if kind == "work":
        return tuple(
            ref for ref in (_blob(value.get("payload")), _blob(value.get("rng")))
            if ref is not None
        )
    if kind == "attempt":
        blobs = []
        for field in ("key", "request", "inputs", "before", "result", "rng"):
            ref = _blob(value.get(field))
            if ref is not None:
                blobs.append(ref)
        for item in value.get("references") or ():
            ref = _blob(item)
            if ref is not None:
                blobs.append(ref)
        return tuple(blobs)
    return ()


def _rng_snapshot():
    """Fast exact snapshot of active scientific RNG states without .tolist()."""
    py_state = random.getstate()
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        algorithm, keys, position, has_gauss, cached_gauss = numpy.random.get_state()
        np_state = (algorithm, keys.tobytes(), position, has_gauss, cached_gauss)
    else:
        np_state = None
    torch = sys.modules.get("torch")
    if torch is not None:
        torch_tensor = torch.get_rng_state()
        torch_bytes = (
            torch_tensor.numpy().tobytes()
            if numpy is not None
            else bytes(torch_tensor.tolist())
        )
        torch_seed = torch.initial_seed()
        if torch.cuda.is_initialized():
            cuda_tensors = torch.cuda.get_rng_state_all()
            cuda_state = (
                "live",
                tuple(
                    item.numpy().tobytes() if numpy is not None else bytes(item.tolist())
                    for item in cuda_tensors
                ),
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        else:
            pending = _model_execution._REMOTE_CUDA_STATE
            if pending is not None and pending["cpu_seed"] == torch_seed:
                if pending["states"] is not None:
                    cuda_state = (
                        "remote",
                        tuple(bytes(item) for item in pending["states"]),
                        pending["visible_devices"],
                    )
                else:
                    cuda_state = ("seed", pending["seed"])
            else:
                cuda_state = ("seed", torch_seed)
        torch_state = (torch_bytes, torch_seed, cuda_state)
    else:
        torch_state = None
    return (py_state, np_state, torch_state)


def _restore_rng_snapshot(snapshot) -> None:
    """Restore active scientific RNG states from a fast snapshot."""
    py_state, np_state, torch_state = snapshot
    state = {"python": py_state}
    if np_state is not None:
        import numpy as np
        algorithm, keys_bytes, position, has_gauss, cached_gauss = np_state
        state["numpy"] = [
            algorithm,
            np.frombuffer(keys_bytes, dtype=np.uint32).tolist(),
            position,
            has_gauss,
            cached_gauss,
        ]
    if torch_state is not None:
        torch_bytes, torch_seed, cuda_state = torch_state
        state["torch"] = list(torch_bytes)
        state["torch_seed"] = torch_seed
        kind = cuda_state[0]
        if kind in ("live", "remote"):
            state["cuda"] = [list(item) for item in cuda_state[1]]
            state["cuda_visible_devices"] = cuda_state[2]
        else:
            state["cuda_seed"] = cuda_state[1]
    restore_random_state(state)


def _open_controlled_directory(root: Path, *, label: str) -> int:
    checkpoint_blobs.validate_runtime_root_ancestors(root)
    flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        return os.open(root, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"cannot open symlink {label}: {root}") from error
        if error.errno == errno.ENOTDIR:
            raise ValueError(f"{label} is not a directory: {root}") from error
        raise


def _check_not_symlink_sidecar(root_fd: int, root: Path, filename: str) -> None:
    try:
        st = os.lstat(filename, dir_fd=root_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(
            f"cannot use symlink or non-regular runtime journal sidecar: {root / filename}"
        )


class Runtime:
    def __init__(self, operations=(), *, root: Path | str | None = None,
                 data: DataStore | None = None, budgets=None,
                 scientific_contract: Key | None = None, on_checkpoint=None,
                 require_existing=False, retention: str = "normal"):
        self.retention_mode = parse_retention_mode(retention)
        self.root = Path(os.path.abspath(root)) if root is not None else None
        self.data = data if data is not None else DataStore(self.root / "data" if self.root else None)
        self.data.register(design_codec)
        self._json = JSONCodec()
        self.data.register(self._json)
        self.data.register(ArrayCodec())
        self.operations = {}
        for component in operations:
            alias = component.descriptor.alias
            if alias in self.operations:
                raise ValueError(f"Duplicate component alias {alias}")
            self.operations[alias] = component
            self.data.register(component.descriptor.request_codec)
            self.data.register(component.descriptor.result_codec)
            for codec in getattr(component, "reference_codecs", ()):
                self.data.register(codec)
        self.budgets = dict(budgets or {})
        if any(type(n) is not int or n < 0 for n in self.budgets.values()):
            raise ValueError("Operation budgets must be nonnegative integers")
        self.scientific_contract = scientific_contract or key_for((
            "astrolabe.design.runtime/v1", self.budgets,
            tuple((k, v.descriptor.identity) for k, v in sorted(self.operations.items()))))
        self.history = History(key_for(()), ())
        self._memory = {}
        self._connection = None
        self._journal_lock = RLock()
        self._active_slots = set()
        self._approved_failed_attempt = None
        self._lock_file = None
        self._root_identity: tuple[int, int] | None = None
        self._lock_identity: tuple[int, int] | None = None
        self._journal_identity: tuple[int, int] | None = None
        self._work = None
        self._preflight = None
        self._declared = frozenset()
        self._closed = False
        self.on_checkpoint = on_checkpoint
        self._attempts_by_work: dict[str, list[str]] = {}
        self._attempt_work_seen: dict[str, set[str]] = {}
        self._attempts_index_complete = True
        self._boundary_usage: dict[str, int] = {}
        self._slot_budget_charge: dict[str, tuple[str, int]] = {}
        self._slot_blobs: dict[tuple[str, str], tuple[Blob, ...]] = {}
        self._blob_refcounts: dict[Blob, int] = {}
        self._last_rng_snapshot = None
        self._last_rng_blob: Blob | None = None
        try:
            if self.root is not None:
                checkpoint_blobs.validate_runtime_root_ancestors(self.root)
                if self.data.root is not None:
                    checkpoint_blobs.validate_not_symlink(
                        self.data.root,
                        self.data._checkpoint_db,
                        controlled_root=self.root,
                    )
                self.root.mkdir(parents=True, exist_ok=True)
                root_fd = _open_controlled_directory(self.root, label="runtime root")
                try:
                    root_stat = os.fstat(root_fd)
                    self._root_identity = (root_stat.st_dev, root_stat.st_ino)
                    open_flags = (
                        os.O_CREAT
                        | os.O_RDWR
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_CLOEXEC", 0)
                    )
                    try:
                        lock_fd = os.open("owner.lock", open_flags, 0o600, dir_fd=root_fd)
                    except OSError as error:
                        if error.errno == errno.ELOOP:
                            raise ValueError(
                                f"cannot open symlink runtime owner lock: {self.root / 'owner.lock'}"
                            ) from error
                        raise
                    try:
                        lock_stat = os.fstat(lock_fd)
                        if not stat.S_ISREG(lock_stat.st_mode):
                            raise ValueError(
                                f"runtime owner lock is not a regular file: {self.root / 'owner.lock'}"
                            )
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BaseException:
                        os.close(lock_fd)
                        raise
                    self._lock_file = os.fdopen(lock_fd, "r+b")
                    self._lock_identity = (lock_stat.st_dev, lock_stat.st_ino)

                    for suffix in ("-journal", "-wal", "-shm"):
                        _check_not_symlink_sidecar(root_fd, self.root, "journal.sqlite" + suffix)
                    try:
                        journal_fd = os.open("journal.sqlite", open_flags, 0o600, dir_fd=root_fd)
                    except OSError as error:
                        if error.errno == errno.ELOOP:
                            raise ValueError(
                                f"cannot open symlink runtime journal: {self.root / 'journal.sqlite'}"
                            ) from error
                        raise
                    try:
                        journal_stat = os.fstat(journal_fd)
                        if not stat.S_ISREG(journal_stat.st_mode):
                            raise ValueError(
                                f"runtime journal is not a regular file: {self.root / 'journal.sqlite'}"
                            )
                        self._journal_identity = (journal_stat.st_dev, journal_stat.st_ino)
                    finally:
                        os.close(journal_fd)

                    self._verify_data_containment(root_fd)
                    self._connection = sqlite3.connect(
                        str(self.root / "journal.sqlite"), check_same_thread=False
                    )
                    post_stat = os.lstat("journal.sqlite", dir_fd=root_fd)
                    if (
                        stat.S_ISLNK(post_stat.st_mode)
                        or not stat.S_ISREG(post_stat.st_mode)
                        or (post_stat.st_dev, post_stat.st_ino) != self._journal_identity
                    ):
                        raise ValueError(
                            f"runtime journal identity changed while opening: {self.root / 'journal.sqlite'}"
                        )
                finally:
                    os.close(root_fd)
                self._connection.execute("PRAGMA synchronous=FULL")
                # Reuse the rollback journal's allocation instead of unlinking
                # and recreating it for every durable checkpoint. FULL still
                # syncs the commit (zeroed journal header); no shared-memory WAL.
                self._connection.execute("PRAGMA journal_mode=PERSIST")
                self._connection.execute("CREATE TABLE IF NOT EXISTS records (kind TEXT, name TEXT, value TEXT, PRIMARY KEY(kind,name))")
            existing = self._read("meta", "contract")
            if require_existing and existing is None:
                raise ContractConflict("No committed Runtime contract to resume")
            contract = {"revision": self.scientific_contract.digest,
                        "operations": {k: v.descriptor.identity.digest for k, v in self.operations.items()},
                        "budgets": self.budgets, "journal_version": 1}
            if existing is not None and existing != contract:
                raise ContractConflict("Runtime scientific contract, components or budgets changed on resume")
            if existing is not None:
                unverified = [
                    alias for alias, operation in self.operations.items()
                    if getattr(operation, "resume_assets_verified", True) is False
                ]
                if unverified:
                    raise ContractConflict(
                        "Cannot resume: selected native component assets cannot be "
                        f"content-verified: {sorted(unverified)!r}"
                    )
                self._bootstrap_attempt_indexes()
            if existing is None:
                self._write("meta", "contract", contract)
            self._write("meta", "retention", {"mode": self.retention_mode})
        except BaseException:
            self.close()
            raise

    def _verify_data_containment(self, root_fd: int) -> None:
        if self.root is None or self.data.root is None:
            return
        checkpoint_blobs.validate_not_symlink(
            self.data.root,
            self.data._checkpoint_db,
            controlled_root=self.root,
        )
        data_root = Path(os.path.abspath(self.data.root))
        try:
            rel = data_root.relative_to(self.root)
        except ValueError:
            return
        if len(rel.parts) == 1:
            parent_fd = _open_controlled_directory(data_root.parent, label="object store parent")
            try:
                parent_stat = os.fstat(parent_fd)
                if (parent_stat.st_dev, parent_stat.st_ino) != self._root_identity:
                    raise ValueError(
                        f"object store parent does not match controlled runtime root: {data_root.parent}"
                    )
            finally:
                os.close(parent_fd)
            for candidate_name in (rel.parts[0], f"{rel.parts[0]}.sqlite"):
                try:
                    entry_stat = os.lstat(candidate_name, dir_fd=root_fd)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(entry_stat.st_mode):
                    raise ValueError(
                        f"cannot use symlink object store inside runtime root: {self.root / candidate_name}"
                    )

    def _validate_storage_boundaries(self, *, verify_open_journal: bool = False) -> None:
        if self.root is not None:
            root_fd = _open_controlled_directory(self.root, label="runtime root")
            try:
                root_stat = os.fstat(root_fd)
                if (
                    self._root_identity is not None
                    and (root_stat.st_dev, root_stat.st_ino) != self._root_identity
                ):
                    raise ValueError(f"runtime root identity changed: {self.root}")
                if verify_open_journal:
                    if self._lock_file is not None:
                        lock_stat = os.lstat("owner.lock", dir_fd=root_fd)
                        if (
                            stat.S_ISLNK(lock_stat.st_mode)
                            or not stat.S_ISREG(lock_stat.st_mode)
                            or (lock_stat.st_dev, lock_stat.st_ino) != self._lock_identity
                        ):
                            raise ValueError(
                                f"runtime owner lock no longer belongs to controlled root: {self.root / 'owner.lock'}"
                            )
                    for suffix in ("-journal", "-wal", "-shm"):
                        _check_not_symlink_sidecar(root_fd, self.root, "journal.sqlite" + suffix)
                    journal_stat = os.lstat("journal.sqlite", dir_fd=root_fd)
                    if (
                        stat.S_ISLNK(journal_stat.st_mode)
                        or not stat.S_ISREG(journal_stat.st_mode)
                        or (
                            self._journal_identity is not None
                            and (journal_stat.st_dev, journal_stat.st_ino) != self._journal_identity
                        )
                    ):
                        raise ValueError(
                            f"cannot compact symlink or detached runtime journal: {self.root / 'journal.sqlite'}"
                        )
                self._verify_data_containment(root_fd)
            finally:
                os.close(root_fd)
        self.data._validate_compaction_target()

    def _is_memory_only(self) -> bool:
        return self._connection is None and self.data.root is None

    def _bootstrap_attempt_indexes(self) -> None:
        for slot, row in self._records("attempt").items():
            self._index_attempt_record(slot, row)

    def _index_attempt_record(self, slot: str, row: dict) -> None:
        boundary = row.get("boundary")
        charge = int(row.get("budget_charge", 1))
        previous_charge = self._slot_budget_charge.get(slot)
        if previous_charge is not None:
            prev_boundary, prev_amount = previous_charge
            self._boundary_usage[prev_boundary] = self._boundary_usage.get(prev_boundary, 0) - prev_amount
        if boundary is not None:
            self._slot_budget_charge[slot] = (boundary, charge)
            self._boundary_usage[boundary] = self._boundary_usage.get(boundary, 0) + charge
        work_id = row.get("work_id")
        if work_id is None and row.get("key") is not None:
            try:
                key_obj = self.data.get(_blob(row["key"]), design_codec)
            except (BlobUnavailable, FileNotFoundError, KeyError, TypeError, ValueError):
                self._attempts_index_complete = False
                return
            work_id = getattr(key_obj, "work_id", None)
            if work_id is None and isinstance(key_obj, dict):
                work_id = key_obj.get("work_id")
            if work_id is None:
                self._attempts_index_complete = False
                return
        if work_id is not None:
            seen = self._attempt_work_seen.setdefault(work_id, set())
            if slot not in seen:
                seen.add(slot)
                self._attempts_by_work.setdefault(work_id, []).append(slot)

    def _track_slot_blobs(
        self, slot_key: tuple[str, str], new_blobs: tuple[Blob, ...],
    ) -> list[Blob]:
        deduped = tuple(dict.fromkeys(new_blobs))
        for blob in deduped:
            self._blob_refcounts[blob] = self._blob_refcounts.get(blob, 0) + 1
        old_blobs = self._slot_blobs.get(slot_key, ())
        released: list[Blob] = []
        for blob in old_blobs:
            remaining = self._blob_refcounts.get(blob, 0) - 1
            if remaining <= 0:
                self._blob_refcounts.pop(blob, None)
                released.append(blob)
            else:
                self._blob_refcounts[blob] = remaining
        self._slot_blobs[slot_key] = deduped
        return released

    @profiled("runtime.read")
    def _read(self, kind, name):
        with self._journal_lock:
            return self._read_record(kind, name)

    def _read_record(self, kind, name):
        if self._connection is None:
            return deepcopy(self._memory.get((kind, name)))
        row = self._connection.execute("SELECT value FROM records WHERE kind=? AND name=?", (kind, name)).fetchone()
        return json.loads(row[0]) if row else None

    @profiled("runtime.write")
    def _write(self, kind, name, value):
        with self._journal_lock:
            return self._write_record(kind, name, value)

    def _write_record(self, kind, name, value):
        if self._closed:
            raise RuntimeError("Runtime is closed")
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if self._connection is None:
            self._memory[kind, name] = json.loads(payload)
        else:
            with self._connection:
                self._connection.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", (kind, name, payload))
        if kind == "attempt":
            self._index_attempt_record(name, value)
        if self._is_memory_only():
            return self._track_slot_blobs((kind, name), _extract_record_blobs(kind, value))
        return ()

    def _records(self, kind):
        with self._journal_lock:
            if self._connection is None:
                return {name: deepcopy(value) for (k, name), value in self._memory.items() if k == kind}
            return {name: json.loads(value) for name, value in
                    self._connection.execute("SELECT name,value FROM records WHERE kind=?", (kind,))}

    def _durable(self, *references):
        if self.root is not None:
            with self._journal_lock:
                self.data.persist(tuple(ref for ref in references if ref is not None))

    def _notify_checkpoint(self, name, reference) -> None:
        if self.on_checkpoint is not None:
            before = _rng_snapshot()
            try:
                self.on_checkpoint(name, reference)
                if _rng_snapshot() != before:
                    raise ValueError("Checkpoint reporting consumed scientific RNG")
            finally:
                if _rng_snapshot() != before:
                    _restore_rng_snapshot(before)

    @profiled("runtime.save")
    def save(self, name, value, codec=design_codec):
        with self._journal_lock:
            if self._closed:
                raise RuntimeError("Runtime is closed")
            reference = self.data.put(value, codec)
            self._durable(reference)
            # Never auto-release content here. A checkpoint name can be overwritten
            # while the previous blob is still live through another key, a nested
            # Artifact, a pending Work, or an external handle. Memory-only blobs are
            # therefore retained until the Runtime (and its DataStore) is closed.
            self._write("checkpoint", name, _blob_record(reference))
        self._notify_checkpoint(name, reference)
        return reference

    def load(self, name, codec=design_codec):
        record = self._read("checkpoint", name)
        try:
            return self.data.get(_blob(record), codec) if record else None
        except (BlobUnavailable, FileNotFoundError) as error:
            raise RecoveryDataUnavailable(f"checkpoint {name}", error) from error

    _RECOVERY_RESULT_CODECS = frozenset({
        "astrolabe.design.native_support.ModelReady/v1",
    })

    def _attempt_requires_result_for_recovery(self, record: dict) -> bool:
        if record.get("status") != "completed":
            return False
        result_record = record.get("result")
        if not (
            isinstance(result_record, dict)
            and "identity" in result_record
            and "codec" in result_record
        ):
            return False
        if result_record.get("codec") in self._RECOVERY_RESULT_CODECS:
            return True
        operation = self.operations.get(record.get("component"))
        return (
            operation is not None
            and getattr(operation, "on_result", None) is not None
            and not getattr(operation, "paid_boundary", "")
        )

    @staticmethod
    def _pruned_attempt_slots(
        attempts: dict[str, dict], selected: set[str] | None, closure: set[Blob],
    ) -> list[str]:
        if selected is None:
            return []
        pruned: list[str] = []
        for slot, record in attempts.items():
            if record.get("status") not in ("completed", "failed"):
                continue
            result_record = record.get("result")
            if (
                isinstance(result_record, dict)
                and "identity" in result_record
                and "codec" in result_record
                and _blob(result_record) not in closure
            ):
                pruned.append(slot)
        return sorted(pruned)

    def compact_storage(
        self, *, keep_checkpoints: Iterable[str] | None = None,
        extra_blobs: Iterable[Blob] = (),
    ) -> dict[str, int]:
        """Collect storage while preserving frontier, work and uncertain calls.

        Retention metadata is operational and never changes the scientific
        contract. Explicit checkpoint selection permits removal of terminal
        request/result history; RNG receipts, CallKey metadata, recovery-required
        initialization results, and all non-terminal references remain
        authoritative regardless of that selection.
        """
        with self._journal_lock:
            if self._closed:
                raise RuntimeError("Runtime is closed")
            if self._active_slots or self._work is not None:
                raise RuntimeError(
                    "Cannot compact storage while runtime calls or writes are active"
                )
            self._validate_storage_boundaries(verify_open_journal=True)
            selected = None if keep_checkpoints is None else set(keep_checkpoints)
            checkpoints = self._records("checkpoint")
            attempts = self._records("attempt")
            removed_names = [name for name in checkpoints
                             if selected is not None and name not in selected]
            keep_blobs = list(extra_blobs)
            if self.root is not None:
                layout = PersistenceLayout.for_output(self.root.parent)
                # Historical isolated-worker receipts refer to this framework
                # store, not the transient score exchange used by normal runs.
                if self.root == layout.framework_root and self.data.root == layout.checkpoint_data_root:
                    try:
                        layout.worker_root.lstat()
                    except FileNotFoundError:
                        pass
                    else:
                        from .refinement_worker import delivered_root_raw_receipt_blobs
                        keep_blobs.extend(delivered_root_raw_receipt_blobs(layout.worker_root))

            def collect_records(value):
                if isinstance(value, dict):
                    if "identity" in value and "codec" in value:
                        keep_blobs.append(_blob(value))
                    else:
                        for child in value.values():
                            collect_records(child)
                elif isinstance(value, (tuple, list)):
                    for child in value:
                        collect_records(child)

            for name, record in checkpoints.items():
                if selected is None or name in selected:
                    collect_records(record)
            for record in self._records("work").values():
                collect_records(record.get("payload"))
                # bind() restores this entry RNG independently of its payload.
                collect_records(record.get("rng"))
            for record in attempts.values():
                if (selected is None or record.get("status") not in ("completed", "failed")
                        or (record.get("native_issue") and record.get("terminal_evidence"))
                        or (record.get("recovery") or {}).get("policy") == "recovery.retry_failed_attempt"):
                    collect_records(record)
                else:
                    collect_records(record.get("before"))
                    collect_records(record.get("rng"))
                    collect_records(record.get("native_issue"))
                    collect_records(record.get("terminal_evidence"))
                    key_record = record.get("key")
                    if (
                        isinstance(key_record, dict)
                        and "identity" in key_record
                        and "codec" in key_record
                    ):
                        key_blob = _blob(key_record)
                        try:
                            key_value = self.data.get(key_blob, design_codec)
                        except (BlobUnavailable, FileNotFoundError, KeyError, TypeError, ValueError):
                            key_value = None
                        if isinstance(key_value, CallKey):
                            keep_blobs.append(key_blob)
                    if self._attempt_requires_result_for_recovery(record):
                        collect_records(record.get("result"))

            # Validate compaction target and reference closure BEFORE mutating
            # either store; then commit journal.sqlite FIRST so data.sqlite/file
            # pruning never deletes blobs still referenced by a committed journal.
            self._validate_storage_boundaries(verify_open_journal=True)
            closure = self.data.collect_closure(tuple(keep_blobs))
            pruned_slots = self._pruned_attempt_slots(attempts, selected, closure)

            if self._connection is None:
                for name in removed_names:
                    del self._memory["checkpoint", name]
                for slot in pruned_slots:
                    self._memory["attempt_pruned", slot] = {"pruned": True}
                stats = self.data._compact_closure(closure)
            else:
                with self._connection:
                    if removed_names:
                        self._connection.executemany(
                            "DELETE FROM records WHERE kind='checkpoint' AND name=?",
                            ((name,) for name in removed_names),
                        )
                    if pruned_slots:
                        self._connection.executemany(
                            "INSERT OR REPLACE INTO records (kind, name, value) "
                            "VALUES ('attempt_pruned', ?, ?)",
                            ((slot, '{"pruned":true}') for slot in pruned_slots),
                        )
                if removed_names:
                    self._connection.execute("VACUUM")
                stats = self.data._compact_closure(closure)
            return stats

    def _capture_rng(self):
        snapshot = _rng_snapshot()
        cached = self._last_rng_blob
        if (
            cached is not None
            and snapshot == self._last_rng_snapshot
            and (
                cached in self.data._memory
                or (self.data.root is not None and cached in self.data._persisted)
            )
        ):
            return cached
        blob = self.data.put(capture_random_state(), design_codec)
        self._last_rng_snapshot = snapshot
        self._last_rng_blob = blob
        return blob

    def _apply_rng_state(self, state):
        """Restore an RNG state and invalidate the capture cache pair.

        The cached blob is only trustworthy when it was produced by
        ``_capture_rng`` for exactly the active state. A restored blob (which
        may be a partial legacy receipt) must never be paired with a full
        ``_rng_snapshot()`` of the process state.
        """
        restore_random_state(state)
        self._last_rng_snapshot = None
        self._last_rng_blob = None

    def _restore_rng(self, reference):
        self._apply_rng_state(self.data.get(reference, design_codec))

    def _terminal_rng(self, row):
        """A terminal result/failure is reusable only with its matching RNG."""
        if row.get("rng") is None or row.get("before") is None:
            raise ContractConflict("Terminal attempt is missing its RNG receipt")
        receipt = self.data.get(_blob(row["rng"]), design_codec)
        if (not isinstance(receipt, RNGReceipt) or receipt.before != _blob(row["before"])
                or receipt.protocol != self.scientific_contract):
            raise ContractConflict("Terminal RNG receipt does not match the issued attempt")
        self.data.get(receipt.before, design_codec)
        return self.data.get(receipt.after, design_codec)

    def _save_completion(self, name, value, codec=design_codec):
        with self._journal_lock:
            if self._closed:
                raise RuntimeError("Runtime is closed")
            result = self.data.put(value, codec)
            envelope = self.data.put({"result": result, "rng": self._capture_rng()}, design_codec)
            self._durable(envelope)
            self._write("checkpoint", name, _blob_record(envelope))
        self._notify_checkpoint(name, envelope)
        return result

    def _load_completion_with_ref(self, name, codec=design_codec):
        envelope = self.load(name)
        if envelope is None:
            return None
        try:
            self._restore_rng(envelope["rng"])
            result_ref = envelope["result"]
            return self.data.get(result_ref, codec), result_ref
        except (BlobUnavailable, FileNotFoundError) as error:
            raise RecoveryDataUnavailable(f"completion {name}", error) from error

    def _load_completion(self, name, codec=design_codec):
        loaded = self._load_completion_with_ref(name, codec)
        return None if loaded is None else loaded[0]

    def peek_completion(self, name, codec=design_codec):
        """Read a completed projection without changing the active RNG stream."""
        envelope = self.load(name)
        return None if envelope is None else self.data.get(envelope["result"], codec)

    def work_entry(self, work_id):
        from .types import Work
        saved = self._read("work", work_id)
        if saved is None:
            raise KeyError(work_id)
        _, entry = self.data.get(_blob(saved["payload"]), design_codec)
        if not isinstance(entry, Work):
            raise ValueError("The requested entry is not search Work")
        return entry

    def _deliver(self, operation, result):
        """Rebind owner metadata after decoding; no model work is allowed here."""
        callback = getattr(operation, "on_result", None)
        if callback is not None:
            before = _rng_snapshot()
            try:
                callback(result)
                if _rng_snapshot() != before:
                    raise ValueError("Result binding consumed RNG")
            except Exception as error:
                _restore_rng_snapshot(before)
                raise ContractConflict("Operation result metadata could not be rebound") from error
        return result

    def _validate_result(self, operation, prepared, result):
        """Check an owner's result against the issued inputs before accepting it."""
        validator = getattr(operation, "validate_result", None)
        if validator is not None:
            before = _rng_snapshot()
            try:
                validator(prepared, result)
                if _rng_snapshot() != before:
                    raise ValueError("Result validation consumed RNG")
            except Exception as error:
                _restore_rng_snapshot(before)
                raise ContractConflict("Operation result could not be verified against its issued inputs") from error

    def preflight(self, requirements):
        requirements = tuple(requirements)
        if self._preflight is not None:
            if self._preflight.requirements != requirements:
                raise ContractConflict("Trial requirements changed after preflight")
            return self._preflight
        for requirement in requirements:
            component = self.operations.get(requirement.component)
            available = component is not None and requirement.capability in component.descriptor.capabilities
            if not available and requirement.enforcement == "required":
                raise ValueError(f"Missing required capability: {requirement.component}: {requirement.capability}")
        self._declared = frozenset(r.component for r in requirements)
        self._preflight = Preflight(key_for((requirements, self.scientific_contract)),
                                    requirements, self.scientific_contract)
        return self._preflight

    @contextmanager
    def bind(self, work_id: str, history: History, *, entry=None):
        """Reenter deterministic Trial control flow from its immutable entry.

        Scientific globals/RNG currently have one explicit serial owner. Device
        execution can still pipeline *inside* an operation's existing owner.
        """
        if self._preflight is None:
            raise RuntimeError("Preflight is required before work entry")
        if self._work is not None:
            raise RuntimeError("Nested work binding is not supported")
        with _SCIENTIFIC_OWNER:
            with self._journal_lock:
                if self._closed:
                    raise RuntimeError("Runtime is closed")
                payload = self.data.put((history.revision, entry), design_codec)
                entry_key = key_for(("work-entry/v2", work_id, payload))
                saved = self._read("work", work_id)
                if saved is None:
                    state = self._capture_rng()
                    self._durable(state, payload)
                    saved = {"entry": entry_key.digest, "payload": _blob_record(payload),
                             "rng": _blob_record(state)}
                    self._write("work", work_id, saved)
                elif saved["entry"] != entry_key.digest:
                    # Legacy v1 bind() hashed the full History object, not its
                    # revision alone. Accept that exact receipt so an interrupted
                    # v1 work entry keeps its original RNG and attempt ordering.
                    if saved["entry"] != key_for((work_id, history, entry)).digest:
                        raise ContractConflict(f"Work {work_id!r} entry changed")
                    self._restore_rng(_blob(saved["rng"]))
                else:
                    self._restore_rng(_blob(saved["rng"]))
                previous = self.history
                self.history, self._work = history, work_id
            try:
                yield self
            finally:
                with self._journal_lock:
                    self.history, self._work = previous, None

    def call(self, named_round, operation, request, *, work_id=None, issue_scope=None):
        from .continuation import complete
        return complete(self.call_continuation(named_round, operation, request, work_id=work_id,
                                              _issue_scope=issue_scope))

    def approve_failed_retry(self, attempt, operation):
        """Authorize one successor of a specific owner-verified original failure."""
        row = self._read("attempt", attempt)
        if (not row or row["component"] != operation.descriptor.alias or row.get("recovery")
                or operation is not self.operations.get(row["component"])):
            raise ContractConflict("Retry requires the original attempt of the selected operation")
        if row["status"] in ("unknown", "issued"):
            self.reconcile(attempt)
            row = self._read("attempt", attempt)
        if row["status"] != "failed" or not row.get("terminal_evidence"):
            raise ContractConflict(f"Attempt {attempt} has no owner-verified retryable failure")
        proof = self.data.get(_blob(row["terminal_evidence"]), self._json)
        if (proof.get("allows_explicit_retry") is not True or proof.get("attempt") != attempt
                or proof.get("binding") != row["binding"] or proof.get("rng") != row["rng"]
                or not row.get("native_issue") or proof.get("native_issue") != row["native_issue"]):
            raise ContractConflict("Terminal evidence does not authorize this failed attempt")
        # Check the original bytes at open, before any preparation for the
        # replacement could repopulate a missing object with the same address.
        roots = [_blob(row[k]) for k in ("key", "request", "inputs", "before", "rng", "terminal_evidence")]
        roots.extend(_blob(item) for item in row["references"])
        roots.append(_blob(row["native_issue"]["input"]))
        self.data.collect_closure(tuple(roots))
        self._terminal_rng(row)
        self._approved_failed_attempt = attempt

    def _failed_successor(self, original, row, approved):
        child = key_for((original, "explicit-failed-retry/v1")).digest
        saved = self._read("attempt", child)
        recovery = {"policy": "recovery.retry_failed_attempt", "original_attempt": original,
                    "original_status": "failed", "new_attempt": child}
        if saved is None:
            if not approved:
                return original, row
            saved = {**row, "status": "reserved", "result": None, "rng": None,
                     "recovery": recovery, "budget_charge": 0}
            for field in ("native_issue", "terminal_evidence", "error"):
                saved.pop(field, None)
            self._write("attempt", child, saved)
        elif saved["binding"] != row["binding"] or saved.get("recovery") != recovery:
            raise ContractConflict("Linked retry differs from the authorized request")
        elif saved["status"] == "reserved" and not approved:
            raise ContractConflict(f"Reserved retry requires approval of original attempt {original}")
        return child, saved

    def recover_completed(self, named_round, operation, request, *, provenance):
        """One explicitly authorized replacement, using the existing call lifecycle."""
        from .continuation import complete
        return complete(self.call_continuation(
            named_round, operation, request, _recovery=provenance,
        ))

    def call_detached(self, named_round, operation, request, *, work_id, seed, dispatch=True):
        """Journal an explicitly seeded, single-writer transport from its worker thread.

        The operation owns its entire private RNG stream. The worker must
        settle before Runtime closes. A revoked call may inspect its existing
        status without sending.
        """
        from .continuation import complete
        if type(seed) is not int or seed < 0:
            raise ValueError("Detached transport requires a nonnegative explicit seed")
        return complete(self.call_continuation(
            named_round, operation, request, work_id=work_id,
            _detached={"transport_seed": seed}, _dispatch=dispatch,
        ))

    def call_continuation(self, named_round, operation, request, *, work_id=None,
                          _detached=None, _dispatch=True, _recovery=None, _issue_scope=None):
        """Same durable begin/finalize lifecycle, suspended only by its live owner."""
        if self._work is None and _detached is None:
            raise RuntimeError("Runtime.call requires a bound work entry")
        if not named_round or named_round.startswith("/") or ".." in named_round.split("/"):
            raise ValueError("Calls require a stable relative named_round")
        call_work_id = self._work if work_id is None else work_id
        if not isinstance(call_work_id, str) or not call_work_id:
            raise ValueError("Call work_id must be a non-empty string")
        if call_work_id.startswith("/") or ".." in call_work_id.split("/"):
            raise ValueError("Call work_id must be a stable relative identity")
        slot = key_for((call_work_id, named_round)).digest
        with self._claim_slot(slot, f"{call_work_id}/{named_round}"):
            return (yield from self._call_owned_slot(
                slot, call_work_id, named_round, operation, request, _detached, _dispatch,
                _recovery, _issue_scope,
            ))

    @contextmanager
    def _claim_slot(self, slot, label):
        with self._journal_lock:
            if self._closed:
                raise RuntimeError("Runtime is closed")
            if slot in self._active_slots:
                raise CallInProgress(f"Runtime call {label} is already active")
            self._active_slots.add(slot)
        try:
            yield
        finally:
            with self._journal_lock:
                self._active_slots.remove(slot)

    def _call_owned_slot(self, slot, call_work_id, named_round, operation, request,
                         _detached, _dispatch, recovery, issue_scope):
        descriptor = operation.descriptor
        registered = self.operations.get(descriptor.alias)
        if registered is not operation or descriptor.alias not in self._declared:
            raise ValueError(f"Undeclared operation {descriptor.alias!r}")
        def capture():
            return capture_random_state() if _detached is None else _detached

        def restore(state):
            if _detached is None:
                self._apply_rng_state(state)
            elif _detached != state:
                raise ContractConflict("Detached transport seed changed")

        if _detached is None:
            preparation_rng = _rng_snapshot()
            try:
                prepared = operation.prepare(request)
            except BaseException:
                if _rng_snapshot() != preparation_rng:
                    _restore_rng_snapshot(preparation_rng)
                raise
            if _rng_snapshot() != preparation_rng:
                _restore_rng_snapshot(preparation_rng)
                raise ValueError("Operation preparation consumed RNG; use a named scientific operation")
        else:
            preparation_rng = _detached
            try:
                prepared = operation.prepare(request)
            except BaseException:
                restore(preparation_rng)
                raise
            if prepared.paid_boundary in self.budgets:
                raise ValueError("Detached transport does not support a shared boundary budget")
            if capture() != preparation_rng:
                restore(preparation_rng)
                raise ValueError("Operation preparation consumed RNG; use a named scientific operation")
        for requirement in prepared.requirements:
            component = self.operations.get(requirement.component)
            if (requirement.component not in self._declared or component is None or
                    requirement.capability not in component.descriptor.capabilities):
                if requirement.enforcement == "required":
                    raise ValueError(f"Request requires undeclared/unsupported capability {requirement}")
        request_ref = self.data.put(prepared.request, descriptor.request_codec)
        if not isinstance(prepared.references, tuple) or any(
                not isinstance(reference, Blob) for reference in prepared.references):
            raise TypeError("Prepared references must be a tuple of immutable Blobs")
        key = CallKey(call_work_id, named_round, descriptor.identity, prepared.inputs.identity)
        previous = self._read("attempt", slot)
        binding = key_for((key, request_ref, prepared.paid_boundary, prepared.references)).digest
        if previous is not None and previous["binding"] != binding:
            raise ContractConflict(
                f"Inputs or component changed at {call_work_id}/{named_round}"
            )
        expected_rng = None
        if recovery is not None:
            if (previous is None or previous["status"] != "completed"
                    or recovery["original_attempt"] != slot):
                raise ContractConflict("Only a verified completed attempt permits explicit recovery")
            expected_rng = self._terminal_rng(previous)
            for reference in (request_ref, _blob(previous["key"]), _blob(previous["inputs"]),
                              *prepared.references):
                self.data.get(reference)
            recovery_slot = key_for((slot, "completed-result-recovery/v1")).digest
            replacement = self._read("attempt", recovery_slot)
            if replacement is None:
                replacement = dict(previous, status="reserved", result=None, rng=None,
                                   recovery=dict(recovery), budget_charge=0)
                self._write("attempt", recovery_slot, replacement)
            elif replacement["binding"] != binding or replacement["recovery"] != recovery:
                raise ContractConflict("Recovery attempt differs from its original request")
            slot, previous = recovery_slot, replacement
        if recovery is None and previous and previous["status"] == "failed" and previous.get("terminal_evidence"):
            approved = self._approved_failed_attempt == slot
            if approved and issue_scope is None:
                raise ContractConflict("This call cannot bind the approved native retry")
            slot, previous = self._failed_successor(slot, previous, approved)
        if previous is not None:
            if previous["status"] == "completed":
                try:
                    restore(self._terminal_rng(previous))
                except (BlobUnavailable, FileNotFoundError) as error:
                    raise RecoveryDataUnavailable(
                        f"attempt {slot} ({call_work_id}/{named_round})", error,
                    ) from error
                try:
                    result = self.data.get(_blob(previous["result"]), descriptor.result_codec)
                except (BlobUnavailable, FileNotFoundError) as error:
                    pruned = self._read("attempt_pruned", slot) is not None
                    detail = (
                        f"attempt {slot} ({call_work_id}/{named_round}) "
                        "(pruned by storage compaction)"
                        if pruned else f"attempt {slot} ({call_work_id}/{named_round})"
                    )
                    raise RecoveryDataUnavailable(
                        detail, error,
                        attempt=slot, result_missing=True,
                    ) from error
                self._validate_result(operation, prepared, result)
                return self._deliver(operation, result)
            if previous["status"] in ("issued", "unknown"):
                if previous["status"] == "issued":
                    previous["status"] = "unknown"
                    self._write("attempt", slot, previous)
                raise OutcomeUnknown(slot)
            if previous["status"] == "failed":
                restore(self._terminal_rng(previous))
                raise RecordedFailure(previous.get("error", f"Attempt {slot} failed"))
            if previous["status"] != "reserved":
                raise ContractConflict(f"Invalid recorded attempt status: {previous['status']!r}")
        if not _dispatch:
            return None
        if previous is None:
            boundary = prepared.paid_boundary
            with self._journal_lock:
                if boundary in self.budgets:
                    used = self._boundary_usage.get(boundary, 0)
                    if used >= self.budgets[boundary]:
                        raise BudgetExhausted(f"{boundary}: operation budget exhausted")
                before = self._capture_rng() if _detached is None else self.data.put(_detached, design_codec)
                key_ref = self.data.put(key, design_codec)
                inputs_ref = self.data.put(prepared.inputs, design_codec)
                self._durable(request_ref, key_ref, inputs_ref, before, *prepared.references)
                previous = dict(binding=binding, component=descriptor.alias, boundary=boundary,
                    work_id=call_work_id,
                    status="reserved", key=_blob_record(key_ref), request=_blob_record(request_ref),
                    references=[_blob_record(reference) for reference in prepared.references],
                    inputs=_blob_record(inputs_ref), before=_blob_record(before), result=None, rng=None)
                self._write("attempt", slot, previous)
        # A reserved-but-unissued call may resume; issued work never auto-replays.
        before = _blob(previous["before"])
        if not (
            _detached is None
            and before == self._last_rng_blob
            and _rng_snapshot() == self._last_rng_snapshot
        ):
            # The reserved receipt may be a partial legacy state. Clearing the
            # cache forces ``_capture_rng`` to serialize the active state rather
            # than reusing a blob that does not describe it.
            restore(self.data.get(before, design_codec))
        previous["status"] = "issued"
        self._write("attempt", slot, previous)
        returned = False
        try:
            scope = nullcontext() if issue_scope is None else issue_scope(self, slot, previous)
            with scope:
                continuation = getattr(operation, "invoke_continuation", None)
                if continuation is None:
                    result = operation.invoke(prepared)
                else:
                    result = yield from continuation(prepared)
            returned = True
            reference = self.data.put(result, descriptor.result_codec)
            self._validate_result(operation, prepared, result)
            if expected_rng is not None and capture() != expected_rng:
                raise ContractConflict("Recovery evaluation changed the original terminal RNG state")
            after = self._capture_rng() if _detached is None else self.data.put(_detached, design_codec)
            receipt_ref = self.data.put(RNGReceipt(before, after, self.scientific_contract), design_codec)
        except BaseException as error:
            try:
                chain_unknown = outcome_is_unknown(error)
                if returned or not isinstance(error, Exception) or chain_unknown:
                    # Lost/ambiguous and non-ordinary outcomes are never
                    # terminal evidence, even if a broad verifier says so.
                    terminal = False
                    unknown = True
                else:
                    verifier = getattr(operation, "failure_is_terminal", None)
                    try:
                        terminal = (not prepared.paid_boundary if verifier is None else
                                    verifier(error, paid_boundary=prepared.paid_boundary))
                    except Exception:
                        terminal = False
                    unknown = not terminal
                previous.update(status="unknown" if unknown else "failed",
                                error=f"{type(error).__name__}: {error}")
                after = self.data.put(capture(), design_codec)
                receipt_ref = self.data.put(RNGReceipt(before, after, self.scientific_contract), design_codec)
                with self._journal_lock:
                    if self._is_memory_only():
                        self._track_slot_blobs(("attempt-rng", slot), (before, after))
                    self._durable(receipt_ref)
                    previous["rng"] = _blob_record(receipt_ref)
                    self._write("attempt", slot, previous)
            except Exception as recording_error:
                # The durable issued record remains authoritative if terminal
                # recording itself fails. Never certify the request as failed.
                raise OutcomeUnknown(slot) from recording_error
            if unknown and issue_scope is not None and previous.get("native_issue") and not returned:
                # Only the native owner may turn an observed exception into
                # a verified failure. A missing/late proof stays fenced.
                if self._reconcile_owned(slot).status == "failed":
                    raise RecordedFailure(f"Verified native failure at attempt {slot}: {error}") from error
            if unknown and isinstance(error, Exception):
                raise OutcomeUnknown(slot) from error
            raise
        completed = dict(
            previous,
            status="completed",
            result=_blob_record(reference),
            rng=_blob_record(receipt_ref),
        )
        try:
            with self._journal_lock:
                if self._is_memory_only():
                    self._track_slot_blobs(("attempt-rng", slot), (before, after))
                self._durable(reference, receipt_ref)
                self._write("attempt", slot, completed)
            previous.update(completed)
        except Exception as commit_error:
            raise OutcomeUnknown(slot) from commit_error
        # The first consumer receives the same frozen content as a recovered
        # consumer, never an alias into a model/adapter's mutable result cache.
        return self._deliver(operation, self.data.get(reference, descriptor.result_codec))

    def attempts(self, work_id=None):
        if work_id is not None and self._attempts_index_complete:
            with self._journal_lock:
                slots = tuple(self._attempts_by_work.get(work_id, ()))
                rows = {}
                for slot in slots:
                    row = self._read_record("attempt", slot)
                    if row is not None:
                        rows[slot] = row
            return self._decode_attempts(self.data, rows, work_id)
        return self._decode_attempts(self.data, self._records("attempt"), work_id)

    @classmethod
    def inspect_attempts(cls, root, *, work_id=None):
        """Read committed attempts without resuming, restoring RNG or taking an owner lock."""
        root = Path(root).resolve(strict=True)
        data = DataStore(root / "data")
        data.register(design_codec)
        with closing(sqlite3.connect((root / "journal.sqlite").as_uri() + "?mode=ro", uri=True)) as journal:
            rows = {name: json.loads(value) for name, value in
                    journal.execute("SELECT name,value FROM records WHERE kind=?", ("attempt",))}
        return cls._decode_attempts(data, rows, work_id)

    @staticmethod
    def _decode_attempts(data, rows, work_id):
        results = []
        for identity, row in rows.items():
            key = data.get(_blob(row["key"]), design_codec)
            if work_id is None or key.work_id == work_id:
                results.append(Attempt(identity, key, "unknown" if row["status"] == "issued" else row["status"],
                                       _blob(row["result"]),
                                       data.get(_blob(row["rng"]), design_codec) if row["rng"] else None))
        # In-memory registration order depends on completion order, while the
        # SQLite journal reports ``(kind, name)`` order. Sort by slot identity so
        # a TrialOutcome's attempt tuple is identical after a crash recovery.
        results.sort(key=lambda attempt: attempt.identity)
        return tuple(results)

    @staticmethod
    def inspect_attempts(root: Path | str, work_id: str | None = None) -> tuple[Attempt, ...]:
        """Read persisted attempt receipts without opening an execution owner.

        Unlike ``attempts()``, this inspection reports the exact committed
        status. In particular, ``issued`` stays distinct from ``unknown``
        until a resumed call observes the missing terminal receipt.
        """
        root = Path(root).expanduser().resolve()
        journal = root / "journal.sqlite"
        if not journal.is_file():
            raise FileNotFoundError(f"No Runtime journal at {journal}")
        data = DataStore(root / "data")
        data.register(design_codec)
        data.register(ArrayCodec())
        attempts = []
        with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as connection:
            connection.execute("BEGIN")
            records = connection.execute(
                "SELECT name, value FROM records WHERE kind='attempt' ORDER BY name"
            ).fetchall()
            for identity, encoded in records:
                row = json.loads(encoded)
                key = data.get(_blob(row["key"]), design_codec)
                if work_id is not None and key.work_id != work_id:
                    continue
                status = row["status"]
                if status not in {"reserved", "issued", "unknown", "failed", "completed"}:
                    raise ContractConflict(f"Invalid recorded attempt status: {status!r}")
                attempts.append(Attempt(
                    identity, key, status, _blob(row["result"]),
                    data.get(_blob(row["rng"]), design_codec) if row["rng"] else None,
                ))
        return tuple(attempts)

    def reconcile(self, attempt):
        with self._claim_slot(attempt, attempt):
            return self._reconcile_owned(attempt)

    def _reconcile_owned(self, attempt):
        row = self._read("attempt", attempt)
        if row is None:
            raise KeyError(attempt)
        component = self.operations[row["component"]]
        resolver = getattr(component, "reconcile", None)
        if row["status"] in ("completed", "failed") and row.get("terminal_evidence"):
            reference = _blob(row["terminal_evidence"])
            proof = self.data.get(reference, self._json)
            if proof.get("binding") != row["binding"]:
                raise ContractConflict("Stored terminal proof differs from the issued request")
            return Reconciliation(attempt, row["status"], reference)
        if row["status"] not in ("issued", "unknown") or resolver is None:
            evidence = self.data.put({"attempt": attempt, "status": row["status"]}, self._json)
            status = row["status"] if row["status"] in ("completed", "failed") else "unknown"
            return Reconciliation(attempt, status, evidence)
        # Only the owning adapter can verify a native terminal receipt. Arbitrary
        # caller files or a transport timeout are not terminal evidence.
        terminal = resolver(attempt, dict(row), self.data)
        if (not isinstance(terminal, Reconciliation) or terminal.attempt != attempt
                or terminal.status not in ("completed", "failed", "unknown")):
            raise ValueError("Invalid reconciliation")
        proof = self.data.get(terminal.evidence, self._json)
        if not isinstance(proof, dict) or proof.get("binding") != row["binding"]:
            raise ContractConflict("Terminal evidence does not match the issued request")
        if terminal.status != "unknown":
            try:
                rng = _blob(proof["rng"])
            except (KeyError, TypeError) as error:
                raise ContractConflict("Terminal evidence has no RNG receipt") from error
            receipt = self.data.get(rng, design_codec)
            if (not isinstance(receipt, RNGReceipt) or receipt.before != _blob(row["before"])
                    or receipt.protocol != self.scientific_contract):
                raise ContractConflict("Terminal RNG receipt does not match the issued attempt")
            self.data.get(receipt.after, design_codec)
            result = _blob(proof.get("result"))
            if terminal.status == "completed":
                if result is None:
                    raise ContractConflict("Completed terminal evidence has no result")
                self.data.get(result, component.descriptor.result_codec)
            with self._journal_lock:
                self._durable(terminal.evidence, rng, result)
                if self._is_memory_only():
                    self._track_slot_blobs(("attempt-rng", attempt), (receipt.before, receipt.after))
                row.update(status=terminal.status, result=_blob_record(result), rng=_blob_record(rng),
                           error=proof.get("error"), terminal_evidence=_blob_record(terminal.evidence))
                self._write("attempt", attempt, row)
        return terminal

    def close(self):
        with self._journal_lock:
            # Releasing the filesystem lock early would let another Runtime
            # compact this store while the first owner can still publish.
            if self._active_slots or self._work is not None:
                raise RuntimeError("Cannot close Runtime while calls or writes are active")
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            if self._lock_file is not None:
                self._lock_file.close()
                self._lock_file = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

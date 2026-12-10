"""Run-local evaluator handles, independent of scientific checkpoints."""
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
import os
import socket
import sqlite3
import time
import uuid

from astrolabe.design.retention import PersistenceLayout

_ACTIVE = ContextVar("evaluator_attempt", default=None)


_ISSUE_RECORDER = ContextVar("native_issue_recorder", default=None)


@contextmanager
def bind_daemon_issue(recorder):
    """Observe the actual private transport identity before its first send."""
    token = _ISSUE_RECORDER.set(recorder)
    try:
        yield
    finally:
        _ISSUE_RECORDER.reset(token)


def _path(output):
    return PersistenceLayout.for_output(output).trajectory_root / "evaluators.sqlite"


def record(output, attempt, evaluation, stage, handle, status, *, pid=None, error=None):
    path = _path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    epoch = None
    if pid is not None:
        from .model_execution import _process_epoch
        epoch = _process_epoch(pid)
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS events (attempt TEXT, evaluation INTEGER, "
                   "stage TEXT, handle TEXT, status TEXT, host TEXT, pid INTEGER, "
                   "pid_epoch TEXT, allocation TEXT, time_ns INTEGER, error TEXT)")
        db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            attempt, evaluation, stage, handle, status, socket.gethostname(), pid,
            epoch, os.getenv("SLURM_JOB_ID"), time.time_ns(), error,
        ))


@contextmanager
def executing(output, attempt, evaluation, stage):
    token = _ACTIVE.set((output, attempt, evaluation))
    try:
        record(output, attempt, evaluation, stage, attempt, "running", pid=os.getpid())
        try:
            yield
        except BaseException as error:
            from astrolabe.design.runtime import outcome_is_unknown
            status = "unknown" if outcome_is_unknown(error) or not isinstance(error, Exception) else "failed"
            record(output, attempt, evaluation, stage, attempt, status,
                   pid=os.getpid(), error=repr(error))
            raise
        else:
            record(output, attempt, evaluation, stage, attempt, "completed", pid=os.getpid())
    finally:
        _ACTIVE.reset(token)


def local_evaluation(output, step):
    if output is None or _ACTIVE.get() is not None:
        return nullcontext()
    return executing(output, uuid.uuid4().hex, step, "local")


def model_event(event, pid, fields):
    active = _ACTIVE.get()
    if active is None:
        return
    status = {"request_started": "issued", "request_finished": "completed",
              "request_error": "failed"}.get(event)
    if status is None:
        return
    if fields.get("outcome_unknown"):
        status = "unknown"
    elif fields.get("ok") is False:
        status = "failed"
    record(*active, "model-client", fields["request_id"], status, pid=pid, error=fields.get("error_type"))


def worker_failure(output, attempt):
    """Only a committed worker terminal can resolve an ambiguous Future."""
    path = _path(output)
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT status,error FROM events WHERE attempt=? "
                         "AND stage IN ('combined','prediction','score') "
                         "ORDER BY rowid DESC LIMIT 1", (attempt,)).fetchone()
    return row[1] if row and row[0] == "failed" else None


def daemon_issued(socket_path, generation, request, pid, *, owner=None, body=None):
    """Map the actual wire request (not just the client call) before send."""
    recorder = _ISSUE_RECORDER.get()
    if recorder is not None and body is not None and body.get("operation") != "describe":
        recorder(owner, request, body)
        return True
    active = _ACTIVE.get()
    if active is None:
        return False
    output, attempt, _ = active
    # Paths are derived independently at both endpoints. A peer cannot direct
    # the server to open an arbitrary caller-supplied file.
    native = socket_path.with_name(socket_path.name + ".outcomes.sqlite")
    with closing(sqlite3.connect(_path(output), timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS daemon_handles (attempt TEXT, "
                   "request TEXT, generation TEXT, pid INTEGER, outcomes TEXT)")
        db.execute("INSERT INTO daemon_handles VALUES (?,?,?,?,?)",
                   (attempt, request, generation, pid, str(native)))
    return True


def read_daemon_terminal(path, generation, request, pid):
    """Read the server's committed outcome without opening or contacting a daemon."""
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT status,time_ns FROM outcomes WHERE generation=? "
                          "AND request=? AND pid=?", (generation, request, pid)).fetchone()


def daemon_terminal(socket_path, generation, request, status):
    path = socket_path.with_name(socket_path.name + ".outcomes.sqlite")
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS outcomes (generation TEXT, request TEXT, "
                   "status TEXT, pid INTEGER, time_ns INTEGER, PRIMARY KEY(generation,request))")
        db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?)",
                   (generation, request, status, os.getpid(), time.time_ns()))

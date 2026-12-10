"""Parent lifetime protection and centralized child process spawning."""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
import os
import signal
import subprocess
import time
from typing import Any

ManagedProcess = subprocess.Popen

__all__ = [
    "ManagedProcess",
    "live_process_group_members",
    "managed_process_scope",
    "owned_process_group",
    "protect_worker_lifetime",
    "spawn_managed_process",
    "terminate_process_tree",
]


def _read_proc_stat(pid: int) -> tuple[bytes, int, int] | None:
    """Return ``(state, pgrp, starttime)`` for ``pid`` from Linux ``/proc``, or ``None``."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as handle:
            raw = handle.read()
    except (FileNotFoundError, ProcessLookupError):
        return None
    parts = raw.rsplit(b")", 1)
    if len(parts) != 2:
        return None
    fields = parts[1].split()
    if len(fields) <= 19:
        return None
    try:
        return fields[0], int(fields[2]), int(fields[19])
    except ValueError:
        return None


def live_process_group_members(pgid: int) -> list[int] | None:
    """Return non-zombie Linux member PIDs for ``pgid``, or ``None`` if ``/proc`` is unavailable."""
    if not os.path.isdir("/proc"):
        return None
    members: list[int] = []
    try:
        entries = list(os.scandir("/proc"))
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        stat = _read_proc_stat(pid)
        if stat is None:
            continue
        state, proc_pgrp, _starttime = stat
        if proc_pgrp == pgid and state not in {b"Z", b"X"}:
            members.append(pid)
    return members


def owned_process_group(proc: Any) -> int | None:
    """Return the explicitly owned PGID recorded on ``proc``, if any."""
    if not getattr(proc, "_astrolabe_owns_process_group", False):
        return None
    pgid = getattr(proc, "_astrolabe_owned_pgid", None)
    return int(pgid) if pgid is not None else None


def protect_worker_lifetime():
    """Terminate a Linux child when its owner exits, including startup races."""
    import ctypes

    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot set worker parent-death signal")
    if os.getppid() != parent:
        os._exit(1)


def spawn_managed_process(
    argv: Sequence[str | os.PathLike[str]] | str,
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    stdin: Any = None,
    stdout: Any = None,
    stderr: Any = None,
    text: bool | None = None,
    encoding: str | None = None,
    errors: str | None = None,
    bufsize: int = -1,
    start_new_session: bool = False,
    close_fds: bool = True,
    **popen_kwargs: Any,
) -> ManagedProcess[Any]:
    """Spawn a child process via ``subprocess.Popen`` with exact semantics."""
    proc = subprocess.Popen(
        argv,
        bufsize=bufsize,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        close_fds=close_fds,
        cwd=cwd,
        env=env,
        encoding=encoding,
        errors=errors,
        text=text,
        start_new_session=start_new_session,
        **popen_kwargs,
    )
    owns_group = bool(start_new_session) or popen_kwargs.get("process_group") == 0
    owned_pgid = getattr(proc, "pid", None) if owns_group else None
    leader_stat = (
        _read_proc_stat(int(owned_pgid))
        if owns_group and owned_pgid is not None
        else None
    )
    leader_starttime = None if leader_stat is None else leader_stat[2]
    try:
        setattr(proc, "_astrolabe_owns_process_group", owns_group)
        setattr(proc, "_astrolabe_owned_pgid", owned_pgid)
        setattr(proc, "_astrolabe_leader_starttime", leader_starttime)
        setattr(proc, "_astrolabe_owned_pgid_gone", False)
    except (AttributeError, TypeError):
        pass
    return proc


def _resolve_target_pgid(
    proc: Any,
    *,
    process_group: bool,
    pgid: int | None,
) -> int | None:
    if pgid is None and not process_group:
        return None
    if not hasattr(os, "killpg"):
        return None
    current_pgrp = os.getpgrp()
    if pgid is not None:
        target = int(pgid)
        if target <= 0:
            raise ValueError(f"Invalid process group id: {pgid!r}")
        if target == current_pgrp:
            raise RuntimeError(
                "Refusing to signal the current process group during cleanup"
            )
        recorded = owned_process_group(proc)
        if getattr(proc, "_astrolabe_owns_process_group", None) is False or (
            recorded is not None and target != recorded
        ):
            raise RuntimeError("Explicit process group differs from managed ownership")
        return target

    owns_pg = getattr(proc, "_astrolabe_owns_process_group", None)
    recorded_pgid = getattr(proc, "_astrolabe_owned_pgid", None)
    if owns_pg is True and recorded_pgid is not None:
        target = int(recorded_pgid)
        if target == current_pgrp:
            raise RuntimeError(
                "Refusing to signal the current process group during cleanup"
            )
        return target
    if owns_pg is False:
        raise RuntimeError(
            "Refusing to signal process group for a process not spawned in its own "
            "session or process group (start_new_session=False)"
        )

    pid = getattr(proc, "pid", None)
    if pid is None:
        raise RuntimeError(
            "Refusing to signal process group without a valid process id"
        )
    if pid == current_pgrp:
        raise RuntimeError(
            "Refusing to signal the current process group during cleanup"
        )
    if hasattr(os, "getpgid"):
        try:
            actual_pgid = os.getpgid(pid)
        except ProcessLookupError as exc:
            raise RuntimeError(
                f"Cannot verify process group ownership for exited process {pid}; "
                "spawn via spawn_managed_process(..., start_new_session=True) or "
                "pass pgid explicitly"
            ) from exc
        if actual_pgid == current_pgrp:
            raise RuntimeError(
                "Refusing to signal the current process group during cleanup"
            )
        if actual_pgid != pid:
            raise RuntimeError(
                f"Refusing to signal process group: process {pid} does not lead "
                f"process group {actual_pgid}"
            )
        return actual_pgid
    return int(pid)


def _mark_pgid_gone(proc: Any) -> None:
    try:
        setattr(proc, "_astrolabe_owned_pgid_gone", True)
    except (AttributeError, TypeError):
        pass


def _is_pgid_recycled(proc: Any, target_pgid: int, *, leader_done: bool) -> bool:
    """Return True when ``target_pgid`` no longer belongs to ``proc``'s owned group."""
    if getattr(proc, "_astrolabe_owned_pgid_gone", False):
        return True
    expected_starttime = getattr(proc, "_astrolabe_leader_starttime", None)
    leader_stat = _read_proc_stat(target_pgid)
    if leader_stat is not None:
        if expected_starttime is not None and leader_stat[2] != expected_starttime:
            return True
        if leader_done and target_pgid == getattr(proc, "pid", None):
            # Once proc.poll() reaped the leader PID, any /proc/<pid>/stat entry
            # at that numeric PID belongs to a recycled unrelated process.
            return True
    return False


def _pgid_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        members = live_process_group_members(pgid)
    except PermissionError:
        return True  # Incomplete visibility is not confirmation of exit.
    return members is None or bool(members)


def _pgid_has_live_owned_members(
    proc: Any,
    target_pgid: int,
    *,
    leader_done: bool,
) -> bool:
    if _is_pgid_recycled(proc, target_pgid, leader_done=leader_done):
        _mark_pgid_gone(proc)
        return False
    return _pgid_exists(target_pgid)


def _wait_pgid_gone(
    proc: Any,
    pgid: int,
    deadline: float,
) -> bool:
    while _pgid_has_live_owned_members(
        proc,
        pgid,
        leader_done=proc.poll() is not None,
    ):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.02, remaining))
    return True


def terminate_process_tree(
    proc: ManagedProcess[Any],
    *,
    timeout: float = 5.0,
    process_group: bool = False,
    pgid: int | None = None,
) -> int | None:
    """Terminate and reap a managed process or its owned process group."""
    target_pgid = _resolve_target_pgid(
        proc, process_group=process_group, pgid=pgid
    )
    if target_pgid is not None:
        leader_done = proc.poll() is not None
        if _is_pgid_recycled(proc, target_pgid, leader_done=leader_done):
            _mark_pgid_gone(proc)
            return proc.returncode
        if leader_done and not _pgid_exists(target_pgid):
            _mark_pgid_gone(proc)
            return proc.returncode
        deadline = time.monotonic() + max(0.0, float(timeout))
        try:
            os.killpg(target_pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if proc.poll() is None:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pass
        _wait_pgid_gone(proc, target_pgid, deadline)
        leader_done = proc.poll() is not None
        if not leader_done or _pgid_has_live_owned_members(
            proc, target_pgid, leader_done=leader_done
        ):
            kill_deadline = time.monotonic() + max(0.0, float(timeout))
            if not _is_pgid_recycled(
                proc, target_pgid, leader_done=proc.poll() is not None
            ):
                try:
                    os.killpg(target_pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if proc.poll() is None:
                proc.wait(timeout=timeout)
            if not _wait_pgid_gone(proc, target_pgid, kill_deadline):
                raise subprocess.TimeoutExpired(
                    getattr(proc, "args", f"pgid:{target_pgid}"),
                    timeout,
                )
        if proc.poll() is not None:
            _mark_pgid_gone(proc)
        return proc.returncode

    if proc.poll() is not None:
        return proc.returncode

    try:
        proc.terminate()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        proc.wait(timeout=timeout)
    return proc.returncode


@contextlib.contextmanager
def managed_process_scope(
    proc: ManagedProcess[Any],
    *,
    timeout: float = 5.0,
    process_group: bool = False,
    pgid: int | None = None,
    terminator: Callable[..., int | None] | None = None,
):
    """Terminate ``proc`` on scope exit, attaching cleanup diagnostics without masking primary errors."""
    primary_error: BaseException | None = None
    try:
        yield proc
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_fn = terminate_process_tree if terminator is None else terminator
        cleanup_kwargs: dict[str, Any] = {"timeout": timeout}
        if process_group:
            cleanup_kwargs["process_group"] = True
        if pgid is not None:
            cleanup_kwargs["pgid"] = pgid
        try:
            cleanup_fn(proc, **cleanup_kwargs)
        except BaseException as cleanup_exc:
            if primary_error is None:
                raise
            note = (
                "Managed process cleanup failed after primary error: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )
            if hasattr(primary_error, "add_note"):
                primary_error.add_note(note)
        finally:
            for stream_name in ("stdin", "stdout", "stderr"):
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

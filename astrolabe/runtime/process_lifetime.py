"""Parent lifetime protection and centralized child process spawning."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
import signal
import subprocess
from typing import Any

ManagedProcess = subprocess.Popen

__all__ = [
    "ManagedProcess",
    "protect_worker_lifetime",
    "spawn_managed_process",
    "terminate_process_tree",
]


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
    return subprocess.Popen(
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


def terminate_process_tree(
    proc: ManagedProcess[Any],
    *,
    timeout: float = 5.0,
    process_group: bool = False,
) -> int | None:
    """Terminate and reap a managed process or its owned process group."""
    if proc.poll() is not None:
        return proc.returncode

    if process_group and hasattr(os, "killpg"):
        if proc.pid == os.getpgrp():
            raise RuntimeError(
                "Refusing to signal the current process group during cleanup"
            )
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=timeout)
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

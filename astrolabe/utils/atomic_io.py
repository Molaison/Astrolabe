"""Atomic exclusive file publishing for content-addressed and shared-path writes."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import secrets
import stat
import threading
import time


_HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    code
    for name in ("EPERM", "EOPNOTSUPP", "ENOTSUP", "EXDEV", "EMLINK", "ENOSYS")
    if (code := getattr(errno, name, None)) is not None
)


def fsync_dir(directory: Path | str) -> None:
    """Flush directory entry updates for ``directory`` to durable storage."""
    descriptor = os.open(
        Path(directory),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_regular_file_bytes(target: Path, conflict_message: str | None) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(target, flags)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EISDIR):
            raise FileExistsError(
                conflict_message or f"destination already exists and is not a regular file: {target}"
            ) from error
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise FileExistsError(
                conflict_message or f"destination already exists and is not a regular file: {target}"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_existing_target(
    target: Path,
    payload: bytes,
    *,
    allow_identical: bool,
    conflict_message: str | None,
) -> bool:
    if not allow_identical:
        raise FileExistsError(conflict_message or f"destination already exists: {target}")
    existing = _read_regular_file_bytes(target, conflict_message)
    if existing == payload:
        return False
    raise FileExistsError(
        conflict_message or f"destination already contains different data: {target}"
    )


def _publish_without_hardlink(
    tmp_path: Path,
    target: Path,
    payload: bytes,
    *,
    allow_identical: bool,
    sync_parent: bool,
    conflict_message: str | None,
) -> bool:
    """Fallback when the filesystem rejects ``os.link`` without exposing partial files."""
    lock_path = target.parent / f".{target.name}.publish.lock"
    lock_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    deadline = time.monotonic() + 5.0
    lock_fd: int | None = None
    while True:
        try:
            lock_fd = os.open(lock_path, lock_flags, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                try:
                    return _verify_existing_target(
                        target,
                        payload,
                        allow_identical=allow_identical,
                        conflict_message=conflict_message,
                    )
                except FileNotFoundError:
                    raise
            time.sleep(0.005)
    try:
        os.close(lock_fd)
        lock_fd = None
        try:
            os.lstat(target)
        except FileNotFoundError:
            os.replace(tmp_path, target)
            if sync_parent:
                fsync_dir(target.parent)
            return True
        return _verify_existing_target(
            target,
            payload,
            allow_identical=allow_identical,
            conflict_message=conflict_message,
        )
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        try:
            os.unlink(lock_path)
        except FileNotFoundError:
            pass


def publish_bytes_exclusive(
    path: Path | str,
    data: bytes,
    *,
    allow_identical: bool = True,
    mode: int = 0o600,
    sync: bool = True,
    sync_parent: bool = False,
    conflict_message: str | None = None,
) -> bool:
    """Atomically publish ``data`` to ``path`` without ever exposing partial bytes.

    Writes complete bytes (and flushes/fsyncs when ``sync=True``) to a unique
    sibling temp file created with ``O_CREAT | O_EXCL | O_NOFOLLOW``, then
    publishes via ``os.link(tmp_path, target)`` so an existing file is never
    overwritten and concurrent readers never observe a 0-byte or partial file.

    Returns ``True`` if this call published ``path``, or ``False`` if ``path``
    already existed with identical bytes and ``allow_identical=True``.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes")
    payload = bytes(data)
    target = Path(path)

    try:
        os.lstat(target)
    except FileNotFoundError:
        pass
    else:
        try:
            return _verify_existing_target(
                target,
                payload,
                allow_identical=allow_identical,
                conflict_message=conflict_message,
            )
        except FileNotFoundError:
            pass

    tmp_name = (
        f".{target.name}.{os.getpid()}.{threading.get_ident()}"
        f".{secrets.token_hex(8)}.tmp"
    )
    tmp_path = target.parent / tmp_name
    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(tmp_path, open_flags, mode)
    try:
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                step = os.write(fd, view[written:])
                if step <= 0:
                    raise OSError("short write while publishing temporary file")
                written += step
            if sync:
                os.fsync(fd)
        finally:
            os.close(fd)

        try:
            os.link(tmp_path, target)
        except FileExistsError:
            return _verify_existing_target(
                target,
                payload,
                allow_identical=allow_identical,
                conflict_message=conflict_message,
            )
        except OSError as error:
            if error.errno in _HARDLINK_UNSUPPORTED_ERRNOS:
                return _publish_without_hardlink(
                    tmp_path,
                    target,
                    payload,
                    allow_identical=allow_identical,
                    sync_parent=sync_parent,
                    conflict_message=conflict_message,
                )
            raise
        if sync_parent:
            fsync_dir(target.parent)
        return True
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


__all__ = ["fsync_dir", "publish_bytes_exclusive"]

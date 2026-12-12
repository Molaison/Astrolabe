"""Bounded reads of public, possibly changing reports on the local host."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
from typing import NamedTuple


REPORT_LIMIT = 8 * 1024 * 1024


class FileStamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime: int
    ctime: int


@contextmanager
def report_directory(path: Path):
    """Pin each component; a renamed parent must not redirect a report read."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Use an absolute directory without parent traversal")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _stamp(info: os.stat_result) -> FileStamp:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular file")
    return FileStamp(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def regular_file(parent: int, name: str) -> FileStamp:
    if name in {"", ".", ".."} or "/" in name:
        raise ValueError("Expected a file name, not a path")
    return _stamp(os.stat(name, dir_fd=parent, follow_symlinks=False))


def read_report(parent: int, name: str, *, expected: FileStamp | None = None,
                limit: int = REPORT_LIMIT) -> bytes:
    """Do not read an oversized, replaced, special or concurrently modified file."""
    initial = regular_file(parent, name)
    if expected is not None and initial != expected:
        raise ValueError("Report changed before reading")
    if initial.size > limit:
        raise ValueError(f"Read budget exceeded ({limit} bytes remaining); select fewer or smaller inputs")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        if _stamp(os.fstat(fd)) != initial:
            raise ValueError("Report changed before reading")
        data = stream.read(initial.size + 1)
        if len(data) != initial.size or regular_file(parent, name) != initial:
            raise ValueError("Report changed during reading")
        return data

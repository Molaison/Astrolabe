"""Observe external files actually read while preparing ready proposals."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_observed = ContextVar("proposal_input_files", default=None)


def file_stamp(path):
    try:
        status = Path(path).stat()
    except FileNotFoundError:
        return (str(path), None)
    return (str(path), status.st_dev, status.st_ino, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


@contextmanager
def observe_proposal_input_files():
    stamps = {}
    token = _observed.set(stamps)
    try:
        yield stamps
    finally:
        _observed.reset(token)


def observe_proposal_input_file(path):
    stamps = _observed.get()
    if stamps is not None:
        path = str(Path(path).expanduser().absolute())
        if path not in stamps:
            stamps[path] = file_stamp(path)

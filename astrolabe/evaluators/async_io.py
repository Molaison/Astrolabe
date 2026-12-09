"""Bounded thread-pool async artifact I/O and deterministic post-processing pool."""
from __future__ import annotations

import atexit
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    CancelledError, Future, ThreadPoolExecutor, wait as wait_futures,
)
from contextvars import copy_context
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off"})
_DEFAULT_MAX_PENDING = 64

_DEFAULT_WRITER_LOCK = threading.Lock()
_DEFAULT_WRITER: AsyncArtifactWriter | None = None
_ATEXIT_REGISTERED = False


def async_io_enabled() -> bool:
    """Return True unless ASTROLABE_ASYNC_IO explicitly disables async offload."""
    raw = os.environ.get("ASTROLABE_ASYNC_IO", "1").strip().lower()
    return raw not in _FALSE_ENV_VALUES


def resolve_postprocess_workers(
    item_count: int | None = None,
    *,
    max_workers: int | None = None,
) -> int:
    """Resolve deterministic worker count for multi-sample post-processing.

    Respects ``ASTROLABE_POSTPROCESS_WORKERS`` (``1`` forces sequential execution).
    Defaults to ``min(4, os.cpu_count() or 1)`` when more than one item is given.
    """
    if item_count is not None and item_count <= 1:
        return 1
    if max_workers is not None:
        requested = int(max_workers)
        if requested < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    else:
        raw = os.environ.get("ASTROLABE_POSTPROCESS_WORKERS", "").strip()
        if raw:
            try:
                requested = int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"ASTROLABE_POSTPROCESS_WORKERS must be a positive integer, got {raw!r}"
                ) from exc
            if requested < 1:
                raise ValueError(
                    f"ASTROLABE_POSTPROCESS_WORKERS must be >= 1, got {raw!r}"
                )
        else:
            requested = min(4, os.cpu_count() or 1)
    if item_count is not None:
        return min(requested, item_count)
    return requested


def parallel_map_ordered(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int | None = None,
    preserve_context: bool = True,
) -> list[R]:
    """Run ``fn`` over ``items`` concurrently while preserving order and error order.

    - Output list order always matches ``items`` order.
    - All submitted tasks finish before returning or raising.
    - If multiple items raise, the exception of the lowest index is raised.
    - ``ASTROLABE_POSTPROCESS_WORKERS=1`` (or ``len(items) <= 1``) runs sequentially
      on the calling thread with zero thread overhead.
    """
    seq = list(items)
    if not seq:
        return []
    workers = resolve_postprocess_workers(len(seq), max_workers=max_workers)
    if workers <= 1:
        return [fn(item) for item in seq]
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="astrolabe-post",
    ) as executor:
        if preserve_context:
            futures = [executor.submit(copy_context().run, fn, item) for item in seq]
        else:
            futures = [executor.submit(fn, item) for item in seq]
        wait_futures(futures)
        return [future.result() for future in futures]


def _freeze_path(path: str | os.PathLike[str]) -> Path:
    """Freeze a target entry against later ``os.chdir``/symlink changes.

    The parent directory is fully resolved so ``os.replace`` and the tracking
    key refer to the same directory entry. The final component is deliberately
    *not* followed: replacing a symlink must replace the link entry itself.
    """
    absolute = os.path.abspath(os.path.expanduser(os.fspath(path)))
    parent, name = os.path.split(absolute)
    if not name:
        return Path(os.path.realpath(absolute))
    return Path(os.path.join(os.path.realpath(parent), name))


def _normalize_path(path: str | os.PathLike[str]) -> str:
    return os.fspath(_freeze_path(path))


def _atomic_write_bytes(
    dest: Path,
    data: bytes,
    *,
    exclusive: bool = False,
    verify_if_exists: bool = False,
    conflict_message: str | None = None,
    mkdir: bool = True,
) -> Path:
    if mkdir:
        dest.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        # Publish complete bytes exactly once. ``open("xb")`` would expose a
        # half-written file to concurrent readers; a hard link from a private
        # temp file in the same directory is an atomic no-replacement publish.
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.",
            suffix=".tmp",
            dir=str(dest.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            try:
                os.link(tmp_path, dest)
            except FileExistsError:
                if verify_if_exists:
                    if dest.read_bytes() != data:
                        message = (
                            conflict_message
                            or f"File already exists with different contents: {dest}"
                        )
                        raise ValueError(message) from None
                else:
                    raise
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return dest

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


def _atomic_copy_file(src: Path, dst: Path, *, mkdir: bool = True) -> Path:
    if mkdir:
        dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.",
        suffix=".tmp",
        dir=str(dst.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


class AsyncArtifactWriter:
    """Bounded thread-pool writer/copier with path synchronization and strict errors.

    - Bounded concurrency via ``ThreadPoolExecutor(max_workers=...)``.
    - Bounded pending queue backpressure via a semaphore of size ``max_pending``.
    - Tracks pending writes by normalized destination path so ``wait(path)`` blocks
      until any pending write targeting ``path`` completes.
    - Serializes overlapping writes targeting the same normalized path while
      allowing writes to distinct paths to overlap concurrently.
    - Captures any background write/copy exception and re-raises it synchronously
      on the next ``submit()``, ``wait(path)``, ``flush()``, or context exit.
    """

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        max_pending: int = _DEFAULT_MAX_PENDING,
        enabled: bool | None = None,
    ) -> None:
        if max_workers is None:
            raw_workers = os.environ.get("ASTROLABE_ASYNC_IO_WORKERS", "").strip()
            if raw_workers:
                max_workers = int(raw_workers)
            else:
                max_workers = min(4, max(2, os.cpu_count() or 2))
        if int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
        if int(max_pending) < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending!r}")

        self._max_workers = int(max_workers)
        self._max_pending = int(max_pending)
        self._enabled_override = enabled
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self._max_pending)
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False
        self._pending_futures: set[Future[Any]] = set()
        self._pending_by_path: dict[str, Future[Any]] = {}
        # Terminal write error per normalized path. Kept independently of the
        # global unraised list so ``wait(path)`` can still surface its own
        # failure after another thread consumed the global misc error.
        self._path_errors: dict[str, BaseException] = {}
        self._unraised_errors: list[tuple[Future[Any] | None, BaseException]] = []
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._sync_executed = 0

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return async_io_enabled()

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def max_pending(self) -> int:
        return self._max_pending

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending_futures)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "failed": self._failed,
                "sync_executed": self._sync_executed,
                "pending": len(self._pending_futures),
            }

    def _ensure_executor_locked(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="astrolabe-io",
            )
        return self._executor

    def _record_terminal_error_locked(
        self,
        done: Future[Any],
        error: BaseException,
        norm_paths: Sequence[str],
    ) -> None:
        self._failed += 1
        self._unraised_errors.append((done, error))
        for norm in norm_paths:
            self._path_errors[norm] = error

    def _pop_error_locked(
        self,
        preferred_future: Future[Any] | None = None,
    ) -> BaseException | None:
        if not self._unraised_errors:
            return None
        if preferred_future is not None:
            for idx, (fut, exc) in enumerate(self._unraised_errors):
                if fut is preferred_future:
                    self._unraised_errors.pop(idx)
                    return exc
        _, exc = self._unraised_errors.pop(0)
        return exc

    def _raise_if_error(self, preferred_future: Future[Any] | None = None) -> None:
        with self._lock:
            exc = self._pop_error_locked(preferred_future)
        if exc is not None:
            raise exc

    def _collect_paths(
        self,
        path: str | os.PathLike[str] | None,
        paths: Sequence[str | os.PathLike[str]] | Iterable[str | os.PathLike[str]],
    ) -> tuple[str, ...]:
        normalized: list[str] = []
        if path is not None:
            normalized.append(_normalize_path(path))
        for item in paths:
            norm = _normalize_path(item)
            if norm not in normalized:
                normalized.append(norm)
        return tuple(normalized)

    def submit(
        self,
        fn: Callable[..., R],
        *args: Any,
        path: str | os.PathLike[str] | None = None,
        paths: Iterable[str | os.PathLike[str]] = (),
        **kwargs: Any,
    ) -> Future[R] | None:
        """Schedule a write/copy task, or execute synchronously if async I/O is disabled."""
        norm_paths = self._collect_paths(path, paths)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncArtifactWriter is closed")
            err = self._pop_error_locked()
        if err is not None:
            raise err

        if not self.enabled:
            # Serialize against in-flight async writes to the same path.
            while True:
                with self._lock:
                    predecessors = self._predecessors_locked(norm_paths)
                    if not predecessors:
                        self._sync_executed += 1
                        break
                wait_futures([item for item in predecessors if not item.done()])
                self._raise_if_error(preferred_future=predecessors[0])
            fn(*args, **kwargs)
            return None

        def _task() -> R:
            return fn(*args, **kwargs)

        state = {"finalized": False}

        def _finalize(done: Future[Any]) -> None:
            # Idempotent cleanup: covers success, background failure, and a
            # future cancelled while still queued in the executor. Without this
            # a cancelled write would leak its semaphore slot and hang flush().
            with self._lock:
                if state["finalized"]:
                    return
                state["finalized"] = True
                self._completed += 1
                self._pending_futures.discard(done)
                for norm in norm_paths:
                    if self._pending_by_path.get(norm) is done:
                        del self._pending_by_path[norm]
                if done.cancelled():
                    self._record_terminal_error_locked(
                        done,
                        CancelledError(
                            "Async artifact write was cancelled before it ran"
                        ),
                        norm_paths,
                    )
                else:
                    exc = done.exception()
                    if exc is not None:
                        self._record_terminal_error_locked(done, exc, norm_paths)
                    else:
                        # A newer successful write supersedes the path's
                        # previous terminal error.
                        for norm in norm_paths:
                            self._path_errors.pop(norm, None)
            self._slots.release()

        # The slot is acquired before registration so backpressure never
        # blocks while holding ``self._lock``.
        self._slots.acquire()
        submitted = False
        try:
            while True:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("AsyncArtifactWriter is closed")
                    predecessors = self._predecessors_locked(norm_paths)
                    if not predecessors:
                        # No in-flight predecessor: register every target path
                        # atomically so two submitters cannot both claim it.
                        executor = self._ensure_executor_locked()
                        fut: Future[R] = executor.submit(_task)
                        self._pending_futures.add(fut)
                        for norm in norm_paths:
                            self._pending_by_path[norm] = fut
                        self._submitted += 1
                        submitted = True
                        break
                wait_futures([item for item in predecessors if not item.done()])
                self._raise_if_error(preferred_future=predecessors[0])
        finally:
            if not submitted:
                self._slots.release()

        assert submitted
        fut.add_done_callback(_finalize)
        return fut

    def _predecessors_locked(self, norm_paths: Sequence[str]) -> list[Future[Any]]:
        """Unique in-flight futures currently owning any target path."""
        predecessors: dict[int, Future[Any]] = {}
        for norm in norm_paths:
            fut = self._pending_by_path.get(norm)
            if fut is not None:
                predecessors[id(fut)] = fut
        return list(predecessors.values())

    def write_bytes(
        self,
        path: str | os.PathLike[str],
        data: bytes,
        *,
        exclusive: bool = False,
        verify_if_exists: bool = False,
        conflict_message: str | None = None,
        mkdir: bool = True,
    ) -> Future[Path] | None:
        dest = _freeze_path(path)
        return self.submit(
            _atomic_write_bytes,
            dest,
            data,
            path=dest,
            exclusive=exclusive,
            verify_if_exists=verify_if_exists,
            conflict_message=conflict_message,
            mkdir=mkdir,
        )

    def write_text(
        self,
        path: str | os.PathLike[str],
        text: str,
        *,
        encoding: str = "utf-8",
        mkdir: bool = True,
    ) -> Future[Path] | None:
        return self.write_bytes(path, text.encode(encoding), mkdir=mkdir)

    def copy_file(
        self,
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        *,
        mkdir: bool = True,
    ) -> Future[Path] | None:
        # Freeze both entries now; a later os.chdir() must not redirect the copy.
        source_path = _freeze_path(src)
        dest_path = _freeze_path(dst)
        # Ensure any pending write to src finishes before copying from it.
        self.wait(source_path)
        return self.submit(
            _atomic_copy_file,
            source_path,
            dest_path,
            path=dest_path,
            mkdir=mkdir,
        )

    def _consume_path_error_locked(self, norm: str) -> BaseException | None:
        error = self._path_errors.pop(norm, None)
        if error is not None:
            # Avoid surfacing the same failure again from the global list.
            for index, (_fut, exc) in enumerate(self._unraised_errors):
                if exc is error:
                    del self._unraised_errors[index]
                    break
        return error

    def _wait_normalized(self, norm: str) -> None:
        while True:
            with self._lock:
                fut = self._pending_by_path.get(norm)
                path_error = None if fut is not None else self._consume_path_error_locked(norm)
            if fut is None:
                if path_error is not None:
                    raise path_error
                self._raise_if_error()
                return
            if not fut.done():
                wait_futures([fut])
            self._raise_if_error(preferred_future=fut)
            if fut.done() and self._pending_by_path.get(norm) is fut:
                # Done callback is scheduled but has not removed the entry yet.
                time.sleep(0)

    def wait(self, path: str | os.PathLike[str]) -> None:
        """Block until any pending write targeting ``path`` completes; propagate errors."""
        self._wait_normalized(_normalize_path(path))

    def wait_all(self, paths: Iterable[str | os.PathLike[str]]) -> None:
        """Block until all pending writes targeting ``paths`` complete; propagate errors."""
        for item in paths:
            self.wait(item)

    def _drain_pending(self) -> None:
        """Wait until every registered future has run its terminal callback."""
        while True:
            with self._lock:
                pending = list(self._pending_futures)
            if not pending:
                return
            active = [future for future in pending if not future.done()]
            if active:
                wait_futures(active)
                continue
            # A future is already done; yield so its done callback can clean up.
            time.sleep(0)

    def flush(self) -> None:
        """Block until all pending writes complete and raise any captured error."""
        self._drain_pending()
        with self._lock:
            exc = self._pop_error_locked()
            self._unraised_errors.clear()
        if exc is not None:
            raise exc

    def close(self, *, raise_on_error: bool = True) -> None:
        """Flush pending writes, shut down the worker pool, and propagate errors."""
        with self._lock:
            already_closed = self._closed
            # Refuse new submissions before draining old ones.
            self._closed = True
            executor = self._executor
            self._executor = None
        if already_closed and executor is None:
            return
        captured: BaseException | None = None
        try:
            self._drain_pending()
            if raise_on_error:
                with self._lock:
                    captured = self._pop_error_locked()
                    self._unraised_errors.clear()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
        if captured is not None:
            raise captured

    def __enter__(self) -> AsyncArtifactWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(raise_on_error=(exc_type is None))


def _atexit_flush_default_writer() -> None:
    with _DEFAULT_WRITER_LOCK:
        writer = _DEFAULT_WRITER
    if writer is not None:
        writer.close(raise_on_error=True)


def get_default_writer() -> AsyncArtifactWriter:
    """Return the process-default AsyncArtifactWriter with atexit flush registered."""
    global _DEFAULT_WRITER, _ATEXIT_REGISTERED
    with _DEFAULT_WRITER_LOCK:
        if _DEFAULT_WRITER is None or _DEFAULT_WRITER._closed:
            _DEFAULT_WRITER = AsyncArtifactWriter()
        if not _ATEXIT_REGISTERED:
            atexit.register(_atexit_flush_default_writer)
            _ATEXIT_REGISTERED = True
        return _DEFAULT_WRITER


def wait_for_path(path: str | os.PathLike[str]) -> None:
    """Synchronize on the default writer if a write targeting ``path`` is pending."""
    with _DEFAULT_WRITER_LOCK:
        writer = _DEFAULT_WRITER
    if writer is not None:
        writer.wait(path)


def flush_default_writer() -> None:
    """Flush the process-default writer if it has been created."""
    with _DEFAULT_WRITER_LOCK:
        writer = _DEFAULT_WRITER
    if writer is not None:
        writer.flush()


def reset_default_writer() -> None:
    """Close and clear the process-default writer (intended for tests)."""
    global _DEFAULT_WRITER
    with _DEFAULT_WRITER_LOCK:
        writer = _DEFAULT_WRITER
        _DEFAULT_WRITER = None
    if writer is not None:
        writer.close(raise_on_error=True)

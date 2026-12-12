"""Packed object storage for new native AstroLabe checkpoints."""

from contextlib import closing, contextmanager
import errno
import logging
import os
from pathlib import Path
import sqlite3
import stat
import tempfile

from .types import Blob

STORAGE_ENV = "ASTROLABE_FRAMEWORK_STORAGE"
_LOG = logging.getLogger(__name__)
_SQLITE_SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")


def _is_checkpoint_root(root):
    return (
        root is not None
        and root.name in {"data", "data.sqlite"}
        and root.parent.name in {".framework", "score-evidence"}
    )


def _logical_root(root):
    if root is None:
        return None
    if root.name == "data.sqlite" and root.parent.name in {".framework", "score-evidence"}:
        return root.with_name("data")
    return root


def _validate_path_ancestors(path, *, label, controlled_root=None):
    target = Path(os.path.abspath(path))
    if target.is_symlink():
        raise ValueError(f"cannot compact a symlink {label}: {target}")
    if _is_checkpoint_root(target):
        framework_dir = target.parent
        run_root = framework_dir.parent
        if framework_dir.is_symlink():
            raise ValueError(f"cannot compact a symlink framework directory: {framework_dir}")
        if run_root.is_symlink():
            raise ValueError(f"cannot compact a symlink run root: {run_root}")
    if controlled_root is not None:
        boundary = Path(os.path.abspath(controlled_root))
        if boundary.is_symlink():
            raise ValueError(f"cannot compact a symlink controlled root: {boundary}")
        if boundary.name == ".framework" and boundary.parent.is_symlink():
            raise ValueError(f"cannot compact a symlink run root: {boundary.parent}")
        stop_at = boundary.parent if boundary.name == ".framework" else boundary
        try:
            target.relative_to(stop_at)
        except ValueError:
            return
        current = target
        while True:
            if current.is_symlink():
                raise ValueError(
                    f"cannot compact a symlink ancestor of {label}: {current}"
                )
            if current == stop_at or current.parent == current:
                break
            current = current.parent


def validate_runtime_root_ancestors(root):
    """Reject a symlinked runtime root or symlinked run root owning ``.framework``."""
    target = Path(os.path.abspath(root))
    if target.is_symlink():
        raise ValueError(f"cannot use symlink runtime root: {target}")
    if target.name in {".framework", ".trajectory", "score-evidence"} and target.parent.is_symlink():
        raise ValueError(f"cannot use symlink run root: {target.parent}")


def validate_not_symlink(root, checkpoint_db=None, *, controlled_root=None):
    """Reject symlinked checkpoint roots, databases, framework dirs, or controlled ancestors."""
    if root is not None:
        logical = _logical_root(root)
        _validate_path_ancestors(root, label="object root", controlled_root=controlled_root)
        if logical is not None and logical != root:
            _validate_path_ancestors(logical, label="object root", controlled_root=controlled_root)
    if checkpoint_db is not None:
        _validate_path_ancestors(
            checkpoint_db, label="object store", controlled_root=controlled_root
        )
        # Check before journal checkpoint removal as well as before opening
        # SQLite: recovery can access its sidecars even for a read operation.
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            sidecar = checkpoint_db.with_name(checkpoint_db.name + suffix)
            try:
                mode = sidecar.lstat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"cannot use symlink or non-regular SQLite sidecar: {sidecar}")


def _published_layout(root):
    root = _logical_root(root)
    database = root.with_suffix(".sqlite")
    validate_not_symlink(root, database)
    directory = root.exists() or root.is_symlink()
    packed = database.exists() or database.is_symlink()
    if directory and packed:
        raise ValueError(f"Mixed checkpoint object layouts at {root.parent}")
    if packed:
        if not database.is_file() or database.is_symlink():
            raise ValueError(f"Packed checkpoint storage is not a regular file: {database}")
        return "sqlite"
    if directory and not root.is_dir():
        raise ValueError(f"Checkpoint object directory is not a directory: {root}")
    return "directory" if directory else None


def checkpoint_db(root):
    if not _is_checkpoint_root(root):
        return None
    root = _logical_root(root)
    layout = _published_layout(root)
    # Existing checkpoints always keep their original layout, including on resume.
    if layout is None:
        layout = os.environ.get(STORAGE_ENV, "sqlite")
        if layout not in ("directory", "sqlite"):
            raise ValueError(f"{STORAGE_ENV} must be directory or sqlite, got {layout!r}")
    if layout == "sqlite":
        return root.with_suffix(".sqlite")
    return None


@contextmanager
def publish_layout(root, *, packed):
    """Serialize the first object write; reject a stale writer of the other layout."""
    if not _is_checkpoint_root(root):
        yield
        return

    root = _logical_root(root)
    requested = "sqlite" if packed else "directory"

    def check_layout():
        layout = _published_layout(root)
        if layout is not None and layout != requested:
            raise ValueError(
                f"Checkpoint at {root.parent} uses {layout}, not {requested}; reopen the store"
            )
        return layout

    if check_layout() is not None:
        # Once published, the directory or database owns the layout. Writers of
        # the same layout use the usual object or transaction synchronization.
        yield
        return

    import fcntl

    root.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        root.parent / "data-layout.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600,
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if check_layout() is None:
            yield
            return
    finally:
        os.close(descriptor)
    yield


def database_stat(path, *, create=False, dir_fd=None):
    """Validate a database without closing a descriptor behind SQLite's back."""
    name = path if dir_fd is None else path.name
    try:
        status = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        if not create:
            raise
        # Even closing a separate fd drops this process's POSIX locks on the
        # inode. Create a private regular file without opening it.
        try:
            os.mknod(name, stat.S_IFREG | 0o600, dir_fd=dir_fd)
        except FileExistsError:
            pass
        status = os.lstat(name, dir_fd=dir_fd)
    if stat.S_ISLNK(status.st_mode):
        raise ValueError(f"cannot open symlink SQLite database: {path}")
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(f"SQLite database is not a regular file: {path}")
    return status


@contextmanager
def _connect(path, *, write=False):
    path = Path(os.path.abspath(path))
    validate_not_symlink(None, path)
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    before = database_stat(path, create=write)
    # Rollback journaling (not WAL) works across Lustre nodes with file locks.
    # Open read operations in rw mode so SQLite can recover a hot journal.
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=60)) as connection:
        if not os.path.samestat(before, path.lstat()):
            raise ValueError(f"Packed checkpoint storage changed while opening: {path}")
        yield connection


def load(path, reference):
    if not path.exists():
        return None
    with _connect(path) as connection:
        row = connection.execute(
            "SELECT payload FROM objects WHERE codec=? AND digest=?",
            (reference.codec, reference.identity.digest),
        ).fetchone()
    return row[0] if row else None


def existing(path, references):
    """Return the references already committed in the packed object table."""
    references = tuple(references)
    if not references or not path.exists():
        return set()
    keys = [(reference.codec, reference.identity.digest) for reference in references]
    found = set()
    with _connect(path) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='objects'"
        ).fetchone()
        if table is None:
            return set()
        # Stay below SQLite's host-parameter limit while batching lookups.
        for start in range(0, len(keys), 400):
            chunk = keys[start:start + 400]
            values = ",".join("(?,?)" for _ in chunk)
            parameters = [item for key in chunk for item in key]
            found.update(connection.execute(
                f"WITH wanted(c,d) AS (VALUES {values}) SELECT c,d FROM wanted "
                "CROSS JOIN objects WHERE objects.codec=c AND objects.digest=d",
                parameters,
            ))
    return {
        reference for reference in references
        if (reference.codec, reference.identity.digest) in found
    }


def persist(path, objects):
    if not objects:
        return
    path = path.absolute()
    with _connect(path, write=True) as connection:
        connection.execute("PRAGMA synchronous=EXTRA")
        connection.execute("BEGIN IMMEDIATE")
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS objects ("
                "codec TEXT NOT NULL, digest TEXT NOT NULL, payload BLOB NOT NULL, "
                "PRIMARY KEY(codec, digest)) WITHOUT ROWID"
            )
            for reference, payload in objects.items():
                key = (reference.codec, reference.identity.digest)
                cursor = connection.execute(
                    "INSERT INTO objects VALUES (?, ?, ?) "
                    "ON CONFLICT (codec, digest) DO NOTHING", (*key, payload)
                )
                if not cursor.rowcount:
                    existing, = connection.execute(
                        "SELECT payload FROM objects WHERE codec=? AND digest=?", key
                    ).fetchone()
                    if existing != payload:
                        raise ValueError(f"Conflicting checkpoint object: {key}")
    # Runtime publishes its references in journal.sqlite only after this returns.
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _compact_database(path, parent_fd, db_stat):
    descriptor, temporary_path = tempfile.mkstemp(prefix=".checkpoint-vacuum-", dir=path.parent)
    temporary_name = Path(temporary_path).name
    try:
        with _connect(path) as connection:
            connection.execute("VACUUM INTO ?", (temporary_path,))

        # Neither database can be renamed away from a remaining SQLite sidecar.
        # Never unlink the source database's sidecars to force publication.
        validate_not_symlink(None, path)
        for name in (path.name, temporary_name):
            for suffix in _SQLITE_SIDECAR_SUFFIXES:
                try:
                    os.lstat(name + suffix, dir_fd=parent_fd)
                except FileNotFoundError:
                    continue
                _LOG.warning("Skipping SQLite checkpoint VACUUM for %s: %s still exists",
                             path, name + suffix)
                return
        if not os.path.samestat(db_stat, os.lstat(path.name, dir_fd=parent_fd)):
            raise ValueError(f"Packed checkpoint storage changed during compaction: {path}")
        if not os.path.samestat(os.fstat(descriptor), os.lstat(temporary_name, dir_fd=parent_fd)):
            raise ValueError(f"Temporary checkpoint database changed during compaction: {temporary_path}")
        os.fchmod(descriptor, stat.S_IMODE(db_stat.st_mode))
        os.fsync(descriptor)
        os.replace(temporary_name, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    finally:
        os.close(descriptor)
        for suffix in ("", *_SQLITE_SIDECAR_SUFFIXES):
            try:
                os.unlink(temporary_name + suffix, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
            except OSError as error:
                _LOG.warning("Could not remove SQLite compaction file %s: %s",
                             temporary_path + suffix, error)


def prune(path, keep_references):
    """Remove packed objects outside a committed reference set with no active writers."""

    keep = set()
    for reference in keep_references:
        if not isinstance(reference, Blob):
            raise TypeError("keep_references must contain Blob values")
        keep.add((reference.codec, reference.identity.digest))

    raw_path = path
    path = _logical_root(path)
    if path is None:
        return {"kept": 0, "removed": 0, "bytes_before": 0, "bytes_after": 0}
    validate_not_symlink(raw_path)
    if path.name == "data":
        path = path.with_suffix(".sqlite")
    path = path.absolute()
    validate_not_symlink(None, path)
    if not path.exists():
        return {"kept": 0, "removed": 0, "bytes_before": 0, "bytes_after": 0}
    try:
        parent_fd = os.open(
            path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
        )
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"cannot compact a symlink framework directory: {path.parent}") from error
        raise
    try:
        db_stat = os.lstat(path.name, dir_fd=parent_fd)
        if stat.S_ISLNK(db_stat.st_mode):
            raise ValueError(f"cannot compact a symlink object store: {path}")
        if not stat.S_ISREG(db_stat.st_mode):
            raise ValueError(f"Packed checkpoint storage is not a regular file: {path}")
        try:
            journal_stat = os.lstat(f"{path.name}-journal", dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISLNK(journal_stat.st_mode) or not stat.S_ISREG(journal_stat.st_mode):
                raise ValueError(
                    f"cannot compact a symlink or non-regular SQLite journal: {path}-journal"
                )
        kept = removed = 0
        with _connect(path) as connection:
            connection.execute("PRAGMA synchronous=EXTRA")
            connection.execute("BEGIN IMMEDIATE")
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='objects'"
            ).fetchone()
            if table is not None:
                keys = connection.execute("SELECT codec, digest FROM objects").fetchall()
                to_remove = [key for key in keys if key not in keep]
                kept = len(keys) - len(to_remove)
                if to_remove:
                    connection.executemany(
                        "DELETE FROM objects WHERE codec=? AND digest=?",
                        to_remove,
                    )
                    removed = len(to_remove)
            connection.commit()
        if removed:
            try:
                _compact_database(path, parent_fd, db_stat)
            except (sqlite3.OperationalError, OSError) as error:
                _LOG.warning("Skipping SQLite checkpoint VACUUM for %s; deletions are committed: %s",
                             path, error)
        os.fsync(parent_fd)
        after = os.lstat(path.name, dir_fd=parent_fd).st_size
    finally:
        os.close(parent_fd)
    return {
        "kept": kept,
        "removed": removed,
        "bytes_before": db_stat.st_size,
        "bytes_after": after,
    }

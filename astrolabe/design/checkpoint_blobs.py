"""Packed object storage for new native AstroLabe checkpoints."""

from contextlib import closing, contextmanager
import os
import sqlite3

from .types import Blob

STORAGE_ENV = "ASTROLABE_FRAMEWORK_STORAGE"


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


def validate_not_symlink(root, checkpoint_db=None):
    """Reject symlinked checkpoint roots, databases, or framework directories."""
    if root is not None:
        logical = _logical_root(root)
        if root.is_symlink() or (logical is not None and logical.is_symlink()):
            raise ValueError(f"cannot compact a symlink object root: {root}")
        if _is_checkpoint_root(root) and root.parent.is_symlink():
            raise ValueError(f"cannot compact a symlink framework directory: {root.parent}")
        if logical is not None and _is_checkpoint_root(logical) and logical.parent.is_symlink():
            raise ValueError(f"cannot compact a symlink framework directory: {logical.parent}")
    if checkpoint_db is not None:
        if checkpoint_db.is_symlink():
            raise ValueError(f"cannot compact a symlink object store: {checkpoint_db}")
        if _is_checkpoint_root(checkpoint_db) and checkpoint_db.parent.is_symlink():
            raise ValueError(
                f"cannot compact a symlink framework directory: {checkpoint_db.parent}"
            )


def _published_layout(root):
    root = _logical_root(root)
    database = root.with_suffix(".sqlite")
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


@contextmanager
def _connect(path, *, write=False):
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    # Do not silently create an empty DB when reading an incomplete checkpoint.
    if not path.is_file():
        raise FileNotFoundError(path)
    # Rollback journaling (not WAL) works across Lustre nodes with file locks.
    # Open read operations in rw mode so SQLite can recover a hot journal.
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True, timeout=60)) as connection:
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


def prune(path, keep_references):
    """Remove packed objects outside a committed reference set."""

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
    validate_not_symlink(None, path)
    before = path.stat().st_size if path.is_file() else 0
    if not path.is_file():
        return {"kept": 0, "removed": 0, "bytes_before": before, "bytes_after": before}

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
            connection.execute("VACUUM")

    parent = path.parent
    if parent.is_dir():
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    after = path.stat().st_size if path.is_file() else 0
    return {
        "kept": kept,
        "removed": removed,
        "bytes_before": before,
        "bytes_after": after,
    }

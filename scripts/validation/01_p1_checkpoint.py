"""Exercise packed checkpoint locks and cold recovery using temporary SQLite files."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astrolabe.design.runtime import ContractConflict, Runtime
from astrolabe.design.store import BlobUnavailable, DataStore, design_codec
from astrolabe.profiling import profile_session


def can_write(path):
    """Probe from another process without changing the database."""
    with closing(sqlite3.connect(path, timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                return False
            raise
        db.rollback()
        return True


def save_next(root):
    with Runtime(root=root, require_existing=True) as runtime:
        runtime.save("next", "committed")
        return runtime.load("next")


def check_locks(root):
    with Runtime(root=root) as runtime:
        saved = runtime.save("start", "original")

    lost = []
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as writer:
        for name in ("data.sqlite", "journal.sqlite"):
            path = root / name
            with closing(sqlite3.connect(path)) as owner:
                owner.execute("BEGIN IMMEDIATE")
                assert not writer.submit(can_write, path).result(timeout=30)
                if name == "data.sqlite":
                    assert DataStore(root / "data").get(saved, design_codec) == "original"
                else:
                    # Stop before the Runtime's first write to the locked journal.
                    try:
                        with Runtime(root=root, budgets={"changed": 1}):
                            raise AssertionError("accepted a changed contract")
                    except ContractConflict:
                        pass
                if writer.submit(can_write, path).result(timeout=30):
                    lost.append(name)
                owner.commit()
                assert writer.submit(can_write, path).result(timeout=30)
        assert not lost, f"second process acquired BEGIN IMMEDIATE before commit: {lost}"
        assert writer.submit(save_next, root).result(timeout=30) == "committed"
    with Runtime(root=root, require_existing=True) as cold:
        assert cold.load("start") == "original" and cold.load("next") == "committed"


def check_handoff(root):
    store = DataStore(root / "data", reuse_durable_closures=True)
    with Runtime(root=root, data=store) as first:
        state = {"child": store.put("nested", design_codec)}
        first.save("keep", "retained")
        first.save("state", state)
        with profile_session({"enabled": True}, output_dir=root.parent) as session:
            first.save("state", state)
    events = (json.loads(line) for path in session.directory.glob("events-*.jsonl")
              for line in path.read_text().splitlines())
    reuse, = (e["attrs"] for e in events if e["name"] == "datastore.persist.reuse")
    assert reuse["served"] and not reuse["written"], reuse

    with Runtime(root=root, require_existing=True) as second:
        stats = second.compact_storage(keep_checkpoints=("keep",))
        assert stats["removed"] == 2 and second.load("state") is None, stats
    with Runtime(root=root, data=store, require_existing=True) as returning:
        returning.save("state", state)
        assert returning.load("state") == state
    with Runtime(root=root, require_existing=True) as cold:
        assert cold.load("keep") == "retained"
        assert cold.data.get(cold.load("state")["child"]) == "nested"


def check_paths(root):
    root.mkdir(parents=True)
    store = DataStore(root / "data")
    ref = DataStore().put("missing", design_codec)
    try:
        store.get(ref, design_codec)
    except BlobUnavailable:
        pass
    else:
        raise AssertionError("missing blob was readable")
    assert not store.storage_path.exists()
    for name in ("data.sqlite", "journal.sqlite"):
        path = root / name
        for kind in ("symlink", "fifo"):
            if kind == "symlink":
                path.symlink_to(root / "other.sqlite")
            else:
                os.mkfifo(path)
            try:
                with Runtime(root=root) as runtime:
                    runtime.save("unsafe", "rejected")
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted {kind} for {name}")
            assert not (root / "other.sqlite").exists()
            path.unlink()


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O so that all checkpoint checks execute")
    os.environ["ASTROLABE_FRAMEWORK_STORAGE"] = "sqlite"
    failed = False
    with TemporaryDirectory(prefix="p1-checkpoint-") as work:
        for check in (check_locks, check_handoff, check_paths):
            try:
                check(Path(work) / check.__name__ / ".framework")
            except Exception as error:
                failed = True
                print(f"FAIL {check.__name__}: {type(error).__name__}: {error}")
            else:
                print(f"PASS {check.__name__}")
    sys.exit(int(failed))

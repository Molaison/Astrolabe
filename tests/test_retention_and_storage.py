"""Retention contracts exercised against memory, legacy files and real SQLite."""

from dataclasses import FrozenInstanceError, fields
import hashlib
import os
from pathlib import Path
import sqlite3
import stat

import pytest

from astrolabe.design import checkpoint_blobs
from astrolabe.design.retention import (
    RETENTION_ENV, RETENTION_MODES, PersistenceLayout, RetentionPolicy,
    materialize_structure, parse_retention_mode, resolve_retention_policy,
)
from astrolabe.design.runtime import Runtime, _blob_record
from astrolabe.design.store import BlobUnavailable, DataStore, JSONCodec, design_codec
from astrolabe.design.types import Blob, Key, RNGReceipt


@pytest.fixture(params=("memory", "directory", "sqlite"))
def store(request, tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, request.param)
    root = None if request.param == "memory" else tmp_path / ".framework" / "data"
    return DataStore(root, reuse_durable_closures=True)


def persist_if_durable(store, *references):
    if store.root is not None:
        store.persist(tuple(references))


def reopen(store):
    fresh = DataStore(store.storage_path)
    for codec in store._codecs.values():
        fresh.register(codec)
    return fresh


def assert_missing(store, reference):
    with pytest.raises(BlobUnavailable):
        store.get(reference)


@pytest.mark.parametrize("mode", RETENTION_MODES)
def test_retention_modes_and_frozen_policy(mode):
    assert RETENTION_MODES == ("normal", "resume", "durable")
    assert RETENTION_ENV == "ASTROLABE_RETENTION_MODE"
    assert parse_retention_mode(mode) == mode
    policy = resolve_retention_policy(mode, env={})
    assert isinstance(policy, RetentionPolicy)
    assert policy.mode == mode
    for name in ("keep_full_history", "keep_ephemeral_inputs",
                 "retain_legacy_score_projection", "retain_all_pair_matrices"):
        assert getattr(policy, name) is (mode == "durable")
    assert policy.sync_worker_sidecars is (mode in ("resume", "durable"))
    assert policy.compact_on_finish is (mode == "normal")
    assert policy.to_dict() == {"effective_retention": {
        field.name: getattr(policy, field.name) for field in fields(policy)
    }}
    with pytest.raises(FrozenInstanceError):
        policy.mode = "normal"


@pytest.mark.parametrize("bad", (None, "", "NORMAL", "unknown", 1, False, [], {}))
def test_retention_rejects_unknown_and_non_strings(bad):
    with pytest.raises(ValueError, match="retention mode"):
        parse_retention_mode(bad)
    with pytest.raises(ValueError, match="retention mode"):
        resolve_retention_policy(env={RETENTION_ENV: bad})
    if bad is not None:
        with pytest.raises(ValueError, match="retention mode"):
            resolve_retention_policy(bad, env={})


def test_retention_precedence_and_resume_conflict(monkeypatch):
    monkeypatch.setenv(RETENTION_ENV, "durable")
    assert resolve_retention_policy().mode == "durable"
    assert resolve_retention_policy("normal").mode == "normal"
    assert resolve_retention_policy("resume", env={RETENTION_ENV: "bad"}).mode == "resume"
    assert resolve_retention_policy(env={}).mode == "normal"
    assert resolve_retention_policy(resume=True, env={}).mode == "resume"
    assert resolve_retention_policy(resume=True, env={RETENTION_ENV: "normal"}).mode == "normal"
    with pytest.raises(ValueError, match="resume=true"):
        resolve_retention_policy("normal", resume=True, env={})
    assert resolve_retention_policy("durable", resume=True).mode == "durable"


def test_layout_paths_are_owned_without_creating_directories(tmp_path):
    out = tmp_path / "output"
    layout = PersistenceLayout.for_output(str(out))
    assert layout.out_dir == out
    expected = {
        "framework_root": ".framework",
        "checkpoint_data_root": ".framework/data",
        "journal_path": ".framework/journal.sqlite",
        "owner_lock_path": ".framework/owner.lock",
        "assets_manifest_path": ".framework/assets.json",
        "structures_root": "structures",
        "dedup_structures_root": "structures/by-sha256",
        "worker_root": ".prediction_workers",
        "native_refinement_root": ".native_refinement",
        "trajectory_root": ".trajectory",
    }
    for name, relative in expected.items():
        assert getattr(layout, name) == out / relative
    assert not out.exists()


@pytest.mark.parametrize("sync", (False, True))
def test_structure_materialization_is_exclusive_and_sync_is_opt_in(tmp_path, monkeypatch, sync):
    calls = []
    flags = []
    original_fsync, original_open = os.fsync, os.open

    def sync_file(fd):
        calls.append(fd)
        original_fsync(fd)

    def open_file(path, mode, *args, **kwargs):
        flags.append(mode)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", sync_file)
    monkeypatch.setattr(os, "open", open_file)
    content = b"data_structure\nATOM 1\n"
    target, digest = materialize_structure(tmp_path / "structures", content, sync=sync)
    assert digest == hashlib.sha256(content).hexdigest()
    assert target.name == digest + ".cif"
    assert target.read_bytes() == content
    assert flags[0] & os.O_CREAT and flags[0] & os.O_EXCL
    assert len(calls) == (2 if sync else 0)
    inode = target.stat().st_ino
    assert materialize_structure(target.parent, content) == (target, digest)
    assert target.stat().st_ino == inode
    target.write_bytes(b"different bytes")
    with pytest.raises(FileExistsError, match="collision"):
        materialize_structure(target.parent, content)


def test_structure_empty_custom_suffix_partial_writes_and_cleanup(tmp_path, monkeypatch):
    target, _ = materialize_structure(tmp_path, b"", suffix=".pdb")
    assert target.read_bytes() == b""
    original_write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: original_write(fd, data[:2]))
    target, _ = materialize_structure(tmp_path, b"partial writes")
    assert target.read_bytes() == b"partial writes"

    def fail_write(*args):
        raise OSError("write failed")

    monkeypatch.setattr(os, "write", fail_write)
    with pytest.raises(OSError, match="write failed"):
        materialize_structure(tmp_path, b"failure")
    assert not (tmp_path / (hashlib.sha256(b"failure").hexdigest() + ".cif")).exists()
    with pytest.raises(TypeError, match="bytes"):
        materialize_structure(tmp_path, "text")
    with pytest.raises(TypeError, match="suffix"):
        materialize_structure(tmp_path, b"bytes", suffix=1)
    with pytest.raises(ValueError, match="suffix"):
        materialize_structure(tmp_path, b"bytes", suffix="/../../escape")


def test_sqlite_default_physical_path_and_reopen(tmp_path, monkeypatch):
    monkeypatch.delenv(checkpoint_blobs.STORAGE_ENV, raising=False)
    root = tmp_path / ".framework" / "data"
    store = DataStore(root)
    assert store.root == root
    assert store.storage_path == root.with_suffix(".sqlite")
    codec = JSONCodec()
    reference = store.put({"kept": 1}, codec)
    store.persist((reference,))
    assert store.storage_path.is_file() and not root.exists()
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "directory")
    for path in (root, store.storage_path):
        fresh = DataStore(path)
        assert fresh.root == root
        assert fresh.storage_path == store.storage_path
        assert fresh.get(reference, codec) == {"kept": 1}
    assert DataStore().storage_path is None
    ordinary = tmp_path / "ordinary"
    assert DataStore(ordinary).storage_path == ordinary


def test_legacy_directory_resume_ignores_new_default_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "directory")
    root = tmp_path / ".framework" / "data"
    store = DataStore(root)
    codec = JSONCodec()
    reference = store.put({"legacy": True}, codec)
    store.persist((reference,))
    assert root.is_dir() and store.storage_path == root
    for requested in ("sqlite", "invalid-but-existing-layout-wins"):
        monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, requested)
        fresh = DataStore(root)
        assert fresh._checkpoint_db is None
        assert fresh.get(reference, codec) == {"legacy": True}
    monkeypatch.delenv(checkpoint_blobs.STORAGE_ENV)
    assert DataStore(root).storage_path == root


def test_invalid_mixed_and_stale_layouts_are_rejected(tmp_path, monkeypatch):
    root = tmp_path / ".framework" / "data"
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "bad")
    with pytest.raises(ValueError, match=checkpoint_blobs.STORAGE_ENV):
        DataStore(root)
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "directory")
    stale = DataStore(root)
    reference = stale.put(1, JSONCodec())
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    packed = DataStore(root)
    current = packed.put(2, JSONCodec())
    packed.persist((current,))
    with pytest.raises(ValueError, match="reopen the store"):
        stale.persist((reference,))
    root.mkdir()
    with pytest.raises(ValueError, match="Mixed checkpoint"):
        DataStore(root)


def test_packed_prune_reclaims_bytes_in_immediate_transaction(tmp_path, monkeypatch):
    monkeypatch.delenv(checkpoint_blobs.STORAGE_ENV, raising=False)
    store = DataStore(tmp_path / ".framework" / "data")
    codec = JSONCodec()
    keep = store.put({"keep": True}, codec)
    dead = store.put("discard" * 100000, codec)
    store.persist((keep, dead))
    store.storage_path.chmod(0o640)
    missing_temp = tmp_path / "missing-temp"
    monkeypatch.setenv("SQLITE_TMPDIR", str(missing_temp))
    monkeypatch.setenv("TMPDIR", str(missing_temp))
    statements, synced = [], []
    original_connect, original_fsync = sqlite3.connect, os.fsync

    def connect(*args, **kwargs):
        connection = original_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    def fsync(fd):
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        original_fsync(fd)

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(os, "fsync", fsync)
    before = store.storage_path.stat().st_size
    stats = checkpoint_blobs.prune(store.storage_path, (keep, keep))
    assert stats == {"kept": 1, "removed": 1, "bytes_before": before,
                     "bytes_after": store.storage_path.stat().st_size}
    assert stats["bytes_after"] < before
    assert "BEGIN IMMEDIATE" in statements
    vacuum, = (sql for sql in statements if sql.startswith("VACUUM"))
    assert vacuum.startswith("VACUUM INTO '")
    destination = Path(vacuum[len("VACUUM INTO '"):-1].replace("''", "'"))
    assert destination.parent == store.storage_path.parent
    assert destination in synced
    assert not destination.exists()
    assert store.storage_path.parent in synced
    assert stat.S_IMODE(store.storage_path.stat().st_mode) == 0o640
    assert checkpoint_blobs.load(store.storage_path, keep) == codec.encode({"keep": True})
    assert checkpoint_blobs.load(store.storage_path, dead) is None
    statements.clear()
    again = checkpoint_blobs.prune(store.storage_path, (keep,))
    assert again["removed"] == 0 and again["bytes_before"] == again["bytes_after"]
    assert not any(sql.startswith("VACUUM") for sql in statements)
    with pytest.raises(TypeError, match="Blob"):
        checkpoint_blobs.prune(store.storage_path, ("not a Blob",))
    assert checkpoint_blobs.load(store.storage_path, keep) is not None


def test_packed_prune_keeps_committed_deletions_when_vacuum_is_full(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    store = DataStore(tmp_path / ".framework" / "data")
    codec = JSONCodec()
    keep = store.put("keep", codec)
    dead = store.put("discard" * 100000, codec)
    store.persist((keep, dead))
    path = store.storage_path
    before = path.stat().st_size
    files_before = set(path.parent.iterdir())
    original_connect = sqlite3.connect

    class FullOnVacuum(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.startswith("VACUUM"):
                if sql == "VACUUM INTO ?":
                    destination, = args[0]
                    for suffix in ("-journal", "-wal", "-shm"):
                        Path(destination + suffix).touch()
                raise sqlite3.OperationalError("database or disk is full")
            return super().execute(sql, *args, **kwargs)

    def connect(*args, **kwargs):
        return original_connect(*args, **kwargs, factory=FullOnVacuum)

    monkeypatch.setattr(sqlite3, "connect", connect)
    stats = checkpoint_blobs.prune(path, (keep,))
    assert stats == {"kept": 1, "removed": 1, "bytes_before": before, "bytes_after": before}
    assert "database or disk is full" in caplog.text
    assert set(path.parent.iterdir()) == files_before
    assert checkpoint_blobs.load(path, keep) == codec.encode("keep")
    assert checkpoint_blobs.load(path, dead) is None


@pytest.mark.parametrize("suffix", ("", "-journal", "-wal", "-shm"))
def test_packed_prune_refuses_database_and_sidecar_symlinks(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    store = DataStore(tmp_path / ".framework" / "data")
    reference = store.put("keep", JSONCodec())
    store.persist((reference,))
    path = store.storage_path
    protected = tmp_path / "protected"
    link = path.with_name(path.name + suffix)
    if suffix:
        protected.write_bytes(b"not a SQLite sidecar")
    else:
        path.rename(protected)
    original = protected.read_bytes()
    link.symlink_to(protected)

    with pytest.raises(ValueError, match="symlink"):
        checkpoint_blobs.prune(path, ())

    assert link.is_symlink()
    assert protected.read_bytes() == original


def test_prune_missing_database_does_not_create_it(tmp_path):
    path = tmp_path / ".framework" / "data.sqlite"
    assert checkpoint_blobs.prune(path, ()) == {
        "kept": 0, "removed": 0, "bytes_before": 0, "bytes_after": 0,
    }
    assert not path.exists()


def test_collect_closure_and_compact_preserve_transitive_shared_dependencies(store):
    leaf_codec = JSONCodec("leaf/with % and 中文")
    leaf = store.put({"coordinates": [1, 2, 3]}, leaf_codec)
    middle = store.put({"leaf": leaf}, design_codec)
    live = store.put({"middle": middle, "shared": leaf}, design_codec)
    dead = store.put("discard" * 100000, leaf_codec)
    persist_if_durable(store, live, dead)
    memory_before = dict(store._memory)
    assert store.collect_closure((live, live)) == {live, middle, leaf}
    assert store._memory == memory_before
    assert store.collect_closure(()) == set()
    stats = store.compact((live,))
    assert stats["kept"] == 3 and stats["removed"] == 1
    assert stats["bytes_after"] < stats["bytes_before"]
    assert all(type(value) is int for value in stats.values())
    assert not store._durable_members and not store._durable_directories
    assert not store._checkpoint_members
    assert dead not in store._memory
    assert_missing(store, dead)
    fresh = reopen(store) if store.root is not None else store
    assert fresh.get(live) == {"middle": middle, "shared": leaf}
    assert fresh.get(middle) == {"leaf": leaf}
    assert fresh.get(leaf) == {"coordinates": [1, 2, 3]}
    assert_missing(fresh, dead)
    again = store.compact((live,))
    assert again["removed"] == 0
    assert again["bytes_before"] == again["bytes_after"]


def test_closure_failure_cannot_delete_live_dependencies(store):
    codec = JSONCodec("required/codec")
    child = store.put({"required": True}, codec)
    live = store.put({"child": child}, design_codec)
    dead = store.put({"old": True}, design_codec)
    persist_if_durable(store, live, dead)
    del store._codecs[codec.identity]
    with pytest.raises(KeyError, match="unknown codec"):
        store.collect_closure((live,))
    with pytest.raises(KeyError, match="unknown codec"):
        store.compact((live,))
    store.register(codec)
    assert store.get(child) == {"required": True}
    assert store.get(dead) == {"old": True}
    if store.root is not None:
        assert reopen(store).get(dead) == {"old": True}
    for invalid in ([live], (live, "not Blob")):
        with pytest.raises(TypeError, match="Blob"):
            store.collect_closure(invalid)


def test_compact_empty_set_removes_all_objects(store):
    reference = store.put("discard" * 10000, JSONCodec())
    persist_if_durable(store, reference)
    stats = store.compact(())
    assert stats["kept"] == 0 and stats["removed"] == 1
    assert stats["bytes_after"] < stats["bytes_before"]
    assert_missing(store, reference)
    if store.root is not None and store._checkpoint_db is None:
        assert list(store.root.iterdir()) == []


def test_directory_compaction_ignores_non_objects_and_does_not_follow_symlinks(tmp_path):
    store = DataStore(tmp_path / "objects")
    dead = store.put("dead", JSONCodec("../codec/with %"))
    store.persist((dead,))
    outside = tmp_path / "outside"
    outside_store = DataStore(outside)
    external = outside_store.put("external", JSONCodec())
    outside_store.persist((external,))
    (store.root / "linked").symlink_to(outside, target_is_directory=True)
    codec_dir = store._path_for(dead).parent.parent
    (codec_dir / "ff").symlink_to(outside, target_is_directory=True)
    (codec_dir / "notes").write_text("unrelated")
    (codec_dir / "00").mkdir()
    invalid = codec_dir / "00" / ("1" * 64)
    invalid.write_bytes(b"wrong prefix")
    linked_blob = store._path_for(dead).with_name("f" * 64)
    linked_blob.symlink_to(outside_store._path_for(external))
    stats = store.compact(())
    assert stats["removed"] == 1
    assert (codec_dir / "notes").read_text() == "unrelated"
    assert invalid.read_bytes() == b"wrong prefix"
    assert linked_blob.is_symlink()
    assert outside_store._path_for(external).read_bytes() == JSONCodec().encode("external")


def test_collect_closure_does_not_publish_staged_objects(tmp_path):
    root = tmp_path / "objects"
    store = DataStore(root)
    leaf = store.put({"leaf": True}, JSONCodec())
    reference = store.put({"leaf": leaf}, design_codec)
    assert store.collect_closure((reference,)) == {reference, leaf}
    assert not root.exists()


def test_closure_validates_bytes_and_codec_reference_contract(store):
    reference = store.put({"live": True}, JSONCodec())
    original = store._memory[reference]
    store._memory[reference] = b"corrupt"
    with pytest.raises(ValueError, match="digest mismatch"):
        store.compact((reference,))
    store._memory[reference] = original
    assert store.get(reference) == {"live": True}

    class InvalidReferences(JSONCodec):
        def references(self, value):
            return [reference]

    store.register(InvalidReferences("bad/references"))
    encoded = b"{}"
    malformed = Blob(Key(hashlib.sha256(encoded).hexdigest()), "bad/references")
    store._memory[malformed] = encoded
    with pytest.raises(TypeError, match="codec.references"):
        store.collect_closure((malformed,))


@pytest.fixture
def runtime(store):
    runtime = Runtime(root=store.root.parent if store.root is not None else None, data=store)
    yield runtime
    runtime.close()


def make_attempt(runtime, status):
    """Use the actual journal wire shape, including future nested receipts."""
    data = runtime.data
    request_child = data.put({"input": status, "large": "x" * 80000}, design_codec)
    request = data.put({"request": request_child}, design_codec)
    before = data.put({"before": status}, design_codec)
    after = data.put({"after": status}, design_codec)
    rng = data.put(RNGReceipt(before, after, runtime.scientific_contract), design_codec)
    result = data.put({"result": status, "large": "y" * 80000}, design_codec)
    evidence = data.put({"evidence": status}, design_codec)
    reconciliation = data.put({"receipt": evidence}, design_codec)
    inputs = data.put({"inputs": status}, design_codec)
    key = data.put({"key": status}, design_codec)
    external = data.put({"external": status}, design_codec)
    future = data.put({"future": status}, design_codec)
    roots = (request, before, rng, result, reconciliation, inputs, key, external, future)
    persist_if_durable(data, *roots)
    row = {
        "status": status, "component": "fixture", "boundary": "prediction",
        "request": _blob_record(request), "before": _blob_record(before),
        "rng": _blob_record(rng), "result": _blob_record(result),
        "reconciliation": _blob_record(reconciliation),
        "key": _blob_record(key), "inputs": _blob_record(inputs),
        "references": [_blob_record(external)],
        "future_receipts": {"nested": [None, _blob_record(future)]},
    }
    runtime._write("attempt", status, row)
    return roots, {"before": before, "after": after, "rng": rng,
                   "request": request, "result": result}


def test_runtime_compaction_keeps_frontier_rng_work_and_every_uncertain_receipt(runtime):
    data = runtime.data
    historical = runtime.save("historical", {"large": "history" * 100000})
    attempts = {status: make_attempt(runtime, status)
                for status in ("completed", "failed", "issued", "unknown", "reserved")}
    work_child = data.put({"work": "input"}, design_codec)
    work_payload = data.put({"work": work_child}, design_codec)
    work_rng = data.put({"work": "entry rng"}, design_codec)
    persist_if_durable(data, work_payload, work_rng)
    runtime._write("work", "search", {"payload": _blob_record(work_payload),
                                      "rng": _blob_record(work_rng)})
    extra = data.put({"extra": "worker receipt"}, design_codec)
    persist_if_durable(data, extra)
    # A terminal result explicitly referenced by the frontier remains live.
    kept_result = attempts["completed"][1]["result"]
    frontier = runtime.save("frontier", {"result": kept_result, "step": 4})
    expected_roots = [frontier, work_payload, work_rng, extra]
    for status, (roots, refs) in attempts.items():
        expected_roots.extend(roots if status not in ("completed", "failed")
                              else (refs["before"], refs["rng"]))
    expected = data.collect_closure(tuple(expected_roots))
    all_before = set(data._memory)
    rows_before = runtime._records("attempt")
    stats = runtime.compact_storage(keep_checkpoints=iter(("frontier",)),
                                    extra_blobs=iter((extra,)))
    assert stats["kept"] == len(expected)
    assert stats["removed"] == len(all_before - expected)
    assert stats["bytes_after"] < stats["bytes_before"]
    assert runtime.load("historical") is None
    assert runtime.load("frontier") == {"result": kept_result, "step": 4}
    assert runtime._records("attempt") == rows_before
    assert set(runtime._records("checkpoint")) == {"frontier"}
    fresh = reopen(data) if data.root is not None else data
    for reference in expected:
        fresh.get(reference)
    for reference in all_before - expected:
        assert_missing(fresh, reference)
        assert_missing(data, reference)
    assert_missing(fresh, historical)
    for status in ("completed", "failed"):
        assert runtime._terminal_rng(rows_before[status]) == {"after": status}
    if data.root is not None:
        framework_root = runtime.root
        contract = runtime.scientific_contract
        runtime.close()
        with Runtime(root=framework_root, data=fresh, scientific_contract=contract,
                     retention="resume", require_existing=True) as resumed:
            assert resumed.load("frontier") == {"result": kept_result, "step": 4}
            assert resumed._records("attempt") == rows_before


def test_runtime_default_compaction_keeps_all_checkpoints_and_terminal_history(runtime):
    first = runtime.save("first", {"checkpoint": 1})
    second = runtime.save("second", {"checkpoint": 2})
    roots, _ = make_attempt(runtime, "completed")
    orphan = runtime.data.put({"orphan": "z" * 100000}, design_codec)
    persist_if_durable(runtime.data, orphan)
    stats = runtime.compact_storage()
    assert stats["removed"] == 1
    assert set(runtime._records("checkpoint")) == {"first", "second"}
    fresh = reopen(runtime.data) if runtime.data.root is not None else runtime.data
    for reference in fresh.collect_closure((first, second, *roots)):
        fresh.get(reference)
    assert_missing(fresh, orphan)


def test_runtime_explicit_empty_checkpoint_set_removes_all_checkpoints(runtime):
    runtime.save("only", {"checkpoint": "discard" * 10000})
    assert runtime.compact_storage(keep_checkpoints=())["removed"] == 1
    assert runtime.load("only") is None


def test_runtime_failed_closure_rolls_back_checkpoint_deletion(runtime):
    codec = JSONCodec("unregistered/child")
    child = runtime.data.put({"child": True}, codec)
    runtime.save("frontier", {"child": child})
    runtime.save("history", {"old": True})
    before = runtime._records("checkpoint")
    del runtime.data._codecs[codec.identity]
    with pytest.raises(KeyError, match="unknown codec"):
        runtime.compact_storage(keep_checkpoints=("frontier",))
    assert runtime._records("checkpoint") == before
    runtime.data.register(codec)
    assert runtime.load("history") == {"old": True}
    with pytest.raises(TypeError, match="Blob"):
        runtime.compact_storage(keep_checkpoints=(), extra_blobs=("bad",))
    assert runtime._records("checkpoint") == before


def test_runtime_retention_metadata_is_separate_from_existing_scientific_contract(tmp_path, monkeypatch):
    monkeypatch.delenv(checkpoint_blobs.STORAGE_ENV, raising=False)
    root = tmp_path / ".framework"
    with Runtime(root=root, retention="normal") as runtime:
        runtime.save("frontier", {"state": "accepted"})
        contract = runtime._read("meta", "contract")
        assert runtime.retention_mode == "normal"
        assert runtime._read("meta", "retention") == {"mode": "normal"}
        # Simulate an existing journal created before retention metadata existed.
        with runtime._connection:
            runtime._connection.execute("DELETE FROM records WHERE kind='meta' AND name='retention'")
    for mode in ("resume", "durable", "normal"):
        with Runtime(root=root, require_existing=True, retention=mode) as runtime:
            assert runtime._read("meta", "contract") == contract
            assert runtime.retention_mode == mode
            assert runtime._read("meta", "retention") == {"mode": mode}
            assert runtime.load("frontier") == {"state": "accepted"}
    with pytest.raises(ValueError, match="retention mode"):
        Runtime(root=root, retention="bad")


def test_runtime_compaction_vacuums_journal_only_when_checkpoint_rows_removed(tmp_path, monkeypatch):
    monkeypatch.delenv(checkpoint_blobs.STORAGE_ENV, raising=False)
    with Runtime(root=tmp_path / ".framework") as runtime:
        runtime.save("old", {"old": True})
        runtime.save("frontier", {"current": True})
        statements = []
        runtime._connection.set_trace_callback(statements.append)
        runtime.compact_storage(keep_checkpoints=("frontier",))
        assert "VACUUM" in statements
        statements.clear()
        runtime.compact_storage(keep_checkpoints=("frontier",))
        assert "VACUUM" not in statements


def test_real_work_entry_can_rebind_after_storage_compaction(runtime):
    runtime.preflight(())
    history = runtime.history
    with runtime.bind("work", history, entry=None):
        runtime.save("frontier", {"step": 1})
    runtime.compact_storage(keep_checkpoints=("frontier",))
    if runtime.data.root is not None:
        runtime.data._memory.clear()
    with runtime.bind("work", history, entry=None):
        assert runtime.load("frontier") == {"step": 1}


def test_closed_runtime_cannot_compact_storage(runtime):
    reference = runtime.save("frontier", {"current": True})
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.compact_storage(keep_checkpoints=())
    assert runtime.data.get(reference) == {"current": True}

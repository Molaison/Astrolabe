from __future__ import annotations

import csv
import os
import pytest

from astrolabe.runtime_support import ResourceOwner, atomic_text_writer, ordered_cpu_overlap


def test_resource_owner_deduplicates_identity_and_continues_after_failure(caplog):
    calls = []

    class Resource:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def __eq__(self, other):
            return True

        __hash__ = None

        def shutdown(self):
            calls.append(self.name)
            if self.fail:
                raise RuntimeError("cleanup failed")

        def close(self):
            pytest.fail("shutdown takes precedence")

    class CloseOnly:
        def close(self):
            calls.append("close")

    owner = ResourceOwner()
    first, second, third = Resource("first", True), Resource("second"), CloseOnly()
    for obj, label in [(first, "first"), (first, "alias"), (second, "second"), (third, "third"), (None, "none")]:
        owner.add(obj, label)
    owner.close()
    owner.close()
    assert calls == ["first", "second", "close"]
    assert "cleanup failed" in caplog.text


def test_overlap_earlier_worker_error_precedes_later_evaluator_error():
    def evaluate(value):
        if value == 1:
            raise ValueError("evaluator 1")
        return value
    def finalize(value):
        raise RuntimeError("finalize 0")
    with pytest.raises(RuntimeError, match="finalize 0"):
        ordered_cpu_overlap([0, 1, 2], evaluate, finalize, max_workers=1)


def test_overlap_does_not_evaluate_after_observed_failure():
    seen = []
    def evaluate(value):
        seen.append(value)
        return value
    def finalize(value):
        if value == 0:
            raise RuntimeError("first")
        return value
    with pytest.raises(RuntimeError, match="first"):
        ordered_cpu_overlap(range(10), evaluate, finalize, max_workers=1, max_in_flight=2)
    assert seen == [0, 1]


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_atomic_failure_preserves_old_file_and_cleans_temp(tmp_path, monkeypatch, failure):
    path = tmp_path / "output.txt"
    path.write_text("old data", encoding="utf-8")
    if failure == "replace":
        def fail_replace(src, dst):
            assert os.path.dirname(src) == str(tmp_path)
            assert os.fspath(dst) == str(path)
            raise OSError("replace failed")
        monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="failed"):
        with atomic_text_writer(path) as handle:
            handle.write("incomplete data")
            if failure == "write":
                raise OSError("write failed")
    assert path.read_text(encoding="utf-8") == "old data"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_relative_symlink_updates_target_and_keeps_link(tmp_path, monkeypatch):
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    target = target_dir / "scores.csv"
    target.write_text("step,score\n0,1\n", encoding="utf-8")
    target.chmod(0o640)
    link = tmp_path / "scores.csv"
    link.symlink_to("targets/scores.csv")
    monkeypatch.chdir(tmp_path)
    with atomic_text_writer("scores.csv", newline="") as handle:
        csv.writer(handle).writerows([["step", "score"], [1, 2]])
    assert link.is_symlink()
    assert os.readlink(link) == "targets/scores.csv"
    assert target.stat().st_mode & 0o777 == 0o640
    with link.open(newline="", encoding="utf-8") as handle:
        assert list(csv.reader(handle)) == [["step", "score"], ["1", "2"]]
    assert list(target_dir.iterdir()) == [target]


def test_atomic_close_failure_keeps_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "scores.csv"
    path.write_text("old\n", encoding="utf-8")
    original_fdopen = os.fdopen
    class FailingClose:
        def __init__(self, handle):
            self.handle = handle
        def __enter__(self):
            return self.handle
        def __exit__(self, *exc):
            self.handle.close()
            raise OSError("close failed")
    monkeypatch.setattr(os, "fdopen", lambda *args, **kwargs: FailingClose(original_fdopen(*args, **kwargs)))
    with pytest.raises(OSError, match="close failed"):
        with atomic_text_writer(path) as handle:
            handle.write("new\n")
    assert path.read_text(encoding="utf-8") == "old\n"
    assert list(tmp_path.iterdir()) == [path]

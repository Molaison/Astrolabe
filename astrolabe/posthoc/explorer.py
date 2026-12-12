"""Read-only views of explicitly supplied Astrolabe runs and their public reports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import NamedTuple

from astrolabe.posthoc.io_utils import _STRUCT_RE, iter_scores_csv_rows
from astrolabe.utils.run_dirs import parse_run_dir_index

_STATUS_FIELDS = {
    "execution_audit.json": "terminal_status",
    "execution.json": "state",
    "provenance.json": "state",
}
_REPORTS = ("scores.csv", *_STATUS_FIELDS)
_MAX_RUNS = 256
_MAX_ENTRIES = 4096
_MAX_BYTES = 8 * 1024 * 1024
_MAX_CELLS = 200_000
_MAX_ROWS = 10_000
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _token(value) -> str:
    return hashlib.blake2b(os.fsencode(str(value)), digest_size=16).hexdigest()


class _Stamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime: int
    ctime: int


def _stamp(info: os.stat_result) -> _Stamp:
    return _Stamp(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _directory(path: Path):
    """Pin each component; a renamed parent must not redirect a report read."""
    fd = os.open(path.anchor, _DIRECTORY)
    try:
        for part in path.parts[1:]:
            child = os.open(part, _DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _listing(fd: int, *, directories: bool = False) -> list[str]:
    # mkdir can leave size, mtime_ns and ctime_ns identical within a clock tick.
    names = []
    with os.scandir(fd) as entries:
        for index, entry in enumerate(entries):
            if index >= _MAX_ENTRIES:
                raise ValueError("Directory entry limit exceeded; provide a narrower root")
            if entry.name.startswith("."):
                continue
            if not directories or entry.is_dir(follow_symlinks=False):
                names.append(entry.name)
    return names


def _regular(fd: int, name: str) -> _Stamp:
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Not a regular file")
    return _stamp(info)


def _inventory(run: Path) -> tuple[dict[Path, _Stamp], list[str]]:
    files = {}
    warnings = set()
    with _directory(run) as fd:
        for name in _REPORTS:
            try:
                files[run / name] = _regular(fd, name)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                warnings.add(f"{name}: unreadable or not a regular file")
        if not os.access("structures", os.F_OK, dir_fd=fd, follow_symlinks=False):
            return files, sorted(warnings)
    structures = run / "structures"
    for folder in (structures, structures / "by-sha256"):
        try:
            with _directory(folder) as fd:
                names = _listing(fd)
                for name in names:
                    if folder == structures:
                        if not _STRUCT_RE.fullmatch(name):
                            continue
                    elif not re.fullmatch(r"[0-9a-f]{64}\.(cif|pdb|ent)", name):
                        continue
                    try:
                        info = _regular(fd, name)
                        if info.size:
                            files[folder / name] = info
                        else:
                            warnings.add("Empty structure skipped")
                    except (OSError, ValueError):
                        warnings.add("Unreadable or non-regular structure skipped")
                if "by-sha256" not in names:
                    break
        except FileNotFoundError:
            break
        except (OSError, ValueError):
            warnings.add("Structure inventory incomplete or unsafe")
            break
    return files, sorted(warnings)


def _read(path: Path, expected: _Stamp, limit: int = _MAX_BYTES) -> bytes:
    if expected.size > limit:
        raise ValueError(f"{path.name}: read budget exceeded; select fewer or smaller inputs")
    with _directory(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            if _stamp(os.fstat(fd)) != expected:
                raise ValueError("Report changed before reading")
            data = stream.read(expected.size + 1)
            if len(data) != expected.size or _regular(parent, path.name) != expected:
                raise ValueError("Report changed during reading")
    return data


def _state(path: Path, stamp: _Stamp) -> tuple[str, int]:
    report = json.loads(_read(path, stamp).decode("utf-8"))
    state = report.get(_STATUS_FIELDS[path.name]) if isinstance(report, dict) else None
    if not isinstance(state, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", state):
        raise ValueError("Missing or invalid state")
    attempts = report.get("attempts") if path.name == "execution.json" else None
    unknown = sum(isinstance(item, dict) and item.get("status") == "unknown"
                  for item in attempts) if isinstance(attempts, list) else 0
    return state, unknown


def _history(path: Path, stamp: _Stamp) -> tuple[list[dict], list[str], bool]:
    source = _read(path, stamp).decode("utf-8")
    history = []
    warnings = set()
    complete = source.endswith(("\n", "\r"))
    if not complete:
        source = source[:source.rfind("\n") + 1]
        warnings.add("scores.csv: incomplete final record omitted")
    cells = 0
    for row, values in iter_scores_csv_rows(path, snapshot=source):
        cells += len(values)
        if cells > _MAX_CELLS or len(history) >= _MAX_ROWS:
            warnings.add("scores.csv: history exceeds display limit; no partial totals shown")
            return [], sorted(warnings), False
        step = values.pop("step")
        stage = values.pop("stage", None)
        accepted = values.pop("accepted", None)
        if accepted is not None and not isinstance(accepted, bool):
            warnings.add("scores.csv: invalid acceptance value")
            accepted = None
        metrics, sequences = {}, {}
        for key, value in values.items():
            if key.startswith("/") or key == "note":
                continue
            if key.endswith("_sequence") and isinstance(value, str) and "/" not in value:
                sequences[key] = value
            elif type(value) in (int, float):
                if isinstance(value, float) and not math.isfinite(value):
                    warnings.add("scores.csv: non-finite value omitted")
                else:
                    metrics[key] = value
        history.append({
            "row": row, "step": step,
            "stage": str(stage) if stage is not None and "/" not in str(stage) else None,
            "accepted": accepted, "metrics": metrics, "sequences": sequences,
        })
    if not history:
        warnings.add("scores.csv: no complete assessments")
    return history, sorted(warnings), complete


class RunCatalog:
    """Index only the selected runs, batch directories, output roots or demo roots."""

    def __init__(self, paths: list[Path]):
        if not paths or len(paths) > _MAX_RUNS:
            raise ValueError(f"Provide between 1 and {_MAX_RUNS} input directories")
        self._roots = tuple(dict.fromkeys(Path(os.path.abspath(p)) for p in paths))
        self._lock = RLock()
        self._state = lru_cache(maxsize=3 * _MAX_RUNS)(_state)
        self._history = lru_cache(maxsize=4)(_history)
        self._summaries = {}
        self._artifacts = {}
        # Discover at first use so a fresh snapshot does not scan its inputs twice.
        self._runs: dict[str, Path] = {}

    def _discover(self) -> dict[str, Path]:
        runs = set()
        inspected = 0
        for index, root in enumerate(self._roots, 1):
            try:
                with _directory(root) as fd:
                    if parse_run_dir_index(root.name) is not None:
                        runs.add(root)
                        continue
                    children = _listing(fd, directories=True)
                    if "raw" in children:
                        root = root / "raw"
                        with _directory(root) as raw:
                            children = _listing(raw, directories=True)
                        explicit = False
                    else:
                        explicit = any(os.access(name, os.F_OK, dir_fd=fd, follow_symlinks=False)
                                       for name in _REPORTS)
                inspected += len(children)
                if inspected > _MAX_ENTRIES:
                    raise ValueError("Too many input directories; provide a narrower root")
                direct = [root / name for name in children if parse_run_dir_index(name) is not None]
                if direct:
                    runs.update(direct)
                    continue
                if explicit:
                    runs.add(root)
                    continue
                for name in children:
                    child = root / name
                    with _directory(child) as fd:
                        nested = _listing(fd, directories=True)
                    inspected += len(nested)
                    if inspected > _MAX_ENTRIES:
                        raise ValueError("Too many input directories; provide a narrower root")
                    runs.update(child / n for n in nested if parse_run_dir_index(n) is not None)
            except OSError as exc:
                raise ValueError(f"Input {index}: missing, inaccessible or unsafe directory") from exc
        if len(runs) > _MAX_RUNS:
            raise ValueError(f"More than {_MAX_RUNS} runs; provide a narrower root")
        self._sources = {run: next(i for i, root in enumerate(self._roots, 1)
                                   if run.is_relative_to(root)) for run in runs}

        def order(run: Path):
            # Only explicitly supplied reports can lack a numeric run prefix.
            index = parse_run_dir_index(run)
            position = index if index is not None else math.inf
            return self._sources[run], str(run.parent), position, run.name

        return {_token(run): run for run in sorted(runs, key=order)}

    def overview(self) -> list[dict]:
        """Rediscover run directories, including failed runs with no scores."""
        return self._refresh(detail=False)

    def snapshot(self) -> list[dict]:
        """Rediscover and project all run details in one pass, without a summary pre-read."""
        return self._refresh(detail=True)

    def _refresh(self, *, detail: bool) -> list[dict]:
        with self._lock:
            current = self._discover()
            for removed in self._runs.keys() - current.keys():
                self._summaries.pop(removed, None)
                self._artifacts.pop(removed, None)
            self._runs = current
            return [deepcopy(self._project(key, detail=detail)) for key in self._runs]

    def detail(self, run_id: str) -> dict:
        with self._lock:
            if not self._runs:
                self._runs = self._discover()
            return deepcopy(self._project(run_id, detail=True))

    def _status(self, run: Path, files: dict, warnings: list[str]) -> str:
        states = set()
        for name in _STATUS_FIELDS:
            path = run / name
            if path in files:
                try:
                    state, unknown = self._state(path, files[path])
                    states.add(state)
                    if unknown:
                        warnings.append(f"execution.json: {unknown} attempt(s) with unknown outcome; do not retry blindly")
                except (ValueError, OSError, RecursionError):
                    warnings.append(f"{name}: invalid, changing or oversized report")
        if not states:
            warnings.append("No public run status")
        elif len(states) > 1:
            warnings.append("Conflicting public run statuses")
        return next(iter(states)) if len(states) == 1 else "unknown"

    def _project(self, run_id: str, *, detail: bool) -> dict:
        run = self._runs[run_id]
        try:
            files, warnings = _inventory(run)
        except OSError:
            raise KeyError(run_id) from None
        revision = _token((run_id, sorted(files.items()), warnings))
        cached = self._summaries.get(run_id)
        if not detail and cached and cached["revision"] == revision:
            return cached

        status = self._status(run, files, warnings)
        scores = run / "scores.csv"
        history = []
        complete = False
        if scores not in files:
            warnings.append("scores.csv unavailable")
        elif files[scores].size > _MAX_BYTES:
            warnings.append("scores.csv exceeds the 8 MiB read limit")
        else:
            try:
                history, notes, complete = self._history(scores, files[scores])
                warnings.extend(notes)
            except (ValueError, OSError, csv.Error):
                warnings.append("scores.csv: malformed or changed during reading")

        counts = Counter(row["step"] for row in history)
        if any(count > 1 for count in counts.values()):
            warnings.append("Repeated steps: step-only structures cannot identify an assessment")
        summary = {
            "id": run_id, "name": run.name, "batch": run.parent.name,
            "source": self._sources[run], "input": self._roots[self._sources[run] - 1].name,
            "status": status,
            "rows": len(history), "last_step": history[-1]["step"] if history else None,
            "updated": max((info.mtime / 1e9 for info in files.values()), default=None),
            "revision": revision, "latest": history[-1]["metrics"] if history else {},
            "warnings": warnings,
        }
        self._summaries[run_id] = summary
        if not detail:
            return summary

        artifacts = []
        allowed = {}
        by_step = defaultdict(list)
        for path, stamp in sorted(files.items()):
            if path.name in _STATUS_FIELDS or (path == scores and not complete):
                continue
            artifact_id = _token((path, stamp))
            allowed[artifact_id] = (path, stamp)
            reference = {"id": artifact_id, "label": path.name}
            artifacts.append({**reference, "kind": "scores" if path == scores else "structure"})
            match = _STRUCT_RE.fullmatch(path.name)
            if complete and match and counts[int(match[1])] == 1:
                by_step[int(match[1])].append(reference)
        self._artifacts[run_id] = allowed
        rows = [{**row, "structures": by_step.get(row["step"], [])} for row in history]
        return {**summary, "history": rows, "artifacts": artifacts}

    def read_artifact(self, run_id: str, artifact_id: str, limit: int = _MAX_BYTES) -> tuple[str, bytes]:
        """Pin directories and the original identity through the entire transfer."""
        with self._lock:
            path, registered = self._artifacts[run_id][artifact_id]
        return path.name, _read(path, registered, limit)

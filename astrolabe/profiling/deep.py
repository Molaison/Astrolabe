"""Deep hotspot profiler (function-level cProfile and line-level attribution).

Pure Python standard-library implementation. Supports on-demand profiling,
env-controlled stage filtering, slow-stage auto-emission, `.pstats` parsing,
and JSON-serializable hotspot payloads suitable for resident daemon IPC.
"""

from __future__ import annotations

import cProfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import fnmatch
import io
import json
import linecache
import math
import os
from pathlib import Path
import pstats
import socket
import sys
import sysconfig
import threading
import time
from typing import Any
import warnings

from .core import (
    _release_cprofile_owner,
    _try_acquire_cprofile_owner,
    active_session_directory,
    event as core_event,
)

SCHEMA_VERSION = 1

ENV_DEEP_MODE = "ASTROLABE_PROFILE_DEEP"
ENV_DEEP_STAGES = "ASTROLABE_PROFILE_DEEP_STAGES"
ENV_DEEP_SLOW_MS = "ASTROLABE_PROFILE_SLOW_MS"

_VALID_MODES = frozenset({"function", "line", "auto"})
_DISABLED_VALUES = frozenset({"", "0", "false", "off", "no", "none"})
_DEFAULT_AUTO_SLOW_MS = 100.0

_THIS_FILE = os.path.normcase(os.path.abspath(__file__))
_PROFILING_DIR = os.path.normcase(os.path.dirname(_THIS_FILE))
_WRITE_LOCK = threading.Lock()


def _build_stdlib_prefixes() -> tuple[str, ...]:
    prefixes: set[str] = set()
    try:
        paths = sysconfig.get_paths()
        for key in ("stdlib", "platstdlib"):
            value = paths.get(key)
            if value:
                prefixes.add(os.path.normcase(os.path.abspath(value)))
    except Exception:
        pass
    os_file = getattr(os, "__file__", None)
    if os_file:
        prefixes.add(os.path.normcase(os.path.dirname(os.path.abspath(os_file))))
    return tuple(sorted(prefixes))


_STDLIB_PREFIXES = _build_stdlib_prefixes()


def _warn(message: str) -> None:
    try:
        warnings.warn(f"Astrolabe deep profiling: {message}", RuntimeWarning, stacklevel=3)
    except Exception:
        pass


def _is_internal_profiler_path(filename: str) -> bool:
    if not filename:
        return True
    norm = os.path.normcase(os.path.abspath(filename)) if not filename.startswith("<") else filename
    if norm == _THIS_FILE:
        return True
    if norm.startswith(_PROFILING_DIR + os.sep):
        base = os.path.basename(norm)
        if base in {"deep.py", "stages.py", "core.py"}:
            return True
    return False


def _is_stdlib_path(filename: str) -> bool:
    if not filename or filename == "~" or filename.startswith("<"):
        return True
    if _is_internal_profiler_path(filename):
        return True
    norm = os.path.normcase(os.path.abspath(filename))
    parts = norm.split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return False
    for prefix in _STDLIB_PREFIXES:
        if norm == prefix or norm.startswith(prefix + os.sep):
            return True
    return False


def _matches_include_paths(filename: str, include_paths: tuple[str, ...]) -> bool:
    if not include_paths:
        return True
    if not filename or filename == "~" or filename.startswith("<"):
        return False
    norm = os.path.normcase(os.path.abspath(filename))
    for pattern in include_paths:
        if norm == pattern or norm.startswith(pattern + os.sep) or pattern in norm:
            return True
    return False


def _normalize_include_paths(include_paths: Sequence[str | os.PathLike[str]] | None) -> tuple[str, ...]:
    if not include_paths:
        return ()
    result: list[str] = []
    for item in include_paths:
        text = os.fspath(item)
        if not text:
            continue
        if os.path.isabs(text) or os.path.exists(text):
            result.append(os.path.normcase(os.path.abspath(text)))
        else:
            result.append(os.path.normcase(text))
    return tuple(result)


def _stage_matches_env_filter(label: str) -> bool:
    raw = os.environ.get(ENV_DEEP_STAGES, "").strip()
    if not raw:
        return True
    patterns = [token.strip() for token in raw.split(",") if token.strip()]
    if not patterns:
        return True
    return any(label == pat or fnmatch.fnmatchcase(label, pat) for pat in patterns)


def resolve_deep_mode(mode: str | bool | None = None, *, label: str | None = None) -> str | None:
    """Resolve effective deep profiling mode ('function', 'line', 'auto', or None)."""
    if mode is False:
        return None
    if mode is True:
        return "function"
    if mode is not None:
        normalized = str(mode).strip().lower()
        if normalized in _DISABLED_VALUES:
            return None
        if normalized not in _VALID_MODES:
            raise ValueError(
                f"Invalid deep profiling mode {mode!r}; expected one of {sorted(_VALID_MODES)} or '0'"
            )
        return normalized

    raw = os.environ.get(ENV_DEEP_MODE, "").strip().lower()
    if raw in _DISABLED_VALUES:
        return None
    if raw not in _VALID_MODES:
        _warn(f"ignoring unrecognized {ENV_DEEP_MODE}={raw!r}")
        return None
    if label is not None and not _stage_matches_env_filter(label):
        return None
    return raw


def resolve_slow_threshold_ms(
    slow_threshold_ms: float | None = None,
    *,
    mode: str | None = None,
) -> float | None:
    """Resolve slow-stage emission threshold in milliseconds."""
    if slow_threshold_ms is not None:
        if isinstance(slow_threshold_ms, bool) or not isinstance(slow_threshold_ms, (int, float)):
            raise ValueError("slow_threshold_ms must be a non-negative finite number")
        value = float(slow_threshold_ms)
        if not math.isfinite(value) or value < 0:
            raise ValueError("slow_threshold_ms must be a non-negative finite number")
        return value

    raw = os.environ.get(ENV_DEEP_SLOW_MS, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            _warn(f"ignoring invalid {ENV_DEEP_SLOW_MS}={raw!r}")
        else:
            if math.isfinite(value) and value >= 0:
                return value
            _warn(f"ignoring non-finite/negative {ENV_DEEP_SLOW_MS}={raw!r}")

    if mode == "auto":
        return _DEFAULT_AUTO_SLOW_MS
    return None


def is_deep_env_enabled(label: str | None = None) -> bool:
    """Fast check for whether env-driven deep profiling should activate."""
    raw = os.environ.get(ENV_DEEP_MODE)
    if not raw:
        return False
    normalized = raw.strip().lower()
    if normalized in _DISABLED_VALUES or normalized not in _VALID_MODES:
        return False
    if label is not None and not _stage_matches_env_filter(label):
        return False
    return True


def _source_snippet(filename: str, lineno: int) -> str:
    if not filename or filename == "~" or filename.startswith("<") or lineno <= 0:
        return ""
    try:
        return linecache.getline(filename, lineno).strip()
    except Exception:
        return ""


def format_location(filename: str, lineno: int, funcname: str) -> str:
    """Canonical ``file:line (function)`` hotspot location string."""
    return f"{filename}:{lineno} ({funcname})"


@dataclass
class DeepProfileResult:
    """Serializable hotspot payload produced by a deep profiling scope."""

    label: str
    mode: str
    elapsed_ms: float
    slow_threshold_ms: float | None
    exceeded_threshold: bool
    emitted: bool
    hotspots: list[dict[str, Any]]
    ts_ns: int
    pid: int
    tid: int
    hostname: str
    output_path: str | None = None
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "deep_hotspot",
            "label": self.label,
            "mode": self.mode,
            "elapsed_ms": self.elapsed_ms,
            "slow_threshold_ms": self.slow_threshold_ms,
            "exceeded_threshold": self.exceeded_threshold,
            "emitted": self.emitted,
            "ts_ns": self.ts_ns,
            "pid": self.pid,
            "tid": self.tid,
            "hostname": self.hostname,
            "output_path": self.output_path,
            "skipped_reason": self.skipped_reason,
            "hotspots": list(self.hotspots),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeepProfileResult:
        return cls(
            label=str(data.get("label", "")),
            mode=str(data.get("mode", "function")),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            slow_threshold_ms=(
                None if data.get("slow_threshold_ms") is None
                else float(data["slow_threshold_ms"])
            ),
            exceeded_threshold=bool(data.get("exceeded_threshold", True)),
            emitted=bool(data.get("emitted", False)),
            hotspots=[dict(row) for row in data.get("hotspots", []) if isinstance(row, Mapping)],
            ts_ns=int(data.get("ts_ns", 0)),
            pid=int(data.get("pid", 0)),
            tid=int(data.get("tid", 0)),
            hostname=str(data.get("hostname", "")),
            output_path=data.get("output_path"),
            skipped_reason=data.get("skipped_reason"),
        )


def write_deep_hotspot(
    payload: Mapping[str, Any] | DeepProfileResult,
    output_dir: str | os.PathLike[str],
    *,
    filename: str = "deep_hotspots.jsonl",
) -> Path:
    """Append a serialized deep hotspot payload to ``output_dir/deep_hotspots.jsonl``.

    Parent processes can call this directly on payloads returned over IPC from
    resident daemons (such as RF3/Mol1 daemons).
    """
    data = payload.to_dict() if isinstance(payload, DeepProfileResult) else dict(payload)
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    line = json.dumps(data, ensure_ascii=True, allow_nan=False, default=str) + "\n"
    with _WRITE_LOCK:
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line)
    return target


def _extract_cprofile_hotspots(
    stats_obj: pstats.Stats,
    *,
    elapsed_ms: float | None = None,
    top_n: int = 30,
    include_paths: tuple[str, ...] = (),
    exclude_stdlib: bool = False,
    source_tag: str = "deep.function",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (filename, lineno, funcname), values in stats_obj.stats.items():
        prim_calls, total_calls, tottime, cumtime, _callers = values
        if filename == _THIS_FILE or _is_internal_profiler_path(filename):
            continue
        if filename == "~" and ("cProfile" in funcname or funcname.endswith(".disable>")):
            continue
        if include_paths and not _matches_include_paths(filename, include_paths):
            continue
        if exclude_stdlib and _is_stdlib_path(filename):
            continue
        tottime_ms = float(tottime) * 1000.0
        cumtime_ms = float(cumtime) * 1000.0
        pct = (
            (cumtime_ms / elapsed_ms) * 100.0
            if elapsed_ms is not None and elapsed_ms > 0
            else None
        )
        entry: dict[str, Any] = {
            "source": source_tag,
            "location": format_location(filename, int(lineno), funcname),
            "filename": filename,
            "lineno": int(lineno),
            "function": funcname,
            "ncalls": int(total_calls),
            "prim_calls": int(prim_calls),
            "tottime_ms": round(tottime_ms, 6),
            "cumtime_ms": round(cumtime_ms, 6),
            "source_line": _source_snippet(filename, int(lineno)),
        }
        if pct is not None:
            entry["pct_of_stage"] = round(min(100.0, pct), 4)
        rows.append(entry)

    rows.sort(
        key=lambda item: (
            -item["cumtime_ms"],
            -item["tottime_ms"],
            item["filename"],
            item["lineno"],
            item["function"],
        )
    )
    return rows[: max(1, int(top_n))] if top_n is not None else rows


def parse_pstats_file(
    path: str | os.PathLike[str],
    *,
    top_n: int = 50,
    exclude_stdlib: bool = False,
) -> list[dict[str, Any]]:
    """Parse one ``.pstats`` file into ranked ``file:line (function)`` hotspots."""
    return parse_pstats_files([path], top_n=top_n, exclude_stdlib=exclude_stdlib)


def parse_pstats_files(
    paths: Iterable[str | os.PathLike[str]],
    *,
    top_n: int = 50,
    exclude_stdlib: bool = False,
) -> list[dict[str, Any]]:
    """Aggregate one or more ``.pstats`` files into ranked hotspot entries."""
    path_list = [str(Path(p)) for p in paths]
    if not path_list:
        return []
    stream = io.StringIO()
    merged = pstats.Stats(path_list[0], stream=stream)
    for extra in path_list[1:]:
        merged.add(extra)
    total_tt_ms = float(getattr(merged, "total_tt", 0.0)) * 1000.0
    return _extract_cprofile_hotspots(
        merged,
        elapsed_ms=total_tt_ms if total_tt_ms > 0 else None,
        top_n=top_n,
        exclude_stdlib=exclude_stdlib,
        source_tag="pstats",
    )


class DeepProfiler:
    """Context manager for on-demand or threshold-triggered deep hotspot profiling."""

    def __init__(
        self,
        label: str,
        *,
        mode: str | bool | None = None,
        slow_threshold_ms: float | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        top_n: int = 30,
        include_paths: Sequence[str | os.PathLike[str]] | None = None,
        exclude_stdlib: bool | None = None,
        emit_to_session: bool = True,
    ) -> None:
        self.label = str(label)
        self._requested_mode = mode
        self._requested_threshold = slow_threshold_ms
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.top_n = max(1, int(top_n))
        self._include_paths = _normalize_include_paths(include_paths)
        self._requested_exclude_stdlib = exclude_stdlib
        self._emit_to_session = bool(emit_to_session)

        self.effective_mode: str | None = None
        self.slow_threshold_ms: float | None = None
        self.active: bool = False
        self.result: DeepProfileResult | None = None

        self._wall_start_ns: int = 0
        self._mono_start_ns: int = 0
        self._skipped_reason: str | None = None
        self._cprofiler: cProfile.Profile | None = None
        # Nested ``with`` on the same instance must not enable cProfile twice.
        self._enter_depth: int = 0
        self._trace_fn: Any = None

        # Line-mode tracer state
        self._prev_trace = None
        self._caller_frame = None
        self._prev_caller_trace = None
        self._prev_caller_trace_lines: bool = True
        self._line_stack: list[list[Any]] = []
        self._line_stats: dict[tuple[str, int, str], list[int]] = {}
        self._target_file_cache: dict[str, bool] = {}

    def _is_target_file(self, filename: str) -> bool:
        cached = self._target_file_cache.get(filename)
        if cached is not None:
            return cached
        if _is_internal_profiler_path(filename):
            matched = False
        elif self._include_paths:
            matched = _matches_include_paths(filename, self._include_paths)
        elif self._exclude_stdlib():
            matched = not _is_stdlib_path(filename)
        else:
            matched = bool(filename) and filename != "~" and not filename.startswith("<")
        self._target_file_cache[filename] = matched
        return matched

    def _exclude_stdlib(self) -> bool:
        if self._requested_exclude_stdlib is not None:
            return bool(self._requested_exclude_stdlib)
        return self.effective_mode == "line"

    def _find_caller_frame(self):
        frame = sys._getframe(2)
        while frame is not None:
            filename = frame.f_code.co_filename
            if not _is_internal_profiler_path(filename) and os.path.basename(filename) != "contextlib.py":
                return frame
            frame = frame.f_back
        return None

    def _record_line(self, filename: str, lineno: int, funcname: str, excl_ns: int, incl_ns: int) -> None:
        key = (filename, lineno, funcname)
        bucket = self._line_stats.get(key)
        if bucket is None:
            self._line_stats[key] = [1, excl_ns, incl_ns]
        else:
            bucket[0] += 1
            bucket[1] += excl_ns
            bucket[2] += incl_ns

    def _make_line_tracer(self):
        stack = self._line_stack
        is_target = self._is_target_file
        record_line = self._record_line
        monotonic_ns = time.monotonic_ns

        def _trace(frame, event, arg):
            now = monotonic_ns()
            if event == "call":
                filename = frame.f_code.co_filename
                if not is_target(filename):
                    return None
                stack.append([frame, filename, frame.f_code.co_name, None, None, 0, now])
                return _trace

            if event == "line":
                if not stack:
                    return _trace
                entry = stack[-1]
                if entry[0] is not frame:
                    for idx in range(len(stack) - 1, -1, -1):
                        if stack[idx][0] is frame:
                            entry = stack[idx]
                            break
                    else:
                        return _trace
                prev_lineno = entry[3]
                if prev_lineno is not None:
                    incl = max(0, now - entry[4])
                    excl = max(0, incl - entry[5])
                    record_line(entry[1], prev_lineno, entry[2], excl, incl)
                entry[3] = frame.f_lineno
                entry[4] = now
                entry[5] = 0
                return _trace

            if event == "return":
                if not stack:
                    return None
                idx = len(stack) - 1
                while idx >= 0 and stack[idx][0] is not frame:
                    idx -= 1
                if idx < 0:
                    return None
                entry = stack.pop(idx)
                prev_lineno = entry[3]
                if prev_lineno is not None:
                    incl = max(0, now - entry[4])
                    excl = max(0, incl - entry[5])
                    record_line(entry[1], prev_lineno, entry[2], excl, incl)
                frame_elapsed = max(0, now - entry[6])
                if stack:
                    stack[-1][5] += frame_elapsed
                return _trace

            return _trace

        return _trace

    def __enter__(self) -> DeepProfiler:
        if self._enter_depth:
            # Re-entering an already active instance never installs a second
            # profiler/tracer; the outermost ``with`` owns finalization.
            self._enter_depth += 1
            return self
        mode = resolve_deep_mode(self._requested_mode, label=self.label)
        if mode is None:
            self.active = False
            return self
        self._enter_depth = 1
        self.effective_mode = mode
        self.slow_threshold_ms = resolve_slow_threshold_ms(
            self._requested_threshold, mode=mode
        )
        self.active = True
        self._wall_start_ns = time.time_ns()
        self._mono_start_ns = time.monotonic_ns()

        if mode in ("function", "auto"):
            if sys.getprofile() is not None or not _try_acquire_cprofile_owner(self):
                self._skipped_reason = "existing_profiler_active"
            else:
                profiler = cProfile.Profile()
                try:
                    profiler.enable()
                except ValueError:
                    # CPython 3.12 rejected an overlapping profiler; never let
                    # profiling break the measured business code.
                    _release_cprofile_owner(self)
                    self._skipped_reason = "existing_profiler_active"
                else:
                    self._cprofiler = profiler
        elif mode == "line":
            if sys.gettrace() is not None:
                self._skipped_reason = "existing_tracer_active"
            else:
                trace_fn = self._make_line_tracer()
                self._trace_fn = trace_fn
                self._prev_trace = sys.gettrace()
                caller = self._find_caller_frame()
                if caller is not None and self._is_target_file(caller.f_code.co_filename):
                    self._caller_frame = caller
                    self._prev_caller_trace = caller.f_trace
                    self._prev_caller_trace_lines = getattr(caller, "f_trace_lines", True)
                    self._line_stack.append([
                        caller,
                        caller.f_code.co_filename,
                        caller.f_code.co_name,
                        None,
                        None,
                        0,
                        self._mono_start_ns,
                    ])
                    caller.f_trace = trace_fn
                    caller.f_trace_lines = True
                sys.settrace(trace_fn)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._enter_depth > 1:
            self._enter_depth -= 1
            return False
        if not self.active:
            self._enter_depth = 0
            return False
        self._enter_depth = 0

        exit_mono_ns = time.monotonic_ns()
        elapsed_ms = max(0.0, (exit_mono_ns - self._mono_start_ns) / 1_000_000.0)
        hotspots: list[dict[str, Any]] = []
        reported_mode = "function" if self.effective_mode == "auto" else str(self.effective_mode)

        try:
            if self._cprofiler is not None:
                try:
                    self._cprofiler.disable()
                    stats_obj = pstats.Stats(self._cprofiler, stream=io.StringIO())
                    hotspots = _extract_cprofile_hotspots(
                        stats_obj,
                        elapsed_ms=elapsed_ms,
                        top_n=self.top_n,
                        include_paths=self._include_paths,
                        exclude_stdlib=self._exclude_stdlib(),
                        source_tag=f"deep.{reported_mode}",
                    )
                finally:
                    _release_cprofile_owner(self)
            elif self.effective_mode == "line" and self._skipped_reason is None:
                # A debugger/coverage tracer installed inside this scope owns
                # the thread now; do not uninstall it on teardown.
                if sys.gettrace() is self._trace_fn:
                    sys.settrace(self._prev_trace)
                if (self._caller_frame is not None
                        and self._caller_frame.f_trace is self._trace_fn):
                    self._caller_frame.f_trace = self._prev_caller_trace
                    try:
                        self._caller_frame.f_trace_lines = self._prev_caller_trace_lines
                    except Exception:
                        pass
                # Flush any open lines on the stack (typically the caller frame's last line).
                while self._line_stack:
                    entry = self._line_stack.pop()
                    prev_lineno = entry[3]
                    if prev_lineno is not None:
                        incl = max(0, exit_mono_ns - entry[4])
                        excl = max(0, incl - entry[5])
                        self._record_line(entry[1], prev_lineno, entry[2], excl, incl)
                    frame_elapsed = max(0, exit_mono_ns - entry[6])
                    if self._line_stack:
                        self._line_stack[-1][5] += frame_elapsed
                hotspots = self._finalize_line_hotspots(elapsed_ms)
        except Exception as err:
            _warn(f"deep profiler finalization failed for {self.label!r}: {err}")
        finally:
            self._cprofiler = None
            self._trace_fn = None
            self._caller_frame = None
            self._line_stack.clear()

        exceeded = (
            self.slow_threshold_ms is None
            or elapsed_ms >= self.slow_threshold_ms
        )
        output_path_str: str | None = None
        emitted = False

        result = DeepProfileResult(
            label=self.label,
            mode=reported_mode,
            elapsed_ms=round(elapsed_ms, 6),
            slow_threshold_ms=self.slow_threshold_ms,
            exceeded_threshold=exceeded,
            emitted=False,
            hotspots=hotspots,
            ts_ns=self._wall_start_ns,
            pid=os.getpid(),
            tid=threading.get_ident(),
            hostname=socket.gethostname(),
            output_path=None,
            skipped_reason=self._skipped_reason,
        )

        if exceeded:
            target_dir = self.output_dir
            session_dir = active_session_directory() if self._emit_to_session else None
            if target_dir is None:
                target_dir = session_dir
            if target_dir is not None:
                try:
                    written = write_deep_hotspot(result, target_dir)
                    output_path_str = str(written)
                    emitted = True
                except Exception as err:
                    _warn(f"failed writing deep hotspot report: {err}")
            if session_dir is not None:
                top = hotspots[0] if hotspots else None
                core_event(
                    "deep.hotspot",
                    label=self.label,
                    mode=reported_mode,
                    elapsed_ms=result.elapsed_ms,
                    hotspot_count=len(hotspots),
                    top_location=top["location"] if top else None,
                    top_cumtime_ms=top.get("cumtime_ms") if top else None,
                )

        result.output_path = output_path_str
        result.emitted = emitted
        self.result = result
        return False

    def _finalize_line_hotspots(self, elapsed_ms: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (filename, lineno, funcname), (hits, excl_ns, incl_ns) in self._line_stats.items():
            excl_ms = excl_ns / 1_000_000.0
            incl_ms = incl_ns / 1_000_000.0
            pct = (excl_ms / elapsed_ms) * 100.0 if elapsed_ms > 0 else 0.0
            rows.append({
                "source": "deep.line",
                "location": format_location(filename, int(lineno), funcname),
                "filename": filename,
                "lineno": int(lineno),
                "function": funcname,
                "hits": int(hits),
                "ncalls": int(hits),
                "exclusive_ms": round(excl_ms, 6),
                "inclusive_ms": round(incl_ms, 6),
                "tottime_ms": round(excl_ms, 6),
                "cumtime_ms": round(incl_ms, 6),
                "pct_of_stage": round(min(100.0, pct), 4),
                "source_line": _source_snippet(filename, int(lineno)),
            })
        rows.sort(
            key=lambda item: (
                -item["exclusive_ms"],
                -item["inclusive_ms"],
                item["filename"],
                item["lineno"],
            )
        )
        return rows[: self.top_n]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable hotspot payload (daemon IPC friendly)."""
        if self.result is not None:
            return self.result.to_dict()
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "deep_hotspot",
            "label": self.label,
            "mode": self.effective_mode or "disabled",
            "elapsed_ms": 0.0,
            "slow_threshold_ms": self.slow_threshold_ms,
            "exceeded_threshold": False,
            "emitted": False,
            "ts_ns": self._wall_start_ns,
            "pid": os.getpid(),
            "tid": threading.get_ident(),
            "hostname": socket.gethostname(),
            "output_path": None,
            "skipped_reason": self._skipped_reason or "disabled",
            "hotspots": [],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=True, allow_nan=False)


def deep_profile_scope(
    label: str,
    *,
    mode: str | bool | None = None,
    slow_threshold_ms: float | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    top_n: int = 30,
    include_paths: Sequence[str | os.PathLike[str]] | None = None,
    exclude_stdlib: bool | None = None,
    emit_to_session: bool = True,
) -> DeepProfiler:
    """Create a deep profiling scope for function- or line-level hotspot attribution."""
    return DeepProfiler(
        label,
        mode=mode,
        slow_threshold_ms=slow_threshold_ms,
        output_dir=output_dir,
        top_n=top_n,
        include_paths=include_paths,
        exclude_stdlib=exclude_stdlib,
        emit_to_session=emit_to_session,
    )

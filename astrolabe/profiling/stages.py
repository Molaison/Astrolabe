"""Shallow stage profiler for low-overhead framework-wide timing.

Provides a unified ``stage_span(component, stage, ...)`` context manager and
thread-safe ``StageRecorder`` covering standard Astrolabe pipeline stages across
mutators, evaluators, losses, and controllers.

When profiling is disabled and no ``StageRecorder`` is active, ``stage_span``
takes a fast no-op path with near-zero overhead.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

from .core import (
    _current as _core_current,
    _record_cprofile_stats,
    _release_cprofile_owner,
    _try_acquire_cprofile_owner,
)
from .deep import DeepProfiler, resolve_deep_mode

SCHEMA_VERSION = 1

STANDARD_STAGES: tuple[str, ...] = (
    "mutator.propose",
    "mutator.wait",
    "evaluator.prepare",
    "evaluator.queue_wait",
    "evaluator.infer",
    "evaluator.write_io",
    "evaluator.postprocess",
    "loss.term",
    "loss.total",
    "controller.step",
    "controller.checkpoint",
)

STANDARD_STAGE_SET: frozenset[str] = frozenset(STANDARD_STAGES)

_FLUSH_BATCH_SIZE = 128
_HOSTNAME = socket.gethostname()
_RECORDER_LOCK = threading.Lock()
_ACTIVE_RECORDERS: list[StageRecorder] = []


def stage_name(component: str, stage: str) -> str:
    """Return canonical ``<component>.<stage>`` name."""
    comp = str(component).strip()
    stg = str(stage).strip()
    if not comp:
        return stg
    prefix = f"{comp}."
    if stg.startswith(prefix):
        return stg
    return f"{comp}.{stg}"


def _nearest_rank(sorted_values: list[float], percentile: float) -> float:
    n = len(sorted_values)
    index = max(0, min(n - 1, math.ceil(n * percentile) - 1))
    return sorted_values[index]


def _extract_stage_row(row: Mapping[str, Any]) -> tuple[str, float, bool, str | None] | None:
    """Normalize a stage event row from ``stage_events.jsonl`` or ``events-*.jsonl``."""
    kind = row.get("kind")
    attrs = row.get("attrs") if isinstance(row.get("attrs"), Mapping) else {}

    if kind == "stage" or ("component" in row and "stage" in row):
        name = row.get("name") or stage_name(row.get("component", ""), row.get("stage", ""))
        alias = row.get("alias") if row.get("alias") is not None else attrs.get("alias")
    elif kind == "span":
        raw_name = row.get("name")
        if not isinstance(raw_name, str):
            return None
        if raw_name not in STANDARD_STAGE_SET and attrs.get("stage_layer") != "shallow":
            return None
        name = raw_name
        alias = attrs.get("alias")
    else:
        return None

    duration_ns = row.get("duration_ns")
    if isinstance(duration_ns, (int, float)) and not isinstance(duration_ns, bool) and duration_ns >= 0:
        duration_ms = float(duration_ns) / 1_000_000.0
    else:
        duration_ms_raw = row.get("duration_ms")
        if (
            isinstance(duration_ms_raw, (int, float))
            and not isinstance(duration_ms_raw, bool)
            and math.isfinite(duration_ms_raw)
            and duration_ms_raw >= 0
        ):
            duration_ms = float(duration_ms_raw)
        else:
            return None

    error = bool(row.get("error") or attrs.get("error"))
    alias_str = str(alias) if alias is not None and str(alias) != "" else None
    return str(name), duration_ms, error, alias_str


def _aggregate_group(durations_ms: list[float], errors: int, grand_total_ms: float) -> dict[str, Any]:
    ordered = sorted(durations_ms)
    count = len(ordered)
    total_ms = sum(ordered)
    pct = (total_ms / grand_total_ms * 100.0) if grand_total_ms > 0 else 0.0
    return {
        "count": count,
        "errors": errors,
        # `total_ms`/`pct_of_total` are retained for existing consumers, but
        # they are the sum of inclusive span durations: nested and concurrent
        # spans can double-count elapsed wall time.
        "total_ms": round(total_ms, 6),
        "inclusive_total_ms": round(total_ms, 6),
        "mean_ms": round(total_ms / count, 6) if count else 0.0,
        "p50_ms": round(_nearest_rank(ordered, 0.50), 6) if count else 0.0,
        "p95_ms": round(_nearest_rank(ordered, 0.95), 6) if count else 0.0,
        "max_ms": round(ordered[-1], 6) if count else 0.0,
        "pct_of_total": round(pct, 4),
        "inclusive_pct": round(pct, 4),
    }


def summarize_stage_events(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate shallow stage events into per-stage timing statistics."""
    by_stage: dict[str, list[float]] = defaultdict(list)
    errors_by_stage: dict[str, int] = defaultdict(int)
    by_alias: dict[str, list[float]] = defaultdict(list)
    errors_by_alias: dict[str, int] = defaultdict(int)
    event_count = 0

    for row in events:
        if not isinstance(row, Mapping):
            continue
        parsed = _extract_stage_row(row)
        if parsed is None:
            continue
        name, duration_ms, error, alias = parsed
        event_count += 1
        by_stage[name].append(duration_ms)
        if error:
            errors_by_stage[name] += 1
        if alias is not None:
            alias_key = f"{name}:{alias}"
            by_alias[alias_key].append(duration_ms)
            if error:
                errors_by_alias[alias_key] += 1

    grand_total_ms = sum(sum(values) for values in by_stage.values())
    ordered_stage_names = sorted(
        by_stage.keys(),
        key=lambda key: (-sum(by_stage[key]), key),
    )
    stages_out = {
        name: _aggregate_group(by_stage[name], errors_by_stage[name], grand_total_ms)
        for name in ordered_stage_names
    }

    alias_total_ms = sum(sum(values) for values in by_alias.values())
    ordered_alias_names = sorted(
        by_alias.keys(),
        key=lambda key: (-sum(by_alias[key]), key),
    )
    aliases_out = {
        key: _aggregate_group(by_alias[key], errors_by_alias[key], alias_total_ms)
        for key in ordered_alias_names
    }

    return {
        "stages": stages_out,
        "by_alias": aliases_out,
        "total_ms": round(grand_total_ms, 6),
        "inclusive_total_ms": round(grand_total_ms, 6),
        "event_count": event_count,
    }


def format_stage_summary_table(summary: Mapping[str, Any]) -> str:
    """Render a concise fixed-width text summary table for shallow stages."""
    stages = summary.get("stages") or {}
    if not stages:
        return "No stage timing events recorded."
    headers = ("stage", "count", "total_ms", "mean_ms", "p50_ms", "p95_ms", "pct_of_total")
    rows = [
        (
            name,
            str(stats["count"]),
            f"{stats['total_ms']:.3f}",
            f"{stats['mean_ms']:.3f}",
            f"{stats['p50_ms']:.3f}",
            f"{stats['p95_ms']:.3f}",
            f"{stats['pct_of_total']:.2f}%",
        )
        for name, stats in stages.items()
    ]
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    fmt = "  ".join(
        f"{{:<{widths[0]}}}" if idx == 0 else f"{{:>{widths[idx]}}}"
        for idx in range(len(headers))
    )
    lines = [
        fmt.format(*headers),
        "  ".join("-" * w for w in widths),
        *(fmt.format(*row) for row in rows),
    ]
    return "\n".join(lines)


class StageRecorder:
    """Thread-safe collector and optional JSONL writer for shallow stage timings."""

    def __init__(
        self,
        *,
        output_dir: str | os.PathLike[str] | None = None,
        output_path: str | os.PathLike[str] | None = None,
        auto_flush: bool = False,
    ) -> None:
        if output_path is not None:
            self.path: Path | None = Path(output_path).expanduser().resolve()
        elif output_dir is not None:
            self.path = Path(output_dir).expanduser().resolve() / "stage_events.jsonl"
        else:
            self.path = None
        self._auto_flush = bool(auto_flush)
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._events: list[dict[str, Any]] = []
        self._buffer: list[str] = []
        self._inflight = 0
        self._closed = False

    def __enter__(self) -> StageRecorder:
        with _RECORDER_LOCK:
            _ACTIVE_RECORDERS.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        with _RECORDER_LOCK:
            if self in _ACTIVE_RECORDERS:
                _ACTIVE_RECORDERS.remove(self)
        self.close()
        return False

    def _begin_span(self) -> bool:
        """Register an in-flight span so ``close`` can wait for its write."""
        with self._lock:
            if self._closed:
                return False
            self._inflight += 1
            return True

    def _end_span(self) -> None:
        with self._lock:
            if self._inflight:
                self._inflight -= 1
            if self._inflight == 0:
                self._idle.notify_all()

    def close(self) -> None:
        """Wait for spans bound before close, then flush the final batch."""
        with self._lock:
            self._closed = True
            while self._inflight:
                self._idle.wait()
            self._flush_locked()

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def record(
        self,
        component: str,
        stage: str,
        *,
        duration_ns: int,
        ts_ns: int | None = None,
        thread_cpu_ns: int | None = None,
        alias: str | None = None,
        step: int | None = None,
        error: bool = False,
        attrs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_name = stage_name(component, stage)
        record_attrs = dict(attrs) if attrs else {}
        if alias is not None:
            record_attrs["alias"] = alias
        if step is not None:
            record_attrs["step"] = step
        record_attrs["component"] = component
        record_attrs["stage"] = stage
        record_attrs["stage_layer"] = "shallow"

        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "stage",
            "name": full_name,
            "component": component,
            "stage": stage,
            "alias": alias,
            "step": step,
            "ts_ns": time.time_ns() if ts_ns is None else int(ts_ns),
            "duration_ns": max(0, int(duration_ns)),
            "duration_ms": round(max(0, int(duration_ns)) / 1_000_000.0, 6),
            "thread_cpu_ns": None if thread_cpu_ns is None else max(0, int(thread_cpu_ns)),
            "pid": os.getpid(),
            "tid": threading.get_ident(),
            "hostname": _HOSTNAME,
            "error": bool(error),
            "attrs": record_attrs,
        }
        with self._lock:
            self._events.append(row)
            if self.path is not None:
                self._buffer.append(
                    json.dumps(row, ensure_ascii=True, allow_nan=False, default=str) + "\n"
                )
                if self._auto_flush or len(self._buffer) >= _FLUSH_BATCH_SIZE:
                    self._flush_locked()
        return row

    def _flush_locked(self) -> None:
        if self.path is None or not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.writelines(batch)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def summary(self) -> dict[str, Any]:
        return summarize_stage_events(self.events)

    def format_table(self) -> str:
        return format_stage_summary_table(self.summary())


class _StageSpan:
    __slots__ = (
        "_component",
        "_stage",
        "_full_name",
        "_alias",
        "_step",
        "_recorder",
        "_attrs",
        "_enabled",
        "_core_recorder",
        "_wall_start_ns",
        "_mono_start_ns",
        "_cpu_start_ns",
        "_deep_profiler",
        "_span_recorders",
        "_core_profiler",
        "_core_depth_entered",
    )

    def __init__(
        self,
        component: str,
        stage: str,
        *,
        alias: str | None = None,
        step: int | None = None,
        recorder: StageRecorder | None = None,
        attrs: dict[str, Any],
    ) -> None:
        self._component = component
        self._stage = stage
        self._full_name = stage_name(component, stage)
        self._alias = alias
        self._step = step
        self._recorder = recorder
        self._attrs = attrs
        self._enabled = False
        self._core_recorder = None
        self._wall_start_ns = 0
        self._mono_start_ns = 0
        self._cpu_start_ns = 0
        self._deep_profiler: DeepProfiler | None = None
        self._span_recorders: tuple[StageRecorder, ...] = ()
        self._core_profiler: Any = None
        self._core_depth_entered = False

    def _bind_recorders(self) -> None:
        """Bind the recorders active at entry and mark this span in flight."""
        targets: list[StageRecorder] = []
        if self._recorder is not None:
            targets.append(self._recorder)
        with _RECORDER_LOCK:
            active = list(_ACTIVE_RECORDERS)
        for rec in active:
            if all(rec is not existing for existing in targets):
                targets.append(rec)
        bound: list[StageRecorder] = []
        for rec in targets:
            if rec._begin_span():
                bound.append(rec)
        self._span_recorders = tuple(bound)

    def __enter__(self) -> _StageSpan:
        has_stage_rec = self._recorder is not None or bool(_ACTIVE_RECORDERS)
        core_rec = _core_current()
        deep_mode = resolve_deep_mode(None, label=self._full_name)
        if core_rec is None and not has_stage_rec and deep_mode is None:
            return self

        self._enabled = True
        self._core_recorder = core_rec
        # Initialize deep profiling before the shallow timer starts: tracer or
        # cProfile setup must not be billed to the measured stage latency.
        if deep_mode is not None:
            deep_label = (
                f"{self._full_name}:{self._alias}"
                if self._alias is not None and str(self._alias) != ""
                else self._full_name
            )
            self._deep_profiler = DeepProfiler(deep_label, mode=deep_mode)
            self._deep_profiler.__enter__()

        # Cooperate with core cprofile=true module matching: profile this stage
        # when its name is selected, but keep a single shallow span event.
        if (core_rec is not None and core_rec.config.cprofile
                and core_rec.matches(self._full_name)):
            depth = getattr(core_rec.local, "depth", 0)
            if depth == 0 and sys.getprofile() is None and _try_acquire_cprofile_owner(self):
                import cProfile
                profiler = cProfile.Profile()
                try:
                    profiler.enable()
                except ValueError:
                    _release_cprofile_owner(self)
                else:
                    self._core_profiler = profiler
                    core_rec.local.depth = 1
                    self._core_depth_entered = True

        self._bind_recorders()
        self._wall_start_ns = time.time_ns()
        self._mono_start_ns = time.monotonic_ns()
        self._cpu_start_ns = time.thread_time_ns()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._enabled:
            return False

        # Stop the shallow timer before any profiler teardown/JSONL write so
        # profiling I/O never appears as business stage latency.
        duration_ns = max(0, time.monotonic_ns() - self._mono_start_ns)
        cpu_ns = max(0, time.thread_time_ns() - self._cpu_start_ns)
        has_error = exc_type is not None

        core_rec = self._core_recorder
        if self._core_profiler is not None:
            try:
                self._core_profiler.disable()
                _record_cprofile_stats(core_rec, self._core_profiler)
            finally:
                _release_cprofile_owner(self)
                self._core_profiler = None
                if self._core_depth_entered and core_rec is not None:
                    core_rec.local.depth = 0
                    self._core_depth_entered = False

        if self._deep_profiler is not None:
            self._deep_profiler.__exit__(exc_type, exc, tb)

        recorders, self._span_recorders = self._span_recorders, ()
        for rec in recorders:
            try:
                rec.record(
                    self._component,
                    self._stage,
                    duration_ns=duration_ns,
                    ts_ns=self._wall_start_ns,
                    thread_cpu_ns=cpu_ns,
                    alias=self._alias,
                    step=self._step,
                    error=has_error,
                    attrs=self._attrs,
                )
            finally:
                rec._end_span()

        if core_rec is not None:
            span_attrs = dict(self._attrs)
            span_attrs["component"] = self._component
            span_attrs["stage"] = self._stage
            span_attrs["stage_layer"] = "shallow"
            if self._alias is not None:
                span_attrs["alias"] = self._alias
            if self._step is not None:
                span_attrs["step"] = self._step
            core_rec.record(
                "span",
                self._full_name,
                span_attrs,
                ts_ns=self._wall_start_ns,
                duration_ns=duration_ns,
                thread_cpu_ns=cpu_ns,
                error=has_error,
            )
        return False


def stage_span(
    component: str,
    stage: str,
    *,
    alias: str | None = None,
    step: int | None = None,
    recorder: StageRecorder | None = None,
    **attrs: Any,
) -> _StageSpan:
    """Time a standard framework stage with low overhead."""
    return _StageSpan(
        component,
        stage,
        alias=alias,
        step=step,
        recorder=recorder,
        attrs=attrs,
    )

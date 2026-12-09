"""Tests for layered profiling: shallow stage profiler + deep hotspot profiler + report integration."""

from __future__ import annotations

import inspect
import json
import os
import time

import pytest

from astrolabe.profiling import (
    DeepProfileResult,
    DeepProfiler,
    ProfileConfig,
    STANDARD_STAGES,
    StageRecorder,
    child_environment,
    deep_profile_scope,
    format_stage_summary_table,
    parse_pstats_file,
    profile_session,
    span,
    stage_span,
    summarize_stage_events,
    write_deep_hotspot,
)
from astrolabe.profiling.report import report_session


def _slow_hotspot_helper(delay_s: float = 0.03) -> float:
    time.sleep(delay_s)
    total = 0
    for i in range(5000):
        total += i * i
    return float(total)


def _line_hotspot_target(delay_s: float = 0.035) -> tuple[int, int]:
    fast_a = 1 + 2
    slow_lineno = inspect.currentframe().f_lineno + 1
    time.sleep(delay_s)
    fast_b = fast_a * 3
    return fast_b, slow_lineno


def test_standard_stages_defined():
    expected = {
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
    }
    assert expected.issubset(set(STANDARD_STAGES))


def test_shallow_stage_profiler_aggregates_multi_stage_metrics_and_percentiles(tmp_path):
    rec = StageRecorder(output_dir=tmp_path)
    # Deterministic synthetic timings (ns) to verify exact p50 / p95 / mean / pct.
    stage_samples_ms = {
        ("evaluator", "prepare"): [10.0, 20.0, 30.0, 40.0, 50.0],
        ("evaluator", "queue_wait"): [5.0, 15.0],
        ("evaluator", "infer"): [100.0, 120.0, 140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 300.0],
        ("evaluator", "write_io"): [8.0, 12.0],
        ("evaluator", "postprocess"): [25.0, 35.0],
        ("loss", "total"): [30.0, 70.0],
    }
    for (comp, stg), durations in stage_samples_ms.items():
        for idx, dur_ms in enumerate(durations):
            rec.record(comp, stg, duration_ns=int(dur_ms * 1_000_000), step=idx)
    rec.flush()

    stage_file = tmp_path / "stage_events.jsonl"
    assert stage_file.is_file()
    lines = stage_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == sum(len(v) for v in stage_samples_ms.values())

    summary = rec.summary()
    stages = summary["stages"]
    assert set(stages) == {
        "evaluator.prepare",
        "evaluator.queue_wait",
        "evaluator.infer",
        "evaluator.write_io",
        "evaluator.postprocess",
        "loss.total",
    }

    infer = stages["evaluator.infer"]
    assert infer["count"] == 10
    assert infer["total_ms"] == pytest.approx(1920.0, rel=1e-6)
    assert infer["mean_ms"] == pytest.approx(192.0, rel=1e-6)
    # Nearest rank: ceil(10 * 0.50) - 1 = 4 -> 180.0; ceil(10 * 0.95) - 1 = 9 -> 300.0
    assert infer["p50_ms"] == pytest.approx(180.0, rel=1e-6)
    assert infer["p95_ms"] == pytest.approx(300.0, rel=1e-6)

    prep = stages["evaluator.prepare"]
    assert prep["count"] == 5
    assert prep["p50_ms"] == pytest.approx(30.0, rel=1e-6)
    assert prep["p95_ms"] == pytest.approx(50.0, rel=1e-6)

    pct_sum = sum(entry["pct_of_total"] for entry in stages.values())
    assert pct_sum == pytest.approx(100.0, abs=1e-2)

    table = format_stage_summary_table(summary)
    assert "evaluator.infer" in table
    assert "p95_ms" in table
    assert "pct_of_total" in table


def test_shallow_stage_span_low_overhead_and_exception_transparency(monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP", raising=False)
    monkeypatch.delenv("ASTROLABE_PROFILE_SESSION", raising=False)

    # Disabled overhead benchmark: 2000 spans should be far below 0.05 ms/span.
    t0 = time.perf_counter()
    for _ in range(2000):
        with stage_span("evaluator", "prepare", step=0):
            pass
    disabled_ms_per_span = (time.perf_counter() - t0) * 1000.0 / 2000.0
    assert disabled_ms_per_span < 0.05

    # Enabled overhead benchmark: 500 spans with StageRecorder must be < 0.2 ms/span.
    with StageRecorder() as rec:
        t1 = time.perf_counter()
        for i in range(500):
            with stage_span("evaluator", "prepare", alias="rf3", step=i):
                pass
        enabled_ms_per_span = (time.perf_counter() - t1) * 1000.0 / 500.0

        with pytest.raises(RuntimeError, match="stage-boom"):
            with stage_span("evaluator", "infer", alias="rf3", step=1):
                raise RuntimeError("stage-boom")

    assert enabled_ms_per_span < 0.2
    summary = rec.summary()
    assert summary["stages"]["evaluator.prepare"]["count"] == 500
    assert summary["stages"]["evaluator.infer"]["count"] == 1
    assert summary["stages"]["evaluator.infer"]["errors"] == 1
    assert "evaluator.prepare:rf3" in summary["by_alias"]


def test_deep_profiler_function_mode_pinpoints_slow_file_line_function(tmp_path):
    with deep_profile_scope(
        "evaluator.postprocess",
        mode="function",
        output_dir=tmp_path,
        exclude_stdlib=True,
    ) as prof:
        _slow_hotspot_helper(0.03)

    assert prof.result is not None
    assert prof.result.mode == "function"
    assert prof.result.emitted is True
    assert prof.result.hotspots

    top = prof.result.hotspots[0]
    assert "_slow_hotspot_helper" in top["location"]
    assert "test_layered_profiling.py:" in top["location"]
    assert top["function"] == "_slow_hotspot_helper"
    assert top["ncalls"] >= 1
    assert top["cumtime_ms"] >= 20.0
    assert 0.0 < top["pct_of_stage"] <= 100.0

    out_file = tmp_path / "deep_hotspots.jsonl"
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert saved["label"] == "evaluator.postprocess"
    assert saved["hotspots"][0]["function"] == "_slow_hotspot_helper"


def test_deep_profiler_line_mode_pinpoints_exact_slow_line_and_filters_stdlib(tmp_path):
    with deep_profile_scope(
        "evaluator.prepare",
        mode="line",
        output_dir=tmp_path,
        exclude_stdlib=True,
    ) as prof:
        _, helper_slow_line = _line_hotspot_target(0.035)
        inline_slow_line = inspect.currentframe().f_lineno + 1
        time.sleep(0.025)

    assert prof.result is not None
    assert prof.result.mode == "line"
    hotspots = prof.result.hotspots
    assert len(hotspots) >= 2

    # Stdlib files (like python3.11/...) should be excluded by default.
    for row in hotspots:
        assert "/lib/python" not in row["filename"]

    top_two_lines = {(os.path.basename(r["filename"]), r["lineno"]) for r in hotspots[:3]}
    assert ("test_layered_profiling.py", helper_slow_line) in top_two_lines
    assert ("test_layered_profiling.py", inline_slow_line) in top_two_lines

    helper_entry = next(
        r for r in hotspots
        if os.path.basename(r["filename"]) == "test_layered_profiling.py"
        and r["lineno"] == helper_slow_line
    )
    assert helper_entry["hits"] == 1
    assert helper_entry["exclusive_ms"] >= 20.0
    assert helper_entry["inclusive_ms"] >= helper_entry["exclusive_ms"]
    assert "time.sleep" in helper_entry["source_line"]


def test_deep_profiler_slow_threshold_and_env_stage_filter(tmp_path, monkeypatch):
    # Below threshold -> does not emit file
    with deep_profile_scope(
        "evaluator.prepare",
        mode="auto",
        slow_threshold_ms=500.0,
        output_dir=tmp_path,
    ) as fast_prof:
        _ = sum(range(100))

    assert fast_prof.result is not None
    assert fast_prof.result.exceeded_threshold is False
    assert fast_prof.result.emitted is False
    assert not (tmp_path / "deep_hotspots.jsonl").exists()

    # Above threshold -> emits file
    with deep_profile_scope(
        "evaluator.prepare",
        mode="auto",
        slow_threshold_ms=10.0,
        output_dir=tmp_path,
    ) as slow_prof:
        _slow_hotspot_helper(0.025)

    assert slow_prof.result is not None
    assert slow_prof.result.exceeded_threshold is True
    assert slow_prof.result.emitted is True
    assert (tmp_path / "deep_hotspots.jsonl").is_file()

    # Env stage filter via stage_span + active profile_session
    monkeypatch.setenv("ASTROLABE_PROFILE_DEEP", "function")
    monkeypatch.setenv("ASTROLABE_PROFILE_DEEP_STAGES", "evaluator.prepare,evaluator.postprocess")
    monkeypatch.setenv("ASTROLABE_PROFILE_SLOW_MS", "5")

    with profile_session(ProfileConfig(enabled=True), output_dir=tmp_path / "sess") as session:
        env = child_environment()
        assert env["ASTROLABE_PROFILE_DEEP"] == "function"
        assert env["ASTROLABE_PROFILE_DEEP_STAGES"] == "evaluator.prepare,evaluator.postprocess"
        assert env["ASTROLABE_PROFILE_SLOW_MS"] == "5"

        with stage_span("evaluator", "prepare", alias="rf3"):
            _slow_hotspot_helper(0.02)
        with stage_span("evaluator", "infer", alias="rf3"):
            _slow_hotspot_helper(0.02)

    # Outside session, child_environment() must be empty.
    assert child_environment() == {}

    deep_file = session.directory / "deep_hotspots.jsonl"
    assert deep_file.is_file()
    rows = [json.loads(line) for line in deep_file.read_text(encoding="utf-8").splitlines()]
    labels = [r["label"] for r in rows]
    assert any(label.startswith("evaluator.prepare") for label in labels)
    assert not any(label.startswith("evaluator.infer") for label in labels)


def test_daemon_json_roundtrip_and_report_parses_pstats_and_stages(tmp_path, monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP", raising=False)

    # Simulate a resident daemon running deep_profile_scope and returning JSON over IPC.
    with deep_profile_scope("rf3_daemon.infer", mode="function", emit_to_session=False) as daemon_prof:
        _slow_hotspot_helper(0.025)

    wire_json = daemon_prof.to_json()
    reconstructed = DeepProfileResult.from_dict(json.loads(wire_json))
    assert reconstructed.label == "rf3_daemon.infer"
    assert reconstructed.hotspots
    assert any("_slow_hotspot_helper" in h["location"] for h in reconstructed.hotspots)

    # Run a profiling session with cprofile=True (writes .pstats) + shallow stages.
    with profile_session(ProfileConfig(enabled=True, cprofile=True), output_dir=tmp_path) as session:
        with StageRecorder(output_dir=session.directory):
            with stage_span("evaluator", "prepare", alias="rf3", step=0):
                time.sleep(0.01)
            with span("evaluator.work"):
                _slow_hotspot_helper(0.025)
            with stage_span("evaluator", "postprocess", alias="rf3", step=0):
                time.sleep(0.01)

    # Parent writes the daemon-returned hotspot payload into the session directory.
    write_deep_hotspot(reconstructed, session.directory)

    pstats_files = list(session.directory.glob("*.pstats"))
    assert pstats_files, "Expected profile_session(cprofile=True) to write .pstats file"
    parsed_direct = parse_pstats_file(pstats_files[0])
    assert any("_slow_hotspot_helper" in item["location"] for item in parsed_direct)

    report = report_session(session.directory)
    summary = report["summary"]

    # Shallow stage summary must be populated and deduplicated (each stage ran once).
    stages = summary["stage_summary"]["stages"]
    assert stages["evaluator.prepare"]["count"] == 1
    assert stages["evaluator.postprocess"]["count"] == 1
    assert sum(s["pct_of_total"] for s in stages.values()) == pytest.approx(100.0, abs=1e-2)

    # Hotspots must include both parsed .pstats and daemon deep hotspots.
    hotspots = summary["hotspots"]
    assert hotspots["pstats"], "Expected parsed .pstats hotspots"
    assert any("_slow_hotspot_helper" in h["location"] for h in hotspots["pstats"])
    assert len(hotspots["deep"]) == 1
    assert hotspots["deep"][0]["label"] == "rf3_daemon.infer"
    assert hotspots["ranked"], "Expected ranked hotspots list"
    assert any(h["source"] == "pstats" for h in hotspots["ranked"])

    # HTML report must include both Stage summary and Hotspots tables.
    html_text = (session.directory / "report.html").read_text(encoding="utf-8")
    assert "Stage summary" in html_text
    assert "Hotspots (file:line)" in html_text
    assert "_slow_hotspot_helper" in html_text


# ---------------------------------------------------------------------------
# cProfile ownership, re-entry, and trace restoration (review finding 7)
# ---------------------------------------------------------------------------


def test_deep_profiler_reentry_uses_one_profiler_and_resets_state():
    prof = DeepProfiler("unit.reentry", mode="function", emit_to_session=False)
    with prof:
        with prof:
            _slow_hotspot_helper(0.01)
        assert prof.active is True

    # ``active`` records that the profiler was engaged; daemon callers use it
    # after ``__exit__`` to decide whether to ship the result payload.
    assert prof.active is True
    assert prof._enter_depth == 0
    assert prof._cprofiler is None
    assert prof.result is not None
    assert prof.result.skipped_reason is None


def test_deep_profiler_records_skipped_when_process_cprofile_is_owned():
    from astrolabe.profiling.core import (
        _release_cprofile_owner,
        _try_acquire_cprofile_owner,
    )

    token = object()
    assert _try_acquire_cprofile_owner(token)
    try:
        with deep_profile_scope("unit.busy", mode="function", emit_to_session=False) as prof:
            _slow_hotspot_helper(0.01)
    finally:
        _release_cprofile_owner(token)

    assert prof.result is not None
    assert prof.result.skipped_reason == "existing_profiler_active"
    assert prof.result.hotspots == []


def test_core_span_cprofile_conflict_is_recorded_not_raised(tmp_path):
    import cProfile

    config = ProfileConfig(enabled=True, cprofile=True, modules=("unit.*",))
    with profile_session(config, output_dir=tmp_path) as session:
        outside = cProfile.Profile()
        outside.enable()
        try:
            with span("unit.work"):
                time.sleep(0.005)
        finally:
            outside.disable()

    event_files = list(session.directory.glob("events-*.jsonl"))
    assert event_files
    rows = [
        json.loads(line)
        for path in event_files
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert any(row.get("name") == "unit.work" for row in rows)


def test_line_profiler_teardown_keeps_a_foreign_tracer():
    import sys

    def foreign_tracer(frame, event, arg):
        return None

    prof = DeepProfiler(
        "unit.line", mode="line", exclude_stdlib=True, emit_to_session=False,
    )
    with prof:
        _line_hotspot_target(0.01)
        sys.settrace(foreign_tracer)
        assert sys.gettrace() is foreign_tracer

    try:
        assert sys.gettrace() is foreign_tracer
    finally:
        sys.settrace(None)
    assert prof.result is not None


# ---------------------------------------------------------------------------
# Shallow timer boundaries, recorder synchronization, inclusive metrics
# ---------------------------------------------------------------------------


def test_stage_timer_excludes_deep_profiler_teardown(monkeypatch):
    import astrolabe.profiling.stages as stages

    class SlowTeardownProfiler:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            time.sleep(0.3)
            return False

    monkeypatch.setattr(stages, "DeepProfiler", SlowTeardownProfiler)
    monkeypatch.setattr(stages, "resolve_deep_mode", lambda *args, **kwargs: "function")
    monkeypatch.delenv("ASTROLABE_PROFILE_SESSION", raising=False)

    with StageRecorder() as rec:
        with stage_span("evaluator", "prepare"):
            time.sleep(0.01)

    events = rec.events
    assert len(events) == 1
    # The synthetic teardown takes 300 ms; the measured stage must not include it.
    assert events[0]["duration_ns"] < 200_000_000


def test_stage_recorder_close_waits_for_inflight_span():
    import threading

    rec = StageRecorder()
    inflight = stage_span("evaluator", "prepare", recorder=rec)
    inflight.__enter__()
    closer = threading.Thread(target=rec.close)
    closer.start()
    try:
        time.sleep(0.1)
        assert closer.is_alive()
        assert rec.events == []
    finally:
        inflight.__exit__(None, None, None)
        closer.join(timeout=5.0)

    assert not closer.is_alive()
    assert [event["name"] for event in rec.events] == ["evaluator.prepare"]


def test_stage_recorder_binds_only_spans_entered_while_active():
    rec = StageRecorder()
    started_before = stage_span("evaluator", "infer")
    started_before.__enter__()
    try:
        with rec:
            with stage_span("evaluator", "prepare"):
                pass
    finally:
        started_before.__exit__(None, None, None)

    # Binding happens on entry, so a span that began before the recorder
    # existed must not attach to it on exit.
    assert [event["name"] for event in rec.events] == ["evaluator.prepare"]


def test_stage_summary_exposes_inclusive_metrics_and_keeps_legacy_aliases():
    rec = StageRecorder()
    rec.record("evaluator", "prepare", duration_ns=10_000_000)
    rec.record("evaluator", "infer", duration_ns=30_000_000)

    summary = rec.summary()
    prep = summary["stages"]["evaluator.prepare"]
    assert prep["inclusive_total_ms"] == pytest.approx(10.0, rel=1e-6)
    assert prep["inclusive_total_ms"] == prep["total_ms"]
    assert prep["inclusive_pct"] == pytest.approx(25.0, rel=1e-6)
    assert prep["inclusive_pct"] == prep["pct_of_total"]
    assert summary["inclusive_total_ms"] == pytest.approx(40.0, rel=1e-6)
    assert summary["inclusive_total_ms"] == summary["total_ms"]


def test_report_labels_stage_totals_as_inclusive(tmp_path, monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP", raising=False)
    with profile_session(ProfileConfig(enabled=True), output_dir=tmp_path) as session:
        with StageRecorder(output_dir=session.directory):
            with stage_span("evaluator", "prepare"):
                pass

    report = report_session(session.directory)
    stages = report["summary"]["stage_summary"]["stages"]
    assert stages["evaluator.prepare"]["inclusive_total_ms"] >= 0.0
    html_text = (session.directory / "report.html").read_text(encoding="utf-8")
    assert "inclusive_total_ms" in html_text
    assert "inclusive_pct" in html_text
    assert "nested and concurrent" in html_text


def test_stage_span_cooperates_with_core_cprofile_without_duplicate_spans(
    tmp_path, monkeypatch,
):
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP", raising=False)
    config = ProfileConfig(enabled=True, cprofile=True, modules=("evaluator.*",))
    with profile_session(config, output_dir=tmp_path) as session:
        with StageRecorder(output_dir=session.directory) as rec:
            with stage_span("evaluator", "prepare", step=0):
                _slow_hotspot_helper(0.02)

        stage_events = [event for event in rec.events if event["name"] == "evaluator.prepare"]
        assert len(stage_events) == 1

    pstats_files = list(session.directory.glob("*.pstats"))
    assert pstats_files
    parsed = parse_pstats_file(pstats_files[0])
    assert any("_slow_hotspot_helper" in item["location"] for item in parsed)

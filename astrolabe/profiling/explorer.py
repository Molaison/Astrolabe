"""Bounded, offline view of the profiler's published summary and host trace."""

from collections import defaultdict
from contextlib import ExitStack
from json import JSONDecodeError
import os
from pathlib import Path
import stat

from .report import _dict, _json, _ns, _span_stats


_MAX_BYTES = 8 * 1024 * 1024
_MAX_SPANS = 1024
_MAX_STAGES = 128


def _directory(path, stack):
    descriptor = None
    for part in path.parts:
        if part == "..":
            raise ValueError("Parent traversal is not allowed")
        descriptor = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
        stack.callback(os.close, descriptor)
    return descriptor


def _document(directory, filename, warnings):
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)

    try:
        with open(filename, "rb", opener=opener) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
                warnings.append(f"{filename}: expected a regular file of at most 8 MiB.")
                return None
            raw = stream.read(info.st_size + 1)
            if len(raw) != info.st_size or os.fstat(stream.fileno()).st_mtime_ns != info.st_mtime_ns:
                warnings.append(f"{filename}: changed during read; possibly still being written.")
                return None
        value = _json(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        return value
    except FileNotFoundError:
        warnings.append(f"{filename}: missing or not yet published.")
    except OSError as error:
        warnings.append(f"{filename}: cannot read regular file (symlinks refused): {error.strerror}.")
    except JSONDecodeError as error:
        incomplete = error.pos == len(error.doc) or error.msg.startswith("Unterminated")
        reason = "incomplete JSON; possibly still being written" if incomplete else "invalid JSON"
        warnings.append(f"{filename}: {reason} at line {error.lineno}, column {error.colno}.")
    except (ValueError, RecursionError):
        warnings.append(f"{filename}: invalid JSON document.")
    return None


def _scaled(value, divisor, maximum=2**63 - 1):
    if type(value) in (int, float) and 0 <= value <= maximum:
        return value / divisor
    return None


def _stages(summary, result):
    stages = _dict(_dict(summary.get("stage_summary")).get("stages"))
    failures = 0
    valid_counts = 0
    for name, item in stages.items():
        row = _dict(item)
        calls = row.get("count")
        seconds = _scaled(row.get("inclusive_total_ms", row.get("total_ms")), 1000)
        if not name or not _ns(calls) or calls > 2**63 - 1 or seconds is None:
            continue
        if _ns(row.get("errors")) and row["errors"] <= calls:
            failures += row["errors"]
            valid_counts += 1
        if name == "evaluator.queue_wait":
            result["queue_wait_s"] = seconds
        if len(result["stages"]) < _MAX_STAGES:
            result["stages"].append(dict(name=name[:160], calls=calls, seconds=seconds))
    if len(stages) > _MAX_STAGES:
        result["warnings"].append(f"Showing at most {_MAX_STAGES} stages.")
    if valid_counts != len(stages):
        result["warnings"].append("summary.json: invalid or incomplete stage statistics.")
    elif stages:
        result["failures"] = failures


def _resources(summary, result):
    resources = _dict(summary.get("resources"))
    hosts = resources.get("cpu_totals_by_hostname")
    devices = resources.get("gpu")
    cpu = gpu = {}
    if isinstance(hosts, list) and len(hosts) == 1:
        cpu = _dict(hosts[0])
        result["cpu_peak_mb"] = _scaled(cpu.get("sampled_tree_rss_sum_peak_bytes"), 1_000_000)
    elif hosts:
        result["warnings"].append("No single CPU host total; host peaks are not combined.")
    if isinstance(devices, list) and len(devices) == 1:
        gpu = _dict(devices[0])
        result["gpu_util_pct"] = _scaled(gpu.get("utilization_time_weighted_mean_percent"), 1, 100)
        result["gpu_peak_mb"] = _scaled(gpu.get("sampled_device_memory_peak_bytes"), 1_000_000)
    elif devices:
        result["warnings"].append("No single GPU sample series; device statistics are not combined.")
    cpu_only = not devices and _dict(summary["session"].get("config")).get("gpu") is False
    coverage = (cpu if cpu_only else gpu).get("full_session_coverage_fraction")
    result["coverage_pct"] = _scaled(coverage, 0.01, 1)
    if cpu_only and result["coverage_pct"] is not None:
        result["warnings"].append("coverage_pct describes CPU sampling; GPU sampling was disabled.")


def _duration_ns(microseconds):
    if _scaled(microseconds, 1) is None:
        return None
    duration = round(microseconds * 1000)
    return duration if _scaled(duration, 1000) == microseconds else None


def _match_thread_modules(summary, host, lanes):
    """Match the entire local trace, including spans beyond the display limit."""
    modules = summary.get("thread_modules")
    if not isinstance(modules, list):
        return False
    for module in modules:
        if not isinstance(module, dict):
            return False
        if module.get("hostname") != host:
            continue
        key = (module.get("pid"), module.get("tid"), module.get("name"))
        if not all(isinstance(part, str) for part in key):
            return False
        rows = lanes.pop(key, None)
        if not rows:
            return False
        # Use the publisher's own window, overlap and error semantics. A
        # running session can have observed spans but no final session end.
        observed = _span_stats(rows)
        for field in ("count", "errors", "total_inclusive_wall_ns", "p50_ns", "p95_ns", "max_ns", "by_hostname"):
            if module.get(field) != observed[field]:
                return False
    return not lanes


def _timeline(trace, summary, result):
    events = trace.get("traceEvents")
    origin = trace.get("wall_time_origin_ns")
    host = summary["session"].get("hostname")
    window = _dict(summary.get("full_run_window"))
    start, end = window.get("start_ns"), window.get("end_ns")
    if (not isinstance(events, list) or not _ns(origin) or not _ns(start)
            or not isinstance(host, str) or not host):
        result["warnings"].append("trace.json: missing events or session time alignment.")
        return
    lanes = defaultdict(list)
    spans = []
    skipped = 0
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X" or event.get("cat") != "host.span":
            continue
        args = _dict(event.get("args"))
        if args.get("hostname") != host:
            skipped += 1
            continue
        # Perfetto's pid/tid are synthetic and its origin may be on another
        # host. Check the original identity and the publisher's ns -> us map.
        key = (args.get("original_pid"), args.get("original_tid"), event.get("name"))
        wall = args.get("wall_ts_ns")
        start_s = _scaled(wall - start, 1_000_000_000) if _ns(wall) else None
        timestamp = event.get("ts")
        duration_ns = _duration_ns(event.get("dur"))
        if (not all(isinstance(part, str) and part for part in key)
                or start_s is None or (_ns(end) and wall > end)
                or type(timestamp) not in (int, float) or timestamp != _scaled(wall - origin, 1000)
                or duration_ns is None):
            result["warnings"].append("trace.json: invalid span identity or time alignment; timeline omitted.")
            return
        error = args.get("error")
        lanes[key].append(dict(hostname=host, ts_ns=wall, duration_ns=duration_ns, error=error))
        if len(spans) < _MAX_SPANS:
            status = "error" if error is True else "completed" if error is False else "unknown"
            spans.append(dict(name=event["name"][:160], start_s=start_s,
                              duration_s=duration_ns / 1_000_000_000, status=status))
    if skipped:
        result["warnings"].append(f"trace.json: skipped {skipped} invalid or other-host spans.")
    truncated = sum(map(len, lanes.values())) > _MAX_SPANS
    if not _match_thread_modules(summary, host, lanes):
        result["warnings"].append("trace.json: cannot match spans to summary.json thread modules; timeline omitted.")
        return
    if truncated:
        result["warnings"].append(f"Showing the first {_MAX_SPANS} host spans.")
    result["spans"] = spans


def read_profile(directory: Path) -> dict:
    """Read one published session without collecting, regenerating or following paths.

    Peaks are sampled decimal MB. Coverage is for one device, or for the CPU
    if GPU sampling was disabled. Spans start relative to the session start.
    Failures count stage errors, not distinct jobs. Stage times include nested
    work. Schema v1 has no backlog.
    """
    directory = Path(directory).absolute()
    warnings = []
    result = dict(name=directory.name, status="unknown", wall_s=None, cpu_peak_mb=None,
                  gpu_util_pct=None, gpu_peak_mb=None, coverage_pct=None, queue_wait_s=None,
                  backlog=None, failures=None, stages=[], spans=[], warnings=warnings)
    with ExitStack() as stack:
        try:
            root = _directory(directory, stack)
        except (OSError, ValueError):
            warnings.append("Profile directory missing, inaccessible or unsafe (symlinks refused).")
            return result
        summary = _document(root, "summary.json", warnings)
        if summary is None:
            return result
        session = _dict(summary.get("session"))
        version = summary.get("report_schema_version")
        if not _ns(version) or version != 1 or not session:
            warnings.append("summary.json: unsupported or incomplete profile report.")
            return result
        status = session.get("status")
        if status in ("running", "completed", "error", "interrupted", "failed"):
            result["status"] = status
        else:
            warnings.append("summary.json: missing or unrecognized session status.")
        if isinstance(session.get("exception_type"), str):
            warnings.append(f"Session exception: {session['exception_type'][:160]}")
        window = _dict(summary.get("full_run_window"))
        result["wall_s"] = _scaled(window.get("duration_ns"), 1_000_000_000)
        if status == "running" or result["wall_s"] is None:
            warnings.append("Profile session incomplete; elapsed time or events may be missing.")
        _stages(summary, result)
        _resources(summary, result)
        trace = _document(root, "trace.json", warnings)
        if trace is not None:
            _timeline(trace, summary, result)
        if isinstance(summary.get("warnings"), list):
            warnings.extend(item[:512] for item in summary["warnings"][:16] if isinstance(item, str))
            if len(summary["warnings"]) > 16:
                warnings.append("Only the first 16 report warnings are shown.")
    return result

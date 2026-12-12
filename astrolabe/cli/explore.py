"""Host-only observation of existing runs. Never acquires an execution owner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from astrolabe.cli import cli_command_definitions as commands


def register(subparsers):
    parser = subparsers.add_parser(
        "explore",
        help="View run histories, structures and recorded performance without running a model.",
        description=(
            "Inspect local runs, or open saved performance reports without attaching any runs.\n"
            "Default: a read-only web viewer on 127.0.0.1, refreshed while open. Ctrl+C stops it.\n"
            "A CSV row is one assessment, not necessarily a unique step or a delivered structure."
        ),
        epilog=(
            "Examples:\n"
            "  astrolabe explore --profile SESSION\n"
            "  astrolabe explore outputs/cpu-demo\n"
            "  astrolabe explore results/A results/B --profile outputs/profile/SESSION --json\n"
            "  astrolabe explore results --export review.html\n"
            "No submission, resume or retry. An unknown outcome is not evidence of failure or success."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("roots", type=Path, metavar="DIR", nargs="*",
                        help="Run directories or their parents. Omit for a reports-only view.")
    parser.add_argument("--profile", type=Path, metavar="SESSION", action="append", default=[],
                        help="Read a saved report. Repeat for more sessions. Device samples are not job active time.")
    parser.add_argument("--gpu", action="store_true",
                        help="Also show host-wide NVIDIA samples, not attributed to any run (off by default).")
    parser.add_argument("--daemon-directory", type=Path, metavar="DIR", action="append", default=[],
                        help="Query this published daemon's verified status only. Repeat for more owners.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, help="Loopback HTTP port, default 0 (choose an available port).")
    mode.add_argument("--json", action="store_true",
                      help="Print one astrolabe.explorer/1 snapshot including every history row, then exit.")
    mode.add_argument("--export", type=Path, metavar="FILE.html",
                      help="Create a standalone snapshot outside the inputs. Run directories include "
                           "sequences, score tables and coordinates. Share only with authorized readers.")
    commands.set_handler(parser, run, requirements=commands.core_requirements, _cuda_preinitialize=False)


def _observe(args):
    result = {"sampled_at": time.time(), "devices": [], "daemons": [], "warnings": []}
    if args.gpu:
        from astrolabe.runtime.telemetry import NvidiaSMISampler
        try:
            devices = NvidiaSMISampler(timeout=1.0)()
            result["devices"] = [
                {k: d[k] for k in ("index", "utilization", "free_bytes", "total_bytes")}
                for d in devices
            ]
            if not devices:
                result["warnings"].append("No NVIDIA devices reported by this host.")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            result["warnings"].append(f"GPU sample unavailable: {type(exc).__name__}")
    if args.daemon_directory:
        from astrolabe.cli.daemon_cli import DaemonCliError, collect_status
        for directory in args.daemon_directory:
            try:
                record, = collect_status(directory=directory)
            except (DaemonCliError, OSError, ValueError) as exc:
                result["warnings"].append(f"{directory.name}: daemon status unavailable ({type(exc).__name__})")
                continue
            item = {k: record.get(k) for k in ("backend", "state", "generation_verified")}
            if record.get("generation_verified"):
                item.update({k: record.get(k) for k in (
                    "queue_depth", "request_count", "completed_count", "failed_count",
                )})
            result["daemons"].append({"name": directory.name, **item})
    return result


def run(args):
    from astrolabe.posthoc.explorer import RunCatalog
    from astrolabe.posthoc.explorer_web import Explorer, serve, write_snapshot

    if not args.roots and not args.profile:
        raise ValueError("Supply a run directory or --profile SESSION.")
    try:
        args.roots = [path.expanduser() for path in args.roots]
        args.profile = [path.expanduser() for path in args.profile]
        args.daemon_directory = [path.expanduser() for path in args.daemon_directory]
        target = args.export.expanduser().absolute() if args.export is not None else None
    except RuntimeError as exc:
        raise ValueError(f"Cannot expand a local path: {exc}. Use an absolute path.") from exc
    if args.port is not None and not 0 <= args.port <= 65535:
        raise ValueError("--port must be between 0 and 65535.")
    if target is not None:
        if target.suffix.lower() != ".html":
            raise ValueError("--export needs a new .html file.")
        for root in [*args.roots, *args.profile, *args.daemon_directory]:
            if target.resolve().is_relative_to(root.resolve()):
                raise ValueError("Choose an --export path outside the input directories.")
    for folder in [*args.roots, *args.profile]:
        if not folder.is_dir():
            raise ValueError(f"Not a directory: {folder}. Supply a run, batch or profile directory.")
    monitor = (lambda: _observe(args)) if args.gpu or args.daemon_directory else None
    catalog = RunCatalog(args.roots) if args.roots else None
    app = Explorer(catalog, args.profile, monitor)
    if args.json:
        print(json.dumps(app.snapshot(include_files=False), ensure_ascii=False, allow_nan=False))
    elif target is not None:
        write_snapshot(app, target)
        print(f"Saved offline snapshot: {target}")
    else:
        serve(app, args.port or 0)
    return 0

"""Argparse entry point for offline profiling diagnostics (no model imports)."""

from __future__ import annotations

import argparse
import json
import sys
from textwrap import shorten


def register_commands(
    parser: argparse.ArgumentParser,
) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Register the same profile commands for the launcher and the main CLI."""
    commands = parser.add_subparsers(dest="profile_cmd", required=True)
    report = commands.add_parser("report", help="Write summary.json, report.html and trace.json")
    report.add_argument("directory", metavar="DIR")
    report.add_argument("--output", metavar="DIR", help="Output directory (default: session directory)")
    compare = commands.add_parser("compare", help="Compare two profiling sessions")
    compare.add_argument("baseline", metavar="BASE")
    compare.add_argument("candidate", metavar="CANDIDATE")
    compare.add_argument("--output", metavar="DIR", help="Also write comparison.json and comparison.html")
    for command in (report, compare):
        command.add_argument(
            "--json", action="store_true",
            help="Print full JSON even on a terminal (always JSON when redirected)",
        )
    return report, compare


def _terminal_line(text: str, width: int) -> str:
    return shorten("".join(char if char.isprintable() else " " for char in text),
                   width=width, placeholder="...")


def _print_summary(command: str, result: dict) -> None:
    from .report import gpu_sampling, gpu_sampling_label

    summary = result["summary"]
    if command == "report":
        sessions = (("Session", summary),)
    else:
        print("Diagnostic comparison only. These timings do not establish a speedup.")
        sessions = (("Baseline", summary["baseline"]), ("Candidate", summary["candidate"]))
    for label, session_report in sessions:
        status = session_report["session"].get("status")
        status = (_terminal_line(status, 40) if isinstance(status, str) else "") or "unknown"
        exception = session_report["session"].get("exception_type")
        if isinstance(exception, str) and exception:
            status += f" ({_terminal_line(exception, 64)})"
        duration = session_report["full_run_window"]["duration_ns"]
        elapsed = f"{duration / 1_000_000_000:.4g} s" if duration is not None else "unknown"
        errors = sum(module["errors"] for module in session_report["modules"].values())
        print(f"{label}: {status}, elapsed {elapsed}, observed span errors: {errors}")
        print("  " + gpu_sampling_label(gpu_sampling(session_report)))
        if not session_report["session"]:
            print("  Missing or invalid session.json. Check the profile directory.")
        if not session_report["modules"]:
            print("  No recorded spans. Check events-*.jsonl before interpreting timings.")

    warnings = summary["warnings"]
    if warnings:
        print(f"Warnings: {len(warnings)}. Use --json for details.")

    if result["paths"]:
        print("Artifacts:")
        for path in result["paths"].values():
            print(f"  {path}")
    else:
        print("No artifacts written. Use --output DIR to save the comparison.")


def run_command(args: argparse.Namespace) -> int:
    from .report import compare_sessions, report_session

    try:
        if args.profile_cmd == "report":
            result = report_session(args.directory, args.output)
        else:
            result = compare_sessions(args.baseline, args.candidate, args.output)
        if args.json or not sys.stdout.isatty():
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            _print_summary(args.profile_cmd, result)
    except (OSError, ValueError) as exc:
        print(f"profiling {args.profile_cmd}: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="astrolabe profile", description="Offline observational profiling diagnostics")
    register_commands(parser)
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

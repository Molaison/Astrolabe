"""Shared legacy/post-Wave-10 CLI module resolver for posthoc validation scripts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import subprocess
import time
from typing import Any
from pathlib import Path

ACCEPTED_CLI_MODULES = frozenset({"astrolabe.cli", "astrolabe.cli.main"})
SAFE_INTERPRETER_FLAGS = frozenset({"-u", "-B"})


def resolve_cli_entry(repo_root: Path | str) -> tuple[str, Path]:
    """Resolve the Astrolabe CLI ``-m`` module name and source path for ``repo_root``.

    Supports both the post-Wave-10 package layout (``astrolabe/cli/main.py`` ->
    ``astrolabe.cli.main``) and the pre-Wave-10 single-file layout
    (``astrolabe/cli.py`` -> ``astrolabe.cli``). Raises ``FileNotFoundError``
    if neither entry file exists.
    """
    root = Path(repo_root).expanduser().resolve()
    modern = root / "astrolabe" / "cli" / "main.py"
    if modern.is_file():
        return "astrolabe.cli.main", modern
    legacy = root / "astrolabe" / "cli.py"
    if legacy.is_file():
        return "astrolabe.cli", legacy
    raise FileNotFoundError(
        f"Astrolabe CLI entry module not found under {root} "
        "(expected astrolabe/cli/main.py or astrolabe/cli.py)"
    )


def resolve_cli_module(repo_root: Path | str) -> str:
    """Return the ``python -m`` CLI module name for ``repo_root``."""
    module, _ = resolve_cli_entry(repo_root)
    return module


def resolve_cli_file(repo_root: Path | str) -> Path:
    """Return the CLI entry source file path for ``repo_root``."""
    _, path = resolve_cli_entry(repo_root)
    return path


def rewrite_cli_module_command(
    base_command: Sequence[str],
    *,
    target_repo_root: Path | str,
    expected_base_module: str | None = None,
) -> list[str]:
    """Validate a frozen ``python -m astrolabe.cli[.main]`` command and retarget it.

    Accepts frozen commands invoking either ``astrolabe.cli`` (pre-Wave-10) or
    ``astrolabe.cli.main`` (post-Wave-10) and replaces only the CLI module token
    with the module valid for ``target_repo_root``. Interpreter flags before
    ``-m`` are either preserved (when known safe) or rejected explicitly so
    flags such as ``-I`` or ``-X dev`` are never silently discarded.
    """
    command = [str(part) for part in base_command]
    if not command:
        raise ValueError("public command is empty")
    try:
        index = command.index("-m")
    except ValueError as error:
        raise ValueError("public command has no python -m module form") from error
    if index == 0:
        raise ValueError("public command is missing python executable before -m")
    interpreter_flags = command[1:index]
    unsupported_flags = [
        flag for flag in interpreter_flags if flag not in SAFE_INTERPRETER_FLAGS
    ]
    if unsupported_flags:
        raise ValueError(
            "public command has unsupported interpreter arguments before -m: "
            f"{interpreter_flags!r}"
        )
    module_slice = command[index + 1 : index + 2]
    if not module_slice or module_slice[0] not in ACCEPTED_CLI_MODULES:
        raise ValueError(
            "public command must invoke astrolabe.cli or astrolabe.cli.main "
            f"(got {module_slice[0] if module_slice else None!r})"
        )
    current_module = module_slice[0]
    if expected_base_module is not None:
        if expected_base_module not in ACCEPTED_CLI_MODULES:
            raise ValueError(
                f"expected_base_module must be in {sorted(ACCEPTED_CLI_MODULES)!r} "
                f"(got {expected_base_module!r})"
            )
        if current_module != expected_base_module:
            raise ValueError(
                f"public command invokes {current_module!r} which does not match "
                f"base CLI module {expected_base_module!r}"
            )
    target_module = resolve_cli_module(target_repo_root)
    return [*command[: index + 1], target_module, *command[index + 2 :]]


def run_process(
    command: Sequence[str],
    *,
    error_type: type[RuntimeError],
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: int,
    cwd: Path | str | None = None,
) -> dict[str, Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_cwd = (
        Path(cwd).expanduser().resolve() if cwd is not None else None
    )
    started = time.monotonic()
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            env=dict(environment),
            cwd=str(resolved_cwd) if resolved_cwd is not None else None,
            timeout=int(timeout_s),
        )
    except subprocess.TimeoutExpired as error:
        stdout_path.write_bytes(error.stdout or b"")
        stderr_path.write_bytes(error.stderr or b"")
        raise error_type(
            f"process timed out after {timeout_s}s: {list(command)}"
        ) from error
    duration = time.monotonic() - started
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    record = {
        "command": list(command),
        "returncode": completed.returncode,
        "duration_s": duration,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }
    if resolved_cwd is not None:
        record["cwd"] = str(resolved_cwd)
    if completed.returncode != 0:
        raise error_type(
            f"process failed rc={completed.returncode}: {list(command)}; "
            f"stderr={str(stderr_path)}"
        )
    return record

"""Shared legacy/post-Wave-10 CLI module resolver for posthoc validation scripts."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

ACCEPTED_CLI_MODULES = frozenset({"astrolabe.cli", "astrolabe.cli.main"})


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
) -> list[str]:
    """Validate a frozen ``python -m astrolabe.cli[.main]`` command and retarget it.

    Accepts frozen commands invoking either ``astrolabe.cli`` (pre-Wave-10) or
    ``astrolabe.cli.main`` (post-Wave-10) and emits the CLI module valid for
    ``target_repo_root``.
    """
    command = [str(part) for part in base_command]
    if not command:
        raise ValueError("public command is empty")
    try:
        index = command.index("-m")
    except ValueError as error:
        raise ValueError("public command has no python -m module form") from error
    module_slice = command[index + 1 : index + 2]
    if not module_slice or module_slice[0] not in ACCEPTED_CLI_MODULES:
        raise ValueError(
            "public command must invoke astrolabe.cli or astrolabe.cli.main "
            f"(got {module_slice[0] if module_slice else None!r})"
        )
    target_module = resolve_cli_module(target_repo_root)
    return [command[0], "-m", target_module, *command[index + 2 :]]

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


OUTPUT_FORMAT_CHOICES = ("text", "json")
COMPLETION_SHELL_CHOICES = ("bash", "zsh")
APTAMER_TYPE_CHOICES = ("rna", "dna")
DOMAIN_SPLIT_MODE_CHOICES = ("full", "template")
RUN_SELECTION_CHOICES = ("all-passing", "representative-per-run")
RETENTION_RUN_SELECTION_CHOICES = (*RUN_SELECTION_CHOICES, "best-per-stage-with-ties")
DELETE_SCOPE_CHOICES = ("raw_model_results", "run_dir")
CONFIG_BASE_CHOICES = ("base", "template")
SYMMETRY_PREDOCKER_BACKEND_CHOICES = ("legacy", "rfdiffusion", "rpxdock")
SYMMETRY_INTERFACE_SELECTION_CHOICES = ("auto", "manual")
REFINE_LIGAND_POCKET_SCORING_MODE_CHOICES = ("vina", "retarget")

CYCLIC_ENCODING_CHOICES = (
    "head-to-tail",
    "head_to_tail",
    "headtail",
    "all",
    "all_bonds",
    "all-bonds",
    "global",
    "global-equivalent",
    "global_equivalent",
    "global-generic",
    "global_generic",
    "rfpeptide",
    "rfpeptide-like",
    "rfpeptide_like",
    "highfold",
    "highfold-cycpoem",
    "highfold_cycpoem",
    "cycpoem",
    "off",
    "none",
    "false",
    "0",
)


@dataclass(frozen=True)
class CommandRequirements:
    """Standalone requirements to combine with any selected run configurations.

    Software names refer to the install catalog. Commands and paths are
    runtime references, with the consuming option or component as the key.
    Manual entries describe dependencies the catalog cannot provision.
    Unresolved entries tell setup which missing information blocks installation.
    Python extras extend the CPU Astrolabe package in the chosen interpreter.
    The public resolver sets core_only when no additional runtime is needed.
    """

    software: tuple[str, ...] = ()
    required_commands: dict[str, str] = field(default_factory=dict)
    required_paths: dict[str, str] = field(default_factory=dict)
    manual: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    core_only: bool = False
    python_extras: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()


def core_requirements(namespace, consume_run_config) -> CommandRequirements:
    """This leaf requires only the normal Astrolabe installation."""
    return CommandRequirements()


def set_handler(
    parser: argparse.ArgumentParser,
    handler: Callable[[argparse.Namespace], int],
    *,
    parser_ref: bool = False,
    requirements: Callable[
        [argparse.Namespace, Callable[[Any], None]], CommandRequirements
    ] | None = None,
    **defaults: Any,
) -> None:
    values = {
        **defaults, "_handler": handler, "_handler_registered": handler,
        "_requirements_resolver": requirements, "_command_name": parser.prog,
    }
    if parser_ref:
        values["_parser"] = parser
    parser.set_defaults(**values)


def add_completion_choices(
    action: argparse.Action,
    choices: Sequence[str],
) -> argparse.Action:
    action.completion_choices = tuple(choices)
    return action


def add_output_format_argument(parser: argparse.ArgumentParser) -> argparse.Action:
    return parser.add_argument(
        "--format",
        choices=OUTPUT_FORMAT_CHOICES,
        default="text",
        help="Output format.",
    )


def add_doctor_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env",
        help=(
            "Environment YAML file. If omitted, check env/env_local.yaml then env.yaml "
            "under --config-dir (default: <repo>/config)."
        ),
    )
    parser.add_argument(
        "--task",
        help="Limit checks to dependencies of the named task template in the config directory.",
    )
    parser.add_argument(
        "--resolve", action="store_true",
        help="Resolve OmegaConf interpolations using current environment variables.",
    )
    parser.add_argument(
        "--show-ok", action="store_true",
        help="Include successful checks in text output.",
    )
    parser.add_argument(
        "--soft-fail", action="store_true",
        help="Report failed checks but exit 0. Invalid configuration still exits 2.",
    )
    parser.add_argument(
        "--python-deps", action="store_true",
        help="Check Python dependencies; discover selector-only modules without importing them.",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Also fail on unresolved interpolations. Implies --resolve and --python-deps.",
    )


def add_run_selection_argument(
    parser: argparse.ArgumentParser,
    *,
    help: str,
    choices: Sequence[str] = RUN_SELECTION_CHOICES,
) -> argparse.Action:
    return parser.add_argument(
        "--run-selection",
        choices=choices,
        default="all-passing",
        help=help,
    )


def add_cyclic_encoding_argument(parser: argparse.ArgumentParser) -> argparse.Action:
    return parser.add_argument(
        "--cyclic-encoding",
        default=None,
        choices=CYCLIC_ENCODING_CHOICES,
        help=(
            "Cyclic encoding scope for cyclization offsets: "
            "head-to-tail|all-bonds|rfpeptide-like|highfold-cycpoem|off."
        ),
    )


def add_aptamer_type_argument(parser: argparse.ArgumentParser) -> argparse.Action:
    return parser.add_argument(
        "--aptamer-type",
        default="rna",
        choices=APTAMER_TYPE_CHOICES,
        help="Aptamer chain A polymer type: rna|dna (default: rna).",
    )

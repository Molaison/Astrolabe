from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from astrolabe import run_script_path

if TYPE_CHECKING:
    from astrolabe.design.composition import DesignRun
    from astrolabe.design.repeats import RepeatRun
    from astrolabe.design.types import RunResult


_RUN_MODULE_ALIAS = "astrolabe_run_module"
_RUN_MODULE_LOCK = RLock()


def _load_run_module_from_path(run_path: Path):
    spec = importlib.util.spec_from_file_location(_RUN_MODULE_ALIAS, run_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load runner module spec from {run_path}")

    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
        raise
    return module


@lru_cache(maxsize=1)
def _load_run_module():
    """Return this installation's runner, sharing it with compatible imports."""
    run_path = run_script_path()
    if not run_path.is_file():
        raise FileNotFoundError(f"Runner module not found: {run_path}")
    resolved_path = run_path.resolve()

    def matches_runner(filename):
        return (
            isinstance(filename, (str, os.PathLike))
            and Path(filename).resolve() == resolved_path
        )

    with _RUN_MODULE_LOCK:
        run_spec = importlib.util.find_spec("run") if "run" not in sys.modules else None
        resolves_to_runner = matches_runner(getattr(run_spec, "origin", None))
        for name in ("run", _RUN_MODULE_ALIAS):
            if matches_runner(getattr(sys.modules.get(name), "__file__", None)):
                module = importlib.import_module(name)
                break
        else:
            if resolves_to_runner:
                # Use Python's import lock for concurrent ordinary imports of `run`.
                module = importlib.import_module("run")
            else:
                module = _load_run_module_from_path(run_path)

        sys.modules[_RUN_MODULE_ALIAS] = module
        # Leave unrelated loaded or discoverable `run` modules alone.
        if run_spec is None or resolves_to_runner:
            sys.modules.setdefault("run", module)
        return module


class Astrolabe:
    """Closed-loop sequence–structure design from a composed Hydra config.

    The application owns the existing repeat lifecycle. Evaluators, mutators,
    objectives and sequence synchronization remain configured by the input;
    constructing an application does not load a model or start a trajectory.
    """

    def __init__(self, config):
        self.config = config

    def run(self, *, planned_repeats: Sequence[RepeatRun] | None = None) -> RunResult | None:
        """Run a direct design composition or the configured repeat lifecycle."""
        from astrolabe.config.startup_validation import startup_validation_scope
        from astrolabe.profiling.integration import configured_profile

        with startup_validation_scope(self.config, require_inputs=True):
            with configured_profile(self.config):
                return self._run_validated(planned_repeats)

    def _run_validated(self, planned_repeats: Sequence[RepeatRun] | None) -> RunResult | None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        from astrolabe.design.composition import ControlRun, DesignRun

        if isinstance(self.config, (DesignRun, ControlRun)):
            return self.config.run()

        run = _load_run_module()

        def report_graceful_stop(completed_repeats: int, total_repeats: int) -> None:
            print(
                f"Graceful stop requested; exiting after repeat "
                f"{completed_repeats}/{total_repeats}.",
                file=sys.stderr,
                flush=True,
            )

        run.run_repeats(
            self.config, planned_repeats=planned_repeats,
            on_stop_requested=report_graceful_stop,
        )
        return None


def run_from_cfg(cfg, *, planned_repeats: Sequence[RepeatRun] | None = None) -> None:
    """CLI entry into the same public Astrolabe application lifecycle."""
    Astrolabe(cfg).run(planned_repeats=planned_repeats)

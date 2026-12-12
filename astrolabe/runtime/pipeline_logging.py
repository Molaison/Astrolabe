"""Logging setup, timing decorator, run provenance, and managed raw-directory cleanup."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
import functools
import hashlib
import json
import logging
import os
import pathlib
import shutil
import time
from typing import Any, Callable

import numpy as np

try:  # pragma: no cover - optional (should be installed via deps)
    from absl import logging as absl_logging
except Exception:  # pragma: no cover
    absl_logging = None

from astrolabe.config import run_config_lifecycle
from astrolabe.core.runtime_context import (
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.runtime.execution_audit import write_execution_audit
from astrolabe.utils.logging_utils import (
    AnsiPolicyFormatter,
    _is_tty,
    normalize_logging_config,
    parse_log_level,
    should_strip_console_ansi,
    should_strip_file_ansi,
)


class RawModelResultsCleanupError(RuntimeError):
    pass


class _ProgressConsoleHandler(logging.StreamHandler):
    """Summarize the run on a terminal without changing its log records."""

    def __init__(self, stream, outdir: pathlib.Path) -> None:
        super().__init__(stream)
        self.outdir = outdir

    def filter(self, record: logging.LogRecord) -> bool:
        if not super().filter(record):
            return False
        if not self._is_pipeline_info(record):
            return True
        if getattr(record, "astrolabe_progress", None) is not None:
            return bool(record.astrolabe_progress)

        message = record.msg
        if not isinstance(message, str):
            return True
        if message.startswith((
            "component=", "Deleted auto-managed raw_model_results_dir: ",
        )):
            return False
        if message in ("[%s] %-4s %-18s %s", "[%s] sites %s: %s%s"):
            return False
        return not (
            message.startswith("[")
            and message.partition("] ")[2].startswith((
                "changed_positions=", "No sequence changes applied.",
            ))
        )

    def format(self, record: logging.LogRecord) -> str:
        if not self._is_pipeline_info(record):
            return super().format(record)
        progress = getattr(record, "astrolabe_progress", None)
        if progress:
            return progress
        message = super().format(record)
        if message.startswith("stage_enter stage="):
            return message.partition(" evaluator=")[0]
        if message == "Pipeline completed successfully":
            return f"{message}. Results: {self.outdir}"
        return message

    @staticmethod
    def _is_pipeline_info(record: logging.LogRecord) -> bool:
        return (
            record.levelno == logging.INFO
            and not (record.exc_info or record.stack_info)
            and (record.name == "root" or record.name.startswith("astrolabe."))
        )


def timer(name: str = ""):
    """Decorator that reports the execution time of a function."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed_time = time.perf_counter() - start_time
            logging.debug(
                f"{name or func.__name__} executed in {elapsed_time:.6f} seconds"
            )
            return result

        return wrapper

    return decorator


def setup_logging(
    outdir: pathlib.Path,
    logging_config: dict | None = None,
    *,
    suppress_external_logging_fn: Callable[[], None] | None = None,
) -> None:
    """Configure logging handlers for the application."""
    logging_cfg = normalize_logging_config(logging_config or {})
    color_cfg = logging_cfg["color"]

    root_logger = logging.getLogger()
    # Keep root at DEBUG so debug.log can capture tracebacks + debug diagnostics,
    # while console output remains INFO via its handler level.
    root_logger.setLevel(logging.DEBUG)

    # Clear existing handlers (for repeated runs)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    base_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    console_format = "%(message)s"
    formatter_kwargs = {
        "fmt": base_format,
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }

    stream = logging.StreamHandler().stream
    console_strip_ansi = should_strip_console_ansi(color_cfg["console"], stream)
    file_strip_ansi = should_strip_file_ansi(color_cfg["file"])

    info_formatter = AnsiPolicyFormatter(
        **formatter_kwargs,
        strip_ansi_sequences=file_strip_ansi,
    )
    debug_formatter = AnsiPolicyFormatter(
        **formatter_kwargs,
        strip_ansi_sequences=file_strip_ansi,
    )
    console_formatter = AnsiPolicyFormatter(
        fmt=console_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        strip_ansi_sequences=console_strip_ansi,
    )

    # Create log directory if it doesn't exist
    log_dir = outdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # File handlers
    info_handler = logging.FileHandler(log_dir / "info.log", encoding="utf-8")
    info_handler.setLevel(parse_log_level(logging_cfg.get("info_file_level"), logging.INFO))
    info_handler.setFormatter(info_formatter)
    root_logger.addHandler(info_handler)

    debug_handler = logging.FileHandler(log_dir / "debug.log", encoding="utf-8")
    debug_handler.setLevel(parse_log_level(logging_cfg.get("debug_file_level"), logging.DEBUG))
    debug_handler.setFormatter(debug_formatter)
    root_logger.addHandler(debug_handler)

    # Console handler
    console_level = parse_log_level(logging_cfg.get("console_level"), logging.INFO)
    if console_level == logging.INFO and _is_tty(stream):
        stream_handler = _ProgressConsoleHandler(stream, outdir)
    else:
        stream_handler = logging.StreamHandler(stream)
    stream_handler.setLevel(console_level)
    stream_handler.setFormatter(console_formatter)
    root_logger.addHandler(stream_handler)

    # Suppress verbose external logging
    suppress_fn = (
        _suppress_external_logging
        if suppress_external_logging_fn is None
        else suppress_external_logging_fn
    )
    suppress_fn()


def _suppress_external_logging() -> None:
    """Suppress verbose logging from external libraries."""
    if absl_logging is not None:
        absl_logging.set_verbosity(absl_logging.ERROR)

    jax_logger = logging.getLogger("jax._src.xla_bridge")
    jax_logger.setLevel(logging.WARNING)
    logging.getLogger("protenix").setLevel(logging.WARNING)
    logging.getLogger("protenix.data.constraint_featurizer").setLevel(logging.WARNING)
    logging.getLogger("pyrosetta").setLevel(logging.WARNING)
    logging.getLogger("pyrosetta.rosetta").setLevel(logging.WARNING)
    logging.getLogger("prody").setLevel(logging.ERROR)
    logging.getLogger(".prody").setLevel(logging.ERROR)

    import warnings

    warnings.filterwarnings(
        "ignore", category=UserWarning, module="hydra._internal.defaults_list"
    )
    warnings.filterwarnings("ignore", category=FutureWarning, module="networkx")
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="huggingface_hub.file_download",
    )

    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    os.environ["GLOG_minloglevel"] = "3"

    # Optional: make ProDy quiet if available (used by some docking utilities).
    from astrolabe.runtime.model_pool import (
        LifecycleDependencyError,
        import_lifecycle_dependency,
    )

    try:
        prody = import_lifecycle_dependency("prody")

        prody.utilities.logger.PackageLogger.verbosity = None
    except LifecycleDependencyError:
        raise
    except Exception:
        pass


def finish_run_provenance(
    args,
    state: str,
    *,
    error: BaseException | None = None,
    runtime_context=None,
    evaluation_journal_fn: Callable[[], Any] | None = None,
) -> None:
    """Record the terminal run state; never raises, so it cannot mask pipeline errors."""
    if args is None:
        return
    with bind_runtime_context(runtime_context) as ctx:
        run_config_lifecycle.finish_run_provenance(args, state, error=error)
        try:
            decisions = ctx.components.decisions
        except RuntimeError:
            decisions = None
        if evaluation_journal_fn is not None:
            journal = evaluation_journal_fn()
        else:
            try:
                journal = ctx.components.evaluation_journal
            except (RuntimeError, ValueError):
                journal = None
        out_dir = getattr(args, "out_dir", None)
        if out_dir is not None:
            write_execution_audit(
                out_dir,
                status=state,
                decisions=decisions,
                journal=journal,
            )


def _cleanup_auto_managed_raw_dir(*, args, succeeded: bool, raw_retention=None) -> None:
    if args is None:
        return
    if not getattr(args, "_raw_model_results_dir_auto_managed", False):
        return
    if not succeeded:
        # Keep auto-managed raw results on failure to aid debugging.
        logging.info(
            "Keeping auto-managed raw_model_results_dir due to failure: %s",
            getattr(args, "raw_model_results_dir", None),
        )
        return
    raw_dir = getattr(args, "raw_model_results_dir", None)
    if raw_dir is None:
        return
    raw_dir = pathlib.Path(str(raw_dir))
    if raw_retention is not None:
        try:
            raw_retention.validate_cleanup(raw_dir)
        except (OSError, ValueError) as exc:
            logging.warning(
                "Keeping auto-managed raw_model_results_dir=%s: native sample retention "
                "unavailable (%s); scientific evaluation status is unchanged",
                raw_dir,
                exc,
            )
            return

    marker = getattr(args, "_raw_model_results_dir_marker", None)
    if not marker:
        raise RawModelResultsCleanupError(
            f"Refusing to delete auto-managed raw_model_results_dir without marker: {raw_dir}"
        )

    marker_path = pathlib.Path(str(marker))
    try:
        marker_exists = marker_path.exists()
    except OSError as exc:
        raise RawModelResultsCleanupError(
            f"Failed to verify cleanup marker for auto-managed raw_model_results_dir: {raw_dir}"
        ) from exc
    if not marker_exists:
        raise RawModelResultsCleanupError(
            f"Refusing to delete auto-managed raw_model_results_dir without marker: {raw_dir}"
        )

    try:
        shutil.rmtree(raw_dir)
        logging.info("Deleted auto-managed raw_model_results_dir: %s", raw_dir)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RawModelResultsCleanupError(
            f"Failed to delete auto-managed raw_model_results_dir: {raw_dir}"
        ) from exc


def _current_stage_name(*, runtime_context=None) -> str | None:
    ctx = resolve_runtime_context(runtime_context)
    try:
        stage_manager = ctx.components.stage_manager
    except RuntimeError:
        return None
    if stage_manager is None:
        return None
    return getattr(stage_manager, "current_stage", None)


def _evaluator_event_alias(evaluator: Any) -> str:
    for attr in ("alias", "name", "_alias"):
        value = getattr(evaluator, attr, None)
        if value:
            return str(value)
    return evaluator.__class__.__name__


def _format_oligo_names(oligo_names: list[str] | None) -> str | None:
    if oligo_names is None:
        return None
    return ",".join(str(name) for name in oligo_names)


def _evaluation_journal(*, runtime_context=None):
    ctx = resolve_runtime_context(runtime_context)
    try:
        return ctx.components.evaluation_journal
    except (RuntimeError, ValueError):
        return None


def _proposal_slot(runtime_config):
    slot = (
        runtime_config.get("proposal_supply_slot")
        if isinstance(runtime_config, Mapping)
        else None
    )
    return slot if isinstance(slot, Mapping) and slot.get("slot_id") else None


def _proposal_identity_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return _proposal_identity_value(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            content = _proposal_identity_value(value.tolist())
            return {
                "array_dtype": value.dtype.str,
                "array_shape": list(value.shape),
                "values": content,
            }
        return {
            "array_dtype": value.dtype.str,
            "array_shape": list(value.shape),
            "array_sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
    if isinstance(value, Enum):
        return {
            "enum": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": value.value,
        }
    if isinstance(value, pathlib.Path):
        path_value = {"path": str(value)}
        try:
            if value.is_file():
                digest = hashlib.sha256()
                with value.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                path_value["sha256"] = digest.hexdigest()
            else:
                path_value["exists"] = value.exists()
        except OSError as exc:
            path_value["unreadable"] = f"{type(exc).__name__}:{exc.errno}"
        return path_value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                item.name: _proposal_identity_value(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        return {
            str(key): _proposal_identity_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_proposal_identity_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_proposal_identity_value(item) for item in value), key=repr)
    if isinstance(value, bytes):
        return {
            "bytes_sha256": hashlib.sha256(value).hexdigest(),
            "length": len(value),
        }
    raise TypeError(
        f"Unsupported evaluator-input identity value: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _proposal_input_identity(
    observations, inputs=None, *, evaluator=None, stage=None, step=None
):
    if observations is None:
        return None
    payload = {
        "observations": [
            {
                "oligomer": item.oligomer,
                "chains": item.chains,
                "rng_seeds": item.rng_seeds,
            }
            for item in observations
        ],
        "inputs": _proposal_identity_value(inputs) if inputs is not None else None,
        "evaluator": (
            f"{type(evaluator).__module__}.{type(evaluator).__qualname__}:"
            f"{_evaluator_event_alias(evaluator)}"
            if evaluator is not None
            else None
        ),
        "stage": stage,
        "step": step,
    }
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _proposal_work_item_identity(work_items):
    identities = _proposal_work_item_identities(work_items)
    return hashlib.sha256(
        json.dumps(identities, separators=(",", ":")).encode()
    ).hexdigest()


def _proposal_work_item_identities(work_items):
    from astrolabe.evaluators.evidence import observe_evaluation_inputs

    return [
        _proposal_input_identity(
            observe_evaluation_inputs(item.inputs),
            item.inputs,
            evaluator=item.evaluator,
            stage=item.stage,
            step=item.step,
        )
        for item in work_items
    ]


def _record_proposal_evaluation(
    runtime_config,
    *,
    status,
    input_identity=None,
    invocation_id=None,
    error=None,
    runtime_context=None,
):
    slot = _proposal_slot(runtime_config)
    if slot is None:
        return
    ctx = resolve_runtime_context(runtime_context)
    supply = ctx.components.proposal_supply
    if supply is None:
        return
    complete = supply.record_evaluation(
        slot["slot_id"],
        status=status,
        input_identity=input_identity,
        invocation_id=invocation_id,
        error=error,
    )
    if status == "evaluated" and complete and isinstance(runtime_config, dict):
        # A stage-entry/reassessment can evaluate the unchanged parent again
        # after this candidate slot is complete. Do not attach that separate
        # execution to a consumed proposal permission.
        runtime_config.pop("proposal_supply_slot", None)


def _execution_stage_name(*, runtime_context=None):
    ctx = resolve_runtime_context(runtime_context)
    journal = _evaluation_journal(runtime_context=ctx)
    if journal is not None and journal.has_execution_stage:
        return journal.current_execution_stage
    try:
        manager = ctx.components.stage_manager
    except RuntimeError:
        return None
    gate = getattr(manager, "transition_consistency_gate_context", None)
    return (
        getattr(gate, "target_stage", None)
        if gate is not None
        else _current_stage_name(runtime_context=ctx)
    )

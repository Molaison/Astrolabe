"""Opt-in, best-effort profiling without importing model libraries.

Span CPU time is that of the calling Python thread, not the sum of native
worker threads. No operation synchronizes an accelerator. cProfile is explicitly
opt-in and perturbs execution. Importing this package starts no collection.
"""

from .core import (
    ProfileConfig,
    active_session_directory,
    child_environment,
    event,
    flush,
    profile_session,
    profiled,
    span,
)
from .deep import (
    DeepProfileResult,
    DeepProfiler,
    deep_profile_scope,
    parse_pstats_file,
    parse_pstats_files,
    write_deep_hotspot,
)
from .stages import (
    STANDARD_STAGES,
    StageRecorder,
    format_stage_summary_table,
    stage_name,
    stage_span,
    summarize_stage_events,
)

__all__ = [
    "ProfileConfig",
    "active_session_directory",
    "profile_session",
    "span",
    "profiled",
    "event",
    "flush",
    "child_environment",
    "STANDARD_STAGES",
    "StageRecorder",
    "stage_span",
    "stage_name",
    "summarize_stage_events",
    "format_stage_summary_table",
    "DeepProfiler",
    "DeepProfileResult",
    "deep_profile_scope",
    "write_deep_hotspot",
    "parse_pstats_file",
    "parse_pstats_files",
]

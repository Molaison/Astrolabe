"""
Astrolabe closed-loop sequence–structure design for molecular systems.

This module orchestrates the mutation and evaluation process for protein design,
using configured structure predictors, sequence mutators and stage objectives.
"""

if __name__ == "__main__":
    import hydra
    from astrolabe.cli.main import _run_from_config

    @hydra.main(version_base=None)
    def _compatibility_main(cfg):
        _run_from_config(cfg, autoselect_gpu=False)

    _compatibility_main()
    raise SystemExit(0)

import functools
import logging
import os
import pathlib
import sys

# Third-party imports
import hydra

# Local imports
from astrolabe.cli.argparser import parse_arguments
from astrolabe.config.loss_metadata import PYROSETTA_LOSS_TYPES
from astrolabe.config.configuration import (
    dispatch_selected_search,
    selects_proposal_only,
    validate_execution_selection,
)
from astrolabe.design.native_flow import native_phase
from astrolabe.design.repeats import (
    RepeatRun,
    materialize_repeat,
    plan_repeat_runs,
)
from astrolabe.evaluators.evidence import (
    attach_evaluation_records,
    observe_evaluation_inputs,
)
from astrolabe.evaluators.structure_output import publish_source_structures
from astrolabe.evaluators.utils import ComplexPoses, construct_evaluators
from astrolabe.losses.base import LossEngine
from astrolabe.mutators.base import build_mutators
from astrolabe.core.reference_selection import build_reference_selection
from astrolabe.runtime import pipeline_driver as _pipeline_driver
from astrolabe.runtime import pipeline_eval as _pipeline_eval
from astrolabe.runtime import pipeline_init as _pipeline_init
from astrolabe.runtime import pipeline_logging as _pipeline_logging
from astrolabe.runtime import pipeline_outputs as _pipeline_outputs
from astrolabe.runtime import pipeline_setup as _pipeline_setup
from astrolabe.runtime.execution_audit import EvaluationJournal
from astrolabe.runtime.graceful_shutdown import install_handlers, stop_requested
from astrolabe.runtime.pipeline_eval import (
    EvaluationResultItem,
    EvaluationWorkItem,
    _evaluation_item_id,
)
from astrolabe.runtime.pipeline_init import (
    _needs_molfile_to_params,
    _resolve_initializer_mode,
    _selects_hipae,
    _uses_alphafold3_evaluator,
    _validate_nonstandard_backend_compat,
    apply_cyclization,
    build_initializer,
    calculate_token_numbers,
)
from astrolabe.runtime.pipeline_logging import (
    RawModelResultsCleanupError,
    _cleanup_auto_managed_raw_dir,
    _current_stage_name,
    _evaluation_journal,
    _evaluator_event_alias,
    _execution_stage_name,
    _format_oligo_names,
    _proposal_identity_value,
    _proposal_input_identity,
    _proposal_slot,
    _proposal_work_item_identities,
    _proposal_work_item_identity,
    _record_proposal_evaluation,
    _suppress_external_logging,
    timer,
)
from astrolabe.runtime.pipeline_outputs import (
    POST_EVAL_HOOK_LOSS_TYPES,
    _attach_evaluation_per_residue_scores,
    _config_get,
    _cpu_postprocess_workers,
    _evaluation_artifact_summary,
    _evaluation_result_event_fields,
    _evaluation_scheduling_config,
    _loss_computer_needs_complex_poses,
    _loss_computer_needs_post_eval_hook,
    _loss_computer_needs_pyrosetta_runtime,
    _loss_computer_specs,
    _merge_standard_scores,
    _overlap_cpu_postprocess_enabled,
    _post_eval_hook_config,
    _standard_score_metric_mean,
    _standard_scores_field_names,
)
from astrolabe.runtime.pipeline_setup import (
    LazyEvaluatorMap,
    PreparedPipelineState,
    _prepare_reference_selection_runtime,
    _shutdown_pipeline_resources,
    initialize_global_config,
    setup_protomers,
)
from astrolabe.runtime.runtime_support import CloseReport, ResourceOwner
from astrolabe.design.stage_manager import StageManager
from astrolabe.structure_processors.base import initialize_predockers
from astrolabe.utils.base import (
    construct_standard_input,
    make_evaluation_runtime_config,
)
from astrolabe.utils.extra_residues import setup_extra_residues


logger = logging.getLogger(__name__)


def setup_logging(outdir: pathlib.Path, logging_config: dict | None = None) -> None:
    """Configure logging handlers for the application."""
    _pipeline_logging.setup_logging(
        outdir,
        logging_config,
        suppress_external_logging_fn=_suppress_external_logging,
    )


def reinitialize_random_segments_with_dplm(args, *, runtime_context=None) -> None:
    _pipeline_init.reinitialize_random_segments_with_dplm(
        args,
        runtime_context=runtime_context,
        apply_initializer_fn=apply_initializer,
    )


def apply_initializer(args, *, mutators=None, runtime_context=None):
    return _pipeline_init.apply_initializer(
        args,
        mutators=mutators,
        runtime_context=runtime_context,
        build_initializer_fn=build_initializer,
    )


_init_pyrosetta_runtime = _pipeline_outputs.init_pyrosetta_runtime
_global_config_bool = _pipeline_outputs._runtime_bool
_sync_enable_pyrosetta_from_loss_computer = (
    _pipeline_outputs.sync_enable_pyrosetta_from_loss_computer
)
_evaluation_result_needs_complex_poses = (
    _pipeline_outputs.evaluation_result_needs_complex_poses
)
_current_loss_computer = _pipeline_outputs.current_loss_computer
_needs_sample_loss_evidence = _pipeline_outputs.needs_sample_loss_evidence


_RUNNER = sys.modules[__name__]
_RUN_HOOKS = globals()


def _build_durable_recipe(cfg):
    from astrolabe.design.portable_native_builder import build_portable_native_recipe
    from astrolabe.design.portable_native_math import build_portable_native_math

    return build_portable_native_recipe(
        cfg,
        math_factory=build_portable_native_math,
        run_module=sys.modules[__name__],
    )


def _hooks_delegate(fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        kwargs.setdefault("hooks", _RUN_HOOKS)
        return fn(*args, **kwargs)

    return _wrapped


_ensure_evaluation_complex_poses = _hooks_delegate(
    _pipeline_eval._ensure_evaluation_complex_poses
)
_finalize_evaluation_result = _hooks_delegate(
    _pipeline_eval._finalize_evaluation_result
)
_apply_post_eval_hooks = _hooks_delegate(_pipeline_eval._apply_post_eval_hooks)
_should_evaluate_oligomers_incrementally = _hooks_delegate(
    _pipeline_eval._should_evaluate_oligomers_incrementally
)
_build_evaluation_work_items = _hooks_delegate(
    _pipeline_eval._build_evaluation_work_items
)
_execute_evaluation_work_item = _hooks_delegate(
    _pipeline_eval._execute_evaluation_work_item
)
_finalize_evaluation_result_item = _hooks_delegate(
    _pipeline_eval._finalize_evaluation_result_item
)
_merge_evaluation_result_items = _hooks_delegate(
    _pipeline_eval._merge_evaluation_result_items
)
_execute_evaluation_work_items = _hooks_delegate(
    _pipeline_eval._execute_evaluation_work_items
)
_evaluate_with_observability = _hooks_delegate(
    _pipeline_eval._evaluate_with_observability
)


@native_phase("prediction")
def _predict_with_observability(*args, **kwargs):
    return _observe_evaluation(*args, **kwargs)


_observe_evaluation = _hooks_delegate(_pipeline_eval._observe_evaluation)
perform_evaluation = _hooks_delegate(_pipeline_eval.perform_evaluation)
_evaluate_trajectory_proposal = _hooks_delegate(
    _pipeline_eval._evaluate_trajectory_proposal
)
load_or_evaluate_initial = _hooks_delegate(_pipeline_eval.load_or_evaluate_initial)

prepare_pipeline_state = _hooks_delegate(_pipeline_setup.prepare_pipeline_state)
_initialize_pipeline_math = _hooks_delegate(_pipeline_setup._initialize_pipeline_math)
_initialize_pipeline_inputs = _hooks_delegate(_pipeline_setup._initialize_pipeline_inputs)
prepare_pipeline_math = _hooks_delegate(_pipeline_setup.prepare_pipeline_math)
load_pipeline_components = _hooks_delegate(_pipeline_setup.load_pipeline_components)
_load_pipeline_components = _hooks_delegate(_pipeline_setup._load_pipeline_components)
initialize_pipeline_components = _hooks_delegate(
    _pipeline_setup.initialize_pipeline_components
)

run_optimization_loop = _hooks_delegate(_pipeline_driver.run_optimization_loop)
_finish_run_provenance = _hooks_delegate(_pipeline_driver._finish_run_provenance)
_propose_from_initial = _hooks_delegate(_pipeline_driver._propose_from_initial)
_run_pipeline = _hooks_delegate(_pipeline_driver._run_pipeline)
run_repeats = _hooks_delegate(_pipeline_driver.run_repeats)
_run_repeats_owned = _hooks_delegate(_pipeline_driver._run_repeats_owned)


def execute_mutation_step(
    mutators,
    evaluation_result,
    runtime_config,
    step,
    *,
    record_rejection=False,
    ordinary_proposals=None,
    accepted_revision=None,
):
    """Compatibility bridge; scientific stack owner is design.native_mutation."""
    from astrolabe.design.native_mutation import MutationStepRequest, execute_mutation

    return execute_mutation(
        MutationStepRequest(
            mutators,
            evaluation_result,
            runtime_config,
            step,
            False,
            record_rejection,
            ordinary_proposals,
            accepted_revision,
        )
    ).rejection


def execute_mutation_step_continuation(
    mutators,
    evaluation_result,
    runtime_config,
    step,
    *,
    cooperative=True,
    record_rejection=False,
    ordinary_proposals=None,
    accepted_revision=None,
):
    """Compatibility bridge; scientific stack owner is design.native_mutation."""
    from astrolabe.design.native_mutation import (
        MutationStepRequest,
        execute_mutation_continuation,
    )

    result = yield from execute_mutation_continuation(
        MutationStepRequest(
            mutators,
            evaluation_result,
            runtime_config,
            step,
            cooperative,
            record_rejection,
            ordinary_proposals,
            accepted_revision,
        )
    )
    return result.rejection


def _finalize_mutator_stack_pre_update(runtime_config, accepted):
    from astrolabe.design.native_mutation import finalize_mutation_stack

    return finalize_mutation_stack(runtime_config, accepted)


def _handle_stage_entry(
    *, args, step, evaluation_result, decisions, loss_computer, runtime_config, stage_manager
):
    """Legacy bridge; StageTransaction is the sole entry/rollback owner."""
    from astrolabe.design.native_flow import native_call
    from astrolabe.design.stage_transaction import StageEntryRequest, enter_stage

    return native_call(
        "stage",
        enter_stage,
        StageEntryRequest(
            args,
            step,
            evaluation_result,
            decisions,
            loss_computer,
            runtime_config,
            stage_manager,
            perform_evaluation,
            _evaluation_journal(),
        ),
    ).scores


def _initialize_optimization_state(
    args, loss_computer, initial_evaluation_result, stage_manager, runtime_config
):
    """Legacy caller bridge; use native_flow.initialize_optimization for new code."""
    from astrolabe.design.native_flow import (
        NativeInitializationRequest,
        initialize_optimization,
    )

    result = initialize_optimization(
        NativeInitializationRequest(
            _native_scientific_context(args, loss_computer, stage_manager, runtime_config),
            initial_evaluation_result,
        )
    )
    return result.decisions, result.scores


def _decide_evaluated_optimization_state(
    args,
    loss_computer,
    evaluation_result,
    stage_manager,
    runtime_config,
    decisions,
    step,
    *,
    finalize_mutations=True,
):
    """Legacy caller bridge; use native_flow.decide_evaluated for new code."""
    from astrolabe.design.native_flow import NativeStepRequest, decide_evaluated

    result = decide_evaluated(
        NativeStepRequest(
            _native_scientific_context(args, loss_computer, stage_manager, runtime_config),
            evaluation_result,
            decisions,
            step,
            finalize_mutations,
        )
    )
    return result.scores, result.accepted, result.stopped


def _advance_optimization_state(
    args, loss_computer, evaluation_result, stage_manager, runtime_config, decisions, step
):
    """Legacy caller bridge; use native_flow.advance_optimization for new code."""
    from astrolabe.design.native_flow import NativeStepRequest, advance_optimization

    result = advance_optimization(
        NativeStepRequest(
            _native_scientific_context(args, loss_computer, stage_manager, runtime_config),
            evaluation_result,
            decisions,
            step,
        )
    )
    return result.scores, result.accepted, result.stopped


def _native_scientific_context(args, loss_computer, stage_manager, runtime_config):
    from astrolabe.design.native_flow import NativeScientificContext

    return NativeScientificContext(
        args,
        loss_computer,
        stage_manager,
        runtime_config,
        perform_evaluation,
        _evaluate_trajectory_proposal,
    )


@hydra.main(version_base=None)
def main(args) -> None:
    """Main entry point for the protein astrolabe pipeline."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    run_repeats(args)

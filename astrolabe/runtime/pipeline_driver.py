"""Pipeline optimization loop, proposal-only, single-run, and repeat lifecycle driver."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
import json
import logging
import pathlib
from types import ModuleType
from typing import Any, Callable, Dict

from omegaconf import OmegaConf, open_dict

from astrolabe.cli.argparser import parse_arguments
from astrolabe.config.configuration import (
    dispatch_selected_search,
    selects_proposal_only,
    validate_execution_selection,
)
from astrolabe.core.runtime_context import (
    _ACTIVE_RUNTIME_CONTEXT,
    isolated_runtime_context,
    reset_runtime_context,
    resolve_runtime_context,
)
from astrolabe.design.owner import scientific_session
from astrolabe.design.repeats import RepeatRun, materialize_repeat, plan_repeat_runs
from astrolabe.losses.base import LossEngine
from astrolabe.runtime import pipeline_logging as _pipeline_logging
from astrolabe.runtime.graceful_shutdown import install_handlers, stop_requested
from astrolabe.runtime.pipeline_eval import (
    _evaluate_trajectory_proposal,
    load_or_evaluate_initial,
    perform_evaluation,
)
from astrolabe.runtime.pipeline_init import _selects_hipae
from astrolabe.runtime.pipeline_logging import (
    _cleanup_auto_managed_raw_dir,
    _evaluation_journal,
    setup_logging as _default_setup_logging,
)
from astrolabe.runtime.pipeline_outputs import _config_get
from astrolabe.runtime.pipeline_setup import (
    _context_scope,
    _hook,
    _hooks_scope,
    _resolve_hooks,
    _shutdown_pipeline_resources,
    initialize_pipeline_components,
    load_pipeline_components,
    prepare_pipeline_state,
)
from astrolabe.utils.base import construct_standard_input


def _default_execute_mutation_step(
    mutators,
    evaluation_result,
    runtime_config,
    step,
    *,
    record_rejection=False,
    ordinary_proposals=None,
    accepted_revision=None,
):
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


def _default_finalize_mutator_stack_pre_update(runtime_config, accepted):
    from astrolabe.design.native_mutation import finalize_mutation_stack

    return finalize_mutation_stack(runtime_config, accepted)


def run_optimization_loop(
    args,
    loss_computer: LossEngine,
    initial_evaluation_result,
    stage_manager,
    runtime_config: Dict,
    *,
    initial_loader=None,
    trajectory=None,
    runtime_context=None,
    hooks=None,
) -> Any:
    """Delegate the canonical optimization lifecycle to the native flow owner."""
    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        if trajectory is not None:
            return trajectory.optimize(
                loss_computer,
                stage_manager,
                runtime_config,
                initial_loader=initial_loader,
            )
        from astrolabe.design.native_flow import run_native_optimization

        return run_native_optimization(
            args=args,
            loss_computer=loss_computer,
            stage_manager=stage_manager,
            runtime_config=runtime_config,
            initial_evaluation_result=initial_evaluation_result,
            initial_loader=initial_loader,
            evaluate=_hook(active_hooks, "perform_evaluation", perform_evaluation),
            evaluate_proposal=_hook(
                active_hooks,
                "_evaluate_trajectory_proposal",
                _evaluate_trajectory_proposal,
            ),
        )


_RUNNER_SOURCE_FILE = str(pathlib.Path(__file__).resolve().parents[2] / "run.py")


class _RunnerModuleProxy(ModuleType):
    """Real ModuleType separating runner source identity from callable hooks."""

    def __init__(
        self,
        *,
        source_file: str,
        callables: dict[str, Any],
        base_runner: Any = None,
        name: str = "run",
    ) -> None:
        super().__init__(name)
        self.__file__ = source_file
        self._base_runner = base_runner
        for attr, value in callables.items():
            setattr(self, attr, value)

    def __getattr__(self, name: str) -> Any:
        base = self.__dict__.get("_base_runner")
        if base is not None:
            return getattr(base, name)
        raise AttributeError(f"runner {self.__name__!r} has no attribute {name!r}")


def _resolve_runner_proxy(runner: Any, active_hooks: Any) -> ModuleType:
    base_runner = runner if runner is not None else _hook(active_hooks, "_RUNNER", None)
    if isinstance(base_runner, ModuleType) and getattr(base_runner, "__file__", None):
        if active_hooks is None or active_hooks is base_runner.__dict__:
            return base_runner
        source_file = str(base_runner.__file__)
        module_name = str(getattr(base_runner, "__name__", "run") or "run")
    else:
        source_file = str(getattr(base_runner, "__file__", None) or _RUNNER_SOURCE_FILE)
        module_name = str(getattr(base_runner, "__name__", "run") or "run")
    callables = {
        "parse_arguments": _hook(
            active_hooks,
            "parse_arguments",
            getattr(base_runner, "parse_arguments", parse_arguments),
        ),
        "prepare_pipeline_state": _hook(
            active_hooks,
            "prepare_pipeline_state",
            getattr(base_runner, "prepare_pipeline_state", prepare_pipeline_state),
        ),
        "load_pipeline_components": _hook(
            active_hooks,
            "load_pipeline_components",
            getattr(base_runner, "load_pipeline_components", load_pipeline_components),
        ),
        "perform_evaluation": _hook(
            active_hooks,
            "perform_evaluation",
            getattr(base_runner, "perform_evaluation", perform_evaluation),
        ),
        "_evaluate_trajectory_proposal": _hook(
            active_hooks,
            "_evaluate_trajectory_proposal",
            getattr(
                base_runner,
                "_evaluate_trajectory_proposal",
                _evaluate_trajectory_proposal,
            ),
        ),
    }
    return _RunnerModuleProxy(
        source_file=source_file,
        callables=callables,
        base_runner=base_runner,
        name=module_name,
    )


def _finish_run_provenance(
    args,
    state: str,
    *,
    error: BaseException | None = None,
    runtime_context=None,
    hooks=None,
) -> None:
    """Record the terminal run state; never raises, so it cannot mask pipeline errors."""
    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        journal_fn = _hook(active_hooks, "_evaluation_journal", _evaluation_journal)
        _pipeline_logging.finish_run_provenance(
            args,
            state,
            error=error,
            runtime_context=runtime_context,
            evaluation_journal_fn=journal_fn,
        )


def _propose_from_initial(
    args,
    stage_manager,
    runtime_config,
    initial_loader,
    *,
    runtime_context=None,
    hooks=None,
):
    """Materialize the proposed genotype without evaluating or accepting it."""
    from astrolabe.runtime.runtime_support import atomic_text_writer

    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        if getattr(args.mutator, "proposal_batch", None) is not None:
            from astrolabe.mutators.proposal_batch import run_proposal_batch

            receipt = run_proposal_batch(
                args, stage_manager, initial_loader(), runtime_config
            )
            with atomic_text_writer(pathlib.Path(args.out_dir) / "proposals.json") as stream:
                json.dump(receipt, stream, indent=2, allow_nan=False)
                stream.write("\n")
            return
        from astrolabe.core.candidate_sources import initial_structure_scores
        from astrolabe.core.structure_chemistry import persist_declared_source_scores
        from astrolabe.evaluators.aggregation import evaluator_aliases
        from astrolabe.evaluators.utils import _merge_conf_with_defaults

        aliases = evaluator_aliases(stage_manager.execution_setting.evaluator)
        if len(aliases) != 1:
            raise ValueError(
                "Non-batch --proposal-only requires one explicitly configured initial structure source"
            )
        (alias,) = aliases
        term = args.evaluator.evaluator_terms[alias]
        if str(term["_type"]).lower() != "generated_structure":
            raise ValueError(
                "Non-batch --proposal-only requires explicit initial_structures; "
                "select the existing generated_structure source until unified source configuration is available"
            )
        source = _merge_conf_with_defaults(
            args.evaluator, "generated_structure", term, alias=alias
        )
        construct_input_fn = _hook(
            active_hooks, "construct_standard_input", construct_standard_input
        )
        inputs = construct_input_fn(stage_manager.current_oligo, args.seed)
        scores = initial_structure_scores(inputs, source.initial_structures, producer=alias)

        scores, declared_source_receipt = persist_declared_source_scores(
            scores, pathlib.Path(args.out_dir) / "source_scores",
        )
        ctx = resolve_runtime_context()
        mutators = stage_manager.current_mutators
        initial = {
            name: str(proto.sequence)
            for name, proto in ctx.design_state.protomers.items()
        }
        ctx.current_run_state.step = 1
        execute_mutation_fn = _hook(
            active_hooks, "execute_mutation_step", _default_execute_mutation_step
        )
        finalize_stack_fn = _hook(
            active_hooks,
            "_finalize_mutator_stack_pre_update",
            _default_finalize_mutator_stack_pre_update,
        )
        try:
            rejection = execute_mutation_fn(
                mutators, scores, runtime_config, step=1, record_rejection=True,
            )
            proposed = (
                None
                if rejection is not None
                else {
                    name: str(proto.mutated_sequence)
                    for name, proto in ctx.design_state.protomers.items()
                }
            )
            receipt = dict(
                status="proposed" if rejection is None else "infeasible",
                reason=None if rejection is None else rejection.reason,
                seed=args.seed,
                before_sequences=initial,
                after_sequences=proposed,
                global_mutation_budget=ctx.current_run_state.mutation_num,
                stage_budgets={mutator.alias: mutator.n_mutations() for mutator in mutators},
                telemetry={
                    mutator.alias: getattr(mutator, "last_mutation_telemetry", {})
                    for mutator in mutators
                },
            )
            if declared_source_receipt is not None:
                receipt["declared_source_scores"] = declared_source_receipt
        finally:
            finalize_stack_fn(runtime_config, accepted=False)
        with atomic_text_writer(pathlib.Path(args.out_dir) / "proposal.json") as stream:
            json.dump(receipt, stream, indent=2, default=str, allow_nan=False)
            stream.write("\n")


def _run_pipeline(
    cfg,
    *,
    explicit_core=None,
    runtime_context=None,
    runner=None,
    hooks=None,
) -> None:
    """Execute a single astrolabe run."""
    active_hooks = _resolve_hooks(hooks)
    target_runner = _resolve_runner_proxy(runner, active_hooks)

    args = None
    recipe = None
    trajectory = None
    succeeded = False
    active_error = None

    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        def finish(state, error=None):
            if state == "completed" or trajectory is None or not trajectory.previously_completed:
                _hook(active_hooks, "_finish_run_provenance", _finish_run_provenance)(
                    args, state, error=error
                )

        try:
            recovery = (
                cfg.get("recovery")
                if hasattr(cfg, "get")
                else getattr(cfg, "recovery", None)
            )
            from astrolabe.design.trajectory_recovery import selects_trajectory_recovery

            ordinary_recovery = selects_trajectory_recovery(cfg)
            setup_logging_fn = _hook(
                active_hooks, "setup_logging", _default_setup_logging
            )
            if recovery is not None and not ordinary_recovery:
                evaluator_conf = _config_get(cfg, "evaluator", None)
                terms = _config_get(evaluator_conf, "evaluator_terms", {}) or {}
                if any(
                    str(_config_get(term, "_type", "")).strip().lower()
                    == "generated_structure"
                    for term in terms.values()
                ):
                    raise ValueError(
                        "generated_structure evaluator does not support recovery; "
                        "use the ordinary run path with explicit initial_structures"
                    )
                mutator_conf = _config_get(cfg, "mutator", None)
                mutator_terms = _config_get(mutator_conf, "mutator_terms", {}) or {}
                if any(
                    str(_config_get(term, "_type", "")).strip().lower() == "rfd4"
                    for term in mutator_terms.values()
                ):
                    raise ValueError("RFD4 CLI recovery is unsupported")
                build_recipe_fn = _hook(active_hooks, "_build_durable_recipe", None)
                if build_recipe_fn is not None:
                    recipe = build_recipe_fn(cfg)
                else:
                    from astrolabe.design.portable_native_builder import (
                        build_portable_native_recipe,
                    )
                    from astrolabe.design.portable_native_math import (
                        build_portable_native_math,
                    )

                    recipe = build_portable_native_recipe(
                        cfg,
                        math_factory=build_portable_native_math,
                    )
                args = recipe.args
                setup_logging_fn(args.out_dir, getattr(args, "logging", None))
                logging.info("Starting durable Astrolabe design pipeline")
                recipe.run()
            else:
                if ordinary_recovery:
                    from astrolabe.design.trajectory_recovery import open_trajectory

                    args, trajectory = open_trajectory(cfg, target_runner)
                else:
                    args = _hook(active_hooks, "parse_arguments", parse_arguments)(cfg)
                setup_logging_fn(args.out_dir, getattr(args, "logging", None))
                logging.info("Starting Astrolabe design pipeline")

                # Initialize components
                loss_computer, stage_manager, inputs = (
                    _hook(
                        active_hooks,
                        "initialize_pipeline_components",
                        initialize_pipeline_components,
                    )(args)
                    if trajectory is None
                    else trajectory.prepare_pipeline(target_runner)
                )
                proposal_only = _hook(
                    active_hooks, "selects_proposal_only", selects_proposal_only
                )(cfg)
                supply = None
                if (
                    getattr(args.mutator, "proposal_batch", None) is not None
                    and not proposal_only
                ):
                    from astrolabe.config.mutator_config import ProposalBatchConfig
                    from astrolabe.mutators.proposal_batch import (
                        TrajectoryProposalSupply,
                    )

                    prefetch = ProposalBatchConfig.parse(
                        args.mutator.proposal_batch
                    ).prefetch
                    supply = TrajectoryProposalSupply(prefetch=prefetch)
                    ctx = resolve_runtime_context()
                    ctx.components.proposal_supply = supply
                    if prefetch:
                        # ResourceOwner closes in registration order. The supply
                        # must join its dispatcher before its lazy CPU client.
                        ctx.components.resource_owner.add(
                            supply, "mutator.proposal_prefetch"
                        )
                elif not proposal_only:
                    from astrolabe.config.mutator_config import ordinary_mutation_mode

                    if ordinary_mutation_mode(args.mutator) == "auto":
                        from astrolabe.mutators.proposal_batch import (
                            OrdinaryMutationProposals,
                        )

                        resolve_runtime_context().components.ordinary_mutation_proposals = (
                            OrdinaryMutationProposals()
                        )
                # Retain an eligible parent evaluation for selectors in later stages.
                runtime_config = {
                    "publish_hipae_pae": _hook(
                        active_hooks, "_selects_hipae", _selects_hipae
                    )(args)
                }
                runtime_config["mutator_stack_pre_update"] = bool(
                    getattr(getattr(args, "mutator", None), "stack_pre_update", False)
                )
                runtime_config["state_conflict_diagnostics"] = getattr(
                    getattr(args, "mutator", None),
                    "state_conflict_diagnostics",
                    None,
                )
                max_entropy = getattr(
                    getattr(args, "mutator", None),
                    "stack_pre_update_max_entropy",
                    None,
                )
                if max_entropy not in (None, "null", "None"):
                    runtime_config["mutator_stack_pre_update_max_entropy"] = float(
                        max_entropy
                    )

                if explicit_core is not None:
                    inputs = explicit_core.bind_inputs(inputs)

                def initial_loader():
                    evaluator = stage_manager.current_evaluator
                    capture = (
                        None
                        if explicit_core is None
                        else explicit_core.capture(evaluator, args.out_dir)
                    )
                    return _hook(
                        active_hooks,
                        "load_or_evaluate_initial",
                        load_or_evaluate_initial,
                    )(
                        args,
                        evaluator,
                        inputs,
                        runtime_config,
                        args.task_name,
                        loss_computer=loss_computer,
                        capture=capture,
                    )

                if proposal_only:
                    _hook(
                        active_hooks, "_propose_from_initial", _propose_from_initial
                    )(args, stage_manager, runtime_config, initial_loader)
                else:
                    with supply.running() if supply is not None else nullcontext():
                        _hook(
                            active_hooks,
                            "run_optimization_loop",
                            run_optimization_loop,
                        )(
                            args,
                            loss_computer,
                            None,
                            stage_manager,
                            runtime_config,
                            initial_loader=initial_loader,
                            trajectory=trajectory,
                        )
            logging.info("Pipeline completed successfully")
            succeeded = True

        except Exception as exc:
            # Include full traceback in debug/info logs.
            logging.exception("Pipeline failed")
            active_error = exc
            finish("failed", exc)
            raise
        except BaseException as exc:
            # Interruptions (KeyboardInterrupt/SystemExit) must never be recorded as
            # completion; provenance keeps the failure visible for the run directory.
            active_error = exc
            finish("interrupted", exc)
            raise
        else:
            finish("completed")
        finally:
            cleanup_error = None
            report = None
            try:
                if recipe is not None:
                    recipe.close()
            except BaseException as error:
                cleanup_error = error
            try:
                report = _hook(
                    active_hooks,
                    "_shutdown_pipeline_resources",
                    _shutdown_pipeline_resources,
                )()
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
                else:
                    cleanup_error.add_note(
                        f"pipeline resource cleanup also failed: {error!r}"
                    )
            if report is not None and not report.complete:
                if cleanup_error is None:
                    cleanup_error = RuntimeError(
                        "Pipeline resources have unresolved cleanup"
                    )
                cleanup_error.cleanup_report = report
                cleanup_error.cleanup_owner = (
                    resolve_runtime_context().components.resource_owner
                )
            try:
                _hook(
                    active_hooks,
                    "_cleanup_auto_managed_raw_dir",
                    _cleanup_auto_managed_raw_dir,
                )(args=args, succeeded=succeeded and cleanup_error is None)
            finally:
                if trajectory is not None:
                    trajectory.close()
            if cleanup_error is not None:
                if active_error is not None:
                    active_error.add_note(
                        f"pipeline cleanup failed: {cleanup_error!r}"
                    )
                    active_error.cleanup_error = cleanup_error
                else:
                    finish("failed", cleanup_error)
                    raise cleanup_error


@scientific_session
def run_repeats(
    base_cfg: Any,
    *,
    planned_repeats: Sequence[RepeatRun] | None = None,
    on_stop_requested: Callable[[int, int], None] | None = None,
    hooks=None,
) -> None:
    """Validate first, then own resources around the scientific repeat lifecycle."""
    from astrolabe.config.startup_validation import validate_startup_config
    from astrolabe.profiling.integration import configured_profile
    from astrolabe.runtime.session import resource_session

    active_hooks = _resolve_hooks(hooks)
    from astrolabe.config.mutator_config import trajectory_buffer_batch

    batch = trajectory_buffer_batch(base_cfg)
    if batch != (base_cfg.get("mutator") or {}).get("proposal_batch"):
        # Freeze the same canonical value for startup, both trajectory owners,
        # the saved config and the recovery contract (no per-step env reads).
        base_cfg = OmegaConf.merge(base_cfg, {"mutator": {"proposal_batch": batch}})
    validate_startup_config(base_cfg, require_inputs=True)
    execution = base_cfg.get("execution") if hasattr(base_cfg, "get") else None
    if OmegaConf.is_config(execution):
        execution = OmegaConf.to_container(execution, resolve=True)
    with _hooks_scope(active_hooks), configured_profile(base_cfg), resource_session(
        execution
    ):
        _hook(active_hooks, "_run_repeats_owned", _run_repeats_owned)(
            base_cfg,
            planned_repeats=planned_repeats,
            on_stop_requested=on_stop_requested,
        )


def _run_repeats_owned(
    base_cfg: Any,
    *,
    planned_repeats: Sequence[RepeatRun] | None = None,
    on_stop_requested: Callable[[int, int], None] | None = None,
    runtime_context=None,
    hooks=None,
) -> None:
    """Preserve configured repeats, seeds and graceful-stop boundaries."""
    from astrolabe.runtime.model_execution import repeat_client_scope

    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks), ExitStack() as resources:
        search = base_cfg.get("search") if hasattr(base_cfg, "get") else None
        if search is not None:
            resume = search.get("resume", False)
            if type(resume) is not bool:
                raise ValueError("search.resume must be boolean")
            if resume:
                repeats = base_cfg.get("repeats", 1)
                repeat_plan = base_cfg.get("repeat_plan")
                planned = (
                    repeat_plan.get("count")
                    if repeat_plan is not None and hasattr(repeat_plan, "get")
                    else None
                )
                if type(repeats) is not int or repeats != 1 or planned not in (None, 1):
                    raise ValueError("search.resume=true requires exactly one repeat")
        validate_selection_fn = _hook(
            active_hooks, "validate_execution_selection", validate_execution_selection
        )
        validate_selection_fn(base_cfg)
        repeats = (
            _hook(active_hooks, "plan_repeat_runs", plan_repeat_runs)(base_cfg)
            if planned_repeats is None
            else planned_repeats
        )
        explicit_core = None
        if base_cfg.get("explicit_core") is not None:
            from astrolabe.evaluators.explicit_core import parse_explicit_core

            explicit_core = parse_explicit_core(base_cfg)
            if len(repeats) != 1:
                raise ValueError("explicit_core requires exactly one repeat")

        _hook(active_hooks, "install_handlers", install_handlers)()

        materialize_fn = _hook(active_hooks, "materialize_repeat", materialize_repeat)
        dispatch_fn = _hook(
            active_hooks, "dispatch_selected_search", dispatch_selected_search
        )
        run_pipeline_fn = _hook(active_hooks, "_run_pipeline", _run_pipeline)
        stop_requested_fn = _hook(active_hooks, "stop_requested", stop_requested)

        if runtime_context is not None and len(repeats) > 1:
            raise ValueError(
                "An explicit runtime_context cannot be shared across multiple repeats"
            )
        isolate_per_repeat = (
            runtime_context is None and _ACTIVE_RUNTIME_CONTEXT.get() is not None
        )

        if len(repeats) > 1:
            resources.enter_context(repeat_client_scope())
        for repeat in repeats:
            run_cfg = materialize_fn(base_cfg, repeat)
            if (
                planned_repeats is not None
                and repeat.total > 1
                and run_cfg.get("recovery") is not None
            ):
                # The durable owner receives one fresh trajectory with an already selected seed.
                with open_dict(run_cfg):
                    run_cfg.repeats = 1
                    run_cfg.pop("repeat_plan", None)
            validate_selection_fn(run_cfg)
            repeat_context = (
                isolated_runtime_context() if isolate_per_repeat else nullcontext()
            )
            with repeat_context:
                if not isolate_per_repeat:
                    reset_runtime_context(runtime_context)
                print(f"=== Repeat {repeat.number}/{repeat.total} ===")
                from astrolabe.runtime.model_execution import model_run_scope
                from astrolabe.profiling import span

                with span("run.repeat", repeat=repeat.number, seed=repeat.seed), model_run_scope():
                    if not dispatch_fn(run_cfg, repeat):
                        run_pipeline_fn(run_cfg, explicit_core=explicit_core)
            if stop_requested_fn():
                if on_stop_requested is None:
                    logging.warning(
                        "Graceful stop requested; exiting after repeat %d/%d.",
                        repeat.number,
                        repeat.total,
                    )
                else:
                    on_stop_requested(repeat.number, repeat.total)
                break


__all__ = [
    "_finish_run_provenance",
    "_propose_from_initial",
    "_run_pipeline",
    "_run_repeats_owned",
    "run_optimization_loop",
    "run_repeats",
]

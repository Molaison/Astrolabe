"""
Astrolabe closed-loop sequence–structure design for molecular systems.

This module orchestrates the mutation and evaluation process for protein design,
using configured structure predictors, sequence mutators and stage objectives.
"""

if __name__ == "__main__":
    import hydra
    from astrolabe.cli import _run_from_config

    @hydra.main(version_base=None)
    def _compatibility_main(cfg):
        _run_from_config(cfg, autoselect_gpu=False)

    _compatibility_main()
    raise SystemExit(0)

from contextlib import nullcontext
import functools
import json
import logging
import copy
import os
import pathlib
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Tuple

# Third-party imports
import hydra
from omegaconf import OmegaConf, open_dict

if TYPE_CHECKING:  # pragma: no cover
    from astrolabe.core.folding_input import Input

# Local imports
from astrolabe import run_config_lifecycle
from astrolabe.evaluators.evidence import (
    attach_evaluation_records,
    observe_evaluation_inputs,
)
from astrolabe.evaluators.structure_output import publish_source_structures
from astrolabe.runtime.execution_audit import EvaluationJournal
from astrolabe.runtime import pipeline_eval as _pipeline_eval
from astrolabe.runtime import pipeline_init as _pipeline_init
from astrolabe.runtime import pipeline_logging as _pipeline_logging
from astrolabe.runtime import pipeline_outputs as _pipeline_outputs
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
from astrolabe.runtime_support import CloseReport, ResourceOwner, ordered_cpu_overlap
from astrolabe.argparser import parse_arguments
from astrolabe.configuration import (
    dispatch_selected_search,
    selects_proposal_only,
    validate_execution_selection,
)
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import (
    MutableTypes,
    Protomer,
    SegmentManager,
)
from astrolabe.design.native_flow import (
    native_phase,
)
from astrolabe.design.owner import scientific_session
from astrolabe.design.repeats import (
    RepeatRun,
    materialize_repeat,
    plan_repeat_runs,
)
from astrolabe.evaluators.utils import ComplexPoses, construct_evaluators
from astrolabe.runtime.graceful_shutdown import install_handlers, stop_requested

from astrolabe.losses.base import LossEngine
from astrolabe.mutators.base import build_mutators
from astrolabe.structure_processors.base import (
    initialize_predockers,
)
from astrolabe.stage_manager import StageManager
from astrolabe.reference_selection import (
    build_reference_selection,
)
from astrolabe.utils.base import (
    construct_standard_input,
    make_evaluation_runtime_config,
)
from astrolabe.utils.extra_residues import setup_extra_residues
from astrolabe.core.nonstandard_residues import (
    build_nonstandard_aliases_and_user_ccd,
)


from astrolabe.config.loss_metadata import PYROSETTA_LOSS_TYPES


logger = logging.getLogger(__name__)


def setup_logging(outdir: pathlib.Path, logging_config: dict | None = None) -> None:
    """Configure logging handlers for the application."""
    _pipeline_logging.setup_logging(
        outdir,
        logging_config,
        suppress_external_logging_fn=_suppress_external_logging,
    )


def initialize_global_config(args) -> None:
    """Populate the distinct owners from the effective task and environment config."""
    from astrolabe.core.nonstandard_residues import NonstandardResidueDefinitions

    aliases, custom_ccd = build_nonstandard_aliases_and_user_ccd(
        getattr(args, "nonstandard_residues", None)
    )
    direct_user_ccd = getattr(args, "user_ccd", None)
    if direct_user_ccd:
        direct_user_ccd = str(direct_user_ccd)
        path = None
        if "\n" not in direct_user_ccd and not direct_user_ccd.lstrip().startswith("data_"):
            path = pathlib.Path(direct_user_ccd).expanduser()
        if path is not None and path.exists():
            direct_user_ccd = path.read_text(encoding="utf-8")
        custom_ccd = (f"{str(custom_ccd).rstrip()}\n{direct_user_ccd.strip()}\n"
                      if custom_ccd else direct_user_ccd)

    use_metropolis = bool(getattr(args, "use_metropolis_acceptance", False))
    design = global_config.design_state
    design.protomers = {}
    design.mutable_protomers = {}
    design.segments = {}
    design.segment_manager = SegmentManager()
    design.predefined_statement = {}
    initializer = global_config.initializer_state
    initializer.named_files = initializer.named_files or {}
    initializer.structure_references = None
    initializer.reference_selection = None
    initializer.result = None
    initializer.dplm_execution_owner = None

    global_config.input_factory.reset_from_task(args)
    global_config.current_run_state.dynamic_binding_site = None
    global_config.nonstandard_residues = NonstandardResidueDefinitions.from_aliases_and_ccd(aliases, custom_ccd)

    global_config.mutation_policy.excluded_amino_acids = list(args.exclude_AA or ())
    global_config.decision_policy.use_metropolis_acceptance = use_metropolis
    global_config.decision_policy.initial_temperature = args.initial_temperature if use_metropolis else None
    from astrolabe.design.decision_policy import validate_rejection_penalty
    global_config.decision_policy.rejection_penalty = validate_rejection_penalty(args)
    resources = global_config.runtime_resources
    resources.out_dir = args.out_dir
    resources.raw_model_results_dir = args.raw_model_results_dir
    resources.is_debug = bool(getattr(args, "debug", False))
    resources.enable_pyrosetta = bool(getattr(args, "enable_pyrosetta", False))
    resources.skip_complex_poses = bool(getattr(args, "skip_complex_poses", False))
    resources.allow_mmcif_pdb_fallback = bool(getattr(args, "allow_mmcif_pdb_fallback", False))
    for name in ("hole_path", "hole_radius_file", "obabel_path", "molfile_to_params", "dssp_path", "usalign_path", "ananas_path"):
        value = OmegaConf.select(args, name, throw_on_resolution_failure=False) if OmegaConf.is_config(args) else getattr(args, name, None)
        setattr(resources, name, value)

    current = global_config.current_run_state
    current.seed = getattr(args, "seed", None)
    current.step = 0
    current.ignored_complexes = []
    current.negative_design_complexes = []
    current.mutation_num = None
    current.pore_bottleneck_activation_index = None
    current.num_tokens = {}
    components = global_config.components
    components.stage_manager = None
    components.loss_computer = None
    components.predockers = {}
    components.mutators = {}
    components.evaluators = {}
    components.decisions = None
    components.evaluation_journal = None
    components.resource_owner = None
    components.proposal_supply = None
    components.ordinary_mutation_proposals = None
    components.pre_eval_hooks = getattr(args, "pre_eval_hooks", None)

def setup_protomers(args) -> None:
    """Initialize protomers from sequence configurations."""
    for proto, statement in args.seqs.items():
        protomer = Protomer(
            proto,
            statement,
            args.types.get(proto, "protein"),
            args.homologies.get(proto),
        )
        global_config.design_state.protomers[proto] = protomer

        if protomer.type in MutableTypes:
            global_config.design_state.mutable_protomers[proto] = protomer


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
_sync_enable_pyrosetta_from_loss_computer = _pipeline_outputs.sync_enable_pyrosetta_from_loss_computer
_evaluation_result_needs_complex_poses = _pipeline_outputs.evaluation_result_needs_complex_poses
_current_loss_computer = _pipeline_outputs.current_loss_computer
_needs_sample_loss_evidence = _pipeline_outputs.needs_sample_loss_evidence


_RUN_HOOKS = globals()


def _eval_delegate(fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        kwargs.setdefault("hooks", _RUN_HOOKS)
        return fn(*args, **kwargs)

    return _wrapped


_ensure_evaluation_complex_poses = _eval_delegate(_pipeline_eval._ensure_evaluation_complex_poses)
_finalize_evaluation_result = _eval_delegate(_pipeline_eval._finalize_evaluation_result)
_apply_post_eval_hooks = _eval_delegate(_pipeline_eval._apply_post_eval_hooks)
_should_evaluate_oligomers_incrementally = _eval_delegate(
    _pipeline_eval._should_evaluate_oligomers_incrementally
)


@dataclass(frozen=True)
class PreparedPipelineState:
    """Model-free legacy preparation shared by both initialization paths."""

    runtime_context: Any
    initializer_mode: str
    mutators: Any = None
    initializer_result: Any = None
    initializer_pending: bool = False
    # The store identity already separates runs. This latch owns one attempt
    # to advance the prepared inputs, including failure after partial work.
    _progress: dict = field(default_factory=lambda: {"phase": "prepared"}, compare=False)

    @property
    def initialization_state(self):
        return self._progress["phase"]

    def begin_initialization(self):
        self.runtime_context.require_current()
        if self.initialization_state != "prepared":
            raise RuntimeError(f"Pipeline initialization is {self.initialization_state}")
        self._progress["phase"] = "initializing"

    def finish_initialization(self, error=None):
        self._progress["phase"] = "failed" if error is not None else "input_ready"
        if error is not None:
            self._progress["error"] = repr(error)


def prepare_pipeline_state(
    args,
    *,
    apply_initialization: bool = True,
) -> PreparedPipelineState:
    """Run the legacy prelude without constructing evaluators or predictors."""

    mode = run_config_lifecycle.resolve_construction_config(args)["kind"]
    initialize_global_config(args)
    resource_owner = ResourceOwner()
    global_config.components.resource_owner = resource_owner
    global_config.components.evaluation_journal = EvaluationJournal(str(pathlib.Path(args.out_dir).resolve()))
    runtime_context = global_config.build_runtime_context()
    setup_protomers(args)
    apply_cyclization(args)
    from astrolabe.config.structure_references import StructureReferences
    global_config.initializer_state.structure_references = StructureReferences(OmegaConf.to_container(args.structure_references, resolve=True))
    if args.initializer.kind == "from_mutator":
        # Validate the selected reference before constructing its native Mutator.
        global_config.initializer_state.structure_references.resolve(args.initializer.structure).validate_sequences()

    from astrolabe.initializers.registry import InitializerRegistry

    registration = InitializerRegistry.get(mode)
    if registration.requires_mutators_for(args):
        return PreparedPipelineState(
            runtime_context=runtime_context,
            initializer_mode=mode,
            initializer_pending=True,
        )

    initializer_result = (
        apply_initializer(args)
        if apply_initialization
        else None
    )
    global_config.initializer_state.result = initializer_result
    return PreparedPipelineState(
        runtime_context=runtime_context,
        initializer_mode=mode,
        initializer_result=initializer_result,
    )


def _initialize_pipeline_math(args, prepared):
    """Build loss and stage math without constructing model owners."""
    loss_computer = LossEngine(
        args.loss,
        runtime_context=prepared.runtime_context,
    )
    global_config.components.loss_computer = loss_computer
    stage_manager = StageManager(
        args.stages,
        loss_computer=loss_computer,
        runtime_context=prepared.runtime_context,
    )
    _sync_enable_pyrosetta_from_loss_computer(args, loss_computer)
    global_config.components.stage_manager = stage_manager
    _validate_nonstandard_backend_compat(args, stage_manager)
    return loss_computer, stage_manager


def _initialize_pipeline_inputs(
    args, loss_computer, stage_manager, *, include_predockers=True
):
    """Initialize inputs and tool context after the selected scientific prelude."""
    inputs = construct_standard_input(stage_manager.current_oligo, args.seed)

    # Setup token numbers
    num_tokens = {}
    if _uses_alphafold3_evaluator(args, stage_manager, current_only=True):
        num_tokens = calculate_token_numbers(
            construct_standard_input(stage_manager.all_oligos, args.seed)
        )
    global_config.current_run_state.num_tokens = num_tokens
    global_config.current_run_state.step = 0

    if include_predockers:
        initialize_predockers(args.predocker,
                              resource_owner=global_config.components.resource_owner)
    else:
        global_config.components.predockers = {}
    # -------------------------
    global_config.runtime_resources.obabel_path = args.obabel_path
    needs_molfile_to_params = _needs_molfile_to_params(args)
    if needs_molfile_to_params:
        if OmegaConf.is_missing(args, "molfile_to_params") or not args.molfile_to_params:
            raise ValueError(
                "Missing `molfile_to_params`. This is required when `enable_pyrosetta=true` "
                "and the design includes SMILES/CCD protomers. Set GH_MOLFILE_TO_PARAMS to "
                "point to Rosetta's molfile_to_params.py, or disable PyRosetta / remove ligands."
            )
        global_config.runtime_resources.molfile_to_params = args.molfile_to_params
    else:
        # Avoid resolving missing mandatory values for tasks that don't need Rosetta.
        global_config.runtime_resources.molfile_to_params = None
    for name in ("dssp_path", "usalign_path", "ananas_path"):
        value = OmegaConf.select(args, name, throw_on_resolution_failure=False) if OmegaConf.is_config(args) else getattr(args, name, None)
        setattr(global_config.runtime_resources, name, value)
    selection = getattr(args, "reference_selection", None)
    if selection is not None and bool(selection.get("hotspot_gate", {}).get("enabled", False)):
        _init_pyrosetta_runtime()
    reference_selection = build_reference_selection(
        selection,
        loss_computer=loss_computer,
    )
    global_config.initializer_state.reference_selection = reference_selection

    # Materialize standalone ligand files before the first RF3 evaluation so
    # fixed_ligand inputs can use a complete conformer source instead of a
    # truncated residue copied from the complex structure.
    if needs_molfile_to_params:
        setup_extra_residues(ligand_resnames=getattr(args, "ligand_resnames", None))

    return inputs


def prepare_pipeline_math(args, prepared):
    """Prepare static native math while model initialization remains deferred."""
    if prepared.initializer_pending:
        raise ValueError("Model-dependent initializer must finish before pipeline math")
    predocker = getattr(args, "predocker", None)
    if predocker is not None and predocker.get("predocker_terms"):
        raise ValueError("Deferred pipeline math requires an empty predocker selection")
    prepared.begin_initialization()
    try:
        loss_computer, stage_manager = _initialize_pipeline_math(args, prepared)
        inputs = _initialize_pipeline_inputs(
            args, loss_computer, stage_manager, include_predockers=False
        )
    except BaseException as error:
        prepared.finish_initialization(error)
        raise
    prepared.finish_initialization()
    return loss_computer, stage_manager, inputs


class LazyEvaluatorMap(Mapping):
    """Keep configured aliases available and construct each evaluator on demand."""

    def __init__(self, evaluator_conf, raw_model_results_dir, oligo_names, *, enabled_aliases=None):
        self._config = copy.deepcopy(evaluator_conf)
        self._runtime_context = global_config.build_runtime_context()
        self._output_dir = raw_model_results_dir
        self._oligo_names = oligo_names
        enabled = set(enabled_aliases) if enabled_aliases is not None else None
        self._aliases = tuple(
            alias
            for alias, conf in evaluator_conf.evaluator_terms.items()
            if conf is not None
            and conf.get("_type")
            and (enabled is None or alias in enabled)
        )
        self._instances = {}
        self._failed = {}
        self._constructing = set()
        self._construction_lock = threading.RLock()

    def __getitem__(self, alias):
        if alias not in self._aliases:
            raise KeyError(alias)
        with self._construction_lock:
            self._runtime_context.require_current()
            if alias not in self._instances:
                from astrolabe.config.evaluator_startup import initialization_options

                _workers, initialization_seed = initialization_options(self._config)
                selected = self._aliases if initialization_seed is not None else (alias,)
                for name in selected:
                    if name in self._failed:
                        raise RuntimeError(f"Evaluator {name!r} initialization failed; use a new owner") from self._failed[name]
                    if name in self._constructing:
                        raise RuntimeError(f"Evaluator {name!r} initialization is already in progress")
                try:
                    resource_owner = global_config.components.resource_owner
                except RuntimeError:
                    resource_owner = None
                self._constructing.update(selected)
                try:
                    constructed = construct_evaluators(
                        self._config,
                        self._output_dir,
                        self._oligo_names,
                        enabled_aliases=list(selected),
                        resource_owner=resource_owner,
                    )
                    self._instances.update(constructed)
                except BaseException as error:
                    self._failed.update((name, error) for name in selected)
                    raise
                finally:
                    self._constructing.difference_update(selected)
            return self._instances[alias]

    def __iter__(self):
        return iter(self._aliases)

    def __len__(self):
        return len(self._aliases)

    def __contains__(self, alias):
        return alias in self._aliases

    def constructed_items(self):
        """Enumerate live resources without constructing unused evaluators."""
        with self._construction_lock:
            return tuple(self._instances.items())

    def select_evaluators(self, aliases, *, stage):
        from astrolabe.evaluators.aggregation import EvaluatorGroup

        backends = {}
        for alias in aliases:
            if alias not in self:
                raise ValueError(f"stages.{stage}: unknown/disabled evaluator alias {alias!r}")
            backends[alias] = str(self._config.evaluator_terms[alias].get("_type", "")).strip().lower()
        return EvaluatorGroup(self, backends, stage=stage)


def load_pipeline_components(
    args,
    prepared: PreparedPipelineState,
    *,
    evaluator_factory=None,
) -> Tuple[Any, Any, Any, Dict[str, "Input"]]:
    """Construct the remaining pipeline components in the legacy order."""

    if not isinstance(prepared, PreparedPipelineState):
        raise TypeError("prepared must be a PreparedPipelineState")
    prepared.begin_initialization()
    try:
        result = _load_pipeline_components(args, prepared, evaluator_factory=evaluator_factory)
    except BaseException as error:
        prepared.finish_initialization(error)
        raise
    prepared.finish_initialization()
    return result


def _load_pipeline_components(args, prepared, *, evaluator_factory=None):
    mutators = prepared.mutators
    if prepared.initializer_pending:
        mutators = build_mutators(args.mutator, args.raw_model_results_dir,
                                  resource_owner=global_config.components.resource_owner)
        global_config.components.mutators = mutators
        initializer_result = apply_initializer(args, mutators=mutators)
        global_config.initializer_state.result = initializer_result

    # Initialize components
    if mutators is None:
        mutators = build_mutators(args.mutator, args.raw_model_results_dir,
                                  resource_owner=global_config.components.resource_owner)
        global_config.components.mutators = mutators
    initializer = global_config.initializer_state
    lease = initializer.dplm_execution_owner
    if lease is not None:
        from astrolabe.mutators.dplm import DPLMMutator

        alias = args.initializer.get("dplm_alias")
        mutator = mutators.get(alias)
        if (isinstance(mutator, DPLMMutator) and lease.runner is not None
                and lease.runner.can_share_execution_with(mutator.runner)):
            mutator.runner.close()
            mutator.runner = lease.transfer()
        else:
            lease.shutdown()
        initializer.dplm_execution_owner = None
    loss_computer, stage_manager = _initialize_pipeline_math(args, prepared)
    evaluators = (evaluator_factory or LazyEvaluatorMap)(
        args.evaluator,
        args.raw_model_results_dir,
        stage_manager.all_oligos,
        enabled_aliases=getattr(args.evaluator, "enabled_aliases", None),
    )
    global_config.components.evaluators = evaluators

    inputs = _initialize_pipeline_inputs(args, loss_computer, stage_manager)
    return loss_computer, stage_manager, inputs


def initialize_pipeline_components(args) -> Tuple[Any, Any, Any, Dict[str, "Input"]]:
    """Initialize all core pipeline components."""

    prepared = prepare_pipeline_state(args)
    return load_pipeline_components(args, prepared)


def _prepare_reference_selection_runtime(evaluation_result, *, timing, loss_computer, runtime_config):
    from astrolabe.design.native_flow import _prepare_reference_selection_runtime as prepare
    return prepare(evaluation_result, timing=timing, loss_computer=loss_computer, runtime_config=runtime_config)


_build_evaluation_work_items = _eval_delegate(_pipeline_eval._build_evaluation_work_items)
_execute_evaluation_work_item = _eval_delegate(_pipeline_eval._execute_evaluation_work_item)
_finalize_evaluation_result_item = _eval_delegate(_pipeline_eval._finalize_evaluation_result_item)
_merge_evaluation_result_items = _eval_delegate(_pipeline_eval._merge_evaluation_result_items)
_execute_evaluation_work_items = _eval_delegate(_pipeline_eval._execute_evaluation_work_items)
_evaluate_with_observability = _eval_delegate(_pipeline_eval._evaluate_with_observability)


@native_phase("prediction")
def _predict_with_observability(*args, **kwargs):
    return _observe_evaluation(*args, **kwargs)


_observe_evaluation = _eval_delegate(_pipeline_eval._observe_evaluation)
perform_evaluation = _eval_delegate(_pipeline_eval.perform_evaluation)
_evaluate_trajectory_proposal = _eval_delegate(_pipeline_eval._evaluate_trajectory_proposal)
load_or_evaluate_initial = _eval_delegate(_pipeline_eval.load_or_evaluate_initial)


def execute_mutation_step(mutators, evaluation_result, runtime_config, step, *,
                          record_rejection=False, ordinary_proposals=None, accepted_revision=None):
    """Compatibility bridge; scientific stack owner is design.native_mutation."""
    from astrolabe.design.native_mutation import MutationStepRequest, execute_mutation
    return execute_mutation(MutationStepRequest(
        mutators, evaluation_result, runtime_config, step, False,
        record_rejection, ordinary_proposals, accepted_revision,
    )).rejection

def execute_mutation_step_continuation(mutators, evaluation_result, runtime_config, step, *,
    cooperative=True, record_rejection=False, ordinary_proposals=None, accepted_revision=None):
    """Compatibility bridge; scientific stack owner is design.native_mutation."""
    from astrolabe.design.native_mutation import MutationStepRequest, execute_mutation_continuation
    result = yield from execute_mutation_continuation(MutationStepRequest(
        mutators, evaluation_result, runtime_config, step, cooperative,
        record_rejection, ordinary_proposals, accepted_revision,
    ))
    return result.rejection

def _finalize_mutator_stack_pre_update(runtime_config, accepted):
    from astrolabe.design.native_mutation import finalize_mutation_stack
    return finalize_mutation_stack(runtime_config, accepted)


def _handle_stage_entry(*, args, step, evaluation_result, decisions, loss_computer, runtime_config, stage_manager):
    """Legacy bridge; StageTransaction is the sole entry/rollback owner."""
    from astrolabe.design.stage_transaction import StageEntryRequest, enter_stage
    from astrolabe.design.native_flow import native_call
    return native_call("stage", enter_stage, StageEntryRequest(args, step, evaluation_result, decisions, loss_computer,
        runtime_config, stage_manager, perform_evaluation, _evaluation_journal())).scores

def _initialize_optimization_state(args, loss_computer, initial_evaluation_result, stage_manager, runtime_config):
    """Legacy caller bridge; use native_flow.initialize_optimization for new code."""
    from astrolabe.design.native_flow import NativeInitializationRequest, initialize_optimization
    result = initialize_optimization(NativeInitializationRequest(
        _native_scientific_context(args, loss_computer, stage_manager, runtime_config), initial_evaluation_result,
    ))
    return result.decisions, result.scores

def _decide_evaluated_optimization_state(args, loss_computer, evaluation_result, stage_manager, runtime_config, decisions, step, *, finalize_mutations=True):
    """Legacy caller bridge; use native_flow.decide_evaluated for new code."""
    from astrolabe.design.native_flow import NativeStepRequest, decide_evaluated
    result = decide_evaluated(NativeStepRequest(
        _native_scientific_context(args, loss_computer, stage_manager, runtime_config),
        evaluation_result, decisions, step, finalize_mutations,
    ))
    return result.scores, result.accepted, result.stopped

def _advance_optimization_state(args, loss_computer, evaluation_result, stage_manager, runtime_config, decisions, step):
    """Legacy caller bridge; use native_flow.advance_optimization for new code."""
    from astrolabe.design.native_flow import NativeStepRequest, advance_optimization
    result = advance_optimization(NativeStepRequest(
        _native_scientific_context(args, loss_computer, stage_manager, runtime_config),
        evaluation_result, decisions, step,
    ))
    return result.scores, result.accepted, result.stopped

def _native_scientific_context(args, loss_computer, stage_manager, runtime_config):
    from astrolabe.design.native_flow import NativeScientificContext
    return NativeScientificContext(args, loss_computer, stage_manager, runtime_config,
                                   perform_evaluation, _evaluate_trajectory_proposal)


def run_optimization_loop(
    args,
    loss_computer: LossEngine,
    initial_evaluation_result,
    stage_manager,
    runtime_config: Dict,
    *,
    initial_loader=None,
    trajectory=None,
) -> Any:
    """Delegate the canonical optimization lifecycle to the native flow owner."""
    if trajectory is not None:
        return trajectory.optimize(
            loss_computer, stage_manager, runtime_config, initial_loader=initial_loader,
        )
    from astrolabe.design.native_flow import run_native_optimization

    return run_native_optimization(
        args=args,
        loss_computer=loss_computer,
        stage_manager=stage_manager,
        runtime_config=runtime_config,
        initial_evaluation_result=initial_evaluation_result,
        initial_loader=initial_loader,
        evaluate=perform_evaluation,
        evaluate_proposal=_evaluate_trajectory_proposal,
    )


def _shutdown_pipeline_resources() -> CloseReport:
    """Release explicitly owned component resources once per instance."""
    try:
        owner = global_config.components.resource_owner
    except (RuntimeError, AttributeError):
        owner = None
    if owner is None:
        owner = ResourceOwner()
        global_config.components.resource_owner = owner
    for family in ("mutators", "evaluators", "predockers"):
        try:
            components = getattr(global_config.components, family)
        except AttributeError:
            continue
        items = (components.constructed_items() if isinstance(components, LazyEvaluatorMap)
                 else (components or {}).items())
        for alias, component in items:
            owner.add(component, f"{family}.{alias}")
    return owner.close()


def _finish_run_provenance(
    args, state: str, *, error: BaseException | None = None
) -> None:
    """Record the terminal run state; never raises, so it cannot mask pipeline errors."""
    _pipeline_logging.finish_run_provenance(
        args,
        state,
        error=error,
        evaluation_journal_fn=_evaluation_journal,
    )


def _propose_from_initial(args, stage_manager, runtime_config, initial_loader):
    """Materialize the proposed genotype without evaluating or accepting it."""
    from astrolabe.runtime_support import atomic_text_writer

    if getattr(args.mutator, "proposal_batch", None) is not None:
        from astrolabe.mutators.proposal_batch import run_proposal_batch

        receipt = run_proposal_batch(args, stage_manager, initial_loader(), runtime_config)
        with atomic_text_writer(pathlib.Path(args.out_dir) / "proposals.json") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return
    from astrolabe.core.candidate_sources import initial_structure_scores
    from astrolabe.evaluators.aggregation import evaluator_aliases
    from astrolabe.evaluators.utils import _merge_conf_with_defaults

    aliases = evaluator_aliases(stage_manager.execution_setting.evaluator)
    if len(aliases) != 1:
        raise ValueError("Non-batch --proposal-only requires one explicitly configured initial structure source")
    alias, = aliases
    term = args.evaluator.evaluator_terms[alias]
    if str(term["_type"]).lower() != "generated_structure":
        raise ValueError("Non-batch --proposal-only requires explicit initial_structures; select the existing generated_structure source until unified source configuration is available")
    source = _merge_conf_with_defaults(args.evaluator, "generated_structure", term, alias=alias)
    inputs = construct_standard_input(stage_manager.current_oligo, args.seed)
    scores = initial_structure_scores(inputs, source.initial_structures, producer=alias)
    from astrolabe.core.structure_chemistry import persist_declared_source_scores

    scores, declared_source_receipt = persist_declared_source_scores(
        scores, pathlib.Path(args.out_dir) / "source_scores",
    )
    mutators = stage_manager.current_mutators
    initial = {name: str(proto.sequence) for name, proto in global_config.design_state.protomers.items()}
    global_config.current_run_state.step = 1
    try:
        rejection = execute_mutation_step(
            mutators, scores, runtime_config, step=1, record_rejection=True,
        )
        proposed = (None if rejection is not None else
                    {name: str(proto.mutated_sequence)
                     for name, proto in global_config.design_state.protomers.items()})
        receipt = dict(
            status="proposed" if rejection is None else "infeasible",
            reason=None if rejection is None else rejection.reason,
            seed=args.seed,
            before_sequences=initial,
            after_sequences=proposed,
            global_mutation_budget=global_config.current_run_state.mutation_num,
            stage_budgets={mutator.alias: mutator.n_mutations() for mutator in mutators},
            telemetry={mutator.alias: getattr(mutator, "last_mutation_telemetry", {})
                       for mutator in mutators},
        )
        if declared_source_receipt is not None:
            receipt["declared_source_scores"] = declared_source_receipt
    finally:
        _finalize_mutator_stack_pre_update(runtime_config, accepted=False)
    with atomic_text_writer(pathlib.Path(args.out_dir) / "proposal.json") as stream:
        json.dump(receipt, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")


def _run_pipeline(cfg, *, explicit_core=None) -> None:
    """Execute a single astrolabe run."""
    args = None
    recipe = None
    trajectory = None
    succeeded = False
    active_error = None

    def finish(state, error=None):
        if state == "completed" or trajectory is None or not trajectory.previously_completed:
            _finish_run_provenance(args, state, error=error)

    try:
        recovery = (
            cfg.get("recovery") if hasattr(cfg, "get")
            else getattr(cfg, "recovery", None)
        )
        from astrolabe.design.trajectory_recovery import selects_trajectory_recovery

        ordinary_recovery = selects_trajectory_recovery(cfg)
        if recovery is not None and not ordinary_recovery:
            evaluator_conf = _config_get(cfg, "evaluator", None)
            terms = _config_get(evaluator_conf, "evaluator_terms", {}) or {}
            if any(str(_config_get(term, "_type", "")).strip().lower() == "generated_structure"
                   for term in terms.values()):
                raise ValueError(
                    "generated_structure evaluator does not support recovery; "
                    "use the ordinary run path with explicit initial_structures"
                )
            mutator_conf = _config_get(cfg, "mutator", None)
            mutator_terms = _config_get(mutator_conf, "mutator_terms", {}) or {}
            if any(str(_config_get(term, "_type", "")).strip().lower() == "rfd4"
                   for term in mutator_terms.values()):
                raise ValueError("RFD4 CLI recovery is unsupported")
            from astrolabe.design.portable_native_builder import build_portable_native_recipe
            from astrolabe.design.portable_native_math import build_portable_native_math
            recipe = build_portable_native_recipe(
                cfg, math_factory=build_portable_native_math,
                run_module=sys.modules[__name__],
            )
            args = recipe.args
            setup_logging(args.out_dir, getattr(args, "logging", None))
            logging.info("Starting durable Astrolabe design pipeline")
            recipe.run()
        else:
            if ordinary_recovery:
                from astrolabe.design.trajectory_recovery import open_trajectory

                args, trajectory = open_trajectory(cfg, sys.modules[__name__])
            else:
                args = parse_arguments(cfg)
            setup_logging(args.out_dir, getattr(args, "logging", None))
            logging.info("Starting Astrolabe design pipeline")

            # Initialize components
            loss_computer, stage_manager, inputs = (
                initialize_pipeline_components(args) if trajectory is None
                else trajectory.prepare_pipeline(sys.modules[__name__])
            )
            proposal_only = selects_proposal_only(cfg)
            supply = None
            if getattr(args.mutator, "proposal_batch", None) is not None and not proposal_only:
                from astrolabe.mutator_config import ProposalBatchConfig
                from astrolabe.mutators.proposal_batch import TrajectoryProposalSupply

                prefetch = ProposalBatchConfig.parse(args.mutator.proposal_batch).prefetch
                supply = TrajectoryProposalSupply(prefetch=prefetch)
                global_config.components.proposal_supply = supply
                if prefetch:
                    # ResourceOwner closes in registration order. The supply
                    # must join its dispatcher before its lazy CPU client.
                    global_config.components.resource_owner.add(supply, "mutator.proposal_prefetch")
            elif not proposal_only:
                from astrolabe.mutator_config import ordinary_mutation_mode

                if ordinary_mutation_mode(args.mutator) == "auto":
                    from astrolabe.mutators.proposal_batch import OrdinaryMutationProposals

                    global_config.components.ordinary_mutation_proposals = OrdinaryMutationProposals()
            # Retain an eligible parent evaluation for selectors in later stages.
            runtime_config = {"publish_hipae_pae": _selects_hipae(args)}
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
                runtime_config["mutator_stack_pre_update_max_entropy"] = float(max_entropy)

            if explicit_core is not None:
                inputs = explicit_core.bind_inputs(inputs)

            def initial_loader():
                evaluator = stage_manager.current_evaluator
                capture = None if explicit_core is None else explicit_core.capture(evaluator, args.out_dir)
                return load_or_evaluate_initial(
                    args, evaluator, inputs, runtime_config,
                    args.task_name, loss_computer=loss_computer,
                    capture=capture,
                )

            if proposal_only:
                _propose_from_initial(args, stage_manager, runtime_config, initial_loader)
            else:
                with supply.running() if supply is not None else nullcontext():
                    run_optimization_loop(
                        args, loss_computer, None, stage_manager, runtime_config,
                        initial_loader=initial_loader, trajectory=trajectory,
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
            report = _shutdown_pipeline_resources()
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
            else:
                cleanup_error.add_note(f"pipeline resource cleanup also failed: {error!r}")
        if report is not None and not report.complete:
            if cleanup_error is None:
                cleanup_error = RuntimeError("Pipeline resources have unresolved cleanup")
            cleanup_error.cleanup_report = report
            cleanup_error.cleanup_owner = global_config.components.resource_owner
        try:
            _cleanup_auto_managed_raw_dir(
                args=args, succeeded=succeeded and cleanup_error is None)
        finally:
            if trajectory is not None:
                trajectory.close()
        if cleanup_error is not None:
            if active_error is not None:
                active_error.add_note(f"pipeline cleanup failed: {cleanup_error!r}")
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
) -> None:
    """Validate first, then own resources around the scientific repeat lifecycle."""
    from astrolabe.config.startup_validation import validate_startup_config
    from astrolabe.runtime.session import resource_session
    from astrolabe.profiling.integration import configured_profile

    validate_startup_config(base_cfg, require_inputs=True)
    execution = base_cfg.get("execution") if hasattr(base_cfg, "get") else None
    if OmegaConf.is_config(execution):
        execution = OmegaConf.to_container(execution, resolve=True)
    with configured_profile(base_cfg), resource_session(execution):
        _run_repeats_owned(
            base_cfg, planned_repeats=planned_repeats, on_stop_requested=on_stop_requested,
        )


def _run_repeats_owned(
    base_cfg: Any,
    *,
    planned_repeats: Sequence[RepeatRun] | None = None,
    on_stop_requested: Callable[[int, int], None] | None = None,
) -> None:
    """Preserve configured repeats, seeds and graceful-stop boundaries."""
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
    validate_execution_selection(base_cfg)
    repeats = plan_repeat_runs(base_cfg) if planned_repeats is None else planned_repeats
    explicit_core = None
    if base_cfg.get("explicit_core") is not None:
        from astrolabe.evaluators.explicit_core import parse_explicit_core

        explicit_core = parse_explicit_core(base_cfg)
        if len(repeats) != 1:
            raise ValueError("explicit_core requires exactly one repeat")

    install_handlers()

    for repeat in repeats:
        run_cfg = materialize_repeat(base_cfg, repeat)
        if planned_repeats is not None and repeat.total > 1 and run_cfg.get("recovery") is not None:
            # The durable owner receives one fresh trajectory with an already selected seed.
            with open_dict(run_cfg):
                run_cfg.repeats = 1
                run_cfg.pop("repeat_plan", None)
        validate_execution_selection(run_cfg)
        global_config.reset()
        print(f"=== Repeat {repeat.number}/{repeat.total} ===")
        from astrolabe.model_execution import model_run_scope
        from astrolabe.profiling import span
        with span("run.repeat", repeat=repeat.number, seed=repeat.seed), model_run_scope():
            if not dispatch_selected_search(run_cfg, repeat):
                _run_pipeline(run_cfg, explicit_core=explicit_core)
        if stop_requested():
            if on_stop_requested is None:
                logging.warning(
                    "Graceful stop requested; exiting after repeat %d/%d.",
                    repeat.number,
                    repeat.total,
                )
            else:
                on_stop_requested(repeat.number, repeat.total)
            break


@hydra.main(version_base=None)
def main(args) -> None:
    """Main entry point for the protein astrolabe pipeline."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    run_repeats(args)

"""Pipeline runtime setup, component loading, lazy evaluators, and resource shutdown."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import copy
from dataclasses import dataclass, field
import pathlib
import threading
from typing import TYPE_CHECKING, Any, Dict, Tuple

from omegaconf import OmegaConf

if TYPE_CHECKING:  # pragma: no cover
    from astrolabe.core.folding_input import Input

from astrolabe.config import run_config_lifecycle
from astrolabe.core.nonstandard_residues import build_nonstandard_aliases_and_user_ccd
from astrolabe.core.protomer_config_parser import MutableTypes, Protomer, SegmentManager
from astrolabe.core.runtime_context import (
    _ACTIVE_RUNTIME_CONTEXT,
    bind_runtime_context,
    is_isolated_runtime_context,
    resolve_runtime_context,
)
from astrolabe.evaluators.utils import construct_evaluators
from astrolabe.losses.base import LossEngine
from astrolabe.mutators.base import build_mutators
from astrolabe.core.reference_selection import build_reference_selection
from astrolabe.runtime.execution_audit import EvaluationJournal
from astrolabe.runtime.pipeline_init import (
    _needs_molfile_to_params,
    _uses_alphafold3_evaluator,
    _validate_nonstandard_backend_compat,
    apply_cyclization,
    apply_initializer,
    calculate_token_numbers,
)
from astrolabe.runtime.pipeline_outputs import (
    init_pyrosetta_runtime,
    sync_enable_pyrosetta_from_loss_computer,
)
from astrolabe.runtime.runtime_support import CloseReport, ResourceOwner
from astrolabe.design.stage_manager import StageManager
from astrolabe.structure_processors.base import initialize_predockers
from astrolabe.utils.base import construct_standard_input
from astrolabe.utils.extra_residues import setup_extra_residues


_ACTIVE_PIPELINE_HOOKS: ContextVar[Any] = ContextVar(
    "astrolabe_active_pipeline_hooks", default=None
)


def _context_scope(runtime_context):
    if runtime_context is None:
        return nullcontext()
    return bind_runtime_context(runtime_context)


def _prepared_context_scope(prepared_context, runtime_context=None):
    if runtime_context is not None:
        return bind_runtime_context(runtime_context)
    if (
        prepared_context is not None
        and _ACTIVE_RUNTIME_CONTEXT.get() is None
        and is_isolated_runtime_context(prepared_context)
    ):
        return bind_runtime_context(prepared_context)
    return nullcontext()


@contextmanager
def _hooks_scope(hooks):
    if hooks is None:
        yield
        return
    token = _ACTIVE_PIPELINE_HOOKS.set(hooks)
    try:
        yield
    finally:
        _ACTIVE_PIPELINE_HOOKS.reset(token)


def _resolve_hooks(hooks):
    return _ACTIVE_PIPELINE_HOOKS.get() if hooks is None else hooks


def _hook(hooks: Any, name: str, default: Any) -> Any:
    if hooks is None:
        return default
    if isinstance(hooks, Mapping):
        return hooks.get(name, default)
    return getattr(hooks, name, default)


def initialize_global_config(args, *, runtime_context=None) -> None:
    """Populate the distinct owners from the effective task and environment config."""
    from astrolabe.core.nonstandard_residues import NonstandardResidueDefinitions
    from astrolabe.design.decision_policy import validate_rejection_penalty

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
        custom_ccd = (
            f"{str(custom_ccd).rstrip()}\n{direct_user_ccd.strip()}\n"
            if custom_ccd
            else direct_user_ccd
        )

    ctx = resolve_runtime_context(runtime_context)
    use_metropolis = bool(getattr(args, "use_metropolis_acceptance", False))
    design = ctx.design_state
    design.protomers = {}
    design.mutable_protomers = {}
    design.segments = {}
    design.segment_manager = SegmentManager()
    design.predefined_statement = {}
    initializer = ctx.initializer_state
    initializer.named_files = initializer.named_files or {}
    initializer.structure_references = None
    initializer.reference_selection = None
    initializer.result = None
    initializer.dplm_execution_owner = None

    ctx.input_factory.reset_from_task(args)
    ctx.current_run_state.dynamic_binding_site = None
    ctx.register_owner(
        "nonstandard_residues",
        NonstandardResidueDefinitions.from_aliases_and_ccd(aliases, custom_ccd),
    )

    ctx.mutation_policy.excluded_amino_acids = list(args.exclude_AA or ())
    ctx.decision_policy.use_metropolis_acceptance = use_metropolis
    ctx.decision_policy.initial_temperature = (
        args.initial_temperature if use_metropolis else None
    )
    ctx.decision_policy.rejection_penalty = validate_rejection_penalty(args)
    resources = ctx.runtime_resources
    resources.out_dir = args.out_dir
    resources.raw_model_results_dir = args.raw_model_results_dir
    resources.is_debug = bool(getattr(args, "debug", False))
    resources.enable_pyrosetta = bool(getattr(args, "enable_pyrosetta", False))
    resources.skip_complex_poses = bool(getattr(args, "skip_complex_poses", False))
    resources.allow_mmcif_pdb_fallback = bool(
        getattr(args, "allow_mmcif_pdb_fallback", False)
    )
    for name in (
        "hole_path",
        "hole_radius_file",
        "obabel_path",
        "molfile_to_params",
        "dssp_path",
        "usalign_path",
        "ananas_path",
    ):
        value = (
            OmegaConf.select(args, name, throw_on_resolution_failure=False)
            if OmegaConf.is_config(args)
            else getattr(args, name, None)
        )
        setattr(resources, name, value)

    current = ctx.current_run_state
    current.seed = getattr(args, "seed", None)
    current.step = 0
    current.ignored_complexes = []
    current.negative_design_complexes = []
    current.mutation_num = None
    current.pore_bottleneck_activation_index = None
    current.num_tokens = {}
    components = ctx.components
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


def setup_protomers(args, *, runtime_context=None) -> None:
    """Initialize protomers from sequence configurations."""
    ctx = resolve_runtime_context(runtime_context)
    design = ctx.design_state
    with _context_scope(ctx):
        for proto, statement in args.seqs.items():
            protomer = Protomer(
                proto,
                statement,
                args.types.get(proto, "protein"),
                args.homologies.get(proto),
            )
            design.protomers[proto] = protomer

            if protomer.type in MutableTypes:
                design.mutable_protomers[proto] = protomer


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
    runtime_context=None,
    hooks=None,
) -> PreparedPipelineState:
    """Run the legacy prelude without constructing evaluators or predictors."""
    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        mode = run_config_lifecycle.resolve_construction_config(args)["kind"]
        _hook(active_hooks, "initialize_global_config", initialize_global_config)(args)
        ctx = resolve_runtime_context()
        resource_owner = ResourceOwner()
        ctx.components.resource_owner = resource_owner
        ctx.components.evaluation_journal = EvaluationJournal(
            str(pathlib.Path(args.out_dir).resolve())
        )
        _hook(active_hooks, "setup_protomers", setup_protomers)(args)
        _hook(active_hooks, "apply_cyclization", apply_cyclization)(args)
        from astrolabe.config.structure_references import StructureReferences

        ctx.initializer_state.structure_references = StructureReferences(
            OmegaConf.to_container(args.structure_references, resolve=True)
        )
        if args.initializer.kind == "from_mutator":
            # Validate the selected reference before constructing its native Mutator.
            ctx.initializer_state.structure_references.resolve(
                args.initializer.structure
            ).validate_sequences()

        from astrolabe.initializers.registry import InitializerRegistry

        registration = InitializerRegistry.get(mode)
        if registration.requires_mutators_for(args):
            return PreparedPipelineState(
                runtime_context=ctx,
                initializer_mode=mode,
                initializer_pending=True,
            )

        initializer_result = (
            _hook(active_hooks, "apply_initializer", apply_initializer)(args)
            if apply_initialization
            else None
        )
        ctx.initializer_state.result = initializer_result
        return PreparedPipelineState(
            runtime_context=ctx,
            initializer_mode=mode,
            initializer_result=initializer_result,
        )


def _initialize_pipeline_math(args, prepared, *, runtime_context=None, hooks=None):
    """Build loss and stage math without constructing model owners."""
    active_hooks = _resolve_hooks(hooks)
    ctx = resolve_runtime_context(
        runtime_context if runtime_context is not None else prepared.runtime_context
    )
    with _context_scope(ctx), _hooks_scope(active_hooks):
        loss_engine_cls = _hook(active_hooks, "LossEngine", LossEngine)
        stage_manager_cls = _hook(active_hooks, "StageManager", StageManager)
        loss_computer = loss_engine_cls(
            args.loss,
            runtime_context=prepared.runtime_context,
        )
        ctx.components.loss_computer = loss_computer
        stage_manager = stage_manager_cls(
            args.stages,
            loss_computer=loss_computer,
            runtime_context=prepared.runtime_context,
        )
        _hook(
            active_hooks,
            "_sync_enable_pyrosetta_from_loss_computer",
            sync_enable_pyrosetta_from_loss_computer,
        )(args, loss_computer)
        ctx.components.stage_manager = stage_manager
        _hook(
            active_hooks,
            "_validate_nonstandard_backend_compat",
            _validate_nonstandard_backend_compat,
        )(args, stage_manager)
        return loss_computer, stage_manager


def _initialize_pipeline_inputs(
    args,
    loss_computer,
    stage_manager,
    *,
    include_predockers: bool = True,
    runtime_context=None,
    hooks=None,
):
    """Initialize inputs and tool context after the selected scientific prelude."""
    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        ctx = resolve_runtime_context()
        construct_input_fn = _hook(
            active_hooks, "construct_standard_input", construct_standard_input
        )
        inputs = construct_input_fn(stage_manager.current_oligo, args.seed)

        # Setup token numbers
        num_tokens = {}
        if _hook(
            active_hooks, "_uses_alphafold3_evaluator", _uses_alphafold3_evaluator
        )(args, stage_manager, current_only=True):
            num_tokens = _hook(
                active_hooks, "calculate_token_numbers", calculate_token_numbers
            )(construct_input_fn(stage_manager.all_oligos, args.seed))
        ctx.current_run_state.num_tokens = num_tokens
        ctx.current_run_state.step = 0

        if include_predockers:
            _hook(active_hooks, "initialize_predockers", initialize_predockers)(
                args.predocker,
                resource_owner=ctx.components.resource_owner,
            )
        else:
            ctx.components.predockers = {}

        ctx.runtime_resources.obabel_path = args.obabel_path
        needs_molfile_to_params = _hook(
            active_hooks, "_needs_molfile_to_params", _needs_molfile_to_params
        )(args)
        if needs_molfile_to_params:
            if OmegaConf.is_missing(args, "molfile_to_params") or not args.molfile_to_params:
                raise ValueError(
                    "Missing `molfile_to_params`. This is required when `enable_pyrosetta=true` "
                    "and the design includes SMILES/CCD protomers. Set GH_MOLFILE_TO_PARAMS to "
                    "point to Rosetta's molfile_to_params.py, or disable PyRosetta / remove ligands."
                )
            ctx.runtime_resources.molfile_to_params = args.molfile_to_params
        else:
            # Avoid resolving missing mandatory values for tasks that don't need Rosetta.
            ctx.runtime_resources.molfile_to_params = None
        for name in ("dssp_path", "usalign_path", "ananas_path"):
            value = (
                OmegaConf.select(args, name, throw_on_resolution_failure=False)
                if OmegaConf.is_config(args)
                else getattr(args, name, None)
            )
            setattr(ctx.runtime_resources, name, value)
        selection = getattr(args, "reference_selection", None)
        if selection is not None and bool(
            selection.get("hotspot_gate", {}).get("enabled", False)
        ):
            _hook(active_hooks, "_init_pyrosetta_runtime", init_pyrosetta_runtime)()
        reference_selection = _hook(
            active_hooks, "build_reference_selection", build_reference_selection
        )(
            selection,
            loss_computer=loss_computer,
        )
        ctx.initializer_state.reference_selection = reference_selection

        # Materialize standalone ligand files before the first RF3 evaluation so
        # fixed_ligand inputs can use a complete conformer source instead of a
        # truncated residue copied from the complex structure.
        if needs_molfile_to_params:
            _hook(active_hooks, "setup_extra_residues", setup_extra_residues)(
                ligand_resnames=getattr(args, "ligand_resnames", None)
            )

        return inputs


def prepare_pipeline_math(args, prepared, *, runtime_context=None, hooks=None):
    """Prepare static native math while model initialization remains deferred."""
    if prepared.initializer_pending:
        raise ValueError("Model-dependent initializer must finish before pipeline math")
    predocker = getattr(args, "predocker", None)
    if predocker is not None and predocker.get("predocker_terms"):
        raise ValueError("Deferred pipeline math requires an empty predocker selection")
    active_hooks = _resolve_hooks(hooks)
    ctx = runtime_context if runtime_context is not None else prepared.runtime_context
    with _prepared_context_scope(prepared.runtime_context, runtime_context):
        prepared.begin_initialization()
        try:
            with _context_scope(ctx), _hooks_scope(active_hooks):
                loss_computer, stage_manager = _hook(
                    active_hooks, "_initialize_pipeline_math", _initialize_pipeline_math
                )(args, prepared)
                inputs = _hook(
                    active_hooks, "_initialize_pipeline_inputs", _initialize_pipeline_inputs
                )(args, loss_computer, stage_manager, include_predockers=False)
        except BaseException as error:
            prepared.finish_initialization(error)
            raise
        prepared.finish_initialization()
        return loss_computer, stage_manager, inputs


class LazyEvaluatorMap(Mapping):
    """Keep configured aliases available and construct each evaluator on demand."""

    def __init__(
        self,
        evaluator_conf,
        raw_model_results_dir,
        oligo_names,
        *,
        enabled_aliases=None,
        runtime_context=None,
        construct_evaluators_fn=None,
        hooks=None,
    ):
        self._config = copy.deepcopy(evaluator_conf)
        self._runtime_context = resolve_runtime_context(runtime_context)
        self._construct_evaluators_fn = construct_evaluators_fn
        self._hooks = _resolve_hooks(hooks)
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
        with self._construction_lock, _prepared_context_scope(self._runtime_context):
            self._runtime_context.require_current()
            if alias not in self._instances:
                from astrolabe.config.evaluator_startup import initialization_options

                _workers, initialization_seed = initialization_options(self._config)
                selected = self._aliases if initialization_seed is not None else (alias,)
                for name in selected:
                    if name in self._failed:
                        raise RuntimeError(
                            f"Evaluator {name!r} initialization failed; use a new owner"
                        ) from self._failed[name]
                    if name in self._constructing:
                        raise RuntimeError(
                            f"Evaluator {name!r} initialization is already in progress"
                        )
                try:
                    resource_owner = self._runtime_context.components.resource_owner
                except RuntimeError:
                    resource_owner = None
                construct_fn = (
                    self._construct_evaluators_fn
                    if self._construct_evaluators_fn is not None
                    else _hook(self._hooks, "construct_evaluators", construct_evaluators)
                )
                self._constructing.update(selected)
                try:
                    with _context_scope(self._runtime_context):
                        constructed = construct_fn(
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
                raise ValueError(
                    f"stages.{stage}: unknown/disabled evaluator alias {alias!r}"
                )
            backends[alias] = str(
                self._config.evaluator_terms[alias].get("_type", "")
            ).strip().lower()
        return EvaluatorGroup(self, backends, stage=stage)


def load_pipeline_components(
    args,
    prepared: PreparedPipelineState,
    *,
    evaluator_factory=None,
    runtime_context=None,
    hooks=None,
) -> Tuple[Any, Any, Dict[str, "Input"]]:
    """Construct the remaining pipeline components in the legacy order."""
    if not isinstance(prepared, PreparedPipelineState):
        raise TypeError("prepared must be a PreparedPipelineState")
    active_hooks = _resolve_hooks(hooks)
    ctx = runtime_context if runtime_context is not None else prepared.runtime_context
    with _prepared_context_scope(prepared.runtime_context, runtime_context):
        prepared.begin_initialization()
        try:
            with _context_scope(ctx), _hooks_scope(active_hooks):
                result = _hook(
                    active_hooks, "_load_pipeline_components", _load_pipeline_components
                )(args, prepared, evaluator_factory=evaluator_factory)
        except BaseException as error:
            prepared.finish_initialization(error)
            raise
        prepared.finish_initialization()
        return result


def _load_pipeline_components(
    args,
    prepared,
    *,
    evaluator_factory=None,
    runtime_context=None,
    hooks=None,
):
    active_hooks = _resolve_hooks(hooks)
    ctx = resolve_runtime_context(
        runtime_context if runtime_context is not None else prepared.runtime_context
    )
    with _context_scope(ctx), _hooks_scope(active_hooks):
        build_mutators_fn = _hook(active_hooks, "build_mutators", build_mutators)
        mutators = prepared.mutators
        if prepared.initializer_pending:
            mutators = build_mutators_fn(
                args.mutator,
                args.raw_model_results_dir,
                resource_owner=ctx.components.resource_owner,
            )
            ctx.components.mutators = mutators
            initializer_result = _hook(
                active_hooks, "apply_initializer", apply_initializer
            )(args, mutators=mutators)
            ctx.initializer_state.result = initializer_result

        # Initialize components
        if mutators is None:
            mutators = build_mutators_fn(
                args.mutator,
                args.raw_model_results_dir,
                resource_owner=ctx.components.resource_owner,
            )
            ctx.components.mutators = mutators
        initializer = ctx.initializer_state
        lease = initializer.dplm_execution_owner
        if lease is not None:
            from astrolabe.mutators.dplm import DPLMMutator

            alias = args.initializer.get("dplm_alias")
            mutator = mutators.get(alias)
            if (
                isinstance(mutator, DPLMMutator)
                and lease.runner is not None
                and lease.runner.can_share_execution_with(mutator.runner)
            ):
                mutator.runner.close()
                mutator.runner = lease.transfer()
            else:
                lease.shutdown()
            initializer.dplm_execution_owner = None
        loss_computer, stage_manager = _hook(
            active_hooks, "_initialize_pipeline_math", _initialize_pipeline_math
        )(args, prepared)
        factory = evaluator_factory or _hook(
            active_hooks, "LazyEvaluatorMap", LazyEvaluatorMap
        )
        evaluators = factory(
            args.evaluator,
            args.raw_model_results_dir,
            stage_manager.all_oligos,
            enabled_aliases=getattr(args.evaluator, "enabled_aliases", None),
        )
        ctx.components.evaluators = evaluators

        inputs = _hook(
            active_hooks, "_initialize_pipeline_inputs", _initialize_pipeline_inputs
        )(args, loss_computer, stage_manager)
        return loss_computer, stage_manager, inputs


def initialize_pipeline_components(
    args, *, runtime_context=None, hooks=None
) -> Tuple[Any, Any, Dict[str, "Input"]]:
    """Initialize all core pipeline components."""
    active_hooks = _resolve_hooks(hooks)
    with _context_scope(runtime_context), _hooks_scope(active_hooks):
        prepared = _hook(active_hooks, "prepare_pipeline_state", prepare_pipeline_state)(
            args
        )
        return _hook(active_hooks, "load_pipeline_components", load_pipeline_components)(
            args, prepared
        )


def _prepare_reference_selection_runtime(
    evaluation_result, *, timing, loss_computer, runtime_config
):
    from astrolabe.design.native_flow import (
        _prepare_reference_selection_runtime as prepare,
    )

    return prepare(
        evaluation_result,
        timing=timing,
        loss_computer=loss_computer,
        runtime_config=runtime_config,
    )


def _shutdown_pipeline_resources(*, runtime_context=None) -> CloseReport:
    """Release explicitly owned component resources once per instance."""
    ctx = resolve_runtime_context(runtime_context)
    try:
        owner = ctx.components.resource_owner
    except (RuntimeError, AttributeError):
        owner = None
    if owner is None:
        owner = ResourceOwner()
        ctx.components.resource_owner = owner
    for family in ("mutators", "evaluators", "predockers"):
        try:
            components = getattr(ctx.components, family)
        except AttributeError:
            continue
        items = (
            components.constructed_items()
            if isinstance(components, LazyEvaluatorMap)
            else (components or {}).items()
        )
        for alias, component in items:
            owner.add(component, f"{family}.{alias}")
    return owner.close()


__all__ = [
    "LazyEvaluatorMap",
    "PreparedPipelineState",
    "_ACTIVE_PIPELINE_HOOKS",
    "_context_scope",
    "_hook",
    "_hooks_scope",
    "_initialize_pipeline_inputs",
    "_initialize_pipeline_math",
    "_load_pipeline_components",
    "_prepare_reference_selection_runtime",
    "_resolve_hooks",
    "_shutdown_pipeline_resources",
    "initialize_global_config",
    "initialize_pipeline_components",
    "load_pipeline_components",
    "prepare_pipeline_math",
    "prepare_pipeline_state",
    "setup_protomers",
]

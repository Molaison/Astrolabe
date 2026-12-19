import inspect
import logging
import math
import pathlib
from abc import abstractmethod
from contextlib import nullcontext

from astrolabe.profiling import span
from typing import Any, Dict

from astrolabe.runtime.runtime_support import ResourceOwner
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.mutation_budget import current_mutation_count
from astrolabe.config.mutator_config import (
    MPNN_MODEL_TYPES, MUTATOR_DEFAULTS, effective_mutator_fields, retired_mpnn_error,
    mpnn_mutator_variant, mutator_implementation, mutator_position_selector, mutator_sequence_visibility,
    normalize_membrane_label_selectors,
    validate_mutator_entropy_cutoff,
)
from astrolabe.runtime.model_execution import ExecutionMode, execution_mode
from astrolabe.mutators.capabilities import (
    MutatorCapabilities,
    validate_mutator_capabilities,
)
from astrolabe.mutators.registry import MutatorRegistry, register_mutator_factory
from astrolabe.mutators.utils import (
    EmptyMutationSelection,
    get_transition_consistency_gate_context,
    mutation_output_supports_sampling_probs,
)
from omegaconf import OmegaConf
from astrolabe.config.component_config import merge_component_config
from astrolabe.config.stage_config import active_structure_assemblies


class Mutator:
    position_selector = None
    see_previous_mutations = None
    capabilities = MutatorCapabilities()
    _internal_init_params: frozenset[str] = frozenset(
        {"self", "sequence_model_runner", "runner"}
    )

    def structure_input_assemblies(self, scores, runtime_config):
        """Assemblies consumed by this adapter's structure preparation."""
        runtime = runtime_config or {}
        return active_structure_assemblies(
            scores.names, runtime.get("ignored_complexes"), runtime.get("negative_design_complexes"),
        )

    def shutdown(self) -> None:
        """Release external resources held by the mutator."""
        return None

    def finalize_pending_mutations(self) -> None:
        """Materialize queued segment mutations before candidate capture."""
        from astrolabe.design.native_sequence import finalize_pending_mutations

        finalize_pending_mutations(resolve_runtime_context().design_state.segment_manager)

    @abstractmethod
    def compute_mutation(self, input_feat):
        pass

    def mutate(self, protomer, evaluation_scores=None, runtime_config=None):
        from astrolabe.design.continuation import complete
        return complete(self._mutate_steps(protomer, evaluation_scores, runtime_config, cooperative=False))

    def mutate_continuation(self, protomer, evaluation_scores=None, runtime_config=None):
        return (yield from self._mutate_steps(protomer, evaluation_scores, runtime_config, cooperative=True))

    def _mutate_steps(self, protomer, evaluation_scores, runtime_config, *, cooperative,
                      compute_sync=None, apply_output=None, compute_prepared=None, prepare_input=None,
                      clear_segment_scores=True, record_selector_scores=True):
        prepare_input = self.prepare_mutation_input if prepare_input is None else prepare_input
        if clear_segment_scores:
            for segment in resolve_runtime_context().design_state.segments.values():
                segment.clean_up()
        sentinel = object()
        previous_alias = sentinel
        previous_record_flag = sentinel
        previous_source_scores = sentinel
        if runtime_config is not None:
            runtime_config.pop("mutator_skip_reason", None)
            previous_alias = runtime_config.get("current_mutator_alias", sentinel)
            previous_record_flag = runtime_config.get(
                "record_mutator_selector_scores", sentinel
            )
            runtime_config["current_mutator_alias"] = (
                getattr(self, "alias", None)
                or getattr(self, "name", None)
                or type(self).__name__
            )
            runtime_config["record_mutator_selector_scores"] = record_selector_scores
            previous_source_scores = runtime_config.get("mutator_source_scores", sentinel)
            runtime_config["mutator_source_scores"] = evaluation_scores
        try:
            with span("proposal.prepare", part="input", backend=type(self).__name__) if cooperative else nullcontext():
                from astrolabe.mutators.structure_inputs import mutation_structure_input

                working = (runtime_config or {}).get("mutator_visible_upstream_sequences")
                structure_kwargs = {} if working is None else {
                    "working_sequences": working,
                    "sequence_binding": (runtime_config or {}).get("mutator_visible_upstream_binding"),
                }
                with mutation_structure_input(self, evaluation_scores, runtime_config, **structure_kwargs) as prepared_scores:
                    input_feat = prepare_input(protomer, prepared_scores, runtime_config)
        except EmptyMutationSelection as skipped:
            if runtime_config is not None:
                runtime_config["mutator_skip_reason"] = skipped.reason
            return None
        finally:
            if runtime_config is not None:
                if previous_source_scores is sentinel:
                    runtime_config.pop("mutator_source_scores", None)
                else:
                    runtime_config["mutator_source_scores"] = previous_source_scores
                if previous_alias is sentinel:
                    runtime_config.pop("current_mutator_alias", None)
                else:
                    runtime_config["current_mutator_alias"] = previous_alias
                if previous_record_flag is sentinel:
                    runtime_config.pop("record_mutator_selector_scores", None)
                else:
                    runtime_config["record_mutator_selector_scores"] = previous_record_flag
        compute = getattr(self, "compute_mutation_continuation", None) if cooperative else None
        compute_sync = self.compute_mutation if compute_sync is None else compute_sync
        apply_output = self.prepare_mutation_output if apply_output is None else apply_output
        if compute is None:
            mutation_output = (
                compute_sync(input_feat) if compute_prepared is None
                else compute_prepared("primary", input_feat, evaluation_scores, compute_sync)
            )
        else:
            mutation_output = yield from compute(input_feat)
        extra_output = None
        transition_consistency_gate_context = get_transition_consistency_gate_context(
            runtime_config
        )
        if (
            transition_consistency_gate_context is not None
            and float(
                getattr(transition_consistency_gate_context, "weight", 0.0) or 0.0
            )
            > 0.0
            and mutation_output_supports_sampling_probs(mutation_output)
        ):
            if runtime_config is not None:
                previous_record_flag = runtime_config.get(
                    "record_mutator_selector_scores", sentinel
                )
                runtime_config["record_mutator_selector_scores"] = False
            try:
                with span("proposal.prepare", part="reference_input", backend=type(self).__name__) if cooperative else nullcontext():
                    with mutation_structure_input(
                        self, transition_consistency_gate_context.reference_scores,
                        runtime_config, allow_initial_structure_reference=False,
                        **structure_kwargs,
                    ) as prepared_scores:
                        extra_input_feat = prepare_input(protomer, prepared_scores, runtime_config)
            finally:
                if runtime_config is not None:
                    if previous_record_flag is sentinel:
                        runtime_config.pop("record_mutator_selector_scores", None)
                    else:
                        runtime_config["record_mutator_selector_scores"] = (
                            previous_record_flag
                        )
            if compute is None:
                extra_output = (
                    compute_sync(extra_input_feat) if compute_prepared is None
                    else compute_prepared(
                        "reference", extra_input_feat,
                        transition_consistency_gate_context.reference_scores, compute_sync,
                    )
                )
            else:
                extra_output = yield from compute(extra_input_feat)

        sentinel = object()
        previous_extra_output = sentinel
        if runtime_config is not None:
            previous_extra_output = runtime_config.get(
                "transition_consistency_gate_output", sentinel
            )
            runtime_config["transition_consistency_gate_output"] = extra_output
        try:
            with span("proposal.apply", part="output", backend=type(self).__name__) if cooperative else nullcontext():
                std_output = apply_output(
                    mutation_output, protomer, evaluation_scores, runtime_config
                )
        finally:
            if runtime_config is not None:
                if previous_extra_output is sentinel:
                    runtime_config.pop("transition_consistency_gate_output", None)
                else:
                    runtime_config["transition_consistency_gate_output"] = (
                        previous_extra_output
                    )
        return std_output

    @abstractmethod
    def prepare_mutation_input(
        self, protomer, evaluation_scores, runtime_config: Dict[str, Any]
    ):
        pass

    @abstractmethod
    def prepare_mutation_output(
        self, mutation_output, protomer, evaluation_scores, runtime_config
    ):
        """
        General workflow:
        1. iterate through the mutation_output["probs"] to get the mutated sites (sample or argmax)
        2. update the sequence with the mutated sites
        3. return the updated protomer
        """
        pass

    def n_mutations(self, *, maximum=None):
        return current_mutation_count(
            weight=getattr(self, "mutation_weight", 1.0),
            alias=getattr(self, "alias", None),
            maximum=maximum,
            runtime=resolve_runtime_context(),
        )


def _merge_runner_conf(base_conf, overrides):
    base_keys = set(base_conf.keys()) if base_conf is not None else set()
    merged = merge_component_config(base_conf._get_parent(), (base_conf._key(),), overrides)
    runner_dict = {key: merged[key] for key in base_keys}
    overrides = dict(overrides)
    leftover = {}
    for key, value in overrides.items():
        if key in runner_dict:
            runner_dict[key] = value
        else:
            leftover[key] = value
    return OmegaConf.create(runner_dict), leftover


def build_mutators(mutator_conf, raw_model_results_dir: "pathlib.Path", *,
                   resource_owner: ResourceOwner | None = None):
    owner = resource_owner if resource_owner is not None else ResourceOwner()
    try:
        enabled_aliases = getattr(mutator_conf, "enabled_aliases", None)
        if enabled_aliases is None:
            enabled_aliases = list((getattr(mutator_conf, "mutator_terms", {}) or {}).keys())
        enabled_aliases = [str(a) for a in enabled_aliases if str(a)]
        enabled_set = set(enabled_aliases)

        mutators = {}

        planned = []
        for alias, conf in mutator_conf.mutator_terms.items():
            # Allow turning off mutators via config overlays by setting them to null.
            if conf is None:
                continue
            # Build only mutators that are enabled for this run (derived from stages by
            # argparser, or defaulting to all mutator_terms keys).
            if str(alias) not in enabled_set:
                continue
            is_mpnn_family = str(conf.get("_type", "")).strip().lower() == "mpnn"
            raw_kind = mutator_implementation(conf)
            default_keys = MUTATOR_DEFAULTS.get(raw_kind, ())
            canonical = effective_mutator_fields(conf)
            if canonical:
                conf = OmegaConf.merge(conf, canonical)
            conf = OmegaConf.to_container(merge_component_config(mutator_conf, default_keys, conf), resolve=True)
            validate_mutator_entropy_cutoff(conf)
            name = conf.pop("_type", None)
            if not name:
                raise ValueError(f"Mutator name must be specified for {alias} in `_type`")
            visibility = mutator_sequence_visibility(conf, alias=alias)
            conf.pop("see_previous_mutations", None)

            selector, _ = mutator_position_selector(
                alias, name, conf, getattr(mutator_conf, "selectors", None)
            )
            conf.pop("position_selector", None)
            if selector is not None:
                conf["position_selector"] = selector

            try:
                factory = MutatorRegistry.get("mpnn" if is_mpnn_family else name)
            except KeyError as exc:
                available = ", ".join(MutatorRegistry.list_available()) or "<none>"
                raise ValueError(
                    f"Unknown mutator name {name!r}. Available mutator types: {available}"
                ) from exc

            planned.append((alias, raw_kind, conf, factory, visibility))

        for alias, raw_kind, conf, factory, visibility in planned:
            mutator = factory(
                conf,
                alias=alias,
                mutator_conf=mutator_conf,
                raw_model_results_dir=raw_model_results_dir,
            )
            owner.add(mutator, f"mutators.{alias}")
            mutator.alias = str(alias)
            mutator.proposal_kind = raw_kind
            mutator.see_previous_mutations = visibility
            try:
                protomers = resolve_runtime_context().design_state.protomers
            except RuntimeError:
                protomers = {}
            validate_mutator_capabilities(mutator, alias=str(alias), protomers=protomers)
            mutators[alias] = mutator

        return mutators
    except BaseException:
        while True:
            try:
                owner.close()
                break
            except BaseException:
                logging.exception("Failed to clean up resources after construction error")
        raise


@register_mutator_factory("rfd4")
def _build_rfd4_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.rfd4 import RFD4Mutator

    for settings in (mutator_conf, getattr(mutator_conf, "LigandMPNN", None)):
        if settings is not None and any(settings.get(key) for key in (
            "aa_bias", "bias_AA", "bias_AA_per_residue", "bias_AA_per_residue_multi",
        )):
            raise ValueError("RFD4 does not support amino-acid probability biases")
    return RFD4Mutator(**term_conf)


_build_rfd4_mutator.requires_native_preparation = True


@register_mutator_factory("mcmc")
def _build_mcmc_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    return _mcmc_from_config(term_conf, mutator_conf)


@register_mutator_factory("pore_blocker_mcmc")
def _build_pore_blocker_mcmc_mutator(
    term_conf,
    *,
    alias,
    mutator_conf,
    raw_model_results_dir,
):
    return _mcmc_from_config(term_conf, mutator_conf, legacy_pore=True)


def _mcmc_from_config(term_conf, mutator_conf, *, legacy_pore=False):
    from astrolabe.mutators.random_substitution import (
        PoreBlockingSubstitutionMutator,
        RandomSubstitutionMutator,
    )
    kwargs = OmegaConf.to_container(merge_component_config(mutator_conf, ("MCMC",), term_conf), resolve=True)
    mode = kwargs.pop("mode", "pore_blocker" if legacy_pore else "substitution")
    if mode == "substitution" and not legacy_pore:
        return RandomSubstitutionMutator(**kwargs)
    if mode != "pore_blocker":
        raise ValueError("MCMC mode must be substitution or pore_blocker; the legacy pore alias requires pore_blocker")
    kwargs.setdefault("mutation_method", "frequency_adjusted")
    kwargs.setdefault("select_positions", "plddt")
    return PoreBlockingSubstitutionMutator(**kwargs)


def _internal_init_options(mutator_cls) -> set[str]:
    """Return internal constructor parameter names forbidden in public config."""
    internal: set[str] = set()
    for cls in mutator_cls.__mro__:
        internal.update(getattr(cls, "_internal_init_params", ()))
    return internal


def _public_init_options(mutator_cls) -> set[str]:
    """Return public config option names accepted by a mutator class."""
    supported: set[str] = set()
    internal = _internal_init_options(mutator_cls)
    for cls in mutator_cls.__mro__:
        parameters = inspect.signature(cls.__init__).parameters
        supported.update(
            key
            for key, parameter in parameters.items()
            if not key.startswith("_")
            and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
        )
        if not any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values()):
            break
    supported.difference_update(internal)
    return supported


def _reject_internal_mutator_options(
    mutator_cls,
    base_conf,
    overrides,
    *,
    owner_name: str | None = None,
) -> None:
    """Reject internal mutator init parameters in merged public defaults + overrides."""
    internal = _internal_init_options(mutator_cls)
    merged_keys = set(overrides.keys())
    if base_conf is not None:
        merged_keys.update(base_conf.keys())
    forbidden = merged_keys & internal
    if forbidden:
        name = owner_name or mutator_cls.__name__
        raise ValueError(f"{name} does not support options {sorted(forbidden)}")


def _validate_public_mutator_options(mutator_cls, kwargs, *, owner_name: str | None = None) -> None:
    supported = _public_init_options(mutator_cls)
    unsupported = kwargs.keys() - supported
    if unsupported:
        name = owner_name or mutator_cls.__name__
        raise ValueError(f"{name} does not support options {sorted(unsupported)}")


def _build_mpnn_mutator(
    mutator_cls,
    term_conf,
    *,
    mutator_conf,
    raw_model_results_dir,
    output_name,
):
    from astrolabe.mutators.wrappers.ligandmpnn_run import LigandMPNN

    term_conf = dict(term_conf)
    _reject_internal_mutator_options(mutator_cls, mutator_conf.LigandMPNN, term_conf)
    mode_value = term_conf.pop("execution_mode", None)
    entropy_cutoff = term_conf.pop("entropy_cutoff", None)
    runner_conf, mutator_kwargs = _merge_runner_conf(mutator_conf.LigandMPNN, term_conf)
    # Label selectors belong to the adapter even when supplied in the defaults layer.
    for field in ("membrane_selector", "membrane_label", "membrane_label_selectors"):
        if field in runner_conf:
            mutator_kwargs[field] = runner_conf.pop(field)
    # This filters proposals after inference; it is not a native model option.
    runner_conf.pop("entropy_cutoff", None)
    if entropy_cutoff is not None:
        mutator_kwargs["entropy_cutoff"] = entropy_cutoff
    if runner_conf.model_type == "global_label_membrane_mpnn":
        mutator_kwargs["global_transmembrane_label"] = runner_conf.global_transmembrane_label
    _validate_public_mutator_options(mutator_cls, mutator_kwargs)
    if mutator_cls.multistate == "logits":
        if mutator_kwargs.get("enforce_mutation_num"):
            raise ValueError("MPNN logits does not support exact-count sampling.")
        if runner_conf.model_type == "ligand_mpnn" and runner_conf.ligand_mpnn_use_side_chain_context:
            raise ValueError("MPNN logits requires ligand_mpnn_use_side_chain_context: 0 for ligand_mpnn.")
        if not math.isfinite(float(runner_conf.temperature)) or float(runner_conf.temperature) <= 0:
            raise ValueError("MPNN logits requires a finite positive temperature.")
        if runner_conf.design_pattern or runner_conf.design_pattern_range:
            raise ValueError("MPNN logits does not support native sequence design patterns.")
        weight = float(mutator_kwargs.get("supplemental_structure_weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("MPNN logits requires a finite nonnegative supplemental_structure_weight.")
    configured_mode = runner_conf.pop("execution_mode", None)
    if mode_value is None:
        mode_value = configured_mode
    mode = execution_mode(mode_value)
    runner_conf["out_folder"] = str(raw_model_results_dir / output_name)
    if mode is ExecutionMode.DAEMON:
        from astrolabe.mutators.native_daemons import (
            LIGANDMPNN_DAEMON_FACTORY,
            NativeSequenceRunner,
        )

        sequence_model_runner = NativeSequenceRunner(
            backend="ligandmpnn",
            factory=LIGANDMPNN_DAEMON_FACTORY,
            runner_config=runner_conf,
        )
    else:
        sequence_model_runner = LigandMPNN(runner_conf)
    return mutator_cls(
        sequence_model_runner=sequence_model_runner,
        **mutator_kwargs,
    )


@register_mutator_factory("mpnn")
def _build_canonical_mpnn_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    term_conf = dict(term_conf)
    mutator_implementation({"_type": "mpnn", **term_conf})
    backend = str(term_conf.pop("backend")).strip().lower()
    if backend == "membranempnn" and not term_conf.get("membrane_reference"):
        normalize_membrane_label_selectors(
            term_conf.get("membrane_label_selectors"),
            membrane_selector=term_conf.get("membrane_selector"),
            membrane_label=term_conf.get("membrane_label"),
        )
    if backend in MPNN_MODEL_TYPES:
        term_conf["model_type"] = term_conf.get("model_type") or MPNN_MODEL_TYPES[backend][0]
    if backend == "nemo":
        return _build_nemo_mutator(
            term_conf, alias=alias, mutator_conf=mutator_conf,
            raw_model_results_dir=raw_model_results_dir,
        )
    if backend == "membranempnn" and term_conf.get("membrane_reference"):
        return _build_membranempnn_mutator(
            term_conf, alias=alias, mutator_conf=mutator_conf,
            raw_model_results_dir=raw_model_results_dir,
        )

    from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
    from astrolabe.mutators.mpnn_logits import LogitMPNNMutator
    from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator

    variant = mpnn_mutator_variant(term_conf)
    mode = term_conf.pop("multistate", "probability")
    mutator_cls = {
        "ligandmpnn": LigandMPNNMutator,
        "mpnn_logits": LogitMPNNMutator,
        "multistateproteinmpnn": MultistateProteinMPNNMutator,
    }[variant]
    mutator = _build_mpnn_mutator(
        mutator_cls,
        term_conf,
        mutator_conf=mutator_conf,
        raw_model_results_dir=raw_model_results_dir,
        output_name=f"MPNN_{alias}",
    )
    mutator.proposal_multistate = mode
    return mutator


@register_mutator_factory("ligandmpnn", initialization_from_structure=True)
def _retired_ligandmpnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("ligandmpnn")


def _build_membranempnn_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.membranempnn import MembraneMPNNMutator

    return _build_mpnn_mutator(
        MembraneMPNNMutator, term_conf, mutator_conf=mutator_conf,
        raw_model_results_dir=raw_model_results_dir, output_name=f"MembraneMPNN_{alias}",
    )


def _build_nemo_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.nemo import NeMOMutator
    from astrolabe.mutators.wrappers.nemo_runner import NeMORunner

    options = dict(term_conf)
    selector = options.pop("position_selector", None)
    supplemental_structures = options.pop("supplemental_structures", None)
    runner = NeMORunner(options, output_dir=raw_model_results_dir / f"NeMO_{alias}")
    return NeMOMutator(
        runner,
        position_selector=selector,
        supplemental_structures=supplemental_structures,
    )


@register_mutator_factory("grouped_ligandmpnn", initialization_from_structure=True)
def _retired_grouped_ligandmpnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("grouped_ligandmpnn")


@register_mutator_factory("ProteinMPNN")
def _retired_proteinmpnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("proteinmpnn")


@register_mutator_factory("solublempnn")
def _retired_solublempnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("solublempnn")


@register_mutator_factory("nemo")
def _retired_nemo_mutator(*args, **kwargs):
    raise retired_mpnn_error("nemo")


@register_mutator_factory("membranempnn")
def _retired_membranempnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("membranempnn")


@register_mutator_factory("MultistateProteinMPNN")
@register_mutator_factory("multistate_proteinmpnn")
def _retired_multistate_proteinmpnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("multistateproteinmpnn")


@register_mutator_factory("FarApartTiedMultitargetLigandMPNN")
@register_mutator_factory("far_apart_tied_multitarget_ligandmpnn")
def _retired_archived_tied_ligandmpnn_mutator(*args, **kwargs):
    raise retired_mpnn_error("faraparttiedmultitargetligandmpnn")


@register_mutator_factory("proton_pottsmpnn")
@register_mutator_factory("Proton-PottsMPNN")
def _build_proton_pottsmpnn_mutator(
    term_conf, *, alias, mutator_conf, raw_model_results_dir
):
    from astrolabe.mutators.proton_pottsmpnn import ProtonPottsMPNNMutator
    from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import (
        ProtonPottsMPNNRunner, get_shared_proton_runner,
    )

    base_conf = mutator_conf.ProtonPottsMPNN
    term_overrides = dict(term_conf)
    _reject_internal_mutator_options(ProtonPottsMPNNMutator, base_conf, term_overrides)
    term_criteria = term_overrides.pop("criteria", None)
    runner_conf, mutator_kwargs = _merge_runner_conf(base_conf, term_overrides)
    if term_criteria is not None:
        base_criteria = base_conf.get("criteria") or {}
        runner_conf["criteria"] = OmegaConf.merge(
            OmegaConf.to_container(base_criteria, resolve=True)
            if OmegaConf.is_config(base_criteria)
            else dict(base_criteria),
            term_criteria,
        )
    runner_conf["output_dir"] = str(raw_model_results_dir / "ProtonPottsMPNN")
    for key in ("binder_chain", "n_jobs", "preserve_disulfides", "protect_gly_pro",
                "reference_sequence", "max_total_mutations", "network_proposal", "network_only"):
        if key in runner_conf:
            mutator_kwargs[key] = runner_conf.pop(key)
    if "criteria" in runner_conf:
        mutator_kwargs["criteria"] = OmegaConf.to_container(
            runner_conf.pop("criteria"), resolve=True
        )
    runtime_key = runner_conf.pop("runtime_key", None)
    runner = (get_shared_proton_runner(config=runner_conf, key=str(runtime_key))
              if runtime_key else ProtonPottsMPNNRunner(runner_conf))
    try:
        return ProtonPottsMPNNMutator(
            sequence_model_runner=runner,
            **mutator_kwargs,
        )
    except BaseException:
        runner.close()
        raise


@register_mutator_factory("dynamicmpnn")
def _build_dynamicmpnn_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.dynamicmpnn import DynamicMPNNMutator
    from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
    from astrolabe.mutators.wrappers.dynamicmpnn_run import DynamicMPNNRunner

    _reject_internal_mutator_options(
        DynamicMPNNMutator,
        mutator_conf.DynamicMPNN,
        term_conf,
        owner_name=DynamicMPNNMutator.__name__,
    )
    runner_conf, mutator_kwargs = _merge_runner_conf(
        mutator_conf.DynamicMPNN, term_conf
    )
    _validate_public_mutator_options(
        LigandMPNNMutator, mutator_kwargs, owner_name=DynamicMPNNMutator.__name__
    )
    runner_conf["output_dir"] = str(raw_model_results_dir / "DynamicMPNN")
    return DynamicMPNNMutator(
        sequence_model_runner=DynamicMPNNRunner(runner_conf),
        **mutator_kwargs,
    )


@register_mutator_factory("carbondesign")
def _build_carbondesign_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.carbondesign import CarbonDesignMutator
    from astrolabe.mutators.wrappers.carbondesign_runner import CarbonDesignRunner

    term_conf = dict(term_conf)
    _reject_internal_mutator_options(CarbonDesignMutator, mutator_conf.CarbonDesign, term_conf)
    mode_value = term_conf.pop("execution_mode", None)
    runner_conf, mutator_kwargs = _merge_runner_conf(mutator_conf.CarbonDesign, term_conf)
    configured_mode = runner_conf.pop("execution_mode", None)
    if mode_value is None:
        mode_value = configured_mode
    mode = execution_mode(mode_value)
    runner_conf["output_dir"] = str(raw_model_results_dir / "CarbonDesign")
    if mode is ExecutionMode.DAEMON:
        from astrolabe.mutators.native_daemons import (
            CARBONDESIGN_DAEMON_FACTORY,
            NativeSequenceRunner,
        )

        sequence_model_runner = NativeSequenceRunner(
            backend="carbondesign",
            factory=CARBONDESIGN_DAEMON_FACTORY,
            runner_config=runner_conf,
        )
    else:
        sequence_model_runner = CarbonDesignRunner(runner_conf)
    return CarbonDesignMutator(
        sequence_model_runner=sequence_model_runner,
        **mutator_kwargs,
    )


@register_mutator_factory("esmif")
def _build_esmif_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.esm_if1 import ESMIF1Mutator

    term_conf = dict(term_conf)
    mode = execution_mode(term_conf.pop("execution_mode", None))
    return ESMIF1Mutator(execution_mode=mode, **term_conf)


@register_mutator_factory("esm2")
def _build_esm2_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.esm2 import ESM2Mutator

    term_conf = dict(term_conf)
    mode = execution_mode(term_conf.pop("execution_mode", None))
    return ESM2Mutator(execution_mode=mode, **term_conf)


@register_mutator_factory("esm3")
def _build_esm3_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.esm3 import ESM3Mutator

    term_conf = dict(term_conf)
    mode = execution_mode(term_conf.pop("execution_mode", None))
    return ESM3Mutator(execution_mode=mode, **term_conf)


@register_mutator_factory("motifbreaker")
def _build_motifbreaker_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.motif_breaker import MotifBreakerMutator

    return MotifBreakerMutator(**term_conf)


@register_mutator_factory("dplm")
def _build_dplm_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.dplm import DPLMMutator

    runner_kwargs = OmegaConf.to_container(merge_component_config(mutator_conf, ("DPLM",), term_conf), resolve=True)
    runner_kwargs["work_dir"] = str(raw_model_results_dir / "DPLM")
    return DPLMMutator(**runner_kwargs)


@register_mutator_factory("xmix")
def _build_xmix_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.x_mix import XMixMutator

    return XMixMutator(**term_conf)


@register_mutator_factory("nampnn")
def _build_nampnn_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.na_mpnn import NAMPNNMutator
    from astrolabe.mutators.wrappers.na_mpnn_runner import NAMPNNRunner

    _reject_internal_mutator_options(NAMPNNMutator, mutator_conf.NAMPNN, term_conf)
    runner_conf, mutator_kwargs = _merge_runner_conf(mutator_conf.NAMPNN, term_conf)
    sequence_model_runner = NAMPNNRunner(
        runner_conf,
        output_root=raw_model_results_dir / "NAMPNN",
    )
    return NAMPNNMutator(
        sequence_model_runner=sequence_model_runner,
        **mutator_kwargs,
    )


@register_mutator_factory("vdm_ligand")
def _build_vdm_ligand_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    from astrolabe.mutators.vdm_ligand import VdmLigandMutator

    return VdmLigandMutator(
        **term_conf,
        output_dir=pathlib.Path(raw_model_results_dir) / "vdm_ligand" / str(alias),
    )


@register_mutator_factory("vdm_pair")
def _build_vdm_pair_mutator(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    """Build vdM via the same native registry, selector and stage as other mutators."""
    from astrolabe.mutators.vdm import VdmPairMutator

    conf = dict(term_conf)
    network_only = conf.pop("network_only", None)
    if network_only is not None and network_only is not True:
        raise ValueError("vdm_pair generates network pairs only; network_only=false is incompatible.")
    defaults = getattr(mutator_conf, "VDMPair", None) or {}
    library = conf.pop("library_path", None) or defaults.get("library_path")
    if not library:
        raise ValueError("vdm_pair requires mutator.VDMPair.library_path or GH_VDM_PAIR_LIBRARY.")
    # LigandMPNN is the existing consumer of the shared aa_bias schema.  Until
    # vdM implements the same semantics, reject explicit rules rather than
    # silently ignoring them and changing the requested design space.
    ligand = getattr(mutator_conf, "LigandMPNN", None) or {}
    for field in ("bias_AA", "bias_AA_per_residue", "bias_AA_per_residue_multi",
                  "omit_AA_per_residue", "omit_AA_per_residue_multi"):
        value = ligand.get(field)
        if value not in (None, "", {}, []):
            raise ValueError(f"vdm_pair does not yet support configured aa_bias.{field}.")

    mutator = VdmPairMutator(library_path=library, **conf)
    mutator.preview_dir = pathlib.Path(raw_model_results_dir) / "vdm_pair_previews" / str(alias)

    # Existing ph_core_network can share a Proton scorer via runtime_key even
    # when vdM replaces the Proton mutator.  A nonempty key is an explicit
    # opt-in; without it a standalone vdM has no Proton runtime dependency.
    proton = getattr(mutator_conf, "ProtonPottsMPNN", None)
    if proton is not None and proton.get("runtime_key"):
        from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import get_shared_proton_runner

        runner_conf = OmegaConf.to_container(proton, resolve=True) if OmegaConf.is_config(proton) else dict(proton)
        key = str(runner_conf.pop("runtime_key"))
        for field in ("binder_chain", "n_jobs", "preserve_disulfides", "protect_gly_pro",
                      "reference_sequence", "max_total_mutations", "network_proposal",
                      "network_only", "criteria"):
            runner_conf.pop(field, None)
        runner_conf["output_dir"] = str(pathlib.Path(raw_model_results_dir) / "ProtonPottsMPNN")
        try:
            get_shared_proton_runner(key=key)
        except RuntimeError as exc:
            if "No live shared Proton-PottsMPNN runner" not in str(exc):
                raise
            get_shared_proton_runner(config=runner_conf, key=key)
    return mutator


@register_mutator_factory("vdm_proton")
def _build_vdm_proton_mutator(
    term_conf, *, alias, mutator_conf, raw_model_results_dir
):
    from astrolabe.mutators.vdm_proton import VdmProtonMutator
    from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import (
        ProtonPottsMPNNRunner, get_shared_proton_runner,
    )

    # Use the same native Proton configuration and optional shared daemon as
    # proton_pottsmpnn; packet paths remain term-local adapter arguments.
    base_conf = mutator_conf.ProtonPottsMPNN
    overrides = dict(term_conf)
    _reject_internal_mutator_options(VdmProtonMutator, base_conf, overrides)
    term_criteria = overrides.pop("criteria", None)
    runner_conf, kwargs = _merge_runner_conf(base_conf, overrides)
    if term_criteria is not None:
        base_criteria = base_conf.get("criteria") or {}
        runner_conf["criteria"] = OmegaConf.merge(
            OmegaConf.to_container(base_criteria, resolve=True)
            if OmegaConf.is_config(base_criteria) else dict(base_criteria),
            term_criteria,
        )
    runner_conf["output_dir"] = str(raw_model_results_dir / f"VdmProton_{alias}")
    for key in ("binder_chain", "n_jobs", "preserve_disulfides", "protect_gly_pro",
                "reference_sequence", "max_total_mutations", "network_proposal", "network_only"):
        if key in runner_conf:
            kwargs[key] = runner_conf.pop(key)
    if "criteria" in runner_conf:
        kwargs["criteria"] = OmegaConf.to_container(runner_conf.pop("criteria"), resolve=True)
    runtime_key = runner_conf.pop("runtime_key", None)
    if runtime_key:
        runner_conf["output_dir"] = str(raw_model_results_dir / "ProtonPottsMPNN")
    runner = (get_shared_proton_runner(config=runner_conf, key=str(runtime_key))
              if runtime_key else ProtonPottsMPNNRunner(runner_conf))
    return VdmProtonMutator(sequence_model_runner=runner, **kwargs)

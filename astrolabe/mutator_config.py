"""Mutator configuration rules shared by preflight and construction."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os


DISABLED_MUTATOR_TYPES = frozenset({"surfdesign", "surfpro"})

PROTEIN_MPNN_MODEL_TYPES = {
    "proteinmpnn": ("protein_mpnn",),
    "multistateproteinmpnn": ("protein_mpnn",),
    "multistate_proteinmpnn": ("protein_mpnn",),
    "faraparttiedmultitargetligandmpnn": ("protein_mpnn", "soluble_mpnn"),
    "far_apart_tied_multitarget_ligandmpnn": ("protein_mpnn", "soluble_mpnn"),
}


MUTATOR_DEFAULTS = {
    "rfd4": ("rfd4",),
    "mcmc": ("MCMC",), "pore_blocker_mcmc": ("MCMC",),
    "mpnn": ("LigandMPNN",), "ligandmpnn": ("LigandMPNN",), "grouped_ligandmpnn": ("LigandMPNN",),
    "proteinmpnn": ("LigandMPNN",), "multistateproteinmpnn": ("LigandMPNN",),
    "multistate_proteinmpnn": ("LigandMPNN",),
    "faraparttiedmultitargetligandmpnn": ("LigandMPNN",),
    "far_apart_tied_multitarget_ligandmpnn": ("LigandMPNN",),
    "proton_pottsmpnn": ("ProtonPottsMPNN",), "proton-pottsmpnn": ("ProtonPottsMPNN",),
    "vdm_pair": ("VDMPair",), "vdm_proton": ("ProtonPottsMPNN",),
    "dynamicmpnn": ("DynamicMPNN",), "carbondesign": ("CarbonDesign",),
    "nemo": ("NeMO",), "membranempnn": ("LigandMPNN", "MembraneMPNN"),
    "dplm": ("DPLM",), "nampnn": ("NAMPNN",),
}


MCMC_PROPOSAL_TYPES = frozenset({"mcmc", "pore_blocker_mcmc"})
LOCAL_EDIT_PROPOSAL_TYPES = MCMC_PROPOSAL_TYPES | {"xmix"}
MPNN_PROPOSAL_TYPES = frozenset(
    kind for kind, defaults in MUTATOR_DEFAULTS.items() if defaults == ("LigandMPNN",)
)
STRUCTURE_PROPOSAL_TYPES = frozenset({"vdm_pair", "vdm_ligand", "rfd4"})
SEQUENCE_PROPOSAL_TYPES = frozenset({"esmif", "esm2", "esm3", "dplm", "carbondesign"})
SPECIALIZED_PROPOSAL_TYPES = frozenset({"dynamicmpnn", "nampnn"})
COUPLED_PROPOSAL_TYPES = frozenset({"proton_pottsmpnn", "proton-pottsmpnn", "vdm_proton", "rfd4"})
PROPOSAL_ADAPTERS = {
    **dict.fromkeys(LOCAL_EDIT_PROPOSAL_TYPES, "local"),
    **dict.fromkeys(MPNN_PROPOSAL_TYPES, "mpnn"),
    **dict.fromkeys(SEQUENCE_PROPOSAL_TYPES, "sequence"),
    **dict.fromkeys(SPECIALIZED_PROPOSAL_TYPES, "specialized"),
    **dict.fromkeys(COUPLED_PROPOSAL_TYPES, "coupled"),
    "motifbreaker": "motifbreaker",
    "vdm_pair": "vdm_pair",
    "vdm_ligand": "vdm_ligand",
    "nemo": "native_sequence",
    "membranempnn": "native_sequence",
}
MPNN_BACKENDS = {
    "ligandmpnn": "mpnn",
    "proteinmpnn": "mpnn",
    "dynamicmpnn": "dynamicmpnn",
    "nemo": "nemo",
    "nampnn": "nampnn",
    "proton_pottsmpnn": "proton_pottsmpnn",
}


def mutator_implementation(term):
    """Resolve the factory separately from the configured public family name."""
    kind = str(term.get("_type") or "").strip().lower()
    if kind in DISABLED_MUTATOR_TYPES:
        raise ValueError(f"Mutator {kind!r} is disabled")
    if kind != "mpnn" or term.get("backend") is None:
        return kind
    backend = str(term["backend"]).strip().lower()
    if backend in DISABLED_MUTATOR_TYPES:
        raise ValueError(f"Mutator {backend!r} is disabled")
    if backend not in MPNN_BACKENDS:
        raise ValueError(f"mpnn.backend: expected one of {sorted(MPNN_BACKENDS)}")
    implementation = MPNN_BACKENDS[backend]
    if implementation != "mpnn" and term.get("multistate") is not None:
        raise ValueError(f"mpnn.backend={backend} does not implement the LigandMPNN multistate switch")
    if backend == "proteinmpnn" and term.get("model_type") not in (None, "protein_mpnn"):
        raise ValueError("mpnn.backend=proteinmpnn requires model_type: protein_mpnn")
    if backend == "ligandmpnn" and term.get("model_type") == "protein_mpnn":
        raise ValueError("mpnn.backend=ligandmpnn conflicts with model_type: protein_mpnn")
    if backend == "ligandmpnn" and term.get("multistate") == "tied":
        raise ValueError("mpnn.backend=ligandmpnn does not implement the native ProteinMPNN tied mode")
    return implementation


def effective_mutator_fields(term):
    """Canonical overrides applied before resolving interpolations."""
    kind = mutator_implementation(term)
    public = str(term.get("_type") or "").strip()
    fields = {"_type": kind} if kind != public.lower() else {}
    if kind == "mpnn" and term.get("model_type") is None and (
        str(term.get("backend")).strip().lower() == "proteinmpnn" or term.get("multistate") == "tied"
    ):
        fields["model_type"] = "protein_mpnn"
    return fields


def mpnn_mutator_variant(term):
    """Select the effective canonical MPNN class before native initialization."""
    mode = term.get("multistate", "probability")
    variants = {
        "probability": "ligandmpnn",
        "logits": "mpnn_logits",
        "tied": "multistateproteinmpnn",
    }
    if not isinstance(mode, str) or mode not in variants:
        raise ValueError("MPNN multistate must be probability, logits or tied.")
    if mode != "tied" and ("state_betas" in term or "translation_x" in term):
        raise ValueError("MPNN state_betas and translation_x require multistate: tied.")
    return variants[mode]


MEMBRANE_SELECTOR_MUTATORS = MPNN_PROPOSAL_TYPES | {"dynamicmpnn"}

MOTIFBREAKER_SELECTOR_DEFAULTS = {
    "helix_selector": "long_helix_core()",
    "loop_selector": "long_loop_terminal()",
}


def normalize_membrane_label_selectors(raw) -> dict[str, str]:
    if raw is None:
        return {}
    if isinstance(raw, str) and raw in ("", "None"):
        return {}
    if not hasattr(raw, "items"):
        raise ValueError(
            "membrane_label_selectors must be a mapping of label to selector."
        )
    result: dict[str, str] = {}
    for label, expression in raw.items():
        label_name = str(label).strip().lower()
        if label_name not in {"interface", "buried"}:
            raise ValueError(
                "membrane_label_selectors labels must be 'interface' or 'buried'."
            )
        if expression in (None, "", "None"):
            continue
        if isinstance(expression, Mapping) and "source" in expression:
            raise ValueError(f"membrane_label_selectors.{label_name}: Mutator selectors do not support 'source'")
        result[label_name] = str(expression)
    return result


def is_sequence_proposal_selector(spec):
    """Only these leaves are independent of coordinate and activation state."""
    from astrolabe.selectors.utils import selector_backends

    return all(
        name in {"positions", "segment", "sequence"}
        for name, _ in selector_backends(spec, default_identity="chain", mutation=True)
    )


def structure_source_alias(reference):
    if not isinstance(reference, str) or not reference.endswith(".structure"):
        raise ValueError("expected .<module_alias>.structure")
    alias = reference.removeprefix(".")[:-len(".structure")]
    if not alias or alias.strip() != alias:
        raise ValueError("expected .<module_alias>.structure")
    return alias


@dataclass(frozen=True)
class ProposalBatchConfig:
    count: int
    mode: str = "unordered"
    structure_refs: dict[str, str] = field(default_factory=dict)
    commit_probability: float | None = None
    prefetch: bool = False
    selection: str = "auto"
    rank_by: str | None = None
    rank_temperature: float = 1.0
    dispatch_count: int = 1

    @classmethod
    def parse(cls, raw):
        optional = {"mode", "structure_refs", "commit_probability", "prefetch", "dispatch_count",
                    "selection", "rank_by", "rank_temperature"}
        if not isinstance(raw, Mapping) or set(raw) - {"count"} - optional:
            raise ValueError(f"mutator.proposal_batch: expected count and optional {', '.join(sorted(optional))}")
        count = raw.get("count")
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError("mutator.proposal_batch.count: expected an integer in [1, 256]")
        dispatch_count = raw.get("dispatch_count", 1)
        if type(dispatch_count) is not int or not 1 <= dispatch_count <= count:
            raise ValueError("mutator.proposal_batch.dispatch_count: expected an integer between 1 and count")
        mode = raw.get("mode", "unordered")
        if mode not in ("unordered", "stack", "sequential", "pool"):
            raise ValueError("mutator.proposal_batch.mode: expected sequential or pool (legacy: unordered, stack)")
        references = raw.get("structure_refs", {})
        if not isinstance(references, Mapping):
            raise ValueError("mutator.proposal_batch.structure_refs: expected a mutator-to-structure mapping")
        for alias, reference in references.items():
            if not isinstance(alias, str) or not alias:
                raise ValueError("mutator.proposal_batch.structure_refs: expected a mutator alias")
            structure_source_alias(reference)
        threshold = raw.get("commit_probability")
        if threshold is not None and (
            type(threshold) not in (int, float) or not math.isfinite(threshold)
            or not 0 < threshold <= 1
        ):
            raise ValueError("mutator.proposal_batch.commit_probability: expected a probability in (0, 1]")
        prefetch = raw.get("prefetch", False)
        if type(prefetch) is not bool:
            raise ValueError("mutator.proposal_batch.prefetch: expected true or false")
        if prefetch and (mode != "unordered" or references):
            raise ValueError("mutator.proposal_batch.prefetch: requires unordered mode without structure_refs")
        selection = raw.get("selection", "ranked_pool" if mode == "pool" or "rank_by" in raw
                            else "remaining" if mode == "sequential" else "auto")
        if selection not in ("auto", "allocated", "remaining", "ranked_pool"):
            raise ValueError("mutator.proposal_batch.selection: expected auto, allocated, remaining or ranked_pool")
        if selection == "remaining" and mode not in ("stack", "sequential"):
            raise ValueError("remaining selection requires an ordered stack")
        rank_by = raw.get("rank_by", "entropy" if mode == "pool" else None)
        rank_temperature = raw.get("rank_temperature", 1.0)
        if selection == "ranked_pool":
            if mode not in ("unordered", "pool") or references or prefetch:
                raise ValueError("ranked_pool requires pool/unordered mode without prefetch or structure_refs")
            if rank_by not in ("entropy", "parent_plddt"):
                raise ValueError("ranked_pool requires rank_by: entropy or parent_plddt")
            if type(rank_temperature) not in (int, float) or not math.isfinite(rank_temperature) or rank_temperature <= 0:
                raise ValueError("rank_temperature must be positive and finite")
        elif rank_by is not None or "rank_temperature" in raw:
            raise ValueError("rank_by and rank_temperature apply only to ranked_pool")
        if mode == "pool" and selection != "ranked_pool":
            raise ValueError("pool mode requires ranked_pool selection")
        return cls(count, mode, dict(references), threshold, prefetch, selection, rank_by,
                   float(rank_temperature), dispatch_count)


def ordinary_mutation_mode(mutator):
    """Interpret the ordinary trajectory route for preflight and execution."""
    mode = mutator.get("trajectory_mode", "auto")
    if mode not in ("auto", "legacy"):
        raise ValueError("mutator.trajectory_mode: expected auto or legacy")
    if mode == "legacy" and mutator.get("proposal_batch") is not None:
        raise ValueError("mutator.trajectory_mode=legacy cannot be combined with proposal_batch")
    return mode


def validate_proposal_batch(cfg, stages, terms, evaluator_terms, *,
                            effective_mutators=None, effective_evaluators=None):
    mutator = cfg.get("mutator") or {}
    ordinary_mutation_mode(mutator)
    raw = mutator.get("proposal_batch") if isinstance(mutator, Mapping) else None
    exclusive = {
        "nemo": "NeMO",
        "membranempnn": "MembraneMPNN",
    }
    exclusive_aliases = {
        alias: exclusive[kind]
        for alias, term in (effective_mutators or {}).items()
        if (kind := mutator_implementation(term)) in exclusive
    }
    if exclusive_aliases:
        methods = ", ".join(sorted(set(exclusive_aliases.values())))
        if raw is not None or cfg.get("search") is not None or cfg.get("recovery") is not None:
            raise ValueError(f"{methods} supports ordinary runs and single proposals, not proposal_batch, typed search or durable recovery")
        if (cfg.get("initializer") or {}).get("sequence_designer") in exclusive_aliases:
            raise ValueError(f"{methods} needs a bound parent sequence and backbone; it cannot initialize sequences")
        default = stages.get("default") or {}
        for stage, options in stages.items():
            if not isinstance(options, Mapping):
                continue
            effective = {**default, **{key: value for key, value in options.items() if value is not None}}
            aliases = effective.get("mutators") or []
            aliases = [aliases] if isinstance(aliases, str) else aliases
            selected = [exclusive_aliases[alias] for alias in aliases if alias in exclusive_aliases]
            if not selected:
                continue
            if len(aliases) != 1 or effective.get("transition_consistency_gate"):
                raise ValueError(f"stages.{stage}: {selected[0]} requires an exclusive stage without probability blending")
    if raw is None:
        for alias, term in (effective_mutators or {}).items():
            if mutator_implementation(term) == "vdm_pair" and (term.get("parameters") or {}).get("sample_bank"):
                raise ValueError(f"{alias!r} needs mutator.proposal_batch for vdM sample_bank")
            if _uses_placed_residues(term):
                raise ValueError(f"{alias!r} requires a stack to consume an upstream placement")
        return
    batch = ProposalBatchConfig.parse(raw)
    if batch.prefetch and cfg.get("proposal_only"):
        raise ValueError("mutator.proposal_batch.prefetch: requires an ordinary Trial with an Evaluator")
    if batch.dispatch_count > 1 and cfg.get("proposal_only"):
        raise ValueError("mutator.proposal_batch.dispatch_count > 1 requires an ordinary Trial with an Evaluator")
    if cfg.get("search") is not None:
        raise ValueError("mutator.proposal_batch: explicit search is not supported")
    if cfg.get("recovery") is not None:
        from astrolabe.design.trajectory_recovery import validate_trajectory_recovery

        validate_trajectory_recovery(cfg, stages, effective_mutators or terms, evaluator_terms)
    default_stage = stages.get("default") or {}
    diagnostics = mutator.get("state_conflict_diagnostics") or {}
    if mutator.get("stack_pre_update") or (isinstance(diagnostics, Mapping) and diagnostics.get("enabled")):
        raise ValueError("mutator.proposal_batch: legacy pre-update and state diagnostics are not supported")
    active_stages = {"default": default_stage} if cfg.get("proposal_only") else stages
    references_in_use = set()
    for stage in active_stages.values():
        if not isinstance(stage, Mapping):
            continue
        effective = {**default_stage, **{key: value for key, value in stage.items() if value is not None}}
        references_in_use.update(
            _validate_batch_stage(
                batch, mutator, effective, terms, evaluator_terms, effective_mutators or {},
                effective_evaluators or {}, trajectory=not cfg.get("proposal_only"),
            )
        )
    unknown = batch.structure_refs.keys() - references_in_use
    if unknown:
        raise ValueError(f"mutator.proposal_batch.structure_refs: inactive aliases {sorted(unknown)!r}")


def _uses_placed_residues(term):
    return bool(term.get("placement_center_tokens") or term.get("preserve_placed_residues"))


def supports_ranked_pool(kind, *, pair_count=None):
    return kind not in {"rfd4", "vdm_ligand", "vdm_proton"} and (kind != "vdm_pair" or pair_count is not None)


def _validate_batch_stage(batch, mutator, stage, terms, evaluator_terms, effective_mutators,
                          effective_evaluators, *, trajectory):
    if stage.get("transition_consistency_gate"):
        raise ValueError("mutator.proposal_batch: stack pre-update, state diagnostics and transition gates are not supported")
    aliases = stage.get("mutators") or []
    aliases = [aliases] if isinstance(aliases, str) else aliases
    kinds = [mutator_implementation(terms.get(alias) or {}) for alias in aliases if isinstance(alias, str)]
    if batch.selection in {"remaining", "ranked_pool"} and len(aliases) > 1 and stage.get("mutator_weights") is not None:
        raise ValueError(f"{batch.selection} does not accept per-alias mutation quotas")
    evaluator_alias = stage.get("evaluator")
    evaluator = evaluator_terms.get(evaluator_alias) or {}
    evaluator_kind = str(evaluator.get("_type", "")).strip().lower()
    evaluator_options = effective_evaluators.get(evaluator_alias, evaluator)
    if batch.dispatch_count > 1 and not (
        evaluator_kind in {"sequence", "generated_structure"}
        or (evaluator_kind == "dummy" and not evaluator_options.get("write_structure", False))
    ):
        raise ValueError("mutator.proposal_batch.dispatch_count > 1 requires Sequence, GeneratedStructure "
                         "or Dummy without write_structure in every stage")
    if trajectory and evaluator_kind == "generated_structure" and kinds != ["rfd4"]:
        raise ValueError("generated_structure Trial needs an exclusive RFD4 producer for every candidate")
    references_in_use = set()
    structure_producers = set()
    legacy_selectors = None
    for index, alias in enumerate(aliases):
        if not isinstance(alias, str):
            continue
        raw_term = terms.get(alias) or {}
        term = effective_mutators.get(alias) or raw_term
        kind = mutator_implementation(raw_term)
        if batch.prefetch:
            path = "mutator.proposal_batch.prefetch"
            if term.get("predocker"):
                raise ValueError(f"{path}: {alias!r} has step-dependent Predocker input preparation")
            if kind not in {"mcmc", "xmix"}:
                raise ValueError(f"{path}: {alias!r} ({kind}) does not have request-local refill; use mcmc or xmix")
            if kind == "mcmc":
                default_mode = (mutator.get("MCMC") or {}).get("mode", "substitution")
                if term.get("mode", default_mode) != "substitution":
                    raise ValueError(f"{path}: {alias!r} requires MCMC mode: substitution")
            if term.get("position_selector") is None and legacy_selectors is None:
                legacy_selectors = legacy_mutator_selectors(mutator.get("selector_expression"), aliases)
            spec, _ = mutator_position_selector(alias, kind, term, legacy_selectors)
            if not is_sequence_proposal_selector(spec):
                raise ValueError(f"{path}: {alias!r} requires a sequence-only Selector")
        if kind not in PROPOSAL_ADAPTERS:
            raise ValueError(f"mutator.proposal_batch: {alias!r} ({kind}) has no unified proposal adapter")
        if kind == "vdm_pair" and (term.get("parameters") or {}).get("sample_bank"):
            if (batch.mode not in ("stack", "sequential") or index != 0 or kinds not in (
                ["vdm_pair"], ["vdm_pair", "proton_pottsmpnn"], ["vdm_pair", "proton-pottsmpnn"],
            ) or term.get("pair_count") != 1 or term.get("site_map") is not None
                    or (term.get("parameters") or {}).get("inventory_limit") is not None):
                raise ValueError("vdm_pair sample_bank needs one unmapped pair in a stack, optionally followed by Proton")
            if len(aliases) == 2 and batch.structure_refs.get(aliases[1]) != f".{alias}.structure":
                raise ValueError("vdm_pair sample_bank needs Proton to consume the selected placement's structure")
        if kind == "rfd4" and len(aliases) != 1:
            raise ValueError("RFD4 is an exclusive native generator; it cannot mix with other Mutators in a stage")
        if batch.selection == "ranked_pool" and not supports_ranked_pool(kind, pair_count=term.get("pair_count")):
            raise ValueError("ranked_pool cannot split generation or dependent proposals; standalone vdM requires pair_count")
        if kind == "vdm_ligand" and (
            batch.mode not in ("stack", "sequential") or len(aliases) != 1 or term.get("multi_site") is not True
        ):
            raise ValueError("vdm_ligand proposal batches require an exclusive multi-site producer in stack mode")
        if _uses_placed_residues(term):
            reference = batch.structure_refs.get(alias)
            if (batch.mode not in ("stack", "sequential") or reference is None
                    or structure_source_alias(reference) not in structure_producers):
                raise ValueError(f"{alias!r} requires a structure reference to a preceding placement producer")
        if batch.mode in ("unordered", "pool") and kind == "vdm_proton" and "vdm_pair" in kinds:
            raise ValueError("live vdM-Proton consumes the chosen vdM pair; use an ordered stack")
        if kind in SEQUENCE_PROPOSAL_TYPES | SPECIALIZED_PROPOSAL_TYPES | (COUPLED_PROPOSAL_TYPES - {"rfd4"}):
            execution = term.get("execution_mode") or os.environ.get("ASTROLABE_MODEL_EXECUTION", "daemon")
            if execution != "daemon" or term.get("daemon") is False:
                raise ValueError(f"mutator.proposal_batch: {alias!r} requires daemon execution")
        if kind == "dynamicmpnn" and not term.get("backend_factory"):
            raise ValueError(f"mutator.proposal_batch: {alias!r} needs a resident DynamicMPNN backend_factory")
        if kind == "dplm" and term.get("quality_filter_enable", True) and (
            int(term.get("quality_filter_max_rounds", 1) or 0) > 1
            or int(term.get("quality_filter_attempt_num_samples", 0) or 0) > int(term.get("num_samples", 10))
        ):
            raise ValueError(f"mutator.proposal_batch: {alias!r} requires one configured DPLM quality-filter bank")
        if kind in MPNN_PROPOSAL_TYPES:
            if (batch.mode in ("stack", "sequential") and index and not structure_producers
                    and not (kind == "mpnn" and term.get("multistate") == "logits")):
                raise ValueError("mutator.proposal_batch: later MPNN needs a preceding structure producer or explicit logits conditioning")
            execution = term.get("execution_mode") or (mutator.get("LigandMPNN") or {}).get("execution_mode")
            execution = execution or os.environ.get("ASTROLABE_MODEL_EXECUTION", "daemon")
            if execution != "daemon" or os.environ.get("ASTROLABE_MODEL_OWNER") == "trajectory":
                raise ValueError(f"mutator.proposal_batch: {alias!r} requires a daemon MPNN owner")
            if term.get("enforce_mutation_num"):
                raise ValueError(f"mutator.proposal_batch: {alias!r} requests unsupported exact-count MPNN sampling")
        if alias in batch.structure_refs:
            references_in_use.add(alias)
            source = structure_source_alias(batch.structure_refs[alias])
            if source in structure_producers and source == stage.get("evaluator"):
                raise ValueError(f"mutator.proposal_batch.structure_refs: ambiguous producer {source!r}")
            if source not in structure_producers:
                if evaluator_terms.get(source) is None:
                    raise ValueError(f"mutator.proposal_batch.structure_refs: unknown structure producer {source!r}")
                if source != stage.get("evaluator"):
                    raise ValueError(f"mutator.proposal_batch.structure_refs: {source!r} did not evaluate this stage's base")
        if kind in STRUCTURE_PROPOSAL_TYPES and batch.mode in ("stack", "sequential"):
            structure_producers.add(alias)
    return references_in_use


def legacy_mutator_selectors(expression, enabled_aliases):
    # This derived map is rebuilt at run startup; it is not a second public
    # configuration value. Do not parse individual expressions until selected.
    if expression is None:
        return dict.fromkeys(enabled_aliases, "None")
    if not isinstance(expression, str):
        raise ValueError("mutator.selector_expression: expected a selector expression string or null")
    from tokenize import TokenError
    from astrolabe.selectors.utils import split_legacy_selector_aliases

    try:
        aliases = split_legacy_selector_aliases(expression)
    except (ValueError, SyntaxError, TokenError) as exc:
        raise ValueError(f"mutator.selector_expression: {exc}") from exc
    return aliases if aliases is not None else dict.fromkeys(enabled_aliases, expression)


def mutator_position_selector(alias, kind, options, selectors):
    def selected(value, path):
        from astrolabe.selectors.spec import resolve_selector_spec

        try:
            resolve_selector_spec(value, default_identity="chain", mutation=True)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        return value, path

    override = options.get("position_selector")
    if override is not None:
        return selected(override, f"mutator.mutator_terms.{alias}.position_selector")
    if selectors is None:
        return None, None
    if not isinstance(selectors, Mapping):
        raise ValueError("mutator.selectors: expected a mapping from alias or type to selector expression")
    for key in (alias, kind, kind.lower()):
        selector = selectors.get(key)
        if selector is not None:
            return selected(selector, f"mutator.selectors.{key}")
    return None, None

"""Mutator configuration rules shared by preflight and construction."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os


MUTATOR_DEFAULTS = {
    "rfd4": ("rfd4",),
    "mcmc": ("MCMC",), "pore_blocker_mcmc": ("MCMC",),
    "ligandmpnn": ("LigandMPNN",), "grouped_ligandmpnn": ("LigandMPNN",),
    "proteinmpnn": ("LigandMPNN",), "multistateproteinmpnn": ("LigandMPNN",),
    "multistate_proteinmpnn": ("LigandMPNN",),
    "faraparttiedmultitargetligandmpnn": ("LigandMPNN",),
    "far_apart_tied_multitarget_ligandmpnn": ("LigandMPNN",),
    "proton_pottsmpnn": ("ProtonPottsMPNN",), "proton-pottsmpnn": ("ProtonPottsMPNN",),
    "vdm_pair": ("VDMPair",), "vdm_proton": ("ProtonPottsMPNN",),
    "dynamicmpnn": ("DynamicMPNN",), "surfdesign": ("SurfDesign",),
    "surfpro": ("SurfPro",), "carbondesign": ("CarbonDesign",),
    "dplm": ("DPLM",), "nampnn": ("NAMPNN",),
}


MCMC_PROPOSAL_TYPES = frozenset({"mcmc", "pore_blocker_mcmc"})
MPNN_PROPOSAL_TYPES = frozenset(
    kind for kind, defaults in MUTATOR_DEFAULTS.items() if defaults == ("LigandMPNN",)
)


MEMBRANE_SELECTOR_MUTATORS = MPNN_PROPOSAL_TYPES | {"surfdesign", "surfpro", "dynamicmpnn"}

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


def structure_source_alias(reference):
    if not isinstance(reference, str) or not reference.startswith(".") or not reference.endswith(".structure"):
        raise ValueError("expected .<module_alias>.structure")
    alias = reference[1:-len(".structure")]
    if not alias or alias.strip() != alias:
        raise ValueError("expected .<module_alias>.structure")
    return alias


@dataclass(frozen=True)
class ProposalBatchConfig:
    count: int
    mode: str = "unordered"
    structure_refs: dict[str, str] = field(default_factory=dict)
    commit_probability: float | None = None

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, Mapping) or set(raw) - {"count", "mode", "structure_refs", "commit_probability"}:
            raise ValueError("mutator.proposal_batch: expected count and optional mode/structure_refs/commit_probability")
        count = raw.get("count")
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError("mutator.proposal_batch.count: expected an integer in [1, 256]")
        mode = raw.get("mode", "unordered")
        if mode not in ("unordered", "stack"):
            raise ValueError("mutator.proposal_batch.mode: expected unordered or stack")
        if mode == "stack" and count != 1:
            raise ValueError("mutator.proposal_batch: the first stack version requires count=1")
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
        return cls(count, mode, dict(references), threshold)


def validate_proposal_batch(cfg, stages, terms, evaluator_terms):
    mutator = cfg.get("mutator") or {}
    raw = mutator.get("proposal_batch") if isinstance(mutator, Mapping) else None
    if raw is None:
        return
    batch = ProposalBatchConfig.parse(raw)
    if cfg.get("proposal_only") is not True or cfg.get("search") is not None or cfg.get("recovery") is not None:
        raise ValueError("mutator.proposal_batch: requires run --proposal-only without search or recovery")
    stage = stages.get("default") or {}
    diagnostics = mutator.get("state_conflict_diagnostics") or {}
    if (mutator.get("stack_pre_update") or (isinstance(diagnostics, Mapping) and diagnostics.get("enabled"))
            or stage.get("transition_consistency_gate")):
        raise ValueError("mutator.proposal_batch: stack pre-update, state diagnostics and transition gates are not supported")
    aliases = stage.get("mutators") or []
    aliases = [aliases] if isinstance(aliases, str) else aliases
    for index, alias in enumerate(aliases):
        if not isinstance(alias, str):
            continue
        term = terms.get(alias) or {}
        kind = str(term.get("_type", "")).strip().lower()
        if kind not in MCMC_PROPOSAL_TYPES | MPNN_PROPOSAL_TYPES:
            raise ValueError(f"mutator.proposal_batch: {alias!r} ({kind}) has no unified proposal adapter")
        if kind in MPNN_PROPOSAL_TYPES:
            if batch.mode == "stack" and index != 0:
                raise ValueError("mutator.proposal_batch: v1 stack only accepts MPNN at the head on the evaluated base")
            execution = term.get("execution_mode") or (mutator.get("LigandMPNN") or {}).get("execution_mode")
            execution = execution or os.environ.get("ASTROLABE_MODEL_EXECUTION", "daemon")
            if execution != "daemon" or os.environ.get("ASTROLABE_MODEL_OWNER") == "trajectory":
                raise ValueError(f"mutator.proposal_batch: {alias!r} requires a daemon MPNN owner")
            if term.get("enforce_mutation_num"):
                raise ValueError(f"mutator.proposal_batch: {alias!r} requests unsupported exact-count MPNN sampling")
    for alias, reference in batch.structure_refs.items():
        if alias not in aliases or str((terms.get(alias) or {}).get("_type", "")).lower() not in MPNN_PROPOSAL_TYPES:
            raise ValueError(f"mutator.proposal_batch.structure_refs: {alias!r} is not an active MPNN alias")
        source = structure_source_alias(reference)
        if evaluator_terms.get(source) is None:
            raise ValueError(f"mutator.proposal_batch.structure_refs: unknown Evaluator alias {source!r}")
        if source != stage.get("evaluator"):
            raise ValueError(f"mutator.proposal_batch.structure_refs: {source!r} is not the Evaluator for the initial proposal")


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

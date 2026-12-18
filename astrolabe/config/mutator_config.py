"""Mutator configuration rules shared by preflight and construction."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import json
import math
import os
from pathlib import Path
from typing import Literal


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
LIGANDMPNN_RUNNER_TYPES = frozenset(
    kind for kind, defaults in MUTATOR_DEFAULTS.items() if "LigandMPNN" in defaults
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
    "solublempnn": "mpnn",
    "membranempnn": "mpnn",
    "nemo": "nemo",
}
MPNN_MODEL_TYPES = {
    "ligandmpnn": ("ligand_mpnn",),
    "proteinmpnn": ("protein_mpnn",),
    "solublempnn": ("soluble_mpnn",),
    "membranempnn": ("per_residue_label_membrane_mpnn", "global_label_membrane_mpnn"),
}
RETIRED_MPNN_TYPES = {
    "ligandmpnn": "backend: ligandmpnn (or the backend matching the former model_type)",
    "proteinmpnn": "backend: proteinmpnn",
    "solublempnn": "backend: solublempnn",
    "membranempnn": "backend: membranempnn; retain membrane_reference for guided sampling",
    "nemo": "backend: nemo",
    "grouped_ligandmpnn": "an explicit backend and supported multistate mode; grouped native scheduling has no equivalent alias",
    "multistateproteinmpnn": "backend: proteinmpnn and multistate: far_apart",
    "multistate_proteinmpnn": "backend: proteinmpnn and multistate: far_apart",
    "faraparttiedmultitargetligandmpnn": "backend: proteinmpnn or solublempnn and multistate: far_apart",
    "far_apart_tied_multitarget_ligandmpnn": "backend: proteinmpnn or solublempnn and multistate: far_apart",
}


def retired_mpnn_error(kind):
    return ValueError(
        f"Mutator _type: {kind} is retired; use _type: mpnn with {RETIRED_MPNN_TYPES[kind]}"
    )


def mutator_sequence_visibility(options, *, alias):
    """None inherits the entry's sequence view; booleans override per alias."""
    value = options.get("see_previous_mutations")
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"mutator.mutator_terms.{alias}.see_previous_mutations: expected true, false or null")
    return value


def mutator_implementation(term):
    """Resolve the factory separately from the configured public family name."""
    kind = str(term.get("_type") or "").strip().lower()
    if kind in DISABLED_MUTATOR_TYPES:
        raise ValueError(f"Mutator {kind!r} is disabled")
    if kind != "mpnn":
        return kind
    backend = str(term.get("backend") or "").strip().lower()
    if backend in DISABLED_MUTATOR_TYPES:
        raise ValueError(f"Mutator {backend!r} is disabled")
    if backend not in MPNN_BACKENDS:
        if backend in {"dynamicmpnn", "nampnn", "proton_pottsmpnn"}:
            raise ValueError(f"mpnn.backend={backend} is retired; use _type: {backend} with its native options")
        raise ValueError(f"mpnn.backend: set an explicit backend from {sorted(MPNN_BACKENDS)}")
    implementation = MPNN_BACKENDS[backend]
    if any(term.get(key) for key in (
        "transmembrane_buried", "transmembrane_interface",
        "transmembrane_buried_multi", "transmembrane_interface_multi",
    )):
        raise ValueError("MPNN aliases do not consume request-local membrane residue strings; use backend: membranempnn with membrane_label_selectors for native labels or membrane_reference for guided sampling")
    guided = backend == "membranempnn" and term.get("membrane_reference") not in (None, "")
    if implementation == "nemo" or guided:
        if term.get("multistate") is not None:
            raise ValueError(f"mpnn.backend={backend} does not support multistate in this native sequence mode")
        if implementation == "nemo" and term.get("model_type") is not None:
            raise ValueError("mpnn.backend=nemo uses its own checkpoint, not LigandMPNN model_type")
        if guided:
            if term.get("model_type") not in (None, "per_residue_label_membrane_mpnn"):
                raise ValueError("Guided membranempnn requires model_type: per_residue_label_membrane_mpnn")
            if term.get("global_transmembrane_label"):
                raise ValueError("Guided membranempnn owns per-residue membrane labels; remove global_transmembrane_label")
            return "membranempnn"
        return implementation
    allowed = MPNN_MODEL_TYPES[backend]
    if term.get("model_type") not in (None, *allowed):
        raise ValueError(f"mpnn.backend={backend} requires model_type: {' or '.join(allowed)}")
    mode = term.get("multistate", "probability")
    mpnn_mutator_variant(term)
    if backend != "membranempnn" and any(term.get(key) for key in (
        "membrane_reference", "membrane_reference_chain", "membrane_rounds",
        "membrane_selector", "membrane_label", "membrane_label_selectors", "transmembrane_buried",
        "transmembrane_interface", "global_transmembrane_label",
    )):
        raise ValueError(f"mpnn.backend={backend} does not consume membrane labels or guidance; use backend: membranempnn")
    if backend == "membranempnn" and any(term.get(key) is not None for key in (
        "membrane_reference_chain", "membrane_rounds",
    )):
        raise ValueError("Guided membranempnn options require membrane_reference; omit them for native membrane labels")
    if backend == "membranempnn":
        model_type = term.get("model_type") or MPNN_MODEL_TYPES[backend][0]
        if model_type == "global_label_membrane_mpnn":
            label = term.get("global_transmembrane_label", 0)
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Global-label membranempnn requires integer global_transmembrane_label: 0 (soluble) or 1 (transmembrane)")
        if model_type == "global_label_membrane_mpnn" and any(term.get(key) for key in (
            "membrane_selector", "membrane_label_selectors", "transmembrane_buried",
            "transmembrane_interface", "transmembrane_buried_multi", "transmembrane_interface_multi",
        )):
            raise ValueError("Global-label membranempnn does not consume per-residue labels; use model_type: per_residue_label_membrane_mpnn")
        if model_type == "per_residue_label_membrane_mpnn" and term.get("global_transmembrane_label"):
            raise ValueError("Per-residue membranempnn does not consume a global label; use model_type: global_label_membrane_mpnn")
    if mode in {"far_apart", "tied"}:
        if backend not in {"proteinmpnn", "solublempnn"}:
            raise ValueError(f"mpnn.backend={backend} does not support multistate: far_apart; use proteinmpnn or solublempnn")
        return "faraparttiedmultitargetligandmpnn"
    if mode == "logits" and backend == "membranempnn":
        raise ValueError("mpnn.backend=membranempnn does not support multistate: logits")
    return implementation


def effective_mutator_fields(term):
    """Canonical overrides applied before resolving interpolations."""
    public = str(term.get("_type") or "").strip().lower()
    if public in RETIRED_MPNN_TYPES:
        raise retired_mpnn_error(public)
    if public == "mpnn" and term.get("multistate") == "tied":
        raise ValueError("MPNN multistate: tied is retired; use multistate: far_apart with the same backend, state_betas and translation_x")
    kind = mutator_implementation(term)
    validate_mutator_entropy_cutoff(term)
    fields = {"_type": kind} if kind != public else {}
    if public == "mpnn":
        backend = str(term["backend"]).strip().lower()
        fields["backend"] = backend
        if backend in MPNN_MODEL_TYPES:
            fields["model_type"] = term.get("model_type") or MPNN_MODEL_TYPES[backend][0]
        if term.get("multistate") == "far_apart":
            fields["multistate"] = "tied"
    return fields


def validate_mutator_entropy_cutoff(term):
    """Only qualified native probability producers can filter by entropy."""
    cutoff = term.get("entropy_cutoff")
    if cutoff is None:
        return
    if (isinstance(cutoff, bool) or not isinstance(cutoff, (int, float))
            or not math.isfinite(cutoff) or cutoff < 0):
        raise ValueError("entropy_cutoff must be null (disabled) or a finite non-negative number in nats (natural logarithm)")
    validate_sampling_entropy_source(term, setting="entropy_cutoff")


def validate_sampling_entropy_source(term, *, setting):
    """Qualify the producer, without translating one entropy policy to another."""
    kind = str(term.get("_type") or "").strip().lower()
    backend = str(term.get("backend") or "").strip().lower()
    if (kind != "mpnn" or backend not in MPNN_MODEL_TYPES
            or term.get("membrane_reference") not in (None, "")
            or term.get("multistate", "probability") != "probability"):
        raise ValueError(
            f"{setting} requires real mapped sampling probabilities; this backend/mode "
            f"has no qualified entropy distribution. Disable it with {setting}: null. "
            "Qualified producers are mpnn ligandmpnn/proteinmpnn/solublempnn/native membranempnn "
            "with multistate: probability; empirical frequencies and confidence scores are not entropy."
        )


def validate_stack_pre_update_entropy(cfg, stages, terms):
    """The gate reveals eligible edits early; it never discards final edits."""
    mutator = cfg.get("mutator") or {}
    setting = "stack_pre_update_max_entropy"
    threshold = mutator.get(setting)
    if threshold is None:
        return
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    try:
        # Read only selected task fields, leaving unused backend defaults lazy.
        selected = cfg if OmegaConf.is_config(cfg) else OmegaConf.create(cfg)
        node = selected.get("mutator")
        threshold = node.get(setting)
        if threshold is None:
            return
        pre_update = node.get("stack_pre_update", False)
    except OmegaConfBaseException as error:
        raise ValueError(f"mutator.{setting}: cannot resolve selected setting: {error}") from error
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold < 0):
        raise ValueError(f"mutator.{setting}: expected null or finite non-negative nats")
    if mutator.get("proposal_batch") is not None or ordinary_mutation_mode(mutator) != "auto":
        raise ValueError(f"mutator.{setting} requires the ordinary auto trajectory; "
                         f"set {setting}: null for batch/legacy. This visibility gate is not entropy_cutoff.")
    default = stages.get("default") or {}
    gated = set()
    for name, stage in stages.items():
        if not isinstance(stage, Mapping):
            continue
        aliases = stage.get("mutators")
        if aliases is None:
            aliases = default.get("mutators") or []
        aliases = [aliases] if isinstance(aliases, str) else list(aliases)
        for index, alias in enumerate(aliases):
            if index and (pre_update
                          or terms.get(alias, {}).get("see_previous_mutations") is True):
                for producer in aliases[:index]:
                    try:
                        validate_sampling_entropy_source(terms.get(producer) or {}, setting=setting)
                    except ValueError as error:
                        raise ValueError(f"stages.{name}, upstream Mutator {producer!r}: {error}") from error
                    gated.add(producer)
    if not gated:
        raise ValueError(f"mutator.{setting} needs a later Mutator reading pre-updated sequences; "
                         f"enable stack_pre_update or see_previous_mutations, or set {setting}: null")


def mpnn_mutator_variant(term):
    """Select the effective canonical MPNN class before native initialization."""
    if term.get("backend") == "nemo":
        return "nemo"
    if term.get("backend") == "membranempnn" and term.get("membrane_reference"):
        return "membranempnn"
    mode = term.get("multistate", "probability")
    variants = {
        "probability": "ligandmpnn",
        "logits": "mpnn_logits",
        "far_apart": "multistateproteinmpnn",
        "tied": "multistateproteinmpnn",
    }
    if not isinstance(mode, str) or mode not in variants:
        raise ValueError("MPNN multistate must be probability, logits or far_apart.")
    if mode not in {"tied", "far_apart"} and ("state_betas" in term or "translation_x" in term):
        raise ValueError("MPNN state_betas and translation_x require multistate: far_apart.")
    if mode in {"tied", "far_apart"}:
        if "state_oligos" in term or "shared_protomer" in term:
            raise ValueError("MPNN far_apart infers states and the shared protomer from stages.*.oligo; remove state_oligos and shared_protomer")
        translation = float(term.get("translation_x", 5000.0))
        if not math.isfinite(translation) or translation < 1000:
            raise ValueError("MPNN far_apart requires finite translation_x >= 1000 Angstrom")
        betas = term.get("state_betas")
        if betas is not None and (not isinstance(betas, Mapping) or not betas or any(
            not math.isfinite(float(beta)) or float(beta) == 0 for beta in betas.values()
        )):
            raise ValueError("MPNN far_apart state_betas must map stage oligos to finite nonzero signed weights")
    return variants[mode]


def validate_mpnn_state_contract(state_oligos, state_betas=None):
    """Return the shared protomer for the native two-state Far apart layout."""
    if len(state_oligos) != 2 or len(set(state_oligos)) != 2:
        raise ValueError(
            "MPNN far_apart requires exactly two distinct non-ignored stage oligos; "
            f"got {state_oligos!r}"
        )
    shared = [
        protomer for protomer in dict.fromkeys(state_oligos[0])
        if protomer != "+" and all(oligo.count(protomer) == 1 for oligo in state_oligos)
    ]
    if len(shared) != 1:
        raise ValueError(
            "MPNN far_apart requires exactly one shared protomer appearing once in each state; "
            f"oligos={state_oligos!r}, candidates={shared!r}"
        )
    if state_betas is not None and set(state_betas) != set(state_oligos):
        raise ValueError(
            "MPNN far_apart state_betas keys must match the non-ignored stage oligos; "
            f"missing={sorted(set(state_oligos) - set(state_betas))!r}, "
            f"unexpected={sorted(set(state_betas) - set(state_oligos))!r}"
        )
    return shared[0]


MEMBRANE_SELECTOR_MUTATORS = MPNN_PROPOSAL_TYPES | {"dynamicmpnn"}

MOTIFBREAKER_SELECTOR_DEFAULTS = {
    "helix_selector": "long_helix_core()",
    "loop_selector": "long_loop_terminal()",
}


def normalize_membrane_label_selectors(
    raw, *, membrane_selector=None, membrane_label=None,
) -> dict[str, str]:
    if raw is None or (isinstance(raw, str) and raw in ("", "None")):
        raw = {}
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
        if label_name in result:
            raise ValueError(
                f"membrane_label_selectors repeats normalized label {label_name!r}; "
                "provide one selector per label."
            )
        if isinstance(expression, Mapping) and "source" in expression:
            raise ValueError(f"membrane_label_selectors.{label_name}: Mutator selectors do not support 'source'")
        result[label_name] = str(expression)
    if result and membrane_selector not in (None, "", "None"):
        raise ValueError(
            "MPNN membrane_selector and membrane_label_selectors cannot both be active; "
            "use membrane_selector with membrane_label for one label, or "
            "membrane_label_selectors for explicit per-label selectors."
        )
    if membrane_label not in (None, "", "None"):
        label = str(membrane_label).strip().lower()
        if label not in {"interface", "buried"}:
            raise ValueError("membrane_label must be 'interface' or 'buried'.")
        if result or membrane_selector in (None, "", "None"):
            raise ValueError(
                "MPNN membrane_label only applies to membrane_selector; "
                "provide membrane_selector, or remove membrane_label and use "
                "membrane_label_selectors for explicit per-label selectors."
            )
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
class SequenceDedupPolicy:
    enabled: bool = False
    max_resample_attempts: int = 8
    temperature_boost_step: float = 0.0
    on_exhausted: Literal["skip", "stop"] = "skip"

    def __post_init__(self):
        path = "mutator.deduplicate_proposals"
        if type(self.enabled) is not bool:
            raise ValueError(f"{path}.enabled: expected true or false")
        if type(self.max_resample_attempts) is not int or self.max_resample_attempts < 0:
            raise ValueError(f"{path}.max_resample_attempts: expected a nonnegative integer")
        boost = self.temperature_boost_step
        if type(boost) not in (int, float) or not math.isfinite(boost) or boost < 0:
            raise ValueError(f"{path}.temperature_boost_step: expected a finite nonnegative number")
        if type(self.on_exhausted) is not str or self.on_exhausted not in ("skip", "stop"):
            raise ValueError(f"{path}.on_exhausted: expected skip or stop")

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, Mapping):
            raise ValueError("mutator.deduplicate_proposals: expected a mapping")
        unknown = set(raw) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"mutator.deduplicate_proposals: unknown keys {sorted(map(str, unknown))}")
        return cls(**raw)

    @classmethod
    def from_mutator(cls, mutator):
        get = mutator.get if isinstance(mutator, Mapping) else lambda key, default: getattr(mutator, key, default)
        policy = cls.parse(get("deduplicate_proposals", {}))
        if policy.enabled and get("proposal_batch", None) is not None:
            raise ValueError("mutator.deduplicate_proposals cannot be combined with proposal_batch")
        return policy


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
        if isinstance(raw, Mapping):
            retired = sorted(set(raw) & {"rank_by", "rank_temperature"})
            if raw.get("selection") == "ranked_pool":
                retired.append("selection: ranked_pool")
            if retired:
                raise ValueError(
                    "mutator.proposal_batch: cross-Mutator ranking is retired; remove "
                    + ", ".join(retired)
                    + ". Use mode: pool without ranking to resolve realized proposal overlaps randomly."
                )
        optional = {"mode", "structure_refs", "commit_probability", "prefetch", "dispatch_count",
                    "selection"}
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
        if prefetch and (mode not in ("unordered", "stack", "sequential") or references):
            raise ValueError("mutator.proposal_batch.prefetch: requires unordered MCMC/XMix or a single ligand-vdM stack without structure_refs")
        selection = raw.get("selection", "realized" if mode == "pool"
                            else "remaining" if mode == "sequential" else "auto")
        if selection not in ("auto", "allocated", "remaining", "realized"):
            raise ValueError("mutator.proposal_batch.selection: expected auto, allocated, remaining or realized")
        if selection == "remaining" and mode not in ("stack", "sequential"):
            raise ValueError("remaining selection requires an ordered stack")
        if selection == "realized" and mode not in ("pool", "unordered"):
            raise ValueError("realized selection requires pool or unordered mode")
        return cls(count, mode, dict(references), threshold, prefetch, selection,
                   dispatch_count=dispatch_count)


def ordinary_mutation_mode(mutator):
    """Interpret the ordinary trajectory route for preflight and execution."""
    mode = mutator.get("trajectory_mode", "auto")
    if mode not in ("auto", "legacy"):
        raise ValueError("mutator.trajectory_mode: expected auto or legacy")
    if mode == "legacy" and mutator.get("proposal_batch") is not None:
        raise ValueError("mutator.trajectory_mode=legacy cannot be combined with proposal_batch")
    return mode


def requested_proposal_buffer_size():
    value = os.environ.get("ASTROLABE_PROPOSAL_BUFFER_SIZE", "").strip()
    if not value:
        return None
    try:
        capacity = int(value)
    except ValueError:
        capacity = 0
    if capacity < 1:
        raise ValueError("ASTROLABE_PROPOSAL_BUFFER_SIZE must be a positive integer")
    return capacity


def trajectory_buffer_capacity(cfg, batch):
    """Return only scheduling capacity; the native batch policy is read-only."""
    capacity = requested_proposal_buffer_size()
    if capacity is None:
        return None
    if batch is None:
        if capacity == 1:
            return None
        raise ValueError("ASTROLABE_PROPOSAL_BUFFER_SIZE cannot buffer a serial trajectory "
                         "without changing its RNG; select an explicit proposal_batch policy")
    if cfg.get("search") is not None or cfg.get("proposal_only") or batch.prefetch:
        raise ValueError("ASTROLABE_PROPOSAL_BUFFER_SIZE supports synchronous scored trajectories "
                         "only, not branch search, proposal-only or cross-batch prefetch")
    if capacity < batch.count:
        raise ValueError(f"ASTROLABE_PROPOSAL_BUFFER_SIZE={capacity} cannot hold an indivisible "
                         f"proposal_batch.count={batch.count}; will not split or redraw the batch")
    return capacity


def validate_proposal_batch(cfg, stages, terms, evaluator_terms, *,
                            effective_mutators=None, effective_evaluators=None):
    mutator = cfg.get("mutator") or {}
    ordinary_mutation_mode(mutator)
    raw = mutator.get("proposal_batch")
    batch = None if raw is None else ProposalBatchConfig.parse(raw)
    capacity = trajectory_buffer_capacity(cfg, batch)
    dedup = SequenceDedupPolicy.from_mutator(mutator)
    for alias, options in (effective_mutators or {}).items():
        mutator_sequence_visibility(options, alias=alias)
        if dedup.enabled:
            kind = mutator_implementation(options)
            if kind == "rfd4":
                raise ValueError("mutator.deduplicate_proposals cannot discard joint RFD4 proposals")
            if kind == "nemo":
                raise ValueError(
                    f"mutator.deduplicate_proposals cannot use NeMO ({alias!r}): "
                    "its worker restores a private RNG stream and cannot accept a per-attempt seed"
                )
            if kind == "dplm":
                raise ValueError(
                    f"mutator.deduplicate_proposals cannot use DPLM ({alias!r}): "
                    "ordinary cached samples are not bound to the resample seed"
                )
            if kind == "dynamicmpnn":
                from astrolabe.mutators.wrappers.dynamicmpnn_multichain import FACTORY
                if options.get("backend_factory") not in (FACTORY, FACTORY.replace(":", ".")):
                    raise ValueError(
                        f"mutator.deduplicate_proposals requires the seed-aware built-in "
                        f"DynamicMPNN multichain backend for {alias!r}"
                    )
    validate_stack_pre_update_entropy(cfg, stages, effective_mutators or terms)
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
        if selected and (len(aliases) != 1 or effective.get("transition_consistency_gate")):
            raise ValueError(f"stages.{stage}: {selected[0]} requires an exclusive stage without probability blending")
        for alias in aliases:
            term = (effective_mutators or {}).get(alias) or terms.get(alias) or {}
            if term.get("multistate") not in ("far_apart", "tied"):
                continue
            marked = effective.get("oligo") or []
            states = [oligo.removeprefix("-") for oligo in marked if not oligo.startswith("~")]
            betas = term.get("state_betas")
            validate_mpnn_state_contract(states, betas)
            negative = {oligo[1:] for oligo in marked if oligo.startswith("-")}
            if betas is not None and any((float(betas[state]) < 0) != (state in negative) for state in states):
                raise ValueError(f"stages.{stage}: MPNN far_apart state_betas signs must match '-' negative-design markers")
    if raw is None:
        for alias, term in (effective_mutators or {}).items():
            if mutator_implementation(term) == "vdm_pair" and (term.get("parameters") or {}).get("sample_bank"):
                raise ValueError(f"{alias!r} needs mutator.proposal_batch for vdM sample_bank")
            if _uses_placed_residues(term):
                raise ValueError(f"{alias!r} requires a stack to consume an upstream placement")
        return
    if batch.prefetch and cfg.get("proposal_only"):
        raise ValueError("mutator.proposal_batch.prefetch: requires an ordinary Trial with an Evaluator")
    if batch.dispatch_count > 1 and cfg.get("proposal_only"):
        raise ValueError("mutator.proposal_batch.dispatch_count > 1 requires an ordinary Trial with an Evaluator")
    search = cfg.get("search")
    if search is not None:
        algorithm = search.get("algorithm") if isinstance(search, Mapping) else None
        if algorithm not in {"beam", "feynman_kac", "mcts"}:
            raise ValueError(
                "mutator.proposal_batch: explicit search requires beam, feynman_kac or mcts"
            )
        if batch.prefetch or batch.dispatch_count != 1:
            raise ValueError(
                "Branch search owns candidate prefetch/dispatch: use search.proposal_batch_size "
                "and search.execution.in_flight; proposal_batch.prefetch must be false "
                "and dispatch_count must be 1"
            )
        if batch.count > 1 and search.get("resume", False):
            raise ValueError(
                "mutator.proposal_batch.count > 1 cannot resume a configured branching search"
            )
        if batch.count > 1:
            execution = search.get("execution", {})
            if not isinstance(execution, Mapping):
                raise ValueError("search.execution must be a mapping")
            if execution.get("async_mutator", False) or execution.get("reuse_durable_closures", False):
                raise ValueError(
                    "mutator.proposal_batch.count > 1 requires synchronous proposal "
                    "production without durable closure reuse; isolated Evaluator/Score workers are supported"
                )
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
        if capacity is not None:
            aliases = effective.get("mutators") or []
            aliases = [aliases] if isinstance(aliases, str) else aliases
            term = (effective_mutators or terms).get(aliases[0], {}) if len(aliases) == 1 else {}
            if (batch.mode != "unordered" or len(aliases) != 1
                    or mutator_implementation(terms.get(aliases[0]) or {}) != "mcmc"
                    or term.get("mode", "substitution") != "substitution"):
                raise ValueError("Bounded trajectory supply requires one unordered MCMC substitution producer")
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
    from astrolabe.evaluators.aggregation import evaluator_aliases

    if stage.get("transition_consistency_gate"):
        raise ValueError("mutator.proposal_batch: stack pre-update, state diagnostics and transition gates are not supported")
    aliases = stage.get("mutators") or []
    aliases = [aliases] if isinstance(aliases, str) else aliases
    kinds = [mutator_implementation(terms.get(alias) or {}) for alias in aliases if isinstance(alias, str)]
    if batch.selection in {"remaining", "realized"} and len(aliases) > 1 and stage.get("mutator_weights") is not None:
        raise ValueError(f"{batch.selection} does not accept per-alias mutation quotas")
    selected_evaluators = evaluator_aliases(stage.get("evaluator"))
    evaluator_alias = selected_evaluators[0] if len(selected_evaluators) == 1 else None
    evaluator = evaluator_terms.get(evaluator_alias) or {}
    evaluator_kind = str(evaluator.get("_type", "")).strip().lower()
    if batch.dispatch_count > 1 and any(
        str((evaluator_terms.get(member) or {}).get("_type", "")).strip().lower()
        not in {"sequence", "generated_structure", "dummy"} for member in selected_evaluators
    ):
        raise ValueError("mutator.proposal_batch.dispatch_count > 1 requires evaluator: [], "
                         "generated_structure or dummy in every stage")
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
            ligand_window = (kind == "vdm_ligand" and batch.mode in ("stack", "sequential")
                             and len(aliases) == 1 and term.get("multi_site") is True
                             and batch.dispatch_count == 1)
            if not ligand_window and (kind not in {"mcmc", "xmix"} or batch.mode != "unordered"):
                raise ValueError(f"{path}: {alias!r} ({kind}) has no request-local refill in this mode; use unordered mcmc/xmix or an exclusive multi-site vdM stack with dispatch_count=1")
            if kind == "mcmc":
                default_mode = (mutator.get("MCMC") or {}).get("mode", "substitution")
                if term.get("mode", default_mode) != "substitution":
                    raise ValueError(f"{path}: {alias!r} requires MCMC mode: substitution")
            if term.get("position_selector") is None and legacy_selectors is None:
                legacy_selectors = legacy_mutator_selectors(mutator.get("selector_expression"), aliases)
            spec, _ = mutator_position_selector(alias, kind, term, legacy_selectors)
            if ligand_window:
                from astrolabe.selectors.utils import is_parent_bound_selector
                if not is_parent_bound_selector(spec, default_identity="chain", mutation=True):
                    raise ValueError(f"{path}: ligand vdM requires a parent-bound Selector")
            elif not is_sequence_proposal_selector(spec):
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
        sequence_only = kind == "rfd4" and (term.get("generation") or {}).get("output_kind") == "sequence_only"
        if sequence_only and evaluator_kind == "generated_structure":
            raise ValueError("sequence_only RFD4 cannot supply generated_structure")
        if kind == "rfd4" and len(aliases) != 1:
            raise ValueError("RFD4 is an exclusive native generator; it cannot mix with other Mutators in a stage")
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
        if kind in STRUCTURE_PROPOSAL_TYPES and not sequence_only and batch.mode in ("stack", "sequential"):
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


BUILTIN_ADAPTER_PROTECTED_CONFIG_KEYS = frozenset({
    "task_config",
    "binder_chains",
    "target_chains",
    "extra_residue_params",
    "covalent_ccd",
    "molfile_to_params",
})

_VDM_LIGAND_RESOLVABLE_FIELDS = (
    "interaction_validation",
    "multi_site",
    "database_path",
    "cg_atommap",
    "repo_path",
    "compiled_catalog",
    "unified_catalog",
    "pl_catalog",
    "compiled_pl_catalog",
    "pl_query_groups",
    "goal_context",
)


def _has_interpolation(value) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, Mapping):
        return any(_has_interpolation(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_interpolation(v) for v in value)
    return False


def _locate_vdm_ligand_alias(term, raw_root):
    mutator = raw_root.get("mutator")
    if not isinstance(mutator, Mapping):
        return None
    mut_terms = mutator.get("mutator_terms")
    if not isinstance(mut_terms, Mapping):
        return None
    for candidate_alias, candidate in mut_terms.items():
        if candidate is term:
            return str(candidate_alias)
    term_dict = dict(term)
    for candidate_alias, candidate in mut_terms.items():
        if isinstance(candidate, Mapping) and dict(candidate) == term_dict:
            return str(candidate_alias)
    partial_matches = [
        str(candidate_alias)
        for candidate_alias, candidate in mut_terms.items()
        if isinstance(candidate, Mapping)
        and str(candidate.get("_type", "")).strip().lower() == "vdm_ligand"
        and all(k in term and term[k] == v for k, v in candidate.items())
    ]
    if len(partial_matches) == 1:
        return partial_matches[0]
    return None


def resolve_vdm_ligand_term(term, root_cfg=None, *, alias=None):
    """Resolve OmegaConf interpolations on a vdm_ligand term in place without touching unrelated keys."""
    if not isinstance(term, Mapping) or root_cfg is None:
        return term
    fields_to_resolve = [
        field for field in _VDM_LIGAND_RESOLVABLE_FIELDS
        if field in term and term[field] is not None and _has_interpolation(term[field])
    ]
    if not fields_to_resolve:
        return term
    from omegaconf import DictConfig, OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    raw_root = OmegaConf.to_container(root_cfg, resolve=False) if OmegaConf.is_config(root_cfg) else root_cfg
    if not isinstance(raw_root, Mapping):
        return term
    base = OmegaConf.create(raw_root)
    resolved = dict(term)
    target_alias = str(alias) if alias is not None else _locate_vdm_ligand_alias(term, raw_root)

    target_node = None
    try:
        mutator_node = base.get("mutator")
        if isinstance(mutator_node, DictConfig):
            terms_node = mutator_node.get("mutator_terms")
            if isinstance(terms_node, DictConfig) and target_alias is not None and target_alias in terms_node:
                candidate = terms_node.get(target_alias)
                if isinstance(candidate, DictConfig):
                    target_node = candidate
    except OmegaConfBaseException:
        target_node = None
    if target_node is None:
        if not isinstance(raw_root.get("mutator"), Mapping):
            base["mutator"] = {}
        if not isinstance(raw_root.get("mutator", {}).get("mutator_terms") if isinstance(raw_root.get("mutator"), Mapping) else None, Mapping):
            base["mutator"]["mutator_terms"] = {}
        probe_alias = target_alias or "_vdm_probe"
        base["mutator"]["mutator_terms"][probe_alias] = resolved
        target_node = base["mutator"]["mutator_terms"][probe_alias]

    raw_target = OmegaConf.to_container(target_node, resolve=False)
    for field in fields_to_resolve:
        try:
            if not isinstance(raw_target, Mapping) or raw_target.get(field) != resolved[field]:
                target_node[field] = resolved[field]
            value = target_node[field]
            resolved[field] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
        except OmegaConfBaseException:
            pass
    return resolved


def effective_vdm_ligand_interaction_validation(term):
    """Resolve effective interaction_validation matching vdm_design.DesignEngine precedence."""
    if not isinstance(term, Mapping):
        return {"mode": "fast_physical", "config": {}}
    validation = term.get("interaction_validation")
    if validation is not None:
        return validation

    required_index = bool(os.environ.get("VDM_DESIGN_ASSET_ROOT"))
    database = term.get("database_path")
    atommap = term.get("cg_atommap")
    repo = term.get("repo_path")
    if (
        isinstance(database, (str, os.PathLike))
        and isinstance(atommap, (str, os.PathLike))
        and isinstance(repo, (str, os.PathLike))
    ):
        db_str, map_str, repo_str = os.fspath(database), os.fspath(atommap), os.fspath(repo)
        if (
            db_str and map_str and repo_str
            and "${" not in db_str and "${" not in map_str and "${" not in repo_str
        ):
            db_path = Path(db_str).expanduser()
            map_path = Path(map_str).expanduser()
            if db_path.is_dir() and map_path.is_file():
                try:
                    from astrolabe.mutators.vdm_ligand_assets import configured_index
                except ImportError:
                    index = None
                else:
                    try:
                        index, _ = configured_index(term)
                    except (OSError, ValueError) as exc:
                        if required_index:
                            raise ValueError(f"VDM_DESIGN_ASSET_ROOT: {exc}") from exc
                        index = None
                if isinstance(index, Mapping) and index.get("interaction_validation") is not None:
                    return index["interaction_validation"]

    env_path = os.environ.get("VDM_DESIGN_INTERACTION_VALIDATION")
    if env_path:
        try:
            loaded = json.loads(Path(env_path).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"VDM_DESIGN_INTERACTION_VALIDATION: {exc}") from exc
        if loaded is not None:
            return loaded

    return {"mode": "fast_physical", "config": {}}


def vdm_ligand_uses_external_validation(term) -> bool:
    """Return True when a vdm_ligand term selects an external (non-fast_physical) observer."""
    if not isinstance(term, Mapping):
        return False
    validation = effective_vdm_ligand_interaction_validation(term)
    if not isinstance(validation, Mapping):
        return False
    mode = validation.get("mode")
    if mode is None:
        return bool(validation.get("command"))
    return str(mode).strip().lower() == "external"


def vdm_ligand_uses_builtin_native_adapter(term) -> bool:
    """Return True when a vdm_ligand term uses Astrolabe's host NativeValidationAdapter."""
    if not isinstance(term, Mapping):
        return False
    validation = effective_vdm_ligand_interaction_validation(term)
    if not isinstance(validation, Mapping):
        return False
    return (
        str(validation.get("mode") or "").strip().lower() == "external"
        and validation.get("command") is None
    )

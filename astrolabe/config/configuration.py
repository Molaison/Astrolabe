"""Explicit search algorithms and fixed, lazy scientific dispatch.

``search.algorithm`` is the only public search selector. Domain-specific beam
variants retain their existing scientific adapters.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping


class SearchAlgorithm(str, Enum):
    """Scientific algorithms, including explicitly named beam variants."""

    SEQUENTIAL = "sequential"
    BEAM = "beam"
    PROTEIN_BEAM = "protein_beam"
    RNA_BEAM = "rna_beam"
    FEYNMAN_KAC = "feynman_kac"
    MCTS = "mcts"


# Ordered for compatibility with serialized protein Beam worker settings.
BEAM_CONTROL_FIELDS = ("width", "proposals_per_parent", "max_evaluations", "proposal_batch_size")

BeamSelection = Literal["score", "min_hamming_niching", "cluster_top1"]


@dataclass(frozen=True)
class BeamOptions:
    """Search decisions, independent of native call and mutation budgets."""

    selection_rule: BeamSelection = "score"
    min_beam_hamming: int = 0
    elitist_archive_size: int | None = None
    max_stagnant_generations: int | None = None
    stagnation_min_delta: float = 0.0
    stagnation_anneal_after: int | None = None
    stagnation_ancestor_rescue: bool = False

    @classmethod
    def from_mapping(cls, search):
        return cls(**{name: search[name] for name in BEAM_OPTION_FIELDS if name in search})

    def __post_init__(self):
        if self.selection_rule not in ("score", "min_hamming_niching", "cluster_top1"):
            raise ValueError("search.selection_rule must be score, min_hamming_niching or cluster_top1")
        if type(self.min_beam_hamming) is not int or self.min_beam_hamming < 0:
            raise ValueError("search.min_beam_hamming must be a non-negative integer")
        for name in ("elitist_archive_size", "max_stagnant_generations", "stagnation_anneal_after"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"search.{name} must be null or a positive integer")
        delta = self.stagnation_min_delta
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta < 0:
            raise ValueError("search.stagnation_min_delta must be finite and non-negative")
        if type(self.stagnation_ancestor_rescue) is not bool:
            raise ValueError("search.stagnation_ancestor_rescue must be boolean")


BEAM_OPTION_FIELDS = tuple(item.name for item in fields(BeamOptions))


def beam_control_values(search, *, historical=None, historical_path=None):
    """Resolve explicit Beam controls without assigning protocol or execution defaults.

    Historical-only values stay in their original representation for the native
    adapter. Public fields are positive integers; neither spelling silently wins
    a conflict. Reading settings does not construct a policy or consume RNG.
    """
    values = {}
    for name in BEAM_CONTROL_FIELDS:
        if historical is not None and name in historical:
            values[name] = historical[name]
        if name in search.keys():
            value = search[name]
            if type(value) is not int or value < 1:
                raise ValueError(f"search.{name} must be a positive integer")
            if name in values and (type(values[name]) is not int or values[name] != value):
                raise ValueError(
                    f"Remove conflicting search.{name} and {historical_path}.{name}; "
                    f"keep the intended value in search.{name}"
                )
            values[name] = value
    return values


def native_beam_limits(*, width, proposals_per_parent, max_evaluations, proposal_batch_size):
    """Project protein/RNA's historical 10x draw cap, not generic Beam's steps fallback."""
    return dict(width=width, proposals_per_parent=proposals_per_parent,
                max_evaluations=max_evaluations, proposal_batch_size=proposal_batch_size,
                proposal_cap=10 * max_evaluations)


# Migration guard only: never use this set to infer an execution factory.
_LEGACY_RNA_MEASUREMENTS = frozenset({"confidence", "bivalent_geometry"})
_PROTEIN_BEAM_EXECUTION_KEYS = frozenset({
    *BEAM_OPTION_FIELDS,
    "af3_call_budget",
    "case_input",
    "gates",
    "holes_ranking",
    "initial_state",
    "initial_state_audit",
    "max_evaluations",
    "max_generations",
    "max_total_mutations",
    "pipeline_proposals",
    "proposal_batch_size",
    "proposals_per_parent",
    "root_calibration",
    "root_parity_reference",
    "selection",
    "service",
    "width",
})
_MISSING = object()
_COMMON_NATIVE_SEARCH_KEYS = frozenset({
    "algorithm", "width", "proposals_per_parent", "max_evaluations",
    "max_generations", "proposal_cap", "measurement", "resume",
    "summary_format", "proposal_batch_size", "execution",
    "prediction_rng", "prediction_artifact", "retain_pde_matrix",
})


def load_composed_config(path: str | Path) -> Any:
    """Load a standalone or Hydra-composed task configuration.

    Standalone files overlay ``config/base.yaml``. Files with a ``defaults``
    list compose from their own directory, with packaged repository configs on
    the Hydra search path. This is the shared loader used by configuration
    owners and model services; it does not select an execution algorithm.
    """

    from omegaconf import OmegaConf, open_dict

    from astrolabe import config_dir
    from astrolabe.config.config_merge import merge_configs
    from astrolabe.config.hydra_compose import _compose_hydra_config

    config_path = Path(path).expanduser().resolve()
    repository_config = Path(config_dir()).expanduser().resolve()
    standalone = OmegaConf.load(config_path)
    if "defaults" in standalone:
        searchpath = json.dumps([repository_config.as_uri()])
        return _compose_hydra_config(
            config_dir=config_path.parent,
            config_name=config_path.stem,
            overrides=["env=env", f"hydra.searchpath={searchpath}"],
        )

    base = _compose_hydra_config(
        config_dir=repository_config,
        config_name="base",
        overrides=["env=env"],
    )
    with open_dict(base):
        return merge_configs(base, standalone)


def selected_search_target(cfg: Any) -> SearchAlgorithm | None:
    """Read the algorithm, rejecting retired selectors with a migration recipe.

    Omitted/null search retains the ordinary sequential trajectory. Old configs
    must be edited explicitly; accepting owner here would keep a second public
    selector and hide the migration from printed/saved configs.
    """

    if cfg is None or not hasattr(cfg, "get"):
        return None
    if "search" not in cfg:
        if "search" in cfg.keys():
            raise ValueError(
                "search is mandatory but missing; configure search.algorithm "
                "or explicitly use search: null for the default trajectory"
            )
        return None
    search = cfg.get("search")
    if search is None:
        return None
    if not isinstance(search, Mapping):
        raise TypeError("search configuration must be a mapping")
    if not search:
        raise ValueError("search configuration must select search.algorithm")
    if "owner" in search.keys():
        owner = search.get("owner") if "owner" in search else None
        replacement = {
            "native_refinement": "beam",
            "isolated_native": "protein_beam",
            "archived_refinement": "rna_beam",
        }.get(owner) if isinstance(owner, str) else None
        if (replacement is not None and "algorithm" in search
                and search.get("algorithm") == "branching"):
            raise ValueError(
                "search.owner is retired. Migrate this config explicitly: set "
                f"search.algorithm='{replacement}' and remove search.owner; "
                "keep all other scientific/execution fields unchanged. "
                "See docs/developer_guide.md#search-algorithms."
            )
        raise ValueError(
            "search.owner is retired and cannot be combined with another "
            "algorithm. Remove it and explicitly select search.algorithm: "
            "sequential, beam, protein_beam or rna_beam. Legacy branching "
            "migration: native_refinement -> beam; isolated_native -> "
            "protein_beam; archived_refinement -> rna_beam."
        )
    algorithm = _required_selection_text(search, "algorithm")
    try:
        return SearchAlgorithm(algorithm)
    except ValueError:
        raise ValueError(
            f"search.algorithm={algorithm!r} is unknown. Choose one of: "
            + ", ".join(item.value for item in SearchAlgorithm)
            + ". Legacy 'branching' requires an explicit migration; "
            "see docs/developer_guide.md#search-algorithms."
        ) from None


def _required_selection_text(search: Mapping, key: str) -> str:
    if key in search.keys() and key not in search:
        raise ValueError(f"search.{key} is mandatory but missing")
    value = search.get(key, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"search.{key} is required")
    if not isinstance(value, str):
        raise TypeError(f"search.{key} must be a string")
    value = value.strip()
    if not value or value == "???" or "${" in value:
        raise ValueError(f"search.{key} must be explicitly configured")
    return value


def _mapping_field(cfg: Any, key: str) -> Mapping | None:
    value = cfg.get(key) if cfg is not None and hasattr(cfg, "get") else None
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value


def _has_protein_beam_execution(cfg: Any) -> bool:
    protein_beam = _mapping_field(cfg, "protein_beam")
    return protein_beam is not None and bool(
        _PROTEIN_BEAM_EXECUTION_KEYS.intersection(protein_beam)
    )


def selects_proposal_only(cfg: Any) -> bool:
    """Select the pipeline's bounded proposal route from effective config."""
    return bool(cfg.get("proposal_only", False))


def selects_repeat_design(cfg: Any) -> bool:
    """Select a typed stage, independently of the search algorithm."""
    stages = cfg.get("stages")
    if not isinstance(stages, Mapping):
        return False
    for name, stage in stages.items():
        if not isinstance(stage, Mapping) or "trial" not in stage:
            continue
        trial = stage["trial"]
        if (name != "default" or not isinstance(trial, Mapping)
                or trial.get("type") != "repeat_design"):
            raise ValueError("Only stages.default.trial.type='repeat_design' is supported")
        if len(stages) != 1:
            raise ValueError("repeat_design requires one default stage")
        return True
    return False


def proposal_mutator_cycle(cfg: Any) -> tuple[str, ...]:
    """Resolve the optional per-parent slot schedule, never a mutation stack."""
    search = cfg.get("search") or {}
    cycle = search.get("proposal_mutator_cycle")
    if cycle is None:
        return ()
    field = "search.proposal_mutator_cycle"
    if (search.get("algorithm") != "beam" or selects_repeat_design(cfg)
            or (search.get("execution") or {}).get("mode", "serial") != "serial"):
        raise ValueError(f"{field} requires serial configured beam refinement")
    if (isinstance(cycle, str) or not isinstance(cycle, Sequence) or not cycle
            or any(not isinstance(alias, str) or not alias.strip() for alias in cycle)):
        raise ValueError(f"{field} must be a nonempty list of Mutator aliases")
    stage = (cfg.get("stages") or {}).get("default") or {}
    if set(cycle) != set(stage.get("mutators") or ()):
        raise ValueError(f"{field} must cover exactly the aliases in stages.default.mutators")
    mutator = cfg.get("mutator") or {}
    if (stage.get("mutator_weights") is not None or mutator.get("proposal_batch") is not None
            or mutator.get("stack_pre_update")):
        raise ValueError(f"{field} cannot use mutator_weights, proposal_batch or stack_pre_update")
    return tuple(cycle)


def validate_execution_selection(cfg: Any) -> SearchAlgorithm | None:
    """Validate trajectory/search routing before planning or model execution."""

    from astrolabe.config.mutator_config import SequenceDedupPolicy
    from astrolabe.design.decision_policy import validate_rejection_penalty

    validate_rejection_penalty(cfg)
    beam_search = _mapping_field(cfg, "beam_search")
    if beam_search and cfg.get("search") is not None:
        raise ValueError("Legacy beam_search cannot be combined with explicit search.algorithm")
    algorithm = selected_search_target(cfg)
    dedup = SequenceDedupPolicy.from_mutator(cfg.get("mutator"))
    if dedup.enabled and (
        algorithm not in (None, SearchAlgorithm.SEQUENTIAL)
        or selects_repeat_design(cfg) or selects_proposal_only(cfg)
    ):
        raise ValueError("mutator.deduplicate_proposals requires an ordinary sequential trajectory")
    if dedup.enabled and cfg.get("recovery") is not None and cfg["recovery"].get("owner") != "trajectory":
        raise ValueError("mutator.deduplicate_proposals requires recovery.owner: trajectory for durable runs")
    if (cfg.get("recovery") or {}).get("retry_failed_attempt") is not None:
        from astrolabe.design.trajectory_recovery import ordinary_retry_approval

        ordinary_retry_approval(cfg)
    proposal_mutator_cycle(cfg)
    if selects_repeat_design(cfg) and (
        algorithm not in (SearchAlgorithm.SEQUENTIAL, SearchAlgorithm.BEAM)
        or selects_proposal_only(cfg)
    ):
        raise ValueError("repeat_design requires explicit sequential or beam search and a scored Trial")
    if selects_proposal_only(cfg) and (
        algorithm is not None or cfg.get("recovery") is not None
    ):
        raise ValueError(
            "proposal_only=true (--proposal-only) requires a run without search "
            "or recovery. Set proposal_only=false or remove search and recovery."
        )
    if algorithm is not None:
        if (
            algorithm != SearchAlgorithm.PROTEIN_BEAM
            and _has_protein_beam_execution(cfg)
        ):
            raise ValueError(
                "protein_beam execution settings conflict with selected "
                f"algorithm {algorithm.value!r}; use search.algorithm='protein_beam'"
            )
        search = cfg.get("search")
        if algorithm in (SearchAlgorithm.BEAM, SearchAlgorithm.PROTEIN_BEAM, SearchAlgorithm.RNA_BEAM):
            BeamOptions.from_mapping(search)
        if algorithm in (SearchAlgorithm.FEYNMAN_KAC, SearchAlgorithm.MCTS):
            extras = {
                SearchAlgorithm.FEYNMAN_KAC: {"inverse_temperature", "resampling"},
                SearchAlgorithm.MCTS: {"selection_rule", "exploration_constant"},
            }[algorithm]
            unknown = set(search) - _COMMON_NATIVE_SEARCH_KEYS - extras
            if unknown:
                raise ValueError(
                    f"search.algorithm='{algorithm.value}' does not accept fields "
                    f"{sorted(unknown)!r}"
                )
            for name in ("width", "proposals_per_parent", "max_evaluations", "proposal_cap"):
                value = search.get(name)
                if value is not None and (type(value) is not int or value < 1):
                    raise ValueError(f"search.{name} must be a positive integer")
            generations = search.get("max_generations")
            if generations is not None and (type(generations) is not int or generations < 0):
                raise ValueError("search.max_generations must be null or a non-negative integer")
            if algorithm == SearchAlgorithm.FEYNMAN_KAC:
                temperature = search.get("inverse_temperature", 1.0)
                if (type(temperature) not in (int, float)
                        or not math.isfinite(float(temperature))
                        or temperature <= 0.0):
                    raise ValueError("search.inverse_temperature must be positive and finite")
                if search.get("resampling", "systematic") != "systematic":
                    raise ValueError("search.resampling must be 'systematic'")
            else:
                exploration = search.get("exploration_constant", 1.4142135623730951)
                if search.get("selection_rule", "uct") != "uct":
                    raise ValueError("search.selection_rule must be 'uct'")
                if (type(exploration) not in (int, float)
                        or not math.isfinite(float(exploration))
                        or exploration <= 0.0):
                    raise ValueError("search.exploration_constant must be positive and finite")
                execution = search.get("execution", {})
                if not isinstance(execution, Mapping):
                    raise TypeError("search.execution must be a mapping for MCTS")
                if execution.get("mode", "serial") != "serial":
                    raise ValueError("MCTS requires search.execution.mode='serial'")
                if search.get("proposal_batch_size", 1) != 1:
                    raise ValueError("MCTS requires search.proposal_batch_size=1")
                if execution.get("workers", 1) != 1 or execution.get("in_flight", 1) != 1:
                    raise ValueError("MCTS requires one worker and one in-flight evaluation")
                if execution.get("score_queue_size", 0) != 0:
                    raise ValueError("MCTS does not support a separate Score queue")
        if algorithm is not SearchAlgorithm.SEQUENTIAL and cfg.get("use_metropolis_acceptance", False):
            raise ValueError(
                f"search.algorithm='{algorithm.value}' uses its declared "
                "search rule, not Metropolis acceptance. Set "
                "use_metropolis_acceptance=false or select sequential."
            )
        if algorithm == SearchAlgorithm.SEQUENTIAL:
            unknown = set(search) - {"algorithm"}
            if unknown:
                raise ValueError(
                    "search.algorithm='sequential' accepts only algorithm; "
                    f"remove beam-only fields {sorted(unknown)!r}. Configure "
                    "sequential steps/stages/acceptance at their normal locations."
                )
        measurement = search.get("measurement")
        if (
            algorithm in (
                SearchAlgorithm.BEAM,
                SearchAlgorithm.FEYNMAN_KAC,
                SearchAlgorithm.MCTS,
            )
            and isinstance(measurement, str)
            and measurement.strip().lower() in _LEGACY_RNA_MEASUREMENTS
        ):
            raise ValueError(
                "RNA measurement configs must select search.algorithm='rna_beam'; refusing "
                "silent routing to the generic refinement adapter"
            )
        return algorithm

    paper_protocol = _mapping_field(cfg, "paper_protocol")
    engine = None if paper_protocol is None else paper_protocol.get("engine")
    normalized_engine = (
        str(engine).strip().lower() if engine is not None else None
    )
    if normalized_engine not in {None, "trajectory"}:
        raise ValueError(
            f"paper_protocol.engine={engine!r} is deprecated; explicit "
            "search.algorithm is required"
        )

    if beam_search:
        raise ValueError(
            "Legacy beam_search configuration has no execution route; "
            "migrate it to an explicit search.algorithm"
        )

    if _has_protein_beam_execution(cfg):
        raise ValueError(
            "Protein-beam execution settings require explicit "
            "search.algorithm='protein_beam'"
        )
    return None


def dispatch_selected_search(cfg: Any, repeat: Any) -> bool:
    """Dispatch fixed imports at the call site; never mutate a factory registry."""

    algorithm = validate_execution_selection(cfg)
    if selects_repeat_design(cfg):
        from astrolabe.design.configured_repeat_design import run_configured_repeat_design

        result = run_configured_repeat_design(cfg, repeat)
        print(json.dumps(result, allow_nan=False))
        return True
    if algorithm is None or algorithm == SearchAlgorithm.SEQUENTIAL:
        return False
    search = cfg.get("search")
    summary_format = search.get("summary_format")
    if summary_format is not None:
        summary_format = str(summary_format).strip().lower()
        if summary_format != "json":
            raise ValueError(
                "search.summary_format must be null or 'json', "
                f"got {search.get('summary_format')!r}"
            )
    if algorithm in (SearchAlgorithm.BEAM, SearchAlgorithm.FEYNMAN_KAC, SearchAlgorithm.MCTS):
        from astrolabe.design.configured_refinement import run_configured_refinement as run_search
    elif algorithm is SearchAlgorithm.PROTEIN_BEAM:
        from astrolabe.design.beam.protein_beam import run_configured_branching as run_search
    elif algorithm is SearchAlgorithm.RNA_BEAM:
        from astrolabe.design.beam.rna_beam import run_configured_refinement as run_search
    else:
        raise ValueError(f"Unavailable search algorithm: {algorithm.value}")
    result = run_search(cfg, repeat)
    if summary_format == "json":
        print(json.dumps(result, default=str, allow_nan=False))
    return True


__all__ = [
    "SearchAlgorithm",
    "dispatch_selected_search",
    "load_composed_config",
    "selects_proposal_only",
    "selected_search_target",
    "validate_execution_selection",
]

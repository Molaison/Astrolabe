from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from astrolabe.post_eval_hooks import configured_rosetta_hook
from astrolabe.evaluators.backend_catalog import normalize_initializer_mode
from astrolabe.evaluators.evaluation_metric_reference import parse_score_expression
from astrolabe.config.predocker_config import referenced_predockers


@dataclass(frozen=True)
class RuntimeUsage:
    evaluator_terms: dict[str, dict[str, Any]] = field(default_factory=dict)
    mutator_terms: dict[str, dict[str, Any]] = field(default_factory=dict)
    predocker_terms: dict[str, dict[str, Any]] = field(default_factory=dict)
    loss_terms: dict[str, dict[str, Any]] = field(default_factory=dict)

    implicit_loss_names: frozenset[str] = frozenset()

    @property
    def evaluator_types(self) -> set[str]:
        return _term_types(self.evaluator_terms)

    @property
    def mutator_types(self) -> set[str]:
        return _term_types(self.mutator_terms)

    @property
    def predocker_types(self) -> set[str]:
        return _term_types(self.predocker_terms)

    @property
    def loss_types(self) -> set[str]:
        return _term_types(self.loss_terms)

    @property
    def used_predocker_aliases(self) -> list[str]:
        return list(self.predocker_terms)


def live_pose_consumers(cfg, usage):
    """Consumers requiring an attached Pose, not merely the PyRosetta module."""
    from astrolabe.config.loss_metadata import LIVE_POSE_LOSS_TYPES

    reasons = [f"loss.loss_terms.{alias} ({term['_type']})"
               for alias, term in usage.loss_terms.items() if term.get("_type") in LIVE_POSE_LOSS_TYPES]
    reasons.extend(sorted(usage.implicit_loss_names & LIVE_POSE_LOSS_TYPES))
    per_residue = cfg.get("per_residue_scores") or {}
    if per_residue.get("enabled"):
        from astrolabe.evaluators.per_residue_scores import per_residue_scores_requires_complex_poses
        if per_residue_scores_requires_complex_poses(per_residue):
            reasons.append("per_residue_scores.terms")
    return reasons


def pyrosetta_consumers(cfg, usage):
    """Selected non-Selector users. Do not probe or initialize any provider here."""
    from astrolabe.config.loss_metadata import loss_requires_pyrosetta

    reasons = live_pose_consumers(cfg, usage)
    if cfg.get("enable_pyrosetta", False):
        reasons.append("enable_pyrosetta")
    if (cfg.get("reference_selection") or {}).get("hotspot_gate", {}).get("enabled"):
        reasons.append("reference_selection.hotspot_gate")
    if (cfg.get("search") or {}).get("algorithm") == "protein_beam":
        reasons.append("search.algorithm=protein_beam")
    if configured_rosetta_hook(cfg.get("post_eval_hooks")) is not None:
        reasons.append("post_eval_hooks (Rosetta)")
    for alias, term in usage.evaluator_terms.items():
        kind = str(term.get("_type")).lower()
        if kind == "rosetta_crystal" or (kind == "dummy" and term.get("write_structure")):
            reasons.append(f"evaluator.evaluator_terms.{alias} ({kind})")
    for alias, term in usage.mutator_terms.items():
        kind = str(term.get("_type")).lower()
        needs = kind in {"membranempnn", "motifbreaker"}
        if kind == "rfd4":
            needs = (term.get("feedback") or {}).get("enabled", False)
        if kind == "vdm_ligand":
            from astrolabe.config.mutator_config import (
                resolve_vdm_ligand_term,
                vdm_ligand_uses_builtin_native_adapter,
            )
            needs = vdm_ligand_uses_builtin_native_adapter(resolve_vdm_ligand_term(term, cfg, alias=alias))
        if kind in {"proton_pottsmpnn", "proton-pottsmpnn", "vdm_proton"}:
            proton_defaults = (cfg.get("mutator") or {}).get("ProtonPottsMPNN") or {}
            flags = ("preserve_disulfides", "protect_gly_pro")
            network = term.get("network_proposal", proton_defaults.get("network_proposal")) or {}
            needs = any(term.get(flag, proton_defaults.get(flag)) for flag in flags) or network.get("enabled")
        if needs:
            reasons.append(f"mutator.mutator_terms.{alias} ({kind})")
    reasons.extend(f"loss.loss_terms.{alias} ({term['_type']})"
                   for alias, term in usage.loss_terms.items() if loss_requires_pyrosetta(term.get("_type"), term))
    reasons.extend(name for name in sorted(usage.implicit_loss_names) if loss_requires_pyrosetta(name, {}))
    return list(dict.fromkeys(reasons))


def analyze_runtime_usage(task_cfg: Any) -> RuntimeUsage:
    if not isinstance(task_cfg, Mapping):
        return RuntimeUsage()

    from astrolabe.config.run_config_lifecycle import prepare_effective_config
    task_cfg = prepare_effective_config(task_cfg, to_container=True)
    evaluator_terms = _terms(task_cfg, "evaluator", "evaluator_terms")
    mutator_terms = selected_mutator_terms(task_cfg)
    predocker_terms = _terms(task_cfg, "predocker", "predocker_terms")
    predocker_config = task_cfg.get("predocker")
    if isinstance(predocker_config, Mapping):
        enabled = predocker_config.get("enabled_aliases")
        if isinstance(enabled, (list, tuple)):
            predocker_terms = _select_terms(predocker_terms, enabled)

    evaluator_aliases = _used_evaluator_aliases(task_cfg)
    section = task_cfg.get("evaluator") or {}
    enabled = section.get("enabled_aliases") if isinstance(section, Mapping) else None
    if not evaluator_aliases and not task_cfg.get("stages") and isinstance(enabled, (list, tuple)):
        evaluator_aliases = enabled
    if evaluator_aliases or task_cfg.get("stages"):
        evaluator_terms = _select_terms(evaluator_terms, evaluator_aliases)
    _check_enabled_aliases("evaluator", evaluator_terms, enabled)

    used_predocker_aliases = referenced_predockers(conf.get("predocker") for conf in mutator_terms.values())
    for alias in used_predocker_aliases:
        if alias not in predocker_terms:
            raise ValueError(f"Selected mutator requires missing or disabled predocker {alias!r}")
    predocker_terms = _select_terms(predocker_terms, used_predocker_aliases)
    loss_terms, implicit_losses = selected_losses(task_cfg)

    return RuntimeUsage(
        evaluator_terms=evaluator_terms,
        mutator_terms=mutator_terms,
        predocker_terms=predocker_terms,
        loss_terms=loss_terms,
        implicit_loss_names=implicit_losses,
    )


def _check_enabled_aliases(family, terms, enabled):
    if isinstance(enabled, (list, tuple)):
        for alias in terms.keys() - set(enabled):
            raise ValueError(f"{family}.enabled_aliases disables selected alias {alias!r}")


def selected_mutator_aliases(task_cfg):
    aliases = _used_mutator_aliases(task_cfg)
    section = task_cfg.get("mutator") or {}
    enabled = section.get("enabled_aliases") if isinstance(section, Mapping) else None
    if not aliases and isinstance(enabled, (list, tuple)):
        return list(enabled)
    if aliases or task_cfg.get("stages"):
        return aliases
    return list(_terms(task_cfg, "mutator", "mutator_terms"))


def selected_mutator_terms(task_cfg):
    from astrolabe.config.mutator_config import effective_mutator_fields

    terms = _select_terms(_terms(task_cfg, "mutator", "mutator_terms"), selected_mutator_aliases(task_cfg))
    section = task_cfg.get("mutator") or {}
    enabled = section.get("enabled_aliases") if isinstance(section, Mapping) else None
    _check_enabled_aliases("mutator", terms, enabled)
    return {alias: {**term, **effective_mutator_fields(term)} for alias, term in terms.items()}


def _active_loss_terms(stages, terms):
    selected = set()
    for stage in (stages or {"default": {}}).values():
        if isinstance(stage, Mapping):
            active = stage.get("active_loss_terms")
            selected.update(terms if active is None else set(active) & terms.keys())
    return {name: term for name, term in terms.items() if name in selected}


def selected_explicit_losses(task_cfg):
    terms = _terms(task_cfg, "loss", "loss_terms")
    stages = task_cfg.get("stages") or {}
    return _active_loss_terms(stages, terms) if isinstance(stages, Mapping) else terms


def selected_losses(task_cfg):
    from astrolabe.evaluators.evaluation_metric_reference import score_expression_names
    from astrolabe.config.loss_metadata import loss_index

    terms = _terms(task_cfg, "loss", "loss_terms")
    loss = task_cfg.get("loss") or {}
    expressions = loss.get("expression_terms") or {}
    stages = task_cfg.get("stages") or {}
    if not isinstance(stages, Mapping):
        return terms, frozenset()
    default = stages.get("default") or {}
    implicit = set()
    for stage in (stage for stage in (stages or {"default": {}}).values()
                  if isinstance(stage, Mapping)):
        active = stage.get("active_loss_terms")
        if isinstance(active, (list, tuple)):
            implicit.update(set(active) - terms.keys() - expressions.keys())
        pending = [
            stage.get(field) if stage.get(field) is not None else default.get(field)
            for field in ("weighted_score_expression", "acceptance_threshold",
                          "acceptance_gate", "early_stopping", "prefix_early_stopping")
        ]
        pending.append(stage.get("_entrance"))
        visited = set()
        while pending:
            expression = pending.pop()
            if not isinstance(expression, str) or not expression or "${" in expression:
                continue
            parsed = parse_score_expression(expression)
            for name in (score_expression_names(parsed, set(terms) | set(expressions) | loss_index().keys())
                         | parsed.loss_attributes | parsed.best_direct_terms):
                if name in expressions and name not in visited:
                    visited.add(name)
                    pending.append(expressions[name])
                elif name not in terms and name not in expressions and (active is None or name in active):
                    implicit.add(name)
    return _active_loss_terms(stages, terms), frozenset(implicit)


def _terms(task_cfg: Mapping[str, Any], section: str, terms_key: str) -> dict[str, dict[str, Any]]:
    section_cfg = task_cfg.get(section) or {}
    if not isinstance(section_cfg, Mapping):
        return {}
    raw_terms = section_cfg.get(terms_key) or {}
    if not isinstance(raw_terms, Mapping):
        return {}
    return {
        str(alias): dict(conf)
        for alias, conf in raw_terms.items()
        if str(alias) and isinstance(conf, Mapping)
    }


def _select_terms(
    terms: Mapping[str, dict[str, Any]],
    aliases: list[str],
) -> dict[str, dict[str, Any]]:
    return {
        str(alias): dict(terms[str(alias)])
        for alias in aliases
        if str(alias) in terms
    }


def _term_types(terms: Mapping[str, Mapping[str, Any]]) -> set[str]:
    return {
        term_type
        for conf in terms.values()
        for term_type in [str(conf.get("_type") or "").strip()]
        if term_type
    }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _used_evaluator_aliases(task_cfg: Mapping[str, Any]) -> list[str]:
    stages = task_cfg.get("stages") or {}
    if not isinstance(stages, Mapping):
        return []
    default_alias = None
    default_stage = stages.get("default")
    if isinstance(default_stage, Mapping):
        default_alias = default_stage.get("evaluator")

    ordered: list[str] = []
    seen: set[str] = set()

    def note(value: Any) -> None:
        for alias in _as_list(value):
            if isinstance(alias, str) and alias and alias not in seen:
                seen.add(alias)
                ordered.append(alias)

    for stage_conf in stages.values():
        if not isinstance(stage_conf, Mapping):
            continue
        selection = stage_conf.get("evaluator")
        note(default_alias if selection is None else selection)
        gate = stage_conf.get("transition_consistency_gate")
        if isinstance(gate, Mapping):
            note(gate.get("evaluator"))
    return ordered


def _used_mutator_aliases(task_cfg: Mapping[str, Any]) -> list[str]:
    stages = task_cfg.get("stages") or {}
    if not isinstance(stages, Mapping):
        return []
    default_stage = stages.get("default")
    default_mutators = (
        [str(alias) for alias in _as_list(default_stage.get("mutators")) if str(alias)]
        if isinstance(default_stage, Mapping)
        else []
    )

    ordered: list[str] = []
    seen: set[str] = set()

    def note_many(values: list[str]) -> None:
        for alias in values:
            if alias and alias not in seen:
                seen.add(alias)
                ordered.append(alias)

    note_many(default_mutators)
    for stage_conf in stages.values():
        if not isinstance(stage_conf, Mapping):
            continue
        mutators = stage_conf.get("mutators")
        if mutators:
            note_many([str(alias) for alias in _as_list(mutators) if str(alias)])
        elif default_mutators:
            note_many(default_mutators)
    initializer = task_cfg.get("initializer") or {}
    if isinstance(initializer, Mapping):
        mode = normalize_initializer_mode(initializer.get("generator") or initializer.get("mode"))
        if mode == "dplm" and initializer.get("dplm_alias"):
            note_many([str(initializer["dplm_alias"])])
        if initializer.get("mutator"):
            note_many([str(initializer["mutator"])])
    return ordered

"""Configuration checks that must run before importing scientific runtimes."""
from __future__ import annotations

import ast
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import math
import logging
import os
import sys
from copy import deepcopy

from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError, MissingMandatoryValue, OmegaConfBaseException
from astrolabe.post_eval_hooks import configured_rosetta_hook
from astrolabe.evaluators.backend_catalog import normalize_initializer_mode
from astrolabe.config.backend_startup import validate_backend_settings
from astrolabe.config.scoring_startup import validate_scoring_settings
from astrolabe.config.component_config import merge_component_config
from astrolabe.evaluators.evaluation_metric_reference import SCALAR_METRICS, inspect_score_expression, parse_score_expression
from astrolabe.config.expression_typecheck import BOOLEAN, SCALAR, validate_score_expressions
from astrolabe.config.loss_config import (
    loss_needs_sample_evidence, loss_oligomers, loss_parameter_errors,
    parse_region_position_ranges,
)
from astrolabe.config.loss_metadata import loss_index
from astrolabe.config.mutator_config import MUTATOR_DEFAULTS, effective_mutator_fields, mutator_implementation, normalize_membrane_label_selectors, validate_mutator_entropy_cutoff
from astrolabe.config.predocker_config import merge_predocker_config, predocker_implementation, validate_predocker_options
from astrolabe.config.stage_config import (
    STAGE_EXPRESSIONS, active_structure_assemblies, resolve_mutation_num, split_stage_oligos,
)
from astrolabe.config.task_startup import validate_task_config


_INHERITED_STAGE_EXPRESSIONS = {
    "weighted_score_expression", "early_stopping", "prefix_early_stopping",
}
_STAGE_FIELDS = frozenset({
    "oligo", "weighted_score_expression", "acceptance_gate", "acceptance_threshold",
    "early_stopping", "prefix_early_stopping", "ignored_complexes",
    "negative_design_complexes", "evaluator", "optional_evaluators", "active_loss_terms", "mutators",
    "mutator_weights", "transition_consistency_gate", "mutation_num", "_entrance",
})


def _first_seed_assemblies(stages, alias):
    """Check a statically known step-one stage, never predict score-based gates."""
    default = stages.get("default")
    if not isinstance(default, dict):
        return None
    stage = default
    # Step zero may enter another stage before the first mutation. Data-dependent
    # routes are still checked against actual Scores by mutation_structure_input.
    names = list(stages)
    for name in names[names.index("default") + 1:]:
        candidate = stages[name]
        if not isinstance(candidate, dict):
            continue
        entrance = str(candidate.get("_entrance")).strip()
        if entrance == "False":
            continue
        if entrance != "True":
            return None
        # Entrance only selects an attempt. A rejected target rolls back to
        # default without trying later stages in the same transaction.
        gate = candidate.get("acceptance_gate")
        if gate is not None and str(gate).strip() == "False":
            break
        if candidate.get("transition_consistency_gate") or (gate is not None and str(gate).strip() != "True"):
            return None
        stage = candidate
        break
    aliases = stage.get("mutators")
    if aliases is None:
        aliases = default.get("mutators")
    if not isinstance(aliases, (list, tuple)) or alias not in aliases:
        return None
    oligos = stage.get("oligo")
    if oligos is None:
        oligos = default.get("oligo")
    if not isinstance(oligos, (list, tuple)) or any(
        not isinstance(item, str) or "${" in item or item == "???" for item in oligos
    ):
        return None
    names, ignored, negative = split_stage_oligos(oligos)
    if stage.get("oligo") is None:
        # StageUnit inherits names independently of its per-stage exclusion lists.
        if stage.get("ignored_complexes", ()) is not None:
            ignored = stage.get("ignored_complexes", ())
        if stage.get("negative_design_complexes", ()) is not None:
            negative = stage.get("negative_design_complexes", ())
    return active_structure_assemblies(names, ignored, negative)


def _check_evaluator_aggregation(cfg, errors):
    from astrolabe.evaluators.aggregation import (
        configured_group_backends, evaluator_aliases, native_current_slot_members, optional_members, scalar_aggregation_plan,
    )

    stages = cfg.get("stages") or {}
    if not isinstance(stages, Mapping):
        return
    default = stages.get("default") or {}
    if not isinstance(default, Mapping):
        return
    section = cfg.get("evaluator") or {}
    terms = section.get("evaluator_terms") or {} if isinstance(section, Mapping) else {}
    if not isinstance(terms, Mapping):
        return
    for name, stage in stages.items():
        if not isinstance(stage, Mapping):
            continue
        selection = stage.get("evaluator")
        if selection is None:
            selection = default.get("evaluator")
        if selection is None:
            continue
        try:
            aliases = evaluator_aliases(selection)
            optional = optional_members(stage.get("optional_evaluators"), aliases, stage=name)
            if configured_rosetta_hook(cfg.get("post_eval_hooks")) is not None:
                for alias in aliases or (None,):
                    term = terms.get(alias) or {}
                    kind = str(term.get("_type", "")).lower()
                    if alias is None or kind == "sequence" or (kind == "dummy" and not term.get("write_structure")):
                        errors.append(f"stages.{name}: enabled Rosetta post-evaluation hook requires "
                                      "structure coordinates; the selected source does not supply them")
                    elif kind == "generated_structure":
                        errors.append(f"stages.{name}: {alias!r} preserves its original coordinates "
                                      "and cannot apply an enabled Rosetta post-evaluation hook")
            if not aliases:
                # Match StageManager._resolve_stage_state: explicit [] and None
                # differ; active_loss_terms does not inherit; expression flags
                # inherit by field presence, and nondefault acceptance does not.
                effective_stage = dict(stage)
                effective_stage["evaluator"] = []
                for field in ("oligo", "mutators", "mutation_num"):
                    effective_stage[field] = default.get(field) if stage.get(field) is None else stage[field]
                effective_stage["oligo"] = [
                    value[1:] if isinstance(value, str) and value.startswith(("-", "~")) else value
                    for value in effective_stage["oligo"] or ()
                ]
                for field in _INHERITED_STAGE_EXPRESSIONS:
                    effective_stage[field] = stage[field] if field in stage else default.get(field)
                for field in ("acceptance_gate", "acceptance_threshold", "active_loss_terms"):
                    effective_stage[field] = stage.get(field)
                try:
                    from astrolabe.core.candidate_sources import validate_sequence_only_stage
                except ModuleNotFoundError as exc:
                    if exc.name != "astrolabe.core.candidate_sources":
                        raise
                    errors.append(
                        f"stages.{name}: empty evaluator selection requires astrolabe.core.candidate_sources."
                        "validate_sequence_only_stage from evaluator-retirement integration"
                    )
                else:
                    errors.extend(validate_sequence_only_stage(name, effective_stage, cfg.get("loss") or {}))
                continue
            if len(aliases) < 2:
                continue
            backends = configured_group_backends(section, aliases, stage=name)
            contracts = scalar_aggregation_plan(backends, stage=name)
            metrics = {metric for c in contracts.values() for metric, *_ in c.metrics}
            if cfg.get("native_scores_capture") and (optional or any(c.sample_id is None for c in contracts.values())):
                errors.append("native_scores_capture requires complete, required native model samples")
            search = cfg.get("search") or {}
            if (search.get("execution") or {}).get("mode") == "isolated":
                errors.append(f"stages.{name}: isolated refinement has no qualified group model-sharing or failure owner")
            if cfg.get("native_scores_capture") and search.get("algorithm") not in (None, "sequential"):
                errors.append("native_scores_capture requires the ordinary initial-candidate owner")
            if search.get("prediction_artifact") or cfg.get("recovery") or cfg.get("root_prediction_receipt"):
                errors.append(f"stages.{name}: group prediction capture/recovery correspondence is not qualified")
            mutator = cfg.get("mutator") or {}
            if mutator.get("proposal_batch"):
                from astrolabe.config.mutator_config import ProposalBatchConfig

                batch = ProposalBatchConfig.parse(mutator["proposal_batch"])
                aliases_used = stage.get("mutators")
                if aliases_used is None:
                    aliases_used = default.get("mutators") or ()
                terms_used = mutator.get("mutator_terms") or {}
                term = (terms_used.get(aliases_used[0]) or {}) if len(aliases_used) == 1 else {}
                mcmc_defaults = mutator.get("MCMC") or {}
                native = (native_current_slot_members(tuple(backends.values())) and not optional
                          and batch.count == batch.dispatch_count == 1 and not batch.prefetch
                          and batch.mode == "unordered" and not batch.structure_refs
                          and mutator_implementation(term) == "mcmc"
                          and term.get("mode", mcmc_defaults.get("mode", "substitution")) == "substitution"
                          and not term.get("predocker", mcmc_defaults.get("predocker")))
                if (search.get("algorithm") not in (None, "sequential")
                        or set(backends.values()) != {"dummy"} and not native):
                    errors.append(f"stages.{name}: group proposal slots require ordinary CPU scalar controls "
                                  "or two required in-process CUDA ESMFold1 sources with one unordered MCMC substitution "
                                  "mutator, count=dispatch_count=1 and prefetch=false")
            if stage.get("transition_consistency_gate") is not None:
                errors.append(f"stages.{name}: multi-Evaluator transition consistency gate correspondence is unverified")
            hooks = cfg.get("post_eval_hooks") or {}
            if configured_rosetta_hook(hooks) or set(hooks) - {"rosetta_repack", "rosetta_minimize"}:
                errors.append(f"stages.{name}: multi-Evaluator post-evaluation structure hooks require an explicit source and are unverified")
            if cfg.get("explicit_core") is not None:
                errors.append(f"stages.{name}.evaluator: multi-Evaluator explicit_core execution is unsupported")
            oligomers = stage.get("oligo") or default.get("oligo") or []
            active = stage.get("active_loss_terms")
            loss_section = cfg.get("loss") or {}
            loss_terms = loss_section.get("loss_terms") or {}
            from astrolabe.runtime.runtime_usage import selected_losses
            effective_stage = dict(stage)
            for field in _INHERITED_STAGE_EXPRESSIONS:
                if field not in effective_stage:
                    effective_stage[field] = default.get(field)
            if active is not None:
                effective_stage["active_loss_terms"] = list(active)
            _, implicit = selected_losses({"stages": {"default": effective_stage}, "loss": loss_section})
            for kind in sorted((implicit & loss_index().keys()) - metrics):
                errors.append(f"stages.{name}: implicit Loss {kind!r} is not a qualified group scalar")
            for loss_alias, term in loss_terms.items():
                if term is None or active is not None and loss_alias not in active:
                    continue
                if not isinstance(term, Mapping):
                    continue
                if str(term.get("_type")).lower() not in metrics:
                    errors.append(f"stages.{name}: multi-Evaluator Loss {loss_alias!r} requires an unverified metric/object; qualified whole-protein scalar(s): {sorted(metrics)}")
                elif term.get("selector") is not None or term.get("selector_mode") is not None:
                    errors.append(f"stages.{name}: multi-Evaluator selected residue metrics are unverified")
                elif loss_needs_sample_evidence(term, set(oligomers)):
                    errors.append(f"stages.{name}: multi-Evaluator sample-level Loss {loss_alias!r} is unverified")
        except (ValueError, TypeError, OmegaConfBaseException) as exc:
            errors.append(str(exc))


def _literal_names(path, decorator):
    """Built-in registry fallback; loaded runtime registrations take precedence."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == decorator and node.args:
            try:
                names.add(str(ast.literal_eval(node.args[0])).strip().lower())
            except (ValueError, TypeError):
                pass
    return names


def _check_stage_metric_references(stages, expression_dependencies, qualified, errors, *, producer_kinds=None, evaluator_options=None):
    default = stages.get("default")
    if not isinstance(default, dict):
        return

    def stage_scope(stage):
        oligomers = stage.get("oligo")
        if oligomers is None:
            oligomers = default.get("oligo")
        if not isinstance(oligomers, (list, tuple)):
            return None
        selection = stage.get("evaluator")
        if selection is None:
            selection = default.get("evaluator")
        return (selection,
                {value.removeprefix("-").removeprefix("~")
                 for value in oligomers if isinstance(value, str)})

    def sources(expression, path):
        if expression is None:
            return
        yield path, qualified.get(path, ())
        try:
            parsed = parse_score_expression(expression)
        except (SyntaxError, ValueError):
            return  # Already diagnosed when reading the expression.
        from astrolabe.evaluators.evaluation_metric_reference import score_expression_names

        pending = sorted(score_expression_names(parsed, expression_dependencies) | parsed.best_direct_terms, reverse=True)
        visited = set()
        while pending:
            name = pending.pop()
            if name in visited or name not in expression_dependencies:
                continue
            visited.add(name)
            alias_path = f"loss.expression_terms.{name}"
            yield alias_path, qualified.get(alias_path, ())
            pending.extend(sorted(expression_dependencies[name], reverse=True))

    def check(expression, path, origin, scopes, *, previous=False):
        for source, references in sources(expression, origin):
            for ref in references:
                if (producer_kinds or {}).get(ref, ref.producer_kind) not in (None, "evaluator"):
                    continue
                from astrolabe.evaluators.aggregation import SCALAR_CONTRACTS
                for members, oligomers in scopes:
                    if (isinstance(members, (list, tuple)) and len(members) > 1
                            and ref.alias in members and ref.oligomer in oligomers):
                        kind, _options = (evaluator_options or {}).get(ref.alias, (None, {}))
                        contract = SCALAR_CONTRACTS.get(kind)
                        if contract and (ref.metric not in {row[0] for row in contract.metrics}
                                         or ref.sample is not None or ref.seed is not None):
                            errors.append(f"{path}: {ref}: group consumer requires a qualified whole-object scalar, not sample evidence")
                        elif contract:
                            definition = next(row[3] for row in contract.metrics if row[0] == ref.metric)
                            if ref.reduction not in (None, contract.reduction) or ref.definition not in (None, definition):
                                errors.append(f"{path}: {ref}: group does not publish this reduction or definition")
                if not scopes or any(
                    ref.alias in (alias if isinstance(alias, (list, tuple)) else (alias,))
                    and ref.oligomer in oligomers
                    for alias, oligomers in scopes
                ):
                    continue
                key = path if source == path else f"{path} via {source}"
                available = ", ".join(
                    f"{alias!r} on {sorted(oligomers)}" for alias, oligomers in scopes
                )
                context = "a preceding stage" if previous else "a stage evaluation"
                errors.append(
                    f"{key}: {ref} requires evaluator {ref.alias!r} and oligomer "
                    f"{ref.oligomer!r} in {context}; available: {available}"
                )

    previous_scopes = []
    after_default = False
    for name, stage in stages.items():
        if not isinstance(stage, dict):
            continue
        after_default = after_default or name == "default"
        scope = stage_scope(stage)
        scopes = [scope] if scope is not None else []
        gate = stage.get("transition_consistency_gate")
        if scope and isinstance(gate, dict) and gate.get("evaluator"):
            gate_scope = (gate["evaluator"], scope[1])
            if gate_scope != scope:
                scopes.append(gate_scope)
        for field in sorted(STAGE_EXPRESSIONS - {"_entrance"}):
            path = f"stages.{name}.{field}"
            if field in _INHERITED_STAGE_EXPRESSIONS and field not in stage:
                check(default.get(field), path, f"stages.default.{field}", scopes)
            else:
                check(stage.get(field), path, path, scopes)
        if after_default and name != "default":
            path = f"stages.{name}._entrance"
            # StageManager tests entrance against the accepted source evaluation.
            check(stage.get("_entrance"), path, path, previous_scopes, previous=True)
        if after_default and scope:
            previous_scopes.append(scope)


class StartupValidationError(ValueError):
    """One or more actionable startup errors."""

_VALIDATED_CONFIG = ContextVar("astrolabe_validated_startup_config", default=None)

def _config_revision(cfg):
    return deepcopy(OmegaConf.to_container(cfg, resolve=False)
                    if OmegaConf.is_config(cfg) else dict(cfg)) if isinstance(cfg, Mapping) else None


@contextmanager
def startup_validation_scope(cfg, *, require_inputs=False):
    previous = _VALIDATED_CONFIG.get()
    # Nested application layers may normalize/copy configuration, but must not
    # approve a different source after the outer startup boundary accepted it.
    inherited = previous[3] if previous is not None else None
    authorizations = dict(inherited or {})
    observed = set()

    def record_source(authorization):
        key = authorization.producer, authorization.assembly
        if inherited is not None and inherited.get(key) != authorization:
            raise ValueError("Declared source authorization changed after startup validation")
        if key in authorizations and authorizations[key] != authorization:
            raise ValueError("Conflicting declared source authorizations across stages")
        authorizations[key] = authorization
        observed.add(key)

    if isinstance(cfg, Mapping):
        if (previous is not None and previous[0] is cfg and previous[2] == _config_revision(cfg)
                and (previous[1] or not require_inputs)):
            authorizations.update(previous[3])
        else:
            validate_startup_config(cfg, require_inputs=require_inputs, record_declared_source=record_source)
            if inherited is not None and observed != set(inherited):
                raise StartupValidationError("Declared source authorization removed after startup validation")
    revision = _config_revision(cfg)
    input_requirement = require_inputs or (
        previous is not None and previous[0] is cfg and previous[1]
        and previous[2] == revision
    )
    token = _VALIDATED_CONFIG.set((cfg, input_requirement, revision, authorizations))
    try:
        yield
    finally:
        _VALIDATED_CONFIG.reset(token)


def declared_source_authorization(producer, assembly, *, required=True):
    """Read the exact source approved by the active application startup scope."""
    validated = _VALIDATED_CONFIG.get()
    key = producer, assembly
    if validated is None or key not in validated[3]:
        if not required:
            return None
        raise ValueError("Declared source requires an active, matching startup authorization")
    return validated[3][key]


@lru_cache(maxsize=1)
def _source_evaluator_names():
    from astrolabe.evaluators.rna_backend_catalog import RNA_BACKENDS

    path = Path(__file__).parent.parent / "evaluators" / "utils.py"
    names = _literal_names(path, "register_evaluator_factory")
    return frozenset(names.union(RNA_BACKENDS))


def _check_explicit_core_af3_options(options, resolved, path, errors, *, resolve_environment):
    if "num_samples" not in resolved:
        errors.append(f"{path}.num_samples: explicit_core requires a positive integer")
    for field, requirement in (
        ("num_samples", None),
        ("run_inference", "enabled inference"),
        ("save_all_samples", "all samples to be saved"),
    ):
        try:
            value = options.get(field)
        except InterpolationResolutionError:
            if resolve_environment:
                raise
            continue
        if field == "num_samples" and field in resolved:
            # The backend validator checks the positive sample count.
            resolved[field] = value
        elif requirement is not None and not value:
            errors.append(f"{path}.{field}: explicit_core requires {requirement}")


def validate_startup_config(
    cfg, *, check_dependencies=True, resolve_environment=True, require_inputs=False,
    preview_messages: list[str] | None = None,
    record_backend_resource=None,
    record_declared_source=None,
):
    """Validate selected configuration, leaving unused backend defaults unresolved.

    Returns resolved active loss terms for dependency checks. No output directory,
    model owner, random state or global scientific configuration is changed.
    If provided, preview_messages receives selected capability notes on success.
    """
    if not isinstance(cfg, Mapping):
        raise StartupValidationError("config: expected a mapping")
    from astrolabe.config.run_config_lifecycle import resolve_construction_config
    try:
        resolve_construction_config(cfg)
    except (ValueError, TypeError, OmegaConfBaseException) as exc:
        raise StartupValidationError(str(exc)) from exc
    validated = _VALIDATED_CONFIG.get()
    if (preview_messages is None and record_backend_resource is None and record_declared_source is None
            and validated is not None and validated[0] is cfg
            and (validated[1] or not require_inputs)
            and validated[2] == _config_revision(cfg)):
        return {}
    errors = []
    raw = OmegaConf.to_container(cfg, resolve=False) if OmegaConf.is_config(cfg) else dict(cfg)
    if not isinstance(raw, dict):
        raise StartupValidationError("config: expected a mapping")
    # Dereference only this node; inspect keys without resolving their values.
    selector = (
        OmegaConf.select(cfg, "selector", throw_on_resolution_failure=False)
        if OmegaConf.is_config(cfg) else raw.get("selector")
    )
    if isinstance(selector, Mapping) and "selector_terms" in selector.keys():
        errors.append(
            "selector.selector_terms: obsolete namespace; "
            "configure position_selector on the Mutator or selector/left/right on the Loss. "
            "Callable leaves are registered in SelectorRegistry, not config aliases"
        )

    from astrolabe.config.configuration import SearchAlgorithm, selects_repeat_design, validate_execution_selection

    try:
        search_target = validate_execution_selection(cfg)
    except (ValueError, TypeError) as exc:
        raise StartupValidationError(f"Startup configuration errors:\n- {exc}") from exc

    if selects_repeat_design(cfg):
        from jsonschema import ValidationError
        from astrolabe.design.configured_repeat_design import validate_configured_repeat_design

        try:
            validate_configured_repeat_design(
                cfg, preview_messages=preview_messages,
                inspect_coordinates=resolve_environment or preview_messages is not None,
                require_inputs=require_inputs,
            )
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
                OmegaConfBaseException, ValidationError) as exc:
            raise StartupValidationError(f"repeat_design: {exc}") from exc
        return {}

    explicit_core_plan = None
    if raw.get("explicit_core") is not None:
        from astrolabe.design.repeats import configured_repeat_count
        from astrolabe.evaluators.explicit_core import parse_explicit_core

        try:
            explicit_core_plan = parse_explicit_core(cfg)
            if explicit_core_plan is not None and configured_repeat_count(cfg) != 1:
                errors.append("explicit_core requires exactly one repeat")
        except (TypeError, ValueError, OmegaConfBaseException) as exc:
            errors.append(str(exc))
    explicit_core_evaluator = explicit_core_plan.evaluator_kind if explicit_core_plan is not None else None
    explicit_core_af3 = explicit_core_evaluator == "alphafold3"

    for path, value in (("mutation_num", raw.get("mutation_num")),
                        ("mutator.mutation_num", (raw.get("mutator") or {}).get("mutation_num")
                         if isinstance(raw.get("mutator"), Mapping) else None)):
        if value is not None:
            errors.append(f"{path}: obsolete count location; configure stages.*.mutation_num")

    from astrolabe.profiling import ProfileConfig
    try:
        profiling = cfg.get("profiling")
        if OmegaConf.is_config(profiling):
            if resolve_environment:
                profiling = OmegaConf.to_container(profiling, resolve=True)
            else:
                # Resolve references that are available without requiring unused
                # machine environment values during a config-only preview.
                preview = OmegaConf.to_container(profiling, resolve=False)
                if not isinstance(preview, dict):
                    ProfileConfig.from_mapping(preview)
                defaults = ProfileConfig().as_dict()
                for key, value in preview.items():
                    if key not in defaults or "${" not in str(value):
                        continue
                    if isinstance(value, (dict, list)) and (
                        key != "modules" or not isinstance(value, list)
                    ):
                        # Interpolation cannot turn an already declared
                        # container into a scalar configuration field.
                        continue
                    try:
                        resolved = profiling[key]
                        preview[key] = (
                            OmegaConf.to_container(resolved, resolve=True)
                            if OmegaConf.is_config(resolved) else resolved
                        )
                    except (InterpolationResolutionError, MissingMandatoryValue):
                        # Keep literal list entries subject to their own type
                        # checks even when another pattern is not yet resolved.
                        preview[key] = (
                            ["*" if isinstance(item, str) and "${" in item else item
                             for item in value]
                            if key == "modules" and isinstance(value, list)
                            else defaults[key]
                        )
                profiling = preview
        ProfileConfig.from_mapping(profiling)
    except (TypeError, ValueError) as exc:
        errors.append(f"profiling: {exc}")

    aggregation_errors = []
    _check_evaluator_aggregation(cfg, aggregation_errors)
    if aggregation_errors:
        raise StartupValidationError("Startup configuration errors:\n- " + "\n- ".join(errors + aggregation_errors))

    reference_info = {}
    errors.extend(validate_task_config(
        cfg, raw=raw, resolve_environment=resolve_environment,
        require_inputs=require_inputs, error_type=StartupValidationError,
        reference_info=reference_info,
    ))

    def resolve(value, path):
        try:
            if OmegaConf.is_config(value):
                return OmegaConf.to_container(
                    value, resolve=resolve_environment, throw_on_missing=resolve_environment,
                )
            if value == "???":
                raise ValueError("mandatory value is missing")
            return value
        except Exception as exc:
            errors.append(f"{path}: {exc}")
            return None

    terms_by_family = {}
    for family in ("evaluator", "mutator", "loss", "predocker"):
        section = raw.get(family)
        if section is None:
            section = {}
        if not isinstance(section, dict):
            errors.append(f"{family}: expected a mapping")
            terms_by_family[family] = {}
            continue
        terms = section.get(f"{family}_terms") or {}
        if not isinstance(terms, dict):
            errors.append(f"{family}.{family}_terms: expected an alias-to-config mapping")
            terms = {}
        terms_by_family[family] = terms

    stages = raw.get("stages") or {}
    if not isinstance(stages, dict):
        errors.append("stages: expected a mapping")
        stages = {}
    elif stages and OmegaConf.is_config(cfg):
        # Stage aliases and expressions use the same resolved values as StageManager.
        resolved_stages = {}
        for name in stages:
            if stages[name] is None:
                continue
            stage = cfg.stages[name]
            value = resolve(stage, f"stages.{name}")
            if isinstance(value, dict) and not resolve_environment:
                for key in STAGE_EXPRESSIONS & value.keys():
                    if isinstance(value[key], str) and "${" in value[key]:
                        try:
                            value[key] = stage[key]
                        except OmegaConfBaseException as exc:
                            errors.append(f"stages.{name}.{key}: {exc}")
                            value[key] = None
            if (explicit_core_evaluator is not None and name == "default"
                    and not resolve_environment and isinstance(value, dict)):
                # The initial evaluator and states are task intent. Resolve them
                # for route checks without resolving site assets or other fields.
                try:
                    value["evaluator"] = stage.get("evaluator")
                    oligo = stage.get("oligo")
                    value["oligo"] = OmegaConf.to_container(oligo, resolve=True) if OmegaConf.is_config(oligo) else oligo
                except OmegaConfBaseException as exc:
                    errors.append(f"stages.default: {exc}")
            if value is not None:
                resolved_stages[name] = value
        stages = resolved_stages
    if stages and "default" not in stages:
        errors.append("stages.default: required default stage")
    selected = {"evaluator": set(), "mutator": set()}
    qualified_references = {}
    stage_expressions = {}
    for name, stage in stages.items():
        if stage is None:
            continue
        if not isinstance(stage, dict):
            errors.append(f"stages.{name}: expected a mapping")
            continue
        for key in stage.keys() - _STAGE_FIELDS:
            errors.append(f"stages.{name}.{key}: unknown stage field")
        if name != "default" and stage.get("_entrance") in (None, ""):
            errors.append(f"stages.{name}._entrance: required for nondefault stage")
        if name == "default":
            for key in ("evaluator", "mutators", "weighted_score_expression", "mutation_num"):
                if key == "evaluator" and stage.get(key) == []:
                    continue
                if not stage.get(key) and stage.get(key) != 0:
                    errors.append(f"stages.default.{key}: required")
        if "mutation_num" in stage:
            try:
                value = cfg.stages[name].get("mutation_num") if OmegaConf.is_config(cfg) else stage["mutation_num"]
                if value is not None:
                    resolve_mutation_num(value, protomer_pool={})
            except Exception as exc:
                errors.append(f"stages.{name}.mutation_num: {exc}")
        for family in selected:
            stage_key = "mutators" if family == "mutator" else family
            aliases = stage.get(stage_key)
            if family == "evaluator" and aliases is not None:
                from astrolabe.evaluators.aggregation import evaluator_aliases

                try:
                    evaluator_aliases(aliases)
                except ValueError as exc:
                    errors.append(f"stages.{name}.evaluator: {exc}")
            aliases = aliases if isinstance(aliases, list) else [aliases]
            for alias in aliases:
                if alias is not None:
                    if not isinstance(alias, str):
                        errors.append(f"stages.{name}.{stage_key}: expected an alias string")
                    else:
                        selected[family].add(alias)
        gate = stage.get("transition_consistency_gate") or {}
        if isinstance(gate, dict) and gate.get("evaluator"):
            selected["evaluator"].add(str(gate["evaluator"]))
        for key in STAGE_EXPRESSIONS & stage.keys():
            stage_expressions[name, key] = inspect_score_expression(
                stage[key], f"stages.{name}.{key}", errors, qualified=qualified_references,
            )

    from astrolabe.runtime.runtime_usage import _used_mutator_aliases
    selected["mutator"].update(_used_mutator_aliases({**raw, "stages": stages}))
    for family, aliases in selected.items():
        section = raw.get(family) or {}
        enabled = section.get("enabled_aliases") if isinstance(section, dict) else None
        if enabled is not None:
            if not isinstance(enabled, list) or not all(isinstance(a, str) for a in enabled):
                errors.append(f"{family}.enabled_aliases: expected a list of aliases")
            else:
                for alias in aliases - set(enabled):
                    errors.append(f"{family}.enabled_aliases: stage-selected alias {alias!r} is disabled")
                if family == "evaluator" and not stages or family == "mutator" and not aliases:
                    aliases.update(enabled)
        for alias in sorted(aliases):
            if terms_by_family[family].get(alias) is None:
                errors.append(f"{family}.{family}_terms.{alias}: selected alias is undefined or disabled")

    predocker_section = raw.get("predocker") if isinstance(raw.get("predocker"), dict) else {}
    predocker_enabled = predocker_section.get("enabled_aliases")
    if predocker_enabled is not None:
        if not isinstance(predocker_enabled, list) or not all(isinstance(alias, str) for alias in predocker_enabled):
            errors.append("predocker.enabled_aliases: expected a list of aliases")
        else:
            for alias in predocker_enabled:
                if terms_by_family["predocker"].get(alias) is None:
                    errors.append(f"predocker.predocker_terms.{alias}: selected alias is undefined or disabled")

    evaluator_names = set(_source_evaluator_names())
    registry_module = sys.modules.get("astrolabe.evaluators.registry")
    if registry_module is not None:
        evaluator_names.update(registry_module.EvaluatorRegistry.list_available())
    source_losses = loss_index()
    loss_names = set(source_losses)
    loss_result_scopes = {name: metadata.result_scope for name, metadata in source_losses.items()}
    losses_module = sys.modules.get("astrolabe.losses.base")
    if losses_module is not None:
        loss_names.update(losses_module.loss_registry.valid_losses)
        loss_result_scopes.update({
            name: losses_module.loss_registry.get_metadata(name).result_scope
            for name in losses_module.loss_registry.valid_losses
        })
    mutator_names = _literal_names(Path(__file__).parent.parent / "mutators" / "base.py", "register_mutator_factory")
    mutator_module = sys.modules.get("astrolabe.mutators.registry")
    if mutator_module is not None:
        mutator_names.update(mutator_module.MutatorRegistry.list_available())
    processor_names = set()
    processor_source = (Path(__file__).parent.parent / "structure_processors" / "base.py").read_text(encoding="utf-8")
    processor_tree = ast.parse(processor_source)
    for node in processor_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_PREDOCKER_TYPE_TO_MODULE":
            processor_names.update(ast.literal_eval(node.value))
    processor_module = sys.modules.get("astrolabe.structure_processors.base")
    if processor_module is not None:
        processor_names.update(processor_module.StructureProcessorRegistry.list_available())
    active_losses = {}
    resource_literals = {}
    active_evaluators = []
    active_mutators = []
    active_mutator_configs = {}
    active_alignments = {}
    extra_expressions = []
    active_predocker_aliases = set()
    active_loss_names = set()
    default_stage = stages.get("default") or {}
    default_evaluator_alias = default_stage.get("evaluator") if isinstance(default_stage, dict) else None
    if isinstance(default_evaluator_alias, list):
        default_evaluator_alias = default_evaluator_alias[0] if len(default_evaluator_alias) == 1 else None
    default_evaluator_kind = None
    if explicit_core_evaluator is not None:
        oligo = default_stage.get("oligo") if isinstance(default_stage, dict) else None
        if not isinstance(oligo, (list, tuple)) or len(oligo) != 1:
            errors.append("stages.default.oligo: explicit_core requires exactly one folding state")
        elif isinstance(oligo[0], str):
            states = {oligo[0].lstrip("-~")}
            for alias in terms_by_family["loss"]:
                try:
                    needs_sample = loss_needs_sample_evidence(cfg["loss"]["loss_terms"][alias], states)
                except (ValueError, OmegaConfBaseException):
                    # The selected Loss configuration gets its own validation below.
                    continue
                if needs_sample:
                    errors.append(f"loss.loss_terms.{alias}: explicit_core does not support live sample-level Loss")
            from astrolabe.runtime.runtime_usage import selected_losses

            loss_raw = raw.get("loss") if isinstance(raw.get("loss"), dict) else {}
            raw_expr_terms = loss_raw.get("expression_terms")
            if isinstance(raw_expr_terms, dict):
                resolved_expr_terms = {}
                for expr_name, expr_val in raw_expr_terms.items():
                    if OmegaConf.is_config(cfg) and isinstance(expr_val, str) and "${" in expr_val:
                        try:
                            expr_val = cfg["loss"]["expression_terms"][expr_name]
                        except (OmegaConfBaseException, KeyError, AttributeError):
                            pass
                    resolved_expr_terms[expr_name] = expr_val
                resolved_loss = {**loss_raw, "expression_terms": resolved_expr_terms}
            else:
                resolved_loss = loss_raw
            resolved_stages_for_losses = {}
            for stage_name, stage_val in stages.items():
                if (
                    OmegaConf.is_config(cfg)
                    and isinstance(stage_val, dict)
                    and isinstance(stage_val.get("active_loss_terms"), str)
                    and "${" in stage_val["active_loss_terms"]
                ):
                    try:
                        active_val = cfg.stages[stage_name].get("active_loss_terms")
                        stage_val = {
                            **stage_val,
                            "active_loss_terms": (
                                OmegaConf.to_container(active_val, resolve=True)
                                if OmegaConf.is_config(active_val) else active_val
                            ),
                        }
                    except (OmegaConfBaseException, KeyError, AttributeError):
                        pass
                resolved_stages_for_losses[stage_name] = stage_val
            _, implicit_losses = selected_losses({
                **raw,
                "stages": resolved_stages_for_losses,
                "loss": resolved_loss,
            })
            for name in sorted(implicit_losses):
                metadata = source_losses.get(name)
                if losses_module is not None and name in losses_module.loss_registry.valid_losses:
                    metadata = losses_module.loss_registry.get_metadata(name)
                if metadata is None or metadata.required_params:
                    continue
                try:
                    needs_sample = loss_needs_sample_evidence({"_type": name}, states)
                except ValueError:
                    # Invalid bare loss usage gets its own StartupValidationError below.
                    continue
                if needs_sample:
                    errors.append(f"stages: explicit_core does not support live sample-level Loss {name!r}")
    all_losses = not bool(stages)
    for stage in stages.values():
        if not isinstance(stage, dict):
            continue
        active = stage.get("active_loss_terms")
        if active is None:
            all_losses = True
        elif isinstance(active, list):
            active_loss_names.update(active)
        else:
            errors.append("stages.*.active_loss_terms: expected a list or null")
    for alias in sorted(active_loss_names):
        if alias not in terms_by_family["loss"] and alias not in loss_names:
            errors.append(f"stages.*.active_loss_terms: unknown loss alias {alias!r}")
    for family, terms in terms_by_family.items():
        for alias, term in terms.items():
            if (family == "evaluator" and isinstance(term, dict)
                    and str(term.get("_type", "")).strip().lower() == "sequence"):
                errors.append(
                    f"evaluator.evaluator_terms.{alias}._type: sequence is retired; "
                    "remove this evaluator term and set stages.<stage>.evaluator: [] "
                    "for sequence-only Loss without structure prediction"
                )
                continue
            if family == "predocker":
                if stages and alias not in active_predocker_aliases:
                    continue
                if isinstance(predocker_enabled, list) and alias not in predocker_enabled:
                    continue
            if term is None:
                if family == "predocker":
                    errors.append(f"predocker.predocker_terms.{alias}: null processor is not constructible")
                continue
            if (family == "evaluator" and stages and alias not in selected[family]
                    or family == "mutator" and selected[family] and alias not in selected[family]):
                continue
            if family == "loss" and not all_losses and alias not in active_loss_names:
                continue
            path = f"{family}.{family}_terms.{alias}"
            if term == "???":
                errors.append(f"{path}: mandatory value is missing")
                continue
            if not isinstance(term, dict):
                errors.append(f"{path}: expected a mapping")
                continue
            if not isinstance(term.get("_type"), str) or not term["_type"].strip():
                errors.append(f"{path}._type: expected a non-empty component type")
                continue
            try:
                section_cfg = cfg[family]
                selected_term_cfg = section_cfg[f"{family}_terms"][alias]
                selected_kind = str(selected_term_cfg.get("_type", "")).strip()
                if family == "evaluator":
                    raw_kind = selected_kind.lower()
                    if alias == default_evaluator_alias:
                        default_evaluator_kind = raw_kind
                    base_kind = {"mol-1": "mol1"}.get(raw_kind, raw_kind)
                    merged_cfg = merge_component_config(section_cfg, (base_kind,), selected_term_cfg, resolve=resolve_environment, family="evaluator")
                    resolved = OmegaConf.to_container(merged_cfg, resolve=resolve_environment)
                    if raw_kind == "protenix" and resolve_environment:
                        from astrolabe.core.component_contracts import (
                            PROTENIX_CONSTRAINT_CHECKPOINT_KEY, protenix_uses_constraint_checkpoint,
                        )

                        if protenix_uses_constraint_checkpoint(
                            resolved, binding_site=cfg.get("binding_site"),
                            constraint=cfg.get("protenix_constraint"),
                            dynamic_binding_site_enabled=cfg.get("dynamic_binding_site_enabled"),
                        ):
                            checkpoint = OmegaConf.select(cfg, PROTENIX_CONSTRAINT_CHECKPOINT_KEY)
                            if not isinstance(checkpoint, str) or not checkpoint.strip() or checkpoint == "???":
                                raise ValueError("constraint guidance requires `weight_path.protenix_constraint`")
                            resolved["load_checkpoint_path"] = checkpoint
                    if explicit_core_af3 and alias == default_evaluator_alias and raw_kind == "alphafold3":
                        _check_explicit_core_af3_options(
                            merged_cfg, resolved, path, errors, resolve_environment=resolve_environment,
                        )
                    if explicit_core_evaluator == raw_kind == "bioemu2" and alias == default_evaluator_alias:
                        mode = merged_cfg.get("mode")
                        if mode != "propagation":
                            errors.append(f"{path}.mode: BioEmu2 explicit_core requires propagation")
                        seed = merged_cfg.get("seed")
                        if seed is not None and seed != explicit_core_plan.rng_seeds[0]:
                            errors.append(f"{path}.seed: conflicts with explicit_core.rng_seeds")
                    if explicit_core_evaluator == raw_kind == "rnabpflow" and alias == default_evaluator_alias:
                        samples = merged_cfg.get("samples_per_sequence")
                        if type(samples) is not int or samples < 1:
                            errors.append(f"{path}.samples_per_sequence: explicit_core requires a positive sample count")
                        elif explicit_core_plan.rng_seeds[0] + samples > 2**32:
                            errors.append(f"{path}.samples_per_sequence: explicit_core sample seeds exceed uint32")
                        if (any(merged_cfg.get(key) is not None for key in (
                                "conditioning_dot_bracket", "conditioning_path", "map_paths",
                            )) or merged_cfg.get("use_target_dot_bracket")):
                            errors.append(f"{path}: configure secondary structure only in explicit_core.conditions")
                    if explicit_core_evaluator == raw_kind == "esmfold2" and alias == default_evaluator_alias:
                        samples = merged_cfg.get("num_diffusion_samples")
                        if type(samples) is not int or samples < 1:
                            errors.append(f"{path}.samples: explicit_core requires a positive diffusion sample count")
                        seed = merged_cfg.get("seed")
                        if seed is not None and seed != explicit_core_plan.rng_seeds[0]:
                            errors.append(f"{path}.seed: conflicts with explicit_core.rng_seeds")
                elif family == "mutator":
                    raw_kind = mutator_implementation(selected_term_cfg)
                    canonical = effective_mutator_fields(selected_term_cfg)
                    if canonical:
                        selected_term_cfg = OmegaConf.merge(selected_term_cfg, canonical)
                    merged_cfg = merge_component_config(section_cfg, MUTATOR_DEFAULTS.get(raw_kind, ()), selected_term_cfg, resolve=resolve_environment)
                    if raw_kind == "mpnn":
                        normalize_membrane_label_selectors(
                            merged_cfg.get("membrane_label_selectors"),
                            membrane_selector=merged_cfg.get("membrane_selector"),
                            membrane_label=merged_cfg.get("membrane_label"),
                        )
                    validate_mutator_entropy_cutoff(merged_cfg)
                    resolved = OmegaConf.to_container(merged_cfg, resolve=resolve_environment)
                elif family == "predocker":
                    merged_cfg = merge_predocker_config(section_cfg, selected_term_cfg, resolve=resolve_environment)
                    resolved = OmegaConf.to_container(merged_cfg, resolve=resolve_environment)
                else:
                    resolved = resolve(selected_term_cfg, path)
                if record_backend_resource is not None:
                    option_node = selected_term_cfg if family == "loss" else merged_cfg
                    resource_literals[path] = OmegaConf.to_container(option_node, resolve=False)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
                continue
            if not isinstance(resolved, dict):
                continue
            kind = resolved.get("_type")
            if not isinstance(kind, str) or not kind.strip():
                errors.append(f"{path}._type: expected a non-empty component type")
                continue
            if family == "evaluator":
                kind = kind.strip().lower()
                if kind not in evaluator_names:
                    errors.append(f"{path}._type: unknown evaluator {kind!r}")
                active_evaluators.append((alias, kind, None, resolved))
                from astrolabe.runtime.model_execution import execution_mode
                try:
                    mode, legacy = resolved.get("execution_mode"), resolved.get("execution")
                    value = mode if mode is not None else legacy
                    if not resolve_environment and isinstance(value, str) and "${" in value:
                        continue
                    if kind not in {"bioemu2", "esmfold2"}:
                        execution_mode(value)
                    if kind == "alphafold2" and execution_mode(value).value == "in_process":
                        resource_config = resolve(cfg.get("execution", {}), "execution")
                        resource_mode = (resource_config or {}).get("mode", "legacy")
                        if (resource_mode in {"resident_serial", "adaptive"}
                                and not os.environ.get("ASTROLABE_RESOURCE_SOCKET")):
                            # GPU allocators and observed RSS remain charged until
                            # this process exits. Its own broker cannot drain first.
                            raise ValueError(
                                "in_process AlphaFold2 requires execution.mode=legacy "
                                "or an externally owned resource session; use "
                                "execution_mode=daemon with a local resource owner"
                            )
                    if kind not in {"bioemu2", "esmfold2"} and mode is not None and legacy is not None and execution_mode(mode) != execution_mode(legacy):
                        raise ValueError("execution_mode and execution disagree")
                except ValueError as exc:
                    errors.append(f"{path}: {exc}")
            if family == "mutator":
                active_mutators.append((alias, kind, resolved))
                active_mutator_configs[alias] = merged_cfg
                if kind.strip().lower() not in mutator_names:
                    errors.append(f"{path}._type: unknown mutator {kind!r}")
                chain = resolved.get("predocker")
                if chain is not None:
                    if isinstance(chain, str):
                        chain = [chain]
                    if not isinstance(chain, list) or not all(isinstance(a, str) for a in chain):
                        errors.append(f"{path}.predocker: expected a list of aliases")
                    else:
                        active_predocker_aliases.update(chain)
                        for ref in chain:
                            if terms_by_family["predocker"].get(ref) is None:
                                errors.append(f"{path}.predocker: unknown predocker alias {ref!r}")
                            elif predocker_enabled is not None and isinstance(predocker_enabled, list) and ref not in predocker_enabled:
                                errors.append(f"{path}.predocker: disabled predocker alias {ref!r}")
            if family == "predocker":
                from astrolabe.config.structure_expressions import parse_structure_expression
                try:
                    kind = predocker_implementation(kind, resolved)
                    validate_predocker_options(kind, resolved)
                    condition = resolved.get("_condition")
                    if condition is not None and (resolve_environment or not isinstance(condition, str) or "${" not in condition):
                        parsed_condition = inspect_score_expression(
                            condition, path + "._condition", errors, qualified=qualified_references,
                        )
                        if parsed_condition is not None:
                            extra_expressions.append((path + "._condition", condition, (BOOLEAN,)))
                    if kind == "align":
                        expression = resolved.get("expression")
                        if resolve_environment or not isinstance(expression, str) or "${" not in expression:
                            active_alignments[path] = parse_structure_expression(expression)
                        atom_name = resolved.get("atom_name", "CA")
                        if not isinstance(atom_name, str) or not atom_name.strip():
                            raise ValueError("align.atom_name must be a nonempty atom name")
                except ValueError as exc:
                    errors.append(f"{path}: {exc}")
                    continue
                if kind not in processor_names:
                    errors.append(f"{path}._type: unknown predocker {kind!r}")
            allow_unresolved_loss = not resolve_environment and kind in {
                "net_charge", "ipsae_min", "smooth_ipsae", "unpaired_cys_delta",
            }
            unresolved_loss_keys: set[str] | None = None
            unresolved_loss_list_indices: dict[str, set[int]] = {}
            loss_options = resolved
            if (
                family == "loss"
                and kind in {
                    "ligand_aligned_reference_pose_distance",
                    "ligand_pocket_cavity",
                    "ligand_geometric_shape_complementarity",
                    "ligand_ring_orientation",
                }
            ):
                unresolved_loss_keys = set()
                if not resolve_environment and OmegaConf.is_config(selected_term_cfg):
                    updated_options = dict(resolved)
                    for key in resolved:
                        if key in {"_type", "_for", "oligomer_specific"}:
                            continue
                        try:
                            node = selected_term_cfg[key]
                        except (InterpolationResolutionError, MissingMandatoryValue):
                            unresolved_loss_keys.add(key)
                            if kind == "ligand_aligned_reference_pose_distance" and key == "distance_mode":
                                allow_unresolved_loss = True
                            continue
                        if OmegaConf.is_list(node):
                            resolved_items = []
                            bad_indices: set[int] = set()
                            raw_list = resolved.get(key)
                            for idx in range(len(node)):
                                try:
                                    elem = node[idx]
                                except (InterpolationResolutionError, MissingMandatoryValue):
                                    bad_indices.add(idx)
                                    raw_elem = (
                                        raw_list[idx]
                                        if isinstance(raw_list, list) and idx < len(raw_list)
                                        else None
                                    )
                                    resolved_items.append(raw_elem)
                                    continue
                                if OmegaConf.is_dict(elem) or OmegaConf.is_list(elem):
                                    resolved_items.append(
                                        OmegaConf.to_container(elem, resolve=False)
                                    )
                                else:
                                    resolved_items.append(elem)
                            updated_options[key] = resolved_items
                            if bad_indices:
                                unresolved_loss_list_indices[key] = bad_indices
                        elif OmegaConf.is_dict(node):
                            updated_options[key] = OmegaConf.to_container(node, resolve=False)
                        else:
                            updated_options[key] = node
                    loss_options = updated_options
            if family in {"loss", "predocker"}:
                errors.extend(validate_scoring_settings(
                    family, kind, loss_options if family == "loss" else resolved, path=path,
                    check_paths=bool(resolve_environment and not raw.get("dry_run")),
                    allow_unresolved=bool(not resolve_environment and OmegaConf.is_config(selected_term_cfg)) if unresolved_loss_keys is None else False,
                    unresolved_keys=unresolved_loss_keys,
                    record_resource=record_backend_resource, resource_literals=resource_literals.get(path),
                ))
            if family == "loss":
                active_losses[alias] = resolved
                if kind not in loss_names:
                    errors.append(f"{path}._type: unknown loss {kind!r}")
                metadata = source_losses.get(kind)
                if losses_module is not None and kind in losses_module.loss_registry.valid_losses:
                    metadata = losses_module.loss_registry.get_metadata(kind)
                if metadata is not None:
                    loss_result_scopes[alias] = metadata.result_scope
                    errors.extend(loss_parameter_errors(
                        loss_options, path=path, kind=kind, required=metadata.required_params,
                        optional=metadata.optional_params,
                        allow_unresolved=allow_unresolved_loss,
                        unresolved_keys=unresolved_loss_keys or (),
                        unresolved_list_indices=unresolved_loss_list_indices,
                    ))
                if kind in {"sequence_residue_fraction", "conserved_cys_preserved"}:
                    positions = resolved.get("positions")
                    if positions is not None and (
                        resolve_environment
                        or not (isinstance(positions, str) and ("${" in positions or positions == "???"))
                    ):
                        max_position = None
                        protomer_name = None
                        sequence_bounds = reference_info.get("sequence_bounds")
                        included = resolved.get("included_protomers")
                        if (
                            isinstance(sequence_bounds, Mapping)
                            and isinstance(included, str)
                            and (resolve_environment or ("${" not in included and included != "???"))
                        ):
                            known_bounds = [
                                (name, sequence_bounds[name])
                                for name in (part.strip() for part in included.split(","))
                                if name and type(sequence_bounds.get(name)) is int
                            ]
                            if known_bounds:
                                protomer_name, max_position = min(
                                    known_bounds, key=lambda item: item[1]
                                )
                        try:
                            parse_region_position_ranges(
                                positions,
                                loss_name=kind,
                                max_position=max_position,
                                protomer_name=protomer_name,
                            )
                        except ValueError as exc:
                            errors.append(f"{path}.positions: {exc}")

    if explicit_core_evaluator is not None and default_evaluator_kind != explicit_core_evaluator:
        errors.append(f"stages.default.evaluator: explicit_core requires the {explicit_core_evaluator} evaluator")

    from astrolabe.config.task_references import validate_loss_references
    # Alias/complex membership needs no model or structure-coordinate runtime.
    files = resolve(cfg.get("named_files", {}), "named_files") or {}
    oligos = {
        oligo.lstrip("-~")
        for stage in stages.values() if isinstance(stage, dict)
        if isinstance(stage.get("oligo"), (list, tuple))
        for oligo in stage["oligo"] if isinstance(oligo, str)
    }
    if isinstance(files, dict):
        def reference_error(path, message):
            errors.append(f"{path}: {message}")
        segments = reference_info.get("segments")
        for path, expression in active_alignments.items():
            try:
                if oligos:
                    expression.validate_references(oligos, {**files, **(raw.get("structure_references") or {})})
                elif expression.explicit_named_reference:
                    expression.reference_is_named(oligos, {**files, **(raw.get("structure_references") or {})})
            except ValueError as exc:
                reference_error(f"{path}.expression", str(exc))
        for alias, options in active_losses.items():
            validate_loss_references(
                options, path=f"loss.loss_terms.{alias}", oligos=oligos,
                segments=segments, fail=reference_error)

    loss_section = raw.get("loss") if isinstance(raw.get("loss"), dict) else {}
    expression_terms = loss_section.get("expression_terms") or {}
    dependencies = {}
    from astrolabe.evaluators.evaluation_metric_reference import score_expression_names

    def expression_names(parsed):
        return score_expression_names(parsed,
            terms_by_family["loss"].keys() | expression_terms.keys() | loss_names)
    expression_values = {}
    if isinstance(expression_terms, dict):
        parsed_terms = {}
        for name in expression_terms:
            if name in active_losses:
                errors.append(f"loss.expression_terms.{name}: ambiguous alias also defined by loss.loss_terms")
            try:
                expression = resolve(cfg["loss"]["expression_terms"][name], f"loss.expression_terms.{name}")
                expression_values[name] = expression
                parsed = inspect_score_expression(
                    expression, f"loss.expression_terms.{name}", errors, qualified=qualified_references,
                )
                if parsed is not None:
                    parsed_terms[name] = parsed
                    dependencies[name] = expression_names(parsed) & expression_terms.keys()
            except MissingMandatoryValue:
                errors.append(f"loss.expression_terms.{name}: mandatory value is missing")
            except (AttributeError, KeyError) as exc:
                errors.append(f"loss.expression_terms.{name}: {exc}")
        visiting, visited = set(), set()
        def visit(name):
            if name in visiting:
                errors.append(f"loss.expression_terms.{name}: cyclic dependency")
                return
            if name in visited:
                return
            visiting.add(name)
            for dep in dependencies.get(name, ()):
                visit(dep)
            visiting.remove(name)
            visited.add(name)
        requested_expressions = set().union(*(
            expression_names(expr) | expr.best_direct_terms for expr in stage_expressions.values() if expr
        ))
        for name in requested_expressions & dependencies.keys():
            visit(name)

        def expanded(expressions):
            required, visited = set(), set()
            pending = [expr for expr in expressions if expr is not None]
            while pending:
                expr = pending.pop()
                names = expression_names(expr) | expr.best_direct_terms
                required.update(names | expr.loss_attributes)
                for name in (names & parsed_terms.keys()) - visited:
                    visited.add(name)
                    pending.append(parsed_terms[name])
            return required - expression_terms.keys()

        known_losses = terms_by_family["loss"].keys() | loss_names
        sources = []
        for name, stage in stages.items():
            if not isinstance(stage, dict):
                continue
            active = stage.get("active_loss_terms")
            if isinstance(active, list):
                expressions = []
                for key in STAGE_EXPRESSIONS - {"_entrance"}:
                    owner = "default" if key in _INHERITED_STAGE_EXPRESSIONS and key not in stage else name
                    expressions.append(stage_expressions.get((owner, key)))
                omitted = (expanded(expressions) & known_losses) - set(active)
                if omitted:
                    errors.append(f"stages.{name}.active_loss_terms: expression dependencies omitted {sorted(omitted)}")

            # StageManager probes every later entrance against its current source.
            # A future target's oligomer-qualified variables can be absent there;
            # find_entrance_stage explicitly skips that gate until they exist.
            entrance = expanded([stage_expressions.get((name, "_entrance"))])
            target_oligos = {o.lstrip("-~") for o in (stage.get("oligo") or ()) if isinstance(o, str)}
            for source, supplied, source_oligos in sources:
                if supplied is None or (entrance & target_oligos) - source_oligos:
                    continue
                omitted = (entrance & known_losses) - supplied
                if omitted:
                    errors.append(f"stages.{name}._entrance: stages.{source}.active_loss_terms omits {sorted(omitted)}")
            if name == "default" or sources:
                oligos_for_stage = stage.get("oligo")
                if oligos_for_stage is None:
                    oligos_for_stage = (default_stage or {}).get("oligo")
                source_oligos = {o.lstrip("-~") for o in oligos_for_stage or () if isinstance(o, str)}
                sources.append((name, set(active) if isinstance(active, list) else None, source_oligos))
    else:
        errors.append("loss.expression_terms: expected a mapping")

    initializer = raw.get("initializer") or {}
    initializer_mode = ""
    try:
        initializer = resolve(cfg["initializer"], "initializer") or {}
        initializer_mode = normalize_initializer_mode(initializer.get("generator"))
        alias = initializer.get("mutator")
        if alias:
            if alias not in selected["mutator"]:
                errors.append(f"initializer.mutator: unavailable alias {alias!r}")
            else:
                from astrolabe.mutators.registry import MutatorRegistry
                effective = active_mutator_configs.get(alias)
                if effective is not None:
                    kind = str(effective["_type"]).lower()
                    if not MutatorRegistry.supports_structure_initialization(kind, effective):
                        variant = (f", multistate={effective.get('multistate', 'probability')!r}"
                                   if kind == "mpnn" else "")
                        errors.append(
                            f"initializer.mutator: {kind!r}{variant} "
                            "does not declare initialization from structure"
                        )
        if initializer_mode == "dplm":
            from astrolabe.initializers.config import dplm_runner_configuration
            dplm_runner_configuration(cfg, resolve=False)
        dplm_alias = initializer.get("dplm_alias")
        if dplm_alias and (dplm_alias not in selected["mutator"] or
                           str((terms_by_family["mutator"].get(dplm_alias) or {}).get("_type", "")).lower() != "dplm"):
            errors.append(f"initializer.dplm_alias: unavailable DPLM mutator {dplm_alias!r}")
        if initializer_mode == "rfd3":
            options = initializer.get("rfd3") or {}
            if not isinstance(options.get("chain_map"), dict) or not options["chain_map"]:
                errors.append("initializer.rfd3.chain_map must be non-empty")
            # normalize_construction_config already validates the resolved RFD3
            # sampling controls; preview options intentionally retain interpolations.
            if not alias and options.get("read_sequence_from_sequence_head", True) is not True:
                errors.append("RFD3 without a post-generator Mutator requires read_sequence_from_sequence_head=true")
        selection = raw.get("reference_selection")
        if selection is not None:
            from astrolabe.config.structure_reference_config import ReferenceSelectionConfig
            config = ReferenceSelectionConfig.from_raw(resolve(cfg["reference_selection"], "reference_selection"), raw.get("structure_references"))
            if config and config.reference_tmscore.enabled and any(kind == "sequence" for _alias, kind, _unused, _options in active_evaluators):
                errors.append("reference TM-score selection requires coordinate-producing Evaluators; sequence does not provide coordinates")
            if config and config.mode == "soft_select" and any(kind not in {"alphafold3", "protenix"} for _alias, kind, _unused, _options in active_evaluators):
                errors.append("reference soft_select requires an Evaluator that publishes candidate_scores (alphafold3 or protenix)")
            if config and config.hotspot_gate.enabled:
                parsed_hotspot = inspect_score_expression(
                    config.hotspot_gate.expression, "reference_selection.hotspot_gate.expression",
                    errors, qualified=qualified_references,
                )
                if parsed_hotspot is not None:
                    extra_expressions.append(("reference_selection.hotspot_gate.expression",
                                              config.hotspot_gate.expression, SCALAR))
        # Reference names are checked for all declared Mutator consumers before
        # their factories are allowed to initialize a native model.
        for _alias, _kind, options in active_mutators:
            seed = options.get("initial_structure_reference")
            if seed is not None:
                path = f"mutator.{_alias}.initial_structure_reference"
                references = raw.get("structure_references") or {}
                if search_target is not None:
                    errors.append(f"{path}: cannot combine with search; step-1 conditioning "
                                  "requires an ordinary trajectory with search omitted or null")
                elif cfg["mutator"].get("stack_pre_update") or any(
                    term.get("see_previous_mutations") is True for _, _, term in active_mutators
                ):
                    errors.append(f"{path}: cannot combine with stack_pre_update or "
                                  "see_previous_mutations; the reference requires the initial sequence")
                elif (raw.get("mutator") or {}).get("proposal_batch") is not None:
                    errors.append(f"{path}: cannot combine with mutator.proposal_batch; "
                                  "step-1 seed conditioning cannot span multi-step proposal batches")
                elif (_kind != "mpnn" or options.get("multistate", "probability") != "probability"
                        or options.get("backend") not in {"ligandmpnn", "proteinmpnn", "solublempnn"}):
                    errors.append(f"{path}: requires probability MPNN (ligandmpnn, proteinmpnn or solublempnn)")
                elif not isinstance(seed, str) or seed not in references:
                    errors.append(f"{path}: unknown structure reference {seed!r}")
                elif not references[seed].get("oligo"):
                    errors.append(f"{path}: structure_references.{seed}.oligo is required")
                elif oligos and references[seed]["oligo"] not in oligos:
                    errors.append(f"{path}: reference assembly is absent from stages: {references[seed]['oligo']}")
                elif references[seed].get("sequence_policy", "strict") != "strict":
                    errors.append(f"{path}: step-1 input requires strict sequence identity")
                elif options.get("structure_source") or options.get("supplemental_structures"):
                    errors.append(f"{path}: cannot combine with structure_source or supplemental_structures")
                elif ((active := _first_seed_assemblies(stages, _alias)) is not None
                      and active != [references[seed]["oligo"]]):
                    errors.append(f"{path}: step 1 requires one active assembly "
                                  f"{references[seed]['oligo']!r}, got {active}")
                elif preview_messages is not None:
                    preview_messages.append(f"MPNN {_alias} step=1 initial_structure_reference={seed}; "
                                            "step 0 evaluation unchanged")
            sources = options.get("supplemental_structures") or []
            sources = [sources] if isinstance(sources, str) else sources
            for source in sources:
                if source not in raw.get("structure_references", {}):
                    errors.append(f"mutator.{_alias}.supplemental_structures: unknown reference {source!r}")
    except (ValueError, TypeError, OmegaConfBaseException) as exc:
        errors.append(f"initializer/reference: {exc}")

    evaluator_terms = terms_by_family["evaluator"]
    evaluator_settings = raw.get("evaluator") or {}
    enabled = evaluator_settings.get("enabled_aliases") if isinstance(evaluator_settings, dict) else None
    evaluator_options = {alias: (kind, options) for alias, kind, _, options in active_evaluators}
    from astrolabe.evaluators.evaluation_metric_reference import PRODUCER_METRICS

    reference_kinds = {}
    for path, references in qualified_references.items():
        for ref in references:
            candidates = []
            capability_errors = []
            for family, terms in terms_by_family.items():
                if ref.producer_kind is not None and family != ref.producer_kind:
                    continue
                term = terms.get(ref.alias)
                if not isinstance(term, dict):
                    continue
                section = raw.get(family) or {}
                enabled_aliases = section.get("enabled_aliases") if isinstance(section, dict) else None
                if isinstance(enabled_aliases, list) and ref.alias not in enabled_aliases:
                    continue
                kind = str(term.get("_type", "")).strip().lower()
                if family == "evaluator":
                    active = evaluator_options.get(ref.alias)
                    if active is None:
                        continue
                    kind, options = active
                    if ref.oligomer not in oligos:
                        capability_errors.append(f"Evaluator publishes only stage oligomers {sorted(oligos)}")
                        continue
                    if kind == "rosetta_crystal":
                        from astrolabe.evaluators.rosetta_crystal_metrics import reference_error

                        if reason := reference_error(ref, options):
                            capability_errors.append(reason)
                            continue
                    elif ref.metric not in SCALAR_METRICS:
                        continue
                    elif (kind in {"sequence", "generated_structure", "bioemu2"}
                          or kind == "esmfold" and ref.metric == "iptm"):
                        capability_errors.append(f"{kind} does not publish this native confidence metric")
                        continue
                    candidates.append(family)
                elif family == "loss" and ref.metric == "value":
                    candidates.append(family)
                elif ref.metric in PRODUCER_METRICS.get((family, kind), ()):
                    candidates.append(family)
            if (ref.producer_kind in (None, "loss") and ref.alias in expression_values
                    and ref.metric == "value"):
                candidates.append("loss")
            elif (ref.producer_kind in (None, "loss") and ref.alias in loss_names
                  and ref.alias not in terms_by_family["loss"] and ref.metric == "value"):
                candidates.append("loss")
            if len(candidates) != 1:
                if candidates:
                    available = ', '.join(f"{kind}.{ref.alias}.{ref.oligomer}.{ref.metric}" for kind in candidates)
                    errors.append(f"{path}: {ref}: ambiguous producer; available full references: {available}")
                else:
                    detail = f"; {'; '.join(capability_errors)}" if capability_errors else ""
                    errors.append(f"{path}: {ref}: undefined/disabled producer or unverified metric publication capability{detail}")
                continue
            family = candidates[0]
            reference_kinds[ref] = family
            if oligos and ref.oligomer not in oligos and not (family == "loss" and ref.oligomer == "system"):
                errors.append(f"{path}: {ref}: unknown stage oligomer {ref.oligomer!r}")
            if family != "evaluator":
                if family == "mutator":
                    errors.append(
                        f"{path}: {ref}: the root candidate is scored before Mutator {ref.alias!r} "
                        "produces observations. A declared publication capability is not an available "
                        "root score; a bound root producer source is not yet supported."
                    )
                search_kind = str((raw.get("search") or {}).get("algorithm", "")).lower()
                if family == "mutator" and search_kind not in {"beam", "feynman_kac", "mcts"}:
                    errors.append(
                        f"{path}: {ref}: canonical producer publication requires the configured "
                        "search pipeline's typed System/Candidate/request binding; ordinary trajectory binding is pending"
                    )
                if family == "loss" and ref.alias in expression_values and ref.oligomer != "system":
                    errors.append(f"{path}: {ref}: expression Loss has only a system publication")
                if (family == "loss" and ref.alias not in expression_values
                        and loss_result_scopes.get(ref.alias) is None):
                    errors.append(f"{path}: {ref}: this Loss has no reviewed canonical publication scope")
                if ref.reference_state is not None or ref.replicate is not None:
                    errors.append(f"{path}: {ref}: state/replicate qualifiers require an Evaluator publication")
                if (family == "loss" and loss_result_scopes.get(ref.alias) == "aggregate"
                        and ref.oligomer != "system"):
                    errors.append(f"{path}: {ref}: aggregate-only Loss has no per-complex publication")
                if family == "loss":
                    if ref.sample is not None:
                        errors.append(f"{path}: {ref}: Loss results do not publish native samples")
                    reduction = "loss_result"
                    if ref.alias in expression_values:
                        reduction = "expression"
                    elif loss_result_scopes.get(ref.alias) == "object" and ref.oligomer == "system":
                        reduction = "mean_over_objects"
                    if ref.reduction not in (None, reduction) and ref.request_id is None:
                        errors.append(f"{path}: {ref}: expected Loss reduction {reduction!r}")
                    if ref.oligomer != "system" and ref.alias in active_losses and ref.request_id is None:
                        try:
                            targets = loss_oligomers(active_losses[ref.alias])
                        except ValueError:
                            continue  # Already reported by validate_loss_references.
                        if targets is not None and ref.oligomer not in targets:
                            errors.append(f"{path}: {ref}: Loss publishes only for {targets}")
                continue
            if evaluator_terms.get(ref.alias) is None:
                errors.append(f"{path}: {ref}: undefined evaluator alias {ref.alias!r}")
            elif isinstance(enabled, list) and ref.alias not in enabled:
                errors.append(f"{path}: {ref}: disabled evaluator alias {ref.alias!r}")
            if ref.metric in SCALAR_METRICS:
                kind, _options = evaluator_options.get(ref.alias, (None, {}))
                if ref.producer_kind == "evaluator" and (
                    kind in {"sequence", "generated_structure", "bioemu2", "rosetta_crystal", "dummy"}
                    or kind == "esmfold" and ref.metric == "iptm"
                ):
                    errors.append(f"{path}: {ref}: {kind} does not publish this native confidence metric")
                if ref.producer_kind is None and (
                    ref.scope != (None, None, None) or ref.sample is not None
                    or ref.request_id is not None or ref.definition is not None
                ):
                    errors.append(f"{path}: {ref}: legacy report scalar takes no qualifiers")
                elif ref.reference_state is not None or ref.replicate is not None:
                    errors.append(f"{path}: {ref}: no state/replicate publication for this scalar")
                continue
            kind, options = evaluator_options.get(ref.alias, (None, {}))
            if kind == "rosetta_crystal":
                from astrolabe.evaluators.rosetta_crystal_metrics import reference_error

                if (ref.producer_kind is not None or ref.sample is not None
                        or ref.request_id is not None or ref.definition is not None):
                    errors.append(f"{path}: {ref}: only the scoped Evaluator report is published")
                elif reason := reference_error(ref, options):
                    errors.append(f"{path}: {ref}: {reason}")
            else:
                errors.append(
                    f"{path}: {ref}: unsupported scalar metric; available: {', '.join(SCALAR_METRICS)}"
                )
    _check_stage_metric_references(stages, dependencies, qualified_references, errors,
                                   producer_kinds=reference_kinds, evaluator_options=evaluator_options)
    from astrolabe.config.structure_reference_config import REFERENCE_SCORE_SYMBOLS
    from astrolabe.evaluators.per_residue_scores import mutator_selector_expression_symbols
    errors.extend(validate_score_expressions(
        stages=stages, expression_terms=expression_values,
        loss_names=set(active_losses) | loss_names, oligomers=oligos,
        protomers=(reference_info.get("protomers") or raw.get("seqs") or {}),
        metric_references=qualified_references, extra_expressions=extra_expressions,
        loss_result_scopes=loss_result_scopes,
        reference_kinds=reference_kinds,
        runtime_symbols=REFERENCE_SCORE_SYMBOLS if raw.get("reference_selection") else (),
        decision_symbols=mutator_selector_expression_symbols(
            selected["mutator"], raw.get("seqs") or {}, raw.get("per_residue_scores") or {},
        ),
        required_loss_parameters={name: metadata.required_params for name, metadata in source_losses.items()
                                  if metadata.required_params and name not in active_losses},
        invalid_paths={f"stages.{name}.{field}" for (name, field), value in stage_expressions.items()
                       if value is None and stages[name].get(field) is not None},
    ))

    from astrolabe.config.structure_only_startup import validate_structure_only_scores
    errors.extend(validate_structure_only_scores(
        active_evaluators=active_evaluators, active_mutators=active_mutators,
        active_losses=active_losses,
        per_residue_scores=resolve(cfg.get("per_residue_scores", {}), "per_residue_scores"),
        stages=stages, expression_terms=expression_terms,
    ))

    check_paths = bool(resolve_environment and not raw.get("dry_run"))
    for alias, kind, _unused, options in active_evaluators:
        path = f"evaluator.evaluator_terms.{alias}"
        errors.extend(validate_backend_settings(
            "evaluator", kind, options, path=path, check_paths=check_paths,
            allow_unresolved=not resolve_environment,
            record_resource=record_backend_resource, resource_literals=resource_literals.get(path),
        ))
    for alias, kind, options in active_mutators:
        path = f"mutator.mutator_terms.{alias}"
        if str(kind).lower() == "rfd4":
            inverse = (options.get("generation") or {}).get("mode") == "inverse_folding"
            if raw.get("cyclization") or (raw.get("covalent_bonds") and not inverse):
                errors.append(f"{path}: RFD4 requires inverse_folding for covalent_bonds and cannot represent cyclization")
            sequence_only = (options.get("generation") or {}).get("output_kind") == "sequence_only"
            generation_options = options.get("generation") or {}
            size = generation_options.get("batch_size", 1)
            if type(size) is int and size > 1:
                search = raw.get("search") or {}
                if alias not in (search.get("proposal_mutator_cycle") or ()):
                    errors.append(f"{path}: generation.batch_size > 1 requires a serial beam proposal_mutator_cycle")
                if raw.get("covalent_bonds") or options.get("movable_ligand_selector"):
                    errors.append(f"{path}: batched proposals require a noncovalent, fixed ligand")
            excluded = generation_options.get("exclude_chains") or []
            if isinstance(excluded, (list, tuple)) and excluded:
                from astrolabe.utils.mmcif_ids import int_id_to_str_id
                assembly = options.get("assembly") or ""
                ids = [int_id_to_str_id(i + 1) for i in range(len(assembly))]
                if (not all(isinstance(c, str) for c in excluded) or raw.get("covalent_bonds")
                        or set(excluded) != set(ids[-len(excluded):])
                        or not set(excluded) <= set(options.get("target_chains") or [])):
                    errors.append(f"{path}: exclude_chains must name trailing fixed protein target chains")
            if sequence_only:
                if (raw.get("search") or {}).get("proposal_mutator_cycle") and options.get("bootstrap_structures") is not None:
                    errors.append(f"{path}: proposal_mutator_cycle requires the evaluated parent, not bootstrap_structures")
                if options.get("structure_source"):
                    errors.append(f"{path}: sequence_only cannot supply structure_source")
                if options.get("max_fixed_atom_rmsd") is not None:
                    errors.append(f"{path}: sequence_only requires max_fixed_atom_rmsd: null (record_only)")
                for name, backend, _, evaluator_options in active_evaluators:
                    if str(backend).lower() == "generated_structure":
                        errors.append(f"{path}: sequence_only cannot supply a generated_structure evaluator")
                    if str(backend).lower() == "rf3" and (evaluator_options.get("template_selection") != []
                            or evaluator_options.get("require_untemplated_sequence") is not True):
                        errors.append(f"{path}: sequence_only requires RF3 template_selection: [] and require_untemplated_sequence: true")
            if inverse and (raw.get("covalent_bonds") or sequence_only):
                for name, backend, _, evaluator_options in active_evaluators:
                    if str(backend).lower() == "rf3" and "sample_scoring" in evaluator_options:
                        errors.append(f"evaluator.evaluator_terms.{name}: RF3 sample_scoring is not supported")
        errors.extend(validate_backend_settings(
            "mutator", kind, options, path=path, check_paths=check_paths,
            allow_unresolved=not resolve_environment,
            record_resource=record_backend_resource, resource_literals=resource_literals.get(path),
        ))
    if initializer_mode == "rfd3" and isinstance(initializer.get("rfd3"), dict):
        errors.extend(validate_backend_settings(
            "initializer", "rfd3", initializer["rfd3"],
            path="initializer.rfd3", check_paths=check_paths,
            allow_unresolved=not resolve_environment,
            record_resource=record_backend_resource,
        ))

    for key, minimum in (("steps", 0), ("repeats", 1)):
        if key not in cfg:
            continue
        try:
            value = resolve(cfg[key], key)
            if type(value) is not int or value < minimum:
                errors.append(f"{key}: expected an integer >= {minimum}")
        except Exception as exc:
            errors.append(f"{key}: {exc}")
    if "seed" in cfg:
        try:
            seed = cfg["seed"]
            if seed is not None and (type(seed) is not int or not 1 <= seed <= 2**32 - 1):
                errors.append("seed: expected null or an integer in [1, 2**32 - 1]")
        except Exception as exc:
            errors.append(f"seed: {exc}")

    from astrolabe.design.refinement_execution import validate_evaluator_isolation
    from astrolabe.config.evaluator_startup import initialization_options, validate_independent_plan
    from astrolabe.config.mutator_config import validate_proposal_batch
    evaluator_isolation_preview = None
    try:
        # Native refinement evaluates only the alias selected by its static stage.
        if search_target in {
            SearchAlgorithm.BEAM,
            SearchAlgorithm.FEYNMAN_KAC,
            SearchAlgorithm.MCTS,
        } and default_evaluator_kind is not None:
            evaluator_isolation_preview = validate_evaluator_isolation(
                cfg.search.get("execution", {}),
                alias=default_evaluator_alias,
                kind=default_evaluator_kind,
                options=next(
                    (options for alias, _kind, _raw, options in active_evaluators
                     if alias == default_evaluator_alias),
                    {},
                ),
            )
        validate_proposal_batch(
            raw, stages, terms_by_family["mutator"], terms_by_family["evaluator"],
            effective_mutators={alias: options for alias, _kind, options in active_mutators},
            effective_evaluators={alias: options for alias, _kind, _raw, options in active_evaluators},
        )
        _workers, initialization_seed = initialization_options(cfg.get("evaluator", {}))
        validate_independent_plan(active_evaluators, initialization_seed)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    if errors:
        raise StartupValidationError("Startup configuration errors:\n- " + "\n- ".join(dict.fromkeys(errors)))
    from astrolabe.core.structure_chemistry import validate_declared_source_config

    try:
        source_messages = validate_declared_source_config(
            cfg, active_evaluators, active_mutators, stages, record=record_declared_source,
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise StartupValidationError(f"Declared structure source: {exc}") from exc
    if preview_messages is not None:
        preview_messages.extend(source_messages)
    from astrolabe.selectors.requirements import selected_selector_backends, selector_conditional_software

    selector_usage = {**raw, "stages": stages, "initializer": initializer}
    try:
        selector_backends = selected_selector_backends(cfg, selector_usage)
    except ValueError as exc:
        raise StartupValidationError(f"Startup configuration errors:\n- {exc}") from exc
    from astrolabe.runtime.runtime_usage import RuntimeUsage, live_pose_consumers, pyrosetta_consumers, selected_losses

    loss_usage = {
        **selector_usage,
        "loss": {**loss_section, "loss_terms": active_losses, "expression_terms": expression_values},
    }
    _, implicit_losses = selected_losses(loss_usage)
    usage = RuntimeUsage(
        evaluator_terms={alias: options for alias, _, _, options in active_evaluators},
        mutator_terms={alias: options for alias, _, options in active_mutators},
        loss_terms=active_losses, implicit_loss_names=implicit_losses,
    )
    if cfg.get("skip_complex_poses") is True:
        consumers = live_pose_consumers(cfg, usage)
        if consumers:
            raise StartupValidationError(
                "skip_complex_poses=true suppresses the live Pose required by "
                + ", ".join(consumers) + "; set skip_complex_poses=false for this definition."
            )
    if check_dependencies:
        from astrolabe.structure_processors.hole_assets import direct_hole_requirements, require_hole_assets
        from astrolabe.config.startup_dependencies import (
            check_core_runtime_dependencies, check_selector_dependencies, check_pyrosetta_dependency,
            check_startup_dependencies,
        )
        check_pyrosetta_dependency(pyrosetta_consumers(cfg, usage))
        for requirement in direct_hole_requirements(cfg, active_losses, implicit_losses):
            require_hole_assets(requirement["consumer"], requirement["assets"])
        check_selector_dependencies(selector_backends)
        check_startup_dependencies(loss_usage)
        if require_inputs:
            check_core_runtime_dependencies()
    if preview_messages is not None:
        if evaluator_isolation_preview is not None:
            preview_messages.append(evaluator_isolation_preview)
        preview_messages.extend(
            f"CONDITIONAL {component['name']}  ({component['reason']})"
            for component in selector_conditional_software(selector_backends)
        )
    from astrolabe.config.task_references import unlocked_cys_warnings
    for message in unlocked_cys_warnings(reference_info, raw.get("cyclization")):
        logging.warning("%s", message)
        if preview_messages is not None:
            preview_messages.append(f"WARNING {message}")
    return active_losses

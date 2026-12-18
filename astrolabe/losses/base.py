from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import contextvars
import copy
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import PurePath
from typing import TYPE_CHECKING, Dict, List, Any, Literal

import numpy as np
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    bind_runtime_context,
    is_isolated_runtime_context,
    resolve_runtime_context,
    use_runtime_context,
)
from astrolabe.evaluators.evaluation_metric_reference import (
    EvaluatorMetricReferenceError, parse_score_expression,
)
from astrolabe.config.expression_typecheck import parse_expression
from astrolabe.evaluators.evidence import resolve_evaluation_scalar
from astrolabe.evaluators.contract import Metric, SampleKey
from astrolabe.evaluators.scores import ScoreObservation, ScoreOrigin, Scores
from astrolabe.config.loss_config import (
    INTRINSIC_PARAMS, PAIR_PAE_LOSSES, SAMPLE_SELECTOR_LOSSES, TMSCORE_LOSSES,
    loss_needs_sample_evidence, loss_oligomers, loss_parameter_errors,
    resolve_sample_loss_selectors, resolve_tmscore_selectors,
)
from astrolabe.losses.utils import LossRegistry
from astrolabe.evaluators.score_contributions import (
    score_contributions_from_runtime_config,
    score_contributions_to_snapshot,
)
from astrolabe.selectors.backends import HOLE
from astrolabe.selectors.frozen_reference import frozen_references_active
from astrolabe.selectors.spec import SAMPLE
from astrolabe.config.stage_config import expression_text
from astrolabe.profiling.stages import stage_span
from astrolabe.selectors.utils import selector_backends
from astrolabe.utils.log_events import event_span, summarize_event_items

if TYPE_CHECKING:
    from astrolabe.design.stage_manager import StageState

# Global registry instance
loss_registry = LossRegistry()
logger = logging.getLogger(__name__)
DYNAMIC_BINDING_SITE_LOSS = "dynamic_binding_site_allowed_min_dist"
_LOSS_WORKERS_ENV = "ASTROLABE_LOSS_WORKERS"


def _resolve_loss_workers(parallel_count: int) -> int:
    """Resolve bounded worker thread count for independent loss terms."""
    if parallel_count < 2:
        return 1
    raw = os.environ.get(_LOSS_WORKERS_ENV)
    if raw is None or not raw.strip():
        default_workers = min(4, os.cpu_count() or 1)
        return min(default_workers, parallel_count)
    try:
        requested = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_LOSS_WORKERS_ENV} must be a positive integer, got {raw!r}"
        ) from exc
    if requested < 1:
        raise ValueError(f"{_LOSS_WORKERS_ENV} must be >= 1, got {raw!r}")
    return min(requested, parallel_count)


@dataclass
class _PreparedLossSpec:
    index: int
    loss_name: str
    spec: str
    loss_func: Any
    metadata: Any
    definition: str | None
    requested_oligomers: list[Any]
    call_params: dict[str, Any]
    sample_loss: bool
    this_eval_result: Any
    oligo: str | None
    no_matching_object: bool
    thread_safe: bool
    needs_selector_context: bool


@dataclass
class _LossOutcome:
    """One loss term's isolated result, error and measured duration."""

    scores: Any = None
    error: BaseException | None = None
    skipped: bool = False
    duration_ns: int = 0


LossRuntimeContext = ActiveRuntimeContext
resolve_loss_runtime_context = resolve_runtime_context
use_loss_runtime_context = use_runtime_context


@dataclass(frozen=True)
class ScoreBinding:
    """Process-local extraction identity; never a durable Score receipt."""

    run_id: str
    configuration: Any
    working_sequences: Any
    dynamic_binding_site: Any
    raw_identity: Any = None
    tmscore_templates: tuple = ()


@dataclass(frozen=True)
class LossMeasurement:
    """Typed result of one configured loss term at an explicit object scope.

    The registry declares the returned value's unit; unreviewed units remain
    unknown. Source measurements retain their own units on ScoreObservation.
    A sample stays unset unless the loss implementation returns a bound native
    sample, so an aggregate is never presented as a per-sample observation.
    """

    term: str
    producer: str
    object_id: str | None
    sample: SampleKey | None
    unit: str
    scope: Literal["object", "aggregate"]
    status: Literal["present", "partial", "unavailable", "failed"]
    value: float | None
    reason: str | None = None

    def record(self) -> dict[str, Any]:
        return asdict(self)


class LossMeasurementUnavailable(ValueError):
    def __init__(self, measurement: LossMeasurement):
        self.measurement = measurement
        super().__init__(
            f"Loss term {measurement.term!r} is {measurement.status}: "
            f"producer={measurement.producer!r}, object={measurement.object_id!r}, "
            f"sample={measurement.sample!r}, scope={measurement.scope!r}, "
            f"unit={measurement.unit!r}, reason={measurement.reason or 'not reported'}"
        )


def _loss_scalar(raw):
    """Only a finite real scalar is a measurement, never a length-one axis."""
    if raw is None:
        return None
    try:
        value = np.asarray(raw)
        if value.ndim or value.dtype.kind not in "iuf":
            return None
        scalar = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return scalar if math.isfinite(scalar) else None


def _clamp(x, lo, hi):
    if not all(math.isfinite(value) for value in (x, lo, hi)):
        raise ValueError(f"clamp requires finite x, lo and hi, got x={x!r}, lo={lo!r}, hi={hi!r}")
    if not lo <= hi:
        raise ValueError(f"clamp requires lo <= hi, got lo={lo!r}, hi={hi!r}")
    return min(max(x, lo), hi)


def _loss_measurements(item, scores):
    """Build one receipt for the event, expression context and publication."""
    def measurement(raw, object_id=None):
        value = _loss_scalar(raw)
        status, reason = "present", None
        if raw is None:
            status = "unavailable"
            reason = ("no_matching_evaluation_object" if item.no_matching_object
                      else "no_loss_value_for_object" if object_id is not None
                      else "no_loss_measurement")
        elif value is None:
            status, reason = "failed", "non_scalar_or_non_finite_result"
        return LossMeasurement(
            term=item.loss_name, producer=item.spec, object_id=object_id, sample=None,
            unit=item.metadata.unit, scope="object" if object_id is not None else "aggregate",
            status=status, value=value, reason=reason,
        )

    if not isinstance(scores, dict):
        return measurement(scores), {}
    objects = {
        str(key): measurement(scores.get(key), str(key)).record()
        for key in item.requested_oligomers or scores
    }
    observed = [row["value"] for row in objects.values() if row["status"] == "present"]
    aggregate = measurement(np.mean(observed) if observed else None)
    if any(row["status"] == "failed" for row in objects.values()):
        aggregate = replace(aggregate, status="failed", reason="invalid_object_result")
    elif observed and len(observed) != len(objects) and aggregate.status == "present":
        aggregate = replace(aggregate, status="partial", reason="incomplete_object_coverage")
    return aggregate, objects


def scoped_score_observations(
    scores: Scores,
    metric: str,
    object_id: str,
    *,
    scope: str,
    producer: str | None = None,
    request_id: str | None = None,
    sample: SampleKey | None = None,
    chain_summary: bool = False,
) -> tuple[ScoreObservation, ...]:
    """Read a score only through its declared scope and provenance.

    Chain summaries have their own typed producer because they are not residue
    pairs. Lists in an evaluation view remain unbound to samples; a requested
    native sample therefore returns no match instead of being paired by index.
    """
    if not isinstance(scores, Scores):
        raise TypeError("Loss score inputs must use the typed Scores contract")
    if scope not in scores.scopes:
        raise ValueError(f"Unknown score scope {scope!r}")
    chain_metrics = (scores.overall.chain_pair_metrics or {}).get(object_id, {})
    if chain_summary and scope != "overall":
        raise ValueError("Chain summaries belong to the overall scope")
    if scope == "overall" and (chain_summary or metric in chain_metrics):
        status = scores.availability.get((metric, object_id))
        if status not in (None, "present"):
            raise ValueError(f"{metric}/{object_id}: chain summary is {status}")
        observations = scores.overall.chain_observations(metric, object_id)
        records = tuple(
            item for item in observations
            if (producer is None or item.producer == producer)
            and (request_id is None or item.request_id == request_id)
            and (sample is None or item.sample == sample)
        )
    else:
        records = scores.observations(
            scope, metric, object_id, producer=producer, request_id=request_id, sample=sample
        )
    if len({(record.producer, record.request_id) for record in records}) > 1:
        raise ValueError(f"{metric}/{object_id}: ambiguous producer or request")
    for record in records:
        if record.status != "present":
            raise ValueError(f"{metric}/{object_id}: observation is {record.status}")
    return records


class _ScoreContext(dict):
    """Keep dispatch evidence separate from legacy score/report keys."""

    def __init__(self, values=(), *, evaluation_records=(), bound_scores=None):
        super().__init__(values)
        self.evaluation_records = getattr(values, "evaluation_records", evaluation_records)
        self.bound_scores = getattr(values, "bound_scores", bound_scores)
        self.publication_binding = getattr(values, "publication_binding", None)
        self.loss_measurements = getattr(values, "loss_measurements", {})
        self.loss_reference_definitions = dict(getattr(values, "loss_reference_definitions", {}))
        self.expression_results = dict(getattr(values, "expression_results", {}))
        self.loss_publication = getattr(values, "loss_publication", {
            "status": "pending", "reason": "explicit_candidate_or_proposal_binding_required",
        })

    def copy(self):
        result = type(self)(self)
        result.loss_measurements = self.loss_measurements
        return result

    @classmethod
    def from_evaluation(cls, values, evaluation, *, loss_measurements=None):
        records = tuple(getattr(evaluation, "evaluation_records", None) or ())
        result = cls(values, evaluation_records=records, bound_scores=evaluation)
        result.loss_measurements = dict(loss_measurements or {})
        result.loss_reference_definitions = dict.fromkeys(result.loss_measurements)
        return result


def _evaluate_score_expression(expression, env, context, globals_):
    parsed = parse_score_expression(expression)
    from astrolabe.evaluators.evaluation_metric_reference import loss_reference_aliases

    explicit_loss_aliases = loss_reference_aliases(parsed, getattr(env, "loss_measurements", {}))
    bare_names = {node.id for node in ast.walk(parse_expression(expression_text(expression)))
                  if isinstance(node, ast.Name)}
    for name in parsed.names:
        if name in explicit_loss_aliases and name not in bare_names:
            continue  # An object reference validates its own published status.
        record = getattr(env, "loss_measurements", {}).get(name)
        if record is not None and record["aggregate"]["status"] != "present":
            raise LossMeasurementUnavailable(LossMeasurement(**record["aggregate"]))
    from astrolabe.evaluators.evaluation_metric_reference import resolve_score_scalar

    resolver = functools.partial(
        resolve_score_scalar, getattr(env, "bound_scores", None),
        loss_definitions=getattr(env, "loss_reference_definitions", None),
        loss_binding=getattr(env, "publication_binding", None),
    )
    value = parsed.evaluate(globals_, context, resolver)
    if isinstance(value, (float, complex, np.number)) and _loss_scalar(value) is None:
        raise ValueError(f"Score expression {expression!r} did not produce a finite real value")
    return value


def extract_loss_terms(
    expressions: List[str], excluded_terms: None | List[str] = None, *, loss_aliases=(),
) -> List[str]:
    """Extract unique loss terms from expressions, including attribute accesses."""
    included_terms = set()
    for expr in expressions:
        if expr:
            parsed = parse_score_expression(expr)
            from astrolabe.evaluators.evaluation_metric_reference import score_expression_names

            included_terms.update(score_expression_names(parsed, loss_aliases) - {"best"})
            included_terms.update(parsed.loss_attributes)
    if excluded_terms:
        included_terms -= set(excluded_terms)
    return list(included_terms)


def extract_best_namespace_terms(expr):
    """Extract leaf metric names referenced through the `best` namespace."""
    if not expr:
        return set()
    tree = parse_expression(expression_text(expr))
    chains: list[tuple[str, ...]] = []

    def _attribute_chain(node: ast.Attribute) -> tuple[str, ...] | None:
        parts: list[str] = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        parts.append(current.id)
        return tuple(reversed(parts))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        chain = _attribute_chain(node)
        if chain is not None and len(chain) >= 2 and chain[0] == "best":
            chains.append(chain)

    leaves: set[str] = set()
    for chain in chains:
        is_prefix = any(
            len(other) > len(chain) and other[: len(chain)] == chain
            for other in chains
        )
        if not is_prefix:
            leaves.add(chain[-1])
    return leaves


def build_loss_specs(
    names,
):
    return {
        name: (name, loss_registry.get_function(name), {})
        for name in names
        if name in loss_registry.valid_losses
    }


def _freeze_cache_value(value):
    if isinstance(value, np.ndarray):
        if (type(value) is not np.ndarray or value.dtype.hasobject
                or value.dtype.fields or value.dtype.metadata):
            raise TypeError("Array has no complete score cache identity")
        return ("ndarray", value.dtype.str, value.shape,
                hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, np.generic):
        if value.dtype.hasobject or value.dtype.fields or value.dtype.metadata:
            raise TypeError("Scalar has no complete score cache identity")
        return ("numpy-scalar", value.dtype.str, value.tobytes())
    if isinstance(value, PurePath):
        return ("path", type(value).__name__, str(value))
    if isinstance(value, DictConfig):
        value = dict(value)
    if isinstance(value, dict):
        return ("dict", frozenset(
            (_freeze_cache_value(key), _freeze_cache_value(item))
            for key, item in value.items()
        ))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze_cache_value(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (type(value).__name__, frozenset(_freeze_cache_value(item) for item in value))
    if isinstance(value, (str, int, float, bool, type(None))):
        return (type(value).__name__, value)
    raise TypeError("Opaque parameters do not have a score cache identity")


def project_loss_context(loss_computer, terms, assemblies):
    """Project one Loss evaluation for reports and scalar/vector consumers.

    The measurement owns availability and the value. Only callers predating
    measurement records can supply a plain mapping as their sole evidence.
    """
    names = tuple(getattr(loss_computer, "loss_names", ()) or ())
    measurements = getattr(terms, "loss_measurements", None)

    def values_for(assembly):
        result = {}
        for name in names:
            if measurements is None:
                flat = terms if assembly is None else terms.get(assembly, {})
                value = _loss_scalar(flat.get(name)) if isinstance(flat, Mapping) else None
            else:
                record = measurements[name]
                leaf = record["aggregate"] if assembly is None else record["objects"].get(assembly)
                if leaf is None or leaf["status"] != "present":
                    continue
                if leaf["term"] != name or leaf["object_id"] != assembly:
                    raise ValueError(f"Loss {name!r} measurement belongs to another term or object")
                value = _loss_scalar(leaf["value"])
                if value is None:
                    raise ValueError(f"Loss {name!r} has no finite scalar for {assembly!r}")
            if value is not None:
                result[name] = value
        return result

    return {
        "mean": values_for(None),
        "by_assembly": {assembly: row for assembly in assemblies if (row := values_for(assembly))},
        "measurements": copy.deepcopy(measurements or {}),
        "publication": copy.deepcopy(getattr(terms, "loss_publication", None)),
        "binding": copy.copy(getattr(terms, "publication_binding", None)),
    }


class LossEngine:
    """Enhanced loss computer using registry-based loss functions."""

    def __init__(
        self,
        loss_config: Dict[str, Any],
        runtime_context=None,
        validate_config: bool = True,
    ):
        # Ensure registry-backed loss modules are imported so their decorators run.
        # Best-effort: many modules depend on optional heavy deps (pyrosetta, rdkit, ...).
        try:  # pragma: no cover - import side effects
            import astrolabe.losses  # noqa: F401
        except Exception:
            pass
        self.registry = loss_registry
        self.runtime_context = resolve_runtime_context(runtime_context)
        self.defined_losses = loss_config.get("loss_terms", {}) or {}
        self.expression_terms = (
            loss_config.get("expression_terms", {}) or {}
        )
        self.active_loss_terms = None
        self.stage_state: StageState | None = None
        self._last_loss_measurements: dict[str, LossMeasurement] = {}
        self._last_loss_measurement_records: dict[str, dict[str, Any]] = {}

    def needs_sample_loss_evidence(self, oligomers) -> bool:
        # A later stage's entrance expression can read the current evaluation
        # using a term outside the current stage's active loss specs.
        states = set(oligomers)
        defined_loss_terms = {
            alias for alias, cfg in (self.defined_losses or {}).items() if cfg is not None
        }
        for alias in self.defined_losses:
            try:
                if loss_needs_sample_evidence(self.defined_losses[alias], states):
                    return True
            except (ValueError, OmegaConfBaseException):
                # An unused alias can contain unresolved site settings. Its
                # owning stage validates it before use, not this dispatch.
                if self.active_loss_terms is not None and alias not in self.active_loss_terms:
                    continue
                raise
        param_free = set(self.registry.param_free_losses)
        implicit_candidates = set()
        for loss_name in (getattr(self, "loss_specs", None) or {}):
            if loss_name not in defined_loss_terms and loss_name in param_free:
                implicit_candidates.add(loss_name)
        if self.active_loss_terms is not None:
            for loss_name in self.active_loss_terms:
                if loss_name not in defined_loss_terms and loss_name in param_free:
                    implicit_candidates.add(loss_name)
        stage_manager = getattr(getattr(self.runtime_context, "components", None), "stage_manager", None)
        if stage_manager is not None:
            entrances = [
                entrance
                for unit in (getattr(stage_manager, "stage_args", None) or {}).values()
                for entrance in (getattr(unit, "_entrance", None),)
                if isinstance(entrance, str) and entrance.strip()
            ]
            if entrances:
                try:
                    used_expr_terms = self._ordered_expression_terms_for_expressions(entrances)
                except (ValueError, KeyError):
                    used_expr_terms = ()
                entrance_losses = extract_loss_terms(
                    expressions=[*entrances, *(self.expression_terms[name] for name in used_expr_terms)],
                    excluded_terms=list(self.expression_terms.keys()),
                    loss_aliases=defined_loss_terms | set(self.expression_terms) | set(self.registry.valid_losses),
                )
                for loss_name in entrance_losses:
                    if loss_name not in defined_loss_terms and loss_name in param_free:
                        implicit_candidates.add(loss_name)
        for loss_name in implicit_candidates:
            if loss_needs_sample_evidence({"_type": loss_name}, states):
                return True
        return False

    def setup(
        self,
        weighted_score_expression,
        early_stopping,
        acceptance_threshold,
        acceptance_gate=None,
        validate_config: bool = True,
        prefix_early_stopping=None,
        active_loss_terms: List[str] | None = None,
        stage_state: "StageState | None" = None,
    ):
        # `loss_specs` can change across stages; invalidate any cached score extraction
        # results so the next call recomputes with the updated registry specs.
        self._clear_score_cache()
        self.active_loss_terms = (
            set(active_loss_terms) if active_loss_terms is not None else None
        )
        self.stage_state = stage_state
        self._last_loss_measurements = {}
        self._last_loss_measurement_records = {}

        # Store expressions
        (
            self.weighted_score_expression,
            self.early_stopping,
            self.acceptance_threshold,
            self.acceptance_gate,
            self.prefix_early_stopping,
        ) = (
            weighted_score_expression,
            early_stopping,
            acceptance_threshold,
            acceptance_gate,
            prefix_early_stopping,
        )
        required_expression_terms = self._ordered_expression_terms_for_expressions(
            [
                self.weighted_score_expression,
                self.early_stopping,
                self.acceptance_threshold,
                self.acceptance_gate,
                self.prefix_early_stopping,
            ]
        )
        included_loss_terms = extract_loss_terms(
            expressions=[
                self.early_stopping,
                self.acceptance_threshold,
                self.acceptance_gate,
                self.prefix_early_stopping,
                self.weighted_score_expression,
                *[
                    self.expression_terms[name]
                    for name in required_expression_terms
                ],
            ],
            excluded_terms=list(self.expression_terms.keys()),
            loss_aliases=set(self.defined_losses) | set(self.expression_terms) | set(self.registry.valid_losses),
        )
        included_loss_terms.extend(
            extract_best_namespace_terms(self.prefix_early_stopping)
        )
        # Treat explicit `null` loss entries as disabled (useful for overlays).
        defined_loss_terms = {
            k for k, v in (self.defined_losses or {}).items() if v is not None
        }
        # Explicitly defined loss terms should always be computed so they can be
        # referenced outside of the main weighted score expression (e.g. for
        # predocker conditions or debug logging).
        required_loss_terms = set(included_loss_terms) | defined_loss_terms
        if self.active_loss_terms is not None:
            unknown = self.active_loss_terms - (
                defined_loss_terms | set(self.registry.valid_losses)
            )
            if unknown:
                raise ValueError(f"Unknown active_loss_terms: {sorted(unknown)}")
            self._validate_active_loss_dependencies(included_loss_terms)
            required_loss_terms = self.active_loss_terms
        overlap = set(self.expression_terms).intersection(required_loss_terms)
        if overlap:
            raise ValueError(f"Ambiguous Loss and expression aliases: {sorted(overlap)}")
        # todo for those losses that have no required params, we can use loss name directly
        self.parsed_defined_losses = self._parse_loss_specs({
            name: self.defined_losses[name]
            for name in self.defined_losses
            if name in required_loss_terms
        })

        self.loss_specs = build_loss_specs(
            required_loss_terms.intersection(set(self.registry.param_free_losses))
        )
        self.loss_specs.update(
            {
                loss_name: self.parsed_defined_losses.get(loss_name)
                for loss_name in required_loss_terms.intersection(
                    self.parsed_defined_losses.keys()
                )
            }
        )

        # intersect with defined losses and registered losses
        self.included_loss_terms = list(
            required_loss_terms.intersection(
                defined_loss_terms | set(self.registry.valid_losses)
            )
        )

        # Parse loss specifications
        self.loss_names = list(self.loss_specs.keys())

        missing = sorted(set(self.included_loss_terms) - set(self.loss_names))
        if missing:
            raise ValueError(
                f"Define loss terms {missing} with their required parameters in loss.loss_terms."
            )

    def objective_configuration(self):
        """Return the definitions used by the current stage's objective."""
        expressions = self._ordered_expression_terms_for_expressions([
            self.weighted_score_expression,
            self.early_stopping,
            self.acceptance_threshold,
            self.acceptance_gate,
            self.prefix_early_stopping,
        ])
        definitions = {}
        for name in self.parsed_defined_losses:
            config = self.defined_losses[name]
            definitions[name] = (
                OmegaConf.to_container(config, resolve=True)
                if OmegaConf.is_config(config) else config
            )
        return {
            "losses": sorted(self.loss_names),
            "definitions": definitions,
            "expressions": {name: self.expression_terms[name] for name in expressions},
        }

    def _parse_loss_specs(
        self,
        loss_names: Dict[str, DictConfig],
    ) -> Dict[str, Dict[str, Any]]:
        """Parse loss specifications from configuration."""
        specs = {}

        for loss_name in loss_names:
            if loss_names[loss_name] is None:
                continue

            path = f"loss.loss_terms.{loss_name}"
            params = dict(copy.deepcopy(loss_names[loss_name]))
            spec_string = params.pop("_type", None)
            if not isinstance(spec_string, str) or not spec_string.strip():
                raise ValueError(f"{path}._type: expected a registered loss name")
            try:
                metadata = self.registry.get_metadata(spec_string)
            except ValueError as exc:
                raise ValueError(f"{path}._type: unknown loss {spec_string!r}") from exc
            issues = list(loss_parameter_errors(
                params, path=path, kind=spec_string,
                required=metadata.required_params, optional=metadata.optional_params,
            ))
            if issues:
                raise ValueError("\n".join(issues))
            field = "_for" if "_for" in params else "oligomer_specific"
            try:
                oligomers = loss_oligomers(params)
            except ValueError as exc:
                raise ValueError(f"{path}.{field}: {exc}") from exc
            if spec_string in SAMPLE_SELECTOR_LOSSES:
                try:
                    _, selectors = resolve_sample_loss_selectors(spec_string, loss_names[loss_name])
                except (ValueError, OmegaConfBaseException) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                params.pop("selector_mode", None)
                params.update(selectors)
            params.pop("_for", None)
            if oligomers is not None:
                params["oligomer_specific"] = oligomers
            specs[loss_name] = (
                spec_string,
                self.registry.get_function(spec_string),
                params,
            )

        return specs

    def _event_context(self) -> tuple[str | None, int]:
        stage_manager = self.runtime_context.components.stage_manager
        stage_name = (
            self.stage_state.stage_name
            if self.stage_state is not None
            else getattr(stage_manager, "current_stage", None)
        )
        return stage_name, self.runtime_context.current_run_state.step

    @staticmethod
    def _input_binding(scores):
        from astrolabe.design.native_flow import native_loss_binding

        # The active owner validates its live candidate. Outside that scope a
        # restored admission is authoritative; a historical row alone is not.
        binding = native_loss_binding(scores)
        return binding if binding is not None else getattr(scores, "loss_input_binding", None)

    def compute_loss(self, eval_result: Scores, runtime_config, *, candidate_id=None,
                     proposal_id=None, system_id=None, request_id=None):
        """Compute loss and record one aggregate execution unit."""
        if not isinstance(eval_result, Scores):
            raise TypeError("LossEngine requires the canonical scoped Scores contract")
        owned_binding = self._input_binding(eval_result)
        if owned_binding is not None:
            supplied = dict(candidate_id=candidate_id, system_id=system_id, request_id=request_id)
            if proposal_id is not None or any(
                value is not None and value != owned_binding[name]
                for name, value in supplied.items()
            ):
                raise ValueError("Loss identities differ from the admitted ordinary Candidate/request")
            candidate_id, system_id, request_id = (
                owned_binding[name] for name in ("candidate_id", "system_id", "request_id")
            )
        stage, step = self._event_context()
        with event_span(
            logger=logger,
            component="loss_engine",
            alias=self.__class__.__name__,
            stage=stage,
            step=step,
            detail="compute_loss",
        ) as span:
            binding = None
            if any(value is not None for value in (candidate_id, proposal_id, system_id, request_id)):
                binding = dict(candidate_id=candidate_id, proposal_id=proposal_id,
                               system_id=system_id, request_id=request_id)
                eval_result.validate_loss_input(**binding)
                eval_result.score_reference_candidate_id = candidate_id
            weighted_score, total_env = self._compute_loss(eval_result, runtime_config, binding=binding)
            if binding is not None:
                self.publish_results(eval_result, total_env, weighted_score, **binding)
            span.finish(
                result="aggregate",
                weighted_score=weighted_score,
                score_terms=len(total_env),
            )
            return weighted_score, total_env

    def _compute_loss(self, eval_result, runtime_config, *, binding=None):
        per_oligo_scores, per_terms_score = self._extract_scores_with_registry(
            eval_result
        )
        default_symbols = self._default_expression_symbols()
        reference_symbols = self._reference_gate_symbols(runtime_config)
        contribution_symbols = self._runtime_score_contribution_symbols(runtime_config)
        total_env = _ScoreContext.from_evaluation({
            **default_symbols,
            **per_oligo_scores,
            **per_terms_score,
        }, eval_result, loss_measurements=self._last_loss_measurement_records)
        total_env.publication_binding = binding
        if binding is not None:
            # References in this round's expressions must see this round's
            # measurements, including explicit missing statuses, before use.
            self.publish_results(eval_result, total_env, None, **binding)
        self._merge_reference_symbols(total_env, reference_symbols)
        self._merge_score_contribution_symbols(total_env, contribution_symbols)
        required_expression_terms = self._ordered_expression_terms_for_expressions(
            [
                self.weighted_score_expression,
                self.early_stopping,
                self.acceptance_threshold,
                self.acceptance_gate,
                self.prefix_early_stopping,
            ]
        )
        expr_values = self._evaluate_expression_terms(
            total_env, self._basic_operations(), term_names=required_expression_terms
        )
        for key, value in expr_values.items():
            per_terms_score[key] = value
        total_env.update(expr_values)
        return self.weighted_score(total_env, self.weighted_score_expression), total_env

    def eval_score(self, eval_result: Scores, score_expression) -> float:
        if not isinstance(eval_result, Scores):
            raise TypeError("Stage score expressions require the canonical scoped Scores contract")
        per_oligo_scores, per_terms_score = self._extract_scores_with_registry(
            eval_result
        )
        default_symbols = self._default_expression_symbols()
        total_env = _ScoreContext.from_evaluation(
            {**default_symbols, **per_oligo_scores, **per_terms_score}, eval_result,
            loss_measurements=self._last_loss_measurement_records,
        )
        self._bind_context_publication(eval_result, total_env)
        return self.weighted_score(total_env, score_expression)

    def _bind_context_publication(self, scores, context):
        """Publish measured terms before Stage consumes qualified Loss references."""
        binding = self._input_binding(scores)
        if binding is not None:
            context.publication_binding = dict(binding)
            self.publish_results(scores, context, None, **binding)

    def publish_results(
        self, scores: Scores, terms, weighted_score, *, candidate_id, system_id, request_id,
        proposal_id=None, source_scores=None,
    ) -> None:
        """Publish reviewed Loss results against an explicit caller-owned binding.

        Each measurement must finish before publication. Unreviewed registry
        outputs remain pending rather than acquiring guessed scope or units.
        No evaluation view, native sample or artifact is rewritten.
        """
        source = scores if source_scores is None else source_scores
        binding = dict(candidate_id=candidate_id, proposal_id=proposal_id,
                       system_id=system_id, request_id=request_id)
        measured = terms.publication_binding
        if terms.bound_scores is not source:
            raise ValueError("Loss results belong to a different scoring input")
        if measured is not None and any(measured.get(key) != value for key, value in binding.items()):
            raise ValueError("Loss results belong to a different scoring request or owner")
        scores.validate_loss_input(**binding)
        if source is not scores:
            source.validate_loss_input(**binding)
        origins = list(source.origins.values())
        for owner in source.scopes.values():
            for mapping in owner.origins.values():
                origins.extend(mapping.values())
            origins.extend(
                ScoreOrigin(record.producer, record.request_id,
                            record.metric.definition or record.definition)
                for record in owner.native if record.producer_kind != "loss"
            )
        origins.extend(source.artifacts.origins.values())
        input_origins = tuple(dict.fromkeys(origins))
        records = []
        pending = {}
        stage, _ = self._event_context()

        def observation(alias, name, value, unit, definition, *, object_id=None,
                        reduction, status="present"):
            return ScoreObservation(
                metric=Metric(name, value if status == "present" else None, unit,
                              definition=definition),
                subject=system_id if object_id is None else object_id,
                subject_kind="system" if object_id is None else "assembly",
                producer=alias, producer_kind="loss", request_id=request_id,
                candidate_id=candidate_id, proposal_id=proposal_id,
                reduction=reduction, availability=status, input_origins=input_origins,
                definition="Loss result from the bound scoring input snapshot; no native sample attribution",
            )

        for alias, record in terms.loss_measurements.items():
            definition = record.get("definition")
            if definition is None:
                pending[alias] = "registry_result_scope_not_reviewed"
                continue
            if record["aggregate"]["status"] == "failed":
                pending[alias] = "failed_result_requires_canonical_failure_status"
                continue
            for object_id, result in record["objects"].items():
                records.append(observation(
                    alias, "value", result["value"], result["unit"], definition,
                    object_id=object_id, reduction="loss_result", status=result["status"],
                ))
            aggregate = record["aggregate"]
            records.append(observation(
                alias, "value", aggregate["value"], aggregate["unit"], definition,
                reduction="mean_over_objects" if record["objects"] else "loss_result",
                status=aggregate["status"],
            ))
        for alias in self._ordered_expression_terms_for_expressions([
            self.weighted_score_expression, self.early_stopping, self.acceptance_threshold,
            self.acceptance_gate, self.prefix_early_stopping,
        ]):
            if alias not in terms.expression_results:
                continue
            value = _loss_scalar(terms.expression_results[alias])
            if value is None:
                pending[alias] = "expression_is_not_a_finite_numeric_scalar"
                continue
            definition = json.dumps({
                "kind": "expression", "stage": stage,
                "expression": expression_text(self.expression_terms[alias]),
            }, sort_keys=True)
            records.append(observation(
                alias, "value", value, "unknown", definition, reduction="expression",
            ))
        if weighted_score is not None:
            records.append(observation(
                "objective", "weighted_score", weighted_score, "objective",
                json.dumps({
                    "kind": "objective", "stage": stage,
                    "expression": expression_text(self.weighted_score_expression),
                    "configuration": OmegaConf.to_container(
                        OmegaConf.create(self.objective_configuration()), resolve=True,
                    ),
                }, sort_keys=True), reduction="weighted_expression",
            ))
        # Validate all records on a clone before replacing this owner's slots.
        publication = scores.clone()
        for record in records:
            publication.publish_observation("overall", record, replace=True)
        scores.overall.native = publication.overall.native
        terms.publication_binding = binding
        terms.loss_reference_definitions.update(dict.fromkeys(pending))
        terms.loss_reference_definitions.update(
            (record.producer, record.metric.definition) for record in records
        )
        terms.loss_publication = {
            "status": "partial" if pending else "present",
            "published": len(records), "pending_terms": pending,
            "weighted_score": _loss_scalar(weighted_score),
        }
        if pending:
            logger.warning(
                "Loss publication pending for aliases and reasons %s",
                pending,
            )

    def eval_condition(self, total_env, condition_expression) -> bool:
        """Evaluate a condition expression against the evaluation result."""
        result = self.weighted_score(total_env, condition_expression)
        if isinstance(result, (bool, np.bool_)):
            return bool(result)

        # A Tensor cannot exist before its provider has loaded. Geometry-only
        # scoring must not import a model runtime just to recognize booleans.
        torch = sys.modules.get("torch")
        if torch is not None:
            tensor_type = getattr(torch, "Tensor", None)
            if tensor_type is not None and isinstance(result, tensor_type):
                if result.numel() == 1 and result.dtype == torch.bool:
                    return bool(result.item())

        raise ValueError(
            f"Condition expression '{condition_expression}' did not evaluate to a boolean value, got {result}."
        )

    def score_context(self, eval_result, runtime_config=None) -> dict:
        """Build a score context dict for evaluating expressions/conditions.

        This is the public, non-cached entrypoint used by stage logic (e.g. stage
        entrance conditions). It intentionally does not expose registry internals.
        """
        per_oligo_scores, per_terms_score = self._extract_scores_with_registry(eval_result)
        total_env = _ScoreContext.from_evaluation(
            {**per_oligo_scores, **per_terms_score}, eval_result,
            loss_measurements=self._last_loss_measurement_records,
        )
        self._merge_score_contribution_symbols(
            total_env,
            self._runtime_score_contribution_symbols(runtime_config),
        )
        self._bind_context_publication(eval_result, total_env)
        return total_env

    def score_context_for_expressions(
        self,
        eval_result,
        expressions: List[str | None],
    ) -> dict:
        """Build a score context for arbitrary expressions without mutating stage setup."""
        loss_specs = self._build_loss_specs_for_expressions(expressions)
        per_oligo_scores, per_terms_score = self._extract_scores_from_specs(
            eval_result,
            loss_specs,
        )
        context = _ScoreContext.from_evaluation(
            {**per_oligo_scores, **per_terms_score}, eval_result,
            loss_measurements=self._last_loss_measurement_records,
        )
        self._bind_context_publication(eval_result, context)
        return context

    def weighted_score(self, total_env, expression):
        """Calculate weighted score based on the configured expression."""
        expression = expression_text(expression)
        if not expression:
            raise ValueError("No weighted score expression provided.")

        basic_operations = self._basic_operations()

        default_symbols = self._default_expression_symbols()
        augmented_env = _ScoreContext(total_env)
        admitted = getattr(augmented_env.bound_scores, "loss_input_binding", None)
        measured = augmented_env.publication_binding
        if admitted is not None and (measured is None or any(
                measured.get(key) != value for key, value in admitted.items())):
            raise EvaluatorMetricReferenceError("Score context belongs to a different Loss request")
        augmented_env.update(default_symbols)

        expr_symbols = self._evaluate_expression_terms(
            augmented_env,
            basic_operations,
            term_names=self._ordered_expression_terms_for_expressions([expression]),
        )
        augmented_env.update(expr_symbols)

        # Bare terms consume aggregates; object LossTerms check their own values.
        variables = extract_variables(expression, loss_aliases=self.expression_terms)
        allowed_symbols = set(augmented_env.keys()) | set(__builtins__.keys()) | set(
            basic_operations.keys()
        )
        missing_vars = variables - allowed_symbols
        if missing_vars:
            raise ValueError(
                f"Variables in weighted_score_expression not found: {missing_vars}"
            )

        # Prepare context for evaluation
        context = {
            **augmented_env,
            **basic_operations,
        }

        try:
            result = _evaluate_score_expression(expression, augmented_env, context, {})
            if isinstance(result, (bool, np.bool_)):
                return result
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(result, getattr(torch, "Tensor", ())):
                if result.numel() == 1 and result.dtype == torch.bool:
                    return result
            if _loss_scalar(result) is None:
                raise ValueError("Expected a finite real scalar or boolean")
            return result
        except (EvaluatorMetricReferenceError, LossMeasurementUnavailable):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Error evaluating weighted score expression: {exc}"
            ) from exc

    def _default_expression_symbols(self):
        symbols = {}

        try:
            protomers = self.runtime_context.design_state.protomers or {}
        except RuntimeError:
            protomers = {}
        segments = self.runtime_context.design_state.segments or {}
        lengths = {}
        for name, protomer in protomers.items():
            try:
                pending_length = any(
                    getattr(segments.get(component), "pending_sequence", None) is not None
                    for component in getattr(protomer, "components", ())
                )
                lengths[name] = (len(protomer.mutated_sequence) if pending_length
                                 else int(getattr(protomer, "length", len(protomer.sequence))))
            except Exception:
                lengths[name] = None
            symbols[f"{name}_length"] = lengths[name] or 0

        try:
            stage_manager = self.runtime_context.components.stage_manager
        except RuntimeError:
            stage_manager = None
        if stage_manager is not None:
            all_oligos = getattr(stage_manager, "all_oligos", None)
            if callable(all_oligos):
                all_oligos = all_oligos()
            for oligo in all_oligos or []:
                parts = tuple(lengths.get(name) for name in oligo)
                symbols[f"{oligo}_length"] = sum(parts) if None not in parts else 0

        try:
            step_value = self.runtime_context.current_run_state.step or 0
        except RuntimeError:
            step_value = 0
        symbols.setdefault("step", int(step_value))
        symbols.setdefault("iteration", int(step_value))
        symbols.setdefault("prefix_steps", int(step_value) + 1)

        return symbols

    def _reference_gate_symbols(self, runtime_config):
        if runtime_config is None:
            return {}
        getter = runtime_config.get if hasattr(runtime_config, "get") else None
        result = (
            getter("reference_gate_result")
            if callable(getter)
            else getattr(runtime_config, "reference_gate_result", None)
        )
        if result is None:
            return {}
        from astrolabe.core.reference_selection import reference_gate_score_context

        return reference_gate_score_context(result)

    def _runtime_score_contribution_symbols(self, runtime_config):
        contributions = score_contributions_from_runtime_config(runtime_config)
        if not contributions:
            return {}
        return score_contributions_to_snapshot(contributions)

    def _merge_reference_symbols(self, total_env: dict, reference_symbols: dict) -> None:
        for key, value in (reference_symbols or {}).items():
            if isinstance(value, dict) and isinstance(total_env.get(key), dict):
                total_env[key].update(value)
            else:
                total_env[key] = value

    def _merge_score_contribution_symbols(
        self,
        total_env: dict,
        contribution_symbols: dict,
    ) -> None:
        for key, value in (contribution_symbols or {}).items():
            if isinstance(value, dict):
                existing = total_env.get(key)
                if existing is None:
                    total_env[key] = LossTerms(
                        {
                            sub_key: self._as_context_value(sub_value)
                            for sub_key, sub_value in value.items()
                        }
                    )
                    continue
                if not isinstance(existing, dict):
                    raise ValueError(
                        f"Score contribution key {key!r} conflicts with an existing score value"
                    )
                for sub_key, sub_value in value.items():
                    if sub_key in existing:
                        raise ValueError(
                            "Score contribution would overwrite existing score key: "
                            f"{key}.{sub_key}"
                        )
                    existing[sub_key] = self._as_context_value(sub_value)
                continue
            if key in total_env:
                raise ValueError(
                    f"Score contribution would overwrite existing score key: {key}"
                )
            total_env[key] = value

    def _as_context_value(self, value):
        if isinstance(value, dict):
            return LossTerms(
                {key: self._as_context_value(inner) for key, inner in value.items()}
            )
        return value

    def _ordered_expression_terms_for_expressions(self, expressions: List[str | None]) -> List[str]:
        if not self.expression_terms:
            return []

        requested = set()
        for expr in expressions:
            requested.update(extract_variables(expr, loss_aliases=self.expression_terms).intersection(self.expression_terms.keys()))
            requested.update(extract_best_namespace_terms(expr).intersection(self.expression_terms.keys()))

        ordered: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise RuntimeError(f"Cyclic expression term dependency detected at '{name}'")
            visiting.add(name)
            deps = extract_variables(self.expression_terms[name], loss_aliases=self.expression_terms).intersection(self.expression_terms.keys())
            for dep in self.expression_terms.keys():
                if dep in deps:
                    visit(dep)
            visiting.remove(name)
            visited.add(name)
            ordered.append(name)

        for name in self.expression_terms.keys():
            if name in requested:
                visit(name)

        return ordered

    def _evaluate_expression_terms(self, env, ops, term_names=None):
        results = {}
        if not self.expression_terms:
            return results

        context = {**env, **ops}
        if term_names is None:
            term_names = list(self.expression_terms.keys())

        env.loss_reference_definitions.update(dict.fromkeys(term_names))
        for name in term_names:
            env.expression_results.pop(name, None)
        for name in term_names:
            expr = self.expression_terms[name]
            try:
                value = _evaluate_score_expression(expr, env, context, {"__builtins__": {}})
                results[name] = value
                context[name] = value
                env.expression_results[name] = value
                if env.publication_binding is not None:
                    publication = _ScoreContext(env)
                    publication.update(results)
                    self.publish_results(env.bound_scores, publication, None,
                                         **env.publication_binding)
                    env.loss_reference_definitions.update(publication.loss_reference_definitions)
            except (EvaluatorMetricReferenceError, LossMeasurementUnavailable):
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Error evaluating expression term '{name}': {exc}"
                ) from exc
        return results

    def _basic_operations(self):
        return {
            "abs": abs,
            "max": max,
            "min": min,
            "sum": sum,
            "len": len,
            "round": round,
            "np.mean": np.mean,
            "np.std": np.std,
            "np": np,
            "math": math,
            "exp": math.exp,
            "log": math.log,
            "sqrt": math.sqrt,
            "tanh": math.tanh,
            "sigmoid": lambda x: 1.0 / (1.0 + math.exp(-x)),
            "clamp": _clamp,
            "np.exp": np.exp,
            "np.log": np.log,
            "np.sqrt": np.sqrt,
            "np.tanh": np.tanh,
        }

    def is_early_stopping(self, score_context):
        """Check if early stopping condition is met."""
        if not self.early_stopping:
            return False
        return self.eval_condition(score_context, self.early_stopping)

    def is_prefix_early_stopping(self, score_context, best_score_context):
        """Check if prefix-history early stopping condition is met."""
        if not self.prefix_early_stopping:
            return False
        context = _ScoreContext(score_context if score_context is not None else {})
        context["best"] = self._as_context_value(best_score_context or {})
        return self.eval_condition(context, self.prefix_early_stopping)

    def is_soft_accepted(self, score_context):
        """Check if soft acceptance condition is met."""
        if not self.acceptance_threshold:
            return False
        return self.weighted_score(score_context, self.acceptance_threshold)

    def passes_acceptance_gate(self, score_context):
        """Check if the hard acceptance gate allows this step to be accepted."""
        if not self.acceptance_gate:
            return True
        return self.eval_condition(score_context, self.acceptance_gate)

    def _uses_hole_selector(self, eval_result) -> bool:
        names = set(getattr(eval_result, "names", ()) or ())
        for kind, _, options in self.loss_specs.values():
            oligomers = options.get("oligomer_specific")
            if oligomers is not None and names.isdisjoint(oligomers):
                continue
            if kind in SAMPLE_SELECTOR_LOSSES:
                _, selectors = resolve_sample_loss_selectors(kind, options)
            elif kind in TMSCORE_LOSSES:
                selectors = resolve_tmscore_selectors(kind, options)
            else:
                continue
            if any(backend == HOLE for selector in selectors.values()
                   for _, backend in selector_backends(selector)):
                return True
        return False

    def _extract_scores_with_registry(self, eval_result) -> tuple:
        """Extract scores using registered loss functions."""
        # Bind the captured isolated store even inside another active run.
        if is_isolated_runtime_context(self.runtime_context):
            with bind_runtime_context(self.runtime_context):
                self.runtime_context.require_current()
                return self._extract_scores_with_registry_bound(eval_result)
        self.runtime_context.require_current()
        with bind_runtime_context(self.runtime_context):
            return self._extract_scores_with_registry_bound(eval_result)

    def _extract_scores_with_registry_bound(self, eval_result) -> tuple:
        if frozen_references_active() or hasattr(eval_result, "sample_loss_evidence"):
            # These queries must verify the coordinates and sample coverage on each call.
            return self._extract_scores_from_specs(eval_result, self.loss_specs)
        if any(kind == "autodock_penalty" for kind, _, _ in self.loss_specs.values()):
            # The current step's Predocker sidecar can be replaced even within
            # that step. It is not part of the evaluator's evidence snapshot.
            return self._extract_scores_from_specs(eval_result, self.loss_specs)
        if self._uses_hole_selector(eval_result):
            # HOLE references and pore activation are outside the score snapshot.
            # Re-enter the Selector; its bound scan can still be reused.
            return self._extract_scores_from_specs(eval_result, self.loss_specs)
        from astrolabe.design.native_scores import snapshot_scores
        from astrolabe.design.store import DataStore

        try:
            # Reuse the native score codec: arrays, evidence and referenced
            # structure bytes all enter the identity. No file is persisted.
            score_inputs = eval_result.clone()
            published_aliases = set(self.loss_specs) | set(self.expression_terms) | {"objective"}
            # This extraction's published results are outputs, not cache inputs.
            for owner in score_inputs.scopes.values():
                owner.native = tuple(
                    record for record in owner.native
                    if not (getattr(record, "producer_kind", None) == "loss"
                            and record.producer in published_aliases)
                )
            raw_identity = snapshot_scores(score_inputs, DataStore()).identity
            binding = self._score_cache_token(raw_identity, oligomers=eval_result.names)
        except (TypeError, ValueError, OSError, RecursionError):
            # Unbound inputs bypass reuse. The Loss still owns diagnostics
            # for missing inputs, including TM-score references.
            return self._extract_scores_from_specs(eval_result, self.loss_specs)
        result, measurements, records = self._extract_scores_with_registry_cached(
            eval_result, binding
        )
        self._last_loss_measurements = copy.deepcopy(measurements)
        self._last_loss_measurement_records = copy.deepcopy(records)
        # Callers own their result mappings, never the memoized instance.
        return copy.deepcopy(result)

    def _clear_score_cache(self) -> None:
        self._extract_scores_with_registry_cached.cache_clear()

    def _score_cache_token(self, raw_identity=None, *, oligomers=()):
        # Sequence-dependent losses read the current working protomers rather
        # than the scores object, which may intentionally be reused while a
        # mutation stack proposes a new sequence.
        with bind_runtime_context(self.runtime_context):
            try:
                protomers = self.runtime_context.design_state.protomers
                sequences = tuple(sorted(
                    (str(name), _freeze_cache_value(getattr(protomer, "mutated_sequence", None)))
                    for name, protomer in protomers.items()
                ))
            except RuntimeError:
                sequences = ()
            loss_specs = getattr(self, "loss_specs", {})
            uses_dynamic_binding = any(
                spec == DYNAMIC_BINDING_SITE_LOSS
                for spec, _loss_func, _params in loss_specs.values()
            )
            tmscore_templates = []
            scored_oligomers = set(oligomers)
            for name, (spec, _, params) in loss_specs.items():
                selected = params.get("oligomer_specific")
                if spec != "tmscore" or not scored_oligomers or (
                    selected is not None and scored_oligomers.isdisjoint(selected)
                ):
                    continue
                from astrolabe.losses.structure import snapshot_tmscore_templates

                tmscore_templates.append((name, snapshot_tmscore_templates(
                    params.get("template_files"), params.get("template_file_alias"),
                )))
            return ScoreBinding(
                run_id=self.runtime_context.run_id,
                configuration=tuple(
                    (name, spec, id(function), _freeze_cache_value(params))
                    for name, (spec, function, params) in loss_specs.items()
                ),
                working_sequences=sequences,
                dynamic_binding_site=_freeze_cache_value(
                    self.runtime_context.current_run_state.dynamic_binding_site
                ) if uses_dynamic_binding else None,
                raw_identity=raw_identity,
                tmscore_templates=tuple(tmscore_templates),
            )

    @functools.lru_cache(maxsize=4)
    def _extract_scores_with_registry_cached(self, eval_result, binding) -> tuple:
        """Extract scores using registered loss functions."""
        result = self._extract_scores_from_specs(
            eval_result, self.loss_specs, tmscore_templates=dict(binding.tmscore_templates),
        )
        return result, self._last_loss_measurements, self._last_loss_measurement_records

    def _extract_scores_from_specs(self, eval_result, loss_specs, *, tmscore_templates=None) -> tuple:
        """Extract scores using an explicit set of loss specs."""
        with bind_runtime_context(self.runtime_context):
            return self._extract_scores_from_specs_bound(
                eval_result, loss_specs, tmscore_templates=tmscore_templates
            )

    def _extract_scores_from_specs_bound(self, eval_result, loss_specs, *, tmscore_templates=None) -> tuple:
        loss_per_term_per_oligo = {}
        measurement_records: dict[str, dict[str, Any]] = {}
        measurement_values: dict[str, LossMeasurement] = {}
        stage, step = self._event_context()

        # Shared lazy inputs. They are materialized on the main thread but only
        # when a term actually needs them, so a later term's preparation error
        # cannot preempt an earlier term's compute result.
        shared_protomers: dict[str, Any] = {"loaded": False, "value": None}
        shared_selector_context: dict[str, Any] = {"loaded": False, "value": None}

        def _protomers_snapshot():
            if not shared_protomers["loaded"]:
                shared_protomers["value"] = self.runtime_context.design_state.protomers
                shared_protomers["loaded"] = True
            return shared_protomers["value"]

        def _selector_context():
            if not shared_selector_context["loaded"]:
                from astrolabe.selectors.selection import SelectionContext

                # _for restricts output, not the complexes supplying a shared identity mask.
                shared_selector_context["value"] = SelectionContext.from_evaluation(
                    eval_result,
                    _protomers_snapshot(),
                    preparation=self.runtime_context.selector_preparation,
                )
                shared_selector_context["loaded"] = True
            return shared_selector_context["value"]

        def _native_sample_loss_definitions(spec: str, scoped_eval_result) -> list[str]:
            if spec not in {"ligand_sample_weighted_score", "ligand_sample_pass_fraction"}:
                return []
            from astrolabe.evaluators.ligand_sample_metrics import DEFINITION, VALID_METRIC
            from astrolabe.evaluators.scores import Scores

            evidence = getattr(scoped_eval_result, "sample_loss_evidence", None) or {}
            bound_scores = isinstance(scoped_eval_result, Scores)
            observed = set()
            for assembly in getattr(scoped_eval_result, "names", None) or ():
                item = evidence.get(assembly)
                if item is None:
                    continue
                if bound_scores:
                    for record in scoped_eval_result.overall.native:
                        if (
                            record.subject == assembly
                            and record.request_id == item.request_id
                            and record.status == "present"
                            and record.metric.name == VALID_METRIC
                            and record.metric.definition
                        ):
                            observed.add(record.metric.definition)
                else:
                    for sample in item.prediction.samples:
                        for metric in sample.metrics:
                            if metric.name == VALID_METRIC and metric.definition:
                                observed.add(metric.definition)
            if not observed or observed == {DEFINITION}:
                return []
            return sorted(observed)

        def _prepare_spec(index: int, loss_name: str, spec: str, loss_func, params):
            metadata = self.registry.get_metadata(spec)
            signature_params = inspect.signature(loss_func).parameters
            # Never mutate `params`: `self.loss_specs` is reused across steps and
            # this method is cached.
            oligomer_specific = params.get("oligomer_specific", None)
            requested_oligomers = (
                [oligomer_specific] if isinstance(oligomer_specific, str)
                else list(oligomer_specific) if oligomer_specific is not None
                else list(eval_result.names)
            )
            this_eval_result = (
                eval_result.filter_by_oligomer(oligomer_specific)
                if oligomer_specific is not None
                else eval_result
            )
            definition = None
            if metadata.result_scope is not None:
                effective_params = {
                    name: parameter.default
                    for name, parameter in signature_params.items()
                    if parameter.default is not inspect.Parameter.empty
                    and name not in {"selector_context", "selector_protomers"}
                }
                effective_params.update(params)
                definition_payload = {
                    "method": spec, "stage": stage,
                    "implementation": f"{loss_func.__module__}.{loss_func.__qualname__}",
                    "parameters": OmegaConf.to_container(OmegaConf.create(effective_params), resolve=True),
                }
                native_definitions = _native_sample_loss_definitions(spec, this_eval_result)
                if native_definitions:
                    definition_payload["native_definitions"] = native_definitions
                definition = json.dumps(definition_payload, sort_keys=True)
            call_params = {k: v for k, v in params.items() if k not in INTRINSIC_PARAMS}
            if tmscore_templates and loss_name in tmscore_templates:
                call_params["_template_snapshots"] = tmscore_templates[loss_name]
            sample_loss = (spec in SAMPLE_SELECTOR_LOSSES
                           and resolve_sample_loss_selectors(spec, call_params)[0] == SAMPLE)
            oligo_names = list(getattr(this_eval_result, "names", None) or [])
            no_matching_object = oligomer_specific is not None and not oligo_names
            oligo = summarize_event_items(oligo_names)
            if oligo is None and oligomer_specific is not None:
                oligo = summarize_event_items(requested_oligomers)

            if sample_loss and spec in PAIR_PAE_LOSSES:
                call_params["loss_alias"] = loss_name
            if spec in {"frozen_af3_region_ipsae2", "frozen_af3_mixed_ipsae2", "frozen_af3_mixed_ipsae2_summary"}:
                call_params["loss_alias"] = loss_name

            needs_selector_context = (
                not no_matching_object
                and not sample_loss
                and call_params.get("selector") is not None
                and "selector_context" in signature_params
            )
            if sample_loss:
                call_params["selector_protomers"] = _protomers_snapshot()
            if needs_selector_context:
                call_params["selector_context"] = _selector_context()

            return _PreparedLossSpec(
                index=index,
                loss_name=loss_name,
                spec=spec,
                loss_func=loss_func,
                metadata=metadata,
                definition=definition,
                requested_oligomers=requested_oligomers,
                call_params=call_params,
                sample_loss=sample_loss,
                this_eval_result=this_eval_result,
                oligo=oligo,
                no_matching_object=no_matching_object,
                thread_safe=bool(getattr(metadata, "thread_safe", True)),
                needs_selector_context=needs_selector_context,
            )

        def _matching_oligomers(params) -> list[Any]:
            oligomer_specific = params.get("oligomer_specific", None)
            if oligomer_specific is None:
                return list(eval_result.names)
            allowed = (
                {oligomer_specific} if isinstance(oligomer_specific, str)
                else set(oligomer_specific)
            )
            return [name for name in eval_result.names if name in allowed]

        parallel_count = sum(
            1
            for _loss_name, (spec, _loss_func, params) in loss_specs.items()
            if bool(getattr(self.registry.get_metadata(spec), "thread_safe", True))
            and _matching_oligomers(params)
        )
        workers = _resolve_loss_workers(parallel_count)

        def _execute_item(item: _PreparedLossSpec) -> _LossOutcome:
            started_ns = time.monotonic_ns()
            try:
                with stage_span(
                    "loss",
                    "term",
                    alias=item.loss_name,
                    step=step,
                    stage_name=stage,
                    detail=item.spec,
                    thread_safe=item.thread_safe,
                ):
                    if item.no_matching_object:
                        logger.warning(
                            "Loss %r skipped at stage=%r step=%s: requested complexes %s are absent; "
                            "the term remains unavailable",
                            item.loss_name, stage, step, item.requested_oligomers,
                        )
                        return _LossOutcome(
                            scores=None if item.metadata.result_scope == "aggregate" else {},
                            skipped=True,
                            duration_ns=max(0, time.monotonic_ns() - started_ns),
                        )
                    try:
                        with bind_runtime_context(self.runtime_context):
                            scores = item.loss_func(item.this_eval_result, **item.call_params)
                    except ValueError as exc:
                        if not item.sample_loss:
                            raise
                        raise ValueError(f"Loss {item.loss_name!r}: {exc}") from exc
                    if item.metadata.result_scope is not None and (
                        isinstance(scores, dict) != (item.metadata.result_scope == "object")
                    ):
                        raise ValueError(
                            f"Loss {item.loss_name!r} returned a result outside its declared "
                            f"{item.metadata.result_scope!r} scope"
                        )
                return _LossOutcome(
                    scores=scores,
                    duration_ns=max(0, time.monotonic_ns() - started_ns),
                )
            except BaseException as exc:
                return _LossOutcome(
                    error=exc,
                    duration_ns=max(0, time.monotonic_ns() - started_ns),
                )

        def _emit_item_event(item: _PreparedLossSpec, outcome: _LossOutcome) -> None:
            """Emit one loss term's log span on the main thread, in spec order."""
            span = event_span(
                logger=logger,
                component="loss",
                alias=item.loss_name,
                stage=stage,
                step=step,
                oligo=item.oligo,
                detail=item.spec,
            )
            # Report the measured execution duration even though emission is
            # deferred until ordering is known.
            span._start_time = time.perf_counter() - outcome.duration_ns / 1_000_000_000.0
            span.start()
            if outcome.error is not None:
                span.finish(
                    status="error",
                    event="span_error",
                    error=type(outcome.error).__name__,
                    detail=str(outcome.error) or None,
                )
                return
            aggregate, objects = _loss_measurements(item, outcome.scores)
            measurement_values[item.loss_name] = aggregate
            measurement_records[item.loss_name] = {
                "aggregate": aggregate.record(), "objects": objects, "definition": item.definition,
            }
            if isinstance(outcome.scores, dict):
                loss_per_term_per_oligo[item.loss_name] = {
                    key: row["value"] for key, row in objects.items()
                }
            else:
                loss_per_term_per_oligo[item.loss_name] = aggregate.value
            if item.no_matching_object:
                span.skip(
                    result="unavailable",
                    measurement_status="unavailable",
                    reason="no_matching_evaluation_object",
                    object_ids=item.requested_oligomers,
                )
                return
            if isinstance(outcome.scores, dict):
                span.finish(
                    result="per_oligomer", result_count=len(outcome.scores),
                    result_mean=aggregate.value, measurement_status=aggregate.status,
                )
            else:
                span.finish(
                    result="scalar", result_value=aggregate.value,
                    measurement_status=aggregate.status,
                )

        outcomes: dict[int, _LossOutcome] = {}
        with stage_span(
            "loss",
            "total",
            step=step,
            stage_name=stage,
            num_terms=len(loss_specs),
            parallel_workers=workers,
        ):
            if workers <= 1:
                # Strict per-term prepare -> execute -> record ordering.
                for index, (loss_name, (spec, loss_func, params)) in enumerate(loss_specs.items()):
                    item = _prepare_spec(index, loss_name, spec, loss_func, params)
                    outcome = _execute_item(item)
                    outcomes[index] = outcome
                    _emit_item_event(item, outcome)
                    if outcome.error is not None:
                        raise outcome.error
            else:
                prepared_entries: list[tuple[int, _PreparedLossSpec | None, BaseException | None]] = []
                first_error_index: int | None = None
                for index, (loss_name, (spec, loss_func, params)) in enumerate(loss_specs.items()):
                    try:
                        item = _prepare_spec(index, loss_name, spec, loss_func, params)
                    except BaseException as exc:
                        prepared_entries.append((index, None, exc))
                        if first_error_index is None or index < first_error_index:
                            first_error_index = index
                    else:
                        prepared_entries.append((index, item, None))

                with ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="astrolabe-loss",
                ) as executor:
                    futures: dict[int, Any] = {}

                    def _drain() -> None:
                        nonlocal first_error_index
                        for idx in sorted(futures):
                            outcomes[idx] = futures[idx].result()
                        futures.clear()
                        for idx, outcome in outcomes.items():
                            if (outcome.error is not None
                                    and (first_error_index is None or idx < first_error_index)):
                                first_error_index = idx

                    for index, item, prep_error in prepared_entries:
                        if first_error_index is not None and index > first_error_index:
                            continue
                        if prep_error is not None:
                            outcomes[index] = _LossOutcome(error=prep_error)
                            if first_error_index is None or index < first_error_index:
                                first_error_index = index
                            continue
                        # thread_safe=False terms are strict ordering barriers:
                        # all earlier work completes before they run.
                        if item.thread_safe and not item.no_matching_object:
                            # Each submission owns a fresh Context so worker
                            # threads observe the caller's frozen context.
                            ctx = contextvars.copy_context()
                            futures[index] = executor.submit(ctx.run, _execute_item, item)
                        else:
                            _drain()
                            if first_error_index is not None and index > first_error_index:
                                continue
                            outcomes[index] = _execute_item(item)
                            if (outcomes[index].error is not None
                                    and (first_error_index is None or index < first_error_index)):
                                first_error_index = index
                    _drain()

                # Deliver measurement events strictly in spec/alias order and
                # never for terms after the first failed term.
                for index, item, _prep_error in prepared_entries:
                    if first_error_index is not None and index > first_error_index:
                        break
                    outcome = outcomes.get(index)
                    if item is not None and outcome is not None:
                        _emit_item_event(item, outcome)
                for index, _item, _prep_error in prepared_entries:
                    outcome = outcomes.get(index)
                    if outcome is not None and outcome.error is not None:
                        raise outcome.error


        self._last_loss_measurements = measurement_values
        self._last_loss_measurement_records = measurement_records

        # Keep the observed subset mean in the measurement receipt only.
        # History, deltas and prefix best also consume the plain scalar view.
        mean_scores = {
            name: measurement.value if measurement.status == "present" else None
            for name, measurement in measurement_values.items()
        }

        loss_per_oligo_per_term = {name: {} for name in eval_result.names}
        for loss_name, scores in loss_per_term_per_oligo.items():
            if isinstance(scores, dict):
                for oligo_name, score in scores.items():
                    loss_per_oligo_per_term.setdefault(oligo_name, {})[loss_name] = score

        return (
            LossTerms({
                object_id: LossTerms(values, object_id=object_id, aggregate_terms={
                    term for term, result in loss_per_term_per_oligo.items()
                    if not isinstance(result, dict)
                }, measurements={
                    term: record["objects"][object_id]
                    for term, record in measurement_records.items()
                    if object_id in record["objects"]
                })
                for object_id, values in loss_per_oligo_per_term.items()
            }),
            LossTerms(mean_scores),
        )

    def _build_loss_specs_for_expressions(
        self,
        expressions: List[str | None],
    ) -> Dict[str, tuple]:
        required_expression_terms = self._ordered_expression_terms_for_expressions(
            expressions
        )
        included_loss_terms = set(
            extract_loss_terms(
                expressions=[
                    *(expr for expr in expressions if expr),
                    *[
                        self.expression_terms[name]
                        for name in required_expression_terms
                    ],
                ],
                excluded_terms=list(self.expression_terms.keys()),
                loss_aliases=set(self.defined_losses) | set(self.expression_terms) | set(self.registry.valid_losses),
            )
        )
        self._validate_active_loss_dependencies(included_loss_terms)
        parsed_defined_losses = getattr(self, "parsed_defined_losses", None)
        if parsed_defined_losses is None:
            parsed_defined_losses = self._parse_loss_specs({
                name: self.defined_losses[name]
                for name in self.defined_losses
                if self.active_loss_terms is None or name in self.active_loss_terms
            })
        specs = build_loss_specs(
            included_loss_terms.intersection(set(self.registry.param_free_losses))
        )
        specs.update(
            {
                loss_name: parsed_defined_losses.get(loss_name)
                for loss_name in included_loss_terms.intersection(
                    parsed_defined_losses.keys()
                )
            }
        )
        return {k: v for k, v in specs.items() if v is not None}

    def _validate_active_loss_dependencies(self, required_terms) -> None:
        if self.active_loss_terms is None:
            return
        loss_names = set(self.defined_losses) | set(self.registry.valid_losses)
        omitted = (set(required_terms) & loss_names) - self.active_loss_terms
        if omitted:
            raise ValueError(
                f"Expression dependencies omitted from active_loss_terms: {sorted(omitted)}"
            )


def extract_variables(expr, *, loss_aliases=()):
    if not expr:
        return set()
    from astrolabe.evaluators.evaluation_metric_reference import score_expression_names

    return set(score_expression_names(parse_score_expression(expr), loss_aliases))


specific_keys = ["plddt", "ptm", "iptm", "pde"]
intra_chain_keys = [
    "intra_contact_lis",
    "intra_iptm",
    "intra_lis",
    "intra_pae_min",
]
cross_chain_keys = [
    "cross_contact_lis",
    "cross_iptm",
    "cross_lis",
    "cross_pae_min",
]
_VALID_LOSSES = (
    specific_keys
    + intra_chain_keys
    + cross_chain_keys
    + [
        "tmscore",
        "binder_target_distance",
        "hotspot_dsasa",
        "hotspot_buried_ratio",
        "ddg",
        "ipae",
        "ipae_min",
        "ipae_minimal",
        "ipae_max",
        "chain_buried_fraction",
        "chain_buried_fraction_bb",
        "chain_center_distance",
        "single_chain_rog",
        "calculate_buried_contribution_diff",
        "calculate_holes_diff",
        "circle_dual_cyclic",
        "min_frac_dssp",
        "cyclic_symmetry_composite",
        "separation_std",
        "repeat_unit_rmsd_raw",
        "repeat_unit_rmsd_norm",
        "pseudocycle_rotation_raw",
        "pseudocycle_rotation_norm",
        "pseudocycle_rise_raw",
        "pseudocycle_rise_norm",
        "pseudocycle_closure_raw",
        "pseudocycle_closure_norm",
        "point_group_orbit_rmsd_raw",
        "point_group_orbit_rmsd_ratio",
        "point_group_rotation_raw",
        "point_group_symmetry_norm",
        "ananas_rmsd_raw",
        "ananas_rmsd_norm",
        "dihedral_ring_sep_cv_raw",
        "dihedral_pair_sep_cv_raw",
        "dihedral_pair_contact_count_raw",
        "dihedral_pair_contact_count_norm",
        "dihedral_pair_contact_fraction_raw",
        "dihedral_pair_contact_fraction_norm",
        "dihedral_pair_min_distance_raw",
        "dihedral_pair_min_distance_norm",
        "protomer_rmsd_raw",
        "protomer_rmsd_norm",
    ]
)


class LossTerms(dict):
    def __init__(self, values=(), *, measurements=None, aggregate_terms=None, object_id=None):
        super().__init__(values)
        if isinstance(values, LossTerms):
            if measurements is None:
                measurements = dict(values._measurements)
            if aggregate_terms is None:
                aggregate_terms = values._aggregate_terms
            if object_id is None:
                object_id = values._object_id
        object.__setattr__(self, "_measurements", measurements or {})
        object.__setattr__(self, "_aggregate_terms", frozenset(aggregate_terms or ()))
        object.__setattr__(self, "_object_id", object_id)

    def __getitem__(self, item):
        if item in vars(self).get("_aggregate_terms", ()):
            raise ValueError(
                f"Loss term {item!r} is aggregate-only; use {item} instead of "
                f"{self._object_id}.{item}. It was not measured independently per complex."
            )
        record = vars(self).get("_measurements", {}).get(item)
        if record is not None and record["status"] != "present":
            raise LossMeasurementUnavailable(LossMeasurement(**record))
        return super().__getitem__(item)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as error:
            raise AttributeError(item) from error

    def __setattr__(self, key, value):
        self[key] = value

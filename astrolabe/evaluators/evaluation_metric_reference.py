"""Shared parser for expression references to an evaluator's published scalars."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache, partial
from inspect import Parameter, Signature, signature
import math
from types import CodeType

from astrolabe.config.expression_typecheck import (
    ANY, BOOLEAN, INTEGER, MAPPING, NONE, NUMBER, SCALAR, SEQUENCE, STRING,
    ExpressionContract, ExpressionTypeError, FunctionSpec, expression_source, parse_expression,
)
from astrolabe.config.stage_config import expression_text


# Existing Scores report metrics: see score_snapshot.safe_metric_mean.
SCALAR_METRICS = ("plddt", "ptm", "iptm")
PRODUCER_KINDS = frozenset({"evaluator", "mutator", "predocker", "initializer", "loss"})
# Output names verified at these producers' actual publication boundaries.
# This is a capability declaration, never a value or a fallback source.
PRODUCER_METRICS = {
    ("mutator", "proton_pottsmpnn"): frozenset({"final_potts_energy", "potts_energy", "selective_energy"}),
    ("mutator", "proton-pottsmpnn"): frozenset({"final_potts_energy", "potts_energy", "selective_energy"}),
}
_RESOLVER = "__astrolabe_evaluator_metric__"
# Keep the built-in expression namespaces, including historical best.<oligo>.<loss>.
_EXPRESSION_NAMESPACES = {"best", "math", "np"}


def _is_oligomer_identifier(name: str) -> bool:
    return name not in _EXPRESSION_NAMESPACES and name.isascii() and name.isalpha()


@dataclass(frozen=True)
class EvaluatorMetricReference:
    oligomer: str
    alias: str
    metric: str
    reference_state: str | None = None
    replicate: int | None = None
    reduction: str | None = None
    producer_kind: str | None = None
    sample: str | None = None
    seed: int | None = None
    request_id: str | None = None
    definition: str | None = None

    @property
    def path(self):
        if self.producer_kind is None:
            return f"{self.oligomer}.{self.alias}.{self.metric}"
        return f"{self.producer_kind}.{self.alias}.{self.oligomer}.{self.metric}"

    def __str__(self):
        path = self.path
        arguments = ", ".join(
            f"{name}={getattr(self, name)!r}" for name in
            ("reference_state", "replicate", "reduction", "sample", "seed", "request_id", "definition")
            if getattr(self, name) is not None
        )
        return f"{path}({arguments})" if arguments else path

    @property
    def scope(self):
        return self.reference_state, self.replicate, self.reduction


class EvaluatorMetricReferenceError(ValueError):
    """The bound evaluation cannot supply a qualified scalar."""


def loss_reference_aliases(parsed, loss_aliases=()):
    """Classify Loss references after config supplies its declared aliases.

    Startup still rejects ambiguous producers. A three-part ``subject.alias.value``
    then has the same dependency and object-status semantics as its full spelling.
    """
    known = set(loss_aliases)
    return {ref.alias for ref in parsed.references
            if ref.producer_kind == "loss" or (
                ref.producer_kind is None and ref.metric == "value" and ref.alias in known)}


def score_expression_names(parsed, loss_aliases=()):
    return parsed.names | loss_reference_aliases(parsed, loss_aliases)


def observation_reference(record):
    """A diagnostic address retains the actual request/sample qualifiers."""
    return str(EvaluatorMetricReference(
        "system" if record.subject_kind == "system" else record.subject,
        record.producer or "unknown", record.metric.name,
        producer_kind=record.producer_kind or "unknown",
        reduction=record.reduction, request_id=record.request_id,
        sample=None if record.sample is None else record.sample.native_id,
        seed=None if record.sample is None else record.sample.seed,
        definition=record.metric.definition,
    ))


def bind_producer_scores(scores, source, *, candidate_id):
    """Import only observations of this actual candidate into its Scores.

    The original producer Scores remains in the existing request context and
    codec. Subsequent edits do not retag its observations as the new candidate.
    """
    import numpy as np
    from astrolabe.evaluators.scores import Scores

    if not isinstance(scores, Scores) or not isinstance(source, Scores):
        raise TypeError("Producer handoff requires canonical Scores")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("Producer handoff requires the caller-owned Candidate identity")
    if getattr(scores, "score_reference_candidate_id", candidate_id) != candidate_id:
        raise ValueError("Producer handoff cannot rebind another Candidate's Scores")
    publication = scores.clone()
    unavailable = dict(getattr(scores, "score_reference_unavailable", {}))
    for scope, owner in source.scopes.items():
        for record in owner.native:
            if not record.candidate_id or not record.request_id or not record.producer_kind:
                raise ValueError("Producer observation has no authentic Candidate/request/producer binding")
            path = f"{record.producer_kind}.{record.producer}.{record.subject}.{record.metric.name}"
            if record.candidate_id != candidate_id:
                unavailable[path] = (f"original proposal candidate {record.candidate_id} differs from "
                                     f"the scored candidate {candidate_id}; the value was not transferred")
                continue
            matches = [stored for stored in publication.scopes[scope].native
                       if stored.identity == record.identity]
            if matches:
                if (len(matches) != 1 or matches[0].status != record.status
                        or not np.array_equal(matches[0].metric.values, record.metric.values)):
                    raise ValueError(f"{path}: conflicting publication of the same scientific identity")
            else:
                publication.publish_observation(scope, record)
            unavailable.pop(path, None)
    for scope, owner in publication.scopes.items():
        scores.scopes[scope].native = owner.native
    scores.score_reference_unavailable = unavailable
    scores.score_reference_candidate_id = candidate_id


def resolve_score_scalar(scores, oligomer, alias, metric, reference_state=None,
                         replicate=None, reduction=None, *, producer_kind=None,
                         sample=None, seed=None, request_id=None, definition=None,
                         loss_definitions=None, loss_binding=None):
    """Resolve the caller's bound Scores; never manufacture producer identity.

    Historical three-part Evaluator report references retain their declared
    report reduction. New full references consume explicit observations only.
    No missing record, unknown identity or array is converted into a scalar.
    """
    import numpy as np
    from astrolabe.evaluators.scores import Scores, ScoreReferenceError
    from astrolabe.evaluators.evidence import resolve_evaluation_scalar

    reference = EvaluatorMetricReference(
        oligomer, alias, metric, reference_state, replicate, reduction,
        producer_kind, sample, seed, request_id, definition,
    )
    if not isinstance(scores, Scores):
        raise EvaluatorMetricReferenceError(f"{reference}: no canonical Scores bound to this consumer")
    admitted = getattr(scores, "loss_input_binding", None)
    if loss_binding is None:
        loss_binding = admitted
    elif admitted is not None and any(loss_binding.get(k) != v for k, v in admitted.items()):
        raise EvaluatorMetricReferenceError(f"{reference}: stale Loss scoring request")

    def matches_active_loss(record):
        if record.producer_kind != "loss":
            return True
        if loss_binding is not None:
            if (record.candidate_id != loss_binding["candidate_id"]
                    or record.proposal_id != loss_binding.get("proposal_id")
                    or record.subject_kind == "system" and record.subject != loss_binding["system_id"]):
                return False
            if record.request_id != loss_binding["request_id"]:
                # Explicit history is still checked against all supplied
                # qualifiers below, not the active round's definition.
                return request_id is not None and record.request_id == request_id
        # A pending term has no current definition. It cannot borrow an
        # earlier publication, even if the alias and request were reused.
        if loss_definitions is not None:
            active = loss_definitions.get(alias)
            return active is not None and (definition is not None or record.metric.definition == active)
        return True

    matches = [(scope, record) for scope, owner in scores.scopes.items() for record in owner.native
               if (record.subject_kind == "system" if oligomer == "system" else
                   record.subject_kind in {"assembly", "complex"} and record.subject == oligomer)
               and record.producer == alias and record.metric.name == metric
               and (producer_kind is None or record.producer_kind == producer_kind)
               and matches_active_loss(record)]
    # An invocation is not a publication of every metric. Keep every matching
    # publication so the existing report resolver still rejects duplicate calls.
    dispatches = [record for record in scores.evaluation_records or ()
                  if record.evaluator_alias == alias and record.input.oligomer == oligomer]
    legacy = [record for record in dispatches
              if (metric in SCALAR_METRICS and reference.scope == (None, None, None)
                   and any(name == metric for name, _value in record.scalar_scores)
                   or metric not in SCALAR_METRICS
                   and any(row.matches(reference) for row in record.scoped_scalars))]
    extra = (sample, seed, request_id, definition)
    if producer_kind is None and all(value is None for value in extra):
        non_evaluators = [record for _, record in matches
                          if record.producer_kind not in (None, "evaluator")
                          and reference_state is None and replicate is None
                          and (reduction is None or record.reduction == reduction)]
        if legacy and non_evaluators:
            available = [str(EvaluatorMetricReference(
                oligomer, alias, metric, reference_state, replicate, reduction,
                producer_kind="evaluator"))]
            available.extend(observation_reference(record) for record in non_evaluators)
            raise EvaluatorMetricReferenceError(
                f"{reference}: ambiguous producer; available full references: {', '.join(available)}")
        if legacy:
            if metric in SCALAR_METRICS and any(
                sum(name == metric for name, _ in record.scalar_scores) > 1 for record in legacy
            ):
                raise EvaluatorMetricReferenceError(f"{reference}: ambiguous report scalar publications")
            value = resolve_evaluation_scalar(legacy, oligomer, alias, metric,
                                              reference_state, replicate, reduction)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise EvaluatorMetricReferenceError(f"{reference}: expected a finite report scalar")
            return value
        if dispatches and metric in SCALAR_METRICS and reference.scope == (None, None, None):
            # Do not replace an absent report with an arbitrary native sample.
            matches = [(scope, record) for scope, record in matches
                       if record.producer_kind not in (None, "evaluator") or record.sample is None]
    if reference_state is not None or replicate is not None:
        raise EvaluatorMetricReferenceError(
            f"{reference}: state/replicate publication has no canonical identity binding; "
            "use a verified scoped publication, or the existing Evaluator report shorthand")
    matches = [(scope, record) for scope, record in matches
               if (reduction is None or record.reduction == reduction)
               and (request_id is None or record.request_id == request_id)
               and (definition is None or record.metric.definition == definition)
               and (sample is None or record.sample is not None and record.sample.native_id == sample)
               and (seed is None or record.sample is not None and record.sample.seed == seed)]
    if producer_kind == "evaluator" and sample is None and reduction is None:
        from astrolabe.evaluators.aggregation import SCALAR_CONTRACTS

        # The Group's already-declared native reduction is its public scalar
        # view. It does not replace or choose among native SampleKey records.
        defaults = [(scope, record) for scope, record in matches
                    if record.sample is None and any(
                        record.reduction == contract.reduction
                        and any((record.metric.name, record.metric.unit, record.metric.definition)
                                == (name, unit, method) for name, _native, unit, method in contract.metrics)
                        for contract in SCALAR_CONTRACTS.values())]
        if defaults and len({record.request_id for _, record in matches}) == 1:
            matches = defaults
    if len(matches) != 1:
        if not matches:
            path = f"{producer_kind}.{alias}.{oligomer}.{metric}"
            detail = getattr(scores, "score_reference_unavailable", {}).get(path)
            raise EvaluatorMetricReferenceError(
                f"{reference}: {detail or 'no published score in the bound Scores'}")
        available = ', '.join(observation_reference(record) for _, record in matches)
        raise EvaluatorMetricReferenceError(
            f"{reference}: ambiguous score; available full references: {available}")
    scope, selected = matches[0]
    bound_candidate = getattr(scores, "score_reference_candidate_id", None)
    if bound_candidate is not None and selected.candidate_id != bound_candidate:
        raise EvaluatorMetricReferenceError(
            f"{reference}: publication belongs to another candidate; it was not transferred")
    try:
        record = scores.lookup(metric, scope=scope, identity=selected.identity)
    except ScoreReferenceError as exc:
        raise EvaluatorMetricReferenceError(f"{reference}: {exc}") from exc
    if (record.producer_kind is None or record.request_id is None
            or record.candidate_id is None and record.proposal_id is None
            or record.metric.definition is None):
        raise EvaluatorMetricReferenceError(
            f"{reference}: publication lacks an authentic producer/request/candidate-or-proposal/definition binding")
    if record.status != "present":
        raise EvaluatorMetricReferenceError(f"{reference}: published score is {record.status}")
    value = np.asarray(record.metric.values)
    if (record.metric.axes or value.ndim or value.dtype.kind not in "iuf"
            or not math.isfinite(float(value))):
        raise EvaluatorMetricReferenceError(
            f"{reference}: scalar consumer requires a finite scalar with a declared reduction; "
            f"native axes={record.metric.axes!r}")
    return float(value)


class _ExpressionParser(ast.NodeTransformer):
    def __init__(self):
        self.references = []
        self.names = set()
        self.attributes = set()
        self.loss_attributes = set()
        self.best_direct_terms = set()

    def visit_Name(self, node):
        self.names.add(node.id)
        return node

    @staticmethod
    def _reference_path(node):
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            parts.reverse()
            if len(parts) == 4 and parts[0] in PRODUCER_KINDS:
                kind, alias, subject, metric = parts
                return subject, alias, metric, kind
            if len(parts) == 4 and parts[0] not in _EXPRESSION_NAMESPACES:
                raise SyntaxError(f"Unknown score producer type {parts[0]!r}; use {sorted(PRODUCER_KINDS)}")
        if (
            isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name) and _is_oligomer_identifier(node.value.value.id)
        ):
            return node.value.value.id, node.value.attr, node.attr, None
        return None

    def _resolve(self, node, reference):
        self.references.append(reference)
        if reference.producer_kind == "loss":
            self.names.add(reference.alias)
        arguments = (reference.oligomer, reference.alias, reference.metric)
        qualifiers = {name: getattr(reference, name) for name in
                      ("reference_state", "replicate", "reduction", "producer_kind",
                       "sample", "seed", "request_id", "definition")}
        replacement = ast.Call(
            func=ast.Name(id=_RESOLVER, ctx=ast.Load()),
            args=[ast.Constant(part) for part in arguments],
            keywords=[ast.keyword(arg=name, value=ast.Constant(value))
                      for name, value in qualifiers.items() if value is not None],
        )
        return ast.copy_location(replacement, node)

    def visit_Call(self, node):
        path = self._reference_path(node.func)
        if path is None:
            return self.generic_visit(node)
        subject, alias, metric, producer_kind = path
        name = str(EvaluatorMetricReference(subject, alias, metric, producer_kind=producer_kind))
        if node.args or not node.keywords:
            raise SyntaxError(f"{name}: use literal reference_state, replicate or reduction keyword arguments")
        scope = {}
        for keyword in node.keywords:
            key = keyword.arg
            if key not in {"reference_state", "replicate", "reduction", "sample", "seed",
                           "request_id", "definition"} or key in scope:
                raise SyntaxError(f"{name}: unexpected or repeated qualifier {key!r}")
            value = keyword.value.value if isinstance(keyword.value, ast.Constant) else None
            if key in {"replicate", "seed"}:
                if type(value) is not int or value < 0:
                    raise SyntaxError(f"{name}: {key} must be a nonnegative integer literal")
            elif not isinstance(value, str) or not value.strip():
                raise SyntaxError(f"{name}: {key} must be a nonempty string literal")
            scope[key] = value
        if "replicate" in scope and "reduction" in scope:
            raise SyntaxError(f"{name}: replicate and reduction are mutually exclusive")
        if "seed" in scope and "sample" not in scope:
            raise SyntaxError(f"{name}: seed requires an explicit native sample")
        if "sample" in scope and "reduction" in scope:
            raise SyntaxError(f"{name}: native sample and reduction are mutually exclusive")
        return self._resolve(node, EvaluatorMetricReference(subject, alias, metric,
                            producer_kind=producer_kind, **scope))

    def visit_Attribute(self, node):
        path = self._reference_path(node)
        if path is not None:
            subject, alias, metric, producer_kind = path
            return self._resolve(node, EvaluatorMetricReference(subject, alias, metric, producer_kind=producer_kind))
        self.attributes.add(node.attr)
        if isinstance(node.value, ast.Name) and node.value.id == "best":
            self.best_direct_terms.add(node.attr)
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name) or root.id != "best":
            self.loss_attributes.add(node.attr)
        return self.generic_visit(node)


@dataclass(frozen=True)
class ScoreExpression:
    code: CodeType
    references: tuple[EvaluatorMetricReference, ...]
    names: frozenset[str]
    attributes: frozenset[str]
    loss_attributes: frozenset[str]
    best_direct_terms: frozenset[str]

    def evaluate(self, globals_, context, resolve_reference):
        if self.references:
            globals_ = {**globals_, _RESOLVER: resolve_reference}
            context = {**context, _RESOLVER: resolve_reference}
        return eval(self.code, globals_, context)


def parse_score_expression(expression: str | int | float) -> ScoreExpression:
    return _parse_score_text(expression_text(expression))


def inspect_score_expression(expression, path, errors, *, qualified=None):
    """Collect dependency metadata with the shared config diagnostic format."""
    if expression is None:
        return None
    try:
        parsed = parse_score_expression(expression_source(expression, path=path))
    except SyntaxError as exc:
        code = "E_SYNTAX" if exc.lineno else "E_PARAMETER"
        errors.append(str(ExpressionTypeError(path, code, exc.msg)))
        return None
    except (ExpressionTypeError, ValueError) as exc:
        errors.append(str(exc))
        return None
    if qualified is not None and parsed.references:
        qualified[path] = parsed.references
    return parsed


@lru_cache(maxsize=256)
def _parse_score_text(expression: str) -> ScoreExpression:
    parser = _ExpressionParser()
    tree = parser.visit(deepcopy(parse_expression(expression)))
    return ScoreExpression(
        code=compile(ast.fix_missing_locations(tree), "<score expression>", "eval"),
        references=tuple(dict.fromkeys(parser.references)),
        names=frozenset(parser.names),
        attributes=frozenset(parser.attributes),
        loss_attributes=frozenset(parser.loss_attributes),
        best_direct_terms=frozenset(parser.best_direct_terms),
    )


def _numpy_builtin_signature(leaf, numpy_major):
    """Signatures for public NumPy builtins without Python metadata."""
    schemas = {
        "where": (("condition",), (("x", None), ("y", None)), (), True),
        "zeros": (("shape",), (("dtype", None), ("order", "C")), (("like", None),), False),
        "empty": (("shape",), (("dtype", None), ("order", "C")), (("like", None),), False),
        "concatenate": (("arrays",), (("axis", 0), ("out", None)),
                        (("dtype", None), ("casting", "same_kind")), False),
        "dot": (("a", "b"), (("out", None),), (), False),
        "inner": (("a", "b"), (), (), True),
        "vdot": (("a", "b"), (), (), True),
        "bincount": (("x",), (("weights", None), ("minlength", 0)), (), False),
        "arange": (("start",), (("stop", None), ("step", 1), ("dtype", None)),
                   (("like", None),), False),
    }
    if leaf not in schemas:
        return None
    required, optional, keywords, positional_only = schemas[leaf]
    if numpy_major >= 2 and leaf in {"zeros", "empty", "arange"}:
        keywords = (*keywords, ("device", None))
    kind = Parameter.POSITIONAL_ONLY if positional_only else Parameter.POSITIONAL_OR_KEYWORD
    return Signature([
        *(Parameter(key, kind) for key in required),
        *(Parameter(key, kind, default=value) for key, value in optional),
        *(Parameter(key, Parameter.KEYWORD_ONLY, default=value) for key, value in keywords),
    ])


def _validate_where(node):
    if len(node.args) == 2:
        raise ValueError("either both x and y or neither must be provided")


def _validate_clamp(node):
    arguments = dict(zip(("x", "lo", "hi"), node.args))
    arguments.update((keyword.arg, keyword.value) for keyword in node.keywords)
    try:
        lo, hi = (ast.literal_eval(arguments[name]) for name in ("lo", "hi"))
    except ValueError:
        return  # A bound can depend on the current candidate.
    if lo > hi:
        raise ValueError("clamp requires lo <= hi")


def _numpy_ufunc_signature(function):
    parameters = [Parameter(f"x{i}", Parameter.POSITIONAL_ONLY) for i in range(function.nin)]
    if function.nout > 1:
        parameters.extend(Parameter(f"out{i}", Parameter.POSITIONAL_ONLY, default=None)
                          for i in range(function.nout))
    parameters.append(Parameter("out", Parameter.KEYWORD_ONLY if function.nout > 1
                                else Parameter.POSITIONAL_OR_KEYWORD, default=None))
    keywords = [("casting", "same_kind"), ("order", "K"), ("dtype", None),
                ("subok", True), ("signature", None)]
    if function.signature is None:
        keywords.append(("where", True))
    else:
        keywords.extend((("axes", None), ("axis", None), ("keepdims", False)))
    parameters.extend(Parameter(key, Parameter.KEYWORD_ONLY, default=value) for key, value in keywords)
    return Signature(parameters)


def _numeric_result(name, arguments, infer):
    if name == "np.where":
        if "x" not in arguments:
            return SEQUENCE
        return SEQUENCE if any(infer(value) == SEQUENCE for value in arguments.values()) else NUMBER
    if name in {"min", "max"}:
        items = arguments["values"]
        if len(items) > 1 and "default" in arguments:
            raise ValueError("default is only allowed for a single iterable argument")
        if len(items) == 1:
            item = items[0]
            if isinstance(item, (ast.List, ast.Tuple, ast.Set)):
                if not item.elts:
                    if "default" not in arguments:
                        raise ValueError("empty iterable requires a default")
                    return infer(arguments["default"])
                items = item.elts
            else:
                return STRING if infer(item) == STRING else ANY
        values = {infer(item) for item in items}
        if ANY in values:
            return ANY
        if len(values) == 1:
            return values.pop()
        if values <= {INTEGER, NUMBER, BOOLEAN}:
            return NUMBER if NUMBER in values else INTEGER
        raise ValueError("iterable elements must have comparable types")
    if name == "round" and ("ndigits" not in arguments or
                            isinstance(arguments["ndigits"], ast.Constant) and arguments["ndigits"].value is None):
        return INTEGER
    values = []
    for parameter, argument in arguments.items():
        if parameter in {"key", "ndigits"}:
            continue
        items = argument if isinstance(argument, tuple) else (argument,)
        for item in items:
            if isinstance(item, (ast.List, ast.Tuple, ast.Set)):
                values.extend(infer(element) for element in item.elts)
            else:
                values.append(infer(item))
    if values and all(value in {INTEGER, BOOLEAN} for value in values):
        return INTEGER
    if values and all(value == STRING for value in values):
        return STRING
    return INTEGER if not values and name in {"sum", "math.prod"} else NUMBER


@lru_cache(maxsize=128)
def score_function(name):
    """Static signatures for the operations exposed by LossEngine."""
    import builtins

    owner, _, leaf = name.partition(".")
    known_numeric = True
    if owner == "math" and leaf and not leaf.startswith("_"):
        function = getattr(math, leaf, None)
        if not callable(function):
            return None
        output = BOOLEAN if leaf in {"isclose", "isfinite", "isinf", "isnan"} else NUMBER
        if leaf in {"ceil", "floor", "trunc", "factorial", "comb", "perm", "gcd", "lcm", "isqrt"}:
            output = INTEGER
        if leaf in {"modf", "frexp"}:
            output = SEQUENCE
    elif owner == "np" and leaf and all(not part.startswith("_") for part in leaf.split(".")):
        import numpy as np

        function = np
        for part in leaf.split("."):
            function = getattr(function, part, None)
        if not callable(function):
            return None
        known_numeric = leaf in {
            "mean", "std", "sum", "min", "max", "minimum", "maximum", "clip",
            "median", "exp", "log", "sqrt", "tanh", "abs", "linalg.norm",
            "where", "dot", "inner", "vdot", "round", "around",
            "arange",
            "isfinite", "isnan", "isinf", "all", "any", "isclose", "allclose",
        }
        output = NUMBER if known_numeric else ANY
        if leaf in {"array", "asarray", "zeros", "ones", "empty", "arange", "linspace", "stack", "concatenate", "bincount"}:
            output = SEQUENCE
        if leaf in {"isfinite", "isnan", "isinf", "all", "any", "isclose", "allclose"}:
            output = BOOLEAN
        if isinstance(function, type) and issubclass(function, np.generic):
            output = (INTEGER if issubclass(function, np.integer) else
                      NUMBER if issubclass(function, np.floating) else
                      BOOLEAN if issubclass(function, np.bool_) else
                      STRING if issubclass(function, np.str_) else leaf)
        if getattr(function, "nout", 1) > 1:
            output = SEQUENCE
    elif name in {"abs", "max", "min", "sum", "len", "round"}:
        function = getattr(builtins, name)
        output = INTEGER if name == "len" else NUMBER
    elif name in {"exp", "log", "sqrt", "tanh", "sigmoid"}:
        function, output = getattr(math, name if name != "sigmoid" else "exp"), NUMBER
    elif name == "clamp":
        parameters = Signature([
            Parameter(key, Parameter.POSITIONAL_OR_KEYWORD) for key in ("x", "lo", "hi")
        ])
        return FunctionSpec(parameters, NUMBER, tuple((key, SCALAR) for key in parameters.parameters),
                            validate=_validate_clamp)
    else:
        return None
    try:
        parameters = (Signature([Parameter("x", Parameter.POSITIONAL_OR_KEYWORD)])
                      if name == "sigmoid" else
                      _numpy_ufunc_signature(function) if owner == "np" and hasattr(function, "nin")
                      else signature(function))
    except (ValueError, TypeError):
        if name in {"min", "max"}:
            parameters = Signature([
                Parameter("values", Parameter.VAR_POSITIONAL),
                Parameter("default", Parameter.KEYWORD_ONLY, default=None),
                Parameter("key", Parameter.KEYWORD_ONLY, default=None),
            ])
        elif name in {"log", "math.log"}:
            parameters = Signature([Parameter("x", Parameter.POSITIONAL_ONLY),
                                    Parameter("base", Parameter.POSITIONAL_ONLY, default=math.e)])
        elif name == "math.hypot":
            parameters = Signature([Parameter("coordinates", Parameter.VAR_POSITIONAL)])
        elif name in {"np.array", "np.asarray"}:
            keyword_defaults = (
                (("copy", True), ("order", "K"), ("subok", False), ("ndmin", 0), ("like", None))
                if leaf == "array" else (("like", None),)
            )
            array_parameters = [
                Parameter("object" if leaf == "array" else "a", Parameter.POSITIONAL_OR_KEYWORD),
                Parameter("dtype", Parameter.POSITIONAL_OR_KEYWORD, default=None),
            ]
            if leaf == "asarray":
                array_parameters.append(Parameter("order", Parameter.POSITIONAL_OR_KEYWORD, default=None))
                if int(np.__version__.split(".")[0]) >= 2:
                    keyword_defaults = (*keyword_defaults, ("device", None), ("copy", None))
            array_parameters.extend(Parameter(key, Parameter.KEYWORD_ONLY, default=default)
                                    for key, default in keyword_defaults)
            parameters = Signature(array_parameters)
        elif owner == "np":
            parameters = _numpy_builtin_signature(leaf, int(np.__version__.split(".")[0]))
            if parameters is None and isinstance(function, type) and issubclass(function, np.generic):
                parameters = Signature([Parameter("x", Parameter.POSITIONAL_ONLY, default=0)])
            if parameters is None:
                # Runtime-exposed callables without a declared schema remain dynamic.
                parameters = Signature([Parameter("args", Parameter.VAR_POSITIONAL),
                                        Parameter("kwargs", Parameter.VAR_KEYWORD)])
        else:
            return None
    types, elements = [], []
    for parameter in parameters.parameters.values():
        accepted = SCALAR if known_numeric else (ANY,)
        if owner == "np" and known_numeric:
            accepted = (*SCALAR, SEQUENCE)
        if name == "np.arange" and parameter.name in {"start", "stop", "step"}:
            accepted = (*SCALAR, NONE) if parameter.name == "stop" else SCALAR
        if owner == "math" and leaf in {"fsum", "prod", "dist"} and parameter.name not in {"start"}:
            accepted = (SEQUENCE,)
        if owner == "math" and leaf in {"factorial", "comb", "perm", "gcd", "lcm", "isqrt"}:
            accepted = (INTEGER, BOOLEAN)
        if name == "math.perm" and parameter.name == "k":
            accepted = (INTEGER, BOOLEAN, NONE)
        if name == "math.ldexp" and parameter.name == "i":
            accepted = (INTEGER, BOOLEAN)
        if name in {"min", "max"} and parameter.name in {"values", "default"}:
            accepted = (ANY,) if parameter.name == "default" else (*SCALAR, STRING, SEQUENCE)
        if name == "len":
            accepted = (SEQUENCE, MAPPING, STRING)
        if name == "sum" and parameter.name == "iterable":
            accepted = (SEQUENCE,)
        if owner == "np" and parameter.name in {"shape", "axis"}:
            accepted = (INTEGER, SEQUENCE, NONE)
            elements.append((parameter.name, (INTEGER,)))
        elif parameter.name == "ndigits":
            accepted = (INTEGER, NONE)
        elif owner == "np" and parameter.name == "ord":
            accepted = (*SCALAR, STRING, NONE)
        elif (owner == "np" and parameter.name in {"a_min", "a_max", "initial"}
              or name == "np.clip" and parameter.name in {"min", "max"}):
            accepted = (*SCALAR, SEQUENCE, NONE)
        elif parameter.name in {"keepdims", "equal_nan", "endpoint", "retstep", "subok"}:
            accepted = (BOOLEAN,)
        elif owner == "np" and parameter.name in {"ndmin", "num", "decimals", "minlength"}:
            accepted = (INTEGER,)
        elif owner == "np" and parameter.name in {"casting", "order", "signature", "device"}:
            accepted = (STRING, NONE)
        elif name in {"np.array", "np.asarray"}:
            accepted = {
                "copy": (BOOLEAN, NONE), "subok": (BOOLEAN,), "ndmin": (INTEGER,),
                "order": (STRING, NONE),
            }.get(parameter.name, accepted)
        elif parameter.name in {"out", "dtype", "where"}:
            accepted = (ANY,)
        elif parameter.name == "key":
            accepted = (NONE,)
        if parameter.kind == Parameter.VAR_KEYWORD:
            accepted = (ANY,)
        types.append((parameter.name, accepted))
        if parameter.name in {"values", "iterable", "seq", "p", "q"} and known_numeric:
            elements.append((parameter.name, (*SCALAR, STRING, SEQUENCE, NONE) if name in {"min", "max"} else SCALAR))
        if owner == "np" and known_numeric and parameter.name in {"a", "b", "x", "x0", "x1", "x2", "y", "condition"}:
            elements.append((parameter.name, SCALAR))
    return FunctionSpec(
        parameters, output, tuple(types),
        validate=_validate_where if name == "np.where" else None,
        minimum_args=1 if name in {"min", "max"} else 0,
        single_argument_types=(SEQUENCE, STRING) if name in {"min", "max"} else None,
        parameter_element_types=tuple(elements),
        nested_parameters=tuple(parameter for parameter, _ in elements if owner == "np" and parameter not in {"axis", "shape"}),
        result_type=partial(_numeric_result, name) if name in {"abs", "round", "min", "max", "sum", "math.prod", "np.where"} else None,
    )


def score_expression_contract(reference, *, output_types=SCALAR):
    def function(name):
        parts = name.split(".")
        if ((len(parts) == 3 and _is_oligomer_identifier(parts[0])
             or len(parts) == 4 and parts[0] in PRODUCER_KINDS)
                and reference(name) is not None):
            return FunctionSpec(Signature([
                Parameter(key, Parameter.KEYWORD_ONLY, default=None)
                for key in ("reference_state", "replicate", "reduction", "sample", "seed",
                            "request_id", "definition")
            ]), parameter_types=(("reference_state", (STRING,)),
                                 ("replicate", (INTEGER,)), ("reduction", (STRING,)),
                                 ("sample", (STRING,)), ("seed", (INTEGER,)),
                                 ("request_id", (STRING,)), ("definition", (STRING,))),
                literal_arguments=True)
        return score_function(name)

    return ExpressionContract(output_types=output_types, reference=reference, function=function)

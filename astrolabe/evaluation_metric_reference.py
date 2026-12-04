"""Shared parser for expression references to an evaluator's published scalars."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from inspect import Parameter, Signature, signature
import math
from types import CodeType

from astrolabe.expression_typecheck import (
    ANY, BOOLEAN, INTEGER, MAPPING, NONE, NUMBER, SCALAR, SEQUENCE, STRING,
    ExpressionContract, ExpressionTypeError, FunctionSpec, expression_source, parse_expression,
)
from astrolabe.stage_config import expression_text


# Existing Scores report metrics: see score_snapshot.safe_metric_mean.
SCALAR_METRICS = ("plddt", "ptm", "iptm")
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

    def __str__(self):
        path = f"{self.oligomer}.{self.alias}.{self.metric}"
        arguments = ", ".join(
            f"{name}={getattr(self, name)!r}" for name in ("reference_state", "replicate", "reduction")
            if getattr(self, name) is not None
        )
        return f"{path}({arguments})" if arguments else path

    @property
    def scope(self):
        return self.reference_state, self.replicate, self.reduction


class EvaluatorMetricReferenceError(ValueError):
    """The bound evaluation cannot supply a qualified scalar."""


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
        if (
            isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name) and _is_oligomer_identifier(node.value.value.id)
        ):
            return node.value.value.id, node.value.attr, node.attr
        return None

    def _resolve(self, node, reference):
        self.references.append(reference)
        arguments = (reference.oligomer, reference.alias, reference.metric)
        if reference.scope != (None, None, None):
            arguments += reference.scope
        replacement = ast.Call(
            func=ast.Name(id=_RESOLVER, ctx=ast.Load()),
            args=[ast.Constant(part) for part in arguments],
            keywords=[],
        )
        return ast.copy_location(replacement, node)

    def visit_Call(self, node):
        path = self._reference_path(node.func)
        if path is None:
            return self.generic_visit(node)
        name = ".".join(path)
        if node.args or not node.keywords:
            raise SyntaxError(f"{name}: use literal reference_state, replicate or reduction keyword arguments")
        scope = {}
        for keyword in node.keywords:
            key = keyword.arg
            if key not in {"reference_state", "replicate", "reduction"} or key in scope:
                raise SyntaxError(f"{name}: unexpected or repeated qualifier {key!r}")
            value = keyword.value.value if isinstance(keyword.value, ast.Constant) else None
            if key == "replicate":
                if type(value) is not int or value < 0:
                    raise SyntaxError(f"{name}: replicate must be a nonnegative integer literal")
            elif not isinstance(value, str) or not value.strip():
                raise SyntaxError(f"{name}: {key} must be a nonempty string literal")
            scope[key] = value
        if "replicate" in scope and "reduction" in scope:
            raise SyntaxError(f"{name}: replicate and reduction are mutually exclusive")
        return self._resolve(node, EvaluatorMetricReference(*path, **scope))

    def visit_Attribute(self, node):
        path = self._reference_path(node)
        if path is not None:
            return self._resolve(node, EvaluatorMetricReference(*path))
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
        }
        output = NUMBER if known_numeric else ANY
        if leaf in {"array", "asarray", "zeros", "ones", "empty", "arange", "linspace", "stack", "concatenate"}:
            output = SEQUENCE
        if leaf in {"isfinite", "isnan", "isinf", "all", "any", "isclose", "allclose"}:
            output = BOOLEAN
    elif name in {"abs", "max", "min", "sum", "len", "round"}:
        function = getattr(builtins, name)
        output = INTEGER if name == "len" else NUMBER
    elif name in {"exp", "log", "sqrt", "tanh", "sigmoid"}:
        function, output = getattr(math, name if name != "sigmoid" else "exp"), NUMBER
    else:
        return None
    try:
        parameters = (Signature([Parameter("x", Parameter.POSITIONAL_OR_KEYWORD)])
                      if name == "sigmoid" else signature(function))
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
                if leaf == "array" else (("order", None), ("like", None))
            )
            array_parameters = [
                Parameter("object" if leaf == "array" else "a", Parameter.POSITIONAL_OR_KEYWORD),
                Parameter("dtype", Parameter.POSITIONAL_OR_KEYWORD, default=None),
            ]
            array_parameters.extend(Parameter(key, Parameter.KEYWORD_ONLY, default=default)
                                    for key, default in keyword_defaults)
            parameters = Signature(array_parameters)
        elif hasattr(function, "nin"):
            parameters = Signature([Parameter(f"x{i}", Parameter.POSITIONAL_ONLY)
                                    for i in range(function.nin)])
        else:
            return None
    types = []
    for parameter in parameters.parameters.values():
        accepted = SCALAR if known_numeric else (ANY,)
        if name == "sum" or owner == "np" and known_numeric:
            accepted = (*SCALAR, SEQUENCE)
        if owner == "math" and leaf in {"fsum", "prod", "dist"} and parameter.name not in {"start"}:
            accepted = (SEQUENCE,)
        if owner == "math" and leaf in {"factorial", "comb", "perm", "gcd", "lcm", "isqrt"}:
            accepted = (INTEGER,)
        if name == "math.perm" and parameter.name == "k":
            accepted = (INTEGER, NONE)
        if name == "math.ldexp" and parameter.name == "i":
            accepted = (INTEGER,)
        if name == "len":
            accepted = (SEQUENCE, MAPPING, STRING)
        if name == "sum" and parameter.name == "iterable":
            accepted = (SEQUENCE,)
        if parameter.name == "axis":
            accepted = (INTEGER, SEQUENCE, NONE)
        elif parameter.name == "ndigits":
            accepted = (INTEGER, NONE)
        elif owner == "np" and parameter.name == "ord":
            accepted = (*SCALAR, STRING, NONE)
        elif owner == "np" and parameter.name in {"a_min", "a_max", "initial"}:
            accepted = (*SCALAR, SEQUENCE, NONE)
        elif parameter.name == "keepdims":
            accepted = (BOOLEAN,)
        elif name in {"np.array", "np.asarray"}:
            accepted = {
                "copy": (BOOLEAN,), "subok": (BOOLEAN,), "ndmin": (INTEGER,),
                "order": (STRING, NONE),
            }.get(parameter.name, accepted)
        elif parameter.name in {"out", "dtype", "where"}:
            accepted = (ANY,)
        elif parameter.name == "key":
            accepted = (NONE,)
        types.append((parameter.name, accepted))
    return FunctionSpec(
        parameters, output, tuple(types),
        minimum_args=1 if name in {"min", "max"} else 0,
        single_argument_types=(SEQUENCE,) if name in {"min", "max"} else None,
        sequence_element_types=SCALAR if known_numeric and name != "len" else None,
    )


def score_expression_contract(reference, *, output_types=SCALAR):
    def function(name):
        parts = name.split(".")
        if len(parts) == 3 and _is_oligomer_identifier(parts[0]) and reference(name) is not None:
            return FunctionSpec(Signature([
                Parameter(key, Parameter.KEYWORD_ONLY, default=None)
                for key in ("reference_state", "replicate", "reduction")
            ]), parameter_types=(("reference_state", (STRING,)),
                                 ("replicate", (INTEGER,)), ("reduction", (STRING,))),
                literal_arguments=True)
        return score_function(name)

    return ExpressionContract(output_types=output_types, reference=reference, function=function)

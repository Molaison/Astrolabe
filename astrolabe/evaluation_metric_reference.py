"""Shared parser for expression references to an evaluator's published scalars."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache, partial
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
        if len(parts) == 3 and _is_oligomer_identifier(parts[0]) and reference(name) is not None:
            return FunctionSpec(Signature([
                Parameter(key, Parameter.KEYWORD_ONLY, default=None)
                for key in ("reference_state", "replicate", "reduction")
            ]), parameter_types=(("reference_state", (STRING,)),
                                 ("replicate", (INTEGER,)), ("reduction", (STRING,))),
                literal_arguments=True)
        return score_function(name)

    return ExpressionContract(output_types=output_types, reference=reference, function=function)

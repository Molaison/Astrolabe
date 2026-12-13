"""Static expression contracts. This module never evaluates an expression."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from inspect import Parameter, Signature
import math
from typing import Callable

NUMBER = "number"
INTEGER = "integer"
BOOLEAN = "boolean"
STRING = "string"
NONE = "null"
SEQUENCE = "sequence"
MAPPING = "mapping"
SELECTION = "selection"
ANY = "any"
SCALAR = (NUMBER, BOOLEAN)
NUMERIC = (NUMBER, INTEGER, BOOLEAN)


def _accepts(actual, expected):
    return (actual == ANY or ANY in expected or actual in expected
            or actual == INTEGER and NUMBER in expected)


@dataclass(frozen=True)
class ExpressionDiagnostic:
    path: str
    code: str
    message: str

    def __str__(self):
        return f"{self.path}: [{self.code}] {self.message}"


class ExpressionTypeError(ValueError):
    def __init__(self, path, code, message):
        self.diagnostic = ExpressionDiagnostic(path, code, message)
        super().__init__(str(self.diagnostic))


@lru_cache(maxsize=512)
def parse_expression(text: str) -> ast.Expression:
    """Shared read-only syntax tree; transformers must copy before visiting."""
    return ast.parse(text, mode="eval")


def literal_type(value):
    if value is None:
        return NONE
    if type(value) is bool:
        return BOOLEAN
    if isinstance(value, int):
        return INTEGER
    if isinstance(value, float):
        return NUMBER
    if isinstance(value, str):
        return STRING
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            literal_type(item)
        return SEQUENCE
    if isinstance(value, dict):
        for key, item in value.items():
            literal_type(key)
            literal_type(item)
        return MAPPING
    raise TypeError(f"unsupported literal type {type(value).__name__}")


def expression_source(value, *, path):
    if value is None or value == "???":
        raise ExpressionTypeError(path, "E_MISSING", "expression value is required")
    if not isinstance(value, (str, int, float)):
        raise ExpressionTypeError(path, "E_TYPE", "expected an expression string or scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise ExpressionTypeError(path, "E_TYPE", "expression constants must be finite")
    text = str(value)
    if not text.strip():
        raise ExpressionTypeError(path, "E_EMPTY", "expression must not be empty")
    return text


@dataclass(frozen=True)
class FunctionSpec:
    signature: Signature
    output_type: str = NUMBER
    parameter_types: tuple[tuple[str, tuple[str, ...]], ...] = ()
    literal_arguments: bool = False
    validate: Callable | None = None
    minimum_args: int = 0
    single_argument_types: tuple[str, ...] | None = None
    parameter_element_types: tuple[tuple[str, tuple[str, ...]], ...] = ()
    nested_parameters: tuple[str, ...] = ()
    result_type: Callable | None = None


@dataclass(frozen=True)
class ExpressionContract:
    """Owners declare their namespace, callable signatures and result types."""

    input_types: tuple[tuple[str, str], ...] = ()
    output_types: tuple[str, ...] = SCALAR
    reference: Callable[[str], str | None] | None = None
    function: Callable[[str], FunctionSpec | None] | None = None
    selection: bool = False
    allowed_nodes: tuple[type[ast.AST], ...] | None = None


def dotted_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


class ExpressionChecker:
    """One namespace per checker; cache successful checks, never runtime values."""

    def __init__(self, contract: ExpressionContract):
        self.contract = contract
        self.inputs = dict(contract.input_types)
        self.checked = {}

    def check(self, value, *, path, output_types=None, tree=None):
        def fail(code, message):
            raise ExpressionTypeError(path, code, message)

        text = expression_source(value, path=path)
        if tree is None:
            try:
                tree = parse_expression(text)
            except SyntaxError as exc:
                fail("E_SYNTAX", f"{exc.msg} at column {exc.offset or 1}")
        if text not in self.checked:
            if self.contract.allowed_nodes is not None:
                for node in ast.walk(tree):
                    if not isinstance(node, self.contract.allowed_nodes):
                        fail("E_SYNTAX", f"unsupported expression syntax {type(node).__name__}")
            self.checked[text] = self._infer(tree.body, fail)
        result = self.checked[text]
        expected = self.contract.output_types if output_types is None else output_types
        if not _accepts(result, expected):
            fail("E_TYPE", f"expected {' or '.join(expected)} result, got {result}")
        return result

    def _infer(self, node, fail):
        def require(actual, expected, context):
            if not _accepts(actual, expected):
                fail("E_TYPE", f"{context} requires {' or '.join(expected)}, got {actual}")

        infer = lambda item: self._infer(item, fail)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float) and not math.isfinite(node.value):
                fail("E_TYPE", "expression constants must be finite")
            if self.contract.selection and (node.value is None or type(node.value) is bool):
                return SELECTION
            try:
                return literal_type(node.value)
            except TypeError as exc:
                fail("E_TYPE", str(exc))
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = dotted_name(node)
            result = self.inputs.get(name)
            if result is None and self.contract.reference is not None:
                try:
                    result = self.contract.reference(name) if name else None
                except ExpressionTypeError:
                    raise
                except ValueError as exc:
                    fail("E_PARAMETER", str(exc))
            if result is None:
                fail("E_REFERENCE", f"unknown reference {name or ast.unparse(node)!r}")
            return result
        if isinstance(node, ast.Call):
            name = dotted_name(node.func)
            try:
                function = self.contract.function(name) if name and self.contract.function else None
            except ExpressionTypeError:
                raise
            except ValueError as exc:
                fail("E_PARAMETER", str(exc))
            if function is None:
                fail("E_FUNCTION", f"unknown or unsupported function {name or ast.unparse(node.func)!r}")
            if len(node.args) < function.minimum_args:
                fail("E_PARAMETER", f"{name}() requires at least {function.minimum_args} positional argument(s)")
            keywords = {}
            for keyword in node.keywords:
                if keyword.arg is None or keyword.arg in keywords:
                    fail("E_PARAMETER", f"{name}(): keyword names must be explicit and unique")
                keywords[keyword.arg] = keyword.value
            try:
                bound = function.signature.bind(*node.args, **keywords)
            except TypeError as exc:
                fail("E_PARAMETER", f"{name}(): {exc}; expected {name}{function.signature}")
            parameter_types = dict(function.parameter_types)
            element_types = dict(function.parameter_element_types)
            for parameter, argument in bound.arguments.items():
                kind = function.signature.parameters[parameter].kind
                expected = parameter_types.get(parameter, (ANY,))
                if kind == Parameter.VAR_POSITIONAL and len(node.args) == 1 and function.single_argument_types:
                    expected = function.single_argument_types
                arguments = (argument.values() if kind == Parameter.VAR_KEYWORD else
                             argument if kind == Parameter.VAR_POSITIONAL else (argument,))
                for item in arguments:
                    if function.literal_arguments:
                        try:
                            literal = ast.literal_eval(item)
                        except (ValueError, TypeError):
                            fail("E_PARAMETER", f"{name}(): {parameter} must be a literal")
                        try:
                            actual = literal_type(literal)
                        except TypeError as exc:
                            fail("E_TYPE", str(exc))
                        if isinstance(literal, float) and not math.isfinite(literal):
                            fail("E_PARAMETER", f"{name}(): {parameter} must be finite")
                        if isinstance(literal, str) and (not literal.strip() or literal == "???"):
                            fail("E_PARAMETER", f"{name}(): {parameter} must not be empty or missing")
                    else:
                        actual = infer(item)
                    require(actual, expected, f"{name}().{parameter}")
                    if parameter in element_types and isinstance(item, (ast.List, ast.Tuple, ast.Set)):
                        def check_elements(container, context):
                            for index, element in enumerate(container.elts):
                                element_context = f"{context}[{index}]"
                                if parameter in function.nested_parameters and isinstance(element, (ast.List, ast.Tuple, ast.Set)):
                                    check_elements(element, element_context)
                                else:
                                    if function.literal_arguments:
                                        try:
                                            element_type = literal_type(ast.literal_eval(element))
                                        except TypeError as exc:
                                            fail("E_TYPE", str(exc))
                                    else:
                                        element_type = infer(element)
                                    require(element_type, element_types[parameter], element_context)
                        check_elements(item, f"{name}().{parameter}")
            if function.validate is not None:
                try:
                    function.validate(node)
                except (ValueError, TypeError, SyntaxError) as exc:
                    fail("E_PARAMETER", f"{name}(): {exc}")
            if function.result_type is not None:
                try:
                    return function.result_type(bound.arguments, infer)
                except ExpressionTypeError:
                    raise
                except (TypeError, ValueError) as exc:
                    fail("E_TYPE", f"{name}(): {exc}")
            return function.output_type
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not self.contract.selection:
            for item in node.elts:
                infer(item)
            return SEQUENCE
        if isinstance(node, ast.Dict) and not self.contract.selection:
            for key, value in zip(node.keys, node.values):
                if key is None:
                    fail("E_SYNTAX", "dictionary expansion is unsupported")
                infer(key)
                infer(value)
            return MAPPING
        if isinstance(node, ast.BinOp):
            left, right = infer(node.left), infer(node.right)
            if self.contract.selection:
                if not isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Sub, ast.Add)):
                    fail("E_TYPE", "unsupported selection operator")
                require(left, (SELECTION,), "selection operator")
                require(right, (SELECTION,), "selection operator")
                return SELECTION
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
                fail("E_TYPE", "unsupported numeric operator")
            if isinstance(node.op, ast.Add) and left == right == STRING:
                return STRING
            require(left, SCALAR, "arithmetic")
            require(right, SCALAR, "arithmetic")
            if left in (INTEGER, BOOLEAN) and right in (INTEGER, BOOLEAN):
                if isinstance(node.op, ast.Pow):
                    try:
                        exponent = ast.literal_eval(node.right)
                    except (ValueError, TypeError):
                        return NUMBER
                    return INTEGER if isinstance(exponent, int) and exponent >= 0 else NUMBER
                if not isinstance(node.op, ast.Div):
                    return INTEGER
            return NUMBER
        if isinstance(node, ast.BoolOp):
            values = [infer(item) for item in node.values]
            if self.contract.selection:
                for value in values:
                    require(value, (SELECTION,), "selection operator")
                return SELECTION
            # Python and/or return an operand, including numeric soft thresholds.
            if len(set(values)) == 1:
                return values[0]
            if all(value in NUMERIC for value in values):
                return INTEGER if all(value in (INTEGER, BOOLEAN) for value in values) else NUMBER
            fail("E_TYPE", f"boolean operands disagree: {' and '.join(values)}")
        if isinstance(node, ast.UnaryOp):
            result = infer(node.operand)
            if self.contract.selection and isinstance(node.op, (ast.Not, ast.Invert)):
                require(result, (SELECTION,), "selection complement")
                return SELECTION
            if isinstance(node.op, ast.Not):
                return BOOLEAN
            if isinstance(node.op, (ast.UAdd, ast.USub)) and not self.contract.selection:
                require(result, SCALAR, "unary arithmetic")
                return INTEGER if result in (INTEGER, BOOLEAN) else NUMBER
        if isinstance(node, ast.Compare) and not self.contract.selection:
            left = infer(node.left)
            for op, item in zip(node.ops, node.comparators):
                right = infer(item)
                if isinstance(op, (ast.In, ast.NotIn)):
                    require(right, (SEQUENCE, MAPPING, STRING), "membership")
                    if right == STRING:
                        require(left, (STRING,), "string membership")
                elif isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    require(left, (*NUMERIC, STRING, SEQUENCE), "ordering")
                    require(right, (*NUMERIC, STRING, SEQUENCE), "ordering")
                    if not (ANY in {left, right} or left == right or left in NUMERIC and right in NUMERIC):
                        fail("E_TYPE", f"cannot compare {left} with {right}")
                elif not (ANY in {left, right} or left == right or left in NUMERIC and right in NUMERIC
                          or isinstance(op, (ast.Is, ast.IsNot))):
                    fail("E_TYPE", f"cannot compare {left} with {right}")
                left = right
            return BOOLEAN
        if isinstance(node, ast.IfExp) and not self.contract.selection:
            infer(node.test)
            left, right = infer(node.body), infer(node.orelse)
            if left in NUMERIC and right in NUMERIC:
                return left if left == right else NUMBER
            if left != right:
                fail("E_TYPE", f"conditional branches disagree: {left} and {right}")
            return left
        fail("E_SYNTAX", f"unsupported expression syntax {ast.unparse(node)!r}")


@lru_cache(maxsize=128)
def source_function_spec(path, name, skip=0, *, output_type=SELECTION):
    """Read registered provider signatures without importing their runtimes."""
    from pathlib import Path

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
    if isinstance(owner, ast.ClassDef):
        owner = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        skip += 1
    args = owner.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    parameters, types = [], []
    entries = [(arg, default, Parameter.POSITIONAL_ONLY if arg in args.posonlyargs else Parameter.POSITIONAL_OR_KEYWORD)
               for arg, default in zip(positional, defaults)][skip:]
    if args.vararg:
        entries.append((args.vararg, None, Parameter.VAR_POSITIONAL))
    entries.extend((arg, default, Parameter.KEYWORD_ONLY) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        entries.append((args.kwarg, None, Parameter.VAR_KEYWORD))
    for arg, default, kind in entries:
        value = Parameter.empty
        accepted = _annotation_types(arg.annotation)
        if default is not None:
            try:
                value = ast.literal_eval(default)
                value_type = literal_type(value)
                if accepted == (ANY,) and value_type not in (NONE, SEQUENCE, MAPPING):
                    accepted = (value_type,)
            except (ValueError, TypeError):
                value = "<owner default>"
        parameters.append(Parameter(arg.arg, kind, default=value))
        types.append((arg.arg, accepted))
    return FunctionSpec(Signature(parameters), output_type, tuple(types), literal_arguments=True)


def _annotation_types(annotation):
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return tuple(dict.fromkeys((*_annotation_types(annotation.left), *_annotation_types(annotation.right))))
    if isinstance(annotation, ast.Constant) and annotation.value is None:
        return (NONE,)
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    name = dotted_name(annotation)
    return {
        "str": (STRING,), "bool": (BOOLEAN,), "int": (INTEGER,), "float": (NUMBER,),
        "list": (SEQUENCE,), "tuple": (SEQUENCE,), "set": (SEQUENCE,),
        "Sequence": (SEQUENCE,), "dict": (MAPPING,), "Mapping": (MAPPING,),
    }.get(name, (ANY,))


def validate_score_expressions(*, stages, expression_terms, loss_names, oligomers,
                               protomers, metric_references, extra_expressions=(),
                               runtime_symbols=(), decision_symbols=(), invalid_paths=(),
                               required_loss_parameters=None, loss_result_scopes=None, reference_kinds=None):
    """Traverse effective score consumers and their derived Loss dependencies."""
    from astrolabe.evaluators.evaluation_metric_reference import score_expression_contract
    from astrolabe.config.stage_config import (
        DECISION_EXPRESSION_PREFIXES, DECISION_EXPRESSION_TYPES, STAGE_EXPRESSION_TYPES,
    )

    metrics = {ref.path for refs in metric_references.values() for ref in refs}
    loss_references = {ref.path: ref for refs in metric_references.values() for ref in refs
                       if (reference_kinds or {}).get(ref, ref.producer_kind) == "loss"}
    names = set(loss_names) | set(runtime_symbols)
    names.update({"step", "iteration", "prefix_steps"})
    names.update(f"{name}_length" for name in set(oligomers) | set(protomers))
    active = set()

    def reference(name):
        if name in loss_references:
            ref = loss_references[name]
            scope = "aggregate" if ref.alias in expression_terms else (loss_result_scopes or {}).get(ref.alias)
            if scope == "aggregate" and ref.oligomer != "system":
                raise ValueError(f"Loss term {ref.alias!r} is aggregate-only; use loss.{ref.alias}.system.value")
            if ref.alias in expression_terms:
                result = reference(ref.alias)
                if result not in (INTEGER, NUMBER, ANY):
                    raise ValueError(f"Loss expression {ref.alias!r} returns {result}, not a published numeric scalar")
                return result
            if ref.alias in (required_loss_parameters or {}):
                required = ", ".join(sorted(required_loss_parameters[ref.alias]))
                raise ValueError(f"Loss {ref.alias!r} requires configured parameters ({required}); define loss.loss_terms.{ref.alias}")
        if name in expression_terms:
            if name in active:
                raise ExpressionTypeError(f"loss.expression_terms.{name}", "E_REFERENCE", "cyclic expression dependency")
            active.add(name)
            try:
                return checker.check(expression_terms[name], path=f"loss.expression_terms.{name}",
                                     output_types=(ANY,))
            finally:
                active.remove(name)
        parts = name.split(".")
        loss = parts[-1] if len(parts) == 2 and parts[0] in oligomers else name
        if loss in (required_loss_parameters or {}):
            required = ", ".join(sorted(required_loss_parameters[loss]))
            raise ValueError(f"Loss {loss!r} requires configured parameters ({required}); define loss.loss_terms.{loss}")
        if (len(parts) == 2 and parts[0] in oligomers
                and (loss_result_scopes or {}).get(loss) == "aggregate"):
            raise ValueError(
                f"Loss term {loss!r} is aggregate-only; use {loss} instead of {name}. "
                "It was not measured independently per complex."
            )
        if name in names or name in metrics or name in {"math.pi", "math.e", "math.tau", "np.pi", "np.e"}:
            if name in {"step", "iteration", "prefix_steps"} or name.endswith("_length"):
                return INTEGER
            return NUMBER
        if len(parts) == 2 and parts[0] in oligomers and parts[1] in names:
            return NUMBER
        return None

    checker = ExpressionChecker(score_expression_contract(reference))
    decision_inputs = {**DECISION_EXPRESSION_TYPES, **dict.fromkeys(decision_symbols, NUMBER)}

    def decision_reference(name):
        if name in decision_inputs:
            return decision_inputs[name]
        for prefix in DECISION_EXPRESSION_PREFIXES:
            if name.startswith(prefix):
                source = name.removeprefix(prefix)
                return NUMBER if source == "weighted_score" or reference(source) in NUMERIC else None
        return reference(name)

    decision_checker = ExpressionChecker(score_expression_contract(decision_reference))
    prefix_checker = ExpressionChecker(score_expression_contract(
        lambda name: decision_reference(name.removeprefix("best.")),
    ))
    errors = []
    for name, stage in stages.items():
        if not isinstance(stage, dict):
            continue
        for field, types in STAGE_EXPRESSION_TYPES.items():
            if (field not in stage or f"stages.{name}.{field}" in invalid_paths
                    or stage[field] is None and field != "weighted_score_expression"):
                continue
            try:
                consumer = checker if field in {"weighted_score_expression", "_entrance"} else decision_checker
                if field == "prefix_early_stopping":
                    consumer = prefix_checker
                consumer.check(stage[field], path=f"stages.{name}.{field}", output_types=types)
            except ExpressionTypeError as exc:
                errors.append(str(exc))
    for path, value, types in extra_expressions:
        try:
            checker.check(value, path=path, output_types=types)
        except ExpressionTypeError as exc:
            errors.append(str(exc))
    return errors

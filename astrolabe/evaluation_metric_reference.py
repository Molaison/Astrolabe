"""Shared parser for expression references to an evaluator's published scalars."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from types import CodeType

from astrolabe.stage_config import expression_text


# Existing StandardScores report metrics: see score_snapshot.safe_metric_mean.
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


@lru_cache(maxsize=256)
def _parse_score_text(expression: str) -> ScoreExpression:
    parser = _ExpressionParser()
    tree = parser.visit(ast.parse(expression, mode="eval"))
    return ScoreExpression(
        code=compile(ast.fix_missing_locations(tree), "<score expression>", "eval"),
        references=tuple(dict.fromkeys(parser.references)),
        names=frozenset(parser.names),
        attributes=frozenset(parser.attributes),
        loss_attributes=frozenset(parser.loss_attributes),
        best_direct_terms=frozenset(parser.best_direct_terms),
    )

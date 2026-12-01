"""Shared parser for expression references to an evaluator's published scalars."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from types import CodeType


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

    def __str__(self):
        return f"{self.oligomer}.{self.alias}.{self.metric}"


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

    def visit_Attribute(self, node):
        if (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and _is_oligomer_identifier(node.value.value.id)
        ):
            reference = EvaluatorMetricReference(
                node.value.value.id, node.value.attr, node.attr,
            )
            self.references.append(reference)
            replacement = ast.Call(
                func=ast.Name(id=_RESOLVER, ctx=ast.Load()),
                args=[ast.Constant(part) for part in (reference.oligomer, reference.alias, reference.metric)],
                keywords=[],
            )
            return ast.copy_location(replacement, node)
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


@lru_cache(maxsize=256)
def parse_score_expression(expression: str) -> ScoreExpression:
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

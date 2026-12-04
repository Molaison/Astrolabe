"""Shared selector expressions for mutation, score reduction, and direct use."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from copy import copy
from functools import lru_cache
import importlib
import io
import operator
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tokenize
from types import SimpleNamespace

import numpy as np

from astrolabe.selectors.registry import SelectorRegistry
from astrolabe.selectors.selection import Selection, SelectionContext
from astrolabe.selectors.spec import resolve_selector_spec, selector_expression


_OPERATORS = {
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.Sub: operator.sub, ast.Add: operator.and_,  # legacy '+' was intersection
    ast.And: operator.and_, ast.Or: operator.or_,
}


def _arguments(node):
    try:
        args = [ast.literal_eval(arg) for arg in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None or kw.arg in kwargs:
                raise ValueError
            kwargs[kw.arg] = ast.literal_eval(kw.value)
    except (ValueError, TypeError) as exc:
        raise ValueError("Selector arguments must be literals with unique keyword names") from exc
    return args, kwargs


@lru_cache(maxsize=64)
def _parse(expression):
    def validate(node):
        if isinstance(node, ast.Constant) and (node.value is None or type(node.value) is bool):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            SelectorRegistry.get(name)
            args, kwargs = _arguments(node)
            if name in {"membrane", "surface"}:
                from astrolabe.selectors.leaves import membrane_provider, validate_surface_region

                if args:
                    raise ValueError(f"{name}() only accepts keyword arguments")
                if name == "membrane":
                    membrane_provider(kwargs.get("region", "outer"), kwargs.get("backend"))
                else:
                    validate_surface_region(kwargs.get("region", "solvent"))
            return
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            validate(node.left)
            validate(node.right)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                validate(value)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
            validate(node.operand)
            return
        raise ValueError(f"Unsupported selector expression: {ast.unparse(node)!r}")

    tree = ast.parse(expression, mode="eval").body
    validate(tree)
    return tree


def _validated_expression(spec, *, default_identity=None, mutation=False):
    parsed = resolve_selector_spec(spec, default_identity=default_identity, mutation=mutation)
    return _parse(parsed.expression)


def validate_selector(spec, *, default_identity=None, mutation=False):
    _validated_expression(spec, default_identity=default_identity, mutation=mutation)


def validate_selector_occurrences(spec, context: SelectionContext):
    """Require explicitly filtered occurrences in a bound input.

    This opt-in check is for consumers that cannot score a partial selection
    when a configured input chain is absent. It does not evaluate leaves or
    change ordinary select() behavior when a leaf returns the empty set.
    """
    occurrence_fields = {"chain": "name", "complex": "complex", "protomer": "protomer"}
    for node in ast.walk(_validated_expression(spec)):
        if not isinstance(node, ast.Call):
            continue
        _, kwargs = _arguments(node)
        filters = {}
        for field in occurrence_fields:
            value = kwargs.get(field)
            if value is None:
                continue
            values = (value,) if isinstance(value, str) else value
            if not isinstance(values, (tuple, list, set)) or not values or not all(
                isinstance(item, str) and item for item in values
            ):
                raise ValueError(f"{node.func.id}(): {field} requires nonempty occurrence labels")
            filters[field] = set(values)
        if not filters:
            continue
        matching = [
            chain for chain in context.observed_chains()
            if all(getattr(chain, occurrence_fields[field]) in values for field, values in filters.items())
        ]
        for field, labels in filters.items():
            missing = labels - {getattr(chain, occurrence_fields[field]) for chain in matching}
            if missing:
                raise ValueError(f"{node.func.id}(): no matching occurrence for {field}={sorted(missing)!r}")


def selector_backends(spec, *, default_identity=None, mutation=False):
    tree = _validated_expression(spec, default_identity=default_identity, mutation=mutation)
    # Both operands of every Selector set operator are evaluated, including
    # boolean spellings. String literals are never dependency references.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            args, kwargs = _arguments(node)
            name = node.func.id
            yield name, SelectorRegistry.backend_for(name, args, kwargs)


def is_parent_bound_selector(spec, *, default_identity, mutation=False):
    """Eligibility for sibling reuse/recovery, never a cache of final selections.

    Constants need no external state. Every called leaf must explicitly opt in;
    pair-score providers and activation-dependent pore selection do not.
    """
    tree = _validated_expression(spec, default_identity=default_identity, mutation=mutation)
    return all(SelectorRegistry.get(node.func.id).parent_bound
               for node in ast.walk(tree) if isinstance(node, ast.Call))


def split_legacy_selector_aliases(expression):
    """Read `alias: expr; alias: expr` without splitting literals in a call."""
    if not re.match(r"^\s*[\w.-]+\s*:", expression):
        return None
    lines = expression.splitlines(keepends=True)
    start = 0
    pieces = []
    depth = 0
    for token in tokenize.generate_tokens(io.StringIO(expression).readline):
        if token.type != tokenize.OP:
            continue
        if token.string in ("(", "[", "{"):
            depth += 1
        elif token.string in (")", "]", "}"):
            depth -= 1
        elif token.string == ";" and depth == 0:
            row, col = token.start
            stop = sum(map(len, lines[:row - 1])) + col
            pieces.append(expression[start:stop])
            start = stop + 1
    pieces.append(expression[start:])
    aliases = {}
    for piece in pieces:
        if not piece.strip():
            continue
        alias, delimiter, value = piece.partition(":")
        alias = alias.strip()
        if not delimiter or not alias or alias in aliases or not value.strip():
            raise ValueError(f"Invalid alias-qualified position selector: {piece!r}")
        aliases[alias] = value.strip()
    return aliases


class _SelectionEvaluation:
    def __init__(self, context, identity, *, atoms):
        self.context = context
        self.identity = identity
        self.projection = context.project(identity, context.universe(atoms=atoms))
        self.universe = set(self.projection.values())
        self.results = {}
        self.legacy_poses = None

    def _build_legacy_poses(self):
        from astrolabe.evaluators.utils import ComplexPoses

        with TemporaryDirectory(prefix="astrolabe-selector-poses-") as scratch:
            paths = {}
            for index, (name, original) in enumerate(self.context.structures.items()):
                source = self.context._coordinate_source(name)
                if source.contents is None:
                    paths[name] = original
                    continue
                # Keep the file format and let the ordinary Rosetta loader
                # handle residue parameters and any configured CIF fallback.
                path = Path(scratch) / str(index) / Path(original).name
                path.parent.mkdir()
                path.write_bytes(source.contents)
                paths[name] = path
            try:
                return ComplexPoses.construct_complex_poses(SimpleNamespace(complex_paths=paths))
            except (OSError, RuntimeError, ValueError) as error:
                error.add_note(f"Selector coordinate sources: {self.context.structures!r}")
                raise

    def _legacy(self, name, registration, provider, args, kwargs):
        if self.identity != "chain":
            raise ValueError(f"{name} returns protomer masks; it only supports chain identity")
        evaluation = self.context.evaluation_result
        if registration.context == "evaluation_result,protomers":
            if evaluation is None:
                raise ValueError(f"{name} requires an evaluation result")
            result = provider(evaluation, self.context.protomers, *args, **kwargs)
        else:
            from astrolabe.evaluators.utils import ComplexPoses

            poses = getattr(evaluation, "complex_poses", None)
            if registration.path_only and not getattr(poses, "poses", None) and not self.context.structures:
                raise ValueError(f"{name} requires evaluated complex coordinates")
            if registration.pose_required and not registration.path_only and not getattr(poses, "poses", None):
                if self.legacy_poses is None:
                    if not self.context.structures:
                        raise ValueError(f"{name} requires evaluated complex coordinates")
                    self.legacy_poses = self._build_legacy_poses()
                poses = self.legacy_poses
            # The consumer's paths and loader belong to this selection.
            poses = ComplexPoses({}) if poses is None else copy(poses)
            poses.complex_paths = dict(self.context.structures)
            if registration.path_only:
                poses.load_coordinate_structure = self.context._bio_coordinate_structure
            result = provider(poses, *args, **kwargs)
        sites = set()
        for chain in self.context.chains:
            if chain.sequence is None or chain.protomer not in result.sites:
                continue
            mask = np.asarray(result.sites[chain.protomer], dtype=bool)
            if mask.shape != (len(chain.sequence),):
                raise ValueError(f"{name}: mask length does not match {chain.key}")
            sites.update(chain.site(int(index) + 1) for index in np.flatnonzero(mask))
        return sites

    def call(self, node):
        key = ast.dump(node)
        if key not in self.results:
            name = node.func.id
            args, kwargs = _arguments(node)
            self.results[key] = self.call_provider(name, *args, **kwargs)
        return self.results[key]

    def call_provider(self, name, *args, **kwargs):
        registration = SelectorRegistry.get(name)
        provider = getattr(importlib.import_module(registration.module), registration.class_name)
        if registration.context == "selection_context":
            sites = provider(self, *args, **kwargs)
        else:
            sites = self._legacy(name, registration, provider, args, kwargs)
        return {self.projection[site] for site in sites if site in self.projection}

    def local_sites(self, name, *args, **kwargs):
        """Adapt an explicitly chosen legacy provider before applying set algebra."""
        registration = SelectorRegistry.get(name)
        provider = getattr(importlib.import_module(registration.module), registration.class_name)
        return self._legacy(name, registration, provider, args, kwargs)

    def resolve(self, node):
        if isinstance(node, ast.Constant):
            return set() if node.value is False else self.universe
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.UnaryOp):
            return self.universe - self.resolve(node.operand)
        if isinstance(node, ast.BinOp):
            return _OPERATORS[type(node.op)](self.resolve(node.left), self.resolve(node.right))
        values = iter(node.values)
        result = self.resolve(next(values))
        for value in values:
            result = _OPERATORS[type(node.op)](result, self.resolve(value))
        return result


def select(spec, context: SelectionContext, *, identity=None, ligand_atoms=True) -> Selection:
    """Evaluate in the requested identity space, then expand onto occurrences."""
    if identity is not None and isinstance(spec, Mapping) and spec.get("identity") != identity:
        raise ValueError("Selector mapping and explicit identity disagree")
    parsed = resolve_selector_spec(spec, default_identity=identity)
    if parsed.source is not None and parsed.source != context.source:
        raise ValueError(f"Selector source {parsed.source!r} cannot use {context.source!r} input")
    evaluator = _SelectionEvaluation(context, parsed.identity, atoms=ligand_atoms)
    selected = evaluator.resolve(_parse(parsed.expression))
    return Selection(parsed.identity, frozenset(
        site for site, target in evaluator.projection.items() if target in selected
    ))


def construct_position_selector(expression, evaluation_result, protomers):
    """Compatibility entry point returning protomer masks for existing Mutators."""
    spec = resolve_selector_spec(expression, default_identity="chain", mutation=True)
    if spec.expression in {"None", "True", "False"}:
        return {
            name: np.full(protomer.length, spec.expression != "False", dtype=bool)
            for name, protomer in protomers.items()
        }
    from astrolabe.core.global_config import build_runtime_context

    context = SelectionContext.from_evaluation(
        evaluation_result, protomers, include_unobserved=True,
        preparation=build_runtime_context().selector_preparation,
    )
    masks = select(spec.expression, context, identity=spec.identity, ligand_atoms=False).by_design_template(context)
    for name, protomer in protomers.items():
        masks.setdefault(name, np.zeros(protomer.length, dtype=bool))
    return masks


def extract_variables(expr):
    return {node.func.id for node in ast.walk(_parse(selector_expression(expr))) if isinstance(node, ast.Call)}

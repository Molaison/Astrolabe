"""Shared selector expressions for mutation, score reduction, and direct use."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
import importlib
import inspect
import io
import operator
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tokenize
from types import SimpleNamespace
from typing import Any

import numpy as np

from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.selectors.registry import SelectorRegistry
from astrolabe.selectors.selection import Selection, SelectionContext
from astrolabe.selectors.spec import resolve_selector_spec, selector_expression
from astrolabe.config.expression_typecheck import (
    INTEGER, MAPPING, NONE, NUMBER, SELECTION, SEQUENCE, STRING, ExpressionChecker,
    ExpressionContract, parse_expression, source_function_spec,
)


_OPERATORS = {
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.Sub: operator.sub, ast.Add: operator.and_,  # legacy '+' was intersection
    ast.And: operator.and_, ast.Or: operator.or_,
}


@dataclass(frozen=True)
class SelectorRuntimeContext:
    """Explicit runtime state consumed by selector implementations."""

    protomers: Mapping[str, Any] = field(default_factory=dict)
    step: int = 0
    pore_bottleneck_activation_index: int = 0
    out_dir: str | Path | None = None
    selector_preparation: Any = None
    runtime_context: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def from_runtime_context(cls, runtime_context: Any) -> SelectorRuntimeContext:
        if isinstance(runtime_context, cls):
            return runtime_context
        active = (
            runtime_context
            if isinstance(runtime_context, ActiveRuntimeContext)
            else ActiveRuntimeContext.from_runtime_context(runtime_context)
        )
        source = active.runtime_context
        if isinstance(source, cls):
            return source
        design_state = getattr(source, "design_state", None)
        current_run_state = getattr(source, "current_run_state", None)
        runtime_resources = getattr(source, "runtime_resources", None)
        protomers = getattr(design_state, "protomers", None)
        if protomers is None and hasattr(source, "protomers"):
            protomers = getattr(source, "protomers")
        step = getattr(current_run_state, "step", None)
        if step is None and hasattr(source, "step"):
            step = getattr(source, "step")
        activation = getattr(current_run_state, "pore_bottleneck_activation_index", None)
        if activation is None and hasattr(source, "pore_bottleneck_activation_index"):
            activation = getattr(source, "pore_bottleneck_activation_index")
        out_dir = getattr(runtime_resources, "out_dir", None)
        if out_dir is None and hasattr(source, "out_dir"):
            out_dir = getattr(source, "out_dir")
        preparation = getattr(source, "selector_preparation", None)
        if preparation is None:
            selector_state = getattr(source, "selector_state", None)
            preparation = getattr(selector_state, "preparation", None)
        backing_context = (
            active
            if (
                design_state is not None
                or current_run_state is not None
                or runtime_resources is not None
                or hasattr(source, "state")
            )
            else None
        )
        return cls(
            protomers=protomers if protomers is not None else {},
            step=int(step or 0),
            pore_bottleneck_activation_index=int(activation or 0),
            out_dir=out_dir,
            selector_preparation=preparation,
            runtime_context=backing_context,
        )


def unwrap_selector_runtime_context(runtime_context: Any) -> ActiveRuntimeContext | None:
    """Return an ActiveRuntimeContext backing ``runtime_context``, if any."""
    if runtime_context is None:
        return None
    if isinstance(runtime_context, SelectorRuntimeContext):
        if runtime_context.runtime_context is None:
            return None
        return resolve_runtime_context(runtime_context.runtime_context)
    return resolve_runtime_context(runtime_context)


def bind_selector_runtime_context(runtime_context: Any):
    """Bind the ActiveRuntimeContext backing a selector context, if present."""
    backing = unwrap_selector_runtime_context(runtime_context)
    if backing is None:
        return nullcontext()
    return bind_runtime_context(backing)


def resolve_selector_runtime(
    runtime_context: SelectorRuntimeContext | Any = None,
    *,
    protomers: Mapping[str, Any] | None = None,
) -> SelectorRuntimeContext:
    """Resolve live selector runtime fields via ``astrolabe.core.runtime_context``.

    Explicit ``SelectorRuntimeContext`` or ``RuntimeContext`` inputs are read
    directly without falling back to process-wide defaults. Callers passing
    ``None`` resolve live state from the active runtime context on every
    invocation.
    """
    if isinstance(runtime_context, SelectorRuntimeContext):
        resolved = runtime_context
    else:
        resolved = SelectorRuntimeContext.from_runtime_context(
            resolve_runtime_context(runtime_context)
        )
    if protomers is not None:
        return replace(resolved, protomers=protomers)
    return resolved


def _accepts_runtime_context(provider: Any) -> bool:
    try:
        params = inspect.signature(provider).parameters
    except (TypeError, ValueError):
        return False
    return "runtime_context" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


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


def _provider_spec(module, name, skip):
    # Built-in registrations point to source shipped with this package. Reading
    # signatures avoids importing the Rosetta/HOLE providers during preflight.
    if module.startswith("astrolabe."):
        path = Path(__file__).parents[1].joinpath(*module.split(".")[1:]).with_suffix(".py")
    else:
        path = Path(importlib.util.find_spec(module).origin)
    spec = source_function_spec(str(path), name, skip)
    types = dict(spec.parameter_types)
    elements = {}
    for parameter in spec.signature.parameters:
        if parameter in {"chain", "protomer", "complex", "source", "partner", "ids", "names", "ligand_targets"}:
            types[parameter] = (STRING, SEQUENCE, NONE)
            elements[parameter] = (STRING,)
        elif parameter in {"name", "alias", "motif", "sec_struct_sign", "binder_chain", "partner_chain", "term", "metric"}:
            types[parameter] = (STRING,)
        elif parameter == "cdr_proto_name":
            types[parameter] = (STRING, SEQUENCE)
            elements[parameter] = (STRING,)
        elif name == "bfactor" and parameter in {"lower_bound", "upper_bound"}:
            types[parameter] = (NUMBER, NONE)
        elif parameter == "indices":
            types[parameter] = (INTEGER, STRING, SEQUENCE, NONE)
            elements[parameter] = (INTEGER,)
        elif parameter in {"min_sasa", "minimum", "min_energy"}:
            types[parameter] = (NUMBER, NONE)
        elif parameter == "options" and spec.signature.parameters[parameter].kind.name != "VAR_KEYWORD":
            types[parameter] = (MAPPING,)
    return replace(spec, parameter_types=tuple(types.items()),
                   parameter_element_types=tuple(elements.items()))


def _validate_selector_call(node):
    name = node.func.id
    args, kwargs = _arguments(node)
    if name in {"membrane", "surface"}:
        from astrolabe.selectors.leaves import membrane_provider, validate_surface_region

        if name == "membrane":
            provider = membrane_provider(kwargs.get("region", "outer"), kwargs.get("backend"))
            forwarded = {key: value for key, value in kwargs.items() if key not in {"region", "backend"}}
            expression = f"{provider}(" + ", ".join(f"{key}={value!r}" for key, value in forwarded.items()) + ")"
            _parse(expression)
        else:
            validate_surface_region(kwargs.get("region", "solvent"))
    if name == "buried_unsat":
        target = kwargs.get("target", "polymer")
        if target not in {"polymer", "ligand_neighbors"}:
            raise ValueError("target must be polymer or ligand_neighbors")
        provider = "legacy_buried_unsat" if target == "polymer" else "ligand_unsat"
        forwarded = {key: value for key, value in kwargs.items() if key not in {"backend", "target"}}
        _parse(f"{provider}(" + ", ".join(f"{key}={value!r}" for key, value in forwarded.items()) + ")")
    for key in ("chain", "protomer", "complex", "source", "partner", "ids", "names"):
        value = kwargs.get(key)
        if value is None:
            continue
        labels = (value,) if isinstance(value, str) else value
        if not isinstance(labels, (tuple, list, set)) or not labels or not all(
            isinstance(label, str) and label.strip() for label in labels
        ):
            raise ValueError(f"{key} requires nonempty labels")
    if name == "sequence":
        motif = args[0] if args else kwargs.get("motif")
        if not isinstance(motif, str) or re.fullmatch(r"[A-Za-z]+", motif) is None:
            raise ValueError("motif must be a nonempty literal polymer sequence")
    if name == "sse" and (args[0] if args else kwargs.get("sec_struct_sign")) not in {"H", "E", "L"}:
        raise ValueError("sec_struct_sign must be H, E or L")


def _selector_function(name):
    if name not in SelectorRegistry.list_available():
        return None
    registration = SelectorRegistry.get(name)
    if registration.expression is not None:
        return registration.expression
    module, provider = registration.module, registration.class_name
    skip = 2 if registration.context == "evaluation_result,protomers" else 1
    if name in {"hole_surface", "pore_bottleneck"}:
        provider = {"hole_surface": "HoleSurfacePositionSelector", "pore_bottleneck": "PoreBottleneckPositionSelector"}[name]
    elif name == "hipae_interface":
        provider, skip = "_selected_positions", 2
    spec = _provider_spec(module, provider, skip)
    hidden = {"runtime_context"}
    if name == "surface":
        hidden.add("options")
    elif name == "hipae_interface":
        hidden.add("context")
    spec = replace(
        spec,
        signature=spec.signature.replace(parameters=[
            parameter for parameter in spec.signature.parameters.values() if parameter.name not in hidden
        ]),
        parameter_types=tuple(
            (key, value) for key, value in spec.parameter_types if key not in hidden
        ),
    )
    return replace(spec, validate=_validate_selector_call)


SELECTOR_EXPRESSION = ExpressionContract(
    output_types=(SELECTION,), function=_selector_function, selection=True,
)


@lru_cache(maxsize=4)
def _selector_checker(registry_revision):
    return ExpressionChecker(SELECTOR_EXPRESSION)


def _parse(expression):
    _selector_checker(SelectorRegistry.expression_revision).check(expression, path="selector.expression")
    return parse_expression(expression).body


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
        if name == "legacy_bfactor":
            from astrolabe.selectors.structure import require_bfactor_measurement

            for assembly, path in self.context.structures.items():
                require_bfactor_measurement(
                    path, evaluation=evaluation, assembly=assembly,
                    coordinate_source=self.context._coordinate_source(assembly),
                )
        if registration.context == "evaluation_result,protomers":
            if evaluation is None:
                raise ValueError(f"{name} requires an evaluation result")
            result = provider(evaluation, self.context.protomers, *args, **kwargs)
        else:
            from astrolabe.evaluators.utils import ComplexPoses

            poses = getattr(evaluation, "complex_poses", None)
            if name == "legacy_bfactor":
                # Confidence validation and Rosetta selection must consume the
                # same bound bytes, even when evaluation still carries a Pose.
                if self.legacy_poses is None:
                    if not self.context.structures:
                        raise ValueError(f"{name} requires evaluated complex coordinates")
                    self.legacy_poses = self._build_legacy_poses()
                poses = self.legacy_poses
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
            if name == "legacy_bfactor":
                poses.coordinate_sources = {
                    assembly: self.context._coordinate_source(assembly)
                    for assembly in self.context.structures
                }
            if registration.path_only:
                poses.load_coordinate_structure = self.context._bio_coordinate_structure
            call_kwargs = dict(kwargs)
            if "runtime_context" not in call_kwargs and _accepts_runtime_context(provider):
                if self.context.runtime_context is not None and not self.context.protomers:
                    call_kwargs["runtime_context"] = self.context.runtime_context
                elif self.context.runtime_context is not None or self.context.protomers:
                    call_kwargs["runtime_context"] = resolve_selector_runtime(
                        self.context.runtime_context,
                        protomers=self.context.protomers or None,
                    )
            result = provider(poses, *args, **call_kwargs)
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
    with bind_selector_runtime_context(getattr(context, "runtime_context", None)):
        evaluator = _SelectionEvaluation(context, parsed.identity, atoms=ligand_atoms)
        selected = evaluator.resolve(_parse(parsed.expression))
        return Selection(parsed.identity, frozenset(
            site for site, target in evaluator.projection.items() if target in selected
        ))


def construct_position_selector(expression, evaluation_result, protomers, *, runtime_context=None):
    """Compatibility entry point returning protomer masks for existing Mutators."""
    with bind_selector_runtime_context(runtime_context):
        spec = resolve_selector_spec(expression, default_identity="chain", mutation=True)
        if spec.source is not None:
            from astrolabe.config.structure_references import resolve_structure_paths

            paths = resolve_structure_paths(evaluation_result, spec.source)
            evaluation_result = copy(evaluation_result)
            evaluation_result.complex_paths = paths
            evaluation_result.complex_poses = None
        if spec.expression in {"None", "True", "False"}:
            return {
                name: np.full(protomer.length, spec.expression != "False", dtype=bool)
                for name, protomer in protomers.items()
            }
        runtime = resolve_selector_runtime(runtime_context)
        context = SelectionContext.from_evaluation(
            evaluation_result, protomers, include_unobserved=True,
            preparation=runtime.selector_preparation,
            runtime_context=runtime_context,
        )
        masks = select(spec.expression, context, identity=spec.identity, ligand_atoms=False).by_design_template(context)
        for name, protomer in protomers.items():
            masks.setdefault(name, np.zeros(protomer.length, dtype=bool))
        return masks


def extract_variables(expr):
    return {node.func.id for node in ast.walk(_parse(selector_expression(expr))) if isinstance(node, ast.Call)}

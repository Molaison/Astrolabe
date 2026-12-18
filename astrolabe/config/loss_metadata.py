"""Built-in loss metadata for preflight and discovery, without importing losses."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType


# These built-ins dereference Scores.artifacts.poses; a coordinate path alone
# is not the live Pose view they consume. Other PyRosetta losses can open files.
LIVE_POSE_LOSS_TYPES = frozenset({
    "buried_contribution_diff", "buried_fraction_allala", "chain_buried_fraction",
    "chain_holes_diff", "com_distance", "hotspot_buried_ratio", "hotspot_dsasa",
    "ligand_buried_unsat_hbonds", "ligand_delta_sasa_fraction", "ligand_local_holes",
    "ligand_protein_hbond", "ligand_shape_complementarity", "protomer_shape_complementarity",
})


# A loss belongs here if it invokes PyRosetta (possibly through a helper or
# scoring mode) or requires a Rosetta Pose. A coordinate-based loss that can
# also read an already available Pose does not require PyRosetta. Keep this an
# audited per-loss list: interaction.py also implements PAE and file geometry.
PYROSETTA_LOSS_TYPES = LIVE_POSE_LOSS_TYPES | frozenset({
    # interaction.py: native interface filters, SASA, Holes and Pose geometry.
    "contact_molecular_surface",
    "contact_molecular_surface_norm",
    "interface_buried_unsatisfied_hbonds",
    # design_screening.py: native RMSD, InterfaceAnalyzer, BUNS and SAP;
    # the BindCraft DSSP and interface composition metrics are separate.
    "bindcraft_binder_rmsd",
    "bindcraft_binder_score",
    "bindcraft_hotspot_rmsd",
    "bindcraft_interface_dG",
    "bindcraft_interface_dSASA",
    "bindcraft_interface_delta_unsat_hbonds",
    "bindcraft_interface_interface_hbonds",
    "bindcraft_interface_sc",
    "bindcraft_surface_hydrophobicity",
    "physical_interface_score",
    "sap_score",
    # interface_holes.py and rfd4_feedback.py: Holes and native interface analysis.
    "interface_holes",
    "interface_hbond_count",
    "interface_polar_satisfaction",
    "interface_shape_complementarity",
    "short_range_interface_pair_energy",
    # ph_binding_endpoint.py (rosetta/fa_elec), ph_core.py and ph_sensitive.py.
    "ph_binding_endpoint",
    "ph_core_network",
    "ph_dddg_elec",
    "ph_histidine_cation_acceptors",
    "ph_histidine_cation_contacts",
    "ph_histidine_hbond_depth",
    "ph_histidine_hbond_energy",
    "ph_histidine_pair_energy",
    "ph_positive_charge_count",
    "ph_score",
})


def loss_requires_pyrosetta(kind, options):
    # These two endpoint workers read the original coordinates directly.
    # Neither uses the sibling rosetta/fa_elec worker or an eager parent Pose.
    if kind == "ph_binding_endpoint" and options.get("metric") in {"wyman", "proton"}:
        return False
    return kind in PYROSETTA_LOSS_TYPES


def pyrosetta_loss_types() -> frozenset[str]:
    """Return registered types with a PyRosetta scoring path or a required Pose."""
    return PYROSETTA_LOSS_TYPES


# Single-source pair-matrix retention metadata for built-in losses. Keep these
# audited against every loss in astrolabe/losses/ that reads residue-pair PAE,
# PDE, or contact_probs matrices so normal/resume retention never strips a
# required matrix before scoring.
PAE_MATRIX_LOSSES = frozenset({
    "contact_pae",
    "halludesign_af3_ipae",
    "interchain_pae",
    "interchain_pae_block_min",
    "ipae",
    "ipae_max",
    "ipae_mean",
    "ipae_min",
    "ipae_minimal",
    "ipsae",
    "ipsae_min",
    "smooth_ipsae",
    "pae",
    "pae_min",
    "scaled_pae_min",
})
PDE_MATRIX_LOSSES = frozenset({"pde"})
CONTACT_PROBS_LOSSES = frozenset({"contact_probs"})


@dataclass(frozen=True)
class LossSpec:
    required_params: tuple[str, ...]
    optional_params: tuple[str, ...]
    description: str
    supports_oligomer_specific: bool
    result_scope: str | None = None


_REGISTRATION_FIELDS = (
    "name", "params", "required_params", "optional_params", "description",
    "supports_oligomer_specific", "result_scope",
)
_INJECTED_ARGUMENTS = {"eval_result", "runtime_config", "oligo2complex"}


def _metadata_literal(node: ast.expr, bindings: Mapping):
    """Read literals and the small expressions used by built-in registration loops."""
    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        items = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                items.extend(_metadata_literal(element.value, bindings))
            else:
                items.append(_metadata_literal(element, bindings))
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.JoinedStr):
        return "".join(str(_metadata_literal(part, bindings)) for part in node.values)
    if isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
        return _metadata_literal(node.value, bindings)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        # The intra-/cross-chain descriptions replace underscores in a literal name.
        if node.func.attr == "replace" and len(node.args) == 2 and not node.keywords:
            value = _metadata_literal(node.func.value, bindings)
            if isinstance(value, str):
                old, new = (_metadata_literal(arg, bindings) for arg in node.args)
                return value.replace(old, new)
    if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare):
        # The peptide-plug loop exposes a selector only for some of its metrics.
        comparison = node.test
        if len(comparison.ops) == 1 and isinstance(comparison.ops[0], ast.In):
            member = _metadata_literal(comparison.left, bindings)
            values = _metadata_literal(comparison.comparators[0], bindings)
            return _metadata_literal(node.body if member in values else node.orelse, bindings)
    return ast.literal_eval(node)


def _is_loss_registration(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "register"
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "loss_registry"
    )


def _loop_bindings(target: ast.expr, value) -> dict | None:
    if isinstance(target, ast.Name):
        return {target.id: value}
    if (isinstance(target, ast.Tuple) and all(isinstance(item, ast.Name) for item in target.elts)
            and isinstance(value, (list, tuple)) and len(value) == len(target.elts)):
        return {item.id: part for item, part in zip(target.elts, value)}
    return None


def _registrations(
    statements: list[ast.stmt], bindings: dict,
) -> Iterator[tuple[ast.Call, ast.FunctionDef | ast.AsyncFunctionDef | None, dict]]:
    for statement in statements:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in statement.decorator_list:
                if _is_loss_registration(decorator):
                    yield decorator, statement, bindings
        elif isinstance(statement, ast.For):
            try:
                values = _metadata_literal(statement.iter, bindings)
            except (KeyError, TypeError, ValueError):
                continue
            if isinstance(values, (list, tuple, str)):
                for value in values:
                    names = _loop_bindings(statement.target, value)
                    if names is not None:
                        yield from _registrations(statement.body, {**bindings, **names})
        elif isinstance(statement, (ast.Assign, ast.Expr)):
            value = statement.value
            # A generated loss can apply the registration to its factory result.
            if isinstance(value, ast.Call) and _is_loss_registration(value.func):
                yield value.func, None, bindings
            elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id
                try:
                    bindings[name] = ast.literal_eval(value)
                except (TypeError, ValueError):
                    bindings.pop(name, None)


def _signature_parameters(args: ast.arguments) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Mirror LossRegistry.register's inspect.signature fallback."""
    positional = args.posonlyargs + args.args
    required_count = len(positional) - len(args.defaults)
    required = positional[:required_count]
    optional = positional[required_count:]
    if args.vararg is not None:
        required.append(args.vararg)
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        (required if default is None else optional).append(arg)
    if args.kwarg is not None:
        required.append(args.kwarg)
    return (
        tuple(arg.arg for arg in required if arg.arg not in _INJECTED_ARGUMENTS),
        tuple(arg.arg for arg in optional if arg.arg not in _INJECTED_ARGUMENTS),
    )


@lru_cache(maxsize=1)
def loss_index() -> Mapping[str, LossSpec]:
    """Cache the installed built-in loss declarations for this process.

    Literal decorators and declarative registration loops do not require
    executing a loss module. Runtime-only registrations remain the runtime
    registry's responsibility; the index does not track live source edits.
    """
    specs: dict[str, LossSpec] = {}
    for path in sorted((Path(__file__).parent.parent / "losses").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for registration, function, bindings in _registrations(tree.body, {}):
            options = {
                field: _metadata_literal(value, bindings)
                for field, value in zip(_REGISTRATION_FIELDS, registration.args)
            }
            options.update({
                keyword.arg: _metadata_literal(keyword.value, bindings)
                for keyword in registration.keywords
            })
            name = options.get("name") or (function.name if function is not None else None)
            if not isinstance(name, str) or name in specs:
                raise ValueError(f"{path}:{registration.lineno}: missing or duplicate loss name {name!r}")
            if all(options.get(field) is None for field in ("params", "required_params", "optional_params")):
                if function is None:
                    raise ValueError(f"{path}:{registration.lineno}: generated loss {name!r} needs explicit parameters")
                required, optional = _signature_parameters(function.args)
            else:
                required = tuple(options.get("required_params") or ())
                optional = tuple(options.get("optional_params") or ())
            specs[name] = LossSpec(
                required, optional, options.get("description", ""),
                options.get("supports_oligomer_specific", False),
                options.get("result_scope"),
            )
    return MappingProxyType(specs)

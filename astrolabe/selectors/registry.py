"""Typed selector ownership and expression-environment construction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import importlib
from inspect import signature
from typing import Any, Callable

from astrolabe.design.operations import OperationOwner
from astrolabe.selectors import backends
from astrolabe.selectors.backends import SelectorBackend


@dataclass(frozen=True)
class SelectorRegistration:
    name: str
    module: str
    class_name: str
    context: str
    pose_required: bool
    path_only: bool = False
    backend: SelectorBackend | Callable[..., SelectorBackend] = backends.SEQUENCE
    parent_bound: bool = False


class SelectorRegistry(OperationOwner):
    """The owning registry for position selectors.

    Context is one of:
    - ``selection_context``: produce occurrence-local sites
    - ``complex_poses``: legacy, construct with ``(complex_poses, merge="any")``
    - ``evaluation_result,protomers``: construct with those two positional values
    """

    _registrations: dict[str, SelectorRegistration] = {}

    @classmethod
    def register(
        cls,
        name: str,
        *,
        module: str,
        class_name: str,
        context: str,
        pose_required: bool,
        path_only: bool = False,
        backend: SelectorBackend | Callable[..., SelectorBackend] | None = None,
        parent_bound: bool = False,
    ) -> SelectorRegistration:
        if not name or not module or not class_name:
            raise ValueError("selector name, module, and class_name are required")
        if context not in {"selection_context", "complex_poses", "evaluation_result,protomers"}:
            raise ValueError(f"unsupported selector context {context!r}")
        registration = SelectorRegistration(
            name=name,
            module=module,
            class_name=class_name,
            context=context,
            pose_required=bool(pose_required),
            path_only=bool(path_only),
            backend=backend if backend is not None else (
                backends.ROSETTA if pose_required and not path_only else backends.SEQUENCE
            ),
            parent_bound=parent_bound,
        )
        cls._registrations[name] = registration
        return registration

    @classmethod
    def get(cls, name: str) -> SelectorRegistration:
        try:
            return cls._registrations[name]
        except KeyError as exc:
            raise ValueError(f"Invalid variable: {name}") from exc

    @classmethod
    def backend_for(cls, name: str, args: list, kwargs: dict) -> SelectorBackend:
        registration = cls.get(name)
        resolver = registration.backend
        if not callable(resolver):
            return resolver
        # Option-dependent registrations point to lightweight leaves. Bind the
        # actual call signature for positional values and defaults, without
        # calling the leaf, loading its backend, or constructing a context.
        leaf = getattr(importlib.import_module(registration.module), registration.class_name)
        values = signature(leaf).bind(None, *args, **kwargs)
        values.apply_defaults()
        return resolver(**{key: values.arguments[key] for key in signature(resolver).parameters})

    @classmethod
    def list_available(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._registrations))

    @classmethod
    def pose_required_variables(cls) -> frozenset[str]:
        return frozenset(
            name
            for name, registration in cls._registrations.items()
            if registration.pose_required
        )

    @classmethod
    def path_only_variables(cls) -> frozenset[str]:
        return frozenset(
            name
            for name, registration in cls._registrations.items()
            if registration.path_only
        )

    @classmethod
    def construct_environment(
        cls,
        variables: set[str],
        *,
        complex_poses: Any,
        evaluation_result: Any,
        protomers: Any,
    ) -> dict[str, Any]:
        environment: dict[str, Any] = {}
        for variable in variables:
            registration = cls.get(variable)
            module = importlib.import_module(registration.module)
            selector_cls = getattr(module, registration.class_name)
            if registration.context == "selection_context":
                raise ValueError(f"{variable} requires the occurrence-aware select() API")
            if registration.context == "complex_poses":
                environment[variable] = partial(
                    selector_cls,
                    complex_poses,
                    merge="any",
                )
            else:
                environment[variable] = partial(
                    selector_cls,
                    evaluation_result,
                    protomers,
                )
        return environment


def _register_defaults() -> None:
    defaults = (
        ("sse", "astrolabe.selectors.sse", "SecondaryStructurePositionSelector", "complex_poses", True, False),
        ("legacy_cdr", "astrolabe.selectors.cdr", "CDRPositionSelector", "complex_poses", True, False),
        ("legacy_bfactor", "astrolabe.selectors.bfactor", "BFactorPositionSelector", "complex_poses", True, False),
        ("legacy_interface", "astrolabe.selectors.interface", "InterfacePositionSelector", "complex_poses", True, False),
        ("legacy_surface", "astrolabe.selectors.surface", "SurfacePositionSelector", "complex_poses", True, False),
        ("surface_high_sap", "astrolabe.selectors.protein_quality", "SurfaceHighSAPPositionSelector", "complex_poses", True, False),
        ("legacy_buried_unsat", "astrolabe.selectors.protein_quality", "BuriedUnsatPositionSelector", "complex_poses", True, False),
        ("cavity_neighbor", "astrolabe.selectors.protein_quality", "CavityNeighborPositionSelector", "complex_poses", True, False),
        ("ligand_unsat", "astrolabe.selectors.ligand", "LigandUnsatisfiedPolarPositionSelector", "complex_poses", True, False),
        ("legacy_ligand_contact", "astrolabe.selectors.ligand", "LigandContactPositionSelector", "complex_poses", True, False),
        ("membrane_outer_surface", "astrolabe.selectors.ligand", "MembraneOuterSurfacePositionSelector", "complex_poses", True, True),
        ("long_helix_core", "astrolabe.selectors.sse", "LongHelixCorePositionSelector", "complex_poses", True, False),
        ("long_loop", "astrolabe.selectors.sse", "LongLoopPositionSelector", "complex_poses", True, False),
        ("rosetta_interface_energy", "astrolabe.selectors.rosetta_interface_energy", "RosettaInterfaceEnergyPositionSelector", "evaluation_result,protomers", False, False),
    )
    legacy_backends = {
        "membrane_outer_surface": backends.MEMBRANE_OUTER,
        "rosetta_interface_energy": backends.EVALUATION_SCORES,
    }
    for name, module, class_name, context, pose_required, path_only in defaults:
        SelectorRegistry.register(
            name,
            module=module,
            class_name=class_name,
            context=context,
            pose_required=pose_required,
            path_only=path_only,
            backend=legacy_backends.get(name),
            parent_bound=True,
        )
    leaves = {
        **dict.fromkeys(("positions", "segment", "sequence", "hotspot"), backends.SEQUENCE),
        "ligand_atoms": backends.NATIVE_COORDINATES,
        "ligand_contact": backends.NATIVE_DISTANCES,
        "interface": backends.interface_backend,
        "interface_energy": backends.interface_energy_backend,
        "bfactor": backends.bfactor_backend,
        "surface": backends.surface_backend,
        "membrane": backends.membrane_backend,
        "cdr": backends.cdr_backend,
        "buried_unsat": backends.buried_unsat_backend,
    }
    for name, backend in leaves.items():
        SelectorRegistry.register(
            name,
            module="astrolabe.selectors.leaves",
            class_name=name,
            context="selection_context",
            pose_required=False,
            backend=backend,
            parent_bound=True,
        )
    SelectorRegistry.register(
        "pair_score",
        module="astrolabe.selectors.pair_score",
        class_name="pair_score",
        context="selection_context",
        pose_required=True,
        path_only=True,
        backend=backends.PAIR_SCORE,
    )
    SelectorRegistry.register(
        "hipae_interface",
        module="astrolabe.selectors.hipae",
        class_name="hipae_interface",
        context="selection_context",
        pose_required=False,
        backend=backends.HIPAE,
        parent_bound=True,
    )
    for name in ("hole_surface", "pore_bottleneck"):
        SelectorRegistry.register(
            name,
            module="astrolabe.selectors.hole",
            class_name=name,
            context="selection_context",
            pose_required=True,
            path_only=True,
            backend=backends.HOLE,
            parent_bound=name == "hole_surface",
        )


_register_defaults()


__all__ = ["SelectorRegistration", "SelectorRegistry"]

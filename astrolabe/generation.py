"""Native generation capabilities, independent of workflow roles.

Declarations describe the existing adapters, not every capability of the
underlying model. Role support does not imply a shared resident instance.
Execution, sample selection, RNG and cleanup remain with the named native owner.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


GenerationKind = Literal["backbone", "sequence", "joint_sequence_structure"]
GenerationRole = Literal["initializer", "mutator", "predocker"]


@dataclass(frozen=True, slots=True)
class GeneratorCapabilities:
    backend: str
    kind: GenerationKind
    roles: tuple[GenerationRole, ...]
    required_input: str
    native_products: tuple[str, ...]
    native_owner: str

    def require_role(self, role: GenerationRole) -> None:
        if role not in self.roles:
            raise ValueError(
                f"Generator {self.backend!r} does not support role={role!r} in "
                f"Astrolabe; supported roles: {', '.join(self.roles)}. "
                f"Current native input: {self.required_input}. "
                "A new role needs an explicit adapter and native qualification."
            )

    def require_structure(self) -> None:
        if "structure" not in self.native_products:
            raise ValueError(
                f"Generator {self.backend!r} is sequence-only and provides no "
                "coordinates for a post-generator Mutator."
            )


# RFD3 is a backbone operation whose selected structure carries native sequence.
# Those residues must survive handoff, even though it is not the RFD4 joint
# proposal contract. No separate sequence-design capability is inferred.
GENERATOR_CAPABILITIES = MappingProxyType({
    "dplm": GeneratorCapabilities(
        backend="dplm",
        kind="sequence",
        roles=("initializer", "mutator"),
        required_input="masked canonical protein sequence",
        native_products=("sequence",),
        native_owner="astrolabe.mutators.wrappers.dplm_runner.DPLMRunner",
    ),
    "rfd3": GeneratorCapabilities(
        backend="rfd3",
        kind="backbone",
        roles=("initializer",),
        required_input="RFD3 specification with length and optional structural context",
        native_products=("structure", "sequence"),
        native_owner="astrolabe.initializers.wrappers.rfd3.RFD3Runner",
    ),
    "rfd4": GeneratorCapabilities(
        backend="rfd4",
        kind="joint_sequence_structure",
        roles=("mutator",),
        required_input="accepted structure matching the current source sequences",
        native_products=("structure", "sequence"),
        native_owner="astrolabe.mutators.rfd4.RFD4Mutator",
    ),
})


def generator_capabilities(backend: str, *, role: GenerationRole) -> GeneratorCapabilities:
    try:
        capabilities = GENERATOR_CAPABILITIES[backend]
    except KeyError as error:
        supported = tuple(
            name for name, entry in GENERATOR_CAPABILITIES.items() if role in entry.roles
        )
        raise ValueError(
            f"Unknown generator {backend!r}; supported for role={role!r}: {supported}"
        ) from error
    capabilities.require_role(role)
    return capabilities

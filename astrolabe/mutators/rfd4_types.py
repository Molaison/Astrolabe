from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class ResidueRef:
    """A physical chain and its one-based residue ordinal, not author numbering."""

    chain: str
    position: int


@dataclass(frozen=True, order=True)
class AtomRef:
    chain: str
    position: int
    atom: str


@dataclass(frozen=True)
class ChainSpec:
    chain: str
    protomer: str
    sequence: str
    kind: str = "protein"

    @property
    def residue_count(self):
        return len(self.sequence) if self.kind == "protein" else 1


@dataclass(frozen=True)
class HBondCondition:
    atom: AtomRef
    role: str


@dataclass(frozen=True)
class ConditionPlan:
    released: tuple[ResidueRef, ...]
    fixed_coordinates: tuple[ResidueRef, ...]
    hbonds: tuple[HBondCondition, ...] = ()
    excluded_amino_acids: tuple[str, ...] = ()
    feedback_json: str = "{}"
    reconstruction: dict | None = None
    # Partial/inpaint couple coordinate and sequence release. In inverse
    # folding no coordinate sites are released; sequence has its own mask.
    sequence_release: tuple[ResidueRef, ...] | None = None

    @property
    def mutable_sites(self):
        return self.released if self.sequence_release is None else self.sequence_release


def sequence_release_sites(mode, mask, binder_chains, feedback):
    """Validate the task's explicit allowlist before opening a model or cache."""
    if mode != "inverse_folding":
        if mask is not None:
            raise ValueError("sequence_release requires generation.mode=inverse_folding")
        return None
    if any((feedback or {}).get(key) is not None for key in ("fixed_plan_path", "reconstruction")):
        raise ValueError("inverse_folding does not consume legacy fixed plans or reconstruction")
    if not isinstance(mask, Mapping) or not mask:
        raise ValueError("inverse_folding requires a nonempty sequence_release mapping")
    sites = []
    for chain, positions in mask.items():
        if (chain not in binder_chains or not isinstance(positions, Sequence)
                or isinstance(positions, (str, bytes)) or not positions
                or any(type(i) is not int or i < 1 for i in positions)
                or len(set(positions)) != len(positions)):
            raise ValueError("sequence_release requires unique one-based positions on binder chains")
        sites.extend(ResidueRef(chain, i) for i in positions)
    return frozenset(sites)


@dataclass(frozen=True)
class GenerationRequest:
    structure_path: str
    assembly: str
    chains: tuple[ChainSpec, ...]
    plan: ConditionPlan
    seed: int
    mode: str = "partial"

    def __post_init__(self):
        if self.mode not in {"partial", "inpaint", "inverse_folding"}:
            raise ValueError("Unknown RFD4 request mode")
        if self.mode != "inverse_folding":
            if self.plan.sequence_release is not None:
                raise ValueError("Independent sequence_release requires inverse_folding")
            return
        protein = {ResidueRef(c.chain, i) for c in self.chains if c.kind == "protein"
                   for i in range(1, c.residue_count + 1)}
        fixed = protein | {ResidueRef(c.chain, 1) for c in self.chains if c.kind == "ligand"}
        sites = self.plan.sequence_release
        if (not sites or self.plan.released or self.plan.reconstruction is not None
                or len(set(sites)) != len(sites) or not set(sites) <= protein
                or len(self.plan.fixed_coordinates) != len(fixed)
                or set(self.plan.fixed_coordinates) != fixed
                or any(type(r.position) is not int for r in (*sites, *self.plan.fixed_coordinates))):
            raise ValueError("inverse_folding requires all backbone/ligand coordinates and an explicit protein sequence_release")


@dataclass(frozen=True)
class GeneratedStructure:
    structure_path: str
    annotated_input_path: str
    manifest_path: str
    sequences: tuple[tuple[str, str], ...]
    request_digest: str
    structure_digest: str
    cache_hit: bool


@dataclass(frozen=True)
class GenerationResult:
    assembly: str
    chains: tuple[ChainSpec, ...]
    generated: GeneratedStructure

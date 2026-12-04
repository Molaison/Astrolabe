"""Model-independent scientific conditions (input-chain IDs, 1-based positions)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any, ClassVar, Literal

from astrolabe.core.cyclization import CyclicRelativePatch
from astrolabe.core.identity import ResidueIdentity


class CoreFeature(str, Enum):
    BOND = "covalent_bond"
    CYCLIC_BOND = "cyclic_bond"
    CYCLIC_ENCODING = "cyclic_encoding"
    FEATURE_MASK = "feature_mask"
    FOCUS = "focus"
    DISTANCE = "distance"
    CONTACT = "contact"
    EXCLUSION = "exclusion"
    INITIAL_GUESS = "af2_initial_guess"
    GROUNDTRUTH_CONFORMER = "rf3_groundtruth_conformer"
    LIGAND_CONFORMERS = "ligand_conformers"
    RNA_SECONDARY_STRUCTURE = "RNA_secondary_structure"
    BIOEMU2_PROPAGATION_START = "bioemu2_propagation_start"
    GROUNDTRUTH_CONFORMER_REPLACE = "rf3_groundtruth_conformer_replace"
    PROTENIX_CONSTRAINT = "protenix_constraint"
    CHAI_RESTRAINTS = "chai_restraints"


@dataclass(frozen=True, slots=True)
class BackendConstraint:
    """Native constraint payload explicitly targeted at one backend adapter."""

    backend: Literal["protenix", "chai1"]
    payload: Any

    def __post_init__(self):
        if self.backend not in ("protenix", "chai1"):
            raise ValueError(f"Unsupported native constraint backend: {self.backend!r}")

    @property
    def feature(self) -> CoreFeature:
        return CoreFeature.PROTENIX_CONSTRAINT if self.backend == "protenix" else CoreFeature.CHAI_RESTRAINTS


@dataclass(frozen=True, slots=True)
class ResidueRef:
    chain_id: str
    residue_index: int

    def __post_init__(self):
        if not self.chain_id or type(self.residue_index) is not int or self.residue_index < 1:
            raise ValueError("Residue reference requires a chain ID and a 1-based residue index")

    def resolve(self, complex: str, context) -> ResidueIdentity:
        """Bind a structure-local reference to a declared physical copy."""
        from astrolabe.selectors.selection import Site

        if isinstance(self, AtomRef):
            raise ValueError("Atom references require an explicit chemical atom mapping")
        return context.residue_identity(Site(complex, self.chain_id, self.residue_index))


@dataclass(frozen=True, slots=True)
class AtomRef(ResidueRef):
    atom_name: str

    def __post_init__(self):
        ResidueRef.__post_init__(self)
        if not self.atom_name.strip():
            raise ValueError("Atom reference requires an atom name")

    def as_triple(self) -> tuple[str, int, str]:
        return self.chain_id, self.residue_index, self.atom_name


@dataclass(frozen=True, slots=True)
class CovalentBond:
    feature: ClassVar = CoreFeature.BOND
    first: AtomRef
    second: AtomRef
    order: Literal["single", "double", "triple", "aromatic"] | None = None

    def __post_init__(self):
        if not isinstance(self.first, AtomRef) or not isinstance(self.second, AtomRef):
            raise TypeError("Covalent bonds require atom endpoints")
        if self.first == self.second:
            raise ValueError("Covalent bond endpoints must differ")
        if self.order not in (None, "single", "double", "triple", "aromatic"):
            raise ValueError(f"Unsupported bond order: {self.order!r}")


@dataclass(frozen=True, slots=True)
class CyclicBond(CovalentBond):
    feature: ClassVar = CoreFeature.CYCLIC_BOND
    target_distance: float | None = None
    is_head_to_tail: bool = False

    def __post_init__(self):
        CovalentBond.__post_init__(self)
        if self.target_distance is not None and (
            not isfinite(self.target_distance) or self.target_distance <= 0
        ):
            raise ValueError("Cyclic bond target distance must be finite and positive")
        if type(self.is_head_to_tail) is not bool:
            raise TypeError("Cyclic bond head-to-tail marker must be boolean")


@dataclass(frozen=True, slots=True)
class CyclicEncoding:
    feature: ClassVar = CoreFeature.CYCLIC_ENCODING
    chain_ids: tuple[str, ...] = ()
    relative_patches: tuple[CyclicRelativePatch, ...] = ()

    def __post_init__(self):
        if not (self.chain_ids or self.relative_patches):
            raise ValueError("Cyclic encoding needs a chain or relative-position patch")


@dataclass(frozen=True, slots=True)
class FeatureMask:
    feature: ClassVar = CoreFeature.FEATURE_MASK
    sites: tuple[ResidueRef, ...]
    msa: bool = True
    templates: bool = True

    def __post_init__(self):
        if not self.sites or not (self.msa or self.templates):
            raise ValueError("Feature mask needs sites and at least one feature class")


@dataclass(frozen=True, slots=True)
class FocusSites:
    feature: ClassVar = CoreFeature.FOCUS
    sites: tuple[ResidueRef, ...]
    partner_chains: tuple[str, ...] = ()
    max_distance: float = 6.0

    def __post_init__(self):
        if not self.sites:
            raise ValueError("Focus needs at least one site")
        if not isfinite(self.max_distance) or self.max_distance <= 0:
            raise ValueError("Focus maximum distance must be finite and positive")


@dataclass(frozen=True, slots=True)
class DistanceConstraint:
    feature: ClassVar = CoreFeature.DISTANCE
    first: ResidueRef | AtomRef
    second: ResidueRef | AtomRef
    upper_angstrom: float
    lower_angstrom: float | None = None

    def __post_init__(self):
        if self.first == self.second:
            raise ValueError("Distance endpoints must differ")
        if not isfinite(self.upper_angstrom) or self.upper_angstrom <= 0:
            raise ValueError("Distance upper bound must be finite and positive (angstrom)")
        if self.lower_angstrom is not None and (
            not isfinite(self.lower_angstrom) or not 0 <= self.lower_angstrom <= self.upper_angstrom
        ):
            raise ValueError("Distance lower bound must be between zero and the upper bound (angstrom)")


@dataclass(frozen=True, slots=True)
class ContactConstraint:
    """A native learned contact condition, not a numerical distance bound."""
    feature: ClassVar = CoreFeature.CONTACT
    first: ResidueRef | AtomRef
    second: ResidueRef | AtomRef

    def __post_init__(self):
        if self.first == self.second:
            raise ValueError("Contact endpoints must differ")


@dataclass(frozen=True, slots=True)
class ExclusionSites:
    feature: ClassVar = CoreFeature.EXCLUSION
    sites: tuple[ResidueRef, ...]
    partner_chains: tuple[str, ...]

    def __post_init__(self):
        if not self.sites or not self.partner_chains:
            raise ValueError("Exclusion needs input sites and partner chains")


@dataclass(frozen=True, slots=True)
class StructureReference:
    """A source artifact, with its native selection kept separate from its role."""
    path: Path
    format: Literal["pdb", "mmcif", "sdf", "mol", "mol2"] | None = None
    source_chain: str | None = None
    source_residue: int | None = None
    model_index: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True, slots=True)
class AF2InitialGuess:
    feature: ClassVar = CoreFeature.INITIAL_GUESS
    reference: StructureReference
    chain_map: tuple[tuple[str, str | None], ...] = ()
    initial_positions: bool = True
    template_features: bool = False

    def __post_init__(self):
        if not (self.initial_positions or self.template_features):
            raise ValueError("AF2 initial guess must feed initial positions or template features")
        if len(dict(self.chain_map)) != len(self.chain_map):
            raise ValueError("AF2 initial guess repeats a target chain mapping")


@dataclass(frozen=True, slots=True)
class RF3GroundTruthConformer:
    feature: ClassVar = CoreFeature.GROUNDTRUTH_CONFORMER
    chain_id: str
    reference: StructureReference


@dataclass(frozen=True, slots=True)
class RF3ReplaceGroundTruthConformer(RF3GroundTruthConformer):
    """Use the supplied ligand geometry in Foundry's reference conformer."""

    feature: ClassVar = CoreFeature.GROUNDTRUTH_CONFORMER_REPLACE


@dataclass(frozen=True, slots=True)
class LigandConformers:
    feature: ClassVar = CoreFeature.LIGAND_CONFORMERS
    chain_id: str
    references: tuple[StructureReference, ...]

    def __post_init__(self):
        if not self.references:
            raise ValueError("Ligand conformers need at least one explicit reference")


@dataclass(frozen=True, slots=True)
class RNASecondaryStructure:
    """One ordered RNA layout, with inline brackets or explicit native files."""
    feature: ClassVar = CoreFeature.RNA_SECONDARY_STRUCTURE
    chain_ids: tuple[str, ...]
    dot_bracket: str | None = None
    paths: tuple[Path, ...] = ()
    format: Literal["dot_bracket", "ct", "spot_prob", "npy"] | None = None

    def __post_init__(self):
        if not self.chain_ids or len(set(self.chain_ids)) != len(self.chain_ids):
            raise ValueError("RNA secondary structure requires unique ordered chain IDs")
        if self.dot_bracket is not None:
            if not self.dot_bracket or self.paths or self.format is not None:
                raise ValueError("Supply inline dot bracket or file references, not both")
        elif not self.paths or self.format not in {"dot_bracket", "ct", "spot_prob", "npy"}:
            raise ValueError("RNA secondary structure files require a supported format")
        object.__setattr__(self, "paths", tuple(Path(path) for path in self.paths))


@dataclass(frozen=True, slots=True)
class BioEmu2PropagationStart:
    """Coordinates that initialize propagation; not a structure prediction hint."""
    feature: ClassVar = CoreFeature.BIOEMU2_PROPAGATION_START
    reference: StructureReference


ConditionValue = (
    CovalentBond | CyclicBond | CyclicEncoding | FeatureMask | FocusSites
    | DistanceConstraint | ContactConstraint | ExclusionSites | AF2InitialGuess
    | RF3GroundTruthConformer | RF3ReplaceGroundTruthConformer
    | LigandConformers | RNASecondaryStructure | BioEmu2PropagationStart
    | BackendConstraint
)


@dataclass(frozen=True, slots=True)
class Condition:
    value: ConditionValue
    required: bool = True

    def __post_init__(self):
        if not isinstance(self.value, ConditionValue) or type(self.required) is not bool:
            raise TypeError("Expected a typed condition and a boolean required flag")

    @property
    def feature(self) -> CoreFeature:
        return self.value.feature

"""Scientific addresses shared by configuration, coordinates and design.

Chain IDs are local labels inside a complex, never molecular identities on
their own. Segment names identify shared intervals independently of sequence
content, coordinates, copy count and the current length of a bounded segment.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal


MoleculeKind = Literal["protein", "dna", "rna", "chemical"]


@dataclass(frozen=True, order=True)
class SegmentRef:
    name: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A segment requires a nonempty stable name")


@dataclass(frozen=True, order=True)
class ProtomerRef:
    complex: str
    chain: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value for value in (self.complex, self.chain)):
            raise ValueError("A protomer requires a complex and a physical chain ID")


@dataclass(frozen=True)
class ResidueIdentity:
    protomer: ProtomerRef
    position: int
    segment: SegmentRef
    segment_position: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.position, self.segment_position)):
            raise ValueError("Residue identity positions are 1-based positive integers")

    def record(self) -> dict:
        return {
            "complex": self.protomer.complex,
            "protomer": self.protomer.chain,
            "position": self.position,
            "segment": self.segment.name,
            "segment_position": self.segment_position,
        }

    @property
    def label(self) -> str:
        """Unambiguous scalar address for an ordered score axis."""
        return json.dumps(self.record(), sort_keys=True, separators=(",", ":"))


def molecule_kind(legacy_type: str) -> MoleculeKind:
    """Translate the config/transport encoding, including chemical encodings."""
    try:
        return {
            "p": "protein", "protein": "protein", "prot": "protein",
            "d": "dna", "dna": "dna", "r": "rna", "rna": "rna",
            "s": "chemical", "smiles": "chemical", "c": "chemical", "ccd": "chemical",
            "ligand": "chemical", "chemical": "chemical",
        }[legacy_type.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unknown molecular type {legacy_type!r}") from error

"""Registered residue-pair measurements with explicit physical residue axes."""

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
import math
from pathlib import Path

from astrolabe.design.operations import OperationOwner


@dataclass(frozen=True)
class PairScoreObservation:
    """Sparse directed terms. Unobserved pairs are not zero-valued records.

    Residue keys are in geometry order, in chain:PDB-number[insertion-code]
    form. Self terms do not enter cross-residue selection.
    """

    residues: tuple[tuple[str, str], ...]
    pairs: tuple[tuple[int, int, float], ...]
    units: str

    def __post_init__(self):
        if not self.residues or len({key for key, _ in self.residues}) != len(self.residues):
            raise ValueError("Pair-score residue axes must be nonempty and have unique keys")
        length = len(self.residues)
        if any(not 0 <= i < length or not 0 <= j < length or i == j or not math.isfinite(value)
               for i, j, value in self.pairs):
            raise ValueError("Pair-score terms do not match their declared residue axes")


class PairScoreRegistry(OperationOwner):
    _providers = {}
    _builtin_modules = {"proton_state_gap": "astrolabe.losses.ph_binding_endpoint"}

    @classmethod
    def register(cls, name):
        def register_provider(provider):
            if name in cls._providers:
                raise ValueError(f"Duplicate pair-score provider {name!r}")
            cls._providers[name] = provider
            return provider
        return register_provider

    @classmethod
    def measure(cls, name, structure, options):
        if name not in cls._providers and name in cls._builtin_modules:
            importlib.import_module(cls._builtin_modules[name])
        if name not in cls._providers:
            raise ValueError(f"Unknown pair-score provider {name!r}; choose from {sorted(cls._providers)}")
        if not isinstance(options, Mapping):
            raise ValueError("Pair-score provider options must be a mapping")
        observation = cls._providers[name](Path(structure), **options)
        if not isinstance(observation, PairScoreObservation):
            raise TypeError(f"Pair-score provider {name!r} did not return a PairScoreObservation")
        return observation

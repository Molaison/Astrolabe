"""Typed evaluator request, native observations, and canonical scoped Scores."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
from uuid import uuid4

from astrolabe.core.evaluation_conditions import (
    AF2InitialGuess,
    BackendConstraint,
    ConditionValue,
    ContactConstraint,
    CoreFeature,
    CovalentBond,
    CyclicEncoding,
    DistanceConstraint,
    ExclusionSites,
    FeatureMask,
    FocusSites,
    LigandConformers,
    RF3GroundTruthConformer,
)
from astrolabe.core.folding_input import CoreInput, DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.core.identity import ProtomerRef

if TYPE_CHECKING:
    from astrolabe.evaluators.scores import Scores


class CoreExecution(str, Enum):
    DAEMON = "daemon"
    LOCAL = "local"
    EXTERNAL = "external"
    CONTROL = "control"
    MIXED = "mixed"


class CompilationStrategy(str, Enum):
    COMPILE = "compile"
    FUSION = "fusion"


class CoreInputField(str, Enum):
    PROTEIN = "protein"
    RNA = "RNA"
    DNA = "DNA"
    SMILES = "ligand SMILES"
    CCD = "ligand CCD"
    MODIFICATION = "polymer modification"
    UNPAIRED_MSA = "unpaired MSA"
    PAIRED_MSA = "paired MSA"
    TEMPLATES = "template"
    USER_CCD = "user CCD"
    LEGACY_BONDS = "legacy bonds"
    LEGACY_CYCLIC_ENCODING = "legacy cyclic encoding"
    LEGACY_CONSTRAINTS = "legacy constraint IR"


def populated_input_fields(fold: CoreInput) -> set[CoreInputField]:
    field = CoreInputField
    populated = set()
    for chain in fold.chains:
        if isinstance(chain, ProteinChain):
            populated.add(field.PROTEIN)
            if chain.ptms:
                populated.add(field.MODIFICATION)
            if chain.templates:
                populated.add(field.TEMPLATES)
        elif isinstance(chain, (RnaChain, DnaChain)):
            populated.add(field.RNA if isinstance(chain, RnaChain) else field.DNA)
            if chain.modifications:
                populated.add(field.MODIFICATION)
        elif isinstance(chain, Ligand):
            if not (chain.smiles or chain.ccd_ids):
                raise ValueError(f"Ligand {chain.id} needs an explicit SMILES or CCD component")
            if chain.smiles:
                populated.add(field.SMILES)
            if chain.ccd_ids:
                populated.add(field.CCD)
        else:
            raise TypeError(f"Unknown CoreInput chain type: {type(chain).__name__}")
        if getattr(chain, "paired_msa", None):
            populated.add(field.PAIRED_MSA)
        if getattr(chain, "unpaired_msa", None):
            populated.add(field.UNPAIRED_MSA)
    if fold.user_ccd:
        populated.add(field.USER_CCD)
    if fold.bonded_atom_pairs or fold.bonded_atom_pair_meta:
        populated.add(field.LEGACY_BONDS)
    if fold.cyclic_chain_ids or fold.cyclic_relative_patches:
        populated.add(field.LEGACY_CYCLIC_ENCODING)
    if fold.constraint_ir:
        populated.add(field.LEGACY_CONSTRAINTS)
    return populated


def validate_condition_scope(fold: CoreInput, condition: ConditionValue) -> None:
    lengths = {
        chain.id: (len(chain.ccd_ids or ()) or 1 if isinstance(chain, Ligand) else len(chain.sequence))
        for chain in fold.chains
    }
    if len(lengths) != len(fold.chains) or any(not name for name in lengths):
        raise ValueError("CoreInput conditions require unique, non-empty input chain IDs")

    def check_chain(chain_id):
        if chain_id not in lengths:
            raise ValueError(f"Unknown condition chain {chain_id!r}")

    def check_position(chain_id, position):
        check_chain(chain_id)
        if not 1 <= position <= lengths[chain_id]:
            raise ValueError(f"Condition position {chain_id}:{position} is outside its input chain")

    if isinstance(condition, (CovalentBond, ContactConstraint, DistanceConstraint)):
        for endpoint in (condition.first, condition.second):
            check_position(endpoint.chain_id, endpoint.residue_index)
    elif isinstance(condition, (FeatureMask, FocusSites, ExclusionSites)):
        for site in condition.sites:
            check_position(site.chain_id, site.residue_index)
        for chain_id in getattr(condition, "partner_chains", ()):
            check_chain(chain_id)
    elif isinstance(condition, CyclicEncoding):
        for chain_id in condition.chain_ids:
            check_chain(chain_id)
        for patch in condition.relative_patches:
            check_chain(patch.chain_id)
            for offset in patch.offsets:
                check_position(patch.chain_id, offset.residue_i)
                check_position(patch.chain_id, offset.residue_j)
    elif isinstance(condition, AF2InitialGuess):
        for chain_id, _ in condition.chain_map:
            check_chain(chain_id)
    elif isinstance(condition, (RF3GroundTruthConformer, LigandConformers)):
        check_chain(condition.chain_id)
    elif isinstance(condition, BackendConstraint) and condition.payload is None:
        raise ValueError("Backend constraint payload cannot be None")


@dataclass(frozen=True, slots=True)
class EvaluatorContract:
    conditions: frozenset[CoreFeature]
    execution: CoreExecution
    inputs: frozenset[CoreInputField] | None = None
    compilation: CompilationStrategy | None = None
    deterministic_recovery: bool = False

    def __post_init__(self):
        if not isinstance(self.conditions, frozenset) or not all(
            isinstance(value, CoreFeature) for value in self.conditions
        ):
            raise TypeError("Evaluator contract requires a frozen set of CoreFeature values")
        if not isinstance(self.execution, CoreExecution):
            raise TypeError("Evaluator contract requires a declared CoreExecution")
        if self.inputs is not None and (
            not isinstance(self.inputs, frozenset)
            or not all(isinstance(value, CoreInputField) for value in self.inputs)
        ):
            raise TypeError("Evaluator contract requires a frozen set of CoreInputField values")
        if self.compilation is not None and not isinstance(self.compilation, CompilationStrategy):
            raise TypeError("Evaluator compilation must be a CompilationStrategy")
        if type(self.deterministic_recovery) is not bool:
            raise TypeError("Evaluator deterministic_recovery must be boolean")


class UnsupportedCondition(ValueError):
    """The adapter cannot preserve this particular condition."""


class CoreProjectionRejected(UnsupportedCondition):
    """A required condition was rejected before any projected state was dispatched."""


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    inputs: Mapping[str, CoreInput]
    runtime_config: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: str(uuid4()))


@dataclass(frozen=True, slots=True)
class ConditionReceipt:
    state: str
    index: int
    feature: CoreFeature
    status: str
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class SampleKey:
    native_id: str
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class CoordinateLabel:
    chain_id: str
    residue_index: int | None = None
    atom_name: str | None = None

    def resolve(self, complex: str, context):
        """Resolve native axes in their complex scope, without guessing order."""
        from astrolabe.core.evaluation_conditions import ResidueRef

        if self.atom_name is not None:
            raise ValueError("Atom axes require an explicit chemical atom mapping")
        if self.residue_index is None:
            ref = ProtomerRef(complex, self.chain_id)
            if (complex, self.chain_id) not in context.by_chain:
                raise ValueError(f"Unknown protomer {ref!r}")
            return ref
        return ResidueRef(self.chain_id, self.residue_index).resolve(complex, context)


@dataclass(frozen=True, slots=True)
class Axis:
    kind: str
    # Labels are absent when the native order is known but the mapping is not.
    labels: tuple[CoordinateLabel, ...] | None = None

    def resolve(self, complex: str, context) -> tuple:
        if self.labels is None:
            raise ValueError("An unmapped native axis has no scientific identities")
        return tuple(label.resolve(complex, context) for label in self.labels)


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    values: Any
    unit: str
    axes: tuple[Axis, ...] = ()

    def __post_init__(self):
        import numpy as np

        if not self.name or not self.unit or any(not axis.kind for axis in self.axes):
            raise ValueError("Metrics require a name, unit and named axes")
        if self.values is None:
            return
        shape = np.shape(self.values)
        if len(shape) != len(self.axes):
            raise ValueError(f"{self.name}: {len(shape)} dimensions but {len(self.axes)} declared axes")
        for size, axis in zip(shape, self.axes):
            if axis.labels is not None and len(axis.labels) != size:
                raise ValueError(f"{self.name}: {axis.kind} labels do not match dimension {size}")


@dataclass(frozen=True, slots=True)
class SamplePrediction:
    key: SampleKey
    structure: Path | None = None
    metrics: tuple[Metric, ...] = ()


@dataclass(frozen=True, slots=True)
class StatePrediction:
    state: str
    samples: tuple[SamplePrediction, ...]
    selected: SampleKey | None = None

    def __post_init__(self):
        keys = {sample.key for sample in self.samples}
        if len(keys) != len(self.samples):
            raise ValueError(f"{self.state}: duplicate sample identities")
        if self.selected is not None and self.selected not in keys:
            raise ValueError(f"{self.state}: selected sample is absent")


@dataclass(frozen=True, slots=True)
class CoreEvaluation:
    request_id: str
    scores: Scores
    predictions: tuple[StatePrediction, ...]
    condition_receipts: tuple[ConditionReceipt, ...]

"""Typed evaluator request, native observations, and canonical scoped Scores."""

from __future__ import annotations

from dataclasses import dataclass, field
from contextvars import ContextVar, Token
from enum import Enum
from pathlib import Path
import threading
from numbers import Integral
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
class EvaluationDispatchReceipt:
    request_id: str
    evaluation_request_id: str
    sequence: int
    seed: int | None
    input_identity: str
    status: str
    error: str | None = None
    daemon_sequence: int | None = None
    outcome_unknown: bool = False
    cancelled: bool = False


class EvaluationDispatchContext:
    """Bind native requests to the frozen Core request that produced them."""

    def __init__(self, request: EvaluationRequest, inputs: Mapping[str, CoreInput]):
        self.request_id = request.request_id
        self._inputs = {
            state: (f"{request.request_id}/{state}/{fold.name}", tuple(fold.rng_seeds))
            for state, fold in inputs.items()
        }
        self._aliases = {}
        ambiguous = set()
        for state, fold in inputs.items():
            aliases = {state, fold.name}
            aliases.update(chain.id for chain in fold.chains)
            for alias in aliases:
                if alias in self._aliases and self._aliases[alias] != state:
                    ambiguous.add(alias)
                else:
                    self._aliases[alias] = state
        for alias in ambiguous:
            self._aliases.pop(alias, None)
        self._lock = threading.Lock()
        self._sequence = 0
        self._receipts: list[EvaluationDispatchReceipt] = []

    def reserve(self, payload: Mapping[str, Any]) -> EvaluationDispatchReceipt:
        candidate = payload.get("target_name", payload.get("state"))
        state = self._aliases.get(candidate, candidate) if isinstance(candidate, str) else None
        if state not in self._inputs and len(self._inputs) == 1:
            state = next(iter(self._inputs))
        input_identity, seeds = self._inputs.get(
            state, (f"{self.request_id}/unresolved/{state or 'unknown'}", ()),
        )
        seed = payload.get("rng_seed")
        if seed is None and len(seeds) == 1:
            seed = seeds[0]
        if seed is not None and isinstance(seed, Integral) and not isinstance(seed, bool):
            seed = int(seed)
        elif seed is not None:
            raise TypeError("Evaluator request seeds must be integers")
        with self._lock:
            sequence = self._sequence
            self._sequence += 1
        return EvaluationDispatchReceipt(
            request_id=f"{self.request_id}:model:{sequence:04d}",
            evaluation_request_id=self.request_id, sequence=sequence, seed=seed,
            input_identity=input_identity, status="queued",
            cancelled=False,
        )

    def record(self, receipt: EvaluationDispatchReceipt) -> None:
        with self._lock:
            self._receipts.append(receipt)

    @property
    def receipts(self) -> tuple[EvaluationDispatchReceipt, ...]:
        with self._lock:
            return tuple(sorted(self._receipts, key=lambda receipt: receipt.sequence))


_EVALUATION_DISPATCH: ContextVar[EvaluationDispatchContext | None] = ContextVar(
    "astrolabe_evaluation_dispatch", default=None,
)


def current_evaluation_dispatch() -> EvaluationDispatchContext | None:
    return _EVALUATION_DISPATCH.get()


def set_evaluation_dispatch(context: EvaluationDispatchContext) -> Token:
    return _EVALUATION_DISPATCH.set(context)


def reset_evaluation_dispatch(token: Token) -> None:
    _EVALUATION_DISPATCH.reset(token)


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
    # None preserves historical metrics whose scientific definition is unknown.
    definition: str | None = None

    def __setstate__(self, state):
        """Restore the former four-slot pickle without inventing a definition."""
        names = ("name", "values", "unit", "axes", "definition")
        if not isinstance(state, (list, tuple)) or len(state) not in {4, 5}:
            raise ValueError("Invalid Metric pickle fields")
        for name, value in zip(names, state):
            object.__setattr__(self, name, value)
        if len(state) == 4:
            object.__setattr__(self, "definition", None)
        self.__post_init__()

    def __post_init__(self):
        import numpy as np

        if not self.name or not self.unit or any(not axis.kind for axis in self.axes):
            raise ValueError("Metrics require a name, unit and named axes")
        if self.definition is not None and (not isinstance(self.definition, str) or not self.definition.strip()):
            raise ValueError("Metric definitions must be nonempty strings when declared")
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
    dispatch_receipts: tuple[EvaluationDispatchReceipt, ...] = ()

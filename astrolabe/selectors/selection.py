"""Occurrence-aware selector inputs and projection onto declared identities."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from astrolabe.selectors.spec import EVALUATION, IDENTITIES
from astrolabe.core.identity import ProtomerRef, ResidueIdentity, SegmentRef, molecule_kind

if TYPE_CHECKING:
    from astrolabe.evaluators.evidence import InputObservation
    from astrolabe.selectors.preparation import CoordinatePreparation, CoordinateSource

# Public "chain" means a declared design protomer, not a physical chain ID.
Identity = Literal["complex", "protomer", "segment", "chain"]
_INPUT_CHAIN_TYPES = {"p": "ProteinChain", "r": "RnaChain", "d": "DnaChain", "s": "Ligand", "c": "Ligand"}


@dataclass(frozen=True)
class AtomName:
    """Coordinate-local ligand atom, independent of atom order."""

    residue_number: int
    insertion_code: str
    component: str
    name: str


@dataclass(frozen=True)
class Site:
    complex: str
    chain: str
    position: int | AtomName  # 1-based polymer position or local ligand atom

    @property
    def protomer_ref(self) -> ProtomerRef:
        return ProtomerRef(self.complex, self.chain)


@dataclass(frozen=True)
class SegmentSpan:
    identity: Hashable
    start: int  # 1-based inclusive
    stop: int  # 1-based inclusive


@dataclass(frozen=True)
class Chain:
    complex: str
    name: str
    protomer: str
    sequence: str | None  # None for a non-polymer component
    segments: tuple[SegmentSpan, ...] = ()
    polymer_type: str = "p"

    @property
    def identity(self) -> ProtomerRef:
        return ProtomerRef(self.complex, self.name)

    @property
    def kind(self):
        return molecule_kind(self.polymer_type)

    @property
    def key(self) -> tuple[str, str]:
        return self.complex, self.name

    def site(self, position: int | AtomName) -> Site:
        return Site(self.complex, self.name, position)


@dataclass
class SelectionContext:
    chains: tuple[Chain, ...]
    structures: Mapping[str, str | Path] = field(default_factory=dict)
    # Values are canonical atom IDs in each declared protomer's reference ligand.
    ligand_atom_ids: Mapping[Site, str] = field(default_factory=dict)
    protomers: Mapping = field(default_factory=dict, repr=False)
    evaluation_result: object = field(default=None, repr=False)
    unobserved_chains: frozenset[tuple[str, str]] = field(default_factory=frozenset, repr=False)
    require_ligand_atom_ids: bool = field(default=False, repr=False, kw_only=True)
    source: str = field(default=EVALUATION, kw_only=True)
    runtime_context: object = field(default=None, repr=False, kw_only=True, compare=False)
    _local_snapshots: dict = field(default_factory=dict, init=False, repr=False)
    _coordinate_sources: dict[Path, CoordinateSource] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )
    _preparation: CoordinatePreparation | None = field(default=None, init=False, repr=False, compare=False)
    _coordinate_slots: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _coordinate_requests: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _snapshots: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.chains = tuple(self.chains)
        self.structures = dict(self.structures)
        if self.evaluation_result is not None:
            from astrolabe.selectors.preparation import coordinate_request_identity

            self._coordinate_requests = {
                name: coordinate_request_identity(self.evaluation_result, name) for name in self.structures
            }
        self.ligand_atom_ids = dict(self.ligand_atom_ids)
        if len({chain.key for chain in self.chains}) != len(self.chains):
            raise ValueError("Selector input contains duplicate chain occurrences")
        segment_sequences = {}
        protomer_sequences = {}
        for chain in self.chains:
            signature = chain.sequence, chain.polymer_type, chain.segments
            if protomer_sequences.setdefault(chain.protomer, signature) != signature:
                raise ValueError(f"Conflicting selector inputs for protomer {chain.protomer!r}")
            expected_start = 1
            for span in chain.segments:
                if chain.sequence is None or not expected_start == span.start <= span.stop <= len(chain.sequence):
                    raise ValueError(f"Invalid segment span {span} on {chain.key}")
                sequence = chain.sequence[span.start - 1 : span.stop]
                if segment_sequences.setdefault(span.identity, (chain.polymer_type, sequence)) != (chain.polymer_type, sequence):
                    raise ValueError(f"Conflicting sequences for shared segment {span.identity!r}")
                expected_start = span.stop + 1
            if chain.segments and expected_start != len(chain.sequence) + 1:
                raise ValueError(f"Segment spans do not cover {chain.key}")

    @classmethod
    def from_sequences(cls, sequences: Mapping[str, str], *, runtime_context=None) -> SelectionContext:
        return cls(
            tuple(Chain(name, name, name, seq) for name, seq in sequences.items()),
            runtime_context=runtime_context,
        )

    @classmethod
    def from_structures(cls, paths: Mapping[str, str | Path], *, runtime_context=None) -> SelectionContext:
        from astrolabe.selectors.structure import infer_structure_chains

        chains, snapshots = infer_structure_chains(paths)
        context = cls(chains, paths, runtime_context=runtime_context)
        context._local_snapshots.update(snapshots)
        return context

    @classmethod
    def from_evaluation(
        cls, evaluation_result, protomers, *, include_unobserved=False,
        preparation=None, input_observation: InputObservation | None = None,
        runtime_context=None,
    ):
        """Use dispatch sequences for scoring and the accepted layout for mutation masks.

        Legacy views without dispatch records still use the declared sequences.
        A sample supplies its own observation instead of the evaluation's records.
        """
        from astrolabe.core.chain_resolution import chain_to_protomer

        paths = getattr(evaluation_result, "complex_paths", None) or {}
        names = tuple(getattr(evaluation_result, "names", None) or paths)
        poses = getattr(evaluation_result, "complex_poses", None)
        if not names:
            names = tuple(getattr(poses, "poses", None) or ())
        chains = []
        seen = set()
        observed_inputs = {}
        if input_observation is not None:
            observations = (input_observation,)
        elif include_unobserved:
            observations = ()
        else:
            observations = (
                record.input for record in getattr(evaluation_result, "evaluation_records", None) or ()
            )
        for observation in observations:
            name = observation.oligomer
            if name not in names:
                continue
            dispatched = {chain: (kind, sequence) for chain, kind, sequence in observation.chains}
            if len(dispatched) != len(observation.chains):
                raise ValueError(f"Selector dispatch for {name!r} contains duplicate physical chain IDs")
            # Merged evaluations may have several dispatches per state. The
            # legacy confidence view does not associate its axes to one of them.
            if observed_inputs.setdefault(name, dispatched) != dispatched:
                raise ValueError(f"Selector has conflicting dispatched chains for {name!r}")

        def add(complex_name, chain_name, proto, dispatched_chain=None):
            if proto not in protomers:
                raise ValueError(f"Unknown selector protomer {proto!r} in {complex_name!r}")
            protomer = protomers[proto]
            kind = getattr(getattr(protomer, "type", None), "value", "p")
            polymer = kind not in {"s", "c"}
            if dispatched_chain is None:
                sequence = getattr(protomer, "sequence", None) if polymer else None
                if sequence is None and polymer:
                    sequence = "X" * int(protomer.length)
            else:
                input_kind, sequence = dispatched_chain
                if input_kind != _INPUT_CHAIN_TYPES.get(kind) or polymer != (sequence is not None):
                    raise ValueError(
                        f"Selector chain {(complex_name, chain_name)!r} has a different type from the dispatched input"
                    )
            spans = tuple(
                SegmentSpan(segment.name, span.start + 1, span.stop)
                for segment, span in zip(
                    getattr(protomer, "segment_refs", ()),
                    getattr(protomer, "components_slices", ()),
                    strict=True,
                )
            ) if sequence is not None else ()
            if dispatched_chain is not None and len(spans) == 1:
                # A reconstructed single-segment chain has no internal
                # boundary. Its dispatched length defines the full span.
                (span,) = spans
                spans = (SegmentSpan(span.identity, span.start, len(sequence)),)
            chains.append(Chain(complex_name, chain_name, proto, sequence, spans, kind))
            seen.add(proto)

        for name in dict.fromkeys(names):
            declared = chain_to_protomer(name)
            dispatched = observed_inputs.get(name)
            if dispatched is not None and dispatched.keys() != declared.keys():
                raise ValueError(f"Selector chains for {name!r} do not match the dispatched physical chain IDs")
            for chain_name, proto in declared.items():
                add(name, chain_name, proto, dispatched[chain_name] if dispatched is not None else None)
        unobserved = set()
        if not names or include_unobserved:
            for proto in sorted(protomers.keys() - seen):
                add(proto, proto, proto)
                unobserved.add((proto, proto))
        context = cls(
            tuple(chains), paths, protomers=protomers, evaluation_result=evaluation_result,
            unobserved_chains=frozenset(unobserved),
            runtime_context=runtime_context,
        )
        if preparation is not None:
            from astrolabe.selectors.preparation import canonical_coordinate_slots

            context._preparation = preparation
            context._coordinate_slots = canonical_coordinate_slots(evaluation_result, paths, context.observed_chains())
        return context

    @cached_property
    def by_chain(self) -> dict[tuple[str, str], Chain]:
        return {chain.key: chain for chain in self.chains}

    def model(self, name):
        """Return this context's model, without exposing a shared native model."""
        snapshot = self._shared_coordinate_snapshot(name)
        if snapshot is not None:
            return snapshot.model.clone()
        # The local snapshot model is still shared with every other caller of
        # this context; hand out a clone so no caller can mutate it in place.
        return self._coordinate_model(name).clone()

    def _shared_coordinate_snapshot(self, name):
        if name not in self._coordinate_slots:
            return None
        if name not in self._snapshots:
            self._snapshots[name] = self._preparation.snapshot(
                self._coordinate_slots[name], self._coordinate_source(name),
            )
        return self._snapshots[name]

    def _coordinate_source(self, name):
        from astrolabe.selectors.preparation import CoordinateSource, read_coordinate_source

        if name not in self.structures:
            raise ValueError(f"Selector requires coordinates for complex {name!r}")
        path = Path(self.structures[name])
        # A path can identify one first read inside this context, not across contexts.
        if path in self._local_snapshots:
            source = self._local_snapshots[path].source
        else:
            if path not in self._coordinate_sources:
                self._coordinate_sources[path] = read_coordinate_source(path)
            source = self._coordinate_sources[path]
        if not isinstance(source, CoordinateSource):
            raise ValueError(f"{name}: missing or invalid bound coordinate snapshot")
        return source

    def _coordinate_snapshot(self, name):
        from astrolabe.selectors.preparation import prepare_coordinate_snapshot

        snapshot = self._shared_coordinate_snapshot(name)
        if snapshot is not None:
            return snapshot
        source = self._coordinate_source(name)
        path = Path(self.structures[name])
        if path not in self._local_snapshots:
            self._local_snapshots[path] = prepare_coordinate_snapshot(source)
        return self._local_snapshots[path]

    def _coordinate_model(self, name):
        return self._coordinate_snapshot(name).model

    def _bio_coordinate_structure(self, name):
        from astrolabe.core.repeat_symmetry import load_structure

        source = self._coordinate_source(name)
        return load_structure(self.structures[name], contents=source.contents)

    @cached_property
    def coordinates(self):
        from astrolabe.selectors.structure import CoordinateAnalysis

        return CoordinateAnalysis(self)

    def observed_chains(self) -> list[Chain]:
        return [chain for chain in self.chains if chain.key not in self.unobserved_chains]

    def universe(self, *, atoms=False) -> set[Site]:
        sites = {
            chain.site(pos)
            for chain in self.chains if chain.sequence is not None
            for pos in range(1, len(chain.sequence) + 1)
        }
        if atoms:
            for chain in self.chains:
                if chain.sequence is None and chain.complex in self.structures:
                    sites.update(self.coordinates.atoms(chain).sites)
        return sites

    def residue_identity(self, site: Site) -> ResidueIdentity:
        """Resolve a coordinate-local residue onto the shared Segment graph."""
        chain = self.by_chain[site.complex, site.chain]
        if type(site.position) is not int:
            raise ValueError("Chemical atoms require an explicit atom map, not a residue interval")
        matches = [span for span in chain.segments if span.start <= site.position <= span.stop]
        if len(matches) != 1 or not isinstance(matches[0].identity, str):
            raise ValueError(f"No stable segment identity for {site!r}")
        span = matches[0]
        return ResidueIdentity(chain.identity, site.position, SegmentRef(span.identity), site.position - span.start + 1)

    def project(self, identity: Identity, universe: set[Site]) -> dict[Site, tuple | Site]:
        """Keys for set algebra, not groups of coordinates or score values.

        complex: one physical Site; chain: (protomer, sequence position);
        segment: (shared Segment identity, segment-local position). Selection
        expands these keys back to physical Sites before any consumer sees it.
        """
        if identity not in IDENTITIES:
            raise ValueError("selector identity must be complex, protomer, segment, or legacy chain")
        projected = {}
        if self.ligand_atom_ids and any(isinstance(site.position, AtomName) for site in universe):
            canonical_ids = set()
            for site, atom_id in self.ligand_atom_ids.items():
                key = (site.complex, site.chain, atom_id)
                if site not in universe or not isinstance(site.position, AtomName) or not atom_id:
                    raise ValueError(f"Invalid ligand atom mapping: {site!r} -> {atom_id!r}")
                if key in canonical_ids:
                    raise ValueError(f"Ligand atom mapping must be one-to-one within {key[:2]}")
                canonical_ids.add(key)
        if identity == "complex":
            return {site: site for site in universe}
        if identity == "protomer":
            return {site: ("protomer", site.protomer_ref, site.position) for site in universe}
        segment_positions = {}
        if identity == "segment":
            for chain in self.chains:
                if not chain.segments and chain.sequence is not None:
                    raise ValueError(f"Segment identity needs declared spans for {chain.key}")
                if chain.protomer not in segment_positions:
                    segment_positions[chain.protomer] = {
                        pos: ("segment", span.identity, pos - span.start + 1)
                        for span in chain.segments
                        for pos in range(span.start, span.stop + 1)
                    }
        for site in universe:
            chain = self.by_chain[site.complex, site.chain]
            if isinstance(site.position, AtomName):
                atom_id = self.ligand_atom_ids.get(site)
                projected[site] = site if atom_id is None else ("atom", chain.protomer, atom_id)
            elif identity == "chain":
                projected[site] = ("protomer", chain.protomer, site.position)
            else:
                projected[site] = segment_positions[chain.protomer][site.position]
        return projected


@dataclass(frozen=True)
class Selection:
    """Physical membership after identity algebra; no score/sample reduction."""

    identity: Identity
    sites: frozenset[Site]

    def measurement_selection(self, axis, subject, context: SelectionContext, data):
        """Project selected identities onto an explicitly bound residue axis."""
        from astrolabe.design.store import ArrayCodec, JSONCodec
        from astrolabe.design.types import Selection as AxisSelection

        if axis.index_map.codec != JSONCodec().identity:
            raise ValueError("Selection requires a canonical residue identity axis")
        mapping = data.get(axis.index_map, JSONCodec())
        if mapping.get("schema") != "astrolabe.legacy.ordered-residue-map/v2":
            raise ValueError("Selection requires a canonical residue identity axis")
        if any(site.complex != subject.complex for site in self.sites):
            raise ValueError("Selection includes sites outside the score subject's complex")
        labels = mapping["labels"]
        entries = mapping["entries"]
        if len(labels) != len(entries) or len(set(labels)) != len(labels):
            raise ValueError("Score axis has inconsistent residue identities")
        for label, entry in zip(labels, entries, strict=True):
            ref = entry["identity"]
            site = Site(ref["complex"], ref["protomer"], ref["position"])
            chain = context.by_chain.get((site.complex, site.chain))
            if (site.complex != subject.complex or chain is None or chain.sequence is None
                    or context.residue_identity(site).label != label
                    or chain.sequence[site.position - 1] != entry["token"]):
                raise ValueError("Score axis belongs to a different input Segment mapping or sequence")
        selected = {context.residue_identity(site).label for site in self.sites}
        if selected - set(labels):
            raise ValueError("Selected residues are absent from the score axis")
        mask = np.asarray([label in selected for label in labels], dtype=bool)
        return AxisSelection(subject, axis.name, axis.index_map, data.put(mask, ArrayCodec()))

    def by_chain(self, context: SelectionContext) -> dict[tuple[str, str], np.ndarray]:
        """Physical occurrence masks for consumers that retain coordinate axes."""
        masks = {
            chain.key: np.zeros(len(chain.sequence), dtype=bool)
            for chain in context.chains if chain.sequence is not None
        }
        for site in self.sites:
            if isinstance(site.position, int):
                masks[site.complex, site.chain][site.position - 1] = True
        return masks

    def by_protomer(self, context: SelectionContext) -> dict[str, np.ndarray]:
        """v1 alias: these masks address design templates, not physical copies."""
        return self.by_design_template(context)

    def by_design_template(self, context: SelectionContext) -> dict[str, np.ndarray]:
        """Mutator projection; complex-local choices cannot be collapsed safely."""
        if self.identity == "complex":
            raise ValueError("Mutator protomer masks cannot represent complex-local identity")
        if self.identity == "protomer":
            # A shared sequence cannot be edited on just one physical copy.
            # Reject that projection instead of silently changing its siblings.
            selected = self.sites
            decisions = {}
            for site in context.universe():
                residue = context.residue_identity(site)
                key = residue.segment, residue.segment_position
                value = site in selected
                if decisions.setdefault(key, value) != value:
                    raise ValueError(
                        f"Mutator selection differs across copies of segment {residue.segment.name!r}; "
                        "use identity: segment to request synchronized edits"
                    )
        masks = {}
        for key, mask in self.by_chain(context).items():
            proto = context.by_chain[key].protomer
            masks.setdefault(proto, np.zeros_like(mask))
            masks[proto] |= mask
        return masks

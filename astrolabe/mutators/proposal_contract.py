"""Inputs and outputs at the Mutator adapter boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


Site = tuple[str, int]


def probability_entropy(probabilities):
    """Shannon entropy in nats of actual probability rows; zero contributes zero."""
    rows = np.asarray(probabilities, dtype=float)
    if (rows.ndim < 1 or rows.shape[-1] == 0 or not np.isfinite(rows).all()
            or (rows < 0).any()
            or not np.allclose(rows.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-7)):
        raise ValueError("Entropy requires finite normalized probability rows, not logits, log probabilities or frequencies")
    terms = np.zeros_like(rows)
    np.log(rows, out=terms, where=rows > 0)
    return -np.sum(rows * terms, axis=-1)


@dataclass(frozen=True)
class ConfirmedSequenceEdit:
    producer: str
    site: Site
    before: str
    after: str
    sampling_probabilities: tuple[float, ...] | None = None


@dataclass(frozen=True)
class VisibleSequenceBinding:
    """Parent constraints and explicitly materialized upstream point edits.

    Sampling locks are temporary occupancy, not permission to edit a parent
    constraint. Coordinates may consume only the recorded producer's edits.
    """

    parent_sequences: dict[str, str]
    parent_protomers: dict[str, str]
    protomer_sites: dict[str, tuple[Site, ...]]
    protected: frozenset[Site]
    edits: tuple[ConfirmedSequenceEdit, ...]
    sampling_locks: frozenset[Site]

    def validate(self, protomers, sequences):
        from astrolabe.core.runtime_context import resolve_runtime_context

        manager = resolve_runtime_context().design_state.segment_manager
        edits = {edit.site: edit for edit in self.edits}
        if len(edits) != len(self.edits):
            raise ValueError("Duplicate upstream sequence edit identity")
        for site, edit in edits.items():
            name, position = site
            if (site in self.protected or site not in self.sampling_locks
                    or not edit.producer or edit.before != self.parent_sequences[name][position]):
                raise ValueError("Upstream edit conflicts with the parent sequence constraints")
        for name, sequence in sequences.items():
            sites = self.protomer_sites.get(name)
            if sites is None:
                if sequence != self.parent_protomers.get(name) or sequence != protomers[name].sequence:
                    raise ValueError("Visible sequence changed an immutable protomer")
                continue
            proto = protomers[name]
            current_sites = tuple((manager.primary_names[id(manager.segments[component])], position - span.start)
                                  for component, span in zip(proto.components, proto.components_slices, strict=True)
                                  for position in range(span.start, span.stop))
            if current_sites != sites:
                raise ValueError("Visible upstream edits changed the shared Segment mapping")
            if len(sites) != len(sequence):
                raise ValueError("Visible upstream edits do not support a changed protomer layout")
            expected = "".join(edits[site].after if site in edits else self.parent_sequences[site[0]][site[1]]
                               for site in sites)
            if sequence != expected or sequence != protomers[name].sequence:
                raise ValueError("Visible sequence is not the recorded materialized upstream proposal")


class MutationSequenceProvenance:
    """Invocation-local evidence; SegmentManager still owns all mutations."""

    def __init__(self, manager):
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.core.protomer_config_parser import MutableTypes

        protomers = resolve_runtime_context().design_state.protomers
        self.parent_sequences = {manager.primary_names[key]: str(segment.sequence)
                                 for key, segment in manager.unique_segments.items()}
        self.parent_protomers = {name: str(proto.sequence)
                                for name, proto in protomers.items()}
        self.protomer_sites = {}
        protected = set()
        for name, proto in protomers.items():
            if proto.type not in MutableTypes:
                continue
            sites = tuple((manager.primary_names[id(manager.segments[component])], position - span.start)
                          for component, span in zip(proto.components, proto.components_slices, strict=True)
                          for position in range(span.start, span.stop))
            self.protomer_sites[name] = sites
            protected.update(site for position, site in enumerate(sites)
                             if not proto.mutable_mask[position] or position in proto.ptm_dict)
        self.protected = frozenset(protected)
        # Queues inherited at entry have no producer in this invocation.
        self.initial_pending = {(manager.primary_names[key], mutation[0])
                                for key, segment in manager.unique_segments.items()
                                for mutation in segment.mutations or ()}
        self.recorded = {}
        self.materialized = {}

    def record_pending(self, manager, producer, *, sampling_probabilities=None):
        """Record actual native queue entries after the producing invocation."""
        for key, segment in manager.unique_segments.items():
            name = manager.primary_names[key]
            for position, before, after, *_ in segment.mutations or ():
                site = (name, position)
                if before == after:
                    continue
                if site in self.initial_pending:
                    continue
                known = self.recorded.get(site)
                if known is not None:
                    if (known.before, known.after) != (before, after):
                        raise ValueError("Mutator rewrote an occupied upstream edit")
                    continue
                if site in self.protected or self.parent_sequences[name][position] != before:
                    raise ValueError("Upstream proposal edits a parent fixed, locked or modified site")
                row = (sampling_probabilities or {}).get(site)
                self.recorded[site] = ConfirmedSequenceEdit(producer, site, before, after, row)

    def apply(self, manager, *, pre_update=False, max_entropy=None):
        """Observe the native materialization boundary without resampling."""
        applied = []
        for key, segment in manager.unique_segments.items():
            for mutation in segment.mutations or ():
                position, before, after, *_ = mutation
                if before == after:
                    continue
                edit = self.recorded.get((manager.primary_names[key], position))
                if edit is None or (edit.before, edit.after) != (before, after):
                    raise ValueError("Cannot materialize an upstream edit without its producing proposal")
                applied.append(edit)
        if pre_update:
            manager.preapply_pending_mutations(
                max_entropy=max_entropy,
                sampling_probabilities={site: edit.sampling_probabilities
                                        for site, edit in self.recorded.items()
                                        if edit.sampling_probabilities is not None},
            )
        else:
            manager.apply_mutations()
        for edit in applied:
            if (pre_update and max_entropy is not None
                    and manager.segments[edit.site[0]].sequence[edit.site[1]] == edit.before):
                continue
            if manager.segments[edit.site[0]].sequence[edit.site[1]] != edit.after:
                raise ValueError("SegmentManager did not materialize the recorded upstream edit")
            self.materialized[edit.site] = edit

    def binding(self, occupied):
        return VisibleSequenceBinding(dict(self.parent_sequences), dict(self.parent_protomers),
                                      dict(self.protomer_sites), self.protected,
                                      tuple(self.materialized.values()), frozenset(occupied))


@contextmanager
def mutation_sequence_view(manager, *, parent_sequences=None, occupied=()):
    """Bind preparation, native computation and decoding to one sequence view.

    Segment objects and queued edits retain their identity. Hidden upstream
    edits remain in the candidate; occupied sites are locked in every occurrence.
    Only same-length parent views have an unambiguous residue mapping.
    """
    from astrolabe.core.runtime_context import resolve_runtime_context
    from astrolabe.core.protomer_config_parser import MutableTypes

    segments = {manager.primary_names[key]: segment for key, segment in manager.unique_segments.items()}
    if parent_sequences is not None and (parent_sequences.keys() != segments.keys() or any(
        len(parent_sequences[name]) != len(segment.sequence) for name, segment in segments.items()
    )):
        raise ValueError("see_previous_mutations=false is unsupported after a Segment layout or length change")
    saved_sequences = {name: segment.sequence for name, segment in segments.items()}
    if parent_sequences is not None and any(segment.pending_sequence is not None for segment in segments.values()):
        raise ValueError("A parent sequence view cannot merge a pending Segment reconstruction")
    saved_queues = {name: segment.mutations for name, segment in segments.items()}
    saved_reconstructions = {name: segment.pending_sequence for name, segment in segments.items()}
    completed = False
    protomers = resolve_runtime_context().design_state.protomers
    saved = []
    protected = set(occupied)
    # A restriction on any occurrence protects the shared Segment site.
    for proto in protomers.values():
        if proto.type not in MutableTypes:
            continue
        mask = proto.mutable_mask
        modified = proto.ptm_dict
        for component, span in zip(proto.components, proto.components_slices, strict=True):
            segment = manager.segments[component]
            canonical = manager.primary_names[id(segment)]
            for position in range(span.start, span.stop):
                if not mask[position] or position in modified:
                    protected.add((canonical, position - span.start))
        saved.append((proto, proto._locked_positions.copy(), {
            key: proto.__dict__[key] for key in ("_mutable_mask", "_homology_seq", "_candidate_homology") if key in proto.__dict__
        }, proto._homology.copy()))
    try:
        if parent_sequences is not None:
            for name, segment in segments.items():
                segment.sequence = parent_sequences[name]
                # Pending edits must not leak through protomer.mutated_sequence.
                segment.mutations = None
        for proto, _, _, _ in saved:
            positions = []
            for component, span in zip(proto.components, proto.components_slices, strict=True):
                canonical = manager.primary_names[id(manager.segments[component])]
                positions.extend(position for position in range(span.start, span.stop)
                                 if (canonical, position - span.start) in protected)
            proto.add_locked_positions(positions)
            proto.__dict__.pop("_homology_seq", None)
        before = {name: segment.mutated_sequence for name, segment in segments.items()}
        locked_before = {(name, position): before[name][position]
                         for name, position in protected}
        yield {name: str(proto.sequence) for name, proto in protomers.items()}
        after = {name: segment.mutated_sequence for name, segment in segments.items()}
        if any(after[name][position] != residue
               for (name, position), residue in locked_before.items()):
            raise ValueError("Mutator changed an occupied, fixed, locked or modified shared Segment site")
        completed = True
    finally:
        for name, segment in segments.items():
            segment.sequence = saved_sequences[name]
            if parent_sequences is not None:
                new_edits = segment.mutations if completed else None
                segment.mutations = list(saved_queues[name] or ())
                for mutation in new_edits or ():
                    segment.add_mutations(mutation)
                if not completed:
                    segment.pending_sequence = saved_reconstructions[name]
        for proto, locks, cached, homology in saved:
            proto._locked_positions = locks
            proto._homology.clear()
            proto._homology.update(homology)
            for key in ("_mutable_mask", "_homology_seq", "_candidate_homology"):
                proto.__dict__.pop(key, None)
            proto.__dict__.update(cached)


@dataclass(frozen=True)
class PlacedResidue:
    """Residue identity in a producer's bound geometry, not a microstate."""

    protomer: str
    chain: str
    position: int
    pdb_number: int
    insertion_code: str
    identity: str


@dataclass(frozen=True)
class StructureProposal:
    producer: str
    assembly: str
    path: Path
    sequences: dict[str, str]
    request_id: str
    placed_residues: tuple[PlacedResidue, ...] = ()

    def matches(self, sequences):
        return all(sequences[name] == sequence for name, sequence in self.sequences.items())

    def payload(self):
        result = {
            "producer": self.producer, "assembly": self.assembly,
            "path": str(self.path), "sequences": self.sequences,
            "request_id": self.request_id, "kind": "proposal_geometry",
        }
        if self.placed_residues:
            result["placed_residues"] = [asdict(site) for site in self.placed_residues]
        return result


@dataclass(frozen=True)
class AtomicSample:
    """One realized native sample; never truncate or split its replacements."""

    segment_sequences: dict[str, str] = field(default_factory=dict)
    structures: dict[str, StructureProposal] = field(default_factory=dict)
    generated: dict[str, Any] = field(default_factory=dict)
    # Ordinary substitutions use the stage site budget; an explicitly
    # bounded native reconstruction replaces a declared variable Segment.
    budget_kind: str = "point_sites"
    handoff: dict[str, Any] = field(default_factory=dict)
    reference_constraints: tuple[tuple[str, str, int], ...] = ()
    native_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AliasProposal:
    alias: str
    budget: int
    samples: tuple[dict[Site, str], ...] = ()
    distributions: dict[Site, np.ndarray] = field(default_factory=dict)
    requests: tuple[dict, ...] = ()
    structures: dict = field(default_factory=dict)
    entropy_cutoff: float | None = None
    committed: dict[Site, str] = field(default_factory=dict)
    native_sampling: dict = field(default_factory=dict)
    atomic_samples: tuple[AtomicSample, ...] = ()
    realization: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RealizedPointPlan:
    """One alias's actual independent edits, before cross-alias arbitration.

    A draw from reduced probabilities is not one of the native joint samples.
    Its native requests and probability definition remain explicit; only a
    selected concrete bank entry has a source_sample_index.
    """

    alias: str
    budget: int
    edits: dict[Site, str]
    probabilities: dict[Site, np.ndarray]
    committed_sites: frozenset[Site]
    requests: tuple[dict, ...]
    definition: dict[str, Any]
    draw_index: int | None
    source_sample_index: int | None

    def payload(self, base):
        return {
            "alias": self.alias, "budget": self.budget,
            "draw_index": self.draw_index, "source_sample_index": self.source_sample_index,
            "requests": self.requests, "definition": self.definition,
            "input_sequences": dict(base.sequences),
            "edits": [
                {"segment": site[0], "position": site[1] + 1,
                 "from": base.before[site], "to": residue,
                 "selection_method": ("committed_argmax" if site in self.committed_sites else
                                      "concrete_sample" if self.source_sample_index is not None else
                                      "sampled_probability_row"),
                 **({"sampling_probs": self.probabilities[site].tolist(),
                     "entropy_nats": float(probability_entropy(self.probabilities[site]))}
                    if site in self.probabilities else {})}
                for site, residue in sorted(self.edits.items())
            ],
        }


@dataclass(frozen=True)
class ProposalRequest:
    mutator: Any
    base: Any
    scores: Any
    runtime: dict
    budget: int
    count: int
    seed: int
    pool: Any
    commit_probability: float | None
    step: int
    draw_index: int
    # Prior bound geometry, separated by alias and physical assembly.
    structures: dict[str, dict[str, StructureProposal]] = field(default_factory=dict)

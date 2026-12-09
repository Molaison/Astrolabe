"""Freeze an observed Selector and pair its physical sites to observed samples."""

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

from astrolabe.evaluators.contract import SampleKey
from astrolabe.evaluators.evidence import InputObservation, SampleLossEvidence
from astrolabe.selectors.preparation import CoordinateSource, read_coordinate_source
from astrolabe.selectors.selection import AtomName, SelectionContext, Site
from astrolabe.selectors.spec import SAMPLE, SelectorSpec, resolve_selector_spec
from astrolabe.selectors.utils import select


def sample_selection_context(state, path, observation, protomers, ligand_atom_ids):
    """Expose the coordinates and dispatch of one original prediction sample."""
    view = SimpleNamespace(names=[state], complex_paths={state: path})
    context = SelectionContext.from_evaluation(view, protomers, input_observation=observation)
    context = replace(
        context, ligand_atom_ids=ligand_atom_ids, require_ligand_atom_ids=True, source=SAMPLE,
    )
    coordinate_chains = {chain.name for chain in context.model(state)}
    dispatched_chains = {chain.name for chain in context.chains}
    if coordinate_chains != dispatched_chains:
        raise ValueError(
            "sample coordinate chains do not match the dispatched physical chain IDs: "
            f"missing {sorted(dispatched_chains - coordinate_chains)!r}, "
            f"unexpected {sorted(coordinate_chains - dispatched_chains)!r}"
        )
    return context


@dataclass(frozen=True, eq=False)
class ReferenceSample:
    """One named prediction, with its dispatched layout and original coordinates."""

    request_id: str
    assembly: str
    sample: SampleKey
    _input: InputObservation = field(repr=False)
    _source: CoordinateSource = field(repr=False)
    _context: SelectionContext = field(repr=False)
    _evidence: SampleLossEvidence = field(repr=False)

    @property
    def coordinate_path(self) -> Path:
        return self._source.path

    @classmethod
    def bind(cls, scores, *, request_id, assembly, sample, coordinates, protomers):
        """Bind to live or rehydrated Core sample evidence on a scores view."""
        evidence = getattr(scores, "sample_loss_evidence", {}).get(assembly)
        if (evidence is None or assembly not in scores.names or evidence.request_id != request_id
                or evidence.prediction.state != assembly or evidence.input.oligomer != assembly):
            raise ValueError("Frozen reference request or assembly does not match Core sample evidence")
        observed = next((item for item in evidence.prediction.samples if item.key == sample), None)
        if observed is None:
            raise ValueError("Frozen reference sample does not match Core sample evidence")
        from astrolabe.evaluators.async_io import wait_for_path

        wait_for_path(coordinates)
        path = Path(coordinates).resolve(strict=True)
        if observed.structure is None or Path(observed.structure).resolve() != path:
            raise ValueError("Frozen reference coordinates do not belong to this sample")
        context = sample_selection_context(assembly, path, evidence.input, protomers,
                                           evidence.ligand_atom_ids.get(sample, {}))
        source = context._coordinate_source(assembly)
        if source.contents is None:
            raise ValueError("Frozen reference requires PDB or mmCIF coordinate contents")
        if context.ligand_atom_ids:
            context.project("complex", context.universe(atoms=True))
        return cls(request_id, assembly, sample, evidence.input, source, context, evidence)

    def _verify_coordinates(self, source=None):
        if source is None:
            from astrolabe.evaluators.async_io import wait_for_path

            wait_for_path(self.coordinate_path)
            # Verify fresh bytes: the stat-keyed cache would miss a same-size,
            # same-mtime_ns swap and accept stale coordinates.
            source = read_coordinate_source(self.coordinate_path, fresh=True)
        if source.path != self.coordinate_path or source.contents != self._source.contents:
            raise ValueError(f"Frozen reference source coordinates changed for {self.assembly!r} {self.sample}")

    def _site_kind(self, site):
        chain = self._context.by_chain.get((site.complex, site.chain))
        if chain is None:
            raise ValueError(f"Unobserved physical chain for {site}")
        atoms = self._context.coordinates.atoms(chain)
        if isinstance(site.position, AtomName):
            if site not in atoms.sites:
                raise ValueError(f"Missing heavy ligand atom coordinates for {site}")
            if site not in self._context.ligand_atom_ids:
                raise ValueError(f"Missing explicit ligand atom identity for {site}")
            return "ligand", str(atoms.elements[atoms.sites.index(site)])
        if type(site.position) is not int or site not in atoms.residue_labels:
            raise ValueError(f"Missing polymer coordinates for {site}")
        return "polymer", chain.polymer_type


@dataclass(frozen=True)
class LigandStates:
    """Declared chemical states for a pair of ligand occurrences."""

    reference: str
    target: str
    compare_heavy_atoms_across_states: bool = False

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.reference, self.target)):
            raise ValueError("Both ligand chemical states must be stated")
        if type(self.compare_heavy_atoms_across_states) is not bool:
            raise ValueError("compare_heavy_atoms_across_states must be boolean")
        if self.reference != self.target and not self.compare_heavy_atoms_across_states:
            raise ValueError("Different ligand states require explicit permission for heavy-atom comparison")


@dataclass(frozen=True)
class FrozenReference:
    sample: ReferenceSample
    spec: SelectorSpec
    sites: frozenset[Site]

    def pair(
        self, target: ReferenceSample, pairs: Iterable[tuple[Site, Site]], *,
        ligand_states: Mapping[tuple[str, str], LigandStates] | None = None,
    ):
        """Map every selected physical site explicitly into one target sample."""
        self.sample._verify_coordinates()
        target._verify_coordinates()
        left, right = set(), set()
        states = {} if ligand_states is None else dict(ligand_states)
        used_states = set()
        correspondences = tuple(pairs)
        for source_site, target_site in correspondences:
            if source_site in left or target_site in right:
                raise ValueError("Frozen reference requires a one-to-one physical site mapping")
            if source_site not in self.sites:
                raise ValueError(f"Mapped source site is outside the frozen selection: {source_site}")
            source_kind = self.sample._site_kind(source_site)
            if target._site_kind(target_site) != source_kind:
                raise ValueError(f"Incompatible physical site kinds: {source_site} and {target_site}")
            if source_kind[0] == "ligand":
                chain_pair = (source_site.chain, target_site.chain)
                if not isinstance(states.get(chain_pair), LigandStates):
                    raise ValueError(f"Missing ligand state declaration for {chain_pair}")
                used_states.add(chain_pair)
            left.add(source_site)
            right.add(target_site)
        if left != self.sites:
            raise ValueError("Missing physical site pairs for the frozen selection")
        if used_states != states.keys():
            raise ValueError("Ligand states must describe the paired ligand occurrences")
        return PairedReference(self, target, correspondences, MappingProxyType(states))


@dataclass(frozen=True)
class PairedReference:
    reference: FrozenReference
    target: ReferenceSample
    pairs: tuple[tuple[Site, Site], ...]
    ligand_states: Mapping[tuple[str, str], LigandStates]

    @property
    def sites(self) -> frozenset[Site]:
        return frozenset(target for _, target in self.pairs)


def freeze_reference(spec, sample: ReferenceSample) -> FrozenReference:
    """Evaluate the public Selector once on the explicitly bound reference."""
    parsed = resolve_selector_spec(spec)
    if parsed.source != SAMPLE:
        raise ValueError("Frozen reference requires a Selector with source: sample")
    sample._verify_coordinates()
    selected = select(spec, sample._context).sites
    if not selected:
        raise ValueError("Frozen reference Selector selected no physical sites")
    for site in selected:
        sample._site_kind(site)
    return FrozenReference(sample, parsed, selected)


_PAIRED_REFERENCES = ContextVar("paired_reference_selections", default=None)


@contextmanager
def use_frozen_references(*selections: PairedReference):
    """Score sample Losses with explicit mappings for every used Selector and sample."""
    if not selections:
        raise ValueError("Frozen reference scoring requires at least one paired selection")
    queries, references = {}, {}
    for selection in selections:
        target = selection.target
        spec = selection.reference.spec
        if references.setdefault(spec, selection.reference) is not selection.reference:
            raise ValueError("Use one frozen reference per Selector throughout the measurement")
        key = spec, target.request_id, target.assembly, target.sample
        if key in queries:
            raise ValueError("Duplicate frozen reference for the same Selector and target sample")
        queries[key] = selection
    token = _PAIRED_REFERENCES.set(queries)
    try:
        yield
    finally:
        _PAIRED_REFERENCES.reset(token)


def frozen_references_active() -> bool:
    return _PAIRED_REFERENCES.get() is not None


def paired_sample_sites(spec, sample, context, evidence):
    queries = _PAIRED_REFERENCES.get()
    if queries is None:
        return None
    assembly = evidence.prediction.state
    key = resolve_selector_spec(spec), evidence.request_id, assembly, sample.key
    selection = queries.get(key)
    if selection is None:
        raise ValueError("Missing frozen reference pairing for this Selector, request, assembly and sample")
    target = selection.target
    if target._input != evidence.input or target._context.ligand_atom_ids != context.ligand_atom_ids:
        raise ValueError("Frozen reference target dispatch or ligand identity changed")
    selection.reference.sample._verify_coordinates()
    target._verify_coordinates(context._coordinate_source(assembly))
    return selection.sites

"""Coordinate snapshots and bounded preparation for proven canonical occurrences."""

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock


_FORMATS = {".pdb": "Pdb", ".ent": "Pdb", ".cif": "Mmcif", ".mmcif": "Mmcif"}


@dataclass
class SelectorState:
    preparation: "CoordinatePreparation" = field(default_factory=lambda: CoordinatePreparation())


class _RecentPreparation:
    """Keep the most recent dependency revision of each slot."""

    def __init__(self, capacity):
        self._capacity = capacity
        self._entries = OrderedDict()
        self._lock = Lock()

    def get(self, slot, dependencies, prepare):
        with self._lock:
            if (entry := self._entries.get(slot)) is not None and entry[0] == dependencies:
                self._entries.move_to_end(slot)
                return entry[1]

        # Prepare outside the lock. A racing miss can do duplicate work, but
        # it cannot change an already-returned revision or bypass comparison.
        value = prepare()
        with self._lock:
            self._entries[slot] = dependencies, value
            self._entries.move_to_end(slot)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
        return value


def coordinate_request_identity(evaluation, assembly):
    """Snapshot comparable metadata, not arrays or live Scores containers.

    Filtered views retain these identities. A Loss request, an evaluator
    invocation and a selected native sample are separate namespaces.
    """
    artifacts = getattr(evaluation, "artifacts", None)
    binding = getattr(evaluation, "loss_input_binding", None)
    evidence = (getattr(evaluation, "sample_loss_evidence", None) or {}).get(assembly)
    return {
        "candidate": getattr(evaluation, "score_reference_candidate_id", None),
        "loss_input": None if binding is None else dict(binding),
        "score_origin": (getattr(evaluation, "origins", None) or {}).get(assembly),
        "structure_origin": (getattr(artifacts, "origins", None) or {}).get(assembly),
        "prediction": (getattr(artifacts, "selected_predictions", None) or {}).get(assembly),
        "sample_request": getattr(evidence, "request_id", None),
        "sources": tuple(source.artifact for source in getattr(artifacts, "sources", ())
                         if source.artifact.assembly == assembly),
        "invocations": tuple(
            (getattr(record, "evaluator_alias", None), getattr(record, "invocation_id", None))
            for record in getattr(evaluation, "evaluation_records", None) or ()
            if record.input.oligomer == assembly
        ),
    }


def canonical_coordinate_slots(evaluation, paths, chains):
    """Use the producer's canonical slots, not paths as cross-request identity."""
    input_types = {"p": "ProteinChain", "r": "RnaChain", "d": "DnaChain", "c": "Ligand", "s": "Ligand"}
    expected = {}
    for chain in chains:
        expected.setdefault(chain.complex, {})[chain.name] = (
            input_types.get(chain.polymer_type), chain.sequence,
        )
    records = getattr(evaluation, "evaluation_records", None) or ()
    candidate_paths = {
        (name, Path(path))
        for group in (getattr(evaluation, "candidate_groups", None) or ())
        for candidate in group.candidate_paths
        for name, path in candidate
    }
    derived_paths = {
        (name, Path(artifact.output_path))
        for name, artifacts in (getattr(evaluation, "derived_structures", None) or {}).items()
        for artifact in artifacts
    }
    slots = {}
    for name, path in paths.items():
        if path is None:
            continue
        path = Path(path)
        if (name, path) in candidate_paths or (name, path) in derived_paths:
            continue
        matching = [
            record for record in records
            if record.input.oligomer == name and record.original_complex_path == path
        ]
        if len(matching) != 1:
            continue
        record = matching[0]
        declared = {chain_id: (kind, sequence) for chain_id, kind, sequence in record.input.chains}
        if (record.backend_alias and len(declared) == len(record.input.chains)
                and declared == expected.get(name)):
            slots[name] = (record.backend_alias, record.execution_stage, name)
    return slots


@dataclass(frozen=True, eq=False)
class CoordinateSource:
    path: Path
    contents: bytes | None
    format_name: str | None


def read_coordinate_source(path, *, fresh=False):
    """Bind a standard-format file without loading a geometry backend.

    The byte snapshot is shared through the process-wide structure cache, so
    parallel loss terms evaluating the same sample read the file once and all
    observe the same content revision. ``fresh=True`` bypasses that stat-keyed
    cache and must be used where the caller verifies a revision (e.g. a frozen
    reference whose file may be swapped with an identical size and mtime).
    """
    from astrolabe.losses.structure_cache import get_or_compute

    path = Path(path)
    format_name = _FORMATS.get(path.suffix.lower())
    if format_name is None:
        # Keep each backend's path-based reader for other formats.
        return CoordinateSource(path, None, None)
    path = path.expanduser().resolve(strict=True)
    if fresh:
        contents = path.read_bytes()
    else:
        contents = get_or_compute(
            path,
            "coordinate_source_bytes",
            lambda resolved: resolved.read_bytes(),
            freeze=False,
        )
    return CoordinateSource(path, contents, format_name)


@dataclass(frozen=True, eq=False)
class _CoordinateSnapshot:
    source: CoordinateSource
    model: object
    _chain_states: dict = field(default_factory=dict, repr=False)

    @property
    def contents(self):
        return self.source.contents

    def chain_state(self, chain):
        if chain.name not in self._chain_states:
            get_state = getattr(chain, "__getstate__", None)
            try:
                state = get_state() if get_state is not None else None
            except (TypeError, NotImplementedError):
                state = None
            self._chain_states.setdefault(chain.name, state)
        return self._chain_states[chain.name]


def _read_snapshot(source, *, cache=None, slot=None):
    from astrolabe.losses.structure_cache import get_or_compute
    from astrolabe.selectors.structure import read_model

    def parse():
        if source.contents is None:
            model = read_model(source.path, contents=None, format_name=source.format_name)
        else:
            # Share the parsed geometry model across independent
            # SelectionContexts. The content hash keeps manually bound
            # snapshots distinct from the current on-disk revision.
            digest = hashlib.sha256(source.contents).hexdigest()
            model = get_or_compute(
                source.path,
                "selector_model",
                lambda resolved: read_model(
                    resolved, contents=source.contents, format_name=source.format_name,
                ),
                extra_key=(source.format_name, digest),
                freeze=False,
            )
        return _CoordinateSnapshot(source, model)

    if cache is None:
        return parse()
    return cache.get((slot, source.format_name), source.contents, parse)


def prepare_coordinate_snapshot(source):
    """Prepare a context-local model of the bound input."""
    return _read_snapshot(source)


class CoordinatePreparation:
    """One owner per runtime; no sample or derived coordinate correspondence."""

    def __init__(self):
        self._files = _RecentPreparation(8)
        self.atoms = _RecentPreparation(48)
        self.trees = _RecentPreparation(96)
        self.distances = _RecentPreparation(128)
        self.sasa = _RecentPreparation(48)

    def snapshot(self, slot, source):
        if slot is None or source.format_name is None:
            return None
        return _read_snapshot(source, cache=self._files, slot=slot)

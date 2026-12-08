"""Request-bound producer references and run-scoped named-file references.

Sources retain author chain/residue identity. A normalized score projection is
materialized once per reference for oligomer consumers, never as prediction
confidence. Reference selection and its gates are consumers of this registry.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Any

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.config.structure_reference_config import StructureReferenceSpec, reference_directory_name
from astrolabe.utils.mmcif_ids import int_id_to_str_id


def resolve_structure_paths(evaluation, reference: str) -> dict[str, Path]:
    """Resolve a singular producer reference within the supplied request only.

    Evaluator records publish their canonical original structure. Derived
    records publish a separate delivery and retain their original source.
    Multiple deliveries require an explicit selection by the caller.
    """
    from astrolabe.config.mutator_config import structure_source_alias

    alias = structure_source_alias(reference)
    names = tuple(evaluation.names or ())
    if not names:
        raise ValueError(f"{reference}: no assemblies are bound to this request")
    paths = {}
    for assembly in names:
        predictions = [
            record for record in evaluation.evaluation_records or ()
            if record.evaluator_alias == alias
            and record.input.oligomer == assembly
        ]
        deliveries = [
            record for record in (evaluation.derived_structures or {}).get(assembly, ())
            if record.operation == alias
        ]
        sources = [
            source for source in evaluation.artifacts.sources
            if source.artifact.producer == alias and source.artifact.assembly == assembly
        ]
        count = len(predictions) + len(deliveries) + len(sources)
        if count != 1:
            raise ValueError(
                f"{reference}: expected exactly one bound structure for {assembly!r}, "
                f"found {count}; bind an unambiguous producer delivery"
            )
        if predictions:
            path = predictions[0].original_complex_path
        elif sources:
            source, = sources
            source.verify()
            path = source.artifact.path
        else:
            record = deliveries[0]
            path = record.output_path
            if record.assembly is not None and record.assembly != assembly:
                raise ValueError(f"{reference}: derived delivery belongs to {record.assembly!r}, not {assembly!r}")
            if record.status is not None:
                record.verify_delivery(assembly, path, input_role="primary")
        if path is None or not Path(path).is_file() or Path(path).stat().st_size == 0:
            raise ValueError(f"{reference}: missing coordinate delivery for {assembly!r}: {path}")
        paths[assembly] = Path(path)
    return paths


def named_structure_path(alias, named_files):
    """Resolve only an explicitly registered alias; never guess a direct path."""
    alias = str(alias)
    if alias.startswith("<") and alias.endswith(">"):
        alias = alias[1:-1]
    if alias not in named_files:
        raise ValueError(f"Unknown named_files structure alias {alias!r}")
    entry = named_files[alias]
    value = getattr(entry, "file_path", entry)
    if not isinstance(value, (str, Path)):
        raise ValueError(f"named_files[{alias!r}] has no file path")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"named_files[{alias!r}]: missing structure {path}")
    return path


def _safe_label(value: str) -> str:
    return reference_directory_name(value)


def _chain_sequence_for_alias(alias: str, chain_id: str) -> str:
    parsed_file = resolve_runtime_context().initializer_state.named_files.get(alias)
    indices, sequence = parsed_file[str(chain_id)]
    if not indices and not sequence:
        raise ValueError(
            f"structure_references reference alias {alias!r} does not contain chain {chain_id!r}."
        )
    return sequence


def _ordered_input_chains(ref: StructureReferenceSpec) -> list[str]:
    expected_counts = Counter(str(ref.oligo))
    mapped_by_proto: dict[str, list[str]] = defaultdict(list)
    for input_chain, mapped_proto in ref.chain_map.items():
        if mapped_proto not in expected_counts:
            raise ValueError(
                "structure_references reference "
                f"{ref.oligo!r} maps input chain {input_chain!r} to protomer "
                f"{mapped_proto!r}, which is not present in the oligo."
            )
        mapped_by_proto[mapped_proto].append(input_chain)

    for proto, expected_count in expected_counts.items():
        got = mapped_by_proto.get(proto, [])
        if len(got) != expected_count:
            raise ValueError(
                "structure_references reference "
                f"{ref.oligo!r} must map exactly {expected_count} input chain(s) "
                f"to protomer {proto!r}; got {got}."
            )

    ordered: list[str] = []
    cursors: dict[str, int] = {}
    for proto in ref.oligo:
        idx = cursors.get(proto, 0)
        ordered.append(mapped_by_proto[proto][idx])
        cursors[proto] = idx + 1
    return ordered


def _write_normalized_reference_structure(
    *,
    source_path: Path,
    input_chains: list[str],
    output_path: Path,
) -> None:
    from Bio.PDB import Model, PDBIO, Structure

    from astrolabe.core.repeat_symmetry import load_structure
    structure = load_structure(source_path)
    normalized = Structure.Structure("structure_references")

    for model in structure:
        new_model = Model.Model(model.id)
        available = {str(chain.id): chain for chain in model}
        for idx, input_chain in enumerate(input_chains):
            chain = available.get(str(input_chain))
            if chain is None:
                raise ValueError(
                    f"structure_references requested chain {input_chain!r}, "
                    f"but it is missing from {source_path}."
                )
            copied = chain.copy()
            copied.id = int_id_to_str_id(idx + 1)
            new_model.add(copied)
        normalized.add(new_model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(normalized)
    io.save(str(output_path))



@dataclass
class NamedStructureReference:
    name: str
    file: str
    chain_map: dict[str, str]
    oligo: str | None = None
    sequence_policy: str = "strict"
    _scores: Any = None
    _source_coordinate: Any = field(default=None, init=False, repr=False)
    _score_coordinate: Any = field(default=None, init=False, repr=False)
    _mutator_path: Path | None = field(default=None, init=False, repr=False)

    @property
    def source_path(self):
        from astrolabe.evaluators.evidence import StructureCoordinate
        path = named_structure_path(
            self.file, resolve_runtime_context().initializer_state.named_files
        )
        if self._source_coordinate is None:
            self._source_coordinate = StructureCoordinate.read(path)
        else:
            self._source_coordinate.verify(path)
        self.validate_sequences()
        return path

    @property
    def mutator_path(self):
        """PDB projection retaining author identities for existing Mutator APIs."""
        source = self.source_path
        if source.suffix.lower() == ".pdb":
            return source
        if self._mutator_path is None:
            from astrolabe.core.repeat_symmetry import load_structure
            from Bio.PDB import PDBIO
            destination = Path(resolve_runtime_context().runtime_resources.out_dir) / "structure_references" / _safe_label(self.name) / "source.pdb"
            destination.parent.mkdir(parents=True, exist_ok=True)
            io = PDBIO()
            io.set_structure(load_structure(source))
            io.save(str(destination))
            self._mutator_path = destination
        return self._mutator_path

    def validate_sequences(self):
        """Apply the same chain/sequence contract for every reference consumer."""
        protomers = resolve_runtime_context().design_state.protomers
        for chain, proto in self.chain_map.items():
            if proto not in protomers:
                raise ValueError(f"structure_references.{self.name}: unknown protomer {proto!r}")
            reference = _chain_sequence_for_alias(self.file, chain)
            current = protomers[proto].sequence
            if len(reference) != len(current) or (self.sequence_policy == "strict" and reference != current):
                detail = f"reference length {len(reference)}, current length {len(current)}"
                action = "Check the reference chain_map and protomer sequence; both policies require equal lengths."
                if len(reference) == len(current):
                    position = next(
                        i for i, pair in enumerate(zip(reference, current), 1) if pair[0] != pair[1]
                    )
                    detail += (
                        f", first difference at position {position}: "
                        f"reference {reference[position - 1]}, current {current[position - 1]}"
                    )
                    action = (
                        "Check the reference chain_map and protomer sequence; "
                        "use sequence_policy=length_only for intentional same-length redesign."
                    )
                raise ValueError(
                    f"structure_references.{self.name}: sequence mismatch for {chain}->{proto} "
                    f"({self.sequence_policy}): {detail}. {action}"
                )

    def scores(self):
        from astrolabe.evaluators.scores import ScoreArtifacts, Scores
        from astrolabe.evaluators.evidence import StructureCoordinate
        source = self.source_path
        if self._scores is not None:
            self._score_coordinate.verify(self._scores.complex_paths[self.oligo])
            return self._scores
        if not self.oligo:
            raise ValueError(f"structure_references.{self.name}.oligo is required by this consumer")
        spec = StructureReferenceSpec(self.oligo, self.file, self.chain_map)
        chains = _ordered_input_chains(spec)
        directory = Path(resolve_runtime_context().runtime_resources.out_dir) / "structure_references" / _safe_label(self.name)
        path = directory / "reference.pdb"
        _write_normalized_reference_structure(source_path=source, input_chains=chains, output_path=path)
        (directory / "manifest.json").write_text(json.dumps({
            "protocol": "astrolabe.structure-reference.v1", "name": self.name,
            "file": self.file, "source_path": str(self.source_path), "oligo": self.oligo,
            "chain_map": self.chain_map, "sequence_policy": self.sequence_policy,
            "normalized_path": str(path), "confidence": "missing; reference is not a prediction",
        }, indent=2) + "\n")
        self._scores = Scores(
            names=[self.oligo],
            artifacts=ScoreArtifacts(structures={self.oligo: path}),
        )
        self._score_coordinate = StructureCoordinate.read(path)
        return self._scores


class _NamedStructurePaths(Mapping):
    """Resolve and validate only the reference a named-file consumer reads."""

    def __init__(self, named_files, references):
        self.named_files = named_files
        self.references = references

    def __iter__(self):
        return iter(dict.fromkeys((*self.named_files, *self.references)))

    def __len__(self):
        return len(self.named_files.keys() | self.references.keys())

    def __getitem__(self, name):
        if name in self.references:
            source = self.references[name].source_path
            if name in self.named_files and named_structure_path(name, self.named_files) != source:
                raise ValueError(f"Ambiguous named file / structure reference {name!r}")
            return source
        if name in self.named_files:
            return named_structure_path(name, self.named_files)
        raise KeyError(name)


class StructureReferences:
    def __init__(self, specs):
        self.references = {name: NamedStructureReference(name=name, **spec) for name, spec in (specs or {}).items()}

    def resolve(self, name):
        try:
            return self.references[name]
        except KeyError as exc:
            raise ValueError(f"Unknown structure reference {name!r}; available: {sorted(self.references)}") from exc

    def named_paths(self, named_files):
        """Expose reference names to named-file consumers without re-registering files."""
        return _NamedStructurePaths(named_files, self.references)

    def scores_for(self, names):
        from astrolabe.evaluators.scores import ScoreArtifacts, Scores
        paths = {}
        for name in names:
            reference = self.resolve(name)
            scores = reference.scores()
            if set(paths).intersection(scores.names):
                raise ValueError("A reference consumer cannot combine competing references for one oligomer")
            paths.update(scores.complex_paths)
        return Scores(names=list(paths), artifacts=ScoreArtifacts(structures=paths))

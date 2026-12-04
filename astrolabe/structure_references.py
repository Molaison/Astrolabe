"""Run-scoped named-file structure references shared by every consumer.

Sources retain author chain/residue identity. A normalized score projection is
materialized once per reference for oligomer consumers, never as prediction
confidence. Reference selection and its gates are consumers of this registry.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Any

from astrolabe.core import global_config
from astrolabe.structure_reference_config import StructureReferenceSpec, reference_directory_name
from astrolabe.utils.mmcif_ids import int_id_to_str_id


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
    parsed_file = global_config.named_files.get(alias)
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
        path = named_structure_path(self.file, global_config.named_files)
        if self._source_coordinate is None:
            self._source_coordinate = StructureCoordinate.read(path)
        else:
            self._source_coordinate.verify(path)
        return path

    @property
    def mutator_path(self):
        """PDB projection retaining author identities for existing Mutator APIs."""
        source = self.source_path
        self.validate_sequences()
        if source.suffix.lower() == ".pdb":
            return source
        if self._mutator_path is None:
            from astrolabe.core.repeat_symmetry import load_structure
            from Bio.PDB import PDBIO
            destination = Path(global_config.out_dir) / "structure_references" / _safe_label(self.name) / "source.pdb"
            destination.parent.mkdir(parents=True, exist_ok=True)
            io = PDBIO()
            io.set_structure(load_structure(source))
            io.save(str(destination))
            self._mutator_path = destination
        return self._mutator_path

    def validate_sequences(self):
        """Apply the same chain/sequence contract for every reference consumer."""
        for chain, proto in self.chain_map.items():
            if proto not in global_config.protomers:
                raise ValueError(f"structure_references.{self.name}: unknown protomer {proto!r}")
            reference = _chain_sequence_for_alias(self.file, chain)
            current = global_config.protomers[proto].sequence
            if len(reference) != len(current) or self.sequence_policy == "strict" and reference != current:
                raise ValueError(f"structure_references.{self.name}: sequence mismatch for {chain}->{proto} ({self.sequence_policy})")

    def scores(self):
        from astrolabe.evaluators.utils import StandardScores
        from astrolabe.evaluators.evidence import StructureCoordinate
        source = self.source_path
        if self._scores is not None:
            self._score_coordinate.verify(self._scores.complex_paths[self.oligo])
            return self._scores
        if not self.oligo:
            raise ValueError(f"structure_references.{self.name}.oligo is required by this consumer")
        spec = StructureReferenceSpec(self.oligo, self.file, self.chain_map)
        chains = _ordered_input_chains(spec)
        self.validate_sequences()
        directory = Path(global_config.out_dir) / "structure_references" / _safe_label(self.name)
        path = directory / "reference.pdb"
        _write_normalized_reference_structure(source_path=source, input_chains=chains, output_path=path)
        (directory / "manifest.json").write_text(json.dumps({
            "protocol": "astrolabe.structure-reference.v1", "name": self.name,
            "file": self.file, "source_path": str(self.source_path), "oligo": self.oligo,
            "chain_map": self.chain_map, "sequence_policy": self.sequence_policy,
            "normalized_path": str(path), "confidence": "missing; reference is not a prediction",
        }, indent=2) + "\n")
        self._scores = StandardScores(names=[self.oligo], plddt={}, complex_paths={self.oligo: path})
        self._score_coordinate = StructureCoordinate.read(path)
        return self._scores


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
        paths = {alias: named_structure_path(alias, named_files) for alias in named_files}
        for name, reference in self.references.items():
            source = reference.source_path
            if name in paths and paths[name] != source:
                raise ValueError(f"Ambiguous named file / structure reference {name!r}")
            paths[name] = source
        return paths

    def scores_for(self, names):
        from astrolabe.evaluators.utils import StandardScores
        paths = {}
        for name in names:
            reference = self.resolve(name)
            scores = reference.scores()
            if set(paths).intersection(scores.names):
                raise ValueError("A reference consumer cannot combine competing references for one oligomer")
            paths.update(scores.complex_paths)
        return StandardScores(names=list(paths), plddt={}, complex_paths=paths)

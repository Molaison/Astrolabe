"""Coordinate, occurrence and lineage contract for fixed archive compositions."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from astrolabe.design.reference_codecs import LegacyFileBytesCodec
from astrolabe.design.store import DataclassCodec, JSONCodec
from astrolabe.design.types import Artifact, Blob, Candidate, DataStore, Dependency, System, key_for, manifest

BYTES = LegacyFileBytesCodec()
JSON = JSONCodec()
RESIDUE_AXIS = "mapped-residue"
CANONICAL_PROTEIN = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class CoordinateContext:
    data: DataStore
    system: System
    initial: Candidate
    source: Blob
    assembly: str


@dataclass(frozen=True)
class ProcessedCoordinates:
    coordinates: Blob
    report: Blob


PROCESSED_COORDINATES = DataclassCodec(ProcessedCoordinates, "astrolabe.processed-coordinates/v1")


def coordinate_bytes(data, artifact):
    reference = artifact.content
    if reference.codec == PROCESSED_COORDINATES.identity:
        reference = data.get(reference, PROCESSED_COORDINATES).coordinates
    return data.get(reference, BYTES)


def read_structure(contents):
    import gemmi

    structure = gemmi.read_structure_string(contents, merge_chain_parts=True)
    if len(structure) != 1:
        raise ValueError("Fixed archive requires exactly one coordinate model")
    return structure


def capture_source(path, data):
    contents = Path(path).expanduser().read_bytes()
    return data.put(contents, BYTES), read_structure(contents)


def coordinates(data, artifact):
    structure = read_structure(coordinate_bytes(data, artifact))
    expected = {occurrence.chain: data.get(occurrence.index_map, JSON)
                for occurrence in artifact.occurrences}
    actual = {name: {"residues": [label for label, _ in residues], "fixed_tokens": [token for _, token in residues]}
              for name, residues in residue_map(structure).items()}
    if len(expected) != len(artifact.occurrences) or expected != actual:
        raise ValueError("Coordinate artifact has a different fixed sequence or physical residue map")
    return structure


def residue_map(structure):
    import gemmi

    result = {}
    for chain in structure[0]:
        if not chain.name or chain.name in result or not len(chain):
            raise ValueError("Fixed archive requires unique nonempty physical chains")
        rows = []
        for residue in chain:
            definition = gemmi.find_tabulated_residue(residue.name)
            if not definition.is_amino_acid() or definition.one_letter_code not in CANONICAL_PROTEIN:
                raise ValueError(f"Fixed archive requires canonical protein residues: {chain.name}/{residue.seqid}")
            alpha = [atom for atom in residue if atom.name == "CA"]
            if len(alpha) != 1 or not all(isfinite(value) for value in (alpha[0].pos.x, alpha[0].pos.y, alpha[0].pos.z)):
                raise ValueError(f"Expected one finite CA for {chain.name}/{residue.seqid}")
            rows.append(([residue.seqid.num, residue.seqid.icode.strip()], definition.one_letter_code))
        if len({tuple(label) for label, _ in rows}) != len(rows):
            raise ValueError(f"Duplicate physical residue labels in chain {chain.name}")
        result[chain.name] = rows
    if not result:
        raise ValueError("No protein chains in fixed archive")
    return result


def artifact_for(*, candidate, occurrences, sample, content, parents=(), dependencies=()):
    inputs = manifest(tuple(dependencies) + (Dependency("coordinates", content.identity),))
    identity = key_for(("typed-coordinate-artifact/v1", candidate, occurrences, sample, content, parents, inputs))
    return Artifact(identity, candidate, occurrences, sample, content, tuple(parents), inputs)


def translated(data, source, offset, producer):
    import gemmi

    structure = coordinates(data, source)
    if len(offset) != 3 or not all(isfinite(value) for value in offset):
        raise ValueError("Coordinate translation requires three finite offsets")
    delta = gemmi.Position(*offset)
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                atom.pos = atom.pos + delta
    content = data.put(structure.make_mmcif_document().as_string().encode(), BYTES)
    return artifact_for(candidate=source.candidate, occurrences=source.occurrences,
                        sample=source.sample, content=content, parents=(source.identity,),
                        dependencies=(Dependency("processor", producer),))


def alpha_positions(data, artifact):
    structure = coordinates(data, artifact)
    chains = {chain.name: chain for chain in structure[0]}
    return {(occurrence.chain, index): (atom.pos.x, atom.pos.y, atom.pos.z)
            for occurrence in artifact.occurrences
            for index, residue in enumerate(chains[occurrence.chain], 1)
            for atom in residue if atom.name == "CA"}


def object_schema(properties, *required):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def enum_schema(*values):
    return {"enum": list(values)}

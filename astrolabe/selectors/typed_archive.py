"""Project occurrence-aware Selector results onto a named coordinate artifact."""
from astrolabe.design.operations import operation
from astrolabe.design.store import ArrayCodec
from astrolabe.design.types import SelectRequest, Selection, Subject
from astrolabe.structure_processors.typed_coordinates import (
    BYTES, JSON, RESIDUE_AXIS, coordinates, object_schema, residue_map,
)

import numpy as np

from .registry import SelectorRegistry
from .selection import Chain, SegmentSpan, SelectionContext
from .utils import extract_variables, select


def physical_positions(*, alias, options, context):
    def select_positions(request):
        guidance, = request.evidence
        artifact, = guidance.evidence.artifacts
        if (request.system != context.system or guidance.working_candidate != request.candidate.identity
                or artifact.candidate != request.candidate.identity
                or artifact.occurrences != request.system.occurrences):
            raise ValueError("Selector received coordinates outside its candidate and layout")
        residues = residue_map(coordinates(context.data, artifact))
        chains = tuple(Chain(context.assembly, occurrence.chain, occurrence.variable,
                             "".join(token for _, token in residues[occurrence.chain]),
                             (SegmentSpan(occurrence.variable, 1, len(residues[occurrence.chain])),))
                       for occurrence in artifact.occurrences)
        observed = SelectionContext(chains)
        selection = select({"expression": expression, "identity": identity}, observed, ligand_atoms=False)
        masks = selection.by_chain(observed)
        labels = [f"{chain.name}:{index}" for chain in chains for index in range(1, len(chain.sequence) + 1)]
        mask = np.concatenate([masks[chain.key] for chain in chains])
        subject = Subject(artifact.candidate, context.assembly, context.assembly,
                          tuple(item.identity for item in artifact.occurrences), artifact.identity, artifact.sample)
        return Selection(subject, RESIDUE_AXIS, context.data.put({"labels": labels}, JSON),
                         context.data.put(mask, ArrayCodec()))

    adapter = operation(alias, SelectRequest, Selection, select_positions, version="1", options=options,
        schema=object_schema({"expression": {"type": "string", "minLength": 1},
                              "identity": {"enum": ["complex", "chain", "segment"]}}, "expression", "identity"),
        reference_codecs=(BYTES,))
    expression, identity = options["expression"], options["identity"]
    unsupported = extract_variables(expression) - {"positions", "sequence", "segment"}
    if unsupported:
        raise ValueError(f"Archive Selector requires positional leaves, got {sorted(unsupported)}")
    return adapter


SelectorRegistry.register_operation("physical_positions", physical_positions)

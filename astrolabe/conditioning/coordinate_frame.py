"""Bind a coordinate-frame anchor to a physical occurrence and working candidate."""
from dataclasses import dataclass

from astrolabe.design.operations import OperationOwner, operation
from astrolabe.design.types import Artifact, Candidate, Capability, Conditioning, Dependency, key_for, manifest
from astrolabe.structure_processors.typed_coordinates import BYTES, JSON, alpha_positions, object_schema

FRAME = Capability("astrolabe.archive", "coordinate_frame", "1")


class ConditioningRegistry(OperationOwner):
    """Configuration-selected conditioning operations."""


@dataclass(frozen=True)
class CoordinateFrameRequest:
    candidate: Candidate
    artifact: Artifact


def coordinate_frame(*, alias, options, context):
    def bind(request):
        artifact = request.artifact
        if (artifact.candidate != request.candidate.identity or request.candidate.system != context.system.identity
                or artifact.occurrences != context.system.occurrences):
            raise ValueError("Frame anchor belongs to another candidate or physical layout")
        positions = alpha_positions(context.data, artifact)
        xyz = positions[chain, position]
        intent = context.data.put({"chain": chain, "position": position}, JSON)
        effective = context.data.put({"xyz": list(xyz), "candidate": artifact.candidate.digest,
                                      "artifact": artifact.identity.digest}, JSON)
        inputs = manifest((Dependency("frame-artifact", artifact.identity),
                           Dependency("frame-content", artifact.content.identity)))
        return Conditioning(key_for((owner, intent, effective, inputs)), owner, intent,
                            FRAME.name, effective, (), inputs)

    adapter = operation(alias, CoordinateFrameRequest, Conditioning, bind, version="1", options=options,
        schema=object_schema({"chain": {"type": "string", "minLength": 1},
                              "position": {"type": "integer", "minimum": 1}}, "chain", "position"),
        capabilities=(FRAME,), reference_codecs=(BYTES,))
    chain, position = options["chain"], options["position"]
    layout = {item.chain: context.data.get(item.index_map, JSON)["residues"] for item in context.system.occurrences}
    if chain not in layout or position > len(layout[chain]):
        raise ValueError("Configured frame anchor is outside the archived physical residue map")
    owner = adapter.descriptor.identity
    return adapter


ConditioningRegistry.register_operation("coordinate_frame", coordinate_frame)

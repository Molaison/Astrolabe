"""Pack mapped coordinates and retain a coordinate-only proposal with lineage."""
from astrolabe.design.operations import OperationOwner, operation
from astrolabe.design.store import ArrayCodec
from astrolabe.design.types import PackRequest, PackedStates, Proposal, Proposals, ProposeRequest, key_for
from astrolabe.structure_processors.typed_coordinates import BYTES, JSON, RESIDUE_AXIS, alpha_positions

from .registry import MutatorRegistry


class PackingRegistry(OperationOwner):
    """Operations that bind physical selections to inputs consumed by proposers."""


def mapped_coordinates(*, alias, options, context):
    def pack(request):
        artifact, = request.artifacts
        selection, = request.selections
        subject = selection.subject
        if (subject.artifact != artifact.identity or subject.candidate != artifact.candidate
                or subject.sample != artifact.sample or subject.assembly != context.assembly
                or subject.occurrences != tuple(item.identity for item in artifact.occurrences)
                or selection.axis_name != RESIDUE_AXIS):
            raise ValueError("Packing selection belongs to another artifact, candidate, assembly or sample")
        if request.state_weights != (1.0,) or context.data.get(request.ties, JSON) != []:
            raise ValueError("mapped_coordinates supports one weight-1 state and no ties")
        xyz = alpha_positions(context.data, artifact)
        labels = context.data.get(selection.index_map, JSON)["labels"]
        mapped = {f"{chain}:{index}": position for (chain, index), position in xyz.items()}
        if labels != list(mapped):
            raise ValueError("Packing position order differs from the physical coordinate mapping")
        mask = context.data.get(selection.mask, ArrayCodec())
        if mask.dtype.kind != "b" or mask.shape != (len(labels),) or not mask.any():
            raise ValueError("Packing needs a nonempty boolean selection on the physical axis")
        records = [{"site": site, "xyz": list(mapped[site])} for site, enabled in zip(labels, mask, strict=True) if enabled]
        mapping = context.data.put({"artifact": artifact.identity.digest, "selected": records}, JSON)
        return PackedStates(artifact, mapping, request.ties, request.state_weights)

    return operation(alias, PackRequest, PackedStates, pack, version="1", options=options, reference_codecs=(BYTES,))


def retain_packed_geometry(*, alias, options, context):
    def propose(request):
        if (request.system != context.system or request.working != context.initial
                or request.packed is None or context.data.get(request.sampling.options, JSON) != {}):
            raise ValueError("Coordinate-only proposal requires a fixed candidate and packed geometry")
        packed = request.packed
        selected, = request.selection
        mapping = context.data.get(packed.mapping, JSON)
        if (mapping["artifact"] != packed.artifact.identity.digest or not mapping["selected"]
                or selected.subject.artifact != packed.artifact.identity
                or packed.artifact.candidate != request.working.identity
                or not any(packed.artifact in use.evidence.artifacts for use in request.evidence)):
            raise ValueError("Packed proposal coordinates differ from the selected working evidence")
        parents = tuple(candidate.identity for candidate in request.parents)
        evidence = tuple(use.evidence.identity for use in request.evidence)
        proposal = Proposal(key_for((producer, parents, request.working.identity, evidence, packed,
                                     request.sample, request.sampling)), parents, request.working.identity,
                            request.working, evidence, request.sampling.identity, (packed.artifact,))
        return Proposals((proposal,))

    adapter = operation(alias, ProposeRequest, Proposals, propose, version="1", options=options,
                        reference_codecs=(BYTES,))
    producer = adapter.descriptor.identity
    return adapter


PackingRegistry.register_operation("mapped_coordinates", mapped_coordinates)
MutatorRegistry.register_operation("retain_packed_geometry", retain_packed_geometry)

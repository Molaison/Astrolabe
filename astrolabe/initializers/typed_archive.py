"""Initialize a typed fixed-protein system from an existing coordinate archive."""
from astrolabe.design.operations import operation
from astrolabe.design.types import (
    Assignment, Dependency, EditSpace, Evidence, Initialized, InitializeRequest,
    SegmentPlacement, SequenceEntity, key_for, make_candidate, make_system,
)
from astrolabe.structure_processors.typed_coordinates import (
    BYTES, JSON, CoordinateContext, artifact_for, capture_source, residue_map,
)

from .registry import InitializerRegistry


def archive_context(data, source, assembly, chain_variables):
    content, structure = capture_source(source, data)
    residues_by_chain = residue_map(structure)
    if set(chain_variables) != set(residues_by_chain):
        raise ValueError("system.chain_variables must name each archived physical chain exactly once")
    values = {}
    occurrences = []
    for chain, residues in sorted(residues_by_chain.items()):
        variable = chain_variables[chain]
        polymer = SequenceEntity("protein", tuple(token for _, token in residues), ())
        if values.setdefault(variable, polymer) != polymer:
            raise ValueError(f"Archive chains sharing {variable!r} have different sequences")
        mapping = data.put({"residues": [label for label, _ in residues], "fixed_tokens": list(polymer.tokens)}, JSON)
        occurrences.append(SegmentPlacement(key_for((assembly, chain, variable, mapping)),
                                      assembly, assembly, chain, variable, variable, mapping))
    system = make_system(tuple(values), tuple(occurrences), data.put({"bonds": []}, JSON), tuple(
        EditSpace(name, tuple(range(len(polymer.tokens))), (), None) for name, polymer in values.items()))
    initial = make_candidate(system, tuple(Assignment(name, value) for name, value in values.items()))
    return CoordinateContext(data, system, initial, content, assembly)


def structure_archive(*, alias, options, context):
    def initialize(request):
        if request.system != context.system:
            raise ValueError("Initialization request refers to a different archive layout")
        artifact = artifact_for(candidate=context.initial.identity, occurrences=context.system.occurrences,
                                sample=request.sample, content=context.source,
                                dependencies=(Dependency("archive", context.source.identity),))
        evidence = Evidence(key_for(("archive-initialized/v1", artifact.identity)),
                            artifact.candidate, (artifact,), (), artifact.inputs)
        return Initialized(context.initial, evidence)

    return operation(alias, InitializeRequest, Initialized, initialize, version="1",
                     options=options, model_identity=context.source.identity, reference_codecs=(BYTES,))


InitializerRegistry.register_operation("structure_archive", structure_archive)

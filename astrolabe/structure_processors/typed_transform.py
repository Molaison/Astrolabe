"""Typed coordinate transforms and artifact-bank selection."""
from astrolabe.design.operations import OperationOwner, operation
from astrolabe.design.types import Artifact, ArtifactBank, ChooseArtifactRequest, TransformRequest, key_for

from .base import StructureProcessorRegistry
from .typed_coordinates import BYTES, object_schema, translated


class ArtifactSelectionRegistry(OperationOwner):
    """Selection from an ordered coordinate artifact bank."""


def translate_bank(*, alias, options, context):
    def transform(request):
        artifacts = tuple(translated(context.data, request.artifact, offset, producer) for offset in offsets)
        return ArtifactBank(artifacts)

    adapter = operation(alias, TransformRequest, ArtifactBank, transform, version="1", options=options,
        schema=object_schema({"offsets": {"type": "array", "minItems": 1, "uniqueItems": True,
            "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}}}, "offsets"),
        reference_codecs=(BYTES,))
    offsets = tuple(tuple(offset) for offset in options["offsets"])
    producer = adapter.descriptor.identity
    adapter.artifact_count = len(offsets)
    return adapter


def indexed(*, alias, options, context):
    def choose(request):
        if type(request.index) is not int or not 0 <= request.index < len(request.bank.artifacts):
            raise ValueError("Configured artifact index is outside the returned bank")
        return request.bank.artifacts[request.index]

    return operation(alias, ChooseArtifactRequest, Artifact, choose, version="1", options=options)


StructureProcessorRegistry.register_operation("translate_bank", translate_bank)
ArtifactSelectionRegistry.register_operation("indexed", indexed)

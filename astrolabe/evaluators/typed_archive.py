"""Replay existing coordinates through PredictRequest with explicit frame support."""
from astrolabe.conditioning.coordinate_frame import FRAME
from astrolabe.design.operations import operation
from astrolabe.design.types import Dependency, Evidence, Key, PredictRequest, key_for
from astrolabe.structure_processors.typed_coordinates import (
    BYTES, JSON, alpha_positions, artifact_for, object_schema, translated,
)

from .registry import EvaluatorRegistry


def coordinate_replay(*, alias, options, context):
    def predict(request):
        if (request.system != context.system or request.candidate != context.initial
                or request.assemblies != (context.assembly,)):
            raise ValueError("Coordinate replay requires the archive's fixed candidate and assembly")
        sample, = request.samples
        dependencies = (*request.sources, Dependency("archive", context.source.identity),
                        Dependency("evaluator", producer))
        artifact = artifact_for(candidate=request.candidate.identity, occurrences=request.system.occurrences,
                                sample=sample, content=context.source, dependencies=dependencies)
        if request.conditioning:
            condition, = request.conditioning
            if condition.mechanism != FRAME.name:
                raise ValueError(f"Unknown coordinate replay conditioning {condition.mechanism!r}")
            if supports_frame:
                intent = context.data.get(condition.intent, JSON)
                effective = context.data.get(condition.effective_parameters, JSON)
                source = alpha_positions(context.data, artifact)[intent["chain"], intent["position"]]
                if effective["candidate"] != request.candidate.identity.digest:
                    raise ValueError("Frame was bound to another working candidate")
                frame = Key(effective["artifact"])
                if Dependency("frame-artifact", frame) not in condition.inputs.dependencies:
                    raise ValueError("Frame artifact differs from the conditioning input")
                offset = tuple(target - origin for origin, target in zip(source, effective["xyz"], strict=True))
                fitted = translated(context.data, artifact, offset, producer)
                dependencies += (Dependency("conditioning:coordinate_frame", condition.identity),)
                artifact = artifact_for(candidate=artifact.candidate, occurrences=artifact.occurrences,
                                        sample=sample, content=fitted.content, parents=(artifact.identity, frame),
                                        dependencies=dependencies)
            else:
                dependencies += (Dependency("conditioning-skipped:unsupported-coordinate_frame", condition.identity),)
                artifact = artifact_for(candidate=artifact.candidate, occurrences=artifact.occurrences,
                                        sample=sample, content=artifact.content, dependencies=dependencies)
        return Evidence(key_for(("coordinate-replay/v1", artifact.identity)), artifact.candidate,
                        (artifact,), (), artifact.inputs)

    supports_frame = options.get("coordinate_frame", False) is True
    adapter = operation(alias, PredictRequest, Evidence, predict, version="1", options=options,
        schema=object_schema({"coordinate_frame": {"type": "boolean"}}),
        capabilities=(FRAME,) if supports_frame else (), model_identity=context.source.identity,
        paid_boundary="evaluation", terminal_errors=(ValueError,), reference_codecs=(BYTES,))
    producer = adapter.descriptor.identity
    return adapter


EvaluatorRegistry.register_operation("coordinate_replay", coordinate_replay)

"""Scalar measurements and assessment of archived C-alpha geometry."""
from math import isfinite, sqrt

import numpy as np

from astrolabe.structure_processors.typed_coordinates import BYTES, alpha_positions, enum_schema, object_schema

from .measurements import MeasurementOperationRegistry
from .operations import OperationOwner, operation
from .store import ArrayCodec
from .types import AssessRequest, Assessment, Dependency, MeasureRequest, Measurement, Subject, key_for, manifest


class ObjectiveRegistry(OperationOwner):
    """Objectives consuming named measurements published for the current evidence."""


def coordinate_geometry(*, alias, options, context):
    def measure(request):
        use, = request.evidence
        artifact, = use.evidence.artifacts
        if use.relation != "current" or artifact.candidate != request.candidate.identity or request.selections:
            raise ValueError("Geometry measurement requires the complete current coordinate artifact")
        xyz = np.asarray(list(alpha_positions(context.data, artifact).values()))
        center = xyz.mean(axis=0)
        if metric == "centroid_distance":
            value = float(np.linalg.norm(center))
        else:
            value = sqrt(float(np.square(xyz - center).sum(axis=1).mean()))
        subject = Subject(artifact.candidate, context.assembly, context.assembly,
                          tuple(item.identity for item in artifact.occurrences), artifact.identity, artifact.sample)
        values = context.data.put(np.asarray(value), ArrayCodec())
        inputs = manifest((Dependency("artifact", artifact.identity), Dependency("metric", definition)))
        return Measurement(key_for((producer, definition, subject, values)), metric, definition, "angstrom",
                           producer, (subject,), (), values, "present", None, inputs)

    adapter = operation(alias, MeasureRequest, Measurement, measure, version="1", options=options,
        schema=object_schema({"metric": enum_schema("centroid_distance", "radius_of_gyration")}, "metric"),
        reference_codecs=(BYTES,))
    metric = options["metric"]
    definition = key_for(("archive-ca-geometry/v1", metric))
    producer = adapter.descriptor.identity
    return adapter


def scalar(*, alias, options, context):
    def assess(request):
        matches = tuple(item for item in request.evidence.measurements if item.quantity == quantity)
        metric, = matches
        if metric.axes or metric.missing != "present" or request.evidence.evaluated_candidate != request.candidate.identity:
            raise ValueError("Assessment requires a present scalar measurement of the current candidate")
        value = float(context.data.get(metric.values, ArrayCodec()))
        if not isfinite(value):
            raise ValueError("Assessment requires a finite scalar measurement")
        inputs = manifest((Dependency("measurement", metric.identity),
                           Dependency("history", request.history.revision)))
        return Assessment(request.evidence.identity, request.objective_revision, request.history.revision,
                          (value,), (), inputs)

    adapter = operation(alias, AssessRequest, Assessment, assess, version="1", options=options,
                        schema=object_schema({"quantity": {"type": "string", "minLength": 1}}, "quantity"))
    quantity = options["quantity"]
    return adapter


MeasurementOperationRegistry.register_operation("coordinate_geometry", coordinate_geometry)
ObjectiveRegistry.register_operation("scalar", scalar)

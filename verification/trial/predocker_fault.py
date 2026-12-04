"""Run the real CLI with scoped Predocker receipt and failure probes."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import runpy
import sys

from astrolabe.structure_processors.base import StructureProcessor

fault = os.environ.get("ASTROLABE_PREDOCKER_FAULT", "bypass")
capture = Path(os.environ["ASTROLABE_PREDOCKER_CAPTURE"])
captured = []
producer_checks = []
transform = StructureProcessor.transform_scores
describe_delivery = StructureProcessor._describe_delivery


def save(records):
    captured.extend(asdict(record) for record in records)
    for record in records:
        if record.status not in {"success", "skipped", "fallback"}:
            continue
        record.verify_delivery(record.assembly, record.output_path, input_role=record.input_role)
        record.input_coordinate.verify(record.source_path)
        for reference in record.references:
            reference.verify(reference.path)
        producer_checks.append({"assembly": record.assembly, "input_role": record.input_role,
                                "operation": record.operation, "status": record.status,
                                "verified_at_dispatch": True})
    capture.write_text(json.dumps({"records": captured, "producer_checks": producer_checks},
                                  indent=2, default=str) + "\n")


def intercept(self, scores, *, input_role="primary"):
    try:
        delivered = transform(self, scores, input_role=input_role)
    except BaseException as error:
        save(getattr(error, "predocker_records", ()))
        raise
    records = tuple(
        record for rows in (delivered.derived_structures or {}).values() for record in rows
        if record.operation == self._event_alias() and record.input_role == input_role
    )
    save(records)
    if fault == "reference-change":
        references = [reference for record in records for reference in record.references]
        if not references:
            raise RuntimeError("alignment produced no bound reference coordinate")
        with references[0].path.open("a", encoding="utf-8") as handle:
            handle.write("REMARK mutated after Predocker execution\n")
    if fault in {"assembly-change", "role-change"}:
        records_by_assembly = delivered.derived_structures
        rows = records_by_assembly["AB"]
        current = rows[-1]
        records_by_assembly["AB"] = (*rows[:-1], replace(
            current,
            assembly="AC" if fault == "assembly-change" else current.assembly,
            input_role="supplemental" if fault == "role-change" else current.input_role,
        ))
    return delivered


def bypass(self, scores, *, input_role="primary"):
    delivered = intercept(self, scores, input_role=input_role)
    # Keep the genuine delivered record and substitute the unprocessed path.
    # The Mutator preparation boundary must reject this before daemon dispatch.
    delivered.complex_paths = dict(scores.complex_paths)
    return delivered


def injected_delivery(self, output):
    delivered = describe_delivery(self, output)
    if self._event_alias() != "Prepare":
        return delivered
    if fault == "error":
        raise RuntimeError("Predocker delivery error probe")
    if fault == "unknown":
        from astrolabe.design.runtime import OutcomeUnknown

        raise OutcomeUnknown("predocker-delivery-probe")
    return delivered


def missing_rpxdock(self, input_file):
    from astrolabe.structure_processors.wrappers.rpxdock import RpxDockDependencyError

    raise RpxDockDependencyError("verification injected an unavailable RPXDock dependency")


if __name__ == "__main__":
    if fault not in {"bypass", "none", "error", "unknown", "fallback",
                     "reference-change", "assembly-change", "role-change"}:
        raise ValueError(f"unsupported Predocker fault probe {fault!r}")
    if fault in {"error", "unknown"}:
        StructureProcessor._describe_delivery = injected_delivery
    if fault == "fallback":
        from astrolabe.structure_processors.symmetry import SymmetryRescueProcessor

        SymmetryRescueProcessor._run_rpxdock_projection = missing_rpxdock
    StructureProcessor.transform_scores = bypass if fault == "bypass" else intercept
    sys.argv = ["astrolabe", *sys.argv[1:]]
    runpy.run_module("astrolabe", run_name="__main__")

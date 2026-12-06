"""The Predocker boundary between a processor's path and a consumable result."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import tempfile

from astrolabe.design.io import atomic_json
from astrolabe.evaluators.evidence import (
    ConsumablePredockerStatus, DerivedStructure, StructureCoordinate,
)


@dataclass(frozen=True)
class StructureDelivery:
    path: Path
    status: ConsumablePredockerStatus = "success"
    detail: str | None = None
    native_receipt: Path | None = None


@dataclass(frozen=True)
class PredockerResult:
    records: tuple[DerivedStructure, ...]

    def verified_paths(self, *, input_role: str) -> dict[str, Path]:
        paths = {}
        for record in self.records:
            if record.assembly is None or record.output_path is None:
                raise ValueError(f"{record.operation}: incomplete structure delivery")
            record.verify_delivery(record.assembly, record.output_path, input_role=input_role)
            paths[record.assembly] = record.output_path
        return paths


class PredockerInvocation:
    """One alias, one input role, and its assembly-local deliveries."""

    def __init__(self, paths, *, alias, input_role, output_dir):
        self.paths = {assembly: Path(path) for assembly, path in paths.items()}
        self.alias = alias
        self.input_role = input_role
        self.output_dir = output_dir
        self.records = {}
        self.current = None

    def _record(self, assembly):
        return DerivedStructure(
            self.paths[assembly], None, self.alias,
            assembly=assembly, input_role=self.input_role,
        )

    def reference(self, path) -> StructureCoordinate:
        return StructureCoordinate.read(path)

    def bind_references(self, references):
        self.current = replace(self.current, references=tuple(references))

    def apply(self, assembly, execute, *, references=(), published=None):
        self.current = self._record(assembly)
        source = StructureCoordinate.read(self.current.source_path)
        self.current = replace(self.current, input_coordinate=source, references=tuple(references))
        delivered = execute()
        if delivered.status not in {"success", "skipped", "fallback"}:
            raise ValueError(f"{self.alias}/{assembly}: non-consumable delivery status {delivered.status!r}")
        source.verify(self.current.source_path)
        active_references = () if delivered.detail == "condition_false" else self.current.references
        for reference in active_references:
            reference.verify(reference.path)
        path = Path(delivered.path)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{self.alias}/{assembly}: unusable coordinate {path}")
        coordinate = StructureCoordinate.read(path)
        previous = (published or {}).get(coordinate.path)
        if coordinate.path != source.path and previous is not None and previous != coordinate:
            raise ValueError(f"{self.alias}/{assembly}: cached derived coordinate changed: {path}")
        record = replace(
            self.current, output_path=path, output_coordinate=coordinate,
            status=delivered.status, references=active_references,
            native_receipt=delivered.native_receipt,
        )
        self.records[assembly] = record
        self.current = None
        return record

    def skip(self, assembly, reason):
        self.apply(assembly, lambda: StructureDelivery(self.paths[assembly], "skipped", reason))

    def publish(self, error=None) -> PredockerResult:
        if error is not None:
            from astrolabe.design.runtime import outcome_is_unknown

            status = "unknown" if outcome_is_unknown(error) else "error"
            pending = (self.current,) if self.current is not None else tuple(
                self._record(assembly) for assembly in self.paths if assembly not in self.records
            )
            for record in pending:
                self.records[record.assembly] = replace(
                    record, status=status,
                    native_receipt=getattr(error, "predocker_native_receipt", None),
                )
        directory = Path(tempfile.mkdtemp(prefix="delivery-", dir=self.output_dir))
        path = directory / "receipt.json"
        records = tuple(replace(self.records[assembly], receipt=path)
                        for assembly in self.paths if assembly in self.records)
        atomic_json(path, json.loads(json.dumps({
            "records": [asdict(record) for record in records],
        }, default=str)))
        return PredockerResult(records)


def verify_score_structure_inputs(scores, *, input_role):
    """A bound current delivery is authoritative; old path-only scores still work."""
    for source in scores.artifacts.sources:
        if source.chemistry is not None:
            source.verify()
            if scores.artifacts.structures.get(source.artifact.assembly) != source.artifact.path:
                raise ValueError("Declared covalent source delivery changed without rebinding")
    for assembly, records in (scores.derived_structures or {}).items():
        if not records or getattr(records[-1], "status", None) is None:
            continue
        path = (scores.complex_paths or {}).get(assembly)
        if path is None:
            raise ValueError(f"{assembly}: missing derived coordinate for {input_role!r}")
        records[-1].verify_delivery(assembly, path, input_role=input_role)

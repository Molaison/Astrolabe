#!/usr/bin/env python3
"""Exercise historical Predocker evidence through the native score artifact codec.

This operates on a real delivery receipt and uses DataStore's actual envelope,
field, and restore codecs; it is a compatibility replay, not a unit/hash test.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from astrolabe.design.native_scores import (
    NATIVE_SCORES_ENVELOPE_CODEC,
    NATIVE_SCORES_FIELD_CODEC,
    restore_scores,
    snapshot_scores,
)
from astrolabe.design.store import DataStore
from astrolabe.evaluators.evidence import DerivedStructure, StructureCoordinate
from astrolabe.evaluators.scores import Scores


def _artifact_value(envelope, data):
    row = next(row for row in envelope.fields if row.name == "derived_structures")
    return row, data.get(row.value, NATIVE_SCORES_FIELD_CODEC)


def _record(value):
    return value["$dict"][0][1]["$tuple"][0]["$evaluator_evidence"]


def _replace_value(envelope, row, value, data):
    replacement = replace(row, value=data.put(value, NATIVE_SCORES_FIELD_CODEC))
    return replace(
        envelope,
        fields=tuple(replacement if field.name == row.name else field for field in envelope.fields),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.receipt.read_text())["records"]
    row = next(
        record for record in rows
        if record["status"] in {"success", "skipped", "fallback"}
    )
    def coordinate(item):
        return StructureCoordinate(path=Path(item["path"]), sha256=item["sha256"])
    derived = DerivedStructure(
        source_path=Path(row["source_path"]),
        output_path=Path(row["output_path"]),
        operation=row["operation"],
        assembly=row["assembly"],
        input_role=row["input_role"],
        status=row["status"],
        input_coordinate=coordinate(row["input_coordinate"]),
        output_coordinate=coordinate(row["output_coordinate"]),
        references=tuple(coordinate(item) for item in row["references"]),
        receipt=Path(row["receipt"]),
        native_receipt=Path(row["native_receipt"]) if row["native_receipt"] else None,
    )
    scores = Scores(
        names=[derived.assembly],
        complex_paths={derived.assembly: derived.source_path},
        derived_structures={derived.assembly: (derived,)},
    )
    data = DataStore()
    artifact = snapshot_scores(scores, data)
    envelope = data.get(artifact, NATIVE_SCORES_ENVELOPE_CODEC)
    field, value = _artifact_value(envelope, data)
    normal = restore_scores(artifact, data, args.output / "current")
    current = normal.derived_structures[derived.assembly][0]
    assert current.status == derived.status and current.output_coordinate == derived.output_coordinate
    assert current.references == derived.references and current.receipt == derived.receipt

    # Replay a prior full record, including its former role/name reference wrapper
    # and transient diagnostic field, through the shipped compatibility decoder.
    legacy = json.loads(json.dumps(value))
    evidence = _record(legacy)
    fields = evidence["fields"]
    fields["detail"] = "legacy transient detail"
    fields["references"] = {
        "$tuple": [{
            "$evaluator_evidence": {
                "type": "StructureReference",
                "fields": {
                    "role": derived.input_role,
                    "name": "legacy-reference",
                    "coordinate": fields["input_coordinate"],
                },
            },
        }],
    }
    legacy_envelope = data.put(
        _replace_value(envelope, field, legacy, data), NATIVE_SCORES_ENVELOPE_CODEC
    )
    restored_legacy = restore_scores(legacy_envelope, data, args.output / "legacy-full")
    legacy_record = restored_legacy.derived_structures[derived.assembly][0]
    assert legacy_record.status == derived.status
    assert legacy_record.references == (derived.input_coordinate,)
    canonical_artifact = snapshot_scores(restored_legacy, data)
    canonical_envelope = data.get(canonical_artifact, NATIVE_SCORES_ENVELOPE_CODEC)
    _, canonical_value = _artifact_value(canonical_envelope, data)
    canonical_record = _record(canonical_value)
    assert "detail" not in canonical_record["fields"]
    assert canonical_record["fields"]["references"]["$tuple"][0][
        "$evaluator_evidence"]["type"] == "StructureCoordinate"

    # The original three-field record remains readable but is not qualified as
    # a status-bearing Predocker delivery.
    legacy_three = json.loads(json.dumps(value))
    three = _record(legacy_three)
    three["fields"] = {
        name: three["fields"][name]
        for name in ("source_path", "output_path", "operation")
    }
    three_artifact = data.put(
        _replace_value(envelope, field, legacy_three, data), NATIVE_SCORES_ENVELOPE_CODEC
    )
    restored_three = restore_scores(three_artifact, data, args.output / "legacy-three")
    three_record = restored_three.derived_structures[derived.assembly][0]
    assert three_record.status is None
    try:
        three_record.verify_delivery(
            derived.assembly, Path(three_record.output_path), input_role=derived.input_role
        )
    except ValueError:
        pass
    else:
        raise AssertionError("legacy three-field artifact acquired delivery qualification")

    print(json.dumps({
        "source_receipt": str(args.receipt),
        "assembly": derived.assembly,
        "status": derived.status,
        "current_roundtrip": "coordinate and receipt retained",
        "legacy_full": "reference wrapper normalized; detail omitted",
        "legacy_three_field": "readable but unqualified",
    }, sort_keys=True))


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest

from astrolabe.design.store import (
    DataStore,
    DataclassCodec,
    JSONCodec,
)
from astrolabe.design.types import (
    Assignment,
    Blob,
    Chemical,
    EditSpace,
    Evidence,
    EvidenceUse,
    Key,
    SegmentPlacement,
    SequenceEntity,
    key_for,
    make_candidate,
    make_system,
    manifest,
)


@dataclass(frozen=True)
class NestedValue:
    label: str
    values: tuple[int, ...]


class GraphCodec:
    identity = "test/chemical-graph/v1"

    def encode(self, value):
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def decode(self, data):
        return json.loads(data.decode("utf-8"))

    def references(self, value):
        return ()

    def compatibility_key(self):
        return (type(self).__name__, self.identity)

    def validate_edit(self, old, new, *, topology, occurrence_maps):
        # This test owner supports edits preserving atom IDs and attachments.
        return set(old["atoms"]) == set(new["atoms"]) and old.get("attachments") == new.get("attachments")

    def fixed_atom_records(self, value, fixed_atoms):
        records = {}
        for atom_id in fixed_atoms:
            if atom_id not in value["atoms"]:
                raise ValueError(f"fixed atom {atom_id!r} is absent")
            incident_bonds = [
                tuple(bond)
                for bond in value["bonds"]
                if atom_id in bond[:2]
            ]
            records[atom_id] = {
                "atom": value["atoms"][atom_id],
                "bonds": tuple(sorted(incident_bonds)),
                "attachments": tuple(
                    attachment
                    for attachment in value.get("attachments", ())
                    if atom_id in attachment
                ),
            }
        return records


def _topology(data: DataStore) -> Blob:
    return data.put({"cross_bonds": []}, JSONCodec())


def _index_map(data: DataStore, labels: tuple[str, ...]) -> Blob:
    return data.put({"labels": list(labels)}, JSONCodec())


def _polymer_system(data: DataStore):
    topology = _topology(data)
    occurrence = SegmentPlacement(
        identity=key_for("occurrence/A/1"),
        state="state",
        assembly="assembly",
        chain="A",
        component="A_1",
        variable="A",
        index_map=_index_map(data, ("A", "B")),
    )
    allowed = data.put(
        {"allowed_tokens": {"1": ["C", "G"]}},
        JSONCodec(),
    )
    system = make_system(
        ("A", "B"),
        (occurrence,),
        topology,
        (EditSpace("A", (0,), (), allowed), EditSpace("B", (1,), (), None)),
    )
    candidate = make_candidate(
        system,
        (
            Assignment("B", SequenceEntity("protein", ("T", "G"), ())),
            Assignment("A", SequenceEntity("protein", ("A", "C"), ((1, "PTM1"),))),
        ),
    )
    return system, candidate, data






def test_system_edit_rejects_length_fixed_token_ptm_and_restriction_changes():
    system, base, data = _polymer_system(DataStore())

    with pytest.raises(ValueError, match="token count"):
        system.edit(
            base,
            (Assignment("B", SequenceEntity("protein", ("T",), ())),),
            data=data,
        )
    with pytest.raises(ValueError, match="fixed token"):
        system.edit(
            base,
            (Assignment("A", SequenceEntity("protein", ("C", "C"), ((1, "PTM1"),))),),
            data=data,
        )
    with pytest.raises(ValueError, match="modification topology"):
        system.edit(
            base,
            (
                Assignment(
                    "A",
                    SequenceEntity("protein", ("A", "G"), ((0, "PTM1"), (1, "PTM2"))),
                ),
            ),
            data=data,
        )
    unmodified = make_candidate(system, (Assignment("A", SequenceEntity("protein", ("A", "C"), ())), base.assignments[1]))
    with pytest.raises(ValueError, match="not allowed"):
        system.edit(
            unmodified,
            (
                Assignment(
                    "A",
                    SequenceEntity("protein", ("A", "T"), ()),
                ),
            ),
            data=data,
        )
    with pytest.raises(ValueError, match="DataStore"):
        system.edit(
            base,
            (
                Assignment(
                    "A",
                    SequenceEntity("protein", ("A", "C"), ((1, "PTM1"),)),
                ),
            ),
        )






def test_chemical_fixed_atoms_delegate_full_owner_graph_validation():
    data = DataStore()
    graph_codec = GraphCodec()
    base_graph = data.put(
        {
            "atoms": {
                "C1": {"element": "C", "charge": 0},
                "O1": {"element": "O", "charge": 0},
            },
            "bonds": [("C1", "O1", 1)],
            "attachments": [("C1", "protein")],
        },
        graph_codec,
    )
    system = make_system(
        ("L",),
        (),
        _topology(data),
        (EditSpace("L", (), ("C1",), None),),
    )
    base = make_candidate(
        system,
        (Assignment("L", Chemical(base_graph)),),
    )

    compatible_graph = data.put(
        {
            "atoms": {
                "C1": {"element": "C", "charge": 0},
                "O1": {"element": "O", "charge": -1},
            },
            "bonds": [("C1", "O1", 1)],
            "attachments": [("C1", "protein")],
        },
        graph_codec,
    )
    edited = system.edit(
        base,
        (Assignment("L", Chemical(compatible_graph)),),
        data=data,
    )
    assert edited != base

    boundary_changed = data.put(
        {
            "atoms": {
                "C1": {"element": "C", "charge": 0},
                "O1": {"element": "O", "charge": 0},
            },
            "bonds": [("C1", "O1", 2)],
            "attachments": [("C1", "protein")],
        },
        graph_codec,
    )
    with pytest.raises(ValueError, match="fixed chemical atoms"):
        system.edit(
            base,
            (Assignment("L", Chemical(boundary_changed)),),
            data=data,
        )

    json_graph = data.put({"atoms": ["C1"]}, JSONCodec())
    json_base = make_candidate(
        system,
        (Assignment("L", Chemical(json_graph)),),
    )
    with pytest.raises(ValueError, match="fixed_atom_records"):
        system.edit(
            json_base,
            (Assignment("L", Chemical(json_graph)),),
            data=data,
        )




def test_object_root_codec_rechecks_mutable_state_and_returns_fresh_decoded_values():
    @dataclass
    class MutableValue:
        data: dict[str, object]

    codec = DataclassCodec(object, "test/mutable/v1", nested_types=(MutableValue,))
    first = Blob(Key("first"), "json/v1")
    second = Blob(Key("second"), "json/v1")
    value = MutableValue({"numbers": [1], "blob": first})
    data = DataStore()
    original_bytes = codec.encode(value)
    original = data.put(value, codec)
    assert codec.references(value) == (first,)

    value.data["numbers"].append(2)
    value.data["blob"] = second
    assert codec.encode(value) != original_bytes
    assert codec.references(value) == (second,)
    assert data.put(value, codec) != original

    decoded = data.get(original, codec)
    decoded.data["numbers"].append(99)
    decoded.data["blob"] = second
    assert data.get(original, codec) == MutableValue({"numbers": [1], "blob": first})

    value.data["invalid"] = object()
    for operation in (codec.encode, codec.references):
        with pytest.raises(TypeError, match="unsupported"):
            operation(value)




def test_repersist_existing_closure_retains_directory_sync_failure(tmp_path, monkeypatch):
    import os
    import stat
    import astrolabe.design.store as store_module

    data = DataStore(tmp_path / "data")
    reference = data.put({"value": 1}, JSONCodec())
    data.persist((reference,))
    real_fsync = os.fsync

    def fail_directory(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory sync failed")
        real_fsync(descriptor)

    monkeypatch.setattr(store_module.os, "fsync", fail_directory)
    with pytest.raises(OSError, match="directory sync failed"):
        data.persist((reference,))

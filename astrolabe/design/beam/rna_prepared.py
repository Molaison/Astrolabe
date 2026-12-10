"""Durable, model-free provenance for new RNA Beam requests.

The index only names the prepared checkpoint's DataStore blob. Cold readers
consume that closure, never today's configuration, source trees or weights.
Legacy prepared/v1 records have no such proof and are not upgraded here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from astrolabe.design.io import atomic_json
from astrolabe.design.portable_native_builder import ContentRecord
from astrolabe.design.retention import PersistenceLayout
from astrolabe.design.runtime import ContractConflict
from astrolabe.design.store import DataStore, DataclassCodec, design_codec
from astrolabe.design.types import Blob, Candidate, Key, key_for

_CANONICAL_PROVENANCE_TAG = "astrolabe.rna_prepared.RNAProvenance"
_TRANSITIONAL_PROVENANCE_TAG = "astrolabe.design.beam.rna_prepared.RNAProvenance"


@dataclass(frozen=True)
class RNAProvenance:
    scientific_config: dict
    selected_config: dict
    selected_components: dict
    sources: tuple[ContentRecord, ...]
    assets: dict
    inputs: tuple[ContentRecord, ...]
    controls: dict

    @property
    def protocol(self) -> Key:
        return key_for(("astrolabe.rna-beam.protocol/v3", self))

    def transitional_protocol(self) -> Key:
        """Historical protocol ID emitted between ac59d893 and 17260d44.

        During that window ``RNAProvenance`` hashed its post-move module tag
        instead of the canonical f4266c20 wire tag. New writes always use
        ``self.protocol``; this encoding is accepted only when validating an
        already-persisted checkpoint against the exact same provenance.
        """
        encoded_provenance = json.loads(RNA_PROVENANCE_CODEC.encode(self).decode("utf-8"))
        if encoded_provenance.get("$dataclass") != _CANONICAL_PROVENANCE_TAG:
            raise ValueError(
                f"unexpected canonical RNAProvenance wire tag: {encoded_provenance.get('$dataclass')!r}"
            )
        encoded_provenance["$dataclass"] = _TRANSITIONAL_PROVENANCE_TAG
        payload = {"$tuple": ["astrolabe.rna-beam.protocol/v3", encoded_provenance]}
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return Key(hashlib.sha256(encoded).hexdigest())

    def accepted_protocols(self) -> tuple[Key, Key]:
        return (self.protocol, self.transitional_protocol())


def resolve_verified_protocol(
    provenance: RNAProvenance,
    stored_protocol: Key | None = None,
) -> Key:
    """Resolve the verified protocol identity for new writes or resume.

    New runs (``stored_protocol is None``) always emit canonical f4266c20 wire
    identities. Resumed runs must match ``provenance`` under either the
    canonical encoding or the explicit ac59d893..17260d44 transitional
    post-move encoding, preserving that verified protocol consistently.
    """
    canonical = provenance.protocol
    if stored_protocol is None or stored_protocol == canonical:
        return canonical
    transitional = provenance.transitional_protocol()
    if stored_protocol == transitional:
        return transitional
    raise ContractConflict(
        "RNA scientific config, source or model assets changed on resume"
    )


@dataclass(frozen=True)
class RNAPreparedCheckpoint:
    protocol: Key
    candidate: Blob
    rng_before: Blob
    rng_after: Blob
    provenance: Blob


RNA_PROVENANCE_CODEC = DataclassCodec(
    RNAProvenance, "astrolabe.rna-beam.provenance/v1",
    nested_types=(ContentRecord,),
)
RNA_PREPARED_CODEC = DataclassCodec(
    RNAPreparedCheckpoint, "astrolabe.rna-beam.prepared/v2",
)
_INDEX_SCHEMA = "astrolabe.rna-beam.prepared-index/v1"


def prepared_index(root: Path | str) -> Path:
    return PersistenceLayout.for_output(root).framework_root / "rna" / "prepared.json"


def _validate_provenance(provenance: RNAProvenance) -> None:
    if not isinstance(provenance, RNAProvenance):
        raise ContractConflict("RNA prepared provenance has an unexpected type")
    controls = provenance.controls
    stage = provenance.selected_components["stage"]
    components = {item["role"]: item for item in provenance.assets["components"]}
    if not provenance.assets["complete"] or not provenance.assets["files"]:
        raise ContractConflict("RNA prepared assets are incomplete")
    for family, expected_type in (("evaluator", "alphafold3"), ("mutator", "nampnn")):
        alias = controls[f"{family}_alias"]
        selected = provenance.selected_components[family]
        asset = components.get(f"{family}:{alias}")
        if (selected["alias"] != alias or selected["type"].lower() != expected_type
                or asset is None or asset["type"].lower() != expected_type
                or asset["state"] != "hashed"
                or not any(item["role"] == f"{family}:{alias}"
                           for item in provenance.assets["files"])):
            raise ContractConflict(f"RNA prepared {family} does not match its selected assets")
    if (stage["evaluator"] != controls["evaluator_alias"]
            or tuple(stage["mutators"]) != (controls["mutator_alias"],)):
        raise ContractConflict("RNA prepared stage differs from its component selection")
    roles = [item.role for item in provenance.sources]
    if (len(set(roles)) != len(roles)
            or not any(item.role.startswith("runtime/alphafold3") and item.entries
                       for item in provenance.sources)
            or not any(item.role.startswith("selected/mutator/") and item.entries
                       for item in provenance.sources)):
        raise ContractConflict("RNA prepared lacks the selected AF3 runtime or NA-MPNN source")


def publish_rna_prepared(runtime, checkpoint: RNAPreparedCheckpoint) -> None:
    """Commit the native checkpoint first, then publish its reference index."""
    reference = runtime.save("rna/prepared", checkpoint, RNA_PREPARED_CODEC)
    path = prepared_index(runtime.root.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {
        "schema": _INDEX_SCHEMA,
        "prepared": {"identity": reference.identity.digest, "codec": reference.codec},
    })


def read_rna_prepared(root: Path | str) -> tuple[RNAPreparedCheckpoint, RNAProvenance, Candidate]:
    """Read and validate a persisted preparation without creating a Runtime.

    This checks stored provenance and its Candidate/RNG closure. It neither
    grants resume permission nor attests native samples or a completed Beam.
    """
    root = Path(root)
    path = prepared_index(root)
    if not path.is_file():
        raise ContractConflict(
            "RNA prepared/v2 provenance index is missing; legacy prepared/v1 "
            "has no original manifests and cannot be upgraded or resumed here"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or set(record) != {"schema", "prepared"}:
        raise ContractConflict("Invalid RNA prepared provenance index")
    reference = record["prepared"]
    if (record["schema"] != _INDEX_SCHEMA or not isinstance(reference, dict)
            or set(reference) != {"identity", "codec"}
            or reference["codec"] != RNA_PREPARED_CODEC.identity):
        raise ContractConflict("Unsupported RNA prepared provenance index")
    data = DataStore(PersistenceLayout.for_output(root).checkpoint_data_root)
    data.register(RNA_PREPARED_CODEC)
    data.register(RNA_PROVENANCE_CODEC)
    checkpoint = data.get(Blob(Key(reference["identity"]), reference["codec"]), RNA_PREPARED_CODEC)
    provenance = data.get(checkpoint.provenance, RNA_PROVENANCE_CODEC)
    _validate_provenance(provenance)
    if checkpoint.protocol not in provenance.accepted_protocols():
        raise ContractConflict("RNA prepared protocol differs from its original manifests")
    candidate = data.get(checkpoint.candidate, design_codec)
    if not isinstance(candidate, Candidate):
        raise ContractConflict("RNA prepared candidate has an unexpected type")
    for reference in (checkpoint.rng_before, checkpoint.rng_after):
        state = data.get(reference, design_codec)
        if (not isinstance(state, dict)
                or not isinstance(state.get("python"), (tuple, list))
                or len(state["python"]) != 3):
            raise ContractConflict("RNA prepared RNG state has an unexpected type")
    return checkpoint, provenance, candidate

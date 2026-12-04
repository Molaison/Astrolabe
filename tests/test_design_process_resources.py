from __future__ import annotations

import pytest

from astrolabe.design.process_resources import (
    ProcessReference,
    ProcessResources,
)
from astrolabe.design.store import DataStore
from astrolabe.design.types import Blob, Key
from astrolabe.evaluators.utils import StandardScores


class FakePose:
    def __init__(self, name: str) -> None:
        self.name = name
        self.serialization_calls = 0

    def __reduce__(self):
        self.serialization_calls += 1
        raise AssertionError("process resources must retain Python identity")

    def __getstate__(self):
        self.serialization_calls += 1
        raise AssertionError("process resources must not serialize pose state")

    def to_pdb(self) -> str:
        self.serialization_calls += 1
        raise AssertionError("process resources must not serialize pose output")


class _ContainerCodec:
    identity = "test.process-resource-container/v1"

    def __init__(self, child: Blob) -> None:
        self._child = child

    def encode(self, value: bytes) -> bytes:
        return value

    def decode(self, data: bytes) -> bytes:
        return data

    def references(self, value: bytes) -> tuple[Blob, ...]:
        return (self._child,)

    def compatibility_key(self) -> tuple[str, str]:
        return (type(self).__name__, self.identity)


def test_validate_scores_checks_raw_identity_candidate_and_revision() -> None:
    owner = ProcessResources(DataStore())
    scores = StandardScores(
        names=["A"],
        plddt={"A": [0.8]},
        complex_paths={},
    )
    equal_but_distinct = StandardScores(
        names=["A"],
        plddt={"A": [0.8]},
        complex_paths={},
    )
    candidate = Key("candidate-a")
    blob = owner.retain(
        scores,
        label="native-scores",
        candidate=candidate,
        revision=7,
    )

    assert owner.validate_scores(blob, scores, candidate) == (blob, 7)
    assert owner.codec.validate_scores(blob, scores, candidate) == (blob, 7)
    assert (
        owner.validate_scores(blob, scores, candidate, revision=7)
        == (blob, 7)
    )
    with pytest.raises(ValueError, match="raw object"):
        owner.validate_scores(blob, equal_but_distinct, candidate)
    with pytest.raises(ValueError, match="candidate"):
        owner.validate_scores(blob, scores, Key("candidate-b"))
    with pytest.raises(ValueError, match="revision"):
        owner.validate_scores(blob, scores, candidate, revision=8)
    with pytest.raises(TypeError, match="candidate must be a Key"):
        owner.validate_scores(blob, scores, None)


def test_expire_scores_rejects_raw_access_but_preserves_handle_metadata() -> None:
    data = DataStore()
    owner = ProcessResources(data)
    scores = StandardScores(
        names=["A"],
        plddt={"A": [0.8]},
        complex_paths={},
    )
    candidate = Key("candidate-a")
    scores_blob = owner.retain(
        scores,
        label="native-scores",
        candidate=candidate,
        revision=7,
    )
    pose = FakePose("native")
    pose_blob = owner.retain(pose, label="pose")

    owner.expire_scores()
    owner.expire_scores()

    with pytest.raises(RuntimeError, match="native-scores.*expired"):
        owner.resolve(scores_blob)
    with pytest.raises(RuntimeError, match="native-scores.*expired"):
        owner.validate_scores(scores_blob, scores, candidate)

    reference = data.get(scores_blob, owner.codec)
    assert reference == ProcessReference(owner.nonce, 0, "native-scores")
    assert owner.codec.references(reference) == ()
    assert owner.resolve(pose_blob) is pose


def test_cross_session_and_forged_slot_references_are_rejected() -> None:
    first = ProcessResources(DataStore())
    second = ProcessResources(DataStore())
    blob = first.retain(object(), label="session one")

    assert first.nonce != second.nonce
    assert first.codec.identity != second.codec.identity
    with pytest.raises(ValueError, match="exact session codec"):
        second.resolve(blob)

    forged = ProcessReference(first.nonce, 99, "forged")
    with pytest.raises(KeyError, match="slot"):
        first.codec.decode(first.codec._codec.encode(forged))


def test_rooted_put_rejects_process_codec_before_writing(tmp_path) -> None:
    owner = ProcessResources(DataStore())
    reference = ProcessReference(owner.nonce, 0, "unallocated")
    root = tmp_path / "durable"
    rooted = DataStore(root)

    with pytest.raises(ValueError, match="Process-local"):
        rooted.put(reference, owner.codec)

    assert rooted._memory == {}
    assert not root.exists()


def test_recursive_persist_rejects_indirect_process_reference(tmp_path) -> None:
    memory = DataStore()
    owner = ProcessResources(memory)
    resource_blob = owner.retain(object(), label="native pose")
    resource_bytes = memory._memory[resource_blob]

    root = tmp_path / "durable"
    rooted = DataStore(root)
    outer_codec = _ContainerCodec(resource_blob)
    outer_blob = rooted.put(b"outer", outer_codec)
    rooted.register(owner.codec)
    rooted._memory[resource_blob] = resource_bytes

    with pytest.raises(ValueError, match="including through"):
        rooted.persist((outer_blob,))

    assert not root.exists()

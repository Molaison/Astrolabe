"""Systemic tests for Track A (Classes 1, 2, 3):

- Class 1 (AUD-P1-1): Durable wire identity & protocol parity for moved persisted dataclasses.
- Class 2 (AUD-P1-4): Atomic exclusive file publishing without partial-read or O_EXCL races.
- Class 3 (EXT-P1-1, AUD-P2-17, AUD-P1-3, AUD-P2-16, AUD-P1-2):
  Symlink compaction safety, journal-before-blob commit ordering, compaction retention closure
  (ModelReady, CallKey, delivered root Raw receipts), and single-source pair-matrix loss metadata.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import errno
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time

from omegaconf import OmegaConf
import pytest

import run
from astrolabe.config.loss_metadata import (
    CONTACT_PROBS_LOSSES,
    PAE_MATRIX_LOSSES,
    PDE_MATRIX_LOSSES,
    loss_index,
)
from astrolabe.design import checkpoint_blobs
from astrolabe.design.beam.rna_beam import (
    _BivalentRawOutput,
    _RNA_PREPARED_CODEC,
    _RNAPreparedCheckpoint,
)
from astrolabe.design.beam.rna_prepared import (
    RNA_PREPARED_CODEC,
    RNA_PROVENANCE_CODEC,
    RNAPreparedCheckpoint,
    RNAProvenance,
    publish_rna_prepared,
    read_rna_prepared,
)
from astrolabe.design.branch_types import BranchJob, BranchTerminal
from astrolabe.design.configured_refinement import _required_pair_metrics
from astrolabe.design.native_refinement import (
    BufferedTerminal,
    DurableMeasurementRequest,
    DurablePredictionRequest,
    DurableProposalRequest,
    NativeMeasurement,
    RawPredictionReceipt,
    ScoreReceipt,
    TerminalBuffer,
    _MEASUREMENT_REQUEST_CODEC,
    _PREDICTION_REQUEST_CODEC,
    _PROPOSAL_REQUEST_CODEC,
    _RAW_PREDICTION_CODEC,
    _SCORE_RECEIPT_CODEC,
    _TERMINAL_BUFFER_CODEC,
)
from astrolabe.design.native_scores import (
    NATIVE_SCORES_ENVELOPE_CODEC,
    _write_exact,
    snapshot_scores,
)
from astrolabe.design.native_support import LazyNativeOwner, ModelReady
from astrolabe.design.operations import INVOKE, operation
from astrolabe.design.portable_native_builder import ContentRecord
from astrolabe.design.refinement_worker import (
    _SCHEMA as _WORKER_RECEIPT_SCHEMA,
    _sidecars,
    delivered_root_raw_receipt_blobs,
    read_root_prediction,
)
from astrolabe.design.retention import PersistenceLayout, materialize_structure
from astrolabe.design.runtime import Runtime
from astrolabe.design.store import DataStore, DataclassCodec, design_codec
from astrolabe.design.types import (
    Assignment,
    Blob,
    Candidate,
    History,
    Key,
    Requirement,
    SequenceEntity,
    key_for,
    make_candidate,
    make_system,
    serialized_type_aliases,
    serialized_type_tag,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.runtime.model_execution import capture_random_state
from astrolabe.utils.atomic_io import publish_bytes_exclusive


# ---------------------------------------------------------------------------
# Class 1: Durable wire identity & protocol parity (AUD-P1-1)
# ---------------------------------------------------------------------------


_EXPECTED_F4266C20_TAGS = (
    (
        DurableProposalRequest,
        "astrolabe.design.native_refinement_runtime.DurableProposalRequest",
        "astrolabe.design.native_refinement.DurableProposalRequest",
    ),
    (
        DurablePredictionRequest,
        "astrolabe.design.native_refinement_runtime.DurablePredictionRequest",
        "astrolabe.design.native_refinement.DurablePredictionRequest",
    ),
    (
        RawPredictionReceipt,
        "astrolabe.design.native_refinement_runtime.RawPredictionReceipt",
        "astrolabe.design.native_refinement.RawPredictionReceipt",
    ),
    (
        ScoreReceipt,
        "astrolabe.design.native_refinement_runtime.ScoreReceipt",
        "astrolabe.design.native_refinement.ScoreReceipt",
    ),
    (
        DurableMeasurementRequest,
        "astrolabe.design.native_refinement_runtime.DurableMeasurementRequest",
        "astrolabe.design.native_refinement.DurableMeasurementRequest",
    ),
    (
        BufferedTerminal,
        "astrolabe.design.native_refinement_runtime.BufferedTerminal",
        "astrolabe.design.native_refinement.BufferedTerminal",
    ),
    (
        TerminalBuffer,
        "astrolabe.design.native_refinement_runtime.TerminalBuffer",
        "astrolabe.design.native_refinement.TerminalBuffer",
    ),
    (
        RNAProvenance,
        "astrolabe.rna_prepared.RNAProvenance",
        "astrolabe.design.beam.rna_prepared.RNAProvenance",
    ),
    (
        RNAPreparedCheckpoint,
        "astrolabe.rna_prepared.RNAPreparedCheckpoint",
        "astrolabe.design.beam.rna_prepared.RNAPreparedCheckpoint",
    ),
    (
        _RNAPreparedCheckpoint,
        "astrolabe.rna_beam._RNAPreparedCheckpoint",
        "astrolabe.design.beam.rna_beam._RNAPreparedCheckpoint",
    ),
    (
        _BivalentRawOutput,
        "astrolabe.rna_beam._BivalentRawOutput",
        "astrolabe.design.beam.rna_beam._BivalentRawOutput",
    ),
)


def _sample_candidate() -> Candidate:
    entity = SequenceEntity("protein", ("A", "C", "D", "E"), ())
    system = make_system(("A",), (), Blob(Key("9" * 64), design_codec.identity))
    return make_candidate(system, (Assignment("A", entity),))


def _sample_rna_provenance() -> RNAProvenance:
    return RNAProvenance(
        scientific_config={"seed": 17},
        selected_config={"search": {"width": 1}},
        selected_components={
            "evaluator": {"alias": "af3", "type": "alphafold3"},
            "mutator": {"alias": "nampnn", "type": "nampnn"},
            "stage": {"evaluator": "af3", "mutators": ["nampnn"]},
        },
        sources=(
            ContentRecord(
                role="runtime/alphafold3",
                path="/src/af3",
                kind="dir",
                sha256="a" * 64,
                size=10,
                entries=(("runner.py", "b" * 64, 10),),
            ),
            ContentRecord(
                role="selected/mutator/nampnn",
                path="/src/nampnn",
                kind="dir",
                sha256="c" * 64,
                size=20,
                entries=(("na_mpnn.py", "d" * 64, 20),),
            ),
        ),
        assets={
            "complete": True,
            "components": [
                {"role": "evaluator:af3", "type": "alphafold3", "state": "hashed"},
                {"role": "mutator:nampnn", "type": "nampnn", "state": "hashed"},
            ],
            "files": [
                {"role": "evaluator:af3", "sha256": "e" * 64},
                {"role": "mutator:nampnn", "sha256": "f" * 64},
            ],
        },
        inputs=(),
        controls={"evaluator_alias": "af3", "mutator_alias": "nampnn"},
    )


@pytest.mark.parametrize(
    "cls,expected_canonical,expected_post_move",
    _EXPECTED_F4266C20_TAGS,
)
def test_moved_persisted_dataclasses_preserve_f4266c20_wire_tags_and_decode_aliases(
    cls, expected_canonical, expected_post_move
):
    assert serialized_type_tag(cls) == expected_canonical
    assert serialized_type_aliases(cls) == (expected_canonical, expected_post_move)


def test_default_operation_codecs_use_serialized_type_tag():
    op = operation(
        "test/moved-op",
        DurableProposalRequest,
        ScoreReceipt,
        lambda req: req,
        version="test/v1",
    )
    assert (
        op.descriptor.request_codec.identity
        == "astrolabe.design.native_refinement_runtime.DurableProposalRequest/v1"
    )
    assert (
        op.descriptor.result_codec.identity
        == "astrolabe.design.native_refinement_runtime.ScoreReceipt/v1"
    )


def test_moved_refinement_and_rna_codecs_roundtrip_both_f4266c20_and_post_move_tags():
    job = BranchJob(phase="evaluate", id=0, generation=0, seed=17)
    proto = Key("1" * 64)
    blob_a = Blob(Key("2" * 64), design_codec.identity)
    blob_b = Blob(Key("3" * 64), design_codec.identity)
    candidate = _sample_candidate()

    cases = [
        (
            _PROPOSAL_REQUEST_CODEC,
            DurableProposalRequest(job=job, protocol=proto, output="/tmp/out"),
            "astrolabe.design.native_refinement_runtime.DurableProposalRequest",
            "astrolabe.design.native_refinement.DurableProposalRequest",
        ),
        (
            _PREDICTION_REQUEST_CODEC,
            DurablePredictionRequest(job=job, protocol=proto, output="/tmp/out"),
            "astrolabe.design.native_refinement_runtime.DurablePredictionRequest",
            "astrolabe.design.native_refinement.DurablePredictionRequest",
        ),
        (
            _RAW_PREDICTION_CODEC,
            RawPredictionReceipt(job=job, proposal=blob_a, candidate=candidate, scores=blob_b),
            "astrolabe.design.native_refinement_runtime.RawPredictionReceipt",
            "astrolabe.design.native_refinement.RawPredictionReceipt",
        ),
        (
            _SCORE_RECEIPT_CODEC,
            ScoreReceipt(
                request_identity=proto,
                raw_scores=blob_a,
                scoring_identity=Key("4" * 64),
                measured_scores=blob_b,
                measurement=NativeMeasurement(0.75, {"plddt": 0.9}, "/tmp/s.cif"),
                after_rng=blob_a,
            ),
            "astrolabe.design.native_refinement_runtime.ScoreReceipt",
            "astrolabe.design.native_refinement.ScoreReceipt",
        ),
        (
            _MEASUREMENT_REQUEST_CODEC,
            DurableMeasurementRequest(
                job=job, prediction=blob_a, protocol=proto, output="/tmp/out", score=blob_b
            ),
            "astrolabe.design.native_refinement_runtime.DurableMeasurementRequest",
            "astrolabe.design.native_refinement.DurableMeasurementRequest",
        ),
        (
            _TERMINAL_BUFFER_CODEC,
            TerminalBuffer(
                entries=(
                    BufferedTerminal(
                        origin_action=proto,
                        position=0,
                        terminal=BranchTerminal(job=job, status="completed", value=None),
                        after_rng=blob_a,
                    ),
                ),
                delivery_action=Key("5" * 64),
            ),
            "astrolabe.design.native_refinement_runtime.TerminalBuffer",
            "astrolabe.design.native_refinement.TerminalBuffer",
        ),
        (
            _RNA_PREPARED_CODEC,
            _RNAPreparedCheckpoint(
                protocol=proto, candidate=blob_a, rng_before=blob_a, rng_after=blob_b
            ),
            "astrolabe.rna_beam._RNAPreparedCheckpoint",
            "astrolabe.design.beam.rna_beam._RNAPreparedCheckpoint",
        ),
        (
            DataclassCodec(_BivalentRawOutput, "test.bivalent/v1"),
            _BivalentRawOutput(model_path=Path("/tmp/m.cif"), confidence_path=Path("/tmp/c.json")),
            "astrolabe.rna_beam._BivalentRawOutput",
            "astrolabe.design.beam.rna_beam._BivalentRawOutput",
        ),
    ]

    for codec, instance, canonical_tag, post_move_tag in cases:
        encoded = codec.encode(instance)
        payload = json.loads(encoded.decode("utf-8"))
        assert payload["$dataclass"] == canonical_tag
        assert codec.decode(encoded) == instance

        # Re-tag payload (and any nested BufferedTerminal) to transitional post-move module name
        mutated_bytes = encoded.decode("utf-8").replace(
            "astrolabe.design.native_refinement_runtime.",
            "astrolabe.design.native_refinement.",
        ).replace(
            "astrolabe.rna_beam.",
            "astrolabe.design.beam.rna_beam.",
        ).encode("utf-8")
        assert post_move_tag.encode("utf-8") in mutated_bytes
        assert codec.decode(mutated_bytes) == instance


def test_rna_prepared_protocol_and_cold_read_preserve_f4266c20_wire_identity(tmp_path):
    provenance = _sample_rna_provenance()
    encoded_prov = RNA_PROVENANCE_CODEC.encode(provenance)
    assert json.loads(encoded_prov.decode("utf-8"))["$dataclass"] == "astrolabe.rna_prepared.RNAProvenance"

    # Protocol digest must hash the historical f4266c20 tag, not the post-move module path.
    canonical_payload = {
        "$tuple": [
            "astrolabe.rna-beam.protocol/v3",
            {
                "$dataclass": "astrolabe.rna_prepared.RNAProvenance",
                "fields": json.loads(encoded_prov.decode("utf-8"))["fields"],
            },
        ]
    }
    expected_digest = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert provenance.protocol.digest == expected_digest

    layout = PersistenceLayout.for_output(tmp_path)
    with Runtime(root=layout.framework_root) as rt:
        rt.data.register(RNA_PREPARED_CODEC)
        rt.data.register(RNA_PROVENANCE_CODEC)
        cand_blob = rt.data.put(_sample_candidate(), design_codec)
        rng_blob = rt.data.put(capture_random_state(), design_codec)
        prov_blob = rt.data.put(provenance, RNA_PROVENANCE_CODEC)
        ckpt = RNAPreparedCheckpoint(
            protocol=provenance.protocol,
            candidate=cand_blob,
            rng_before=rng_blob,
            rng_after=rng_blob,
            provenance=prov_blob,
        )
        assert (
            json.loads(RNA_PREPARED_CODEC.encode(ckpt).decode("utf-8"))["$dataclass"]
            == "astrolabe.rna_prepared.RNAPreparedCheckpoint"
        )
        publish_rna_prepared(rt, ckpt)

    loaded_ckpt, loaded_prov, loaded_cand = read_rna_prepared(tmp_path)
    assert loaded_ckpt == ckpt
    assert loaded_prov == provenance
    assert loaded_cand == _sample_candidate()

    # Transitional post-move tagged bytes must also decode cleanly.
    post_move_ckpt_bytes = (
        RNA_PREPARED_CODEC.encode(ckpt)
        .decode("utf-8")
        .replace(
            "astrolabe.rna_prepared.RNAPreparedCheckpoint",
            "astrolabe.design.beam.rna_prepared.RNAPreparedCheckpoint",
        )
        .encode("utf-8")
    )
    assert RNA_PREPARED_CODEC.decode(post_move_ckpt_bytes) == ckpt
    post_move_prov_bytes = (
        encoded_prov.decode("utf-8")
        .replace(
            "astrolabe.rna_prepared.RNAProvenance",
            "astrolabe.design.beam.rna_prepared.RNAProvenance",
        )
        .encode("utf-8")
    )
    assert RNA_PROVENANCE_CODEC.decode(post_move_prov_bytes) == provenance


# ---------------------------------------------------------------------------
# Class 2: Atomic exclusive file publishing (AUD-P1-4)
# ---------------------------------------------------------------------------


def test_publish_bytes_exclusive_semantics_and_fallback(tmp_path, monkeypatch):
    target = tmp_path / "model.cif"
    payload = b"ATOM      1  N   ALA A   1       0.000   0.000   0.000\n" * 64

    assert publish_bytes_exclusive(target, payload, allow_identical=True) is True
    assert target.read_bytes() == payload
    # No leftover temp files.
    assert [p.name for p in tmp_path.iterdir()] == ["model.cif"]

    # Identical republish is idempotent when allow_identical=True.
    assert publish_bytes_exclusive(target, payload, allow_identical=True) is False
    # Disallowed when allow_identical=False.
    with pytest.raises(FileExistsError):
        publish_bytes_exclusive(target, payload, allow_identical=False)
    # Different payload always raises FileExistsError without overwriting.
    with pytest.raises(FileExistsError, match="custom conflict"):
        publish_bytes_exclusive(
            target, b"different", allow_identical=True, conflict_message="custom conflict"
        )
    assert target.read_bytes() == payload

    # Symlink and directory destinations are rejected.
    sym = tmp_path / "link.cif"
    sym.symlink_to(target)
    with pytest.raises(FileExistsError):
        publish_bytes_exclusive(sym, payload, allow_identical=True)
    subdir = tmp_path / "dir.cif"
    subdir.mkdir()
    with pytest.raises(FileExistsError):
        publish_bytes_exclusive(subdir, payload, allow_identical=True)

    # Hardlink-unsupported fallback (e.g. EXDEV/EPERM) publishes atomically too.
    fallback_target = tmp_path / "fallback.cif"

    def deny_link(_src, _dst):
        raise OSError(errno.EPERM, "hardlinks disabled")

    monkeypatch.setattr(os, "link", deny_link)
    assert publish_bytes_exclusive(fallback_target, payload, allow_identical=True) is True
    assert fallback_target.read_bytes() == payload
    assert publish_bytes_exclusive(fallback_target, payload, allow_identical=True) is False
    with pytest.raises(FileExistsError):
        publish_bytes_exclusive(fallback_target, b"other", allow_identical=True)


def test_concurrent_shared_structure_publish_never_exposes_partial_or_races(tmp_path):
    payload = b"data_model\n" + (b"ATOM      1  CA  ALA A   1       1.000   2.000   3.000\n" * 500)
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    target = shared_dir / "shared.cif"
    barrier = threading.Barrier(12)
    observed_errors: list[BaseException] = []

    def writer(idx: int):
        try:
            barrier.wait()
            if idx % 2 == 0:
                _write_exact(target, payload, sync=False)
            else:
                materialize_structure(shared_dir, payload, suffix=".cif", sync=False)
        except BaseException as exc:
            observed_errors.append(exc)

    def reader():
        try:
            barrier.wait()
            for _ in range(40):
                for p in (target, shared_dir / f"{hashlib.sha256(payload).hexdigest()}.cif"):
                    try:
                        data = p.read_bytes()
                    except FileNotFoundError:
                        continue
                    assert data == payload, f"observed partial read of {len(data)} bytes"
                time.sleep(0.0005)
        except BaseException as exc:
            observed_errors.append(exc)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(writer, i) for i in range(8)] + [pool.submit(reader) for _ in range(4)]
        for fut in futs:
            fut.result()

    assert observed_errors == []
    assert target.read_bytes() == payload
    digest_path = shared_dir / f"{hashlib.sha256(payload).hexdigest()}.cif"
    assert digest_path.read_bytes() == payload


# ---------------------------------------------------------------------------
# Class 3A: Symlink compaction safety (EXT-P1-1)
# ---------------------------------------------------------------------------


def test_datastore_and_runtime_refuse_symlink_compaction_and_preserve_external_objects(
    tmp_path, monkeypatch
):
    # Directory-mode symlinked .framework/data
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "directory")
    external = tmp_path / "shared_external_data"
    ext_store = DataStore(external)
    ext_store.register(design_codec)
    external_blob = ext_store.put({"shared": "precious"}, design_codec)
    ext_store.persist((external_blob,))

    run_dir = tmp_path / "run_dir_symlink"
    framework = run_dir / ".framework"
    framework.mkdir(parents=True)
    linked_data = framework / "data"
    linked_data.symlink_to(external, target_is_directory=True)

    # DataStore must NOT .resolve() symlinks before compaction guard.
    store = DataStore(linked_data)
    store.register(design_codec)
    assert store.root == linked_data
    with pytest.raises(ValueError, match="symlink"):
        store.compact(())
    # External shared object must remain completely untouched.
    assert DataStore(external).get(external_blob, design_codec) == {"shared": "precious"}

    # Mixed-layout detection must also see symlinked .framework/data alongside data.sqlite.
    (framework / "data.sqlite").write_bytes(b"")
    with pytest.raises(ValueError, match="Mixed checkpoint object layouts"):
        DataStore(linked_data)

    # SQLite-mode symlinked .framework/data.sqlite
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    ext_fw = tmp_path / "shared_sqlite_run" / ".framework"
    ext_fw.mkdir(parents=True)
    ext_sq_store = DataStore(ext_fw / "data")
    ext_sq_store.register(design_codec)
    sq_blob = ext_sq_store.put({"sqlite": "precious"}, design_codec)
    ext_sq_store.persist((sq_blob,))

    run_sq_fw = tmp_path / "run_sqlite_symlink" / ".framework"
    run_sq_fw.mkdir(parents=True)
    (run_sq_fw / "data.sqlite").symlink_to(ext_fw / "data.sqlite")
    with pytest.raises(ValueError, match="not a regular file"):
        DataStore(run_sq_fw / "data")
    with pytest.raises(ValueError, match="symlink"):
        checkpoint_blobs.prune(run_sq_fw / "data.sqlite", ())
    assert DataStore(ext_fw / "data").get(sq_blob, design_codec) == {"sqlite": "precious"}

    # Symlinked .framework directory via Runtime
    sym_run = tmp_path / "run_fw_symlink"
    sym_run.mkdir()
    (sym_run / ".framework").symlink_to(ext_fw, target_is_directory=True)
    with Runtime(root=sym_run / ".framework") as rt:
        assert rt.root == sym_run / ".framework"
        with pytest.raises(ValueError, match="symlink"):
            rt.compact_storage(keep_checkpoints=())
    assert DataStore(ext_fw / "data").get(sq_blob, design_codec) == {"sqlite": "precious"}


# ---------------------------------------------------------------------------
# Class 3B: Journal-before-blob commit ordering (AUD-P2-17)
# ---------------------------------------------------------------------------


def test_runtime_compact_storage_commits_journal_before_pruning_blobs(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    fw_root = tmp_path / ".framework"
    with Runtime(root=fw_root) as rt:
        old_blob = rt.save("old", {"payload": "discard" * 1000})
        keep_blob = rt.save("frontier", {"payload": "keep"})

        observed_journal_checkpoints: list[set[str]] = []
        original_compact_closure = rt.data._compact_closure

        def spy_compact_closure(closure):
            # Inspect committed journal.sqlite from a fresh read-only connection BEFORE blobs prune.
            with sqlite3.connect(
                f"{(fw_root / 'journal.sqlite').as_uri()}?mode=ro", uri=True
            ) as ro_conn:
                names = {
                    row[0]
                    for row in ro_conn.execute(
                        "SELECT name FROM records WHERE kind='checkpoint'"
                    )
                }
            observed_journal_checkpoints.append(names)
            raise RuntimeError("simulated crash during blob prune")

        monkeypatch.setattr(rt.data, "_compact_closure", spy_compact_closure)
        with pytest.raises(RuntimeError, match="simulated crash during blob prune"):
            rt.compact_storage(keep_checkpoints=("frontier",))

        # Journal already committed removal of "old" before blob prune ran.
        assert observed_journal_checkpoints == [{"frontier"}]
        # Because blob prune failed after journal commit, no dangling reference exists:
        # frontier is intact and old_blob is merely uncollected garbage, never missing.
        assert rt.load("old") is None
        assert rt.load("frontier") == {"payload": "keep"}
        fresh = DataStore(fw_root / "data")
        fresh.register(design_codec)
        assert fresh.get(keep_blob, design_codec) == {"payload": "keep"}
        assert fresh.get(old_blob, design_codec) == {"payload": "discard" * 1000}

        # Rerunning compaction completes blob removal cleanly.
        monkeypatch.setattr(rt.data, "_compact_closure", original_compact_closure)
        stats = rt.compact_storage(keep_checkpoints=("frontier",))
        assert stats["removed"] >= 1


# ---------------------------------------------------------------------------
# Class 3C: Compaction retention closure (AUD-P1-3 & AUD-P2-16)
# ---------------------------------------------------------------------------


def test_compaction_retains_model_ready_and_call_keys_for_resume_and_inspect(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    fw_root = tmp_path / ".framework"
    model_id = key_for(("test-model/v1", "unit"))
    constructed = []

    def build_owner(data: DataStore) -> LazyNativeOwner:
        return LazyNativeOwner(
            lambda: (constructed.append(1) or object()),
            data,
            model_id,
            alias="models",
            rng_modules=(),
        )

    data_1 = DataStore(fw_root / "data")
    owner_1 = build_owner(data_1)
    init_req = (Requirement(owner_1.initialization.descriptor.alias, INVOKE, "required"),)
    with Runtime(operations=(owner_1.initialization,), root=fw_root, data=data_1) as rt:
        rt.preflight(init_req)
        history = History(key_for(()), ())
        with rt.bind("bootstrap", history):
            ready = rt.call("models/initialize", owner_1.initialization, owner_1.initialization_request)
        assert isinstance(ready, ModelReady)
        assert owner_1.ready
        rt.save("frontier", {"done": True})
        rt.save("old", {"discard": "x" * 2000})
        rt.compact_storage(keep_checkpoints=("frontier",))

    # Cold inspection of attempts must succeed (CallKey retained).
    attempts = Runtime.inspect_attempts(fw_root)
    assert len(attempts) == 1
    assert attempts[0].key.work_id == "bootstrap"
    assert attempts[0].status == "completed"

    # Cold resume must rebind ModelReady and its constructor_rng without reconstructing or failing.
    data_2 = DataStore(fw_root / "data")
    owner_2 = build_owner(data_2)
    with Runtime(
        operations=(owner_2.initialization,),
        root=fw_root,
        data=data_2,
        retention="resume",
        require_existing=True,
    ) as resumed:
        resumed.preflight(init_req)
        history = History(key_for(()), ())
        with resumed.bind("bootstrap", history):
            rebound = resumed.call(
                "models/initialize", owner_2.initialization, owner_2.initialization_request
            )
        assert rebound == ready
        assert owner_2.ready
        assert len(constructed) == 1


def test_compaction_retains_delivered_root_raw_receipt_closure(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_blobs.STORAGE_ENV, "sqlite")
    layout = PersistenceLayout.for_output(tmp_path)
    worker_root = layout.worker_root
    req_hash = "a" * 64
    raw_dir = worker_root / "requests" / req_hash / "raw_model_results"
    raw_dir.mkdir(parents=True)
    model_file = raw_dir / "model.cif"
    model_file.write_text("data_test\n#\n", encoding="utf-8")
    sidecars = _sidecars(raw_dir, sync=False)

    with Runtime(root=layout.framework_root, retention="normal") as rt:
        rt.data.register(NATIVE_SCORES_ENVELOPE_CODEC)
        from astrolabe.design.native_scores import NATIVE_SCORES_REFERENCE_CODECS

        for codec in NATIVE_SCORES_REFERENCE_CODECS:
            rt.data.register(codec)

        cand = _sample_candidate()
        cand_blob = rt.data.put(cand, design_codec)
        scores = Scores(names=["A"])
        scores.artifacts.structures = {"A": model_file}
        raw_scores_blob = snapshot_scores(scores, rt.data)
        after_rng_blob = rt.data.put(capture_random_state(), design_codec)
        orphan_blob = rt.data.put({"orphan": "z" * 4000}, design_codec)
        rt.data.persist((cand_blob, raw_scores_blob, after_rng_blob, orphan_blob))

        task = {
            "_request_hash": req_hash,
            "kind": "evaluate",
            "id": 0,
            "generation": 0,
            "parent_id": None,
            "step": 0,
            "seed": 17,
            "sequence": "ACDE",
            "candidate_blob": asdict(cand_blob),
            "candidate_identity": cand.identity.digest,
            "system_identity": cand.system.digest,
            "scoring_identity": "b" * 64,
        }
        receipt = {
            **task,
            "request": task,
            "schema": _WORKER_RECEIPT_SCHEMA,
            "raw_scores": asdict(raw_scores_blob),
            "prediction_after_rng": asdict(after_rng_blob),
            "worker_pid": os.getpid(),
            "constructor_count": 1,
            "prediction_wall_s": 0.01,
            "job_raw_dir": str(raw_dir),
            "sidecars": sidecars,
            "timing": {
                "initialization_seconds": 0.0,
                "evaluation_seconds": 0.01,
                "persistence_seconds": 0.01,
                "total_seconds": 0.02,
            },
        }
        receipt_path = worker_root / "receipts" / f"{req_hash}.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

        rt.save("frontier", {"done": True})
        extra = delivered_root_raw_receipt_blobs(worker_root)
        assert set(extra) == {cand_blob, raw_scores_blob, after_rng_blob}
        stats = rt.compact_storage(keep_checkpoints=("frontier",), extra_blobs=extra)
        assert stats["removed"] >= 1

    # Cold read_root_prediction must succeed after default normal compaction!
    loaded_receipt, loaded_store, _ = read_root_prediction(receipt_path)
    assert loaded_receipt["_request_hash"] == req_hash
    assert loaded_store.get(cand_blob, design_codec) == cand


# ---------------------------------------------------------------------------
# Class 3D: Single-source PAE/PDE/contact_probs metadata (AUD-P1-2)
# ---------------------------------------------------------------------------


def test_single_source_pair_matrix_loss_metadata_covers_interchain_pae_block_min_and_all_losses():
    assert "interchain_pae_block_min" in PAE_MATRIX_LOSSES
    assert "pde" in PDE_MATRIX_LOSSES
    assert "contact_probs" in CONTACT_PROBS_LOSSES

    # Every registered loss in PAE_MATRIX_LOSSES / PDE_MATRIX_LOSSES must exist in loss_index().
    registered = set(loss_index())
    assert PAE_MATRIX_LOSSES <= registered
    assert PDE_MATRIX_LOSSES <= registered

    # AST audit across astrolabe/losses/: every registered loss function that directly
    # reads eval_result.residue_pair or _resolve_residue_level_pae_matrices or
    # compute_interface_pae or _selected_pair_pae must be declared in PAE_MATRIX_LOSSES.
    losses_dir = Path(__file__).resolve().parent.parent / "astrolabe" / "losses"
    pae_helper_calls = {
        "_resolve_residue_level_pae_matrices",
        "compute_interface_pae",
        "_selected_pair_pae",
    }
    discovered_pae_losses: set[str] = set()
    for path in sorted(losses_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            reg_name: str | None = None
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "register"
                    and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == "loss_registry"
                ):
                    reg_name = node.name
                    for kw in dec.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            reg_name = kw.value.value
            if reg_name is None:
                continue
            src = ast.unparse(node)
            if (
                "residue_pair" in src
                or any(helper in src for helper in pae_helper_calls)
            ):
                discovered_pae_losses.add(reg_name)

    assert discovered_pae_losses <= PAE_MATRIX_LOSSES, (
        f"PAE matrix losses missing from loss_metadata.PAE_MATRIX_LOSSES: "
        f"{sorted(discovered_pae_losses - PAE_MATRIX_LOSSES)}"
    )

    # End-to-end _required_pair_metrics check for interchain_pae_block_min.
    cfg = OmegaConf.create(
        {
            "stages": {
                "default": {
                    "weighted_score_expression": "block_min_term",
                }
            },
            "loss": {
                "loss_terms": {
                    "block_min_term": {
                        "_type": "interchain_pae_block_min",
                        "chain_a": "A",
                        "chain_b": "B",
                    }
                }
            },
            "search": {},
        }
    )
    required = set(_required_pair_metrics(run, cfg, None, None))
    assert "pae" in required

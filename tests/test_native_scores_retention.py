"""CPU persistence contracts; AF3 fixtures replace inference, not capture/storage."""

from dataclasses import fields, is_dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
import pytest

from astrolabe.design import native_scores, refinement_worker as worker
from astrolabe.design.configured_frozen_af3 import (
    CONFIGURED_FROZEN_AF3_CODECS,
    capture_frozen_af3,
    read_configured_frozen_af3_evidence,
)
from astrolabe.design.native_mixed_ipsae2 import mixed_requests
from astrolabe.design.native_scores import (
    NATIVE_SCORES_ENVELOPE_CODEC,
    NATIVE_SCORES_REFERENCE_CODECS,
    UnsupportedNativeScoresState,
    restore_scores,
    snapshot_scores,
)
from astrolabe.design.store import ArrayCodec, DataStore
from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric, SampleKey
from astrolabe.evaluators.evidence import DerivedStructure, StructureCoordinate
from astrolabe.evaluators.scores import (
    LEGACY_NUMERICAL_FIELDS,
    LEGACY_SCORE_FIELDS,
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifact,
    ScoreArtifacts,
    ScoreObservation,
    ScoreOrigin,
    Scores,
    SourceStructure,
)

# Reuse the real AF3 publication and worker entry fixtures from the regression
# suites. Their only substituted scientific operation is model inference.
from test_af3_sample_persistence_and_closure_reuse import af3_publication
from test_refinement_worker import _isolate_worker, _task, session


class RecordingDataStore(DataStore):
    """Count actual unique codec bytes submitted through the real store entry."""

    def __init__(self, root=None):
        super().__init__(root)
        self.written = {}

    def put(self, value, codec):
        blob = super().put(value, codec)
        self.written[blob] = codec.encode(value)
        return blob

    @property
    def size_bytes(self):
        return sum(map(len, self.written.values()))

    def arrays(self):
        codec = ArrayCodec()
        return [codec.decode(raw) for blob, raw in self.written.items()
                if blob.codec == codec.identity]


def assert_exact(actual, expected):
    """Compare canonical values without ambiguous NumPy/dataclass equality."""
    assert type(actual) is type(expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif is_dataclass(expected):
        for member in fields(expected):
            assert_exact(getattr(actual, member.name), getattr(expected, member.name))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for observed, wanted in zip(actual, expected, strict=True):
            assert_exact(observed, wanted)
    elif isinstance(expected, (float, np.floating)) and np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert actual == expected


def rich_scores(tmp_path, size=48):
    path = tmp_path / "original.cif"
    path.write_bytes(b"data_original\n# selected native coordinates\n")
    derived = tmp_path / "derived.cif"
    derived.write_bytes(b"data_derived\n# derived coordinates\n")
    origin = ScoreOrigin("af3", "request-one", "native prediction", "publication-one")
    sample = SampleKey("diffusion:0", 17)
    artifact = ScoreArtifact("A", path, "af3", "request-one", sample)
    axis = Axis("residue", tuple(CoordinateLabel("A", index + 1) for index in range(size)))
    pair_values = {
        "pae": np.arange(size * size, dtype=np.float32).reshape(size, size) / 100,
        "pde": np.full((size, size), 3, dtype=np.float32),
        "contact_probs": np.full((size, size), 0.5, dtype=np.float64),
        "custom_pair": np.full((size, size), 7, dtype=np.int16),
    }

    def observation(name, values, unit, axes):
        return ScoreObservation(
            Metric(name, values, unit, axes, definition=f"native {name}"),
            "A", "assembly", "af3", "request-one", sample,
            artifact=artifact, producer_kind="evaluator", candidate_id="candidate-one",
            availability="present", input_origins=(origin,),
        )

    pairs = ResiduePairScores(
        metrics={name: {"A": [values]} for name, values in pair_values.items()},
        units={name: "angstrom" if name in {"pae", "pde"} else "fraction"
               for name in pair_values},
        axes={name: {"A": (axis, axis)} for name in pair_values},
        origins={name: {"A": origin} for name in pair_values},
        native=tuple(observation(name, values, "angstrom" if name in {"pae", "pde"}
                                 else "fraction", (axis, axis))
                     for name, values in pair_values.items()),
    )
    scores = Scores(
        names=["A"],
        overall=OverallScores(
            metrics={"ptm": {"A": [np.float64(0.8)]}, "iptm": None, "empty": {}},
            units={"ptm": "fraction"}, origins={"ptm": {"A": origin}},
            native=(observation("ptm", np.float64(0.8), "fraction", ()),),
        ),
        per_residue=PerResidueScores(
            metrics={"plddt": {"A": [np.linspace(0.5, 0.9, size, dtype=np.float32)]}},
            units={"plddt": "fraction"}, axes={"plddt": {"A": (axis,)}},
            origins={"plddt": {"A": origin}},
            protomer_plddt={"A": [np.zeros(size, dtype=np.float32)]},
            protomer_origins={"A": origin},
        ),
        residue_pair=pairs, origins={"A": origin}, availability={("iptm", "A"): "unsupported"},
        artifacts=ScoreArtifacts(
            {"A": path}, {}, (artifact,), {"A": ("af3", "request-one", sample)},
            {"A": origin}, (SourceStructure(artifact, StructureCoordinate.read(path), "generated"),),
        ),
        derived_structures=[DerivedStructure(path, derived, "relax", assembly="A")],
        post_eval_hook_reports={"hook": {"status": "success"}},
    )
    scores.extra = {"path": path, "array": np.array([2, 5], dtype=np.int32),
                    "tuple": (np.float32(0), None, float("nan")), "empty": []}
    return scores


def cold_restore(blob, data, destination, **options):
    data.persist((blob,))
    cold = DataStore(data.root)
    for codec in (*NATIVE_SCORES_REFERENCE_CODECS, *CONFIGURED_FROZEN_AF3_CODECS):
        cold.register(codec)
    return restore_scores(blob, cold, destination, **options)


def test_compact_envelope_round_trips_all_canonical_fields_and_extensions(tmp_path):
    scores = rich_scores(tmp_path)
    full, compact = RecordingDataStore(), RecordingDataStore(tmp_path / "blobs")
    full_blob = snapshot_scores(scores, full)
    blob = snapshot_scores(scores, compact, retain_legacy_projection=False)
    envelope = compact.get(blob, NATIVE_SCORES_ENVELOPE_CODEC)
    assert envelope.schema == "astrolabe.design.native-scores-envelope/v3"
    redundant = LEGACY_NUMERICAL_FIELDS - {"names", "complex_paths", "complex_poses"}
    assert not redundant.intersection(row.name for row in envelope.fields)
    assert {"names", "complex_paths", "complex_poses", "scoped_score_contract", "extra"} <= {
        row.name for row in envelope.fields}
    assert len(compact.written) < len(full.written)
    assert compact.size_bytes < full.size_bytes
    assert full.get(full_blob, NATIVE_SCORES_ENVELOPE_CODEC).schema == native_scores._SCHEMA
    restored = cold_restore(blob, compact, tmp_path / "unused", preserve_paths=True)
    assert type(restored) is Scores
    assert_exact(vars(restored), vars(scores))


def test_default_wire_matches_explicit_legacy_options(tmp_path):
    scores = rich_scores(tmp_path)
    implicit, explicit = RecordingDataStore(), RecordingDataStore()
    first = snapshot_scores(scores, implicit)
    second = snapshot_scores(scores, explicit, retain_legacy_projection=True,
                             retain_pair_matrices=True, required_pair_metrics=())
    assert first == second
    assert implicit.written == explicit.written
    envelope = implicit.get(first, NATIVE_SCORES_ENVELOPE_CODEC)
    assert tuple(row.name for row in envelope.fields[:len(LEGACY_SCORE_FIELDS)]) == LEGACY_SCORE_FIELDS
    assert_exact(vars(restore_scores(first, implicit, tmp_path, preserve_paths=True)), vars(scores))


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("required", [(), ("pae",), ("contact_probs",), ("custom_pair",)])
def test_pair_retention_filters_views_native_and_legacy_without_mutation(tmp_path, compact, required):
    scores = rich_scores(tmp_path, size=256)
    # Historical producers also used this extension as a legacy projection.
    scores.contact_probs = scores.residue_pair.metrics["contact_probs"]
    original = scores.clone()
    full, reduced = RecordingDataStore(), RecordingDataStore()
    snapshot_scores(scores, full)
    blob = snapshot_scores(scores, reduced, retain_legacy_projection=not compact,
                           retain_pair_matrices=False, required_pair_metrics=iter(required))
    restored = restore_scores(blob, reduced, tmp_path, preserve_paths=True)
    assert set(restored.residue_pair.metrics) == set(required)
    assert {row.metric.name for row in restored.residue_pair.native} == set(required)
    for metric in required:
        assert_exact(restored.residue_pair.metrics[metric], original.residue_pair.metrics[metric])
    for name in ("overall", "per_residue", "origins", "availability", "artifacts"):
        assert_exact(getattr(restored, name), getattr(original, name))
    assert_exact(restored.residue_pair.origins, original.residue_pair.origins)
    assert_exact(vars(scores), vars(original))
    if "contact_probs" not in required:
        assert restored.contact_probs is None
    else:
        assert_exact(restored.contact_probs, scores.contact_probs)
    if not required:
        assert reduced.size_bytes < full.size_bytes / 4
        assert not any(array.ndim == 2 for array in reduced.arrays())
    for metric in ("pae", "pde"):
        if metric not in required:
            assert getattr(restored, metric) is None


def test_retention_options_reach_nested_scores_and_cycles_remain_rejected(tmp_path):
    scores = rich_scores(tmp_path)
    child = scores.clone()
    scores.candidate_scores = [child]
    data = RecordingDataStore()
    blob = snapshot_scores(scores, data, retain_legacy_projection=False, retain_pair_matrices=False)
    restored = restore_scores(blob, data, tmp_path, preserve_paths=True)
    assert restored.candidate_scores[0].residue_pair.native == ()
    assert restored.candidate_scores[0].residue_pair.metrics == {}
    assert not any(array.ndim == 2 for array in data.arrays())
    scores.candidate_scores = [scores]
    with pytest.raises(UnsupportedNativeScoresState, match="cycle"):
        snapshot_scores(scores, DataStore(), retain_pair_matrices=False)


@pytest.mark.parametrize("missing", ["scoped_score_contract", "complex_paths", "names"])
def test_compact_layout_rejects_missing_required_fields(tmp_path, missing):
    data = DataStore()
    blob = snapshot_scores(rich_scores(tmp_path), data, retain_legacy_projection=False)
    envelope = data.get(blob, NATIVE_SCORES_ENVELOPE_CODEC)
    broken = data.put(replace(envelope, fields=tuple(row for row in envelope.fields if row.name != missing)),
                      NATIVE_SCORES_ENVELOPE_CODEC)
    with pytest.raises(UnsupportedNativeScoresState):
        restore_scores(broken, data, tmp_path, preserve_paths=True)


@pytest.mark.parametrize("suffix", [".cif", ".pdb", ""])
def test_restore_deduplicates_across_snapshots_and_preserves_provenance(tmp_path, monkeypatch, suffix):
    data = DataStore()
    content = b"data_shared\n# identical bytes across steps\n"
    originals, blobs = [], []
    for step in range(2):
        source = tmp_path / f"step-{step}{suffix}"
        source.write_bytes(content)
        scores = Scores(names=["A"], complex_paths={"A": source}, producer=f"producer-{step}")
        scores.derived_structures = [DerivedStructure(source, source, f"operation-{step}")]
        originals.append(scores)
        blobs.append(snapshot_scores(scores, data, retain_legacy_projection=False))
    calls = []
    monkeypatch.setattr(native_scores.os, "fsync", calls.append)
    destination = tmp_path / "structures"
    restored = [restore_scores(blob, data, destination, deduplicate_structures=True, sync_files=False)
                for blob in blobs]
    files = list(destination.iterdir())
    assert len(files) == 1
    assert files[0].name == hashlib.sha256(content).hexdigest() + (suffix or ".cif")
    assert files[0].read_bytes() == content
    assert restored[0].complex_paths == restored[1].complex_paths == {"A": files[0]}
    assert calls == []
    for blob, original, observed in zip(blobs, originals, restored, strict=True):
        envelope = data.get(blob, NATIVE_SCORES_ENVELOPE_CODEC)
        assert envelope.structures[0].original_path == original.complex_paths["A"].as_posix()
        assert_exact(observed.artifacts.origins, original.artifacts.origins)
        assert_exact(observed.origins, original.origins)
        assert_exact(observed.derived_structures, original.derived_structures)
    assert restored[0].origins != restored[1].origins
    files[0].write_bytes(b"tampered")
    with pytest.raises(FileExistsError, match="different data"):
        restore_scores(blobs[0], data, destination, deduplicate_structures=True, sync_files=False)


def test_sample_artifacts_deduplicate_without_collapsing_request_or_source_identity(tmp_path):
    data = DataStore()
    scores = rich_scores(tmp_path)
    first = scores.artifacts.samples[0]
    alias = tmp_path / "different-name.cif"
    alias.write_bytes(first.path.read_bytes())
    second = replace(first, path=alias, request_id="request-two", sample=SampleKey("diffusion:1", 19))
    scores.artifacts.samples += (second,)
    scores.artifacts.sources += (SourceStructure(second, StructureCoordinate.read(alias), "generated"),)
    blob = snapshot_scores(scores, data, retain_legacy_projection=False)
    destination = tmp_path / "restored"
    restored = restore_scores(blob, data, destination, deduplicate_structures=True, sync_files=False)
    files = list((destination / "samples").iterdir())
    assert len(files) == 1
    assert all(artifact.path == files[0] for artifact in restored.artifacts.samples)
    assert files[0].name == hashlib.sha256(first.path.read_bytes()).hexdigest() + ".cif"
    assert restored.artifacts.samples[0].request_id != restored.artifacts.samples[1].request_id
    assert restored.artifacts.samples[0].sample != restored.artifacts.samples[1].sample
    for original, observed in zip(scores.artifacts.sources, restored.artifacts.sources, strict=True):
        assert_exact(observed.coordinate, original.coordinate)
        assert observed.kind == original.kind
        assert observed.artifact.request_id == original.artifact.request_id
        assert observed.artifact.sample == original.artifact.sample
        observed.verify()
    assert_exact(restored.artifacts.selected_predictions, scores.artifacts.selected_predictions)
    assert_exact(restored.artifacts.origins, scores.artifacts.origins)
    assert_exact(restored.derived_structures, scores.derived_structures)
    files[0].write_bytes(b"tampered sample")
    with pytest.raises(FileExistsError, match="different data"):
        restore_scores(blob, data, destination, deduplicate_structures=True, sync_files=False)


def test_default_restore_layout_and_durable_write_remain_compatible(tmp_path, monkeypatch):
    scores = rich_scores(tmp_path)
    data = DataStore()
    blob = snapshot_scores(scores, data)
    calls = []
    monkeypatch.setattr(native_scores.os, "fsync", calls.append)
    restored = restore_scores(blob, data, tmp_path / "legacy")
    assert restored.complex_paths["A"].name == "A-original.cif"
    sample = restored.artifacts.samples[0].path
    assert sample.name == "original.cif"
    assert sample.parent.parent.name == "samples"
    assert len(calls) == 2
    # Existing exact files are reused without another write/fsync.
    restore_scores(blob, data, tmp_path / "legacy")
    assert len(calls) == 2


def test_preserve_paths_overrides_dedup_and_still_verifies_original_bytes(tmp_path, monkeypatch):
    scores = rich_scores(tmp_path)
    data = DataStore()
    blob = snapshot_scores(scores, data, retain_legacy_projection=False)
    calls = []
    monkeypatch.setattr(native_scores.os, "fsync", calls.append)
    destination = tmp_path / "unused"
    restored = restore_scores(blob, data, destination, preserve_paths=True,
                              deduplicate_structures=True, sync_files=False)
    assert_exact(vars(restored), vars(scores))
    assert not destination.exists()
    assert calls == []
    scores.complex_paths["A"].write_bytes(b"changed source")
    with pytest.raises(ValueError, match="changed or are missing"):
        restore_scores(blob, data, destination, preserve_paths=True, deduplicate_structures=True)


def test_frozen_capture_reuses_one_content_addressed_cif_and_preserves_raw(tmp_path, af3_publication):
    evaluator, inputs, _control = af3_publication
    data = DataStore(tmp_path / "blobs")
    directory = tmp_path / "shared-frozen"
    plan = mixed_requests(tuple(inputs), "interface", left=({"chain": "A"},),
                          right=({"chain": "B"},), quantity="ipae", direction="left_to_right")
    captured = [capture_frozen_af3(evaluator, inputs, {}, request_id=f"request-{step}",
                                   directory=directory, data=data,
                                   mixed_plan=plan,
                                   deduplicate_structures=True, sync_files=False)
                for step in range(2)]
    assert captured[0].complex_paths == captured[1].complex_paths
    files = list(directory.iterdir())
    assert len(files) == 1
    assert files[0].suffix == ".cif"
    assert files[0].stem == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert not (directory / "frozen-af3-structures").exists()
    for index, scores in enumerate(captured):
        evidence = read_configured_frozen_af3_evidence(scores, data, request_id=f"request-{index}")
        assert evidence.base.request_id == f"request-{index}"
        assert len(evidence.base.states[0].samples) == 2
        blob = snapshot_scores(scores, data, retain_legacy_projection=False)
        restored = cold_restore(blob, data, tmp_path / "restored", deduplicate_structures=True, sync_files=False)
        assert restored.frozen_af3_raw == scores.frozen_af3_raw
        read_configured_frozen_af3_evidence(restored, data, request_id=f"request-{index}")


def test_sidecars_sync_only_controls_fsync_and_keeps_exact_manifest(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    root.mkdir()
    nested = root / "nested"
    nested.mkdir()
    contents = {root / "confidence.json": b'{"ptm":0.75}', nested / "model.cif": b"data_model\n"}
    for path, content in contents.items():
        path.write_bytes(content)
    expected = [{"path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
                 "size_bytes": len(content)} for path, content in sorted(contents.items())]
    calls = []
    monkeypatch.setattr(worker.os, "fsync", calls.append)
    assert worker._sidecars(root, sync=False) == expected
    assert calls == []
    assert worker._sidecars(root, sync=True) == expected
    assert len(calls) == 4  # Two files and two directories.


def test_worker_dispatch_carries_retention_and_skips_only_sidecar_sync(session, monkeypatch):
    owner, _calls, _args = session
    owner.sync_sidecars = False
    owner.deduplicate_structures = True
    owner.structure_store = owner.root / "shared-structures"
    owner.snapshot_options = dict(retain_legacy_projection=False, retain_pair_matrices=False,
                                  required_pair_metrics=("pae",))
    captured, sidecar_sync, snapshot_options, durable = [], [], [], []
    original_capture, original_sidecars = worker._prediction_capture, worker._sidecars
    original_snapshot, original_complete = worker.snapshot_scores, worker._complete

    def capture(*args, **kwargs):
        captured.append((args, kwargs))
        return original_capture(*args, **kwargs)

    def sidecars(*args, **kwargs):
        sidecar_sync.append(kwargs.get("sync", False))
        return original_sidecars(*args, **kwargs)

    def snapshot(*args, **kwargs):
        snapshot_options.append(kwargs)
        return original_snapshot(*args, **kwargs)

    def complete(*args):
        durable.append(args[0])
        return original_complete(*args)

    monkeypatch.setattr(worker, "_prediction_capture", capture)
    monkeypatch.setattr(worker, "_sidecars", sidecars)
    monkeypatch.setattr(worker, "snapshot_scores", snapshot)
    monkeypatch.setattr(worker, "_complete", complete)
    task = _task(session)
    receipt = worker.execute(task)
    assert captured[0][0][2] == owner.structure_store
    assert captured[0][1] == {"deduplicate_structures": True, "sync_files": False}
    assert len(snapshot_options) == 2
    assert all(options == owner.snapshot_options for options in snapshot_options)
    assert sidecar_sync and not any(sidecar_sync)
    assert len(durable) == 2
    assert (owner.receipts / (task["_request_hash"] + ".issued.json")).is_file()
    restored = restore_scores(worker._blob(receipt["raw_scores"]), owner.data,
                              owner.root / "verify", preserve_paths=True)
    assert restored.worker_test_extension


def test_worker_frozen_dispatch_passes_all_plans_to_existing_capture(tmp_path, monkeypatch):
    import astrolabe.design.configured_frozen_af3 as frozen

    observed = []
    sentinel = object()

    def capture(*args, **kwargs):
        observed.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(frozen, "capture_frozen_af3", capture)
    inputs = {"A": type("Fold", (), {"chains": ("A", "B")})()}
    plans = ({"A": ()}, ("contact",), ("region",), ("mixed",), ("summary",))
    callback = worker._prediction_capture(
        "frozen", DataStore(), tmp_path, "request", plans, "samples",
        deduplicate_structures=True, sync_files=False,
    )["capture"]
    assert callback("evaluator", inputs, {}) is sentinel
    options = observed[0][1]
    assert options["directory"] == tmp_path
    assert options["deduplicate_structures"] is True
    assert options["sync_files"] is False
    assert options["protein_ipsae2"] is True
    assert tuple(options[key] for key in ("required_queries", "contact_plan", "region_plan",
                                         "mixed_plan", "summary_plan")) == plans
    assert options["sample_plan"] == "samples"

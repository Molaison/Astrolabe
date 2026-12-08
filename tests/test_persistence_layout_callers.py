from pathlib import Path
from types import SimpleNamespace

import pytest

from astrolabe.design import default_confidence, portable_native_builder, trajectory_recovery
from astrolabe.design.retention import PersistenceLayout
from astrolabe.design.types import Blob, Key
from astrolabe.posthoc.refold_receipts import RefoldReceiptSlot
from astrolabe.design.beam.rna_prepared import prepared_index


def test_migrated_callers_resolve_the_canonical_output_paths(tmp_path, monkeypatch):
    output = tmp_path / "run"
    layout = PersistenceLayout.for_output(output)

    assert prepared_index(output) == layout.framework_root / "rna" / "prepared.json"
    assert (output / trajectory_recovery.JOURNAL_DIR) == layout.trajectory_root
    assert portable_native_builder._prepare_manifest_path(output) == (
        layout.framework_root / "portable-native" / "prepared.json"
    )
    assert portable_native_builder._resume_paths(output) == (
        output / "config.yaml",
        output / "provenance.json",
        layout.journal_path,
        layout.framework_root / "portable-native" / "prepared.json",
    )

    slot = RefoldReceiptSlot(output, "af3", 2, "AB")
    assert slot.directory == (
        layout.framework_root / "refold" / "af3" / "step_002_AB"
    )

    raw = SimpleNamespace(request_id="layout-check", plan_identity=Key("plan"))
    reference = Blob(Key("raw"), "confidence/v1")
    default_confidence.write_default_confidence_pointer(output, reference, raw)
    pointer_path = (
        layout.framework_root
        / "default-confidence"
        / "layout-check.json"
    )
    assert pointer_path == (
        layout.framework_root
        / "default-confidence"
        / f"{default_confidence._pointer_name(raw.request_id)}.json"
    )

    class CapturedStoreRoot(RuntimeError):
        pass

    roots = []

    class CapturingStore:
        def __init__(self, root):
            roots.append(Path(root))

        def register(self, codec):
            pass

        def get(self, reference, codec):
            raise CapturedStoreRoot

    monkeypatch.setattr(default_confidence, "DataStore", CapturingStore)
    pointer_path.write_text(
        '{"schema":"' + default_confidence.DEFAULT_CONFIDENCE_SCHEMA
        + '","store":"trajectory","raw":{"digest":"raw","codec":"confidence/v1"}}'
    )
    with pytest.raises(CapturedStoreRoot):
        default_confidence.read_default_confidence(pointer_path)
    assert roots == [layout.trajectory_root / "data"]


def test_architecture_ratchet_has_no_hidden_roots_in_migrated_callers():
    from scripts.validation.architecture_ratchet import collect_metrics

    _metrics, details = collect_metrics()
    migrated = {
        "astrolabe/design/beam/protein_beam.py",
        "astrolabe/design/beam/protein_beam_recovery.py",
        "astrolabe/design/beam/rna_beam.py",
        "astrolabe/design/beam/rna_prepared.py",
        "astrolabe/posthoc/refold_receipts.py",
        "astrolabe/design/portable_native_builder.py",
        "astrolabe/design/default_confidence.py",
        "astrolabe/design/trajectory_recovery.py",
        "astrolabe/experimental/candidate_batch_runner.py",
    }
    assert not {
        hit for hit in details["hidden_runtime_root_literals"]
        if hit.split(":", 1)[0] in migrated
    }

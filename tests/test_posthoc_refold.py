from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from astrolabe.posthoc import refold_receipts


_REAL_SELECTED_ASSET_RECORD = refold_receipts.selected_asset_record
_REAL_NUMERIC_SOURCE_RECORD = refold_receipts.numeric_source_record
_REAL_SLOT_COMPLETE = refold_receipts.RefoldReceiptSlot.complete


@pytest.fixture(autouse=True)
def _fast_posthoc_receipt_identity(monkeypatch):
    """Keep fake-model tests bounded by real paid assets."""

    def selected_asset_record(*, backend, selected_config):
        payload = json.dumps(
            selected_config,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return {
            "schema": "test.refold-assets/v1",
            "complete": True,
            "components": [
                {
                    "role": f"evaluator:{backend}",
                    "type": backend,
                    "state": "hashed",
                    "detail": None,
                }
            ],
            "files": [
                {
                    "role": f"evaluator:{backend}",
                    "path": f"test://{backend}",
                    "sha256": digest,
                    "size_bytes": len(payload),
                }
            ],
        }

    monkeypatch.setattr(
        refold_receipts,
        "selected_asset_record",
        selected_asset_record,
    )
    monkeypatch.setattr(
        refold_receipts,
        "numeric_source_record",
        lambda backend, repo_root=None: {
            "schema": "test.refold-source/v1",
            "backend": backend,
            "files": [],
        },
    )

    def complete_with_test_outputs(self, *, identity, output_roots, sample_evidence=None):
        if self.backend == "af3":
            marker = (
                self.run_dir
                / "raw_model_results"
                / "alphafold3"
                / f"step_{self.step:03d}_{self.oligo}"
                / f"step_{self.step:03d}_{self.oligo}_summary_confidences.json"
            )
            structure = (
                self.run_dir
                / "structures"
                / f"step_{self.step:03d}_{self.oligo}_model.cif"
            )
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("{}\n", encoding="utf-8")
            structure.parent.mkdir(parents=True, exist_ok=True)
            structure.write_text("data_test\n#\n", encoding="utf-8")
        else:
            base = (
                self.run_dir
                / "raw_model_results"
                / "protenix"
                / f"step_{self.step:03d}"
                / self.oligo
                / "seed_1"
                / "predictions"
            )
            base.mkdir(parents=True, exist_ok=True)
            (base / "test_summary_confidence_sample_0.json").write_text(
                "{}\n",
                encoding="utf-8",
            )
        return _REAL_SLOT_COMPLETE(
            self,
            identity=identity,
            output_roots=output_roots,
            sample_evidence=sample_evidence,
        )

    monkeypatch.setattr(
        refold_receipts.RefoldReceiptSlot,
        "complete",
        complete_with_test_outputs,
    )


def _write_source_receipt(
    item: dict,
    *,
    backend: str = "af3",
    real_assets: bool = False,
) -> None:
    from omegaconf import OmegaConf

    from astrolabe.posthoc import refold

    source_run_dir = Path(item["src_run_dir"]).resolve()
    config_path = source_run_dir / "config.yaml"
    cfg = OmegaConf.load(config_path)
    selected_config = refold._load_eval_subcfg(
        cfg,
        "alphafold3" if backend == "af3" else "protenix",
    )
    runtime_config = refold._load_refold_runtime_overrides(cfg)
    input_context = refold._load_refold_input_context(cfg, item=item)
    homologies = refold._resolve_homology_value(
        v=item.get("homologies") or {},
        relpath_base=None,
        path_maps=(),
        require_abs=True,
    )
    selected_asset_record = (
        _REAL_SELECTED_ASSET_RECORD
        if real_assets
        else refold_receipts.selected_asset_record
    )
    numeric_source_record = (
        _REAL_NUMERIC_SOURCE_RECORD
        if real_assets
        else refold_receipts.numeric_source_record
    )
    identity = refold_receipts.build_scientific_identity(
        backend=backend,
        item={**item, "_receipt_seed": int(cfg.seed)},
        config_path=config_path,
        selected_config=selected_config,
        compiled_input_context=input_context,
        runtime_config=runtime_config,
        homologies=homologies,
        asset_record=selected_asset_record(
            backend=backend,
            selected_config=selected_config,
        ),
        numeric_source=numeric_source_record(
            backend,
            repo_root=Path(__file__).resolve().parents[1],
        ),
    )
    slot = refold_receipts.RefoldReceiptSlot(
        source_run_dir,
        backend,
        int(item["step"]),
        str(item["oligo"]),
    )
    with slot.lock():
        slot.issue(identity, origin="inference")
        _REAL_SLOT_COMPLETE(
            slot,
            identity=identity,
            output_roots=refold._backend_output_roots(
                source_run_dir,
                backend=backend,
                step=int(item["step"]),
                oligo=str(item["oligo"]),
            ),
        )


def _write_af3_source_outputs(item: dict) -> None:
    source = Path(item["src_run_dir"])
    stem = f"step_{item['step']:03d}_{item['oligo']}"
    marker = source / "raw_model_results" / "alphafold3" / stem / f"{stem}_summary_confidences.json"
    structure = source / "structures" / f"{stem}_model.cif"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}\n", encoding="utf-8")
    structure.parent.mkdir(parents=True, exist_ok=True)
    structure.write_text("data_source\n#\n", encoding="utf-8")


def _posthoc_af3_case(tmp_path: Path) -> tuple[Path, Path, dict]:
    source = tmp_path / "source" / "task_a" / "001_run"
    _write_refold_af3_config(source / "config.yaml")
    item = {
        "task": "task_a",
        "run": "001_run",
        "step": 0,
        "oligo": "A",
        "src_run_dir": str(source),
        "src_config": str(source / "config.yaml"),
        "seqs": {"A": "AAAA"},
        "types": {"A": "protein"},
        "homologies": {"A": None},
        "needed_evaluators": ["af3"],
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(item) + "\n", encoding="utf-8")
    return manifest, tmp_path / "refold_runs", item


def _install_fake_af3(monkeypatch) -> dict[str, int]:
    from types import SimpleNamespace

    calls = {"construct": 0, "evaluate": 0}

    class FakeAF3:
        def evaluate(self, _inputs, runtime_config=None, *, observe_output=None):
            calls["evaluate"] += 1
            return SimpleNamespace(
                iptm={"A": [0.8]},
                ptm={"A": [0.7]},
                plddt={"A": [0.9]},
            )

    def construct(_cfg, _out_root, oligo_names):
        calls["construct"] += 1
        assert oligo_names == ["A"]
        return {"Alphafold3": FakeAF3()}

    monkeypatch.setattr(
        "astrolabe.posthoc.refold.construct_evaluators",
        construct,
    )
    return calls


def test_run_refold_restores_cyclization_and_nonstandard_inputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from astrolabe.core import global_config
    from astrolabe.posthoc.refold import run_refold

    manifest_path, out_root, item = _posthoc_af3_case(tmp_path)
    item["seqs"]["A"] = "A[S5]AAAA[R8]A"
    item["nonstandard_residues"] = {
        "aliases": {
            "S5": {
                "ccd_id": "AS5",
                "parent_aa": "A",
                "atom_names": "SC5 SC4 SC3 SC2 SC1 CA N CB C O OXT".split(),
                "source": {"format": "smiles", "value": "C=CCCC[C@](N)(C)C(=O)O"},
            },
            "R8": {
                "ccd_id": "VR8",
                "parent_aa": "A",
                "atom_names": "SC8 SC7 SC6 SC5 SC4 SC3 SC2 SC1 CA N CB C O OXT".split(),
                "source": {"format": "smiles", "value": "C=CCCCCCC[C@@](N)(C)C(=O)O"},
            },
        },
    }
    item["cyclization"] = {
        "bonds": [
            {
                "a": {"proto": "A", "pos": 2, "aa": "A", "atom": "SC5", "residue": "S5"},
                "b": {"proto": "A", "pos": 7, "aa": "A", "atom": "SC8", "residue": "R8"},
                "order": "single",
                "target_distance": 1.54,
                "signal_mode": "both",
            }
        ],
        "encoding": {"scope": "all_bonds"},
        "signal_mode": "bond_only",
    }
    manifest_path.write_text(json.dumps(item) + "\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def _construct_standard_input(oligo_names, seed):
        from astrolabe.utils.base import construct_standard_input

        inputs = construct_standard_input(oligo_names, seed)
        fold_input = inputs["A"]
        captured["bonded_atom_pairs"] = fold_input.bonded_atom_pairs
        captured["cyclic_relative_patches"] = fold_input.cyclic_relative_patches
        captured["user_ccd"] = fold_input.user_ccd
        captured["ptm_dict"] = dict(global_config.protomers["A"].ptm_dict)
        return inputs

    monkeypatch.setattr(
        "astrolabe.posthoc.refold.construct_standard_input",
        _construct_standard_input,
    )
    monkeypatch.setattr(
        "astrolabe.posthoc.refold._merge_backend_metrics_into_rows",
        lambda **_kwargs: None,
    )

    class _FakeAF3Evaluator:
        def evaluate(self, _inputs, runtime_config=None, *, observe_output=None):
            return SimpleNamespace(
                iptm={"A": [0.81]},
                ptm={"A": [0.72]},
                plddt={"A": [0.9]},
            )

    monkeypatch.setattr(
        "astrolabe.posthoc.refold.construct_evaluators",
        lambda _cfg, _out_root, oligo_names: {"Alphafold3": _FakeAF3Evaluator()},
    )

    summary = run_refold(
        manifest_jsonl=manifest_path,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert summary["failed"] == 0
    assert summary["ran_af3"] == 1
    assert captured["bonded_atom_pairs"] == [(("A", 2, "SC5"), ("A", 7, "SC8"))]
    assert captured["cyclic_relative_patches"]
    assert "data_AS5" in str(captured["user_ccd"])
    assert captured["ptm_dict"] == {1: "AS5", 6: "VR8"}



def test_run_refold_does_not_reuse_source_outputs_when_external_config_differs(
    tmp_path: Path, monkeypatch
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    _write_af3_source_outputs(item)
    _write_source_receipt(item)
    calls = _install_fake_af3(monkeypatch)

    control = run_refold(
        manifest_jsonl=manifest, out_root=tmp_path / "control", evaluators=["af3"]
    )
    assert control["reused_af3"] == 1
    assert calls == {"construct": 0, "evaluate": 0}

    external_cfg = tmp_path / "external.yaml"
    _write_refold_af3_config(external_cfg, model_dir="/tmp/other-af3")
    changed = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
        config_yaml=external_cfg,
    )

    assert changed["failed"] == 0
    assert changed["reused_af3"] == 0
    assert changed["ran_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}


def test_source_receipt_identity_conflict_runs_target_without_reuse(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    _write_af3_source_outputs(item)
    _write_source_receipt(item)
    item["seqs"]["A"] = "CCCC"
    manifest.write_text(json.dumps(item) + "\n", encoding="utf-8")
    calls = _install_fake_af3(monkeypatch)

    summary = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert summary["failed"] == 0
    assert summary["reused_af3"] == 0
    assert summary["ran_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}
    with (out_root / "task_a" / "001_run" / "scores.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        row = next(csv.DictReader(handle))
    assert "source receipt did not prove the target scientific identity" in row["note"]


def test_source_issued_receipt_without_terminal_proof_stops_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    _write_af3_source_outputs(item)
    source = Path(item["src_run_dir"])
    _write_source_receipt(item)
    receipt_path = (
        source
        / ".framework"
        / "refold"
        / "af3"
        / "step_000_A"
        / "receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["status"] = "issued"
    receipt.pop("outputs")
    receipt.pop("completed_unix_s")
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    calls = _install_fake_af3(monkeypatch)

    summary = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    target = out_root / "task_a" / "001_run"
    assert summary["failed"] == 1
    assert summary["ran_af3"] == 0
    assert calls == {"construct": 0, "evaluate": 0}
    assert not (
        target
        / ".framework"
        / "refold"
        / "af3"
        / "step_000_A"
        / "receipt.json"
    ).exists()
    failure = json.loads(
        Path(summary["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert "issued without a terminal receipt" in failure["error"]


def test_source_slot_lock_contention_abandons_reuse_and_runs_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    _write_af3_source_outputs(item)
    source = Path(item["src_run_dir"])
    _write_source_receipt(item)
    slot = refold_receipts.RefoldReceiptSlot(source, "af3", 0, "A")
    ready = threading.Event()
    release = threading.Event()

    def hold_source_slot() -> None:
        with slot.lock():
            ready.set()
            release.wait(10)

    owner = threading.Thread(target=hold_source_slot)
    owner.start()
    assert ready.wait(5)
    calls = _install_fake_af3(monkeypatch)
    try:
        summary = run_refold(
            manifest_jsonl=manifest,
            out_root=out_root,
            evaluators=["af3"],
        )
    finally:
        release.set()
        owner.join(timeout=5)

    assert not owner.is_alive()
    assert summary["failed"] == 0
    assert summary["reused_af3"] == 0
    assert summary["ran_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}
    with (out_root / "task_a" / "001_run" / "scores.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        row = next(csv.DictReader(handle))
    assert "source receipt slot could not be locked" in row["note"]


def test_run_refold_does_not_reuse_source_protenix_outputs_when_binding_site_differs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    src_run_dir = tmp_path / "source" / "task_a" / "001_run"
    pred_dir = (
        src_run_dir
        / "raw_model_results"
        / "protenix"
        / "step_000"
        / "AB"
        / "seed_1"
        / "predictions"
    )
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "AB_seed_1_summary_confidence_sample_0.json").write_text("{}\n", encoding="utf-8")

    from omegaconf import OmegaConf

    src_config = src_run_dir / "config.yaml"
    cfg = OmegaConf.create({
        "seed": 1,
        "binding_site": {"AB": {"binder": "A", "target": "B:5,6", "mode": "pocket"}},
        "evaluator": {
            "evaluator_terms": {"Protenix": {"_type": "protenix"}},
            "protenix": {"load_checkpoint_path": "/tmp/protenix_default.pt"},
        },
    })
    OmegaConf.save(cfg, src_config)
    item = {
        "task": "task_a",
        "run": "001_run",
        "step": 0,
        "oligo": "AB",
        "src_run_dir": str(src_run_dir),
        "src_config": str(src_config),
        "seqs": {"A": "AAAAAA", "B": "CCCCCC"},
        "types": {"A": "protein", "B": "protein"},
        "homologies": {"A": None, "B": None},
        "needed_evaluators": ["protenix"],
    }
    _write_source_receipt(item, backend="protenix")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    external_cfg = tmp_path / "external.yaml"
    cfg.binding_site.AB.target = "B:5"
    OmegaConf.save(cfg, external_cfg)

    monkeypatch.setattr("astrolabe.posthoc.refold._merge_backend_metrics_into_rows", lambda **_: None)

    calls = {"construct": 0}

    class _FakeProtenixEvaluator:
        def evaluate(self, _inputs, runtime_config=None, *, observe_output=None):
            return None

    def _construct_evaluators(_cfg, _out_root, oligo_names):
        calls["construct"] += 1
        assert oligo_names == ["AB"]
        return {"Protenix": _FakeProtenixEvaluator()}

    monkeypatch.setattr("astrolabe.posthoc.refold.construct_evaluators", _construct_evaluators)

    control = run_refold(
        manifest_jsonl=manifest_path,
        out_root=tmp_path / "control",
        evaluators=["protenix"],
    )
    assert control["reused_protenix"] == 1
    assert calls["construct"] == 0

    summary = run_refold(
        manifest_jsonl=manifest_path,
        out_root=tmp_path / "refold_runs",
        evaluators=["protenix"],
        config_yaml=external_cfg,
    )

    assert summary["failed"] == 0
    assert summary["reused_protenix"] == 0
    assert summary["ran_protenix"] == 1
    assert calls["construct"] == 1


def test_run_refold_parallel_separates_outputs_for_distinct_source_runs_with_same_task_and_run(
    tmp_path: Path,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    model_dir = tmp_path / "af3-model"
    model_dir.mkdir()
    (model_dir / "weights.bin").write_bytes(b"af3")
    source_a = tmp_path / "source" / "seed_1" / "task_a" / "001_run"
    source_b = tmp_path / "source" / "seed_2" / "task_a" / "001_run"
    items = []
    for source, seqs in (
        (source_a, {"A": "AAAA", "B": "BBBB"}),
        (source_b, {"A": "CCCC", "B": "DDDD"}),
    ):
        config_path = source / "config.yaml"
        _write_refold_af3_config(config_path, model_dir=str(model_dir))
        item = {
            "task": "task_a",
            "run": "001_run",
            "step": 0,
            "oligo": "AB",
            "src_run_dir": str(source),
            "src_config": str(config_path),
            "seqs": seqs,
            "types": {"A": "protein", "B": "protein"},
            "homologies": {"A": None, "B": None},
            "needed_evaluators": ["af3"],
        }
        _write_af3_source_outputs(item)
        _write_source_receipt(item, real_assets=True)
        items.append(item)

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8"
    )

    summary = run_refold(
        manifest_jsonl=manifest_path,
        out_root=tmp_path / "refold_runs",
        evaluators=["af3"],
        workers=2,
    )

    scores_paths = sorted((tmp_path / "refold_runs" / "task_a").rglob("scores.csv"))
    run_dir_names = {path.parent.name for path in scores_paths}
    assert summary["failed"] == 0
    assert summary["reused_af3"] == 2
    assert summary["workers"] == 2
    assert len(scores_paths) == 2
    assert len(run_dir_names) == 2
    assert any("seed_1" in name for name in run_dir_names)
    assert any("seed_2" in name for name in run_dir_names)

    observed_sources = set()
    for scores_path in scores_paths:
        with scores_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        observed_sources.add(rows[0]["src_run_dir"])

    assert observed_sources == {str(source_a), str(source_b)}

    receipts = {
        path.parent.name: path.parent / ".framework/refold/af3/step_000_AB/receipt.json"
        for path in scores_paths
    }
    before = {path: path.read_bytes() for path in (*scores_paths, *receipts.values())}
    assert all(json.loads(before[path])["status"] == "completed" for path in receipts.values())

    cached = run_refold(
        manifest_jsonl=manifest_path, out_root=tmp_path / "refold_runs",
        evaluators=["af3"], workers=2,
    )
    assert cached["failed"] == cached["ran_af3"] == cached["reused_af3"] == 0
    assert cached["receipt_cache_hits_af3"] == 2
    assert {path: path.read_bytes() for path in before} == before

    items[0]["seqs"]["A"] = "GGGG"
    manifest_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )
    conflicted = run_refold(
        manifest_jsonl=manifest_path,
        out_root=tmp_path / "refold_runs",
        evaluators=["af3"],
        workers=2,
    )

    assert conflicted["failed"] == 1
    assert conflicted["ran_af3"] == 0
    assert conflicted["reused_af3"] == 0
    assert conflicted["receipt_cache_hits_af3"] == 1
    failure = json.loads(
        Path(conflicted["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert failure["reason"] == "refold_receipt_conflict"
    assert "scientific identity" in failure["error"]

    items[0]["seqs"]["A"] = "AAAA"
    manifest_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )
    issued_path = next(path for name, path in receipts.items() if "seed_1" in name)
    issued_receipt = json.loads(issued_path.read_text(encoding="utf-8"))
    issued_receipt["status"] = "issued"
    issued_receipt.pop("outputs")
    issued_receipt.pop("completed_unix_s")
    issued_path.write_text(json.dumps(issued_receipt), encoding="utf-8")

    stopped = run_refold(
        manifest_jsonl=manifest_path,
        out_root=tmp_path / "refold_runs",
        evaluators=["af3"],
        workers=2,
    )

    assert stopped["failed"] == 1
    assert stopped["ran_af3"] == 0
    assert stopped["receipt_cache_hits_af3"] == 1
    assert stopped["evaluator_cache_misses"] == 0
    stopped_failure = json.loads(
        Path(stopped["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert "issued without a terminal receipt" in stopped_failure["error"]

    issued_path.write_bytes(before[issued_path])
    legacy = tmp_path / "refold_runs" / "_parallel_workers" / "worker_1.out"
    legacy.mkdir()
    with pytest.raises(
        refold_receipts.RefoldReceiptConflict,
        match="legacy temporary-output layout",
    ):
        run_refold(
            manifest_jsonl=manifest_path,
            out_root=tmp_path / "refold_runs",
            evaluators=["af3"],
            workers=2,
        )


def _write_refold_af3_config(path: Path, *, model_dir: str = "/tmp/af3") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "seed: 1",
                "evaluator:",
                "  evaluator_terms:",
                "    AF3Alias:",
                "      _type: alphafold3",
                "  alphafold3:",
                f"    model_dir: {model_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_run_refold_rejects_unknown_backend_before_creating_output(
    tmp_path: Path,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "task": "dummy_task",
                "run": "001_run",
                "step": 1,
                "oligo": "AB",
                "seqs": {"A": "ACDE", "B": "FGHI"},
                "types": {"A": "protein", "B": "protein"},
                "homologies": {"A": None, "B": None},
                "src_run_dir": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_root = tmp_path / "refold_runs"

    with pytest.raises(ValueError, match="Unsupported refold backend"):
        run_refold(
            manifest_jsonl=manifest_path,
            out_root=out_root,
            evaluators=["esmfold"],
            dry_run=True,
        )

    assert not out_root.exists()


def test_completed_receipt_reuses_only_identical_scientific_inputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    calls = _install_fake_af3(monkeypatch)
    first = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )
    assert first["ran_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}
    scores_path = out_root / "task_a" / "001_run" / "scores.csv"
    scores_before = scores_path.read_bytes()

    second = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )
    assert second["failed"] == 0
    assert second["skipped"] == 1
    assert second["receipt_cache_hits_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}
    assert scores_path.read_bytes() == scores_before

    run_dir = out_root / "task_a" / "001_run"
    marker = (
        run_dir
        / "raw_model_results"
        / "alphafold3"
        / "step_000_A"
        / "step_000_A_summary_confidences.json"
    )
    before = marker.read_bytes()
    item["seqs"]["A"] = "CCCC"
    manifest.write_text(json.dumps(item) + "\n", encoding="utf-8")
    changed = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert changed["failed"] == 1
    assert changed["ran_af3"] == 0
    assert calls == {"construct": 1, "evaluate": 1}
    assert marker.read_bytes() == before
    failure = json.loads(
        Path(changed["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert failure["reason"] == "refold_receipt_conflict"
    assert "scientific identity" in failure["error"]


def test_same_path_config_change_rejects_stale_target_receipt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    calls = _install_fake_af3(monkeypatch)
    first = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )
    assert first["failed"] == 0

    config_path = Path(item["src_config"])
    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "# changed in place\n",
        encoding="utf-8",
    )
    changed = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert changed["failed"] == 1
    assert changed["ran_af3"] == 0
    assert calls == {"construct": 1, "evaluate": 1}


def test_same_path_weight_change_rejects_target_receipt_before_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    model_dir = tmp_path / "af3-model"
    model_dir.mkdir()
    weights = model_dir / "af3.bin"
    weights.write_bytes(b"weights-v1")
    _write_refold_af3_config(
        Path(item["src_config"]),
        model_dir=str(model_dir),
    )
    monkeypatch.setattr(
        refold_receipts,
        "selected_asset_record",
        _REAL_SELECTED_ASSET_RECORD,
    )
    calls = _install_fake_af3(monkeypatch)
    first = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )
    assert first["failed"] == 0

    weights.write_bytes(b"weights-v2")
    changed = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert changed["failed"] == 1
    assert changed["ran_af3"] == 0
    assert calls == {"construct": 1, "evaluate": 1}


def test_target_marker_without_receipt_is_an_explicit_conflict(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    run_dir = out_root / "task_a" / "001_run"
    marker = (
        run_dir
        / "raw_model_results"
        / "alphafold3"
        / "step_000_A"
        / "step_000_A_summary_confidences.json"
    )
    marker.parent.mkdir(parents=True)
    marker.write_text("{}\n", encoding="utf-8")
    calls = _install_fake_af3(monkeypatch)

    summary = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert summary["failed"] == 1
    assert summary["ran_af3"] == 0
    assert calls == {"construct": 0, "evaluate": 0}
    failure = json.loads(
        Path(summary["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert "no committed receipt" in failure["error"]


def test_legacy_source_without_receipt_is_not_reused_but_target_runs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, item = _posthoc_af3_case(tmp_path)
    _write_af3_source_outputs(item)
    calls = _install_fake_af3(monkeypatch)

    summary = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert summary["failed"] == 0
    assert summary["reused_af3"] == 0
    assert summary["ran_af3"] == 1
    assert calls == {"construct": 1, "evaluate": 1}


def test_marker_written_during_failed_model_call_stays_issued_and_never_replays(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, _item = _posthoc_af3_case(tmp_path)
    calls = {"construct": 0, "evaluate": 0}

    class FailingAF3:
        def evaluate(self, _inputs, runtime_config=None, *, observe_output=None):
            calls["evaluate"] += 1
            run_dir = out_root / "task_a" / "001_run"
            marker = (
                run_dir
                / "raw_model_results"
                / "alphafold3"
                / "step_000_A"
                / "step_000_A_summary_confidences.json"
            )
            structure = run_dir / "structures" / "step_000_A_model.cif"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text('{"partial": true}\n', encoding="utf-8")
            structure.parent.mkdir(parents=True, exist_ok=True)
            structure.write_text("data_partial\n#\n", encoding="utf-8")
            raise RuntimeError("model call failed after writing marker")

    def construct(_cfg, _out_root, oligo_names):
        calls["construct"] += 1
        assert oligo_names == ["A"]
        return {"Alphafold3": FailingAF3()}

    monkeypatch.setattr(
        "astrolabe.posthoc.refold.construct_evaluators",
        construct,
    )

    with pytest.raises(RuntimeError, match="failed after writing marker"):
        run_refold(
            manifest_jsonl=manifest,
            out_root=out_root,
            evaluators=["af3"],
        )

    receipt_path = (
        out_root
        / "task_a"
        / "001_run"
        / ".framework"
        / "refold"
        / "af3"
        / "step_000_A"
        / "receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "issued"
    assert "outputs" not in receipt

    stopped = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert stopped["failed"] == 1
    assert stopped["ran_af3"] == 0
    assert calls == {"construct": 1, "evaluate": 1}
    failure = json.loads(
        Path(stopped["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert "issued without a terminal receipt" in failure["error"]


def test_completed_receipt_rejects_changed_output_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from astrolabe.posthoc.refold import run_refold

    manifest, out_root, _item = _posthoc_af3_case(tmp_path)
    calls = _install_fake_af3(monkeypatch)
    first = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )
    assert first["failed"] == 0

    marker = (
        out_root
        / "task_a"
        / "001_run"
        / "raw_model_results"
        / "alphafold3"
        / "step_000_A"
        / "step_000_A_summary_confidences.json"
    )
    marker.write_text('{"changed": true}\n', encoding="utf-8")
    changed = run_refold(
        manifest_jsonl=manifest,
        out_root=out_root,
        evaluators=["af3"],
    )

    assert changed["failed"] == 1
    assert changed["ran_af3"] == 0
    assert calls == {"construct": 1, "evaluate": 1}
    failure = json.loads(
        Path(changed["failure_report"]).read_text(encoding="utf-8").strip()
    )
    assert "outputs changed" in failure["error"]


def test_receipt_slot_fcntl_lock_rejects_another_process(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    release = context.Event()
    run_dir = str(tmp_path / "run")

    def hold_slot() -> None:
        slot = refold_receipts.RefoldReceiptSlot(
            Path(run_dir),
            "af3",
            0,
            "A",
        )
        with slot.lock():
            ready.set()
            release.wait(10)

    process = context.Process(target=hold_slot)
    process.start()
    try:
        assert ready.wait(5)
        slot = refold_receipts.RefoldReceiptSlot(
            Path(run_dir),
            "af3",
            0,
            "A",
        )
        with pytest.raises(
            refold_receipts.RefoldReceiptConflict,
            match="slot lock is held",
        ):
            with slot.lock():
                pass
    finally:
        release.set()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
    assert process.exitcode == 0

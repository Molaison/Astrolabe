from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from astrolabe.posthoc.collect import collect_scores
from astrolabe.posthoc.db import open_db, upsert_records
from astrolabe.posthoc.filtering import (
    FilterExpressionRuntimeError,
    MissingRequiredMetricsError,
    filter_structures,
    prune_outputs,
)


def _write_structure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data\n", encoding="utf-8")


def _record(
    structure_path: Path, step: int, metrics: dict, *, mtime_ns: int = 1, scores_size: int = 10
) -> dict:
    run_dir = structure_path.parent.parent
    return {
        "run_dir": run_dir,
        "task": run_dir.parent.name,
        "run": run_dir.name,
        "step": step,
        "oligo": "AB",
        "structure_path": structure_path,
        "metrics": metrics,
        "scores_mtime_ns": mtime_ns,
        "scores_size": scores_size,
    }


def _seed_records(db_path: Path, records: list[dict]) -> None:
    conn = open_db(db_path)
    try:
        upsert_records(conn, records)
    finally:
        conn.close()


def _read_report_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_scores(run_dir: Path, rows: list[dict[str, str]]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows cannot be empty")
    headers = list(rows[0].keys())
    lines = [",".join(headers)]
    for row in rows:
        lines.append(",".join(str(row.get(h, "")) for h in headers))
    (run_dir / "scores.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_prune_outputs_expression_missing_metric_fails_fast_without_deleting(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "scores.db"
    run_dir = tmp_path / "outputs" / "task_a" / "001_run"
    structure_path = run_dir / "structures" / "step_000_AB_model.cif"
    raw_dir = run_dir / "raw_model_results"
    _write_structure(structure_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "payload.txt").write_text("payload\n", encoding="utf-8")

    _seed_records(
        db_path,
        [
            _record(structure_path, 0, {"weighted_score": 1.2}),
        ],
    )

    with pytest.raises(MissingRequiredMetricsError, match="binder_ptm"):
        prune_outputs(
            db_path=db_path,
            filter_expr="weighted_score > 0 and binder_ptm >= 0.7",
            delete_scope="raw_model_results",
            dry_run=False,
            report_csv=tmp_path / "prune_report.csv",
        )

    assert raw_dir.exists()
    assert not (tmp_path / "prune_report.csv").exists()


def test_filter_structures_supports_evaluator_alias_metrics_from_collect(
    tmp_path: Path,
) -> None:
    out_root = tmp_path / "outputs"
    run_dir = out_root / "task_a" / "001_run"
    structure_path = run_dir / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_path)
    (run_dir / "config.yaml").write_text(
        "\n".join(
            [
                "stages:",
                "  default:",
                "    evaluator: StrictPX",
                "evaluator:",
                "  evaluator_terms:",
                "    StrictPX:",
                "      _type: Protenix",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _write_scores(
        run_dir,
        [
            {
                "step": "0",
                "stage": "default",
                "weighted_score": "1.0",
                "binder_ptm": "0.82",
            }
        ],
    )
    collect_scores(
        out_root=out_root,
        db_path=tmp_path / "collect.db",
        workers=1,
        fail_on_missing_required=False,
    )

    summary = filter_structures(
        db_path=tmp_path / "collect.db",
        filter_expr="StrictPX.binder_ptm >= 0.8",
        dst_dir=tmp_path / "filtered",
    )

    assert summary["selected"] == 1
    report_rows = _read_report_rows(tmp_path / "filtered" / "filter_report.csv")
    assert report_rows[0]["StrictPX.binder_ptm"] == "0.82"


def test_filter_structures_representative_per_run_filters_representative_only(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    structure_a = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    structure_b = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_001_AB_model.cif"
    structure_c = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_002_AB_model.cif"
    _write_structure(structure_a)
    _write_structure(structure_b)
    _write_structure(structure_c)

    _seed_records(
        db_path,
        [
            _record(structure_a, 0, {"stage": "explore", "weighted_score": 5.0, "binder_ptm": 0.95}),
            _record(structure_b, 1, {"stage": "refine", "weighted_score": 0.4, "binder_ptm": 0.92}),
            _record(structure_c, 2, {"stage": "refine", "weighted_score": 0.9, "binder_ptm": 0.10}),
        ],
    )

    all_summary = filter_structures(
        db_path=db_path,
        filter_expr="binder_ptm >= 0.9",
        dst_dir=dst_dir / "all",
        run_selection="all-passing",
    )
    representative_summary = filter_structures(
        db_path=db_path,
        filter_expr="binder_ptm >= 0.9",
        dst_dir=dst_dir / "representative",
        run_selection="representative-per-run",
    )

    assert all_summary["selected"] == 2
    assert all_summary["linked"] == 2
    assert representative_summary["selected"] == 0
    assert representative_summary["linked"] == 0
    assert representative_summary["records_considered"] == 1


def test_filter_structures_representative_per_run_prefers_refold_stage_even_when_original_has_later_step(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    src_run_dir = tmp_path / "outputs" / "task_a" / "001_run"
    refold_run_dir = tmp_path / "refold_runs" / "task_a" / "001_run"
    structure_src = src_run_dir / "structures" / "step_050_AB_model.cif"
    structure_refold = refold_run_dir / "structures" / "step_018_AB_model.cif"
    _write_structure(structure_src)
    _write_structure(structure_refold)

    _seed_records(
        db_path,
        [
            _record(structure_src, 50, {"stage": "af3_final", "weighted_score": 1.5}),
            _record(
                structure_refold,
                18,
                {
                    "stage": "refold",
                    "weighted_score": 0.9,
                    "protenix_iptm": 0.8,
                    "src_run_dir": str(src_run_dir),
                },
                mtime_ns=2,
                scores_size=20,
            ),
        ],
    )

    summary = filter_structures(
        db_path=db_path,
        filter_expr="protenix_iptm > 0.7",
        dst_dir=dst_dir,
        run_selection="representative-per-run",
    )

    assert summary["records_considered"] == 1
    assert summary["selected"] == 1
    report_rows = _read_report_rows(dst_dir / "filter_report.csv")
    assert len(report_rows) == 1
    assert report_rows[0]["run_dir"] == str(refold_run_dir)
    assert report_rows[0]["step"] == "18"
    assert report_rows[0]["stage"] == "refold"


def test_filter_structures_expression_missing_metric_fails_fast(tmp_path: Path) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    structure_path = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_path)

    _seed_records(
        db_path,
        [
            _record(structure_path, 0, {"weighted_score": 1.2}),
        ],
    )

    with pytest.raises(MissingRequiredMetricsError, match="binder_ptm"):
        filter_structures(
            db_path=db_path,
            filter_expr="weighted_score > 0 and binder_ptm >= 0.7",
            dst_dir=dst_dir,
        )

    assert not (dst_dir / "filter_report.csv").exists()
    assert json.loads((dst_dir / "bundle_manifest.json").read_text())["status"] == "PARTIAL"
    assert not (dst_dir / "filtered.sqlite").exists()


def test_filter_structures_preset_missing_metric_suggests_selector_driven_refold(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    preset_path = tmp_path / "preset.yaml"
    structure_path = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_path)
    preset_path.write_text(
        "\n".join(
            [
                "name: needs_refold",
                "rules:",
                "  - key: binder_ptm",
                "    op: ge",
                "    value: 0.7",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _seed_records(
        db_path,
        [
            _record(structure_path, 0, {"weighted_score": 1.2}),
        ],
    )

    with pytest.raises(MissingRequiredMetricsError, match=r"astrolabe posthoc refold-export --db"):
        filter_structures(
            db_path=db_path,
            preset_path=preset_path,
            dst_dir=dst_dir,
        )


def test_filter_structures_expression_runtime_error_fails_fast(tmp_path: Path) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    structure_path = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_path)

    _seed_records(
        db_path,
        [
            _record(structure_path, 0, {"weighted_score": 1.2}),
        ],
    )

    with pytest.raises(FilterExpressionRuntimeError, match=r"runtime error"):
        filter_structures(
            db_path=db_path,
            filter_expr="missing(weighted_score, weighted_score)",
            dst_dir=dst_dir,
        )


def test_filter_structures_expression_invalid_metric_value_fails_fast(tmp_path: Path) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    structure_path = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_path)

    _seed_records(
        db_path,
        [
            _record(structure_path, 0, {"weighted_score": 1.2, "binder_ptm": ""}),
        ],
    )

    with pytest.raises(MissingRequiredMetricsError, match=r"invalid_required: binder_ptm"):
        filter_structures(
            db_path=db_path,
            filter_expr="weighted_score > 0 and binder_ptm >= 0.7",
            dst_dir=dst_dir,
        )


def test_filter_structures_counts_passed_rows_even_when_structure_missing(tmp_path: Path) -> None:
    db_path = tmp_path / "scores.db"
    dst_dir = tmp_path / "filtered"
    structure_missing = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    structure_fail = tmp_path / "outputs" / "task_b" / "001_run" / "structures" / "step_000_AB_model.cif"
    _write_structure(structure_fail)

    _seed_records(
        db_path,
        [
            _record(structure_missing, 0, {"binder_iptm": 0.82}),
            _record(structure_fail, 0, {"binder_iptm": 0.12}),
        ],
    )

    summary = filter_structures(
        db_path=db_path,
        filter_expr="binder_iptm > 0.7",
        dst_dir=dst_dir,
    )

    assert summary["selected"] == 1
    assert summary["linked"] == 0
    assert summary["structure_missing"] == 1
    report_rows = _read_report_rows(dst_dir / "filter_report.csv")
    assert len(report_rows) == 1
    assert report_rows[0]["task"] == "task_a"
    assert report_rows[0]["passed"] == "True"
    assert report_rows[0]["dst_structure"] == ""
    assert report_rows[0]["link_issue"] == "structure_missing"

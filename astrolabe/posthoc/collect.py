from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List

from omegaconf import OmegaConf

from astrolabe.posthoc.db import (
    commit_collection,
    get_collection_receipt,
    get_meta,
    merge_out_roots,
    owned_db,
    require_record_schema,
    set_meta,
)
from astrolabe.posthoc.derive import (
    derive_af3,
    derive_boltz,
    derive_chai1,
    derive_channel_hole,
    derive_protenix,
    merge_derived_metrics,
)
from astrolabe.posthoc.io_utils import (
    chain_order_from_structure,
    file_signature,
    index_structures,
    iter_scores_csv_rows,
    parse_scores_csv,
    scan_run_dirs,
)
from astrolabe.posthoc.refold_backends import (
    DEFAULT_REFOLD_BACKENDS, canonical_refold_backend_name,
)
from astrolabe.posthoc.publication import Publication, content_digest, input_identity


class MissingRequiredMetricsError(RuntimeError):
    pass


_COLLECTION_DERIVATION_VERSION = 7
_ALIAS_METRIC_EXACT_EXCLUDES = {
    "task",
    "run",
    "step",
    "oligo",
    "stage",
    "iteration",
    "accepted",
    "weighted_score",
    "binder_chain",
    "target_chain",
    "parse_error_count",
    "required_metrics_ok",
    "src_run_dir",
    "refold_backends",
}
_ALIAS_METRIC_EXACT_INCLUDES = {
    "plddt",
    "ptm",
    "iptm",
    "pde",
    "binder_ptm",
    "binder_iptm",
    "lis",
    "ranking_score",
    "fraction_disordered",
    "has_clash",
}
_ALIAS_METRIC_PREFIXES = (
    "chain_",
    "cross_",
    "intra_",
    "af3_",
    "halludesign_af3_",
    "protenix_",
    "boltz_",
    "ipae",
    "ipsae",
    "pae_",
    "target_chain_",
)


def _canonical_refold_backend_name(value: Any) -> str | None:
    return canonical_refold_backend_name(value)


def _is_valid_required_metric(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(parsed)


def _resolve_required_metrics(
    *,
    required_metrics: Iterable[str] | None,
    required_metrics_preset: Path | None,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for key in required_metrics or []:
        key_norm = str(key).strip()
        if not key_norm or key_norm in seen:
            continue
        seen.add(key_norm)
        ordered.append(key_norm)

    if required_metrics_preset is not None:
        from astrolabe.posthoc.filtering import load_preset

        preset = load_preset(Path(required_metrics_preset))
        for rule in preset.rules:
            if rule.allow_missing:
                continue
            key_norm = str(rule.key).strip()
            if not key_norm or key_norm in seen:
                continue
            seen.add(key_norm)
            ordered.append(key_norm)
    return ordered


def _match_optional_regex(s: str, pat: str | None) -> bool:
    if not pat:
        return True
    return re.search(pat, s) is not None


def _normalize_out_roots(
    *,
    out_root: Path | None = None,
    out_roots: Iterable[Path] | None = None,
) -> list[Path]:
    ordered: list[Path] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    if out_root is not None:
        candidates.append(Path(out_root))
    for item in out_roots or []:
        candidates.append(Path(item))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(
                f"Output root is not a directory: {resolved}. "
                "Use --out-root for an existing GH output directory containing scores.csv."
            )
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(resolved)
    if not ordered:
        raise ValueError("At least one out_root is required")
    return ordered


def _collection_context(*, binder_chain: str, target_chain: str, assessment_rows: bool = False) -> Dict[str, Any]:
    return {
        "derivation_version": _COLLECTION_DERIVATION_VERSION,
        "assessment_rows": assessment_rows,
        "binder_chain": str(binder_chain),
        "target_chain": str(target_chain),
    }


def _collection_input_identity(run_dir: Path, context: Dict[str, Any]) -> str:
    # These are the actual sources consumed by collection/derivation, including
    # external source-run alias configuration and symlinked structures' bytes.
    paths = [run_dir / "scores.csv", run_dir / "config.yaml",
             run_dir / "structures", run_dir / "raw_model_results"]
    source_rows = (iter_scores_csv_rows(run_dir / "scores.csv")
                   if context["derivation_version"] >= 5
                   else enumerate(parse_scores_csv(run_dir / "scores.csv").values()))
    for _, metrics in source_rows:
        source = str(metrics.get("src_run_dir") or "").strip()
        if source:
            paths.append(Path(source).expanduser() / "config.yaml")
    return input_identity(paths, {"receipt_version": 1, **context})


def _archive_relpath_for_run(*, run_dir: Path) -> Path:
    digest = hashlib.sha256(str(run_dir).encode("utf-8")).hexdigest()[:8]
    task = run_dir.parent.name
    run = run_dir.name
    return Path(task) / f"{run}__{digest}__raw_model_results.tar.gz"


def _archive_run_raw_model_results(
    *,
    run_dir: Path,
    archive_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    raw_dir = run_dir / "raw_model_results"
    archive_path = archive_dir / _archive_relpath_for_run(run_dir=run_dir)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_dir.exists():
        return {
            "run_dir": str(run_dir),
            "archive_path": str(archive_path),
            "status": "missing_raw_model_results",
        }
    manifest = archive_path.with_name(archive_path.name + ".manifest.json")
    with Publication(manifest) as bundle:
        identity = input_identity([raw_dir], {"archive_version": 1})
        if archive_path.is_file() and manifest.is_file() and not overwrite:
            try:
                receipt = json.loads(manifest.read_text())
            except (OSError, ValueError):
                receipt = {}
            if (receipt.get("status") == "COMPLETE"
                    and receipt.get("input_identity") == identity
                    and receipt.get("outputs") == [{"path": str(archive_path),
                                                   "sha256": content_digest(archive_path)}]):
                return {"run_dir": str(run_dir), "archive_path": str(archive_path),
                        "status": "exists"}
        with tarfile.open(bundle.path(archive_path), "w:gz") as tf:
            tf.add(raw_dir, arcname="raw_model_results")
        if input_identity([raw_dir], {"archive_version": 1}) != identity:
            raise RuntimeError("Archive inputs changed during collection")
        bundle.publish(input_identity=identity)
    return {
        "run_dir": str(run_dir),
        "archive_path": str(archive_path),
        "status": "created",
    }


def _load_run_evaluator_context(run_dir: Path) -> Dict[str, Any]:
    cfg_path = Path(run_dir) / "config.yaml"
    metadata: Dict[str, Any] = {
        "stage_evaluator_aliases": {},
        "evaluator_alias_map": {},
    }
    if not cfg_path.exists():
        return metadata
    try:
        cfg = OmegaConf.load(str(cfg_path))
    except Exception:
        return metadata

    try:
        raw_stages = OmegaConf.to_container(getattr(cfg, "stages", {}), resolve=False)
    except Exception:
        raw_stages = {}
    if isinstance(raw_stages, dict):
        for stage_name, stage_conf in raw_stages.items():
            if not isinstance(stage_conf, dict):
                continue
            configured = stage_conf.get("evaluator")
            if isinstance(configured, list) and len(configured) == 1:
                configured = configured[0]
            alias = configured.strip() if isinstance(configured, str) else ""
            if not alias:
                continue
            metadata["stage_evaluator_aliases"][str(stage_name)] = alias

    evaluator_node = getattr(cfg, "evaluator", None)
    try:
        raw_terms = OmegaConf.to_container(
            getattr(evaluator_node, "evaluator_terms", {}), resolve=False
        )
    except Exception:
        raw_terms = {}
    if isinstance(raw_terms, dict):
        for alias, conf in raw_terms.items():
            if conf is None:
                continue
            entry: Dict[str, Any] = {}
            if isinstance(conf, dict):
                actual = str(conf.get("_type") or "").strip()
                if actual:
                    entry["type"] = actual
                    entry["normalized_type"] = actual.lower()
            metadata["evaluator_alias_map"][str(alias)] = entry
    return metadata


def _is_alias_metric_candidate(key: str) -> bool:
    if key in _ALIAS_METRIC_EXACT_EXCLUDES:
        return False
    if key.startswith("__"):
        return False
    if "." in key:
        return False
    if re.match(r"^p[A-Z]_sequence$", key):
        return False
    if key.endswith("_length"):
        return False
    if key.endswith("_provenance") or key.endswith("_invalid_reason"):
        return False
    return key in _ALIAS_METRIC_EXACT_INCLUDES or key.startswith(
        _ALIAS_METRIC_PREFIXES
    )


def _merge_evaluator_contexts(*contexts: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "stage_evaluator_aliases": {},
        "evaluator_alias_map": {},
    }
    for context in contexts:
        if not isinstance(context, dict):
            continue
        stage_aliases = context.get("stage_evaluator_aliases") or {}
        if isinstance(stage_aliases, dict):
            merged_stage_aliases = merged["stage_evaluator_aliases"]
            for stage_name, alias in stage_aliases.items():
                alias_str = str(alias or "").strip()
                if alias_str:
                    if stage_name in merged_stage_aliases and merged_stage_aliases[stage_name] != alias_str:
                        raise ValueError(f"Conflicting evaluator aliases for stage {stage_name!r}")
                    merged_stage_aliases[str(stage_name)] = alias_str
        alias_map = context.get("evaluator_alias_map") or {}
        if isinstance(alias_map, dict):
            merged_alias_map = merged["evaluator_alias_map"]
            for alias, entry in alias_map.items():
                if not isinstance(entry, dict):
                    continue
                existing = merged_alias_map.get(str(alias))
                if existing and entry and existing != entry:
                    raise ValueError(f"Conflicting evaluator definitions for alias {alias!r}")
                if entry or not existing:
                    merged_alias_map[str(alias)] = dict(entry)
    return merged


def _aliases_for_refold_backends(
    *,
    metrics: Dict[str, Any],
    evaluator_context: Dict[str, Any],
) -> dict[str, str]:
    requested_backends: set[str] = set()
    for part in str(metrics.get("refold_backends") or "").split(","):
        backend = _canonical_refold_backend_name(part)
        if backend is not None:
            requested_backends.add(backend)
    aliases: dict[str, str] = {}
    alias_map = evaluator_context.get("evaluator_alias_map") or {}
    if not isinstance(alias_map, dict):
        return aliases
    for alias, entry in alias_map.items():
        if not isinstance(entry, dict):
            continue
        backend = _canonical_refold_backend_name(
            entry.get("normalized_type") or entry.get("type")
        )
        alias_str = str(alias or "").strip()
        if backend in requested_backends and alias_str:
            aliases[alias_str] = backend
    return aliases


def _apply_evaluator_alias_metrics(
    *,
    metrics: Dict[str, Any],
    evaluator_context: Dict[str, Any],
    origins: dict[str, str],
) -> None:
    stage_name = str(metrics.get("stage") or "").strip()
    stage_alias = evaluator_context["stage_evaluator_aliases"].get(stage_name)
    aliases = _aliases_for_refold_backends(metrics=metrics, evaluator_context=evaluator_context)
    refold = bool(metrics.get("refold_backends"))
    if not refold and stage_alias:
        entry = evaluator_context["evaluator_alias_map"].get(stage_alias, {})
        aliases[stage_alias] = _canonical_refold_backend_name(entry.get("type"))
    if not aliases:
        return

    errors = metrics.setdefault("__parse_errors__", [])
    source_items = list(metrics.items())
    for alias, backend in aliases.items():
        if refold and list(aliases.values()).count(backend) > 1:
            errors.append(f"ambiguous_refold_alias:{backend}:{alias}")
            continue
        for key, value in source_items:
            if refold and backend not in DEFAULT_REFOLD_BACKENDS:
                prefix = f"{backend}."
                if not key.startswith(prefix):
                    continue
                name = key.removeprefix(prefix)
            else:
                if not _is_alias_metric_candidate(key):
                    continue
                source = origins.get(key)
                if source == "conflict":
                    continue
                if key.startswith(("af3_", "halludesign_af3_")):
                    source = "af3"
                elif key.startswith(("protenix_", "boltz_")):
                    source = key.partition("_")[0]
                if source and source != backend:
                    continue
                if not source and refold and "," in str(metrics["refold_backends"]):
                    continue
                name = key
            qualified = f"{alias}.{name}"
            if f"{qualified}_invalid_reason" in metrics:
                continue
            if qualified in metrics and metrics[qualified] != value:
                errors.append(f"conflict:{qualified}:{key}")
                continue
            metrics[qualified] = value


def _augment_with_scalar_defaults(*, metrics: Dict[str, Any], oligo: str) -> None:
    """
    Promote explicit oligo-scoped binder metrics to their unscoped aliases.

    Whole-complex ``<oligo>.iptm`` and ``<oligo>.ptm`` values are not binder
    metrics and must never be used as fallbacks.
    """

    parse_errors = metrics.setdefault("__parse_errors__", [])
    if not isinstance(parse_errors, list):
        parse_errors = []
        metrics["__parse_errors__"] = parse_errors

    for metric_name in ("binder_iptm", "binder_ptm"):
        if metric_name in metrics or f"{metric_name}_invalid_reason" in metrics:
            continue
        source_key = f"{oligo}.{metric_name}"
        if source_key not in metrics:
            continue
        try:
            if not _is_valid_required_metric(metrics[source_key]):
                raise ValueError("expected a finite scalar")
            metrics[metric_name] = float(metrics[source_key])
            metrics[f"{metric_name}_provenance"] = f"scores:{source_key}"
        except (TypeError, ValueError) as exc:
            metrics[f"{metric_name}_invalid_reason"] = f"non_numeric:{source_key}"
            parse_errors.append(f"{metric_name}<-{source_key}: {exc}")


def _summary_structure(run_dir: Path, sources: dict, backend: str) -> Path | None:
    """Resolve only the coordinate file paired with the actual derived summary."""
    relative = sources.get(backend, {}).get(f"{backend}_summary_provenance")
    if not relative:
        return None
    summary = run_dir / relative
    if backend == "protenix":
        prefix, _, sample = summary.stem.rpartition("_summary_confidence_sample_")
        model = summary.with_name(f"{prefix}_sample_{sample}.cif")
    else:
        model = summary.with_name(summary.stem.removeprefix("confidence_") + ".cif")
    return model if model.is_file() else None


def _project_chain_values(metrics, origins, sources, model: Path, chain: str) -> None:
    """Do not map one producer's vector through another producer's coordinates."""
    vectors = {}
    for name in ("ptm", "iptm"):
        key = f"binder_{name}"
        vector_key = f"protenix_chain_{name}"
        if key in metrics or f"{key}_invalid_reason" in metrics or any(key in fields for fields in sources.values()):
            continue
        vector = sources["protenix"].get(vector_key)
        if isinstance(vector, list):
            vectors[key] = (vector_key, vector)
    if not vectors:
        return
    chains = chain_order_from_structure(model)
    if chain not in chains:
        return
    index = chains.index(chain)
    for key, (vector_key, values) in vectors.items():
        if index < len(values):
            metrics[key] = float(values[index])
            origins[key] = "protenix"
            metrics[f"{key}_provenance"] = f"{vector_key}[{index}]"


def _quarantine_invalid_scalars(metrics: dict[str, Any]) -> set[str]:
    invalid = set()
    scalars = {"weighted_score", "ranking_score", "iptm", "ptm", "plddt", "binder_iptm", "binder_ptm"}
    for key, value in list(metrics.items()):
        scalar = key.rsplit(".", 1)[-1]
        for prefix in ("af3_", "protenix_", "boltz_"):
            scalar = scalar.removeprefix(prefix)
        if isinstance(value, float) and not math.isfinite(value):
            invalid.add(key)
        elif scalar in scalars and (isinstance(value, bool) or not _is_valid_required_metric(value)):
            invalid.add(key)
    for key in sorted(invalid):
        del metrics[key]
        metrics[f"{key}_invalid_reason"] = "expected_finite_number"
        metrics.setdefault("__parse_errors__", []).append(f"invalid:{key}")
    return invalid


def collect_scores(
    *,
    out_root: Path | None = None,
    out_roots: Iterable[Path] | None = None,
    db_path: Path,
    workers: int,
    binder_chain: str = "B",
    target_chain: str = "A",
    task_regex: str | None = None,
    run_regex: str | None = None,
    export_csv: Path | None = None,
    archive_dir: Path | None = None,
    archive_workers: int = 0,
    archive_overwrite: bool = False,
    required_metrics: Iterable[str] | None = None,
    required_metrics_preset: Path | None = None,
    fail_on_missing_required: bool = True,
    assessment_rows: bool = False,
) -> dict[str, Any]:
    roots = _normalize_out_roots(out_root=out_root, out_roots=out_roots)
    db_path = Path(db_path).expanduser().resolve()
    required_keys = _resolve_required_metrics(
        required_metrics=required_metrics,
        required_metrics_preset=Path(required_metrics_preset).expanduser().resolve()
        if required_metrics_preset is not None
        else None,
    )
    run_dirs: list[Path] = []
    seen_run_dirs: set[str] = set()
    for root in roots:
        for run_dir in scan_run_dirs(root):
            key = str(run_dir)
            if key in seen_run_dirs:
                continue
            seen_run_dirs.add(key)
            run_dirs.append(run_dir)

    # Filter scan list.
    filtered = []
    for run_dir in run_dirs:
        task = run_dir.parent.name
        run = run_dir.name
        if not _match_optional_regex(task, task_regex):
            continue
        if not _match_optional_regex(run, run_regex):
            continue
        filtered.append(run_dir)
    run_dirs = filtered

    with owned_db(db_path, assessment_rows=assessment_rows) as conn:
        return _collect_runs(
            conn=conn, roots=roots, run_dirs=run_dirs, db_path=db_path,
            workers=workers, binder_chain=binder_chain, target_chain=target_chain,
            required_keys=required_keys, export_csv=export_csv, archive_dir=archive_dir,
            archive_workers=archive_workers, archive_overwrite=archive_overwrite,
            fail_on_missing_required=fail_on_missing_required,
        )


def _collect_runs(
    *, conn: Any, roots: list[Path], run_dirs: list[Path], db_path: Path,
    workers: int, binder_chain: str, target_chain: str, required_keys: list[str],
    export_csv: Path | None, archive_dir: Path | None, archive_workers: int,
    archive_overwrite: bool, fail_on_missing_required: bool,
) -> dict[str, Any]:
    assessment_rows = get_meta(conn, key="schema_version") == "4"
    if assessment_rows:
        require_record_schema(conn)
        existing_records = conn.execute("SELECT 1 FROM records LIMIT 1").fetchone()
        if ((existing_records and get_meta(conn, key="record_granularity") != "csv_assessment_rows")
                or conn.execute("SELECT 1 FROM records WHERE source_row <= 0 LIMIT 1").fetchone()):
            raise ValueError(
                "This database contains a legacy projection or records without original CSV row locators. "
                "Keep it and collect the original outputs with --assessment-rows into a NEW --db path."
            )
        set_meta(conn, key="record_granularity", value="csv_assessment_rows")
    merge_out_roots(conn, roots=[str(root) for root in roots])
    collection_context = _collection_context(
        binder_chain=binder_chain,
        target_chain=target_chain,
        assessment_rows=assessment_rows,
    )
    to_process: List[Path] = []
    identities: Dict[Path, str] = {}
    prior_receipts: Dict[Path, Dict[str, Any]] = {}
    identity_context = {**collection_context, "required_metrics": sorted(required_keys)}
    skipped = 0
    for run_dir in run_dirs:
        identity = _collection_input_identity(run_dir, identity_context)
        identities[run_dir] = identity
        existing = get_collection_receipt(conn, str(run_dir))
        prior_receipts[run_dir] = existing
        if (
            existing.get("status") == "COMPLETE"
            and existing.get("input_identity") == identity
            and set(existing.get("derivations", {}))
            == {"af3", "protenix", "boltz", "chai1", "channel_hole"}
            and all(item.get("status") == "SUCCESS" and item.get("input_identity") == identity
                    for item in existing["derivations"].values())
        ):
            skipped += 1
            continue
        to_process.append(run_dir)

    results: List[Dict[str, Any]] = []

    def _process_one(
        run_dir: Path,
    ) -> tuple[
        Path,
        tuple[int, int],
        str,
        str,
        Dict[str, Any],
        List[Dict[str, Any]],
        int,
        Dict[str, int],
        Dict[str, int],
        int,
        Dict[str, Any],
    ]:
        scores_path = run_dir / "scores.csv"
        scores_sig = file_signature(scores_path)
        task = run_dir.parent.name
        run = run_dir.name
        run_parse_errors = 0
        run_missing_required_counts: Dict[str, int] = {}
        run_invalid_required_counts: Dict[str, int] = {}
        run_required_failed_records = 0

        original_score_rows = list(iter_scores_csv_rows(
            scores_path, snapshot=scores_path.read_text(encoding="utf-8"),
        ))
        score_rows = original_score_rows
        if not assessment_rows:
            # Keep the legacy last-row projection, using the same snapshot as the ambiguity check.
            last_by_step = {row["step"]: row for _, row in original_score_rows}
            score_rows = [(0, row) for row in last_by_step.values()]
        step_counts: Dict[int, int] = {}
        for _, metrics in original_score_rows:
            step = int(metrics["step"])
            step_counts[step] = step_counts.get(step, 0) + 1
        warned_steps: set[int] = set()
        structures = index_structures(run_dir / "structures")
        evaluator_context = _load_run_evaluator_context(run_dir)
        run_evaluator_context = _merge_evaluator_contexts(evaluator_context)
        run_evaluator_context["posthoc_collection_context"] = collection_context
        source_evaluator_context_cache: Dict[str, Dict[str, Any]] = {}

        # Successful independent derivations are durable; retry only failures
        # with this same content/config identity. No inference is invoked here.
        derived: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
        outcomes: Dict[str, Any] = {}
        prior = prior_receipts[run_dir].get("derivations", {})
        for name, derive_fn in (
            ("af3", lambda: derive_af3(run_dir, binder_chain=binder_chain, target_chain=target_chain)),
            ("protenix", lambda: derive_protenix(
                run_dir,
                binder_chain=binder_chain,
                target_chain=target_chain,
            )),
            ("boltz", lambda: derive_boltz(run_dir, binder_chain=binder_chain, target_chain=target_chain)),
            ("chai1", lambda: derive_chai1(run_dir)),
            ("channel_hole", lambda: derive_channel_hole(run_dir)),
        ):
            previous = prior.get(name, {})
            try:
                if (previous.get("status") == "SUCCESS"
                        and previous.get("input_identity") == identities[run_dir]):
                    d = {(int(s), o): m for s, o, m in previous["outcome"]["metrics"]}
                else:
                    d = derive_fn()
                outcomes[name] = {
                    "status": "FAILED" if any(v.get("__parse_errors__") for v in d.values()) else "SUCCESS",
                    "outcome": {"metrics": [[s, o, m] for (s, o), m in d.items()]},
                }
            except Exception as exc:
                run_parse_errors += 1
                d = {}
                outcomes[name] = {"status": "FAILED", "outcome": {
                    "metrics": [], "error": f"{type(exc).__name__}: {exc}"}}
            for k, v in d.items():
                derived.setdefault(k, {})[name] = v

        # Prefer structure path in structures/, but fall back to raw_model_results if present.
        records: List[Dict[str, Any]] = []
        for source_row, base_metrics in score_rows:
            step = int(base_metrics["step"])
            # Candidate oligomers: those with structures, or those with derived metrics.
            oligos: set[str] = set()
            for (s, o) in structures.keys():
                if s == step:
                    oligos.add(o)
            for (s, o) in derived.keys():
                if s == step:
                    oligos.add(o)
            ambiguous_assets = step_counts[step] > 1
            if ambiguous_assets:
                if step not in warned_steps:
                    warned_steps.add(step)
                    logging.warning(
                        "%s step %s has multiple assessments: preserving original numerical rows; "
                        "step-only structures and derived metrics are unavailable for row binding.",
                        scores_path, step,
                    )
                oligos = {"__step__"}
            elif assessment_rows:
                # Preserve a complete CSV-row view independently of whether
                # any coordinate/derived projection can bind this assessment.
                oligos.add("__step__")
            if not oligos:
                # Still keep a row for step-level inspection.
                oligos = {"__step__"}

            for oligo in sorted(oligos):
                metrics = dict(base_metrics)
                can_bind_assets = not ambiguous_assets and (not assessment_rows or oligo != "__step__")
                if assessment_rows:
                    metrics["posthoc_record_kind"] = "csv_assessment" if oligo == "__step__" else "oligo_projection"
                if "__parse_errors__" in metrics:
                    raise ValueError(f"Reserved collection column __parse_errors__ in {scores_path}")
                sources = derived.get((step, oligo), {}) if can_bind_assets else {}
                origins = merge_derived_metrics(metrics, sources)
                if ambiguous_assets:
                    metrics["posthoc_ambiguous_step"] = True
                    metrics["posthoc_structure_availability"] = "unavailable"
                    metrics["posthoc_structure_reason"] = "multiple CSV assessments share this step; step-only assets cannot identify a source row"
                    metrics["posthoc_derived_metrics_availability"] = "unavailable"
                metrics["task"] = task
                metrics["run"] = run
                metrics["step"] = step
                metrics["oligo"] = oligo
                metrics["binder_chain"] = binder_chain
                metrics["target_chain"] = target_chain
                if can_bind_assets:
                    _augment_with_scalar_defaults(metrics=metrics, oligo=str(oligo))

                protenix_path = _summary_structure(run_dir, sources, "protenix")
                structure_path = None
                if can_bind_assets and (step, oligo) in structures:
                    structure_path = structures[(step, oligo)]
                elif can_bind_assets:
                    p = run_dir / "raw_model_results" / "alphafold3" / f"step_{step:03d}_{oligo}" / f"step_{step:03d}_{oligo}_model.cif"
                    candidates = [path for path in (
                        p if p.is_file() else None,
                        _summary_structure(run_dir, sources, "boltz"),
                        protenix_path,
                    ) if path is not None]
                    if len(candidates) == 1:
                        structure_path = candidates[0]
                    elif candidates:
                        metrics["posthoc_structure_availability"] = "unavailable"
                        metrics["posthoc_structure_reason"] = "multiple raw structure sources"

                if protenix_path is not None:
                    _project_chain_values(metrics, origins, sources, protenix_path, str(binder_chain))
                invalid_keys = _quarantine_invalid_scalars(metrics)

                row_evaluator_context = evaluator_context
                source_run_dir_raw = str(metrics.get("src_run_dir") or "").strip()
                if source_run_dir_raw:
                    source_run_dir = Path(source_run_dir_raw).expanduser()
                    try:
                        source_cache_key = str(source_run_dir.resolve())
                    except Exception:
                        source_cache_key = str(source_run_dir)
                    source_evaluator_context = source_evaluator_context_cache.get(source_cache_key)
                    if source_evaluator_context is None:
                        source_evaluator_context = _load_run_evaluator_context(source_run_dir)
                        source_evaluator_context_cache[source_cache_key] = source_evaluator_context
                    row_evaluator_context = _merge_evaluator_contexts(
                        source_evaluator_context,
                        evaluator_context,
                    )
                    run_evaluator_context = _merge_evaluator_contexts(
                        run_evaluator_context,
                        source_evaluator_context,
                    )
                if can_bind_assets:
                    _apply_evaluator_alias_metrics(
                        metrics=metrics,
                        evaluator_context=row_evaluator_context,
                        origins=origins,
                    )

                parse_errors = metrics.get("__parse_errors__", [])
                if not isinstance(parse_errors, list):
                    parse_errors = []
                    metrics["__parse_errors__"] = parse_errors

                missing_required: list[str] = []
                invalid_required: list[str] = []
                for key in required_keys:
                    if key not in metrics and key not in invalid_keys:
                        missing_required.append(key)
                        run_missing_required_counts[key] = (
                            run_missing_required_counts.get(key, 0) + 1
                        )
                        parse_errors.append(f"required_missing:{key}")
                        continue
                    if not _is_valid_required_metric(metrics.get(key)):
                        invalid_required.append(key)
                        run_invalid_required_counts[key] = (
                            run_invalid_required_counts.get(key, 0) + 1
                        )
                        parse_errors.append(f"required_invalid:{key}")

                if missing_required or invalid_required:
                    run_required_failed_records += 1
                    if missing_required:
                        metrics["missing_required_metrics"] = sorted(
                            set(missing_required)
                        )
                    if invalid_required:
                        metrics["invalid_required_metrics"] = sorted(
                            set(invalid_required)
                        )
                    metrics["required_metrics_ok"] = False
                else:
                    metrics["required_metrics_ok"] = True

                run_parse_errors += len(parse_errors)
                metrics["parse_error_count"] = len(parse_errors)

                records.append(
                    {
                        "run_dir": str(run_dir),
                        "task": task,
                        "run": run,
                        "step": step,
                        "oligo": oligo,
                        "source_row": source_row,
                        "structure_path": str(structure_path) if structure_path else None,
                        "metrics": metrics,
                        "scores_mtime_ns": scores_sig[0],
                        "scores_size": scores_sig[1],
                    }
                )
        run_evaluator_context["posthoc_collection_context"] = collection_context
        return (
            run_dir,
            scores_sig,
            task,
            run,
            run_evaluator_context,
            records,
            run_parse_errors,
            run_missing_required_counts,
            run_invalid_required_counts,
            run_required_failed_records,
            outcomes,
        )

    max_workers = int(workers) if int(workers) > 0 else max(1, (os.cpu_count() or 1) // 2)
    missing_required_counts: Dict[str, int] = {}
    invalid_required_counts: Dict[str, int] = {}
    required_failed_records_total = 0
    archived_created = 0
    archived_skipped = 0
    archive_failed = 0
    archive_paths: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_process_one, rd): rd for rd in to_process}
        for fut in as_completed(futs):
            (
                run_dir,
                scores_sig,
                task,
                run,
                evaluator_context,
                recs,
                run_parse_errors,
                run_missing_required_counts,
                run_invalid_required_counts,
                run_required_failed_records,
                outcomes,
            ) = fut.result()
            if _collection_input_identity(run_dir, identity_context) != identities[run_dir]:
                raise RuntimeError(f"Collection inputs changed during derivation: {run_dir}")
            complete = (not run_parse_errors and not run_required_failed_records
                        and all(item["status"] == "SUCCESS" for item in outcomes.values()))
            commit_collection(
                conn,
                run_dir=str(run_dir),
                task=task,
                run=run,
                metadata=evaluator_context,
                scores_mtime_ns=scores_sig[0],
                scores_size=scores_sig[1],
                records=recs,
                input_identity=identities[run_dir],
                derivations=outcomes,
                complete=complete,
            )
            results.append(
                {
                    "run_dir": str(run_dir),
                    "task": task,
                    "run": run,
                    "records": len(recs),
                    "parse_error_count": int(run_parse_errors),
                    "required_failed_records": int(run_required_failed_records),
                    "status": "COMPLETE" if complete else "PARTIAL",
                    "derivations": {name: item["status"] for name, item in outcomes.items()},
                }
            )
            required_failed_records_total += int(run_required_failed_records)
            for key, count in run_missing_required_counts.items():
                missing_required_counts[key] = missing_required_counts.get(key, 0) + int(
                    count
                )
            for key, count in run_invalid_required_counts.items():
                invalid_required_counts[key] = invalid_required_counts.get(key, 0) + int(
                    count
                )

    if archive_dir is not None:
        archive_dir = Path(archive_dir).expanduser().resolve()
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_pool_workers = (
            int(archive_workers)
            if int(archive_workers) > 0
            else max(1, min(4, len(results) or 1))
        )
        with ThreadPoolExecutor(max_workers=archive_pool_workers) as ex:
            futs = {
                ex.submit(
                    _archive_run_raw_model_results,
                    run_dir=Path(item["run_dir"]),
                    archive_dir=archive_dir,
                    overwrite=bool(archive_overwrite),
                ): item
                for item in ({"run_dir": str(rd)} for rd in run_dirs)
            }
            for fut in as_completed(futs):
                try:
                    archive_result = fut.result()
                except Exception:
                    archive_failed += 1
                    continue
                if archive_result.get("archive_path"):
                    archive_paths.append(str(archive_result["archive_path"]))
                status = str(archive_result.get("status") or "")
                if status == "created":
                    archived_created += 1
                elif status in {"exists", "missing_raw_model_results"}:
                    archived_skipped += 1
                else:
                    archive_failed += 1

    summary = {
        "record_granularity": "csv_assessment_rows" if assessment_rows else "legacy_last_assessment_per_step",
        "schema_version": 4 if assessment_rows else 3,
        "out_root": str(roots[0]) if len(roots) == 1 else "",
        "out_roots": [str(root) for root in roots],
        "db_path": str(db_path),
        "runs_found": len(run_dirs),
        "runs_skipped": skipped,
        "runs_processed": len(to_process),
        "workers": max_workers,
        "processed": results,
        "status": "PARTIAL" if any(r["status"] == "PARTIAL" for r in results) or archive_failed else "COMPLETE",
        "parse_error_total": int(sum(int(r.get("parse_error_count", 0)) for r in results)),
        "required_metrics": list(required_keys),
        "required_failed_records_total": int(required_failed_records_total),
        "missing_required_counts": {
            k: int(v) for k, v in sorted(missing_required_counts.items())
        },
        "invalid_required_counts": {
            k: int(v) for k, v in sorted(invalid_required_counts.items())
        },
    }
    if archive_dir is not None:
        summary.update(
            {
                "archive_dir": str(archive_dir),
                "archived_created": int(archived_created),
                "archived_skipped": int(archived_skipped),
                "archive_failed": int(archive_failed),
                "archive_paths": sorted(archive_paths),
            }
        )

    if (
        fail_on_missing_required
        and required_keys
        and (missing_required_counts or invalid_required_counts)
    ):
        def _fmt_counts(d: Dict[str, int]) -> str:
            return ", ".join(
                f"{k}({v})"
                for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
            )

        msg = (
            "Required metrics are missing/invalid for collected records.\n"
            f"- db: {db_path}\n"
            f"- required_metrics: {', '.join(required_keys)}\n"
            f"- required_failed_records: {required_failed_records_total}\n"
        )
        if missing_required_counts:
            msg += f"- missing_required: {_fmt_counts(missing_required_counts)}\n"
        if invalid_required_counts:
            msg += f"- invalid_required: {_fmt_counts(invalid_required_counts)}\n"
        msg += (
            "Fix upstream outputs or rerun with `--allow-missing-required` for exploratory collection."
        )
        raise MissingRequiredMetricsError(msg)

    if export_csv is not None:
        export_csv = Path(export_csv).expanduser().resolve()
        export_records_to_csv(db_path=db_path, csv_path=export_csv)
        summary["export_csv"] = str(export_csv)
    return summary


def export_records_to_csv(*, db_path: Path, csv_path: Path, oligo: str | None = None) -> None:
    csv_path = Path(csv_path).expanduser().resolve()
    manifest = csv_path.with_name(csv_path.name + ".manifest.json")
    with Publication(manifest, source_db=db_path) as bundle:
        staged_csv = bundle.path(csv_path)
        with owned_db(db_path) as conn:
            # Export one DB snapshot, not two unrelated passes over live rows.
            conn.execute("BEGIN")
            partial = conn.execute(
                "SELECT 1 FROM runs WHERE collection_status != 'COMPLETE' LIMIT 1"
            ).fetchone() is not None
            _export_records_to_csv(conn=conn, csv_path=staged_csv, oligo=oligo)
        bundle.publish(status="PARTIAL" if partial else "COMPLETE", source_db=str(db_path))


def _export_records_to_csv(*, conn: Any, csv_path: Path, oligo: str | None = None) -> None:
    """
    Export all records to a wide CSV for human inspection.
    """
    import csv
    import json

    from astrolabe.posthoc.db import iter_records
    assessment_rows = get_meta(conn, key="schema_version") == "4"

    # First pass: union keys
    keys: set[str] = set()
    for row in iter_records(conn, oligo=oligo, include_assessments=assessment_rows):
        try:
            d = json.loads(row["metrics_json"])
        except (TypeError, json.JSONDecodeError):
            d = {}
        if isinstance(d, dict):
            keys.update(d.keys())
    fixed = ["task", "run", "step", "oligo",
             *(["source_row"] if assessment_rows else []), "run_dir", "structure_path"]
    fieldnames = fixed + sorted(k for k in keys if k not in set(fixed))

    tmp = csv_path.with_suffix(csv_path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in iter_records(conn, oligo=oligo, include_assessments=assessment_rows):
            try:
                d = json.loads(row["metrics_json"])
            except (TypeError, json.JSONDecodeError):
                d = {}
            if not isinstance(d, dict):
                d = {}
            out = {k: "" for k in fieldnames}
            out["task"] = row["task"]
            out["run"] = row["run"]
            out["step"] = row["step"]
            out["oligo"] = row["oligo"]
            if assessment_rows:
                out["source_row"] = row["source_row"]
            out["run_dir"] = row["run_dir"]
            out["structure_path"] = row["structure_path"] or ""
            for k, v in d.items():
                if k in out and k not in fixed:
                    out[k] = v
            w.writerow(out)
    os.replace(str(tmp), str(csv_path))

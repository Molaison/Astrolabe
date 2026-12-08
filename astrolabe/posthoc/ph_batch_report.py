"""Target-oriented views over the raw pH batch ledger; never run a scorer."""
from __future__ import annotations

from collections import Counter
import csv
from decimal import Context, Decimal, localcontext
from html import escape
import json
import math
from pathlib import Path
import re

from astrolabe.structure_processors.ph_protocol import PREFERENCE_SIGN as TARGETS


METRICS = {
    "proton": ("Proton-Potts MPNN", "model_energy"),
    "wyman": ("PROPKA/Wyman", "proton*pH"),
    "fa_elec": ("Rosetta fa_elec", "REU"),
}
STATUSES = ("passed", "partial", "failed", "blocked")
BH1_RMS = {
    "proton": 0.807281774271109,
    "wyman": 0.8906545726743829,
    "fa_elec": 2.934949807827097,
}
BH1_PROVENANCE = (
    "Frozen bH1 rev52: uncentered RMS across eight constructs' two-seed medians, "
    "from the rev49/50 endpoint panel; historical Wyman window pH 5.0–7.4."
)


def resolve_normalization(request):
    if request is None:
        return None
    fields = {"target", "scales", "provenance"}
    if not isinstance(request, dict) or request.keys() - fields:
        raise ValueError("normalization expects target and optional scales with provenance")
    target = request.get("target")
    if target not in tuple(TARGETS):
        raise ValueError("normalization.target must be acid-on or acid-off")
    if "scales" not in request:
        if "provenance" in request:
            raise ValueError("normalization.provenance is only for custom scales")
        return dict(target=target, scales=dict(BH1_RMS), source="bh1_rev52_uncentered_rms",
                    provenance=BH1_PROVENANCE)
    scales = request["scales"]
    if not isinstance(scales, dict) or scales.keys() != METRICS.keys():
        raise ValueError("normalization.scales must specify proton, wyman and fa_elec")
    for metric, scale in scales.items():
        try:
            valid = type(scale) in (float, int) and scale > 0 and math.isfinite(scale)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"normalization.scales.{metric} must be a finite positive number")
    provenance = request.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Custom scales require a nonempty normalization.provenance label")
    return dict(target=target, scales={metric: scales[metric] for metric in METRICS},
                source="user_supplied", provenance=provenance.strip())


def normalized_score(raw, metric, normalization):
    if normalization is None or raw is None or raw == "":
        return ""
    # Use the serialized raw/scale values, including on re-export. Decimal
    # keeps a finite quotient even for very small explicit positive scales.
    with localcontext(Context(prec=17)):
        value = Decimal(str(raw)) * TARGETS[normalization["target"]] / Decimal(
            str(normalization["scales"][metric]))
    return str(value) if value else "0"


def _diagnostic(text):
    # Preserve the reason but leave run-specific paths and logs in JSONL.
    text = re.sub(r"""(['"])/[^\n]*?\1""", "[absolute path]", text)
    text = re.sub(r"""(?<![\w/<])/(?!/)[^\s'"<>\[\](),;:]+""", "[absolute path]", text)
    return text


def _row_key(row):
    return row["case_id"], row["sample_id"], row["metric"]


def _read_ledger(root, cases, summary):
    sample_counts = {}
    for case in cases:
        case_id = case["id"]
        count = case["design"]["num_samples"] if case["mode"] == "design" else 1
        if case_id in sample_counts or type(count) is not int or count < 1:
            raise ValueError(f"Invalid case or sample count in effective config: {case_id!r}")
        sample_counts[case_id] = count

    with (root / "scores.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"case_id", "sample_id", "metric", "status", "score", "unit"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("pH batch score ledger is missing columns")
        scores = list(reader)
    expected = len(METRICS) * sum(sample_counts.values())
    if len(scores) != expected:
        raise ValueError(f"Incomplete pH batch score ledger: expected {expected} rows, got {len(scores)}")

    seen = set()
    failed = {}
    counts = Counter(dict.fromkeys(STATUSES, 0))
    for row in scores:
        case_id, sample_id, metric = key = _row_key(row)
        status = row["status"]
        if None in row or any(row[column] is None for column in required):
            raise ValueError(f"Malformed pH batch score row: {key}")
        number = int(sample_id) if sample_id.isdecimal() else 0
        if (case_id not in sample_counts or not 1 <= number <= sample_counts[case_id]
                or sample_id != f"{number:04d}" or metric not in METRICS
                or status not in STATUSES or row["unit"] != METRICS[metric][1]):
            raise ValueError(f"Invalid pH batch score row: {key}")
        if key in seen:
            raise ValueError(f"Duplicate pH batch score row: {key}")
        seen.add(key)
        counts[status] += 1
        if status in {"failed", "blocked"}:
            if row["score"]:
                raise ValueError(f"Nonempty pH batch score for {status} row: {key}")
            failed[key] = status
        elif not row["score"] or not math.isfinite(float(row["score"])):
            raise ValueError(f"Expected a finite pH batch score: {key}")

    failures = {}
    with (root / "failures.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            fields = {"case_id", "sample_id", "metric", "status", "stage", "error"}
            if not isinstance(row, dict) or any(not isinstance(row.get(field), str) for field in fields):
                raise ValueError("Malformed pH batch failure record")
            key = _row_key(row)
            if (key in failures or failed.get(key) != row["status"]
                    or not row["stage"] or not row["error"]):
                raise ValueError(f"Unexpected pH batch failure record: {key}")
            failures[key] = row
    if failures.keys() != failed.keys():
        raise ValueError("pH batch score and failure ledgers disagree")

    if summary is not None and (
            summary.get("cases") != list(sample_counts)
            or summary.get("metrics") != list(METRICS)
            or summary.get("counts") != dict(counts)):
        raise ValueError("pH batch completion summary disagrees with the effective config or ledgers")
    return scores, failures


def write_html(root, output, cases, normalization, *, summary=None):
    """Render validated scores/failures and effective report settings."""
    try:
        scores, failures = _read_ledger(root, cases, summary)
    except (KeyError, TypeError, csv.Error) as error:
        raise ValueError(f"Invalid pH batch ledger: {error}") from error
    cases = {case["id"]: case for case in cases}
    metric_order = {metric: index for index, metric in enumerate(METRICS)}
    scores.sort(key=lambda row: (
        row["case_id"], int(row["sample_id"]), metric_order[row["metric"]]))

    parts = [
        '<!doctype html>',
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>pH batch scores</title>',
        '<style>body{font:1rem/1.5 system-ui,sans-serif;margin:2rem;color:#182333}'
        '.table{overflow:auto}table{border-collapse:collapse}th,td{padding:.35rem .6rem;'
        'border:1px solid #c9d0db;text-align:left;vertical-align:top}th{background:#edf2fa}'
        '.reason{white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body>',
        '<h1>pH batch scores</h1>',
    ]
    if normalization is None:
        parts.append('<p><strong>Target:</strong> raw-only (no normalization configured).</p>')
    else:
        target = normalization["target"]
        sign = "+" if TARGETS[target] > 0 else "−"
        parts.extend([
            f'<p><strong>Target:</strong> {target}. Normalized = {sign}raw / scale; '
            'higher values favor the selected predicted direction. No centering or batch fitting.</p>',
            f'<p><strong>Scale source:</strong> {escape(normalization["source"])} — '
            f'{escape(_diagnostic(normalization["provenance"]))}</p>',
            '<table><thead><tr><th>Method</th><th>Scale (in raw units)</th></tr></thead><tbody>',
        ])
        for metric, (method, _) in METRICS.items():
            scale = normalization["scales"][metric]
            parts.append(f'<tr><td>{method}</td><td>{escape(str(scale))}</td></tr>')
        parts.append('</tbody></table>')
        if (normalization["source"] == "bh1_rev52_uncentered_rms"
                and any(case["ph_window"] != [5.0, 7.4] for case in cases.values())):
            parts.append('<p><strong>Wyman cross-window warning:</strong> the historical bH1 '
                         'scale is not calibrated for other windows, including TNFα pH 6.0–7.4 '
                         'on unrelaxed structures. It is exploratory only.</p>')
    parts.extend([
        '<p>Raw positive values predict acid-off (weaker binding under acidic conditions); '
        'acid-on reverses that direction. The three descriptors are separate: no total, '
        'no physical binding free energy, and no experimental validation.</p>',
        '<div class="table"><table><thead><tr><th>Case</th><th>Mode</th><th>Sample</th>'
        '<th>Method</th><th>Wyman pH window</th><th>Raw score</th><th>Raw unit</th>'
        '<th>Normalized score</th><th>Status</th><th>Failure stage</th><th>Failure reason</th>'
        '</tr></thead><tbody>',
    ])
    for row in scores:
        case_id, sample, metric = _row_key(row)
        case = cases[case_id]
        failure = failures.get((case_id, sample, metric), {})
        window = "–".join(map(str, case["ph_window"])) if metric == "wyman" else ""
        values = (case_id, case["mode"], sample, METRICS[metric][0], window, row["score"],
                  row["unit"], normalized_score(row["score"], metric, normalization),
                  row["status"], failure.get("stage", ""))
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        reason = escape(_diagnostic(failure.get("error", "")))
        parts.append(f'<tr>{cells}<td class="reason">{reason}</td></tr>')
    parts.append('</tbody></table></div></body></html>')
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(parts) + "\n")


def export_html(results, output, *, target=None):
    root = Path(results)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if (not isinstance(summary, dict) or summary.get("schema_version") != 1
            or summary.get("status") != "completed"):
        raise ValueError("Expected a completed ph_batch result directory")
    config = json.loads((root / "effective_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("cases"), list) or not config["cases"]:
        raise ValueError("Expected a nonempty case list in the effective pH batch config")
    normalization = config.get("normalization")
    if target is not None:
        # An export override keeps the original reference scales and changes
        # only the viewing direction. Legacy results have no scale reference.
        normalization = (dict(normalization, target=target) if normalization is not None
                         else resolve_normalization({"target": target}))
    write_html(root, Path(output), config["cases"], normalization, summary=summary)
    return dict(status="exported", report_html=str(output),
                target=normalization["target"] if normalization else None)

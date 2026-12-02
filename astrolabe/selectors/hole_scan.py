"""Bind selector HOLE artifacts to the inputs actually used to generate them."""

from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from astrolabe.losses.channel_hole import (
    DEFAULT_EFFECTIVE_RADIUS_CUTOFF,
    DEFAULT_END_RADIUS,
    DEFAULT_LATERAL_STEP,
    FRAME_SOURCE_REFERENCE_SPHERES,
    _resolve_hole_executable,
    _resolve_hole_radius_file,
    compute_channel_hole_metrics_for_structure,
    load_channel_scan_summary,
)

_MANIFEST = "scan-binding.json"
_ALIGNED = "input__channel_hole_aligned.pdb"
_SUMMARY = "scan_summary.tsv"


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _render_receipt(binding):
    return json.dumps(binding, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _scan_artifacts(directory, *, expected=None):
    artifacts = {}

    def record(relative_path):
        path = directory / relative_path
        try:
            content = path.read_bytes()
        except OSError as error:
            raise ValueError(f"Cannot read HOLE scan artifact: {path}") from error
        if not content:
            raise ValueError(f"HOLE scan artifact is empty: {path}")
        identity = _digest(content)
        if expected is not None and expected.get(relative_path) != identity:
            raise ValueError(f"HOLE scan artifact differs from the published receipt: {path}")
        artifacts[relative_path] = identity

    record(_SUMMARY)
    record(_ALIGNED)
    rows = load_channel_scan_summary(directory / _SUMMARY)
    if not rows:
        raise ValueError(f"HOLE scan summary contains no scans: {directory / _SUMMARY}")
    for row in rows:
        scan_id = row.get("scan_id")
        if not scan_id or Path(scan_id).name != scan_id or scan_id == "..":
            raise ValueError(f"Invalid HOLE scan ID {scan_id!r} in {directory / _SUMMARY}")
        record(f"{scan_id}/{scan_id}_spheres.pdb")
    if expected is not None and expected.keys() != artifacts.keys():
        raise ValueError(f"HOLE scan artifact list differs from the published receipt: {directory}")
    return artifacts


def _read_input(path):
    resolved = Path(path).expanduser().resolve(strict=True)
    content = resolved.read_bytes()
    return resolved, content, {"path": str(resolved), "sha256": _digest(content)}


def _coordinate_input(source, pose):
    if source is not None:
        path, content = source.path, source.contents
        if content is None:
            path, content, evidence = _read_input(path)
        else:
            evidence = {"path": str(path), "sha256": _digest(content)}
        return content, {"kind": "file", **evidence}, path.suffix
    if pose is None:
        raise ValueError("HOLE selectors require evaluated complex coordinates")
    with TemporaryDirectory(prefix="astrolabe-hole-pose-") as scratch:
        export = Path(scratch) / "pose.pdb"
        pose.dump_pdb(str(export))
        content = export.read_bytes()
    return content, {"kind": "pose", "sha256": _digest(content)}, ".pdb"


def bound_selector_scan(
    step_dir: Path,
    *,
    coordinate_source,
    pose,
    reference_structure_path,
    reference_spheres_path,
    alignment_chains,
    radius_gate_path_len_threshold,
    hole_executable,
    hole_radius_file,
) -> tuple[Path, Path]:
    coordinates, coordinate_evidence, coordinate_suffix = _coordinate_input(coordinate_source, pose)
    ref_structure, ref_coordinates, ref_structure_evidence = _read_input(reference_structure_path)
    ref_spheres, spheres, ref_spheres_evidence = _read_input(reference_spheres_path)
    _, radii, radius_evidence = _read_input(_resolve_hole_radius_file(hole_radius_file))
    executable = _resolve_hole_executable(hole_executable)
    runnable_path = shutil.which(executable)
    declared_path = Path(executable)
    if runnable_path is None and (declared_path.parent == Path(".") or not declared_path.is_file()):
        raise FileNotFoundError(f"Cannot verify the HOLE executable used by the scan: {executable}")
    executable_path, _, executable_evidence = _read_input(runnable_path or declared_path)

    if isinstance(alignment_chains, str):
        alignment_chains = re.split(r"[,\s]+", alignment_chains)
    chain_ids = [str(chain) for chain in (alignment_chains or ()) if str(chain).strip()]
    settings = {
        "frame_source": FRAME_SOURCE_REFERENCE_SPHERES,
        "alignment_chains": chain_ids,
        "lateral_step": DEFAULT_LATERAL_STEP,
        "end_radius": DEFAULT_END_RADIUS,
        "effective_radius_cutoff": DEFAULT_EFFECTIVE_RADIUS_CUTOFF,
        "radius_gate_path_len_threshold": radius_gate_path_len_threshold,
    }
    binding = {
        # Increment this schema when the native input card or preparation changes.
        "schema": 2,
        "coordinate": coordinate_evidence,
        "reference": {"structure": ref_structure_evidence, "spheres": ref_spheres_evidence},
        "settings": {
            **settings,
            "executable": executable_evidence,
            "radius_file": radius_evidence,
            "random_seed": "native_default",
        },
    }
    root = step_dir / "selector-scans"
    scan_dir = root / _digest(_render_receipt(binding).encode("utf-8"))
    if not scan_dir.exists():
        # Older published scans bind inputs only. Keep their identity and
        # selection results without manufacturing an output receipt for them.
        legacy_receipt = _render_receipt({**binding, "schema": 1})
        legacy_dir = root / _digest(legacy_receipt.encode("utf-8"))
        if legacy_dir.exists():
            if (legacy_dir / _MANIFEST).read_text(encoding="utf-8") != legacy_receipt:
                raise ValueError(f"HOLE selector scan does not match its input binding: {legacy_dir}")
            return legacy_dir, legacy_dir / _ALIGNED
        if runnable_path is None:
            raise PermissionError(f"New HOLE scan requires a runnable executable: {executable_path}")
        root.mkdir(parents=True, exist_ok=True)
        # Use a fresh directory: the native runner retains existing per-scan
        # input hard links. Never run it in a legacy or previously published scan.
        with TemporaryDirectory(prefix=".pending-", dir=root) as scratch:
            pending = Path(scratch) / "scan"
            inputs = pending / "inputs"
            inputs.mkdir(parents=True)
            coordinate_copy = inputs / f"input{coordinate_suffix}"
            reference_copy = inputs / f"reference{ref_structure.suffix}"
            # The sphere basename determines the native parent scan ID.
            spheres_copy = inputs / "reference-spheres" / ref_spheres.name
            spheres_copy.parent.mkdir()
            radius_copy = inputs / "radius.rad"
            for path, content in (
                (coordinate_copy, coordinates),
                (reference_copy, ref_coordinates),
                (spheres_copy, spheres),
                (radius_copy, radii),
            ):
                path.write_bytes(content)
            compute_channel_hole_metrics_for_structure(
                structure_path=coordinate_copy,
                reference_structure_path=reference_copy,
                reference_spheres_path=spheres_copy,
                output_dir=pending,
                hole_executable=str(executable_path),
                hole_radius_file=str(radius_copy),
                **settings,
            )
            if _digest(executable_path.read_bytes()) != executable_evidence["sha256"]:
                raise RuntimeError(f"HOLE executable changed during scan: {executable_path}")
            receipt = {**binding, "artifacts": _scan_artifacts(pending)}
            (pending / _MANIFEST).write_text(_render_receipt(receipt), encoding="utf-8")
            try:
                pending.rename(scan_dir)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                # Another process finished the same scan first. All consumers
                # use the published result, not their private in-flight output.
    manifest_path = scan_dir / _MANIFEST
    try:
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read HOLE scan receipt: {manifest_path}") from error
    artifacts = stored.pop("artifacts", None) if isinstance(stored, dict) else None
    if stored != binding:
        raise ValueError(f"HOLE selector scan does not match its input binding: {scan_dir}")
    if not isinstance(artifacts, dict):
        raise ValueError(f"HOLE scan receipt is missing its artifact identities: {manifest_path}")
    _scan_artifacts(scan_dir, expected=artifacts)
    return scan_dir, scan_dir / _ALIGNED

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
)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_input(path):
    resolved = Path(path).expanduser().resolve(strict=True)
    content = resolved.read_bytes()
    return resolved, content, {"path": str(resolved), "sha256": _digest(content)}


def _coordinate_input(structure_path, pose):
    if structure_path is not None:
        path, content, evidence = _read_input(structure_path)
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
    structure_path,
    pose,
    reference_structure_path,
    reference_spheres_path,
    alignment_chains,
    radius_gate_path_len_threshold,
    hole_executable,
    hole_radius_file,
) -> tuple[Path, Path]:
    coordinates, coordinate_evidence, coordinate_suffix = _coordinate_input(structure_path, pose)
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
        "schema": 1,
        "coordinate": coordinate_evidence,
        "reference": {"structure": ref_structure_evidence, "spheres": ref_spheres_evidence},
        "settings": {
            **settings,
            "executable": executable_evidence,
            "radius_file": radius_evidence,
            "random_seed": "native_default",
        },
    }
    receipt = json.dumps(binding, sort_keys=True, indent=2, allow_nan=False) + "\n"
    root = step_dir / "selector-scans"
    scan_dir = root / _digest(receipt.encode("utf-8"))
    manifest = "scan-binding.json"
    if not scan_dir.exists():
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
            (pending / manifest).write_text(receipt, encoding="utf-8")
            try:
                pending.rename(scan_dir)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                # Another process finished the same scan first. All consumers
                # use the published result, not their private in-flight output.
    if (scan_dir / manifest).read_text(encoding="utf-8") != receipt:
        raise ValueError(f"HOLE selector scan does not match its input binding: {scan_dir}")
    return scan_dir, scan_dir / "input__channel_hole_aligned.pdb"

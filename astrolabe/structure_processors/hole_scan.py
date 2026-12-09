"""Bind published HOLE scans to the inputs used to generate them."""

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
    FRAME_SOURCE_EXACT_CYCLIC,
    FRAME_SOURCE_REFERENCE_SPHERES,
    _resolve_hole_executable,
    _resolve_hole_radius_file,
    channel_hole_metrics_from_scan_rows,
    compute_channel_hole_metrics_for_structure,
    load_channel_scan_summary,
)
from astrolabe.core.proposal_input_files import observe_proposal_input_file

_MANIFEST = "scan-binding.json"
_ALIGNED = "input__channel_hole_aligned.pdb"
_EXACT = "input__channel_hole_exact_cyclic.pdb"
_SUMMARY = "scan_summary.tsv"
DIRECT_SCAN_DIRECTORY = "direct-scans"


class AmbiguousDirectScans(ValueError):
    """Several published scans qualify for the same legacy report row."""


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _render_receipt(binding):
    return json.dumps(binding, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _scan_artifacts(directory, aligned_name, *, expected=None):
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
    record(aligned_name)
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
    return artifacts, rows


def _read_input(path):
    observe_proposal_input_file(path)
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
    runtime_context=None,
) -> tuple[Path, Path]:
    coordinates, coordinate_evidence, coordinate_suffix = _coordinate_input(coordinate_source, pose)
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
    scan_dir, _rows = _bound_scan(
        step_dir / "selector-scans",
        coordinates=coordinates,
        coordinate_evidence=coordinate_evidence,
        coordinate_suffix=coordinate_suffix,
        reference_structure_path=reference_structure_path,
        reference_spheres_path=reference_spheres_path,
        executable=_resolve_hole_executable(
            hole_executable, runtime_context=runtime_context
        ),
        radius_file=_resolve_hole_radius_file(
            hole_radius_file, runtime_context=runtime_context
        ),
        settings=settings,
    )
    return scan_dir, scan_dir / _ALIGNED


def bound_coordinate_scan(
    root: Path,
    *,
    structure_path,
    reference_structure_path,
    reference_spheres_path,
    purpose,
    executions,
    hole_executable,
    hole_radius_file,
    settings,
) -> tuple[Path, dict]:
    """Run or reuse a direct scan with its own coordinate and assets."""
    path, coordinates, evidence = _read_input(structure_path)
    scan_dir, rows = _bound_scan(
        root,
        coordinates=coordinates,
        coordinate_evidence={"kind": "file", **evidence, "executions": executions},
        coordinate_suffix=path.suffix,
        reference_structure_path=reference_structure_path,
        reference_spheres_path=reference_spheres_path,
        executable=hole_executable,
        radius_file=hole_radius_file,
        settings=settings,
        purpose=purpose,
    )
    return scan_dir, _direct_metrics(rows, settings)


def _bound_scan(
    root,
    *,
    coordinates,
    coordinate_evidence,
    coordinate_suffix,
    reference_structure_path,
    reference_spheres_path,
    executable,
    radius_file,
    settings,
    purpose=None,
):
    coordinate_name = f"input{coordinate_suffix}"
    inputs = {coordinate_name: coordinates}
    reference = None
    refs = {}
    aligned_name = _EXACT if settings["frame_source"] == FRAME_SOURCE_EXACT_CYCLIC else _ALIGNED
    if aligned_name == _ALIGNED:
        ref_structure, ref_coordinates, structure_evidence = _read_input(reference_structure_path)
        ref_spheres, spheres, spheres_evidence = _read_input(reference_spheres_path)
        refs = {
            "reference_structure_path": f"reference{ref_structure.suffix}",
            # The sphere basename determines the native parent scan ID.
            "reference_spheres_path": Path("reference-spheres") / ref_spheres.name,
        }
        inputs[refs["reference_structure_path"]] = ref_coordinates
        inputs[refs["reference_spheres_path"]] = spheres
        reference = {"structure": structure_evidence, "spheres": spheres_evidence}

    _, inputs["radius.rad"], radius_evidence = _read_input(radius_file)
    runnable_path = shutil.which(executable)
    declared_path = Path(executable)
    if runnable_path is None and (declared_path.parent == Path(".") or not declared_path.is_file()):
        raise FileNotFoundError(f"Cannot verify the HOLE executable used by the scan: {executable}")
    executable_path, _, executable_evidence = _read_input(runnable_path or declared_path)
    binding = {
        # Increment this schema when the native input card or preparation changes.
        "schema": 2,
        "coordinate": coordinate_evidence,
        "reference": reference,
        "settings": {
            **settings,
            "executable": executable_evidence,
            "radius_file": radius_evidence,
            "random_seed": "native_default",
        },
    }
    if purpose is not None:
        binding["purpose"] = purpose
    scan_dir = root / _digest(_render_receipt(binding).encode("utf-8"))
    if not scan_dir.exists():
        if purpose is None:
            # Older selector scans bind inputs only. Keep their identity and
            # selection results without manufacturing an output receipt for them.
            legacy_receipt = _render_receipt({**binding, "schema": 1})
            legacy_dir = root / _digest(legacy_receipt.encode("utf-8"))
            if legacy_dir.exists():
                if (legacy_dir / _MANIFEST).read_text(encoding="utf-8") != legacy_receipt:
                    raise ValueError(f"HOLE selector scan does not match its input binding: {legacy_dir}")
                return legacy_dir, None
        if runnable_path is None:
            raise PermissionError(f"New HOLE scan requires a runnable executable: {executable_path}")
        root.mkdir(parents=True, exist_ok=True)
        # Use a fresh directory: the native runner retains existing per-scan
        # input hard links. Never run it in a legacy or previously published scan.
        with TemporaryDirectory(prefix=".pending-", dir=root) as scratch:
            pending = Path(scratch) / "scan"
            directory = pending / "inputs"
            for relative, content in inputs.items():
                path = directory / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            try:
                compute_channel_hole_metrics_for_structure(
                    structure_path=directory / coordinate_name,
                    output_dir=pending,
                    hole_executable=str(executable_path),
                    hole_radius_file=str(directory / "radius.rad"),
                    **{option: directory / path for option, path in refs.items()},
                    **settings,
                )
                if _digest(executable_path.read_bytes()) != executable_evidence["sha256"]:
                    raise RuntimeError(f"HOLE executable changed during scan: {executable_path}")
                artifacts, _rows = _scan_artifacts(pending, aligned_name)
                receipt = {**binding, "artifacts": artifacts}
                (pending / _MANIFEST).write_text(_render_receipt(receipt), encoding="utf-8")
            except Exception as error:
                if purpose is not None:
                    failed_dir = root / Path(scratch).name.replace(".pending-", ".failed-", 1)
                    try:
                        pending.rename(failed_dir)
                    except OSError as retain_error:
                        error.add_note(f"Could not retain failed HOLE scan: {retain_error}")
                    else:
                        error.add_note(f"Failed HOLE scan retained at {failed_dir}")
                raise
            try:
                pending.rename(scan_dir)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                # Another process finished the same scan first. All consumers
                # use the published result, not their private in-flight output.
    _, rows = _read_bound_scan(scan_dir, expected=binding)
    return scan_dir, rows


def _read_bound_scan(scan_dir, *, expected=None):
    manifest_path = scan_dir / _MANIFEST
    try:
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read HOLE scan receipt: {manifest_path}") from error
    if not isinstance(stored, dict) or stored.get("schema") != 2:
        raise ValueError(f"Invalid HOLE scan receipt: {manifest_path}")
    artifacts = stored.pop("artifacts", None)
    if ((expected is not None and stored != expected)
            or scan_dir.name != _digest(_render_receipt(stored).encode("utf-8"))):
        raise ValueError(f"HOLE scan does not match its input binding: {scan_dir}")
    if not isinstance(artifacts, dict):
        raise ValueError(f"HOLE scan receipt is missing its artifact identities: {manifest_path}")
    settings = stored["settings"]
    aligned_name = _EXACT if settings["frame_source"] == FRAME_SOURCE_EXACT_CYCLIC else _ALIGNED
    _, rows = _scan_artifacts(scan_dir, aligned_name, expected=artifacts)
    return stored, rows


def _direct_metrics(rows, settings):
    return channel_hole_metrics_from_scan_rows(
        rows,
        radius_gate_path_len_threshold=settings["radius_gate_path_len_threshold"],
        softplus_target_min_radius=settings["softplus_target_min_radius"],
        softplus_temperature=settings["softplus_temperature"],
    )


def direct_step_metrics(step_dir):
    """Read a step summary when it identifies a single direct HOLE scan."""
    legacy = step_dir / _SUMMARY
    scans = step_dir / DIRECT_SCAN_DIRECTORY
    directories = sorted(
        path for path in scans.iterdir() if path.is_dir() and not path.name.startswith(".")
    ) if scans.is_dir() else []
    if len(directories) > 1 or (directories and legacy.exists()):
        raise AmbiguousDirectScans(f"Multiple direct HOLE scans for {step_dir}; read their individual receipts")
    if not directories:
        if legacy.exists():
            return channel_hole_metrics_from_scan_rows(load_channel_scan_summary(legacy))
        return None
    receipt, rows = _read_bound_scan(directories[0])
    if receipt.get("purpose") != "direct_loss":
        raise ValueError(f"Expected a direct HOLE Loss scan receipt in {directories[0]}")
    return _direct_metrics(rows, receipt["settings"])

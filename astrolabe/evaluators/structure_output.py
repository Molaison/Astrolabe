"""Stable evaluator structures and legacy root-level projections."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote


def structure_directory(out_dir: Path, alias: str | None = None) -> Path:
    root = Path(out_dir) / "structures"
    directory = root / "evaluators" / ("alias-" + quote(str(alias), safe="")) if alias is not None else root
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def project_structure(path: Path, out_dir: Path, alias: str | None = None) -> Path:
    """Atomically replace the legacy root copy; never alias/link its contents."""
    path = Path(path)
    if alias is None:
        return path
    root = Path(out_dir) / "structures"
    root.mkdir(parents=True, exist_ok=True)
    target = root / path.name
    _copy_structure(path, target)
    return path


def publish_source_structures(scores, out_dir: Path, *, step: int) -> None:
    """Publish source coordinates through the existing step-only projection.

    Scores keep their original source paths and request/sample identities. This
    delivery filename cannot identify an assessment when stages share a step;
    collection must continue to mark that row-to-structure binding unavailable.
    """
    if type(step) is not int or step < 0:
        raise ValueError("Structure publication requires a nonnegative integer step")
    publications = []
    for assembly, path in scores.artifacts.structures.items():
        path = Path(path)
        sources = [source for source in scores.artifacts.sources
                   if source.artifact.assembly == assembly and source.artifact.path == path]
        if len(sources) != 1:
            raise ValueError(f"Structure publication requires one bound original source for {assembly}")
        source, = sources
        artifact = source.artifact
        origin = scores.artifacts.origins.get(assembly)
        if origin is None or (origin.producer, origin.request_id) != (artifact.producer, artifact.request_id):
            raise ValueError(f"{assembly}: delivery and original source have different owners")
        if source.kind == "generated" and artifact not in scores.artifacts.samples:
            raise ValueError(f"{assembly}: generated source does not match a published sample")
        source.verify()
        if Path(assembly).name != assembly or path.suffix.lower() not in {".cif", ".pdb", ".ent", ".mmcif"}:
            raise ValueError(f"Unsupported structure publication name or format: {assembly}, {path}")
        suffix = ".cif" if path.suffix.lower() == ".mmcif" else path.suffix.lower()
        publications.append((path, f"step_{step:03d}_{assembly}_model{suffix}"))
    if publications:
        root = structure_directory(out_dir)
        for path, name in publications:
            _copy_structure(path, root / name)


def _copy_structure(path: Path, target: Path) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as dest, path.open("rb") as source:
            shutil.copyfileobj(source, dest)
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

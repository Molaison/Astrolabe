"""Content proofs and manifest-last publication for rebuildable posthoc outputs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, BinaryIO, Collection

from astrolabe.posthoc.db import database_paths


def _check_output_target(
    target: Path,
    protected_paths: Collection[Path],
    other_targets: Collection[Path] = (),
) -> None:
    if target in protected_paths:
        raise ValueError(f"Posthoc publication would overwrite the source database or its sidecar: {target}")
    if ".posthoc-locks" in target.parts:
        raise ValueError(f"Posthoc publication conflicts with the publication lock directory: {target}")
    if target in other_targets:
        raise ValueError(f"Multiple Posthoc outputs map to the same path: {target}")


def resolve_output_path(
    path: Path,
    *,
    source_db: Path,
    other_targets: Collection[Path] = (),
) -> Path:
    """Preflight a direct writer's destination against its resolved source database."""
    requested = path.expanduser().absolute()
    source_paths = database_paths(source_db)
    _check_output_target(requested, source_paths)
    target = requested.resolve()
    protected_paths = set(source_paths)
    protected_paths.update(source_path.resolve() for source_path in source_paths)
    _check_output_target(target, protected_paths, other_targets)
    return target


def acquire_publication_lock(path: Path) -> BinaryIO:
    """Acquire a stable lock for a publication target. The caller closes it."""
    lock = path.open("a+b")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    except BaseException:
        lock.close()
        raise
    return lock


def content_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_identity(paths: list[Path], context: Any) -> str:
    entries = []

    def visit(path: Path, ancestors: frozenset[Path]) -> None:
        if path.is_dir():
            resolved = path.resolve()
            if resolved in ancestors:
                raise ValueError(f"Cyclic posthoc input directory: {path}")
            entries.append((str(path), "directory"))
            for child in sorted(path.iterdir()):
                visit(child, ancestors | {resolved})
        else:
            entries.append((str(path), content_digest(path) if path.is_file() else "missing"))

    for root in sorted(set(paths)):
        visit(root, frozenset())
    data = json.dumps([context, entries], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".posthoc-manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Publication:
    """Stage all files; a manifest, never file existence, defines the output set.

    Hold the manifest's lock from construction through cleanup so checks of
    existing outputs and all receipt transitions see one publisher at a time.
    Before promotion, failure leaves the old complete bundle untouched. During
    multi-file promotion a PARTIAL manifest fences a mixed set, including after
    process death. Only the final manifest replacement announces completion.
    """

    def __init__(self, manifest: Path, *, source_db: Path | None = None):
        self.manifest = manifest
        self.files: dict[Path, Path] = {}
        self._targets: set[Path] = set()
        self.promoting = False
        self.retain_stage = False
        self._manifest_path = manifest.parent.resolve() / manifest.name
        self._protected_paths = (
            set(database_paths(source_db.expanduser().resolve()))
            if source_db is not None else set()
        )
        _check_output_target(self._manifest_path, self._protected_paths)
        # Keep a stable inode across manifest replacements and waiting writers.
        lock_dir = self._manifest_path.parent / ".posthoc-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        resolved_lock_dir = lock_dir.resolve()
        self._lock_dirs = (lock_dir, resolved_lock_dir)
        self._lock = acquire_publication_lock(resolved_lock_dir / manifest.name)
        try:
            self.stage = Path(tempfile.mkdtemp(prefix=".posthoc-stage-", dir=manifest.parent))
        except BaseException:
            self._lock.close()
            raise

    def __enter__(self) -> Publication:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc is not None:
                self.failed(exc)
        finally:
            self.close()

    def path(self, final: Path) -> Path:
        # Replace an output symlink itself, never its possibly original input.
        final = final.expanduser().absolute()
        target = final.parent.resolve() / final.name
        _check_output_target(target, self._protected_paths, self._targets)
        if target == self._manifest_path:
            raise ValueError(f"Posthoc output conflicts with its publication manifest: {final}")
        if any(target.is_relative_to(directory) for directory in self._lock_dirs):
            raise ValueError(f"Posthoc output conflicts with the publication lock directory: {final}")
        staged = self.stage / f"{len(self.files)}{final.suffix}"
        self.files[final] = staged
        self._targets.add(target)
        return staged

    def publish(self, *, status: str = "COMPLETE", **metadata: Any) -> None:
        outputs = [{"path": str(final), "sha256": content_digest(staged)}
                   for final, staged in self.files.items()]
        payload = {"version": 1, **metadata, "status": "PARTIAL", "outputs": outputs}
        _write_manifest(self.manifest, payload)
        self.promoting = True
        for final, staged in self.files.items():
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, final)
        payload["status"] = status
        _write_manifest(self.manifest, payload)

    def failed(self, exc: BaseException) -> None:
        # An old manifest remains authoritative only while its files are intact.
        payload = {
            "version": 1, "status": "PARTIAL", "outputs": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            intact = False
            if self.manifest.is_file() and not self.promoting:
                try:
                    prior = json.loads(self.manifest.read_text())
                    intact = (prior.get("status") == "COMPLETE"
                              and all(content_digest(Path(item["path"])) == item["sha256"]
                                      for item in prior["outputs"]))
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if not intact:
                _write_manifest(self.manifest, payload)
        except BaseException as proof_error:
            # Evidence cleanup must not turn a scientific failure into an I/O
            # failure or discard the only remaining partial output/proof.
            self.retain_stage = True
            payload.update(
                manifest=str(self.manifest), promoting=self.promoting,
                proof_error=f"{type(proof_error).__name__}: {proof_error}",
                staged_outputs=[{"path": str(final), "staged_path": str(staged)}
                                for final, staged in self.files.items()],
            )
            evidence = self.stage / "partial_manifest.json"
            try:
                evidence.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
            except BaseException as evidence_error:
                exc.add_note(f"Partial evidence write failed: {type(evidence_error).__name__}: {evidence_error}")
            exc.add_note(
                f"Publication proof write failed: {type(proof_error).__name__}: {proof_error}; "
                f"retained staging evidence at {self.stage} (manifest {self.manifest})"
            )

    def close(self) -> None:
        try:
            if not self.retain_stage:
                shutil.rmtree(self.stage, ignore_errors=True)
        finally:
            self._lock.close()

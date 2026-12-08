"""Canonical retention policy and durable output layout helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Mapping


RETENTION_MODES = ("normal", "resume", "durable")
RETENTION_ENV = "ASTROLABE_RETENTION_MODE"


def parse_retention_mode(value: str) -> str:
    """Validate and return a retention mode without coercing input."""

    if not isinstance(value, str) or value not in RETENTION_MODES:
        raise ValueError(
            f"retention mode must be one of {RETENTION_MODES!r}, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class RetentionPolicy:
    mode: str
    keep_full_history: bool
    keep_ephemeral_inputs: bool
    retain_legacy_score_projection: bool
    retain_all_pair_matrices: bool
    sync_worker_sidecars: bool
    compact_on_finish: bool

    def __post_init__(self) -> None:
        parse_retention_mode(self.mode)

    def to_dict(self) -> dict[str, object]:
        return {
            "effective_retention": {
                "mode": self.mode,
                "keep_full_history": self.keep_full_history,
                "keep_ephemeral_inputs": self.keep_ephemeral_inputs,
                "retain_legacy_score_projection": self.retain_legacy_score_projection,
                "retain_all_pair_matrices": self.retain_all_pair_matrices,
                "sync_worker_sidecars": self.sync_worker_sidecars,
                "compact_on_finish": self.compact_on_finish,
            }
        }


def _policy(mode: str) -> RetentionPolicy:
    return RetentionPolicy(
        mode=mode,
        keep_full_history=mode == "durable",
        keep_ephemeral_inputs=mode == "durable",
        retain_legacy_score_projection=mode == "durable",
        retain_all_pair_matrices=mode == "durable",
        sync_worker_sidecars=mode in {"resume", "durable"},
        compact_on_finish=mode == "normal",
    )


def resolve_retention_policy(
    configured: str | None = None,
    *,
    resume: bool = False,
    env: Mapping[str, str] | None = None,
) -> RetentionPolicy:
    """Resolve explicit, environment, and resume retention precedence."""

    if configured is not None:
        mode = parse_retention_mode(configured)
        if resume and mode == "normal":
            raise ValueError(
                "resume=true cannot be combined with retention='normal'; "
                "use 'resume' or 'durable'"
            )
        return _policy(mode)

    environment = os.environ if env is None else env
    if RETENTION_ENV in environment:
        return _policy(parse_retention_mode(environment[RETENTION_ENV]))
    return _policy("resume" if resume else "normal")


@dataclass(frozen=True)
class PersistenceLayout:
    out_dir: Path

    @property
    def framework_root(self) -> Path:
        return self.out_dir / ".framework"

    @property
    def checkpoint_data_root(self) -> Path:
        return self.framework_root / "data"

    @property
    def journal_path(self) -> Path:
        return self.framework_root / "journal.sqlite"

    @property
    def owner_lock_path(self) -> Path:
        return self.framework_root / "owner.lock"

    @property
    def assets_manifest_path(self) -> Path:
        return self.framework_root / "assets.json"

    @property
    def structures_root(self) -> Path:
        return self.out_dir / "structures"

    @property
    def dedup_structures_root(self) -> Path:
        return self.structures_root / "by-sha256"

    @property
    def worker_root(self) -> Path:
        return self.out_dir / ".prediction_workers"

    @property
    def native_refinement_root(self) -> Path:
        return self.out_dir / ".native_refinement"

    @property
    def trajectory_root(self) -> Path:
        return self.out_dir / ".trajectory"

    @classmethod
    def for_output(cls, out_dir: Path | str) -> "PersistenceLayout":
        return cls(Path(out_dir))


def materialize_structure(
    root: Path,
    content: bytes,
    *,
    suffix: str = ".cif",
    sync: bool = False,
) -> tuple[Path, str]:
    """Atomically materialize a content-addressed structure exactly once."""

    if not isinstance(root, Path):
        root = Path(root)
    if not isinstance(content, bytes):
        raise TypeError("structure content must be bytes")
    if not isinstance(suffix, str):
        raise TypeError("structure suffix must be a string")
    if "/" in suffix or "\x00" in suffix:
        raise ValueError("structure suffix must be a filename suffix")
    digest = hashlib.sha256(content).hexdigest()
    target = root / f"{digest}{suffix}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
    except FileExistsError:
        try:
            existing = target.read_bytes()
        except FileNotFoundError:
            raise
        if existing != content:
            raise FileExistsError(
                f"content-addressed structure collision at {target}"
            )
        return target, digest

    try:
        view = memoryview(content)
        written = 0
        while written < len(view):
            written += os.write(descriptor, view[written:])
        if sync:
            os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        raise
    else:
        os.close(descriptor)

    if sync:
        parent_descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    return target, digest

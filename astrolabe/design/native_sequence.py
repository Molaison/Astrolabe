"""Helpers for reading, restoring, and committing live native sequences."""

from __future__ import annotations

from astrolabe.core.runtime_context import resolve_runtime_context


def restore_native_sequence(sequence: str, protomer, segments) -> None:
    """Restore the unique shared sequence; repeated segment references update once."""
    if (
        len(protomer.components) == 1
        and getattr(segments[protomer.components[0]], "length_bounds", None) is not None
    ):
        segment = segments[protomer.components[0]]
        segment.clear_mutations()
        segment.stage_sequence(sequence)
        segment.apply_mutations()
        resolve_runtime_context().design_state.segment_manager.refresh_protomers()
        return
    offset = 0
    restored = set()
    for name in protomer.components:
        segment = segments[name]
        if id(segment) in restored:
            continue
        restored.add(id(segment))
        length = len(segment.sequence)
        segment.sequence = sequence[offset : offset + length]
        segment.clear_mutations()
        segment.clean_up()
        offset += length


def native_sequence_key(protomer, segments, *, mutated: bool = False) -> str:
    seen = set()
    parts = []
    for name in protomer.components:
        segment = segments[name]
        if id(segment) not in seen:
            parts.append(segment.mutated_sequence if mutated else segment.sequence)
            seen.add(id(segment))
    return "".join(parts)


def finalize_pending_mutations(manager=None) -> None:
    """Commit queued legacy segment mutations before candidate capture."""
    if manager is None:
        manager = resolve_runtime_context().design_state.segment_manager
    apply = getattr(manager, "apply_mutations", None)
    if not callable(apply):
        raise RuntimeError("legacy segment manager cannot apply pending mutations")
    apply()


__all__ = [
    "finalize_pending_mutations",
    "native_sequence_key",
    "restore_native_sequence",
]

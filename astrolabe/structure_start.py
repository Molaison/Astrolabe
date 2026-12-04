"""Retired entry: structure_start is config migration only, not a runtime owner.

Use structure_references for coordinates and reference_selection for gates.
"""
from astrolabe.reference_selection import ReferenceGateResult, reference_gate_score_context

__all__ = ["ReferenceGateResult", "reference_gate_score_context"]

"""Composable design: immutable scientific data, typed calls and search.

Importing this module never constructs a model. Scientific families register
their own adapters; the coordinator has no model or molecular task branches.
"""
from .types import (
    Artifact, Assignment, Axis, Blob, Candidate, Capability, Chemical, Complex,
    Conditioning, Continuation, Dependency, EditSpace, Evidence, EvidenceUse, History, Key,
    Measurement, SegmentPlacement, SequenceEntity, Segment, Protomer, Proposal, Reduction, Requirement,
    Sample, Scored, Selection, Subject, System, TrialOutcome, Work,
    key_for, make_candidate, make_system, manifest,
)
from .types import Domain, Occurrence, Polymer  # v1 import aliases, not separate types
from .store import ArrayCodec, DataStore, DataclassCodec, JSONCodec
from .operations import Components, FunctionOperation, operation
from .runtime import Runtime
from .coordinator import run
from .composition import ControlRun, DesignRun

__all__ = [
    "Artifact", "Assignment", "Axis", "Blob", "Candidate", "Capability",
    "Chemical", "Complex", "Segment", "Protomer", "Components", "Conditioning", "Continuation", "ControlRun", "DataStore", "DataclassCodec", "DesignRun",
    "Dependency", "EditSpace", "Evidence", "EvidenceUse", "FunctionOperation",
    "History", "JSONCodec", "ArrayCodec", "Key", "Measurement", "SegmentPlacement",
    "SequenceEntity", "Proposal", "Reduction", "Requirement", "Runtime", "Sample",
    "Domain", "Occurrence", "Polymer",
    "Scored", "Selection", "Subject", "System", "TrialOutcome", "Work",
    "key_for", "make_candidate", "make_system", "manifest", "operation", "run",
]

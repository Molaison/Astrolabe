from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.legacy import LegacyContext
from astrolabe.design.native_mutation_state import (
    NATIVE_MUTATION_CONTEXT_CODEC,
    NATIVE_MUTATION_CONTEXT_SCHEMA,
    MutationContextPolicy,
    NativePendingMutation,
    bind_native_mutation_context,
    capture_native_mutation_contexts,
    native_mutation_segments,
    restore_native_mutation_context,
)
from astrolabe.design.portable_native_math import (
    _apply_pending_mutations,
    validate_mutation_context_artifacts,
    validate_native_mutation_topology,
)
from astrolabe.design.runtime import ContractConflict
from astrolabe.design.store import DataStore
from astrolabe.design.types import (
    Assignment,
    Blob,
    Chemical,
    Polymer,
    Sample,
    key_for,
)
from astrolabe.score_contributions import ScoreContribution


PAPER_SEQUENCES = {
    "A": "+ACDEFGHIKL@shared",
    "B": "shared +MNPQRSTVWY",
}


def _init_globals() -> None:
    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("mutable_protomers", {})
    global_config.init_const("named_files", {})
    global_config.init_const("segment_manager", SegmentManager())


@pytest.fixture(autouse=True)
def _clean_globals():
    _init_globals()
    yield
    global_config.reset()


def _sample() -> Sample:
    return Sample(
        protocol=key_for(("portable-multisegment/sample/v1",)),
        replicate="0",
        seed=17,
        index="1",
    )


def _paper_bundle(tmp_path: Path):
    protomer_a = Protomer("A", PAPER_SEQUENCES["A"], "p")
    protomer_b = Protomer("B", PAPER_SEQUENCES["B"], "p")
    global_config.protomers.update({"A": protomer_a, "B": protomer_b})
    global_config.mutable_protomers.update(
        {"A": protomer_a, "B": protomer_b}
    )
    data = DataStore(tmp_path / "paper-data")
    translation = LegacyContext().capture_candidate(
        assemblies=("AB",),
        data=data,
    )
    return SimpleNamespace(data=data, translation=translation)


def _two_mutable_bundle(tmp_path: Path):
    protomer_a = Protomer("A", "ACDE@shared", "p")
    protomer_b = Protomer("B", "shared FGHI", "p")
    global_config.protomers.update({"A": protomer_a, "B": protomer_b})
    global_config.mutable_protomers.update(
        {"A": protomer_a, "B": protomer_b}
    )
    data = DataStore(tmp_path / "mutable-data")
    translation = LegacyContext().capture_candidate(
        assemblies=("AB",),
        data=data,
    )
    return SimpleNamespace(data=data, translation=translation)


def _capture(
    bundle,
    *,
    selectors: list[dict[str, object]] | None = None,
    contributions: list[ScoreContribution] | None = None,
):
    policy = MutationContextPolicy(
        "test/portable-native-multisegment/context/v1",
        NATIVE_MUTATION_CONTEXT_SCHEMA,
    )
    drafts = capture_native_mutation_contexts(
        bundle.data,
        policy=policy,
        runtime_config={
            "mutator_selector_score_contexts": (
                [{"global": "selector"}] if selectors is None else selectors
            ),
            "score_contributions": [] if contributions is None else contributions,
        },
    )
    return policy, drafts


def _bind_all(bundle, drafts, *, base, proposed, sample):
    return tuple(
        bind_native_mutation_context(
            draft,
            data=bundle.data,
            system=bundle.translation.system,
            base=base,
            proposed=proposed,
            sample=sample,
        )[1]
        for draft in drafts
    )


def _validate(bundle, artifacts, *, base, proposed, sample, policy):
    proposal = SimpleNamespace(
        candidate=proposed,
        artifacts=tuple(artifacts),
    )
    return validate_mutation_context_artifacts(
        proposal,
        before=SimpleNamespace(candidate=base),
        sample=sample,
        step=1,
        policy=policy,
        data=bundle.data,
        system=bundle.translation.system,
        contract_seed=17,
    )


def _segment_mutation_snapshot():
    return {
        name: tuple(segment.mutations or ())
        for name, segment in native_mutation_segments()
    }


def test_topology_preflight_rejects_native_segment_without_physical_occurrence(
    tmp_path: Path,
) -> None:
    bundle = _paper_bundle(tmp_path)
    partial = LegacyContext().capture_candidate(
        assemblies=("A",),
        data=bundle.data,
    )

    with pytest.raises(ValueError, match="lack selected physical polymer"):
        validate_native_mutation_topology(
            system=partial.system,
            candidate=partial.candidate,
        )


def test_plural_context_rejects_changed_chemical_assignment(tmp_path: Path) -> None:
    bundle = _paper_bundle(tmp_path)
    base_graph = Blob(key_for(("chemical/base",)), "test/chemical/v1")
    changed_graph = Blob(key_for(("chemical/changed",)), "test/chemical/v1")
    base_assignments = bundle.translation.candidate.assignments + (
        Assignment("ligand", Chemical(base_graph)),
    )
    changed_assignments = bundle.translation.candidate.assignments + (
        Assignment("ligand", Chemical(changed_graph)),
    )
    base = SimpleNamespace(
        identity=bundle.translation.candidate.identity,
        assignments=base_assignments,
    )
    changed = SimpleNamespace(
        identity=bundle.translation.candidate.identity,
        assignments=changed_assignments,
    )

    with pytest.raises(ContractConflict, match="non-polymer assignment"):
        validate_mutation_context_artifacts(
            SimpleNamespace(candidate=changed, artifacts=()),
            before=SimpleNamespace(candidate=base),
            sample=None,
            step=1,
            policy=None,
            data=bundle.data,
            system=bundle.translation.system,
            contract_seed=17,
        )


@pytest.mark.parametrize(
    ("variant", "message"),
    [
        ("missing", "order/coverage"),
        ("duplicate", "duplicate mutation-context artifacts"),
        ("reordered", "order/coverage"),
    ],
)
def test_plural_context_rejects_partial_duplicate_or_reordered_coverage(
    tmp_path: Path,
    variant: str,
    message: str,
) -> None:
    bundle = _paper_bundle(tmp_path)
    policy, drafts = _capture(bundle)
    sample = _sample()
    artifacts = _bind_all(
        bundle,
        drafts,
        base=bundle.translation.candidate,
        proposed=bundle.translation.candidate,
        sample=sample,
    )
    before = _segment_mutation_snapshot()
    invalid = {
        "missing": artifacts[:1],
        "duplicate": (artifacts[0], artifacts[0]),
        "reordered": tuple(reversed(artifacts)),
    }[variant]

    with pytest.raises((ContractConflict, ValueError), match=message):
        _validate(
            bundle,
            invalid,
            base=bundle.translation.candidate,
            proposed=bundle.translation.candidate,
            sample=sample,
            policy=policy,
        )

    assert _segment_mutation_snapshot() == before


def test_plural_context_rejects_mismatched_global_selector_records(
    tmp_path: Path,
) -> None:
    bundle = _paper_bundle(tmp_path)
    policy, first = _capture(bundle, selectors=[{"global": "first"}])
    _second_policy, second = _capture(
        bundle,
        selectors=[{"global": "second"}],
    )
    sample = _sample()
    artifacts = _bind_all(
        bundle,
        (first[0], second[1]),
        base=bundle.translation.candidate,
        proposed=bundle.translation.candidate,
        sample=sample,
    )
    before = _segment_mutation_snapshot()

    with pytest.raises(ContractConflict, match="global selector"):
        _validate(
            bundle,
            artifacts,
            base=bundle.translation.candidate,
            proposed=bundle.translation.candidate,
            sample=sample,
            policy=policy,
        )

    assert _segment_mutation_snapshot() == before


def test_tampered_second_context_is_rejected_before_any_segment_mutation(
    tmp_path: Path,
) -> None:
    bundle = _paper_bundle(tmp_path)
    policy, drafts = _capture(bundle)
    sample = _sample()
    artifacts = list(
        _bind_all(
            bundle,
            drafts,
            base=bundle.translation.candidate,
            proposed=bundle.translation.candidate,
            sample=sample,
        )
    )
    state = restore_native_mutation_context(artifacts[1], bundle.data)
    damaged_content = bundle.data.put(
        replace(state, working_sequence="MUTATED-LENGTH"),
        NATIVE_MUTATION_CONTEXT_CODEC,
    )
    artifacts[1] = replace(artifacts[1], content=damaged_content)
    before = _segment_mutation_snapshot()

    with pytest.raises((ContractConflict, ValueError)):
        _validate(
            bundle,
            artifacts,
            base=bundle.translation.candidate,
            proposed=bundle.translation.candidate,
            sample=sample,
            policy=policy,
        )

    assert _segment_mutation_snapshot() == before


def test_two_ordered_pending_mutable_contexts_apply_together_and_reuse_global_payload(
    tmp_path: Path,
) -> None:
    bundle = _two_mutable_bundle(tmp_path)
    contribution = ScoreContribution(
        source="test/portable-native-multisegment",
        metric_name="ordered",
        value=np.asarray([17.0, 23.0], dtype=np.float32),
    )
    policy, drafts = _capture(bundle, contributions=[contribution])
    sample = _sample()
    assignments = []
    changed_drafts = []
    for draft, assignment in zip(
        drafts,
        bundle.translation.candidate.assignments,
        strict=True,
    ):
        assert isinstance(assignment.value, Polymer)
        position = 1 if draft.variable == "A_1" else 2
        target = (
            "A"
            if assignment.value.tokens[position] != "A"
            else "C"
        )
        tokens = list(assignment.value.tokens)
        tokens[position] = target
        working = "".join(tokens)
        assignments.append(
            Assignment(
                assignment.variable,
                Polymer(
                    assignment.value.kind,
                    tuple(tokens),
                    assignment.value.modifications,
                ),
            )
        )
        changed_drafts.append(
            replace(
                draft,
                pending_mutations=(
                    NativePendingMutation(
                        position=position,
                        from_token=assignment.value.tokens[position],
                        to_token=target,
                        entropy=0.25,
                        score=0.75,
                    ),
                ),
                working_sequence=working,
            )
        )
    proposed = bundle.translation.system.edit(
        bundle.translation.candidate,
        tuple(assignments),
        data=bundle.data,
    )
    artifacts = _bind_all(
        bundle,
        tuple(changed_drafts),
        base=bundle.translation.candidate,
        proposed=proposed,
        sample=sample,
    )
    states = _validate(
        bundle,
        artifacts,
        base=bundle.translation.candidate,
        proposed=proposed,
        sample=sample,
        policy=policy,
    )

    runtime_config = {}
    _apply_pending_mutations(
        states,
        runtime_config=runtime_config,
        data=bundle.data,
        system=bundle.translation.system,
        candidate=bundle.translation.candidate,
    )

    segments = native_mutation_segments()
    assert [name for name, _segment in segments] == ["A_1", "B_2"]
    assert [
        (mutation[0], mutation[1], mutation[2])
        for _name, segment in segments
        for mutation in segment.mutations
    ] == [
        (1, states[0].sequence_before_pending[1], states[0].working_sequence[1]),
        (2, states[1].sequence_before_pending[2], states[1].working_sequence[2]),
    ]
    assert runtime_config["mutator_selector_score_contexts"] == [
        {"global": "selector"}
    ]
    restored_contribution, = runtime_config["score_contributions"]
    np.testing.assert_array_equal(
        restored_contribution.value,
        np.asarray([17.0, 23.0], dtype=np.float32),
    )

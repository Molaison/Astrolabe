from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.branch_types import (
    BranchJob,
)
from astrolabe.design.branching import BranchingPolicy
from astrolabe.design.legacy import LegacyContext, capture_legacy_candidate
from astrolabe.design.native_refinement import (
    NativeMeasurement,
    NativeProposal,
    NativeRefinementOwner,
    NativeRefinementSpec,
    run_native_refinement,
)
from astrolabe.design.store import DataStore
from astrolabe.design.types import Key
from astrolabe.evaluators.utils import StandardScores


@pytest.fixture(autouse=True)
def clean_legacy_globals():
    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("mutable_protomers", {})
    global_config.init_const("named_files", {})
    global_config.init_const("segment_manager", SegmentManager())
    yield
    global_config.reset()


class FakeMutator:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.calls = []
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class FakeEvaluator:
    def __init__(self, output: Path, events: list[str]) -> None:
        self.output = output
        self.events = events
        self.calls = []
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def _candidate_label(candidate) -> str:
    from astrolabe.design.types import Polymer

    tokens = []
    for assignment in candidate.assignments:
        value = assignment.value
        if isinstance(value, Polymer):
            tokens.extend(value.tokens)
    return "".join(tokens)


def _fixture(tmp_path):
    protomer = Protomer("A", "AC@shared", "p")
    global_config.protomers["A"] = protomer
    global_config.mutable_protomers["A"] = protomer
    data = DataStore(tmp_path / "data")
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=("A",), data=data)
    events = []
    instances = {"mutator": [], "evaluator": []}

    def load_mutator():
        events.append("mutator")
        value = FakeMutator(events)
        instances["mutator"].append(value)
        return value

    def load_evaluator():
        events.append("evaluator")
        value = FakeEvaluator(tmp_path / "prediction.cif", events)
        instances["evaluator"].append(value)
        return value

    prediction_seeds = []
    proposal_seeds = []

    def propose(
        mutator,
        candidate,
        scores,
        *,
        seed,
        step,
        generation,
        parent_id,
        proposal_index,
        output,
    ):
        mutator.calls.append(
            {
                "seed": seed,
                "step": step,
                "sequence": _candidate_label(candidate),
                "score": float(scores.plddt["A"][0].mean()),
            }
        )
        proposal_seeds.append(seed)
        segment = global_config.segments[protomer.components[0]]
        segment.sequence = "GC"
        captured = capture_legacy_candidate(assemblies=("A",), data=data)
        return NativeProposal(captured.candidate, _candidate_label(captured.candidate))

    def evaluate(
        evaluator,
        candidate,
        *,
        seed,
        step,
        assemblies,
        output,
        proposal_id,
    ):
        prediction_seeds.append(seed)
        sequence = _candidate_label(candidate)
        evaluator.calls.append((sequence, seed, step, tuple(assemblies), proposal_id))
        evaluator.output.write_bytes(f"model:{sequence}\n".encode("ascii"))
        values = np.asarray(
            [0.25, 0.75] if sequence == "AC" else [0.5, 0.9],
            dtype=np.float32,
        )
        return StandardScores(
            names=["A"],
            plddt={"A": [values]},
            complex_paths={"A": evaluator.output},
            per_proto_scores={"A": [values.astype(np.float64)]},
        )

    def measure(candidate, scores, job):
        values = np.asarray(scores.plddt["A"][0], dtype=float)
        return NativeMeasurement(
            score=float(values.mean()),
            metrics={
                "tokens": _candidate_label(candidate),
                "evaluation_id": job.id,
                "numpy_scalar": np.float64(values.mean()),
            },
            structure_path=str(scores.complex_paths["A"]),
        )

    spec = NativeRefinementSpec(
        output=tmp_path,
        seed=71,
        width=1,
        proposals_per_parent=1,
        max_evaluations=3,
        evaluator_alias="fake_fold",
        mutator_alias="fake_mutator",
        assemblies=("A",),
        initial_candidate=translation.candidate,
        context=context,
        translation=translation,
        data=data,
        load_mutator=load_mutator,
        load_evaluator=load_evaluator,
        propose=propose,
        evaluate=evaluate,
        measure=measure,
        label=_candidate_label,
        proposal_seed=lambda seed, step: (seed * 100003 + step) % 2147483647 or 1,
    )
    return spec, events, instances, prediction_seeds, proposal_seeds


def test_nonfinite_measurement_fails_without_inventing_a_member(tmp_path):
    spec, _, instances, _, _ = _fixture(tmp_path)

    def invalid_measurement(candidate, scores, job):
        values = np.asarray(scores.plddt["A"][0], dtype=float)
        score = float(values.mean())
        return NativeMeasurement(
            score=float("nan") if job.id else score,
            metrics={"job": job.id},
            structure_path=str(scores.complex_paths["A"]),
        )

    invalid = NativeRefinementSpec(
        output=spec.output,
        seed=spec.seed,
        width=spec.width,
        proposals_per_parent=spec.proposals_per_parent,
        max_evaluations=spec.max_evaluations,
        evaluator_alias=spec.evaluator_alias,
        mutator_alias=spec.mutator_alias,
        assemblies=spec.assemblies,
        initial_candidate=spec.initial_candidate,
        context=spec.context,
        translation=spec.translation,
        data=spec.data,
        load_mutator=spec.load_mutator,
        load_evaluator=spec.load_evaluator,
        propose=spec.propose,
        evaluate=spec.evaluate,
        measure=invalid_measurement,
        label=spec.label,
        proposal_seed=spec.proposal_seed,
    )
    owner = NativeRefinementOwner(invalid)
    root = owner.execute(owner.root_job(protocol=Key("2" * 64))).value
    proposal = owner.execute(
        BranchJob(
            phase="propose",
            id=1,
            generation=1,
            seed=71 * 100003 + 1,
            parent=root,
            slot=1,
        )
    ).value
    with pytest.raises(ValueError, match="finite"):
        owner.execute(
            BranchJob(
                phase="evaluate",
                id=1,
                generation=1,
                seed=71,
                parent=root,
                proposal=proposal,
                slot=1,
            )
        )
    assert owner.evaluations == 1
    owner.shutdown()
    assert len(instances["mutator"]) == 1


def test_duplicate_proposals_consume_attempt_quota_without_replacement(tmp_path):
    spec, _, _, prediction_seeds, _ = _fixture(tmp_path)
    events = []

    def propose_duplicate(
        mutator,
        candidate,
        scores,
        *,
        seed,
        step,
        generation,
        parent_id,
        proposal_index,
        output,
    ):
        return NativeProposal(candidate, spec.label(candidate))

    spec = replace(
        spec,
        max_evaluations=2,
        proposals_per_parent=2,
        propose=propose_duplicate,
        on_event=lambda name, fields: events.append(name),
    )
    policy = BranchingPolicy(
        width=1,
        proposals_per_parent=2,
        max_evaluations=2,
        proposal_cap=20,
        seed=71,
        evaluation_seed=71,
        quota_mode="attempts",
        expansion="round_robin",
        proposal_batch_size=1,
        evaluation_width=1,
        pipeline=False,
        immediate_evaluation=True,
        max_generations=1,
    )
    result = run_native_refinement(
        spec,
        policy=policy,
        protocol=Key("6" * 64),
    )
    assert prediction_seeds == [71]
    assert result.proposals == 2
    assert result.state.proposals == 2
    assert result.state.duplicates == 2
    assert len(result.state.records) == 1
    assert events.count("duplicate_proposal") == 2
    result.owner.shutdown()


def test_control_run_failure_shuts_down_evaluator_and_mutator(tmp_path):
    spec, _, instances, _, _ = _fixture(tmp_path)
    original_measure = spec.measure

    def fail_child_measurement(candidate, scores, job):
        result = original_measure(candidate, scores, job)
        if job.id == 0:
            return result
        return replace(result, score=float("nan"))

    spec = replace(
        spec,
        max_evaluations=2,
        measure=fail_child_measurement,
    )
    policy = BranchingPolicy(
        width=1,
        proposals_per_parent=1,
        max_evaluations=2,
        proposal_cap=20,
        seed=71,
        evaluation_seed=71,
        quota_mode="attempts",
        immediate_evaluation=True,
    )
    with pytest.raises(ValueError, match="finite"):
        run_native_refinement(
            spec,
            policy=policy,
            protocol=Key("7" * 64),
        )
    assert instances["mutator"][0].shutdown_calls == 1
    assert instances["evaluator"][0].shutdown_calls == 1


def test_evaluator_construction_failure_cleans_up_mutator(tmp_path):
    spec, _, instances, _, _ = _fixture(tmp_path)

    def fail_evaluator():
        raise RuntimeError("evaluator startup failed")

    broken = replace(spec, load_evaluator=fail_evaluator)
    with pytest.raises(RuntimeError, match="evaluator startup"):
        NativeRefinementOwner(broken)
    assert instances["mutator"][0].shutdown_calls == 1

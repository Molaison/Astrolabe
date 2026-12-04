from __future__ import annotations

from dataclasses import dataclass

import pytest

from astrolabe.design.coordinator import run
from astrolabe.design.native_trial import RefinementTrial
from astrolabe.design.operations import operation
from astrolabe.design.runtime import Runtime
from astrolabe.design.search import BeamSearchPolicy
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import (
    AssessRequest,
    Assessment,
    Assignment,
    Candidate,
    Dependency,
    Domain,
    Evidence,
    EvidenceUse,
    Occurrence,
    Polymer,
    PredictRequest,
    Proposal,
    Proposals,
    ProposeRequest,
    Sample,
    SamplingPolicy,
    Scored,
    Work,
    key_for,
    make_candidate,
    make_system,
    manifest,
)


def _prediction_evidence(request, candidate):
    inputs = manifest((
        Dependency("system", request.system.identity),
        Dependency("candidate", candidate.identity),
        Dependency("sample", key_for(request.samples[0])),
    ))
    return Evidence(
        identity=key_for(("refinement-test/evidence/v1", candidate.identity, inputs)),
        evaluated_candidate=candidate.identity,
        artifacts=(),
        measurements=(),
        inputs=inputs,
    )


@dataclass(frozen=True)
class _Fixture:
    trial: RefinementTrial
    root: Candidate
    sample: Sample


def _fixture(*, mismatch_children=False):
    store = DataStore()
    codec = JSONCodec("refinement-test/object/v1")
    topology = store.put({"nodes": ["shared"]}, codec)
    index_map = store.put({"positions": [0, 1]}, codec)
    occurrence = Occurrence(
        identity=key_for("refinement-test/occurrence/v1"),
        state="state", assembly="assembly", chain="A",
        component="component.shared", variable="shared", index_map=index_map,
    )
    system = make_system(
        ("shared",), (occurrence,), topology, (Domain("shared", (), (), None),),
    )
    root = make_candidate(system, (Assignment("shared", Polymer("protein", ("A", "A"), ())),))
    protocol = key_for("refinement-test/sampling/v1")
    sample = Sample(protocol=protocol, replicate="root", seed=17, index="0")
    sampling = SamplingPolicy(protocol, store.put({"temperature": 1.0}, codec))

    def propose(request):
        child = system.edit(request.working, (Assignment("shared", Polymer("protein", ("G", "A"), ())),))
        return Proposals((Proposal(
            identity=key_for(("refinement-test/proposal/v1", request.sample, child.identity)),
            parents=tuple(parent.identity for parent in request.parents),
            base=request.working.identity, candidate=child, protocol=request.sampling.identity,
            used_evidence=tuple(item.evidence.identity for item in request.evidence),
        ),))

    def predict(request):
        return _prediction_evidence(request, root if mismatch_children else request.candidate)

    def assess(request):
        inputs = manifest((
            Dependency("evidence", request.evidence.identity),
            Dependency("history", request.history.revision),
        ))
        return Assessment(
            evidence=request.evidence.identity, objective_revision=request.objective_revision,
            history_revision=request.history.revision, values=(1.0,), gates=(), inputs=inputs,
        )

    version = "refinement-test/v1"
    trial = RefinementTrial(
        system,
        propose=operation("propose", ProposeRequest, Proposals, propose, version=version),
        predict=operation(
            "predict", PredictRequest, Evidence, predict, version=version, paid_boundary="prediction",
        ),
        assess=operation("assess", AssessRequest, Assessment, assess, version=version),
        sampling=sampling, assemblies=("assembly",), root_sample=sample,
    )
    return _Fixture(trial, root, sample)


def _synthetic_scored(fixture: _Fixture, candidate: Candidate) -> Scored:
    request = PredictRequest(
        fixture.trial.system,
        candidate,
        ("assembly",),
        (),
        (),
        (fixture.sample,),
    )
    evidence = _prediction_evidence(request, candidate)
    inputs = manifest(
        (
            Dependency("evidence", evidence.identity),
            Dependency(
                "history",
                key_for("refinement-test/history/v1"),
            ),
        )
    )
    assessment = Assessment(
        evidence=evidence.identity,
        objective_revision=fixture.trial.assess.descriptor.identity,
        history_revision=key_for("refinement-test/history/v1"),
        values=(1.0,),
        gates=(),
        inputs=inputs,
    )
    return Scored(candidate, evidence, assessment)


def test_malformed_stages_and_multi_parent_work_are_rejected_before_calls() -> None:
    fixture = _fixture()
    runtime = Runtime(fixture.trial.parts)
    try:
        root = _synthetic_scored(fixture, fixture.root)
        other_candidate = fixture.trial.system.edit(
            fixture.root,
            (
                Assignment(
                    "shared",
                    Polymer("protein", ("A", "G"), ()),
                ),
            ),
        )
        other = _synthetic_scored(fixture, other_candidate)

        with pytest.raises(
            ValueError,
            match="Unsupported refinement stage",
        ):
            fixture.trial.perform(
                Work(
                    identity="unsupported",
                    parents=(root,),
                    stage="unsupported",
                    sample=fixture.sample,
                ),
                runtime,
            )
        with pytest.raises(
            ValueError,
            match="declared parents",
        ):
            fixture.trial.perform(
                Work(
                    identity="no-parent",
                    parents=(),
                    stage="propose",
                    sample=fixture.sample,
                ),
                runtime,
            )
        with pytest.raises(
            ValueError,
            match="explicit working candidate",
        ):
            fixture.trial.perform(
                Work(
                    identity="multi-parent",
                    parents=(root, other),
                    stage="search",
                    sample=fixture.sample,
                ),
                runtime,
            )
        with pytest.raises(
            ValueError,
            match="Current evidence must belong",
        ):
            EvidenceUse(
                other.evidence,
                "current",
                root.candidate.identity,
            )
        assert runtime.attempts() == ()
    finally:
        runtime.close()


def test_child_prediction_evidence_must_match_current_candidate() -> None:
    fixture = _fixture(mismatch_children=True)
    runtime = Runtime(
        fixture.trial.parts,
        budgets={"prediction": 2},
    )
    try:
        with pytest.raises(
            ValueError,
            match="Evidence belongs to another candidate",
        ):
            run(
                fixture.trial.system,
                fixture.root,
                fixture.trial,
                BeamSearchPolicy(rounds=1, width=1, offspring=1, max_work=2, seed=29, directions=("max",)),
                runtime,
                capacity=8,
            )
        rounds = tuple(
            attempt.key.named_round
            for attempt in runtime.attempts()
        )
        assert rounds == (
            "root/predict",
            "root/assess",
            "propose",
            "child/0/predict",
            "child/0/assess",
        )
        assert rounds.count("child/0/predict") == 1
    finally:
        runtime.close()

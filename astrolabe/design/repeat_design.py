"""Compose typed operations into one bounded, repeatable Trial."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .types import (
    Artifact, ArtifactBank, AssessRequest, Assessment, ChooseArtifactRequest,
    Conditioning, Dependency, Evidence, EvidenceUse, Initialized, InitializeRequest,
    MeasureRequest, Measurement, PackRequest, PackedStates, PredictRequest,
    Proposal, Proposals, ProposeRequest, Requirement, Sample, Scored, SelectRequest,
    Selection, TransformRequest, TrialOutcome, key_for,
)


@dataclass(frozen=True)
class RepeatDesignOperations:
    initialize: str
    predict: str
    transform: str
    choose: str
    select: str
    pack: str
    propose: str
    measure: str
    assess: str
    condition: str | None = None


class RepeatDesignTrial:
    """Single-child rounds with one explicitly selected coordinate state.

    Only the last round is offered to the search policy. Earlier proposals and
    observations retain their own Runtime receipts. The policy sees one Work.
    """

    def __init__(self, *, system, parts, operations, assemblies, rounds,
                 root_sample, sampling, artifact_index, ties, state_weights,
                 conditioner=None, enforcement="required"):
        if type(rounds) is not int or rounds < 1:
            raise ValueError("repeat_design rounds must be a positive integer")
        if (not isinstance(assemblies, tuple) or len(assemblies) != 1
                or assemblies[0] not in {item.assembly for item in system.occurrences}):
            raise ValueError("repeat_design requires one explicitly selected system assembly")
        if type(artifact_index) is not int or artifact_index < 0:
            raise ValueError("repeat_design artifact_index must be nonnegative")
        if enforcement not in ("required", "optional"):
            raise ValueError("Conditioning enforcement must be required or optional")
        self.system = system
        self.rounds = rounds
        self.assemblies = assemblies
        self.occurrences = tuple(item for item in system.occurrences if item.assembly == assemblies[0])
        self.root_sample = root_sample
        self.sampling = parts.sampling(sampling)
        self.artifact_index = artifact_index
        self.ties = ties
        self.state_weights = state_weights
        self.initialize = parts.operation(operations.initialize, InitializeRequest, Initialized)
        self.predict = parts.operation(operations.predict, PredictRequest, Evidence)
        self.transform = parts.operation(operations.transform, TransformRequest, ArtifactBank)
        self.choose = parts.operation(operations.choose, ChooseArtifactRequest, Artifact)
        self.select = parts.operation(operations.select, SelectRequest, Selection)
        self.pack = parts.operation(operations.pack, PackRequest, PackedStates)
        self.propose = parts.operation(operations.propose, ProposeRequest, Proposals)
        self.measure = parts.operation(operations.measure, MeasureRequest, Measurement)
        self.assess = parts.operation(operations.assess, AssessRequest, Assessment)
        self.condition = conditioner
        if (conditioner is None) != (operations.condition is None):
            raise ValueError("Conditioning alias and typed conditioner must be supplied together")
        self.requirements = parts.requirements(tuple(dict.fromkeys(
            alias for alias in vars(operations).values() if alias is not None)))
        if conditioner is not None:
            operation, capability = conditioner
            if (operation.descriptor.alias != operations.condition
                    or operation.descriptor.result_type is not Conditioning):
                raise TypeError("Conditioning operation signature or alias differs from its owner")
            requirement = Requirement(operations.predict, capability, enforcement)
            if enforcement == "required" and capability not in self.predict.descriptor.capabilities:
                raise ValueError(f"{operations.predict}: missing required conditioning capability {capability.name}")
            self.requirements += (requirement,)
        self.objective_revision = self.assess.descriptor.identity
        self.identity = key_for(("astrolabe.repeat_design/v1", system.identity,
                                 operations, assemblies, rounds, root_sample,
                                 self.sampling, artifact_index, ties, state_weights,
                                 self.requirements, self.objective_revision))

    def _evaluate(self, label, candidate, conditioning, sources, sample, runtime):
        evidence = runtime.call(f"{label}/predict", self.predict, PredictRequest(
            self.system, candidate, self.assemblies, conditioning, sources, (sample,)))
        artifact, = evidence.artifacts
        if (evidence.evaluated_candidate != candidate.identity
                or artifact.candidate != candidate.identity or artifact.sample != sample
                or artifact.occurrences != self.occurrences):
            raise ValueError("Prediction evidence differs from the requested candidate, sample or assembly")
        measurement = runtime.call(f"{label}/measure", self.measure, MeasureRequest(
            self.system, candidate, (EvidenceUse(evidence, "current", candidate.identity),), ()))
        evidence = evidence.with_measurements((measurement,))
        assessment = runtime.call(f"{label}/assess", self.assess, AssessRequest(
            candidate, evidence, runtime.history, self.objective_revision))
        if (assessment.evidence != evidence.identity
                or assessment.objective_revision != self.objective_revision
                or assessment.history_revision != runtime.history.revision):
            raise ValueError("Assessment differs from the issued evidence, history or objective")
        return Scored(candidate, evidence, assessment)

    def root(self, candidate, runtime):
        initial = runtime.call("root/initialize", self.initialize,
                               InitializeRequest(self.system, self.root_sample))
        if initial.candidate != candidate:
            raise ValueError("Initialization differs from the configured starting candidate")
        sources = ()
        if initial.evidence is not None:
            if initial.evidence.evaluated_candidate != candidate.identity:
                raise ValueError("Initialization published another candidate's evidence")
            sources = (Dependency("initial-evidence", initial.evidence.identity),)
        return self._evaluate("root", candidate, (), sources, self.root_sample, runtime)

    def perform(self, work, runtime):
        current, = work.parents
        proposals: list[Proposal] = []
        for index in range(self.rounds):
            label = f"design/{index}"
            sample = replace(work.sample, replicate=f"{work.sample.replicate}/{label}", index=str(index),
                             seed=((work.sample.seed + index - 1) % (2**32 - 1)) + 1)
            source, = current.evidence.artifacts
            bank = runtime.call(f"{label}/transform", self.transform, TransformRequest(source))
            artifact = runtime.call(f"{label}/choose", self.choose, ChooseArtifactRequest(bank, self.artifact_index))
            if (artifact not in bank.artifacts or artifact.candidate != current.candidate.identity
                    or artifact.occurrences != source.occurrences or artifact.sample != source.sample
                    or source.identity not in artifact.derived_from):
                raise ValueError("Selected transform result does not derive from the round's evidence")
            # Selector reads transformed coordinates, with their own evidence and
            # no inherited prediction measurements.
            transformed = Evidence(key_for(("transform-guidance/v1", artifact.identity)),
                                   artifact.candidate, (artifact,), (), artifact.inputs)
            guidance = EvidenceUse(transformed, "base_guidance", current.candidate.identity)
            base = EvidenceUse(current.evidence, "base_guidance", current.candidate.identity)
            selected = runtime.call(f"{label}/select", self.select, SelectRequest(
                self.system, current.candidate, (guidance,)))
            packed = runtime.call(f"{label}/pack", self.pack, PackRequest(
                (artifact,), (selected,), self.ties, self.state_weights))
            result = runtime.call(f"{label}/propose", self.propose, ProposeRequest(
                self.system, tuple(parent.candidate for parent in work.parents),
                current.candidate, (base, guidance), (selected,), packed, self.sampling, sample))
            proposal, = result.items
            if (proposal.parents != tuple(parent.candidate.identity for parent in work.parents)
                    or proposal.base != current.candidate.identity
                    or proposal.candidate != self.system.edit(current.candidate, proposal.candidate.assignments,
                                                              data=runtime.data)):
                raise ValueError("Proposal has incompatible parents, working base or candidate")
            proposals.append(proposal)
            conditioning = ()
            if self.condition is not None:
                operation, _ = self.condition
                condition_artifact, = proposal.artifacts or (artifact,)
                request = operation.descriptor.request_type(proposal.candidate, condition_artifact)
                conditioning = (runtime.call(f"{label}/condition", operation, request),)
            current = self._evaluate(label, proposal.candidate, conditioning,
                                     (Dependency("proposal", proposal.identity),
                                      Dependency("round-base", current.evidence.identity)), sample, runtime)
        return TrialOutcome(work.identity, "completed", tuple(proposals), (current,), ())

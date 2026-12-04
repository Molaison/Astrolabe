from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import astrolabe.design.native_mutation as native_mutation_module
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import (
    Protomer,
    ProtomerTypes,
    Segment,
    SegmentManager,
)
from astrolabe.design.legacy import LegacyContext, translate_legacy_state
from astrolabe.design.native_mutation import (
    UnsupportedNativeMutation,
    make_mutator_operation,
)
from astrolabe.design.native_mutation_state import (
    NATIVE_MUTATION_CONTEXT_SCHEMA,
    MutationContextPolicy,
    UnsupportedMutationContext,
    capture_native_mutation_context,
    capture_native_mutation_contexts,
    native_mutation_segments,
    restore_native_mutation_context,
)
from astrolabe.design.native_scores import snapshot_scores
from astrolabe.design.native_support import NativeBindings, numeric_step
from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec
from astrolabe.design.types import (
    Artifact,
    Assignment,
    Candidate,
    Evidence,
    EvidenceUse,
    PackedStates,
    Polymer,
    ProposeRequest,
    Sample,
    SamplingPolicy,
    Selection,
    Subject,
    key_for,
    manifest,
    Dependency,
)
from astrolabe.evaluators.utils import StandardScores
from astrolabe.mutators.random_substitution import RandomSubstitutionMutator


JSON = JSONCodec()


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


class FakeNativeMutator:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []
        self.shutdown_calls = 0

    def mutate(self, protomers, scores, runtime_config):
        self.calls.append((tuple(protomers), scores, dict(runtime_config)))
        if self.fail:
            raise RuntimeError("native mutation failed")
        step = int(runtime_config["step"])
        replacement = "T" if step % 2 else "G"
        for protomer in protomers.values():
            segment = global_config.segments[protomer.components[0]]
            segment.mutations = [
                (
                    1,
                    segment.sequence[1],
                    replacement,
                    0.25,
                    0.75,
                )
            ]

    def shutdown(self):
        self.shutdown_calls += 1


def _sample(index: str, *, seed: int = 29) -> Sample:
    return Sample(
        protocol=key_for("protocol/legacy-mutator"),
        replicate="job-from-request",
        seed=seed,
        index=index,
    )


def _sampling(data: DataStore) -> SamplingPolicy:
    return SamplingPolicy(
        key_for("policy/native-mutator"),
        data.put({"temperature": 1.0, "mutation_count": 1}, JSON),
    )


def _state(data: DataStore, *, fixed: bool = False):
    a = Protomer("A", "+GC@shared" if fixed else "AC@shared", "p")
    b = Protomer("B", "shared", "p")
    protomers = {"A": a, "B": b}
    global_config.protomers.update(protomers)
    global_config.mutable_protomers.update({"A": a})
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=("A", "B"), data=data)
    return protomers, context, translation


def _multi_state(
    data: DataStore,
    *,
    fixed_first: bool = False,
    fixed_second: bool = False,
):
    first = ("+" if fixed_first else "") + "AC@shared"
    second = ("+" if fixed_second else "") + "GT@second"
    a = Protomer("A", f"{first} {second}", "p")
    b = Protomer("B", "shared second", "p")
    protomers = {"A": a, "B": b}
    global_config.protomers.update(protomers)
    global_config.mutable_protomers.update(protomers)
    context = LegacyContext()
    translation = context.capture_candidate(
        assemblies=("A", "B"),
        data=data,
    )
    return protomers, context, translation


def _multi_working(
    translation,
    data: DataStore,
    *,
    first: tuple[str, ...] = ("A", "G"),
    second: tuple[str, ...] = ("T", "T"),
):
    replacements = tuple(
        Assignment(
            assignment.variable,
            Polymer(
                assignment.value.kind,
                first if assignment.variable == "A_1" else second,
                (),
            ),
        )
        for assignment in translation.candidate.assignments
    )
    return translation.system.edit(
        translation.candidate,
        replacements,
        data=data,
    )


def _evidence(
    data: DataStore,
    translation,
    *,
    sample: Sample | None = None,
) -> Evidence:
    sample = sample or _sample("0", seed=5)
    scores = StandardScores(
        names=["A", "B"],
        plddt={
            "A": [
                np.asarray([0.2, 0.8], dtype=np.float32),
            ],
            "B": [
                np.asarray([0.4, 0.6], dtype=np.float32),
            ],
        },
        complex_paths={},
        per_proto_scores={
            "A": [np.asarray([0.3, 0.7], dtype=np.float64)],
        },
    )
    content = snapshot_scores(scores, data)
    inputs = manifest(
        (
            Dependency("system", translation.system.identity),
            Dependency("candidate", translation.candidate.identity),
            Dependency("sample", key_for(sample)),
        )
    )
    artifact = Artifact(
        identity=key_for(
            (
                "artifact/native-scores/test",
                translation.candidate.identity,
                translation.system.occurrences,
                sample,
                content,
                inputs,
            )
        ),
        candidate=translation.candidate.identity,
        occurrences=translation.system.occurrences,
        sample=sample,
        content=content,
        derived_from=(),
        inputs=inputs,
    )
    return Evidence(
        identity=key_for(
            (
                "evidence/native-scores/test",
                translation.candidate.identity,
                artifact,
            )
        ),
        evaluated_candidate=translation.candidate.identity,
        artifacts=(artifact,),
        measurements=(),
        inputs=inputs,
    )


def _request(
    translation,
    evidence: Evidence,
    sampling: SamplingPolicy,
    *,
    index: str = "3",
    seed: int = 29,
    parents: tuple[Candidate, ...] | None = None,
    working: Candidate | None = None,
) -> tuple[ProposeRequest, Candidate]:
    if working is None:
        working = translation.system.edit(
            translation.candidate,
            (Assignment("A_1", Polymer("protein", ("A", "G"), ())),),
            data=DataStore(),
        )
    parent_values = parents or (translation.candidate, working)
    request = ProposeRequest(
        system=translation.system,
        parents=parent_values,
        working=working,
        evidence=(
            EvidenceUse(
                evidence=evidence,
                relation="base_guidance",
                working_candidate=working.identity,
            ),
        ),
        selection=(),
        packed=None,
        sampling=sampling,
        sample=_sample(index, seed=seed),
    )
    return request, working


def _operation(
    *,
    factory,
    bindings,
    sampling,
    configure=None,
    configure_identity=None,
    options=None,
    schema=None,
    runtime_config_factory=None,
    mutation_context=None,
    invoke=None,
    invoke_identity=None,
):
    return make_mutator_operation(
        "legacy_mutator",
        factory,
        bindings,
        sampling_policy=sampling,
        version="1",
        model_identity=key_for("model/fake-native-mutator"),
        options=options
        or {
            "protomer_scope": "mutable",
            "checkpoint": "checkpoint-7",
        },
        schema=schema
        or {
            "type": "object",
            "properties": {
                "protomer_scope": {
                    "type": "string",
                    "enum": ["mutable", "all"],
                },
                "checkpoint": {"type": "string"},
            },
            "required": ["protomer_scope", "checkpoint"],
            "additionalProperties": False,
        },
        configure=configure,
        configure_identity=configure_identity,
        runtime_config_factory=runtime_config_factory,
        mutation_context=mutation_context,
        invoke=invoke,
        invoke_identity=invoke_identity,
    )


def _bootstrap(operation) -> None:
    prepared = operation.initialization.prepare(operation.initialization_request)
    ready = operation.initialization.invoke(prepared)
    operation.initialization.on_result(ready)


def test_fixed_domain_rejects_pending_mutation_and_restores_globals(tmp_path: Path):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data, fixed=True)
    segment = global_config.segments["A_1"]
    previous_pending = [(0, "G", "C", 0.0, 0.0)]
    segment.mutations = list(previous_pending)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    factory_calls = []
    operation = _operation(
        factory=lambda: factory_calls.append(1) or FakeNativeMutator(),
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        runtime_config_factory=lambda request: {"step": numeric_step(request.sample)},
    )
    _bootstrap(operation)
    request, _ = _request(
        translation,
        evidence,
        sampling,
        index="3",
        working=translation.candidate,
    )

    with pytest.raises(ValueError, match="fixed token"):
        operation.invoke(operation.prepare(request))

    assert factory_calls == [1]
    assert global_config.segments["A_1"].sequence == "GC"
    assert global_config.segments["A_1"].mutations == previous_pending


def test_native_failure_rolls_back_pending_and_source_sequence(tmp_path: Path):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data)
    segment = global_config.segments["A_1"]
    previous_pending = [(0, "A", "G", 0.1, 0.2)]
    segment.mutations = list(previous_pending)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    operation = _operation(
        factory=lambda: FakeNativeMutator(fail=True),
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        runtime_config_factory=lambda request: {"step": numeric_step(request.sample)},
    )
    _bootstrap(operation)
    request, _ = _request(translation, evidence, sampling)

    with pytest.raises(RuntimeError, match="native mutation failed"):
        operation.invoke(operation.prepare(request))

    assert global_config.segments["A_1"].sequence == "AC"
    assert global_config.segments["A_1"].mutations == previous_pending


def test_unsupported_request_shapes_fail_before_native_load(tmp_path: Path):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    loads = []
    operation = _operation(
        factory=lambda: loads.append("load") or FakeNativeMutator(),
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
    )
    request, _ = _request(translation, evidence, sampling)
    use = request.evidence[0]
    subject = Subject(
        candidate=translation.candidate.identity,
        state=None,
        assembly="A",
        occurrences=tuple(
            occurrence.identity for occurrence in translation.system.occurrences
        ),
        artifact=None,
        sample=None,
    )
    selection = Selection(
        subject=subject,
        axis_name="residue",
        index_map=data.put({"entries": []}, JSON),
        mask=data.put({"mask": []}, JSON),
    )
    packed = PackedStates(
        artifact=evidence.artifacts[0],
        mapping=translation.system.topology,
        ties=translation.system.topology,
        state_weights=(1.0,),
    )
    invalid_requests = (
        replace(request, selection=(selection,)),
        replace(request, packed=packed),
        replace(request, evidence=(use, use)),
        replace(
            request,
            sampling=SamplingPolicy(
                key_for("policy/wrong"),
                sampling.options,
            ),
        ),
    )

    for invalid in invalid_requests:
        with pytest.raises(UnsupportedNativeMutation):
            operation.prepare(invalid)
    assert loads == []


def test_frozen_runtime_step_overrides_numeric_sample_index_for_native_cadence(
    tmp_path: Path,
):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    configure_calls = []

    def configure(mutator, runtime_config, *, sample, step, **kwargs):
        configure_calls.append((sample.index, step, dict(runtime_config)))
        runtime_config["job_name"] = sample.index

    operation = _operation(
        factory=FakeNativeMutator,
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        configure=configure,
        configure_identity="runtime-step-regression/v1",
        runtime_config_factory=lambda request: {"step": 7},
    )
    _bootstrap(operation)
    request, _ = _request(translation, evidence, sampling, index="91")
    prepared = operation.prepare(request)

    first = operation.invoke(prepared)
    second = operation.invoke(operation.prepare(request))

    assert first == second
    assert configure_calls == [
        ("91", 7, {"step": 7}),
        ("91", 7, {"step": 7}),
    ]
    native_calls = operation.owner.get().calls
    assert [call[2]["step"] for call in native_calls] == [7, 7]
    assert [call[2]["job_name"] for call in native_calls] == ["91", "91"]
    native_inputs = tmp_path / "work" / "native-inputs" / evidence.identity.digest
    assert native_inputs.is_dir()
    assert first.items[0].identity == second.items[0].identity


def test_negative_frozen_runtime_step_is_rejected_before_native_mutation(
    tmp_path: Path,
):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    operation = _operation(
        factory=FakeNativeMutator,
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        runtime_config_factory=lambda request: {"step": -1},
    )
    _bootstrap(operation)
    request, _ = _request(translation, evidence, sampling, index="91")

    with pytest.raises(ValueError, match="non-negative integer"):
        operation.prepare(request)

    assert operation.owner.get().calls == []


def test_native_mutation_segments_rejects_stale_or_unknown_identity():
    manager = SegmentManager()
    first = Segment("AC", type=ProtomerTypes.PROTEIN)
    second = Segment("GT", type=ProtomerTypes.RNA)
    manager.add_segment("A_1", first)
    manager.add_segment("A_2", second)
    manager.primary_names[id(second)] = "A_1"
    with pytest.raises(UnsupportedMutationContext, match="duplicate primary"):
        native_mutation_segments(manager)

    manager.primary_names[id(second)] = "missing"
    with pytest.raises(
        UnsupportedMutationContext,
        match="does not identify its segment",
    ):
        native_mutation_segments(manager)

    unknown = SimpleNamespace(
        sequence="AC",
        mutations=None,
        is_fixed=True,
        type=None,
    )
    manager.add_segment("unknown", unknown)
    manager.primary_names[id(second)] = "A_2"
    with pytest.raises(
        UnsupportedMutationContext,
        match="known segment type",
    ):
        native_mutation_segments(manager)


def test_invalid_second_segment_capture_does_not_finalize(
    tmp_path: Path,
    monkeypatch,
):
    data = DataStore(tmp_path / "data")
    _, context, translation = _multi_state(data)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    working = _multi_working(translation, data)
    finalized = []

    class InvalidSecondMutator(FakeNativeMutator):
        def mutate(self, protomers, scores, runtime_config):
            self.calls.append((tuple(protomers), scores, dict(runtime_config)))
            global_config.segments["A_1"].mutations = [
                (0, "A", "C", 0.1, 0.2),
            ]
            global_config.segments["A_2"].mutations = [
                (0.5, "T", "G", 0.3, 0.4),
            ]

    monkeypatch.setattr(
        native_mutation_module,
        "finalize_pending_mutations",
        lambda: finalized.append(True),
    )
    operation = _operation(
        factory=InvalidSecondMutator,
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        mutation_context=MutationContextPolicy(
            "test/native-mutation-context/v1",
            NATIVE_MUTATION_CONTEXT_SCHEMA,
        ),
    )
    _bootstrap(operation)
    request, _ = _request(
        translation,
        evidence,
        sampling,
        working=working,
    )

    with pytest.raises(
        UnsupportedNativeMutation,
        match="context capture failed",
    ):
        operation.invoke(operation.prepare(request))

    assert finalized == []
    assert global_config.segments["A_1"].sequence == "AC"
    assert global_config.segments["A_2"].sequence == "GT"
    assert global_config.segments["A_1"].mutations in (None, [])
    assert global_config.segments["A_2"].mutations in (None, [])


@pytest.mark.parametrize(
    ("is_fixed", "pending"),
    [
        (False, None),
        (True, [(0, "C", "N", 0.0, 0.0)]),
    ],
)
def test_chemical_guard_rejects_before_native_invocation(
    tmp_path: Path,
    is_fixed: bool,
    pending,
):
    data = DataStore(tmp_path / "data")
    _, context, translation = _state(data)
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    chemical = Segment(
        "CCO",
        is_fixed=is_fixed,
        type=ProtomerTypes.SMILES,
        mutations=None if pending is None else list(pending),
    )
    global_config.segments["ligand"] = chemical
    global_config.segment_manager.add_segment("ligand", chemical)
    factory_calls = []
    operation = _operation(
        factory=lambda: factory_calls.append("load") or FakeNativeMutator(),
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        mutation_context=MutationContextPolicy(
            "test/native-mutation-context/v1",
            NATIVE_MUTATION_CONTEXT_SCHEMA,
        ),
    )
    request, _ = _request(translation, evidence, sampling)

    with pytest.raises(
        UnsupportedNativeMutation,
        match="chemical segment",
    ):
        operation.prepare(request)

    assert factory_calls == []
    assert chemical.sequence == "CCO"
    assert chemical.mutations == (
        None if pending is None else pending
    )


def test_direct_fixed_chemical_edit_fails_and_rolls_back(
    tmp_path: Path,
):
    data = DataStore(tmp_path / "data")
    polymer = Protomer("A", "AC", "p")
    chemical = Protomer("L", "CCO", "s")
    global_config.protomers.update({"A": polymer, "L": chemical})
    global_config.mutable_protomers.update({"A": polymer})
    context = LegacyContext()
    translation = context.capture_candidate(
        assemblies=("A", "L"),
        data=data,
    )
    sample = _sample("3", seed=7)
    scores = StandardScores(
        names=["A", "L"],
        plddt={
            "A": [np.asarray([0.2, 0.8], dtype=np.float32)],
            "L": [np.asarray([0.6], dtype=np.float32)],
        },
        complex_paths={},
        per_proto_scores={
            "A": [np.asarray([0.3, 0.7], dtype=np.float64)],
        },
    )
    content = snapshot_scores(scores, data)
    inputs = manifest(
        (
            Dependency("system", translation.system.identity),
            Dependency("candidate", translation.candidate.identity),
            Dependency("sample", key_for(sample)),
        )
    )
    score_artifact = Artifact(
        identity=key_for(
            (
                "artifact/native-scores/test",
                translation.candidate.identity,
                translation.system.occurrences,
                sample,
                content,
                inputs,
            )
        ),
        candidate=translation.candidate.identity,
        occurrences=translation.system.occurrences,
        sample=sample,
        content=content,
        derived_from=(),
        inputs=inputs,
    )
    evidence = Evidence(
        identity=key_for(
            ("evidence/native-scores/test", translation.candidate.identity),
        ),
        evaluated_candidate=translation.candidate.identity,
        artifacts=(score_artifact,),
        measurements=(),
        inputs=inputs,
    )
    sampling = _sampling(data)

    class ChemicalEditMutator(FakeNativeMutator):
        def mutate(self, protomers, scores, runtime_config):
            self.calls.append(
                (tuple(protomers), scores, dict(runtime_config))
            )
            global_config.segments["L_1"].sequence = "CCN"

    mutator = ChemicalEditMutator()
    operation = _operation(
        factory=lambda: mutator,
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        mutation_context=MutationContextPolicy(
            "test/native-mutation-context/v1",
            NATIVE_MUTATION_CONTEXT_SCHEMA,
        ),
    )
    _bootstrap(operation)
    request, _ = _request(
        translation,
        evidence,
        sampling,
        index=sample.index,
        seed=sample.seed,
    )

    with pytest.raises(
        UnsupportedNativeMutation,
        match="non-polymer assignments",
    ):
        operation.invoke(operation.prepare(request))

    assert len(mutator.calls) == 1
    assert global_config.segments["L_1"].sequence == "CCO"
    assert global_config.segments["L_1"].mutations in (None, [])


def test_real_mcmc_numpy_pending_fields_survive_durable_context_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "data"
    data = DataStore(root)
    _, context, translation = _state(data)
    global_config.init_const("exclude_AA", [])
    global_config.set_variable("ignored_complexes", [])
    global_config.set_variable("negative_design_complexes", [])
    evidence = _evidence(data, translation)
    sampling = _sampling(data)
    observed_pending = []
    observed_scores = []
    original_capture = native_mutation_module.capture_native_mutation_contexts

    def record_pending(data, *, policy, runtime_config):
        manager = global_config.segment_manager
        assert len(manager.unique_segments) == 1
        segment = next(iter(manager.unique_segments.values()))
        observed_pending.extend(tuple(segment.mutations or ()))
        return original_capture(
            data,
            policy=policy,
            runtime_config=runtime_config,
        )

    monkeypatch.setattr(
        native_mutation_module,
        "capture_native_mutation_contexts",
        record_pending,
    )

    class RecordingMCMC(RandomSubstitutionMutator):
        def mutate(self, protomers, scores, runtime_config):
            observed_scores.append(scores)
            return super().mutate(protomers, scores, runtime_config)

    def configure(mutator, runtime_config, **kwargs):
        del runtime_config, kwargs
        global_config.set_variable("mutation_num", 1)
        mutator.mutation_weight = 1.0

    policy = MutationContextPolicy(
        "test/native-mutation-context/real-mcmc/v1",
        NATIVE_MUTATION_CONTEXT_SCHEMA,
    )
    operation = _operation(
        factory=lambda: RecordingMCMC(
            mutation_method="frequency_adjusted",
            select_positions="plddt",
            avoid_current_residue=True,
        ),
        bindings=NativeBindings(context, translation, data, tmp_path / "work"),
        sampling=sampling,
        configure=configure,
        configure_identity="test/real-mcmc-configure/v1",
        mutation_context=policy,
    )
    _bootstrap(operation)
    request, _ = _request(translation, evidence, sampling, index="3")
    np.random.seed(19)

    proposal = operation.invoke(operation.prepare(request)).items[0]

    assert len(observed_scores) == 1
    assert type(observed_scores[0]) is StandardScores
    assert observed_scores[0].plddt["A"][0].dtype == np.float32
    np.testing.assert_array_equal(
        observed_scores[0].plddt["A"][0],
        np.asarray([0.2, 0.8], dtype=np.float32),
    )
    assert len(observed_pending) == 1
    raw = observed_pending[0]
    assert type(raw[0]) is np.int64
    assert type(raw[1]) is str
    assert type(raw[2]) is np.str_
    assert type(raw[3]) is np.float64
    assert type(raw[4]) is np.float64

    artifact = proposal.artifacts[0]
    state = restore_native_mutation_context(artifact, data)
    assert len(state.pending_mutations) == 1
    pending = state.pending_mutations[0]
    assert type(pending.position) is int
    assert pending.position == int(raw[0])
    assert pending.from_token == raw[1]
    assert pending.to_token == raw[2]
    assert pending.entropy == float(raw[3])
    assert pending.score == float(raw[4])
    expected_working = list(state.sequence_before_pending)
    expected_working[pending.position] = pending.to_token
    assert state.working_sequence == "".join(expected_working)

    data.persist((artifact.content,))
    reopened = DataStore(root)
    restored = restore_native_mutation_context(artifact, reopened)
    assert restored == state
    assert type(restored.pending_mutations[0].position) is int
    assert type(restored.pending_mutations[0].entropy) is float
    assert type(restored.pending_mutations[0].score) is float
    assert (
        restored.pending_mutations[0].position,
        restored.pending_mutations[0].from_token,
        restored.pending_mutations[0].to_token,
        restored.pending_mutations[0].entropy,
        restored.pending_mutations[0].score,
    ) == (
        int(raw[0]),
        raw[1],
        str(raw[2]),
        float(raw[3]),
        float(raw[4]),
    )


@pytest.mark.parametrize(
    "invalid_position",
    [True, np.bool_(True), 1.0, np.float64(1.0)],
)
def test_pending_position_rejects_bool_and_float_indices(
    tmp_path: Path,
    invalid_position,
):
    data = DataStore(tmp_path / "data")
    _state(data)
    manager = global_config.segment_manager
    segment = next(iter(manager.unique_segments.values()))
    segment.mutations = [
        (invalid_position, "A", "C", np.float64(0.25), np.float64(0.75))
    ]
    policy = MutationContextPolicy(
        "test/native-mutation-context/invalid-position/v1",
        NATIVE_MUTATION_CONTEXT_SCHEMA,
    )

    with pytest.raises(
        UnsupportedMutationContext,
        match="pending mutation position is invalid",
    ):
        capture_native_mutation_context(
            data,
            policy=policy,
            runtime_config={},
        )


def test_context_rejects_preupdate_stack_and_mismatched_candidate_binding(
    tmp_path: Path,
):
    data = DataStore(tmp_path / "data")
    _, _, translation = _state(data)
    policy = MutationContextPolicy(
        "test/native-mutation-context/v1",
        NATIVE_MUTATION_CONTEXT_SCHEMA,
    )
    manager = global_config.segment_manager
    segment = manager.unique_segments[id(manager.segments["A_1"])]
    segment.mutations = [(1, "C", "T", 0.5, 0.75)]

    manager._pre_update_snapshot = {}
    with pytest.raises(UnsupportedMutationContext, match="pre-update stack"):
        capture_native_mutation_context(
            data,
            policy=policy,
            runtime_config={},
        )
    manager._pre_update_snapshot = None

    draft = capture_native_mutation_context(
        data,
        policy=policy,
        runtime_config={},
    )
    proposed = translation.system.edit(
        translation.candidate,
        (Assignment("A_1", Polymer("protein", ("A", "T"), ())),),
        data=data,
    )
    with pytest.raises(
        UnsupportedMutationContext,
        match="captured pre-pending sequence",
    ):
        from astrolabe.design.native_mutation_state import (
            bind_native_mutation_context,
        )

        bind_native_mutation_context(
            draft,
            data=data,
            system=translation.system,
            base=proposed,
            proposed=proposed,
            sample=_sample("3"),
        )

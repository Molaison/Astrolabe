"""Sequence deduplication through the ordinary sequential scientific flow."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

import run as run_module
from astrolabe.config.configuration import validate_execution_selection
from astrolabe.config.mutator_config import (
    SequenceDedupPolicy, mutator_implementation, validate_proposal_batch,
)
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.native_flow import (
    NativeInitializationRequest,
    NativeScientificContext,
    NativeStepRequest,
    advance_optimization,
    initialize_optimization,
)
from astrolabe.design.stage_manager import StageManager
from test_native_flow_parity import (
    _ScriptedLoss,
    _ScriptedStep,
    _SequenceObserverEvaluator,
    _stage_manager,
)


@pytest.fixture(autouse=True)
def _clean_global_config():
    global_config.reset()
    yield
    global_config.reset()


def test_sequence_dedup_defaults():
    policy = SequenceDedupPolicy.parse(OmegaConf.create({}))
    assert policy.enabled is False
    assert policy.max_resample_attempts == 8
    assert policy.temperature_boost_step == 0.0
    assert policy.on_exhausted == "skip"


def test_sequence_dedup_explicit_policy():
    policy = SequenceDedupPolicy.parse(OmegaConf.create({
        "enabled": True,
        "max_resample_attempts": 0,
        "temperature_boost_step": 0.25,
        "on_exhausted": "stop",
    }))
    assert policy.enabled is True
    assert policy.max_resample_attempts == 0
    assert policy.temperature_boost_step == 0.25
    assert policy.on_exhausted == "stop"


@pytest.mark.parametrize("raw", [
    None,
    True,
    1,
    "enabled",
    [],
    {"unknown": True},
    {"enabled": "true"},
    {"enabled": 1},
    {"enabled": None},
    {"max_resample_attempts": True},
    {"max_resample_attempts": -1},
    {"max_resample_attempts": 1.5},
    {"max_resample_attempts": "8"},
    {"max_resample_attempts": None},
    {"temperature_boost_step": True},
    {"temperature_boost_step": -0.1},
    {"temperature_boost_step": "0.2"},
    {"temperature_boost_step": None},
    {"temperature_boost_step": float("nan")},
    {"temperature_boost_step": float("inf")},
    {"on_exhausted": "retry"},
    {"on_exhausted": False},
    {"on_exhausted": None},
])
def test_sequence_dedup_rejects_invalid_policy(raw):
    config = OmegaConf.create(raw) if isinstance(raw, (dict, list)) else raw
    with pytest.raises(ValueError):
        SequenceDedupPolicy.parse(config)


def test_sequence_dedup_validated_at_configuration_entry():
    cfg = OmegaConf.create({
        "search": {"algorithm": "sequential"},
        "mutator": {
            "deduplicate_proposals": {
                "enabled": True,
                "max_resample_attempts": -1,
            },
        },
    })
    with pytest.raises(ValueError):
        validate_execution_selection(cfg)
    cfg.mutator.deduplicate_proposals.max_resample_attempts = 2
    assert validate_execution_selection(cfg).value == "sequential"
    cfg.mutator.proposal_batch = {"count": 2}
    with pytest.raises(ValueError, match="proposal_batch"):
        validate_execution_selection(cfg)
    del cfg.mutator.proposal_batch
    cfg.search.algorithm = "beam"
    with pytest.raises(ValueError, match="sequential"):
        validate_execution_selection(cfg)


@dataclass(frozen=True)
class _ProposalCall:
    step: int
    parent: str
    target: str | Exception
    seed: int | None
    temperature: float
    proposal_seed: int | None


class _ScriptedMutator:
    name = "ParityMCMC"
    alias = "ParityMCMC"
    see_previous_mutations = None
    proposal_kind = "proteinmpnn"
    protomer = "A"

    def __init__(self, proposals):
        self._proposals = {step: iter(values) for step, values in proposals.items()}
        self.runner = SimpleNamespace(temperature=0.5)
        self.last_mutation_telemetry = {"metrics": {}}
        self.calls: list[_ProposalCall] = []

    def mutate(self, mutable_protomers, evaluation_result, runtime_config):
        step = int(runtime_config["step"])
        target = next(self._proposals[step])
        protomer = mutable_protomers[self.protomer]
        segment = global_config.design_state.segments[protomer.components[0]]
        parent = protomer.mutated_sequence
        assert not segment.mutations, "proposal started with pending edits"
        self.calls.append(_ProposalCall(
            step, parent, target, runtime_config.get("seed"), self.runner.temperature,
            runtime_config.get("proposal_seed"),
        ))
        if "seed" in runtime_config:
            seed = runtime_config["seed"]
            assert np.random.random() == np.random.RandomState(seed).random_sample()
            assert random.random() == random.Random(seed).random()
        if isinstance(target, Exception):
            raise target
        differences = [
            (i, before, after)
            for i, (before, after) in enumerate(zip(parent, target, strict=True))
            if before != after
        ]
        assert len(differences) <= 1
        for index, before, after in differences:
            segment.add_mutations((index, before, after, 0.0, 0.0))
        assert protomer.mutated_sequence == target


def _context(
    root: Path,
    proposals,
    evaluations: dict[int, _ScriptedStep],
    policy,
):
    global_config.reset()
    np.random.seed(23)
    random.seed(23)
    root.mkdir(parents=True, exist_ok=True)
    global_config.design_state.segment_manager = SegmentManager()
    protomer = Protomer("A", "AAAA", "p")
    global_config.design_state.protomers["A"] = protomer
    global_config.design_state.mutable_protomers["A"] = protomer
    global_config.runtime_resources.out_dir = root
    global_config.decision_policy.initial_temperature = 1.0
    global_config.decision_policy.use_metropolis_acceptance = False

    loss = _ScriptedLoss()
    global_config.components.loss_computer = loss
    mutator = _ScriptedMutator(proposals)
    evaluator = _SequenceObserverEvaluator(root, evaluations)
    stages = _stage_manager(loss=loss, mutator=mutator, evaluator=evaluator)

    args = SimpleNamespace(
        steps=max(proposals) + 1,
        seed=23,
        out_dir=root,
        task_name="sequence-dedup",
        post_eval_hooks=None,
        enable_pyrosetta=False,
        skip_complex_poses=True,
        per_residue_scores=None,
        evaluator=None,
        mutator=OmegaConf.create(
            {} if policy is None else {"deduplicate_proposals": policy}
        ),
    )
    context = NativeScientificContext(
        args, loss, stages, {"mutator_stack_pre_update": False},
        run_module.perform_evaluation, run_module._evaluate_trajectory_proposal,
    )
    return context, mutator, evaluator


def _initial_scores(context):
    return context.evaluate(
        context.args, context.stages.current_evaluator, context.runtime_config,
        0, context.stages.current_oligo, loss_computer=context.loss,
    )


def _with_stages(context, mutators, **extra):
    global_config.components.mutators = {item.alias: item for item in mutators}
    stages = StageManager({
        "default": {
            "oligo": ["A"], "mutation_num": len(mutators),
            "weighted_score_expression": "weighted", "evaluator": "ParityEvaluator",
            "mutators": list(global_config.components.mutators),
        },
        **extra,
    }, loss_computer=context.loss, runtime_context=global_config.build_runtime_context())
    global_config.components.stage_manager = stages
    return replace(context, stages=stages)


def _run(context):
    result = run_module.run_optimization_loop(
        context.args, context.loss, None, context.stages, context.runtime_config,
        initial_loader=lambda: _initial_scores(context),
    )
    return global_config.components.decisions, result


def _assert_committed(sequence):
    protomer = global_config.design_state.protomers["A"]
    assert protomer.sequence == sequence
    assert protomer.mutated_sequence == sequence
    assert all(
        not segment.mutations
        for segment in global_config.design_state.segment_manager.unique_segments.values()
    )


def _assert_audit(caplog, *, steps, total):
    messages = [
        record.getMessage() for record in caplog.records
        if record.levelno >= logging.INFO
    ]
    step_pattern = re.compile(
        r"\bduplicate_resamples=(\d+) saved_evaluations=(\d+) duplicate_exhausted=(\d+)\b"
    )
    total_pattern = re.compile(
        r"\btotal_duplicate_resamples=(\d+) total_saved_evaluations=(\d+) "
        r"total_duplicate_exhausted=(\d+)\b"
    )
    assert [
        tuple(map(int, match.groups()))
        for message in messages if (match := step_pattern.search(message))
    ] == steps
    totals = [
        tuple(map(int, match.groups()))
        for message in messages if (match := total_pattern.search(message))
    ]
    assert totals and totals[-1] == total


@pytest.mark.parametrize("policy", [None, {"enabled": False}])
def test_disabled_dedup_still_evaluates_repeated_sequences(tmp_path, policy):
    proposals = {1: ["GAAA"], 2: ["GAAA"], 3: ["GAAA"]}
    evaluations = {
        0: _ScriptedStep("AAAA", 1.0),
        1: _ScriptedStep("GAAA", 0.5),
        2: _ScriptedStep("GAAA", 2.0),
        3: _ScriptedStep("GAAA", 3.0),
    }
    context, mutator, evaluator = _context(tmp_path, proposals, evaluations, policy)
    decisions, result = _run(context)

    assert evaluator.observed_inputs == [
        (0, "AAAA"), (1, "GAAA"), (2, "GAAA"), (3, "GAAA"),
    ]
    assert [(call.step, call.target) for call in mutator.calls] == [
        (1, "GAAA"), (2, "GAAA"), (3, "GAAA"),
    ]
    assert decisions.scores == {0: 1.0, 1: 0.5, 2: 2.0, 3: 3.0}
    assert decisions.accepted_steps == [0, 2, 3]
    assert result.weighted == 3.0
    _assert_committed("GAAA")


def test_dedup_resamples_from_accepted_parent_and_retries_deterministically(
    tmp_path, caplog,
):
    proposals = {
        1: ["GAAA"],
        2: ["CAAA"],
        3: ["GAAA", "CAAA", "AAAA", "TAAA"],
        4: ["TTAA"],
    }
    evaluations = {
        0: _ScriptedStep("AAAA", 1.0),
        1: _ScriptedStep("GAAA", 2.0),
        2: _ScriptedStep("CAAA", 0.5),
        3: _ScriptedStep("TAAA", 3.0),
        4: _ScriptedStep("TTAA", 4.0),
    }
    policy = {
        "enabled": True,
        "max_resample_attempts": 3,
        "temperature_boost_step": 0.25,
    }

    retry_seeds = []
    for name in ("first", "second"):
        context, mutator, evaluator = _context(
            tmp_path / name, proposals, evaluations, policy,
        )
        caplog.clear()
        with caplog.at_level(logging.INFO):
            decisions, result = _run(context)

        assert evaluator.observed_inputs == [
            (0, "AAAA"), (1, "GAAA"), (2, "CAAA"), (3, "TAAA"), (4, "TTAA"),
        ]
        assert decisions.scores == {0: 1.0, 1: 2.0, 2: 0.5, 3: 3.0, 4: 4.0}
        assert decisions.accepted_steps == [0, 1, 3, 4]
        assert decisions.sequences == {
            step: {"pA": scripted.sequence} for step, scripted in evaluations.items()
        }
        assert result.weighted == 4.0
        _assert_committed("TTAA")

        calls = mutator.calls
        assert [(call.step, call.parent, call.target) for call in calls] == [
            (1, "AAAA", "GAAA"),
            (2, "GAAA", "CAAA"),
            (3, "GAAA", "GAAA"),
            (3, "GAAA", "CAAA"),
            (3, "GAAA", "AAAA"),
            (3, "GAAA", "TAAA"),
            (4, "TAAA", "TTAA"),
        ]
        assert [call.temperature for call in calls] == pytest.approx([
            0.5, 0.5, 0.5, 0.75, 1.0, 1.25, 0.5,
        ])
        assert mutator.runner.temperature == 0.5
        seeds = [call.seed for call in calls[3:6]]
        assert all(type(seed) is int for seed in seeds)
        assert len(set(seeds)) == 3
        assert calls[2].seed not in seeds
        retry_seeds.append(seeds)

        _assert_audit(
            caplog, steps=[(0, 0, 0), (0, 0, 0), (3, 3, 0), (0, 0, 0)],
            total=(3, 3, 0),
        )
    assert retry_seeds[0] == retry_seeds[1]


def test_second_mutable_protomer_distinguishes_candidates(tmp_path):
    context, mutator, evaluator = _context(
        tmp_path, {1: ["AAAA", "GAAA"], 2: ["AAAA", "CAAA"]},
        {step: _ScriptedStep("AAAA", 1.0 + step) for step in range(3)},
        {"enabled": True, "max_resample_attempts": 1},
    )
    second = Protomer("B", "AAAA", "p")
    global_config.design_state.protomers["B"] = second
    global_config.design_state.mutable_protomers["B"] = second
    mutator.protomer = "B"
    context.runtime_config["mutator_stack_pre_update"] = True
    decisions, _ = _run(context)
    assert evaluator.observed_inputs == [(0, "AAAA"), (1, "AAAA"), (2, "AAAA")]
    assert [row.sequences["pB"] for row in decisions.assessments] == ["AAAA", "GAAA", "CAAA"]
    assert [call.parent for call in mutator.calls] == ["AAAA", "AAAA", "GAAA", "GAAA"]


@pytest.mark.parametrize("attempts", [0, 2])
@pytest.mark.parametrize("on_exhausted", ["skip", "stop"])
def test_duplicate_exhaustion_does_not_create_evaluation(
    tmp_path, caplog, attempts, on_exhausted,
):
    proposals = {
        1: ["GAAA"],
        2: ["GAAA"] * (attempts + 1),
        3: ["CAAA"],
    }
    evaluations = {
        0: _ScriptedStep("AAAA", 1.0),
        1: _ScriptedStep("GAAA", 0.5),
        3: _ScriptedStep("CAAA", 2.0),
    }
    context, mutator, evaluator = _context(tmp_path, proposals, evaluations, {
        "enabled": True,
        "max_resample_attempts": attempts,
        "on_exhausted": on_exhausted,
    })
    with caplog.at_level(logging.INFO):
        decisions, result = _run(context)

    exhausted = (attempts, attempts + 1, 1)
    expected_steps = [(0, 0, 0), exhausted]
    expected_calls = [(1, "GAAA")] + [(2, "GAAA")] * (attempts + 1)
    assert 2 not in decisions.scores
    assert 2 not in decisions.evaluation_results
    assert all(row["step"] != 2 for row in decisions.row_history)
    assert all(row.step != 2 for row in decisions.assessments)
    assert f"step=2 event=duplicate_exhausted action={on_exhausted}" in caplog.text
    assert json.loads((tmp_path / "execution.json").read_text())["sequence_dedup"] == {
        "duplicate_resamples": attempts, "saved_evaluations": attempts + 1, "duplicate_exhausted": 1,
    }
    if on_exhausted == "skip":
        assert evaluator.observed_inputs == [(0, "AAAA"), (1, "GAAA"), (3, "CAAA")]
        assert decisions.scores == {0: 1.0, 1: 0.5, 3: 2.0}
        assert decisions.accepted_steps == [0, 3]
        assert result.weighted == 2.0
        _assert_committed("CAAA")
        expected_calls.append((3, "CAAA"))
        expected_steps.append((0, 0, 0))
    else:
        assert evaluator.observed_inputs == [(0, "AAAA"), (1, "GAAA")]
        assert decisions.scores == {0: 1.0, 1: 0.5}
        assert decisions.accepted_steps == [0]
        assert result.weighted == 1.0
        _assert_committed("AAAA")

    assert [(call.step, call.target) for call in mutator.calls] == expected_calls
    assert all(call.temperature == 0.5 for call in mutator.calls)
    assert mutator.runner.temperature == 0.5
    _assert_audit(caplog, steps=expected_steps, total=exhausted)


def test_skip_enters_stage_on_exact_step_without_evaluating_duplicate(tmp_path):
    context, mutator, evaluator = _context(
        tmp_path, {1: ["GAAA"], 2: ["GAAA", "AAAA"], 3: ["CAAA"]},
        {0: _ScriptedStep("AAAA", 1), 1: _ScriptedStep("GAAA", 0.5),
         3: _ScriptedStep("CAAA", 2)},
        {"enabled": True, "max_resample_attempts": 1, "on_exhausted": "skip"},
    )
    context = _with_stages(context, [mutator], second={"_entrance": "step == 2"})
    decisions, _ = _run(context)
    assert context.stages.current_stage == "second"
    assert decisions.stage_history[3] == "second"
    assert evaluator.observed_inputs == [(0, "AAAA"), (1, "GAAA"), (3, "CAAA")]
    assert 2 not in decisions.scores
    assert all(row.step != 2 for row in decisions.assessments)


def test_retries_preserve_per_alias_sequence_visibility(tmp_path):
    context, first, evaluator = _context(
        tmp_path, {1: ["GAAA"], 2: ["GAAA"] * 3},
        {0: _ScriptedStep("AAAA", 1), 1: _ScriptedStep("GAAA", 0.5)},
        {"enabled": True, "max_resample_attempts": 2},
    )
    first.alias = "A"
    seen = {"B": [], "C": []}

    class Observer:
        def __init__(self, alias, visibility):
            self.name = self.alias = alias
            self.see_previous_mutations = visibility

        def mutate(self, protomers, scores, runtime):
            seen[self.alias].append((runtime["step"], protomers["A"].mutated_sequence))

    context = _with_stages(context, [first, Observer("B", None), Observer("C", True)])
    _run(context)
    assert seen["B"] == [(1, "AAAA")] + [(2, "AAAA")] * 3
    assert seen["C"] == [(1, "GAAA")] + [(2, "GAAA")] * 3
    assert context.runtime_config["mutator_stack_pre_update"] is False
    assert evaluator.observed_inputs == [(0, "AAAA"), (1, "GAAA")]
    _assert_committed("AAAA")


def test_retry_seed_distinguishes_steps_and_same_revision_parents(tmp_path):
    streams = {}
    for parent in ("GAAA", "CAAA"):
        context, mutator, _ = _context(
            tmp_path / parent, {1: [parent], 2: [parent] * 2, 3: [parent] * 2},
            {0: _ScriptedStep("AAAA", 1), 1: _ScriptedStep(parent, 2)},
            {"enabled": True, "max_resample_attempts": 1},
        )
        _run(context)
        retries = [c for c in mutator.calls if c.seed is not None]
        assert [c.step for c in retries] == [2, 3]
        streams[parent] = [c.seed for c in retries]
        assert streams[parent][0] != streams[parent][1]
    assert streams["GAAA"][0] != streams["CAAA"][0]


def test_guided_membrane_retry_boost_and_daemon_seed(tmp_path, monkeypatch):
    import torch
    from astrolabe.mutators import native_daemons

    requests = []

    def capture(payload):
        requests.append((payload, torch.initial_seed()))

    client = SimpleNamespace(metadata={"output_dir": str(tmp_path), "device": "cpu"}, request=capture)
    monkeypatch.setattr(native_daemons, "NativeModelClient", lambda *args, **kwargs: client)

    context, mutator, _ = _context(
        tmp_path, {1: ["AAAA", "GAAA"]},
        {0: _ScriptedStep("AAAA", 1), 1: _ScriptedStep("GAAA", 2)},
        {"enabled": True, "temperature_boost_step": 0.25},
    )
    mutator.proposal_kind = mutator_implementation({
        "_type": "mpnn", "backend": "membranempnn", "membrane_reference": "reference",
    })
    mutator.runner = native_daemons.NativeSequenceRunner(
        backend="ligandmpnn", factory=native_daemons.LIGANDMPNN_DAEMON_FACTORY,
        runner_config={"temperature": 0.5},
    )
    draw = mutator.mutate

    def sample(protomers, scores, runtime):
        mutator.runner.design_sequences(pdb_path="parent.pdb")
        draw(protomers, scores, runtime)

    mutator.mutate = sample
    _run(context)
    first, retry = mutator.calls
    assert [first.temperature, retry.temperature, mutator.runner.temperature] == [0.5, 0.75, 0.5]
    assert first.proposal_seed is None
    assert retry.proposal_seed == retry.seed
    assert "proposal_seed" not in context.runtime_config
    assert "rng_seed" not in requests[0][0]
    payload, torch_seed = requests[1]
    assert payload["rng_seed"] == payload["features"]["proposal_seed"] == torch_seed == retry.seed
    assert payload["features"]["_sampling_temperature"] == 0.75
    assert mutator.runner.seed is None


def test_proton_uses_retry_seed_instead_of_request_counter(tmp_path):
    from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import (
        proton_request_seed_features, resolve_proton_request_seed,
    )

    context, mutator, _ = _context(
        tmp_path, {1: ["AAAA", "GAAA"]},
        {0: _ScriptedStep("AAAA", 1), 1: _ScriptedStep("GAAA", 2)},
        {"enabled": True},
    )
    mutator.proposal_kind = "proton_pottsmpnn"
    seeds = []
    draw = mutator.mutate

    def sample(protomers, scores, runtime):
        features = proton_request_seed_features(runtime)
        seeds.append(resolve_proton_request_seed(17, len(seeds), features)[0])
        draw(protomers, scores, runtime)

    mutator.mutate = sample
    _run(context)
    assert seeds == [17, mutator.calls[1].seed]
    assert seeds[1] != 18


def test_na_mpnn_ordinary_retry_reaches_daemon_without_switching_to_row_proposals(
    tmp_path, monkeypatch,
):
    from astrolabe.mutators import proposal_specialized
    from astrolabe.mutators.na_mpnn import NAMPNNMutator
    from astrolabe.mutators.wrappers.na_mpnn_daemon import build_upstream_args
    from astrolabe.mutators.wrappers.na_mpnn_runner import NAMPNNRunner

    context, _, _ = _context(
        tmp_path, {1: []}, {0: _ScriptedStep("AAAA", 1)}, {"enabled": True},
    )
    scores = _initial_scores(context)
    runner = NAMPNNRunner({
        "repo_path": tmp_path, "checkpoint": __file__, "job_name": "ordinary",
        "seed": 17, "extra_args": {"seed": 42},
    }, output_root=tmp_path)
    mutator = NAMPNNMutator(runner)
    axis = [("A", "A", i, f"A{i+1}", "A") for i in range(4)]
    monkeypatch.setattr(proposal_specialized, "coordinate_chains", lambda *a, **kw: axis)
    seeds = []

    def capture(payload):
        seeds.append(build_upstream_args(runner._daemon_settings(), payload).seed)
        raise RuntimeError("captured before inference")

    monkeypatch.setattr(runner, "_request_daemon", capture)
    for runtime in ({}, {"proposal_seed": 123456}, {}):
        jobs = mutator.prepare_mutation_input(global_config.design_state.mutable_protomers, scores, runtime)
        with pytest.raises(RuntimeError, match="captured before inference"):
            mutator.compute_mutation(jobs)
    assert seeds == [42, 123456, 42]


@pytest.mark.parametrize(("options", "name"), [
    ({"_type": "mpnn", "backend": "nemo"}, "NeMO"),
    ({"_type": "dplm"}, "DPLM"),
    ({"_type": "dynamicmpnn", "command_template": "external"}, "DynamicMPNN"),
])
def test_unseeded_backends_reject_only_enabled_dedup_before_dispatch(options, name):
    policy = {"enabled": False}
    cfg = {"mutator": {"deduplicate_proposals": policy}}
    selected = {"design": options}
    stages = {"default": {"mutators": ["design"]}}
    validate_proposal_batch(cfg, stages, selected, {}, effective_mutators=selected)
    policy["enabled"] = True
    with pytest.raises(ValueError, match=f"deduplicate_proposals.*{name}"):
        validate_proposal_batch(cfg, stages, selected, {}, effective_mutators=selected)


def test_retry_restores_temperature_when_mutator_raises(tmp_path):
    proposals = {1: ["AAAA", RuntimeError("injected retry failure")]}
    evaluations = {0: _ScriptedStep("AAAA", 1.0)}
    context, mutator, evaluator = _context(tmp_path, proposals, evaluations, {
        "enabled": True,
        "max_resample_attempts": 2,
        "temperature_boost_step": 0.25,
    })
    initial = initialize_optimization(
        NativeInitializationRequest(context, _initial_scores(context)),
    )

    with pytest.raises(RuntimeError, match="injected retry failure"):
        advance_optimization(NativeStepRequest(
            context, initial.scores, initial.decisions, 1,
        ))

    assert [call.temperature for call in mutator.calls] == pytest.approx([0.5, 0.75])
    assert mutator.runner.temperature == 0.5
    assert evaluator.observed_inputs == [(0, "AAAA")]
    assert initial.decisions.scores == {0: 1.0}
    assert initial.decisions.accepted_steps == [0]
    _assert_committed("AAAA")


def test_durable_resume_blocks_precrash_sequences_and_preserves_totals(tmp_path):
    from astrolabe.config.run_config_lifecycle import build_persisted_run_config
    from astrolabe.design.trajectory_recovery import DurableTrajectory, TrajectoryRecoveryPolicy
    from astrolabe.runtime.execution_audit import EvaluationJournal

    policy = {"enabled": True, "max_resample_attempts": 4}
    evaluations = {
        0: _ScriptedStep("AAAA", 1.0),
        1: _ScriptedStep("GAAA", 2.0),
        2: _ScriptedStep("CAAA", 0.5),
        3: _ScriptedStep("TAAA", 3.0),
        4: _ScriptedStep("VAAA", 4.0),
    }

    def run(resume, proposals):
        context, mutator, evaluator = _context(tmp_path, proposals, evaluations, policy)
        args = OmegaConf.create({
            **vars(context.args),
            "out_dir": str(tmp_path),
            "initializer": {"kind": "sequence_sampling"},
            "predocker": {},
            "mutator": {
                "enabled_aliases": [mutator.alias],
                "mutator_terms": {mutator.alias: {"_type": "scripted"}},
                "deduplicate_proposals": policy,
            },
            "evaluator": {
                "enabled_aliases": [evaluator.alias],
                "evaluator_terms": {evaluator.alias: {"_type": "scripted"}},
            },
        })
        assert build_persisted_run_config(args).mutator.deduplicate_proposals == policy
        global_config.components.evaluation_journal = EvaluationJournal("dedup")
        global_config.components.ordinary_mutation_proposals = SimpleNamespace(
            mutate=lambda model, protomers, scores, runtime, **kw:
                model.mutate(protomers, scores, runtime),
        )
        trajectory = DurableTrajectory(args, run_module, TrajectoryRecoveryPolicy("durable", resume))
        try:
            def optimize():
                return trajectory.optimize(
                    context.loss, context.stages, context.runtime_config,
                    initial_loader=lambda: _initial_scores(context),
                )

            if not resume:
                with pytest.raises(RuntimeError, match="interrupted before draw"):
                    optimize()
            else:
                assert optimize().weighted == 4.0
        finally:
            trajectory.close()
        return global_config.components.decisions, mutator, evaluator

    before, _, first = run(False, {
        1: ["AAAA", "GAAA"], 2: ["CAAA"], 3: ["TAAA"],
        4: [RuntimeError("interrupted before draw")],
    })
    assert first.observed_inputs == [(0, "AAAA"), (1, "GAAA"), (2, "CAAA"), (3, "TAAA")]
    assert before.accepted_steps == [0, 1, 3]
    draws = ["AAAA", "CAAA", "GAAA", "TAAA", "VAAA"]
    restored, mutator, resumed = run(True, {4: draws})
    assert restored is not before
    assert resumed.observed_inputs == [(4, "VAAA")]
    assert [call.target for call in mutator.calls] == draws
    assert all(call.parent == "TAAA" for call in mutator.calls)
    assert restored.scores == {0: 1.0, 1: 2.0, 2: 0.5, 3: 3.0, 4: 4.0}
    assert restored.accepted_steps == [0, 1, 3, 4]
    assert json.loads((tmp_path / "execution.json").read_text())["sequence_dedup"] == {
        "duplicate_resamples": 5, "saved_evaluations": 5, "duplicate_exhausted": 0,
    }
    _assert_committed("VAAA")

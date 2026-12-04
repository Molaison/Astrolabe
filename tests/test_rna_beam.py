"""Numerical search bookkeeping and real shared-segment contract checks.

These tests do not stand in for NA-MPNN or AlphaFold 3 inference.
"""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.design.repeats import RepeatRun
from astrolabe.rna_beam import (
    _expand_repeated_protomer,
    _normalize_bivalent_sequence_statement,
    _restore_sequence,
    _sequence_key,
    _validate_bivalent_rna,
    _validate_sequence_statements,
    _validate_shared_rna,
    score_bivalent_rna,
    validate_bivalent_objective_weights,
    run_configured_refinement,
    run_rna_beam,
)


def test_random_rna_initialization_is_rejected_before_parsing():
    for statement in ("87", "80-90@shared", "+87", "ACGU 83"):
        with pytest.raises(ValueError, match="supplied candidate"):
            _validate_sequence_statements({"A": statement})
    _validate_sequence_statements({"A": "ACGU@shared", "B": "shared"})


@pytest.mark.parametrize("chains", ["ABCD", "ABCDE", "AAAA", "AAAAA"])
def test_native_segments_share_queued_changes_and_restore_parent(chains):
    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import Protomer, SegmentManager

    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("mutable_protomers", {})
    global_config.init_const("segment_manager", SegmentManager())
    global_config.init_const("named_files", {})
    sequence = "ACGU" * 21 + "ACG"
    try:
        for name in dict.fromkeys(chains):
            statement = sequence + "@shared" if name == "A" else "shared"
            global_config.protomers[name] = Protomer(name, statement, "rna")
        assert _validate_shared_rna(global_config.protomers, global_config.segments, chains) == chains
        physical_chains = _expand_repeated_protomer(chains)
        assert physical_chains == "ABCDE"[:len(chains)]
        assert _validate_shared_rna(global_config.protomers, global_config.segments) == physical_chains
        shared = global_config.segments["shared"]
        shared.add_mutations((0, "A", "U", 0.0, 0.0))
        assert {p.mutated_sequence for p in global_config.protomers.values()} == {"U" + sequence[1:]}
        global_config.segment_manager.apply_mutations()
        assert {p.sequence for p in global_config.protomers.values()} == {"U" + sequence[1:]}
        _restore_sequence(sequence, global_config.protomers["A"], global_config.segments)
        assert {p.sequence for p in global_config.protomers.values()} == {sequence}
        assert shared.mutations == []
        # Equal strings in independent segments do not implement synchronization.
        global_config.protomers["B"] = Protomer("B_independent", sequence, "rna")
        with pytest.raises(ValueError, match="same ordered segments"):
            _validate_shared_rna(global_config.protomers, global_config.segments)
    finally:
        global_config.reset()


def test_native_bivalent_repeats_share_initialization_mutation_and_restore():
    import numpy as np
    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import Protomer, SegmentManager

    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("protomers", {})
    global_config.init_const("segment_manager", SegmentManager())
    global_config.init_const("named_files", {})
    try:
        np.random.seed(29)
        rna = Protomer("A", _normalize_bivalent_sequence_statement("20@repeat repeat"), "rna")
        target = "ACDEFGHIKLMNPQRSTVWY" * 4 + "ACDEFGHIKLMNPQRS"
        global_config.protomers.update(A=rna, B=Protomer("B", "+" + target, "protein"),
                                      C=Protomer("C", "+" + target, "protein"))
        assert _validate_bivalent_rna(global_config.protomers, global_config.segments, "ABC") == "ABC"
        original = _sequence_key(rna, global_config.segments)
        assert len(original) == 20
        assert rna.sequence == original * 2
        replacement = "A" if original[0] != "A" else "C"
        global_config.segments["repeat"].add_mutations((0, original[0], replacement, 0.0, 0.0))
        changed = replacement + original[1:]
        assert _sequence_key(rna, global_config.segments, mutated=True) == changed
        assert rna.mutated_sequence == changed * 2
        _restore_sequence(changed, rna, global_config.segments)
        assert rna.sequence == changed * 2
        _restore_sequence(original, rna, global_config.segments)
        assert rna.sequence == original * 2
        assert global_config.protomers["B"].sequence == target
        assert global_config.protomers["C"].sequence == target
    finally:
        global_config.reset()


def test_bivalent_objective_requires_explicit_weights_and_saturates_clash_penalty():
    weights = {"weak_interface": 2, "repeat_contacts": 3, "repeat_plddt": 4, "clashes": 0.25}
    metrics = {"dual_interface": 0.6, "repeat_cohesion": 0.5, "weak_arm_plddt": 0.4, "interchain_clashes": 1}
    assert score_bivalent_rna(metrics, weights) == pytest.approx(1.2 + 1.5 + 1.6 - 0.25)
    metrics["interchain_clashes"] = 100
    assert score_bivalent_rna(metrics, weights) == pytest.approx(1.2 + 1.5 + 1.6 - 0.25)
    for invalid in (None, {}, {**weights, "extra": 1}, {**weights, "clashes": -1}, {**weights, "clashes": math.nan}):
        with pytest.raises(ValueError):
            validate_bivalent_objective_weights(invalid)


@pytest.mark.parametrize("extra", [
    {"unknown_control": True},
    {"policy": {"pipeline": True}},
    {"policy": {"width": 3}},
])
@pytest.mark.parametrize("entry", ["factory", "public"])
def test_archived_factory_rejects_ignored_or_conflicting_controls(tmp_path, monkeypatch, extra, entry):
    from omegaconf import OmegaConf
    import astrolabe.rna_beam as module

    def unexpected(*args, **kwargs):
        pytest.fail("invalid controls reached scientific initialization")

    if entry == "factory":
        monkeypatch.setattr(module, "_run_rna_scientific_composition", unexpected)
    cfg = OmegaConf.create({"search": {
        "algorithm": "branching", "owner": "archived_refinement",
        "width": 1, "proposals_per_parent": 1, "max_evaluations": 3,
        "measurement": "confidence", **extra,
    }})
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="unsupported|conflicting"):
        if entry == "factory":
            run_configured_refinement(cfg, RepeatRun(index=0, total=1, seed=71, output=output))
        else:
            run_rna_beam(cfg, out_dir=output, seed=71)
    assert not output.exists()


def _fake_rna_config(tmp_path, *, max_evaluations=3):
    from omegaconf import OmegaConf

    model_dir = tmp_path / "models" / "alphafold3"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "af3.bin").write_bytes(b"fake AF3 asset")
    nampnn_checkpoint = tmp_path / "models" / "nampnn.pt"
    nampnn_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    nampnn_checkpoint.write_bytes(b"fake NAMPNN asset")
    sequence = "ACGU" * 21 + "ACG"
    return OmegaConf.create(
        {
            "seqs": {"A": sequence + "@shared"},
            "oligo": ["AAAA"],
            "structure_start": None,
            "search": {
                "algorithm": "branching",
                "owner": "archived_refinement",
                "width": 1,
                "proposals_per_parent": 1,
                "max_evaluations": max_evaluations,
                "measurement": "confidence",
                "initialization": "configured",
            },
            "repeat_plan": {"output": "ignored/{repeat:03d}_seed_{seed}"},
            "evaluator": {
                "evaluator_terms": {
                    "AF3": {
                        "_type": "alphafold3",
                        "num_seeds": 1,
                        "num_samples": 1,
                    }
                },
                "alphafold3": {"model_dir": str(model_dir)},
            },
            "mutator": {
                "mutator_terms": {"MPNN": {"_type": "nampnn"}},
                "NAMPNN": {"checkpoint": str(nampnn_checkpoint)},
            },
        }
    )


def _install_fake_rna_components(
    monkeypatch,
    *,
    output,
    sequence,
    constructors,
    constructor_config_exists,
    shutdowns,
    proposals,
    evaluations,
    af3_num_samples=1,
    af3_num_recycles=10,
    merge_calls=None,
):
    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
    import astrolabe.evaluators.utils as evaluator_utils
    import astrolabe.mutators.base as mutator_base
    import astrolabe.utils.base as utils_base
    import run as run_module

    def initialize(_args):
        return None

    def setup(_args):
        global_config.reset()
        global_config.init_const("segments", {})
        global_config.init_const("protomers", {})
        global_config.init_const("mutable_protomers", {})
        global_config.init_const("segment_manager", SegmentManager())
        global_config.init_const("named_files", {})
        protomer = Protomer("A", sequence + "@shared", "rna")
        global_config.protomers["A"] = protomer
        global_config.mutable_protomers["A"] = protomer

    class Mutator:
        def __init__(self):
            self.runner = SimpleNamespace(
                batch_size=None,
                number_of_batches=None,
                extra_args={},
                job_name=None,
            )
            self.position_selector = None
            self.max_mutations_per_proto = None

        def mutate(self, protomers, scores, runtime_config):
            proposals[0] += 1
            segment = global_config.segments["shared"]
            position = proposals[0] - 1
            token = segment.sequence[position]
            replacement = next(item for item in "ACGU" if item != token)
            random.random()
            np.random.random()
            segment.sequence = (
                segment.sequence[:position]
                + replacement
                + segment.sequence[position + 1 :]
            )

        def shutdown(self):
            shutdowns.append("mutator")

    class Evaluator:
        def evaluate(self, inputs, runtime_config):
            step = int(global_config.get_variable("step"))
            evaluations.append(step)
            assembly = inputs[0][0]
            model = output / "raw_model_results" / "fake" / f"{step}.cif"
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_text(f"model:{step}\n", encoding="utf-8")
            offset = 0.01 * random.random()
            value = np.asarray(
                [0.4 + step / 10 + offset + np.random.random() / 1000, 0.6 + step / 10],
                dtype=np.float32,
            )
            return __import__(
                "astrolabe.evaluators.utils",
                fromlist=["StandardScores"],
            ).StandardScores(
                names=[assembly],
                plddt={assembly: [value]},
                complex_paths={assembly: model},
            )

        def shutdown(self):
            shutdowns.append("evaluator")

    class Mutators(dict):
        def shutdown(self):
            return None

    class Evaluators(dict):
        def shutdown(self):
            return None

    def merge(*args, **kwargs):
        if merge_calls is not None:
            merge_calls.append((args[0], args[2]))
        return SimpleNamespace(
            num_seeds=1,
            num_samples=af3_num_samples,
            num_recycles=af3_num_recycles,
        )

    def build_mutators(*args, **kwargs):
        constructor_config_exists.append((output / "04_config.yaml").is_file())
        constructors.append("mutator")
        value = Mutators({"MPNN": Mutator()})
        return value

    def construct_evaluators(*args, **kwargs):
        constructor_config_exists.append((output / "04_config.yaml").is_file())
        constructors.append("evaluator")
        value = Evaluators({"AF3": Evaluator()})
        return value

    monkeypatch.setattr(run_module, "initialize_global_config", initialize)
    monkeypatch.setattr(run_module, "setup_protomers", setup)
    monkeypatch.setattr(evaluator_utils, "_merge_conf_with_defaults", merge)
    monkeypatch.setattr(evaluator_utils, "construct_evaluators", construct_evaluators)
    monkeypatch.setattr(mutator_base, "build_mutators", build_mutators)
    monkeypatch.setattr(
        utils_base,
        "construct_standard_input",
        lambda names, seed: (tuple(names), seed),
    )


def test_rna_two_evaluation_cpu_run_preserves_sample_and_recycle_settings(
    tmp_path,
    monkeypatch,
):
    from omegaconf import open_dict

    from astrolabe.core import global_config

    cfg = _fake_rna_config(tmp_path, max_evaluations=2)
    with open_dict(cfg.evaluator.evaluator_terms.AF3):
        cfg.evaluator.evaluator_terms.AF3.num_samples = 5
        cfg.evaluator.evaluator_terms.AF3.num_recycles = 10
    output = tmp_path / "two-evaluations"
    constructors = []
    constructor_config_exists = []
    shutdowns = []
    proposals = [0]
    evaluations = []
    merge_calls = []
    _install_fake_rna_components(
        monkeypatch,
        output=output,
        sequence="ACGU" * 21 + "ACG",
        constructors=constructors,
        constructor_config_exists=constructor_config_exists,
        shutdowns=shutdowns,
        proposals=proposals,
        evaluations=evaluations,
        af3_num_samples=5,
        af3_num_recycles=10,
        merge_calls=merge_calls,
    )

    try:
        result = run_configured_refinement(
            cfg,
            RepeatRun(index=0, total=1, seed=83, output=output),
        )
    finally:
        global_config.reset()

    assert constructors == ["mutator", "evaluator"]
    assert evaluations == [0, 1]
    assert proposals[0] == 1
    assert result["evaluations"] == 2
    assert result["proposals"] == 1
    assert result["af3_samples_per_evaluation"] == 5
    assert merge_calls
    assert merge_calls[0][1].num_samples == 5
    assert merge_calls[0][1].num_recycles == 10


@pytest.mark.parametrize("change", ["asset", "config", "source"])
def test_rna_resume_rejects_changed_identity_before_model_construction(
    tmp_path,
    monkeypatch,
    change,
):
    from omegaconf import open_dict

    import astrolabe.rna_beam as module
    from astrolabe.core import global_config
    from astrolabe.design.runtime import ContractConflict

    cfg = _fake_rna_config(tmp_path, max_evaluations=1)
    output = tmp_path / "resume"
    constructors = []
    constructor_config_exists = []
    shutdowns = []
    proposals = [0]
    evaluations = []
    _install_fake_rna_components(
        monkeypatch,
        output=output,
        sequence="ACGU" * 21 + "ACG",
        constructors=constructors,
        constructor_config_exists=constructor_config_exists,
        shutdowns=shutdowns,
        proposals=proposals,
        evaluations=evaluations,
    )

    try:
        run_configured_refinement(
            cfg,
            RepeatRun(index=0, total=1, seed=71, output=output),
        )
        assert constructors == ["mutator", "evaluator"]
        constructors.clear()
        constructor_config_exists.clear()
        evaluations.clear()

        if change == "asset":
            (tmp_path / "models" / "alphafold3" / "af3.bin").write_bytes(
                b"changed AF3 asset"
            )
        elif change == "config":
            cfg.evaluator.evaluator_terms.AF3.num_samples = 2
        else:
            monkeypatch.setattr(
                module,
                "_rna_source_content",
                lambda: ("changed scientific source",),
            )
        with open_dict(cfg.search):
            cfg.search.resume = True

        with pytest.raises(
            ContractConflict,
            match="scientific contract|scientific config",
        ):
            run_configured_refinement(
                cfg,
                RepeatRun(index=0, total=1, seed=71, output=output),
            )
        assert constructors == []
        assert evaluations == []
    finally:
        global_config.reset()


def test_rna_resume_after_raw_prediction_reuses_receipt_without_reinference(
    tmp_path,
    monkeypatch,
):
    from omegaconf import open_dict

    from astrolabe.core import global_config
    from astrolabe.design.runtime import Runtime

    sequence = "ACGU" * 21 + "ACG"
    cfg = _fake_rna_config(tmp_path, max_evaluations=3)
    baseline = tmp_path / "baseline"
    constructors = []
    constructor_config_exists = []
    shutdowns = []
    proposals = [0]
    evaluations = []
    _install_fake_rna_components(
        monkeypatch,
        output=baseline,
        sequence=sequence,
        constructors=constructors,
        constructor_config_exists=constructor_config_exists,
        shutdowns=shutdowns,
        proposals=proposals,
        evaluations=evaluations,
    )

    try:
        baseline_result = run_configured_refinement(
            cfg,
            RepeatRun(index=0, total=1, seed=71, output=baseline),
        )
        baseline_evaluations = tuple(evaluations)
        baseline_proposals = proposals[0]
        baseline_rng = (random.getstate(), np.random.get_state())
        baseline_beam = tuple(
            (entry["sequence"], entry["score"], entry["metrics"])
            for entry in baseline_result["beam"]
        )

        split = tmp_path / "split"
        constructors = []
        constructor_config_exists = []
        shutdowns = []
        proposals = [0]
        evaluations = []
        _install_fake_rna_components(
            monkeypatch,
            output=split,
            sequence=sequence,
            constructors=constructors,
            constructor_config_exists=constructor_config_exists,
            shutdowns=shutdowns,
            proposals=proposals,
            evaluations=evaluations,
        )
        original_call = Runtime.call
        crashed = [False]

        def crash_after_prediction(
            self,
            named_round,
            operation,
            request,
            *,
            work_id=None,
        ):
            result = original_call(
                self,
                named_round,
                operation,
                request,
                work_id=work_id,
            )
            if (
                named_round == "native-refinement/evaluate/1/prediction"
                and not crashed[0]
            ):
                crashed[0] = True
                raise RuntimeError("injected crash after raw prediction")
            return result

        monkeypatch.setattr(Runtime, "call", crash_after_prediction)
        with pytest.raises(RuntimeError, match="injected crash"):
            run_configured_refinement(
                cfg,
                RepeatRun(index=0, total=1, seed=71, output=split),
            )
        assert evaluations == [0, 1]

        with open_dict(cfg.search):
            cfg.search.resume = True
        resumed = run_configured_refinement(
            cfg,
            RepeatRun(index=0, total=1, seed=71, output=split),
        )
        resumed_rng = (random.getstate(), np.random.get_state())
        resumed_beam = tuple(
            (entry["sequence"], entry["score"], entry["metrics"])
            for entry in resumed["beam"]
        )
        events = [
            __import__("json").loads(line)
            for line in (split / "01_evaluations.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]

        assert evaluations == list(baseline_evaluations)
        assert proposals[0] == baseline_proposals == 2
        assert resumed_beam == baseline_beam
        assert resumed_rng[0] == baseline_rng[0]
        assert resumed_rng[1][0] == baseline_rng[1][0]
        assert np.array_equal(resumed_rng[1][1], baseline_rng[1][1])
        assert resumed_rng[1][2:] == baseline_rng[1][2:]
        for name in ("evaluation_started", "evaluation_completed"):
            identifiers = [
                event["evaluation_id"]
                for event in events
                if event["event"] == name
            ]
            assert identifiers == [0, 1, 2]
    finally:
        global_config.reset()

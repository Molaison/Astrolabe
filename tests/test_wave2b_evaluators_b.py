from __future__ import annotations

import importlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.evaluators import base as base_module
from astrolabe.evaluators.async_io import (
    AsyncArtifactWriter,
    get_default_writer,
    parallel_map_ordered,
    wait_for_path,
)
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    StaticFileArtifactCache,
    diff_same_length_sequences,
)
from astrolabe.evaluators.scores import Scores
from astrolabe.profiling.stages import StageRecorder

EVALUATOR_DIR = Path(__file__).resolve().parents[1] / "astrolabe" / "evaluators"


class _ToyEvaluator(Evaluator):
    alias = "toy"

    def prepare_input(self, inputs, runtime_config):
        return {"state": inputs["state"]}

    def run_function(self, input_feat):
        return input_feat["state"] * 2

    def prepare_output(self, output, inputs, runtime_config):
        return Scores(names=list(inputs))


def _recorded_stages() -> tuple[StageRecorder, set[str]]:
    return StageRecorder(), set()


def test_base_facade_emits_canonical_stage_spans():
    evaluator = _ToyEvaluator()
    with StageRecorder() as recorder:
        scores = evaluator.evaluate({"state": 21}, {})
    assert scores.names == ["state"]
    events = {(event["component"], event["stage"]): event for event in recorder.events}
    for stage in ("prepare", "infer", "postprocess"):
        assert ("evaluator", stage) in events
        event = events[("evaluator", stage)]
        assert event["attrs"]["backend"] == "_ToyEvaluator"
        assert event["attrs"]["alias"] == "toy"
        assert event["duration_ns"] >= 0


def test_base_stage_spans_activate_deep_profiler_hooks(monkeypatch):
    import astrolabe.profiling.stages as stages

    labels: list[str] = []

    class _FakeProfiler:
        def __init__(self, label, mode=None, **kwargs):
            self.label = label
            labels.append(label)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setenv("ASTROLABE_PROFILE_DEEP", "function")
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP_STAGES", raising=False)
    monkeypatch.setattr(stages, "DeepProfiler", _FakeProfiler)

    _ToyEvaluator().evaluate({"state": 1}, {})

    assert labels == [
        "evaluator.prepare:toy",
        "evaluator.infer:toy",
        "evaluator.postprocess:toy",
    ]


def test_base_writer_helpers_use_default_writer_and_wait(tmp_path, monkeypatch):
    import astrolabe.evaluators.async_io as async_io

    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    monkeypatch.setattr(async_io, "_DEFAULT_WRITER", writer)
    try:
        evaluator = _ToyEvaluator()
        assert evaluator._artifact_writer() is get_default_writer()

        text_path = tmp_path / "written.txt"
        evaluator._artifact_writer().write_text(text_path, "payload")
        evaluator._wait_for_artifact(text_path)
        assert text_path.read_text(encoding="utf-8") == "payload"
        assert writer.pending_count == 0

        source = tmp_path / "source.bin"
        source.write_bytes(b"\x00\x01")
        copied = tmp_path / "copied.bin"
        evaluator._artifact_writer().copy_file(source, copied)
        wait_for_path(copied)
        assert copied.read_bytes() == b"\x00\x01"
    finally:
        writer.close()


def test_base_wait_for_artifact_propagates_async_errors(tmp_path, monkeypatch):
    import astrolabe.evaluators.async_io as async_io

    writer = AsyncArtifactWriter(max_workers=1, max_pending=2, enabled=True)
    monkeypatch.setattr(async_io, "_DEFAULT_WRITER", writer)
    try:
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        target = blocker / "child.txt"
        _ToyEvaluator()._artifact_writer().write_text(target, "data")
        with pytest.raises((NotADirectoryError, FileExistsError, OSError)):
            _ToyEvaluator()._wait_for_artifact(target)
    finally:
        writer.close()


def test_parallel_map_ordered_preserves_order_and_error_order():
    def slow_square(value):
        time.sleep(0.01 * (4 - value))
        return value * value

    assert parallel_map_ordered(slow_square, [1, 2, 3, 4], max_workers=4) == [1, 4, 9, 16]

    def fail_on(value):
        time.sleep(0.01 * (4 - value))
        if value >= 3:
            raise RuntimeError(f"failure-{value}")
        return value

    with pytest.raises(RuntimeError, match="failure-3"):
        parallel_map_ordered(fail_on, [1, 2, 3, 4], max_workers=4)


def test_base_map_concurrent_stays_ordered_without_isolated_slots():
    evaluator = _ToyEvaluator()

    def work(value):
        return value * 10

    # One slot is the historical ordered loop. More slots are rejected: the
    # base class cannot attest isolated models, RNG state, and output dirs.
    assert evaluator._map_concurrent(work, [1, 2, 3, 4], workers_per_gpu=1) == [10, 20, 30, 40]
    assert evaluator._map_concurrent(work, [1], workers_per_gpu=4) == [10]
    with pytest.raises(ValueError, match="no isolated slot-worker contract"):
        evaluator._map_concurrent(work, [1, 2, 3, 4], workers_per_gpu=4)


def test_base_resolve_workers_reads_env(monkeypatch):
    monkeypatch.setenv("ASTROLABE_WORKERS_PER_GPU", "3")
    assert _ToyEvaluator._resolve_workers() == 3
    assert _ToyEvaluator._resolve_workers(2) == 2


# ---------------------------------------------------------------------------
# Evaluator core stage spans
# ---------------------------------------------------------------------------


def _core_scores(names):
    return Scores(names=names)


def test_alphafold2_core_projected_stage_spans(tmp_path):
    from astrolabe.evaluators.alphafold2 import AlphaFold2Evaluator

    evaluator = object.__new__(AlphaFold2Evaluator)
    evaluator._evaluation_lock = threading.Lock()
    evaluator.output_dir = tmp_path
    evaluator._prepare_input = lambda inputs, config, core=False: None
    evaluator.run_function = lambda inputs: {"output": object()}
    evaluator._prepare_output = lambda outputs, inputs, archive, step: _core_scores(list(inputs))

    with StageRecorder() as recorder:
        scores = evaluator._evaluate_core_projected({"job": object()}, {})
    assert scores.names == ["job"]
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer", "postprocess"} <= stages


def test_mol1_core_projected_stage_spans():
    from astrolabe.evaluators.mol1 import Mol1Evaluator

    evaluator = object.__new__(Mol1Evaluator)
    evaluator.prepare_input = lambda inputs, config: inputs
    evaluator.run_function = lambda prepared: {"output": object()}
    evaluator.prepare_output = lambda output, inputs, config, core=False: _core_scores(list(inputs))

    with StageRecorder() as recorder:
        scores = evaluator._evaluate_core_projected({"job": object()}, {})
    assert scores.names == ["job"]
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer", "postprocess"} <= stages


def test_opendde_core_projected_stage_spans():
    from astrolabe.evaluators.opendde import OpenDDEEvaluator

    evaluator = object.__new__(OpenDDEEvaluator)
    evaluator.prepare_input = lambda inputs, config: inputs
    evaluator.run_function = lambda prepared: {"output": object()}
    evaluator.prepare_output = lambda output, inputs, config, core=False: _core_scores(list(inputs))
    fold = SimpleNamespace(bonded_atom_pair_meta=False, chains=())

    with StageRecorder() as recorder:
        scores = evaluator._evaluate_core_projected({"job": fold}, {})
    assert scores.names == ["job"]
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer", "postprocess"} <= stages


def test_esmfold_core_projected_stage_spans():
    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    evaluator = object.__new__(ESMFoldEvaluator)
    evaluator._evaluation_lock = threading.Lock()
    evaluator.prepare_input = lambda inputs, config, core=False: inputs
    evaluator.run_function = lambda prepared, core_inputs=None: _core_scores(list(prepared))

    with StageRecorder() as recorder:
        scores = evaluator._evaluate_core_projected({"job": object()}, {})
    assert scores.names == ["job"]
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer"} <= stages


def test_esmfold2_core_projected_stage_spans(tmp_path):
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator._evaluation_lock = threading.Lock()
    evaluator.prepare_input = lambda inputs, config, core=False: inputs
    evaluator.run_function = lambda prepared: {"jobs": []}
    evaluator.prepare_output = lambda output, inputs, config, sample_directory=None: _core_scores(
        list(inputs)
    )

    with StageRecorder() as recorder:
        scores, predictions = evaluator._evaluate_core_projected(
            {"job": object()}, {}, sample_directory=tmp_path
        )
    assert scores.names == ["job"]
    assert predictions == ()
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer", "postprocess"} <= stages


def test_rf3_core_projected_stage_spans(tmp_path):
    from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator

    evaluator = object.__new__(RoseTTAFold3Evaluator)
    evaluator.output_dir = tmp_path
    evaluator._prepare_input = lambda inputs, config, archive: {}
    evaluator.run_function = lambda requests: {}
    evaluator._prepare_output = lambda outputs, inputs, archive: _core_scores(list(inputs))

    with StageRecorder() as recorder:
        scores, predictions = evaluator._evaluate_core_projected({"job": object()}, {})
    assert scores.names == ["job"]
    assert predictions == ()
    stages = {event["stage"] for event in recorder.events}
    assert {"prepare", "infer", "postprocess"} <= stages


# ---------------------------------------------------------------------------
# Async I/O, parallel post-processing, and preparation reuse wiring
# ---------------------------------------------------------------------------

_SOURCE_WIRING = {
    "alphafold2.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("postprocess")',
        '_stage_span("write_io")', "get_default_writer()", "wait_for_path", "_parallel_map",
        "_map_concurrent", "PreparationCache", "diff_same_length_sequences",
        "preparation_reuse_enabled",
    ),
    "mol1.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("postprocess")',
        "_parallel_map", "StaticFileArtifactCache", "PreparationCache", "_wait_for_artifact",
    ),
    "opendde.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("postprocess")',
        "_parallel_map", "StaticFileArtifactCache", "PreparationCache", "artifact_cache=self._artifact_cache",
    ),
    "esmfold.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("write_io")',
        "_parallel_map", "PreparationCache", "_wait_for_artifact",
    ),
    "esmfold2.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("postprocess")',
        '_stage_span("write_io")', "_parallel_map", "PreparationCache",
        "_artifact_writer()", "wait_for_path",
    ),
    "rf3.py": (
        '_stage_span("prepare")', '_stage_span("infer")', '_stage_span("postprocess")',
        "rf3_native_sample_metrics_batch", "StaticFileArtifactCache", "PreparationCache",
        "get_default_writer()", "wait_for_path",
    ),
}


@pytest.mark.parametrize("filename,markers", _SOURCE_WIRING.items())
def test_evaluator_sources_contain_shared_primitive_wiring(filename, markers):
    text = (EVALUATOR_DIR / filename).read_text(encoding="utf-8")
    missing = [marker for marker in markers if marker not in text]
    assert not missing, f"{filename} is missing wiring: {missing}"


@pytest.mark.parametrize(
    "filename",
    ("wrappers/rf3.py", "wrappers/mol1.py", "wrappers/opendde.py", "wrappers/esmfold2.py"),
)
def test_multi_slot_wrapper_sources_use_gpu_pool(filename):
    text = (EVALUATOR_DIR / filename).read_text(encoding="utf-8")
    for marker in ("GpuEvaluatorPool", "resolve_workers_per_gpu", "workers_per_gpu", "lazy_init=True"):
        assert marker in text, f"{filename} is missing {marker}"


@pytest.mark.parametrize(
    "filename,helper",
    (
        ("wrappers/rf3_daemon.py", "_execute_with_deep_profile"),
        ("wrappers/mol1_daemon.py", "_execute_with_deep_profile"),
        ("wrappers/opendde_daemon.py", "_run_with_deep_profile"),
    ),
)
def test_daemons_attach_env_gated_deep_profile(filename, helper, monkeypatch):
    monkeypatch.setenv("ASTROLABE_PROFILE_DEEP", "function")
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP_STAGES", raising=False)
    module = importlib.import_module(
        "astrolabe.evaluators." + filename.removesuffix(".py").replace("/", ".")
    )
    run = getattr(module, helper)
    label = "wave2b.test"

    def work():
        total = 0
        for value in range(50000):
            total += value
        return total

    value, payload = run(label, work)
    assert value == sum(range(50000))
    assert payload is not None
    assert payload["label"] == label
    assert payload["mode"] == "function"
    assert payload["hotspots"], "deep profile payload has no hotspots"


def test_daemon_deep_profile_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ASTROLABE_PROFILE_DEEP", raising=False)
    module = importlib.import_module("astrolabe.evaluators.wrappers.rf3_daemon")
    value, payload = module._execute_with_deep_profile("wave2b.test", lambda: 7)
    assert value == 7
    assert payload is None


# ---------------------------------------------------------------------------
# Preparation reuse: real cache hits and strict invalidation
# ---------------------------------------------------------------------------


def _protein_chain(chain_id="A", sequence="ACDE", unpaired_msa=""):
    return ProteinChain(
        id=chain_id,
        sequence=sequence,
        ptms=(),
        unpaired_msa=unpaired_msa,
        paired_msa="",
        templates=(),
    )


def _af2_fake_input(sequence, unpaired_msa=">query\nACDE\n"):
    chain = SimpleNamespace(
        id="A",
        sequence=sequence,
        unpaired_msa=unpaired_msa,
        paired_msa="",
        templates=(),
        ptms=(),
    )
    return SimpleNamespace(
        protein_chains=[chain],
        cyclic_chain_ids=(),
        cyclic_relative_patches=(),
        rng_seeds=None,
        initial_guess=None,
    )


def test_alphafold2_same_length_mutation_rebuilds_msa_query_row(monkeypatch):
    import astrolabe.evaluators.alphafold2 as af2

    observed: list[tuple[str, str]] = []

    def fake_msa(sequence, chain_data):
        observed.append((sequence, chain_data["unpaired_msa"]))
        return {"sequence": sequence}

    monkeypatch.setattr(af2, "_make_msa_features_from_homology", fake_msa)
    evaluator = object.__new__(af2.AlphaFold2Evaluator)
    evaluator._raw_features = {}
    evaluator._seeds = {}
    evaluator._is_multimer = {}
    evaluator._core_positions = {}
    evaluator._core_chain_order = {}
    evaluator._inputs = None
    evaluator._same_length_snapshot = {}
    evaluator._reuse_hits = 0
    evaluator._reuse_invalidations = 0
    evaluator._preparation_cache = PreparationCache()
    evaluator._template_feature_cache = PreparationCache()
    evaluator.model_runners = {"job": SimpleNamespace(multimer_mode=True)}

    def fake_build(input_obj, runner, *, native_chain_ids=None, **kwargs):
        chain = input_obj.protein_chains[0]
        if native_chain_ids is not None:
            native_chain_ids[0] = "A"
        return {"asym_id": [0] * len(chain.sequence)}, True

    evaluator._build_feature_dict = fake_build

    evaluator._prepare_input({"job": _af2_fake_input("ACDE")}, {}, core=True)
    assert observed == [("ACDE", ">query\nACDE\n")]

    # Same-length mutation with unchanged MSA text: row 0 must follow the new
    # query instead of replaying the cached old row.
    evaluator._prepare_input({"job": _af2_fake_input("ACDF")}, {}, core=True)
    assert observed[-1] == ("ACDF", ">query\nACDF\n")
    assert evaluator._reuse_hits == 1

    evaluator._prepare_input({"job": _af2_fake_input("ACDF", ">other\nACDF\n")}, {}, core=True)
    assert observed[-1] == ("ACDF", ">other\nACDF\n")

    evaluator._prepare_input({"job": _af2_fake_input("ACDEF")}, {}, core=True)
    assert observed[-1] == ("ACDEF", ">query\nACDEF\n")
    assert evaluator._reuse_invalidations >= 1


def test_alphafold2_run_function_stays_ordered_across_states(monkeypatch):
    import astrolabe.evaluators.alphafold2 as af2

    monkeypatch.setenv("ASTROLABE_WORKERS_PER_GPU", "4")
    evaluator = object.__new__(af2.AlphaFold2Evaluator)
    order: list[str] = []
    evaluator._predict_oligo = lambda name: order.append(name) or f"predicted-{name}"

    assert evaluator.run_function({"b": object(), "a": object()}) == {
        "b": "predicted-b",
        "a": "predicted-a",
    }
    # A single resident RunModel + global RNG lock must never claim overlap.
    assert order == ["b", "a"]


def test_same_length_diff_rejects_topology_changes():
    diff = diff_same_length_sequences({"A": "ACDE"}, {"A": "ACDF"})
    assert diff is not None and diff.mutations == {"A": (3,)}
    assert diff_same_length_sequences({"A": "ACDE"}, {"A": "ACDEF"}) is None
    assert diff_same_length_sequences({"A": "ACDE"}, {"B": "ACDE"}) is None


def test_mol1_stages_and_reuses_static_inputs(tmp_path, monkeypatch):
    import astrolabe.evaluators.mol1 as mol1

    ctx = SimpleNamespace(
        current_run_state=SimpleNamespace(step=0),
        runtime_resources=SimpleNamespace(out_dir=tmp_path),
    )
    monkeypatch.setattr(mol1, "resolve_runtime_context", lambda runtime_context=None: ctx)
    evaluator = object.__new__(mol1.Mol1Evaluator)
    evaluator.output_dir = tmp_path
    evaluator.model_runner = SimpleNamespace(settings={"use_msa": False, "constraints": None})
    evaluator._artifact_cache = StaticFileArtifactCache()
    evaluator._preparation_cache = PreparationCache()

    fold = Input(name="A", chains=[_protein_chain()], rng_seeds=(1,))
    first = evaluator.prepare_input({"A": fold}, {})
    input_json = first["A"].json_path
    assert input_json.is_file()
    first_bytes = input_json.read_bytes()

    second = evaluator.prepare_input({"A": fold}, {})
    assert second["A"].json_path.read_bytes() == first_bytes
    stats = evaluator.preparation_cache_stats()
    assert stats["artifacts"]["hits"] >= 1
    assert stats["enabled"] is True


def test_opendde_stages_and_reuses_static_inputs(tmp_path, monkeypatch):
    import astrolabe.evaluators.opendde as opendde

    ctx = SimpleNamespace(
        current_run_state=SimpleNamespace(step=0),
        runtime_resources=SimpleNamespace(out_dir=tmp_path),
    )
    monkeypatch.setattr(opendde, "resolve_runtime_context", lambda runtime_context=None: ctx)
    evaluator = object.__new__(opendde.OpenDDEEvaluator)
    evaluator.output_dir = tmp_path
    evaluator.model_runner = SimpleNamespace(use_msa=False, use_template=False, use_rna_msa=False)
    evaluator._artifact_cache = StaticFileArtifactCache()
    evaluator._preparation_cache = PreparationCache()

    fold = Input(name="A", chains=[_protein_chain()], rng_seeds=(1,))
    first = evaluator.prepare_input({"A": fold}, {})
    first_json = first["A"].json_path
    assert first_json.is_file()
    first_bytes = first_json.read_bytes()

    second = evaluator.prepare_input({"A": fold}, {})
    assert second["A"].json_path.read_bytes() == first_bytes
    stats = evaluator.preparation_cache_stats()
    assert stats["artifacts"]["hits"] >= 1


def test_esmfold_preparation_cache_hits_and_invalidates():
    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    evaluator = object.__new__(ESMFoldEvaluator)
    evaluator._preparation_cache = PreparationCache()
    inputs = {"job": Input(name="job", chains=[_protein_chain()], rng_seeds=(1,))}

    first = evaluator.prepare_input(inputs, {}, core=True)
    second = evaluator.prepare_input(inputs, {}, core=True)
    assert first == second == {"job": "ACDE"}
    assert evaluator.preparation_cache_stats()["preparation"]["hits"] == 1

    changed = {"job": Input(name="job", chains=[_protein_chain(sequence="ACDF")], rng_seeds=(1,))}
    assert evaluator.prepare_input(changed, {}, core=True) == {"job": "ACDF"}
    assert evaluator.preparation_cache_stats()["preparation"]["misses"] == 2


def test_esmfold2_preparation_cache_hits_and_invalidates():
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator._model_name = "esmfold2"
    evaluator._preparation_cache = PreparationCache()
    inputs = {"job": Input(name="job", chains=[_protein_chain(unpaired_msa=">q\nACDE\n")], rng_seeds=(1,))}

    first = evaluator.prepare_input(inputs, {}, core=True)
    second = evaluator.prepare_input(inputs, {}, core=True)
    assert first == second
    assert evaluator.preparation_cache_stats()["preparation"]["hits"] == 1

    changed = {
        "job": Input(name="job", chains=[_protein_chain(sequence="ACDF", unpaired_msa=">q\nACDE\n")], rng_seeds=(1,))
    }
    prepared = evaluator.prepare_input(changed, {}, core=True)
    assert prepared[0]["chains"][0]["sequence"] == "ACDF"
    assert evaluator.preparation_cache_stats()["preparation"]["misses"] == 2


def test_rf3_preparation_cache_stats_exposes_all_caches():
    from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator

    evaluator = object.__new__(RoseTTAFold3Evaluator)
    evaluator._artifact_cache = StaticFileArtifactCache()
    evaluator._template_text_cache = PreparationCache(max_entries=4, max_bytes=4096)
    evaluator._conformer_cif_cache = PreparationCache(max_entries=4, max_bytes=4096)
    evaluator._reference_residue_cache = PreparationCache(max_entries=4, max_bytes=4096)

    stats = evaluator.preparation_cache_stats()
    assert stats["enabled"] is True
    assert set(stats) == {
        "enabled", "artifacts", "template_text", "conformer_cif", "reference_residue",
    }


def test_rf3_archive_predictions_batches_native_metrics_in_rank_order(tmp_path, monkeypatch):
    import astrolabe.evaluators.rf3 as rf3
    import astrolabe.evaluators.rf3_samples as rf3_samples

    request_id = "req"
    ranking = tmp_path / "ranking_scores.csv"
    ranking.write_text(
        "seed,sample,ranking_score\n1,1,0.9\n2,2,0.5\n", encoding="utf-8",
    )
    for seed in (1, 2):
        key = f"seed-{seed}_sample-{seed}"
        sample_dir = tmp_path / key
        sample_dir.mkdir()
        prefix = sample_dir / f"{request_id}_{key}"
        prefix.with_name(f"{prefix.name}_model.cif").write_text("data", encoding="utf-8")
        prefix.with_name(f"{prefix.name}_confidences.json").write_text(
            json.dumps({"native_atoms": {"seed": seed}}), encoding="utf-8",
        )

    batch_calls: list[int] = []

    def fake_batch(pairs, polymer_chains):
        batch_calls.append(len(pairs))
        return tuple(("native", index) for index, _ in enumerate(pairs))

    def fake_metrics(summary, confidences, structure, polymer_chains, native_metrics=None):
        return ("metrics", native_metrics)

    monkeypatch.setattr(rf3_samples, "rf3_native_sample_metrics_batch", fake_batch)
    monkeypatch.setattr(rf3, "_rf3_sample_metrics", fake_metrics)

    response = SimpleNamespace(
        predicted_structure_path=tmp_path / "seed-1_sample-1" / f"{request_id}_model.cif",
        ranking_scores_path=ranking,
        request_id=request_id,
        summary_confidences=None,
        summary_confidence_path=None,
        confidences_path=None,
    )
    prediction = rf3._rf3_archive_predictions("state", response)
    assert batch_calls == [2]
    assert [sample.metrics[1] for sample in prediction.samples] == [
        ("native", 0),
        ("native", 1),
    ]


def test_rf3_archive_predictions_falls_back_when_batch_fails(tmp_path, monkeypatch):
    import astrolabe.evaluators.rf3 as rf3
    import astrolabe.evaluators.rf3_samples as rf3_samples

    request_id = "req"
    ranking = tmp_path / "ranking_scores.csv"
    ranking.write_text("seed,sample,ranking_score\n1,1,0.9\n2,2,0.5\n", encoding="utf-8")
    for seed in (1, 2):
        key = f"seed-{seed}_sample-{seed}"
        sample_dir = tmp_path / key
        sample_dir.mkdir()
        prefix = sample_dir / f"{request_id}_{key}"
        prefix.with_name(f"{prefix.name}_model.cif").write_text("data", encoding="utf-8")
        prefix.with_name(f"{prefix.name}_confidences.json").write_text(
            json.dumps({"native_atoms": {"seed": seed}}), encoding="utf-8",
        )

    def failing_batch(pairs, polymer_chains):
        raise OSError("native parser unavailable")

    def fake_metrics(summary, confidences, structure, polymer_chains, native_metrics=None):
        return ("fallback", native_metrics)

    monkeypatch.setattr(rf3_samples, "rf3_native_sample_metrics_batch", failing_batch)
    monkeypatch.setattr(rf3, "_rf3_sample_metrics", fake_metrics)

    response = SimpleNamespace(
        predicted_structure_path=tmp_path / "seed-1_sample-1" / f"{request_id}_model.cif",
        ranking_scores_path=ranking,
        request_id=request_id,
        summary_confidences=None,
        summary_confidence_path=None,
        confidences_path=None,
    )
    prediction = rf3._rf3_archive_predictions("state", response)
    assert [sample.metrics[1] for sample in prediction.samples] == [None, None]


# ---------------------------------------------------------------------------
# Wrapper dispatch through the opt-in pool
# ---------------------------------------------------------------------------


def test_rf3_service_dispatches_to_pool_when_enabled():
    import threading
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService

    service = object.__new__(RF3RunnerService)
    service.workers_per_gpu = 2
    service._unknown = None
    service._unknown_lock = threading.Lock()
    captured = []

    class _Pool:
        def evaluate(self, request):
            captured.append(request)
            return "pooled"

    service._get_pool = lambda: _Pool()
    service._submit_single = lambda request: pytest.fail("serial path used with workers_per_gpu > 1")

    assert service.submit("request") == "pooled"
    assert captured == ["request"]


def test_rf3_service_unknown_fence_blocks_resubmission():
    import threading
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService
    from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

    service = object.__new__(RF3RunnerService)
    service.workers_per_gpu = 1
    service._unknown = RequestOutcomeUnknown("outcome unknown", request_id="r1")
    service._unknown_lock = threading.Lock()
    service._submit_single = lambda request: pytest.fail("unknown request must not be replayed")

    with pytest.raises(RequestOutcomeUnknown, match="outcome unknown"):
        service.submit("request")


def test_rf3_service_shutdown_drains_pool_and_reports_cleanup_errors(tmp_path):
    import threading
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService

    service = object.__new__(RF3RunnerService)
    service._pool_cleanup_errors = [RuntimeError("slot close failed")]
    service._proc = None
    service._lock = threading.Lock()
    service._cleanup_pending = False

    class _Pool:
        closed = False

        def close(self, *, wait):
            assert wait is True
            self.closed = True

    pool = _Pool()
    service._pool = pool

    with pytest.raises(RuntimeError, match="RF3 runner cleanup failed.*slot close failed"):
        service.shutdown()
    assert pool.closed is True


def test_rf3_service_rejects_inprocess_multislot(monkeypatch):
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService

    monkeypatch.delenv("ROSETTAFOLD3_OPT", raising=False)
    with pytest.raises(ValueError, match="in-process execution requires workers_per_gpu=1"):
        RF3RunnerService({"workers_per_gpu": 2})


def test_rf3_copy_file_and_wait_blocks_on_future(monkeypatch, tmp_path):
    import astrolabe.evaluators.rf3 as rf3

    target = tmp_path / "model.cif"

    class _Future:
        called = False

        def result(self):
            self.called = True
            target.write_text("copied", encoding="utf-8")

    future = _Future()

    class _Writer:
        def copy_file(self, source, destination):
            assert destination == target
            return future

    monkeypatch.setattr(rf3, "get_default_writer", lambda: _Writer())
    rf3._copy_file_and_wait(tmp_path / "native.cif", target)
    assert future.called is True
    assert target.read_text(encoding="utf-8") == "copied"


def test_mol1_runner_dispatches_to_pool_when_enabled():
    from astrolabe.evaluators.wrappers.mol1 import Mol1Runner

    runner = object.__new__(Mol1Runner)
    runner._workers_per_gpu = 2
    captured = []

    class _Pool:
        def evaluate(self, request):
            captured.append(request)
            return Path("pooled")

    runner._get_pool = lambda: _Pool()
    runner._run_inference_single = lambda **kwargs: pytest.fail("serial path used")

    assert runner.run_inference(input_json=Path("in.json"), out_dir=Path("out")) == Path("pooled")
    assert captured == [(Path("in.json"), Path("out"))]


def test_opendde_runner_dispatches_to_pool_when_enabled():
    from astrolabe.evaluators.wrappers.opendde import OpenDDERunner

    runner = object.__new__(OpenDDERunner)
    runner._workers_per_gpu = 2
    captured = []

    class _Pool:
        def evaluate(self, request):
            captured.append(request)
            return Path("pooled")

    runner._get_pool = lambda: _Pool()
    runner._run_inference_single = lambda **kwargs: pytest.fail("serial path used")

    assert runner.run_inference(input_json=Path("in.json"), out_dir=Path("out")) == Path("pooled")
    assert captured == [(Path("in.json"), Path("out"))]


def test_esmfold2_runner_dispatches_to_pool_when_enabled():
    from astrolabe.evaluators.wrappers.esmfold2 import ESMFold2Runner

    runner = object.__new__(ESMFold2Runner)
    runner._workers_per_gpu = 2
    captured = []

    class _Pool:
        def evaluate(self, request):
            captured.append(request)
            return "pooled"

    runner._get_pool = lambda: _Pool()
    runner._run_single = lambda jobs, out_dir: pytest.fail("serial path used")

    jobs = [{"name": "job"}]
    assert runner.run(jobs, Path("out")) == "pooled"
    assert captured == [(jobs, Path("out"))]


def test_alphafold2_run_function_uses_multi_slot_map():
    from astrolabe.evaluators.alphafold2 import AlphaFold2Evaluator

    evaluator = object.__new__(AlphaFold2Evaluator)
    calls = []

    def fake_map(fn, items, **kwargs):
        calls.append(list(items))
        return [fn(item) for item in items]

    evaluator._map_concurrent = fake_map
    evaluator._predict_oligo = lambda name: f"predicted-{name}"

    assert evaluator.run_function({"a": object(), "b": object()}) == {
        "a": "predicted-a",
        "b": "predicted-b",
    }
    assert calls == [["a", "b"]]


def test_default_slot_is_sequential_for_wrappers(monkeypatch):
    from astrolabe.evaluators.wrappers.mol1 import Mol1Runner

    monkeypatch.delenv("ASTROLABE_WORKERS_PER_GPU", raising=False)
    runner = object.__new__(Mol1Runner)
    runner._workers_per_gpu = 1
    runner._get_pool = lambda: pytest.fail("pool must stay lazy at the default")
    runner._run_inference_single = lambda **kwargs: Path("serial")

    assert runner.run_inference(input_json=Path("in.json"), out_dir=Path("out")) == Path("serial")


def test_protenix_prepared_prediction_uses_staged_entry_point():
    from astrolabe.evaluators.protenix import ProtenixEvaluator

    evaluator = object.__new__(ProtenixEvaluator)
    configs = SimpleNamespace(seed=7)
    captured = {}

    class _Runner:
        def __init__(self, configs):
            self.configs = configs

        def predict_with_configs(self, new_configs, data, **kwargs):
            captured["configs"] = new_configs
            captured["data"] = data
            captured.update(kwargs)
            return {"ok": True}

        def predict_and_dump(self, *args, **kwargs):
            raise AssertionError("legacy predict_and_dump must not be used")

    evaluator.model_runner = _Runner(configs)
    item = {
        "oligo_name": "complex",
        "data": {"entity_poly_type": {"A": "polypeptide(L)"}},
        "atom_array": "atoms",
        "dataset_name": "step_001",
        "configs": "request-configs",
        "atom_to_residue": "atom-map",
        "sample_axes": {"sample": [0]},
    }
    prediction = evaluator._predict_prepared(item)

    assert prediction == {"ok": True}
    assert captured["configs"] == "request-configs"
    assert captured["pdb_id"] == "complex"
    assert captured["atom_to_residue"] == "atom-map"
    assert captured["_astrolabe_sample_axes"] == {"sample": [0]}

    evaluator.model_runner = SimpleNamespace(configs=configs)
    with pytest.raises(TypeError, match="predict_with_configs"):
        evaluator._predict_prepared(item)


def test_protenix_runner_predict_with_configs_stages_native_inference(monkeypatch):
    from astrolabe.evaluators import protenix as protenix_module
    from astrolabe.evaluators import protenix_stages, runtime_stages

    sentinel = object()
    captured = {}

    class _Kernel:
        def __init__(self, settings, loader, *, torch_device=None, lifecycle=None, **kwargs):
            captured["settings"] = settings
            captured["loader"] = loader
            captured["torch_device"] = torch_device
            captured["lifecycle"] = lifecycle

        def __call__(self, payload):
            captured["payload"] = payload
            return {}

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(runtime_stages, "DirectKernel", _Kernel)
    monkeypatch.setattr(protenix_stages, "evaluator_stages", lambda runner: sentinel)

    runner = object.__new__(protenix_module.ProtenixRunner)
    runner.configs = SimpleNamespace(dtype="fp32", seed=9)
    runner.device = "cpu"
    runner.model = SimpleNamespace(configs=None)
    request_configs = SimpleNamespace(dtype="fp16", seed=9)
    data = {
        "input_feature_dict": {"atom_to_token_idx": "derived-atom-map"},
        "entity_poly_type": {"A": "polypeptide(L)"},
    }
    prediction = runner.predict_with_configs(
        request_configs, data,
        atom_array="atoms", dataset_name="step_001", pdb_id="complex", seed=9,
        entity_poly_type=data["entity_poly_type"],
        atom_to_residue=None, _astrolabe_sample_axes={"sample": [0]},
    )

    assert prediction == {
        "atom_to_residue": "derived-atom-map",
        "_astrolabe_sample_axes": {"sample": [0]},
    }
    assert captured["settings"] == {}
    assert captured["torch_device"] == "cpu"
    assert captured["loader"](None)[0] is sentinel
    assert captured["payload"]["configs"] is request_configs
    assert captured["payload"]["data"] is data
    assert not hasattr(protenix_module.ProtenixRunner, "predict_and_dump")

    runner.close()
    assert captured["closed"] is True


def test_mol1_native_client_is_single_owner(monkeypatch, tmp_path):
    import astrolabe.runtime.model_daemon as model_daemon
    import astrolabe.runtime.model_execution as model_execution
    import astrolabe.evaluators.wrappers.mol1 as mol1_module

    checkpoint = tmp_path / "mol-1-base.pt"
    checkpoint.write_text("weights", encoding="utf-8")
    (tmp_path / "repo").mkdir()
    (tmp_path / "root").mkdir()
    captured = {}

    class _Client:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(model_execution, "NativeModelClient", _Client)
    monkeypatch.setattr(model_daemon, "_content_identity", lambda path: "identity")
    monkeypatch.setattr(mol1_module, "checkpoint_paths", lambda settings: {"mol-1-base": checkpoint})
    monkeypatch.setattr(mol1_module, "local_assets", lambda settings: ([], {}))
    monkeypatch.setattr(mol1_module, "selected_model", lambda *args, **kwargs: "mol-1-base")

    runner = mol1_module.Mol1Runner({
        "repo_path": str(tmp_path / "repo"),
        "mol_root_dir": str(tmp_path / "root"),
        "python_bin": "python",
        "model_name": "mol-1-base",
    })
    runner.prepare_shared_model()

    assert captured["args"][:2] == (
        "mol1", "astrolabe.evaluators.wrappers.mol1_daemon:create_handler",
    )
    assert captured["kwargs"]["workers_per_gpu"] == 1


def test_opendde_native_client_is_single_owner(monkeypatch, tmp_path):
    import astrolabe.runtime.model_execution as model_execution
    import astrolabe.evaluators.wrappers.opendde as opendde_module

    captured = {}

    class _Client:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(model_execution, "NativeModelClient", _Client)
    runner = opendde_module.OpenDDERunner(python_bin="python", repo_path=tmp_path / "repo")
    runner._uses_served_runner = lambda: False

    runner.prepare_shared_model()

    assert captured["kwargs"]["workers_per_gpu"] == 1
    assert captured["kwargs"]["backend"] == "opendde"


def test_esmfold2_native_client_is_single_owner(monkeypatch):
    import astrolabe.runtime.model_execution as model_execution
    import astrolabe.evaluators.wrappers.esmfold2 as esmfold2_module

    captured = {}

    class _Client:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(model_execution, "NativeModelClient", _Client)
    runner = object.__new__(esmfold2_module.ESMFold2Runner)
    runner._daemon = None
    runner._daemon_settings = None
    runner._cleanup_pending = False
    runner._pool = None
    runner._pool_lock = threading.Lock()
    runner.timeout_seconds = None
    runner._daemon_spec = lambda identity: SimpleNamespace(
        backend="esmfold2", factory="factory", settings={}, python_bin="python",
        cwd=".", env={},
    )

    runner._ensure_daemon({"model": "esmfold2"})

    assert captured["kwargs"]["workers_per_gpu"] == 1
    assert runner._daemon_settings == {"model": "esmfold2"}


def test_esmfold2_run_function_publishes_only_verified_request_artifacts(tmp_path):
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator
    from astrolabe.evaluators.wrappers.esmfold2 import _request_payload_identity

    raw_dir = tmp_path / "raw"
    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator.raw_model_results_dir = raw_dir
    payload = {"jobs": [{"name": "first"}]}

    class _Runner:
        def run(self, jobs, out_dir):
            work_dir = out_dir / "request-test"
            work_dir.mkdir()
            (work_dir / "esmfold2_input.json").write_text(json.dumps(payload), encoding="utf-8")
            (work_dir / "esmfold2_output.json").write_text("{\"ok\": true}", encoding="utf-8")
            (work_dir / "esmfold2.stdout.log").write_text("stdout", encoding="utf-8")
            (work_dir / "esmfold2.stderr.log").write_text("stderr", encoding="utf-8")
            return {
                "jobs": [{"name": "first"}],
                "_astrolabe_request": {
                    "work_dir": str(work_dir),
                    "payload_identity": _request_payload_identity(payload),
                    "model_identity": {},
                    "job_names": ["first"],
                },
            }

    evaluator.runner = _Runner()
    result = evaluator.run_function([{"name": "first"}])

    assert result["jobs"][0]["name"] == "first"
    assert json.loads((raw_dir / "esmfold2_input.json").read_text()) == payload
    assert (raw_dir / "esmfold2_output.json").read_text() == "{\"ok\": true}"
    assert (raw_dir / "esmfold2.stdout.log").read_text() == "stdout"
    assert (raw_dir / "esmfold2.stderr.log").read_text() == "stderr"


def test_esmfold2_run_function_rejects_mismatched_payload_before_publish(tmp_path):
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    raw_dir = tmp_path / "raw"
    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator.raw_model_results_dir = raw_dir

    class _Runner:
        def run(self, jobs, out_dir):
            work_dir = out_dir / "request-test"
            work_dir.mkdir()
            (work_dir / "esmfold2_input.json").write_text(
                json.dumps({"jobs": [{"name": "other"}]}), encoding="utf-8",
            )
            return {
                "jobs": [{"name": "first"}],
                "_astrolabe_request": {
                    "work_dir": str(work_dir),
                    "payload_identity": "not-the-payload",
                    "model_identity": {},
                    "job_names": ["first"],
                },
            }

    evaluator.runner = _Runner()
    with pytest.raises(ValueError, match="payload identity"):
        evaluator.run_function([{"name": "first"}])
    assert not (raw_dir / "esmfold2_input.json").exists()


def test_esmfold_preparation_cache_preserves_order_and_returns_copies(monkeypatch):
    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    evaluator = object.__new__(ESMFoldEvaluator)
    evaluator._preparation_cache = PreparationCache()
    inputs = {
        "second": Input(name="second", chains=[_protein_chain("A", "ACDE")], rng_seeds=(1,)),
        "first": Input(name="first", chains=[_protein_chain("B", "FGHI")], rng_seeds=(2,)),
    }

    first = evaluator.prepare_input(inputs, {}, core=True)
    assert list(first) == ["second", "first"]
    first["second"] = "mutated"

    second = evaluator.prepare_input(inputs, {}, core=True)
    assert list(second) == ["second", "first"]
    assert second["second"] == "ACDE"
    assert evaluator._preparation_cache.stats()["hits"] == 1

    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    hits = evaluator._preparation_cache.stats()["hits"]
    evaluator.prepare_input(inputs, {}, core=True)
    evaluator.prepare_input(inputs, {}, core=True)
    assert evaluator._preparation_cache.stats()["hits"] == hits


def test_esmfold2_preparation_cache_preserves_order_and_returns_copies(monkeypatch):
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    evaluator = object.__new__(ESMFold2Evaluator)
    evaluator._model_name = "esmfold2"
    evaluator._preparation_cache = PreparationCache()
    inputs = {
        "second": Input(name="second", chains=[_protein_chain("B", "ACDE")], rng_seeds=(1,)),
        "first": Input(name="first", chains=[_protein_chain("A", "FGHI")], rng_seeds=(2,)),
    }

    first = evaluator.prepare_input(inputs, {}, core=True)
    assert [job["name"] for job in first] == ["second", "first"]
    first[0]["chains"][0]["sequence"] = "HACK"

    second = evaluator.prepare_input(inputs, {}, core=True)
    assert [job["name"] for job in second] == ["second", "first"]
    assert second[0]["chains"][0]["sequence"] == "ACDE"
    assert evaluator._preparation_cache.stats()["hits"] == 1

    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    hits = evaluator._preparation_cache.stats()["hits"]
    evaluator.prepare_input(inputs, {}, core=True)
    assert evaluator._preparation_cache.stats()["hits"] == hits


def test_esmfold2_runner_isolates_each_request_work_dir(monkeypatch, tmp_path):
    from astrolabe.evaluators.wrappers import esmfold2 as esmfold2_module

    monkeypatch.setattr(esmfold2_module, "_validate_scientific_knobs", lambda payload: None)
    monkeypatch.setattr(esmfold2_module, "_validate_jobs", lambda payload: None)
    monkeypatch.setattr(esmfold2_module, "_model_identity", lambda payload: {"id": 1})

    runner = object.__new__(esmfold2_module.ESMFold2Runner)
    runner._workers_per_gpu = 1
    runner.execution_mode = "daemon"
    runner._payload = lambda jobs, work_dir: {
        "jobs": jobs, "output_dir": str(work_dir),
    }

    def _run_daemon(payload, identity, output_json, stdout_log, stderr_log):
        stdout_log.write_text("stdout", encoding="utf-8")
        stderr_log.write_text("stderr", encoding="utf-8")
        return {"jobs": [{"name": job["name"]} for job in payload["jobs"]]}

    runner._run_daemon = _run_daemon
    output_dir = tmp_path / "out"

    first = runner._run_single([{"name": "first"}], output_dir)
    second = runner._run_single([{"name": "second"}], output_dir)

    first_dir = Path(first["_astrolabe_request"]["work_dir"])
    second_dir = Path(second["_astrolabe_request"]["work_dir"])
    assert first_dir != second_dir
    assert first_dir.parent == output_dir.resolve()
    assert second_dir.parent == output_dir.resolve()
    assert first_dir.name.startswith("request-") and second_dir.name.startswith("request-")
    assert json.loads((first_dir / "esmfold2_input.json").read_text())["jobs"] == [{"name": "first"}]
    assert json.loads((second_dir / "esmfold2_input.json").read_text())["jobs"] == [{"name": "second"}]
    assert first["_astrolabe_request"]["payload_identity"] != second["_astrolabe_request"]["payload_identity"]

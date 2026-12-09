"""Wave-2b wiring tests: AF3, Protenix, Boltz and Chai1 use the shared
profiling, async-I/O, preparation-reuse, parallel-post-processing and
single-GPU multi-slot primitives on their real execution paths.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from astrolabe.evaluators import async_io


@pytest.fixture(autouse=True)
def _reset_default_writer():
    async_io.reset_default_writer()
    yield
    async_io.reset_default_writer()


class _SpyWriter(async_io.AsyncArtifactWriter):
    """Real bounded writer that counts the public offload surface."""

    def __init__(self, **kwargs):
        super().__init__(enabled=True, **kwargs)
        self.calls = {"write_text": 0, "write_bytes": 0, "copy_file": 0, "submit": 0}
        self.waits = 0

    def write_text(self, *args, **kwargs):
        self.calls["write_text"] += 1
        return super().write_text(*args, **kwargs)

    def write_bytes(self, *args, **kwargs):
        self.calls["write_bytes"] += 1
        return super().write_bytes(*args, **kwargs)

    def copy_file(self, *args, **kwargs):
        self.calls["copy_file"] += 1
        return super().copy_file(*args, **kwargs)

    def submit(self, *args, **kwargs):
        self.calls["submit"] += 1
        return super().submit(*args, **kwargs)

    def wait(self, path):
        self.waits += 1
        return super().wait(path)

    def wait_all(self, paths):
        paths = list(paths)
        self.waits += len(paths)
        return super().wait_all(paths)


def _install_writer(monkeypatch, module, writer):
    """Route an evaluator's writer and path synchronization to one spy writer."""
    monkeypatch.setattr(module, "get_default_writer", lambda: writer)
    if hasattr(module, "wait_for_path"):
        monkeypatch.setattr(module, "wait_for_path", writer.wait)
    return writer


def _stage_rows(rec):
    return [(row["component"], row["stage"], row.get("alias")) for row in rec.events]


def _fake_runtime_context(out_dir: Path, step: int = 0):
    return SimpleNamespace(
        current_run_state=SimpleNamespace(step=step, num_tokens={}),
        runtime_resources=SimpleNamespace(out_dir=Path(out_dir)),
        design_state=SimpleNamespace(protomers={}),
        components=SimpleNamespace(pre_eval_hooks=None),
        initializer_state=SimpleNamespace(reference_selection=None),
    )


def _patch_runtime_context(monkeypatch, module, ctx):
    monkeypatch.setattr(module, "resolve_runtime_context", lambda runtime_context=None, _ctx=ctx: _ctx)


def _protein_chain(chain_id: str = "A", sequence: str = "ACDE", msa: str | None = None):
    from astrolabe.core.folding_input import ProteinChain

    return ProteinChain(
        id=chain_id,
        sequence=sequence,
        ptms=(),
        unpaired_msa=msa,
    )


def _core_input(chains, name="A", seeds=(1,)):
    from astrolabe.core.folding_input import Input

    return Input(name=name, chains=tuple(chains), rng_seeds=tuple(seeds))


# ---------------------------------------------------------------------------
# 1. Layered profiling: every evaluator emits prepare/queue_wait/infer/write_io/postprocess
# ---------------------------------------------------------------------------


def test_alphafold3_evaluate_emits_all_layered_stages(monkeypatch, tmp_path):
    from astrolabe.evaluators import alphafold3 as af3_mod
    from astrolabe.profiling.stages import StageRecorder

    _patch_runtime_context(monkeypatch, af3_mod, _fake_runtime_context(tmp_path))
    evaluator = af3_mod.AlphaFold3Evaluator(object(), tmp_path, af3_conf=None)
    calls = {"prepare": 0, "run": 0, "output": 0}

    def prepare(inputs, runtime_config=None):
        calls["prepare"] += 1
        return inputs

    def run(prepared):
        calls["run"] += 1
        return {"A": object()}

    def output(outputs, inputs, runtime_config, **kwargs):
        calls["output"] += 1
        return object()

    monkeypatch.setattr(evaluator, "prepare_input", prepare)
    monkeypatch.setattr(evaluator, "run_function", run)
    monkeypatch.setattr(evaluator, "prepare_output", output)

    with StageRecorder() as rec:
        evaluator._evaluate_af3({"A": object()}, {}, include_predictions=False)

    rows = _stage_rows(rec)
    stages = {(component, stage) for component, stage, _ in rows}
    assert ("evaluator", "queue_wait") in stages
    assert ("evaluator", "prepare") in stages
    assert ("evaluator", "infer") in stages
    assert ("evaluator", "postprocess") in stages
    assert all(alias == "alphafold3" for _, _, alias in rows if alias)
    assert calls == {"prepare": 1, "run": 1, "output": 1}


def test_boltz_prepare_and_infer_emit_stages(monkeypatch, tmp_path):
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.evaluators.wrappers import boltz as boltz_wrapper
    from astrolabe.profiling.stages import StageRecorder

    cfg = _fake_runtime_context(tmp_path)
    _patch_runtime_context(monkeypatch, boltz_mod, cfg)
    _patch_runtime_context(monkeypatch, boltz_wrapper, cfg)

    class Runner:
        config = {"workers_per_gpu": 1}

        def __init__(self):
            self.yaml_paths = []

        def featurize_data(self, path, out_dir):
            assert Path(path).is_file()
            self.yaml_paths.append(Path(path))
            return []

        def run_inference(self, data, out_dir):
            return None

    runner = Runner()
    evaluator = boltz_mod.BoltzEvaluator(runner, tmp_path)
    inputs = {"A": _core_input([_protein_chain(msa=">q\nACDE\n")])}

    with StageRecorder() as rec:
        evaluator.prepare_input(inputs, {"chain2proto": {}})
        evaluator.run_function({"A": {"data": [], "out_dir": tmp_path / "run", "core": False}})

    stages = {(component, stage) for component, stage, _ in _stage_rows(rec)}
    assert ("evaluator", "prepare") in stages
    assert ("evaluator", "write_io") in stages
    assert ("evaluator", "queue_wait") in stages
    assert ("evaluator", "infer") in stages
    assert runner.yaml_paths and runner.yaml_paths[0].is_file()


def test_chai1_prepare_and_infer_emit_stages(monkeypatch, tmp_path):
    from astrolabe.evaluators import chai1 as chai_mod
    from astrolabe.profiling.stages import StageRecorder

    _patch_runtime_context(monkeypatch, chai_mod, _fake_runtime_context(tmp_path))

    class Runner:
        supports_constraints = True

        def __init__(self):
            self.calls = 0

        def run_inference(self, **kwargs):
            self.calls += 1
            return SimpleNamespace()

    runner = Runner()
    evaluator = chai_mod.Chai1Evaluator({}, tmp_path, model_runner=runner)
    inputs = {"A": _core_input([_protein_chain()])}

    with StageRecorder() as rec:
        prepared = evaluator.prepare_input(inputs, {}, core=False)
        evaluator.run_function(prepared, core=False)

    stages = {(component, stage) for component, stage, _ in _stage_rows(rec)}
    assert ("evaluator", "prepare") in stages
    assert ("evaluator", "write_io") in stages
    assert ("evaluator", "queue_wait") in stages
    assert ("evaluator", "infer") in stages
    assert runner.calls == 1


def test_protenix_prepare_and_infer_emit_stages(monkeypatch, tmp_path):
    import torch

    from astrolabe.evaluators import protenix as pt_mod
    from astrolabe.evaluators.contract import Axis, Metric, SamplePrediction, SampleKey, StatePrediction
    from astrolabe.profiling.stages import StageRecorder

    _patch_runtime_context(monkeypatch, pt_mod, _fake_runtime_context(tmp_path))

    class Configs:
        seed = 7
        workers_per_gpu = 1
        use_template = False
        use_msa = False
        msa_pair_as_unpair = True
        use_rna_msa = False
        dtype = "fp32"
        dump_dir = str(tmp_path)

    class Runner:
        configs = Configs()
        device = "cpu"

        def predict_with_configs(self, configs, data, **kwargs):
            self.configs = configs
            return {"full_data": [], "summary_confidence": [], "atom_to_residue": None}

        def update_model_configs(self, configs):
            self.configs = configs

    class Evaluator(pt_mod.ProtenixEvaluator):
        @staticmethod
        def _reference_soft_select_enabled():
            return False

    evaluator = Evaluator(Runner(), use_constraints=False)
    monkeypatch.setattr(
        pt_mod, "from_af3_to_protenix",
        lambda *args, **kwargs: {"sequences": []},
    )
    monkeypatch.setattr(
        pt_mod, "protenix_from_dict_to_feature",
        lambda *args, **kwargs: (
            {"input_feature_dict": {"atom_to_token_idx": torch.tensor([0, 0])},
             "N_token": torch.tensor([2]), "entity_poly_type": {}},
            None,
            {"crop": 0.0, "featurizer": 0.0, "added_feature": 0.0},
        ),
    )
    monkeypatch.setattr(pt_mod, "update_inference_configs", lambda configs, n: SimpleNamespace(seed=7, dump_dir=str(tmp_path)))
    monkeypatch.setattr(pt_mod, "ProtenixSampleAxes", SimpleNamespace(from_features=lambda *a: None))

    prepared = {"A": ({"input_feature_dict": {"atom_to_token_idx": torch.tensor([0, 0])},
                       "N_token": torch.tensor([2]), "entity_poly_type": {}}, None, None)}
    with StageRecorder() as rec:
        evaluator.prepare_input({"A": _core_input([_protein_chain()])}, {})
        evaluator._run_predictions(prepared)

    stages = {(component, stage) for component, stage, _ in _stage_rows(rec)}
    assert ("evaluator", "prepare") in stages
    assert ("evaluator", "queue_wait") in stages
    assert ("evaluator", "infer") in stages


def test_all_evaluators_enter_deep_profile_scope(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from astrolabe.evaluators import alphafold3 as af3_mod
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.evaluators import chai1 as chai_mod
    from astrolabe.evaluators import protenix as pt_mod

    labels = []

    @contextmanager
    def fake_deep(label, **kwargs):
        labels.append(label)
        yield None

    for module in (af3_mod, boltz_mod, chai_mod, pt_mod):
        monkeypatch.setattr(module, "deep_profile_scope", fake_deep)

    # AF3
    _patch_runtime_context(monkeypatch, af3_mod, _fake_runtime_context(tmp_path))
    af3 = af3_mod.AlphaFold3Evaluator(object(), tmp_path, af3_conf=None)
    monkeypatch.setattr(af3, "prepare_input", lambda inputs, cfg=None: inputs)
    monkeypatch.setattr(af3, "run_function", lambda prepared: {})
    monkeypatch.setattr(af3, "prepare_output", lambda *a, **k: object())
    af3._evaluate_af3({"A": object()}, {}, include_predictions=False)

    # Boltz
    _patch_runtime_context(monkeypatch, boltz_mod, _fake_runtime_context(tmp_path))

    class BoltzRunner:
        config = {"workers_per_gpu": 1}

        def run_inference(self, data, out_dir):
            return None

    boltz = boltz_mod.BoltzEvaluator(BoltzRunner(), tmp_path)
    boltz.run_function({"A": {"data": [], "out_dir": tmp_path, "core": False}})

    # Chai1
    _patch_runtime_context(monkeypatch, chai_mod, _fake_runtime_context(tmp_path))

    class ChaiRunner:
        supports_constraints = True

        def run_inference(self, **kwargs):
            return SimpleNamespace()

    chai = chai_mod.Chai1Evaluator({}, tmp_path, model_runner=ChaiRunner())
    chai.run_function({}, core=False)

    # Protenix
    class Configs:
        seed = 1
        workers_per_gpu = 1
        dump_dir = str(tmp_path)

    class PtRunner:
        configs = Configs()
        device = "cpu"

    pt = pt_mod.ProtenixEvaluator(PtRunner(), use_constraints=False)
    monkeypatch.setattr(pt, "_run_predictions", lambda input_feat: {})
    pt.run_function({})

    assert labels == ["evaluator.infer"] * 4


# ---------------------------------------------------------------------------
# 2. Async disk-write offload with wait_for_path safety
# ---------------------------------------------------------------------------


def test_async_io_disabled_falls_back_to_synchronous_writes(monkeypatch, tmp_path):
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.evaluators.wrappers import boltz as boltz_wrapper

    cfg = _fake_runtime_context(tmp_path)
    _patch_runtime_context(monkeypatch, boltz_mod, cfg)
    _patch_runtime_context(monkeypatch, boltz_wrapper, cfg)
    monkeypatch.setenv("ASTROLABE_ASYNC_IO", "0")
    async_io.reset_default_writer()

    class Runner:
        config = {"workers_per_gpu": 1}

        def featurize_data(self, path, out_dir):
            # Synchronous fallback guarantees the YAML already exists.
            assert Path(path).is_file()
            return []

    evaluator = boltz_mod.BoltzEvaluator(Runner(), tmp_path)
    inputs = {"A": _core_input([_protein_chain(msa=">q\nACDE\n")])}
    evaluator.prepare_input(inputs, {"chain2proto": {}})
    yaml_path = tmp_path / "sequences" / "step_000_A_input.yaml"
    assert yaml_path.is_file()
    assert async_io.get_default_writer().stats()["sync_executed"] >= 1


def test_boltz_async_writer_and_preparation_reuse(monkeypatch, tmp_path):
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.evaluators.wrappers import boltz as boltz_wrapper

    cfg = _fake_runtime_context(tmp_path)
    _patch_runtime_context(monkeypatch, boltz_mod, cfg)
    _patch_runtime_context(monkeypatch, boltz_wrapper, cfg)

    writer = _SpyWriter()
    _install_writer(monkeypatch, boltz_mod, writer)

    class Runner:
        config = {"workers_per_gpu": 1}

        def featurize_data(self, path, out_dir):
            assert Path(path).is_file()  # wait_for_path protected the YAML read
            return []

    runner = Runner()
    evaluator = boltz_mod.BoltzEvaluator(runner, tmp_path)
    msa = ">query\nACDE\n>hit\nACDE\n"
    inputs = {"A": _core_input([_protein_chain(sequence="ACDE", msa=msa)])}
    evaluator.prepare_input(inputs, {"chain2proto": {}})
    assert writer.calls["write_text"] >= 1
    assert writer.waits >= 1

    # Re-running the same step verifies/stages identical writable bytes without
    # rewriting them (the MSA destination is shared by chain, not request).
    artifact_hits = evaluator.preparation_cache_stats()["artifacts"]["hits"]
    evaluator.prepare_input(inputs, {"chain2proto": {}})
    assert evaluator.preparation_cache_stats()["artifacts"]["hits"] > artifact_hits

    # A same-length mutation with the same MSA text still stages fresh bytes.
    mutated = {"A": _core_input([_protein_chain(sequence="ACDF", msa=msa)])}
    evaluator.prepare_input(mutated, {"chain2proto": {}})
    assert evaluator._prep_topology is not None

    # A chain length change invalidates every staged input strictly.
    changed = {"A": _core_input([_protein_chain(sequence="ACDEF", msa=msa)])}
    evaluator.prepare_input(changed, {"chain2proto": {}})
    reset = evaluator.preparation_cache_stats()["preparation"]
    assert reset["entries"] <= 1
    assert evaluator._prep_topology is not None


def test_chai1_async_writes_and_static_prep_reuse(monkeypatch, tmp_path):
    from astrolabe.evaluators import chai1 as chai_mod

    _patch_runtime_context(monkeypatch, chai_mod, _fake_runtime_context(tmp_path))
    writer = _SpyWriter()
    _install_writer(monkeypatch, chai_mod, writer)

    class Runner:
        supports_constraints = True

        def run_inference(self, **kwargs):
            return SimpleNamespace()

    evaluator = chai_mod.Chai1Evaluator({"use_msa_server": False}, tmp_path, model_runner=Runner())
    msa = ">query\nACDE\n>hit\nACDE\n"
    chains = [_protein_chain("A", "ACDE", msa), _protein_chain("B", "FFFF", msa)]
    evaluator.prepare_input({"AB": _core_input(chains, name="AB")}, {})
    assert writer.calls["write_text"] >= 1
    prep_before = evaluator.preparation_cache_stats()["preparation"]

    # Mutate chain A (same length); chain B's MSA staging must still hit.
    mutated = [
        _protein_chain("A", "ACDF", msa),
        _protein_chain("B", "FFFF", msa),
    ]
    evaluator.prepare_input({"AB": _core_input(mutated, name="AB")}, {})
    prep_after = evaluator.preparation_cache_stats()["preparation"]
    assert prep_after["hits"] > prep_before["hits"]

    # Length/topology change clears the whole staged-input scope.
    longer = [_protein_chain("A", "ACDEF", msa), _protein_chain("B", "FFFF", msa)]
    evaluator.prepare_input({"AB": _core_input(longer, name="AB")}, {})
    # Two chains remain staged after the strict invalidation+rebuild.
    assert evaluator.preparation_cache_stats()["preparation"]["entries"] == 2


def test_af3_static_input_staging_and_async_report(monkeypatch, tmp_path):
    from astrolabe.evaluators import alphafold3 as af3_mod

    _patch_runtime_context(monkeypatch, af3_mod, _fake_runtime_context(tmp_path))
    writer = _SpyWriter()
    _install_writer(monkeypatch, af3_mod, writer)
    evaluator = af3_mod.AlphaFold3Evaluator(object(), tmp_path, af3_conf=None)
    hook_cfg = {
        "dump_final_input_json": True,
        "final_input_json_dir": str(tmp_path / "final_input_json"),
    }
    reports = {"AB": [{"action": "semantic_state_validation", "ok": True}]}
    inputs = {
        "AB": _core_input(
            [_protein_chain("A", "ACDE"), _protein_chain("B", "FFFF")], name="AB",
        )
    }
    first = evaluator._dump_final_af3_input_jsons(inputs, hook_cfg, reports)
    path = first["AB"]["input_json"]
    assert path.is_file() and first["AB"]["hook_report"].is_file()
    assert writer.calls["write_text"] >= 1

    evaluator._dump_final_af3_input_jsons(inputs, hook_cfg, reports)
    stats = evaluator.preparation_cache_stats()
    assert stats["artifacts"]["hits"] >= 1

    # The replay payload is the already-serialized native payload, including
    # RNA/DNA modifications that a per-chain reconstruction previously dropped.
    from astrolabe.pre_eval_hooks.af3_antibody_msa_cache import af3_input_to_json_payload

    expected = af3_input_to_json_payload(inputs["AB"], name="step_000_AB")
    assert evaluator._af3_input_json_payload(
        inputs["AB"], name="step_000_AB",
    )["sequences"] == expected["sequences"]

    mutated = {
        "AB": _core_input(
            [_protein_chain("A", "ACDF"), _protein_chain("B", "FFFF")], name="AB",
        )
    }
    evaluator._dump_final_af3_input_jsons(mutated, hook_cfg, reports)
    assert path.read_text(encoding="utf-8").find("ACDF") >= 0


def test_af3_replay_payload_tracks_rna_modifications(tmp_path):
    from astrolabe.core.folding_input import Input, RnaChain
    from astrolabe.evaluators import alphafold3 as af3_mod

    evaluator = af3_mod.AlphaFold3Evaluator(object(), tmp_path, af3_conf=None)
    chain = RnaChain(id="B", sequence="ACGU", modifications=(("2MG", 1),))
    modified = Input(
        name="AB", chains=[_protein_chain("A", "ACDE"), chain], rng_seeds=(1,),
    )
    changed = Input(
        name="AB",
        chains=[_protein_chain("A", "ACDE"), RnaChain(id="B", sequence="ACGU", modifications=())],
        rng_seeds=(1,),
    )

    first = evaluator._af3_input_json_payload(modified, name="AB")
    second = evaluator._af3_input_json_payload(changed, name="AB")
    assert first["sequences"][1]["rna"]["modifications"] == [
        {"modificationType": "2MG", "basePosition": 1},
    ]
    # A persistence cache keyed without modifications used to replay this row.
    assert "modifications" not in second["sequences"][1]["rna"]


def test_af3_slot_zero_dispatches_to_base_handler_not_pool():
    from astrolabe.evaluators.af3_service import _slot_zero_worker

    calls: list[str] = []

    def base_handler(request):
        calls.append(request)
        return "base"

    slot = _slot_zero_worker(base_handler)
    assert slot("A") == "base"
    assert calls == ["A"]
    slot.close()


def test_af3_pooled_handler_requires_request_local_rng():
    from astrolabe.evaluators.af3_service import pooled_service_handler

    def handler(request):
        return request

    with pytest.raises(ValueError, match="request_local_rng=True"):
        pooled_service_handler(handler, workers_per_gpu=2, worker_factory=lambda *_: handler)

    handler.request_local_rng = True
    assert pooled_service_handler(handler, workers_per_gpu=1, worker_factory=None) is handler


def test_af3_prepare_output_parallel_scores_and_async_cif(monkeypatch, tmp_path):
    from astrolabe.core.protomer_config_parser import ProtomerTypes
    from astrolabe.evaluators import alphafold3 as af3_mod

    _patch_runtime_context(monkeypatch, af3_mod, _fake_runtime_context(tmp_path))
    writer = _SpyWriter()
    _install_writer(monkeypatch, af3_mod, writer)
    evaluator = af3_mod.AlphaFold3Evaluator(object(), tmp_path, af3_conf=None)
    evaluator._request_context = SimpleNamespace(
        step=0, out_dir=tmp_path, num_tokens={"A": 4},
        protomers={"A": SimpleNamespace(type=ProtomerTypes.PROTEIN)},
        pre_eval_hooks=None, reference_selection=None,
    )

    written = {}

    def fake_write_outputs(*, all_inference_results, output_dir, job_name, **kwargs):
        path = Path(output_dir) / f"{job_name}_model.cif"
        _write_minimal_cif(path)
        written["path"] = path
        return SimpleNamespace(selected=(1, 0), samples={})

    scores_payload = {
        "per_str_scores": {
            "ptm": [0.6], "iptm": [0.5], "predicted_distance_error": [np.zeros((1, 1))],
        },
        "inter_o_cross_scores": {"pae_xchain": [np.zeros((1, 1))]},
        "chain_pair_scores": {"chain_ptm": [np.array([0.6])]},
        "per_res_scores": {
            "per_res_plddt": [np.array([10.0, 20.0, 30.0, 40.0])],
            "per_chain_plddt": [{"A": np.array([10.0, 20.0, 30.0, 40.0])}],
        },
    }
    parallel_calls = []
    real_parallel = af3_mod.parallel_map_ordered

    def spy_parallel(fn, items, **kwargs):
        parallel_calls.append(list(items))
        return real_parallel(fn, items, **kwargs)

    monkeypatch.setattr(af3_mod, "write_outputs", fake_write_outputs)
    monkeypatch.setattr(af3_mod, "get_af3_scores", lambda results: scores_payload)
    monkeypatch.setattr(af3_mod, "parallel_map_ordered", spy_parallel)
    monkeypatch.setattr(af3_mod, "project_structure", lambda *args, **kwargs: None)

    inputs = {"A": _core_input([_protein_chain("A", "ACDE")])}
    scores = evaluator.prepare_output({"A": object()}, inputs, {})
    assert parallel_calls and parallel_calls[0] == ["A"]
    assert writer.calls["write_text"] >= 1 and writer.waits >= 1
    assert scores.artifacts.structures["A"].is_file()
    assert scores.plddt["A"][0].tolist() == [0.1, 0.2, 0.3, 0.4]


def test_af3_get_af3_scores_raises_lowest_index_error_first(monkeypatch):
    from astrolabe.evaluators.wrappers import alphafold3 as af3_wrapper

    seen = []

    def fake_sample(infer_rslt):
        seen.append(infer_rslt.index)
        if infer_rslt.index in (2, 4):
            raise ValueError(f"sample-{infer_rslt.index}")
        return {"per_str_scores": {"ptm": [float(infer_rslt.index)]}}

    monkeypatch.setattr(af3_wrapper, "_af3_sample_scores", fake_sample)
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "3")
    samples = [SimpleNamespace(index=index) for index in range(6)]
    results = [SimpleNamespace(inference_results=samples)]
    with pytest.raises(ValueError, match="sample-2"):
        af3_wrapper.get_af3_scores(results)
    assert sorted(seen) == list(range(6))


def test_protenix_static_input_staging_scope(tmp_path):
    from astrolabe.evaluators.preparation_cache import StaticFileArtifactCache
    from astrolabe.evaluators.wrappers import protenix as pt_wrapper

    cache = StaticFileArtifactCache()
    target = tmp_path / "protenix_msa" / "non_pairing.a3m"
    with pt_wrapper.protenix_static_artifact_scope(cache):
        pt_wrapper._write_text_atomic(target, ">q\nACDE\n")
        pt_wrapper._write_text_atomic(target, ">q\nACDE\n")
    assert target.read_text() == ">q\nACDE\n"
    assert cache.stats()["hits"] >= 1


# ---------------------------------------------------------------------------
# 3. Concurrent multi-sample post-processing with ordered determinism
# ---------------------------------------------------------------------------


def test_af3_get_af3_scores_parallel_ordered_and_speedup(monkeypatch):
    from astrolabe.evaluators.wrappers import alphafold3 as af3_wrapper

    threads = set()
    lock = threading.Lock()

    def slow_lis(_result):
        with lock:
            threads.add(threading.get_ident())
        time.sleep(0.04)
        return np.zeros((2, 2)), np.zeros((2, 2))

    monkeypatch.setattr(af3_wrapper, "get_LIS_scores", slow_lis)

    def sample(index):
        return SimpleNamespace(
            metadata={
                "ranking_score": float(index),
                "iptm_ichain": {"A": index},
                "iptm_xchain": [index],
            },
            predicted_structure=SimpleNamespace(
                chain_id=["A", "A"], res_auth_seq_id=[1, 2], atom_b_factor=[10.0, 20.0],
            ),
        )

    results = [SimpleNamespace(inference_results=[sample(i) for i in range(8)])]
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
    started = time.monotonic()
    parallel = af3_wrapper.get_af3_scores(results)
    parallel_elapsed = time.monotonic() - started

    # Rebuild metadata samples because scoring mutates each sample once.
    results_seq = [SimpleNamespace(inference_results=[sample(i) for i in range(8)])]
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "1")
    started = time.monotonic()
    sequential = af3_wrapper.get_af3_scores(results_seq)
    sequential_elapsed = time.monotonic() - started

    assert parallel_elapsed < sequential_elapsed * 0.85
    assert len(threads) > 1
    assert parallel["per_str_scores"]["ranking_score"] == [float(i) for i in range(8)]
    assert parallel["per_res_scores"]["per_res_plddt"] == sequential["per_res_scores"]["per_res_plddt"]


def test_chai1_core_samples_parallel_ordered(monkeypatch, tmp_path):
    from astrolabe.evaluators import chai1 as chai_mod

    root = tmp_path / "output"
    root.mkdir()
    paths = []
    for index in range(6):
        path = root / f"pred.model_idx_{index}.cif"
        path.write_text("data_x\n", encoding="utf-8")
        paths.append(path)

    rankings = [
        SimpleNamespace(
            ptm_scores=SimpleNamespace(
                per_chain_ptm=np.array([0.1 * i, 0.2 * i]),
                per_chain_pair_iptm=np.array([[1.0 * i, 0.0], [0.0, 1.0 * i]]),
                complex_ptm=0.5,
                interface_ptm=0.4,
            ),
            aggregate_score=float(i),
        )
        for i in range(6)
    ]
    candidates = SimpleNamespace(
        cif_paths=tuple(paths), ranking_data=tuple(rankings),
        plddt=tuple(np.full((3,), i, dtype=float) for i in range(6)),
        pae=tuple(np.zeros((3, 3)) for _ in range(6)),
        pde=tuple(np.zeros((3, 3)) for _ in range(6)),
    )
    threads = set()
    lock = threading.Lock()
    real_metric = chai_mod.Metric

    def metric(*args, **kwargs):
        with lock:
            threads.add(threading.get_ident())
        time.sleep(0.02)
        return real_metric(*args, **kwargs)

    monkeypatch.setattr(chai_mod, "Metric", metric)
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "3")
    samples = chai_mod._chai_core_samples(
        {"output_dir": str(root)}, candidates, seed=11,
    )
    assert [sample.key.native_id for sample in samples] == [
        f"pred.model_idx_{index}.cif" for index in range(6)
    ]
    assert len(threads) > 1
    assert [sample.key.seed for sample in samples] == [11] * 6


def test_boltz_prepare_output_parallel_and_async_cif(monkeypatch, tmp_path):
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.evaluators.wrappers import boltz as boltz_wrapper

    cfg = _fake_runtime_context(tmp_path)
    _patch_runtime_context(monkeypatch, boltz_mod, cfg)
    _patch_runtime_context(monkeypatch, boltz_wrapper, cfg)
    writer = _SpyWriter()
    _install_writer(monkeypatch, boltz_mod, writer)

    out_dir = tmp_path / "pred"
    model_dir = out_dir / "predictions" / "model"
    model_dir.mkdir(parents=True)
    best = model_dir / "conf_model_0.cif"
    _write_minimal_cif(best)
    for index in range(4):
        (model_dir / f"conf_model_{index}.json").write_text(
            json.dumps({
                "complex_plddt": float(index),
                "ptm": float(index) / 10,
                "iptm": float(index) / 20,
                "complex_pde": float(index) / 30,
                "pair_chains_iptm": {"A": {"A": float(index)}},
                "chains_ptm": {"A": float(index)},
            }),
            encoding="utf-8",
        )

    parallel_calls = []
    real_parallel = boltz_mod.parallel_map_ordered

    def spy_parallel(fn, items, **kwargs):
        parallel_calls.append(list(items))
        return real_parallel(fn, items, **kwargs)

    monkeypatch.setattr(boltz_mod, "parallel_map_ordered", spy_parallel)
    projected = []
    monkeypatch.setattr(boltz_mod, "project_structure", lambda *args, **kwargs: projected.append(args[0]))

    class Runner:
        config = {"workers_per_gpu": 1}

    evaluator = boltz_mod.BoltzEvaluator(Runner(), tmp_path)
    inputs = {"A": _core_input([_protein_chain("A", "ACDE")])}
    output = {"A": {"out_dir": out_dir}}
    scores = evaluator.prepare_output(output, inputs, {"chain2proto": {}, "chain2input_chain": {"A": {"A": "A"}}})
    assert parallel_calls and len(parallel_calls[0]) == 4
    assert scores.overall.metrics["plddt"]["A"] == [0.0, 1.0, 2.0, 3.0]
    assert writer.calls["write_text"] >= 1 and writer.waits >= 1
    assert scores.artifacts.structures["A"].is_file()
    assert projected


def test_protenix_prepare_output_parallel_candidates_and_async_copy(monkeypatch, tmp_path):
    import torch

    from astrolabe.evaluators import protenix as pt_mod

    _patch_runtime_context(monkeypatch, pt_mod, _fake_runtime_context(tmp_path))
    writer = _SpyWriter()
    _install_writer(monkeypatch, pt_mod, writer)

    dump = tmp_path / "dump"
    dataset = "step_000"
    oligo = "A"
    sample_files = []
    for index in range(3):
        path = dump / dataset / oligo / "seed_7" / "predictions" / f"{oligo}_seed_7_sample_{index}.cif"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_minimal_cif(), encoding="utf-8")
        sample_files.append(path)

    def full_data(index):
        return {
            "atom_plddt": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "token_pair_pae": torch.full((2, 2), float(index)),
            "token_pair_pde": torch.full((2, 2), float(index) + 0.5),
        }

    prediction = {
        "full_data": [full_data(i) for i in range(3)],
        "summary_confidence": [
            {"ptm": float(i), "iptm": float(i) / 2} for i in range(3)
        ],
        "atom_to_residue": torch.tensor([0, 0, 1, 1]),
    }

    class Configs:
        seed = 7
        dump_dir = str(dump)
        workers_per_gpu = 1

    class Runner:
        configs = Configs()
        device = "cpu"

    class Evaluator(pt_mod.ProtenixEvaluator):
        @staticmethod
        def _reference_soft_select_enabled():
            return True

    evaluator = Evaluator(Runner(), use_constraints=False)
    monkeypatch.setattr(pt_mod, "project_structure", lambda *args, **kwargs: None)
    calls = []
    real_parallel = pt_mod.parallel_map_ordered

    def spy_parallel(fn, items, **kwargs):
        calls.append(list(items))
        return real_parallel(fn, items, **kwargs)

    monkeypatch.setattr(pt_mod, "parallel_map_ordered", spy_parallel)
    inputs = {"A": _core_input([_protein_chain("A", "ACDE")])}
    scores = evaluator.prepare_output({oligo: prediction}, inputs, {})
    assert calls and calls[0] == [0, 1, 2]
    assert writer.calls["copy_file"] >= 1 and writer.waits >= 1
    assert scores.complex_paths["A"].is_file()
    assert scores.ptm["A"] == [0.0]
    assert [candidate.ptm["A"][0] for candidate in scores.candidate_scores] == [0.0, 1.0, 2.0]
    assert len(scores.candidate_scores) == 3


def _write_minimal_cif(path: Path) -> Path:
    """Write a parseable single-chain mmCIF with four CA residues."""
    from Bio.PDB import MMCIFIO, StructureBuilder

    builder = StructureBuilder.StructureBuilder()
    builder.init_structure("s")
    builder.init_model(0)
    builder.init_chain("A")
    builder.init_seg("A")
    for index in range(1, 5):
        builder.init_residue("ALA", " ", index, " ")
        builder.init_atom(
            "CA", (index * 3.8, 0.0, 0.0), 10.0 * index, 1.0,
            " ", " CA", element="C",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    io = MMCIFIO()
    io.set_structure(builder.get_structure())
    io.save(str(path))
    return path


def _minimal_cif() -> str:
    return (
        "data_model\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "ATOM 1 C CA A 1 0.0 0.0 0.0 10.0 A 1\n"
        "ATOM 2 C CA A 2 3.8 0.0 0.0 20.0 A 2\n"
        "ATOM 3 C CA A 3 7.6 0.0 0.0 30.0 A 3\n"
        "ATOM 4 C CA A 4 11.4 0.0 0.0 40.0 A 4\n"
        "#\n"
    )


def test_boltz_rechain_uses_structure_cache(monkeypatch, tmp_path):
    from astrolabe.evaluators import boltz as boltz_mod
    from astrolabe.losses.structure_cache import clear_structure_cache, structure_cache_stats

    clear_structure_cache()
    _patch_runtime_context(monkeypatch, boltz_mod, _fake_runtime_context(tmp_path))
    model = tmp_path / "model.cif"
    _write_minimal_cif(model)
    evaluator = boltz_mod.BoltzEvaluator(object(), tmp_path)
    first = evaluator.rechain_structure(str(model), {"A": "A"}, "A", 0, tmp_path)
    second = evaluator.rechain_structure(str(model), {"A": "A"}, "A", 0, tmp_path)
    assert first[1].is_file() and second[1].is_file()
    stats = structure_cache_stats()
    assert stats.get("hits", 0) >= 1


# ---------------------------------------------------------------------------
# 4. Preparation reuse / same-length invariance at the wrapper level
# ---------------------------------------------------------------------------


def test_boltz_msa_staging_reuses_identical_bytes(monkeypatch, tmp_path):
    from astrolabe.evaluators.wrappers import boltz as boltz_wrapper

    _patch_runtime_context(monkeypatch, boltz_wrapper, _fake_runtime_context(tmp_path))
    cache = boltz_wrapper.StaticFileArtifactCache()
    prep = boltz_wrapper.PreparationCache()
    chain = _protein_chain("A", "ACDE", msa=">q\nACDE\n>h\nACDE\n")
    path1 = boltz_wrapper._resolve_protein_msa_for_boltz(
        chain=chain, cplx_name="A", chain_id="A",
        artifact_cache=cache, prep_cache=prep,
    )
    assert Path(path1).read_text(encoding="utf-8") == ">q\nACDE\n>h\nACDE\n"
    # A fresh preparation cache (new process / cleared step scope) still
    # verifies identical staged bytes and skips the rewrite.
    path2 = boltz_wrapper._resolve_protein_msa_for_boltz(
        chain=chain, cplx_name="A", chain_id="A",
        artifact_cache=cache, prep_cache=boltz_wrapper.PreparationCache(),
    )
    assert path1 == path2 and Path(path1).is_file()
    assert cache.stats()["hits"] >= 1
    # The writable destination is never memoized: A -> B -> A must end with A.
    assert boltz_wrapper._resolve_protein_msa_for_boltz(
        chain=chain, cplx_name="A", chain_id="A",
        artifact_cache=cache, prep_cache=prep,
    ) == path1
    mutated = _protein_chain("A", "ACDF", msa=">q\nACDF\n>h\nACDF\n")
    assert boltz_wrapper._resolve_protein_msa_for_boltz(
        chain=mutated, cplx_name="A", chain_id="A",
        artifact_cache=cache, prep_cache=prep,
    ) == path1
    assert Path(path1).read_text(encoding="utf-8") == ">q\nACDF\n>h\nACDF\n"
    assert boltz_wrapper._resolve_protein_msa_for_boltz(
        chain=chain, cplx_name="A", chain_id="A",
        artifact_cache=cache, prep_cache=prep,
    ) == path1
    assert Path(path1).read_text(encoding="utf-8") == ">q\nACDE\n>h\nACDE\n"


def test_boltz_sample_writer_flushes_identity_sidecar_futures():
    from astrolabe.evaluators.boltz_samples import Boltz1SampleWriter

    class _Future:
        def __init__(self, error=None):
            self.error = error
            self.results = 0

        def result(self):
            self.results += 1
            if self.error is not None:
                raise self.error

    writer = object.__new__(Boltz1SampleWriter)
    first = _Future()
    second = _Future()
    writer._identity_write_futures = [first, second]
    writer.flush_identity_writes()
    assert first.results == 1 and second.results == 1
    assert writer._identity_write_futures == []

    writer._identity_write_futures = [_Future(RuntimeError("sidecar failed"))]
    with pytest.raises(RuntimeError, match="sidecar failed"):
        writer.flush_identity_writes()
    assert writer._identity_write_futures == []


# ---------------------------------------------------------------------------
# 5. Single-GPU multi-slot dispatch actually overlaps work
# ---------------------------------------------------------------------------


class _OverlapTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def enter(self):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def exit(self):
        with self._lock:
            self.active -= 1


class _ConcurrentWorker:
    def __init__(self, delay: float = 0.05, tracker: _OverlapTracker | None = None):
        self.delay = delay
        self.tracker = tracker or _OverlapTracker()
        self.calls = []

    def evaluate(self, request):
        self.tracker.enter()
        try:
            time.sleep(self.delay)
            self.calls.append(request)
            return request
        finally:
            self.tracker.exit()

    def close(self):
        pass


def test_boltz_runner_run_requests_defaults_sequential_and_parallel_overlaps(monkeypatch):
    from astrolabe.evaluators.wrappers.boltz import Boltz1Runner

    class RequestWorker(_ConcurrentWorker):
        def run_prediction(self, data, out_dir, *, capture_samples=False):
            return self.evaluate((data, out_dir, capture_samples))

    runner = object.__new__(Boltz1Runner)
    runner.config = {}
    runner.accelerator = "cuda:0"
    runner.run_prediction = lambda data, out_dir, capture_samples=False: (
        data, out_dir, capture_samples
    )
    tracker = _OverlapTracker()
    workers = [RequestWorker(tracker=tracker) for _ in range(2)]
    created = []

    def factory(index, device):
        created.append(index)
        return workers[index]

    requests = [([], Path(f"/tmp/out{i}"), False) for i in range(4)]
    sequential = runner.run_requests(requests, workers_per_gpu=1, worker_factory=factory)
    assert sequential == requests
    assert created == []

    # Local in-process Boltz slots share Torch RNG and would reload the model
    # per batch, so multi-slot execution must be rejected rather than faked.
    with pytest.raises(ValueError, match="requires workers_per_gpu=1"):
        runner.run_requests(requests, workers_per_gpu=2, worker_factory=factory)
    assert created == []
    assert tracker.peak == 0


def test_protenix_runner_run_requests_pool_dispatch():
    from astrolabe.evaluators.wrappers.protenix import ProtenixRunner

    runner = object.__new__(ProtenixRunner)
    runner.configs = SimpleNamespace(workers_per_gpu=2)
    runner.device = "cuda:0"
    runner.predict_prepared = lambda data: data

    class RequestWorker(_ConcurrentWorker):
        def predict_prepared(self, data):
            return self.evaluate(data)

    tracker = _OverlapTracker()
    workers = [RequestWorker(tracker=tracker) for _ in range(2)]
    created = []

    def factory(index, device):
        created.append(index)
        return workers[index]

    requests = [("predict_prepared", (i,), {}) for i in range(4)]
    sequential = runner.run_requests(requests, workers_per_gpu=1, worker_factory=factory)
    assert sequential == [0, 1, 2, 3]
    parallel = runner.run_requests(requests, worker_factory=factory)
    assert parallel == [0, 1, 2, 3]
    assert tracker.peak >= 2


def test_chai1_dispatch_requests_pool_overlap():
    from astrolabe.evaluators.chai1 import dispatch_chai_requests

    tracker = _OverlapTracker()
    workers = [_ConcurrentWorker(tracker=tracker) for _ in range(2)]
    created = []

    def factory(index, device):
        created.append(index)
        return workers[index]

    requests = list(range(4))
    sequential = dispatch_chai_requests(
        requests, lambda request: request, workers_per_gpu=1, worker_factory=factory,
    )
    assert sequential == requests
    parallel = dispatch_chai_requests(
        requests, lambda request: request, workers_per_gpu=2, worker_factory=factory,
    )
    assert parallel == requests
    assert tracker.peak >= 2


def test_af3_service_pooled_handler_concurrency_and_default():
    from astrolabe.evaluators.af3_service import pooled_service_handler

    def handler(request):
        time.sleep(0.03)
        return request

    assert pooled_service_handler(handler, workers_per_gpu=1, worker_factory=None) is handler

    handler.request_local_rng = True
    tracker = _OverlapTracker()
    workers = [_ConcurrentWorker(tracker=tracker) for _ in range(2)]
    created = []

    def factory(index, device):
        created.append(index)
        return workers[index]

    pooled = pooled_service_handler(handler, workers_per_gpu=2, worker_factory=factory)
    assert pooled.request_local_rng is True
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(pooled, range(4)))
    assert results == [0, 1, 2, 3]
    assert tracker.peak >= 2
    pooled.close()


def test_chai1_run_function_strips_workers_per_gpu_from_native_inference(tmp_path):
    from astrolabe.evaluators.chai1 import Chai1Evaluator

    captured = {}

    class _Runner:
        supports_constraints = True

        def run_inference(self, **kwargs):
            captured.update(kwargs)
            return {"ok": True}

    evaluator = Chai1Evaluator(
        {"workers_per_gpu": 1, "device": "cpu"}, tmp_path, model_runner=_Runner(),
    )
    result = evaluator.run_function({"one": {"constraint_path": None}})

    assert result == {"one": {"ok": True}}
    assert "workers_per_gpu" not in captured
    assert captured["device"] == "cpu"
    assert captured["constraint_path"] is None


def test_chai1_local_multi_slot_requires_isolated_slot_contract(tmp_path):
    from astrolabe.evaluators.chai1 import Chai1Evaluator, dispatch_chai_requests

    evaluator = Chai1Evaluator(
        {"workers_per_gpu": 2, "device": "cpu"}, tmp_path, model_runner=object(),
    )
    with pytest.raises(ValueError, match="isolated model_runner"):
        evaluator.run_function({"one": {"constraint_path": None}, "two": {"constraint_path": None}})

    with pytest.raises(ValueError, match="isolated slot workers"):
        dispatch_chai_requests(
            [1, 2], lambda request: request, workers_per_gpu=2, worker_factory=None,
        )

    # A single request keeps the historical sequential path even when
    # workers_per_gpu was configured, so no factory is required.
    assert dispatch_chai_requests(
        [1], lambda request: request, workers_per_gpu=2, worker_factory=None,
    ) == [1]

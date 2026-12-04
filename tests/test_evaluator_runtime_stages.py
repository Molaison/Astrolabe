"""Real evaluator factories with CPU vendor doubles; no model/GPU acceptance."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import logging
import os
import random
import subprocess
import sys
import threading
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from astrolabe import model_execution as execution
from astrolabe.evaluators import native_daemons as native
from astrolabe.inference_pipeline import Pending, Stage


class Broker:
    def __init__(self):
        self.socket_path = "/fake/broker"
        self.active = []
        self.events = []
        self.models = []
        self.leases = []

    @contextmanager
    def lease(self, *, resource, phase, **kwargs):
        self.leases.append(dict(resource=resource, phase=phase, **kwargs))
        entry = (resource, phase)
        self.active.append(entry)
        self.events.append(("enter", entry))
        try:
            yield
        finally:
            self.active.remove(entry)
            self.events.append(("exit", entry))

    def register_model(self, model_id, **kwargs):
        self.models.append((model_id, kwargs))


@pytest.fixture
def broker(monkeypatch):
    broker = Broker()
    monkeypatch.delenv("ASTROLABE_RESOURCE_SOCKET", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(execution, "_resource_client", lambda: broker)
    return broker


def call(handler, payload):
    return handler(dict(operation="infer", payload=payload,
                        random_state=execution.capture_random_state()))


def lifecycle(handler):
    return handler({"operation": "describe"})["metadata"]["runtime_lifecycle"]


def vendor(monkeypatch, name, **attributes):
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))


def staged_esmfold_double(evaluator):
    """Keep vendor doubles aligned with the existing two-part loader contract."""
    evaluator._prepare_model_cpu = evaluator._ensure_model
    evaluator._place_model = lambda prepared: prepared
    evaluator._load_metadata = {"model_state": {
        "weights_loaded": None, "gpu_resident": None,
    }}
    return evaluator


def test_esmfold_unsupported_native_infer_is_rejected(monkeypatch, broker):
    loads = []

    class Model:
        def infer(self, sequences):
            assert broker.active == [("gpu", "execute")]
            assert sequences == ["ACD:EF"]
            return {"plddt": torch.tensor([0.75], dtype=torch.float16)}

        def output_to_pdb(self, output):
            assert broker.active == [("cpu", "execute")]
            assert output["plddt"].dtype == torch.float16
            return ["ATOM\n"]

    class Evaluator:
        def __init__(self, **kwargs):
            self._device = "cuda:0"

        def _ensure_model(self):
            loads.append(1)
            return Model()

    vendor(monkeypatch, "astrolabe.evaluators.esmfold",
           ESMFoldEvaluator=lambda **kwargs: staged_esmfold_double(Evaluator(**kwargs)))
    with pytest.raises(ValueError, match="Unsupported ESMFold infer body"):
        native._esmfold_factory({"model_name": "original", "device": "cpu"})
    assert loads == [1]
    assert not broker.active


class ChaiModule:
    __package__ = "fake_chai"
    __name__ = "fake_chai"
    __file__ = "fake_chai.py"

    def __init__(self):
        self.loads = []
        self.moves = []

    def load_exported(self, key, device):
        self.loads.append(key)
        return SimpleNamespace(jit_module=SimpleNamespace(to=lambda device: self.moves.append(str(device))))

    def run_inference(self, **kwargs):
        with self._component_moved_to("trunk", kwargs["device"]):
            if kwargs.get("fail"):
                raise ValueError("native component failure")
            return {"samples": kwargs["num_diffn_samples"]}


def test_chai_component_offload_on_failure_and_cache_reuse(monkeypatch, broker):
    from contextlib import nullcontext
    from astrolabe.evaluators import chai1

    module = ChaiModule()
    monkeypatch.setattr(chai1, "_load_chai1_module", lambda *, preserve_provider_module: module)
    monkeypatch.setattr(chai1, "_CHAI1_SUPPORTS_CONSTRAINTS", True)
    monkeypatch.setattr(chai1, "_CHAI1_MODULE_PATH", "fake_chai.py")
    monkeypatch.setattr(chai1, "patch_chai1_get_esm_embedding_context", lambda _: nullcontext())
    handler = native._chai1_factory({"model_config": {"device": "cpu"}})
    good = {"operation": "chai1", "kwargs": {"num_diffn_samples": 4}}
    assert call(handler, good)["result"] == {"samples": 4}
    failed = call(handler, {"operation": "chai1", "kwargs": {"num_diffn_samples": 4, "fail": True}})
    assert not failed["ok"] and module.moves[-1] == "cpu"
    assert call(handler, good)["result"] == {"samples": 4}
    assert module.loads == ["trunk"] and not broker.active
    assert lifecycle(handler)["failures"] == 1
    assert handler({"operation": "describe"})["metadata"]["component_state"] == {
        "cached_components": 1, "weights_loaded": True,
    }


def test_chai_failed_device_transfer_attempts_cpu_cleanup():
    module = ChaiModule()
    moves = []

    def move(device):
        moves.append(str(device))
        if str(device).startswith("cuda"):
            raise RuntimeError("transfer failed")

    module.load_exported = lambda key, device: SimpleNamespace(jit_module=SimpleNamespace(to=move))
    native._install_chai_component_cache(module, provider_identity="original")
    with pytest.raises(RuntimeError, match="transfer failed"):
        with module._component_moved_to("trunk", "cuda:1"):
            pytest.fail("failed transfer must not enter inference")
    assert moves == ["cuda:1", "cpu"]


def af3_capacity_broker(monkeypatch, broker):
    """The AF3 stage contract borrows a real token from its memory lease."""
    original = broker.lease

    @contextmanager
    def lease(**fields):
        with original(**fields):
            yield SimpleNamespace(token="af3-request-capacity", device=fields.get("device"))

    monkeypatch.setattr(broker, "lease", lease)


def af3_factory(monkeypatch, broker, completion, *, config=None):
    from astrolabe.evaluators import af3_service
    af3_capacity_broker(monkeypatch, broker)

    dispatched = threading.Event()
    materialized = []

    def stages(key):
        def prepare(features):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "prepare")]
            return {"features": features}

        def upload(value):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "prepare")]
            return Pending(value, lambda: None)

        def dispatch(value):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "infer")]
            dispatched.set()
            return Pending(value, completion, keepalive=value["features"])

        def materialize(value):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "finalize")]
            materialized.append(key)
            return {"coordinates": np.asarray(value["features"], dtype=np.float32), "__identifier__": b"native"}

        return [Stage("af3_features", "cpu", prepare), Stage("af3_upload", "transfer", upload),
                Stage("af3_model", "gpu", dispatch), Stage("af3_materialize", "cpu", materialize)]

    loads = []
    runner = SimpleNamespace(_device="fake-jax-gpu", inference_stages=stages,
                             _model_config=SimpleNamespace(global_config=SimpleNamespace()))
    monkeypatch.setattr(af3_service, "load_runner", lambda config: loads.append(config) or runner)
    vendor(monkeypatch, "astrolabe.evaluators.wrappers.alphafold3", service_model_settings=lambda config: {"fixed": True})
    handler = native._af3_factory({"config": config or {}, "service_settings": {"fixed": True}})
    request = dict(model="alphafold3", settings={"fixed": True}, features=[1, 2], rng_key=7,
                   cyclic_asym_ids=[], cyclic_relative_patches=[])
    return handler, request, dispatched, materialized, loads


def test_af3_native_pending_failure_releases_slot_without_materializing(monkeypatch, broker):
    completion = Future()
    completion.set_exception(RuntimeError("device failed"))
    handler, request, _, materialized, loads = af3_factory(monkeypatch, broker, completion)
    result = call(handler, request)
    assert not result["ok"] and "device failed" in result["error"]
    assert not materialized and not broker.active and len(loads) == 1
    assert lifecycle(handler)["failures"] == 1


def test_unrepresented_multi_device_backends_fail_before_loading(monkeypatch, broker):
    from astrolabe.evaluators.wrappers.opendde_daemon import create_handler
    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "/fake/broker")
    with pytest.raises(ValueError, match="multi-device admission"):
        native._boltz_factory({"config": {"accelerator": "gpu", "devices": [0, 1]}})
    with pytest.raises(ValueError, match="multi-device admission"):
        create_handler({"foldcp_size_cp": 2})
    assert broker.leases == []


def test_rf3_legacy_daemon_reuses_engine_and_recovers_without_broker_or_pythonpath(tmp_path):
    package = tmp_path / "vendor" / "src" / "rf3" / "inference_engines"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "rf3.py").write_text('''
import json, random
from pathlib import Path
class RF3InferenceEngine:
    def __init__(self, audit_path, num_samples):
        assert num_samples == 3
        self.audit_path = Path(audit_path)
    def record(self, value):
        with self.audit_path.open("a") as stream:
            stream.write(json.dumps(value) + "\\n")
    def initialize(self):
        self.record({"loaded": True})
    def run(self, **kwargs):
        self.record({"random": random.random(), "template_selection": kwargs["template_selection"]})
        if kwargs["template_selection"] == ["fail"]:
            raise ValueError("native failure")
        Path(kwargs["out_dir"], "output.cif").write_text("native cif")
''')
    script = Path(native.__file__).parent / "wrappers" / "rf3_daemon.py"
    audit = tmp_path / "audit.jsonl"
    config = dict(repo_path=str(tmp_path / "vendor"), audit_path=str(audit), num_samples=3)
    request = dict(type="infer", config=config, prepared_input_path=str(tmp_path / "input.json"),
                   output_dir=str(tmp_path))
    messages = [dict(request, id="one", template_selection=["A"]),
                dict(request, id="two", template_selection=["B"]),
                dict(request, id="three", template_selection=["fail"]),
                dict(request, id="four", template_selection=["C"]), {"type": "shutdown"}]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("ASTROLABE_RESOURCE_SOCKET", None)
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env,
                            input="".join(json.dumps(message) + "\n" for message in messages),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert [reply["status"] for reply in replies[:-1]] == ["success", "success", "failed", "success"]
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert records[0] == {"loaded": True} and len(records) == 5
    assert records[1]["random"] == records[2]["random"] == records[3]["random"] == records[4]["random"]
    assert (tmp_path / "output.cif").read_text() == "native cif"


def test_opendde_existing_factory_reuses_runner_and_quarantines_failed_request(monkeypatch, broker, tmp_path):
    from contextlib import nullcontext
    from astrolabe.evaluators.wrappers import opendde_daemon
    import logging
    loaded = []
    seen = []
    events = []
    completion = Future()
    dispatched = threading.Event()
    runner = SimpleNamespace(
        configs=OmegaConf.create({"seeds": [], "dtype": "fp32", "deterministic": False}), device="cuda:0",
        foldcp_config=SimpleNamespace(enabled=False),
        foldcp_recorder=SimpleNamespace(jsonl_path=""),
    )

    class Event:
        def record(self, stream):
            self.infer = ("gpu", "infer") in broker.active

        def synchronize(self):
            if self.infer:
                completion.result(timeout=10)
                events.append("completed")

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "Event", Event)

    def dump(**kwargs):
        assert completion.done() and events[-1] == "completed"
        assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "finalize")]
        path = Path(runner.dump_dir) / "job" / "seed_11" / "predictions"
        path.mkdir(parents=True)
        (path / "job_summary_confidence_sample_0.json").write_text("{}")
        (path / "job_sample_0.cif").write_text("native")

    def init_dumper(**kwargs):
        runner.dumper = SimpleNamespace(dump=dump)

    runner.init_dumper = init_dumper

    def get_default_runner(**kwargs):
        loaded.append(kwargs)
        assert broker.active == [("gpu", "load")]
        return runner

    def preprocess(input_json, **kwargs):
        assert not broker.active
        seen.append((input_json, kwargs["out_dir"]))
        return input_json

    def predict(**kwargs):
        assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "infer")]
        if len(seen) == 3:
            raise RuntimeError("vendor failed")
        dispatched.set()
        return {"raw": torch.tensor([1.0])}, None, None

    def to_device(data, device):
        assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "prepare")]
        return data

    class Loader:
        dataset = [1]

        def __len__(self):
            return 1

        def __iter__(self):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "prepare")]
            data = dict(sample_name="job", sample_index=0, input_feature_dict={}, entity_poly_type={})
            data.update({key: torch.tensor([1]) for key in ("N_asym", "N_token", "N_atom", "N_msa")})
            yield [(data, None, "")]

    runner.model = predict
    runner.update_model_configs = lambda config: None
    monkeypatch.setattr(opendde_daemon, "verify_vendor", lambda _: tmp_path)
    vendor(monkeypatch, "runner.batch_inference", __file__=str(tmp_path / "runner" / "batch_inference.py"),
           get_default_runner=get_default_runner, preprocess_input=preprocess)
    vendor(monkeypatch, "runner.inference", __file__=str(tmp_path / "runner" / "inference.py"),
           torch=torch, logger=logging.getLogger("opendde"), DIST_WRAPPER=SimpleNamespace(rank=0),
           to_device=to_device, infer_n_token=lambda data: 1,
           update_inference_configs=lambda configs, n_token: configs,
           get_inference_dataloader=lambda **kwargs: Loader(), seed_everything=lambda **kwargs: None,
           cleanup_cuda_memory=lambda **kwargs: None, disable_cudnn_benchmark=nullcontext,
           measure_foldcp_stage=lambda **kwargs: nullcontext())
    handler = opendde_daemon.create_handler({"repo_path": str(tmp_path), "num_samples": 1})
    (tmp_path / "input.json").write_text(json.dumps([{"name": "job", "modelSeeds": [11]}]))
    payload = {"input_json": str(tmp_path / "input.json"), "out_dir": str(tmp_path / "one")}
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(handler, payload)
        try:
            assert dispatched.wait(10)
            assert not result.done() and ("gpu", "infer") in broker.active
            assert not (tmp_path / "one" / "job").exists()
        finally:
            completion.set_result(None)
        assert result.result(10) == dict(input_json=payload["input_json"], out_dir=payload["out_dir"])
    handler(dict(payload, out_dir=str(tmp_path / "two")))
    with pytest.raises(RuntimeError, match="vendor failed"):
        handler(payload)
    with pytest.raises(RuntimeError, match="quarantined"):
        handler(payload)
    assert len(loaded) == 1 and len(seen) == 3 and not broker.active
    assert (tmp_path / "two" / "job" / "seed_11" / "predictions" / "job_sample_0.cif").read_text() == "native"
    assert handler.metadata["runtime_lifecycle"]["failures"] == 1
    phases = [entry["phase"] for entry in broker.leases if entry["resource"] == "gpu"]
    assert phases[:5] == ["load", "evaluation_memory", "prepare", "infer", "finalize"]


def af3_private_protocol(monkeypatch, broker):
    """Public facade -> real factory/kernel protocol -> original sync adapter."""
    from astrolabe.evaluators import af3_service
    af3_capacity_broker(monkeypatch, broker)
    loaded = []

    def tree_map(function, value):
        if isinstance(value, dict):
            return {key: tree_map(function, item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(tree_map(function, item) for item in value)
        return function(value)

    vendor(monkeypatch, "jax", tree=SimpleNamespace(map=tree_map))
    vendor(monkeypatch, "astrolabe.evaluators.wrappers.alphafold3",
           service_model_settings=lambda config: {"fixed": True})

    def draw():
        return np.array([random.random(), np.random.random(), torch.rand(()).item()])

    class Runner:
        def __init__(self, config):
            assert broker.active == [("gpu", "load")]
            self._device = "TFRT_GPU_0"
            self._model_config = SimpleNamespace(global_config=SimpleNamespace(
                cyclic_asym_ids=tuple(config.get("bound_ids", [])),
                cyclic_relative_patches=tuple(tuple(patch) for patch in config.get("bound_patches", [])),
            ))
            self.weights = object()
            self.initial_draw = draw()
            self.stage_builds = 0
            self.calls = []
            self.staged = False
            loaded.append(self)

        def set_cyclic_asym_ids(self, ids):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "infer")]
            self._model_config.global_config.cyclic_asym_ids = tuple(int(value) for value in ids)

        def set_cyclic_relative_patches(self, patches):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "infer")]
            self._model_config.global_config.cyclic_relative_patches = tuple(tuple(int(value) for value in patch) for patch in patches)

        def run_inference(self, features, rng_key):
            assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "infer")]
            config = self._model_config.global_config
            self.calls.append((config.cyclic_asym_ids, config.cyclic_relative_patches,
                               "staged" if self.staged else "monolithic", self.weights))
            values = draw()
            if features.get("fail", False):
                raise ValueError("fake forward failure")
            return dict(random=values, cyclic=np.asarray(config.cyclic_asym_ids, dtype=np.int32),
                        patches=np.asarray(config.cyclic_relative_patches, dtype=np.int32),
                        features=np.asarray(features["value"], dtype=np.float32),
                        rng_key=np.asarray(rng_key), __identifier__=b"native")

        def extract_structures(self, batch, result, target_name):
            from astrolabe.evaluators.wrappers.alphafold3 import ModelRunner
            return ModelRunner.extract_structures(self, batch, result, target_name)

        def inference_stages(self, key):
            self.stage_builds += 1

            def prepare(features):
                assert broker.active == [("gpu", "evaluation_memory"), ("gpu", "prepare")]
                return features

            def execute(features):
                self.staged = True
                try:
                    return self.run_inference(features, key)
                finally:
                    self.staged = False

            return (Stage("af3_features", "cpu", prepare), Stage("af3_model", "gpu", execute),
                    Stage("af3_materialize", "cpu", lambda result: result))

    monkeypatch.setattr(af3_service, "load_runner", Runner)

    class ProtocolClient:
        def __init__(self, backend, factory, settings, **kwargs):
            assert factory == "astrolabe.evaluators.native_daemons:_af3_factory"
            settings = dict(settings, _initial_random_state=execution.capture_random_state())
            # A supplied profile cannot certify unqualified AF3 inference.
            settings["_runtime_profile"] = {"identity": "alphafold3", "concurrency_certified": True}
            self.handler = native._af3_factory(settings)
            description = self.handler({"operation": "describe"})
            self.metadata = description["metadata"]
            execution.restore_random_state(description["random_state"])

        def request(self, payload):
            response = call(self.handler, execution.host_result(payload))
            execution.restore_random_state(response["random_state"])
            if not response["ok"]:
                raise RuntimeError(f"{response['error_type']}: {response['error']}")
            return response["result"]

    monkeypatch.setattr(native, "_KernelClient", ProtocolClient)
    return af3_service, loaded


def test_native_af3_cyclic_mismatch_rejects_without_mutation_or_fallback(monkeypatch, broker):
    _, loaded = af3_private_protocol(monkeypatch, broker)
    runner = native.NativeAF3Runner(OmegaConf.create({}))
    runner.set_cyclic_asym_ids([1])
    runner.set_cyclic_relative_patches([[1, 2]])
    with pytest.raises(RuntimeError, match="immutable owner cyclic"):
        runner.run_inference({"value": [1, 2]}, np.asarray([0, 7], dtype=np.uint32))
    model = loaded[0]
    assert model.stage_builds == 0 and model.calls == []
    assert model._model_config.global_config.cyclic_asym_ids == ()
    metadata = runner._client.handler({"operation": "describe"})["metadata"]
    assert metadata["owner_configuration"] == "immutable_cyclic"
    assert "cyclic_fallback" not in metadata and not broker.active


def test_native_af3_private_owners_isolate_cyclic_state_weights_and_rng(monkeypatch, broker):
    _, loaded = af3_private_protocol(monkeypatch, broker)
    owners, states = [], []
    for seed in (101, 202):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        owners.append(native.NativeAF3Runner(OmegaConf.create({"bound_ids": [len(owners) + 1]})))
        states.append(execution.capture_random_state())
    models = loaded[:]
    assert models[0]._model_config is not models[1]._model_config
    assert models[0].weights is not models[1].weights
    reference = [random.Random(seed) for seed in (101, 202)]
    for generator in reference:
        generator.random()  # constructor's original initialization draw
    for owner_index, ids in [(0, [1]), (1, [2]), (0, [1]), (1, [2])]:
        execution.restore_random_state(states[owner_index])
        owner = owners[owner_index]
        owner.set_cyclic_asym_ids(ids)
        owner.set_cyclic_relative_patches([])
        features = {"value": [owner_index, 7]}
        result = owner.run_inference(features, np.asarray([0, 11], dtype=np.uint32))
        states[owner_index] = execution.capture_random_state()
        np.testing.assert_array_equal(result["cyclic"], ids)
        np.testing.assert_array_equal(result["features"], features["value"])
        assert result["random"][0] == reference[owner_index].random()
        if owner_index == 0:
            assert models[1]._model_config.global_config.cyclic_asym_ids == (2,)
    assert [model.stage_builds for model in models] == [2, 2]
    assert [len(model.calls) for model in models] == [2, 2]
    assert all(lifecycle(owner._client.handler)["loader_count"] == 1 for owner in owners)
    assert len(loaded) == 2 and not broker.active

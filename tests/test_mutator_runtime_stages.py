"""CPU contract checks; vendor stand-ins do not qualify real GPU parity."""
from contextlib import contextmanager
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from astrolabe import model_execution as execution
from astrolabe.mutators import native_daemons
from astrolabe.mutators.runtime_stages import protocol_infer


class Ledger:
    def __init__(self):
        self.socket_path = "/mock-mutator-broker"
        self.active = []
        self.events = []

    @contextmanager
    def lease(self, **spec):
        assert not self.active, "nested mutator admission would deadlock"
        self.active.append(spec)
        self.events.append(("enter", spec["resource"], spec["phase"]))
        try:
            yield spec
        finally:
            self.events.append(("leave", spec["resource"], spec["phase"]))
            self.active.pop()

    def register_model(self, *args, **kwargs):
        pass

    def phase(self, name, resource=None):
        assert self.active[-1]["phase"] == name
        if resource is not None:
            assert self.active[-1]["resource"] == resource


@pytest.fixture
def ledger(monkeypatch):
    ledger = Ledger()
    monkeypatch.setattr(execution, "_resource_client", lambda: ledger)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # No test may initialize CUDA, including factories declaring auto.
    monkeypatch.setattr(torch.cuda, "init", lambda: pytest.fail("CUDA initialized"))
    yield ledger
    assert ledger.active == []


def infer(handler, payload):
    return handler({"operation": "infer", "payload": payload,
                    "random_state": execution.capture_random_state()})


def _fake_dplm(monkeypatch, ledger, failure):
    for name in ["byprot", "byprot.models", "byprot.models.dplm", "byprot.models.dplm.dplm"]:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    class Tokenizer:
        def batch_encode_plus(self, sequences, **kwargs):
            if ledger.active:
                ledger.phase("prepare", "cpu")
            if failure == "prepare":
                raise ValueError("tokenization failed")
            return {"input_ids": torch.tensor([[1, 0, 2]] * len(sequences))}
        def batch_decode(self, outputs, **kwargs):
            if ledger.active:
                ledger.phase("finalize", "cpu")
            assert outputs.device.type == "cpu"
            if failure == "finalize":
                raise ValueError("decode failed")
            return [" A " + str(row[1].item()) for row in outputs]
    class Model:
        mask_id = 0
        tokenizer = Tokenizer()
        @classmethod
        def from_pretrained(cls, name):
            ledger.phase("load", "cpu")
            return cls()
        def to(self, device):
            assert device == "cpu"
            return self
        def eval(self):
            return self
        def generate(self, **kwargs):
            if ledger.active:
                ledger.phase("execute", "cpu")
            if failure == "execute":
                raise ValueError("generation failed")
            assert kwargs["max_iter"] == 7
            assert kwargs["sampling_strategy"] == "gumbel_argmax"
            assert kwargs["temperature"] == 0.75
            return kwargs["input_tokens"] + torch.randint(1, 4, kwargs["input_tokens"].shape)
    sys.modules["byprot.models.dplm.dplm"].DiffusionProteinLanguageModel = Model
    return Model


@pytest.mark.parametrize("failure", [None, "prepare", "execute", "finalize"])
def test_dplm_real_factory_cpu_stages_rng_and_failure(monkeypatch, ledger, failure):
    from astrolabe.mutators.wrappers import dplm_daemon
    Model = _fake_dplm(monkeypatch, ledger, failure)
    handler = dplm_daemon.create_handler({"device": "cpu", "max_iter": 7,
                                         "temperature": 0.75, "sampling_strategy": "gumbel_argmax"})
    payload = {"tasks": [{"name": "A", "masked_sequence": "A<mask>C", "num_samples": 3},
                         {"name": "B", "masked_sequence": "D<mask>E", "num_samples": 2}]}
    torch.manual_seed(91)
    if failure is None:
        model = Model()
        expected = [{"name": task["name"], "samples": dplm_daemon._run_generation(
            model=model, tokenizer=model.tokenizer, masked_sequence=task["masked_sequence"],
            num_samples=task["num_samples"], max_iter=7, sampling_strategy="gumbel_argmax",
            temperature=0.75, device="cpu") } for task in payload["tasks"]]
        final_rng = torch.get_rng_state()
        torch.manual_seed(91)
        assert protocol_infer(handler, payload) == expected
        assert torch.equal(final_rng, torch.get_rng_state())
    else:
        response = infer(handler, payload)
        assert not response["ok"]
        assert not ledger.active


def test_cpu_model_factory_with_real_broker_releases_failed_request(monkeypatch, tmp_path):
    from astrolabe.runtime.admission import ResourceBroker, ResourceClient
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "init", lambda: pytest.fail("CUDA initialized"))
    module = ModuleType("astrolabe.mutators.wrappers.ligandmpnn_run")
    class Runner:
        device = "cpu"
        base_folder = "/unused"
        def __init__(self, config):
            pass
        def prepare_design(self, **features):
            return features
        def execute_design(self, prepared):
            if prepared.get("fail"):
                raise ValueError("device stage failed")
            return {"sampling_probs": torch.ones(1, 2, 20)/20}
        def finalize_design(self, result):
            return result
        def design_sequences(self, **features):
            return self.finalize_design(self.execute_design(self.prepare_design(**features)))
    module.LigandMPNN = Runner
    monkeypatch.setitem(sys.modules, module.__name__, module)
    broker = ResourceBroker({"devices": [], "cpu_slots": 1, "socket_dir": str(tmp_path/"broker"), "shutdown_timeout": 2}).start()
    try:
        client = ResourceClient(broker.socket_path)
        handler = native_daemons.ligandmpnn_daemon_factory({"runner_config": {}})
        response = infer(handler, {"features": {"fail": True}})
        assert not response["ok"]
        assert client.snapshot()["active"] == 0
        success = infer(handler, {"features": {}})
        assert success["ok"]
        assert set(success["runtime"]["timings"]) == {"prepare", "execute", "finalize"}
        snapshot = client.snapshot()
        assert snapshot["active"] == snapshot["pending"] == 0
        assert snapshot["resident_models"] == 1  # Live CPU weights remain registered.
        assert handler({"operation": "describe"})["metadata"]["runtime_lifecycle"]["loader_count"] == 1
        model_id = handler({"operation": "describe"})["metadata"]["runtime_lifecycle"]["model_id"]
        del handler
        client.unregister_model(model_id)
        assert client.snapshot()["resident_models"] == 0
    finally:
        broker.close()


def test_carbondesign_actual_stages_keep_probabilities_and_mask_slicing(monkeypatch, ledger):
    from astrolabe.mutators.wrappers import carbondesign_runner as module
    runner = object.__new__(module.CarbonDesignRunner)
    runner.device = "cpu"
    runner.output_dir = "/unused"
    runner._feats = []
    runner.batch_size, runner.max_seq_len, runner.temperature, runner.num_aa = 2, 10, 0.5, 20
    logits = torch.arange(80, dtype=torch.float32).reshape(2, 2, 20)
    def batches(**kwargs):
        ledger.phase("execute", "cpu")
        assert kwargs["name_idx"] == ["first", "second"]
        assert kwargs["shuffle"] is False
        return [{"seq": torch.zeros(2, 2), "mask": torch.tensor([[1, 1], [1, 0]]), "name": ["first", "second"]}]
    runner._dataset_test = SimpleNamespace(load=batches)
    runner.model = lambda **kwargs: {"heads": {"seqhead": {"logits": logits}}}
    monkeypatch.setattr(module, "CarbonDesignRunner", lambda settings: runner)
    handler = native_daemons.carbondesign_daemon_factory({"runner_config": {"device": "cpu"}})
    result = protocol_infer(handler, {"features": {"data_dir": "/input", "name_idx": ["first", "second"]}})
    expected = torch.softmax(logits/0.5, dim=-1)
    assert torch.equal(result["first"]["sampling_probs"], expected[0:1])
    assert torch.equal(result["second"]["sampling_probs"], expected[1:2, :1])


@pytest.mark.parametrize("backend", ["na_mpnn", "dplm"])
def test_external_cli_failure_releases_actual_adapter(monkeypatch, ledger, tmp_path, backend):
    import subprocess
    def fail(*args, **kwargs):
        ledger.phase("compute", "gpu")
        raise subprocess.CalledProcessError(1, "mock external command")
    if backend == "na_mpnn":
        from astrolabe.mutators.wrappers import na_mpnn_runner as module
        runner = object.__new__(module.NAMPNNRunner)
        runner.repo_path = tmp_path
        runner.python = sys.executable
        runner.checkpoint = tmp_path/"mock.pt"
        for key in ["temperature", "batch_size", "number_of_batches", "design_na_only", "parse_na_only", "na_shared_tokens", "output_pdbs"]:
            setattr(runner, key, 1)
        monkeypatch.setattr(module.subprocess, "run", fail)
        with pytest.raises(subprocess.CalledProcessError):
            runner._run_subprocess({"structure_path": "/input.pdb", "job_dir": "/output", "seed": 1,
                                    "chains_to_design": "A", "fixed_residues": ["A1"], "parse_these_chains_only": "A"})
    else:
        from astrolabe.mutators.wrappers import dplm_runner as module
        runner = module.DPLMRunner({"python_bin": sys.executable, "repo_path": str(tmp_path),
            "daemon": False, "work_dir": str(tmp_path/"work"), "response_cache_dir": str(tmp_path/"cache")})
        assert runner.model_metadata["residency"] == "one_shot"
        monkeypatch.setattr(module.subprocess, "run", fail)
        with pytest.raises(module.RequestOutcomeUnknown, match="subprocess exited 1"):
            runner._infer_tasks_no_cache([{"name": "A", "masked_sequence": "A<mask>"}])
        runner.close()
    assert not ledger.active

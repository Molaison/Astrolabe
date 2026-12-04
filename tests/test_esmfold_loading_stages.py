"""CPU-only loading contracts: no Torch/vendor dependency or real checkpoint.

The evaluator source is imported with stand-ins for its scientific imports.
All loading methods and the native factory itself are the production code;
kernel admission/completion is deliberately left to its separate coordinator.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest

from astrolabe import model_execution
from astrolabe.evaluators import native_daemons, esmfold_stages
from astrolabe.runtime.loading import StagedLoader


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    calls = []
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()  # Existence sentinel; torch.load below never opens it.
    weight = object()
    old_key = "trunk.structure_module.ipa.linear_q_points.weight"
    new_key = "trunk.structure_module.ipa.linear_q_points.linear.weight"
    state = SimpleNamespace(
        phase="cpu_prepare", failure=None, error=ValueError("load failure"),
        expected={"fold.weight": weight, new_key: weight, "esm.optional": weight},
        data={"cfg": {"model": {"precision": "unchanged"}},
              "model": {"fold.weight": weight, old_key: weight}},
    )

    def event(name):
        calls.append((name, state.phase))
        if state.failure == name:
            raise state.error

    class Model:
        def __init__(self, *, esmfold_config):
            event("model_constructor")
            assert state.phase == "cpu_prepare"
            assert esmfold_config is state.data["cfg"]["model"]
            self.device = "cpu"

        def state_dict(self):
            event("state_dict")
            assert self.device == "cpu"
            return state.expected

        def load_state_dict(self, value, *, strict):
            event("load_state_dict")
            assert self.device == "cpu" and strict is False
            assert value[old_key] is weight and value[new_key] is weight
            assert value["fold.weight"] is weight
            assert new_key not in state.data["model"]

        def eval(self):
            event("eval")
            assert self.device == "cpu"
            return self

        def to(self, device):
            event("to")
            assert calls[-2][0] == "eval"
            self.device = device
            return self

        def infer(self, sequences):
            event("infer")
            return sequences

        def output_to_pdb(self, output):
            event("output_to_pdb")
            return output

    torch = ModuleType("torch")

    def forbidden(*args, **kwargs):
        pytest.fail("Loading instrumentation must not probe or initialize CUDA")

    def load(*args, **kwargs):
        event("torch_load")
        assert state.phase == "cpu_prepare"
        assert args == (str(state.load_path),)
        assert kwargs == {"map_location": "cpu", "weights_only": False}
        return state.data

    torch.load = load
    torch.hub = SimpleNamespace(get_dir=lambda: str(tmp_path))
    torch.cuda = SimpleNamespace(is_available=forbidden, init=forbidden,
                                 Event=forbidden, synchronize=forbidden)
    parser = ModuleType("astrolabe.core.protomer_config_parser")
    parser.ProtomerTypes = SimpleNamespace(PROTEIN="protein")
    utils = ModuleType("astrolabe.evaluators.utils")
    utils.StandardScores = object
    utils.shutdown_model_handles = lambda model: None
    module_path = Path(native_daemons.__file__).with_name("esmfold.py")
    spec = importlib.util.spec_from_file_location("_esmfold_loading_contract", module_path)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        for name, value in (("torch", torch), (parser.__name__, parser),
                            (utils.__name__, utils)):
            imports.setitem(sys.modules, name, value)
        spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_load_esmfold_model_class", lambda: Model)
    monkeypatch.setitem(sys.modules, "astrolabe.evaluators.esmfold", module)
    state.load_path = checkpoint
    return SimpleNamespace(module=module, calls=calls, state=state, torch=torch,
                           Model=Model, checkpoint=checkpoint)


def names(fixture):
    return [name for name, _ in fixture.calls]


@pytest.mark.parametrize("cached", [False, True])
def test_missing_checkpoint_never_loads_or_downloads(fixture, cached):
    model_name = "missing" if cached else str(fixture.checkpoint.parent / "missing.pt")
    evaluator = fixture.module.ESMFoldEvaluator(model_name=model_name)
    with pytest.raises(FileNotFoundError, match="auto-download is disabled" if cached else "weights not found"):
        evaluator._ensure_model()
    assert not fixture.calls
    assert set(evaluator._load_metadata["stages"]) == {"cpu_prepare"}
    assert evaluator._load_metadata["stages"]["cpu_prepare"]["status"] == "failed"


@pytest.mark.parametrize("failure, stages", [
    ("torch_load", ["torch_load"]),
    ("model_constructor", ["torch_load", "model_constructor"]),
    ("load_state_dict", ["torch_load", "model_constructor", "load_state_dict"]),
    ("eval", ["torch_load", "model_constructor", "load_state_dict", "device_placement"]),
    ("to", ["torch_load", "model_constructor", "load_state_dict", "device_placement"]),
])
def test_loading_errors_propagate_without_running_later_stages(fixture, failure, stages):
    fixture.state.failure = failure
    evaluator = fixture.module.ESMFoldEvaluator(model_name=str(fixture.checkpoint), device="cpu")
    with pytest.raises(ValueError) as error:
        evaluator._ensure_model()
    assert error.value is fixture.state.error
    assert names(fixture)[-1] == failure and evaluator._model is None
    metadata = evaluator._load_metadata["stages"]
    assert set(metadata) == {"cpu_prepare", *stages}
    assert metadata[stages[-1]]["status"] == "failed"
    assert metadata["cpu_prepare"]["status"] == (
        "completed" if failure in {"eval", "to"} else "failed")


def test_essential_key_validation_stays_before_state_loading(fixture):
    fixture.state.expected["essential.missing"] = object()
    evaluator = fixture.module.ESMFoldEvaluator(model_name=str(fixture.checkpoint), device="cpu")
    with pytest.raises(RuntimeError, match="essential.missing"):
        evaluator._ensure_model()
    assert names(fixture) == ["torch_load", "model_constructor", "state_dict"]
    assert "load_state_dict" not in evaluator._load_metadata["stages"]


def native_loader(fixture, monkeypatch, device="cuda:2"):
    def handler(settings, loader, **kwargs):
        assert isinstance(loader, StagedLoader)
        assert kwargs["torch_device"] == (device or "auto")
        assert kwargs["lifecycle"]["backend"] == "esmfold"
        assert kwargs["lifecycle"]["weights_loaded"] is None
        assert kwargs["lifecycle"]["gpu_resident"] is None
        return loader

    monkeypatch.setattr(model_execution, "kernel_handler", handler)
    settings = {"model_name": str(fixture.checkpoint), "device": device,
                "_initial_random_state": "opaque", "_provider_request": "opaque"}
    return native_daemons._esmfold_factory(settings), settings


class FakeTensor:
    """Only host descriptors are supported; tensor operations must never run."""

    def __init__(self, device, dtype, numel, element_size):
        self.device = device
        self.dtype = dtype
        self._numel = numel
        self._element_size = element_size

    def numel(self):
        return self._numel

    def element_size(self):
        return self._element_size

    def __getattr__(self, name):
        raise AssertionError(f"Inventory attempted tensor operation {name}")


@pytest.mark.parametrize("moves_tensors", [True, False])
def test_inventory_is_rechecked_after_to_and_before_native_ready(fixture, monkeypatch, moves_tensors):
    parameter = FakeTensor("cpu", "torch.bfloat16", 7, 2)
    buffer = FakeTensor("cpu", "torch.int64", 3, 8)
    observations = []

    def parameters(model):
        observations.append(("parameters", parameter.device))
        return iter([("weight", parameter)])

    def buffers(model):
        observations.append(("buffers", buffer.device))
        return iter([("count", buffer)])

    original_to = fixture.Model.to

    def to(model, device):
        result = original_to(model, device)
        observations.append(("to", device))
        if moves_tensors:
            parameter.device = buffer.device = device
        return result

    monkeypatch.setattr(fixture.Model, "named_parameters", parameters, raising=False)
    monkeypatch.setattr(fixture.Model, "named_buffers", buffers, raising=False)
    monkeypatch.setattr(fixture.Model, "to", to)
    actual_device = "cuda:2" if moves_tensors else "cpu"

    def boundary(model):
        assert observations[-2:] == [("parameters", actual_device), ("buffers", actual_device)]
        observations.append(("boundary", model.device))
        return lambda value: value, lambda value: value, lambda value: value

    monkeypatch.setattr(esmfold_stages, "native_encoding_boundary", boundary)
    loader, settings = native_loader(fixture, monkeypatch)
    prepared = loader.prepare(settings)
    cpu_state = prepared[0]._load_metadata["model_state"]
    assert cpu_state["weights_loaded"] is True and cpu_state["gpu_resident"] is False
    assert names(fixture) == ["torch_load", "model_constructor", "state_dict", "load_state_dict"]
    fixture.state.phase = "device_placement"
    rng = random.getstate()
    _, metadata = loader.place(prepared)
    assert random.getstate() == rng
    final_state = metadata["model_state"]
    assert final_state is metadata["load_metadata"]["model_state"]
    assert final_state["weights_loaded"] is True
    assert final_state["gpu_resident"] is moves_tensors
    assert final_state["parameters"]["by_device_dtype"] == [{
        "device": actual_device, "dtype": "torch.bfloat16", "tensor_count": 1, "numel": 7, "bytes": 14,
    }]
    assert final_state["buffers"]["bytes"] == 24
    assert cpu_state["parameters"]["by_device_dtype"][0]["device"] == "cpu"
    assert names(fixture)[-2:] == ["eval", "to"]
    assert observations == [("parameters", "cpu"), ("buffers", "cpu"),
                            ("to", "cuda:2"), ("parameters", actual_device),
                            ("buffers", actual_device), ("boundary", "cuda:2")]


@pytest.mark.parametrize("failure_phase", ["cpu_prepare", "device_placement"])
def test_inventory_errors_prevent_ready_and_propagate(fixture, monkeypatch, failure_phase):
    def parameters(model):
        if fixture.state.phase == failure_phase:
            raise fixture.state.error
        return iter([("weight", FakeTensor("cpu", "torch.float32", 2, 4))])

    monkeypatch.setattr(fixture.Model, "named_parameters", parameters, raising=False)
    monkeypatch.setattr(esmfold_stages, "native_encoding_boundary",
                        lambda model: pytest.fail("Inventory failure must prevent ready"))
    loader, settings = native_loader(fixture, monkeypatch)
    if failure_phase == "cpu_prepare":
        with pytest.raises(ValueError) as error:
            loader.prepare(settings)
    else:
        prepared = loader.prepare(settings)
        fixture.state.phase = failure_phase
        with pytest.raises(ValueError) as error:
            loader.place(prepared)
        assert prepared[0]._model is None
    assert error.value is fixture.state.error

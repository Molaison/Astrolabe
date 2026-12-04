import random
import os
import threading
import numpy as np
import pytest

from astrolabe.model_execution import (
    capture_random_state,
    kernel_handler,
    restore_random_state,
    reset_remote_random_state,
)
from astrolabe import model_execution


def test_real_cpu_clients_serialize_caller_rng_transfer(tmp_path):
    (tmp_path / "rng_fixture.py").write_text(
        "import random\nfrom astrolabe.model_execution import kernel_handler\n"
        "def factory(settings):\n"
        "    return kernel_handler(settings, lambda cfg: (lambda payload: random.random(), {}))\n",
        encoding="utf-8")
    env = {"PYTHONPATH": str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "CUDA_VISIBLE_DEVICES": ""}
    clients = []
    pids = []
    try:
        for name in ("a", "b"):
            client = model_execution.NativeModelClient(name, "rng_fixture:factory", {},
                                                       env=env, startup_timeout=20)
            clients.append(client)
            pids.append(client.pid)
        random.seed(827)
        before = capture_random_state()
        reference = random.Random()
        reference.setstate(before["python"])
        expected = [reference.random(), reference.random()]
        gate = threading.Barrier(2)
        values = []
        errors = []
        def request(client):
            try:
                gate.wait(timeout=5)
                values.append(client.request({}))
            except BaseException as error:
                errors.append(error)
        threads = [threading.Thread(target=request, args=(client,)) for client in clients]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert sorted(values) == sorted(expected)
        assert capture_random_state()["python"] == reference.getstate()
    finally:
        for client in clients:
            client.shutdown()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_failure_returns_advanced_random_state_without_repeating_the_kernel():
    np.random.seed(13)
    state = capture_random_state()
    handler = kernel_handler({}, lambda settings: (lambda payload: (_ for _ in ()).throw(ValueError("bad input")), {}))
    failed = handler({"operation": "infer", "payload": {}, "random_state": state})
    assert failed["ok"] is False and failed["error_type"] == "ValueError"
    restore_random_state(failed["random_state"])


def test_remote_cuda_continues_after_constructor_interleaving_and_failure(monkeypatch):
    import torch

    reset_remote_random_state()
    active = {"process": "parent"}
    device_generators = {name: torch.Generator() for name in ("one", "two")}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: active["process"] != "parent")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [
        device_generators[active["process"]].get_state()
    ])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states:
        device_generators[active["process"]].set_state(states[0]))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed:
        device_generators[active["process"]].manual_seed(seed))
    torch.set_rng_state(torch.Generator().manual_seed(17).get_state())
    reference = torch.Generator().manual_seed(17)
    def draw():
        return torch.rand(1, generator=device_generators[active["process"]]).item()
    def loader(settings):
        assert draw() == torch.rand(1, generator=reference).item()
        def infer(payload):
            value = draw()
            if payload.get("fail"):
                raise ValueError("after CUDA draw")
            return value
        return infer, {}
    handlers = {}
    try:
        for name in ("one", "two"):
            state = capture_random_state()
            active["process"] = name
            handlers[name] = kernel_handler({"_initial_random_state": state}, loader)
            description = handlers[name]({"operation": "describe"})
            active["process"] = "parent"
            restore_random_state(description["random_state"])
        for name, fail in (("one", False), ("two", True), ("one", False)):
            state = capture_random_state()
            active["process"] = name
            response = handlers[name]({"operation": "infer", "random_state": state,
                                       "payload": {"fail": fail}})
            expected = torch.rand(1, generator=reference).item()
            assert response["ok"] is (not fail)
            if not fail:
                assert response["result"] == expected
            active["process"] = "parent"
            restore_random_state(response["random_state"])
    finally:
        reset_remote_random_state()

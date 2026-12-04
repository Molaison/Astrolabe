"""Loading split keeps admission, RNG consumption and request narrowing real."""
from contextlib import contextmanager
import pytest

from astrolabe import model_execution as execution
from astrolabe.runtime.loading import StagedLoader


def test_cpu_prepare_failure_never_takes_gpu_lease_or_registers_model(monkeypatch):
    events = []

    class Client:
        socket_path = "/fixture/shared-broker"

        @contextmanager
        def lease(self, **request):
            events.append(request["resource"])
            yield None

        def register_model(self, *args, **kwargs):
            pytest.fail("Failed preparation cannot register ready weights")

    monkeypatch.setattr(execution, "_resource_client", lambda: Client())
    def fail(settings):
        raise ValueError("bad weights")
    with pytest.raises(ValueError, match="bad weights"):
        execution.kernel_handler({}, StagedLoader(fail, lambda x: pytest.fail("placed")),
                                 lifecycle={"ram_bytes": 30})
    assert events == ["cpu"]


@pytest.mark.parametrize("failure", ["request_id", "model_id", "missing_runtime", "rng"])
def test_unverifiable_executed_response_quarantines_borrowed_owner_without_replay(monkeypatch, failure):
    import threading

    calls, quarantine = [], []
    class Owner:
        def request(self, request):
            calls.append(request)
            response = {"ok": True, "result": 1, "random_state": {},
                        "runtime": {"request_id": request["runtime_request_id"],
                                    "model_id": "expected-model"}}
            if failure == "request_id":
                response["runtime"]["request_id"] = "another-request"
            if failure == "model_id":
                response["runtime"]["model_id"] = "another-model"
            if failure == "missing_runtime":
                response.pop("runtime")
            return response

        def quarantine(self):
            quarantine.append(True)

    client = execution.NativeModelClient.__new__(execution.NativeModelClient)
    client._transfer_rng = True
    client.owner, client._request_lock = Owner(), threading.RLock()
    client.metadata = {"runtime_lifecycle": {"model_id": "expected-model"}}
    if failure == "rng":
        def reject(state):
            raise ValueError("invalid executed RNG continuation")
        monkeypatch.setattr(execution, "restore_random_state", reject)
    with pytest.raises((RuntimeError, ValueError)):
        client.request({})
    assert len(calls) == 1
    assert quarantine == [True]


def test_actual_kernel_and_broker_transfer_at_preparation_budget_without_headroom(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from astrolabe.runtime.admission import ResourceBroker, ResourceClient

    monkeypatch.setattr(execution, "_kernel_random_scope",
                        lambda *args, **kwargs: nullcontext())
    # Synthetic bytes exercise the actual RPC capacity boundary, not physical RAM.
    broker = ResourceBroker({
        "devices": [], "cpu_slots": 2, "ram_bytes": 40, "output_bytes": 100,
        "socket_dir": str(tmp_path), "shutdown_timeout": 2,
    }, sampler=lambda: []).start()
    client = ResourceClient(broker.socket_path)
    metadata = None
    try:
        def prepare(settings):
            assert client.snapshot()["ram_bytes"] == 30
            return "prepared weights"
        def place(value):
            snapshot = client.snapshot()
            assert value == "prepared weights"
            assert snapshot["resident_ram_bytes"] == 30
            assert snapshot["transient_ram_bytes"] == 0
            return lambda payload: payload, {"device": "cpu"}
        handler = execution.kernel_handler(
            {}, StagedLoader(prepare, place), torch_device="cpu",
            lifecycle={"resident_ram_bytes": 10, "scratch_ram_bytes": 20})
        metadata = handler({"operation": "describe"})["metadata"]
        snapshot = client.snapshot()
        assert metadata["split_loading"] is True
        assert snapshot["resident_models"] == 1
        assert snapshot["resident_ram_bytes"] == 10
        assert snapshot["active"] == 0
        assert snapshot["pending"] == 0
    finally:
        # Test owns no scientific model or real device allocation.
        for model in client.snapshot()["models"]:
            client.unregister_model(model["model_id"])
        broker.close()

"""CPU-only pool contracts; real bounded transport, fake scientific loading."""

from copy import deepcopy
import os
import random
import pytest

from astrolabe.runtime.model_daemon import (
    DaemonSpec,
    LocalModelOwner,
    RequestOutcomeUnknown,
    model_identity,
)
from astrolabe.runtime.model_execution import register_model_owner
from astrolabe.runtime.model_pool import (
    LifecycleDependencyError, get_local_model_pool, import_lifecycle_dependency,
    local_model_pool, pool_owns_registration,
)


def initial_state():
    # Serialized capture shapes, without importing NumPy/Torch or probing CUDA.
    return {"python": random.Random(71).getstate(),
            "numpy": ["MT19937", [17, 29, 31], 3, 0, 0.0],
            "torch": [2, 4, 6, 8], "torch_seed": 71, "cuda_seed": 71}


def full_state(state=None, *, cuda=None, visibility="GPU-A,GPU-B"):
    state = deepcopy(initial_state() if state is None else state)
    state.pop("cuda_seed", None)
    state["cuda"] = deepcopy([[11, 12], [21, 22]] if cuda is None else cuda)
    state["cuda_visible_devices"] = visibility
    return state


def spec_for(state=None, **settings):
    return DaemonSpec("esmfold", "cpu_pool_fixture:make",
                      dict(settings, _initial_random_state=deepcopy(
                          initial_state() if state is None else state)),
                      max_frame_bytes=32768)


class FakeOwner(LocalModelOwner):
    """Reuse LocalModelOwner.request/_copy_message; fake only its loader."""

    def __init__(self, spec, factory, **kwargs):
        self.spec = spec
        self.pid = os.getpid()
        self.identity = model_identity(spec)
        self._closed = False
        self.shutdown_calls = 0
        self.request_calls = 0
        self.describe_calls = 0
        self.fail = None
        self.factory = factory
        self.output_buffer = [0, 0]
        self.registered_to_pool = pool_owns_registration(self)
        if not self.registered_to_pool:
            register_model_owner(self)
        factory.owners.append(self)
        if factory.construction_error:
            raise RuntimeError("construction failed after registration")
        self.description = {
            "ok": True,
            "metadata": {"runtime_lifecycle": {
                "loader_count": 1, "model_id": f"cpu-model-{len(factory.owners)}",
                "pid": self.pid}},
            "random_state": deepcopy(factory.postinit),
        }
        if factory.transition is not None:
            self.description["metadata"]["initialization_transition"] = deepcopy(
                factory.transition)
        self.handle = self._handle

    def _handle(self, request):
        self.request_calls += 1
        if self.fail is not None:
            if isinstance(self.fail, BaseException):
                raise self.fail
            return self.fail
        if request["operation"] == "describe":
            self.describe_calls += 1
            if self.factory.describe_error:
                raise RequestOutcomeUnknown("describe outcome unknown")
            return self.description
        self.last_request = request
        payload = request["payload"]
        payload["nested"]["labels"].append("kernel")
        self.output_buffer[:] = [payload["value"], payload["value"] + 1]
        return {"ok": True, "result": self.output_buffer,
                "random_state": request["random_state"]}

    def shutdown(self):
        self.shutdown_calls += 1
        if self.factory.shutdown_error:
            raise RuntimeError("shutdown failed")
        super().shutdown()


class Factory:
    def __init__(self):
        self.owners = []
        self.transition = None
        self.postinit = full_state(cuda=[[91, 92], [93, 94]])
        self.postinit["torch"] = [5, 7, 9, 11]
        self.construction_error = False
        self.describe_error = False
        self.shutdown_error = False

    def __call__(self, spec, **kwargs):
        return FakeOwner(spec, self, **kwargs)


def acquire(pool, factory, spec=None, *, identity="identity-A", **kwargs):
    return pool.acquire(spec or spec_for(), factory, kwargs, identity)


@pytest.fixture
def factory(monkeypatch):
    # Environment names are scope data only. No socket or GPU is touched.
    monkeypatch.setenv("ASTROLABE_RESOURCE_SOCKET", "/cpu-pool-fixture/broker.sock")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B")
    assert get_local_model_pool() is None
    result = Factory()
    yield result
    assert get_local_model_pool() is None






def transition_proof(factory):
    return {"before": initial_state(), "cuda_before_place": full_state(),
            "after": deepcopy(factory.postinit)}




def test_changed_asset_content_changes_real_identity_and_cannot_reuse(factory, tmp_path):
    asset = tmp_path / "dummy-weights.txt"
    asset.write_text("synthetic asset A")
    spec = spec_for(weight_path=str(asset))
    before = model_identity(spec)
    with local_model_pool() as pool:
        acquire(pool, factory, spec, identity=before)
        asset.write_text("synthetic asset B")
        after = model_identity(spec)
        assert before != after
        assert acquire(pool, factory, spec, identity=after) is None
        assert len(factory.owners) == 1


def infer_request(value):
    return {"operation": "infer", "payload": {"value": value, "nested": {"labels": ["caller"]}},
            "random_state": initial_state()}


@pytest.mark.parametrize("failure", [
    RuntimeError("request failed"), RequestOutcomeUnknown("outcome unknown"),
    {"ok": False, "error": "failed"}, None,
])
def test_failed_or_unknown_request_never_retries_or_replaces(factory, failure):
    with local_model_pool(max_models=2) as pool:
        borrowed = acquire(pool, factory)
        real = factory.owners[0]
        if failure is None:
            real.handle = lambda request: None
        else:
            real.fail = failure
        calls = real.request_calls
        if isinstance(failure, BaseException) or failure is None:
            error_type = type(failure) if failure is not None else TypeError
            with pytest.raises(error_type):
                borrowed.request(infer_request(1))
        else:
            assert borrowed.request(infer_request(1)) == failure
        assert real.request_calls == calls + (failure is not None)
        with pytest.raises(RuntimeError, match="quarantined"):
            acquire(pool, factory, identity="another-identity")
        with pytest.raises(RuntimeError, match="quarantined"):
            borrowed.request(infer_request(2))
        assert len(factory.owners) == 1
    assert real.shutdown_calls == 1






def test_reentrant_execution_cannot_acquire_or_close_residency(factory):
    with local_model_pool() as pool:
        borrowed = acquire(pool, factory)
        real = factory.owners[0]
        def reentrant(request):
            with pytest.raises(RuntimeError, match="reentrant"):
                acquire(pool, factory)
            with pytest.raises(RuntimeError, match="during model execution"):
                pool.close()
            assert real.shutdown_calls == 0
            return {"ok": True, "result": 5}
        real.handle = reentrant
        assert borrowed.request(infer_request(1))["result"] == 5
        assert not pool.metadata["quarantined"]

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from runpy import run_path
from types import MappingProxyType, SimpleNamespace
import uuid

base = run_path(str(Path(__file__).with_name("01_cpu_stage_replay.py")))
execution = base["execution"]
daemon = base["daemon"]
FakeLease = base["FakeLease"]
FakeClient = base["FakeClient"]
EvaluatorStages = base["EvaluatorStages"]
capture_random_state = base["capture_random_state"]
kernel_handler = base["kernel_handler"]
request = base["request"]

from astrolabe.runtime.admission import AdmissionError, BrokerClosed
import astrolabe.runtime.admission as admission_module
import astrolabe.runtime.evaluation as runtime_evaluation

# This control deliberately drives the request-local public handler with a fake
# broker. Do not relax the production startup qualification gate.
runtime_evaluation.require_private_evaluator_owner = lambda *_args, **_kwargs: None


class ReleaseLease(FakeLease):
    def __init__(self, client, lease_request):
        super().__init__(client, lease_request)
        self._unconfirmed = False
        self._finish_error = None
        self.finish_attempts = 0

    @property
    def finish_unconfirmed(self):
        return self._unconfirmed

    @property
    def finish_error(self):
        return self._finish_error

    def finish(self, error=None, oom=False):
        self.finish_attempts += 1
        if (self.request["phase"] == self.client.fail_phase
                and not self._unconfirmed):
            self._unconfirmed = True
            self._finish_error = BrokerClosed("controlled broker disconnect during finish")
            self.client.events.append(("finish_unconfirmed", self.request["phase"]))
            raise self._finish_error
        return super().finish(error=error, oom=oom)

    def __exit__(self, exc_type, exc, tb):
        # Model the former CPU context-manager behavior that swallowed broker
        # release errors on exception exit; the owner must still inspect lease state.
        try:
            return super().__exit__(exc_type, exc, tb)
        except AdmissionError:
            return False


class ReleaseClient(FakeClient):
    def __init__(self, fail_phase=None):
        super().__init__()
        self.fail_phase = fail_phase

    def lease(self, **lease_request):
        return ReleaseLease(self, lease_request)


def make_cpu_handler(client, *, fail_infer=False):
    def execute(value):
        if fail_infer:
            raise RuntimeError("controlled known inference failure")
        return value["value"] + 1

    stages = EvaluatorStages(
        prepare=lambda value: value, execute=execute, finalize=lambda value: value,
        resource="cpu", prepare_resource="cpu", finalize_resource="cpu",
        request_local_rng=True,
    )
    execution._resource_client = lambda: client
    lifecycle = {"backend": "alphafold3", "device": "cpu",
                 "resource": "cpu", "request_local_rng": True}
    return kernel_handler(
        {}, lambda _settings: (stages, {"backend": "alphafold3", "device": "cpu"}),
        lifecycle=lifecycle,
    )


def infer_request(value=1):
    return {"operation": "infer", "payload": {"value": value},
            "random_state": capture_random_state(),
            "runtime_request_id": uuid.uuid4().hex}


# A successful finish leaves the owner ready and produces the normal result.
normal_client = ReleaseClient()
normal_handler = make_cpu_handler(normal_client)
normal = normal_handler(infer_request())
assert normal["ok"] and normal["result"] == 2, normal
assert normal_handler.describe_snapshot()["runtime_lifecycle"]["state"] == "ready"
normal_handler.close()

# Stage release uncertainty is a resource-lifecycle failure, not unknown science.
stage_client = ReleaseClient(fail_phase="infer")
stage_handler = make_cpu_handler(stage_client)
stage_reply = stage_handler(infer_request())
stage_lifecycle = stage_reply["runtime"]["lifecycle"]
assert stage_reply["ok"] is False and stage_reply["outcome_unknown"] is False
assert stage_reply["error_type"] == "BrokerClosed"
assert stage_lifecycle["state"] == "quarantined"
assert stage_lifecycle["quarantine_reason"] == "broker_release_unconfirmed"
assert stage_lifecycle["quarantine_phase"] == "infer"
failed_stage_lease = next(x for x in stage_client.leases if x.request["phase"] == "infer")
assert failed_stage_lease.finish_attempts == 1 and failed_stage_lease.finish_unconfirmed
lease_count = len(stage_client.leases)
try:
    stage_handler(infer_request(2))
except execution.EvaluatorRequestCancelled as error:
    assert "quarantined" in str(error)
else:
    raise AssertionError("quarantined owner accepted another request")
assert len(stage_client.leases) == lease_count, "refused request attempted another broker admission"
stage_handler.close()

# Capacity reservation release uncertainty also quarantines without retrying finish.
capacity_client = ReleaseClient(fail_phase="evaluation_host_memory")
capacity_handler = make_cpu_handler(capacity_client)
capacity_reply = capacity_handler(infer_request())
capacity_lifecycle = capacity_reply["runtime"]["lifecycle"]
assert capacity_reply["ok"] is False and capacity_reply["outcome_unknown"] is False
assert capacity_reply["error_type"] == "BrokerClosed"
assert capacity_lifecycle["state"] == "quarantined"
assert capacity_lifecycle["quarantine_phase"] == "evaluation_host_memory"
failed_capacity = next(x for x in capacity_client.leases
                       if x.request["phase"] == "evaluation_host_memory")
assert failed_capacity.finish_attempts == 1 and failed_capacity.finish_unconfirmed
capacity_handler.close()

# A known inference exception still attempts stage finish; uncertain finish fences owner.
known_client = ReleaseClient(fail_phase="infer")
known_handler = make_cpu_handler(known_client, fail_infer=True)
known_reply = known_handler(infer_request())
assert known_reply["ok"] is False and known_reply["outcome_unknown"] is False
assert known_reply["error_type"] == "BrokerClosed"
assert known_reply["runtime"]["lifecycle"]["state"] == "quarantined"
known_stage = next(x for x in known_client.leases if x.request["phase"] == "infer")
assert known_stage.finish_attempts == 1 and known_stage.finish_unconfirmed
known_handler.close()

# The native lease context propagates a release failure instead of swallowing it.
class ClosedConnection:
    def settimeout(self, _timeout):
        pass

    def sendall(self, _payload):
        pass

    def recv(self, _size):
        raise EOFError("controlled broker EOF")

    def close(self):
        pass


def reject_broker_reply(_reply):
    raise EOFError("controlled broker disconnect")


native_lease = admission_module.Lease(
    SimpleNamespace(frame=1024, _check=reject_broker_reply), {"resource": "cpu"})
native_lease.token = "controlled-token"
native_lease._conn = ClosedConnection()
try:
    native_lease.__exit__(RuntimeError, RuntimeError("known stage error"), None)
except BrokerClosed:
    assert native_lease.finish_unconfirmed
    assert isinstance(native_lease.finish_error, BrokerClosed)
else:
    raise AssertionError("native lease swallowed unconfirmed CPU finish")


def reject_rpc(_request):
    raise ConnectionResetError("controlled reconnect failure")


rpc_lease = admission_module.Lease(
    SimpleNamespace(frame=1024, _rpc=reject_rpc), {"resource": "cpu"})
rpc_lease.token = "controlled-token"
try:
    rpc_lease.finish()
except BrokerClosed:
    assert rpc_lease.finish_unconfirmed
    assert isinstance(rpc_lease.finish_error, BrokerClosed)
else:
    raise AssertionError("native reconnect finish did not report BrokerClosed")

# OwnedModelDaemon preserves queue/failure metadata on immutable Mapping results.
for failed in (False, True):
    client = daemon.OwnedModelDaemon.__new__(daemon.OwnedModelDaemon)
    client._attached = True
    client._startup_request_complete = True
    client.request_timeout = None
    client._start = lambda: None
    result = MappingProxyType({"ok": not failed, "status": "kept"})
    client._exchange = lambda _request, timeout, value=result: {
        "result": value, "queue_sequence": 41, "request_id": "outer-id",
    }
    value = client.request({"_queue_receipt": MappingProxyType({"client_sequence": 7})})
    assert isinstance(value, Mapping) and value["status"] == "kept"
    assert value["queue_sequence"] == 41
    if failed:
        assert value["daemon_request_id"] == "outer-id"

unchanged = MappingProxyType({"ok": True, "queue_sequence": 41, "status": "stable"})
client = daemon.OwnedModelDaemon.__new__(daemon.OwnedModelDaemon)
client._attached = True
client._startup_request_complete = True
client.request_timeout = None
client._start = lambda: None
client._exchange = lambda *_args, **_kwargs: {"result": unchanged, "queue_sequence": 41}
assert client.request({"_queue_receipt": MappingProxyType({"client_sequence": 7})}) is unchanged

complete_failure = MappingProxyType({
    "ok": False, "queue_sequence": 41, "status": "failed",
    "daemon_request_id": "outer-id", "daemon_generation": "g",
    "daemon_identity": "identity", "daemon_sequence": 41, "client_sequence": 7,
    "evaluation_request_id": "eval-id", "input_identity": "input-id",
    "seed": 17, "device": "cpu",
})
client._exchange = lambda *_args, **_kwargs: {
    "result": complete_failure, "queue_sequence": 41, "request_id": "outer-id",
    "generation": "g", "identity": "identity", "client_sequence": 7,
    "evaluation_request_id": "eval-id", "input_identity": "input-id",
    "seed": 17, "device": "cpu",
}
assert client.request({"_queue_receipt": MappingProxyType({"client_sequence": 7})}) is complete_failure

print("PASS normal release remains ready; stage/capacity release uncertainty quarantines without outcome_unknown or retry")
print("PASS quarantined public handle refuses next request before broker admission")
print("PASS known inference failure still finishes once; uncertain finish fences owner")
print("PASS native CPU lease context and reconnect path expose BrokerClosed finish state")
print("PASS immutable Mapping responses retain metadata and are copied only when supplementation is needed")

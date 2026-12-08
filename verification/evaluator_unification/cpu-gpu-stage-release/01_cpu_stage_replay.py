from __future__ import annotations

from concurrent.futures import Future
from collections.abc import Mapping
from pathlib import Path
import socket
from threading import Event, Lock, Thread
from types import SimpleNamespace
import sys
from types import ModuleType
import uuid

import astrolabe.runtime.model_daemon as daemon
import astrolabe.runtime.model_execution as execution
from astrolabe.evaluators.af3_pipeline import evaluator_stages
from astrolabe.evaluators.inference_pipeline import Pending, Stage
from astrolabe.runtime.model_execution import EvaluatorStages, capture_random_state, kernel_handler

# Exercise the owned AF3 pipeline without importing its optional model stack.
wrapper = ModuleType("astrolabe.evaluators.wrappers.alphafold3")
wrapper.service_model_settings = lambda _config: {}
sys.modules[wrapper.__name__] = wrapper


class FakeLease:
    def __init__(self, client, request):
        self.client = client
        self.request = request
        self.token = uuid.uuid4().hex
        self.device = "GPU-CPU-CONTROL" if request["resource"] == "gpu" else None
        self.finished = False
        self.cancelled = False
        self.exited = False

    def __enter__(self):
        self.client.leases.append(self)
        self.client.events.append(("enter", self.request["phase"]))
        return self

    def finish(self, error=None, oom=False):
        if self.cancelled:
            raise AssertionError("finished a cancelled lease")
        self.client.events.append(("late_finish" if self.exited else "finish",
                                   self.request["phase"]))
        if not self.finished:
            self.finished = True
            self.client.finishes.append((self.request, None if error is None else type(error).__name__))

    def cancel(self):
        self.client.events.append(("cancel", self.request["phase"]))
        self.cancelled = True
        self.client.cancels.append(self.request)

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        self.client.events.append(("exit", self.request["phase"]))
        if not self.finished and not self.cancelled:
            if exc is not None and self.request["resource"] == "gpu":
                self.cancel()
            else:
                self.finish(error=exc)


class FakeClient:
    def __init__(self):
        self.socket_path = "/tmp/fake-resource.sock"
        self.leases = []
        self.finishes = []
        self.cancels = []
        self.models = []
        self.events = []

    def lease(self, **request):
        return FakeLease(self, request)

    def register_model(self, model_id, **kwargs):
        self.models.append((model_id, kwargs))


class Config(dict):
    __getattr__ = dict.__getitem__


class FakeRunner:
    def __init__(self, extraction_entered=None, release_extraction=None, fail_upload=False,
                 fail_extraction=False):
        self._model_config = SimpleNamespace(global_config=SimpleNamespace())
        self._device = SimpleNamespace(platform="gpu")
        self.order = []
        self.extraction_entered = extraction_entered
        self.release_extraction = release_extraction
        self.materialized_items = []
        self.fail_upload = fail_upload
        self.fail_extraction = fail_extraction

    def extract_structures(self, batch, result, target_name):
        if self.fail_extraction:
            raise RuntimeError("controlled CPU extraction failure")
        return {"id": batch["id"], "result": result,
                "target_name": target_name}

    def inference_stages(self, rng_key, *, target_name=None):
        def features(batch):
            self.order.append((batch["id"], "features"))
            return {"batch": batch, "cleaned": batch["features"]}

        def upload(item):
            self.order.append((item["batch"]["id"], "upload"))
            item["device_features"] = item.pop("cleaned")
            done = Future()
            if self.fail_upload:
                done.set_exception(RuntimeError("upload completion unknown"))
            else:
                done.set_result(None)
            return Pending(item, done, item["batch"])

        def model(item):
            key = item["batch"]["id"]
            self.order.append((key, "model"))
            item["device_result"] = (key, item["device_features"])
            done = Future()
            done.set_result(None)
            return Pending(item, done, item["device_features"])

        def materialize(item):
            key = item["batch"]["id"]
            self.order.append((key, "materialize"))
            result = item.pop("device_result")
            item.pop("device_features", None)
            item.pop("rng_key", None)
            self.materialized_items.append(item)
            return item["batch"], {"host_result": result}

        def extract(pair):
            key = pair[0]["id"]
            self.order.append((key, "extract"))
            if key == "first" and self.extraction_entered is not None:
                self.extraction_entered.set()
                if not self.release_extraction.wait(5):
                    raise TimeoutError("controlled extraction was not released")
            return {"id": key, "result": pair[1]["host_result"]}

        stages = [Stage("af3_features", "cpu", features),
                  Stage("af3_upload", "transfer", upload),
                  Stage("af3_model", "gpu", model),
                  Stage("af3_materialize", "cpu", materialize)]
        if target_name is not None:
            stages.append(Stage("af3_extract", "cpu", extract))
        return tuple(stages)


def request(payload):
    if not isinstance(payload, dict):
        payload = {"value": payload}
    return {"operation": "infer", "payload": payload,
            "random_state": capture_random_state(),
            "runtime_request_id": uuid.uuid4().hex}


def make_handler(stages, client, *, lifecycle=None, backend="alphafold3", device="cuda:0"):
    execution._resource_client = lambda: client
    return kernel_handler({}, lambda _: (stages, {"backend": backend, "device": device}),
                          lifecycle=lifecycle or {"backend": backend, "device": device,
                                                  "request_local_rng": False})


# AF3 construction follows the service's pre-load setting and keeps the default
# shared-runner path on the process-global RNG fence.
runner = FakeRunner()
ordinary = evaluator_stages(runner, adaptive={"enabled": False})
assert ordinary.request_local_rng is False
resident_config = Config(model_dir="/fake", flash_attention_implementation="none",
                          num_samples=1, num_recycles=1, save_embeddings=False,
                          _service_settings={"concurrency_mode": "resident"})
resident = evaluator_stages(runner, resident_config, adaptive={"enabled": False})
assert resident.request_local_rng is True
adaptive_resident = evaluator_stages(runner, resident_config, adaptive={"enabled": True})
assert adaptive_resident.request_local_rng is True
try:
    make_handler(resident, FakeClient(), lifecycle={"backend": "alphafold3",
                                                     "device": "cuda:0",
                                                     "request_local_rng": False})
except ValueError as error:
    assert "pre-load owner declaration" in str(error)
else:
    raise AssertionError("resident AF3 did not reject a pre/post-load RNG mismatch")

# Actual AF3 host_prepare/upload/model/materialize/host_finalize path with two
# distinct payloads. Completion and result identity stay attached per request.
client = FakeClient()
stages = evaluator_stages(runner, adaptive={"enabled": False})
handler = make_handler(stages, client)
outputs = []
for identity, features in (("first", "feature-A"), ("second", "feature-B")):
    payload = {"model": "alphafold3", "rng_key": f"key-{identity}",
               "features": {"id": identity, "features": features},
               "target_name": "target"}
    response = handler(request(payload))
    assert response["ok"] is True, response
    outputs.append(response["result"])
assert [value["id"] for value in outputs] == ["first", "second"]
assert [value["result"][1] for value in outputs] == ["feature-A", "feature-B"]
for identity in ("first", "second"):
    assert [stage for item, stage in runner.order if item == identity] == [
        "features", "upload", "model", "materialize", "extract"]
assert sum(1 for lease_request, error in client.finishes
           if lease_request["phase"] == "evaluation_memory" and error is None) == 2
assert all("device_features" not in item and "device_result" not in item
           and "rng_key" not in item for item in runner.materialized_items)
assert all("value" not in item and "stages" not in item
           for item in runner.materialized_items)

# CPU-only compatibility extraction does not acquire GPU capacity, while the
# same AF3 stages retain GPU admission for ordinary prediction.
extract_runner = FakeRunner()
extract_stages = evaluator_stages(extract_runner, allow_extraction=True,
                                  adaptive={"enabled": False})
extract_client = FakeClient()
extract_handler = make_handler(extract_stages, extract_client)
extract_reply = extract_handler(request({
    "operation": "extract_structures", "batch": {"id": "extract-only"},
    "result": {"host_result": "host"}, "target_name": "target"}))
assert extract_reply["ok"] is True and extract_reply["result"]["id"] == "extract-only"
assert not any(lease.request["resource"] == "gpu"
               and lease.request["phase"] == "evaluation_memory"
               for lease in extract_client.leases)
predict_client = FakeClient()
predict_handler = make_handler(extract_stages, predict_client)
predict_reply = predict_handler(request({
    "model": "alphafold3", "rng_key": "key-predict",
    "features": {"id": "predict", "features": "feature"},
    "target_name": "target"}))
assert predict_reply["ok"] is True
assert any(lease.request["resource"] == "gpu"
           and lease.request["phase"] == "evaluation_memory"
           for lease in predict_client.leases)
failed_extract_runner = FakeRunner(fail_extraction=True)
failed_extract_client = FakeClient()
failed_extract_handler = make_handler(
    evaluator_stages(failed_extract_runner, allow_extraction=True,
                     adaptive={"enabled": False}), failed_extract_client)
failed_extract_reply = failed_extract_handler(request({
    "operation": "extract_structures", "batch": {"id": "extract-failure"},
    "result": {"host_result": "host"}, "target_name": "target"}))
assert failed_extract_reply["ok"] is False
assert failed_extract_reply["outcome_unknown"] is False
assert sum(1 for lease_request, _ in failed_extract_client.finishes
           if lease_request["phase"] == "finalize") == 1
assert not any(lease.request["resource"] == "gpu"
               and lease.request["phase"] == "evaluation_memory"
               for lease in failed_extract_client.leases)

# The same native stage contract also completes correctly for a CPU-backed
# owner, including the separated host-finalize callback.
cpu_runner = FakeRunner()
cpu_runner._device.platform = "cpu"
cpu_client = FakeClient()
cpu_stages = evaluator_stages(cpu_runner, adaptive={"enabled": False})
cpu_handler = make_handler(cpu_stages, cpu_client, device="cpu")
cpu_reply = cpu_handler(request({
    "model": "alphafold3", "rng_key": "key-cpu",
    "features": {"id": "cpu", "features": "cpu-feature"},
    "target_name": "target"}))
assert cpu_reply["ok"] is True and cpu_reply["result"]["result"][1] == "cpu-feature"
assert [stage for _, stage in cpu_runner.order] == [
    "features", "upload", "model", "materialize", "extract"]

# Concurrent resident requests prove CPU extraction is outside the serialized
# device slot: request two completes while request one's extraction is blocked.
class FakeController:
    def __init__(self, *_args, **_kwargs):
        self.settings = SimpleNamespace(max_concurrency=1)
        self.limit = 1
        self.lock = Lock()
    def start(self):
        pass
    def close(self):
        pass
    def quarantine(self):
        pass
    def snapshot(self):
        return {"limit": 1}
    def inference_slot(self):
        return self.lock

import astrolabe.runtime.evaluation as evaluation
evaluation.EvaluatorInferController = FakeController
extraction_entered, release_extraction = Event(), Event()
parallel_runner = FakeRunner(extraction_entered, release_extraction)
parallel_stages = evaluator_stages(parallel_runner, resident_config, adaptive={"enabled": False})
parallel_handler = make_handler(parallel_stages, None,
                                lifecycle={"backend": "alphafold3", "device": "cuda:0",
                                           "request_local_rng": True})
first_response = []
first_thread = Thread(target=lambda: first_response.append(parallel_handler(request({
    "model": "alphafold3", "settings": {}, "rng_key": "key-first",
    "features": {"id": "first", "features": "feature-A"},
    "target_name": "target"}))))
first_thread.start()
assert extraction_entered.wait(3), "first request did not reach CPU extraction"
second_response = parallel_handler(request({
    "model": "alphafold3", "settings": {}, "rng_key": "key-second",
    "features": {"id": "second", "features": "feature-B"},
    "target_name": "target"}))
release_extraction.set()
first_thread.join(3)
assert not first_thread.is_alive() and first_response[0]["ok"]
assert second_response["ok"] and second_response["result"]["id"] == "second"
parallel_handler.close()

# A completed inference followed by a GPU finalizer exception is a known
# ordinary failure, and both the child GPU lease and capacity reservation finish.
finish_client = FakeClient()
called = []
def failed_finalizer(_):
    called.append("finalize")
    raise RuntimeError("known finalize failure")
generic = EvaluatorStages(
    prepare=lambda value: value["value"],
    execute=lambda value: value + 1,
    finalize=failed_finalizer,
    resource="gpu", prepare_resource="cpu", finalize_resource="gpu",
    request_local_rng=False, host_prepare=lambda value: value,
)
known_handler = make_handler(generic, finish_client, backend="controlled")
known = known_handler(request(4))
assert known["ok"] is False and known["outcome_unknown"] is False, known
assert called == ["finalize"]
assert sum(1 for lease_request, error in finish_client.finishes
           if lease_request["phase"] == "evaluation_memory") == 1
assert any(lease_request["phase"] == "finalize" for lease_request, _ in finish_client.finishes)
finish_events = [event for event in finish_client.events if event[1] == "finalize"]
assert finish_events == [("enter", "finalize"), ("finish", "finalize"),
                         ("exit", "finalize")], finish_events

# Protenix-style finalize has the same stages signature and can return Pending
# directly. Failed completion is unknown; do not finish either GPU admission.
pending_client = FakeClient()
def pending_finalizer(value):
    completion = Future()
    completion.set_exception(RuntimeError("finalize completion failed"))
    return Pending(value, completion, value)
pending_stages = EvaluatorStages(
    prepare=lambda value: value["value"],
    execute=lambda value: value + 1,
    finalize=pending_finalizer,
    resource="gpu", prepare_resource="cpu", finalize_resource="gpu",
    request_local_rng=False, host_prepare=lambda value: value,
)
pending_handler = make_handler(pending_stages, pending_client, backend="protenix")
pending_reply = pending_handler(request(4))
assert pending_reply["ok"] is False and pending_reply["outcome_unknown"] is True
assert pending_handler.describe_snapshot()["runtime_lifecycle"]["state"] == "quarantined"
assert not any(phase == "evaluation_memory" for _, phase in pending_client.finishes)
assert not any(phase == "finalize" for _, phase in pending_client.finishes)
assert any(lease.request["phase"] == "finalize" and lease.cancelled
           for lease in pending_client.leases)

# CPU extraction failure after inference/materialization stays known and does
# not quarantine the owner.
host_finalize_client = FakeClient()
host_finalize_stages = EvaluatorStages(
    prepare=lambda value: value["value"], execute=lambda value: value + 1,
    finalize=lambda value: value, resource="gpu", prepare_resource="cpu",
    finalize_resource="gpu", host_prepare=lambda value: value,
    host_finalize=lambda _value: (_ for _ in ()).throw(RuntimeError("CPU extraction failed")),
)
host_finalize_handler = make_handler(host_finalize_stages, host_finalize_client,
                                     backend="controlled")
host_finalize_reply = host_finalize_handler(request(4))
assert host_finalize_reply["ok"] is False
assert host_finalize_reply["outcome_unknown"] is False
assert sum(1 for lease_request, _ in host_finalize_client.finishes
           if lease_request["phase"] == "evaluation_memory") == 1
assert sum(1 for lease_request, _ in host_finalize_client.finishes
           if lease_request["phase"] == "host_finalize") == 1

# A pre-dispatch host failure is known and does not start the GPU callable.
pre_client = FakeClient()
pre_dispatch_calls = []
pre_dispatch = EvaluatorStages(
    prepare=lambda value: value["value"],
    execute=lambda value: pre_dispatch_calls.append(value),
    finalize=lambda value: value,
    resource="gpu", prepare_resource="cpu", finalize_resource="cpu",
    host_prepare=lambda _value: (_ for _ in ()).throw(ValueError("host validation")),
)
pre_handler = make_handler(pre_dispatch, pre_client, backend="controlled")
pre = pre_handler(request(1))
assert pre["ok"] is False and pre["outcome_unknown"] is False, pre
assert not pre_dispatch_calls
assert not any(lease.request["phase"] == "evaluation_memory" for lease in pre_client.leases)

# Failed asynchronous device completion is unknown and never replayed.
upload_runner = FakeRunner(fail_upload=True)
upload_client = FakeClient()
upload_handler = make_handler(
    evaluator_stages(upload_runner, adaptive={"enabled": False}), upload_client)
upload_failed = upload_handler(request({
    "model": "alphafold3", "rng_key": "key-upload",
    "features": {"id": "upload-failure", "features": "feature-C"}}))
assert upload_failed["ok"] is False and upload_failed["outcome_unknown"] is True
assert [stage for _, stage in upload_runner.order] == ["features", "upload"]
assert any(lease.request["phase"] == "prepare" and lease.cancelled
           for lease in upload_client.leases)
prior_order = list(upload_runner.order)
try:
    upload_handler(request({
        "model": "alphafold3", "rng_key": "key-retry",
        "features": {"id": "must-not-retry", "features": "feature-D"}}))
except execution.EvaluatorRequestCancelled:
    pass
else:
    raise AssertionError("quarantined request was replayed")
assert upload_runner.order == prior_order

# A native GPU dispatch exception remains unknown and quarantines that owner.
unknown_client = FakeClient()
unknown = EvaluatorStages(
    prepare=lambda value: value["value"],
    execute=lambda _value: (_ for _ in ()).throw(RuntimeError("dispatch failed")),
    finalize=lambda value: value,
    resource="gpu", prepare_resource="cpu", finalize_resource="cpu",
    host_prepare=lambda value: value,
)
unknown_handler = make_handler(unknown, unknown_client, backend="controlled")
unknown_reply = unknown_handler(request(1))
assert unknown_reply["ok"] is False and unknown_reply["outcome_unknown"] is True, unknown_reply
assert unknown_handler.describe_snapshot()["runtime_lifecycle"]["state"] == "quarantined"
assert not any(lease_request["phase"] == "evaluation_memory"
               for lease_request, error in unknown_client.finishes)

# The real daemon worker classifies a custom Mapping error receipt consistently
# with the client-side terminal-status predicate; a scalar remains successful.
class ErrorReceipt(Mapping):
    def __init__(self):
        self.values = {"ok": False, "outcome_unknown": False, "error": "controlled"}
    def __getitem__(self, key):
        return self.values[key]
    def __iter__(self):
        return iter(self.values)
    def __len__(self):
        return len(self.values)
mapping_server = daemon._Server(
    lambda payload: ErrorReceipt() if payload["case"] == "mapping" else 17,
    socket_path=Path("/tmp/unused-mapping.sock"), identity="controlled",
    backend="cpu", max_pending=3, max_frame_bytes=4096, parent_pid=None)
mapping_peer, mapping_client = socket.socketpair()
mapping_items = []
for sequence, (request_id, case) in enumerate((("mapping-1", "mapping"),
                                               ("scalar-2", "scalar")), 1):
    item = {"queue_sequence": sequence, "client_sequence": sequence,
            "connection": mapping_peer, "done": Event(),
            "request_id": request_id, "generation": "g",
            "payload": {"case": case}}
    mapping_server.tasks.put(item)
    mapping_items.append(item)
mapping_server.tasks.put({"stop": True, "done": Event()})
mapping_output = Thread(target=mapping_server._output_loop, daemon=True)
mapping_worker = Thread(target=mapping_server._worker, daemon=True)
mapping_output.start()
mapping_worker.start()
class MappingSocket:
    def __init__(self, wrapped):
        self.wrapped = wrapped
    def connect(self, _path):
        pass
    def settimeout(self, timeout):
        self.wrapped.settimeout(timeout)
    def sendall(self, data):
        self.wrapped.sendall(data)
    def recv(self, size):
        return self.wrapped.recv(size)
    def getsockopt(self, *args):
        return self.wrapped.getsockopt(*args)
    def close(self):
        pass
mapping_client_obj = object.__new__(daemon.OwnedModelDaemon)
mapping_client_obj.spec = SimpleNamespace(backend="cpu")
mapping_client_obj.identity = "controlled"
mapping_client_obj.generation = "g"
mapping_client_obj._socket_path = Path("/tmp/unused-mapping.sock")
mapping_client_obj.max_frame_bytes = 4096
mapping_client_obj.startup_timeout = 3
mapping_client_obj.request_timeout = 3
mapping_client_obj._start = lambda: None
mapping_client_obj._proc = None
mapping_client_obj.log_path = Path("/tmp/unused-mapping.log")
mapping_client_obj._startup_request_complete = False
mapping_client_obj._remote_pid = None
original_socket = daemon.socket.socket
original_validate = daemon._validate_endpoint
daemon.socket.socket = lambda *_args, **_kwargs: MappingSocket(mapping_client)
daemon._validate_endpoint = lambda _path: None
mapping_result = mapping_client_obj.request(
    {"case": "mapping", "_queue_receipt":
     {"request_id": "mapping-1", "client_sequence": 1}})
scalar_result = mapping_client_obj.request(
    {"case": "scalar", "_queue_receipt":
     {"request_id": "scalar-2", "client_sequence": 2}})
daemon.socket.socket = original_socket
daemon._validate_endpoint = original_validate
for item in mapping_items:
    assert item["done"].wait(3)
mapping_server.completed_responses.put(None)
mapping_worker.join(3)
mapping_output.join(3)
assert not mapping_worker.is_alive() and not mapping_output.is_alive()
assert isinstance(mapping_result, Mapping) and mapping_result.get("ok") is False
assert scalar_result == 17
assert mapping_server.failed == 1 and mapping_server.completed == 1
mapping_client.close()
mapping_peer.close()

# The real ordered output loop drains and sends frames when its telemetry sink
# fails. A closed socket still records unknown status through the send path.
server = daemon._Server(lambda payload: payload, socket_path=Path("/tmp/unused.sock"),
                       identity="controlled", backend="cpu", max_pending=3,
                       max_frame_bytes=4096, parent_pid=None)
server_peer, client_peer = socket.socketpair()
frames = [daemon._frame({"sequence": index}, server.max_frame_bytes) for index in (1, 2)]
items = []
for index, frame in enumerate(frames, 1):
    item = {"queue_sequence": index, "connection": server_peer,
            "done": Event(), "request_id": str(index), "generation": "g"}
    server._reserve_output_frame(frame)
    server.completed_responses.put((item, frame, True, False, False))
    items.append(item)
server.completed_responses.put(None)
original_event = daemon._event
def bad_event(event_name, **fields):
    if event_name == "inference_end":
        raise OSError("controlled stdout failure")
    return original_event(event_name, **fields)
daemon._event = bad_event
thread = Thread(target=server._output_loop)
thread.start()
received = bytearray()
expected_size = sum(map(len, frames))
while len(received) < expected_size:
    received.extend(client_peer.recv(expected_size - len(received)))
thread.join(3)
daemon._event = original_event
assert not thread.is_alive()
assert bytes(received) == b"".join(frames)
assert all(item["done"].is_set() for item in items)
assert server.completed == 2 and server.telemetry_errors == 2
assert server._status()["telemetry_error_count"] == 2
client_peer.close()
server_peer.close()

print("PASS ordinary/adaptive/resident RNG declarations")
print("PASS AF3 native stage order and per-request payload identity")
print("PASS AF3 CPU-only extraction skips GPU capacity and normal prediction keeps it")
print("PASS CPU extraction exception is known and finishes its lease once")
print("PASS CPU-backed AF3 stage chain invokes materialization and extraction")
print("PASS AF3 drops request device references before CPU extraction and releases device slot")
print("PASS known GPU finalize finishes leases; pre-dispatch is known; dispatch failure is unknown")
print("PASS Protenix-style Pending finalize completion stays unknown and quarantines")
print("PASS CPU host-finalize failure stays known with one finish")
print("PASS Pending upload completion failure quarantines and is not retried")
print("PASS daemon output sends/drains after telemetry sink failure")
print("PASS daemon custom Mapping error receipt matches client terminal status")

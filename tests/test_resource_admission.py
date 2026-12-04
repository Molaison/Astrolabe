"""CPU-only standard-library acceptance: python3.11 tests/test_resource_admission.py.

Load the runtime as an isolated package so these tests need no scientific stack
and do not change the real astrolabe package's imports for other test modules.
"""
from __future__ import annotations

import concurrent.futures
import copy
import importlib.util
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import uuid


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_astrolabe_resource_acceptance"
spec = importlib.util.spec_from_file_location(
    PACKAGE, ROOT / "astrolabe/runtime/__init__.py",
    submodule_search_locations=[str(ROOT / "astrolabe/runtime")])
runtime = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = runtime
spec.loader.exec_module(runtime)
ResourceBroker = runtime.ResourceBroker
ResourceClient = runtime.ResourceClient
AdmissionError = runtime.AdmissionError
AdmissionTimeout = runtime.AdmissionTimeout
BrokerClosed = runtime.BrokerClosed
BrokerBusy = runtime.BrokerBusy
admission = sys.modules[PACKAGE + ".admission"]
telemetry = sys.modules[PACKAGE + ".telemetry"]


class Sampler:
    def __init__(self, device):
        self.row = dict(index=0, uuid=device, total_bytes=1000, free_bytes=1000,
                        utilization=55, processes=[])
        self.error = False

    def __call__(self):
        if self.error:
            raise RuntimeError("injected sample failure")
        return [copy.deepcopy(self.row)]


def eventually(predicate, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true")


class ResourceAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="arb-")
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        for key in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "ASTROLABE_RESOURCE_SOCKET"):
            os.environ.pop(key, None)
        # Synthetic UUIDs use real locks and fences in a private test directory.
        self.lock_dir = Path(self.temp.name) / "locks"
        self.lock_dir.mkdir()
        locks = mock.patch.object(admission, "_gpu_lock_directory", return_value=self.lock_dir)
        locks.start()
        self.addCleanup(locks.stop)
        self.uuid = "GPU-test-" + uuid.uuid4().hex
        self.sampler = Sampler(self.uuid)
        self.config = dict(devices=[dict(uuid=self.uuid, index=0, vram_bytes=800)],
                           socket_dir=self.temp.name, cpu_slots=2, ram_bytes=1000,
                           output_bytes=1000, max_pending_bytes=10000,
                           sample_interval=0.02, sample_max_age=0.5,
                           rpc_timeout=0.5, shutdown_timeout=2,
                           max_concurrency=3, min_observations=2,
                           observation_window=0.02)
        self.brokers = []
        self.addCleanup(self.cleanup_brokers)

    def cleanup_brokers(self):
        for broker in reversed(self.brokers):
            broker.close()
            self.assertFalse(broker._threads)
            self.assertFalse(broker._leases)
            self.assertFalse(broker._models)
            self.assertFalse(broker._sockets)

    def start(self, **overrides):
        config = dict(self.config, **overrides)
        broker = ResourceBroker(config, self.sampler).start()
        self.brokers.append(broker)
        return broker, ResourceClient(broker.socket_path)

    def pending(self, client, count=1):
        eventually(lambda: client.snapshot()["pending"] == count)

    def test_clients_contend_without_blocking_snapshot_or_cpu(self):
        broker, first = self.start()
        other = ResourceClient(broker.socket_path)
        held = first.lease(scratch_bytes=600).__enter__()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(lambda: other.lease(scratch_bytes=600, timeout=2).__enter__())
            self.pending(first)
            self.assertEqual(first.snapshot()["active"], 1)
            with first.lease(resource="cpu", ram_bytes=100):
                self.assertEqual(first.snapshot()["active"], 2)
            held.finish()
            lease = future.result(2)
            self.assertTrue(lease.token)
            self.assertEqual(lease.device, self.uuid)
            lease.finish()
        self.assertEqual(first.snapshot()["active"], 0)

    def train_growth(self, client):
        # Keep actual ready requests behind each completed sample; no artificial
        # throughput or concurrency values are supplied to the controller.
        with client.lease(scratch_bytes=100, concurrency_certified=True):
            time.sleep(0.015)
        first = client.lease(scratch_bytes=100, concurrency_certified=True).__enter__()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(lambda: client.lease(scratch_bytes=100, concurrency_certified=True, timeout=2).__enter__())
            self.pending(client)
            time.sleep(0.015)
            eventually(lambda: client.snapshot()["controllers"][0]["utilization_samples"] > 0)
            first.finish()
            second = future.result(2)
            time.sleep(0.015)
            second.finish()

    def test_certified_expansion_cap_and_oom_shrink(self):
        _, client = self.start()
        self.train_growth(client)
        before = client.snapshot()["controllers"][0]["limit"]
        self.assertGreaterEqual(before, 2)
        first = client.lease(scratch_bytes=100, concurrency_certified=True).__enter__()
        second = client.lease(scratch_bytes=100, concurrency_certified=True, timeout=0).__enter__()
        self.assertEqual(client.snapshot()["active"], 2)
        first.finish(error="CUDA out of memory", oom=True)
        second.finish()
        self.assertEqual(client.snapshot()["controllers"][0]["limit"], max(1, before // 2))
        self.assertLessEqual(before, 3)

    def test_pending_count_and_byte_budgets(self):
        _, client = self.start(max_pending=1, max_pending_bytes=70)
        held = client.lease(resource="cpu").__enter__()
        held2 = client.lease(resource="cpu").__enter__()
        queued = client.lease(resource="cpu", ram_bytes=50, timeout=1)
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(queued.__enter__)
            self.pending(client)
            self.assertEqual(client.snapshot()["pending_bytes"], 50)
            with self.assertRaisesRegex(AdmissionError, "pending queue budget"):
                client.lease(resource="cpu", ram_bytes=30).__enter__()
            queued.cancel()
            with self.assertRaises((AdmissionError, EOFError, OSError)):
                future.result(2)
        self.pending(client, 0)
        with self.assertRaisesRegex(AdmissionError, "pending queue budget"):
            client.lease(resource="cpu", ram_bytes=71).__enter__()
        held.finish()
        held2.finish()

    def test_timeout_cancel_exception_and_double_finish_release(self):
        _, client = self.start()
        first = client.lease(scratch_bytes=800).__enter__()
        with self.assertRaises(AdmissionTimeout):
            client.lease(scratch_bytes=10, timeout=0.03).__enter__()
        self.pending(client, 0)
        first.cancel()
        eventually(lambda: client.snapshot()["fenced"] == 1)
        self.assertEqual(client.snapshot()["active"], 1)
        first.finish()  # Simulation is now actually stopped; reconnect with token.
        eventually(lambda: client.snapshot()["active"] == 0)
        errored = client.lease(scratch_bytes=100)
        with self.assertRaisesRegex(ValueError, "science error"):
            with errored:
                raise ValueError("science error")
        eventually(lambda: client.snapshot()["fenced"] == 1)
        errored.finish(error="science error, device synchronization completed")
        self.assertEqual(client.snapshot()["active"], 0)
        lease = client.lease(scratch_bytes=10).__enter__()
        lease.finish()
        lease.finish()
        lease.cancel()
        with self.assertRaises(AdmissionError):
            lease.__enter__()

    def test_multiple_owners_same_physical_gpu_rejected(self):
        _, client = self.start()
        other = ResourceBroker(dict(self.config), self.sampler)
        with self.assertRaisesRegex(AdmissionError, "already owned"):
            other.start()
        self.assertTrue(client.snapshot()["healthy"])
        other.close()
        self.brokers[0].close()
        self.start()

    def test_sampler_failure_and_recovery_close_admission(self):
        _, client = self.start()
        held = client.lease(scratch_bytes=800).__enter__()
        queued = client.lease(scratch_bytes=10, timeout=1)
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(queued.__enter__)
            self.pending(client)
            self.sampler.error = True
            with self.assertRaisesRegex(AdmissionError, "telemetry unavailable"):
                future.result(2)
        self.assertFalse(client.snapshot()["healthy"])
        with self.assertRaises(AdmissionError):
            client.lease(resource="cpu").__enter__()
        held.finish()
        self.assertEqual(client.snapshot()["active"], 0)
        self.sampler.error = False
        eventually(lambda: client.snapshot()["healthy"])
        with client.lease(scratch_bytes=1):
            pass

    def test_jsonl_failure_never_leaks_and_latches_closed(self):
        path = Path(self.temp.name) / "telemetry.jsonl"
        _, client = self.start(telemetry_path=str(path))
        held = client.lease(scratch_bytes=20).__enter__()
        path.unlink()
        path.mkdir()
        held.finish()
        state = client.snapshot()
        self.assertEqual(state["active"], 0)
        self.assertFalse(state["healthy"])
        with self.assertRaises(AdmissionError):
            client.register_model("blocked", resident_bytes=10)

    def test_close_rejects_queue_but_retains_live_compute_until_completion(self):
        broker, client = self.start(shutdown_timeout=0.1)
        held = client.lease(scratch_bytes=800).__enter__()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(lambda: client.lease(scratch_bytes=1).__enter__())
            self.pending(client)
            with self.assertRaisesRegex(BrokerBusy, "UUID locks.*retained"):
                broker.close()
            with self.assertRaises((AdmissionError, EOFError, OSError)):
                future.result(1)
        self.assertEqual(client.snapshot()["active"], 1)
        self.assertTrue(broker._locks)
        self.assertFalse(broker._stop.is_set())
        held.finish()
        broker.close()
        self.assertFalse(Path(broker.socket_path).exists())
        self.assertFalse(broker._threads)
        self.assertEqual(broker._pending, [])
        self.assertNotIn("ASTROLABE_RESOURCE_SOCKET", os.environ)
        with self.assertRaises(BrokerClosed):
            broker.start()

    def test_process_exit_reclaims_models_and_worker_epoch(self):
        broker, client = self.start()
        code = (
            "import importlib.util,sys,time; "
            f"s=importlib.util.spec_from_file_location('arb_child',{str(ROOT / 'astrolabe/runtime/__init__.py')!r},"
            f"submodule_search_locations={[str(ROOT / 'astrolabe/runtime')]!r}); "
            "m=importlib.util.module_from_spec(s);sys.modules['arb_child']=m;s.loader.exec_module(m); "
            f"c=m.ResourceClient({broker.socket_path!r}); "
            "c.register_model('child',resident_bytes=100); "
            "lease=c.lease(scratch_bytes=100).__enter__(); "
            "print('ready',flush=True); time.sleep(30)"
        )
        process = subprocess.Popen([sys.executable, "-B", "-S", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), "ready")
            self.assertEqual(client.snapshot()["resident_models"], 1)
            with self.assertRaises(AdmissionError):
                client.unregister_model("child")
            with self.assertRaises(AdmissionError):
                client.register_model("child", resident_bytes=10)
            process.kill()
            process.communicate(timeout=3)
            eventually(lambda: client.snapshot()["resident_models"] == 0 and client.snapshot()["active"] == 0)
            self.assertIsNotNone(process.returncode)
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=3)

    def test_client_affinity_cannot_fall_back_to_second_gpu(self):
        second_uuid = "GPU-test-" + uuid.uuid4().hex
        second = dict(index=1, uuid=second_uuid, total_bytes=1000,
                      free_bytes=1000, utilization=0, processes=[])
        self.sampler = lambda: [dict(self.row_copy), dict(second)]
        self.row_copy = Sampler(self.uuid).row
        devices = [dict(index=1, uuid=second_uuid, vram_bytes=800), *self.config["devices"]]
        _, client = self.start(devices=devices)
        held = client.lease().__enter__()
        self.assertEqual(held.device, self.uuid)
        # The same unqualified key on a different physical device is independent.
        with client.lease(device="cuda:1", scratch_bytes=10, timeout=0):
            self.assertEqual(client.snapshot()["active"], 2)
        with self.assertRaises(AdmissionTimeout):
            client.lease(backend="other", timeout=0.03).__enter__()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": f"{second_uuid},{self.uuid}"}):
            with client.lease(backend="second", phase="load", timeout=0) as load:
                self.assertEqual(load.device, second_uuid)
                client.register_model("mapped", device="cuda:0", resident_bytes=100)
            self.assertEqual(client.snapshot()["models"][0]["device"], second_uuid)
            client.unregister_model("mapped")
        held.finish()
        with client.lease(device="cuda:1", timeout=0) as lease:
            self.assertEqual(lease.device, second_uuid)
        with self.assertRaises(AdmissionError):
            client.lease(visible_devices="MIG-invalid").__enter__()

    def test_cancel_race_does_not_return_an_unowned_lease(self):
        _, client = self.start()
        lease = client.lease(scratch_bytes=1)
        original = client._check

        def cancel_on_reply(reply):
            result = original(reply)
            lease.cancel()
            return result

        with mock.patch.object(client, "_check", side_effect=cancel_on_reply):
            with self.assertRaisesRegex(AdmissionError, "cancelled during admission"):
                lease.__enter__()
        eventually(lambda: client.snapshot()["fenced"] == 1)
        lease.finish()  # No simulated GPU work started after the rejected enter.
        eventually(lambda: client.snapshot()["active"] == 0)

    def disconnected_worker(self, socket_path):
        code = f'''
import importlib.util,json,os,sys
s=importlib.util.spec_from_file_location('arb_child', {str(ROOT / 'astrolabe/runtime/__init__.py')!r}, submodule_search_locations={[str(ROOT / 'astrolabe/runtime')]!r})
m=importlib.util.module_from_spec(s)
sys.modules['arb_child']=m
s.loader.exec_module(m)
c=m.ResourceClient({socket_path!r})
model_id=f'live:{{os.getpid()}}:worker-epoch'
with c.lease(phase='load',resident_bytes=100):
    c.register_model(model_id,device='cuda:0',resident_bytes=100)
lease=c.lease(phase='execute',scratch_bytes=100).__enter__()
lease.cancel()
print(json.dumps(dict(token=lease.token,model_id=model_id)),flush=True)
for command in sys.stdin:
    if command.strip()=='step':
        # This represents a device operation that outlives the network request.
        print('gpu-step-after-disconnect',flush=True)
    elif command.strip()=='complete':
        lease.finish()
        c.unregister_model(model_id)
        print('device-synchronized-and-released',flush=True)
    elif command.strip()=='exit':
        os._exit(0)
'''
        process = subprocess.Popen([sys.executable, "-B", "-S", "-c", code],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_worker, process)
        return process

    @staticmethod
    def stop_worker(process):
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=3)

    def worker_line(self, process, command=None):
        if command is not None:
            process.stdin.write(command + "\n")
            process.stdin.flush()
        self.assertTrue(select.select([process.stdout], [], [], 3)[0], "worker response deadline expired")
        line = process.stdout.readline().strip()
        self.assertTrue(line, "worker exited without a response")
        return line

    def assert_second_owner_rejected(self):
        # A fresh interpreter proves physical UUID exclusion is not just an
        # in-process registry or a lock on the original Unix socket pathname.
        code = f'''
import importlib.util,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('arb_contender', {str(ROOT / 'astrolabe/runtime/__init__.py')!r}, submodule_search_locations={[str(ROOT / 'astrolabe/runtime')]!r})
m=importlib.util.module_from_spec(s)
sys.modules['arb_contender']=m
s.loader.exec_module(m)
m.admission._gpu_lock_directory=lambda:Path({str(self.lock_dir)!r})
b=m.ResourceBroker({self.config!r},sampler=lambda:{self.sampler()!r})
try:
    b.start()
except m.AdmissionError as exc:
    if 'already owned' not in str(exc):
        raise
    print('uuid-lock-refused')
else:
    b.close()
    raise RuntimeError('live GPU owner was incorrectly replaced')
'''
        result = subprocess.run([sys.executable, "-B", "-S", "-c", code],
                                capture_output=True, text=True, timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "uuid-lock-refused")

    def test_live_disconnected_gpu_worker_keeps_uuid_lock_until_process_exit(self):
        broker, client = self.start(shutdown_timeout=0.1)
        worker = self.disconnected_worker(broker.socket_path)
        json.loads(self.worker_line(worker))
        eventually(lambda: client.snapshot()["fenced"] == 1)
        self.assertEqual(self.worker_line(worker, "step"), "gpu-step-after-disconnect")
        self.assertEqual(client.snapshot()["reserved_vram_bytes"], 200)
        self.assert_second_owner_rejected()
        with self.assertRaises(BrokerBusy):
            broker.close()
        self.assertEqual(self.worker_line(worker, "step"), "gpu-step-after-disconnect")
        self.assertIsNone(worker.poll())
        self.assertEqual(client.snapshot()["active"], 1)
        self.assertEqual(client.snapshot()["resident_models"], 1)
        self.assert_second_owner_rejected()
        with self.assertRaises(BrokerClosed):
            client.lease(scratch_bytes=1).__enter__()
        worker.stdin.write("exit\n")
        worker.stdin.flush()
        worker.wait(timeout=3)
        eventually(lambda: client.snapshot()["active"] == 0 and client.snapshot()["resident_models"] == 0)
        broker.close()
        self.assertFalse(broker._locks)
        self.assertFalse(broker._threads)
        self.start()  # Only after actual worker exit and a successful close retry.

    def test_fenced_completion_requires_original_worker_epoch_and_can_drain(self):
        broker, client = self.start(shutdown_timeout=0.1)
        worker = self.disconnected_worker(broker.socket_path)
        ready = json.loads(self.worker_line(worker))
        eventually(lambda: client.snapshot()["fenced"] == 1)
        with self.assertRaisesRegex(AdmissionError, "another PID/start epoch"):
            client._rpc(dict(op="finish", token=ready["token"]))
        with self.assertRaises(BrokerBusy):
            broker.close()
        self.assertEqual(self.worker_line(worker, "complete"), "device-synchronized-and-released")
        self.assertIsNone(worker.poll())
        self.assertEqual(client.snapshot()["active"], 0)
        self.assertEqual(client.snapshot()["resident_models"], 0)
        broker.close()
        self.assertFalse(broker._locks)

    def test_unreadable_process_state_is_not_evidence_of_gpu_completion(self):
        broker, client = self.start(shutdown_timeout=0.05)
        held = client.lease(scratch_bytes=100).__enter__()
        held.cancel()
        eventually(lambda: client.snapshot()["fenced"] == 1)
        with mock.patch.object(admission.Path, "read_text", side_effect=PermissionError("proc temporarily unreadable")):
            with self.assertRaises(BrokerBusy):
                broker.close()
            self.assertEqual(len(broker._leases), 1)
            self.assertTrue(broker._locks)
        held.finish()
        broker.close()

    def test_broker_process_crash_preserves_durable_orphan_fencing(self):
        code = f'''
import importlib.util,os,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('arb_crash_owner', {str(ROOT / 'astrolabe/runtime/__init__.py')!r}, submodule_search_locations={[str(ROOT / 'astrolabe/runtime')]!r})
m=importlib.util.module_from_spec(s)
sys.modules['arb_crash_owner']=m
s.loader.exec_module(m)
m.admission._gpu_lock_directory=lambda:Path({str(self.lock_dir)!r})
b=m.ResourceBroker({self.config!r},sampler=lambda:{self.sampler()!r}).start()
print(b.socket_path,flush=True)
sys.stdin.readline()
os._exit(0)
'''
        owner = subprocess.Popen([sys.executable, "-B", "-S", "-c", code],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_worker, owner)
        socket_path = self.worker_line(owner)
        worker = self.disconnected_worker(socket_path)
        json.loads(self.worker_line(worker))
        path, = self.lock_dir.glob("*.state.json")
        before = json.loads(path.read_text())
        self.assertEqual({r["kind"] for r in before["records"]}, {"lease", "model"})
        self.assertEqual({r["pid"] for r in before["records"]}, {worker.pid})
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        owner.kill()  # No close(), no finally, no surviving broker threads/FDs.
        owner.wait(timeout=3)
        self.assertEqual(self.worker_line(worker, "step"), "gpu-step-after-disconnect")
        self.assertIsNone(worker.poll())
        replacement = ResourceBroker(self.config, self.sampler)
        with self.assertRaisesRegex(BrokerBusy, "orphan GPU owners.*startup refused"):
            replacement.start()
        replacement.close()
        self.assertEqual(json.loads(path.read_text()), before)
        worker.stdin.write("exit\n")
        worker.stdin.flush()
        worker.wait(timeout=3)
        broker, client = self.start()
        self.assertEqual(client.snapshot()["active"], 0)
        self.assertEqual(client.snapshot()["resident_models"], 0)
        self.assertEqual(json.loads(path.read_text())["records"], [])
        broker.close()

    def test_durable_fence_write_failure_cannot_grant_or_forget_gpu_work(self):
        broker, client = self.start()
        path = Path(broker._fence_paths[self.uuid])
        with mock.patch.object(admission.os, "replace", side_effect=OSError("journal unavailable")):
            with self.assertRaisesRegex(AdmissionError, "persistent GPU fencing failed"):
                client.lease(scratch_bytes=100).__enter__()
        self.assertEqual(client.snapshot()["active"], 0)
        self.assertFalse(client.snapshot()["healthy"])
        self.assertFalse(path.exists())
        broker.close()
        broker, client = self.start()
        held = client.lease(scratch_bytes=100).__enter__()
        with mock.patch.object(admission.os, "replace", side_effect=OSError("journal unavailable")):
            with self.assertRaisesRegex(AdmissionError, "cleanup failed"):
                held.finish()
        self.assertEqual(client.snapshot()["active"], 1)
        self.assertEqual(len(json.loads(path.read_text())["records"]), 1)
        held.finish()  # Actual simulated completion; durable removal can now retry.
        self.assertEqual(json.loads(path.read_text())["records"], [])
        broker.close()

    def test_cpu_model_resident_ram_transfer_prevents_two_80_byte_loads(self):
        _, client = self.start(ram_bytes=100)
        with client.lease(resource="cpu", phase="load", ram_bytes=80):
            client.register_model("cpu-weights", device="cpu", resident_ram_bytes=80)
            snapshot = client.snapshot()
            self.assertEqual(snapshot["ram_bytes"], 80)
            self.assertEqual(snapshot["resident_ram_bytes"], 80)
            self.assertEqual(snapshot["transient_ram_bytes"], 0)
        self.assertEqual(client.snapshot()["active"], 0)
        self.assertEqual(client.snapshot()["ram_bytes"], 80)
        with self.assertRaises(AdmissionTimeout):
            client.lease(resource="cpu", phase="load", ram_bytes=80, timeout=0.03).__enter__()
        with self.assertRaisesRegex(AdmissionError, "resident RAM exceeds"):
            client.register_model("second", device="cpu", resident_ram_bytes=80)
        with client.lease(resource="cpu", phase="prepare", ram_bytes=20):
            self.assertEqual(client.snapshot()["ram_bytes"], 100)
        client.unregister_model("cpu-weights")
        with client.lease(resource="cpu", phase="load", ram_bytes=80):
            client.register_model("second", device="cpu", resident_ram_bytes=80)
        client.unregister_model("second")
        self.assertEqual(client.snapshot()["ram_bytes"], 0)

    def test_resident_ram_is_owned_by_actual_worker_until_process_exit(self):
        _, client = self.start(ram_bytes=100)
        worker = subprocess.Popen([sys.executable, "-B", "-S", "-c", "import time;time.sleep(30)"])
        try:
            model_id = f"cpu-weights:{worker.pid}:worker-epoch"
            client.register_model(model_id, device="cpu", resident_ram_bytes=80)
            with self.assertRaises(AdmissionError):
                client.unregister_model(model_id)
            self.assertEqual(client.snapshot()["ram_bytes"], 80)
            worker.kill()
            worker.wait(timeout=3)
            client.unregister_model(model_id)
            self.assertEqual(client.snapshot()["ram_bytes"], 0)
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait(timeout=3)

    def rss_worker(self):
        code = f'''
import gc,importlib.util,sys
s=importlib.util.spec_from_file_location('arb_rss_worker', {str(ROOT / 'astrolabe/runtime/__init__.py')!r}, submodule_search_locations={[str(ROOT / 'astrolabe/runtime')]!r})
m=importlib.util.module_from_spec(s)
sys.modules['arb_rss_worker']=m
s.loader.exec_module(m)
client=m.ResourceClient.from_env()
buffers=[]
print('rss-ready',flush=True)
for command in sys.stdin:
    command=command.strip()
    if command=='grow':
        block=bytearray(8*1024**2)
        for offset in range(0,len(block),4096):
            block[offset]=1
        buffers.append(block)
        del block
        print('grown',flush=True)
    elif command=='shrink':
        buffers.clear()
        gc.collect()
        print('shrunk',flush=True)
    elif command.startswith('unregister:'):
        client.unregister_model(command.split(':',1)[1])
        print('unregistered',flush=True)
'''
        worker = subprocess.Popen([sys.executable, "-B", "-S", "-c", code],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_worker, worker)
        self.assertEqual(self.worker_line(worker), "rss-ready")
        return worker

    def test_observe_resident_ram_missing_rss_is_not_zero_or_certified(self):
        broker, client = self.start(devices=[], ram_bytes=128 * 1024**2, observe_resident_ram=True)
        worker = self.rss_worker()
        with mock.patch.object(broker, "_read_resident_rss", side_effect=AdmissionError("RSS unavailable")):
            with self.assertRaisesRegex(AdmissionError, "RSS unavailable"):
                client.register_model(f"unknown:{worker.pid}:epoch", device="cpu")
            snapshot = client.snapshot()
            self.assertFalse(snapshot["healthy"])
            self.assertEqual(snapshot["ram_bytes"], broker.ram_bytes)
            self.assertEqual(snapshot["resident_models"], 0)
            with self.assertRaises(AdmissionError):
                client.lease(resource="cpu", timeout=0).__enter__()
            worker.kill()
            worker.wait(timeout=3)
            eventually(lambda: client.snapshot()["healthy"] and client.snapshot()["ram_bytes"] == 0)

    def test_observe_resident_ram_budget_failure_retains_live_owner_accounting(self):
        _, client = self.start(devices=[], ram_bytes=100, observe_resident_ram=True)
        worker = self.rss_worker()
        with self.assertRaisesRegex(AdmissionError, "resident RAM exceeds"):
            client.register_model(f"too-large:{worker.pid}:epoch", device="cpu")
        snapshot = client.snapshot()
        self.assertFalse(snapshot["healthy"])
        self.assertGreater(snapshot["ram_bytes"], 100)
        self.assertEqual(snapshot["resident_models"], 0)
        worker.kill()
        worker.wait(timeout=3)
        eventually(lambda: client.snapshot()["healthy"] and client.snapshot()["ram_bytes"] == 0)

    def test_uncertified_is_device_exclusive_across_keys_and_load_is_exclusive(self):
        _, client = self.start()
        for first_certified in (False, True):
            with client.lease(backend="one", scratch_bytes=10, concurrency_certified=first_certified):
                with self.assertRaises(AdmissionTimeout):
                    client.lease(backend="two", scratch_bytes=10, timeout=0.02).__enter__()
                if not first_certified:
                    with self.assertRaises(AdmissionTimeout):
                        client.lease(backend="two", scratch_bytes=10, concurrency_certified=True, timeout=0.02).__enter__()
                with self.assertRaises(AdmissionTimeout):
                    client.lease(backend="loader", phase="load", scratch_bytes=10,
                                 concurrency_certified=True, timeout=0.02).__enter__()
        with client.lease(phase="load", scratch_bytes=10, concurrency_certified=True):
            with self.assertRaises(AdmissionTimeout):
                client.lease(backend="two", scratch_bytes=10, concurrency_certified=True, timeout=0.02).__enter__()

    def test_live_memory_pressure_retracts_admission(self):
        _, client = self.start()
        self.train_growth(client)
        self.assertGreaterEqual(client.snapshot()["devices"][self.uuid]["concurrency"], 2)
        held = client.lease(scratch_bytes=10, concurrency_certified=True).__enter__()
        self.sampler.row.update(free_bytes=50,
                                processes=[dict(pid=os.getpid(), used_bytes=950)])
        eventually(lambda: client.snapshot()["devices"][self.uuid]["concurrency"] == 1)
        self.assertEqual(client.snapshot()["controllers"][0]["last_decision"], "memory_pressure")
        held.finish()

if __name__ == "__main__":
    unittest.main(verbosity=2)

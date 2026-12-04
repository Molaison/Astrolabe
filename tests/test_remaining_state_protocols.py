"""CPU fault injection for the remaining r48 lifecycle/auxiliary boundaries.

No model, GPU, network service or real mount is used. Vendor functions are
compiled from their actual AST with dependency stubs, not copied algorithms.
"""
from __future__ import annotations

import ast
import __future__
import importlib.util
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/proton_pottsmpnn/foundry"


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_functions(path, names, namespace, *, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name is not None:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef)
                     and node.name == class_name).body
    selected = [node for node in nodes if isinstance(node, ast.FunctionDef)
                and node.name in names]
    assert {node.name for node in selected} == set(names)
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)


def test_m08_concurrent_close_waits_for_drain_and_does_not_hide_failure():
    from astrolabe.evaluators.af3_pool import DaemonPool
    entered, release, second_started = threading.Event(), threading.Event(), threading.Event()
    fault = RuntimeError("controller close fault")

    class Controller:
        settings = SimpleNamespace(max_concurrency=1)

        def snapshot(self):
            return {"limit": 1}

        def close(self):
            entered.set()
            assert release.wait(5)
            raise fault

    pool = DaemonPool(["/unused/socket"], controller=Controller())

    def close_again():
        second_started.set()
        pool.close()

    with ThreadPoolExecutor(2) as workers:
        first = workers.submit(pool.close)
        try:
            assert entered.wait(5)
            second = workers.submit(close_again)
            assert second_started.wait(5)
            assert not second.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="controller close fault"):
            first.result(5)
        with pytest.raises(RuntimeError, match="cleanup failed"):
            second.result(5)
    assert pool.quarantined and pool.controller is not None
    snapshot = pool.describe_snapshot()
    assert snapshot["runtime_lifecycle"]["state"] == "quarantined"
    assert not snapshot["cleanup_complete"] and snapshot["cleanup_error"]
    with pytest.raises(RuntimeError, match="cleanup failed"):
        pool.close()


@pytest.mark.parametrize("which", ["esmfold2", "rfd3", "opendde"])
def test_m09_cleanup_failure_retains_last_handle_and_fences_use(which):
    from astrolabe.evaluators.wrappers.esmfold2 import ESMFold2Runner
    from astrolabe.evaluators.wrappers.opendde import OpenDDERunner
    from astrolabe.initializers.wrappers.rfd3 import RFD3Runner
    cls = {"esmfold2": ESMFold2Runner, "rfd3": RFD3Runner, "opendde": OpenDDERunner}[which]
    runner = cls.__new__(cls)
    fault = RuntimeError("cleanup fault")

    class Daemon:
        fail = True

        def shutdown(self):
            if self.fail:
                raise fault

    daemon = Daemon()
    handle = "_owned_daemon" if which == "opendde" else "_daemon"
    settings = "_owned_settings" if which == "opendde" else "_daemon_settings"
    setattr(runner, handle, daemon)
    setattr(runner, settings, {"seed": 71})
    runner._daemon_lock = threading.Lock()
    runner.execution_mode = "daemon"
    with pytest.raises(RuntimeError) as caught:
        runner.shutdown()
    assert caught.value is fault and getattr(runner, handle) is daemon
    assert getattr(runner, settings) == {"seed": 71}
    with pytest.raises(RuntimeError, match="unresolved"):
        if which == "opendde":
            runner.prepare_shared_model()
        else:
            runner._ensure_daemon({"seed": 71})
    daemon.fail = False
    runner.shutdown()
    assert getattr(runner, handle) is None and getattr(runner, settings) is None


def test_m09_rf3_wait_failure_retains_process_and_fences_replacement(monkeypatch):
    from astrolabe.evaluators.wrappers import rf3 as module
    runner = module.RF3RunnerService.__new__(module.RF3RunnerService)
    runner._lock = threading.Lock()
    state = {"fail": True, "calls": 0}
    proc = SimpleNamespace(pid=999999)

    def stop_owned(target):
        assert target is proc
        state["calls"] += 1
        if state["fail"]:
            raise OSError("wait fault")

    monkeypatch.setattr(module, "stop_owned_stdio_process", stop_owned)
    runner._proc = proc
    with pytest.raises(OSError, match="wait fault"):
        runner.shutdown()
    assert state["calls"] == 1 and runner._proc is proc
    with pytest.raises(RuntimeError, match="unresolved"):
        runner._ensure_daemon()
    state["fail"] = False
    runner.shutdown()
    assert state["calls"] == 2 and runner._proc is None


@pytest.mark.parametrize("failure", ["write", "already_dead"])
def test_m11_shared_exit_failure_retains_registration_and_original_owner(monkeypatch, failure):
    from astrolabe.mutators.wrappers import proton_pottsmpnn_runner as module
    runner = module.ProtonPottsMPNNRunner.__new__(module.ProtonPottsMPNNRunner)
    runner._state = module._RunnerState.READY
    runner._unknown = None
    runner._shared_registry_key = "fault"
    runner._lock = threading.RLock()
    runner._state_lock = threading.Lock()
    runner._close_lock = threading.Lock()
    runner._proc = SimpleNamespace(poll=lambda: 1 if failure == "already_dead" else None,
                                   returncode=1)
    runner._write_request = lambda *args: (_ for _ in ()).throw(OSError("pipe fault"))
    stopped = []
    runner._stop_owned_child = stopped.append
    registry = {"fault": ("fp", runner)}
    monkeypatch.setattr(module, "_SHARED_RUNNERS", registry)
    module._close_shared_runners_at_exit()
    assert stopped == [runner._proc]
    assert registry["fault"][1] is runner and runner._shared_registry_key == "fault"
    assert not runner._closed
    with pytest.raises(RuntimeError, match="unresolved"):
        module.get_shared_proton_runner({}, key="fault")
    with pytest.raises(RuntimeError, match="unresolved"):
        runner._ensure_daemon()


def test_o05_signals_do_not_deadlock_on_reader_lock_or_restore_ignore():
    program = '''
import os, signal
from astrolabe import graceful_shutdown as g
signal.signal(signal.SIGTERM, signal.SIG_IGN)
g.install_handlers()
with g._LOCK:
    os.kill(os.getpid(), signal.SIGTERM)
assert g.stop_requested()
assert g.first_signal_info()[0] == signal.SIGTERM
print("first accepted", flush=True)
os.kill(os.getpid(), signal.SIGTERM)
raise AssertionError("second signal ignored")
'''
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=10)
    assert "first accepted" in result.stdout
    assert result.returncode in {-signal.SIGTERM, 128 + signal.SIGTERM}, result.stderr


def test_v05_actual_proton_engine_init_failure_publishes_no_ready(monkeypatch, tmp_path):
    from astrolabe.mutators.wrappers import proton_pottsmpnn_daemon as module
    before = random.getstate()
    monkeypatch.setattr(module, "_parse_args", lambda: SimpleNamespace(output_dir=str(tmp_path)))
    monkeypatch.setattr(module, "_load_runtime", lambda args: (_ for _ in ()).throw(ValueError("init fault")))
    published = []
    monkeypatch.setattr(module, "_write", lambda *args: published.append(args))
    with pytest.raises(ValueError, match="init fault"):
        module.main()
    assert published == [] and random.getstate() == before


@pytest.mark.parametrize("failure", [None, "work", "join", "both"])
def test_v06_context_retained_until_fork_pool_exit_is_proven(failure):
    calls = []

    class Pool:
        def imap_unordered(self, callback, tasks):
            if failure in {"work", "both"}:
                raise ValueError("work fault")
            return [["result"]]

        def close(self):
            calls.append("close")

        def terminate(self):
            calls.append("terminate")

        def join(self):
            calls.append("join")
            if failure in {"join", "both"}:
                raise OSError("join fault")

    pool = Pool()
    namespace = dict(_POOL_CTX=None, _POOL_ENGINE=None, _POOL_CRITERIA=None, _POOL_SEED=0,
                     _POOL_OWNER=None, _POOL_LOCK=threading.Lock(), _pool_init=lambda: None,
                     _pool_task=lambda task: None, PHDesignSet=list,
                     mp=SimpleNamespace(get_context=lambda mode: SimpleNamespace(Pool=lambda *a, **k: pool)))
    compile_functions(VENDOR / "models/mpnn/src/mpnn/inference_engines/potts_mpnn_ph.py",
                      ["_run_tasks_parallel"], namespace, class_name="PottsMPNNPHEngine")
    run = namespace["_run_tasks_parallel"]
    engine, ctx, criteria = object(), object(), [object()]
    if failure is None:
        assert run(engine, ctx, criteria, 71, [0, 1], 2) == ["result"]
    else:
        with pytest.raises(ValueError if failure in {"work", "both"} else OSError) as caught:
            run(engine, ctx, criteria, 71, [0, 1], 2)
        if failure == "both":
            assert "join fault" in " ".join(caught.value.__notes__)
    assert calls == (["terminate", "join"] if failure in {"work", "both"} else ["close", "join"])
    if failure in {"join", "both"}:
        assert namespace["_POOL_OWNER"] is pool and namespace["_POOL_CTX"] is ctx
        assert namespace["_POOL_ENGINE"] is engine and namespace["_POOL_SEED"] == 71
        with pytest.raises(RuntimeError, match="unresolved"):
            run(engine, object(), [], 99, [0, 1], 2)
    else:
        assert namespace["_POOL_OWNER"] is namespace["_POOL_CTX"] is None
        assert namespace["_POOL_SEED"] == 0 and not namespace["_POOL_LOCK"].locked()


def test_v07_failed_unmount_keeps_table_and_other_mounts_are_attempted(tmp_path, monkeypatch):
    module = load_file(VENDOR / "src/foundry/utils/squashfs.py", "remaining_squashfs")
    manager = module.SquashfsManager
    bad, good = tmp_path / "bad", tmp_path / "good"
    bad.mkdir()
    good.mkdir()
    manager._mounts = {"bad.sqfs": str(bad), "good.sqfs": str(good)}

    def unmount(command, **kwargs):
        if command[-1] == str(bad):
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", unmount)
    with pytest.raises(RuntimeError, match="registration retained"):
        manager.unmount_all()
    assert manager.list_mounts() == {"bad.sqfs": str(bad)}
    assert bad.is_dir() and not good.exists()
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: None)
    manager.unmount_all()
    assert manager.list_mounts() == {}

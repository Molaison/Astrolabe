"""Run isolated repeat workers with an explicit per-GPU process limit."""
from __future__ import annotations

from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

import yaml
from omegaconf import OmegaConf, open_dict

from astrolabe.design.repeats import RepeatRun
from .admission import ResourceBroker
from .process_lifetime import ManagedProcess, spawn_managed_process
from .session import (_allocation_config, _bound_visibility, _resolved_devices,
                      _terminate_group, _visibility_tokens)
from .telemetry import NvidiaSMISampler


_ALLOCATION_MASKS = ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS")
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def repeat_worker_count(cfg) -> int:
    count = OmegaConf.select(cfg, "repeat_plan.workers_per_gpu", default=1)
    if type(count) is not int or count < 1:
        raise ValueError("repeat_plan.workers_per_gpu / --workers-per-gpu must be a positive integer.")
    return count


@dataclass(frozen=True)
class GPURepeatWorker:
    identity: str
    gpu: str
    repeats: tuple[RepeatRun, ...]


def plan_gpu_repeat_workers(
    repeats: tuple[RepeatRun, ...], selectors: tuple[str, ...], workers_per_gpu: int = 1,
) -> tuple[GPURepeatWorker, ...]:
    """Keep repeat-to-GPU order and divide each GPU's repeats among its workers."""
    if type(workers_per_gpu) is not int or workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be a positive integer")
    if workers_per_gpu > 1 and len({repeat.seed for repeat in repeats}) != len(repeats):
        raise ValueError("Shared GPU repeat workers require distinct repeat seeds; "
                         "provide distinct repeat_plan.seeds or use --seed N.")
    workers = []
    for slot, gpu in enumerate(selectors):
        assigned = repeats[slot::len(selectors)]
        count = min(workers_per_gpu, len(assigned))
        for lane in range(count):
            workers.append(GPURepeatWorker(
                f"gpu_{slot}_worker_{lane}", gpu, tuple(assigned[lane::count]),
            ))
    return tuple(workers)


def gpu_selectors(raw: str) -> tuple[str, ...]:
    message = "--gpus expects a comma-separated list of GPU indices or GPU UUIDs (e.g. 0,1)."
    try:
        tokens = _visibility_tokens(raw)
    except ValueError as error:
        raise ValueError(message) from error
    if not tokens or any(not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", token) for token in tokens):
        raise ValueError(message)
    tokens = tuple(str(int(token)) if token.isdecimal() else token for token in tokens)
    if len(set(tokens)) != len(tokens):
        raise ValueError("--gpus names the same GPU more than once.")
    return tokens


def validate_gpu_repeat_config(cfg, gpus: tuple[str, ...]) -> None:
    workers_per_gpu = repeat_worker_count(cfg)
    if OmegaConf.select(cfg, "execution.devices", default="allocated") != "allocated":
        raise ValueError("Use execution.devices=allocated with --gpus so each worker can own its assigned GPU.")
    if len(gpus) > 1 and os.environ.get("ASTROLABE_RESOURCE_SOCKET"):
        raise ValueError("--gpus with multiple GPUs requires separate worker allocations. "
                         "The inherited resource broker requires a shared CUDA mask.")
    if (workers_per_gpu > 1 and not os.environ.get("ASTROLABE_RESOURCE_SOCKET")
            and OmegaConf.select(cfg, "execution.mode", default="legacy")
            not in {"adaptive", "resident_serial"}):
        raise ValueError("Multiple repeat workers per GPU require execution.mode=adaptive "
                         "or resident_serial so one broker accounts for every worker's resources.")


def _gpu_identities(selectors: tuple[str, ...]) -> list[str]:
    try:
        rows = NvidiaSMISampler()._query("--query-gpu=index,uuid")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Cannot read local GPU identities with nvidia-smi: {error}") from error
    inventory = {uuid.strip(): {"index": int(index), "uuid": uuid.strip()} for index, uuid in rows}
    try:
        selected = [device["uuid"] for device in _resolved_devices(selectors, inventory)]
    except ValueError as error:
        raise ValueError(f"--gpus {','.join(selectors)}: {error}. See nvidia-smi -L.") from error
    for key in _ALLOCATION_MASKS:
        if key in os.environ:
            try:
                mask = _visibility_tokens(os.environ[key])
                allowed = {device["uuid"] for device in _resolved_devices(mask, inventory)}
            except ValueError as error:
                raise ValueError(f"Cannot resolve the GPU allocation in {key}: {error}") from error
            denied = [token for token, uuid in zip(selectors, selected) if uuid not in allowed]
            if denied:
                raise ValueError(f"--gpus selects devices outside {key}: {', '.join(denied)}")
    return selected


def run_gpu_repeats(cfg, repeats: tuple[RepeatRun, ...], selectors: tuple[str, ...]) -> int:
    validate_gpu_repeat_config(cfg, selectors)
    workers_per_gpu = repeat_worker_count(cfg)
    workers = plan_gpu_repeat_workers(repeats, selectors, workers_per_gpu)
    devices = _gpu_identities(selectors)
    device_by_selector = dict(zip(selectors, devices))
    source_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source_root, env.get("PYTHONPATH"))))
    children: list[tuple[str, ManagedProcess[str]]] = []
    stop_signal = None
    force_stop = False

    def request_stop(signum, _frame):
        nonlocal stop_signal, force_stop
        if stop_signal is not None:
            if not force_stop:
                force_stop = True
                raise KeyboardInterrupt
            return
        stop_signal = signum
        for _, child in children:
            with suppress(ProcessLookupError):
                child.send_signal(signum)

    previous = {signum: signal.signal(signum, request_stop) for signum in _STOP_SIGNALS}
    failures = []
    resources = ExitStack()
    try:
        brokers = {}
        if workers_per_gpu > 1 and not env.get("ASTROLABE_RESOURCE_SOCKET"):
            execution = OmegaConf.to_container(cfg.execution, resolve=True)
            if execution.get("mode") == "resident_serial":
                execution["max_concurrency"] = 1
            # One physical-device owner accounts for all sibling processes.
            # Worker count never changes VRAM budgets or compute certification.
            for gpu in dict.fromkeys(worker.gpu for worker in workers):
                device = device_by_selector[gpu]
                with _bound_visibility([{"uuid": device}]):
                    allocation = _allocation_config(execution)
                broker = ResourceBroker(allocation)
                try:
                    broker.start()
                    resources.callback(broker.close)
                    brokers[gpu] = broker.socket_path
                finally:
                    if env.get("ASTROLABE_RESOURCE_SOCKET") is None:
                        os.environ.pop("ASTROLABE_RESOURCE_SOCKET", None)
                    else:
                        os.environ["ASTROLABE_RESOURCE_SOCKET"] = env["ASTROLABE_RESOURCE_SOCKET"]
        # Transfer the composed config and selected repeat identities through
        # stdin. Children use the same Python runtime and working directory.
        raw_config = OmegaConf.to_container(cfg, resolve=False)
        for worker in workers:
            if stop_signal is not None:
                break
            work = []
            for repeat in worker.repeats:
                entry = asdict(repeat)
                if repeat.output is not None:
                    entry["output"] = os.fspath(repeat.output)
                work.append(entry)
            payload = yaml.safe_dump({"config": raw_config, "repeats": work,
                                      "worker": worker.identity}, sort_keys=False)
            name = f"{worker.gpu} worker {worker.identity}"
            child_env = dict(env, CUDA_VISIBLE_DEVICES=device_by_selector[worker.gpu])
            if worker.gpu in brokers:
                child_env["ASTROLABE_RESOURCE_SOCKET"] = brokers[worker.gpu]
            child = spawn_managed_process(
                [sys.executable, "-P", "-u", "-m", "astrolabe.runtime.repeat_workers"],
                env=child_env,
                stdin=subprocess.PIPE, text=True, encoding="utf-8", start_new_session=True,
            )
            children.append((name, child))
            if stop_signal is not None:
                with suppress(ProcessLookupError):
                    child.send_signal(stop_signal)
            with suppress(BrokenPipeError), child.stdin:
                child.stdin.write(payload)

        for name, child in children:
            if code := child.wait():
                _terminate_group(child)
                failures.append(f"GPU {name} (exit {code})")
    except BaseException as error:
        for _, child in children:
            try:
                _terminate_group(child)
            except BaseException as cleanup_error:
                error.add_note(f"Repeat worker {child.pid} cleanup failed: {cleanup_error}")
        interrupted = force_stop and isinstance(error, KeyboardInterrupt)
        if not interrupted or getattr(error, "__notes__", ()):
            raise
    finally:
        error = sys.exception()
        try:
            resources.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Repeat resource cleanup failed: {cleanup_error}")
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    if failures:
        print(f"[astrolabe] Repeat workers failed: {', '.join(failures)}. "
              "Check the worker output and each run's logs.", file=sys.stderr)
    if stop_signal is not None:
        print("[astrolabe] GPU repeat batch interrupted.", file=sys.stderr)
        return 128 + stop_signal
    if failures:
        return 1
    print(f"[astrolabe] Completed {len(repeats)}/{len(repeats)} repeats on "
          f"{len(set(worker.gpu for worker in workers))} GPU(s) using {len(children)} worker(s).",
          file=sys.stderr)
    return 0


def _worker_main() -> None:
    from hydra.core.utils import setup_globals
    from astrolabe.cli.main import _run_from_config

    payload = yaml.safe_load(sys.stdin)
    setup_globals()
    cfg = OmegaConf.create(payload["config"])
    # The parent has consumed this resource policy. Do not pass it to the
    # scientific repeat/recovery owner as an unconsumed repeat plan.
    repeat_plan = cfg.get("repeat_plan")
    if repeat_plan is not None and "workers_per_gpu" in repeat_plan:
        with open_dict(cfg):
            del repeat_plan.workers_per_gpu
            if not repeat_plan:
                del cfg.repeat_plan
    repeats = tuple(RepeatRun(**entry) for entry in payload["repeats"])
    print(f"[astrolabe] Worker {payload['worker']} PID {os.getpid()}: "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
          f"repeats {[repeat.number for repeat in repeats]}", file=sys.stderr)
    _run_from_config(cfg, autoselect_gpu=False, planned_repeats=repeats)


if __name__ == "__main__":
    _worker_main()

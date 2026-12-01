"""Readiness rendezvous for a bounded, two-owner AF3 resource qualification."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time

from .admission import GPU_ADMISSION_WAIT_ENV, ResourceClient

_TRIAL = ContextVar("af3_qualification_trial", default=None)


@dataclass
class TrialMember:
    directory: Path
    rank: int
    forwards: int
    completed: int = field(default=0, compare=False)
    drained: bool = field(default=False, compare=False)

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, Mapping) or set(config) != {"directory", "rank", "forwards"}:
            raise ValueError("AF3 qualification requires directory, rank and forwards")
        directory = Path(config["directory"])
        rank = config["rank"]
        forwards = config["forwards"]
        if not directory.is_absolute() or not directory.is_dir():
            raise ValueError("AF3 qualification requires an existing absolute trial directory")
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("AF3 qualification rank must be 0 or 1")
        if type(forwards) is not int or forwards < 1:
            raise ValueError("AF3 qualification forwards must be a positive integer")
        return cls(directory.resolve(), rank, forwards)

    def profile(self):
        profile = json.loads((self.directory / "profile.json").read_bytes())
        require_broker_scope(profile)
        return profile

    def _marker(self, rank, phase):
        return self.directory / f"rank-{rank}.{phase}"

    def wait_for_peer(self, phase):
        marker = self._marker(1 - self.rank, phase)
        deadline = time.monotonic() + 45
        while not marker.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"AF3 qualification peer failed to reach {phase}")
            time.sleep(0.025)

    def publish(self, phase):
        self._marker(self.rank, phase).touch(exist_ok=False)

    def synchronize(self, phase):
        self.publish(phase)
        self.wait_for_peer(phase)


@contextmanager
def trial_scope(config):
    if config is None:
        yield
        return
    member = TrialMember.from_config(config)
    previous = _TRIAL.get()
    if previous is not None and previous != member:
        raise ValueError("Nested resource sessions disagree on the AF3 qualification member")
    token = _TRIAL.set(previous if previous is not None else member)
    try:
        yield
    finally:
        _TRIAL.reset(token)


def active_trial():
    return _TRIAL.get()


def require_broker_scope(profile):
    if (not isinstance(profile, Mapping) or profile.get("qualification") is not True
            or profile.get("af3_paired_trial") is not True
            or profile.get("concurrency_certified") is not True
            or not profile.get("identity") or not isinstance(profile.get("hardware"), Mapping)
            or not profile["hardware"].get("gpu_uuid")
            or not isinstance(profile.get("shapes"), list) or len(profile["shapes"]) != 1):
        raise ValueError("AF3 qualification profile must bind one GPU, identity and request shape")
    client = ResourceClient.from_env()
    if client is None:
        raise ValueError("AF3 qualification requires an inherited physical resource broker")
    if os.environ.get(GPU_ADMISSION_WAIT_ENV) != "no-wait":
        raise ValueError("AF3 qualification requires immediate GPU admission")
    snapshot = client.snapshot()
    scope = snapshot.get("af3_inference_qualification")
    expected = {
        "device_uuid": profile["hardware"]["gpu_uuid"],
        "identity": profile["identity"],
        "shape": profile["shapes"][0],
    }
    if (not snapshot["healthy"] or scope is None or scope["retired_reason"] is not None
            or any(scope[name] != value for name, value in expected.items())):
        raise ValueError("AF3 qualification profile does not match a live broker trial")

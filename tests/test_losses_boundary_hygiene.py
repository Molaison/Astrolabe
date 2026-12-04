"""Loss entry-point checks that require neither model inference nor relaxation."""
import importlib
import os
import sys

import pytest

from astrolabe.losses import interaction


class ChainPose:
    def __init__(self, chains):
        self.chains = list(chains)

    def clone(self):
        return ChainPose(self.chains)

    def total_residue(self):
        return len(self.chains)

    def pdb_info(self):
        return self

    def chain(self, index):
        return self.chains[index - 1]

    def delete_residue_slow(self, index):
        del self.chains[index - 1]


def test_remove_chain_keeps_other_residues_and_does_not_print(capsys):
    pose = ChainPose("ABAC")
    result = interaction.remove_chain_from_pose(pose, "A")
    assert result.chains == ["B", "C"]
    assert pose.chains == list("ABAC")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", ["proton", "design", "rosetta"])
def test_ph_endpoint_settings_are_passed_to_child_without_mutating_parent(tmp_path, monkeypatch, kind):
    endpoint = importlib.import_module("astrolabe.losses.ph_binding_endpoint")
    keys = ("HBPLUS_PATH", "EV6_HIS_PROB_THR", "EV6_ACID_PROB_THR")
    monkeypatch.setenv(keys[0], "parent-hbplus")
    monkeypatch.delenv(keys[1], raising=False)
    monkeypatch.setenv(keys[2], "parent-acid-threshold")
    before = {key: os.environ.get(key) for key in keys}

    worker = tmp_path / "report_env.py"
    worker.write_text(f"""
import json, os, sys
from pathlib import Path
Path(sys.argv[2]).write_text(json.dumps({{key: os.environ.get(key) for key in {keys!r}}}))
""")
    # Keep _run_worker and its real subprocess environment; substitute only
    # the native worker script to observe the environment without a checkpoint.
    monkeypatch.setattr(endpoint, "__file__", str(worker))
    hbplus_path = str(tmp_path / "worker-hbplus")
    request = {"kind": kind, "proton_config": {"hbplus_bin": hbplus_path}}
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    child_env = endpoint._run_worker(request, sys.executable, evidence)
    if kind in ("proton", "design"):
        assert child_env == dict(zip(keys, (hbplus_path, "0.30", "0.06")))
    else:
        assert child_env == before
    assert {key: os.environ.get(key) for key in keys} == before

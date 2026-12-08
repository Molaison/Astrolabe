"""Toy-only fixed-context audits using the vendored Hamiltonian and selectivity.

Extract native definitions via AST to avoid importing the Python 3.12 model
stack into the licensed Python 3.11 unit harness. No definitions are rewritten.
"""
from __future__ import annotations

import ast
import copy
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence

import numpy as np
import pytest
import torch

from astrolabe.mutators.wrappers import proton_pottsmpnn_daemon as daemon
from astrolabe.mutators.wrappers.proton_pottsmpnn_runner import ProtonPottsMPNNRunner


@pytest.fixture(scope="module")
def native():
    root = Path(__file__).resolve().parents[1] / "vendor/proton_pottsmpnn/foundry/models/mpnn/src/mpnn"
    env = dict(torch=torch, List=List, Sequence=Sequence, copy=copy)
    path = root / "model/pottsmpnn.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PottsMPNN")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in {"calc_potts_eners", "_directed_pair_edges"}]
    assert len(methods) == 2
    model = ast.ClassDef(name="PottsMPNN", bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])), str(path), "exec"), env)
    path = root / "inference_engines/potts_mpnn_ph.py"
    wanted = {"_PottsScorer", "_selective_energy_of"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in wanted]
    assert len(nodes) == len(wanted)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return SimpleNamespace(**{name: env[name] for name in wanted})


@pytest.fixture
def toy(native, tmp_path, monkeypatch):
    vocab = {token: i for i, token in enumerate(sorted(daemon.V6_BINDER_TOKENS | {"UNK"}))}
    length, size = 6, len(vocab)
    # B1, A1, A2, A3, A4, B2; the two audited centers are context indices 2,3.
    # E(SS)=0, E(SP)=2, E(PS)=1, E(PP)=8: +5 interacting P/P term.
    table = torch.zeros(1, length, 2, size, size, dtype=torch.float64)
    p = vocab["HIS-P"]
    table[0, 2, 0, p, p] = 1
    table[0, 3, 0, p, p] = 2
    table[0, 2, 1, p, p] = 5
    neighbors = torch.tensor([[[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4]]])

    class Scorer(native._PottsScorer):
        def __init__(self):
            super().__init__(table, neighbors)
            self.calls = []

        def H_of(self, sequence):
            self.calls.append(tuple(int(x) for x in sequence))
            return super().H_of(sequence)

    token_aa = SimpleNamespace(
        chain_id=np.array(["B", "A", "A", "A", "A", "B"]),
        res_id=np.array([8, 10, 11, 12, 13, 9]),
        res_name=np.array(["GLU", "ALA", "HIS", "HIS", "ALA", "HIS"]),
    )
    ctx = SimpleNamespace(
        S_native=torch.tensor([vocab[t] for t in ["GLU-P", "ALA", "HIS-S", "HIS-S", "ALA", "HIS-P"]]),
        chainA_all_idx=np.array([1, 2, 3, 4]), token_aa=token_aa,
        encoding=SimpleNamespace(token_to_idx=vocab), scorer=Scorer(), L=length,
    )

    class Engine:
        calls = 0

        def _build_context(self, atom_array, binder_chain):
            assert atom_array is token_aa and binder_chain == "A"
            self.calls += 1
            return ctx

    engine = Engine()
    observed = {"A": "AHHA", "B": "EH"}
    monkeypatch.setattr(daemon, "_load_atom_array", lambda path: token_aa)
    monkeypatch.setattr(daemon, "_token_chain_sequences", lambda array: (array, observed))
    pdb = tmp_path / "input.pdb"
    pdb.write_text("toy-only; no structure parser or model is invoked\n")
    message = dict(id="toy", type="score_states", pdb_path=str(pdb), binder_chain="A",
                   binder_sequence="AHHA", chain_sequences=dict(observed), histidine_positions=[1, 2])

    def run(**kwargs):
        return daemon._score_states((engine, None), {**message, **kwargs}, tmp_path / "out")

    return SimpleNamespace(ctx=ctx, engine=engine, run=run, message=message,
                           observed=observed, token_aa=token_aa, vocab=vocab, tmp_path=tmp_path)
























def _runner(toy, monkeypatch, damage=None):
    # Exercise the real runner protocol/validation without a pretrained process.
    checkpoint = toy.tmp_path / "unused.ckpt"
    checkpoint.touch()
    engine_source = toy.tmp_path / ProtonPottsMPNNRunner._ENGINE_REL
    engine_source.parent.mkdir(parents=True)
    engine_source.touch()
    runner = ProtonPottsMPNNRunner({
        "repo_path": str(toy.tmp_path),
        "checkpoint_path": str(checkpoint),
        "python_bin": sys.executable,
        "hbplus_bin": sys.executable,
        "output_dir": str(toy.tmp_path / "runner"),
        "device": "cpu",
    })
    messages = []
    monkeypatch.setattr(runner, "_ensure_daemon", lambda: SimpleNamespace(pid=123))
    monkeypatch.setattr(runner, "_write_request", lambda proc, message: messages.append(message))

    def respond(proc, timeout):
        message = messages[-1]
        response = {"type": "result", "id": message["id"],
                    **daemon._score_states((toy.engine, None), message, toy.tmp_path / "runner")}
        if damage:
            damage(response)
        return json.loads(json.dumps(response))  # exact JSON transport types

    monkeypatch.setattr(runner, "_read_response", respond)
    return runner, messages


def _kwargs(toy):
    return {k: v for k, v in toy.message.items() if k not in {"id", "type"}}


@pytest.mark.parametrize("damage", [
    lambda r: r.update(same_context=False),
    lambda r: r.update(scored_binder_sequence="AAAA"),
    lambda r: r.update(state_names=["wrong"]),
    lambda r: r["states"].pop(),
    lambda r: r["states"][0].update(energy=float("nan")),
    lambda r: r["states"][0].update(energy=100),
    lambda r: r["states"][1]["encoded_sequence"].__setitem__(0, -1),
    lambda r: r["states"][1]["tokens"].__setitem__(0, "ALA"),
    lambda r: r.update(context_histidine_positions=[3, 2]),
])
def test_runner_rejects_invalid_audit_response(toy, monkeypatch, damage):
    runner, _ = _runner(toy, monkeypatch, damage)
    from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

    with pytest.raises(RequestOutcomeUnknown, match="invalid state audit"):
        runner.score_states(**_kwargs(toy), state_patterns=["SS", "SP", "PS", "PP"])


def test_runner_rejects_invalid_patterns_before_start(toy, monkeypatch):
    runner, messages = _runner(toy, monkeypatch)
    with pytest.raises(ValueError, match="duplicate"):
        runner.score_states(**_kwargs(toy), state_patterns=["SS", "SS"])
    assert not messages and toy.engine.calls == 0

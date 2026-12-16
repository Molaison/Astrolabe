"""Tests for native NeMO worker RNG boundary and multi-request progression."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

from astrolabe.mutators.wrappers.nemo_runner import NeMORunner
from astrolabe.mutators.wrappers.nemo_worker import ALPHABET, NeMO


_FAKE_NEMO_PY = """
import random
import numpy as np
import torch

_FAIL_TRIGGER_INDEX = 18  # 'W' in ALPHABET


class nemo_multimer(torch.nn.Module):
    def __init__(self, device, **kwargs):
        super().__init__()
        self.device_obj = device
        # Simulate model weight initialization consuming torch/python/numpy RNG
        # before the post-construction snapshot is captured.
        self.weight = torch.nn.Parameter(torch.randn(4, 4))
        self.init_py = random.random()
        self.init_np = float(np.random.rand())
        self._last_rng_draws = (0.0, 0.0, 0.0)

    def forward(self, xyz, sequence, mask, **kwargs):
        batch, length = sequence.shape
        # Upstream forward consumes RNG when permutation_decoder=True.
        _ = torch.randn((batch, length), device=sequence.device)
        log_probs = torch.full((batch, length, 21), -np.log(20.0), device=sequence.device)
        if kwargs.get("use_input_decoding_order"):
            t_val, py_val, np_val = self._last_rng_draws
            log_probs[0, 0, 0] = t_val
            log_probs[0, 0, 1] = py_val
            log_probs[0, 0, 2] = np_val
        return log_probs, None, None

    def sample(self, xyz, randn, sequence, chain_mask, chain_encoding, residue_index,
               mask, temperature, omit_AAs_np, chain_M_pos, **kwargs):
        editable = (mask * chain_mask * chain_M_pos)[0].bool()
        allowed = [idx for idx, omitted in enumerate(omit_AAs_np) if omitted == 0]
        batch, length = sequence.shape
        sampled = sequence.clone()
        probs = torch.zeros((batch, length, len(omit_AAs_np)), dtype=torch.float32, device=sequence.device)
        # Draw independently from torch randn, python random, and numpy random so any rewind
        # in any of the three streams is directly observable both in S and in log_probs[0, 0, 0:3].
        torch_val = float(randn[0, 0].item())
        py_val = random.random()
        np_val = float(np.random.rand())
        self._last_rng_draws = (torch_val, py_val, np_val)
        if bool((sequence[0] == _FAIL_TRIGGER_INDEX).all()):
            raise RuntimeError("simulated mid-sample failure after RNG advance")
        py_shift = int(py_val * 10000.0) % len(allowed)
        np_shift = int(np_val * 10000.0) % len(allowed)
        for pos in range(length):
            if bool(editable[pos]):
                raw = float(randn[0, pos].item())
                bucket = int(abs(raw) * 1000.0) + py_shift + np_shift + pos
                chosen = allowed[bucket % len(allowed)]
                sampled[0, pos] = chosen
                p = torch.zeros(len(omit_AAs_np), dtype=torch.float32, device=sequence.device)
                for idx in allowed:
                    p[idx] = 1.0 / len(allowed)
                probs[0, pos] = p
        decoding_order = torch.arange(length, device=sequence.device).unsqueeze(0)
        return {"S": sampled, "probs": probs, "decoding_order": decoding_order}
"""


_FAKE_UTILS_PY = """
import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
RES3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def parse_PDB(pdb_path):
    residues = []
    seen = set()
    with open(pdb_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            resseq = int(line[22:26].strip())
            if resseq in seen:
                continue
            seen.add(resseq)
            resname = line[17:20].strip()
            residues.append(RES3_TO_1[resname])
    return [{"name": "backbone", "seq_chain_A": "".join(residues)}]


def tied_featurize(batch, device, chain_dict, fixed_positions_dict, *unused):
    entry = batch[0]
    seq = entry["seq_chain_A"]
    length = len(seq)
    fixed = set(fixed_positions_dict[entry["name"]]["A"])
    xyz = torch.zeros((1, length, 4, 3), dtype=torch.float32, device=device)
    sequence = torch.tensor([[ALPHABET.index(ch) for ch in seq]], dtype=torch.long, device=device)
    mask = torch.ones((1, length), dtype=torch.float32, device=device)
    chain_mask = torch.ones((1, length), dtype=torch.float32, device=device)
    chain_encoding = torch.ones((1, length), dtype=torch.float32, device=device)
    chain_order = [["A"]]
    position_mask = torch.tensor(
        [[0.0 if (i + 1) in fixed else 1.0 for i in range(length)]],
        dtype=torch.float32,
        device=device,
    )
    omissions = torch.zeros((1, length, 21), dtype=torch.float32, device=device)
    residue_index = torch.arange(length, dtype=torch.long, device=device).unsqueeze(0)
    pssm_coef = torch.zeros((1, length), dtype=torch.float32, device=device)
    pssm_bias = torch.zeros((1, length, 21), dtype=torch.float32, device=device)
    pssm_log_odds = torch.zeros((1, length, 21), dtype=torch.float32, device=device)
    residue_bias = torch.zeros((1, length, 21), dtype=torch.float32, device=device)
    return (
        xyz, sequence, mask, None, chain_mask, chain_encoding, chain_order, None, None, None,
        position_mask, omissions, residue_index, None, None, pssm_coef, pssm_bias,
        pssm_log_odds, residue_bias, None,
    )
"""


def _write_fake_nemo_runtime(root: Path) -> tuple[Path, Path]:
    source = root / "nemo_source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "nemo.py").write_text(_FAKE_NEMO_PY, encoding="utf-8")
    (source / "protein_mpnn_utils.py").write_text(_FAKE_UTILS_PY, encoding="utf-8")
    (source / "nemo_run.py").write_text("# marker for runtime_layout\n", encoding="utf-8")
    checkpoint = root / "nemo.pt"
    torch.save({"model_state_dict": {"weight": torch.zeros(4, 4)}}, checkpoint)
    return source, checkpoint


def _write_backbone_pdb(path: Path, sequence: str) -> Path:
    aa1_to_3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    lines = []
    serial = 1
    for idx, aa in enumerate(sequence, start=1):
        resname = aa1_to_3[aa]
        for offset, (atom_name, elem) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
            x = float(idx * 3 + offset)
            lines.append(
                f"ATOM  {serial:5d}  {atom_name:<3s} {resname:>3s} A{idx:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 50.00           {elem:>2s}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _decode(indices: np.ndarray) -> str:
    return "".join(ALPHABET[int(i)] for i in indices)


@pytest.fixture()
def fake_nemo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source, checkpoint = _write_fake_nemo_runtime(tmp_path)
    monkeypatch.syspath_prepend(str(source))
    for name in ("nemo", "protein_mpnn_utils"):
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    yield source, checkpoint
    for name in ("nemo", "protein_mpnn_utils"):
        sys.modules.pop(name, None)


def _make_request(tmp_path: Path, pdb_path: Path, fixed_path: Path, parent: str, tag: str) -> dict:
    return {
        "pdb_path": str(pdb_path),
        "fixed_positions_jsonl": str(fixed_path),
        "artifact": str(tmp_path / f"{tag}.npz"),
        "parent": parent,
        "membrane_protein": 1,
        "omit_AAs": "CX",
        "temperatures": [0.1],
        "samples_per_temperature": 1,
    }


def _run_standalone_reference(checkpoint: Path, pdb_path: Path, fixed_path: Path, *, seed: int, count: int):
    """Independent continuous single-process reference matching native upstream main()."""
    from nemo import nemo_multimer
    from protein_mpnn_utils import parse_PDB, tied_featurize

    device = torch.device("cpu")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    ckpt = torch.load(checkpoint, map_location=device)
    model = nemo_multimer(
        device=device, num_tags=4, k_neighbors=48, num_encoder_layers=3, num_decoder_layers=3,
        cctop=True, proteinmpnn_cb=False, using_membrane_tag=True,
        ProteinMPNN_decoder=True, ProteinMPNN_encoder=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    omitted = np.array([letter in "CX" for letter in ALPHABET], dtype=np.float32)
    global_bias = np.zeros(len(ALPHABET))
    results = []
    for _ in range(count):
        structure, = parse_PDB(str(pdb_path))
        name = structure["name"]
        fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
        features = tied_featurize([structure], device, {name: (["A"], [])}, fixed, None, None, None, None)
        (xyz, sequence, mask, _, chain_mask, chain_encoding, _, _, _, _,
         position_mask, omissions, residue_index, _, _, pssm_coef, pssm_bias,
         pssm_log_odds, residue_bias, _) = features
        tag = torch.full((sequence.shape[0],), 1, device=device, dtype=torch.long)
        with torch.no_grad():
            model(
                xyz, sequence, mask, chain_M=chain_mask * position_mask, device=device,
                permutation_decoder=True, residue_idx=residue_index, chain_encoding_all=chain_encoding,
                membrane_tag=tag,
            )
            sampled = model.sample(
                xyz, torch.randn(chain_mask.shape, device=device), sequence,
                chain_mask, chain_encoding, residue_index, mask=mask, temperature=0.1,
                omit_AAs_np=omitted, bias_AAs_np=global_bias, chain_M_pos=position_mask,
                omit_AA_mask=omissions, pssm_coef=pssm_coef, pssm_bias=pssm_bias, pssm_multi=0,
                pssm_log_odds_flag=False, pssm_log_odds_mask=(pssm_log_odds > 0).float(),
                pssm_bias_flag=False, bias_by_res=residue_bias, membrane_tag=tag,
            )
            log_probs, _, _ = model(
                xyz, sampled["S"], mask, chain_M=chain_mask * position_mask, device=device,
                permutation_decoder=True, residue_idx=residue_index,
                chain_encoding_all=chain_encoding, use_input_decoding_order=True,
                decoding_order=sampled["decoding_order"], membrane_tag=tag,
            )
        results.append((
            _decode(sampled["S"].cpu().numpy()[0]),
            sampled["probs"].cpu().numpy(),
            log_probs.cpu().numpy(),
        ))
    return results


def test_nemo_worker_request_one_determinism_and_post_construction_parity(fake_nemo_env, tmp_path: Path):
    source, checkpoint = fake_nemo_env
    parent = "ADEFGHIKLMNP"
    pdb_path = _write_backbone_pdb(tmp_path / "backbone.pdb", parent)
    fixed_path = tmp_path / "fixed.jsonl"
    fixed_path.write_text(json.dumps({"backbone": {"A": [1, 12]}}) + "\n", encoding="utf-8")

    # Standalone reference draw starting immediately after seeded model construction.
    (ref_seq, ref_probs, ref_log_probs), = _run_standalone_reference(
        checkpoint, pdb_path, fixed_path, seed=37, count=1,
    )

    spec = {"source": str(source), "checkpoint": str(checkpoint), "device": "cpu", "seed": 37}
    worker_a = NeMO(spec)
    # Perturb global RNGs after model construction to prove request #1 restores
    # the exact post-construction RNG boundary.
    _ = torch.randn(100)
    _ = random.random()
    _ = np.random.rand(10)
    req_a = _make_request(tmp_path, pdb_path, fixed_path, parent, "a1")
    worker_a.sample(req_a)

    with np.load(req_a["artifact"], allow_pickle=False) as da:
        assert _decode(da["S"][0]) == ref_seq
        assert np.array_equal(da["probs"], ref_probs)
        assert np.array_equal(da["log_probs"], ref_log_probs)


def test_nemo_worker_advances_rng_reproducibly_across_repeated_identical_requests(fake_nemo_env, tmp_path: Path):
    source, checkpoint = fake_nemo_env
    parent = "ADEFGHIKLMNP"
    pdb_path = _write_backbone_pdb(tmp_path / "backbone.pdb", parent)
    fixed_path = tmp_path / "fixed.jsonl"
    fixed_path.write_text(json.dumps({"backbone": {"A": [1, 12]}}) + "\n", encoding="utf-8")

    # Independent continuous single-process reference across 5 identical requests.
    reference = _run_standalone_reference(checkpoint, pdb_path, fixed_path, seed=101, count=5)

    spec = {"source": str(source), "checkpoint": str(checkpoint), "device": "cpu", "seed": 101}
    worker = NeMO(spec)
    observed_seqs = []
    torch_draws, py_draws, np_draws = [], [], []
    for i in range(5):
        req = _make_request(tmp_path, pdb_path, fixed_path, parent, f"w1_{i}")
        worker.sample(req)
        # External RNG activity between requests must not perturb the worker's stream.
        _ = torch.randn(50)
        _ = random.random()
        _ = np.random.rand(5)
        with np.load(req["artifact"], allow_pickle=False) as data:
            seq = _decode(data["S"][0])
            observed_seqs.append(seq)
            torch_draws.append(float(data["log_probs"][0, 0, 0]))
            py_draws.append(float(data["log_probs"][0, 0, 1]))
            np_draws.append(float(data["log_probs"][0, 0, 2]))
            ref_seq, ref_probs, ref_log_probs = reference[i]
            assert seq == ref_seq
            assert np.array_equal(data["probs"], ref_probs)
            assert np.array_equal(data["log_probs"], ref_log_probs)

    # All three RNG streams (torch, random, numpy) and output sequences must strictly advance.
    assert len(set(torch_draws)) == 5
    assert len(set(py_draws)) == 5
    assert len(set(np_draws)) == 5
    assert len(set(observed_seqs)) == 5


def test_nemo_worker_and_runner_fail_cleanly_without_reusing_half_advanced_rng(fake_nemo_env, tmp_path: Path):
    source, checkpoint = fake_nemo_env
    parent = "ADEFGHIKLMNP"
    trigger_parent = "W" * len(parent)
    pdb_path = _write_backbone_pdb(tmp_path / "backbone.pdb", parent)
    trigger_pdb = _write_backbone_pdb(tmp_path / "trigger.pdb", trigger_parent)
    fixed_path = tmp_path / "fixed.jsonl"
    fixed_path.write_text(json.dumps({"backbone": {"A": [1, 12]}}) + "\n", encoding="utf-8")

    # 1. Direct NeMO.sample failure after partial RNG consumption must not overwrite saved RNG state.
    spec = {"source": str(source), "checkpoint": str(checkpoint), "device": "cpu", "seed": 55}
    worker = NeMO(spec)
    req_1 = _make_request(tmp_path, pdb_path, fixed_path, parent, "ok1")
    worker.sample(req_1)
    saved_cpu = worker.cpu_rng.clone()
    saved_py = worker.python_rng
    saved_np = (worker.numpy_rng[0], worker.numpy_rng[1].copy(), *worker.numpy_rng[2:])

    failing_req = _make_request(tmp_path, trigger_pdb, fixed_path, trigger_parent, "fail2")
    with pytest.raises(RuntimeError, match="simulated mid-sample failure"):
        worker.sample(failing_req)
    assert not Path(failing_req["artifact"]).exists()
    assert torch.equal(worker.cpu_rng, saved_cpu)
    assert worker.python_rng == saved_py
    assert worker.numpy_rng[0] == saved_np[0]
    assert np.array_equal(worker.numpy_rng[1], saved_np[1])
    assert worker.numpy_rng[2:] == saved_np[2:]

    # 2. Subprocess NeMORunner terminates the worker on failure and refuses replay or reuse.
    runner = NeMORunner(
        {
            "backend": "nemo",
            "runtime_dir": str(source),
            "python_bin": sys.executable,
            "checkpoint": str(checkpoint),
            "device": "cpu",
            "seed": 55,
            "membrane_protein": 1,
            "omit_AAs": "CX",
            "temperature": 0.1,
            "number_of_batches": 1,
            "startup_timeout": 30,
            "request_timeout": 30,
        },
        output_dir=tmp_path / "runner_fail_out",
    )
    ok_features = {
        "source": str(pdb_path),
        "chain": "A",
        "protomer": "A",
        "parent": parent,
        "editable": list(range(1, len(parent) - 1)),
        "budget": len(parent) - 2,
    }
    bad_features = {
        "source": str(trigger_pdb),
        "chain": "A",
        "protomer": "A",
        "parent": trigger_parent,
        "editable": list(range(1, len(trigger_parent) - 1)),
        "budget": len(trigger_parent) - 2,
    }
    from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

    try:
        _, _, receipt_1 = runner.design_sequences(ok_features)
        assert receipt_1["request_count"] == 1
        with pytest.raises(RequestOutcomeUnknown, match="simulated mid-sample failure"):
            runner.design_sequences(bad_features)
        assert runner.closed is True
        assert runner.proc is None
        with pytest.raises(RuntimeError, match="closed; its last request must not be replayed"):
            runner.design_sequences(ok_features)
    finally:
        runner.close()


def test_nemo_runner_resident_worker_advances_samples_and_receipts_on_identical_parent(tmp_path: Path):
    source, checkpoint = _write_fake_nemo_runtime(tmp_path)
    parent = "ADEFGHIKLMNP"
    pdb_path = _write_backbone_pdb(tmp_path / "parent.pdb", parent)
    runner = NeMORunner(
        {
            "backend": "nemo",
            "runtime_dir": str(source),
            "python_bin": sys.executable,
            "checkpoint": str(checkpoint),
            "device": "cpu",
            "seed": 42,
            "membrane_protein": 1,
            "omit_AAs": "CX",
            "temperature": 0.1,
            "number_of_batches": 1,
            "startup_timeout": 30,
            "request_timeout": 30,
        },
        output_dir=tmp_path / "runner_out",
    )
    features = {
        "source": str(pdb_path),
        "chain": "A",
        "protomer": "A",
        "parent": parent,
        "editable": list(range(1, len(parent) - 1)),
        "budget": len(parent) - 2,
    }
    try:
        samples_1, _, receipt_1 = runner.design_sequences(features)
        samples_2, _, receipt_2 = runner.design_sequences(features)
        samples_3, _, receipt_3 = runner.design_sequences(features)
    finally:
        runner.close()

    seq_1 = _decode(samples_1[0])
    seq_2 = _decode(samples_2[0])
    seq_3 = _decode(samples_3[0])

    assert len({seq_1, seq_2, seq_3}) == 3
    assert [receipt_1["request_count"], receipt_2["request_count"], receipt_3["request_count"]] == [1, 2, 3]
    assert receipt_1["seed"] == receipt_2["seed"] == receipt_3["seed"] == 42
    assert receipt_1["pid"] == receipt_2["pid"] == receipt_3["pid"]
    assert receipt_1["model_load_count"] == receipt_2["model_load_count"] == 1

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astrolabe.mutators.wrappers.na_mpnn_daemon import (
    NAMPNNHandler,
)
from astrolabe.mutators.wrappers.na_mpnn_runner import NAMPNNRunner


def _settings(tmp_path: Path) -> dict[str, object]:
    return {
        "repo_path": str(tmp_path / "na_mpnn"),
        "checkpoint": str(tmp_path / "na_mpnn" / "model.pt"),
        "output_root": str(tmp_path / "raw" / "NAMPNN"),
        "temperature": 0.2,
        "batch_size": 3,
        "number_of_batches": 2,
        "design_na_only": 1,
        "parse_na_only": 1,
        "na_shared_tokens": 0,
        "output_pdbs": 0,
        "seed": 11,
        "extra_args": {
            "k_neighbors": 48,
            "pair_bias_AA": "KK:-1.0",
        },
    }


def test_nampnn_handler_loads_once_and_recovers_after_failure(
    tmp_path: Path,
) -> None:
    class _Resident:
        pass

    class _Upstream:
        def __init__(self) -> None:
            self.load_calls = 0
            self.run_calls = 0
            self.residents = []
            self.fail_next = False
            self.resident = _Resident()

        def load_model(self, args):
            self.load_calls += 1
            return self.resident

        def run_design(self, args, resident):
            self.run_calls += 1
            self.residents.append(resident)
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("fake design failure")

    upstream = _Upstream()
    handler = NAMPNNHandler(_settings(tmp_path), upstream=upstream)
    payload = {
        "job_dir": str(tmp_path / "job"),
        "structure_path": str(tmp_path / "input.cif"),
        "chains_to_design": ["A"],
        "fixed_residues": ["B1"],
        "parse_these_chains_only": ["A", "B"],
        "seed": 7,
    }

    handler(payload)
    upstream.fail_next = True
    with pytest.raises(RuntimeError, match="fake design failure"):
        handler(payload)
    handler(payload)

    assert upstream.load_calls == 1
    assert upstream.run_calls == 3
    assert upstream.residents == [upstream.resident] * 3


def test_nampnn_subprocess_uses_current_payload_seed_and_extra_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "na_mpnn"
    (repo / "inference").mkdir(parents=True)
    (repo / "models" / "design_model").mkdir(parents=True)
    (repo / "models" / "design_model" / "s_19137.pt").write_text(
        "checkpoint", encoding="utf-8"
    )
    structure = tmp_path / "step.cif"
    structure.write_text("data_test\n", encoding="utf-8")
    output_root = tmp_path / "raw"
    job_dir = output_root / "job"
    (job_dir / "seqs").mkdir(parents=True)
    (job_dir / "specificity").mkdir()
    (job_dir / "seqs" / "step.fa").write_text(
        ">best, overall_confidence=0.8\nACDE\n",
        encoding="utf-8",
    )
    np.savez(
        job_dir / "specificity" / "step.npz",
        predicted_ppm=np.zeros((1, 1), dtype=np.float32),
        restype_to_int={"ALA": 0},
        encoded_residues=np.array(["A1"], dtype=object),
    )
    calls = []
    monkeypatch.setattr(
        "subprocess.run",
        lambda command, **_kwargs: calls.append(command),
    )
    runner = NAMPNNRunner(
        {
            "repo_path": str(repo),
            "execution_mode": "subprocess",
            "seed": 19,
            "extra_args": {"k_neighbors": 32},
        },
        output_root=output_root,
    )
    runner.extra_args.update({"seed": 23, "k_neighbors": 64})

    runner.design_sequences(structure_path=structure, job_name="job")

    command = calls[0]
    assert command.count("--seed") == 1
    assert command[command.index("--seed") + 1] == "23"
    assert command[command.index("--k-neighbors") + 1] == "64"

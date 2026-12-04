from __future__ import annotations

import sys
from pathlib import Path

import pytest

from astrolabe.mutators.wrappers.surfdesign_daemon import Runtime, SurfaceBuilder, _infer
from astrolabe.mutators.wrappers.surfdesign_runner import SurfDesignRunner


def _fake_daemon(path: Path) -> Path:
    path.write_text(
        """\
import argparse
import json
import os
import sys

argparse.ArgumentParser(add_help=False).parse_known_args()
print(json.dumps({"type": "ready", "pid": os.getpid(), "model_load_count": 1}), flush=True)
count = 0
for raw in sys.stdin:
    request = json.loads(raw)
    if request.get("type") == "shutdown":
        print(json.dumps({"type": "ok", "message": "bye"}), flush=True)
        raise SystemExit(0)
    count += 1
    probabilities = [[0.05] * 20, [0.05] * 20]
    print(json.dumps({
        "type": "result",
        "id": request["id"],
        "pid": os.getpid(),
        "model_load_count": 1,
        "request_count": count,
        "probabilities": probabilities,
        "sequence": "AC",
    }), flush=True)
""",
        encoding="utf-8",
    )
    return path


def _runner_config(tmp_path: Path) -> tuple[dict, Path]:
    repo_path = tmp_path / "surfdesign"
    repo_path.mkdir()
    experiment_path = tmp_path / "experiment"
    (experiment_path / ".hydra").mkdir(parents=True)
    (experiment_path / ".hydra" / "config.yaml").write_text("model: stub\n")
    (experiment_path / "checkpoints").mkdir()
    (experiment_path / "checkpoints" / "best.ckpt").write_text("stub\n")
    daemon_script = _fake_daemon(tmp_path / "fake_surfdesign_daemon.py")
    pdb_path = tmp_path / "input.pdb"
    pdb_path.write_text("ATOM\n", encoding="utf-8")
    return (
        {
            "python_bin": sys.executable,
            "repo_path": str(repo_path),
            "experiment_path": str(experiment_path),
            "checkpoint": "best.ckpt",
            "daemon_script_path": str(daemon_script),
            "output_dir": str(tmp_path / "output"),
            "startup_timeout": 5,
            "request_timeout": 5,
            "seed": 17,
        },
        pdb_path,
    )


def test_runner_rejects_per_call_loading(tmp_path: Path) -> None:
    config, _pdb_path = _runner_config(tmp_path)
    config["daemon"] = False

    with pytest.raises(ValueError, match="persistent daemon"):
        SurfDesignRunner(config)


def test_runner_does_not_restart_dead_daemon(tmp_path: Path) -> None:
    config, pdb_path = _runner_config(tmp_path)
    runner = SurfDesignRunner(config)
    runner.design_sequences(pdb_path=pdb_path)
    assert runner._proc is not None
    runner._proc.terminate()
    runner._proc.wait()

    with pytest.raises(RuntimeError, match="implicit model restart is disabled"):
        runner.design_sequences(pdb_path=pdb_path)
    with pytest.raises(RuntimeError, match="exited before shutdown"):
        runner.close()


def test_surface_backbone_normalization_preserves_chain_ordinals(tmp_path: Path) -> None:
    pdb_path = tmp_path / "complex.pdb"
    pdb_path.write_text(
        """\
ATOM      1  N   ALA A  10      11.000  12.000  13.000  1.00 20.00           N
ATOM      2  CA  ALA A  10      12.000  12.000  13.000  1.00 20.00           C
ATOM      3  N   CYS B  42      21.000  22.000  23.000  1.00 20.00           N
ATOM      4  CA  CYS B  42      22.000  22.000  23.000  1.00 20.00           C
HETATM    5  C1  LIG C   1      31.000  32.000  33.000  1.00 20.00           C
""",
        encoding="utf-8",
    )

    lines, chain_order, chain_lengths = SurfaceBuilder._backbone_lines(pdb_path)

    assert chain_order == ["A", "B"]
    assert chain_lengths == {"A": 1, "B": 1}
    assert [line[22:26] for line in lines] == ["   1", "   1", "   1", "   1"]
    assert all(line.startswith("ATOM") for line in lines)


def test_open_dde_mmcif_can_be_converted_for_surfdesign(tmp_path: Path) -> None:
    builder = object.__new__(SurfaceBuilder)
    builder.work_dir = tmp_path
    source = Path(__file__).resolve().parents[1] / "examples" / "input" / "9TP_cid.cif"

    converted = builder._as_pdb(source)
    lines, chain_order, chain_lengths = SurfaceBuilder._backbone_lines(converted)

    assert converted.suffix == ".pdb"
    assert lines
    assert chain_order
    assert sum(chain_lengths.values()) > 0

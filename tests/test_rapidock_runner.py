from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


def _write_fake_rapidock_repo(
    repo_root: Path, *, error_once: bool = False, num_candidates: int = 2
) -> Path:
    package_dir = repo_root / "RAPiDock"
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "API.py").write_text("class RAPiDockInference:\n    pass\n", encoding="utf-8")
    daemon_path = package_dir / "daemon.py"
    daemon_path.write_text(
        """
import json
import sys
from pathlib import Path


def _write(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()


def main():
    state_path = Path(__file__).resolve().parent / "daemon_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"dock_calls": 0, "error_once_handled": False}
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        mtype = msg.get("type")
        if mtype == "ping":
            _write({"type": "pong", "id": msg.get("id")})
            continue
        if mtype == "shutdown":
            _write({"type": "ok"})
            return 0
        if mtype != "dock":
            _write({"type": "error", "id": msg.get("id"), "message": f"unknown type: {mtype}"})
            continue

        if """ + ("True" if error_once else "False") + """ and not state.get("error_once_handled", False):
            state["error_once_handled"] = True
            state_path.write_text(json.dumps(state), encoding="utf-8")
            _write({"type": "error", "id": msg.get("id"), "error_type": "RuntimeError", "message": "transient failure"})
            continue

        state["dock_calls"] += 1
        state_path.write_text(json.dumps(state), encoding="utf-8")
        generation = state["dock_calls"]
        task = (msg.get("tasks") or [])[0]
        output_dir = Path(task["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        candidates = []
        for rank in range(1, """ + str(num_candidates) + """ + 1):
            pdb_path = output_dir / f"candidate_{generation}_{rank}.pdb"
            pdb_path.write_text(f"MODEL {generation}-{rank}\\nEND\\n", encoding="utf-8")
            candidates.append({"rank": rank, "peptide_pdb": str(pdb_path)})
        _write({"type": "result", "id": msg.get("id"), "results": [{"name": task["name"], "candidates": candidates}]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return daemon_path


def _write_pdb(path: Path, atom_name: str) -> Path:
    path.write_text(
        "\n".join(
            [
                f"ATOM      1  {atom_name:<4}ALA A   1       0.000   0.000   0.000  1.00 20.00           C",
                "TER",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def rapidock_case(tmp_path):
    from astrolabe.structure_processors.wrappers.rapidock_runner import RAPiDockRunner

    repo_root = tmp_path / "rapidock_repo"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "rapidock_global.pt").write_text("stub", encoding="utf-8")
    request = {
        "name": "case",
        "protein_pdb": str(_write_pdb(tmp_path / "protein.pdb", "CA")),
        "peptide_pdb": str(_write_pdb(tmp_path / "peptide.pdb", "CB")),
    }
    runners = []

    def runner(*, error_once=False, num_candidates=2, **settings):
        daemon_path = _write_fake_rapidock_repo(
            repo_root, error_once=error_once, num_candidates=num_candidates
        )
        config = {
            "python_bin": sys.executable,
            "repo_path": str(repo_root),
            "daemon_script_path": str(daemon_path),
            "model_dir": str(model_dir),
            "ckpt": "rapidock_global.pt",
            "response_cache_dir": str(tmp_path / "cache"),
            "work_dir": str(tmp_path / "work"),
            "num_samples_bank": num_candidates,
        }
        created = RAPiDockRunner({**config, **settings})
        runners.append(created)
        return created

    yield runner, request, repo_root

    for created in reversed(runners):
        created.shutdown()


def _daemon_state(repo_root: Path) -> dict:
    return json.loads((repo_root / "RAPiDock" / "daemon_state.json").read_text())


def test_rapidock_runner_does_not_retry_unproven_daemon_error(rapidock_case) -> None:
    from astrolabe.model_daemon import RequestOutcomeUnknown

    create_runner, request, repo_root = rapidock_case
    runner = create_runner(error_once=True)
    with pytest.raises(RequestOutcomeUnknown, match="transient failure"):
        runner.dock_candidate(**request)
    assert _daemon_state(repo_root) == {"dock_calls": 0, "error_once_handled": True}


@pytest.mark.parametrize("damage", ["missing-candidate", "changed-candidate"])
def test_rapidock_runner_refuses_corrupt_cached_bank(rapidock_case, damage) -> None:
    create_runner, request, repo_root = rapidock_case
    runner = create_runner()
    candidates = runner.dock_candidates(**request)
    assert runner.dock_candidates(**request) == candidates

    broken = Path(candidates[-1])
    if damage == "missing-candidate":
        broken.unlink()
    else:
        broken.write_text("unrelated coordinates\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot verify RAPiDock bank"):
        runner.dock_candidate(**request)
    assert _daemon_state(repo_root)["dock_calls"] == 1


def test_rapidock_runner_consumes_large_bank_in_numeric_order(rapidock_case) -> None:
    create_runner, request, _ = rapidock_case
    runner = create_runner(num_candidates=10)
    observed = [Path(runner.dock_candidate(**request)).name for _ in range(11)]

    assert observed[:10] == [f"candidate_1_{rank}.pdb" for rank in range(1, 11)]
    assert observed[10] == "candidate_2_1.pdb"


def test_rapidock_runner_cache_key_changes_with_confidence_checkpoint(
    tmp_path: Path, rapidock_case
) -> None:
    create_runner, request, repo_root = rapidock_case
    confidence = tmp_path / "confidence"
    confidence.mkdir()
    for name in ("a", "b"):
        (confidence / f"{name}.pt").write_bytes(name.encode("ascii"))

    a = create_runner(confidence_model_dir=str(confidence), confidence_ckpt="a.pt")
    first = a.dock_candidates(**request)
    a.shutdown()
    b = create_runner(confidence_model_dir=str(confidence), confidence_ckpt="b.pt")
    second = b.dock_candidates(**request)

    assert Path(first[0]).name == "candidate_1_1.pdb"
    assert Path(second[0]).name == "candidate_2_1.pdb"
    assert _daemon_state(repo_root)["dock_calls"] == 2


def test_rapidock_runner_cache_key_changes_with_original_inference_source(rapidock_case) -> None:
    create_runner, request, repo_root = rapidock_case
    runner = create_runner()
    first = runner.dock_candidates(**request)
    assert runner.dock_candidates(**request) == first

    (repo_root / "inference.py").write_text("# changed source\n", encoding="utf-8")
    second = runner.dock_candidates(**request)

    assert Path(first[0]).name == "candidate_1_1.pdb"
    assert Path(second[0]).name == "candidate_2_1.pdb"
    assert _daemon_state(repo_root)["dock_calls"] == 2


def test_rapidock_predocker_scores_full_bank_and_keeps_original_peptide(
    tmp_path: Path,
) -> None:
    from astrolabe.structure_processors.peptide_docker import RAPiDockPeptideDockingProcessor

    protein_path = _write_pdb(tmp_path / "protein.pdb", "CA")
    original_peptide_path = _write_pdb(tmp_path / "original_peptide.pdb", "CB")
    candidate_paths = [
        _write_pdb(tmp_path / "candidate_1.pdb", "CG"),
        _write_pdb(tmp_path / "candidate_2.pdb", "CD"),
    ]

    class _Runner:
        def __init__(self):
            self.calls = []

        def dock_candidates(self, *, name: str, protein_pdb: str, peptide_pdb: str) -> list[str]:
            self.calls.append((name, protein_pdb, peptide_pdb))
            return [str(path) for path in candidate_paths]

    predocker = RAPiDockPeptideDockingProcessor.__new__(RAPiDockPeptideDockingProcessor)
    predocker.runner = _Runner()
    predocker._operation_dir = None
    predocker.hotspot = "B_1:7,12"
    predocker.debug_dir = tmp_path / "predocker_runner"
    predocker.debug_dir.mkdir(parents=True, exist_ok=True)
    predocker._split_complex_chains = lambda _input: (
        str(protein_path),
        str(original_peptide_path),
        0,
    )

    captured = {}

    def _fake_evaluate(peptide_files, protein_file, peptide_chain_index, oligo_name):
        captured["peptide_files"] = [str(p) for p in peptide_files]
        captured["protein_file"] = protein_file
        captured["peptide_chain_index"] = peptide_chain_index
        captured["oligo_name"] = oligo_name
        return str(peptide_files[1])

    predocker._evaluate_docking_results = _fake_evaluate

    result = predocker._run_impl("step_000_AB_model.pdb")

    assert result == captured["peptide_files"][1]
    assert predocker.runner.calls == [
        ("step_000_AB_model", str(protein_path), str(original_peptide_path))
    ]
    assert [
        Path(path).read_bytes() for path in captured["peptide_files"][:2]
    ] == [path.read_bytes() for path in candidate_paths]
    assert captured["peptide_files"][2] == str(original_peptide_path)
    assert captured["protein_file"] == str(protein_path)
    assert captured["peptide_chain_index"] == 0
    assert captured["oligo_name"] == "AB"

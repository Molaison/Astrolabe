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
    from astrolabe.runtime.model_daemon import RequestOutcomeUnknown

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

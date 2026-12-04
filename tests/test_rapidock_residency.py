from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def _write_fake_api(repo_root: Path, *, fail_once: bool = False) -> None:
    package_dir = repo_root / "RAPiDock"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    api_source = """
import json
import os
import sys
from pathlib import Path


class RAPiDockInference:
    def __init__(self, model_dir, ckpt, confidence_model_dir=None, confidence_ckpt="best_model.pt", device=None):
        print("CONSTRUCTOR-STDOUT")
        os.write(1, b"NATIVE-CONSTRUCTOR-STDOUT\\n")
        self.state_path = Path(__file__).resolve().parent / "api_state.json"
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["constructor_calls"] += 1
        self.state_path.write_text(json.dumps(state), encoding="utf-8")
        self.confidence_model = None

    def _mutate_state(self, **changes):
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state.update(changes)
        self.state_path.write_text(json.dumps(state), encoding="utf-8")
        return state

    def run_inference_strict(
        self,
        output_dir,
        complex_name,
        protein_description,
        peptide_description,
        N,
        batch_size,
        no_final_step_noise,
        inference_steps,
        actual_steps,
        save_visualisation,
        scoring_function,
        fastrelax,
        cpu,
        conformation_type,
        conformation_partial,
    ):
        print("INFERENCE-STDOUT")
        os.write(1, b"NATIVE-INFERENCE-STDOUT\\n")
        print("INFERENCE-STDERR", file=sys.stderr)
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["run_attempts"] += 1
        state["run_object_ids"].append(id(self))
        self.state_path.write_text(json.dumps(state), encoding="utf-8")
        if __FAIL_ONCE__ and not state["failed_once"]:
            self._mutate_state(failed_once=True)
            raise RuntimeError("synthetic API failure")

        if scoring_function == "confidence" and self.confidence_model is None:
            self.confidence_model = object()
            self._mutate_state(confidence_loads=state["confidence_loads"] + 1)

        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["run_calls"] += 1
        self.state_path.write_text(json.dumps(state), encoding="utf-8")
        write_dir = Path(output_dir) / complex_name
        write_dir.mkdir(parents=True, exist_ok=True)
        candidates = [write_dir / "rank2_confidence.pdb", write_dir / "rank10_confidence.pdb"]
        for path in candidates:
            path.write_text("MODEL 1\\nEND\\n", encoding="utf-8")
        return {complex_name: {"candidate_paths": [str(path) for path in candidates]}}
""".replace("__FAIL_ONCE__", repr(fail_once)).strip()
    (package_dir / "API.py").write_text(api_source + "\n", encoding="utf-8")
    (package_dir / "api_state.json").write_text(
        json.dumps(
            {
                "constructor_calls": 0,
                "run_attempts": 0,
                "run_calls": 0,
                "run_object_ids": [],
                "confidence_loads": 0,
                "failed_once": False,
            }
        ),
        encoding="utf-8",
    )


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


def _start_daemon(
    *,
    repo_root: Path,
    model_dir: Path,
    confidence_model_dir: Path | None = None,
) -> subprocess.Popen[str]:
    from astrolabe.structure_processors.wrappers.rapidock_runner import (
        default_rapidock_daemon_script_path,
    )

    command = [
        sys.executable,
        "-u",
        str(default_rapidock_daemon_script_path()),
        "--repo-path",
        str(repo_root),
        "--model-dir",
        str(model_dir),
        "--ckpt",
        "rapidock_global.pt",
    ]
    if confidence_model_dir is not None:
        command.extend(
            [
                "--confidence-model-dir",
                str(confidence_model_dir),
                "--confidence-ckpt",
                "best_model.pt",
            ]
        )
    return subprocess.Popen(
        command,
        cwd=str(repo_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def _request(proc: subprocess.Popen[str], payload: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None
    assert proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line
    return json.loads(line)


def _dock_payload(request_id: str, *, protein: Path, peptide: Path, output: Path) -> dict[str, Any]:
    return {
        "type": "dock",
        "id": request_id,
        "tasks": [
            {
                "name": "case",
                "protein_pdb": str(protein),
                "peptide_pdb": str(peptide),
                "output_dir": str(output),
            }
        ],
        "params": {
            "num_samples_bank": 2,
            "batch_size": 2,
            "inference_steps": 7,
            "actual_steps": 3,
            "no_final_step_noise": True,
            "scoring_function": "confidence",
            "fastrelax": False,
            "save_visualisation": True,
            "cpu": 2,
            "conformation_type": "E",
            "conformation_partial": None,
        },
    }


def _finish_daemon(proc: subprocess.Popen[str]) -> tuple[str, str]:
    response = _request(proc, {"type": "shutdown", "id": "shutdown"})
    assert response["type"] == "ok"
    proc.wait(timeout=10)
    assert proc.stdout is not None
    assert proc.stderr is not None
    return proc.stdout.read(), proc.stderr.read()


def test_daemon_retains_one_api_object_for_two_requests(tmp_path: Path) -> None:
    repo_root = tmp_path / "rapidock_repo"
    _write_fake_api(repo_root)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "rapidock_global.pt").write_text("stub", encoding="utf-8")
    confidence_dir = tmp_path / "confidence"
    confidence_dir.mkdir()
    (confidence_dir / "best_model.pt").write_text("stub", encoding="utf-8")
    protein = _write_pdb(tmp_path / "protein.pdb", "CA")
    peptide = _write_pdb(tmp_path / "peptide.pdb", "CB")

    proc = _start_daemon(
        repo_root=repo_root,
        model_dir=model_dir,
        confidence_model_dir=confidence_dir,
    )
    ping = _request(proc, {"type": "ping", "id": "ready"})
    assert ping["model_ready"] is True
    assert ping["load_count"] == 1
    assert ping["confidence_load_count"] == 0

    responses = [
        _request(
            proc,
            _dock_payload(
                f"dock-{index}",
                protein=protein,
                peptide=peptide,
                output=tmp_path / f"output-{index}",
            ),
        )
        for index in (1, 2)
    ]
    for index, response in enumerate(responses, start=1):
        assert response["type"] == "result"
        assert response["id"] == f"dock-{index}"
        candidates = response["results"][0]["candidates"]
        assert [item["rank"] for item in candidates] == [1, 2]
        assert [Path(item["peptide_pdb"]).name for item in candidates] == [
            "rank2_confidence.pdb",
            "rank10_confidence.pdb",
        ]
        assert all(Path(item["peptide_pdb"]).is_file() for item in candidates)

    loaded_confidence = _request(proc, {"type": "ping", "id": "confidence-ready"})
    assert loaded_confidence["confidence_model_ready"] is True
    assert loaded_confidence["confidence_load_count"] == 1
    assert loaded_confidence["confidence_load_attempts"] == 1

    stdout_tail, backend_stderr = _finish_daemon(proc)
    assert stdout_tail == ""
    assert "CONSTRUCTOR-STDOUT" in backend_stderr
    assert "NATIVE-CONSTRUCTOR-STDOUT" in backend_stderr
    assert "INFERENCE-STDOUT" in backend_stderr
    assert "NATIVE-INFERENCE-STDOUT" in backend_stderr
    assert "INFERENCE-STDERR" in backend_stderr
    assert not (repo_root / "inference.py").exists()

    state = json.loads((repo_root / "RAPiDock" / "api_state.json").read_text(encoding="utf-8"))
    assert state["constructor_calls"] == 1
    assert state["run_calls"] == 2
    assert state["confidence_loads"] == 1
    assert len(set(state["run_object_ids"])) == 1


def test_daemon_recovers_from_one_request_error_without_reloading(tmp_path: Path) -> None:
    repo_root = tmp_path / "rapidock_repo"
    _write_fake_api(repo_root, fail_once=True)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "rapidock_global.pt").write_text("stub", encoding="utf-8")
    protein = _write_pdb(tmp_path / "protein.pdb", "CA")
    peptide = _write_pdb(tmp_path / "peptide.pdb", "CB")

    proc = _start_daemon(repo_root=repo_root, model_dir=model_dir)
    assert _request(proc, {"type": "ping", "id": "ready"})["load_count"] == 1
    failed = _request(
        proc,
        _dock_payload(
            "fail",
            protein=protein,
            peptide=peptide,
            output=tmp_path / "failed-output",
        ),
    )
    assert failed["type"] == "error"
    assert failed["error_type"] == "RuntimeError"
    assert "synthetic API failure" in failed["message"]

    recovered = _request(
        proc,
        _dock_payload(
            "recover",
            protein=protein,
            peptide=peptide,
            output=tmp_path / "recovered-output",
        ),
    )
    assert recovered["type"] == "result"
    assert _request(proc, {"type": "ping", "id": "still-ready"})["load_count"] == 1
    _finish_daemon(proc)

    state = json.loads((repo_root / "RAPiDock" / "api_state.json").read_text(encoding="utf-8"))
    assert state["constructor_calls"] == 1
    assert state["run_attempts"] == 2
    assert state["run_calls"] == 1
    assert len(set(state["run_object_ids"])) == 1


def test_runner_surfaces_missing_python_api_at_startup(tmp_path: Path) -> None:
    from astrolabe.structure_processors.wrappers.rapidock_runner import RAPiDockRunner

    repo_root = tmp_path / "rapidock_repo"
    (repo_root / "RAPiDock").mkdir(parents=True)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "rapidock_global.pt").write_text("stub", encoding="utf-8")
    runner = RAPiDockRunner(
        {
            "python_bin": sys.executable,
            "repo_path": str(repo_root),
            "model_dir": str(model_dir),
            "ckpt": "rapidock_global.pt",
            "response_cache_dir": str(tmp_path / "cache"),
            "work_dir": str(tmp_path / "work"),
        }
    )

    with pytest.raises(RuntimeError, match="RAPiDock/API.py"):
        runner.ping()
    assert runner._proc is None


def test_scoped_esm_cache_preserves_rng_in_child_process() -> None:
    # The test changes the global torch RNG and temporarily replaces a module's
    # pretrained loader. Keep both changes in a child with no real weights.
    script = r"""
import types

import torch

from astrolabe.structure_processors.wrappers.rapidock_runtime import (
    ESM2_EXPECTED_SHAPE, _ScopedESMCache, _scoped_pretrained,
)

MODEL_NAME = "esm2_t33_650M_UR50D"
alphabet = object()
shape = (*ESM2_EXPECTED_SHAPE, alphabet, True)
constructor_calls = []
loader_calls = []


class FakeESM2:
    def __init__(self, num_layers, embed_dim, attention_heads, alphabet, token_dropout):
        constructor_calls.append(self)
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.alphabet = alphabet
        self.token_dropout = token_dropout
        self.device = "cpu"
        torch.rand(4096)

    def eval(self):
        return self

    def cuda(self):
        self.device = "cuda"
        return self

    def cpu(self):
        self.device = "cpu"
        return self

    def embed(self):
        return ("fixed", 0.25)


class FakePretrained:
    def load_model_and_alphabet(self, model_name):
        assert model_name == MODEL_NAME
        loader_calls.append(model_name)
        return FakeESM2(*shape), alphabet


module = types.SimpleNamespace(pretrained=FakePretrained())
cache = _ScopedESMCache(
    pretrained=module.pretrained, torch_module=torch, esm2_class=FakeESM2,
    require_pinned_class=False,
)

torch.manual_seed(731)
models = []
rng_values = []
for size in (17, 9):
    with _scoped_pretrained(module, cache):
        model, model_alphabet = module.pretrained.load_model_and_alphabet(MODEL_NAME)
        models.append(model)
        assert model_alphabet is alphabet
        assert model.eval().cuda().embed() == ("fixed", 0.25)
    assert module.pretrained is cache.pretrained
    assert model.device == "cpu"
    rng_values.append(torch.rand(size).tolist())

assert models[0] is models[1]
assert len(loader_calls) == 1
assert len(constructor_calls) == 2
assert cache.offload_count == 2

torch.manual_seed(731)
for size, observed in zip((17, 9), rng_values):
    FakeESM2(*shape)
    assert torch.rand(size).tolist() == observed


class WrongShapeESM2(FakeESM2):
    def __init__(self, num_layers, embed_dim, attention_heads, alphabet, token_dropout):
        super().__init__(12, embed_dim, attention_heads, alphabet, token_dropout)


wrong = types.SimpleNamespace(
    pretrained=types.SimpleNamespace(
        load_model_and_alphabet=lambda name: (WrongShapeESM2(*shape), alphabet)
    )
)
wrong_cache = _ScopedESMCache(
    pretrained=wrong.pretrained, torch_module=torch, esm2_class=WrongShapeESM2,
    require_pinned_class=False,
)
try:
    with _scoped_pretrained(wrong, wrong_cache):
        wrong.pretrained.load_model_and_alphabet(MODEL_NAME)
except RuntimeError as error:
    assert "Unsupported pinned ESM2 shape" in str(error)
else:
    raise AssertionError("unsupported ESM2 shape was accepted")
assert wrong.pretrained is wrong_cache.pretrained


class WrongConstructorESM2:
    def __init__(self, num_layers, embed_dim, attention_heads, alphabet):
        pass


try:
    _ScopedESMCache(
        pretrained=FakePretrained(), torch_module=torch, esm2_class=WrongConstructorESM2,
        require_pinned_class=False,
    )
except RuntimeError as error:
    assert "constructor parameters" in str(error)
else:
    raise AssertionError("unsupported ESM2 constructor was accepted")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("revision", "message"),
    [
        (None, "Cannot verify RAPiDock source revision"),
        (
            "8d4295a380b8d89a5ca62163d866e7d1cf6c7053",
            "restricted to official revision",
        ),
    ],
)
def test_official_runtime_rejects_unknown_or_sibling_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
    message: str,
) -> None:
    from astrolabe.structure_processors.wrappers import rapidock_runtime

    repo_root = tmp_path / "unknown_repo"
    repo_root.mkdir()
    (repo_root / "inference.py").write_text("", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "rapidock_global.pt").write_text("stub", encoding="utf-8")
    monkeypatch.setattr(rapidock_runtime, "_read_git_revision", lambda _path: revision)
    runtime = rapidock_runtime.build_rapidock_runtime(
        repo_path=repo_root,
        model_dir=model_dir,
        ckpt="rapidock_global.pt",
        confidence_model_dir=None,
        confidence_ckpt="best_model.pt",
        device="cpu",
    )
    assert isinstance(runtime, rapidock_runtime.OfficialRAPiDockRuntime)

    with pytest.raises(RuntimeError, match=message):
        runtime.load()

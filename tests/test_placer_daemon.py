from __future__ import annotations

import os
from pathlib import Path


from astrolabe.structure_processors.wrappers.placer_daemon import PlacerClient


def test_placer_daemon_loads_once_and_uses_fresh_inputs(tmp_path: Path) -> None:
    load_marker = tmp_path / "loads.log"
    input_marker = tmp_path / "inputs.log"
    placer_module_path = tmp_path / "PLACER.py"
    placer_module_path.write_text(
        f"""
from pathlib import Path
import os

LOAD_MARKER = Path({str(load_marker)!r})
INPUT_MARKER = Path({str(input_marker)!r})

def _append(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(value + "\\n")

class PLACERinput:
    def __init__(self):
        _append(INPUT_MARKER, "input")
        self._pdb = None
        self._cif = None
        self._name = None

    def pdb(self, value=None):
        if value is not None:
            self._pdb = value

    def cif(self, value=None):
        if value is not None:
            self._cif = value

    def name(self, value=None):
        if value is not None:
            self._name = value

class PLACER:
    def __init__(self, weights_path=None):
        _append(LOAD_MARKER, "load")
        self.weights_path = weights_path

    def run(self, input_object, nsamples):
        assert nsamples == 3
        assert input_object._pdb
        return {{
            2: {{"prmsd": 0.3, "model": "model-two"}},
            0: {{"prmsd": 0.1, "model": "model-zero"}},
            1: {{"prmsd": 0.2, "model": "model-one"}},
        }}
""",
        encoding="utf-8",
    )
    first_input = tmp_path / "first.pdb"
    second_input = tmp_path / "second.pdb"
    first_input.write_text("first\n", encoding="utf-8")
    second_input.write_text("second\n", encoding="utf-8")
    env = {
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), os.environ.get("PYTHONPATH", "")]
        )
    }
    client = PlacerClient(
        {"weights_path": None},
        mode="daemon",
        env=env,
    )

    first = client.predict(
        {"input_file": str(first_input), "num_samples": 3}
    )
    second = client.predict(
        {"input_file": str(second_input), "num_samples": 3}
    )
    pid = client.pid
    client.shutdown()

    assert first == second
    assert [item["key"] for item in first] == [2, 0, 1]
    assert client.backend == client.metadata["backend"] == "chemnet_placer"
    assert client._native.owner.spec.backend == "chemnet_placer"
    assert client.metadata["implementation"] == "PLACER"
    assert client.metadata["torch_device"] == "auto"
    assert client.metadata["dependency_management"] == "manual"
    assert client.metadata["install_automatically"] is False
    assert client.metadata["audited_revision"] == (
        "7dc5563300e7143582d85636bdd413d4c7688e9a"
    )
    assert client.metadata["module_origin"].endswith("PLACER.py")
    assert client.metadata["python_bin"]
    assert load_marker.read_text(encoding="utf-8").splitlines() == ["load"]
    assert input_marker.read_text(encoding="utf-8").splitlines() == [
        "input",
        "input",
    ]
    assert pid
    assert not Path(f"/proc/{pid}").exists()

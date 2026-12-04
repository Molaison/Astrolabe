from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from astrolabe.mutators.base import build_mutators
from astrolabe.mutators.native_daemons import NativeSequenceRunner


def _prepend_child_pythonpath(monkeypatch, path: Path) -> None:
    existing = os.environ.get("PYTHONPATH")
    value = str(path) if not existing else f"{path}{os.pathsep}{existing}"
    monkeypatch.setenv("PYTHONPATH", value)


def _write_sequence_factory(path: Path) -> None:
    path.write_text(
        dedent(
            """
            import json
            import os
            import random
            from pathlib import Path

            import numpy as np
            import torch

            from astrolabe.model_execution import kernel_handler


            def _append(payload):
                path = Path(os.environ["FAKE_SEQUENCE_AUDIT"])
                records = (
                    json.loads(path.read_text(encoding="utf-8"))
                    if path.exists()
                    else []
                )
                records.append(payload)
                path.write_text(json.dumps(records), encoding="utf-8")


            def loader(settings):
                config = dict(settings["runner_config"])
                constructor_random = [
                    random.random(),
                    float(np.random.random()),
                    float(torch.rand(1).item()),
                ]
                _append(
                    {
                        "event": "load",
                        "pid": os.getpid(),
                        "config": config,
                        "random": constructor_random,
                    }
                )
                calls = 0

                def infer(payload):
                    nonlocal calls
                    calls += 1
                    draws = [
                        random.random(),
                        float(np.random.random()),
                        float(torch.rand(1).item()),
                    ]
                    features = dict(payload["features"])
                    batch_size = int(features.get("batch_size", 1))
                    length = int(features.get("length", 3))
                    probs = torch.arange(
                        batch_size * length * 20,
                        dtype=torch.float32,
                    ).reshape(batch_size, length, 20)
                    _append(
                        {
                            "event": "infer",
                            "pid": os.getpid(),
                            "call": calls,
                            "random": draws,
                            "features": features,
                        }
                    )
                    return {
                        "sampling_probs": probs,
                        "feature_dict": features,
                        "name": features.get("name"),
                    }

                return infer, {
                    "output_dir": config["out_folder"],
                    "device": "cpu",
                }


            def sequence_factory(settings):
                return kernel_handler(settings, loader)
            """
        ).lstrip(),
        encoding="utf-8",
    )


def test_native_sequence_runner_loads_once_and_preserves_rng_and_cpu_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    factory_path = tmp_path / "fake_sequence_factory.py"
    _write_sequence_factory(factory_path)
    _prepend_child_pythonpath(monkeypatch, tmp_path)
    audit_path = tmp_path / "sequence-audit.json"
    monkeypatch.setenv("FAKE_SEQUENCE_AUDIT", str(audit_path))

    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)
    python_reference = random.Random(41)
    numpy_reference = np.random.RandomState(41)
    torch_reference = torch.Generator()
    torch_reference.manual_seed(41)

    constructor_expected = [
        python_reference.random(),
        float(numpy_reference.random()),
        float(torch.rand(1, generator=torch_reference).item()),
    ]
    parent_first_expected = [
        python_reference.random(),
        float(numpy_reference.random()),
        float(torch.rand(1, generator=torch_reference).item()),
    ]
    first_expected = [
        python_reference.random(),
        float(numpy_reference.random()),
        float(torch.rand(1, generator=torch_reference).item()),
    ]
    parent_second_expected = [
        python_reference.random(),
        float(numpy_reference.random()),
        float(torch.rand(1, generator=torch_reference).item()),
    ]
    second_expected = [
        python_reference.random(),
        float(numpy_reference.random()),
        float(torch.rand(1, generator=torch_reference).item()),
    ]
    output_dir = tmp_path / "sequence-output"
    runner = NativeSequenceRunner(
        backend="sequence-test",
        factory="fake_sequence_factory:sequence_factory",
        runner_config={
            "out_folder": str(output_dir),
            "temperature": 0.17,
            "seed": 77,
        },
    )
    try:
        parent_first = [
            random.random(),
            float(np.random.random()),
            float(torch.rand(1).item()),
        ]
        first = runner.design_sequences(
            name="first",
            batch_size=1,
            length=4,
        )
        parent_second = [
            random.random(),
            float(np.random.random()),
            float(torch.rand(1).item()),
        ]
        second = runner.design_sequences(
            name="second",
            batch_size=2,
            length=3,
        )

        records = json.loads(audit_path.read_text(encoding="utf-8"))
        loads = [record for record in records if record["event"] == "load"]
        inferences = [record for record in records if record["event"] == "infer"]
        assert len(loads) == 1
        assert loads[0]["pid"] == runner.pid
        assert loads[0]["pid"] != os.getpid()
        assert loads[0]["config"] == {
            "out_folder": str(output_dir),
            "temperature": 0.17,
            "seed": 77,
        }
        assert loads[0]["random"] == pytest.approx(constructor_expected)
        assert runner.output_dir == output_dir
        assert runner.device == "cpu"
        assert first["sampling_probs"].shape == (1, 4, 20)
        assert second["sampling_probs"].shape == (2, 3, 20)
        assert first["sampling_probs"].device.type == "cpu"
        assert second["sampling_probs"].device.type == "cpu"
        assert first["feature_dict"] == {
            "name": "first",
            "batch_size": 1,
            "length": 4,
        }
        assert second["feature_dict"] == {
            "name": "second",
            "batch_size": 2,
            "length": 3,
        }
        assert inferences[0]["random"] == pytest.approx(first_expected)
        assert inferences[1]["random"] == pytest.approx(second_expected)
        assert parent_first == pytest.approx(parent_first_expected)
        assert parent_second == pytest.approx(parent_second_expected)
    finally:
        runner.shutdown()


def test_native_mutator_factories_consume_mode_before_upstream_construction(
    tmp_path: Path, monkeypatch
) -> None:
    import astrolabe.mutators.native_daemons as native_daemons
    import astrolabe.mutators.wrappers.ligandmpnn_run as ligandmpnn_run

    captured = []

    class _NativeRunner:
        def __init__(self, *, backend, factory, runner_config):
            config = OmegaConf.to_container(runner_config, resolve=True)
            self.output_dir = Path(
                config.get("output_dir") or config.get("out_folder")
            )
            captured.append(
                {
                    "backend": backend,
                    "factory": factory,
                    "config": config,
                }
            )

        def shutdown(self):
            return None

    def _unexpected_upstream(*_args, **_kwargs):
        raise AssertionError("upstream runner was constructed in the parent")

    monkeypatch.setattr(native_daemons, "NativeSequenceRunner", _NativeRunner)
    monkeypatch.setattr(ligandmpnn_run, "LigandMPNN", _unexpected_upstream)
    mutator_conf = OmegaConf.create(
        {
            "mutator_terms": {
                "mpnn": {
                    "_type": "LigandMPNN",
                    "execution_mode": "daemon",
                    "temperature": 0.12,
                },
                "carbon": {
                    "_type": "carbondesign",
                    "execution_mode": "daemon",
                },
            },
            "LigandMPNN": {
                "out_folder": None,
                "temperature": 0.3,
                "checkpoint_ligand_mpnn": "/checkpoint.pt",
            },
            "CarbonDesign": {
                "repo_path": "/carbon-repo",
                "model_ckpt": "model.pt",
                "model_config": "model.json",
                "model_features": "features.json",
                "output_dir": None,
            },
        }
    )

    mutators = build_mutators(mutator_conf, tmp_path / "raw")
    try:
        assert {item["backend"] for item in captured} == {
            "ligandmpnn",
            "carbondesign",
        }
        assert {item["factory"] for item in captured} == {
            native_daemons.LIGANDMPNN_DAEMON_FACTORY,
            native_daemons.CARBONDESIGN_DAEMON_FACTORY,
        }
        mpnn = next(item for item in captured if item["backend"] == "ligandmpnn")
        carbon = next(item for item in captured if item["backend"] == "carbondesign")
        assert mpnn["config"]["temperature"] == 0.12
        assert mpnn["config"]["out_folder"] == str(tmp_path / "raw" / "LigandMPNN")
        assert "execution_mode" not in mpnn["config"]
        assert carbon["config"]["output_dir"] == str(
            tmp_path / "raw" / "CarbonDesign"
        )
        assert "execution_mode" not in carbon["config"]
        assert set(mutators) == {"mpnn", "carbon"}
    finally:
        for mutator in mutators.values():
            mutator.shutdown()


def _write_fake_ligandmpnn_site(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "sitecustomize.py").write_text(
        dedent(
            """
            import json
            import os
            import random
            import sys
            import types
            from pathlib import Path

            import torch
            from omegaconf import OmegaConf


            module = types.ModuleType(
                "astrolabe.mutators.wrappers.ligandmpnn_run"
            )


            def _append(payload):
                path = Path(os.environ["FAKE_LIGAND_AUDIT"])
                records = (
                    json.loads(path.read_text(encoding="utf-8"))
                    if path.exists()
                    else []
                )
                records.append(payload)
                path.write_text(json.dumps(records), encoding="utf-8")


            class LigandMPNN:
                def __init__(self, args):
                    self.config = OmegaConf.to_container(args, resolve=True)
                    self.base_folder = self.config["out_folder"]
                    self.device = torch.device("cpu")
                    _append(
                        {
                            "event": "load",
                            "pid": os.getpid(),
                            "config": self.config,
                        }
                    )

                def design_sequences(self, **features):
                    length = int(features.get("length", 3))
                    batch_size = int(features.get("batch_size", 1))
                    _append(
                        {
                            "event": "infer",
                            "pid": os.getpid(),
                            "features": features,
                            "python_random": random.random(),
                        }
                    )
                    probs = torch.softmax(
                        torch.arange(
                            batch_size * length * 20,
                            dtype=torch.float32,
                        ).reshape(batch_size, length, 20),
                        dim=-1,
                    )
                    if features.get("pdb_path_multi"):
                        return {
                            "multi_outputs": {
                                "first": {"sampling_probs": probs},
                                "second": {"sampling_probs": probs},
                            }
                        }
                    return {"sampling_probs": probs}


            module.LigandMPNN = LigandMPNN
            sys.modules[module.__name__] = module
            """
        ).lstrip(),
        encoding="utf-8",
    )
    return root


def test_ligandmpnn_daemon_factory_loads_once_and_preserves_joint_shapes(
    tmp_path: Path, monkeypatch
) -> None:
    fake_root = _write_fake_ligandmpnn_site(tmp_path / "fake-ligand")
    _prepend_child_pythonpath(monkeypatch, fake_root)
    audit_path = tmp_path / "ligand-audit.json"
    monkeypatch.setenv("FAKE_LIGAND_AUDIT", str(audit_path))
    output_dir = tmp_path / "ligand-output"
    config = {
        "out_folder": str(output_dir),
        "model_type": "ligand_mpnn",
        "checkpoint_ligand_mpnn": "/checkpoint.pt",
        "temperature": 0.21,
        "seed": 91,
        "number_of_batches": 2,
        "batch_size": 1,
    }
    runner = NativeSequenceRunner(
        backend="ligandmpnn",
        factory="astrolabe.mutators.native_daemons:ligandmpnn_daemon_factory",
        runner_config=config,
    )
    try:
        first = runner.design_sequences(
            pdb_path="/input.pdb",
            fixed_residues="A1",
            length=4,
        )
        second = runner.design_sequences(
            pdb_path_multi="/multi.json",
            fixed_residues_multi="/fixed.json",
            batch_size=2,
            length=3,
        )
        records = json.loads(audit_path.read_text(encoding="utf-8"))
        loads = [record for record in records if record["event"] == "load"]
        inferences = [record for record in records if record["event"] == "infer"]

        assert len(loads) == 1
        assert loads[0]["pid"] == runner.pid
        assert loads[0]["pid"] != os.getpid()
        assert loads[0]["config"] == config
        assert runner.output_dir == output_dir
        assert runner.device == "cpu"
        assert first["sampling_probs"].shape == (1, 4, 20)
        assert first["sampling_probs"].device.type == "cpu"
        assert set(second["multi_outputs"]) == {"first", "second"}
        assert second["multi_outputs"]["first"]["sampling_probs"].shape == (
            2,
            3,
            20,
        )
        assert inferences[0]["features"]["fixed_residues"] == "A1"
        assert inferences[1]["features"]["pdb_path_multi"] == "/multi.json"
        assert inferences[1]["features"]["fixed_residues_multi"] == "/fixed.json"
    finally:
        runner.shutdown()


@pytest.mark.parametrize("kind,expected", [("local", False), ("borrowed_remote", False),
                                           ("direct_remote", False), ("remote", True)])
def test_cooperative_sequence_transport_excludes_main_thread_owners(kind, expected):
    """Review P2: even a borrowed remote socket is not transport-thread safe."""
    from astrolabe.model_daemon import LocalModelOwner, OwnedModelDaemon
    from astrolabe.runtime.model_pool import BorrowedOwner

    remote = object.__new__(OwnedModelDaemon)
    remote._socket_path = Path("/not-contacted.sock")
    if kind == "local":
        owner = object.__new__(LocalModelOwner)
    elif kind == "borrowed_remote":
        owner = object.__new__(BorrowedOwner)
        owner._entry = SimpleNamespace(owner=remote)
    else:
        owner = remote
    runner = object.__new__(NativeSequenceRunner)
    runner.client = SimpleNamespace(owner=owner, direct_payload=kind == "direct_remote")
    assert runner.supports_cooperative_transport is expected

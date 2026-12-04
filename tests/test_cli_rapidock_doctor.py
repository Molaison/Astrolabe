from __future__ import annotations

import json
from pathlib import Path

import astrolabe.cli as cli


def _run(argv: list[str]) -> int:
    parser = cli._build_parser()
    ns = parser.parse_args(argv)
    handler = getattr(ns, "_handler", None)
    assert handler is not None
    return int(handler(ns))


def test_cli_env_doctor_reports_meeko_subprocess_import_failure(
    tmp_path: Path, capsys
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)

    python_bin = tmp_path / "python"
    python_bin.write_text(
        "#!/bin/sh\necho 'No module named meeko' >&2\nexit 7\n",
        encoding="utf-8",
    )
    python_bin.chmod(0o755)
    obabel = tmp_path / "obabel"
    obabel.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    obabel.chmod(0o755)
    vina = tmp_path / "vina"
    vina.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    vina.chmod(0o755)
    mk_prepare_ligand = tmp_path / "mk_prepare_ligand.py"
    mk_prepare_ligand.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    mk_prepare_ligand.chmod(0o755)

    (config_dir / "env.yaml").write_text(
        "\n".join(
            [
                f"obabel_path: {obabel}",
                "autodock:",
                f"  vina_path: {vina}",
                f"  mk_prepare_ligand: {mk_prepare_ligand}",
                "subprocess_envs:",
                "  meeko:",
                f"    python_bin: {python_bin}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (config_dir / "vina_task.yaml").write_text(
        "mutator:\n"
        "  mutator_terms:\n"
        "    redesign:\n"
        "      _type: random\n"
        "      predocker: [vina]\n"
        "predocker:\n"
        "  predocker_terms:\n"
        "    vina:\n"
        "      _type: autodock_vina\n",
        encoding="utf-8",
    )

    rc = _run(
        [
            "--config-dir",
            str(config_dir),
            "env",
            "doctor",
            "--task",
            "vina_task",
            "--strict",
            "--format",
            "json",
        ]
    )

    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert {
        "type": "meeko_subprocess",
        "name": "imports",
        "error": "Meeko subprocess import probe failed with exit code 7: No module named meeko",
    } in payload["python_deps"]["missing"]


def test_cli_env_doctor_reports_missing_tensorflow_for_af2_task(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    (config_dir / "env.yaml").write_text(
        f"weight_path:\n  alphafold: {weights_dir}\n",
        encoding="utf-8",
    )
    (config_dir / "af2_task.yaml").write_text(
        "\n".join(
            [
                "evaluator:",
                "  evaluator_terms:",
                "    AF2:",
                "      _type: alphafold2",
                "stages:",
                "  default:",
                "    evaluator: AF2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    real_import_module = __import__("importlib").import_module

    def _fake_import_module(name: str, package=None):
        if name == "tensorflow":
            raise ModuleNotFoundError("No module named 'tensorflow'")
        return real_import_module(name, package)

    monkeypatch.setattr("importlib.import_module", _fake_import_module)

    rc = _run(
        [
            "--config-dir",
            str(config_dir),
            "env",
            "doctor",
            "--task",
            "af2_task",
            "--python-deps",
        ]
    )

    assert rc == 2
    out = capsys.readouterr().out
    assert "PY MISS  import tensorflow" in out

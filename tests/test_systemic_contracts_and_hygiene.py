"""Systemic regression tests for Class 6 audit findings (AUD-P1-6, AUD-P2-18..25)."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


# ---------------------------------------------------------------------------
# 1. Source Manifest Completeness (AUD-P1-6)
# ---------------------------------------------------------------------------


def test_protein_beam_scientific_contract_includes_extracted_runtime_modules(tmp_path):
    from astrolabe.design.beam.protein_beam_contract import (
        _contract_source_paths,
        scientific_contract,
    )

    paths = _contract_source_paths()
    names = [path.name for path in paths]
    assert len(names) == len(set(names)), "contract source basenames must be unique"
    assert all(path.is_file() for path in paths)

    expected_runtime = {
        "run.py",
        "pipeline_setup.py",
        "pipeline_outputs.py",
        "pipeline_init.py",
        "pipeline_eval.py",
        "pipeline_logging.py",
        "pipeline_driver.py",
        "process_lifetime.py",
        "evaluation.py",
        "protein_beam_recovery.py",
        "native_sequence.py",
    }
    assert expected_runtime.issubset(set(names))

    af3_dir = tmp_path / "af3"
    af3_dir.mkdir()
    (af3_dir / "af3.bin").write_bytes(b"af3-weights")
    mpnn_ckpt = tmp_path / "ligand_mpnn.pt"
    mpnn_ckpt.write_bytes(b"mpnn-weights")

    cfg = OmegaConf.create(
        {
            "protein_beam": {},
            "evaluator": {"alphafold3": {"model_dir": str(af3_dir)}},
            "stages": {"default": {"mutators": ["mpnn0"]}},
            "mutator": {
                "mutator_terms": {"mpnn0": {"model_type": "ligand_mpnn"}},
                "LigandMPNN": {
                    "model_type": "ligand_mpnn",
                    "checkpoint_ligand_mpnn": str(mpnn_ckpt),
                },
            },
        }
    )
    contract, digest = scientific_contract(cfg)
    assert expected_runtime.issubset(contract["source_sha256"].keys())
    assert len(digest) == 64

    # Verify the digest responds to changes in an extracted runtime module.
    fake_setup = tmp_path / "pipeline_setup.py"
    fake_setup.write_text("# v1\n", encoding="utf-8")
    patched_paths = [
        fake_setup if p.name == "pipeline_setup.py" else p for p in paths
    ]
    from astrolabe.design.beam import protein_beam_contract as contract_mod

    orig_fn = contract_mod._contract_source_paths
    try:
        contract_mod._contract_source_paths = lambda: patched_paths
        _, digest_v1 = scientific_contract(cfg)
        fake_setup.write_text("# v2\n", encoding="utf-8")
        _, digest_v2 = scientific_contract(cfg)
    finally:
        contract_mod._contract_source_paths = orig_fn
    assert digest_v1 != digest_v2


def test_candidate_batch_runner_source_manifest_covers_runtime_and_cli_modules():
    from astrolabe.experimental.candidate_batch_runner import _source_manifest

    manifest = _source_manifest()
    paths = {entry["path"] for entry in manifest}
    required = {
        "run.py",
        "scripts/astrolabe",
        "astrolabe/runtime/pipeline_setup.py",
        "astrolabe/runtime/pipeline_outputs.py",
        "astrolabe/runtime/pipeline_driver.py",
        "astrolabe/cli/main.py",
        "astrolabe/cli/__main__.py",
    }
    assert required.issubset(paths)


# ---------------------------------------------------------------------------
# 2. Public Mutator Config Hygiene (AUD-P2-18)
# ---------------------------------------------------------------------------


def _minimal_mpnn_defaults():
    return {
        "model_type": "protein_mpnn",
        "temperature": 0.1,
        "ligand_mpnn_use_side_chain_context": 0,
        "design_pattern": None,
        "design_pattern_range": None,
    }


@pytest.mark.parametrize(
    "term_conf",
    [
        {"_type": "mpnn", "backend": "proteinmpnn", "multistate": "far_apart", "grouped": True},
        {"_type": "mpnn", "backend": "solublempnn", "multistate": "far_apart", "grouped": True},
        {"_type": "mpnn", "backend": "proteinmpnn", "multistate": "logits", "grouped": True},
        {"_type": "mpnn", "backend": "ligandmpnn", "grouped": True},
        {"_type": "mpnn", "backend": "proteinmpnn", "multistate": "far_apart", "grouped": False},
    ],
)
def test_public_mpnn_config_rejects_internal_grouped_option(tmp_path, monkeypatch, term_conf):
    from astrolabe.mutators.base import build_mutators
    from astrolabe.mutators.wrappers import ligandmpnn_run

    def _forbid_runner(*_args, **_kwargs):
        raise AssertionError("LigandMPNN runner must not be constructed for invalid public options")

    monkeypatch.setattr(ligandmpnn_run, "LigandMPNN", _forbid_runner)
    mutator_conf = OmegaConf.create(
        {
            "LigandMPNN": _minimal_mpnn_defaults(),
            "mutator_terms": {"candidate": term_conf},
            "enabled_aliases": ["candidate"],
        }
    )
    with pytest.raises(ValueError, match="grouped"):
        build_mutators(mutator_conf, tmp_path)


def test_dynamicmpnn_rejects_internal_grouped_option_before_runner_init(tmp_path, monkeypatch):
    from astrolabe.mutators.base import build_mutators
    from astrolabe.mutators.dynamicmpnn import DynamicMPNNMutator
    from astrolabe.mutators.wrappers import dynamicmpnn_run

    class _DummyRunner:
        def shutdown(self):
            return None

    with pytest.raises(ValueError, match="grouped"):
        DynamicMPNNMutator(_DummyRunner(), grouped=True)

    def _forbid_runner(*_args, **_kwargs):
        raise AssertionError("DynamicMPNNRunner must not be constructed for invalid options")

    monkeypatch.setattr(dynamicmpnn_run, "DynamicMPNNRunner", _forbid_runner)
    mutator_conf = OmegaConf.create(
        {
            "DynamicMPNN": {"temperature": 0.1},
            "mutator_terms": {"dyn": {"_type": "dynamicmpnn", "grouped": True}},
            "enabled_aliases": ["dyn"],
        }
    )
    with pytest.raises(ValueError, match="grouped"):
        build_mutators(mutator_conf, tmp_path)


def test_grouped_programmatic_factory_preserved_while_subclasses_reject_grouped():
    from astrolabe.mutators.base import _public_init_options
    from astrolabe.mutators.ligandmpnn import GroupedLigandMPNNMutator, LigandMPNNMutator
    from astrolabe.mutators.mpnn_logits import LogitMPNNMutator
    from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator

    class _DummyRunner:
        def shutdown(self):
            return None

    runner = _DummyRunner()
    grouped = GroupedLigandMPNNMutator(runner)
    assert type(grouped) is LigandMPNNMutator
    assert grouped.grouped is True
    assert grouped.name == "GroupedLigandMPNN"

    direct_grouped = LigandMPNNMutator(runner, grouped=True)
    assert direct_grouped.grouped is True

    with pytest.raises(ValueError, match="grouped"):
        MultistateProteinMPNNMutator(runner, grouped=True)
    with pytest.raises(ValueError, match="grouped"):
        LogitMPNNMutator(runner, grouped=True)

    for cls in (LigandMPNNMutator, MultistateProteinMPNNMutator, LogitMPNNMutator):
        options = _public_init_options(cls)
        assert "grouped" not in options
        assert "self" not in options
        assert "sequence_model_runner" not in options
        assert all(not key.startswith("_") for key in options)


# ---------------------------------------------------------------------------
# 3. Optional Loss Backend Lazy-Import Hygiene (AUD-P2-19)
# ---------------------------------------------------------------------------


def test_loss_modules_have_no_eager_top_level_optional_heavy_imports():
    forbidden_roots = {
        "Bio",
        "torch",
        "jax",
        "pyrosetta",
        "rdkit",
        "biotite",
        "scipy",
        "gemmi",
        "tensorflow",
        "openmm",
    }
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "astrolabe" / "losses").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        offenders.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_roots:
                    offenders.append(f"{path.name}:{node.lineno} from {node.module} import ...")
    assert offenders == []


def test_loss_registry_imports_with_broken_biopdb_and_biopdb_call_fails_loudly():
    probe = """
import importlib.abc
import importlib.machinery
import sys
import types

class _PoisonBioPDB(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "Bio":
            spec = importlib.machinery.ModuleSpec("Bio", self, is_package=True)
            spec.submodule_search_locations = []
            return spec
        if fullname == "Bio.PDB" or fullname.startswith("Bio.PDB."):
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        if spec.name == "Bio":
            mod = types.ModuleType("Bio")
            mod.__path__ = []
            return mod
        return None

    def exec_module(self, module):
        if module.__name__ == "Bio":
            return
        raise ImportError(f"simulated broken {module.__name__}")

for key in [k for k in sys.modules if k == "Bio" or k.startswith("Bio.")]:
    sys.modules.pop(key, None)
sys.meta_path.insert(0, _PoisonBioPDB())

from astrolabe.losses.utils import LossRegistry
from astrolabe.losses.base import loss_registry
import astrolabe.losses
from astrolabe.losses import channel_hole, interaction, structure

assert "Bio.PDB" not in sys.modules
assert isinstance(loss_registry, LossRegistry)
assert len(loss_registry._loss_functions) > 0
assert "plddt" in loss_registry._loss_functions
assert "channel_hole" in loss_registry._loss_functions

try:
    structure._load_full_structure("/nonexistent.pdb", "test")
except ImportError as exc:
    assert "simulated broken Bio.PDB" in str(exc)
else:
    raise AssertionError("expected ImportError when executing Bio.PDB helper")

try:
    channel_hole._load_structure("/nonexistent.pdb")
except ImportError as exc:
    assert "simulated broken Bio.PDB" in str(exc)
else:
    raise AssertionError("expected ImportError when executing channel_hole Bio.PDB helper")

print("LAZY_BIOPDB_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_BIOPDB_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. CLI Module Entry Point & Shared Posthoc CLI Resolver (AUD-P2-20..22)
# ---------------------------------------------------------------------------


def test_python_m_astrolabe_cli_help_succeeds_without_heavy_imports():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-m", "astrolabe.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "astrolabe" in proc.stdout.lower()

    probe = """
import runpy, sys
sys.argv = ["astrolabe.cli", "--help"]
try:
    runpy.run_module("astrolabe.cli", run_name="__main__")
except SystemExit as exc:
    assert exc.code in (0, None), f"unexpected exit code: {exc.code}"
heavy = sorted(m for m in ("torch", "jax", "pyrosetta", "biotite", "tensorflow") if m in sys.modules)
assert not heavy, f"heavy dependencies loaded on --help: {heavy}"
print("CLI_COLD_HELP_OK")
"""
    proc_cold = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_cold.returncode == 0, f"stderr:\n{proc_cold.stderr}\nstdout:\n{proc_cold.stdout}"
    assert "CLI_COLD_HELP_OK" in proc_cold.stdout


def test_shared_cli_compat_resolver_and_posthoc_scripts(tmp_path):
    compat = _load_module(
        "_test_cli_compat", REPO_ROOT / "scripts" / "validation" / "_cli_compat.py"
    )
    gpu_acc = _load_module(
        "_test_posthoc_gpu_acc",
        REPO_ROOT / "scripts" / "validation" / "posthoc_gpu_acceptance.py",
    )
    par_daemon = _load_module(
        "_test_posthoc_par_daemon",
        REPO_ROOT / "scripts" / "validation" / "posthoc_parallel_daemon.py",
    )
    par_final = _load_module(
        "_test_posthoc_par_final",
        REPO_ROOT / "scripts" / "validation" / "posthoc_parallel_final.py",
    )

    modern_root = tmp_path / "modern"
    (modern_root / "astrolabe" / "cli").mkdir(parents=True)
    (modern_root / "astrolabe" / "cli" / "main.py").write_text("# modern\n", encoding="utf-8")

    legacy_root = tmp_path / "legacy"
    (legacy_root / "astrolabe").mkdir(parents=True)
    (legacy_root / "astrolabe" / "cli.py").write_text("# legacy\n", encoding="utf-8")

    empty_root = tmp_path / "empty"
    empty_root.mkdir()

    assert compat.resolve_cli_module(modern_root) == "astrolabe.cli.main"
    assert compat.resolve_cli_file(modern_root) == modern_root / "astrolabe" / "cli" / "main.py"
    assert compat.resolve_cli_module(legacy_root) == "astrolabe.cli"
    assert compat.resolve_cli_file(legacy_root) == legacy_root / "astrolabe" / "cli.py"
    with pytest.raises(FileNotFoundError):
        compat.resolve_cli_entry(empty_root)

    # Rewrite accepts both legacy and modern frozen commands and retargets cleanly.
    legacy_cmd = ["python", "-m", "astrolabe.cli", "posthoc", "refold-run", "--format", "json"]
    modern_cmd = ["python", "-m", "astrolabe.cli.main", "posthoc", "refold-run", "--format", "json"]
    assert compat.rewrite_cli_module_command(legacy_cmd, target_repo_root=modern_root) == modern_cmd
    assert compat.rewrite_cli_module_command(legacy_cmd, target_repo_root=legacy_root) == legacy_cmd
    assert compat.rewrite_cli_module_command(modern_cmd, target_repo_root=legacy_root) == legacy_cmd
    with pytest.raises(ValueError):
        compat.rewrite_cli_module_command(["python", "-m", "other.cli"], target_repo_root=modern_root)

    # All 3 posthoc acceptance harnesses resolve CLI module from repo_root.
    out_dir = tmp_path / "out"
    manifest = tmp_path / "manifest.jsonl"
    config = tmp_path / "config.yaml"

    assert gpu_acc._prepared_commands(
        repo_root=legacy_root, out_root=out_dir, manifest=manifest, config=config
    )["public_caller"][1:3] == ["-m", "astrolabe.cli"]
    assert gpu_acc._prepared_commands(
        repo_root=modern_root, out_root=out_dir, manifest=manifest, config=config
    )["public_caller"][1:3] == ["-m", "astrolabe.cli.main"]
    with pytest.raises(gpu_acc.AcceptanceError):
        gpu_acc._prepared_commands(
            repo_root=empty_root, out_root=out_dir, manifest=manifest, config=config
        )

    for mod in (par_daemon, par_final):
        assert mod._public_command(
            python=Path("python"),
            manifest=manifest,
            out_root=out_dir,
            workers=2,
            repo_root=legacy_root,
        )[1:3] == ["-m", "astrolabe.cli"]
        assert mod._public_command(
            python=Path("python"),
            manifest=manifest,
            out_root=out_dir,
            workers=2,
            repo_root=modern_root,
        )[1:3] == ["-m", "astrolabe.cli.main"]
        with pytest.raises(mod.ParallelAcceptanceError):
            mod._public_command(
                python=Path("python"),
                manifest=manifest,
                out_root=out_dir,
                workers=2,
                repo_root=empty_root,
            )


def test_posthoc_continuation_validates_before_baseline_and_accepts_legacy_capsule(
    tmp_path, monkeypatch
):
    cont = _load_module(
        "_test_posthoc_continuation",
        REPO_ROOT / "scripts" / "validation" / "posthoc_continuation.py",
    )

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    base_root = tmp_path / "base_capsule"
    (base_root / "astrolabe").mkdir(parents=True)
    legacy_cli = base_root / "astrolabe" / "cli.py"
    legacy_cli.write_text("# legacy cli\n", encoding="utf-8")
    (base_root / "capsule_metadata.json").write_text('{"id": "base"}\n', encoding="utf-8")
    base_manifest_path = base_root / "source_manifest.json"
    base_manifest_path.write_text(
        json.dumps({"files": {"astrolabe/cli.py": _sha(legacy_cli)}}), encoding="utf-8"
    )

    cont_root = tmp_path / "cont_bundle"
    (cont_root / "astrolabe" / "cli").mkdir(parents=True)
    modern_cli = cont_root / "astrolabe" / "cli" / "main.py"
    modern_cli.write_text("# modern cli\n", encoding="utf-8")
    cont_legacy_cli = cont_root / "astrolabe" / "cli.py"
    cont_legacy_cli.write_text("# patched legacy cli\n", encoding="utf-8")

    patch_manifest = tmp_path / "patch_manifest.json"
    patch_manifest.write_text(
        json.dumps(
            {
                "schema": "astrolabe.posthoc-refold.continuation-bundle/v1",
                "base_capsule": str(base_root),
                "continuation_root": str(cont_root),
                "base_source_manifest_sha256": _sha(base_manifest_path),
                "changed_files": {
                    "astrolabe/cli.py": {
                        "base_sha256": _sha(legacy_cli),
                        "patched_sha256": _sha(cont_legacy_cli),
                    }
                },
                "added_files": {"astrolabe/cli/main.py": _sha(modern_cli)},
            }
        ),
        encoding="utf-8",
    )

    out_root = tmp_path / "run_out"
    out_root.mkdir()
    (out_root / "failure.json").write_text(
        json.dumps(
            {
                "error_type": "AcceptanceError",
                "error": "child stdout is not one JSON document",
            }
        ),
        encoding="utf-8",
    )

    baseline_calls = {"count": 0}
    public_cmd_holder = {
        "cmd": [sys.executable, "-m", "astrolabe.cli", "posthoc", "refold-run"]
    }

    fake_harness = SimpleNamespace(
        verify_frozen_inputs=lambda _out: {
            "prepared": {
                "repo_root": str(base_root),
                "commands": {"public_caller": list(public_cmd_holder["cmd"])},
            },
            "manifest_item": {"candidate_id": "c0"},
        },
        _invoke_baseline=lambda **_kw: (
            baseline_calls.__setitem__("count", baseline_calls["count"] + 1)
            or (_ for _ in ()).throw(AssertionError("baseline must not launch on invalid preflight"))
        ),
    )
    monkeypatch.setattr(cont, "_load_harness", lambda _root: fake_harness)
    monkeypatch.setattr(
        cont,
        "_committed_caller",
        lambda _h, *, out_root, item: {
            "stdout_parse": {"ok": True},
            "requests": {
                "rpc_delivered": 1,
                "request_reservations": 1,
                "inner_run_inference_invocations": 1,
                "inner_run_inference_completed": 1,
                "entrypoint_completed": 1,
            },
        },
    )

    # Case 1: Invalid frozen command must fail BEFORE state creation or baseline launch.
    public_cmd_holder["cmd"] = [sys.executable, "-m", "wrong.module", "posthoc"]
    with pytest.raises(cont.ContinuationError, match="astrolabe.cli"):
        cont.run_continuation(
            out_root=out_root,
            base_root=base_root,
            continuation_root=cont_root,
            patch_manifest=patch_manifest,
            verify_only=False,
        )
    assert baseline_calls["count"] == 0
    assert not (out_root / "continuation_state.json").exists()

    # Case 2: Legacy frozen `-m astrolabe.cli` command against legacy base capsule + modern
    # continuation bundle succeeds in verify_only preflight and hashes both CLI entries.
    public_cmd_holder["cmd"] = [sys.executable, "-m", "astrolabe.cli", "posthoc", "refold-run"]
    preflight = cont.run_continuation(
        out_root=out_root,
        base_root=base_root,
        continuation_root=cont_root,
        patch_manifest=patch_manifest,
        verify_only=True,
    )
    assert preflight["status"] == "PASS"
    assert preflight["continuation_bundle"]["base_cli_sha256"] == _sha(legacy_cli)
    assert preflight["continuation_bundle"]["cli_sha256"] == _sha(modern_cli)


# ---------------------------------------------------------------------------
# 5. Examples, Verification Scripts & Docs Cleanup (AUD-P2-23..25)
# ---------------------------------------------------------------------------


def test_example_02_composable_sequence_search_help_run_and_resume(tmp_path):
    script = REPO_ROOT / "examples" / "02_composable_sequence_search.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    out_dir = tmp_path / "example_run"
    run1 = subprocess.run(
        [sys.executable, str(script), "--output", str(out_dir), "--search", "beam"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert run1.returncode == 0, f"stderr:\n{run1.stderr}\nstdout:\n{run1.stdout}"
    assert "'shared':" in run1.stdout

    # Repeating the same command resumes cleanly with identical selection.
    run2 = subprocess.run(
        [sys.executable, str(script), "--output", str(out_dir), "--search", "beam"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert run2.returncode == 0, f"stderr:\n{run2.stderr}\nstdout:\n{run2.stdout}"
    assert run2.stdout == run1.stdout


def test_verification_scripts_and_docs_cleaned_of_removed_symbols():
    updated_scripts = [
        REPO_ROOT / "verification/evaluator_unification/audit15-physical-axes/read_native_raw.py",
        REPO_ROOT / "verification/selector/preparation-replay.py",
        REPO_ROOT / "verification/selector/structural-metrics/replay_close.py",
        REPO_ROOT / "verification/selector/hole-loss-replay.py",
        REPO_ROOT / "verification/predocker_state/penalty_replay.py",
        REPO_ROOT / "verification/predocker_state/replay.py",
        REPO_ROOT / "verification/trial/predocker_intake.py",
    ]
    removed_score_cls = "Standard" + "Scores"
    for path in updated_scripts:
        py_compile.compile(str(path), doraise=True)
        text = path.read_text(encoding="utf-8")
        assert "astrolabe.design.native_refinement_runtime" not in text
        assert f"import {removed_score_cls}" not in text
        assert f"{removed_score_cls}(" not in text

    # Verify _RAW_PREDICTION_CODEC actually exists on astrolabe.design.native_refinement
    from astrolabe.design.native_refinement import _RAW_PREDICTION_CODEC

    assert _RAW_PREDICTION_CODEC is not None

    doc_text = (REPO_ROOT / "docs/development/08_evaluator_score_execution.md").read_text(
        encoding="utf-8"
    )
    assert f"`utils.{removed_score_cls}` 只是弃用别名" not in doc_text
    assert f"`utils.{removed_score_cls}` 已移除" in doc_text

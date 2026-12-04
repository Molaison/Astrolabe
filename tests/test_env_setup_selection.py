from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "installation" / "env_setup.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_env_setup", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_local_pip_specs_fails_for_empty_vendor_dir(tmp_path: Path) -> None:
    module = _load_script_module()
    vendor_dir = tmp_path / "vendor" / "protenix"
    vendor_dir.mkdir(parents=True)

    try:
        module._validate_local_pip_specs(
            "gh", [f"-e {vendor_dir} --no-deps"]
        )
    except RuntimeError as exc:
        text = str(exc)
        assert "Local pip source validation failed for env 'gh'" in text
        assert "git submodule update --init --recursive --depth 1 --jobs 4" in text
        assert "submodule URLs recorded in `.gitmodules`" in text
    else:
        raise AssertionError("empty vendored pip path should fail preflight")


def test_repo_specs_cannot_target_vendored_submodule_subpaths() -> None:
    module = _load_script_module()
    repo_root = SCRIPT_PATH.parents[2]

    try:
        module._validate_repo_dest_not_submodule(
            {"dest": "{{REPO_ROOT}}/vendor/rpxdock/nested"},
            {"REPO_ROOT": str(repo_root)},
        )
    except RuntimeError as exc:
        text = str(exc)
        assert "inside vendored submodule path vendor/rpxdock" in text
        assert "vendor/rpxdock/nested" in text
    else:
        raise AssertionError("repo spec targeting a submodule child path should fail")


@pytest.mark.parametrize("fault", [None, "source_bytes", "patch_bytes", "commit", "missing_source"])
def test_snapshot_source_identity_does_not_require_model_weights(tmp_path: Path, monkeypatch, fault) -> None:
    module = _load_script_module()
    component = tmp_path / "vendor/snapshot"
    component.mkdir(parents=True)
    engine = component / "engine.py"
    engine.write_bytes(b"source\n")
    patch = tmp_path / "local.patch"
    patch.write_bytes(b"patch\n")
    manifest = {
        "source": "https://example.invalid/snapshot",
        "commit": "a" * 40,
        "files": [{"path": "engine.py", "size": 7,
                   "sha256": hashlib.sha256(engine.read_bytes()).hexdigest()}],
        "local_patch_sha256": {"local.patch": hashlib.sha256(patch.read_bytes()).hexdigest()},
        # A source-only installation must validate before these are downloaded.
        "runtime_assets": [{"path": "model.ckpt", "sha256": "b" * 64}],
    }
    if fault == "source_bytes":
        engine.write_bytes(b"alter!\n")  # Same size: size-only checks cannot detect this.
    elif fault == "patch_bytes":
        patch.write_bytes(b"other\n")
    elif fault == "commit":
        manifest["commit"] = "b" * 40
    elif fault == "missing_source":
        engine.unlink()
    (component / "SOURCE_PROVENANCE.json").write_text(json.dumps(manifest))
    inventory = tmp_path / "inventory.yaml"
    inventory.write_text(yaml.safe_dump({"components": {"snapshot": {
        "path": "vendor/snapshot", "source_mode": "pinned_raw_snapshot",
        "expected_url": "https://example.invalid/snapshot.git",
        "expected_commit": "a" * 40,
        "provenance_manifest": "vendor/snapshot/SOURCE_PROVENANCE.json",
        "required_files": ["engine.py"], "patch_group": None,
        "fork_candidate": False, "migration_status": "patch_owned",
    }}}))
    monkeypatch.setenv("GH_THIRD_PARTY_SOURCES", str(inventory))
    monkeypatch.setattr(module, "_gitmodules_urls", lambda _root: {})
    monkeypatch.setattr(module, "_gitmodules_branches", lambda _root: {})
    monkeypatch.setattr(module, "_gitlink_commits", lambda _root: {})
    monkeypatch.setattr(module, "_vendor_patch_script_groups", lambda _root: set())
    if fault is None:
        module._validate_third_party_source_inventory(tmp_path)
    else:
        diagnostic = {
            "source_bytes": "provenance SHA256 mismatch",
            "patch_bytes": "local patch SHA256 mismatch",
            "commit": "provenance commit",
            "missing_source": "provenance file is missing",
        }[fault]
        with pytest.raises(RuntimeError, match=diagnostic):
            module._validate_third_party_source_inventory(tmp_path)


def test_source_inventory_rejects_url_mismatch(monkeypatch) -> None:
    module = _load_script_module()
    urls = dict(module._gitmodules_urls(REPO_ROOT))
    urls["vendor/protenix"] = "https://example.invalid/protenix.git"
    monkeypatch.setattr(module, "_gitmodules_urls", lambda _repo_root: urls)

    try:
        module._validate_third_party_source_inventory(REPO_ROOT)
    except RuntimeError as exc:
        text = str(exc)
        assert ".gitmodules url for vendor/protenix" in text
        assert "https://example.invalid/protenix.git" in text
    else:
        raise AssertionError("source URL mismatch should fail")


def test_source_inventory_rejects_gitlink_mismatch(monkeypatch) -> None:
    module = _load_script_module()
    commits = dict(module._gitlink_commits(REPO_ROOT))
    commits["vendor/esm3"] = "0" * 40
    monkeypatch.setattr(module, "_gitlink_commits", lambda _repo_root: commits)

    with pytest.raises(RuntimeError, match="esm3: gitlink.*expected"):
        module._validate_third_party_source_inventory(REPO_ROOT)


def test_existing_git_repo_fetch_failure_is_visible(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    repo = tmp_path / "repos" / "example"
    (repo / ".git").mkdir(parents=True)

    def _fail_fetch(cmd, cwd=None):
        assert cmd == ["git", "fetch", "--all", "--tags"]
        assert cwd == str(repo)
        raise RuntimeError("fetch failed")

    monkeypatch.setattr(module, "_run", _fail_fetch)

    try:
        module._ensure_git_repo(
            {
                "url": "https://example.invalid/repo.git",
                "dest": str(repo),
            },
            {},
            non_interactive=True,
        )
    except RuntimeError as exc:
        assert "fetch failed" in str(exc)
    else:
        raise AssertionError("existing repo fetch failure should be visible")


def test_external_env_missing_prefix_fails_visibly(tmp_path: Path) -> None:
    module = _load_script_module()
    missing_prefix = tmp_path / "missing_env"
    ctx = {
        "root_prefix": tmp_path / "root",
        "micromamba": "/usr/bin/micromamba",
        "state_root": tmp_path / "state",
        "non_interactive": True,
        "force": False,
        "decisions": {},
        "substitutions": {
            "ROOT_PREFIX": str(tmp_path / "root"),
            "REPO_ROOT": str(REPO_ROOT),
        },
        "env": {},
        "conda_exe": None,
        "skip_commands": True,
        "rerun_steps": [],
        "clone_root": tmp_path / "repos",
    }

    try:
        module._setup_one_env(
            {
                "name": "existing_gh",
                "manager": "external",
                "prefix": str(missing_prefix),
            },
            ctx,
        )
    except RuntimeError as exc:
        text = str(exc)
        assert "external env 'existing_gh' prefix is missing" in text
        assert str(missing_prefix / "bin" / "python") in text
        assert "manager=micromamba" in text
    else:
        raise AssertionError("missing external env prefix should fail before setup")


def test_external_env_missing_python_bin_fails_visibly(tmp_path: Path) -> None:
    module = _load_script_module()
    missing_python = tmp_path / "existing_env" / "bin" / "python"

    try:
        module._resolve_external_env_prefix(
            "existing_gh",
            {"name": "existing_gh", "manager": "external", "python_bin": str(missing_python)},
            {},
        )
    except RuntimeError as exc:
        text = str(exc)
        assert "external env 'existing_gh' python_bin does not exist" in text
        assert str(missing_python) in text
    else:
        raise AssertionError("missing external python_bin should fail")


def test_external_env_non_executable_python_bin_fails_visibly(tmp_path: Path) -> None:
    module = _load_script_module()
    python_bin = tmp_path / "existing_env" / "bin" / "python"
    python_bin.parent.mkdir(parents=True)
    python_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    try:
        module._resolve_external_env_prefix(
            "existing_gh",
            {"name": "existing_gh", "manager": "external", "python_bin": str(python_bin)},
            {},
        )
    except RuntimeError as exc:
        text = str(exc)
        assert "external env 'existing_gh' python_bin is not executable" in text
        assert str(python_bin) in text
    else:
        raise AssertionError("non-executable external python_bin should fail")

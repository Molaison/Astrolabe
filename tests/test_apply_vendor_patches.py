from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "maintenance" / "apply_vendor_patches.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_apply_vendor_patches", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_materialize_fork_worktree_rejects_uninitialized_vendor_dir(tmp_path: Path) -> None:
    module = _load_script_module()
    parent_repo = tmp_path / "parent"
    parent_repo.mkdir()
    subprocess.check_call(["git", "init"], cwd=parent_repo)
    vendor_dir = parent_repo / "vendor" / "demo"
    vendor_dir.mkdir(parents=True)
    patch_path = tmp_path / "demo.patch"
    patch_path.write_text("", encoding="utf-8")
    module.VENDOR_PATCHES = {
        "demo": {
            "default_root": vendor_dir,
            "patch": patch_path,
            "sentinels": {"pkg/module.py": ("patched",)},
        }
    }
    out_dir = tmp_path / "fork_worktree"

    try:
        module.main(["--only", "demo", "--materialize-fork-worktree", str(out_dir)])
    except SystemExit as exc:
        text = str(exc)
        assert "Vendor checkout path is not a git repository root" in text
        assert str(parent_repo.resolve()) in text
    else:
        raise AssertionError("uninitialized vendor directory should fail before worktree add")
    assert not out_dir.exists()

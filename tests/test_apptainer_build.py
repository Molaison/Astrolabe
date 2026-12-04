from __future__ import annotations

import importlib.util
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "containers" / "apptainer_build.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_apptainer_build", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_git_build_context_excludes_ignored_and_untracked_files(tmp_path: Path) -> None:
    module = _load_script_module()

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo_root, check=True)
    (repo_root / ".gitignore").write_text(
        "weights/\n*.cache\nastrolabe/generated/\n", encoding="utf-8"
    )
    (repo_root / "src.py").write_text("print('tracked')\n", encoding="utf-8")
    (repo_root / "weights").mkdir()
    (repo_root / "weights" / "model.pt").write_bytes(b"large")
    (repo_root / "weights" / "generated.py").write_text("ignored\n", encoding="utf-8")
    (repo_root / "scratch.cache").write_text("cache\n", encoding="utf-8")
    (repo_root / "scratch.py").write_text("scratch\n", encoding="utf-8")
    (repo_root / "untracked.txt").write_text("untracked\n", encoding="utf-8")
    (repo_root / "docs").mkdir()
    (repo_root / "docs" / "guide.md").write_text("docs\n", encoding="utf-8")
    (repo_root / "tests").mkdir()
    (repo_root / "tests" / "test_build.py").write_text("test\n", encoding="utf-8")
    (repo_root / "logs").mkdir()
    (repo_root / "logs" / "generated.py").write_text("generated\n", encoding="utf-8")
    (repo_root / "outputs").mkdir()
    (repo_root / "outputs" / "generated.py").write_text("generated\n", encoding="utf-8")
    (repo_root / "astrolabe" / "generated").mkdir(parents=True)
    (repo_root / "astrolabe" / "generated" / "module.py").write_text(
        "ignored\n", encoding="utf-8"
    )
    task_link = repo_root / ".codex-tasks" / "task" / "links" / "missing"
    task_link.parent.mkdir(parents=True)
    task_link.symlink_to(tmp_path / "missing-output")
    subprocess.run(
        ["git", "add", ".gitignore", "src.py", ".codex-tasks", "docs", "tests"],
        cwd=repo_root,
        check=True,
    )
    (repo_root / ".codex-tasks" / "generated.py").write_text(
        "generated\n", encoding="utf-8"
    )

    tracked = module._tracked_build_context_files(repo_root)
    stage_repo = module._stage_build_context(repo_root, tmp_path / "stage", tracked)

    assert tracked == (Path(".gitignore"), Path("src.py"))
    assert (stage_repo / "src.py").exists()
    assert not (stage_repo / "weights").exists()
    assert not (stage_repo / "scratch.cache").exists()
    assert not (stage_repo / "scratch.py").exists()
    assert not (stage_repo / "untracked.txt").exists()
    assert not (stage_repo / ".codex-tasks").exists()
    assert not (stage_repo / "docs").exists()
    assert not (stage_repo / "tests").exists()


@pytest.mark.parametrize(
    "offender",
    (
        Path("astrolabe/initializers/rfd3_spec.py"),
        Path("astrolabe/generated module.py"),
        Path("run.py"),
    ),
)
def test_git_build_context_rejects_untracked_runtime_python_sources(
    tmp_path: Path, offender: Path
) -> None:
    module = _load_script_module()

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo_root, check=True)
    (repo_root / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repo_root, check=True)
    source = repo_root / offender
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("runtime source\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        module._tracked_build_context_files(repo_root)

    message = str(exc_info.value)
    assert "Untracked runtime Python source files" in message
    assert str(repo_root.resolve()) in message
    assert str(offender) in message
    assert "astrolabe/**/*.py and run.py" in message


def test_ananas_build_input_validates_archive_and_inner_binary(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    archive = tmp_path / module.ANANAS_ARCHIVE_NAME
    payload = b"x" * 2_508_152
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("ananas", payload)
    monkeypatch.setattr(module, "ANANAS_ARCHIVE_SHA256", module._sha256_file(archive))
    monkeypatch.setattr(
        module, "ANANAS_BINARY_SHA256", hashlib.sha256(payload).hexdigest()
    )

    assert module._validate_ananas_archive(archive) == archive
    monkeypatch.setattr(module, "ANANAS_BINARY_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="binary checksum mismatch"):
        module._validate_ananas_archive(archive)


def test_rosetta_build_input_requires_exact_manifest_file_set(tmp_path: Path) -> None:
    module = _load_script_module()
    repo = tmp_path / "repo"
    manifest = repo / "container" / "rosetta-tools.manifest.tsv"
    manifest.parent.mkdir(parents=True)
    payload = b"print('molfile')\n"
    rel_path = "source/scripts/python/public/molfile_to_params.py"
    manifest.write_text(
        "sha256\tsize_bytes\tpath\n"
        f"{hashlib.sha256(payload).hexdigest()}\t{len(payload)}\t{rel_path}\n",
        encoding="utf-8",
    )
    archive = tmp_path / "rosetta-tools.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo(rel_path)
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))

    assert module._validate_rosetta_tools_archive(archive, repo) == archive
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo(rel_path)
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
        extra = tarfile.TarInfo("unexpected.txt")
        extra.size = 1
        handle.addfile(extra, io.BytesIO(b"x"))
    with pytest.raises(SystemExit, match="non-exact file set"):
        module._validate_rosetta_tools_archive(archive, repo)


@pytest.mark.parametrize(
    ("member_type", "member_name", "error"),
    [
        (tarfile.SYMTYPE, "unsafe-link", "unsafe/non-regular"),
        (tarfile.LNKTYPE, "unsafe-hardlink", "unsafe/non-regular"),
        (tarfile.CHRTYPE, "unsafe-device", "unsafe/non-regular"),
        (tarfile.REGTYPE, "/absolute", "unsafe/non-regular"),
        (tarfile.REGTYPE, "../traversal", "unsafe/non-regular"),
        (tarfile.REGTYPE, None, "duplicate"),
    ],
)
def test_rosetta_build_input_rejects_unsafe_archive_members(
    tmp_path: Path,
    member_type: bytes,
    member_name: str | None,
    error: str,
) -> None:
    module = _load_script_module()
    repo = tmp_path / "repo"
    manifest = repo / "container" / "rosetta-tools.manifest.tsv"
    manifest.parent.mkdir(parents=True)
    payload = b"print('molfile')\n"
    rel_path = "source/scripts/python/public/molfile_to_params.py"
    manifest.write_text(
        "sha256\tsize_bytes\tpath\n"
        f"{hashlib.sha256(payload).hexdigest()}\t{len(payload)}\t{rel_path}\n",
        encoding="utf-8",
    )
    archive = tmp_path / "rosetta-tools.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        required = tarfile.TarInfo(rel_path)
        required.size = len(payload)
        handle.addfile(required, io.BytesIO(payload))
        bad = tarfile.TarInfo(member_name or rel_path)
        bad.type = member_type
        if member_type in {tarfile.SYMTYPE, tarfile.LNKTYPE}:
            bad.linkname = "../outside"
            handle.addfile(bad)
        elif member_type == tarfile.CHRTYPE:
            handle.addfile(bad)
        else:
            bad.size = len(payload)
            handle.addfile(bad, io.BytesIO(payload))

    with pytest.raises(SystemExit, match=error):
        module._validate_rosetta_tools_archive(archive, repo)


def test_pyrosetta_builder_rejects_missing_license_or_verified_wheel(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    monkeypatch.setattr(module, "_detect_apptainer", lambda: "/usr/bin/apptainer")
    with pytest.raises(SystemExit, match="pyrosetta-license"):
        module.main([])
    with pytest.raises(SystemExit, match="exactly one verified"):
        module.main(
            [
                "--accept-license",
                "pyrosetta-license",
            ]
        )
    wheel = tmp_path / module.PYROSETTA_WHEEL_NAME
    wheel.write_bytes(b"approved-wheel")
    monkeypatch.setattr(
        module,
        "PYROSETTA_ALLOWED_SHA256",
        {module._sha256_file(wheel)},
    )
    monkeypatch.setattr(module, "PYROSETTA_WHEEL_SIZE", wheel.stat().st_size)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="--build-cache"):
        module.main(
            [
                "--accept-license",
                "pyrosetta-license",
                "--build-input",
                str(wheel),
                "--skip-build",
            ]
        )
    with pytest.raises(SystemExit, match="Astrolabe_af3.sif"):
        module.main(
            [
                "--accept-license",
                "pyrosetta-license",
                "--build-cache",
                str(tmp_path / "build-cache"),
                "--build-input",
                str(wheel),
                "--skip-build",
            ]
        )


def test_record_image_identity_rejects_existing_bad_provenance(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    image = tmp_path / "image.sif"
    image.write_bytes(b"image-bytes")
    sidecar = Path(str(image) + ".sha256")
    metadata = Path(str(image) + ".build.json")
    sidecar.write_text("%s  image.sif\n" % ("0" * 64), encoding="ascii")

    with pytest.raises(SystemExit, match="checksum sidecar mismatch"):
        module._record_image_identity({}, image)

    actual = module._sha256_file(image)
    sidecar.write_text("%s  image.sif\n" % actual, encoding="ascii")
    metadata.write_text("[]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="build metadata does not match"):
        module._record_image_identity({}, image)

    identity = module._record_image_identity(
        {}, image, replace_provenance=True
    )
    assert json.loads(metadata.read_text(encoding="utf-8"))["sha256"] == actual
    assert identity["sha256"] == actual


def test_python_runner_preserves_child_error_without_traceback(tmp_path: Path) -> None:
    module = _load_script_module()
    engine = tmp_path / "apptainer"
    engine.write_text("#!/bin/sh\necho 'invalid input: choose an existing file' >&2\nexit 2\n")
    engine.chmod(0o755)
    runner_path = tmp_path / "runner.py"
    module.write_python_runner(runner_path, apptainer=str(engine), sif_path="unused.sif", use_nv=False)
    result = subprocess.run([sys.executable, str(runner_path), "-c", "pass"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "invalid input" in result.stderr
    assert "Traceback" not in result.stderr


def test_main_skip_build_rejects_missing_or_contractless_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    image = tmp_path / "image.sif"
    image.write_bytes(b"sif")
    monkeypatch.setattr(module, "_detect_apptainer", lambda: "/usr/bin/apptainer")
    monkeypatch.setattr(
        module,
        "_inspect_image",
        lambda **_kwargs: pytest.fail("invalid provenance must fail before inspect"),
    )
    argv = [
        "--skip-build",
        "--output",
        str(image),
        "--without-pyrosetta",
    ]

    with pytest.raises(SystemExit, match="requires existing schema-v5"):
        module.main(argv)
    metadata_path = Path(str(image) + ".build.json")
    assert not metadata_path.exists()
    assert not Path(str(image) + ".sha256").exists()

    metadata_path.write_text(
        json.dumps(
            {
                "size": image.stat().st_size,
                "sha256": module._sha256_file(image),
                "build_features": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="schema-v5"):
        module.main(argv)
    assert "build_contract" not in json.loads(metadata_path.read_text(encoding="utf-8"))
    assert not Path(str(image) + ".sha256").exists()

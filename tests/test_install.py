from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "install.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_test_gh_bootstrap", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_conda_records(module, root: Path, specs) -> None:
    env_root = root / "envs" / module.APPTAINER_BOOTSTRAP_ENV
    conda_meta = env_root / "conda-meta"
    conda_meta.mkdir(parents=True, exist_ok=True)
    (conda_meta / "history").write_text("fake transaction\n", encoding="utf-8")
    for spec in specs:
        name, _separator, version = spec.partition("=")
        (conda_meta / f"{name}-{version}-fake_0.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "version": version,
                    "build": "fake_0",
                    "build_number": 0,
                    "channel": "conda-forge",
                    "subdir": "linux-64",
                    "sha256": "0" * 64,
                    "url": (
                        "https://conda.anaconda.org/conda-forge/linux-64/"
                        f"{name}-{version}-fake_0.conda"
                    ),
                }
            ),
            encoding="utf-8",
        )


def _materialize_fake_apptainer_tiers(module, cmd) -> None:
    root = Path(cmd[cmd.index("--root-prefix") + 1])
    env_root = root / "envs" / module.APPTAINER_BOOTSTRAP_ENV
    installed_specs = []
    if any(spec in cmd for spec in module.APPTAINER_RUNTIME_PACKAGES):
        installed_specs.extend(module.APPTAINER_RUNTIME_PACKAGES)
        for name in ("apptainer", "squashfuse"):
            executable = env_root / "bin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
    if any(spec in cmd for spec in module.APPTAINER_BUILD_PACKAGES):
        installed_specs.extend(module.APPTAINER_BUILD_PACKAGES)
        for name in ("meson", "ninja"):
            executable = env_root / "bin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
        capability = env_root / "include" / "sys" / "capability.h"
        capability.parent.mkdir(parents=True, exist_ok=True)
        capability.write_text("/* stub */\n", encoding="utf-8")
        for name in ("setcap", "getcap"):
            executable = env_root / "sbin" / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
    _write_fake_conda_records(module, root, installed_specs)


def test_download_url_stops_after_bounded_no_progress(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    calls = []

    def fail_without_progress(*_args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("connection closed without bytes")

    monkeypatch.setattr(module, "download_url", fail_without_progress)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="no_progress_attempts=3/3"):
        module._download_url(
            "https://example.invalid/asset",
            tmp_path / "asset.bin",
            dry_run=False,
            attempts=3,
        )

    assert len(calls) == 3
    assert all(call["attempts"] == 1 for call in calls)


def test_download_url_stops_at_total_deadline_despite_progress(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    destination = tmp_path / "asset.bin"
    part = Path(str(destination) + ".part")
    ticks = iter((0.0, 0.0, 2.0))
    calls = []

    def progressing_failure(*_args, **_kwargs):
        calls.append(1)
        part.write_bytes(b"progress")
        raise RuntimeError("connection closed after progress")

    monkeypatch.setattr(module, "download_url", progressing_failure)
    monkeypatch.setattr(module, "DOWNLOAD_PROGRESS_DEADLINE_SECONDS", 1.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))

    with pytest.raises(RuntimeError, match="deadline_seconds=1.0"):
        module._download_url(
            "https://example.invalid/asset",
            destination,
            dry_run=False,
        )

    assert calls == [1]


def test_validate_pyrosetta_wheel_requires_exact_size_and_sha(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    wheel = tmp_path / module.PYROSETTA_WHEEL_NAME
    wheel.write_bytes(b"wheel")
    checksum = module._sha256_file(wheel)
    monkeypatch.setattr(module, "PYROSETTA_ALLOWED_SHA256", {checksum})
    monkeypatch.setattr(module, "PYROSETTA_WHEEL_SIZE", wheel.stat().st_size + 1)
    with pytest.raises(SystemExit, match="size mismatch"):
        module._validate_pyrosetta_wheel(wheel)

    monkeypatch.setattr(module, "PYROSETTA_WHEEL_SIZE", wheel.stat().st_size)
    monkeypatch.setattr(module, "PYROSETTA_ALLOWED_SHA256", {"0" * 64})
    with pytest.raises(SystemExit, match="checksum mismatch"):
        module._validate_pyrosetta_wheel(wheel)


def test_stage_rosetta_tools_quarantines_corrupt_cached_archive(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    payload = b"print('molfile')\n"
    rel_path = "source/scripts/python/public/molfile_to_params.py"
    manifest = tmp_path / "rosetta-tools.manifest.tsv"
    manifest.write_text(
        "sha256\tsize_bytes\tpath\n"
        f"{hashlib.sha256(payload).hexdigest()}\t{len(payload)}\t{rel_path}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "ROSETTA_TOOLS_MANIFEST", manifest)
    build_cache = tmp_path / "cache"
    target = (
        build_cache
        / "sources"
        / "rosetta"
        / module.ROSETTA_TOOLS_ARCHIVE_NAME
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not-a-tar")
    checkout = target.parent / f"checkout-{module.ROSETTA_TOOLS_COMMIT}"
    source = checkout / rel_path
    source.parent.mkdir(parents=True)
    source.write_bytes(payload)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=""),
    )
    monkeypatch.setattr(
        module.subprocess,
        "check_output",
        lambda *_args, **_kwargs: module.ROSETTA_TOOLS_COMMIT + "\n",
    )
    monkeypatch.setattr(module, "_run", lambda *_args, **_kwargs: None)

    assert module._stage_rosetta_tools_cache(
        build_cache=build_cache, dry_run=False
    ) == target
    assert list(target.parent.glob(target.name + ".invalid.*"))
    assert module._validate_rosetta_tools_archive(target) == target


def test_af2_extraction_ignores_unneeded_regular_files_and_rejects_links(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    archive = tmp_path / "params.tar"
    required = "params_model_1.npz"
    with tarfile.open(archive, "w") as handle:
        payload = b"required"
        info = tarfile.TarInfo(required)
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
        extra = tarfile.TarInfo("LICENSE")
        extra.size = 7
        handle.addfile(extra, io.BytesIO(b"license"))
    output = tmp_path / "output"

    module._extract_tar(archive, output, members=(required,), dry_run=False)

    assert (output / required).read_bytes() == b"required"
    assert not (output / "LICENSE").exists()

    with tarfile.open(archive, "w") as handle:
        payload = b"required"
        info = tarfile.TarInfo(required)
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
        link = tarfile.TarInfo("unsafe-link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        handle.addfile(link)
    with pytest.raises(RuntimeError, match="non-regular"):
        module._extract_tar(archive, output, members=(required,), dry_run=False)


def test_submodule_index_validation_rejects_incomplete_checkout(monkeypatch) -> None:
    module = _load_script_module()

    def fake_run(cmd, **kwargs):
        del kwargs
        if cmd[:3] == ["git", "submodule", "status"]:
            return SimpleNamespace(
                returncode=0,
                stdout=b" 1234567 vendor/rhofold (heads/main)\n",
                stderr=b"",
            )
        assert cmd == ["git", "diff", "--cached", "--quiet", "--"]
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"")

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    with pytest.raises(SystemExit, match="vendor/rhofold.*clean checkout"):
        module._validate_submodule_indexes(dry_run=False)


def test_bootstrap_protenix_env_var_missing_path_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_script_module()
    for key in module.PROTENIX_ENV_BY_REL_PATH.values():
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(module, "_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        module,
        "_detect_apptainer",
        lambda explicit, dry_run=False, root=None, bootstrap="auto", build_tools=False: explicit or "/usr/bin/apptainer",
    )

    missing = tmp_path / "existing" / "protenix" / "release_model" / "missing_constraint.pt"
    missing.parent.mkdir(parents=True)
    monkeypatch.setenv("GH_WEIGHT_PROTENIX_CONSTRAINT", str(missing))

    try:
        module.main(
            [
                "--profile",
                "protenix_missing",
                "--root",
                str(tmp_path / "root"),
                    "--sif",
                    str(tmp_path / "images" / "gh.sif"),
                    "--software",
                    "protenix",
                "--allow-missing-af3",
                "--skip-build",
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--dry-run",
            ]
        )
    except SystemExit as exc:
        text = str(exc)
        assert "Required resource path does not exist for GH_WEIGHT_PROTENIX_CONSTRAINT" in text
        assert str(missing) in text
    else:
        raise AssertionError("missing Protenix env-var path should fail visibly")


def test_surfpro_missing_manual_tool_fails_before_side_effects(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    commands = []
    monkeypatch.setattr(
        module,
        "_run",
        lambda cmd, *, cwd=None, dry_run=False: commands.append(cmd),
    )
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    repo = tmp_path / "surfpro"
    source = repo / "fairseq" / "models" / "surface_protein_model.py"
    source.parent.mkdir(parents=True)
    source.write_text("# source\n", encoding="utf-8")
    checkpoint = tmp_path / "weights" / "checkpoint_best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    pdb_to_xyzrn = tmp_path / "tools" / "pdb_to_xyzrn"
    pdb_to_xyzrn.parent.mkdir()
    pdb_to_xyzrn.write_text("#!/bin/sh\n", encoding="utf-8")
    pdb_to_xyzrn.chmod(0o755)

    with pytest.raises(SystemExit, match="SurfPro MSMS"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--software",
                "surfpro",
                "--surfpro-python",
                str(python),
                "--surfpro-repo",
                str(repo),
                "--surfpro-checkpoint",
                str(checkpoint),
                "--surfpro-pdb-to-xyzrn",
                str(pdb_to_xyzrn),
                "--skip-build",
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--dry-run",
            ]
        )
    assert commands == []


def test_surfpro_rejects_checkpoint_basename_runtime_cannot_resolve(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    with pytest.raises(SystemExit, match="must be named checkpoint_best.pt"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--software",
                "surfpro",
                "--surfpro-checkpoint",
                str(tmp_path / "custom-cath.pt"),
                "--skip-build",
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--dry-run",
            ]
        )


def test_missing_af3_requires_explicit_allow_missing(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    monkeypatch.delenv("GH_WEIGHT_AF3", raising=False)

    monkeypatch.setattr(
        module,
        "_detect_apptainer",
        lambda explicit, dry_run=False, root=None, bootstrap="auto", build_tools=False: explicit or "/usr/bin/apptainer",
    )

    try:
        module.main(
            [
                "--root",
                str(tmp_path),
                "--skip-build",
                "--skip-import-smoke",
                "--skip-doctor",
            ]
        )
    except SystemExit as exc:
        assert "--af3-weights is required" in str(exc)
    else:
        raise AssertionError("missing AF3 weights should fail without --allow-missing-af3")


def test_af2_full_size_but_invalid_archive_is_quarantined_and_retried(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    data_dir = tmp_path / "alphafold2"
    archive = data_dir / ".downloads" / Path(module.AF2_PARAMS_URL).name
    archive.parent.mkdir(parents=True)

    def write_archive(path: Path, *, unsafe: bool) -> None:
        with tarfile.open(path, "w") as handle:
            for name in module.AF2_PARAM_FILES:
                payload = b"parameter"
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))
            if unsafe:
                link = tarfile.TarInfo("unsafe-link")
                link.type = tarfile.SYMTYPE
                link.linkname = "../outside"
                handle.addfile(link)

    write_archive(archive, unsafe=True)
    stale_invalid = archive.with_name(archive.name + ".invalid.previous-run")
    stale_invalid.write_bytes(b"old-invalid")
    downloads = []

    def fake_download(_url, destination, **_kwargs):
        downloads.append(destination)
        if not destination.exists():
            write_archive(destination, unsafe=False)

    monkeypatch.setattr(module, "_download_url", fake_download)
    monkeypatch.setattr(module, "_validate_af2_archive", lambda _path: None)

    def validate_fake(path: Path) -> None:
        missing = [name for name in module.AF2_PARAM_FILES if not (path / name).is_file()]
        if missing:
            raise RuntimeError(f"missing {missing[0]}")

    monkeypatch.setattr(module, "_validate_af2_params_dir", validate_fake)

    module._download_af2_params(data_dir, dry_run=False)

    assert downloads == [archive, archive]
    assert all(
        (data_dir / "params" / name).is_file() for name in module.AF2_PARAM_FILES
    )
    assert not list(archive.parent.glob(archive.name + ".invalid.*"))


def test_default_core_requires_pyrosetta_license_before_auto_download(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()

    monkeypatch.setattr(module, "_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        module,
        "_detect_apptainer",
        lambda explicit, dry_run=False, root=None, bootstrap="auto", build_tools=False: explicit or "/usr/bin/apptainer",
    )

    with pytest.raises(SystemExit, match="pyrosetta-license"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--skip-build",
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--allow-missing-af3",
                "--dry-run",
            ]
        )


def test_missing_manual_resource_fails_before_any_install_side_effect(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    side_effects = []
    monkeypatch.setattr(
        module,
        "_run",
        lambda *args, **kwargs: side_effects.append(("run", args, kwargs)),
    )
    monkeypatch.setattr(
        module,
        "_download_public_assets",
        lambda **kwargs: side_effects.append(("download", kwargs)),
    )
    monkeypatch.setattr(
        module,
        "_detect_apptainer",
        lambda *args, **kwargs: side_effects.append(("apptainer", args, kwargs)) or "/usr/bin/apptainer",
    )

    with pytest.raises(SystemExit, match="RF3/RFD3 repository"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--software",
                "rf3",
                "--download-assets",
                "--skip-import-smoke",
                "--skip-doctor",
            ]
        )

    assert side_effects == []


def test_software_manifest_lock_times_out_without_touching_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    manifest = tmp_path / "software-manifest.json"
    manifest.write_text('{"software": {}}\n', encoding="utf-8")
    original = manifest.read_bytes()
    lock_path = manifest.with_name(manifest.name + ".lock")
    lock_path.touch()
    monkeypatch.setattr(module, "SOFTWARE_MANIFEST_LOCK_TIMEOUT_SECONDS", 0.05)

    with lock_path.open("a+b") as lock_handle:
        module.fcntl.flock(lock_handle.fileno(), module.fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="Timed out waiting"):
            module._write_software_manifest(
                manifest,
                selected=("dssp",),
                markers={"dssp": []},
                dry_run=False,
            )

    assert manifest.read_bytes() == original


def test_skip_build_rejects_metadata_free_sif_before_runtime_setup(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    sif = tmp_path / "image.sif"
    sif.write_bytes(b"x" * 1_000_000)
    af3 = tmp_path / "af3"
    af3.mkdir()

    with pytest.raises(SystemExit, match="adjacent schema-v5 build metadata"):
        module.main(
            [
                "--root",
                str(tmp_path / "root"),
                "--sif",
                str(sif),
                "--software",
                "alphafold3",
                "--af3-weights",
                str(af3),
                "--skip-build",
                "--skip-submodules",
            ]
        )

    assert not Path(str(sif) + ".sha256").exists()


def test_sif_identity_rejects_tampered_licensed_build_contract(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    sif = tmp_path / "image.sif"
    sif.write_bytes(b"x" * 1_000_000)
    contract = {
        "schema_version": 5,
        "context_sha256": "1" * 64,
        "definition_sha256": "2" * 64,
        "external_inputs": [
            {"path": "/cache/wheel.whl", "size": 1, "sha256": "3" * 64}
        ],
        "build_features": ["pyrosetta"],
        "accepted_licenses": ["pyrosetta-license"],
    }
    metadata = {
        "sha256": hashlib.sha256(b"x" * 1_000_000).hexdigest(),
        "size": sif.stat().st_size,
        "build_features": ["pyrosetta"],
        "build_contract": contract,
        "build_fingerprint": hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    metadata_path = Path(str(sif) + ".build.json")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert module._sif_identity(sif, build_features=("pyrosetta",))[
        "build_metadata"
    ] == str(metadata_path)
    assert module._sif_identity(sif, build_features=None)["build_features"] == [
        "pyrosetta"
    ]

    metadata["build_contract"]["definition_sha256"] = "4" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(SystemExit, match="contract fingerprint mismatch"):
        module._sif_identity(sif, build_features=("pyrosetta",))


def test_bootstrapped_apptainer_requires_site_uidmap_helpers(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()

    commands = []

    def fake_which(name: str) -> str | None:
        if name == "micromamba":
            return "/bin/sh"
        return None

    def fake_run(cmd, *, cwd=None, dry_run=False):
        commands.append((cmd, cwd, dry_run))
        if cmd[:2] == ["/bin/sh", "create"]:
            _materialize_fake_apptainer_tiers(module, cmd)

    monkeypatch.setattr(module.shutil, "which", fake_which)
    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(module, "_missing_uidmap_helpers", lambda: ("newuidmap", "newgidmap"))

    af3 = tmp_path / "af3"
    af3.mkdir()

    try:
        module.main(
            [
                "--profile",
                "ty2",
                "--root",
                str(tmp_path / "root"),
                "--software",
                "autodock-vina",
                "--af3-weights",
                str(af3),
                "--skip-submodules",
                "--skip-import-smoke",
                "--skip-doctor",
                "--fakeroot",
            ]
        )
    except SystemExit as exc:
        text = str(exc)
        assert "newuidmap" in text
        assert "newgidmap" in text
        assert "--apptainer-bin" in text
        assert "--remote" in text
        assert "--skip-build" in text
        assert "--sif <path>" in text
    else:
        raise AssertionError("bootstrapped Apptainer should fail without uidmap helpers")

    assert any(cmd[0][:2] == ["/bin/sh", "create"] for cmd in commands)
    create_cmd = next(cmd[0] for cmd in commands if cmd[0][:2] == ["/bin/sh", "create"])
    assert all(package in create_cmd for package in module.APPTAINER_BUILD_PACKAGES)
    assert not any(
        any(str(part).endswith("apptainer_build.py") for part in cmd[0])
        for cmd in commands
    )


def test_apptainer_environment_lock_timeout_is_visible(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    lock_path = module._apptainer_env_lock_path(tmp_path)
    lock_path.parent.mkdir(parents=True)
    lock_path.touch()
    monkeypatch.setattr(module, "APPTAINER_ENV_LOCK_TIMEOUT_SECONDS", 0.05)

    with lock_path.open("a+b") as lock_handle:
        module.fcntl.flock(lock_handle.fileno(), module.fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="Timed out waiting"):
            module._ensure_apptainer_tiers(
                tmp_path,
                dry_run=False,
                runtime=True,
                build_tools=False,
            )


@pytest.mark.parametrize("record_bytes", [b"[]\n", b"\xff"])
def test_apptainer_malformed_record_is_untrusted_and_quarantined(
    tmp_path: Path, record_bytes: bytes,
) -> None:
    module = _load_script_module()
    env_root = tmp_path / "envs" / module.APPTAINER_BOOTSTRAP_ENV
    conda_meta = env_root / "conda-meta"
    conda_meta.mkdir(parents=True)
    (conda_meta / "history").write_text("created\n", encoding="utf-8")
    (conda_meta / "broken.json").write_bytes(record_bytes)

    assert module._resolved_conda_records(env_root) == [{}]
    assert module._prepare_apptainer_env_action(env_root, dry_run=False) == "create"
    assert not env_root.exists()
    assert len(list((tmp_path / "envs").glob("_gh_apptainer.incomplete.*"))) == 1


def test_apptainer_failed_create_releases_lock_and_retry_reuses_root(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script_module()
    commands = []
    first_attempt = True

    monkeypatch.setattr(
        module.shutil,
        "which",
        lambda name: "/bin/sh" if name == "micromamba" else None,
    )

    def fake_run(cmd, *, cwd=None, dry_run=False):
        nonlocal first_attempt
        commands.append(list(cmd))
        if cmd[:2] == ["/bin/sh", "create"] and first_attempt:
            first_attempt = False
            env_bin = (
                tmp_path
                / "envs"
                / module.APPTAINER_BOOTSTRAP_ENV
                / "bin"
            )
            env_bin.mkdir(parents=True)
            (env_bin / "apptainer").write_text("partial\n", encoding="utf-8")
            cache_file = tmp_path / "pkgs" / "retained-package.conda"
            cache_file.parent.mkdir()
            cache_file.write_text("retained\n", encoding="utf-8")
            raise SystemExit("simulated micromamba interruption")
        if cmd[:2] in (
            ["/bin/sh", "create"],
            ["/bin/sh", "install"],
        ):
            _materialize_fake_apptainer_tiers(module, cmd)

    monkeypatch.setattr(module, "_run", fake_run)

    with pytest.raises(SystemExit, match="simulated micromamba interruption"):
        module._ensure_apptainer_tiers(
            tmp_path,
            dry_run=False,
            runtime=True,
            build_tools=False,
        )

    env_root = module._ensure_apptainer_tiers(
        tmp_path,
        dry_run=False,
        runtime=True,
        build_tools=False,
    )
    assert commands[0][:2] == ["/bin/sh", "create"]
    assert commands[1][:2] == ["/bin/sh", "create"]
    assert (tmp_path / "pkgs" / "retained-package.conda").read_text() == "retained\n"
    assert not list((tmp_path / "envs").glob("_gh_apptainer.incomplete.*"))
    marker = json.loads((env_root / ".gh-bootstrap-tiers.json").read_text())
    assert marker["runtime"]["ready"] is True
    managed_micromamba = tmp_path / ".bin" / "micromamba"
    managed_micromamba.parent.mkdir(parents=True)
    managed_micromamba.write_text("#!/bin/sh\n", encoding="utf-8")
    module._clean_dedicated_bootstrap_cache(tmp_path, dry_run=False)
    assert any("clean" in command for command in commands)

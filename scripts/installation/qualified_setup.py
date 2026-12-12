"""Layered-host preflight and installation of the independent OpenDDE v2 release."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
import subprocess

from astrolabe.utils.asset_download import sha256_file, validate_file
from installation.asset_prefetch import (
    HF_SNAPSHOT_FILE_SPECS, HF_SNAPSHOT_REPOS, HF_SNAPSHOT_REQUIRED_FILES, _write_json_atomic,
)

# Original, uncompressed Google parameters (repository qualification record).
AF3_ORIGINAL = (1_146_811_260, "d5ae64bddf52099e4a855aed24dc83ecf87a7263f60c653faf72cf7fcfb5a372")
# General-purpose checkpoint from the 2.0.0 release manifest, NOT the design checkpoint.
# Runtime/ABI from the native stock GPU receipt; the wrapper imports the
# provider catalog (OmegaConf + JSON Schema), not just the upstream package.
V2_PACKAGES = ("opendde==2.0.0", "torch==2.13.0+cu126", "jsonschema==4.26.0", "omegaconf==2.3.1")
OPENDDE_V2 = (2_043_703_343, "7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492")


def model_files(selected, af3_dir, hub, v2_dir, common_assets):
    if "alphafold3" in selected:
        yield "alphafold3", "af3.bin", af3_dir and af3_dir / "af3.bin", AF3_ORIGINAL
    if "opendde-v2" in selected:
        for name, spec in [("checkpoint/opendde_v2.pt", OPENDDE_V2), *(
            (name, asset[1:]) for name, asset in common_assets.items() if name.startswith("common/")
        )]:
            yield "opendde-v2", name, v2_dir and v2_dir / name, spec
    for name, (repo, revision) in HF_SNAPSHOT_REPOS.items():
        owner = "esmfold2" if name == "esmfold2-ccd" else name
        if owner not in selected:
            continue
        snapshot = hub / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        for filename in HF_SNAPSHOT_REQUIRED_FILES[name]:
            spec = HF_SNAPSHOT_FILE_SPECS.get(name, {}).get(filename)
            yield owner, filename, snapshot / filename, spec


def inventory(files):
    result = []
    for software, name, path, contract in files:
        size = path.stat().st_size if path and path.is_file() else None
        expected = contract[0] if contract else None
        status = ("missing" if size is None else "size-mismatch" if
                  (not size or expected is not None and size != expected) else "present-unverified")
        result.append(dict(software=software, file=name, path=str(path) if path else None,
                           local_bytes=size, expected_bytes=expected, status=status))
    return result


def filesystem(path):
    existing = next(item for item in (path, *path.parents) if item.exists())
    return {"path": str(path), "available_bytes": shutil.disk_usage(existing).free,
            "device": existing.stat().st_dev}


def verify_local_models(files, *, external_hub):
    for owner, name, path, contract in files:
        if owner not in {"alphafold3", "opendde-v2"} and not (external_hub and owner in HF_SNAPSHOT_REQUIRED_FILES):
            continue
        if not path or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"{owner}: missing site file {name}: {path}")
        if contract:
            size, digest = contract
            if path.stat().st_size != size:
                raise ValueError(f"{owner}: expected {size} bytes in {path}")
            validate_file(path, minimum_size=size, expected_sha256=digest, use_adjacent_stamp=False)


def install_opendde_v2(root, uv, cache, wheel_args):
    """Never merge the v2 Torch distribution into either shared base."""
    from containers.overlay_layers import _hardlink_cache, _prefix_lock
    prefix = root / "envs/opendde-v2"
    python = prefix / "bin/python"
    packages = V2_PACKAGES
    with _prefix_lock(prefix):
        _hardlink_cache(prefix, cache)
        owner = prefix / ".astrolabe-opendde-v2"
        if prefix.exists() and any(prefix.iterdir()) and not owner.is_file():
            raise ValueError(f"Refusing to modify unmanaged environment {prefix}")
        prefix.mkdir(exist_ok=True)
        owner.touch(exist_ok=True)
        if not python.is_file():
            subprocess.run([uv, "--no-config", "venv", "--allow-existing", "--python", "3.12",
                            "--cache-dir", cache, prefix], check=True)
        subprocess.run([uv, "--no-config", "pip", "install", "--python", python, "--cache-dir", cache,
                        "--link-mode", "hardlink", "--torch-backend", "cu126", *wheel_args, *packages], check=True)
        probe = ("import sys; sys.path.insert(0,sys.argv[1]); "
                 "from astrolabe.runtime import provider_runtime; "
                 "from astrolabe.evaluators.wrappers.opendde_daemon import create_served_handler; "
                 "from importlib.metadata import version; import torch; "
                 "from runner import batch_inference; "
                 "assert version('opendde') == '2.0.0' and torch.__version__ == '2.13.0+cu126' "
                 "and torch.version.cuda == '12.6'")
        subprocess.run([python, "-I", "-c", probe, Path(__file__).resolve().parents[2]], check=True)
        return {"python": str(python), "requirements": packages, "native_import": "passed"}


def locked_wheel_inventory(base_inputs, repo, pip_sources, wheelhouse):
    from collections import defaultdict
    import re
    from installation.package_metadata import canonicalize_name, compatible_tags, cpython_tags

    locks = defaultdict(dict)
    tags = {}
    for base, spec in base_inputs.items():
        version = tuple(map(int, spec["python_version"].split(".")))
        tags[base] = set(cpython_tags(version)) | set(compatible_tags(version, "cp" + "".join(map(str, version))))
        inputs = [Path(spec["lock_file"])]
        if base == "base-v1":
            inputs.extend(repo / "container" / f"requirements.{extra}.lock" for extra in ("selectors", "rna"))
        for path in inputs:
            for line in path.read_text().replace("\\\n", " ").splitlines():
                match = re.match(r"^([\w.-]+)==(\S+)\s+", line)
                if match:
                    key = canonicalize_name(match[1]) + "==" + match[2]
                    locks[base][key] = set(re.findall(r"--hash=sha256:([a-f0-9]{64})", line))
    return verified_wheel_inventory(locks, tags, pip_sources, wheelhouse)


def verified_wheel_inventory(locks, tags, pip_sources, wheelhouse):
    """Index only explicit pip HTTP cache bodies / flat wheels, never installed packages."""
    from email.parser import BytesParser
    from zipfile import BadZipFile, ZipFile
    from installation.package_metadata import InvalidWheelFilename, parse_wheel_filename

    archives = []
    seen = {base: set() for base in locks}
    candidates = list(wheelhouse.glob("*.whl")) if wheelhouse else []
    for source in pip_sources:
        if not (source / "http-v2").is_dir():
            raise ValueError(f"--pip-source-cache needs a pip cache with http-v2/: {source}")
        candidates.extend((source / "http-v2").glob("*/*/*/*/*/*.body"))
    for src in sorted(candidates):
        filename = src.name
        if filename.endswith(".body"):
            try:
                with ZipFile(src) as archive:
                    metadata = next((n for n in archive.namelist() if n.count("/") == 1 and n.endswith(".dist-info/WHEEL")), None)
                    if not metadata or archive.getinfo(metadata).file_size > 131072:
                        continue
                    headers = BytesParser().parsebytes(archive.read(metadata))
            except BadZipFile:
                continue  # pip also caches metadata, sdists and index pages
            stem = metadata.split("/")[0].removesuffix(".dist-info")
            build = "-" + headers["Build"] if headers["Build"] else ""
            filename = f"{stem}{build}-{headers['Tag']}.whl"
        if filename != Path(filename).name:
            continue
        try:
            name, version, _, wt = parse_wheel_filename(filename)
        except InvalidWheelFilename:
            continue
        key = f"{name}=={version}"
        bases = [base for base in locks if key in locks[base] and tags[base].intersection(wt)]
        if not bases:
            continue
        digest = sha256_file(src)
        matched = [base for base in bases if digest in locks[base][key]]
        if matched:
            archives.append({"source": str(src), "wheel": filename, "pin": key, "sha256": digest,
                             "bytes": src.stat().st_size, "bases": matched})
            for base in matched:
                seen[base].add(key)
    return {"archives": archives, "without_verified_local_wheel": {
        base: sorted(set(pins) - seen[base]) for base, pins in locks.items()
    }}


def wheel_links(archives, cache):
    # Per-digest locations avoid collisions between different builds with the same wheel name.
    locations = set()
    for archive in {(row["sha256"], row["wheel"]): row for row in archives}.values():
        directory = cache / "locked-wheels" / archive["sha256"]
        directory.mkdir(parents=True, exist_ok=True)
        link = directory / archive["wheel"]
        source = Path(archive["source"])
        try:
            link.symlink_to(source)
        except FileExistsError:
            if not link.is_symlink() or not link.is_file() or (not link.samefile(source) and
                    sha256_file(link) != archive["sha256"]):
                raise ValueError(f"Conflicting wheel cache entry: {link}")
        locations.add(directory)
    return [item for directory in sorted(locations) for item in ("--find-links", str(directory))]

def local_micromamba(archive, bin_dir, digest):
    import os
    import tarfile
    from tempfile import TemporaryDirectory

    validate_file(archive, expected_sha256=digest, use_adjacent_stamp=False)
    directory = bin_dir / ("micromamba-" + digest)
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "micromamba"
    with TemporaryDirectory(dir=directory) as tmp, tarfile.open(archive, "r:bz2") as tar:
        member = tar.getmember("bin/micromamba")
        if not member.isfile():
            raise ValueError(f"No regular bin/micromamba in {archive}")
        staged = Path(tmp) / binary.name
        with tar.extractfile(member) as src, staged.open("xb") as dest:
            shutil.copyfileobj(src, dest)
        staged.chmod(0o755)
        os.replace(staged, binary)
    return binary

@contextmanager
def shared_asset_lock(cache):
    if cache is None:
        yield
        return
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".asset-install.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another installer is preparing assets in {cache}; rerun after it completes.") from exc
        yield

def publish_root_entry(root, repo, python):
    """Launch the installed console script against this install's own env group."""
    import shlex
    from installation.env_setup import _write_text_atomic

    console = python.parent / "astrolabe"
    if not console.is_file():
        raise ValueError(f"No installed Astrolabe console script at {console}")
    config = root / "config"
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "config"], cwd=repo).decode().split("\0")
    entries = set()
    for item in filter(None, paths):
        parts = Path(item).parts
        if len(parts) >= 2:
            relative = Path(*parts[:3] if parts[1] == "env" else parts[:2])
            if relative not in {Path("config/env/env_local.yaml"), Path("config/env/runtime_local.json")}:
                entries.add(relative)
    for relative in sorted(entries):
        source, target = repo / relative, root / relative
        if target.is_symlink() and target.readlink() == source:
            continue
        if target.exists() or target.is_symlink():
            raise ValueError(f"Refusing to replace installation config at {target}")
        target.symlink_to(source, target_is_directory=source.is_dir())
    launcher = root / "bin/astrolabe"
    body = ("#!/bin/sh\n# Astrolabe layered-host entry\nunset ASTROLABE_RUNTIME_ACTIVE PYTHONPATH PYTHONHOME\n"
            + "export PYTHONNOUSERSITE=1 ASTROLABE_RUNTIME_CONFIG="
            + shlex.quote(str(config / "env/runtime_local.json")) + "\nexec "
            + shlex.join([str(console), "--config-dir", str(config)]) + ' "$@"\n')
    if launcher.exists() and not launcher.read_text().startswith("#!/bin/sh\n# Astrolabe layered-host entry\n"):
        raise ValueError(f"Refusing to replace unmanaged launcher {launcher}")
    _write_text_atomic(launcher, body)
    launcher.chmod(0o755)
    return str(launcher)


def publish_cached_af3_entry(root, repo, profile_path, image_identity):
    """Project a validated, plain Apptainer installation onto the canonical CLI launcher."""
    import json
    import shlex
    from installation.env_setup import _write_text_atomic
    from astrolabe.config.software_catalog import af3_install_scope
    site = json.loads(profile_path.read_text())
    # A caller must not silently lose an overlay or PATH prepend in this projection.
    if site.get("overlays") or site["env_prepends"]:
        raise ValueError("This cached AF3 entry needs a plain image profile")
    env = dict(site["env_defaults"])
    # GPU selection belongs to the launcher/admission, not the install shell.
    env.pop("NVIDIA_VISIBLE_DEVICES", None)
    binds = [b + ":ro" if b.endswith(":/models/alphafold3") else b for b in site["binds"]]
    common = dict(engine=site["apptainer_bin"], image=site["sif"], python=site["container_python"],
                  repo_mount=site["container_repo_root"], env=env, binds=binds)
    config = root / "config/env/runtime_local.json"
    payload = {"version": 1, "af3_install_scope": af3_install_scope(), "image_sha256": image_identity["sha256"],
               "profiles": [dict(common, command=["run"])]}
    _write_text_atomic(config, json.dumps(payload, indent=2))
    entry = root / "bin/astrolabe"
    marker = "#!/bin/sh\n# Astrolabe cached-image entry\n"
    if entry.exists() and not entry.read_text().startswith(marker):
        raise ValueError(f"Refusing to replace unmanaged entry {entry}")
    _write_text_atomic(entry, marker + 'unset ASTROLABE_RUNTIME_ACTIVE\nif [ -z "${ASTROLABE_RUNTIME_CONFIG:-}" ]; then export ASTROLABE_RUNTIME_CONFIG='
                       + shlex.quote(str(config)) + "; fi\nexec " + shlex.quote(str(repo / "scripts/astrolabe"))
                       + ' "$@"\n')
    entry.chmod(0o755)
    return entry


@contextmanager
def deployment_receipt(root, plan):
    import json
    path = root / "assets/cached-release-install.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        previous = json.loads(path.read_text())
        for key in ("software", "image", "model_files"):
            if previous.get(key) != plan.get(key):
                raise ValueError(f"Different cached deployment already owns {root}; use a new root.")
    _write_json_atomic(path, dict(plan, status="installing"))
    try:
        yield
    except BaseException as error:
        _write_json_atomic(path, dict(plan, status="failed", error_type=type(error).__name__, error=str(error)))
        raise


def install_cached(args, repo, selected, common_assets):
    """Deploy the verified AF3 SIF plus optionally licensed, private child interpreters."""
    import argparse
    import json
    import os
    import sys
    from astrolabe.config.software_catalog import SOFTWARE, MODEL_LICENSE_URLS, af3_install_scope

    supported = {"alphafold3", "opendde-v2", "esmfold2"}
    models = set(selected)
    if "alphafold3" not in models or not models <= supported:
        raise ValueError("cached-host supports alphafold3 with optional esmfold2 and/or opendde-v2; use layered-host for all.")
    if not args.sif or not args.download_cache or not args.apptainer_bin:
        raise ValueError("cached-host needs --sif, --apptainer-bin and a dedicated --download-cache")
    if args.activate_checkout or args.skip_import_smoke or args.skip_doctor or args.skip_assets or args.env_default:
        raise ValueError("cached-host never activates the checkout or skips import, Doctor, or asset checks; use explicit paths.")
    root, cache = Path(args.root).expanduser().resolve(), Path(args.download_cache).expanduser().resolve()
    hf = Path(args.hf_source_cache).expanduser().resolve() if args.hf_source_cache else None
    v2 = Path(args.opendde_v2_assets).expanduser().resolve() if args.opendde_v2_assets else None
    af3 = Path(args.af3_weights).expanduser().resolve() if args.af3_weights else None
    blockers = []
    if "esmfold2" in models and hf is None:
        blockers.append("Supply --hf-source-cache containing the pinned Full and CCD snapshots.")
    if hf and (cache.is_relative_to(hf) or root.is_relative_to(hf)):
        blockers.append("The writable cache and install root must not overlap the read-only Hub source.")
    licenses = {SOFTWARE[n].license_id for n in models if n != "alphafold3"}
    accepted = {key.strip() for raw in args.accept_license for key in raw.split(",")}
    unknown = accepted - {s.license_id for s in SOFTWARE.values() if s.license_id}
    if unknown:
        blockers.append("Unknown license ID; no licenses were accepted.")
    blockers.extend(f"Explicit license acceptance required: --accept-license {v}" for v in sorted(licenses-accepted))
    files = list(model_files(models, af3, hf or root / "missing-hub", v2, common_assets))
    inventory_rows = inventory(files)
    blockers.extend(f"{r['software']}:{r['file']} {r['status']}" for r in inventory_rows if r['status'] != "present-unverified")
    plan = {"software": sorted(models), "af3_install_scope": af3_install_scope(), "model_files": inventory_rows,
            "required_licenses": sorted(licenses), "accepted_licenses": sorted(accepted), "blockers": blockers,
            "license_urls": {key: MODEL_LICENSE_URLS[key] for key in sorted(licenses | {"af3-terms"})},
            "source_checkouts": [], "cache": filesystem(cache), "root": filesystem(root), "image": args.sif,
            "model_download_bytes": 0, "inference_executed": False}
    if models & {"opendde-v2", "esmfold2"}:
        from installation import locked_archives

    plan["release_packages"] = {}
    for name, stage in (("esmfold2", "esmfold2-release-deps"), ("opendde-v2", "opendde-v2-deps")):
        if name in models:
            code = locked_archives.RELEASE_CODE[stage]
            path = cache / "archives" / code["file"]
            plan["release_packages"][name] = dict(code, archive_present=path.is_file(),
                                                  dependency_lock=str(repo / "container/layers" / (stage+".lock")))
    if args.preflight or not blockers:
        missing_payloads = {}
        for name, code in plan["release_packages"].items():
            stage_args = argparse.Namespace(**vars(args))
            stage_args.prepare_base = Path(code["dependency_lock"]).stem
            spec = {"lock_file": Path(code["dependency_lock"]), "python_version": "3.12"}
            stage_plan = locked_archives.prepare(stage_args, spec, root, cache, repo, True,
                                                 activate_release=True, return_plan=True)
            for row in stage_plan["packages"].values():
                artifact = cache / "archives" / row["file"]
                if not artifact.is_file() and not row.get("site_file"):
                    partial = Path(str(artifact) + ".part")
                    remaining = row["bytes"] - (partial.stat().st_size if partial.is_file() else 0)
                    missing_payloads[row["sha256"]] = dict(row, remaining_bytes=remaining)
        required = sum(p["remaining_bytes"] for p in missing_payloads.values())
        meter = cache / "download-meter.json"
        charged = json.loads(meter.read_text())["charged_bytes"] if meter.is_file() else 0
        plan.update(missing_archives=list(missing_payloads.values()), remaining_payload_bytes=required,
                    previously_charged_bytes=charged, download_budget_bytes=args.download_budget_bytes)
        if required and args.offline:
            blockers.append(f"Offline deployment is missing {required} bytes of software archives")
        if required and (args.download_budget_bytes is None or charged + required > args.download_budget_bytes):
            blockers.append(f"Missing package payload ({required} bytes) requires a sufficient cumulative budget")
    if args.json or args.dry_run or args.plan or args.preflight:
        print(json.dumps(plan, indent=2))
        return int(bool(args.preflight and blockers))
    if blockers:
        raise ValueError("\n".join(blockers))
    if plan["cache"]["device"] != plan["root"]["device"]:
        raise ValueError("Install root and package cache must support same-filesystem hardlinks")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ["GH_ASSET_VALIDATION_CACHE"] = str(cache / "validation")
    with (root / ".cached-deployment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with deployment_receipt(root, plan):
            verify_local_models(files, external_hub=True)
            # The published native run ABI has exactly one route; all children use
            # the same validated image and read-only host paths, not a second run loop.
            image_args = [sys.executable, "-B", str(repo / "scripts/install.py"),
                          "--software", "alphafold3", "--runner-backend", "apptainer", "--sif", args.sif,
                          "--root", str(root), "--apptainer-bin", args.apptainer_bin, "--skip-build",
                          "--skip-submodules", "--no-setup-host-envs", "--no-activate-checkout",
                          "--af3-weights", str(af3)]
            environment = {}
            binds = set(args.extra_bind)
            probes = []
            release_files = []
            for name, stage, dist, version in (("opendde-v2", "opendde-v2-deps", "opendde", "2.0.0"),
                                               ("esmfold2", "esmfold2-release-deps", "esm", "3.5.1")):
                if name not in models:
                    continue
                stage_args = argparse.Namespace(**vars(args))
                stage_args.prepare_base = stage
                spec = {"lock_file": repo / "container/layers" / (stage + ".lock"), "python_version": "3.12"}
                locked_archives.prepare(stage_args, spec, root, cache, repo, False, activate_release=True)
                prefix = root / "envs" / name
                python = prefix / "bin/python"
                base = Path(subprocess.check_output([python, "-I", "-c", "import sys; print(sys.base_prefix)"], text=True).strip())
                if not base.is_absolute() or base in (Path("/"), Path("/usr"), Path("/usr/local")):
                    raise ValueError(f"Use a separately mountable CPython 3.12 for cached deployment, not {base}")
                binds.update(f"{path}:{path}:ro" for path in (base, prefix))
                environment["GH_ESMFOLD2_PYTHON" if name == "esmfold2" else "GH_OPENDDE_PYTHON"] = str(python)
                probe = ("import sys;sys.path.insert(0,'/opt/Astrolabe'); "
                         "from astrolabe.runtime import provider_runtime; from importlib.metadata import version; "
                         + ("import esm.models.esmfold2; " if name == "esmfold2" else "from runner import batch_inference; ")
                         + f"assert version('{dist}')=='{version}'")
                probes.append([str(python), "-I", "-c", probe])
                release_files.append(str(prefix / "dependencies.json"))
            for name, relative, path, _ in files:
                if name == "opendde-v2":
                    binds.add(f"{path.resolve()}:/models/opendde-v2/{relative}:ro")
                    environment.update(OPENDDE_ROOT_DIR="/models/opendde-v2", OPENDDE_KERNEL="0")
                elif name == "esmfold2":
                    target = "/models/esmfold2-1/" + relative if relative != "ccd.pkl" else "/models/esmfold2-ccd/ccd.pkl"
                    binds.add(f"{path.resolve()}:{target}:ro")
                    environment.update(GH_ESMFOLD2_1_MODEL_SNAPSHOT="/models/esmfold2-1", ESMCFOLD_CCD_PATH="/models/esmfold2-ccd/ccd.pkl",
                                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            for bind in sorted(binds):
                image_args.extend(("--extra-bind", bind))
            for key, value in sorted(environment.items()):
                image_args.extend(("--env-default", f"{key}={value}"))
            subprocess.run(image_args, check=True)
            site = json.loads((root / "sites/local.json").read_text())
            for command in probes:
                subprocess.run([site["runner"], "-c", "import subprocess,sys; subprocess.run(sys.argv[1:],check=True)",
                                *command], check=True, cwd=repo)
            _write_json_atomic(root / "assets/cached-release-install.json",
                                       dict(plan, status="installed", release_receipts=release_files,
                                            runtime=str(root / "config/env/runtime_local.json"), entry=str(root / "bin/astrolabe")))
            return 0

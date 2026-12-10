"""Build thin Python layers and validate receipts before mounting overlays.

Base provenance is supplied by the base builder, either as a dict or via
`<base>.base-manifest.json` on the host. A layer records the base identity and
lock it was checked against, Python and core pins, and the explicit overrides.
The overlay sidecar also binds that receipt to the bytes of the packed image.
These receipts describe build-time checks; they are not signatures.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from email.parser import Parser
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Sequence


BASE_MANIFEST_RELPATH = "opt/gh-build-features/base-manifest.json"
LAYER_MANIFEST_FILENAME = "layer-manifest.json"
_BASE_INHERITANCE_PTH = "_astrolabe_base_runtime.pth"
_IMPORT_ALIASES = {
    "biopython": ("Bio", "BioSQL"),
    "pillow": ("PIL",),
    "pyyaml": ("yaml", "_yaml"),
    "scikit-learn": ("sklearn",),
    "opencv-python": ("cv2",),
    "opencv-python-headless": ("cv2",),
    "torch": ("torchgen", "functorch"),
    "pytorch": ("torch", "torchgen", "functorch"),
}
_CONSTRAINT_NAME = re.compile(r"^\s*([a-zA-Z0-9][a-zA-Z0-9_.-]*)(?=\s*(?:$|[#;\[<>=!~@]))")


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _override_names(allowlisted_overrides: set[str] | None) -> set[str]:
    return {_canonical_name(name) for name in allowlisted_overrides or ()}


def _import_name(entry: Path) -> str | None:
    if entry.is_dir():
        return entry.name
    if entry.suffix in {".py", ".pyc", ".so", ".pyd"}:
        return entry.name.split(".", 1)[0]  # Extension modules can have an ABI suffix.
    return None


def is_base_inheritance_pth(
    path: Path, *, expected_base_paths: Sequence[str | Path] | None = None,
) -> bool:
    """Recognize a path-only hook and match the base directories when known."""
    if path.name != _BASE_INHERITANCE_PTH or path.is_symlink() or not path.is_file():
        return False
    try:
        lines = path.read_text(encoding="utf-8").removesuffix("\n").split("\n")
    except (OSError, UnicodeError):
        return False
    if not all(
        line == line.strip()
        and "\0" not in line
        and (directory := Path(line)).is_absolute()
        and directory.name in {"site-packages", "dist-packages"}
        and ".." not in directory.parts
        and not directory.is_relative_to(path.parent.absolute())
        for line in lines
    ):
        return False
    if expected_base_paths is None:
        return True
    # A base venv can report both lib64 and lib for the same directory.
    try:
        thin_site = path.parent.resolve()
        actual = list(dict.fromkeys(Path(line).resolve(strict=True) for line in lines))
        expected = list(dict.fromkeys(Path(base).resolve(strict=True) for base in expected_base_paths))
        return actual == expected and not any(directory.is_relative_to(thin_site) for directory in actual)
    except (OSError, RuntimeError):
        return False


def check_thin_layer_core_isolation(
    thin_site_packages: Path,
    core_packages: dict[str, str],
    *,
    allowlisted_overrides: set[str] | None = None,
    expected_base_paths: Sequence[str | Path] | None = None,
) -> list[str]:
    """Report protected distributions, shadowing import names and startup hooks."""
    protected = {_canonical_name(name) for name in core_packages} - _override_names(allowlisted_overrides)
    imports = {}
    violations = []
    for entry in sorted(thin_site_packages.iterdir()):
        if entry.suffix == ".pth":
            if not is_base_inheritance_pth(entry, expected_base_paths=expected_base_paths):
                violations.append(f"unexpected Python startup hook: {entry}")
            continue
        if entry.suffix == ".dist-info" and entry.is_dir():
            metadata = entry / "METADATA"
            directory_name = entry.stem.rsplit("-", 1)[0]
            names = {_canonical_name(directory_name)}
            if metadata.is_file():
                with metadata.open(encoding="utf-8", errors="replace") as handle:
                    name = Parser().parse(handle, headersonly=True).get("Name")
                if name:
                    names.add(_canonical_name(name.strip()))
            for name in sorted(names & protected):
                violations.append(f"core distribution {name!r} installed in thin layer: {entry}")
            continue
        name = _import_name(entry)
        if name in {"sitecustomize", "usercustomize"}:
            violations.append(f"unexpected Python startup hook: {entry}")
        if name is not None:
            imports.setdefault(name, []).append(entry)

    for name in sorted(protected):
        module_names = (name.replace("-", "_"), *_IMPORT_ALIASES.get(name, ()))
        for module in module_names:
            for path in imports.get(module, ()):
                violations.append(f"thin layer shadows core package {name!r}: {path}")
        if name.startswith("nvidia-"):
            component = re.sub(r"-cu\d+$", "", name.removeprefix("nvidia-")).replace("-", "_")
            for namespace in imports.get("nvidia", ()):
                if not namespace.is_dir():
                    violations.append(f"thin layer shadows core package {name!r}: {namespace}")
                    continue
                for entry in sorted(namespace.iterdir()):
                    if _import_name(entry) in {component, "__init__"}:
                        violations.append(f"thin layer shadows core package {name!r}: {entry}")
    return violations


def assert_thin_layer_core_isolation(
    thin_site_packages: Path,
    core_packages: dict[str, str],
    *,
    allowlisted_overrides: set[str] | None = None,
    expected_base_paths: Sequence[str | Path] | None = None,
) -> None:
    violations = check_thin_layer_core_isolation(
        thin_site_packages, core_packages, allowlisted_overrides=allowlisted_overrides,
        expected_base_paths=expected_base_paths,
    )
    if violations:
        raise RuntimeError("Thin layer core isolation failed:\n  " + "\n  ".join(violations))


def _site_packages(prefix: Path) -> Path:
    candidates = sorted(path for path in prefix.glob("lib/python*/site-packages") if path.is_dir())
    if len(candidates) != 1 or not candidates[0].resolve().is_relative_to(prefix.resolve()):
        raise RuntimeError(f"Expected exactly one lib/python*/site-packages inside {prefix}; found {candidates}")
    return candidates[0]


def _tool_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or name in {".", ".."} or "/" in name:
        raise ValueError(f"Invalid layer tool name: {name!r}")
    return name


def _core_packages(manifest: dict) -> dict[str, str]:
    packages = manifest.get("core_packages")
    if not isinstance(packages, dict) or any(
        not isinstance(name, str) or not name or not isinstance(version, str) or not version
        for name, version in packages.items()
    ):
        raise ValueError("core_packages must be a mapping of distribution names to versions")
    return packages


def _layer_manifest(
    base: dict, *, tool_name: str, python_version: str, overrides: set[str],
) -> dict:
    return {
        "schema_version": 1,
        "base_id": base.get("base_id", ""),
        "base_lock_sha256": base.get("base_lock_sha256", ""),
        "conda_lock_sha256": base.get("conda_lock_sha256", ""),
        "python_version": python_version,
        "core_packages": base["core_packages"],
        "tool_name": tool_name,
        "allowlisted_overrides": sorted(overrides),
        "non_override_verified": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _atomic_json(path: Path, payload: dict) -> None:
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)


def _read_manifest(source: Path | dict) -> dict:
    if isinstance(source, dict):
        return source
    if not source.is_file():
        raise ValueError(f"Missing manifest: {source}")
    with source.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest must be a JSON object: {source}")
    return manifest


def _required_string(manifest: dict, field: str, source: str) -> str:
    value = manifest.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: missing or invalid {field}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(description: str, *argv: str | Path, env: dict | None = None) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, env=env)
    if result.returncode:
        diagnostic = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{description} failed (exit {result.returncode}): {diagnostic}")
    return result.stdout


def _executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} is required; install it and put it on PATH")
    return path


def _layered_runtime():
    if __package__ == "scripts.containers":
        from ..installation import layered_runtime
    else:
        from installation import layered_runtime
    return layered_runtime


def _uv_binary(uv_bin: Path | None, bin_dir: Path | None) -> Path:
    if uv_bin is None:
        return _layered_runtime().ensure_uv(bin_dir)
    uv_bin = uv_bin.expanduser().absolute()
    if not uv_bin.is_file() or not os.access(uv_bin, os.X_OK):
        raise ValueError(f"uv is not executable: {uv_bin}")
    return uv_bin


def _hardlink_cache(prefix: Path, cache: Path, *, required: bool = True) -> tuple[Path, bool]:
    cache = cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    same_filesystem = cache.stat().st_dev == prefix.parent.stat().st_dev
    if required and not same_filesystem:
        raise RuntimeError(
            f"uv cache {cache} and {prefix.parent} are on different filesystems; "
            "put UV_CACHE_DIR (or uv_cache_dir) on the same mountpoint for hardlinks"
        )
    return cache, same_filesystem


def _python_layout(python: Path) -> tuple[str, list[str]]:
    version, paths = json.loads(_run(
        "Python environment inspection", python, "-I", "-c",
        "import json, os, sys, sysconfig; "
        "paths = dict.fromkeys(sysconfig.get_path(key) for key in ('purelib', 'platlib')); "
        "print(json.dumps(['%d.%d' % sys.version_info[:2], [p for p in paths if os.path.isdir(p)]]))",
    ))
    # CPython can report both lib and its lib64 alias for one site directory.
    return version, list(dict.fromkeys(str(Path(path).resolve()) for path in paths))


def _installed_packages(python: Path, paths: list[str]) -> dict[str, str]:
    return json.loads(_run(
        "Inspect base distributions", python, "-I", "-c",
        "import importlib.metadata as metadata, json, re, sys; "
        "print(json.dumps({re.sub(r'[-_.]+', '-', d.metadata['Name']).lower(): d.version "
        "for d in metadata.distributions(path=sys.argv[1:])}))",
        *paths,
    ))


def _squashfs_compression(mksquashfs: str) -> str:
    # Older mksquashfs releases print help and exit 1, even on a valid help request.
    probe = subprocess.run([mksquashfs, "-help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    advertised = re.search(
        r"Compressors available:[ \t]*\n((?:[ \t]+[\w-]+(?: \(default\))?[ \t]*\n)+)",
        probe.stdout,
    )
    if probe.returncode in {0, 1} and advertised:
        compressors = {line.split()[0] for line in advertised[1].splitlines()}
        if "zstd" in compressors:
            return "zstd"
        if "gzip" in compressors:
            return "gzip"
    raise RuntimeError(f"Could not determine supported compressors from {mksquashfs} -help")


def build_squashfs_overlay(
    stage_root: Path,
    output_sqsh: Path,
    *,
    base_manifest: Path | dict,
    tool_name: str,
    allowlisted_overrides: set[str] | None = None,
) -> dict:
    """Check the staged Python layer and publish its packed image and sidecar."""
    base = _read_manifest(base_manifest)
    _required_string(base, "base_id", "Base manifest")
    _required_string(base, "base_lock_sha256", "Base manifest")
    tool_name = _tool_name(tool_name)
    overrides = _override_names(allowlisted_overrides)
    stage_root = stage_root.resolve()
    output_sqsh = output_sqsh.resolve()
    layer = stage_root / "opt" / "astrolabe-layers" / tool_name
    if not layer.resolve().is_relative_to(stage_root) or output_sqsh.is_relative_to(stage_root):
        raise ValueError("The layer must be inside the stage and the image must be outside it")
    site_packages = _site_packages(layer)
    assert_thin_layer_core_isolation(site_packages, _core_packages(base), allowlisted_overrides=overrides)

    mksquashfs = _executable("mksquashfs")
    compression = _squashfs_compression(mksquashfs)
    manifest = _layer_manifest(
        base, tool_name=tool_name, overrides=overrides,
        python_version=base.get("python_version") or site_packages.parent.name.removeprefix("python"),
    )
    stage_receipt = layer / LAYER_MANIFEST_FILENAME
    if stage_receipt.is_file():
        staged = _read_manifest(stage_receipt)
        if "catalog_inputs" in staged:
            for key, value in manifest.items():
                if key != "created_at_utc" and staged.get(key) != value:
                    raise ValueError(f"{stage_receipt}: staged {key} does not match the overlay request")
            manifest = staged
    _atomic_json(stage_receipt, manifest)
    output_sqsh.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_sqsh.name}.", dir=output_sqsh.parent) as tmp:
        packed = Path(tmp) / output_sqsh.name
        _run(
            "SquashFS overlay build", mksquashfs, stage_root, packed, "-noappend", "-comp", compression,
            "-exit-on-error", "-no-xattrs", "-no-progress",
        )
        receipt = {
            **manifest,
            "sqsh_sha256": _sha256(packed),
            "sqsh_size_bytes": packed.stat().st_size,
            "layer_python_bin": f"/opt/astrolabe-layers/{tool_name}/bin/python",
            "compression": compression,
        }
        os.replace(packed, output_sqsh)
    _atomic_json(Path(f"{output_sqsh}.manifest.json"), receipt)
    return receipt


def validate_and_build_overlay_args(
    base_sif: Path,
    overlay_paths: Sequence[Path],
    *,
    base_manifest: Path | dict | None = None,
) -> list[str]:
    """Validate trusted sidecars and return read-only mounts in caller order."""
    if not overlay_paths:
        return []
    if base_manifest is None:
        base_manifest = Path(f"{base_sif.resolve()}.base-manifest.json")
    base = _read_manifest(base_manifest)
    for field in ("base_id", "base_lock_sha256", "python_version"):
        _required_string(base, field, "Base manifest")
    args = []
    tools = set()
    for path in overlay_paths:
        path = path.resolve()
        if not path.is_file():
            raise ValueError(f"Missing overlay image: {path}")
        receipt = _read_manifest(Path(f"{path}.manifest.json"))
        for field in ("base_id", "base_lock_sha256", "python_version", "conda_lock_sha256"):
            if (receipt.get(field) or None) != (base.get(field) or None):
                raise ValueError(f"{path}: {field} does not match the base SIF")
        if receipt.get("non_override_verified") is not True:
            raise ValueError(f"{path}: non_override_verified must be true")
        name = _tool_name(_required_string(receipt, "tool_name", str(path)))
        if name in tools:
            raise ValueError(f"{path}: duplicate overlay tool_name {name!r}")
        if receipt.get("sqsh_sha256") != _sha256(path):
            raise ValueError(f"{path}: sqsh_sha256 does not match the overlay image")
        tools.add(name)
        args.extend(["--overlay", f"{path}:ro"])
    return args


def _filter_constraints(path: Path, overrides: set[str]) -> str:
    kept = []
    entry = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        entry.append(line)
        if line.rstrip().endswith("\\"):
            continue
        name = _CONSTRAINT_NAME.match(entry[0].rstrip().removesuffix("\\"))
        if not name or _canonical_name(name[1]) not in overrides:
            kept.extend(entry)
        entry.clear()
    return "".join(kept + entry)


def build_host_thin_layer(
    base_python: Path,
    layer_prefix: Path,
    requirements: Sequence[str],
    core_constraints_file: Path,
    core_packages: dict[str, str],
    *,
    uv_cache_dir: Path | None = None,
    uv_bin: Path | None = None,
    bin_dir: Path | None = None,
    require_same_filesystem: bool = True,
    allowlisted_overrides: set[str] | None = None,
    base_lock_sha256: str = "",
    base_id: str = "",
    extra_uv_args: Sequence[str] = (),
    vendor_sources: Sequence[Path] = (),
    resolved_requirements: bool = False,
    inherit_system_site: bool = False,
    _write_receipt: bool = True,
) -> dict:
    """Install into a new venv, inheriting rather than copying the base packages."""
    base_python = base_python.expanduser().absolute()  # Preserve the base venv's interpreter symlink.
    layer_prefix = layer_prefix.expanduser().absolute()
    core_constraints_file = core_constraints_file.resolve(strict=True)
    _core_packages({"core_packages": core_packages})
    if layer_prefix.is_symlink() or (layer_prefix.exists() and any(layer_prefix.iterdir())):
        raise RuntimeError(f"Thin layer prefix must be new or empty: {layer_prefix}")

    uv = _uv_binary(uv_bin, bin_dir)
    if uv_cache_dir is None:
        uv_cache_dir = Path(_run("uv cache directory lookup", uv, "cache", "dir").strip())
    cache, same_filesystem = _hardlink_cache(layer_prefix, uv_cache_dir, required=require_same_filesystem)
    overrides = _override_names(allowlisted_overrides)
    python_version, base_paths = _python_layout(base_python)
    system_site = ("--system-site-packages",) if inherit_system_site else ()
    _run(
        "uv thin-layer venv creation", uv, "venv", "--python", base_python, "--no-python-downloads",
        "--no-project", *system_site, "--cache-dir", cache, layer_prefix,
    )
    site_packages = _site_packages(layer_prefix)
    layer_python = layer_prefix / "bin" / "python"
    # Some uv versions install a distutils patch in fresh venvs. Remove just
    # that generated hook before installing wheels rather than allowlisting it.
    uv_hook = site_packages / "_virtualenv.pth"
    if uv_hook.is_file() and not uv_hook.is_symlink() and uv_hook.read_bytes().strip() == b"import _virtualenv":
        uv_hook.unlink()

    # uv's system-site-packages uses the underlying system Python, not the parent venv.
    inheritance = site_packages / _BASE_INHERITANCE_PTH
    inheritance_content = "".join(f"{path}\n" for path in base_paths)
    if base_paths:
        with inheritance.open("x", encoding="utf-8") as handle:
            handle.write(inheritance_content)
    if requirements:
        with tempfile.TemporaryDirectory(prefix=".thin-constraints.", dir=layer_prefix.parent) as tmp:
            constraints = core_constraints_file
            if overrides:
                constraints = Path(tmp) / core_constraints_file.name
                constraints.write_text(_filter_constraints(core_constraints_file, overrides), encoding="utf-8")
            no_deps = ("--no-deps",) if resolved_requirements else ()
            _run(
                "uv thin-layer install", uv, "pip", "install", *extra_uv_args, *no_deps, "--python", layer_python,
                "--link-mode=hardlink", "--cache-dir", cache, "-c", constraints, "--", *requirements,
            )
    if vendor_sources:
        _install_catalog_sources(uv, cache, vendor_sources, extra_uv_args, "--python", layer_python)
    assert_thin_layer_core_isolation(
        site_packages, core_packages, allowlisted_overrides=overrides, expected_base_paths=base_paths,
    )
    if base_paths:
        if not inheritance.is_file():
            raise RuntimeError(f"uv install removed the base inheritance file: {inheritance}")
        _verify_layer_python(layer_prefix, base_paths)

    receipt = {
        **_layer_manifest(
            {"base_id": base_id, "base_lock_sha256": base_lock_sha256, "core_packages": core_packages},
            tool_name=layer_prefix.name, python_version=python_version, overrides=overrides,
        ),
        "hardlink_same_filesystem": same_filesystem,
        "uv_cache_dir": str(cache),
        "base_python": str(base_python),
    }
    if _write_receipt:
        _atomic_json(layer_prefix / LAYER_MANIFEST_FILENAME, receipt)
    return receipt


@contextmanager
def _prefix_lock(prefix: Path):
    """Hold the installation lock through validation, build and receipt publication."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_name(f".{prefix.name}.build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if prefix.is_symlink() or (prefix.exists() and not prefix.is_dir()):
            raise ValueError(f"Expected a directory, not a symlink or file: {prefix}")
        yield


@contextmanager
def _build_prefix(prefix: Path, manifest: Path, *, force: bool):
    # Venv and Conda entrypoint shebangs must be built in their final location.
    previous = prefix.with_name(f".{prefix.name}.previous")
    if previous.exists():
        raise ValueError(f"Interrupted replacement; inspect {prefix} and {previous} before retrying")
    had_installation = prefix.exists() and any(prefix.iterdir())
    if had_installation:
        if not force or not manifest.is_file():
            raise ValueError(
                f"Refusing to replace {prefix}; use a new prefix, or force replacement of a managed prefix"
            )
        prefix.rename(previous)
    try:
        yield
    except BaseException:
        if prefix.exists():
            shutil.rmtree(prefix)
        if had_installation:
            previous.rename(prefix)
        raise
    else:
        if had_installation:
            shutil.rmtree(previous)


def _build_location(
    base_id: str, root_prefix: Path | None, prefix: Path | None,
) -> tuple[Path, Path]:
    if prefix is None:
        if root_prefix is None:
            raise ValueError("Provide root_prefix or prefix for the base runtime")
        prefix = root_prefix / "bases" / base_id
    prefix = prefix.expanduser().absolute()
    return prefix, root_prefix.expanduser().absolute() if root_prefix is not None else prefix.parent


def _index_args(urls: Sequence[str]) -> list[str]:
    return [arg for url in urls for arg in ("--extra-index-url", url)]


def _create_native_base(
    repo_root: Path, root: Path, prefix: Path, bin_dir: Path, python_version: str,
    micromamba_bin: Path | None, mamba_root: Path | None = None, mamba_offline: bool = False,
) -> list[str]:
    import yaml

    if __package__ == "scripts.containers":
        from ..installation.env_setup import _bootstrap_micromamba
    else:
        from installation.env_setup import _bootstrap_micromamba

    config = yaml.safe_load((repo_root / "config/third_party_envs.yaml").read_text(encoding="utf-8"))
    gh = next(env for env in config["envs"] if env["name"] == "gh")
    requested = (
        "openbabel", "vina", "fpocket", "hole2", "hmmer", "kalign", "dssp",
        "libboost-devel", "eigen", "catch2", "gxx", "cmake", "ninja", "make", "pkg-config",
        "zlib", "zstandard",
    )
    gh_specs = {_CONSTRAINT_NAME.match(spec)[1]: spec for spec in gh["conda"]}
    # Reuse the exact packaged tool builds from the container lock where present.
    native_lock = repo_root / "container/conda-linux-64.lock"
    locked = {}
    for line in native_lock.read_text(encoding="utf-8").splitlines():
        if line.startswith("https://"):
            filename = line.split("#", 1)[0].rsplit("/", 1)[1]
            name, version, build = filename.removesuffix(".conda").removesuffix(".tar.bz2").rsplit("-", 2)
            locked[name] = f"{name}={version}={build}"
    bin_dir = bin_dir.expanduser().absolute()
    micromamba = micromamba_bin or shutil.which("micromamba") or _bootstrap_micromamba(bin_dir)
    channels = [arg for channel in (*gh["channels"], "bioconda") for arg in ("-c", channel)]
    specs = [gh_specs.get(name, locked.get(name, name)) for name in requested]
    _run(
        "Create base-v1 native environment", micromamba, "create", "--no-rc",
        "--root-prefix", mamba_root or root / ".mamba", "--prefix", prefix, "--yes", "--strict-channel-priority",
        *(("--offline",) if mamba_offline else ()), *channels, f"python={python_version}", *specs,
    )
    with tempfile.TemporaryDirectory(prefix=".usalign-build.", dir=root) as directory:
        source = Path(directory) / "usalign"
        shutil.copytree(repo_root / "vendor/usalign", source, ignore=shutil.ignore_patterns("USalign"))
        tools = prefix / "bin"
        compiler = next(tools.glob("*-conda-linux-gnu-c++"), None)
        if compiler is None:
            raise ValueError(f"Missing Conda C++ compiler under {tools}")
        env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ.get('PATH', '')}"}
        _run("Build US-align", tools / "make", "-C", source, f"CC={compiler}", "USalign", env=env)
        shutil.copy2(source / "USalign", tools / "USalign")
    return sorted(path.stem for path in (prefix / "conda-meta").glob("*.json"))


def build_host_base_runtime(
    base_id: str,
    *,
    repo_root: Path,
    root_prefix: Path | None = None,
    prefix: Path | None = None,
    python_bin: Path | None = None,
    uv_bin: Path | None = None,
    bin_dir: Path | None = None,
    uv_cache_dir: Path | None = None,
    extra_requirements: Sequence[Path] = (),
    install_conda_tools: bool = False,
    micromamba_bin: Path | None = None,
    mamba_root: Path | None = None,
    mamba_offline: bool = False,
    local_wheels: dict[str, tuple[Path, str]] | None = None,
    force: bool = False,
    install_astrolabe: bool = True,
    lock_file: Path | None = None,
    core_file: Path | None = None,
    extra_uv_args: Sequence[str] = (),
    install_rpxdock: bool = False,
    pyrosetta_wheel: Path | None = None,
) -> dict:
    """Build a locked base once; only an explicit force permits replacement."""
    runtime = _layered_runtime()
    repo_root = repo_root.resolve()
    spec = runtime.load_base_spec(base_id, repo_root=repo_root)
    if install_conda_tools and (base_id != "base-v1" or python_bin is not None):
        raise ValueError("Native tools require base-v1 and a micromamba-owned Python (omit python_bin)")
    if install_conda_tools and not (repo_root / "vendor/usalign/Makefile").is_file():
        raise ValueError(f"Native base requires the in-tree US-align sources under {repo_root / 'vendor/usalign'}")
    if (install_rpxdock or pyrosetta_wheel) and not install_conda_tools:
        raise ValueError("RPXDock and PyRosetta require the native-tool base-v1 build")
    prefix, root = _build_location(base_id, root_prefix, prefix)
    lock = spec["lock_file"] if lock_file is None else lock_file.resolve(strict=True)
    core = spec["core_file"] if core_file is None else core_file.resolve(strict=True)
    version = spec["python_version"]
    extras = tuple(Path(path).resolve(strict=True) for path in extra_requirements)
    manifest = prefix / "base-manifest.json"
    native_lock = repo_root / "container/conda-linux-64.lock" if install_conda_tools else None
    desired = {
        "astrolabe_editable": str(repo_root) if install_astrolabe else None,
        "extra_requirements": {str(path): _sha256(path) for path in extras},
        "native_tools": install_conda_tools,
    }
    if base_id == "base-v2" and install_astrolabe:
        desired["cli_dependencies"] = True
    if native_lock is not None:
        desired["native_spec_sha256"] = _sha256(repo_root / "config/third_party_envs.yaml")
    if install_rpxdock:
        desired["rpxdock_sources"] = {
            name: _run(f"Read {name} revision", "git", "-C", repo_root / "vendor" / name,
                       "rev-parse", "--verify", "HEAD").strip()
            for name in ("rpxdock", "willutil")
        }
    if pyrosetta_wheel:
        desired["pyrosetta_sha256"] = _sha256(pyrosetta_wheel)
    base_python = prefix / "bin" / "python"
    options = {"base_id": base_id, "python_version": version}
    with _prefix_lock(prefix):
        if manifest.is_file() and not force:
            payload = _read_manifest(manifest)
            runtime.verify_base_manifest(manifest, lock, core, **options)
            if not base_python.is_file() or _python_layout(base_python)[0] != version:
                raise ValueError(f"Base interpreter does not match {manifest}: {base_python}")
            built = payload.get("host_build") or {}
            # Legacy base receipts do not describe optional native tools or extra locks.
            if (built and (any(built.get(key) != value for key, value in desired.items())
                           or set(built) - {"conda_packages"} != set(desired))) or (
                not built and (extras or install_conda_tools)
            ):
                raise ValueError(f"Base build options changed: use a new prefix or force replacement of {prefix}")
            if native_lock is not None and payload.get("conda_lock_sha256") != _sha256(native_lock):
                raise ValueError(f"Native lock changed: use a new prefix or force replacement of {prefix}")
            return payload

        receipt = runtime.build_base_manifest(
            base_id, lock, core, python_version=version, repo_root=repo_root,
            conda_lock_file=native_lock, host_build=desired,
        )
        bin_dir = bin_dir or root / ".bin"
        uv = _uv_binary(uv_bin, bin_dir)
        cache, _ = _hardlink_cache(prefix, uv_cache_dir or root / ".uv-cache")
        with _build_prefix(prefix, manifest, force=force):
            if install_conda_tools:
                desired["conda_packages"] = _create_native_base(
                    repo_root, root, prefix, bin_dir, version, micromamba_bin, mamba_root, mamba_offline,
                )
            else:
                _run(
                    "uv base venv creation", uv, "--no-config", "venv", "--no-project",
                    "--python", python_bin or version, "--cache-dir", cache, prefix,
                )
            actual_version, base_paths = _python_layout(base_python)
            if actual_version != version:
                raise ValueError(f"{base_python} runs Python {actual_version}; {base_id} requires {version}")
            if local_wheels:
                # Preinstall ONLY artifacts matched to this base and verified against
                # its authoritative lock. Never send their package names to a remote resolver.
                with tempfile.TemporaryDirectory(prefix=".wheel-lock.", dir=root) as tmp:
                    local_input = Path(tmp) / "local.txt"
                    local_input.write_text("".join(
                        f"{path.as_uri()} --hash=sha256:{digest}\n" for path, digest in local_wheels.values()
                    ))
                    _run("Install verified local base wheels", uv, "--no-config", "--offline", "pip", "install",
                         "--python", base_python, "--no-index", "--no-deps", "--require-hashes",
                         "--link-mode=hardlink", "--cache-dir", cache, "-r", local_input)
            # uv checks embedded hashes when installing either authoritative lock.
            _run(
                "Install base wheel locks", uv, "--no-config", "pip", "install",
                "--python", base_python, "--no-deps", "--link-mode=hardlink", "--cache-dir", cache,
                *_index_args(spec["extra_index_urls"]), *extra_uv_args,
                *(arg for path in (lock, *extras) for arg in ("-r", path)),
            )
            if install_astrolabe:
                # v2's scientific lock does not include all packaged CLI
                # dependencies. Complete the CLI without replacing a lock pin.
                dependencies = ("-c", lock) if desired.get("cli_dependencies") else ("--no-deps",)
                _run(
                    "Install Astrolabe in the base", uv, "--no-config", "pip", "install",
                    "--python", base_python, *dependencies, "--link-mode=hardlink", "--cache-dir", cache,
                    *extra_uv_args, "-e", repo_root,
                )
                # Path-only inheritance does not execute the base's editable .pth files.
                # Keep the editable modules reachable from the base site directory itself.
                for package in ("astrolabe", "config", "resources"):
                    source = repo_root / package
                    bridge = _site_packages(prefix) / package
                    if source.is_dir() and not bridge.exists() and not bridge.is_symlink():
                        bridge.symlink_to(source, target_is_directory=True)
            if install_rpxdock:
                env = _native_build_env(prefix)
                _run(
                    "Install RPXDock runtime dependencies", uv, "--no-config", "pip", "install",
                    "--python", base_python, "--link-mode=hardlink", "--cache-dir", cache,
                    *(arg for path in (lock, *extras) for arg in ("-c", path)),
                    *extra_uv_args, "cppimport", "deferred-import", "rmsd", "icecream", "yapf", "xarray", "seaborn",
                    env=env,
                )
                _install_catalog_sources(
                    uv, cache, [repo_root / "vendor" / name for name in ("willutil", "rpxdock")],
                    extra_uv_args, "--python", base_python, env=env,
                )
            if pyrosetta_wheel:
                _install_catalog_sources(uv, cache, [pyrosetta_wheel], extra_uv_args, "--python", base_python)
                _run("Import pinned PyRosetta", base_python, "-I", "-c", "import pyrosetta")
                _run(
                    "Verify the pinned PyRosetta installation", base_python, "-I",
                    repo_root / "scripts/installation/install_pyrosetta.py",
                )
            installed = _installed_packages(base_python, base_paths)
            for requirement in (lock, *extras):
                _require_base_packages(installed, runtime._pins(requirement.read_text().splitlines(), lock=True))
            with tempfile.TemporaryDirectory(prefix=".base-receipt.", dir=prefix) as tmp:
                staged_manifest = Path(tmp) / manifest.name
                runtime.write_base_manifest(receipt, staged_manifest)
                os.replace(staged_manifest, manifest)
        return _read_manifest(manifest)


def _require_base_packages(installed: dict[str, str], expected: dict[str, str]) -> None:
    from packaging.version import Version

    mismatches = [
        f"{name}=={version} (installed: {installed.get(name)})"
        for name, version in expected.items()
        if name not in installed or Version(installed[name]) != Version(version)
    ]
    if mismatches:
        raise ValueError("Installed base does not match its lock: " + ", ".join(mismatches))


def _catalog_build_inputs(
    tool_name: str, repo_root: Path, base_manifest: Path | dict, *, install_vendor_source: bool,
) -> tuple[dict, dict, dict, list[Path], dict]:
    runtime = _layered_runtime()
    catalog = runtime.load_layered_catalog(repo_root)
    tool = catalog.get(tool_name)
    if tool is None:
        raise ValueError(f"Unknown layered software: {tool_name}")
    if tool["classification"] != "thin_layer":
        raise ValueError(f"{tool_name} is not a thin layer: {tool['classification']}")
    spec = runtime.load_base_spec(tool["assigned_base"], repo_root=repo_root)
    base = _read_manifest(base_manifest)
    runtime.verify_base_manifest(
        runtime._read_base_manifest(base), spec["lock_file"], spec["core_file"],
        base_id=tool["assigned_base"], python_version=spec["python_version"],
    )

    sources = []
    source_revisions = {}
    source_notes = {}
    if install_vendor_source:
        manifests = [Path(path) for path in tool["manifest_paths"]]
        vendor = repo_root / "vendor"
        trees = sorted({vendor / path.parts[0] for path in manifests} |
                       {repo_root / path for path in tool["submodules"]})
        empty = [str(path.relative_to(repo_root)) for path in trees
                 if not path.is_dir() or not any(path.iterdir())]
        if empty:
            command = shlex.join(["git", "submodule", "update", "--init", "--", *empty])
            raise ValueError(f"Missing vendor source for {tool_name}. From {repo_root}, run: {command}")
        for path in trees:
            relative = path.relative_to(repo_root).as_posix()
            if (path / ".git").exists():
                source_revisions[relative] = _run("Read vendor revision", "git", "-C", path, "rev-parse", "HEAD").strip()
            else:
                if relative == "vendor/proton_pottsmpnn":
                    changes = _run("Check patched Proton snapshot", "git", "-C", repo_root, "status",
                                   "--porcelain", "--untracked-files=all", "--", relative)
                    if changes.strip():
                        raise ValueError(f"Uncommitted changes in {relative}; build from its committed Git tree.")
                    source_notes[relative] = (
                        "Patched in-tree snapshot identified by the checkout's Git tree. The legacy "
                        "raw-snapshot receipt has stale size/SHA256 for potts_mpnn_ph.py."
                    )
                source_revisions[relative] = _run(
                    "Read in-tree vendor revision", "git", "-C", repo_root, "rev-parse", f"HEAD:{relative}",
                ).strip()
        for relative in manifests:
            # ESMFold loads this OpenFold fork as source. Do not compile its CUDA extension.
            if relative.parts[0] == "openfold_esm2" or relative.name not in {"pyproject.toml", "setup.py"}:
                continue
            manifest = vendor / relative
            if not manifest.is_file():
                raise ValueError(f"{tool_name}: missing {manifest} in the vendor checkout")
            if manifest.parent not in sources:
                sources.append(manifest.parent)
    identity = {
        "requirement_sha256": _sha256(tool["requirement_file"]),
        "vendor_revisions": source_revisions,
        "vendor_source_installed": install_vendor_source,
        "extra_index_urls": list(tool["extra_index_urls"]),
        "core_overrides": tool["allowlisted_core_overrides"],
        "conda_lock_sha256": base.get("conda_lock_sha256", ""),
    }
    if source_notes:
        identity["source_notes"] = source_notes
    return tool, spec, base, sources, identity


def _inspect_catalog_base(
    base_python: Path, spec: dict,
) -> tuple[list[str], dict[str, str]]:
    runtime = _layered_runtime()
    version, paths = _python_layout(base_python)
    if version != spec["python_version"] or len(paths) != 1:
        raise ValueError(
            f"Expected Python {spec['python_version']} with one site directory at {base_python}; "
            f"got Python {version} and {paths}"
        )
    installed = _installed_packages(base_python, paths)
    expected = runtime._pins(spec["lock_file"].read_text(encoding="utf-8").splitlines(), lock=True)
    _require_base_packages(installed, expected)
    return paths, installed


def _incremental_wheels(
    tool: dict, spec: dict, inherited: dict[str, str], *, uv: Path, cache: Path,
    python: Path | str, extra_uv_args: Sequence[str],
) -> list[str]:
    runtime = _layered_runtime()
    overrides = tool["allowlisted_core_overrides"]
    core = spec["core_packages"]
    requirement = tool["requirement_file"]
    if not list(runtime._read_requirement_lines(requirement.read_text(encoding="utf-8").splitlines())):
        return []
    # Compile with all inherited versions as constraints, then omit the actual base wheels.
    with tempfile.TemporaryDirectory(prefix=".astrolabe-constraints.", dir=cache) as tmp:
        constraints = Path(tmp) / "inherited.txt"
        constraints.write_text(
            "".join(f"{name}=={version}\n" for name, version in inherited.items() if name not in overrides),
            encoding="utf-8",
        )
        solved = _run(
            f"Resolve {requirement.name} against the immutable base", uv, "--no-config", "pip", "compile",
            "--no-header", "--no-annotate", "--python", python, "--python-version", spec["python_version"],
            "--python-platform", spec["python_platform"], "--cache-dir", cache,
            *_index_args(tool["extra_index_urls"]), *extra_uv_args, "-c", constraints, requirement,
        )
    resolved = runtime._pins(solved.splitlines(), lock=True)
    runtime.validate_resolution_against_core(resolved, core, allowlisted_overrides=overrides)
    _require_base_packages(inherited, {
        name: version for name, version in resolved.items() if name in inherited and name not in overrides
    })
    _require_base_packages(resolved, {name: rule["version"] for name, rule in overrides.items()})
    return [
        f"{name}=={version}" for name, version in resolved.items()
        if name not in inherited or name in overrides
    ]


def _install_catalog_sources(
    uv: Path, cache: Path, sources: Sequence[Path], extra_uv_args: Sequence[str], *destination: str | Path,
    env: dict | None = None,
) -> None:
    _run(
        "Install vendored layer packages without dependencies", uv, "--no-config", "pip", "install",
        "--no-deps", "--link-mode=hardlink", "--cache-dir", cache, *extra_uv_args, *destination,
        "--", *sources, env=env,
    )


def _native_build_env(prefix: Path) -> dict:
    tools = prefix / "bin"
    env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ.get('PATH', '')}"}
    for key, suffix in (("CC", "cc"), ("CXX", "c++")):
        compiler = next(tools.glob(f"*-conda-linux-gnu-{suffix}"), None)
        if compiler:
            env[key] = str(compiler)
    return env


def _audit_catalog_layer(
    site: Path, base: dict, tool: dict, *, base_paths: list[str] | None = None,
) -> None:
    overrides = tool["allowlisted_core_overrides"]
    assert_thin_layer_core_isolation(
        site, _core_packages(base), allowlisted_overrides=set(overrides), expected_base_paths=base_paths,
    )
    _layered_runtime().audit_thin_layer_site_packages(
        site, _core_packages(base), allowlisted_overrides=overrides,
        base_site_packages=base_paths[0] if base_paths else None,
    )


def build_catalog_host_thin_layer(
    tool_name: str,
    *,
    repo_root: Path,
    base_prefix: Path,
    layer_prefix: Path,
    uv_cache_dir: Path | None = None,
    bin_dir: Path | None = None,
    uv_bin: Path | None = None,
    install_vendor_source: bool = True,
    force: bool = False,
    af3_components_cif: Path | None = None,
    extra_uv_args: Sequence[str] = (),
) -> dict:
    """Install only catalog increments in a private venv linked to a verified base."""
    base_prefix, layer_prefix = base_prefix.expanduser().absolute(), layer_prefix.expanduser().absolute()
    if layer_prefix.resolve().is_relative_to(base_prefix.resolve()) or base_prefix.resolve().is_relative_to(layer_prefix.resolve()):
        raise ValueError("A layer and its immutable base must use separate prefixes")
    tool, spec, base, sources, identity = _catalog_build_inputs(
        tool_name, repo_root.resolve(), base_prefix / "base-manifest.json",
        install_vendor_source=install_vendor_source,
    )
    base_python = base_prefix / "bin" / "python"
    paths, inherited = _inspect_catalog_base(base_python, spec)
    identity["inherited_distributions"] = inherited
    if af3_components_cif:
        if tool_name != "alphafold3":
            raise ValueError("AF3 CCD input is only valid for the AlphaFold 3 layer.")
        identity["af3_components_cif_sha256"] = _sha256(af3_components_cif)
    manifest = layer_prefix / LAYER_MANIFEST_FILENAME
    overrides = set(tool["allowlisted_core_overrides"])
    with _prefix_lock(layer_prefix):
        if manifest.is_file() and not force:
            receipt = _read_manifest(manifest)
            expected_receipt = {
                "base_id": base["base_id"], "base_lock_sha256": base["base_lock_sha256"],
                "core_packages": base["core_packages"], "python_version": spec["python_version"],
                "tool_name": tool_name, "allowlisted_overrides": sorted(overrides),
                "catalog_inputs": identity, "base_python": str(base_python),
            }
            if any(receipt.get(key) != value for key, value in expected_receipt.items()) or (
                receipt.get("non_override_verified") is not True
            ):
                raise ValueError(f"Layer build inputs changed: use a new prefix or force replacement of {layer_prefix}")
            _audit_catalog_layer(_site_packages(layer_prefix), base, tool, base_paths=paths)
            _verify_layer_python(layer_prefix, paths)
            return receipt

        root = base_prefix.parent.parent if base_prefix.parent.name == "bases" else layer_prefix.parent
        uv = _uv_binary(uv_bin, bin_dir or root / ".bin")
        cache, _ = _hardlink_cache(layer_prefix, uv_cache_dir or root / ".uv-cache")
        wheels = _incremental_wheels(tool, spec, inherited, uv=uv, cache=cache, python=base_python,
                                     extra_uv_args=extra_uv_args)
        with _build_prefix(layer_prefix, manifest, force=force):
            source_args = (*_index_args(tool["extra_index_urls"]), *extra_uv_args)
            af3_env = None
            if tool_name == "alphafold3" and sources:
                af3_env = _native_build_env(base_prefix)
                vendor = repo_root / "vendor"
                af3_env["CMAKE_ARGS"] = shlex.join([
                    "-DBUILD_TESTING=OFF", f"-DCMAKE_PREFIX_PATH={base_prefix};{vendor}",
                    f"-DAF3_THIRD_PARTY_DIR={vendor}", f"-DCIFPP_DOWNLOAD_CCD={'OFF' if af3_components_cif else 'ON'}",
                    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                    f"-DFETCHCONTENT_SOURCE_DIR_LIBMCFP={vendor / 'libmcfp-source'}",
                    f"-DFETCHCONTENT_SOURCE_DIR_MY-EIGEN3={vendor / 'eigen-source'}",
                    f"-DFETCHCONTENT_SOURCE_DIR_BOOST-RX={vendor / 'boost-regex-source'}",
                ])
                source_args += ("--no-build-isolation",)
            receipt = build_host_thin_layer(
                base_python, layer_prefix, wheels, spec["lock_file"], base["core_packages"],
                uv_bin=uv, uv_cache_dir=cache, base_id=base["base_id"], base_lock_sha256=base["base_lock_sha256"],
                allowlisted_overrides=overrides, extra_uv_args=(*_index_args(tool["extra_index_urls"]), *extra_uv_args),
                vendor_sources=(), resolved_requirements=True, inherit_system_site=False, _write_receipt=False,
            )
            layer_python = layer_prefix / "bin/python"
            if sources:
                _install_catalog_sources(uv, cache, sources, source_args, "--python", layer_python, env=af3_env)
            if af3_env is not None:
                if af3_components_cif:
                    target = _site_packages(layer_prefix) / "share/libcifpp/components.cif"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() and _sha256(target) != identity["af3_components_cif_sha256"]:
                        raise ValueError("Installed AF3 wheel contains a different CCD than the site input.")
                    if not target.exists():
                        target.symlink_to(af3_components_cif.resolve(strict=True))
                _run("Build AF3 CCD data in the AF3 layer", layer_python, "-I", layer_prefix / "bin/build_data",
                     env=af3_env)
            _audit_catalog_layer(_site_packages(layer_prefix), base, tool, base_paths=paths)
            receipt.update(tool_name=tool_name, catalog_inputs=identity, incremental_wheels=wheels,
                           conda_lock_sha256=identity["conda_lock_sha256"])
            _atomic_json(manifest, receipt)
        return receipt


def _verify_layer_python(prefix: Path, expected_paths: Sequence[str]) -> None:
    python = prefix / "bin" / "python"
    layer_paths = json.loads(_run(
        "Thin Python inheritance check", python, "-I", "-c", "import json, sys; print(json.dumps(sys.path))",
    ))
    if not set(expected_paths).issubset(layer_paths):
        raise RuntimeError(f"{python} does not inherit the expected base site-packages: {expected_paths}")


def stage_catalog_overlay_layer(
    tool_name: str,
    *,
    repo_root: Path,
    base_manifest: Path | dict,
    stage_root: Path,
    base_python: Path | None = None,
    uv_cache_dir: Path | None = None,
    bin_dir: Path | None = None,
    uv_bin: Path | None = None,
    install_vendor_source: bool = True,
    container_python: Path = Path("/alphafold3_venv/bin/python"),
    extra_uv_args: Sequence[str] = (),
    allowlisted_overrides: set[str] | None = None,
) -> dict:
    """Stage a private venv for the image's interpreter, not the build host's Python."""
    if not container_python.is_absolute():
        raise ValueError("container_python must be an absolute path in the base image")
    image_layer = Path("/opt/astrolabe-layers") / _tool_name(tool_name)
    if container_python.is_relative_to(image_layer):
        raise ValueError("Overlay build needs the base interpreter, not an interpreter in the layer being built")
    stage_root = stage_root.resolve()
    layer = stage_root / image_layer.relative_to("/")
    if not layer.resolve().is_relative_to(stage_root):
        raise ValueError(f"Layer must be inside the staging root: {layer}")
    tool, spec, base, sources, identity = _catalog_build_inputs(
        tool_name, repo_root.resolve(), base_manifest, install_vendor_source=install_vendor_source,
    )
    overrides = set(tool["allowlisted_core_overrides"]) | _override_names(allowlisted_overrides)
    denied = (overrides & {_canonical_name(name) for name in _core_packages(base)}) - tool["allowlisted_core_overrides"].keys()
    if denied:
        raise ValueError(f"Core non-override: no catalog exception for {', '.join(sorted(denied))}")
    if base_python is not None:
        base_paths, inherited = _inspect_catalog_base(base_python, spec)
    else:
        base_paths = None
        inherited = _layered_runtime()._pins(spec["lock_file"].read_text(encoding="utf-8").splitlines(), lock=True)
    manifest = layer / LAYER_MANIFEST_FILENAME
    with _prefix_lock(stage_root), _build_prefix(layer, manifest, force=False):
        uv = _uv_binary(uv_bin, bin_dir or stage_root.parent / ".bin")
        cache, _ = _hardlink_cache(layer, uv_cache_dir or stage_root.parent / ".uv-cache")
        python = base_python or spec["python_version"]
        wheels = _incremental_wheels(tool, spec, inherited, uv=uv, cache=cache, python=python,
                                     extra_uv_args=extra_uv_args)
        site = layer / "lib" / f"python{spec['python_version']}" / "site-packages"
        site.mkdir(parents=True)
        indexes = _index_args(tool["extra_index_urls"])
        if wheels:
            _run(
                "Install incremental overlay packages", uv, "--no-config", "pip", "install", "--no-deps",
                "--link-mode=hardlink", "--cache-dir", cache, "--python", python, "--target", site,
                *indexes, *extra_uv_args, "--", *wheels,
            )
        if sources:
            _install_catalog_sources(uv, cache, sources, (*indexes, *extra_uv_args),
                                     "--python", python, "--target", site)
        _audit_catalog_layer(site, base, tool, base_paths=base_paths)
        (layer / "bin").mkdir()
        (layer / "bin" / "python").symlink_to(container_python)
        (layer / "pyvenv.cfg").write_text(
            f"home = {container_python.parent}\ninclude-system-site-packages = true\n", encoding="utf-8",
        )
        receipt = _layer_manifest(base, tool_name=tool_name, python_version=base["python_version"],
                                  overrides=overrides)
        receipt.update(catalog_inputs=identity, container_python=str(container_python), incremental_wheels=wheels)
        _atomic_json(manifest, receipt)
    return receipt

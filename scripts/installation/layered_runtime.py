"""Immutable base receipts and thin-layer checks; uv owns dependency resolution."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping

if TYPE_CHECKING:
    from packaging.requirements import Requirement
    from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]
if not __package__ or __package__ == "installation":
    # Direct builds and legacy script imports must use the checkout's catalog.
    sys.path.insert(0, str(REPO_ROOT))
if not __package__:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

UV_BOOTSTRAP_VERSION = "0.10.9"
_UV_VENV = "_uv_venv"
_CONSOLIDATED = frozenset({
    "openbabel", "autodock-vina", "meeko", "fpocket", "propka", "hole", "hmmer",
    "kalign", "dssp", "usalign", "prody", "gemmi", "biotite",
    "viennarna", "openmm", "anarcii", "abnumber", "rpxdock", "cxx", "pyrosetta",
})
_LAYER_ALIASES = {
    "esm2": ("esmif", "ESM2 uses the shared vendored ESM2 code and the source-only ESM-IF input; ESM2 weights are separate."),
    "esm2-runtime": ("esmif", "Shared vendored ESM2 code; the ESM-IF input adds no wheels or weights."),
    "af3-turboab": ("alphafold3", "Use the AlphaFold 3 layer; TurboAb search FASTAs are separate assets."),
}
# ProteinMPNN uses the in-tree LigandMPNN runtime; it is an L0 name,
# not a separate selectable install target in SOFTWARE.
_L0_ONLY = frozenset({"proteinmpnn"})
_ISOLATED_HOST = frozenset({"surfpro", "surfdesign", "rapidock"})
_PLAN_GROUPS = (
    "base_v1_consolidated", "base_v1_thin_layers", "base_v2_thin_layers",
    "isolated_external", "manual_or_licensed", "bundled_tools",
)


AF3_CORE_OVERRIDE = {
    "triton": {
        "version": "3.1.0",
        "isolation_boundary": "subprocess",
        "runtime_path": "/opt/af3-runtime",
    },
}


@dataclass(frozen=True)
class BaseRuntimeManifest:
    base_id: str
    python_version: str
    base_lock_sha256: str
    core_packages: Mapping[str, str]
    git_commit: str | None
    git_dirty: bool | None
    conda_lock_sha256: str | None = None
    schema_version: int | None = None
    host_build: dict[str, object] | None = None


class LayerResolutionError(RuntimeError):
    """uv could not resolve the selected layer for its declared target."""


@dataclass(frozen=True)
class LayerResolution:
    shared_packages: Mapping[str, str]
    subprocess_packages: Mapping[str, str] | None = None


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _check_uv_destination(target: Path) -> None:
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink() and Path(os.readlink(target)) == Path(_UV_VENV, "bin", "uv"):
        return
    raise RuntimeError(f"{target} exists but is not executable; move it aside or set ASTROLABE_UV_BIN")


def _bootstrap_uv(directory: Path, target: Path, python: str) -> Path:
    environment = directory / _UV_VENV
    if environment.is_symlink() or (environment.exists() and not environment.is_dir()):
        raise RuntimeError(f"Expected a private venv directory at {environment}")
    binary = environment / "bin/uv"
    pip_env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("PIP_", "PYTHON"))
    }
    pip_env["PIP_CONFIG_FILE"] = os.devnull
    commands = (
        [python, "-I", "-m", "venv", str(environment)],
        [str(environment / "bin/python"), "-I", "-m", "pip", "install", "--no-input",
         "--disable-pip-version-check", "--no-cache-dir", "--force-reinstall", "--no-deps", "--only-binary=:all:",
         "--index-url", "https://pypi.org/simple", f"uv=={UV_BOOTSTRAP_VERSION}"],
        [str(binary), "--version"],
    )
    for command in commands:
        try:
            result = subprocess.run(command, env=pip_env, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"could not run {command!r}: {exc}") from exc
        if result.returncode:
            detail = (result.stdout + "\n" + result.stderr).strip()
            raise RuntimeError(f"{command!r} exited {result.returncode}\n{detail}")
    if result.stdout.split()[:2] != ["uv", UV_BOOTSTRAP_VERSION]:
        raise RuntimeError(f"{binary} reported unexpected version {result.stdout.strip()!r}")
    with TemporaryDirectory(prefix=".publish-uv.", dir=directory) as temporary:
        staged_link = Path(temporary) / "uv"
        staged_link.symlink_to(binary.relative_to(directory))
        os.replace(staged_link, target)
    return target


def ensure_uv(bin_dir: str | Path | None = None, *, python_bin: str | Path | None = None) -> Path:
    """Choose an executable uv or publish the pinned wheel in a private venv."""
    override = os.environ.get("ASTROLABE_UV_BIN")
    if override:
        executable = shutil.which(os.path.expanduser(override))
        if executable is None:
            raise ValueError(f"ASTROLABE_UV_BIN is not executable: {override}")
        return Path(executable).absolute()
    executable = shutil.which("uv")
    if executable is not None:
        return Path(executable).absolute()

    if bin_dir is None:
        raise RuntimeError("No executable uv found; set ASTROLABE_UV_BIN, add uv to PATH, or supply a bootstrap bin_dir")
    directory = Path(bin_dir).expanduser().resolve()
    target = directory / "uv"
    if _executable(target):
        return target
    python = os.fspath(python_bin) if python_bin is not None else sys.executable
    try:
        directory.mkdir(parents=True, exist_ok=True)
        lock_path = directory / ".uv-bootstrap.lock"
        with lock_path.open("a+b") as lock:
            deadline = time.monotonic() + 330
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"timed out waiting for {lock_path}") from exc
                    time.sleep(0.1)
            if _executable(target):
                return target
            _check_uv_destination(target)
            return _bootstrap_uv(directory, target, python)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Cannot bootstrap uv {UV_BOOTSTRAP_VERSION} in {directory}. "
            "Use Python with venv/ensurepip and access to PyPI, "
            f"or set ASTROLABE_UV_BIN to an existing executable.\n{exc}"
        ) from exc


def _repo_catalog(repo_root: str | Path) -> tuple[Path, dict]:
    if __package__ == "scripts.installation":
        from ..validation.verify_layered_deps import load_catalog
    else:
        from validation.verify_layered_deps import load_catalog

    directory = Path(repo_root).resolve() / "container/layers"
    return directory, load_catalog(directory / "relaxations.yaml")


def load_base_spec(base_id: str, *, repo_root: str | Path) -> dict:
    """Project the selected base's validated lock and core into build inputs."""
    directory, catalog = _repo_catalog(repo_root)
    base = catalog["bases"].get(base_id)
    if base is None:
        raise ValueError(f"Unknown base ID {base_id!r}; choose from: {', '.join(catalog['bases'])}")
    lock_file = (directory.parent / base["lock_file"]).resolve()
    core_file = (directory / base["core_file"]).resolve()
    digest, pins = _lock_identity(lock_file, core_file)
    return {
        **base, "lock_file": lock_file, "core_file": core_file,
        "base_lock_sha256": digest, "core_packages": pins,
    }


def _software_catalog():
    from astrolabe.config.software_catalog import SOFTWARE, resolve_software, selected_submodules

    return SOFTWARE, resolve_software, selected_submodules


def load_layered_catalog(repo_root: str | Path) -> dict[str, dict]:
    """Join install software with the validated L0 declarations and delivery policy."""
    software, resolve_software, selected_submodules = _software_catalog()
    directory, catalog = _repo_catalog(repo_root)
    bases, tools = catalog["bases"], catalog["tools"]
    unregistered = tools.keys() - software.keys() - _L0_ONLY
    if unregistered:
        raise ValueError(f"Layer catalog tools missing from SOFTWARE: {', '.join(sorted(unregistered))}")

    entries = {}
    for software_id in (*software, *(name for name in tools if name not in software)):
        spec = software.get(software_id)
        tool, alias_note = _LAYER_ALIASES.get(software_id, (software_id, ""))
        source = tools.get(tool)
        guidance = spec.asset_source if spec else "Use the in-tree LigandMPNN runtime; no separate software install."
        entry = {
            "active": spec is not None, "tool": tool, "assigned_base": None, "requirement_file": None,
            "allowlisted_core_overrides": {}, "extra_index_urls": [], "guidance": guidance,
            "submodules": list(selected_submodules(resolve_software((software_id,)))) if spec else [],
            "requires": list(spec.requires) if spec else [],
        }
        if spec:
            entry.update(asset_policy=spec.asset_policy, asset_urls=list(spec.asset_urls),
                         license_id=spec.license_id, revision=spec.revision)
        if source is not None:
            requirement = source["requirement_file"]
            if alias_note and requirement is None:
                raise ValueError(f"{software_id}: alias target {tool} has no thin-layer input")
            classification = "thin_layer" if requirement is not None else "isolated_incompatible"
            for field in (
                "assigned_base", "allowlisted_core_overrides", "compatibility_status", "manifest_paths",
                "upstream_overconstrained", "relaxed_specs", "stripped_non_inference_deps", "note",
            ):
                if field in source:
                    entry[field] = source[field]
            entry["requirement_file"] = (directory / requirement).resolve() if requirement else None
            tool_urls = source.get("extra_index_urls", [])
            if not isinstance(tool_urls, list) or not all(isinstance(url, str) and url for url in tool_urls):
                raise ValueError(f"{tool}.extra_index_urls must be a list of nonempty URLs")
            entry["extra_index_urls"] = list(dict.fromkeys(
                [*bases[source["assigned_base"]]["extra_index_urls"], *tool_urls]
            ))
            entry["reason"] = alias_note or source.get("note") or "Declared incremental layer input."
            if alias_note:
                entry["submodules"] = list(dict.fromkeys([
                    *entry["submodules"], *selected_submodules(resolve_software((tool,))),
                ]))
        elif alias_note:
            raise ValueError(f"{software_id}: missing alias target {tool} in the layer catalog")
        elif software_id in _ISOLATED_HOST:
            classification = "isolated_incompatible"
            entry["reason"] = "Use the existing isolated host recipe; no reviewed thin-layer input."
            entry["host_envs"] = list(spec.host_envs)
            entry["guidance"] = (
                f"Use the existing host recipes {', '.join(spec.host_envs)} in config/third_party_envs.yaml. "
                + guidance
            )
        elif software_id == "dalphaball":
            classification = "bundled_tool"
            entry["reason"] = guidance
        elif software_id in _CONSOLIDATED:
            classification = "base_v1_consolidated"
            entry["assigned_base"] = "base-v1"
            entry["extra_index_urls"] = list(bases["base-v1"]["extra_index_urls"])
            entry["reason"] = (
                "Optional in the shared base; include only with the required license acceptance."
                if spec.license_id else "Provided by the shared base, not a Python thin layer."
            )
        elif spec and (spec.asset_policy.startswith("manual") or spec.asset_policy in {
            "restricted-site", "licensed-build-download", "licensed-build-source",
        }):
            classification = "manual_or_site"
            entry["reason"] = guidance
        else:
            raise ValueError(f"No layered runtime classification for active software {software_id!r}")
        entry["classification"] = classification
        entries[software_id] = entry
    return entries


def plan_layered_software(
    software_ids: Iterable[str] | None, *, repo_root: str | Path,
) -> dict[str, dict[str, dict]]:
    """Group selected software and its prerequisites without installing anything."""
    entries = load_layered_catalog(repo_root)
    if software_ids is None:
        selected = entries
    else:
        if isinstance(software_ids, str):
            software_ids = (software_ids,)
        _, resolve_software, _ = _software_catalog()
        tokens = [token.strip().lower() for value in software_ids for token in value.split(",") if token.strip()]
        install_ids = resolve_software(token for token in tokens if token not in _L0_ONLY)
        selected = dict.fromkeys((*install_ids, *(token for token in tokens if token in _L0_ONLY)))
    groups: dict[str, dict[str, dict]] = {group: {} for group in _PLAN_GROUPS}
    for name in selected:
        entry = entries[name]
        classification = entry["classification"]
        if classification == "thin_layer":
            group = f"{entry['assigned_base'].replace('-', '_')}_thin_layers"
        else:
            group = {
                "base_v1_consolidated": "base_v1_consolidated",
                "isolated_incompatible": "isolated_external",
                "manual_or_site": "manual_or_licensed",
                "bundled_tool": "bundled_tools",
            }[classification]
        groups[group][name] = {
            **entry, "requirement_file": str(entry["requirement_file"]) if entry["requirement_file"] else None,
        }
    return groups


def _read_requirement_lines(lines):
    for line in lines:
        # A URL hash is not an inline comment.
        cleaned = re.split(r"\s+#", line.strip(), maxsplit=1)[0]
        if cleaned and not cleaned.startswith("#"):
            yield cleaned


def _pin_version(requirement: Requirement) -> str:
    from packaging.version import Version

    specs = list(requirement.specifier)
    if (
        requirement.url
        or requirement.marker
        or len(specs) != 1
        or specs[0].operator != "=="
        or "*" in specs[0].version
    ):
        raise ValueError(f"Expected an unconditional exact pin, got {requirement}")
    return str(Version(specs[0].version))


def _pins(lines, *, lock: bool = False) -> dict[str, str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pins = {}
    for line in _read_requirement_lines(lines):
        if lock and line.startswith(("--index-url ", "--extra-index-url ", "--hash=")):
            continue
        requirement = Requirement(line.removesuffix("\\").strip() if lock else line)
        name = canonicalize_name(requirement.name)
        if name in pins:
            raise ValueError(f"Duplicate pin for {name}")
        pins[name] = _pin_version(requirement)
    if not pins:
        raise ValueError("No exact pins found")
    return pins


def load_core_pins(path: str | Path) -> dict[str, str]:
    """Read a target-specific list of unconditional PEP 440 pins."""
    with Path(path).open(encoding="utf-8") as stream:
        return _pins(stream)


def _python_version(version: str) -> str:
    from packaging.version import Version

    parsed = Version(version)
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version):
        raise ValueError(f"Expected a CPython major.minor[.patch] version, got {version!r}")
    return f"{parsed.major}.{parsed.minor}"


def _lock_identity(lock_file, core_file) -> tuple[str, dict[str, str]]:
    data = Path(lock_file).read_bytes()
    pins = load_core_pins(core_file)
    locked = _pins(data.decode("utf-8").splitlines(), lock=True)
    _check_locked_versions(pins, locked)
    return hashlib.sha256(data).hexdigest(), pins


def _check_locked_versions(pins, locked) -> None:
    for name, version in pins.items():
        if locked.get(name) != version:
            raise ValueError(f"Core pin {name}=={version} does not match the lock: {locked.get(name)!r}")


def _git(repo_root, *args) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=True,
    ).stdout.strip()


def build_base_manifest(
    base_id: str,
    lock_file: str | Path,
    core_file: str | Path,
    *,
    python_version: str,
    repo_root: str | Path | None = None,
    conda_lock_file: str | Path | None = None,
    host_build: dict[str, object] | None = None,
) -> BaseRuntimeManifest:
    """Record the build inputs; a final publication should use a clean commit."""
    if not re.fullmatch(r"base-v[1-9]\d*", base_id):
        raise ValueError(f"Invalid base ID: {base_id!r}")
    digest, pins = _lock_identity(lock_file, core_file)
    repository = Path(repo_root) if repo_root is not None else Path(lock_file).resolve().parent
    manifest = BaseRuntimeManifest(
        base_id, _python_version(python_version), digest, MappingProxyType(pins),
        _git(repository, "rev-parse", "HEAD"),
        bool(_git(repository, "status", "--porcelain")),
        conda_lock_sha256=(
            hashlib.sha256(Path(conda_lock_file).read_bytes()).hexdigest() if conda_lock_file is not None else None
        ),
        host_build=host_build,
    )
    _validate_manifest(manifest)
    return manifest


def _validate_manifest(manifest: BaseRuntimeManifest) -> None:
    if not isinstance(manifest.base_id, str) or not re.fullmatch(r"base-v[1-9]\d*", manifest.base_id):
        raise ValueError(f"Invalid base ID in manifest: {manifest.base_id!r}")
    legacy = type(manifest.schema_version) is int and manifest.schema_version == 1
    if manifest.schema_version is not None and not legacy:
        raise ValueError(f"Unsupported base manifest schema_version: {manifest.schema_version!r}")
    has_no_git = legacy and manifest.git_commit is None and manifest.git_dirty is None
    valid_git = isinstance(manifest.git_commit, str) and re.fullmatch(
        r"[a-f0-9]{40}|[a-f0-9]{64}", manifest.git_commit
    ) and type(manifest.git_dirty) is bool
    if not (has_no_git or valid_git):
        raise ValueError("Invalid Git provenance in base manifest")
    for field in ("base_lock_sha256", "conda_lock_sha256"):
        digest = getattr(manifest, field)
        if field == "conda_lock_sha256" and digest is None:
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid {field} in base manifest")
    core = manifest.core_packages
    if not isinstance(core, Mapping) or not core or any(
        not isinstance(name, str) or not name.strip() or not isinstance(version, str) or not version.strip()
        for name, version in core.items()
    ):
        raise ValueError("Invalid core_packages in base manifest; expected a nonempty string mapping")
    if not isinstance(manifest.python_version, str) or (
        _python_version(manifest.python_version) != manifest.python_version and not legacy
    ):
        raise ValueError(f"Invalid CPython major.minor version in base manifest: {manifest.python_version!r}")
    if manifest.host_build is not None:
        if not isinstance(manifest.host_build, Mapping) or any(
            not isinstance(key, str) or not key.strip() for key in manifest.host_build
        ):
            raise ValueError("Invalid host_build in base manifest; expected a JSON object")
        try:
            json.dumps(dict(manifest.host_build), allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid host_build in base manifest: {exc}") from exc


def _read_base_manifest(source: str | Path | Mapping) -> BaseRuntimeManifest:
    try:
        payload = dict(source) if isinstance(source, Mapping) else json.loads(Path(source).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("schema_version") == 1:
            # Legacy SIF sidecars bind locks but may predate Git provenance.
            if "git_commit" not in payload and "git_dirty" not in payload:
                payload.update(git_commit=None, git_dirty=None)
        manifest = BaseRuntimeManifest(**payload)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid base manifest: {exc}") from exc
    _validate_manifest(manifest)
    return manifest


def write_base_manifest(manifest: BaseRuntimeManifest, path: str | Path) -> None:
    """Create the base-manifest.json receipt without overwriting another build."""
    _validate_manifest(manifest)
    payload = {
        "base_id": manifest.base_id,
        "python_version": manifest.python_version,
        "base_lock_sha256": manifest.base_lock_sha256,
        "core_packages": dict(manifest.core_packages),
    }
    if manifest.git_commit is not None:
        payload.update(git_commit=manifest.git_commit, git_dirty=manifest.git_dirty)
    if manifest.schema_version is not None:
        payload["schema_version"] = manifest.schema_version
    if manifest.conda_lock_sha256 is not None:
        payload["conda_lock_sha256"] = manifest.conda_lock_sha256
    if manifest.host_build is not None:
        payload["host_build"] = dict(manifest.host_build)
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def verify_base_manifest(
    manifest: BaseRuntimeManifest | str | Path,
    lock_file: str | Path,
    core_file: str | Path,
    *,
    python_version: str,
    base_id: str | None = None,
    conda_lock_file: str | Path | None = None,
) -> BaseRuntimeManifest:
    """Verify base identity against the expected lock, core projection and interpreter."""
    if not isinstance(manifest, BaseRuntimeManifest):
        manifest = _read_base_manifest(manifest)
    else:
        _validate_manifest(manifest)
    if base_id is not None and manifest.base_id != base_id:
        raise ValueError(f"Base ID mismatch: manifest has {manifest.base_id!r}; expected {base_id!r}")
    if _python_version(manifest.python_version) != _python_version(python_version):
        raise ValueError(f"Python version mismatch: manifest has {manifest.python_version}, got {python_version}")
    digest, pins = _lock_identity(lock_file, core_file)
    if manifest.base_lock_sha256 != digest:
        raise ValueError(f"Lock SHA-256 mismatch for {lock_file}; use the original immutable base lock")
    manifest_pins = manifest.core_packages
    if manifest.schema_version == 1:
        manifest_pins = {name: str(version) for name, version in _versions(manifest_pins).items()}
    if manifest_pins != pins:
        raise ValueError("Core pins in the base manifest differ from the verified core projection")
    if conda_lock_file is not None:
        if manifest.conda_lock_sha256 is None:
            raise ValueError("Base manifest does not record a Conda lock SHA-256")
        if manifest.conda_lock_sha256 != hashlib.sha256(Path(conda_lock_file).read_bytes()).hexdigest():
            raise ValueError(f"Conda lock SHA-256 mismatch for {conda_lock_file}")
    return replace(manifest, core_packages=MappingProxyType(pins))


# These are audit hints, not permission to remove a dependency used by inference.
_NON_INFERENCE = frozenset({
    "deepspeed", "docker", "ipdb", "ipykernel", "ipython", "ipywidgets",
    "jupyter", "jupyterlab", "nbconvert", "notebook", "py3dmol", "shap",
})


def detect_overconstrained_specs(requirements_lines) -> list[dict[str, str]]:
    """Find exact/narrow pins, likely non-inference deps and Python upper bounds."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.utils import canonicalize_name

    findings = []
    for spec in _read_requirement_lines(requirements_lines):
        python_bound = re.match(r"^(?:requires-python|python_requires|python)\s*(.*)$", spec, re.I)
        bound = (python_bound[1].strip() if python_bound else "").strip("\"'")
        if bound.startswith((":", "= ")) or bound.startswith(("=\"", "='")):
            bound = bound[1:].strip().strip("\"'")
        if python_bound and bound:
            try:
                upper = any(item.operator in {"<", "<=", "==", "~=", "==="} for item in SpecifierSet(bound))
            except InvalidSpecifier:
                upper = False
            if upper:
                findings.append({"spec": spec, "kind": "conservative_python_cap", "package": "python"})
                continue
        try:
            req = Requirement(spec)
        except InvalidRequirement:
            continue
        name = canonicalize_name(req.name)
        kinds = []
        if any(item.operator in {"==", "==="} and "*" not in item.version for item in req.specifier):
            kinds.append("exact_pin")
        if any(item.operator == "~=" and item.version.count(".") >= 2 for item in req.specifier):
            kinds.append("narrow_tilde_pin")
        if name in _NON_INFERENCE or (
            name == "pandas" and {canonicalize_name(extra) for extra in req.extras} & {"gcp", "aws"}
        ):
            kinds.append("non_inference_bloat")
        findings.extend({"spec": spec, "kind": kind, "package": name} for kind in kinds)
    return findings


def _versions(packages: Mapping[str, str]) -> dict[str, Version]:
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    versions = {}
    for name, value in packages.items():
        normalized = canonicalize_name(name)
        if normalized in versions:
            raise ValueError(f"Duplicate normalized package identity: {normalized}")
        versions[normalized] = Version(value)
    return versions


def _allowlisted(core, allowlisted_overrides) -> dict[str, Version]:
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    allowed = {}
    for package, rule in (allowlisted_overrides or {}).items():
        name = canonicalize_name(package)
        if name not in core or name in allowed:
            raise ValueError(f"Invalid or duplicate core override: {package}")
        if not isinstance(rule, Mapping) or rule.get("isolation_boundary") != "subprocess":
            raise ValueError(f"Core override for {name} requires isolation_boundary: subprocess")
        if rule != AF3_CORE_OVERRIDE.get(name):
            raise ValueError("Only AF3 may override Triton to 3.1.0 in /opt/af3-runtime")
        allowed[name] = Version(rule["version"])
    return allowed


def validate_resolution_against_core(
    resolved_packages: Mapping[str, str],
    core_pins: Mapping[str, str],
    *,
    allowlisted_overrides=None,
) -> None:
    """Reject a resolution that chooses a different build of a protected package."""
    core = _versions(core_pins)
    allowed = _allowlisted(core, allowlisted_overrides)
    for name, version in _versions(resolved_packages).items():
        if name in core and version not in {core[name], allowed.get(name)}:
            raise ValueError(
                f"Core non-override: {name} resolved to {version}; "
                f"required {allowed.get(name, core[name])} (immutable base: {core[name]})"
            )


# Distribution and import names are distinct. This projection covers both
# declared accelerator/common cores and their bundled top-level modules.
_IMPORT_ALIASES = {
    "torch": {"functorch", "torchgen", "torch.libs"},
    "jax-cuda12-pjrt": {"jax_plugins"},
    "jax-cuda12-plugin": {"jax_cuda12_plugin", "jax_plugins"},
    "numpy": {"numpy.libs"},
    "scipy": {"scipy.libs"},
    "pandas": {"pandas.libs"},
    "pyyaml": {"yaml", "_yaml"},
    "biopython": {"Bio", "BioSQL"},
    "hydra-core": {"hydra", "hydra_plugins"},
    "cuda-bindings": {"cuda"},
    "cuda-pathfinder": {"cuda"},
    "cuda-toolkit": {"cuda"},
}


def audit_thin_layer_site_packages(
    thin_site_packages: str | Path,
    core_pins: Mapping[str, str],
    *,
    allowlisted_overrides=None,
    base_site_packages: str | Path | None = None,
) -> None:
    """Inspect the wheel tree and bind its inheritance hook to the supplied base."""
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    if __package__ == "scripts.installation":
        from ..containers.overlay_layers import is_base_inheritance_pth
    else:
        from containers.overlay_layers import is_base_inheritance_pth

    root = Path(thin_site_packages)
    core = _versions(core_pins)
    allowed = _allowlisted(core, allowlisted_overrides)
    installed_overrides = set()
    seen = set()
    paths = sorted(root.iterdir())

    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Core non-override: cannot audit symlink {path}")
        if not path.name.endswith(".dist-info"):
            continue
        identity = path.name.removesuffix(".dist-info")
        filename_name, sep, filename_version = identity.rpartition("-")
        try:
            metadata_path = path / "METADATA"
            if metadata_path.is_symlink():
                raise ValueError("METADATA is a symlink")
            metadata = BytesParser().parsebytes(metadata_path.read_bytes(), headersonly=True)
            name = canonicalize_name(metadata["Name"], validate=True)
            version = Version(metadata["Version"])
            if not sep or name != canonicalize_name(filename_name) or version != Version(filename_version):
                raise ValueError("METADATA does not match its dist-info name/version")
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot audit {path}: {exc}") from exc
        if name in seen:
            raise ValueError(f"Duplicate installed distribution: {name}")
        seen.add(name)
        if name in core:
            if allowed.get(name) != version:
                raise ValueError(
                    f"Core non-override: {path.name} installs protected {name}=={version}; "
                    f"inherit {name}=={core[name]} from the base instead"
                )
            installed_overrides.add(name)

    protected_imports = {}
    for name in core:
        aliases = {name.replace("-", "_")} | _IMPORT_ALIASES.get(name, set())
        if name.startswith("nvidia-"):
            aliases.add("nvidia")
        for alias in aliases:
            protected_imports.setdefault(alias, set()).add(name)
    if base_site_packages is not None:
        # During image assembly use the actual wheels' file ownership, not only
        # the known aliases above (distribution names need not match imports).
        base = Path(base_site_packages)
        recorded_core = set()
        for info in base.glob("*.dist-info"):
            stem = info.name.removesuffix(".dist-info")
            package, _, release = stem.rpartition("-")
            name = canonicalize_name(package)
            if name not in core:
                continue
            if name in recorded_core or Version(release) != core[name]:
                raise ValueError(f"Core non-override: unexpected base distribution {info.name}")
            with (info / "RECORD").open(encoding="utf-8", newline="") as record:
                for row in csv.reader(record):
                    if not row:
                        continue
                    parts = PurePosixPath(row[0]).parts
                    if not parts or parts[0] in {"..", "/"} or parts[0].endswith(".dist-info"):
                        continue
                    alias = parts[0] if len(parts) > 1 else parts[0].split(".", 1)[0]
                    protected_imports.setdefault(alias, set()).add(name)
            recorded_core.add(name)
        missing = core.keys() - recorded_core
        if missing:
            raise ValueError(f"Cannot audit base import ownership for: {', '.join(sorted(missing))}")
    expected_base_paths = None if base_site_packages is None else (base_site_packages,)
    for path in paths:
        if path.suffix == ".pth" and is_base_inheritance_pth(path, expected_base_paths=expected_base_paths):
            continue
        if path.name.endswith((".pth", ".egg-link", ".egg-info", ".egg", ".zip")):
            raise ValueError(f"Core non-override: unaudited import-path artifact {path}")
        import_name = path.name if path.is_dir() else path.name.split(".", 1)[0]
        if import_name in {"sitecustomize", "usercustomize"}:
            raise ValueError(f"Core non-override: import startup hook {path}")
        owners = protected_imports.get(import_name, set()) - installed_overrides
        if owners:
            raise ValueError(
                f"Core non-override: {path.name} shadows protected import {import_name} "
                f"({', '.join(sorted(owners))})"
            )


def resolve_thin_layer_with_uv(
    base_core_file: str | Path,
    tool_in_file: str | Path,
    *,
    python_version: str,
    python_platform: str,
    base_lock_file: str | Path | None = None,
    extra_index_urls=(),
    allowlisted_overrides=None,
) -> LayerResolution:
    """Resolve the pinned base and tool together, or separate graphs for AF3."""
    from packaging.requirements import Requirement
    from packaging.version import Version

    base_core_file, tool_in_file = Path(base_core_file), Path(tool_in_file)
    core = load_core_pins(base_core_file)
    base_input = Path(base_lock_file) if base_lock_file is not None else base_core_file
    locked = _pins(base_input.read_text(encoding="utf-8").splitlines(), lock=True)
    _check_locked_versions(core, locked)
    allowed = _allowlisted(_versions(core), allowlisted_overrides)
    extra_indexes = tuple(extra_index_urls)
    for line in _read_requirement_lines(tool_in_file.read_text(encoding="utf-8").splitlines()):
        req = Requirement(line)
        if req.url:
            raise ValueError(f"{tool_in_file}: use a named index requirement, not a direct URL: {line}")
    try:
        uv = ensure_uv()
    except RuntimeError as exc:
        raise LayerResolutionError(f"{tool_in_file.name}: {exc}") from exc
    command = [
        str(uv), "--no-config", "pip", "compile", "--no-header", "--no-annotate",
        "--python-version", python_version, "--python-platform", python_platform,
        "--default-index", "https://pypi.org/simple",
    ]
    for url in extra_indexes:
        command.extend(("--extra-index-url", url))
    # No ambient index, constraint or override settings. Keep operational cache/TLS settings.
    safe_uv_env = {"UV_CACHE_DIR", "UV_NATIVE_TLS", "UV_NO_CACHE", "UV_HTTP_TIMEOUT"}
    env = {key: value for key, value in os.environ.items() if not key.startswith("UV_") or key in safe_uv_env}

    def compile_graph(sources, constraints):
        argv = command + ["-c", str(constraints)] + [str(source) for source in sources]
        try:
            result = subprocess.run(argv, capture_output=True, text=True, check=False, env=env, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LayerResolutionError(f"{tool_in_file.name}: could not run uv: {exc}") from exc
        if result.returncode:
            raise LayerResolutionError(
                f"{tool_in_file.name}: uv could not resolve with immutable {base_input.name} "
                f"(exit {result.returncode})\n{result.stderr.strip()}"
            )
        return _pins(result.stdout.splitlines(), lock=True)

    if not allowed:
        shared = compile_graph([base_input, tool_in_file], base_core_file)
        _check_locked_versions(locked, shared)
        validate_resolution_against_core(shared, core)
        return LayerResolution(shared)

    # Torch remains in the parent. The Triton 3.1 child must not request it.
    parent = compile_graph([base_input], base_core_file)
    _check_locked_versions(locked, parent)
    validate_resolution_against_core(parent, core)
    with TemporaryDirectory(prefix="astrolabe-layer-") as folder:
        filtered = Path(folder) / "base.constraints.txt"
        filtered.write_text(
            "".join(f"{name}=={version}\n" for name, version in locked.items() if name not in allowed),
            encoding="utf-8",
        )
        child = compile_graph([tool_in_file], filtered)
    for name, version in allowed.items():
        if name not in child or Version(child[name]) != version:
            raise ValueError(f"Subprocess override for {name} resolved to {child.get(name)}; expected {version}")
    validate_resolution_against_core(child, core, allowlisted_overrides=allowlisted_overrides)
    return LayerResolution(parent, child)


def _manifest_inputs(args, base_id: str) -> dict:
    defaults = {}
    if args.lock_file is None or args.core_file is None or args.python_version is None:
        defaults = load_base_spec(base_id, repo_root=REPO_ROOT)
    return {
        "lock_file": args.lock_file or defaults["lock_file"],
        "core_file": args.core_file or defaults["core_file"],
        "python_version": args.python_version if args.python_version is not None else defaults["python_version"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="group software by layered delivery mode (default: all)")
    selection = plan.add_mutually_exclusive_group()
    selection.add_argument("--software", action="extend", nargs="+", metavar="ID",
                           help="software IDs or profiles, separated by spaces or commas")
    selection.add_argument("--all", action="store_true", help="include every software and L0-only entry")
    plan.add_argument("--json", action="store_true", help="emit the full plan as JSON")

    write = commands.add_parser("write-base-manifest", help="record immutable base build inputs")
    verify = commands.add_parser("verify-base-manifest", help="validate a base receipt against its lock and core")
    for command in (write, verify):
        command.add_argument("--base-id", choices=("base-v1", "base-v2"), required=command is write,
                             help="base ID (verify defaults to the receipt's ID)")
        command.add_argument("--lock-file", type=Path, help="override the catalog's base lock")
        command.add_argument("--core-file", type=Path, help="override the catalog's core projection")
        command.add_argument("--python-version", help="override the catalog's CPython major.minor target")
    write.add_argument("--output", type=Path, required=True)
    write.add_argument("--conda-lock-file", type=Path, help="record the SHA-256 of this Conda lock")
    verify.add_argument("--manifest", type=Path, required=True)

    audit = commands.add_parser("audit-layer", help="reject files that override imports from the supplied base")
    audit.add_argument("--base-manifest", type=Path, required=True)
    audit.add_argument("--layer-site-packages", type=Path, required=True)
    audit.add_argument("--base-site-packages", type=Path, help="also verify installed base wheel ownership")
    audit.add_argument("--allow-override", action="append", default=[], choices=tuple(AF3_CORE_OVERRIDE),
                       help="allow the AF3 subprocess core exception; repeat for each package")

    uv = commands.add_parser("ensure-uv", help="print the executable uv path, bootstrapping if needed")
    uv.add_argument("--bin-dir", type=Path, required=True, help="directory for the private uv bootstrap")

    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            groups = plan_layered_software(args.software, repo_root=REPO_ROOT)
            if args.json:
                print(json.dumps(groups, indent=2, sort_keys=True))
            else:
                for group, entries in groups.items():
                    for name, entry in entries.items():
                        base = entry["assigned_base"] or "-"
                        print(f"{group:20s} {name:20s} {base:8s} {entry['reason']}")
        elif args.command == "write-base-manifest":
            manifest = build_base_manifest(
                args.base_id, repo_root=REPO_ROOT, conda_lock_file=args.conda_lock_file,
                **_manifest_inputs(args, args.base_id),
            )
            write_base_manifest(manifest, args.output)
            print(args.output)
        elif args.command == "verify-base-manifest":
            manifest = _read_base_manifest(args.manifest)
            base_id = args.base_id if args.base_id is not None else manifest.base_id
            if manifest.base_id != base_id:
                # The selected ID must match before looking up its inputs.
                raise ValueError(f"Base ID mismatch: manifest has {manifest.base_id!r}; expected {base_id!r}")
            verify_base_manifest(manifest, base_id=base_id, **_manifest_inputs(args, base_id))
            print(f"Verified {base_id}: {args.manifest}")
        elif args.command == "audit-layer":
            manifest = _read_base_manifest(args.base_manifest)
            audit_thin_layer_site_packages(
                args.layer_site_packages, manifest.core_packages,
                base_site_packages=args.base_site_packages,
                allowlisted_overrides={name: AF3_CORE_OVERRIDE[name] for name in args.allow_override},
            )
            print(f"Audited {args.layer_site_packages} against {manifest.base_id}")
        elif args.command == "ensure-uv":
            print(ensure_uv(args.bin_dir))
    except ImportError as exc:
        parser.exit(1, f"{args.command}: {exc}; use a build Python with packaging and PyYAML installed\n")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

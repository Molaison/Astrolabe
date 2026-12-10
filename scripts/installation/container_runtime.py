"""Install selected roots from the shared runtime lock inside an Apptainer build."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


FOUNDATION = (
    "absl-py", "biopython", "filelock", "hydra-core", "jax[cuda12]", "jsonschema",
    "matplotlib", "numpy", "omegaconf", "pandas", "prompt-toolkit", "pyyaml",
    "rdkit", "scipy", "termcolor", "torch", "tqdm",
)
FEATURE_PACKAGES = {
    "gemmi": ("gemmi",),
    "biotite": ("biotite",),
    "prody": ("prody",),
    "anarcii": ("anarcii",),
    "abnumber": ("abnumber", "anarci"),
    "viennarna": ("viennarna",),
    "openmm": ("openmm",),
    "alphafold3": (
        "dm-haiku", "dm-tree", "einops", "gemmi", "jax-triton", "jaxtyping",
        "rdkit", "scikit-build-core", "typeguard", "zstandard",
    ),
    "alphafold2": ("dm-haiku", "dm-tree", "ml-collections", "tensorflow-cpu"),
    "boltz": (
        "antipickle", "biopython", "chembl_structure_pipeline", "dm-tree",
        "einops", "einx", "fairscale", "gemmi", "mashumaro", "modelcif", "numba",
        "pytorch-lightning", "rdkit", "scikit-learn", "types-requests", "wandb",
    ),
    "chai1": (
        "antipickle", "beartype", "einops", "gemmi", "jaxtyping", "modelcif",
        "numba", "pandera", "pyarrow", "rdkit", "requests", "tmtools", "typer",
    ),
    "esmif": ("torch-geometric",),
    "esmfold": ("dm-tree", "einops", "ml-collections", "modelcif", "pytorch-lightning"),
    "esm3": (
        "attrs", "biotite", "cloudpathlib", "einops", "einx", "huggingface-hub",
        "msgpack-numpy", "tenacity", "transformers", "zstd",
    ),
    "ligandmpnn": ("prody",),
    "nampnn": ("biotite",),
    "protenix": (
        "biotite", "dm-tree", "einops", "gemmi", "huggingface-hub", "lightning-fabric",
        "ml-collections", "modelcif", "optree", "pandas", "pydantic", "pytorch-lightning",
        "rdkit", "scikit-learn", "transformers",
    ),
    "rhofold": ("dm-tree", "einops", "ml-collections", "python-box"),
    "meeko": ("gemmi", "meeko", "rdkit"),
    "propka": ("propka",),
}
OPTIONAL_WHEEL_LOCKS = {
    "requirements.selectors.lock": {"anarcii", "abnumber"},
    "requirements.rna.lock": {"viennarna", "openmm"},
}
VENDOR_PACKAGES = {
    "alphafold2": "alphafold2",
    "boltz": "boltz",
    "chai1": "chai_lab",
    "esm2-runtime": "esm2",
    "esm3": "esm3",
    "protenix": "protenix",
    "rhofold": "rhofold",
}
SHARED_ACCELERATORS = ("torch", "jax", "jaxlib", "jax-cuda12-pjrt", "jax-cuda12-plugin", "triton")
CONDA_FEATURE_PACKAGES = {
    "dssp": {"dssp"},
    "openbabel": {"openbabel"},
    "autodock-vina": {"vina", "libboost-python"},
    # NetCDF and its non-foundation dependencies are only needed by fpocket.
    "fpocket": {
        "fpocket", "blosc", "c-ares", "hdf4", "hdf5", "keyutils", "krb5",
        "libaec", "libcurl", "libedit", "libev", "libjpeg-turbo", "libnetcdf",
        "libnghttp2", "libpsl", "libssh2", "libzip", "lz4-c", "snappy",
    },
    "hole": {"hole2", "libgfortran-ng"},
}


def _lock_entries(path):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    entries = {}
    current = None
    for line in path.read_text().splitlines():
        if line and not line.startswith((" ", "#")):
            text = line.removesuffix(" \\")
            req = Requirement(text)
            entries[canonicalize_name(req.name)] = [text, line, []]
            current = entries[canonicalize_name(req.name)]
        elif current is not None and line.lstrip().startswith("--hash="):
            current[2].append(line)
    return entries


def _check_accelerators(entries):
    from packaging.requirements import Requirement
    from packaging.version import Version

    for name in SHARED_ACCELERATORS:
        requirement = Requirement(entries[name][0])
        try:
            installed = version(name)
        except PackageNotFoundError as exc:
            raise SystemExit(f"Missing shared package {name}; build the shared runtime first") from exc
        # A CPU wheel with a local version suffix is not the locked CUDA build.
        expected = next(iter(requirement.specifier)).version
        if Version(installed) != Version(expected):
            raise SystemExit(f"Shared runtime mismatch: {name}=={installed}; expected {expected}")


def _pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *map(str, args)], check=True)


def install_python(root, features, *, bootstrap):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    lock = root / "container/requirements.runtime.lock"
    entries = _lock_entries(lock)
    # Compare the whole lock in an image lineage, not merely the top-level pins:
    # a newly resolved NumPy/CUDA closure may invalidate already-built wheels.
    provenance = Path("/opt/gh-build-features/shared-requirements.lock")
    conda_lock = root / "container/conda-linux-64.lock"
    conda_provenance = provenance.with_name("shared-conda.lock")
    if not bootstrap:
        if (not provenance.is_file() or provenance.read_bytes() != lock.read_bytes()
                or not conda_provenance.is_file() or conda_provenance.read_bytes() != conda_lock.read_bytes()):
            raise SystemExit("Parent image lacks the same shared runtime lock; build a new base")
        _check_accelerators(entries)
    wheel_policy = ["--prefer-binary"]
    optional_wheels = set()
    # Keep optional wheels outside the shared lock so compatible parent
    # images can add them without rebuilding their Python runtime.
    for filename, requested_features in OPTIONAL_WHEEL_LOCKS.items():
        if requested_features.intersection(features):
            wheels = _lock_entries(root / "container" / filename)
            if entries.keys() & wheels.keys():
                raise SystemExit(f"{filename} overlaps an existing runtime wheel lock")
            entries.update(wheels)
            optional_wheels.update(wheels)
    if optional_wheels:
        wheel_policy.append("--only-binary=" + ",".join(sorted(optional_wheels)))
    # Older compatible partial parents may never have selected TensorFlow.
    requested = list(FOUNDATION if bootstrap else ("termcolor",))
    for feature in features:
        requested.extend(FEATURE_PACKAGES.get(feature, ()))
    with TemporaryDirectory(prefix="astrolabe-runtime-") as tmp:
        stage = Path(tmp)
        constraints = stage / "constraints.txt"
        constraints.write_text("".join(f"{entry[0]}\n" for entry in entries.values()))
        if requested:
            report = stage / "resolve.json"
            _pip("install", "--dry-run", *wheel_policy, "--no-build-isolation", "--report", report,
                 "-c", constraints, *dict.fromkeys(requested))
            requested_entries = []
            for item in json.loads(report.read_text())["install"]:
                metadata = item["metadata"]
                name = canonicalize_name(metadata["name"])
                if not bootstrap and name in SHARED_ACCELERATORS:
                    raise SystemExit(f"Feature installation tried to replace shared package {name}")
                if not bootstrap and (
                    name in optional_wheels or OPTIONAL_WHEEL_LOCKS["requirements.selectors.lock"].intersection(features)
                ):
                    try:
                        installed = version(name)
                    except PackageNotFoundError:
                        pass
                    else:
                        raise SystemExit(
                            f"Optional feature installation would replace {name}=={installed} "
                            f"with {metadata['version']}; use a compatible parent image"
                        )
                entry = entries.get(name)
                if not entry or not entry[2] or Version(metadata["version"]) != Version(
                    next(iter(Requirement(entry[0]).specifier)).version
                ):
                    raise SystemExit(f"{name}=={metadata['version']} is not in the shared wheel lock")
                requested_entries.append("\n".join([entry[1], *entry[2]]))
            if requested_entries:
                install = stage / "install.lock"
                install.write_text("\n".join(requested_entries) + "\n")
                _pip("install", "--no-deps", "--require-hashes", "--no-build-isolation", *wheel_policy, "-r", install)
        for feature in features:
            if feature in VENDOR_PACKAGES:
                _pip("install", "--no-deps", "--no-build-isolation", "-e",
                     root / "vendor" / VENDOR_PACKAGES[feature])
        if bootstrap:
            _pip("install", "--no-deps", "--no-build-isolation", "-e", root)
    _check_accelerators(entries)
    if bootstrap:
        provenance.parent.mkdir(exist_ok=True)
        provenance.write_bytes(lock.read_bytes())
        conda_provenance.write_bytes(conda_lock.read_bytes())


def select_conda(lock, destination, features, *, bootstrap):
    optional = set().union(*CONDA_FEATURE_PACKAGES.values())
    selected = set().union(*(CONDA_FEATURE_PACKAGES.get(name, set()) for name in features))
    lines = [
        line for line in lock.read_text().splitlines()
        if line.startswith("https://")
        and ((name := line.rsplit("/", 1)[-1].rsplit("-", 2)[0]) in selected
             or (bootstrap and name not in optional))
    ]
    if lines:
        destination.write_text("@EXPLICIT\n" + "\n".join(lines) + "\n")


def verify_runtime(root, *, shared_only=False):
    """Inspect the effective interpreter, not the tool list or SIF name."""
    entries = _lock_entries(root / "container/requirements.runtime.lock")
    _check_accelerators(entries)
    if shared_only:
        return
    af3_entries = _lock_entries(root / "container/requirements.af3-runtime.lock")
    if set(af3_entries) != {"triton"}:
        raise SystemExit("AF3 runtime lock must contain only the isolated Triton overlay")
    if af3_entries["triton"][0] != "triton==3.1.0" or not af3_entries["triton"][2]:
        raise SystemExit("AF3 runtime lock must hash-pin Triton 3.1.0")
    af3_python = Path("/opt/af3-runtime/bin/python")
    selected_python = os.environ.get("ASTROLABE_AF3_PYTHON", str(af3_python))
    if selected_python != str(af3_python):
        raise SystemExit(f"AF3 child Python must be image-owned: {af3_python}")
    if not af3_python.is_file():
        raise SystemExit(f"AF3 child interpreter is missing: {af3_python}")
    probe = root / "scripts/validation/sif_import_smoketest.py"
    subprocess.run([sys.executable, str(probe)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("conda", "python", "check"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--features", default="")
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shared-only", action="store_true",
                        help="Check the shared runtime without requiring the AF3 layer.")
    args = parser.parse_args()
    features = sorted(set(args.features.replace(",", " ").split()))
    if args.action == "conda":
        select_conda(args.root / "container/conda-linux-64.lock", args.output,
                     features, bootstrap=args.bootstrap)
    elif args.action == "python":
        install_python(args.root, features, bootstrap=args.bootstrap)
    else:
        verify_runtime(args.root, shared_only=args.shared_only)


if __name__ == "__main__":
    main()

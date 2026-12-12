#!/usr/bin/env python3
"""
Server-side bootstrap for the container runtime.

Run this after logging into the target server. It builds/reuses the SIF,
prepares selected downloadable assets, writes a declarative site profile, and
generates the ASTROLABE_PY runner from that profile.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Iterable
import urllib.parse
import urllib.request

if __name__ == "__main__":
    sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from astrolabe.cli.launcher import host_runtime_profiles
from astrolabe.config.software_catalog import (
    IMAGE_SOFTWARE, LICENSED_IMAGE_SOFTWARE, af3_install_scope,
)
from astrolabe.utils.asset_download import download_url, validate_file
SCRIPT_HELPER_DIRS = (
    REPO_ROOT / "scripts" / "installation",
    REPO_ROOT / "scripts" / "containers",
    REPO_ROOT / "scripts" / "maintenance",
)
for _helper_dir in SCRIPT_HELPER_DIRS:
    sys.path.insert(0, str(_helper_dir))

from installation.software_catalog import (
    SOFTWARE,
    SOFTWARE_PROFILES as CATALOG_PROFILES,
    print_catalog,
    resolve_software,
    selected_host_envs,
    selected_submodules,
)
from installation.asset_prefetch import (
    CHAI_COMPONENTS,
    CHAI_CONFORMERS_SHA256,
    CHAI_ESM_SHA256,
    HF_SNAPSHOT_FILE_SPECS,
    HF_SNAPSHOT_REQUIRED_FILES,
    HF_SNAPSHOT_REPOS,
    hf_snapshot_manifest_path,
    hf_runtime_snapshot_path,
)


DEFAULT_ROOT = Path.home() / ".gh_envs"
SOFTWARE_PROFILES = {
    **CATALOG_PROFILES,
    "protein": ("alphafold2", "ligandmpnn"),
    "layered-all": (),  # Resolved from the layered catalog in the source checkout.
}
NATIVE_SOFTWARE = frozenset({"alphafold2", "ligandmpnn", "prody", "alphafold3"})
DEFAULT_CONTAINER_REPO_ROOT = "/opt/Astrolabe"
DEFAULT_CONTAINER_PYTHON = "python"
APPTAINER_BOOTSTRAP_ENV = "_gh_apptainer"
APPTAINER_RUNTIME_PACKAGES = (
    "apptainer=1.5.2",
    "squashfuse=0.6.2",
)
APPTAINER_BUILD_PACKAGES = (
    "meson=1.11.2",
    "ninja=1.13.2",
    "libcap=2.78",
)
APPTAINER_ENV_LOCK_TIMEOUT_SECONDS = 1_800.0
APPTAINER_TIER_MARKER_SCHEMA_VERSION = 2
DEFAULT_DOCKER_APPTAINER_IMAGE = "ghcr.io/apptainer/apptainer:1.4.5"
MICROMAMBA_VERSION = "2.8.1"
MICROMAMBA_BUILD = "0"
MICROMAMBA_ARCHIVE_NAME = (
    f"micromamba-{MICROMAMBA_VERSION}-{MICROMAMBA_BUILD}.tar.bz2"
)
MICROMAMBA_URL = (
    "https://api.anaconda.org/download/conda-forge/micromamba/"
    f"{MICROMAMBA_VERSION}/linux-64/{MICROMAMBA_ARCHIVE_NAME}"
)
MICROMAMBA_ARCHIVE_SHA256 = (
    "a934c3709c997feae403a27fd1e321c106d26ffa4f294800ffb11cbc9a3e8515"
)
RUNTIME_CACHE_DIRS = (
    ("HOME", "home"),
    ("MPLCONFIGDIR", "matplotlib"),
    ("NUMBA_CACHE_DIR", "numba"),
    ("PROTENIX_ROOT_DIR", "protenix"),
    ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
    ("XDG_CACHE_HOME", "xdg"),
)

PYROSETTA_VERSION = "2026.3+releasequarterly.5e498f1409"
PYROSETTA_WHEEL_NAME = (
    f"pyrosetta-{PYROSETTA_VERSION}-cp311-cp311-linux_x86_64.whl"
)
PYROSETTA_UPSTREAM_SHA256 = "fd1a9a51c1d7475b448e010926ed201446a55d20f4c5340455af148914d3cffe"
PYROSETTA_WHEEL_SIZE = 1_658_972_065
PYROSETTA_MAX_NO_PROGRESS_ATTEMPTS = 12
PYROSETTA_ALLOWED_SHA256 = frozenset({PYROSETTA_UPSTREAM_SHA256})
PYROSETTA_URL = (
    "https://west.rosettacommons.org/pyrosetta/quarterly/release/"
    + PYROSETTA_WHEEL_NAME
)
ANANAS_VERSION = "1.1"
ANANAS_ARCHIVE_NAME = "ananas-linux-1.1.zip"
ANANAS_URL = (
    "https://files.inria.fr/NanoDFiles/Website/Software/AnAnaS/1.1/"
    "Linux/ananas-linux.zip"
)
ANANAS_ARCHIVE_SIZE = 957_099
ANANAS_ARCHIVE_SHA256 = (
    "279a4163e42343599633db71ac2ecd5f20795fe80510ff5f2ec542de35701745"
)
ANANAS_BINARY_SHA256 = (
    "79f470f084f0e98c4e067104e32d879d41d68fc4935ced5c49102bb8666177ab"
)
ROSETTA_TOOLS_COMMIT = "80a0635615099e1b918474a63acba7b1de6fd107"
ROSETTA_TOOLS_REPO_URL = "https://github.com/RosettaCommons/rosetta.git"
ROSETTA_TOOLS_MANIFEST = REPO_ROOT / "container" / "rosetta-tools.manifest.tsv"
ROSETTA_TOOLS_ARCHIVE_NAME = f"rosetta-tools-{ROSETTA_TOOLS_COMMIT}.tar.gz"

DOWNLOAD_PROGRESS_DEADLINE_SECONDS = 6 * 60 * 60
DOWNLOAD_MAX_NO_PROGRESS_ATTEMPTS = 3
DOWNLOAD_REQUEST_TIMEOUT_SECONDS = 30.0

AF2_PARAM_SPECS = {
    "params_model_1.npz": (373_069_562, "f95e453e6a290ddf317ba1c9698d53fa110cf007ea979b0eae43e6ad38b4e364"),
    "params_model_1_ptm.npz": (373_103_340, "5e564f79af5bcd54ccef6e2a6bb0ff01015d01650ebc41d4575e35f0de9ecc84"),
    "params_model_1_multimer_v3.npz": (373_043_148, "611da8fc7478928f68de12e8b226260ef1f4ce62bcc29b008572e52f4f212959"),
    "params_model_2.npz": (373_069_562, "4da37ed3b71f08d935f913dfab0133977cd0d76ad37cd9333ff294d7fae43f87"),
    "params_model_2_ptm.npz": (373_103_340, "23645d9a82c4af2ed54cd48a7b3c1c2575dc6aa9fe931adb4d7203ca5f0dc398"),
    "params_model_2_multimer_v3.npz": (373_043_148, "51362b0844382ae0f5720c59b81dd13a43eea40fbf9995dd2573bdab88865378"),
    "params_model_3.npz": (371_712_506, "3cc4584dc0b0d1bdd1f7af14bd0692d00df3aa0e738d0d1b314821ad7eee4ffe"),
    "params_model_3_ptm.npz": (371_746_284, "b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415"),
    "params_model_3_multimer_v3.npz": (373_043_148, "46d9bcad288edc7ad5a6362ee8e5f84307a69712e00e6c36b1ef9daf96ebc9ce"),
    "params_model_4.npz": (371_712_506, "b0a78b7e18661abc6097a905f48505004e6e3993c5dc41fb6820acf56e9c1d12"),
    "params_model_4_ptm.npz": (371_746_284, "07d0e285ad1406ce3d91a2f6633a8ce9ee99155a53d24ee7783f8fd1e89f5d3a"),
    "params_model_4_multimer_v3.npz": (373_043_148, "59bdabd2d69c07fe26b37882d544acbd1b9f89f196828f4220da49e0610b572c"),
    "params_model_5.npz": (371_712_506, "5d261ec6e18ba87784541f5ce113570018b3338df61ae577661b6232358d47e7"),
    "params_model_5_ptm.npz": (371_746_284, "2f8d0bd193e7d6e837958ba92acdc3f02b23b61bf841fa043fc076ee0e1996a5"),
    "params_model_5_multimer_v3.npz": (373_043_148, "917742be5a105d6b80f13f1f13f20459f27ec3fdcd34ea088b359f4502d6177f"),
}
AF2_PARAM_FILES = tuple(AF2_PARAM_SPECS)
AF2_SENTINEL = "params_model_3_multimer_v3.npz"
AF2_SENTINEL_SHA256 = AF2_PARAM_SPECS[AF2_SENTINEL][1]
AF2_PARAMS_URL = "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
AF2_PARAMS_ARCHIVE_SIZE = 5_587_968_000
LIGANDMPNN_CKPTS = (
    "global_label_membrane_mpnn_v_48_020.pt",
    "ligandmpnn_v_32_020_25.pt",
    "per_residue_label_membrane_mpnn_v_48_020.pt",
    "proteinmpnn_v_48_020.pt",
    "solublempnn_v_48_020.pt",
)
LIGANDMPNN_URL_PREFIX = "https://files.ipd.uw.edu/pub/ligandmpnn"
LIGANDMPNN_ASSET_URLS = {
    name: f"{LIGANDMPNN_URL_PREFIX}/{name}" for name in LIGANDMPNN_CKPTS
}
LIGANDMPNN_SHA256 = {
    "global_label_membrane_mpnn_v_48_020.pt": "89ef0abddbfb956c4c7c02dcba6523c0b5152733055f7509292365eaecc38b21",
    "ligandmpnn_v_32_020_25.pt": "42caaa5cdb380867d2b31c30de4ab53ea89171279b3a0732ddf94bc4d3cb6981",
    "per_residue_label_membrane_mpnn_v_48_020.pt": "1e62e193bee12f1b64fff87ae3ca9da95b0f60b15839ae3cbe48e4983ef055ba",
    "proteinmpnn_v_48_020.pt": "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd",
    "solublempnn_v_48_020.pt": "7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a",
}
PROTENIX_V2_ASSET = "release_model/protenix-v2.pt"
PROTENIX_CONSTRAINT_ASSET = "release_model/protenix_base_constraint_v0.5.0.pt"
PROTENIX_ASSET_URLS = {
    PROTENIX_V2_ASSET: (
        "https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix-v2.pt"
    ),
    PROTENIX_CONSTRAINT_ASSET: (
        "https://protenix.tos-cn-beijing.volces.com/checkpoint/"
        "protenix_base_constraint_v0.5.0.pt"
    ),
    "release_data/components.v20240608.cif": (
        "https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif"
    ),
    "release_data/components.v20240608.cif.rdkit_mol.pkl": (
        "https://af3-dev.tos-cn-beijing.volces.com/release_data/"
        "components.v20240608.cif.rdkit_mol.pkl"
    ),
}
PROTENIX_V2_SHA256 = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
PROTENIX_ASSET_SHA256 = {
    PROTENIX_V2_ASSET: PROTENIX_V2_SHA256,
    PROTENIX_CONSTRAINT_ASSET: "5358025b20b2212853ad75579be04387859557915f398a1d60f6a1a9a0c8c887",
    "release_data/components.v20240608.cif": "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0",
    "release_data/components.v20240608.cif.rdkit_mol.pkl": "2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd",
}
PROTENIX_ASSET_REL_PATHS = tuple(PROTENIX_ASSET_URLS)
PROTENIX_CONFIG_BY_REL_PATH = {
    PROTENIX_V2_ASSET: "weight_path.protenix",
    PROTENIX_CONSTRAINT_ASSET: "weight_path.protenix_constraint",
    "release_data/components.v20240608.cif": "protenix.ccd_components_file",
    "release_data/components.v20240608.cif.rdkit_mol.pkl": "protenix.ccd_components_rdkit_mol_file",
}
BOLTZ_ASSET_SHA256 = {
    "ccd.pkl": "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4",
    "boltz1_conf.ckpt": "fea245d912c570ec117b2277c2719f312a6fc109c07b6f6ef741690ee775c2f5",
}
RHOFOLD_REVISION = str(SOFTWARE["rhofold"].revision)
RHOFOLD_CHECKPOINT_URL = (
    f"https://huggingface.co/cuhkaih/rhofold/resolve/{RHOFOLD_REVISION}/rhofold_pretrained_params.pt"
)
RHOFOLD_CHECKPOINT_SHA256 = (
    "3adb621978dfcd7ea0dc0edeb520d249f423d61530df85ff58a1fad2f33e5608"
)
OPENDDE_REVISION = str(SOFTWARE["opendde"].revision)
OPENDDE_DEFAULT_CHECKPOINT = "checkpoint/opendde.pt"
OPENDDE_CHEMISTRY_FILES = ("common/components.cif", "common/components.cif.rdkit_mol.pkl")
OPENDDE_ASSETS = {
    OPENDDE_DEFAULT_CHECKPOINT: (
        f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_REVISION}/opendde.pt",
        2_625_249_069,
        "7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc",
    ),
    "common/components.cif": (
        f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_REVISION}/common/components.cif",
        490_777_362,
        "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
    ),
    "common/components.cif.rdkit_mol.pkl": (
        f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_REVISION}/common/components.cif.rdkit_mol.pkl",
        142_498_117,
        "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35",
    ),
    "common/release_date_cache.json": (
        f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_REVISION}/common/release_date_cache.json",
        12_754_898,
        "8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142",
    ),
    "common/obsolete_to_successor.json": (
        f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_REVISION}/common/obsolete_to_successor.json",
        86_882,
        "2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad",
    ),
}
OPENDDE_ASSET_REL_PATHS = tuple(OPENDDE_ASSETS)
RAPIDOCK_ASSETS = {
    "rapidock_local.pt": (
        "https://zenodo.org/records/14193621/files/rapidock_local.pt?download=1",
        56_648_773,
        "d0f1ebe268354624c345f8730e765e1b21c016f946fffb637461236204919693",
    ),
    "rapidock_global.pt": (
        "https://zenodo.org/records/14193621/files/rapidock_global.pt?download=1",
        56_648_773,
        "a5dfa8f0b20642e26b276d8fd3e7ac87377b5c5150b15b7afcabf9cd8558e0b5",
    ),
}
RF3_ASSET = (
    "https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt",
    3_038_876_446,
    "364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0",
)
RFD3_ASSET = (
    "https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt",
    2_690_316_669,
    "9b3f85923e0d51e9453e15cdd2f8c666e7ce096a60577f57d11bbc54ae6d67c1",
)
SURFPRO_CATH42_ASSET = (
    "https://drive.usercontent.google.com/download?"
    "id=1xl_3xUrzjZCYcl5C5eUKjJd5VoRG28NQ&export=download&confirm=t",
    73_345_757,
    "6768f197dd2ef2b8b755d1214c3627dc821b445458c9fc703a5e056f6a34cc53",
)
SURFPRO_PRETRAIN_ASSET = (
    "https://drive.usercontent.google.com/download?"
    "id=1F2M4yMVPlkKY5KXpp6GwJvopl3Qq8gRo&export=download&confirm=t",
    73_345_501,
    "3f037093eaf5906338ac489ab04208c03b64b301c7c9f4d4497d7818a6d684aa",
)
SURFPRO_ASSETS = {
    "cath42": SURFPRO_CATH42_ASSET,
    "pretrain": SURFPRO_PRETRAIN_ASSET,
}
CONTAINER_PREFETCH_SOFTWARE = frozenset(
    {"boltz", "chai1", "esm2", "esmif", "esmfold", "esm3"}
)
HOST_PREFETCH_SOFTWARE = frozenset({"dplm", "esmfold2"})
GATED_HF_SOFTWARE = frozenset()
DOWNLOADABLE_ASSET_SOFTWARE = frozenset(
    {
        "alphafold2",
        "ligandmpnn",
        "protenix",
        "boltz",
        "chai1",
        "esm2",
        "esmif",
        "esmfold",
        "esm3",
        "dplm",
        "esmfold2",
        "rhofold",
        "opendde",
        "rapidock",
        "rf3",
        "rfd3",
        "surfpro",
    }
)
HF_MODEL_REPOS = {
    name: repo_id for name, (repo_id, _revision) in HF_SNAPSHOT_REPOS.items()
}
SOFTWARE_MANIFEST_LOCK_TIMEOUT_SECONDS = 5.0
CONTAINER_IMPORT_SMOKE_MODULES = (
    "alphafold",
    "alphafold3.common.folding_input",
    "boltz",
    "chai_lab",
    "esm2",
    "esm3",
    "jax",
    "ml_collections",
    "protenix",
    "pytorch_lightning",
    "rhofold",
    "tensorflow",
    "torch",
)
SOFTWARE_IMPORT_SMOKE_MODULES = {
    "alphafold3": ("alphafold3.common.folding_input", "jax"),
    "alphafold2": ("alphafold", "tensorflow"),
    "protenix": ("protenix", "ml_collections", "pytorch_lightning"),
    "boltz": ("boltz", "pytorch_lightning"),
    "chai1": ("chai_lab", "torch"),
    "esm2": ("esm2", "torch"),
    "esmif": ("esm2.inverse_folding", "torch_geometric", "torch"),
    "esmfold": ("astrolabe.evaluators.esmfold", "esm2", "torch"),
    "esm3": ("esm3", "torch"),
    "rhofold": ("rhofold", "torch"),
    "pyrosetta": ("pyrosetta",),
    "autodock-vina": ("vina",),
    "meeko": ("meeko",),
    "esm2-runtime": ("esm2",),
    "anarcii": ("anarcii",),
    "abnumber": ("abnumber", "anarci"),
    "prody": ("prody",),
    "biotite": ("biotite",),
    "gemmi": ("gemmi",),
    "nupack": ("nupack",),
    "viennarna": ("RNA",),
    "openmm": ("simtk.openmm.app",),
}
SYSTEM_SMOKE_PROGRAMS = {"kalign": ("kalign",), "cxx": ("g++",)}
RUNTIME_SUBMODULE_PATHS = (
    "vendor/fakeroot",
    "vendor/abseil-cpp-source",
    "vendor/pybind11-source",
    "vendor/pybind11-abseil-source",
    "vendor/libcifpp-source",
    "vendor/dssp-source",
    "vendor/libmcfp-source",
    "vendor/eigen-source",
    "vendor/boost-regex-source",
    "vendor/alphafold3",
    "vendor/alphafold2",
    "vendor/protenix",
    "vendor/rhofold",
    "vendor/chai_lab",
    "vendor/boltz",
    "vendor/esm2",
    "vendor/openfold_esm2",
    "vendor/esm3",
)
NEEDED_SOFTWARE_SUBMODULE_PATHS = RUNTIME_SUBMODULE_PATHS + (
    "vendor/dplm",
    "vendor/na_mpnn",
    "vendor/rpxdock",
    "vendor/willutil",
)
LEGACY_FULL_SOFTWARE = (
    "alphafold3",
    "alphafold2",
    "ligandmpnn",
    "protenix",
    "dplm",
    "nampnn",
    "rpxdock",
    "rosetta",
    "haddock3",
    "autodock-gpu",
    "ananas",
    "usalign",
    "dalphaball",
    "pyrosetta",
)


def _expand(raw: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(raw)))).resolve()


def _expand_arg_or_env(raw: str | None, env_key: str) -> tuple[Path | None, bool]:
    if raw:
        return _expand(raw), False
    env_value = os.environ.get(env_key)
    if env_value:
        return _expand(env_value), True
    return None, False


def _expand_python_arg_or_env(
    raw: str | None, env_key: str
) -> tuple[Path | None, bool]:
    value = raw or os.environ.get(env_key)
    if not value:
        return None, False
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    return Path(os.path.abspath(expanded)), raw is None


PROTENIX_ENV_KEYS = (
    "GH_WEIGHT_PROTENIX",
    "GH_WEIGHT_PROTENIX_CONSTRAINT",
    "GH_PROTENIX_CCD",
    "GH_PROTENIX_CCD_RDKIT",
)
PROTENIX_ENV_BY_REL_PATH = dict(zip(PROTENIX_ASSET_URLS, PROTENIX_ENV_KEYS))


def _protenix_asset_root(path: Path) -> Path:
    if path.parent.name in {"release_model", "release_data"}:
        return path.parent.parent
    return path


def _protenix_root_from_arg_or_env(
    raw: str | None,
    *,
    asset_rel_paths: Iterable[str] = PROTENIX_ASSET_REL_PATHS,
) -> tuple[Path | None, bool, dict[str, Path]]:
    if raw:
        return _expand(raw), False, {}

    env_paths: dict[str, Path] = {}
    for rel_path in asset_rel_paths:
        env_key = PROTENIX_ENV_BY_REL_PATH[rel_path]
        env_value = os.environ.get(env_key)
        if not env_value:
            continue
        env_paths[env_key] = _expand(env_value)
    if not env_paths:
        return None, False, {}

    roots = {_protenix_asset_root(path) for path in env_paths.values()}
    if len(roots) != 1:
        details = ", ".join(f"{key}={path}" for key, path in sorted(env_paths.items()))
        raise SystemExit(
            "Protenix env vars must point under one asset root; got: %s" % details
        )
    return next(iter(roots)), True, env_paths


def _container_path_under_root(host_root: Path, host_path: Path, container_root: str) -> str:
    try:
        rel_path = host_path.relative_to(host_root)
    except ValueError:
        return container_root
    if str(rel_path) == ".":
        return container_root
    return str(Path(container_root) / rel_path)


def _quote_cmd(cmd: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _run(cmd: list[str], *, cwd: Path | None = None, dry_run: bool = False) -> None:
    print("+ " + _quote_cmd(cmd))
    if dry_run:
        return
    rc = subprocess.call(cmd, cwd=str(cwd) if cwd else None)
    if rc != 0:
        raise SystemExit(f"Command failed with exit code {rc}: {_quote_cmd(cmd)}")


def _submodule_update_command(
    *,
    submodule_set: str,
    depth: int,
    jobs: int,
    extra_paths: Iterable[str] = (),
    selected_only: bool = False,
) -> list[str]:
    cmd = [
        "git",
        "submodule",
        "update",
        "--init",
        "--recursive",
        "--jobs",
        str(jobs),
    ]
    if depth > 0:
        cmd.extend(["--depth", str(depth)])
    if selected_only:
        pass
    elif submodule_set == "runtime":
        cmd.extend(RUNTIME_SUBMODULE_PATHS)
    elif submodule_set == "needed_softwares":
        cmd.extend(NEEDED_SOFTWARE_SUBMODULE_PATHS)
    elif submodule_set != "all":
        raise SystemExit(f"Unknown submodule set: {submodule_set}")
    if submodule_set != "all":
        for path in extra_paths:
            if path not in cmd:
                cmd.append(path)
    return cmd


def _prepare_source_archive(*, dry_run: bool) -> None:
    """Give a released source archive the index needed by existing build tools."""
    if (REPO_ROOT / ".git").exists():
        return
    export_path = REPO_ROOT / "SOURCE_EXPORT.json"
    pins_path = REPO_ROOT / "SUBMODULE_PINS.json"
    if not export_path.is_file() or not pins_path.is_file():
        raise SystemExit(
            "Use the Astrolabe source archive (including SOURCE_EXPORT.json and "
            "SUBMODULE_PINS.json), or an initialized Git checkout."
        )
    files = json.loads(export_path.read_text())["files"]
    pins = json.loads(pins_path.read_text())["submodules"]
    print("+ initialize local source-archive index; no upstream history or remote is added")
    if dry_run:
        return
    for relative, expected in files.items():
        source = REPO_ROOT / relative
        if expected.startswith("symlink:"):
            matches = source.is_symlink() and "symlink:" + os.readlink(source) == expected
        else:
            matches = source.is_file() and _sha256_file(source) == expected
        if not matches:
            raise SystemExit(
                f"Source archive file differs from its manifest: {relative}. "
                "Initialize from an unmodified archive before making local edits."
            )
    # Publish the index only when complete, so an interrupted preparation is resumable.
    with tempfile.TemporaryDirectory(prefix=".astrolabe-index-", dir=REPO_ROOT) as stage:
        git_dir = Path(stage) / ".git"
        git = ["git", f"--git-dir={git_dir}", f"--work-tree={REPO_ROOT}"]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run(
            [*git, "add", "--force", "--", *files,
             "SOURCE_EXPORT.json", "SUBMODULE_PINS.json", "SOURCE_ARCHIVE_SCOPE.md"],
            cwd=REPO_ROOT, check=True,
        )
        entries = "".join(f"160000 {pin['commit']}\t{pin['path']}\0" for pin in pins)
        subprocess.run(
            [*git, "update-index", "-z", "--index-info"],
            input=entries, text=True, check=True,
        )
        git_dir.rename(REPO_ROOT / ".git")


def _validate_submodule_indexes(*, dry_run: bool, selected_paths=None) -> None:
    print("+ validate initialized submodule indexes")
    if dry_run:
        return
    if selected_paths == ():
        return
    pathspec = ("--", *selected_paths) if selected_paths is not None else ()
    status = subprocess.run(
        ["git", "submodule", "status", "--recursive", *pathspec],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if status.returncode != 0:
        details = status.stderr.decode("utf-8", errors="replace").strip()
        raise SystemExit(f"Could not inspect initialized submodules: {details}")
    for raw_line in status.stdout.decode("utf-8", errors="replace").splitlines():
        if not raw_line or raw_line[0] == "-":
            continue
        fields = raw_line.lstrip(" +-U").split()
        if len(fields) < 2:
            raise SystemExit(f"Could not parse git submodule status line: {raw_line}")
        rel_path = fields[1]
        staged = subprocess.run(
            ["git", "diff", "--cached", "--quiet", "--"],
            cwd=REPO_ROOT / rel_path,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if staged.returncode == 1:
            raise SystemExit(
                "Submodule index has staged changes and may be an incomplete checkout: "
                f"{rel_path}. Refusing to overwrite it; use a clean checkout/worktree."
            )
        if staged.returncode != 0:
            details = staged.stderr.decode("utf-8", errors="replace").strip()
            raise SystemExit(f"Could not validate submodule index {rel_path}: {details}")


def _apply_vendor_patches(
    *, dry_run: bool, selected_paths: Iterable[str] | None = None
) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "maintenance" / "apply_vendor_patches.py")]
    if selected_paths is not None:
        from apply_vendor_patches import VENDOR_PATCHES

        selected = set(selected_paths)
        groups = []
        for name, spec in VENDOR_PATCHES.items():
            rel_path = Path(spec["default_root"]).resolve().relative_to(REPO_ROOT).as_posix()
            if rel_path in selected:
                groups.append(name)
        if not groups:
            print("No selected submodules require repo-owned patches; skipped vendor patching.")
            return
        for name in groups:
            cmd.extend(("--only", name))
    _run(cmd, cwd=REPO_ROOT, dry_run=dry_run)


def _download_url(
    url: str,
    dst: Path,
    *,
    dry_run: bool,
    minimum_size: int = 1,
    expected_sha256: str | None = None,
    attempts: int | None = None,
) -> None:
    kwargs = {
        "dry_run": dry_run,
        "minimum_size": minimum_size,
        "expected_sha256": expected_sha256,
    }
    if dry_run:
        if attempts is not None:
            kwargs["attempts"] = attempts
        download_url(url, dst, **kwargs)
        return

    # ``attempts`` is a consecutive no-progress limit. Disconnects that retain
    # new bytes do not consume it; the wall-clock deadline remains absolute.
    max_no_progress = (
        attempts if attempts is not None else DOWNLOAD_MAX_NO_PROGRESS_ATTEMPTS
    )
    if max_no_progress < 1:
        raise ValueError("download attempts must be at least 1")
    started = time.monotonic()
    part = Path(str(dst) + ".part")
    retained_size = part.stat().st_size if part.is_file() else 0
    no_progress_attempts = 0
    last_error: RuntimeError | None = None

    while True:
        elapsed = time.monotonic() - started
        remaining = DOWNLOAD_PROGRESS_DEADLINE_SECONDS - elapsed
        if remaining <= 0:
            break
        try:
            download_url(
                url,
                dst,
                **kwargs,
                attempts=1,
                timeout_seconds=min(DOWNLOAD_REQUEST_TIMEOUT_SECONDS, remaining),
            )
            return
        except RuntimeError as exc:
            last_error = exc

        current_size = part.stat().st_size if part.is_file() else 0
        if current_size > retained_size:
            no_progress_attempts = 0
        else:
            no_progress_attempts += 1
        retained_size = current_size

        if no_progress_attempts >= max_no_progress:
            break
        if time.monotonic() - started >= DOWNLOAD_PROGRESS_DEADLINE_SECONDS:
            break
        if no_progress_attempts:
            remaining = DOWNLOAD_PROGRESS_DEADLINE_SECONDS - (
                time.monotonic() - started
            )
            if remaining > 0:
                time.sleep(min(2 ** (no_progress_attempts - 1), 30, remaining))

    if last_error is None:
        raise RuntimeError(
            f"Download deadline expired before transfer started: {url}; "
            f"deadline_seconds={DOWNLOAD_PROGRESS_DEADLINE_SECONDS}"
        )
    raise RuntimeError(
        f"Failed to download {url} within the bounded progress policy: "
        f"deadline_seconds={DOWNLOAD_PROGRESS_DEADLINE_SECONDS}, "
        f"no_progress_attempts={no_progress_attempts}/{max_no_progress}; "
        f"partial data remains at {part}: {last_error}"
    ) from last_error


def _extract_tar(
    tar_path: Path,
    dst_dir: Path,
    *,
    members: Iterable[str],
    dry_run: bool,
) -> None:
    print(f"+ extract {tar_path} -> {dst_dir}")
    if dry_run:
        return
    wanted = set(members)
    extracted: set[str] = set()
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            member_path = PurePosixPath(member.name)
            if (
                member_path.is_absolute()
                or member_path.name in {"", ".", ".."}
                or any(part in {"", ".", ".."} for part in member_path.parts)
            ):
                raise RuntimeError(f"Unsafe AF2 archive member path: {member.name!r}")
            if member.isdir():
                continue
            if str(member_path) != member.name:
                raise RuntimeError(
                    f"Non-canonical AF2 archive member path: {member.name!r}"
                )
            if not member.isfile():
                raise RuntimeError(
                    f"Unsafe non-regular AF2 archive member: {member.name!r}"
                )
            name = str(member_path)
            if name not in wanted:
                continue
            if name in extracted:
                raise RuntimeError(f"Duplicate AF2 archive member: {name}")
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read AF2 archive member: {name}")
            destination = dst_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, destination.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=8 * 1024 * 1024)
            extracted.add(name)
    missing = sorted(wanted - extracted)
    if missing:
        raise RuntimeError(
            "AF2 archive is missing required parameter files: " + ", ".join(missing)
        )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _valid_build_data_file(path: Path | None, *, minimum_size: int) -> bool:
    return path is not None and path.is_file() and path.stat().st_size >= minimum_size


def _cache_build_data_file(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and source.samefile(target):
        return target
    tmp = target.with_suffix(target.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copy2(source, tmp)
    os.replace(tmp, target)
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_pyrosetta_wheel(path: Path) -> Path:
    actual_size = path.stat().st_size
    if actual_size != PYROSETTA_WHEEL_SIZE:
        raise SystemExit(
            f"PyRosetta wheel size mismatch for {path}: {actual_size}; "
            f"expected {PYROSETTA_WHEEL_SIZE}"
        )
    actual = _sha256_file(path)
    if actual not in PYROSETTA_ALLOWED_SHA256:
        expected = ", ".join(sorted(PYROSETTA_ALLOWED_SHA256))
        raise SystemExit(
            f"PyRosetta wheel checksum mismatch for {path}: {actual}; expected one of {expected}"
        )
    return path


def _stage_pyrosetta_wheel_cache(
    *,
    root: Path,
    build_cache: Path,
    wheel: str | None,
    dry_run: bool,
) -> Path | None:
    target = build_cache / "wheels" / "pyrosetta" / PYROSETTA_WHEEL_NAME
    if dry_run:
        print(f"+ prepare PyRosetta wheel cache -> {target}")
        return target

    if target.is_file():
        try:
            return _validate_pyrosetta_wheel(target)
        except SystemExit:
            # The shared downloader will resume a truncated target or quarantine
            # a full-size checksum mismatch before retrying the exact URL.
            if wheel:
                invalid = target.with_name(f"{target.name}.invalid.{time.time_ns()}")
                os.replace(target, invalid)
                print(f"Retained invalid PyRosetta wheel at {invalid}; replacing")

    if wheel:
        source = _expand(wheel)
        if not source.is_file():
            raise SystemExit(f"PyRosetta wheel does not exist: {source}")
        _validate_pyrosetta_wheel(source)
        return _validate_pyrosetta_wheel(_cache_build_data_file(source, target))

    _download_url(
        PYROSETTA_URL,
        target,
        dry_run=False,
        minimum_size=PYROSETTA_WHEEL_SIZE,
        expected_sha256=PYROSETTA_UPSTREAM_SHA256,
        attempts=PYROSETTA_MAX_NO_PROGRESS_ATTEMPTS,
    )
    return _validate_pyrosetta_wheel(target)


def _rosetta_tools_manifest() -> tuple[tuple[str, int, str], ...]:
    rows = []
    for line_number, raw in enumerate(
        ROSETTA_TOOLS_MANIFEST.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line_number == 1:
            if raw != "sha256\tsize_bytes\tpath":
                raise SystemExit(f"Invalid Rosetta tools manifest header: {ROSETTA_TOOLS_MANIFEST}")
            continue
        checksum, size_text, rel_path = raw.split("\t")
        if len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
            raise SystemExit(
                f"Invalid Rosetta tools SHA256 on line {line_number}: {ROSETTA_TOOLS_MANIFEST}"
            )
        rows.append((checksum, int(size_text), rel_path))
    if not rows:
        raise SystemExit(f"Rosetta tools manifest is empty: {ROSETTA_TOOLS_MANIFEST}")
    return tuple(rows)


def _validate_rosetta_tools_archive(path: Path) -> Path:
    expected = {rel_path: (checksum, size) for checksum, size, rel_path in _rosetta_tools_manifest()}
    try:
        with tarfile.open(path, mode="r:gz") as archive:
            all_members = archive.getmembers()
            unsafe = [
                member.name
                for member in all_members
                if not member.isfile()
                or PurePosixPath(member.name).is_absolute()
                or any(part in {"", ".", ".."} for part in PurePosixPath(member.name).parts)
                or str(PurePosixPath(member.name)) != member.name
            ]
            if unsafe:
                raise SystemExit(
                    f"Rosetta tools archive contains unsafe/non-regular members: {unsafe}"
                )
            names = [member.name for member in all_members]
            if len(names) != len(set(names)):
                raise SystemExit(f"Rosetta tools archive contains duplicate members: {path}")
            members = {member.name: member for member in all_members}
            if set(members) != set(expected):
                raise SystemExit(
                    f"Rosetta tools archive has non-exact file set: {path}; "
                    f"missing={sorted(set(expected) - set(members))}, "
                    f"unexpected={sorted(set(members) - set(expected))}"
                )
            for rel_path, (expected_sha256, expected_size) in expected.items():
                member = members[rel_path]
                if member.size != expected_size:
                    raise SystemExit(
                        f"Rosetta tools archive size mismatch for {rel_path}: "
                        f"{member.size}; expected {expected_size}"
                    )
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise SystemExit(f"Could not read Rosetta tools archive member: {rel_path}")
                digest = hashlib.sha256()
                for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
                    digest.update(chunk)
                if digest.hexdigest() != expected_sha256:
                    raise SystemExit(
                        f"Rosetta tools archive SHA256 mismatch for {rel_path}: "
                        f"{digest.hexdigest()}; expected {expected_sha256}"
                    )
    except (OSError, tarfile.TarError) as exc:
        raise SystemExit(f"Invalid Rosetta tools archive {path}: {exc}") from exc
    return path


def _write_rosetta_tools_archive(checkout: Path, target: Path) -> None:
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as raw_handle:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as gz_handle:
                with tarfile.open(mode="w", fileobj=gz_handle) as archive:
                    for _checksum, expected_size, rel_path in _rosetta_tools_manifest():
                        source = checkout / rel_path
                        info = tarfile.TarInfo(rel_path)
                        info.size = expected_size
                        info.mode = 0o644
                        info.uid = info.gid = 0
                        info.uname = info.gname = "root"
                        info.mtime = 0
                        with source.open("rb") as source_handle:
                            archive.addfile(info, source_handle)
        _validate_rosetta_tools_archive(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _stage_rosetta_tools_cache(*, build_cache: Path, dry_run: bool) -> Path:
    target = build_cache / "sources" / "rosetta" / ROSETTA_TOOLS_ARCHIVE_NAME
    if target.is_file():
        try:
            return _validate_rosetta_tools_archive(target)
        except SystemExit:
            if dry_run:
                raise
            invalid = target.with_name(f"{target.name}.invalid.{time.time_ns()}")
            os.replace(target, invalid)
            print(f"Retained invalid Rosetta tools archive at {invalid}; rebuilding")
    checkout = target.parent / f"checkout-{ROSETTA_TOOLS_COMMIT}"
    if dry_run:
        print(
            f"+ sparse fetch {ROSETTA_TOOLS_REPO_URL}@{ROSETTA_TOOLS_COMMIT} "
            f"({len(_rosetta_tools_manifest())} files) -> {target}"
        )
        return target
    checkout.mkdir(parents=True, exist_ok=True)
    git_metadata = checkout / ".git"
    if git_metadata.exists() or git_metadata.is_symlink():
        probe = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--git-dir"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode != 0:
            invalid = checkout.with_name(f"{checkout.name}.invalid.{time.time_ns()}")
            os.replace(checkout, invalid)
            print(f"Retained invalid Rosetta sparse checkout at {invalid}; rebuilding")
            checkout.mkdir(parents=True)
            git_metadata = checkout / ".git"
    if not git_metadata.exists() and not git_metadata.is_symlink():
        _run(["git", "init", str(checkout)])
    remote = subprocess.run(
        ["git", "-C", str(checkout), "remote", "get-url", "origin"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if remote.returncode != 0:
        _run(["git", "-C", str(checkout), "remote", "add", "origin", ROSETTA_TOOLS_REPO_URL])
    elif remote.stdout.strip() != ROSETTA_TOOLS_REPO_URL:
        raise SystemExit(
            f"Rosetta sparse checkout origin mismatch: {remote.stdout.strip()}; "
            f"expected {ROSETTA_TOOLS_REPO_URL}"
        )
    _run(["git", "-C", str(checkout), "sparse-checkout", "init", "--no-cone"])
    sparse_paths = [rel_path for _checksum, _size, rel_path in _rosetta_tools_manifest()]
    _run(
        ["git", "-C", str(checkout), "sparse-checkout", "set", "--no-cone", *sparse_paths]
    )
    _run(
        [
            "git",
            "-C",
            str(checkout),
            "fetch",
            "--depth=1",
            "--filter=blob:none",
            "origin",
            ROSETTA_TOOLS_COMMIT,
        ]
    )
    _run(["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"])
    actual_commit = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_commit != ROSETTA_TOOLS_COMMIT:
        raise SystemExit(
            f"Rosetta sparse checkout revision mismatch: {actual_commit}; "
            f"expected {ROSETTA_TOOLS_COMMIT}"
        )
    for expected_sha256, expected_size, rel_path in _rosetta_tools_manifest():
        validate_file(
            checkout / rel_path,
            minimum_size=expected_size,
            expected_sha256=expected_sha256,
            use_adjacent_stamp=False,
        )
    _write_rosetta_tools_archive(checkout, target)
    return _validate_rosetta_tools_archive(target)


def _stage_ananas_archive_cache(*, build_cache: Path, dry_run: bool) -> Path:
    target = build_cache / "sources" / "ananas" / ANANAS_ARCHIVE_NAME
    _download_url(
        ANANAS_URL,
        target,
        dry_run=dry_run,
        minimum_size=ANANAS_ARCHIVE_SIZE,
        expected_sha256=ANANAS_ARCHIVE_SHA256,
    )
    return target


def _gold_af3_converters_dir(root: Path) -> Path | None:
    python = root / "envs" / "gh" / "bin" / "python"
    if not python.is_file():
        return None
    code = (
        "import alphafold3.constants.converters as c; "
        "print(next(iter(c.__path__)))"
    )
    try:
        output = subprocess.check_output(
            [str(python), "-c", code],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return _expand(output) if output else None


def _stage_af3_build_data_cache(
    *,
    root: Path,
    build_cache: Path,
    ccd_pickle: str | None,
    chemical_component_sets_pickle: str | None,
    components_cif: str | None,
    dry_run: bool,
) -> list[Path]:
    cache_dir = build_cache / "af3-build-data"
    if dry_run:
        print(f"+ prepare AF3 build-data cache -> {cache_dir}")
        return []

    converters_dir = _gold_af3_converters_dir(root)
    ccd_source = _expand(ccd_pickle) if ccd_pickle else None
    sets_source = (
        _expand(chemical_component_sets_pickle)
        if chemical_component_sets_pickle
        else None
    )
    if ccd_source is None and converters_dir is not None:
        ccd_source = converters_dir / "ccd.pickle"
    if sets_source is None and converters_dir is not None:
        sets_source = converters_dir / "chemical_component_sets.pickle"

    ccd_target = cache_dir / "ccd.pickle"
    sets_target = cache_dir / "chemical_component_sets.pickle"
    components_target = cache_dir / "components.cif"
    if not _valid_build_data_file(ccd_target, minimum_size=100_000_000):
        if _valid_build_data_file(ccd_source, minimum_size=100_000_000):
            _cache_build_data_file(ccd_source, ccd_target)
    if not _valid_build_data_file(sets_target, minimum_size=1_000):
        if _valid_build_data_file(sets_source, minimum_size=1_000):
            _cache_build_data_file(sets_source, sets_target)

    components_source = _expand(components_cif) if components_cif else None
    if components_source is None:
        candidates = sorted(
            (root / "envs" / "gh" / "lib").glob(
                "python*/site-packages/share/libcifpp/components.cif"
            )
        )
        components_source = candidates[0] if candidates else None
    if not _valid_build_data_file(components_target, minimum_size=100_000_000):
        if _valid_build_data_file(components_source, minimum_size=100_000_000):
            _cache_build_data_file(components_source, components_target)

    staged: list[Path] = []
    if _valid_build_data_file(ccd_target, minimum_size=100_000_000) and _valid_build_data_file(
        sets_target, minimum_size=1_000
    ):
        staged.extend((ccd_target, sets_target))
    if _valid_build_data_file(components_target, minimum_size=100_000_000):
        staged.append(components_target)
    return staged


def _bootstrap_micromamba(bin_dir: Path, *, dry_run: bool) -> str:
    bin_dir.mkdir(parents=True, exist_ok=True)
    micromamba = bin_dir / "micromamba"
    if micromamba.exists():
        return str(micromamba)
    tar_path = bin_dir / MICROMAMBA_ARCHIVE_NAME
    _download_url(
        MICROMAMBA_URL,
        tar_path,
        dry_run=dry_run,
        minimum_size=5_000_000,
        expected_sha256=MICROMAMBA_ARCHIVE_SHA256,
    )
    if dry_run:
        return str(micromamba)
    with tarfile.open(tar_path, "r:bz2") as archive:
        member = next((m for m in archive.getmembers() if m.name.endswith("/micromamba")), None)
        if member is None:
            raise SystemExit("micromamba archive did not contain a micromamba executable.")
        member.name = Path(member.name).name
        archive.extract(member, bin_dir)
    micromamba.chmod(0o755)
    return str(micromamba)


def _apptainer_env_lock_path(root: Path) -> Path:
    return root / ".locks" / f"{APPTAINER_BOOTSTRAP_ENV}.lock"


def _acquire_apptainer_env_lock(lock_handle, lock_path: Path) -> None:
    deadline = time.monotonic() + APPTAINER_ENV_LOCK_TIMEOUT_SECONDS
    announced = False
    while True:
        try:
            fcntl.flock(
                lock_handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
            return
        except BlockingIOError:
            if not announced:
                print(f"Waiting for managed Apptainer environment lock: {lock_path}")
                announced = True
            if time.monotonic() >= deadline:
                raise SystemExit(
                    "Timed out waiting for managed Apptainer environment lock after "
                    f"{APPTAINER_ENV_LOCK_TIMEOUT_SECONDS:g}s: {lock_path}"
                )
            time.sleep(0.2)


def _apptainer_tier_paths(
    env_root: Path,
    *,
    runtime: bool,
    build_tools: bool,
) -> tuple[Path, ...]:
    paths: list[Path] = []
    if runtime:
        paths.extend(
            (
                env_root / "bin" / "apptainer",
                env_root / "bin" / "squashfuse",
            )
        )
    if build_tools:
        paths.extend(
            (
                env_root / "bin" / "meson",
                env_root / "bin" / "ninja",
                env_root / "include" / "sys" / "capability.h",
                env_root / "sbin" / "setcap",
                env_root / "sbin" / "getcap",
            )
        )
    return tuple(paths)


def _resolved_conda_records(env_root: Path) -> list[dict[str, object]]:
    conda_meta = env_root / "conda-meta"
    if not conda_meta.is_dir():
        return []
    records: list[dict[str, object]] = []
    for record_path in sorted(conda_meta.glob("*.json")):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            records.append({})
            continue
        if not isinstance(payload, dict):
            records.append({})
            continue
        records.append(
            {
                key: payload.get(key)
                for key in (
                    "name",
                    "version",
                    "build",
                    "build_number",
                    "channel",
                    "subdir",
                    "sha256",
                    "md5",
                    "url",
                )
            }
        )
    return records


def _valid_package_digest(value: object, *, length: int) -> bool:
    if not isinstance(value, str) or len(value) != length:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _conda_forge_record(record: dict[str, object]) -> bool:
    channel = record.get("channel")
    url = record.get("url")
    if not isinstance(channel, str) or not isinstance(url, str):
        return False
    if channel != "conda-forge":
        return False
    parsed = urllib.parse.urlparse(url)
    namespace_by_host = {
        "conda.anaconda.org": "/conda-forge",
        "mirrors.tuna.tsinghua.edu.cn": "/anaconda/cloud/conda-forge",
        "mirrors.bfsu.edu.cn": "/anaconda/cloud/conda-forge",
        "mirrors.ustc.edu.cn": "/anaconda/cloud/conda-forge",
        "mirror.sjtu.edu.cn": "/anaconda/cloud/conda-forge",
        "mirrors.aliyun.com": "/anaconda/cloud/conda-forge",
        "repo.mamba.pm": "/conda-forge",
    }
    name = record.get("name")
    version = record.get("version")
    build = record.get("build")
    subdir = record.get("subdir")
    if not all(isinstance(value, str) and value for value in (name, version, build, subdir)):
        return False
    package_stem = f"{name}-{version}-{build}"
    package_name = Path(parsed.path).name
    try:
        port = parsed.port
    except ValueError:
        return False
    expected_namespace = namespace_by_host.get(parsed.hostname or "")
    return bool(
        parsed.scheme == "https"
        and expected_namespace is not None
        and parsed.username is None
        and parsed.password is None
        and port in (None, 443)
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
        and parsed.path == f"{expected_namespace}/{subdir}/{package_name}"
        and package_name in {f"{package_stem}.conda", f"{package_stem}.tar.bz2"}
    )


def _conda_records_trusted(records: list[dict[str, object]]) -> bool:
    if not records:
        return False
    for record in records:
        if not all(
            isinstance(record.get(key), str) and bool(record.get(key))
            for key in ("name", "version", "build", "subdir")
        ):
            return False
        if type(record.get("build_number")) is not int:
            return False
        if not _conda_forge_record(record):
            return False
        if not (
            _valid_package_digest(record.get("sha256"), length=64)
            or _valid_package_digest(record.get("md5"), length=32)
        ):
            return False
    return True


def _records_sha256(records: list[dict[str, object]]) -> str:
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _direct_conda_records(
    records: list[dict[str, object]], package_specs: tuple[str, ...]
) -> list[dict[str, object]] | None:
    by_name: dict[str, list[dict[str, object]]] = {}
    for record in records:
        by_name.setdefault(str(record.get("name")), []).append(record)
    direct: list[dict[str, object]] = []
    for spec in package_specs:
        name, separator, version = spec.partition("=")
        matches = by_name.get(name, [])
        if not separator or len(matches) != 1 or matches[0].get("version") != version:
            return None
        direct.append(matches[0])
    return direct


def _requested_apptainer_specs_sha256() -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "runtime": APPTAINER_RUNTIME_PACKAGES,
                "build_tools": APPTAINER_BUILD_PACKAGES,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _apptainer_tier_marker_matches(
    env_root: Path,
    *,
    package_specs: tuple[str, ...],
    records: list[dict[str, object]],
) -> bool:
    marker_path = env_root / ".gh-bootstrap-tiers.json"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(marker, dict):
        return False
    if package_specs == APPTAINER_RUNTIME_PACKAGES:
        required_tiers = (("runtime", APPTAINER_RUNTIME_PACKAGES),)
    elif package_specs == APPTAINER_BUILD_PACKAGES:
        required_tiers = (("build_tools", APPTAINER_BUILD_PACKAGES),)
    elif package_specs == APPTAINER_RUNTIME_PACKAGES + APPTAINER_BUILD_PACKAGES:
        required_tiers = (
            ("runtime", APPTAINER_RUNTIME_PACKAGES),
            ("build_tools", APPTAINER_BUILD_PACKAGES),
        )
    else:
        return False
    if not (
        marker.get("schema_version") == APPTAINER_TIER_MARKER_SCHEMA_VERSION
        and marker.get("channel") == "conda-forge"
        and marker.get("override_channels") is True
        and marker.get("requested_specs_sha256") == _requested_apptainer_specs_sha256()
        and marker.get("resolved_records") == records
        and marker.get("resolved_records_sha256") == _records_sha256(records)
    ):
        return False
    micromamba = marker.get("micromamba")
    if not isinstance(micromamba, dict):
        return False
    micromamba_path_raw = micromamba.get("path")
    micromamba_sha256 = micromamba.get("sha256")
    if not (
        isinstance(micromamba_path_raw, str)
        and _valid_package_digest(micromamba_sha256, length=64)
    ):
        return False
    micromamba_path = Path(micromamba_path_raw)
    if not micromamba_path.is_file() or not os.access(micromamba_path, os.X_OK):
        return False
    try:
        if _sha256_file(micromamba_path) != micromamba_sha256:
            return False
    except OSError:
        return False
    for tier_name, tier_specs in required_tiers:
        tier = marker.get(tier_name)
        direct = _direct_conda_records(records, tier_specs)
        if not (
            direct is not None
            and isinstance(tier, dict)
            and tier.get("package_specs") == list(tier_specs)
            and tier.get("resolved_direct_records") == direct
            and tier.get("ready") is True
        ):
            return False
    return True


def _apptainer_tier_ready(
    env_root: Path,
    *,
    package_specs: tuple[str, ...],
    required_paths: tuple[Path, ...],
    require_marker: bool = True,
) -> bool:
    if not all(path.exists() for path in required_paths):
        return False
    records = _resolved_conda_records(env_root)
    if not _conda_records_trusted(records):
        return False
    if _direct_conda_records(records, package_specs) is None:
        return False
    return not require_marker or _apptainer_tier_marker_matches(
        env_root,
        package_specs=package_specs,
        records=records,
    )


def _apptainer_install_specs(
    env_root: Path,
    *,
    runtime: bool,
    build_tools: bool,
) -> tuple[str, ...]:
    keep_runtime = runtime or _apptainer_tier_ready(
        env_root,
        package_specs=APPTAINER_RUNTIME_PACKAGES,
        required_paths=_apptainer_tier_paths(
            env_root,
            runtime=True,
            build_tools=False,
        ),
    )
    keep_build_tools = build_tools or _apptainer_tier_ready(
        env_root,
        package_specs=APPTAINER_BUILD_PACKAGES,
        required_paths=_apptainer_tier_paths(
            env_root,
            runtime=False,
            build_tools=True,
        ),
    )
    return (
        (APPTAINER_RUNTIME_PACKAGES if keep_runtime else ())
        + (APPTAINER_BUILD_PACKAGES if keep_build_tools else ())
    )


def _prepare_apptainer_env_action(env_root: Path, *, dry_run: bool) -> str:
    if (
        (env_root / "conda-meta" / "history").is_file()
        and _conda_records_trusted(_resolved_conda_records(env_root))
    ):
        return "install"
    if not env_root.exists():
        return "create"
    if dry_run:
        return "create"
    incomplete = env_root.with_name(
        f"{env_root.name}.incomplete.{int(time.time())}.{os.getpid()}"
    )
    os.replace(env_root, incomplete)
    print(f"Quarantined incomplete managed environment: {env_root} -> {incomplete}")
    return "create"


def _remove_incomplete_apptainer_envs(root: Path) -> None:
    envs_root = root / "envs"
    if not envs_root.is_dir():
        return
    for path in sorted(envs_root.glob(f"{APPTAINER_BOOTSTRAP_ENV}.incomplete.*")):
        if path.is_symlink():
            path.unlink()
        else:
            shutil.rmtree(path)
        print(f"Removed superseded incomplete managed environment: {path}")


def _write_apptainer_tier_marker(env_root: Path, *, micromamba: str) -> None:
    records = _resolved_conda_records(env_root)
    runtime_paths = _apptainer_tier_paths(
        env_root,
        runtime=True,
        build_tools=False,
    )
    build_paths = _apptainer_tier_paths(
        env_root,
        runtime=False,
        build_tools=True,
    )
    payload = {
        "schema_version": APPTAINER_TIER_MARKER_SCHEMA_VERSION,
        "channel": "conda-forge",
        "override_channels": True,
        "runtime": {
            "package_specs": list(APPTAINER_RUNTIME_PACKAGES),
            "resolved_direct_records": (
                _direct_conda_records(records, APPTAINER_RUNTIME_PACKAGES) or []
            ),
            "ready": _apptainer_tier_ready(
                env_root,
                package_specs=APPTAINER_RUNTIME_PACKAGES,
                required_paths=runtime_paths,
                require_marker=False,
            ),
        },
        "build_tools": {
            "package_specs": list(APPTAINER_BUILD_PACKAGES),
            "resolved_direct_records": (
                _direct_conda_records(records, APPTAINER_BUILD_PACKAGES) or []
            ),
            "ready": _apptainer_tier_ready(
                env_root,
                package_specs=APPTAINER_BUILD_PACKAGES,
                required_paths=build_paths,
                require_marker=False,
            ),
        },
        "resolved_records": records,
        "resolved_records_sha256": _records_sha256(records),
        "requested_specs_sha256": _requested_apptainer_specs_sha256(),
        "micromamba": {
            "path": str(Path(micromamba).resolve()),
            "sha256": _sha256_file(Path(micromamba)) if Path(micromamba).is_file() else None,
        },
        "cache_policy": (
            "Package archives are retained after failed bootstrap attempts and cleaned only "
            "after a successful bootstrap. A later tier upgrade may require network access."
        ),
    }
    _write_json(env_root / ".gh-bootstrap-tiers.json", payload)


def _ensure_apptainer_tiers(
    root: Path,
    *,
    dry_run: bool,
    runtime: bool,
    build_tools: bool,
) -> Path:
    env_root = root / "envs" / APPTAINER_BOOTSTRAP_ENV
    requested_specs = (
        (APPTAINER_RUNTIME_PACKAGES if runtime else ())
        + (APPTAINER_BUILD_PACKAGES if build_tools else ())
    )
    required_paths = _apptainer_tier_paths(
        env_root,
        runtime=runtime,
        build_tools=build_tools,
    )
    if _apptainer_tier_ready(
        env_root,
        package_specs=requested_specs,
        required_paths=required_paths,
    ):
        return env_root
    if dry_run:
        micromamba = shutil.which("micromamba") or _bootstrap_micromamba(
            root / ".bin",
            dry_run=True,
        )
        install_specs = _apptainer_install_specs(
            env_root,
            runtime=runtime,
            build_tools=build_tools,
        )
        if not _apptainer_tier_ready(
            env_root,
            package_specs=requested_specs,
            required_paths=required_paths,
        ):
            action = _prepare_apptainer_env_action(env_root, dry_run=True)
            _run(
                [
                    micromamba,
                    action,
                    "-y",
                    "-n",
                    APPTAINER_BOOTSTRAP_ENV,
                    "--root-prefix",
                    str(root),
                    "--override-channels",
                    "-c",
                    "conda-forge",
                    *install_specs,
                ],
                dry_run=True,
            )
        return env_root

    lock_path = _apptainer_env_lock_path(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_handle:
        _acquire_apptainer_env_lock(lock_handle, lock_path)
        try:
            micromamba = shutil.which("micromamba") or _bootstrap_micromamba(
                root / ".bin",
                dry_run=False,
            )
            install_specs = _apptainer_install_specs(
                env_root,
                runtime=runtime,
                build_tools=build_tools,
            )
            if not _apptainer_tier_ready(
                env_root,
                package_specs=requested_specs,
                required_paths=required_paths,
            ):
                action = _prepare_apptainer_env_action(env_root, dry_run=False)
                _run(
                    [
                        micromamba,
                        action,
                        "-y",
                        "-n",
                        APPTAINER_BOOTSTRAP_ENV,
                        "--root-prefix",
                        str(root),
                        "--override-channels",
                        "-c",
                        "conda-forge",
                        *install_specs,
                    ]
                )
            if not _apptainer_tier_ready(
                env_root,
                package_specs=requested_specs,
                required_paths=required_paths,
                require_marker=False,
            ):
                missing = [str(path) for path in required_paths if not path.exists()]
                raise SystemExit(
                    "Managed Apptainer environment is incomplete after micromamba: "
                    + ", ".join(missing or requested_specs)
                )
            _write_apptainer_tier_marker(env_root, micromamba=micromamba)
            if not _apptainer_tier_ready(
                env_root,
                package_specs=requested_specs,
                required_paths=required_paths,
            ):
                raise SystemExit(
                    "Managed Apptainer environment provenance marker does not match "
                    "the resolved package records."
                )
            _remove_incomplete_apptainer_envs(root)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return env_root


def _ensure_apptainer_via_micromamba(
    root: Path,
    *,
    dry_run: bool,
    build_tools: bool,
) -> str:
    env_root = _ensure_apptainer_tiers(
        root,
        dry_run=dry_run,
        runtime=True,
        build_tools=build_tools,
    )
    apptainer = env_root / "bin" / "apptainer"
    if dry_run:
        return str(apptainer)
    _run([str(apptainer), "--version"], dry_run=False)
    return str(apptainer)


def _fakeroot_capability_tool(
    name: str, *, root: Path, dry_run: bool
) -> str:
    env_root = root / "envs" / APPTAINER_BOOTSTRAP_ENV
    candidates = (
        env_root / "sbin" / name,
        env_root / "bin" / name,
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    system = shutil.which(name)
    if system:
        return system
    if dry_run:
        return str(candidates[0])
    raise SystemExit(
        f"fakeroot validation requires {name}; install libcap or bootstrap the build tier."
    )


def _validate_fakeroot(fakeroot: str, *, root: Path, dry_run: bool) -> str:
    setcap = _fakeroot_capability_tool("setcap", root=root, dry_run=dry_run)
    getcap = _fakeroot_capability_tool("getcap", root=root, dry_run=dry_run)
    _run([fakeroot, "--version"], dry_run=dry_run)
    _run(
        [
            fakeroot,
            "--",
            "sh",
            "-ec",
            (
                'work="$(mktemp -d \"${TMPDIR:-/tmp}/gh-fakeroot.XXXXXX\")"; '
                "trap 'rm -rf \"$work\"' EXIT HUP INT TERM; "
                'file="$work/file"; : >"$file"; chown 1234:2345 "$file"; '
                'test "$(stat -c %u:%g "$file")" = "1234:2345"; '
                '"$1" cap_chown=ep "$file"; '
                '"$2" "$file" | grep -Fq "cap_chown=ep"'
            ),
            "gh-fakeroot-smoke",
            setcap,
            getcap,
        ],
        dry_run=dry_run,
    )
    return fakeroot


def _ensure_fakeroot(root: Path, *, dry_run: bool) -> str:
    system_fakeroot = shutil.which("fakeroot")
    if system_fakeroot:
        return _validate_fakeroot(system_fakeroot, root=root, dry_run=dry_run)

    prefix = root / "tools" / "fakeroot"
    fakeroot = prefix / "bin" / "fakeroot"
    if fakeroot.exists():
        return _validate_fakeroot(str(fakeroot), root=root, dry_run=dry_run)

    source = REPO_ROOT / "vendor" / "fakeroot"
    _require_path(source / "meson.build", label="vendored fakeroot source")
    engine_env = _ensure_apptainer_tiers(
        root,
        dry_run=dry_run,
        runtime=False,
        build_tools=True,
    )
    meson = engine_env / "bin" / "meson"
    if not dry_run:
        _require_path(meson, label="Meson for fakeroot build", executable=True)
        _require_path(
            engine_env / "include" / "sys" / "capability.h",
            label="libcap headers for fakeroot build",
        )

    build_dir = root / "cache" / "fakeroot-build"
    if build_dir.exists() and not dry_run:
        shutil.rmtree(build_dir)
    build_env = [
        "env",
        f"CPATH={engine_env / 'include'}",
        f"LIBRARY_PATH={engine_env / 'lib'}",
        f"PKG_CONFIG_PATH={engine_env / 'lib' / 'pkgconfig'}",
    ]
    _run(
        build_env
        + [
            str(meson),
            "setup",
            "--prefix",
            str(prefix),
            "--buildtype",
            "release",
            str(build_dir),
            str(source),
        ],
        dry_run=dry_run,
    )
    _run(
        build_env
        + [str(meson), "compile", "-C", str(build_dir), "-j", "4"],
        dry_run=dry_run,
    )
    _run([str(meson), "install", "-C", str(build_dir)], dry_run=dry_run)
    if not dry_run:
        _require_path(fakeroot, label="built fakeroot executable", executable=True)
    return _validate_fakeroot(str(fakeroot), root=root, dry_run=dry_run)


def _bootstrapped_apptainer_path(root: Path) -> Path:
    return (root / "envs" / APPTAINER_BOOTSTRAP_ENV / "bin" / "apptainer").resolve()


def _is_bootstrapped_apptainer(apptainer_bin: str, root: Path) -> bool:
    try:
        apptainer_path = Path(apptainer_bin).resolve()
    except OSError:
        return False
    return apptainer_path == _bootstrapped_apptainer_path(root)


def _missing_uidmap_helpers() -> tuple[str, ...]:
    return tuple(name for name in ("newuidmap", "newgidmap") if shutil.which(name) is None)


def _check_apptainer_site_support(
    *,
    apptainer_bin: str,
    root: Path,
    dry_run: bool,
    requires_uidmap: bool,
) -> None:
    if (
        dry_run
        or not requires_uidmap
        or not _is_bootstrapped_apptainer(apptainer_bin, root)
    ):
        return
    missing = _missing_uidmap_helpers()
    if not missing:
        return
    missing_text = ", ".join(missing)
    raise SystemExit(
        "Bootstrapped Apptainer is installed but this site is missing the uidmap "
        f"helpers required by unprivileged Apptainer: {missing_text}.\n"
        f"Bootstrapped engine: {apptainer_bin}\n"
        "Ask the site admin to install uidmap helpers, or provide a working system "
        "Apptainer/Singularity with --apptainer-bin.\n"
        "If remote builds are configured, rerun with --remote. If a SIF already "
        "exists, rerun with --skip-build --sif <path> and a working engine to "
        "generate and validate the runner."
    )


def _detect_apptainer(
    explicit: str | None,
    *,
    dry_run: bool = False,
    root: Path | None = None,
    bootstrap: str = "auto",
    build_tools: bool = False,
) -> str:
    if explicit:
        if not dry_run:
            _require_path(Path(explicit), label="explicit Apptainer/Singularity", executable=True)
            _run([explicit, "--version"], dry_run=False)
        return explicit
    if bootstrap != "always":
        for name in ("apptainer", "singularity"):
            found = shutil.which(name)
            if found:
                if not dry_run:
                    _run([found, "--version"], dry_run=False)
                return found
    if dry_run:
        if bootstrap == "always" and root is not None:
            return str(_bootstrapped_apptainer_path(root))
        return "apptainer"
    if bootstrap in {"auto", "always"}:
        if root is None:
            raise SystemExit("Internal error: root is required for automatic Apptainer bootstrap.")
        return _ensure_apptainer_via_micromamba(
            root,
            dry_run=dry_run,
            build_tools=build_tools,
        )
    raise SystemExit(
        "Could not find `apptainer` or `singularity` in PATH. "
        "Install one, pass --apptainer-bin, or allow the default "
        "micromamba bootstrap with --bootstrap-apptainer auto/always."
    )


def _apptainer_command(apptainer_bin: str, *args: str) -> list[str]:
    engine_bin = str(Path(apptainer_bin).resolve().parent)
    inherited_path = os.environ.get("PATH", "")
    command_path = engine_bin + (os.pathsep + inherited_path if inherited_path else "")
    return ["env", f"PATH={command_path}", apptainer_bin, *args]


def _container_inspect_command(
    args: argparse.Namespace,
    *,
    apptainer_bin: str,
    sif: Path,
) -> list[str]:
    if args.runner_backend == "apptainer":
        return _apptainer_command(apptainer_bin, "inspect", str(sif))
    if args.runner_backend == "docker-apptainer":
        if not args.docker_bin_resolved:
            raise SystemExit("Docker/Apptainer inspect requires a resolved Docker executable.")
        return [
            args.docker_bin_resolved,
            "run",
            "--rm",
            "--privileged",
            "-v",
            f"{sif}:/image.sif:ro",
            args.runner_docker_image,
            "apptainer",
            "inspect",
            "/image.sif",
        ]
    raise SystemExit(f"Unknown runner backend: {args.runner_backend}")


def _detect_docker(explicit: str | None) -> str:
    if explicit:
        return str(_expand(explicit))
    found = shutil.which("docker")
    if found:
        return found
    raise SystemExit(
        "Could not find `docker` in PATH. Install Docker, pass --docker-bin, "
        "or use --container-builder apptainer."
    )


def _normalize_af2_data_dir(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = _expand(raw)
    if path.name == "params" and (path / AF2_SENTINEL).exists():
        return path.parent
    if (path / "params" / AF2_SENTINEL).exists():
        return path
    # Keep the parent convention even before download/existence checks, because
    # AF2 loads data_dir/params/params_*.npz.
    if path.name == "params":
        return path.parent
    return path


def _resource_bind(host_path: Path, container_path: str) -> str:
    return f"{host_path}:{container_path}"


def _append_bind(binds: list[str], host_path: Path, container_path: str) -> None:
    bind = _resource_bind(host_path, container_path)
    if bind not in binds:
        binds.append(bind)


def _check_command_inputs(dependencies: dict, *, dry_run: bool) -> None:
    for item in dependencies["manual"]:
        print(f"Site dependency: {item}")
    for key, command in dependencies["required_commands"].items():
        if not dry_run and (not command or shutil.which(command) is None):
            raise SystemExit(f"{key} requires an executable available to the calling Astrolabe: {command}")
    for key, value in dependencies["required_paths"].items():
        if not dry_run and (not value or not Path(value).exists()):
            raise SystemExit(f"{key} requires an existing site path: {value}")


def _bind_command_inputs(dependencies: dict, binds: list[str], extra_binds: list[str]) -> None:
    values = {**dependencies["required_paths"], **dependencies["required_commands"]}
    destinations = [
        Path(spec.split(":")[1]) for spec in (*binds, *extra_binds) if ":" in spec
    ]
    for key, value in values.items():
        if not value or "${" in value or not Path(value).is_absolute():
            continue
        path = Path(value)
        if not path.exists() or any(path.is_relative_to(target) for target in destinations):
            continue
        if path.is_relative_to("/usr") or path.is_relative_to("/bin"):
            continue
        prefix = path.parent.parent
        if (
            path.parent.name == "bin" and (key.endswith(".python_bin") or key.endswith(".python"))
            and ((prefix / "pyvenv.cfg").is_file() or (prefix / "conda-meta").is_dir())
        ):
            path = prefix
        _append_bind(binds, path, f"{path}:ro")
        destinations.append(path)


def _site_backend_resource(asset):
    path = asset["path"]
    return (
        "${" not in path and path != "???" and "${" not in asset["literal"]
        and Path(path).is_absolute()
    )


def _hole_install_selection(selection, command_deps, provided_env):
    direct = (selection or {}).get("required_hole_assets", ())
    command_paths = (command_deps or {}).get("required_paths", {})
    standalone = "channel-screen.hole_radius_file" in command_paths
    wants_default_binary = any(
        item["assets"]["hole_executable"]["source"] == "PATH" for item in direct
    ) or (standalone and command_deps["required_commands"]["channel-screen.hole_executable"] == "hole")
    radius = provided_env.get("GH_HOLE_RADIUS_FILE") or os.environ.get("GH_HOLE_RADIUS_FILE")
    binary = shutil.which("hole")
    explicit = any(
        item["assets"]["hole_executable"]["source"] != "PATH"
        or item["assets"]["hole_radius_file"]["source"] != "GH_HOLE_RADIUS_FILE"
        for item in direct
    ) or (standalone and (
        not wants_default_binary or command_paths["channel-screen.hole_radius_file"] != "${oc.env:GH_HOLE_RADIUS_FILE}"
    ))
    bound_scans_only = selection is not None and not direct and not standalone
    use_site = bool(radius or binary or explicit or bound_scans_only)
    return use_site, binary if wants_default_binary else None, radius


def _prepare_turboab_databases(
    root: Path, databases: dict, *, clone_root: str | None, dry_run: bool,
) -> tuple[list[str], dict[str, str], list[Path]]:
    from astrolabe.evaluators.af3_turboab_assets import (
        DATABASE_ENV, PROTEIN_DATABASES, SUBSETS, TURBOAB_FASTAS, install_database, managed_database,
    )
    from astrolabe.evaluators.af3_turboab import resolve_databases
    from astrolabe.pre_eval_hooks.af3_antibody_msa_cache import _resolve_af3_turboab_db_dir

    published = managed_database(_expand(clone_root) if clone_root else root / "repos")
    env_override = os.environ.get(DATABASE_ENV)
    binds = []
    files = []
    destinations = []
    fallback = None
    requirements = databases.values() if databases else ({"path": None, "subsets": SUBSETS},)
    for requirement in requirements:
        configured = requirement["path"]
        supplied = env_override if configured is None else configured
        if supplied is not None:
            if not isinstance(supplied, str) or not supplied.strip() or "${" in supplied or supplied == "???":
                raise ValueError(f"Invalid AF3-TurboAb database directory: {supplied!r}")
            target = Path(os.path.expandvars(os.path.expanduser(supplied))).absolute()
            host = target.resolve()
        else:
            host = published
            target = Path("/databases/af3-turboab")
        if not dry_run:
            if supplied is None or (host == published and not host.exists()):
                install_database(host)
            if requirement.get("external_pipeline"):
                subset = requirement["subsets"][0]
                subset_dirs = (_resolve_af3_turboab_db_dir(host, subset=subset),)
                names = TURBOAB_FASTAS
            else:
                subset_dirs = resolve_databases(host, requirement["subsets"]).values()
                names = PROTEIN_DATABASES.values()
            files.extend(directory / name for directory in subset_dirs for name in names)
        _append_bind(binds, host, f"{target}:ro")
        destinations.append(str(target))
        if configured is None:
            fallback = str(target)
    if fallback is None and len(set(destinations)) == 1:
        fallback = destinations[0]
    defaults = {DATABASE_ENV: fallback} if fallback else {}
    return binds, defaults, list(dict.fromkeys(files))


def _normalize_opendde_paths(records: dict, *, path_field: str) -> None:
    # The run configuration can have its own working directory. Keep the
    # configured spelling of symlinks, which is where the runner will look.
    for key, requirement in records.items():
        for field in (path_field, "opendde_root"):
            value = requirement[field]
            if value is None or (field == "opendde_root" and value == "${weight_path.opendde}"):
                continue
            if not isinstance(value, str) or "${" in value or value.strip() == "???":
                raise ValueError(f"Invalid OpenDDE {field} for {key}: {value!r}")
            value = value.strip()
            requirement[field] = (
                os.path.abspath(os.path.expandvars(os.path.expanduser(value)))
                if value.lower() not in {"", "none", "null"} else None
            )


def _extra_bind_paths(extra_binds: Iterable[str]) -> list[tuple[Path, Path]]:
    supplied_binds = []
    for bind in extra_binds:
        source, _, destination = bind.partition(":")
        supplied_binds.append((Path(source), Path(destination.split(":", 1)[0] or source)))
    # For nested binds, the most specific container path supplies the file.
    return sorted(supplied_binds, key=lambda pair: len(pair[1].parts))


def _host_path_for_bind(
    target: Path, default_host: Path, extra_binds: list[tuple[Path, Path]],
    *, preserve_symlinks: bool = False,
) -> tuple[Path, bool]:
    for source, destination in reversed(extra_binds):
        if target.is_relative_to(destination):
            host = source / target.relative_to(destination)
            return (host.absolute() if preserve_symlinks else host.resolve()), True
    return (default_host if preserve_symlinks else default_host.resolve()), False


def _resolve_opendde_databases(
    databases: dict, site_root: Path, *, extra_binds: list[tuple[Path, Path]],
) -> None:
    for requirement in databases.values():
        configured = requirement["path"]
        root = requirement["opendde_root"]
        if configured is not None:
            host = target = Path(configured)
        elif root in (None, "${weight_path.opendde}"):
            host = site_root / requirement["relative_path"]
            target = Path("/models/opendde") / requirement["relative_path"]
        else:
            host = target = Path(root) / requirement["relative_path"]
        host, already_bound = _host_path_for_bind(target, host, extra_binds)
        if already_bound:
            requirement["supplied_bind"] = True
        requirement["host_path"] = str(host)
        requirement["container_path"] = str(target)
        requirement["asset_policy"] = "site"


def _prepare_opendde_database_binds(databases: dict, *, dry_run: bool) -> list[str]:
    consumers_by_path: dict[Path, list[str]] = {}
    binds: list[str] = []
    for key, requirement in databases.items():
        host = Path(requirement["host_path"])
        consumers_by_path.setdefault(host, []).append(key)
        if not requirement.get("supplied_bind"):
            _append_bind(binds, host, f"{requirement['container_path']}:ro")
    if dry_run:
        for bind in binds:
            print(f"+ bind OpenDDE site database {bind}")
    else:
        _require_opendde_site_files(consumers_by_path, label="site FASTA files")
    return binds


def _require_opendde_site_files(consumers_by_path: dict[Path, list[str]], *, label: str) -> None:
    missing = [
        f"{path} ({', '.join(consumers)})"
        for path, consumers in consumers_by_path.items()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise SystemExit(f"OpenDDE requires the following {label} before setup: " + ", ".join(missing))


def _managed_opendde_assets(models: dict) -> tuple[str, ...]:
    if not models:
        return OPENDDE_ASSET_REL_PATHS  # Explicit software profiles install the released bundle.
    site_models = [
        model for model in models.values()
        if model["opendde_root"] in (None, "${weight_path.opendde}")
    ]
    if not site_models:
        return ()
    if all(model["checkpoint"] is not None for model in site_models):
        return tuple(rel_path for rel_path in OPENDDE_ASSET_REL_PATHS if rel_path != OPENDDE_DEFAULT_CHECKPOINT)
    return OPENDDE_ASSET_REL_PATHS


def _prepare_opendde_model_binds(
    models: dict, databases: dict, *, extra_binds: list[tuple[Path, Path]], dry_run: bool,
) -> tuple[list[str], list[Path]]:
    consumers_by_path: dict[Path, list[str]] = {}
    binds: list[str] = []
    for alias, model in models.items():
        root = model["opendde_root"]
        checkpoint = model["checkpoint"]
        if root not in (None, "${weight_path.opendde}"):
            container_root = Path(root)
            host_root, already_bound = _host_path_for_bind(container_root, container_root, extra_binds)
            if not already_bound:
                _append_bind(binds, host_root, root)
            common_files = OPENDDE_CHEMISTRY_FILES
            if f"{alias}.seqres_database_path" in databases:
                common_files = tuple(path for path in OPENDDE_ASSET_REL_PATHS if path.startswith("common/"))
            for rel_path in common_files:
                target = container_root / rel_path
                host, _ = _host_path_for_bind(target, target, extra_binds)
                consumers_by_path.setdefault(host, []).append(alias)
            if checkpoint is None:
                target = container_root / OPENDDE_DEFAULT_CHECKPOINT
                host, _ = _host_path_for_bind(target, target, extra_binds)
                consumers_by_path.setdefault(host, []).append(alias)
        if checkpoint is not None:
            target = Path(checkpoint)
            host, already_bound = _host_path_for_bind(target, target, extra_binds)
            if not already_bound:
                _append_bind(binds, host, f"{checkpoint}:ro")
            consumers_by_path.setdefault(host, []).append(alias)
    if dry_run:
        for bind in binds:
            print(f"+ bind OpenDDE site model asset {bind}")
    else:
        _require_opendde_site_files(consumers_by_path, label="site model assets")
    return binds, list(consumers_by_path)


def _require_path(
    host_path: Path | None,
    *,
    label: str,
    executable: bool = False,
) -> Path:
    if host_path is None:
        raise SystemExit(f"Missing required resource path: {label}")
    if not host_path.exists():
        raise SystemExit(f"Required resource path does not exist for {label}: {host_path}")
    if executable and (not host_path.is_file() or not os.access(host_path, os.X_OK)):
        raise SystemExit(f"Required executable is not executable for {label}: {host_path}")
    return host_path


def _fpocket_host_binary(command: str, *, label: str) -> Path:
    from astrolabe.config.predocker_config import fpocket_command

    command = fpocket_command({"fpocket_path": command})
    resolved = shutil.which(command)
    if resolved is None and not Path(command).is_absolute():
        raise SystemExit(f"Required executable is not on PATH for {label}: {command}")
    return _require_path(_expand(resolved or command), label=label, executable=True)


def _prepend_container_path(env_defaults: dict[str, str], path: str) -> None:
    paths = env_defaults.get("PREPEND_PATH", "").split(os.pathsep)
    env_defaults["PREPEND_PATH"] = os.pathsep.join(dict.fromkeys((path, *(item for item in paths if item))))


def _append_bind_and_env(
    *,
    binds: list[str],
    env_defaults: dict[str, str],
    host_path: Path | None,
    container_path: str,
    env_key: str,
    required: bool,
    label: str,
    dry_run: bool = False,
) -> None:
    if host_path is None:
        if required:
            raise SystemExit(f"Missing required resource path: {label}")
        return
    if required and not dry_run:
        _require_path(host_path, label=label)
    _append_bind(binds, host_path, container_path)
    env_defaults[env_key] = container_path


def _append_file_bind_and_env(
    *,
    binds: list[str],
    env_defaults: dict[str, str],
    host_path: Path | None,
    container_path: str,
    env_key: str,
    required: bool,
    label: str,
    executable: bool = False,
) -> None:
    if host_path is None:
        if required:
            raise SystemExit(f"Missing required resource path: {label}")
        return
    if required:
        _require_path(host_path, label=label, executable=executable)
    elif not host_path.exists():
        return
    _append_bind(binds, host_path, container_path)
    env_defaults[env_key] = container_path


def _append_python_env_bind_and_env(
    *,
    binds: list[str],
    env_defaults: dict[str, str],
    host_python: Path | None,
    container_prefix: str,
    env_key: str,
    required: bool,
    label: str,
    dry_run: bool = False,
) -> None:
    if host_python is None:
        if required:
            raise SystemExit(f"Missing required Python executable path: {label}")
        return
    if required and not dry_run:
        _require_path(host_python, label=label, executable=True)
    elif not required and not host_python.exists():
        return
    env_prefix = host_python.parent.parent
    _append_bind(binds, env_prefix, container_prefix)
    env_defaults[env_key] = f"{container_prefix}/bin/{host_python.name}"
    resolved_python = host_python.resolve()
    try:
        resolved_python.relative_to(env_prefix)
    except ValueError:
        # Preserve uv/venv absolute Python symlinks and script shebangs.
        _append_bind(binds, env_prefix, str(env_prefix))
        base_prefix = resolved_python.parent.parent
        _append_bind(binds, base_prefix, str(base_prefix))


def _bind_selected_site_environment(
    environment_paths: dict[str, str | None], *, binds: list[str],
    env_defaults: dict[str, str], overridden: set[str],
) -> None:
    """Expose selected site settings that have no managed binding already."""
    from omegaconf import OmegaConf

    schema = OmegaConf.load(REPO_ROOT / "config" / "env_container.yaml")
    paths = OmegaConf.to_container(schema, resolve=False)
    for key, value in environment_paths.items():
        if not value or not Path(value).is_absolute():
            continue
        entry = paths
        for token in key.split("."):
            entry = entry.get(token) if isinstance(entry, dict) else None
        if not isinstance(entry, str) or not entry.startswith("${oc.env:"):
            continue
        env_key = entry.removeprefix("${oc.env:").removesuffix("}").split(",", 1)[0]
        host = Path(value)
        if env_key in env_defaults or env_key in overridden or not host.exists():
            continue
        prefix = host.parent.parent
        if (
            key.endswith(".python_bin") and host.parent.name == "bin"
            and ((prefix / "pyvenv.cfg").is_file() or (prefix / "conda-meta").is_dir())
        ):
            _append_bind(binds, prefix, f"{prefix}:ro")
            executable = host.resolve()
            if not executable.is_relative_to(prefix):
                base = executable.parent.parent
                if str(base) not in {"/", "/usr", "/usr/local"}:
                    _append_bind(binds, base, f"{base}:ro")
        else:
            _append_bind(binds, host, f"{host}:ro")
        env_defaults[env_key] = str(host)


def _append_molfile_to_params_bind(
    *,
    binds: list[str],
    env_defaults: dict[str, str],
    rosetta_root: Path | None,
    molfile_to_params: Path | None,
    required: bool,
) -> None:
    if rosetta_root is None and molfile_to_params is None:
        if required:
            raise SystemExit("Missing required resource path: Rosetta molfile_to_params")
        return
    if molfile_to_params is None:
        assert rosetta_root is not None
        molfile_to_params = rosetta_root / "molfile_to_params.py"
    if required:
        _require_path(molfile_to_params, label="Rosetta molfile_to_params")
    elif not molfile_to_params.exists():
        return

    if rosetta_root is not None:
        if required:
            _require_path(rosetta_root, label="Rosetta root")
        _append_bind(binds, rosetta_root, "/rosetta")
        try:
            rel = molfile_to_params.resolve().relative_to(rosetta_root.resolve())
        except ValueError as exc:
            raise SystemExit(
                "--molfile-to-params must be inside --rosetta-root when both are provided."
            ) from exc
        env_defaults["GH_MOLFILE_TO_PARAMS"] = "/rosetta/" + str(rel)
        return

    _append_bind(binds, molfile_to_params.parent, "/rosetta")
    env_defaults["GH_MOLFILE_TO_PARAMS"] = f"/rosetta/{molfile_to_params.name}"


def _ligandmpnn_complete(path: Path) -> bool:
    return all((path / fn).is_file() and (path / fn).stat().st_size >= 1_000_000 for fn in LIGANDMPNN_CKPTS)


def _validate_af2_params_dir(params_dir: Path) -> None:
    for name, (exact_size, expected_sha256) in AF2_PARAM_SPECS.items():
        path = params_dir / name
        validate_file(
            path,
            minimum_size=exact_size,
            expected_sha256=expected_sha256,
        )
        if path.stat().st_size != exact_size:
            raise RuntimeError(
                f"AF2 parameter has unexpected exact size: {path} has "
                f"{path.stat().st_size} bytes; expected {exact_size}"
            )


def _af2_params_complete(params_dir: Path, *, dry_run: bool = False) -> bool:
    if dry_run:
        return all(
            path.is_file() and path.stat().st_size == AF2_PARAM_SPECS[path.name][0]
            for path in (params_dir / name for name in AF2_PARAM_FILES)
        )
    try:
        _validate_af2_params_dir(params_dir)
    except RuntimeError:
        return False
    return True


def _validate_af2_archive(path: Path) -> None:
    validate_file(path, minimum_size=AF2_PARAMS_ARCHIVE_SIZE)
    if path.stat().st_size != AF2_PARAMS_ARCHIVE_SIZE:
        raise RuntimeError(
            f"AF2 parameter archive has unexpected exact size: {path} has "
            f"{path.stat().st_size} bytes; expected {AF2_PARAMS_ARCHIVE_SIZE}"
        )


def _download_af2_params(af2_data_dir: Path, *, dry_run: bool) -> None:
    params_dir = af2_data_dir / "params"
    if _af2_params_complete(params_dir, dry_run=dry_run):
        if dry_run:
            print(f"Reusing AF2 parameters: {params_dir} (size-only preview)")
        return
    tar_path = af2_data_dir / ".downloads" / Path(AF2_PARAMS_URL).name
    partial_dir = af2_data_dir / ".params.partial"
    if dry_run:
        _download_url(
            AF2_PARAMS_URL,
            tar_path,
            dry_run=True,
            minimum_size=AF2_PARAMS_ARCHIVE_SIZE,
        )
        _extract_tar(
            tar_path,
            partial_dir,
            members=AF2_PARAM_FILES,
            dry_run=True,
        )
        return

    quarantined: Path | None = None
    for attempt in range(1, 3):
        _download_url(
            AF2_PARAMS_URL,
            tar_path,
            dry_run=False,
            minimum_size=AF2_PARAMS_ARCHIVE_SIZE,
        )
        try:
            _validate_af2_archive(tar_path)
            shutil.rmtree(partial_dir, ignore_errors=True)
            _extract_tar(
                tar_path,
                partial_dir,
                members=AF2_PARAM_FILES,
                dry_run=False,
            )
            _validate_af2_params_dir(partial_dir)
        except (OSError, RuntimeError, tarfile.TarError) as exc:
            shutil.rmtree(partial_dir, ignore_errors=True)
            for stale in tar_path.parent.glob(f"{tar_path.name}.invalid.*"):
                stale.unlink(missing_ok=True)
            quarantined = tar_path.with_name(
                f"{tar_path.name}.invalid.{time.time_ns()}"
            )
            if tar_path.exists():
                os.replace(tar_path, quarantined)
            if attempt == 2:
                raise RuntimeError(
                    "AF2 parameter archive failed exact extraction twice; "
                    f"retained latest invalid archive at {quarantined}: {exc}"
                ) from exc
            print(
                f"Retained invalid AF2 archive at {quarantined}; downloading once more"
            )
            continue

        params_dir.mkdir(parents=True, exist_ok=True)
        for name in AF2_PARAM_FILES:
            os.replace(partial_dir / name, params_dir / name)
        shutil.rmtree(partial_dir)
        _validate_af2_params_dir(params_dir)
        tar_path.unlink(missing_ok=True)
        for stale in tar_path.parent.glob(f"{tar_path.name}.invalid.*"):
            stale.unlink(missing_ok=True)
        return


def _download_ligandmpnn_params(ligandmpnn_dir: Path, *, dry_run: bool) -> None:
    for name in LIGANDMPNN_CKPTS:
        dst = ligandmpnn_dir / name
        _download_url(
            LIGANDMPNN_ASSET_URLS[name],
            dst,
            dry_run=dry_run,
            minimum_size=1_000_000,
            expected_sha256=LIGANDMPNN_SHA256[name],
        )


def _protenix_asset_path(
    protenix_dir: Path,
    rel_path: str,
    protenix_env_paths: dict[str, Path] | None,
) -> Path:
    env_key = PROTENIX_ENV_BY_REL_PATH[rel_path]
    return (protenix_env_paths or {}).get(env_key, protenix_dir / rel_path)


def _protenix_site_env_key(expression: str) -> str | None:
    match = re.fullmatch(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)(?:,[^{}]*)?\}", expression)
    if match and os.environ.get(match[1]):
        return match[1]
    return None


def _unbound_protenix_link(
    target: Path, extra_binds: list[tuple[Path, Path]],
) -> tuple[Path, Path] | None:
    """Find a selected path component whose symlink destination is outside the binds."""
    visited = set()

    def unresolved(path):
        if path in visited:
            return None
        visited.add(path)
        for source, destination in reversed(extra_binds):
            if path == destination or not path.is_relative_to(destination):
                continue
            host = source.resolve()
            guest = destination
            suffix = path.relative_to(destination).parts
            for index, part in enumerate(suffix):
                host /= part
                guest /= part
                if not host.is_symlink():
                    continue
                link = Path(os.path.normpath(guest.parent / host.readlink()))
                mapped_host, supplied = _host_path_for_bind(link, link, extra_binds)
                link_host = host.resolve()
                if not supplied or mapped_host != link_host:
                    return link, link_host
                return unresolved(link) or unresolved(link.joinpath(*suffix[index + 1:]))
            break
        return None

    return unresolved(target)


def _download_protenix_assets(
    protenix_dir: Path,
    *,
    protenix_env_paths: dict[str, Path] | None = None,
    protenix_asset_rel_paths: Iterable[str] = PROTENIX_ASSET_REL_PATHS,
    dry_run: bool,
) -> None:
    for rel_path in protenix_asset_rel_paths:
        dst = _protenix_asset_path(protenix_dir, rel_path, protenix_env_paths)
        expected_sha256 = PROTENIX_ASSET_SHA256[rel_path]
        minimum_size = 1_000_000_000 if rel_path.startswith("release_model/") else 50_000_000
        try:
            _download_url(
                PROTENIX_ASSET_URLS[rel_path],
                dst,
                dry_run=dry_run,
                minimum_size=minimum_size,
                expected_sha256=expected_sha256,
            )
        except RuntimeError as exc:
            if rel_path == PROTENIX_V2_ASSET:
                raise SystemExit(
                    "The official Protenix v2 endpoint is currently returning HTTP 403 "
                    "(upstream issue bytedance/Protenix#309). Supply an exact existing "
                    "protenix-v2.pt via --protenix-assets or GH_WEIGHT_PROTENIX; "
                    f"expected SHA256 {PROTENIX_V2_SHA256}."
                ) from exc
            raise


def _download_rhofold_checkpoint(rhofold_checkpoint: Path, *, dry_run: bool) -> None:
    _download_url(
        RHOFOLD_CHECKPOINT_URL,
        rhofold_checkpoint,
        dry_run=dry_run,
        minimum_size=500_000_000,
        expected_sha256=RHOFOLD_CHECKPOINT_SHA256,
    )


def _download_exact_assets(
    root: Path,
    assets: dict[str, tuple[str, int, str]],
    *,
    dry_run: bool,
) -> None:
    for rel_path, (url, exact_size, expected_sha256) in assets.items():
        target = root / rel_path
        _download_url(
            url,
            target,
            dry_run=dry_run,
            minimum_size=exact_size,
            expected_sha256=expected_sha256,
        )
        if not dry_run and target.stat().st_size != exact_size:
            raise SystemExit(
                f"Downloaded asset has unexpected exact size: {target} has "
                f"{target.stat().st_size} bytes; expected {exact_size}"
            )


def _download_single_exact_asset(
    target: Path,
    asset: tuple[str, int, str],
    *,
    dry_run: bool,
) -> None:
    url, exact_size, expected_sha256 = asset
    _download_url(
        url,
        target,
        dry_run=dry_run,
        minimum_size=exact_size,
        expected_sha256=expected_sha256,
    )
    if not dry_run and target.stat().st_size != exact_size:
        raise SystemExit(
            f"Downloaded asset has unexpected exact size: {target} has "
            f"{target.stat().st_size} bytes; expected {exact_size}"
        )


def _validate_single_exact_asset(path: Path, asset: tuple[str, int, str]) -> None:
    _url, exact_size, expected_sha256 = asset
    validate_file(
        path,
        minimum_size=exact_size,
        expected_sha256=expected_sha256,
    )
    if path.stat().st_size != exact_size:
        raise SystemExit(
            f"Asset has unexpected exact size: {path} has {path.stat().st_size} bytes; "
            f"expected {exact_size}"
        )


def _download_public_assets(
    *,
    root: Path,
    af2_data_dir: Path | None,
    ligandmpnn_dir: Path,
    protenix_dir: Path,
    protenix_env_paths: dict[str, Path] | None = None,
    protenix_asset_rel_paths: tuple[str, ...] = PROTENIX_ASSET_REL_PATHS,
    rhofold_checkpoint: Path | None = None,
    opendde_assets: Path | None = None,
    opendde_asset_rel_paths: tuple[str, ...] = OPENDDE_ASSET_REL_PATHS,
    rapidock_weights: Path | None = None,
    rf3_checkpoint: Path | None = None,
    rfd3_checkpoint: Path | None = None,
    surfpro_checkpoint: Path | None = None,
    surfpro_asset: tuple[str, int, str] = SURFPRO_CATH42_ASSET,
    selected: Iterable[str] | None = None,
    jobs: int = 4,
    dry_run: bool,
) -> None:
    del root  # Kept in the function signature for compatibility with earlier callers.
    selected_set = set(("alphafold2", "ligandmpnn", "protenix") if selected is None else selected)
    protenix_prefetched = False
    if "protenix" in selected_set and PROTENIX_V2_ASSET in protenix_asset_rel_paths:
        v2_path = _protenix_asset_path(protenix_dir, PROTENIX_V2_ASSET, protenix_env_paths)
        if v2_path.is_file() and not dry_run:
            validate_file(
                v2_path,
                minimum_size=1_000_000_000,
                expected_sha256=PROTENIX_V2_SHA256,
            )
        elif not v2_path.is_file():
            # The known-broken v2 endpoint must fail before multi-GB downloads
            # for other software start in the I/O pool.
            _download_protenix_assets(
                protenix_dir,
                protenix_env_paths=protenix_env_paths,
                protenix_asset_rel_paths=protenix_asset_rel_paths,
                dry_run=dry_run,
            )
            protenix_prefetched = True
    actions = []
    if "alphafold2" in selected_set and af2_data_dir is not None:
        actions.append(lambda: _download_af2_params(af2_data_dir, dry_run=dry_run))
    if "ligandmpnn" in selected_set:
        actions.append(lambda: _download_ligandmpnn_params(ligandmpnn_dir, dry_run=dry_run))
    if "protenix" in selected_set and not protenix_prefetched:
        actions.append(
            lambda: _download_protenix_assets(
                protenix_dir,
                protenix_env_paths=protenix_env_paths,
                protenix_asset_rel_paths=protenix_asset_rel_paths,
                dry_run=dry_run,
            )
        )
    if "rhofold" in selected_set and rhofold_checkpoint is not None:
        actions.append(
            lambda: _download_rhofold_checkpoint(rhofold_checkpoint, dry_run=dry_run)
        )
    if "opendde" in selected_set and opendde_assets is not None and opendde_asset_rel_paths:
        actions.append(
            lambda: _download_exact_assets(
                opendde_assets,
                {rel_path: OPENDDE_ASSETS[rel_path] for rel_path in opendde_asset_rel_paths},
                dry_run=dry_run,
            )
        )
    if "rapidock" in selected_set and rapidock_weights is not None:
        actions.append(
            lambda: _download_exact_assets(
                rapidock_weights, RAPIDOCK_ASSETS, dry_run=dry_run
            )
        )
    if "rf3" in selected_set and rf3_checkpoint is not None:
        actions.append(
            lambda: _download_single_exact_asset(
                rf3_checkpoint, RF3_ASSET, dry_run=dry_run
            )
        )
    if "rfd3" in selected_set and rfd3_checkpoint is not None:
        actions.append(
            lambda: _download_single_exact_asset(
                rfd3_checkpoint, RFD3_ASSET, dry_run=dry_run
            )
        )
    if "surfpro" in selected_set and surfpro_checkpoint is not None:
        actions.append(
            lambda: _download_single_exact_asset(
                surfpro_checkpoint, surfpro_asset, dry_run=dry_run
            )
        )
    if jobs == 1 or len(actions) < 2:
        for action in actions:
            action()
        return
    with ThreadPoolExecutor(max_workers=min(jobs, len(actions))) as executor:
        tuple(executor.map(lambda action: action(), actions))


def _run_prefetch_command(
    args: argparse.Namespace,
    *,
    python: Path | str,
    selected: Iterable[str],
    boltz_cache: Path,
    chai_cache: Path,
    torch_cache: Path,
    hf_cache: Path,
    container_paths: bool,
) -> None:
    names = tuple(selected)
    if not names:
        return
    cmd = [
        str(python),
        str(REPO_ROOT / "scripts" / "installation" / "asset_prefetch.py")
        if not container_paths
        else f"{args.container_repo_root}/scripts/installation/asset_prefetch.py",
        "--software",
        ",".join(names),
        "--jobs",
        str(args.asset_download_jobs),
        "--boltz-cache",
        "/models/boltz" if container_paths else str(boltz_cache),
        "--chai-cache",
        "/models/chai1" if container_paths else str(chai_cache),
        "--torch-cache",
        "/models/torch" if container_paths else str(torch_cache),
        "--hf-cache",
        "/models/huggingface" if container_paths else str(hf_cache),
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    if not container_paths and getattr(args, "hf_source_cache", None):
        cmd.extend(["--hf-source-cache", str(_expand(args.hf_source_cache))])
    if container_paths:
        cmd = ["env", "HF_HUB_OFFLINE=0", "TRANSFORMERS_OFFLINE=0", *cmd]
    if container_paths and args.srun:
        cmd = ["bash", "-lc", shlex.quote(args.srun) + " " + shlex.quote(_quote_cmd(cmd))]
    _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


def _run_host_asset_prefetch(
    args: argparse.Namespace,
    *,
    selected: Iterable[str],
    dplm_python: Path | None,
    esmfold2_python: Path | None,
    hf_cache: Path,
) -> None:
    for name, python in (("dplm", dplm_python), ("esmfold2", esmfold2_python)):
        if name not in selected:
            continue
        if python is None or (not args.dry_run and not python.is_file()):
            raise SystemExit(
                f"{name} asset download requires its installed host environment; "
                "use --setup-host-envs or pass the matching --*-python path."
            )
        _run_prefetch_command(
            args,
            python=python,
            selected=(name,),
            boltz_cache=Path("."),
            chai_cache=Path("."),
            torch_cache=Path("."),
            hf_cache=hf_cache,
            container_paths=False,
        )


def _run_selected_host_import_smoke(
    args: argparse.Namespace,
    *,
    selected: Iterable[str],
    dplm_python: Path | None,
    opendde_python: Path | None,
    esmfold2_python: Path | None,
    rapidock_python: Path | None,
    rpxdock_python: Path | None,
    rapidock_repo: Path,
    rf3_python: Path | None,
    rf3_repo: Path | None,
    surfdesign_python: Path | None,
    surfdesign_repo: Path,
    surfpro_python: Path | None,
    surfpro_repo: Path,
    hf_cache: Path,
    explicit_opendde_pythons: Iterable[Path] = (),
) -> None:
    specs = {
        "dplm": (
            dplm_python,
            [REPO_ROOT / "vendor" / "dplm", REPO_ROOT / "vendor" / "dplm" / "src"],
            "import byprot, torch, transformers",
        ),
        "opendde": (
            opendde_python,
            [REPO_ROOT / "vendor" / "opendde"],
            "import opendde, torch",
        ),
        "esmfold2": (
            esmfold2_python,
            [REPO_ROOT / "vendor" / "biohub_esm"],
            "from esm.models.esmfold2 import EsmFold2Model, ESMFold2InputBuilder",
        ),
        "rapidock": (
            rapidock_python,
            [rapidock_repo],
            "import e3nn, torch",
        ),
        "rpxdock": (
            rpxdock_python,
            [REPO_ROOT / "vendor" / "rpxdock", REPO_ROOT / "vendor" / "willutil"],
            "import rpxdock, willutil",
        ),
        "surfdesign": (
            surfdesign_python,
            [surfdesign_repo],
            "import pymol2; from src import utils; from src.models.generator import IterativeRefinementGenerator",
        ),
        "surfpro": (
            surfpro_python,
            [
                surfpro_repo,
                REPO_ROOT / "vendor" / "sru",
                REPO_ROOT / "vendor" / "protein_sequence_models",
            ],
            (
                "import sys, torch, sru, sequence_models; "
                "assert sys.version_info[:2] == (3, 8), sys.version; "
                "assert torch.__version__.split('+', 1)[0] == '1.10.2', torch.__version__; "
                "assert torch.version.cuda == '11.3', torch.version.cuda; "
                "from fairseq.models.surface_protein_model import get_edges_batch"
            ),
        ),
        "rf3": (
            rf3_python,
            [rf3_repo / "src"] if rf3_repo is not None else [],
            "from rf3.inference_engines.rf3 import RF3InferenceEngine",
        ),
        "rfd3": (
            rf3_python,
            (
                [rf3_repo / "src", rf3_repo / "models" / "rfd3" / "src"]
                if rf3_repo is not None
                else []
            ),
            "from rfd3.engine import RFD3InferenceConfig, RFD3InferenceEngine",
        ),
    }
    selected_set = set(selected)
    for name, (python, python_paths, code) in specs.items():
        interpreters = [python] if name in selected_set else []
        if name == "opendde":
            interpreters.extend(explicit_opendde_pythons)
        for interpreter in dict.fromkeys(interpreters):
            if interpreter is None:
                raise SystemExit(f"Selected host backend {name} has no Python executable.")
            if not args.dry_run:
                _require_path(interpreter, label=f"{name} Python", executable=True)
            cmd = [
                "env",
                "PYTHONNOUSERSITE=1",
                f"PYTHONPATH={os.pathsep.join(str(path) for path in python_paths)}",
                f"HF_HOME={hf_cache}",
                f"HUGGINGFACE_HUB_CACHE={hf_cache / 'hub'}",
                str(interpreter),
                "-c",
                code,
            ]
            _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


def _hf_snapshot_path(cache: Path, software: str) -> Path:
    return hf_runtime_snapshot_path(cache, software)


def _marker_ready(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(child.is_file() and child.stat().st_size > 0 for child in path.rglob("*"))
    return False


def _validate_selected_assets(
    selected: Iterable[str],
    markers: dict[str, list[Path]],
    *,
    surfpro_asset: tuple[str, int, str] | None = None,
    protenix_asset_rel_paths: tuple[str, ...] = PROTENIX_ASSET_REL_PATHS,
    opendde_asset_rel_paths: tuple[str, ...] = OPENDDE_ASSET_REL_PATHS,
) -> None:
    validated = {
        "alphafold3",
        "alphafold2",
        "ligandmpnn",
        "protenix",
        "boltz",
        "chai1",
        "esm2",
        "esmif",
        "esmfold",
        "esm3",
        "dplm",
        "esmfold2",
        "rhofold",
        "nampnn",
        "opendde",
        "rapidock",
        "rf3",
        "rfd3",
        "carbondesign",
        "surfdesign",
        "surfpro",
        "haddock3",
        "autodock-gpu",
    }
    missing = [
        f"{name}:{path}"
        for name in selected
        if name in validated
        for path in markers.get(name, [])
        if not _marker_ready(path)
    ]
    empty = [
        name for name in selected
        if name in validated and not markers.get(name)
        and (name != "protenix" or protenix_asset_rel_paths)
    ]
    if missing or empty:
        details = ", ".join((*empty, *missing))
        raise SystemExit(f"Selected software has missing or empty resources: {details}")

    if "alphafold2" in selected:
        params_dir = markers["alphafold2"][0].parent
        _validate_af2_params_dir(params_dir)
    if "ligandmpnn" in selected:
        for name, expected in LIGANDMPNN_SHA256.items():
            validate_file(markers["ligandmpnn"][0].parent / name, expected_sha256=expected)
    if "protenix" in selected:
        for marker, rel_path in zip(markers["protenix"], protenix_asset_rel_paths, strict=True):
            minimum_size = 1_000_000_000 if rel_path.startswith("release_model/") else 50_000_000
            validate_file(
                marker,
                minimum_size=minimum_size,
                expected_sha256=PROTENIX_ASSET_SHA256[rel_path],
            )
    if "boltz" in selected:
        root = markers["boltz"][0].parent
        for name, expected in BOLTZ_ASSET_SHA256.items():
            validate_file(root / name, expected_sha256=expected)
    if "chai1" in selected:
        root = markers["chai1"][0].parent
        validate_file(
            root / "conformers_v1.apkl",
            minimum_size=100_000_000,
            expected_sha256=CHAI_CONFORMERS_SHA256,
        )
        validate_file(
            root / "esm" / "traced_sdpa_esm2_t36_3B_UR50D_fp16.pt",
            minimum_size=5_000_000_000,
            expected_sha256=CHAI_ESM_SHA256,
        )
        for name, (minimum_size, expected) in CHAI_COMPONENTS.items():
            validate_file(
                root / "models_v2" / name,
                minimum_size=minimum_size,
                expected_sha256=expected,
            )
    if "rhofold" in selected:
        validate_file(
            markers["rhofold"][0],
            minimum_size=500_000_000,
            expected_sha256=RHOFOLD_CHECKPOINT_SHA256,
        )
    if "opendde" in selected:
        for marker, rel_path in zip(markers["opendde"], opendde_asset_rel_paths):
            _validate_single_exact_asset(marker, OPENDDE_ASSETS[rel_path])
    if "rapidock" in selected:
        root = markers["rapidock"][0].parent
        for name, asset in RAPIDOCK_ASSETS.items():
            _validate_single_exact_asset(root / name, asset)
    if "rf3" in selected:
        _validate_single_exact_asset(markers["rf3"][0], RF3_ASSET)
    if "rfd3" in selected:
        _validate_single_exact_asset(markers["rfd3"][0], RFD3_ASSET)
    if "surfpro" in selected:
        marker = markers["surfpro"][0]
        if surfpro_asset is not None:
            _validate_single_exact_asset(marker, surfpro_asset)
        else:
            approved = {asset[2]: asset for asset in SURFPRO_ASSETS.values()}
            actual = _sha256_file(marker)
            if actual not in approved:
                raise SystemExit(
                    f"SurfPro checkpoint SHA256 mismatch for {marker}: {actual}; "
                    f"expected one of {', '.join(sorted(approved))}"
                )
            _validate_single_exact_asset(marker, approved[actual])
    snapshot_components = {
        "esmfold2": ("esmfold2", "esmfold2-ccd"),
    }
    for selected_name in set(selected) & set(HF_SNAPSHOT_REQUIRED_FILES):
        for name in snapshot_components.get(selected_name, (selected_name,)):
            manifest_path = next(
                path
                for path in markers[selected_name]
                if path.name == f"{name}.json"
                and path.parent.name == "gh-snapshots"
            )
            cache = manifest_path.parents[1]
            snapshot = hf_runtime_snapshot_path(cache, name)
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"Invalid Hugging Face snapshot manifest {manifest_path}: {exc}"
                ) from exc
            if not isinstance(manifest, dict):
                raise SystemExit(
                    f"Invalid Hugging Face snapshot manifest object: {manifest_path}"
                )
            repo_id, revision = HF_SNAPSHOT_REPOS[name]
            expected = {
                "schema_version": 2,
                "software": name,
                "repo_id": repo_id,
                "revision": revision,
                "runtime_snapshot_relative": str(snapshot.relative_to(cache)),
                "allow_patterns": list(HF_SNAPSHOT_REQUIRED_FILES[name]),
                "required_files": list(HF_SNAPSHOT_REQUIRED_FILES[name]),
            }
            mismatched = [
                key for key, value in expected.items() if manifest.get(key) != value
            ]
            if mismatched:
                raise SystemExit(
                    f"Hugging Face snapshot manifest mismatch for {name}: "
                    + ", ".join(mismatched)
                )
            required_files = HF_SNAPSHOT_REQUIRED_FILES[name]
            expected_entries = set(required_files)
            for rel_path in required_files:
                parent = Path(rel_path).parent
                while str(parent) != ".":
                    expected_entries.add(str(parent))
                    parent = parent.parent
            actual_entries = {
                str(path.relative_to(snapshot)) for path in snapshot.rglob("*")
            }
            if actual_entries != expected_entries:
                unexpected = sorted(actual_entries - expected_entries)
                absent = sorted(expected_entries - actual_entries)
                raise SystemExit(
                    f"Hugging Face runtime snapshot is not exact for {name}; "
                    f"unexpected={unexpected}, missing={absent}"
                )
            raw_files = manifest.get("files")
            if not isinstance(raw_files, list):
                raise SystemExit(
                    f"Hugging Face snapshot manifest has no file records: {manifest_path}"
                )
            file_records = {
                entry.get("path"): entry
                for entry in raw_files
                if isinstance(entry, dict) and isinstance(entry.get("path"), str)
            }
            if set(file_records) != set(required_files) or len(file_records) != len(
                raw_files
            ):
                raise SystemExit(
                    f"Hugging Face snapshot file manifest is not exact for {name}"
                )
            static_specs = HF_SNAPSHOT_FILE_SPECS.get(name, {})
            for rel_path in required_files:
                entry = file_records[rel_path]
                size = entry.get("size")
                checksum = entry.get("sha256")
                if (
                    not isinstance(size, int)
                    or size < 1
                    or not isinstance(checksum, str)
                    or len(checksum) != 64
                    or any(char not in "0123456789abcdef" for char in checksum)
                ):
                    raise SystemExit(
                        f"Invalid Hugging Face file record for {name}:{rel_path}"
                    )
                static_spec = static_specs.get(rel_path)
                if static_spec is not None and static_spec != (size, checksum):
                    raise SystemExit(
                        f"Hugging Face static asset contract mismatch for {name}:{rel_path}"
                    )
                path = snapshot / rel_path
                if path.stat().st_size != size:
                    raise SystemExit(
                        f"Hugging Face file size mismatch for {name}:{rel_path}"
                    )
                validate_file(
                    path,
                    minimum_size=size,
                    expected_sha256=checksum,
                    use_adjacent_stamp=False,
                )


def _asset_markers(
    *,
    af3_weights: Path | None,
    af2_data_dir: Path | None,
    ligandmpnn_dir: Path,
    protenix_dir: Path,
    protenix_env_paths: dict[str, Path],
    boltz_cache: Path,
    chai_cache: Path,
    torch_cache: Path,
    hf_cache: Path,
    rhofold_checkpoint: Path,
    opendde_assets: Path,
    rapidock_weights: Path | None,
    surfdesign_python: Path | None,
    surfdesign_repo: Path | None,
    surfdesign_experiment: Path | None,
    surfpro_python: Path | None,
    surfpro_repo: Path | None,
    surfpro_msms: Path | None,
    surfpro_pdb_to_xyzrn: Path | None,
    surfpro_checkpoint: Path | None,
    rf3_checkpoint: Path | None,
    rfd3_checkpoint: Path | None,
    carbondesign_repo: Path | None,
    rosetta_root: Path | None,
    molfile_to_params: Path | None,
    haddock3_bin: Path | None,
    autodock_gpu: Path | None,
    autogrid4_bin: Path | None,
    ananas_bin: Path | None,
    protenix_asset_rel_paths: tuple[str, ...] = PROTENIX_ASSET_REL_PATHS,
    opendde_asset_rel_paths: tuple[str, ...] = OPENDDE_ASSET_REL_PATHS,
    opendde_site_files: Iterable[Path] = (),
) -> dict[str, list[Path]]:
    markers = {
        "alphafold3": [af3_weights] if af3_weights is not None else [],
        "alphafold2": (
            [af2_data_dir / "params" / name for name in AF2_PARAM_FILES]
            if af2_data_dir
            else []
        ),
        "ligandmpnn": [ligandmpnn_dir / name for name in LIGANDMPNN_CKPTS],
        "protenix": [
            _protenix_asset_path(protenix_dir, rel_path, protenix_env_paths)
            for rel_path in protenix_asset_rel_paths
        ],
        "boltz": [boltz_cache / "ccd.pkl", boltz_cache / "boltz1_conf.ckpt"],
        "chai1": [
            chai_cache / "conformers_v1.apkl",
            chai_cache / "esm" / "traced_sdpa_esm2_t36_3B_UR50D_fp16.pt",
            *[chai_cache / "models_v2" / name for name in (
                "feature_embedding.pt",
                "trunk.pt",
                "diffusion_module.pt",
                "confidence_head.pt",
                "token_embedder.pt",
                "bond_loss_input_proj.pt",
            )],
        ],
        "esm2": [
            torch_cache / "hub" / "checkpoints" / "esm2_t33_650M_UR50D.pt",
            torch_cache / "hub" / "checkpoints" / "esm2_t33_650M_UR50D-contact-regression.pt",
        ],
        "esmif": [
            torch_cache / "hub" / "checkpoints" / "esm_if1_gvp4_t16_142M_UR50.pt"
        ],
        "esmfold": [
            torch_cache / "hub" / "checkpoints" / "esmfold_3B_v1.pt",
            torch_cache / "hub" / "checkpoints" / "esm2_t36_3B_UR50D.pt",
            torch_cache
            / "hub"
            / "checkpoints"
            / "esm2_t36_3B_UR50D-contact-regression.pt",
        ],
        "rhofold": [rhofold_checkpoint],
        "nampnn": [REPO_ROOT / "vendor" / "na_mpnn" / "models" / "design_model" / "s_19137.pt"],
        "opendde": list(dict.fromkeys(
            [opendde_assets / rel_path for rel_path in opendde_asset_rel_paths] + list(opendde_site_files)
        )),
        "rapidock": [rapidock_weights / name for name in RAPIDOCK_ASSETS] if rapidock_weights else [],
        "surfdesign": (
            [
                surfdesign_experiment / ".hydra" / "config.yaml",
                surfdesign_experiment / "checkpoints" / "best.ckpt",
                surfdesign_repo / "src" / "models" / "generator.py",
                *([surfdesign_python] if surfdesign_python is not None else []),
            ]
            if surfdesign_experiment is not None
            else []
        ),
        "surfpro": [
            surfpro_checkpoint,
            surfpro_repo / "fairseq" / "models" / "surface_protein_model.py",
            REPO_ROOT / "vendor" / "sru" / "sru" / "__init__.py",
            REPO_ROOT
            / "vendor"
            / "protein_sequence_models"
            / "sequence_models"
            / "__init__.py",
            *([surfpro_python] if surfpro_python is not None else []),
            *([surfpro_msms] if surfpro_msms is not None else []),
            *(
                [surfpro_pdb_to_xyzrn]
                if surfpro_pdb_to_xyzrn is not None
                else []
            ),
            *(
                [surfpro_pdb_to_xyzrn.parent / "atmtypenumbers"]
                if surfpro_pdb_to_xyzrn is not None
                else []
            ),
        ] if surfpro_repo and surfpro_checkpoint else [],
        "rf3": [rf3_checkpoint] if rf3_checkpoint is not None else [],
        "rfd3": [rfd3_checkpoint] if rfd3_checkpoint is not None else [],
        "carbondesign": (
            [
                carbondesign_repo / "params" / "carbondesign_default.ckpt",
                carbondesign_repo / "config" / "config_model_mrf_pair_enable_esm_sc.json",
                carbondesign_repo / "config" / "config_data_mrf2.json",
            ]
            if carbondesign_repo is not None
            else []
        ),
        "rosetta": [path for path in (rosetta_root, molfile_to_params) if path is not None],
        "haddock3": [haddock3_bin] if haddock3_bin is not None else [],
        "autodock-gpu": [path for path in (autodock_gpu, autogrid4_bin) if path is not None],
        "ananas": [ananas_bin] if ananas_bin is not None else [],
    }
    for name, required_files in HF_SNAPSHOT_REQUIRED_FILES.items():
        snapshot = _hf_snapshot_path(hf_cache, name)
        markers[name] = [
            *(snapshot / rel_path for rel_path in required_files),
            hf_snapshot_manifest_path(hf_cache, name),
        ]
    markers["esmfold2"] = [
        *markers["esmfold2"],
        *markers["esmfold2-ccd"],
    ]
    return markers


def _preflight_selected_resources(
    *,
    selected: Iterable[str],
    markers: dict[str, list[Path]],
    download_assets: bool,
    dry_run: bool,
    skip_submodules: bool,
    allow_missing_af3: bool,
    prepare_rapidock_source: bool,
    opendde_assets: Path,
    rapidock_repo: Path,
    rapidock_weights: Path,
    rf3_repo: Path | None,
    rf3_checkpoint: Path | None,
    rfd3_checkpoint: Path | None,
    rf3_python: Path | None,
    carbondesign_repo: Path | None,
    surfdesign_python: Path | None,
    surfdesign_experiment: Path | None,
    surfpro_python: Path | None,
    surfpro_msms: Path | None,
    surfpro_pdb_to_xyzrn: Path | None,
    rosetta_root: Path | None,
    molfile_to_params: Path | None,
    haddock3_wheel: Path | None,
    haddock3_bin: Path | None,
    autodock_gpu: Path | None,
    autogrid4_bin: Path | None,
    ananas_bin: Path | None,
) -> None:
    selected_set = set(selected)
    if "alphafold3" in selected_set and not allow_missing_af3:
        for path in markers["alphafold3"]:
            _require_path(path, label="AF3 weights")

    if "rapidock" in selected_set and not prepare_rapidock_source:
        _require_path(rapidock_repo, label="RAPiDock repository")
    if selected_set & {"rf3", "rfd3"}:
        _require_path(rf3_repo, label="Foundry RF3/RFD3 repository")
        _require_path(rf3_python, label="Foundry RF3/RFD3 Python", executable=True)
    if "carbondesign" in selected_set:
        _require_path(carbondesign_repo, label="CarbonDesign repository")
        assert carbondesign_repo is not None
        for rel_path in (
            "params/carbondesign_default.ckpt",
            "config/config_model_mrf_pair_enable_esm_sc.json",
            "config/config_data_mrf2.json",
        ):
            _require_path(carbondesign_repo / rel_path, label=f"CarbonDesign {rel_path}")
    if "surfdesign" in selected_set:
        _require_path(
            surfdesign_python,
            label="SurfDesign Python",
            executable=True,
        )
        _require_path(surfdesign_experiment, label="SurfDesign experiment")
        assert surfdesign_experiment is not None
        _require_path(
            surfdesign_experiment / ".hydra" / "config.yaml",
            label="SurfDesign experiment config",
        )
        _require_path(
            surfdesign_experiment / "checkpoints" / "best.ckpt",
            label="SurfDesign checkpoint",
        )
        if skip_submodules:
            _require_path(
                markers["surfdesign"][2],
                label="SurfDesign source",
            )
    if "surfpro" in selected_set:
        _require_path(surfpro_python, label="SurfPro Python", executable=True)
        _require_path(surfpro_msms, label="SurfPro MSMS", executable=True)
        _require_path(
            surfpro_pdb_to_xyzrn,
            label="SurfPro pdb_to_xyzrn",
            executable=True,
        )
        assert surfpro_pdb_to_xyzrn is not None
        if surfpro_pdb_to_xyzrn.name != "pdb_to_xyzrn":
            raise SystemExit(
                "SurfPro requires the annotated pdb_to_xyzrn converter, not pdb_to_xyzr: "
                f"{surfpro_pdb_to_xyzrn}"
            )
        _require_path(
            surfpro_pdb_to_xyzrn.parent / "atmtypenumbers",
            label="SurfPro atmtypenumbers",
        )
        if skip_submodules:
            for source, label in (
                (
                    markers["surfpro"][1],
                    "SurfPro source",
                ),
                (
                    REPO_ROOT / "vendor" / "sru" / "sru" / "__init__.py",
                    "SurfPro SRU source",
                ),
                (
                    REPO_ROOT
                    / "vendor"
                    / "protein_sequence_models"
                    / "sequence_models"
                    / "__init__.py",
                    "SurfPro sequence-models source",
                ),
            ):
                _require_path(source, label=label)
    if "haddock3" in selected_set:
        if haddock3_bin is not None:
            _require_path(haddock3_bin, label="HADDOCK3 executable", executable=True)
        elif haddock3_wheel is not None:
            _require_path(haddock3_wheel, label="HADDOCK3 wheel")
        else:
            raise SystemExit("Missing required resource path: HADDOCK3 wheel or executable")
    if "autodock-gpu" in selected_set:
        _require_path(autodock_gpu, label="AutoDock-GPU executable", executable=True)
        _require_path(autogrid4_bin, label="AutoGrid4 executable", executable=True)
    if download_assets or dry_run:
        return
    labels = {
        "alphafold2": "AF2 data dir",
        "ligandmpnn": "LigandMPNN params",
        "protenix": "Protenix assets",
        "boltz": "Boltz cache",
        "chai1": "Chai-1 cache",
        "esm2": "ESM2 checkpoint",
        "esmif": "ESM-IF checkpoint",
        "esmfold": "ESMFold checkpoint",
        "esm3": "ESM3 snapshot",
        "dplm": "DPLM snapshot",
        "esmfold2": "ESMFold2 snapshot",
        "rhofold": "RhoFold checkpoint",
        "surfpro": "SurfPro runtime/checkpoint",
    }
    missing = [
        f"{labels.get(name, name)}:{path}"
        for name in selected_set & DOWNLOADABLE_ASSET_SOFTWARE
        for path in markers.get(name, ())
        if not _marker_ready(path)
    ]
    empty = [
        name
        for name in selected_set & DOWNLOADABLE_ASSET_SOFTWARE
        if not markers.get(name)
    ]
    if missing or empty:
        raise SystemExit(
            "Selected software has missing or empty resources: "
            + ", ".join((*sorted(empty), *sorted(missing)))
            + "; pass --download-assets to fetch public/gated assets."
        )


def _resolve_hf_token(hf_cache: Path) -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        token = os.environ.get(key, "").strip()
        if token:
            os.environ.setdefault("HF_TOKEN", token)
            return token
    token_paths = []
    if os.environ.get("HF_TOKEN_PATH"):
        token_paths.append(_expand(os.environ["HF_TOKEN_PATH"]))
    token_paths.extend(
        (
            hf_cache / "token",
            Path.home() / ".cache" / "huggingface" / "token",
        )
    )
    for path in token_paths:
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if token:
            os.environ["HF_TOKEN"] = token
            return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    token = (get_token() or "").strip()
    if token:
        os.environ["HF_TOKEN"] = token
        return token
    return None


def _preflight_hf_credentials(
    *,
    selected: Iterable[str],
    markers: dict[str, list[Path]],
    hf_cache: Path,
    download_assets: bool,
    dry_run: bool,
) -> None:
    if dry_run or not download_assets:
        return
    gated_downloads = []
    for name in selected:
        if name not in GATED_HF_SOFTWARE:
            continue
        try:
            _validate_selected_assets((name,), markers)
        except (RuntimeError, SystemExit):
            gated_downloads.append(name)
    if gated_downloads and _resolve_hf_token(hf_cache) is None:
        raise SystemExit(
            "Hugging Face credential is required before downloading gated software "
            f"{','.join(gated_downloads)}; set HF_TOKEN, run `hf auth login`, or place "
            f"the active token at {hf_cache / 'token'}."
        )


def _expected_marker_sha256(
    name: str,
    marker: Path,
    marker_index: int,
    *,
    protenix_asset_rel_paths: tuple[str, ...] = PROTENIX_ASSET_REL_PATHS,
    opendde_asset_rel_paths: tuple[str, ...] = OPENDDE_ASSET_REL_PATHS,
) -> str | None:
    if name == "alphafold2":
        spec = AF2_PARAM_SPECS.get(marker.name)
        return spec[1] if spec is not None else None
    if name == "ligandmpnn":
        return LIGANDMPNN_SHA256.get(marker.name)
    if name == "protenix":
        if marker_index < len(protenix_asset_rel_paths):
            return PROTENIX_ASSET_SHA256[protenix_asset_rel_paths[marker_index]]
        return None
    if name == "boltz":
        return BOLTZ_ASSET_SHA256.get(marker.name)
    if name == "chai1":
        if marker.name == "conformers_v1.apkl":
            return CHAI_CONFORMERS_SHA256
        if marker.name == "traced_sdpa_esm2_t36_3B_UR50D_fp16.pt":
            return CHAI_ESM_SHA256
        component = CHAI_COMPONENTS.get(marker.name)
        return component[1] if component is not None else None
    if name == "rhofold":
        return RHOFOLD_CHECKPOINT_SHA256
    if name == "opendde":
        if marker_index < len(opendde_asset_rel_paths):
            return OPENDDE_ASSETS[opendde_asset_rel_paths[marker_index]][2]
        return None
    if name == "rapidock":
        asset = RAPIDOCK_ASSETS.get(marker.name)
        return asset[2] if asset is not None else None
    if name == "rf3":
        return RF3_ASSET[2]
    if name == "rfd3":
        return RFD3_ASSET[2]
    if name == "surfpro":
        actual = _sha256_file(marker) if marker.is_file() else None
        approved = {asset[2] for asset in SURFPRO_ASSETS.values()}
        return actual if actual in approved else None
    return None


def _check_parent_af3_runtime(args: argparse.Namespace, parent: Path) -> None:
    """Require the isolated AF3 interpreter before reusing an AF3 parent."""
    if args.dry_run:
        print(
            "+ inspect parent SIF for /opt/af3-runtime/bin/python: "
            f"{parent}"
        )
        return
    apptainer = args.apptainer_bin or shutil.which("apptainer") or shutil.which("singularity")
    if not apptainer:
        raise SystemExit(
            "Cannot inspect an AF3 parent SIF without Apptainer/Singularity; "
            "rebuild the parent with a local Apptainer executable."
        )
    probe = _apptainer_command(
        apptainer,
        "exec", "--cleanenv", "--containall", "--no-home", str(parent),
        "/usr/bin/test", "-x", "/opt/af3-runtime/bin/python",
    )
    completed = subprocess.run(probe, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        suffix = f" ({detail})" if detail else ""
        raise SystemExit(
            "Parent SIF advertises alphafold3 but lacks the isolated "
            f"/opt/af3-runtime/bin/python; rebuild it before reuse{suffix}"
        )


def _setup_parent_sif(args: argparse.Namespace) -> tuple[Path | None, set[str]]:
    if not args.from_sif:
        return None, set()
    parent = _expand(args.from_sif)
    if args.skip_build or args.remote or args.container_builder != "apptainer":
        raise SystemExit("--from-sif requires a local Apptainer build; for direct reuse pass --skip-build --sif.")
    parent_metadata = Path(str(parent) + ".build.json")
    try:
        metadata = json.loads(parent_metadata.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Unable to read managed parent metadata {parent_metadata}: {exc}") from exc
    if not metadata.get("build_contract", {}).get("partial_runtime"):
        raise SystemExit("--from-sif requires a managed partial SIF")
    inherited = set(metadata["build_features"])
    if "alphafold3" in inherited:
        _check_parent_af3_runtime(args, parent)
    if not inherited.issuperset(args.image_software):
        if not args.sif:
            raise SystemExit("--from-sif needs a distinct --sif output path when adding software.")
        destination = _expand(args.sif)
        if destination == parent or (destination.is_file() and parent.is_file() and destination.samefile(parent)):
            raise SystemExit("Choose a new --sif; an incremental build must not overwrite its parent.")
    return parent, inherited


def _validate_sif_build_contract(
    metadata: dict[str, object], *, expected_features: list[str]
) -> None:
    contract = metadata.get("build_contract")
    fingerprint = metadata.get("build_fingerprint")
    if not isinstance(contract, dict) or not isinstance(fingerprint, str):
        raise SystemExit("SIF build metadata is missing its build contract/fingerprint")
    calculated = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if calculated != fingerprint:
        raise SystemExit(
            "SIF build metadata contract fingerprint mismatch: "
            f"recorded={fingerprint} calculated={calculated}"
        )
    if contract.get("schema_version") != 5:
        raise SystemExit("SIF build contract schema_version must be 5")
    if contract.get("build_features") != expected_features:
        raise SystemExit("SIF build contract features do not match selected image features")
    feature_licenses = {
        "ananas": "ananas-academic",
        "pyrosetta": "pyrosetta-license",
        "rosetta": "rosetta-license",
    }
    expected_licenses = sorted(
        feature_licenses[feature]
        for feature in expected_features
        if feature in feature_licenses
    )
    if contract.get("accepted_licenses") != expected_licenses:
        raise SystemExit("SIF build contract license IDs do not match image features")
    for key in ("context_sha256", "definition_sha256"):
        value = contract.get(key)
        if not isinstance(value, str) or not _valid_package_digest(value, length=64):
            raise SystemExit(f"SIF build contract has invalid {key}")
    external_inputs = contract.get("external_inputs")
    if not isinstance(external_inputs, list):
        raise SystemExit("SIF build contract has invalid external_inputs")
    for entry in external_inputs:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("size"), int)
            or entry["size"] < 1
            or not isinstance(entry.get("sha256"), str)
            or not _valid_package_digest(entry["sha256"], length=64)
        ):
            raise SystemExit("SIF build contract has an invalid external input record")


def _sif_identity(
    sif: Path,
    *,
    build_features: Iterable[str] | None,
    require_build_metadata: bool = False,
) -> dict[str, object]:
    try:
        validate_file(sif, minimum_size=1_000_000, use_adjacent_stamp=False)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    actual_sha256 = _sha256_file(sif)
    expected_features = None if build_features is None else sorted(set(build_features))
    sidecar = Path(str(sif) + ".sha256")
    metadata_path = Path(str(sif) + ".build.json")
    if sidecar.exists() and not sidecar.is_file():
        raise SystemExit(f"SIF checksum sidecar is not a regular file: {sidecar}")
    if metadata_path.exists() and not metadata_path.is_file():
        raise SystemExit(f"SIF build metadata is not a regular file: {metadata_path}")
    if sidecar.is_file():
        try:
            fields = sidecar.read_text(encoding="ascii").strip().split()
        except (OSError, UnicodeDecodeError) as exc:
            raise SystemExit(f"Invalid SIF checksum sidecar {sidecar}: {exc}") from exc
        if not fields or not _valid_package_digest(fields[0], length=64):
            raise SystemExit(f"Invalid SIF checksum sidecar: {sidecar}")
        if fields[0] != actual_sha256:
            raise SystemExit(
                f"SIF SHA256 mismatch for {sif}: {actual_sha256}; expected {fields[0]}"
            )
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid SIF build metadata {metadata_path}: {exc}") from exc
        if not isinstance(metadata, dict):
            raise SystemExit(
                f"SIF build metadata does not match image/selection: {metadata_path}"
            )
        recorded_features = metadata.get("build_features")
        if expected_features is None:
            if not isinstance(recorded_features, list) or not all(
                isinstance(feature, str) for feature in recorded_features
            ):
                raise SystemExit(
                    f"SIF build metadata does not match image/selection: {metadata_path}"
                )
            expected_features = sorted(set(recorded_features))
        if (
            metadata.get("sha256") != actual_sha256
            or metadata.get("size") != sif.stat().st_size
            or metadata.get("build_features") != expected_features
        ):
            raise SystemExit(
                f"SIF build metadata does not match image/selection: {metadata_path}"
            )
        _validate_sif_build_contract(metadata, expected_features=expected_features)
        feature_metadata = str(metadata_path)
    elif require_build_metadata or expected_features:
        raise SystemExit(
            "Prebuilt or feature-selected image requires adjacent schema-v5 "
            f"build metadata: {metadata_path}"
        )
    else:
        if expected_features is None:
            expected_features = []
        feature_metadata = None
    if not sidecar.exists():
        tmp = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")
        tmp.write_text(f"{actual_sha256}  {sif.name}\n", encoding="ascii")
        os.replace(tmp, sidecar)
    assert expected_features is not None
    return {
        "path": str(sif),
        "size": sif.stat().st_size,
        "sha256": actual_sha256,
        "build_features": expected_features,
        "build_metadata": feature_metadata,
    }


def _acquire_software_manifest_lock(lock_handle, lock_path: Path) -> None:
    deadline = time.monotonic() + SOFTWARE_MANIFEST_LOCK_TIMEOUT_SECONDS
    while True:
        try:
            fcntl.flock(
                lock_handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SystemExit(
                    f"Timed out waiting for software manifest lock after "
                    f"{SOFTWARE_MANIFEST_LOCK_TIMEOUT_SECONDS:g}s: {lock_path}"
                )
            time.sleep(min(0.05, remaining))


def _write_software_manifest(
    path: Path,
    *,
    selected: Iterable[str],
    markers: dict[str, list[Path]],
    accepted_licenses: Iterable[str] = (),
    dry_run: bool,
    container_identity: dict[str, object] | None = None,
    selected_asset_variants: dict[str, str] | None = None,
    protenix_asset_rel_paths: tuple[str, ...] = PROTENIX_ASSET_REL_PATHS,
    opendde_asset_rel_paths: tuple[str, ...] = OPENDDE_ASSET_REL_PATHS,
) -> None:
    selected = tuple(selected)
    if dry_run:
        print(f"+ write software manifest {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+b") as lock_handle:
        _acquire_software_manifest_lock(lock_handle, lock_path)
        try:
            if path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Invalid existing software manifest {path}: {exc}") from exc
                if not isinstance(payload.get("software"), dict):
                    raise SystemExit(f"Invalid existing software manifest: {path}")
            else:
                payload = {"software": {}}
            previous_licenses = set(payload.get("accepted_licenses", ()))
            payload.update(
                {
                    "schema_version": 4,
                    "selected": list(selected),
                    "last_selection": list(selected),
                    "accepted_licenses": sorted(previous_licenses | set(accepted_licenses)),
                    "scope": "cumulative asset inventory; ready does not imply model smoke passed",
                    "container": container_identity,
                }
            )
            for name in selected:
                spec = SOFTWARE[name]
                files = []
                if name in {"pyrosetta", "ananas", "rosetta"} and container_identity is not None:
                    files.append(
                        {
                            "path": container_identity["path"],
                            "size": container_identity["size"],
                            "sha256": container_identity["sha256"],
                            "ready": name
                            in set(container_identity.get("build_features", ()))
                            and container_identity.get("import_smoke_passed") is True,
                            "kind": "sif-build-feature",
                        }
                    )
                for marker_index, marker in enumerate(markers.get(name, [])):
                    exists = _marker_ready(marker)
                    entry = {"path": str(marker), "ready": exists}
                    if marker.is_file():
                        entry["size"] = marker.stat().st_size
                        expected_sha256 = _expected_marker_sha256(
                            name, marker, marker_index,
                            protenix_asset_rel_paths=protenix_asset_rel_paths,
                            opendde_asset_rel_paths=opendde_asset_rel_paths,
                        )
                        if expected_sha256 is not None:
                            entry["sha256"] = expected_sha256
                    files.append(entry)
                software_entry = {
                    "asset_policy": spec.asset_policy,
                    "asset_source": spec.asset_source,
                    "asset_urls": (
                        [PROTENIX_ASSET_URLS[rel_path] for rel_path in protenix_asset_rel_paths]
                        if name == "protenix" else list(spec.asset_urls)
                    ),
                    "license_id": spec.license_id,
                    "revision": spec.revision,
                    "requires": list(spec.requires),
                    "host_envs": list(spec.host_envs),
                    "submodules": list(spec.submodules),
                    "ready": (
                        not files
                        and spec.asset_policy in {"container", "bundled-build", "bundled-binary"}
                    )
                    or (
                        not files and name in {*SYSTEM_SMOKE_PROGRAMS, "hmmer"}
                        and container_identity is not None
                        and container_identity.get("import_smoke_passed") is True
                    )
                    or (bool(files) and all(item["ready"] for item in files)),
                    "resources": files,
                }
                if name == "opendde":
                    software_entry["asset_urls"] = [
                        OPENDDE_ASSETS[rel_path][0] for rel_path in opendde_asset_rel_paths
                    ]
                variant = (selected_asset_variants or {}).get(name)
                if name == "surfpro" and variant is not None:
                    url, exact_size, expected_sha256 = SURFPRO_ASSETS[variant]
                    software_entry["selected_asset"] = {
                        "variant": variant,
                        "url": url,
                        "size": exact_size,
                        "sha256": expected_sha256,
                    }
                payload["software"][name] = software_entry
            payload["installed"] = sorted(
                name
                for name, entry in payload["software"].items()
                if isinstance(entry, dict) and entry.get("ready") is True
            )
            _write_json(path, payload)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    print(f"Wrote software manifest: {path}")


def _run_host_env_setup(
    args: argparse.Namespace,
    *,
    root: Path,
    only_envs: Iterable[str] | None = None,
    env_overrides: dict[str, Path | None] | None = None,
    spec: Path | None = None,
) -> None:
    if not args.setup_host_envs:
        return
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "installation" / "env_setup.py"),
        "--root-prefix",
        str(root),
        "--profile",
        args.host_env_profile,
        "--jobs",
        str(args.host_env_jobs),
    ]
    if args.host_env_yes:
        cmd.append("-y")
    if spec is not None:
        cmd.extend(["--spec", str(spec)])
    if args.clone_root:
        cmd.extend(["--clone-root", str(_expand(args.clone_root))])
    if args.host_env_skip_commands:
        cmd.append("--skip-commands")
    selected_envs = tuple(only_envs) if only_envs is not None else None
    if selected_envs == ():
        print("No selected software requires a host environment; skipped env_setup.py.")
        return
    if selected_envs:
        cmd.extend(["--only", ",".join(selected_envs)])
    original_env = {key: os.environ.get(key) for key in (env_overrides or {})}
    try:
        for key, value in (env_overrides or {}).items():
            if value is not None:
                os.environ[key] = str(value)
        _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _clean_dedicated_bootstrap_cache(root: Path, *, dry_run: bool) -> None:
    envs_root = root / "envs"
    if not envs_root.is_dir():
        return
    environments = {
        path.name
        for path in envs_root.iterdir()
        if path.is_dir() or path.is_symlink()
    }
    if environments != {APPTAINER_BOOTSTRAP_ENV}:
        return
    package_cache = root / "pkgs"
    micromamba = root / ".bin" / "micromamba"
    if not micromamba.is_file():
        system_micromamba = shutil.which("micromamba")
        if system_micromamba:
            micromamba = Path(system_micromamba)
    if not package_cache.is_dir() or not micromamba.is_file():
        return
    try:
        package_cache.resolve().relative_to(root.resolve())
    except ValueError:
        raise SystemExit(
            f"Refusing to clean package cache outside bootstrap root: {package_cache}"
        )
    cmd = [
        str(micromamba),
        "--root-prefix",
        str(root),
        "clean",
        "--all",
        "--force-pkgs-dirs",
        "--yes",
    ]
    if dry_run:
        _run(cmd, dry_run=True)
        return
    lock_path = _apptainer_env_lock_path(root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_handle:
        _acquire_apptainer_env_lock(lock_handle, lock_path)
        try:
            _run(cmd, dry_run=False)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _ensure_runtime_cache(root: Path) -> Path:
    runtime_cache = root / "cache" / "runtime"
    for _, dirname in RUNTIME_CACHE_DIRS:
        (runtime_cache / dirname).mkdir(parents=True, exist_ok=True)
    return runtime_cache


def _validate_runner_bind_sources(binds: Iterable[str]) -> None:
    missing = []
    for bind in binds:
        host_path = Path(bind.partition(":")[0])
        if not host_path.exists():
            missing.append(str(host_path))
    if missing:
        raise SystemExit(
            "Runner bind source missing after bootstrap cleanup: "
            + ", ".join(sorted(set(missing)))
        )


def _ensure_haddock3_from_wheel(
    *,
    root: Path,
    wheel: Path | None,
    dry_run: bool,
) -> Path | None:
    if wheel is None:
        return None
    _require_path(wheel, label="HADDOCK3 wheel")
    env_prefix = root / "envs" / "haddock3"
    haddock3_bin = env_prefix / "bin" / "haddock3"
    if haddock3_bin.exists():
        return haddock3_bin

    micromamba = shutil.which("micromamba")
    if not micromamba:
        micromamba = _bootstrap_micromamba(root / ".bin", dry_run=dry_run)
    _run(
        [
            micromamba,
            "create",
            "-y",
            "-n",
            "haddock3",
            "--root-prefix",
            str(root),
            "-c",
            "conda-forge",
            "python=3.11",
            "pip",
        ],
        dry_run=dry_run,
    )
    _run(
        [
            micromamba,
            "run",
            "-n",
            "haddock3",
            "--root-prefix",
            str(root),
            "python",
            "-m",
            "pip",
            "install",
            str(wheel),
        ],
        dry_run=dry_run,
    )
    if not dry_run:
        _require_path(haddock3_bin, label="HADDOCK3 installed binary", executable=True)
    return haddock3_bin


def _validated_overlay_args(sif: Path, overlays: list[Path], backend: str, *, base_manifest=None) -> list[str]:
    if not overlays:
        return []
    if backend != "apptainer":
        raise SystemExit("Overlay layers require --runner-backend apptainer.")
    from overlay_layers import validate_and_build_overlay_args

    try:
        return validate_and_build_overlay_args(sif, overlays, base_manifest=base_manifest)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Invalid overlay layers: {exc}") from exc


def _write_site_profile(
    path: Path,
    *,
    profile: str,
    apptainer_bin: str,
    sif: Path,
    runner: Path,
    binds: list[str],
    env_defaults: dict[str, str],
    env_prepends: list[tuple[str, str]],
    container_repo_root: str,
    container_python: str,
    use_nv: bool,
    runner_backend: str,
    docker_bin: str | None,
    docker_image: str,
    overlays: Iterable[Path] = (),
    dry_run: bool = False,
) -> None:
    if dry_run:
        print(f"+ write site profile {path}")
        return
    payload = {
        "schema_version": 1,
        "profile": profile,
        "apptainer_bin": apptainer_bin,
        "runner_backend": runner_backend,
        "docker_bin": docker_bin,
        "docker_image": docker_image,
        "sif": str(sif),
        "runner": str(runner),
        "container_repo_root": container_repo_root,
        "container_python": container_python,
        "use_nv": use_nv,
        "binds": binds,
        "env_defaults": env_defaults,
        "env_prepends": [{"key": key, "value": value} for key, value in env_prepends],
    }
    if "GH_WEIGHT_AF3" in env_defaults:
        payload["af3_install_scope"] = af3_install_scope()
    overlay_paths = [str(_expand(item)) for item in overlays]
    if overlay_paths:
        payload["overlays"] = overlay_paths
    _write_json(path, payload)
    print(f"Wrote site profile: {path}")


def _write_runner_from_profile(profile_path: Path, *, dry_run: bool) -> None:
    if dry_run:
        print(f"+ write runner from profile {profile_path}")
        return
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import apptainer_build

    overlays = profile.get("overlays", [])
    if not isinstance(overlays, list) or any(not isinstance(item, str) or not item for item in overlays):
        raise SystemExit("Site profile overlays must be a list of paths.")
    sif_path = profile["sif"]
    overlay_options = {}
    if overlays:
        sif_path = _expand(sif_path)
        overlay_options["overlay_args"] = _validated_overlay_args(
            sif_path, [_expand(item) for item in overlays],
            profile.get("runner_backend", "apptainer"),
            base_manifest=_expand(profile["base_manifest"]) if profile.get("base_manifest") else None,
        )

    apptainer_build.write_python_runner(
        profile["runner"],
        apptainer=profile["apptainer_bin"],
        runner_backend=profile.get("runner_backend", "apptainer"),
        docker_bin=profile.get("docker_bin") or "docker",
        docker_image=profile.get("docker_image") or apptainer_build.DEFAULT_DOCKER_APPTAINER_IMAGE,
        sif_path=sif_path,
        container_repo_root=profile["container_repo_root"],
        binds=profile["binds"],
        env_defaults=profile["env_defaults"],
        env_prepends=[(x["key"], x["value"]) for x in profile["env_prepends"]],
        container_python=profile["container_python"],
        use_nv=bool(profile["use_nv"]),
        **overlay_options,
    )


def _resolve_install_software(values: Iterable[str], *, layered: bool) -> tuple[str, ...]:
    tokens = tuple(token.strip().lower() for value in values for token in value.split(",") if token.strip())
    if not layered and "layered-all" in tokens:
        raise ValueError("layered-all requires --runner-backend layered-host.")
    if layered:
        from installation.layered_runtime import canonical_layer_software, load_layered_catalog

        tokens = tuple(canonical_layer_software(token) for token in tokens)
        if "layered-all" in tokens:
            compatible = tuple(
                name for name, spec in load_layered_catalog(REPO_ROOT).items()
                if spec["classification"] in {"thin_layer", "base_v1_consolidated", "bundled_tool"}
                and name != "pyrosetta"
            )
            tokens = tuple(name for token in tokens for name in (compatible if token == "layered-all" else (token,)))
    expanded = tuple(
        name for token in tokens for name in
        (SOFTWARE_PROFILES["protein"] if token == "protein" else (token,))
    )
    return resolve_software(expanded)


def _validate_layered_flags(args):
    for name in (
        "sif", "from_sif", "fakeroot", "fakeroot_bin", "remote", "skip_build", "no_nv",
        "apptainer_bin", "container_build_cache", "oci_base_archive", "overlay_layer",
        "extra_bind", "runner", "site_profile", "host_env_skip_commands", "srun",
        "prepend_env", "docker_bin", "docker_base_image", "software_manifest",
        "rapidock_python", "rapidock_repo", "rapidock_weights", "surfdesign_python",
        "surfdesign_repo", "surfdesign_experiment", "surfpro_python", "surfpro_repo",
        "surfpro_msms", "surfpro_pdb_to_xyzrn", "surfpro_checkpoint", "submodule_set",
        "dplm_python", "dplm_repo", "nampnn_python", "nampnn_repo", "rpxdock_repo",
        "rpxdock_python", "willutil_repo", "esmfold2_python", "opendde_python",
        "af3_ccd_pickle", "af3_chemical_component_sets_pickle",
        "doctor_task", "haddock3_wheel", "rosetta_root", "host_env_yes",
    ):
        if getattr(args, name, None):
            raise SystemExit(f"--{name.replace('_', '-')} is not supported with --runner-backend layered-host.")
    if args.surfpro_model != "cath42":
        raise SystemExit("--surfpro-model belongs to the existing SurfPro installation route, not layered-host.")
    if args.host_env_jobs != 1 or args.host_env_profile != "needed_softwares":
        raise SystemExit("--host-env-jobs and --host-env-profile configure the existing host recipe, not layered-host.")
    if (args.container_builder != "apptainer" or args.bootstrap_apptainer != "auto"
            or args.container_python != DEFAULT_CONTAINER_PYTHON
            or args.container_repo_root != DEFAULT_CONTAINER_REPO_ROOT):
        raise SystemExit("Container build and bootstrap options require a container backend.")
    if min(args.asset_download_jobs, args.submodule_jobs) < 1:
        raise SystemExit("Asset download and submodule job counts must be positive.")


# These are the existing native consumers' environment variables, not install destinations.
_LAYERED_SITE_PATHS = {
    "mol1": ("GH_MOL1_PYTHON", "GH_MOL1_REPO", "MOL_ROOT_DIR"),
    "rf3": ("GH_RF3_PYTHON", "GH_RF3_REPO", "GH_WEIGHT_RF3"),
    "rfd3": ("GH_RF3_PYTHON", "GH_RF3_REPO", "GH_WEIGHT_RFD3"),
    "rfd4": ("ASTROLABE_RFD4_PYTHON", "ASTROLABE_RFD4_SOURCE", "ASTROLABE_RFD4_MODEL"),
    "nupack": ("GH_NUPACK_SITE_PACKAGES",),
    "carbondesign": ("GH_CARBONDESIGN_REPO",),
    "rosetta": ("GH_MOLFILE_TO_PARAMS",),
    "ananas": ("GH_ANANAS",),
    "haddock3": ("GH_HADDOCK3_BIN",),
    "autodock-gpu": ("GH_AUTODOCK_GPU", "GH_AUTOGRID4"),
    "vdm_ligand": ("GH_VDM_LIGAND_LIBRARY",),
    "vdm_pair": ("GH_VDM_PAIR_LIBRARY",),
}


def _layered_site_tools(groups, args, provided):
    paths = {
        "GH_RF3_PYTHON": args.rf3_python, "GH_RF3_REPO": args.rf3_repo,
        "GH_WEIGHT_RF3": args.rf3_checkpoint, "GH_WEIGHT_RFD3": args.rfd3_checkpoint,
        "GH_NUPACK_SITE_PACKAGES": args.nupack_site_packages, "GH_CARBONDESIGN_REPO": args.carbondesign_repo,
        "GH_MOLFILE_TO_PARAMS": args.molfile_to_params, "GH_ANANAS": args.ananas_bin,
        "GH_HADDOCK3_BIN": args.haddock3_bin, "GH_AUTODOCK_GPU": args.autodock_gpu,
        "GH_AUTOGRID4": args.autogrid4_bin,
    }
    for name, spec in groups.items():
        expected = _LAYERED_SITE_PATHS.get(name, ())
        supplied = {
            key: Path(os.path.abspath(os.path.expanduser(os.path.expandvars(raw))))
            for key in expected if (raw := paths.get(key) or provided.get(key) or os.environ.get(key))
        }
        def usable(key):
            path = supplied.get(key)
            if path is None:
                return False
            if key.endswith(("_PYTHON", "_BIN")) or key in {"GH_ANANAS", "GH_AUTODOCK_GPU", "GH_AUTOGRID4"}:
                return path.is_file() and os.access(path, os.X_OK)
            if key.startswith("GH_WEIGHT_RF") or key == "GH_MOLFILE_TO_PARAMS":
                return path.is_file()
            return path.exists()

        missing = [key for key in expected if not usable(key)]
        if expected and not missing:
            provided.update({key: str(path) for key, path in supplied.items()})
            spec.update(status="site-configured", site_paths={key: str(path) for key, path in supplied.items()})
        else:
            spec.update(status="not-installed", missing_site_paths=missing)


def _install_layered_host(
    args: argparse.Namespace, selected: tuple[str, ...], *, selection: dict | None, argv: list[str],
) -> int:
    """Compose one install from the Track 1 builders and the host export spec."""
    from installation import env_setup, layered_runtime
    from containers import overlay_layers

    preview = args.dry_run or args.plan or args.json
    root = _expand(args.root)
    from installation import qualified_setup
    groups = layered_runtime.plan_layered_software(selected, repo_root=REPO_ROOT)
    consolidated = groups["base_v1_consolidated"]
    tools = {spec["tool"]: spec for group in ("base_v1_thin_layers", "base_v2_thin_layers")
             for spec in groups[group].values()}
    bases = sorted({spec["assigned_base"] for spec in (*consolidated.values(), *tools.values())})
    if args.prepare_base:
        from installation import locked_archives
        lock_base = args.prepare_base
        if args.prepare_base == "pose-free-cli":
            if not {"gemmi", "biotite"} <= set(selected):
                raise SystemExit("pose-free-cli requires --software gemmi,biotite.")
            lock_base = "base-v1"
        release_owner = {"opendde-v2-deps": "opendde-v2", "esmfold2-release-deps": "esmfold2"}.get(lock_base)
        if release_owner:
            if release_owner not in selected or not args.download_cache:
                raise SystemExit(f"{lock_base} requires --software {release_owner} and a dedicated --download-cache")
            spec = {"lock_file": REPO_ROOT / "container/layers" / (lock_base + ".lock"), "python_version": "3.12"}
            return locked_archives.prepare(args, spec, root, _expand(args.download_cache), REPO_ROOT, preview or args.preflight)
        if lock_base not in bases or not args.download_cache:
            raise SystemExit("--prepare-base requires a selected consumer and a dedicated --download-cache.")
        if args.download_budget_bytes is not None and args.download_budget_bytes < 0:
            raise SystemExit("--download-budget-bytes cannot be negative.")
        return locked_archives.prepare(args, layered_runtime.load_base_spec(lock_base, repo_root=REPO_ROOT),
                                       root, _expand(args.download_cache), REPO_ROOT, preview or args.preflight)
    if args.download_budget_bytes is not None:
        raise SystemExit("--download-budget-bytes is enforced by --prepare-base, not a full install.")
    managed = set(consolidated) | set(groups["base_v1_thin_layers"]) | set(groups["base_v2_thin_layers"])
    managed.update(groups["bundled_tools"])
    site = groups["isolated_external"] | groups["manual_or_licensed"]
    provided = dict(_parse_assignment(raw, "--env-default") for raw in args.env_default)
    if any(re.search(r"TOKEN|PASSWORD|SECRET|CREDENTIAL|API_KEY|AUTHORIZATION", key, re.I) for key in provided):
        raise SystemExit("Do not supply credentials via --env-default; installation receipts persist site settings.")
    reserved = {"PYTHONPATH", "PYTHONHOME", "ASTROLABE_AF3_PYTHON"} & provided.keys()
    if "esmfold2" in tools:
        reserved |= {"GH_ESMFOLD2_1_MODEL_SNAPSHOT", "ESMCFOLD_CCD_PATH", "GH_ESMFOLD2_PYTHON"} & provided.keys()
    if reserved:
        raise SystemExit(f"Layered host manages the interpreter boundary for {', '.join(sorted(reserved))}.")
    _layered_site_tools(site, args, provided)
    v2_data = _expand(args.opendde_v2_assets) if args.opendde_v2_assets else None
    if v2_data is not None:
        if "opendde-v2" not in site:
            raise SystemExit("--opendde-v2-assets requires selected software opendde-v2.")
        site["opendde-v2"].update(status="managed-isolated", data=str(v2_data))
    build_v2 = v2_data is not None
    if build_v2 and {"GH_OPENDDE_PYTHON", "OPENDDE_ROOT_DIR"} & provided.keys():
        raise SystemExit("Do not override managed OpenDDE paths with --env-default.")
    if args.libgfortran3:
        directory = _expand(args.libgfortran3)
        _require_path(directory / "libgfortran.so.3", label="libgfortran.so.3")
        current = provided.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", ""))
        provided["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(directory), current)))
    external_assets = {}
    if "proton_pottsmpnn" in managed:
        weights_raw = (
            provided.get("GH_WEIGHT_PROTON_POTTSMPNN")
            or os.environ.get("GH_WEIGHT_PROTON_POTTSMPNN")
        )
        weights = Path(os.path.abspath(os.path.expanduser(os.path.expandvars(
            weights_raw or REPO_ROOT / "vendor/proton_pottsmpnn/checkpoints"
        ))))
        hbplus_raw = provided.get("GH_PROTON_POTTSMPNN_HBPLUS") or os.environ.get("GH_PROTON_POTTSMPNN_HBPLUS")
        hbplus = (
            Path(os.path.abspath(os.path.expanduser(os.path.expandvars(hbplus_raw))))
            if hbplus_raw else None
        )
        missing = []
        if not weights.is_dir() or not any(weights.iterdir()):
            missing.append("GH_WEIGHT_PROTON_POTTSMPNN")
        if hbplus is None or not hbplus.is_file() or not os.access(hbplus, os.X_OK):
            missing.append("GH_PROTON_POTTSMPNN_HBPLUS")
        if "GH_WEIGHT_PROTON_POTTSMPNN" in provided:
            provided["GH_WEIGHT_PROTON_POTTSMPNN"] = str(weights)
        if "GH_PROTON_POTTSMPNN_HBPLUS" in provided and hbplus is not None:
            provided["GH_PROTON_POTTSMPNN_HBPLUS"] = str(hbplus)
        external_assets["proton_pottsmpnn"] = {
            "status": "configured" if not missing else "missing",
            "weights": str(weights), "hbplus": str(hbplus) if hbplus else None,
            "missing": missing,
        }
    if set(args.site_software) - site.keys():
        raise SystemExit("--site-software on layered-host must name selected external or manual software.")
    accepted = {license_id.strip().lower() for raw in args.accept_license for license_id in raw.split(",")
                if license_id.strip()}
    known_licenses = {spec.license_id.lower() for spec in SOFTWARE.values() if spec.license_id}
    if accepted - known_licenses:
        raise SystemExit(f"Unknown license IDs: {', '.join(sorted(accepted - known_licenses))}")
    configured_site = {name for name, spec in site.items() if spec["status"] == "site-configured"}
    licensed = (managed | configured_site | ({"opendde-v2"} if build_v2 else set())) & SOFTWARE.keys()
    required = {SOFTWARE[name].license_id.lower() for name in licensed
                if SOFTWARE[name].license_id and SOFTWARE[name].license_id != "af3-terms"}
    missing_licenses = sorted(required - accepted)
    af3_weights, _ = _expand_arg_or_env(args.af3_weights or provided.get("GH_WEIGHT_AF3"), "GH_WEIGHT_AF3")
    missing_af3 = "alphafold3" in tools and not (
        af3_weights is not None and (af3_weights / "af3.bin").is_file()
    )
    source_paths = sorted({path for spec in (*consolidated.values(), *tools.values()) for path in spec["submodules"]})
    cache = _expand(args.download_cache) if args.download_cache else None
    uv_cache = cache / "uv" if cache else root / ".uv-cache"
    bin_dir = cache / "bin" if cache else root / ".bin"
    hf = (_expand_arg_or_env(args.hf_cache or provided.get("HF_HOME"), "HF_HOME")[0]
          or (cache or root) / "cache/huggingface")
    hf_source = _expand(args.hf_source_cache) if args.hf_source_cache else None
    if hf_source and any(path.resolve().is_relative_to(hf_source) for path in (root, cache or root, hf)):
        raise SystemExit("--hf-source-cache must be separate from writable install and cache paths.")
    files = list(qualified_setup.model_files(selected, af3_weights, hf_source or hf, v2_data, OPENDDE_ASSETS))
    pyro_wheel = args.pyrosetta_wheel or os.environ.get("GH_PYROSETTA_WHEEL")
    build_cache = (cache or root) / "cache/layered-build"
    if "pyrosetta" in managed:
        expected_wheel = (_expand(pyro_wheel) if pyro_wheel else
                          build_cache / "wheels/pyrosetta" / PYROSETTA_WHEEL_NAME)
        files.append(("pyrosetta", PYROSETTA_WHEEL_NAME, expected_wheel,
                      (PYROSETTA_WHEEL_SIZE, PYROSETTA_ALLOWED_SHA256)))
    inventory = qualified_setup.inventory(files)
    wheelhouse = _expand(args.wheelhouse) if args.wheelhouse else None
    if wheelhouse and not wheelhouse.is_dir():
        raise SystemExit(f"Wheelhouse is not a directory: {wheelhouse}")
    wheel_args = ["--find-links", str(wheelhouse)] if wheelhouse else []
    base_manifests = {name: str(root / "bases" / name / "base-manifest.json") for name in bases}
    layer_manifests = {name: str(root / "envs" / name / "layer-manifest.json") for name in tools}
    install_args = argv[:argv.index("--command")] if "--command" in argv else argv
    command_args = argv[len(install_args):]
    record = {
        "schema_version": 1, "backend": "layered-host", "source": str(REPO_ROOT), "root": str(root),
        "status": "planned", "software": list(selected), "inference_executed": False,
        "argv": [sys.executable, __file__, *[arg for arg in install_args if arg not in ("--plan", "--dry-run", "--json")],
                 *command_args],
        "layered_plan": {"bases": bases, **groups},
        "bases": bases, "thin_layers": {name: spec["assigned_base"] for name, spec in tools.items()},
        "consolidated_tools": sorted(consolidated), "isolated_external": groups["isolated_external"],
        "manual_or_licensed": groups["manual_or_licensed"], "submodules": source_paths,
        "base_inputs": {
            name: {key: str(value) if isinstance(value, Path) else value
                   for key, value in layered_runtime.load_base_spec(name, repo_root=REPO_ROOT).items()
                   if key in {"lock_file", "core_file", "python_version", "python_platform", "extra_index_urls"}}
            for name in bases
        },
        "preflight": {
            "af3_install_scope": af3_install_scope(),
            "model_files": inventory, "install_filesystem": qualified_setup.filesystem(root),
            "cache_filesystem": qualified_setup.filesystem(cache or root),
            "wheelhouse": str(wheelhouse) if wheelhouse else None, "package_download_bytes": None,
            "package_size_note": "Unknown until package resolution; installed packages are not wheel archives.",
            "site_not_installed": sorted(name for name, spec in site.items() if spec["status"] == "not-installed"),
            "hf_source": str(hf_source) if hf_source else None,
        },
        "optional_software": {name: {"selected": name in selected, "license_id": SOFTWARE[name].license_id}
                              for name in ("pyrosetta", "rosetta")},
        "host_recipe": str(REPO_ROOT / "config/third_party_envs.yaml"),
        "base_manifests": base_manifests, "layer_manifests": layer_manifests,
        "uv_cache_dir": str(uv_cache), "uv_bin": None,
        "licenses": {"accepted": sorted(accepted), "missing": missing_licenses},
        "af3_weights": str(af3_weights) if af3_weights else None,
        "af3_weights_missing": missing_af3, "assets": "skipped" if args.skip_assets else "selected",
        "external_assets": external_assets,
        "command_requirements": (selection or {}).get("command_requirements"),
    }
    pip_sources = [_expand(value) for value in args.pip_source_cache]
    if any(root.is_relative_to(source) or (cache or root).is_relative_to(source) for source in pip_sources):
        raise SystemExit("Read-only pip archive source overlaps the writable installation or cache.")
    wheels = qualified_setup.locked_wheel_inventory(record["base_inputs"], REPO_ROOT, pip_sources, wheelhouse)
    record["preflight"]["locked_wheels"] = wheels
    record["preflight"]["managed_asset_markers"] = _prepare_layered_host_assets(
        args, root=root, selected=managed, python=None, tools=tools, af3_weights=af3_weights,
        selection=selection or {}, provided=provided, inventory_only=True)
    record["preflight"]["source_checkouts"] = {
        path: "present-unverified" if (REPO_ROOT / path).is_dir() and any((REPO_ROOT / path).iterdir())
        else "missing" for path in source_paths
    }
    record["preflight"]["isolated_packages"] = {"opendde-v2": qualified_setup.V2_PACKAGES} if build_v2 else {}
    record["preflight"]["offline"] = args.offline
    if preview and not args.preflight:
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0
    blockers = []
    if missing_licenses:
        blockers.append("Explicit license acceptance required: " + ", ".join(
            f"--accept-license {license_id}" for license_id in missing_licenses))
    if missing_af3 and (af3_weights is not None or not args.allow_missing_af3):
        blockers.append("AlphaFold 3 requires --af3-weights containing authorized af3.bin.")
    if "opendde-v2" in selected and not build_v2 and "opendde" not in selected:
        blockers.append("Supply --opendde-v2-assets with the authorized 2.0.0 general-purpose weights.")
    if not args.skip_assets:
        for row in inventory:
            required = (row["software"] == "alphafold3" and not missing_af3 or
                        row["software"] == "opendde-v2" and build_v2 or
                        row["software"] == "pyrosetta" and pyro_wheel or
                        row["software"] in HF_SNAPSHOT_REQUIRED_FILES and hf_source)
            if required and row["status"] != "present-unverified":
                blockers.append(f"{row['software']}:{row['file']} {row['status']} at {row['path']}")
    if args.offline:
        unsupported = set(selected) - {"alphafold3", "esmfold2", "opendde-v2", "dalphaball"}
        if unsupported:
            blockers.append("Offline install not supported for: " + ", ".join(sorted(unsupported)))
        if not shutil.which(os.environ.get("ASTROLABE_UV_BIN") or "uv") and not (bin_dir / "uv").is_file() and (bases or build_v2):
            blockers.append("Offline install needs local uv (ASTROLABE_UV_BIN or PATH).")
        if "esmfold2" in selected and not args.skip_assets and any(
                row["status"] != "present-unverified" for row in inventory if row["software"] == "esmfold2"):
            blockers.append("Offline ESMFold2 requires the complete pinned snapshot and CCD.")
        if "alphafold3" in tools and not args.af3_components_cif:
            blockers.append("Supply --af3-components-cif to build AF3 without a CCD download.")
        if "base-v1" in bases and not (args.micromamba_archive or shutil.which("micromamba") or
                                       (cache and (cache / "bootstrap" / MICROMAMBA_ARCHIVE_NAME).is_file()) or
                                       (bin_dir / "micromamba").is_file()):
            blockers.append("Supply --micromamba-archive or an installed micromamba for offline base-v1.")
        for relative in source_paths:
            directory = REPO_ROOT / relative
            if not directory.is_dir() or not any(directory.iterdir()):
                blockers.append(f"Offline install requires initialized source: {relative}")
    if args.af3_components_cif and not _expand(args.af3_components_cif).is_file():
        blockers.append("Missing --af3-components-cif file.")
    if args.micromamba_archive and not _expand(args.micromamba_archive).is_file():
        blockers.append("Missing --micromamba-archive file.")
    if (bases or build_v2) and record["preflight"]["install_filesystem"]["device"] != record["preflight"]["cache_filesystem"]["device"]:
        blockers.append("Install root and writable download cache must be on the same filesystem for uv hardlinks.")
    if args.preflight:
        started = time.monotonic()
        for row, item in zip(inventory, files, strict=True):
            if row["status"] != "present-unverified" or item[3] is None:
                continue
            size, digest = item[3]
            # Read only: even checksum stamps stay out of the source and user caches.
            allowed = {digest} if isinstance(digest, str) else digest
            if _sha256_file(item[2]) not in allowed:
                row["status"] = "digest-mismatch"
                blockers.append(f"{item[0]}:{item[1]} content differs from the pinned release")
            else:
                row["status"] = "verified"
        blockers.extend(f"Unconfigured site dependency: {name}" for name in record["preflight"]["site_not_installed"])
        blockers.extend(f"Missing site input: {name}: {asset['missing']}" for name, asset in external_assets.items()
                        if asset["status"] != "configured")
        record.update(status="preflight-blocked" if blockers else "preflight-checked",
                      blockers=blockers, local_verify_seconds=time.monotonic() - started,
                      downloaded_bytes=0, package_resolution_executed=False)
        print(json.dumps(record, indent=2, sort_keys=True))
        return 1 if blockers else 0
    if blockers:
        sites = record["preflight"]["site_not_installed"]
        if sites:
            blockers.append("Unprovisioned site components: " + ", ".join(sites))
        raise SystemExit("\n".join(blockers))
    if record["command_requirements"] and record["command_requirements"]["unresolved"]:
        raise SystemExit("\n".join(record["command_requirements"]["unresolved"]))
    if record["command_requirements"]:
        _check_command_inputs(record["command_requirements"], dry_run=False)
    missing_site = [name for name, spec in site.items() if spec["status"] == "not-installed"]
    if missing_site and (selection is not None or not (managed or len(missing_site) < len(site))
                         or set(missing_site).intersection(args.site_software)):
        raise SystemExit("Layered host cannot provision selected site dependencies: " + "; ".join(
            f"{name}: {site[name]['guidance']}" for name in missing_site
        ))
    print(f"Preflight: {len(wheels['archives'])} matching local wheel archives; "
          f"unresolved package download bytes: unknown. Download cache: {cache or root}; "
          f"{record['preflight']['cache_filesystem']['available_bytes']} bytes available. "
          "Use --preflight for per-file and per-lock details.", flush=True)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    record_path = root / "assets/layered-host-install.json"
    with (root / ".layered-host-install.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"Another layered-host installation owns {root}.") from exc
        try:
            os.environ["GH_ASSET_VALIDATION_CACHE"] = str((cache or root) / "cache/validation")
            if args.offline:
                os.environ.update(UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", HF_HUB_OFFLINE="1",
                                  PIP_NO_INDEX="1", GIT_ALLOW_PROTOCOL="file")
            wheel_args.extend(qualified_setup.wheel_links(wheels["archives"], cache or root))
            verification_start = time.monotonic()
            if not args.skip_assets:
                qualified_setup.verify_local_models(
                    (item for item in files if item[0] not in {"alphafold3", "opendde-v2"} or
                     (item[0] == "alphafold3" and not missing_af3) or (item[0] == "opendde-v2" and build_v2)),
                    external_hub=hf_source is not None or args.offline)
            record.update(status="installing", local_verify_seconds=time.monotonic() - verification_start)
            _write_json(record_path, record)
            if bases and not (REPO_ROOT / ".git").exists():
                _prepare_source_archive(dry_run=False)
            if source_paths and not args.skip_submodules and args.setup_host_envs:
                _validate_submodule_indexes(dry_run=False, selected_paths=source_paths)
                _run(_submodule_update_command(submodule_set="runtime", depth=args.submodule_depth,
                     jobs=args.submodule_jobs, extra_paths=source_paths, selected_only=True), cwd=REPO_ROOT)
                _validate_submodule_indexes(dry_run=False, selected_paths=source_paths)
                _apply_vendor_patches(dry_run=False, selected_paths=source_paths)
            env_specs = env_setup._load_env_yaml(REPO_ROOT / "config/third_party_envs.yaml", resolve=False)
            specs = {spec["name"]: spec for spec in env_specs["layered_envs"]}
            install_start = time.monotonic()
            if bases or build_v2:
                uv_bin = layered_runtime.ensure_uv(bin_dir)
                record["uv_bin"] = str(uv_bin)
            if build_v2:
                if not args.setup_host_envs:
                    raise SystemExit("Managed OpenDDE v2 requires --setup-host-envs.")
                record["opendde_v2"] = qualified_setup.install_opendde_v2(root, uv_bin, uv_cache, wheel_args)
            if bases:
                if not args.setup_host_envs:
                    if args.force or not all(Path(path).is_file() for path in
                                              (*base_manifests.values(), *layer_manifests.values())):
                        raise SystemExit("--no-setup-host-envs requires existing base and layer manifests without --force.")
                context = {"root_prefix": root, "bin_dir": bin_dir, "clone_root": root / "repos",
                           "substitutions": {"ROOT_PREFIX": str(root), "REPO_ROOT": str(REPO_ROOT)}}
                build_specs, _ = env_setup._uv_build_specs([specs[name] for name in (*bases, *tools)], context)
                for base in bases:
                    options = build_specs[base]["options"] | {"uv_bin": uv_bin, "uv_cache_dir": uv_cache, "extra_uv_args": wheel_args}
                    options["local_wheels"] = {
                        item["pin"]: ((cache or root) / "locked-wheels" / item["sha256"] / item["wheel"], item["sha256"])
                        for item in wheels["archives"] if base in item["bases"]
                    }
                    if base == "base-v2" and "base-v1" in bases:
                        # The parent CLI is base-v1. Never rebuild a prepared
                        # numerical base just to add a second copy of the CLI.
                        previous = Path(base_manifests[base])
                        if previous.exists():
                            host_build = json.loads(previous.read_text())["host_build"]
                            if host_build.get("astrolabe_editable") is None:
                                options["install_astrolabe"] = False
                    if base == "base-v1":
                        if args.micromamba_archive:
                            options["micromamba_bin"] = qualified_setup.local_micromamba(
                                _expand(args.micromamba_archive), bin_dir, MICROMAMBA_ARCHIVE_SHA256)
                        elif args.offline and (bin_dir / "micromamba").is_file():
                            options["micromamba_bin"] = bin_dir / "micromamba"
                        elif cache and not shutil.which("micromamba"):
                            archive = cache / "bootstrap" / MICROMAMBA_ARCHIVE_NAME
                            if args.offline and not archive.is_file():
                                raise SystemExit(f"Missing local bootstrap archive {archive}")
                            _download_url(MICROMAMBA_URL, archive, minimum_size=5_000_000,
                                          expected_sha256=MICROMAMBA_ARCHIVE_SHA256, dry_run=False)
                            options["micromamba_bin"] = qualified_setup.local_micromamba(
                                archive, bin_dir, MICROMAMBA_ARCHIVE_SHA256)
                        options["mamba_offline"] = args.offline
                        if cache:
                            options["mamba_root"] = cache / "mamba"
                        options["install_rpxdock"] = "rpxdock" in managed
                        if "pyrosetta" in managed:
                            options["pyrosetta_wheel"] = (_validate_pyrosetta_wheel(_expand(pyro_wheel))
                                if pyro_wheel else _stage_pyrosetta_wheel_cache(
                                    root=root, build_cache=build_cache, wheel=None, dry_run=False))
                    overlay_layers.build_host_base_runtime(base, repo_root=REPO_ROOT, force=args.force, **options)
                for tool, spec in tools.items():
                    options = build_specs[tool]["options"] | {"uv_bin": uv_bin, "uv_cache_dir": uv_cache, "extra_uv_args": wheel_args}
                    if tool == "alphafold3" and args.af3_components_cif:
                        options["af3_components_cif"] = _expand(args.af3_components_cif)
                    overlay_layers.build_catalog_host_thin_layer(
                        tool, repo_root=REPO_ROOT, base_prefix=root / "bases" / spec["assigned_base"],
                        layer_prefix=root / "envs" / tool, force=args.force, **options,
                    )
            python = root / "bases" / bases[0] / "bin/python" if bases else Path(sys.executable).absolute()
            record["environment_install_seconds"] = time.monotonic() - install_start
            asset_start = time.monotonic()
            with qualified_setup.shared_asset_lock(cache):
                runtime_env, extra_exports = _prepare_layered_host_assets(
                    args, root=root, selected=managed, python=python, tools=tools, af3_weights=af3_weights,
                    selection=selection or {}, provided=provided,
                )
            record["asset_prepare_verify_seconds"] = time.monotonic() - asset_start
            if build_v2 and "opendde" not in tools:
                executable = record["opendde_v2"]["python"]
                runtime_env.update(GH_OPENDDE_PYTHON=executable, OPENDDE_ROOT_DIR=str(v2_data))
                extra_exports.update({"subprocess_envs.opendde.python_bin": executable, "weight_path.opendde": str(v2_data)})
            if not args.skip_import_smoke:
                _smoke_layered_host(root, bases, tools, consolidated, runtime_env)
            record.update(
                import_smoke=("skipped" if args.skip_import_smoke else "passed" if bases else "not-applicable"),
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
            )
            _publish_layered_host(root, bases, tools, specs, python, runtime_env, extra_exports, args, record)
            if bases:
                record["entry"] = qualified_setup.publish_root_entry(root, REPO_ROOT, python)
            incomplete_external = any(
                asset["status"] != "configured" for asset in external_assets.values()
            )
            record.update(status="partial" if (
                missing_site or missing_af3 or args.skip_assets or incomplete_external
            ) else "installed")
            _write_json(record_path, record)
        except BaseException as exc:
            record.update(status="failed", error=str(exc), error_type=type(exc).__name__)
            _write_json(record_path, record)
            if isinstance(exc, (OSError, ValueError, RuntimeError, subprocess.CalledProcessError)):
                raise SystemExit(str(exc)) from exc
            raise
    for name in missing_site:
        print(f"Not installed: {name}. {site[name]['guidance']}")
    print(f"Layered host: {record['status']}; receipt: {record_path}. Inference was not executed.")
    return 0


def _prepare_layered_host_assets(args, *, root, selected, python, tools, af3_weights, selection, provided,
                                 inventory_only=False):
    def path(option, env_key, default):
        return _expand_arg_or_env(getattr(args, option) or provided.get(env_key), env_key)[0] or default

    cache_base = _expand(args.download_cache) if args.download_cache else root
    assets = cache_base / "assets"
    af2 = _normalize_af2_data_dir(str(path("af2_params", "GH_WEIGHT_AF2", assets / "alphafold2")))
    ligand = path("ligandmpnn_params", "GH_WEIGHT_LIGANDMPNN", assets / "ligandmpnn")
    protenix = path("protenix_assets", "PROTENIX_ROOT_DIR", assets / "protenix")
    boltz = path("boltz_cache", "GH_WEIGHT_BOLTZ", assets / "boltz")
    chai = path("chai_cache", "CHAI_DOWNLOADS_DIR", assets / "chai1")
    torch = path("torch_cache", "TORCH_HOME", cache_base / "cache/torch")
    hf = path("hf_cache", "HF_HOME", cache_base / "cache/huggingface")
    rhofold = path("rhofold_assets", "GH_RHOFOLD_CHECKPOINT", assets / "rhofold/checkpoint.pt")
    if rhofold.is_dir() or rhofold.suffix not in {".pt", ".pth", ".ckpt"}:
        rhofold /= "checkpoint.pt"
    opendde = path("opendde_assets", "OPENDDE_ROOT_DIR", assets / "opendde")
    protenix_paths = {
        relative: _expand(provided.get(key) or os.environ[key])
        for relative, key in PROTENIX_ENV_BY_REL_PATH.items() if provided.get(key) or os.environ.get(key)
    }
    protenix_files = tuple(
        name for name, key in PROTENIX_CONFIG_BY_REL_PATH.items()
        if not selection or key in selection.get("required_env_keys", ())
    )
    opendde_files = OPENDDE_ASSET_REL_PATHS
    runtime = {
        "PYTHONNOUSERSITE": "1", "PYTHONPATH": "",
        "MPLCONFIGDIR": str(root / "cache/matplotlib"), "NUMBA_CACHE_DIR": str(root / "cache/numba"),
        "JAX_COMPILATION_CACHE_DIR": str(root / "cache/jax"),
        "XDG_CACHE_HOME": str(root / "cache/xdg"), "TORCH_HOME": str(torch), "HF_HOME": str(hf),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
    }
    for option, key in (
        ("fpocket_bin", "GH_FPOCKET"), ("hmmer_bin_dir", "GH_HMMER_DIR"),
        ("dssp_bin", "GH_DSSP"), ("usalign_bin", "GH_USALIGN"), ("obabel_bin", "GH_OBABEL"),
        ("vina_bin", "GH_VINA"), ("meeko_python", "GH_MEEKO_PYTHON"),
        ("meeko_pythonpath", "GH_MEEKO_PYTHONPATH"),
    ):
        if value := getattr(args, option):
            runtime[key] = str(Path(os.path.expandvars(os.path.expanduser(value))).absolute())
    tool_assets = {
        "alphafold2": ("GH_WEIGHT_AF2", af2, "weight_path.alphafold"),
        "ligandmpnn": ("GH_WEIGHT_LIGANDMPNN", ligand, "weight_path.ligandmpnn"),
        "boltz": ("GH_WEIGHT_BOLTZ", boltz, "weight_path.boltz"),
        "chai1": ("CHAI_DOWNLOADS_DIR", chai, None),
        "rhofold": ("GH_RHOFOLD_CHECKPOINT", rhofold, "rhofold.checkpoint"),
        "opendde": ("OPENDDE_ROOT_DIR", opendde, "weight_path.opendde"),
        "protenix": ("PROTENIX_ROOT_DIR", protenix, None),
    }
    runtime.update({env: str(target) for name, (env, target, _) in tool_assets.items() if name in selected})
    if "alphafold3" in selected and af3_weights is not None:
        runtime["GH_WEIGHT_AF3"] = str(af3_weights)
    if "alphafold3" in tools:
        runtime["ASTROLABE_AF3_PYTHON"] = str(root / "envs/alphafold3/bin/python")
        runtime["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
    if "esmfold2" in tools:
        runtime["GH_ESMFOLD2_PYTHON"] = str(root / "envs/esmfold2/bin/python")
        runtime["GH_ESMFOLD2_ESM_REPO"] = str(REPO_ROOT / "vendor/biohub_esm")
    if "protenix" in selected:
        for relative, key in PROTENIX_ENV_BY_REL_PATH.items():
            runtime[key] = str(_protenix_asset_path(protenix, relative, protenix_paths))
    for name, key in (("esm3", "GH_ESM3_MODEL_SNAPSHOT"), ("dplm", "GH_DPLM_MODEL_SNAPSHOT"),
                      ("esmfold2", "GH_ESMFOLD2_1_MODEL_SNAPSHOT")):
        if name in selected:
            runtime[key] = str(hf_runtime_snapshot_path(hf, name))
    if "esmfold2" in selected:
        runtime["ESMCFOLD_CCD_PATH"] = str(hf_runtime_snapshot_path(hf, "esmfold2-ccd") / "ccd.pkl")
    if inventory_only or not args.skip_assets:
        markers = _asset_markers(
            af3_weights=af3_weights, af2_data_dir=af2, ligandmpnn_dir=ligand, protenix_dir=protenix,
            protenix_env_paths=protenix_paths, boltz_cache=boltz, chai_cache=chai, torch_cache=torch,
            rapidock_weights=None, surfdesign_python=None, surfdesign_repo=None, surfdesign_experiment=None,
            surfpro_python=None, surfpro_repo=None, surfpro_msms=None, surfpro_pdb_to_xyzrn=None, surfpro_checkpoint=None,
            hf_cache=hf, rhofold_checkpoint=rhofold, opendde_assets=opendde, rf3_checkpoint=None,
            rfd3_checkpoint=None, carbondesign_repo=None, rosetta_root=None, molfile_to_params=None,
            haddock3_bin=None, autodock_gpu=None, autogrid4_bin=None, ananas_bin=None,
            protenix_asset_rel_paths=protenix_files, opendde_asset_rel_paths=opendde_files,
        )
        if inventory_only:
            return {
                name: [{"path": str(marker), "present": _marker_ready(marker)} for marker in markers.get(name, [])]
                for name in sorted(selected)
            }
        _preflight_hf_credentials(
            selected=selected, markers=markers, hf_cache=hf, download_assets=not (args.hf_source_cache or args.offline), dry_run=False,
        )
        _download_public_assets(
            root=root, af2_data_dir=af2, ligandmpnn_dir=ligand, protenix_dir=protenix,
            protenix_env_paths=protenix_paths, protenix_asset_rel_paths=protenix_files,
            rhofold_checkpoint=rhofold, opendde_assets=opendde, opendde_asset_rel_paths=opendde_files,
            selected=selected, jobs=args.asset_download_jobs, dry_run=False,
        )
        for name in sorted(selected & (CONTAINER_PREFETCH_SOFTWARE | HOST_PREFETCH_SOFTWARE)):
            if name in ("esm2", "esmif", "esmfold", "esm3", "dplm", "esmfold2", "boltz", "chai1"):
                layer = "esmif" if name == "esm2" else name
                executable = root / "envs" / layer / "bin/python" if layer in tools else python
                _run_prefetch_command(
                    args, python=executable, selected=(name,), boltz_cache=boltz, chai_cache=chai,
                    torch_cache=torch, hf_cache=hf, container_paths=False,
                )
        validation_set = selected - {"alphafold3"} if af3_weights is None else selected
        _validate_selected_assets(
            validation_set, markers, protenix_asset_rel_paths=protenix_files, opendde_asset_rel_paths=opendde_files,
        )
        if "af3-turboab" in selected:
            databases = selection.get("turboab_databases", {})
            if provided.get("ASTROLABE_TURBOAB_DB"):
                if databases:
                    databases = {
                        name: {**database, "path": database.get("path") or provided["ASTROLABE_TURBOAB_DB"]}
                        for name, database in databases.items()
                    }
                else:
                    from astrolabe.evaluators.af3_turboab_assets import SUBSETS

                    databases = {"site": {"path": provided["ASTROLABE_TURBOAB_DB"], "subsets": SUBSETS}}
            binds, defaults, _ = _prepare_turboab_databases(
                root, databases, clone_root=args.clone_root, dry_run=False,
            )
            for key, destination in defaults.items():
                runtime[key] = next(
                    bind.removesuffix(f":{destination}:ro") for bind in binds if bind.endswith(f":{destination}:ro")
                )
    runtime.update(provided)
    extra_exports = {key: runtime[env] for name, (env, _, key) in tool_assets.items() if key and name in selected}
    if "GH_WEIGHT_AF3" in runtime:
        extra_exports["weight_path.alphafold3"] = runtime["GH_WEIGHT_AF3"]
    if "protenix" in selected:
        for relative, key in PROTENIX_CONFIG_BY_REL_PATH.items():
            extra_exports[key] = runtime[PROTENIX_ENV_BY_REL_PATH[relative]]
    if "dalphaball" in selected:
        source = Path(runtime.get("GH_DALPHABALL") or os.environ.get("GH_DALPHABALL")
                      or REPO_ROOT / "astrolabe/assets/DAlphaBall.gcc").expanduser().absolute()
        _require_path(source, label="DAlphaBall executable", executable=True)
        target = root / "tools/DAlphaBall.gcc"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            staged = Path(staging) / target.name
            shutil.copy2(source, staged)
            os.replace(staged, target)
        runtime["GH_DALPHABALL"] = str(target)
    return runtime, extra_exports


def _smoke_layered_host(root, bases, tools, consolidated, runtime_env):
    env = ["env", "-u", "PYTHONPATH", "-u", "PYTHONHOME", "CUDA_VISIBLE_DEVICES=", "JAX_PLATFORMS=cpu"]
    env.extend(f"{key}={value}" for key, value in runtime_env.items() if key != "PYTHONPATH")
    for base in bases:
        modules = {"numpy", "torch"}
        manifest = json.loads((root / "bases" / base / "base-manifest.json").read_text())
        if base == bases[0] or manifest.get("host_build", {}).get("astrolabe_editable"):
            modules.add("astrolabe")
        if base == "base-v1":
            modules.update({module for name in consolidated for module in SOFTWARE_IMPORT_SMOKE_MODULES.get(name, ())})
            modules.add("jax")
            if "rpxdock" in consolidated:
                modules.update(("rpxdock", "willutil"))
            base_receipt = json.loads((root / "bases" / base / "base-manifest.json").read_text())
            if "triton" in base_receipt["core_packages"]:
                _run([*env, str(root / "bases" / base / "bin/python"), "-I", "-c",
                      "import importlib.metadata as m; assert m.version('triton') == '3.3.1'"],
                     cwd=REPO_ROOT)
        _run([*env, str(root / "bases" / base / "bin/python"), "-I", "-c",
              "import " + ", ".join(sorted(modules))], cwd=REPO_ROOT)
    for name in tools:
        modules = SOFTWARE_IMPORT_SMOKE_MODULES.get(name, {
            "dplm": ("byprot", "torch"), "esmfold2": ("esm.models.esmfold2", "torch"),
            "opendde": ("opendde", "torch"), "proton_pottsmpnn": ("foundry", "torch"),
        }.get(name, ("torch",)))
        _run([*env, str(root / "envs" / name / "bin/python"), "-I", "-c",
              "import " + ", ".join(modules)], cwd=REPO_ROOT)
        if name == "alphafold3":
            _run([*env, str(root / "envs" / name / "bin/python"), "-I", "-c",
                  "import importlib.metadata as m; from triton.runtime.jit import JITFunction; "
                  "assert m.version('triton') == '3.1.0'; assert hasattr(JITFunction, '_get_config')"],
                 cwd=REPO_ROOT)


def _publish_layered_host(root, bases, tools, specs, python, runtime_env, extra_exports, args, record):
    from astrolabe.cli.dev_wrapper import write_astrolabe_python_hint
    from installation.env_setup import _resolve_export_entry, _set_nested_key, _write_text_atomic
    from omegaconf import OmegaConf
    from containers.overlay_layers import _site_packages

    exports = {}
    for name in (*bases, *tools):
        prefix = root / ("bases" if name in bases else "envs") / name
        substitutions = {"REPO_ROOT": str(REPO_ROOT), "ROOT_PREFIX": str(root),
                         "PREFIX": str(prefix), "PYTHON_BIN": str(prefix / "bin/python")}
        for key, entry in specs[name].get("export", {}).items():
            if key.startswith("subprocess_envs.rpxdock.") and "rpxdock" not in record["consolidated_tools"]:
                continue
            value, _ = _resolve_export_entry(key, entry, substitutions, {**os.environ, **runtime_env})
            if value is not None:
                exports[key] = value
    exports.update(extra_exports)
    exports["subprocess_envs.astrolabe.python_bin"] = str(python)
    mapping = {}
    for key, value in exports.items():
        _set_nested_key(mapping, key, value)

    # Legacy in-process consumers are not subprocess dispatchers. Expose their
    # audited base-v1 packages, never an alternate base or AF3's Triton.
    parent_tools = ("alphafold2", "esmfold", "esmif", "esm3", "rhofold", "boltz", "chai1", "protenix")
    inherited_sites = [str(_site_packages(root / "envs" / name)) for name in parent_tools if name in tools]
    runtime_env["PYTHONPATH"] = os.pathsep.join(inherited_sites)
    runtime_env["ASTROLABE_DEFAULT_ENV"] = "env_local"
    profile = {
        "version": 1,
        "profiles": host_runtime_profiles(python, runtime_env, layered=True),
    }
    if "alphafold3" in tools:
        profile["af3_install_scope"] = af3_install_scope()
    # The selected group replaces env.yaml. Keep derived paths such as
    # hmmer.jackhmmer bound to the installed hmmer.dir.
    schema = OmegaConf.load(REPO_ROOT / "config/env.yaml")
    content = OmegaConf.merge(schema, mapping)
    output = root / "config/env"
    _write_text_atomic(output / "env_local.yaml", "# @package _global_\n\n" + OmegaConf.to_yaml(content))
    _write_json(output / "runtime_local.json", profile)
    record.update(
        env_local=str(output / "env_local.yaml"), runtime_local=str(output / "runtime_local.json"),
        activated_checkout=args.activate_checkout, runtime_profile=profile,
    )
    if args.activate_checkout:
        config_env = REPO_ROOT / "config/env"
        target = config_env / "env_local.yaml"
        if target.is_file() and not target.is_symlink():
            content = OmegaConf.merge(schema, OmegaConf.load(target), mapping)
        _write_text_atomic(target, "# @package _global_\n\n" + OmegaConf.to_yaml(content))
        _write_json(config_env / "runtime_local.json", profile)
        write_astrolabe_python_hint(REPO_ROOT, str(python))


def _install_native_protein(args: argparse.Namespace, selected: tuple[str, ...]) -> int:
    """Reuse host environment preparation, asset downloads and native consumers."""
    if set(selected) != NATIVE_SOFTWARE:
        raise SystemExit(
            "The native runtime currently supports --software protein,alphafold3. "
            "Other software selections are not yet supported without containers."
        )
    if args.command is not None or args.task or args.config:
        raise SystemExit("Native setup currently uses --software protein,alphafold3, not task selection.")
    if (args.fakeroot or args.remote or args.sif or args.from_sif or args.extra_bind
            or args.site_software or args.skip_build or args.no_nv
            or args.container_builder != "apptainer"):
        raise SystemExit("Native setup does not accept container build, image, bind or site-software options.")
    if args.host_env_skip_commands:
        raise SystemExit("Native setup requires AF3 build_data; omit --host-env-skip-commands.")
    if args.asset_download_jobs < 1 or args.host_env_jobs < 1:
        raise SystemExit("Asset download and host environment job counts must be positive.")
    root = _expand(args.root)
    weights, _ = _expand_arg_or_env(args.af3_weights, "GH_WEIGHT_AF3")
    if weights is None:
        raise SystemExit("Native AF3 setup requires --af3-weights with authorized parameters.")
    if not args.dry_run:
        _require_path(weights / "af3.bin", label="authorized AF3 parameters")
    af2, _ = _expand_arg_or_env(args.af2_params, "GH_WEIGHT_AF2")
    af2 = _normalize_af2_data_dir(str(af2)) if af2 else root / "assets/alphafold2"
    ligandmpnn, _ = _expand_arg_or_env(args.ligandmpnn_params, "GH_WEIGHT_LIGANDMPNN")
    ligandmpnn = ligandmpnn or root / "assets/ligandmpnn"
    python = root / "envs/protein_native/bin/python"
    reuse_environment = not args.setup_host_envs
    if reuse_environment and not args.dry_run:
        _require_path(python, label="existing native Python for --no-setup-host-envs")
    runtime_env = {
        "GH_WEIGHT_AF3": str(weights),
        "GH_WEIGHT_AF2": str(af2),
        "GH_WEIGHT_LIGANDMPNN": str(ligandmpnn),
        "XDG_CACHE_HOME": str(root / "cache/xdg"),
        "PIP_CACHE_DIR": str(root / "cache/pip"),
        "MPLCONFIGDIR": str(root / "cache/matplotlib"),
        "JAX_COMPILATION_CACHE_DIR": str(root / "cache/jax"),
        # Retain AF3's upstream/container compilation setting in native runs.
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "PYTHONNOUSERSITE": "1",
    }
    runtime_env.update(dict(_parse_assignment(raw, "--env-default") for raw in args.env_default))
    spec = REPO_ROOT / "config/third_party_envs_native.yaml"
    paths = selected_submodules(selected)
    record_path = root / "assets/native-install.json"
    record = {
        "schema_version": 1, "backend": "native", "status": "installing",
        "operation": "configure" if reuse_environment else "install",
        "af3_install_scope": af3_install_scope(),
        "software": list(selected), "python": str(python), "source": str(REPO_ROOT),
        "spec": str(spec), "environment": runtime_env,
        "invocation": sys.argv, "inference_executed": False,
    }
    if args.dry_run:
        print(json.dumps(record, indent=2))
    else:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = None
    owns_lock = False
    original_env = {key: os.environ.get(key) for key in (*runtime_env, "CUDA_VISIBLE_DEVICES")}
    try:
        if not args.dry_run:
            (root / ".locks").mkdir(exist_ok=True)
            lock = (root / ".locks/native-install.lock").open("a")
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SystemExit(f"Another native installation owns {root}; reuse its existing process/log.") from exc
            owns_lock = True
            _write_json(record_path, record)
            os.environ.update(runtime_env)
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if not args.skip_submodules and not reuse_environment:
            _prepare_source_archive(dry_run=args.dry_run)
            _run(["git", "submodule", "sync", "--recursive", "--", *paths],
                 cwd=REPO_ROOT, dry_run=args.dry_run)
            source_command = _submodule_update_command(
                submodule_set="runtime", depth=args.submodule_depth, jobs=args.submodule_jobs,
                extra_paths=paths, selected_only=True,
            )
            # Some site proxies interrupt HTTP/2 clone streams (curl 92).
            # Limit this transport choice to the selected source preparation.
            _run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1024",
                  "-c", "http.lowSpeedTime=120", *source_command[1:]],
                 cwd=REPO_ROOT, dry_run=args.dry_run)
            _validate_submodule_indexes(dry_run=args.dry_run, selected_paths=paths)
            _apply_vendor_patches(dry_run=args.dry_run, selected_paths=paths)
        if not args.dry_run and not reuse_environment:
            _bootstrap_micromamba(root / ".bin", dry_run=False)
        args.host_env_yes = True
        _run_host_env_setup(args, root=root, only_envs=("protein_native",), spec=spec)
        if args.download_public_assets and not reuse_environment:
            _download_public_assets(
                root=root, af2_data_dir=af2, ligandmpnn_dir=ligandmpnn,
                protenix_dir=root / "assets/protenix", selected=selected,
                jobs=args.asset_download_jobs, dry_run=args.dry_run,
            )
        if not args.dry_run:
            _validate_af2_params_dir(af2 / "params")
            for name in LIGANDMPNN_CKPTS:
                _require_path(ligandmpnn / name, label="LigandMPNN checkpoint")
        if not args.skip_import_smoke:
            code = (
                "import os; os.environ['CUDA_VISIBLE_DEVICES']=''; "
                "import torch, jax, prody; import alphafold3.cpp; "
                "from alphafold3.constants import chemical_components; "
                "from alphafold.model import model; "
                "print('Native imports passed; no GPU computation or model initialization executed')"
            )
            _run([str(python), "-c", code], cwd=REPO_ROOT, dry_run=args.dry_run)
        profile = {
            "af3_install_scope": af3_install_scope(),
            "version": 1,
            "profiles": host_runtime_profiles(python, runtime_env),
        }
        if args.activate_checkout:
            config_env = REPO_ROOT / "config/env"
            if args.dry_run:
                print(f"+ activate native Python and environment at {config_env}")
            else:
                from astrolabe.cli.dev_wrapper import write_astrolabe_python_hint
                from omegaconf import OmegaConf
                env_local = config_env / "env_local.yaml"
                existing = OmegaConf.load(env_local) if env_local.exists() else OmegaConf.create({})
                for key, value in {
                    "weight_path.alphafold3": str(weights), "weight_path.alphafold": str(af2),
                    "weight_path.ligandmpnn": str(ligandmpnn),
                    "subprocess_envs.astrolabe.python_bin": str(python),
                }.items():
                    OmegaConf.update(existing, key, value, force_add=True)
                # Replace the overlay itself, never follow an old container symlink on write.
                target = env_local.with_suffix(".yaml.tmp")
                target.write_text("# @package _global_\n\n" + OmegaConf.to_yaml(existing))
                os.replace(target, env_local)
                _write_json(config_env / "runtime_local.json", profile)
                write_astrolabe_python_hint(REPO_ROOT, str(python))
        if not args.dry_run:
            record["status"] = "installed"
            record["import_smoke"] = "skipped" if args.skip_import_smoke else "passed"
            record["runtime_profile"] = profile
            record["packages"] = json.loads(subprocess.check_output(
                [str(python), "-m", "pip", "list", "--format=json"], text=True,
            ))
            record["source_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            ).strip()
            record["source_status"] = subprocess.check_output(
                ["git", "status", "--short"], cwd=REPO_ROOT, text=True,
            ).splitlines()
            _write_json(record_path, record)
        label = "Native installation plan" if args.dry_run else "Native environment ready"
        print(f"{label}: {python}. Inference has not been executed.")
        return 0
    except BaseException as exc:
        if not args.dry_run and owns_lock:
            record.update(status="failed", error=str(exc), error_type=type(exc).__name__)
            _write_json(record_path, record)
        raise
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if lock is not None:
            lock.close()


def _write_checkout_activation(runner: Path, *, dry_run: bool) -> None:
    if dry_run:
        print(f"+ activate checkout with runner {runner}")
        return
    if not runner.is_file() or not os.access(str(runner), os.X_OK):
        raise SystemExit(f"Cannot activate checkout with a missing or non-executable runner: {runner}")

    config_env = REPO_ROOT / "config" / "env"
    env_local = config_env / "env_local.yaml"
    hint = config_env / ".astrolabe_python_path"
    container_env = REPO_ROOT / "config" / "env_container.yaml"
    if not config_env.is_dir():
        raise SystemExit(f"Checkout env config directory is missing: {config_env}")
    if not container_env.is_file():
        raise SystemExit(f"Checkout container env config is missing: {container_env}")

    resolved_runner = str(runner.resolve())
    env_local_tmp = config_env / f".{env_local.name}.{os.getpid()}.tmp"
    hint_tmp = config_env / f".{hint.name}.{os.getpid()}.tmp"
    try:
        env_local_tmp.unlink(missing_ok=True)
        hint_tmp.unlink(missing_ok=True)
        env_local_tmp.symlink_to("../env_container.yaml")
        hint_tmp.write_text(resolved_runner + "\n", encoding="utf-8")
        os.replace(env_local_tmp, env_local)
        os.replace(hint_tmp, hint)
    finally:
        env_local_tmp.unlink(missing_ok=True)
        hint_tmp.unlink(missing_ok=True)
    print(f"Activated checkout env: {env_local} -> ../env_container.yaml")
    print(f"Activated checkout runner: {hint} -> {resolved_runner}")


def _build_sif(
    args: argparse.Namespace,
    *,
    apptainer_bin: str,
    sif: Path,
    root: Path,
) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "containers" / "apptainer_build.py"),
        "--output",
        str(sif),
        "--builder",
        args.container_builder,
        "--build-cache",
        str(args.container_build_cache),
        "--state-root",
        str(root / ".gh_container_setup" / sif.stem),
    ]
    if args.oci_base_archive:
        cmd.extend(("--oci-base-archive", str(_expand(args.oci_base_archive))))
    if args.partial_runtime:
        cmd.append("--partial-runtime")
        for name in args.image_software:
            cmd.extend(("--image-software", name))
        if args.from_sif:
            cmd.extend(("--from-sif", args.from_sif))
    if args.container_builder == "apptainer":
        cmd.extend(["--apptainer-bin", apptainer_bin])
    else:
        cmd.extend(
            [
                "--docker-bin",
                args.docker_bin_resolved,
                "--docker-builder-image",
                args.docker_builder_image,
                "--docker-network",
                args.docker_network,
                "--docker-base-source",
                args.docker_base_source,
            ]
        )
        if args.docker_base_image:
            cmd.extend(["--docker-base-image", args.docker_base_image])
    if args.fakeroot:
        cmd.append("--fakeroot")
        if args.fakeroot_bin_resolved:
            cmd.extend(["--fakeroot-bin", args.fakeroot_bin_resolved])
    for build_input in args.af3_build_data_inputs:
        cmd.extend(["--build-input", str(build_input)])
    for feature in args.container_build_features:
        if not args.partial_runtime:
            cmd.extend(["--build-feature", feature])
        feature_license = {
            "pyrosetta": "pyrosetta-license",
            "ananas": "ananas-academic",
            "rosetta": "rosetta-license",
        }.get(feature)
        if feature_license:
            cmd.extend(["--accept-license", feature_license])
    if "pyrosetta" not in set(args.container_build_features):
        cmd.append("--without-pyrosetta")
    if args.remote:
        cmd.append("--remote")
    if args.force:
        cmd.append("--force")
    _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


def _run_doctor(args: argparse.Namespace, runner: Path) -> None:
    if args.task_requirements is not None:
        code = (
            "import argparse,json,sys; "
            "from astrolabe.cli.main import _cmd_doctor; "
            "sys.exit(_cmd_doctor(argparse.Namespace("
            "config_dir=None,env='/opt/Astrolabe/config/env_container.yaml',"
            "task=None,task_requirements=json.load(sys.stdin),strict=True,format='text',"
            "show_ok=False,soft_fail=False)))"
        )
        cmd = [str(runner), "-c", code]
        if args.srun:
            cmd = [*shlex.split(args.srun), *cmd]
        for requirements in args.task_requirements:
            print("+ check selected task dependencies in the generated runtime")
            if not args.dry_run:
                subprocess.run(cmd, cwd=REPO_ROOT, input=json.dumps(requirements),
                               text=True, check=True)
        return
    cmd = [
        str(runner),
        "-c",
        (
            "import sys; "
            "sys.path.insert(0, '/opt/Astrolabe'); "
            "from astrolabe.cli.main import main; "
            "sys.exit(main(['env','doctor','--task',%r,'--env',%r,'--resolve','--python-deps']))"
            % (args.doctor_task, f"{args.container_repo_root}/config/env_container.yaml")
        ),
    ]
    if args.srun:
        cmd = ["bash", "-lc", shlex.quote(args.srun) + " " + shlex.quote(_quote_cmd(cmd))]
    _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


def _run_import_smoke(
    args: argparse.Namespace,
    runner: Path,
    selected: Iterable[str] | None = None,
    *,
    opendde_uses_container_python: bool = False,
) -> None:
    modules = CONTAINER_IMPORT_SMOKE_MODULES
    programs = []
    if selected is not None:
        resolved = ["astrolabe"]
        for name in selected:
            for module in SOFTWARE_IMPORT_SMOKE_MODULES.get(name, ()):
                if module not in resolved:
                    resolved.append(module)
            programs.extend(SYSTEM_SMOKE_PROGRAMS.get(name, ()))
            if name == "hmmer":
                programs.extend(args.hmmer_programs)
        modules = tuple(resolved)
    modules_literal = repr(modules)
    code = (
        "import importlib, pathlib, sys; "
        "sys.path[:0]=['/opt/Astrolabe',"
        "'/opt/Astrolabe/vendor/alphafold2',"
        "'/opt/Astrolabe/vendor/dplm',"
        "'/opt/Astrolabe/vendor/dplm/src']; "
        f"mods={modules_literal}; "
        "loaded=[importlib.import_module(m) for m in mods]; "
        "gh_source=str(pathlib.Path(loaded[0].__file__).resolve()); "
        "assert gh_source.startswith('/opt/Astrolabe/'), gh_source; "
        "from astrolabe.cli.app import _load_run_module; "
        "_load_run_module(); "
        "import jsonschema; jsonschema.validate({}, {'type': 'object'}); "
        "print('container source:', gh_source); "
        "print('container run graph import ok'); "
        "print('container import smoke ok:', ','.join(mods))"
    )
    if args.partial_runtime:
        code += (
            "; import runpy; "
            "runtime_check=runpy.run_path('/opt/Astrolabe/scripts/installation/container_runtime.py'); "
            "runtime_check['verify_runtime'](pathlib.Path('/opt/Astrolabe'))"
        )
    if programs:
        code += (
            f"; import shutil; missing=[program for program in {programs!r} if not shutil.which(program)]"
            "; assert not missing, 'Selected executables missing: ' + ', '.join(missing)"
            f"; print('container executables found:', ','.join({programs!r}))"
        )
    if selected is not None and "esmfold" in set(selected):
        code += (
            "; import astrolabe.evaluators.esmfold as gh_esmfold"
            "; gh_esmfold._load_esmfold_model_class()"
            "; print('ESMFold implementation import ok')"
        )
    if opendde_uses_container_python:
        code += (
            "; import os; "
            "sys.path.insert(0, os.environ['GH_OPENDDE_REPO']); "
            "import opendde, torch; print('OpenDDE container Python import ok')"
        )
    cmd = [str(runner), "-c", code]
    if args.srun:
        cmd = ["bash", "-lc", shlex.quote(args.srun) + " " + shlex.quote(_quote_cmd(cmd))]
    _run(cmd, cwd=REPO_ROOT, dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bootstrap Astrolabe on the current server.")
    p.add_argument("--profile", help="Site profile name, or software profile protein, all or layered-all for layered-host.")
    p.add_argument("--root", default=str(DEFAULT_ROOT), help="Bootstrap root, default: ~/.gh_envs.")
    p.add_argument("--apptainer-bin", default=None, help="Explicit apptainer/singularity executable.")
    p.add_argument(
        "--sif",
        default=None,
        help=(
            "SIF path. Default: <root>/images/Astrolabe_af3.sif; exact "
            "build features are recorded in adjacent metadata."
        ),
    )
    p.add_argument(
        "--container-build-cache",
        default=None,
        help=(
            "Persistent cache used during SIF builds, default: <root>/cache/container-build. "
            "It is mounted into the build at /cache so pip/micromamba can reuse target-server downloads."
        ),
    )
    p.add_argument(
        "--pyrosetta-wheel",
        default=None,
        help=(
            "Exact approved PyRosetta wheel to seed the persistent build cache. "
            "When omitted, bootstrap reuses the cached wheel or downloads the pinned "
            "official quarterly wheel with resume and SHA256 validation."
        ),
    )
    p.add_argument("--cli-revision", help="Local source commit for pose-free-cli.")
    p.add_argument("--prepare-base", choices=["base-v2", "pose-free-cli", "opendde-v2-deps", "esmfold2-release-deps"], help="Install only the locked compute base.")
    p.add_argument("--download-budget-bytes", type=int, help="Cumulative authorized package payload bytes for --prepare-base.")
    p.add_argument("--download-cache", help="Dedicated layered-host download cache (shared across installation roots).")
    p.add_argument("--hf-source-cache", help="Read-only Hugging Face cache with exact pinned snapshots.")
    p.add_argument("--preflight", action="store_true", help="Layered host: inspect local files and blockers, without installation.")
    p.add_argument("--offline", action="store_true", help="No network for supported layered host installation.")
    p.add_argument("--micromamba-archive", help="Read-only official pinned micromamba tar.bz2.")
    p.add_argument("--pip-source-cache", action="append", default=[], help="Read-only pip HTTP cache for hash-locked wheels.")
    p.add_argument("--wheelhouse", help="Local wheel directory for the layered-host resolver.")
    p.add_argument("--opendde-v2-assets", help="Licensed OpenDDE 2.0.0 general-purpose data directory.")
    p.add_argument("--runner", default=None, help="Runner path, default: <root>/tools/gh_<profile>_container_python.py.")
    p.add_argument("--site-profile", default=None, help="Site profile JSON path, default: <root>/sites/<profile>.json.")
    p.add_argument(
        "--activate-checkout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "After bootstrap validation succeeds, switch this checkout to container mode: "
            "point config/env/env_local.yaml at env_container.yaml and write the generated "
            "runner to config/env/.astrolabe_python_path."
        ),
    )
    p.add_argument("--container-repo-root", default=DEFAULT_CONTAINER_REPO_ROOT)
    p.add_argument("--container-python", default=DEFAULT_CONTAINER_PYTHON)
    p.add_argument(
        "--nupack-site-packages",
        help="Dedicated package directory for an authorized NUPACK 4 installation. "
             "Defaults to GH_NUPACK_SITE_PACKAGES.",
    )
    p.add_argument("--no-nv", action="store_true", help="Generate a CPU/non-GPU runner.")
    p.add_argument("--overlay-layer", action="append", default=[], metavar="PATH",
                   help="Read-only overlay for a prebuilt SIF; may be repeated.")
    p.add_argument("--skip-build", action="store_true", help="Do not build SIF; generate config/runner only.")
    p.add_argument("--force", action="store_true", help="Force SIF rebuild.")
    p.add_argument("--fakeroot", action="store_true", help="Build SIF with Apptainer --fakeroot.")
    p.add_argument("--fakeroot-bin",
                   help="Use this existing fakeroot executable inside the selected Apptainer build.")
    p.add_argument("--remote", action="store_true", help="Build SIF with Apptainer --remote.")
    p.add_argument(
        "--container-builder",
        choices=("apptainer", "docker"),
        default="apptainer",
        help=(
            "SIF build backend. 'docker' runs the official Apptainer Docker image "
            "and is useful when the host has Docker but no usable Apptainer."
        ),
    )
    p.add_argument("--docker-bin", default=None, help="Explicit Docker executable.")
    p.add_argument(
        "--docker-builder-image",
        default=DEFAULT_DOCKER_APPTAINER_IMAGE,
        help="Docker image providing apptainer for --container-builder docker.",
    )
    p.add_argument(
        "--docker-network",
        default="host",
        help=(
            "Docker network mode for --container-builder docker. Default: host, "
            "so Apptainer downloads official OCI bases through the target server."
        ),
    )
    p.add_argument(
        "--docker-base-source",
        choices=("docker", "docker-archive"),
        default="docker",
        help=(
            "Base image source for --container-builder docker. Default: docker, "
            "which keeps the definition's official Bootstrap: docker/From: source. "
            "Use docker-archive only as an explicit site fallback."
        ),
    )
    p.add_argument(
        "--docker-base-image",
        default=None,
        help=(
            "Base OCI image for --docker-base-source docker-archive when "
            "--container-builder docker is used."
        ),
    )
    p.add_argument(
        "--runner-backend",
        choices=("apptainer", "docker-apptainer", "native", "layered-host", "cached-host"),
        default="apptainer",
        help=(
            "Generated runner backend. 'docker-apptainer' runs Apptainer inside "
            "Docker for hosts where SIF exec cannot run directly. 'native' prepares "
            "protein,alphafold3 in a user-owned micromamba environment. 'layered-host' "
            "installs shared locked bases and tool-specific Python layers without containers."
        ),
    )
    p.add_argument(
        "--runner-docker-image",
        default=DEFAULT_DOCKER_APPTAINER_IMAGE,
        help="Docker image used by --runner-backend docker-apptainer.",
    )
    p.add_argument(
        "--bootstrap-apptainer",
        choices=("auto", "always", "never"),
        default="auto",
        help=(
            "When container steps need Apptainer/Singularity and none is in PATH, "
            "automatically create <root>/envs/_gh_apptainer with micromamba "
            "(default: auto). Use 'always' for the pinned managed engine even when "
            "a system engine exists, or 'never' to fail instead."
        ),
    )
    p.add_argument("--dry-run", action="store_true", help="Print the plan without executing commands.")
    p.add_argument("--json", action="store_true", help="Print a layered-host installation plan as JSON.")
    p.add_argument("--skip-assets", action="store_true", help="Build layered-host dependencies without model assets.")
    p.add_argument("--task", help="Derive software from the named Astrolabe run template.")
    p.add_argument("--config", metavar="PATH",
                   help="Derive software from a standalone configuration, as in run --standalone.")
    p.add_argument("--config-dir", help="Use this task template directory.")
    p.add_argument("--overlay", help="Apply a task config overlay before resolving dependencies.")
    p.add_argument(
        "--chdir",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=("Resolve relative task paths, including --overlay and --overrides-file, "
              "from the --config directory by default. Use --no-chdir to keep the caller's directory."),
    )
    p.add_argument("--overrides", help="Hydra task overrides, as in astrolabe run.")
    p.add_argument("--overrides-file", help="Hydra override file, as in astrolabe run.")
    p.add_argument("--plan", action="store_true", help="Print the task dependency plan as JSON and exit.")
    p.add_argument(
        "--command", nargs=argparse.REMAINDER, metavar="ASTROLABE_ARGS",
        help="Derive software from an Astrolabe run or preset. Put this option and the full command arguments last.",
    )
    p.add_argument("--from-sif", help="Inherit a managed partial SIF and install only missing image software.")
    p.add_argument("--oci-base-archive", help="Use a local OCI archive of the exact base digest for a fresh build.")
    p.add_argument("--site-software", action="append", default=[], metavar="NAME",
                   help="Use a site installation instead of baking this selected tool into the SIF.")
    p.add_argument("--fpocket-bin", help="Use an existing fpocket executable.")
    p.add_argument("--hmmer-bin-dir", help="Use the HMMER executables in this existing directory.")
    p.add_argument(
        "--software",
        action="append",
        default=[],
        metavar="NAME[,NAME...]",
        help=(
            "Select software explicitly. Repeat or use comma-separated names; "
            "profiles core, language, rna, docking, symmetry, surface, public, protein, all and layered-all are accepted "
            "(layered-all requires layered-host). "
            "Default: core."
        ),
    )
    p.add_argument(
        "--list-software",
        action="store_true",
        help="List selectable software and exit without requiring a container engine.",
    )
    p.add_argument(
        "--list-software-json",
        action="store_true",
        help="Print the selectable software catalog as JSON and exit.",
    )
    p.add_argument(
        "--software-manifest",
        default=None,
        help="Asset audit JSON, default: <root>/assets/software-manifest.json.",
    )
    p.add_argument(
        "--download-assets",
        "--download-public-assets",
        dest="download_public_assets",
        action="store_true",
        default=True,
        help=(
            "Compatibility flag. Missing downloadable assets are fetched automatically "
            "for selected software; licensed and restricted assets still require "
            "explicit acceptance, credentials, or paths."
        ),
    )
    p.add_argument(
        "--asset-download-jobs",
        type=int,
        default=4,
        help="Concurrent public-asset downloads (default: 4).",
    )
    p.add_argument(
        "--accept-license",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="Record explicit acceptance for gated assets (esm3-noncommercial, esmfold2-aup).",
    )
    p.add_argument(
        "--needed-softwares",
        choices=("runtime", "full"),
        default="runtime",
        help=(
            "Backward-compatible legacy selection. 'full' selects the historical "
            "external-tool set; prefer --software all for the strict catalog."
        ),
    )
    p.add_argument(
        "--setup-host-envs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Install selected host environments. Enabled by default.",
    )
    p.add_argument(
        "--host-env-profile",
        choices=("runtime", "needed_softwares", "all"),
        default="needed_softwares",
        help="env_setup.py profile used by --setup-host-envs.",
    )
    p.add_argument(
        "--host-env-jobs",
        type=int,
        default=1,
        help="Parallelism for env_setup.py when --setup-host-envs is used.",
    )
    p.add_argument(
        "--host-env-yes",
        action="store_true",
        help="Pass -y to env_setup.py when --setup-host-envs is used.",
    )
    p.add_argument(
        "--host-env-skip-commands",
        action="store_true",
        help="Pass --skip-commands to env_setup.py when only env creation is desired.",
    )
    p.add_argument(
        "--clone-root",
        default=None,
        help="Clone root forwarded to env_setup.py when --setup-host-envs is used.",
    )
    p.add_argument("--skip-submodules", action="store_true", help="Skip git submodule update.")
    p.add_argument(
        "--submodule-set",
        choices=("runtime", "needed_softwares", "all"),
        default=None,
        help=(
            "Official submodule set to initialize. Defaults to runtime, or "
            "needed_softwares when --needed-softwares full is selected. Use "
            "'all' for optional/heavy development backends."
        ),
    )
    p.add_argument(
        "--submodule-depth",
        type=int,
        default=1,
        help="Depth for official submodule clones (default: 1; use 0 for full history).",
    )
    p.add_argument(
        "--submodule-jobs",
        type=int,
        default=4,
        help="Parallel jobs for git submodule update (default: 4).",
    )
    p.add_argument("--skip-import-smoke", action="store_true", help="Skip container Python import smoke.")
    p.add_argument("--skip-doctor", action="store_true", help="Skip final astrolabe env doctor validation.")
    p.add_argument("--doctor-task", help="Explicit task used for final env doctor in non-task install mode.")
    p.add_argument("--srun", default=None, help="Optional scheduler prefix, e.g. 'srun -p gpu --gres=gpu:h100:1'.")
    p.add_argument("--af3-weights", default=None, help="Required AF3 weights path unless --allow-missing-af3 is set.")
    p.add_argument(
        "--af3-ccd-pickle",
        default=None,
        help="Optional pre-generated AF3 ccd.pickle; otherwise reuse the gold gh env when available.",
    )
    p.add_argument(
        "--af3-chemical-component-sets-pickle",
        default=None,
        help="Optional AF3 chemical_component_sets.pickle paired with --af3-ccd-pickle.",
    )
    p.add_argument(
        "--af3-components-cif",
        default=None,
        help="Optional components.cif fallback when pre-generated AF3 pickles are unavailable.",
    )
    p.add_argument("--allow-missing-af3", action="store_true", help="Allow missing AF3 weights for non-AF3-only smoke setup.")
    p.add_argument("--af2-params", default=None, help="AF2 data dir or direct params/ dir.")
    p.add_argument("--ligandmpnn-params", default=None, help="LigandMPNN model_params dir.")
    p.add_argument("--protenix-assets", default=None, help="Protenix asset root containing release_model/release_data.")
    p.add_argument("--boltz-cache", default=None, help="Boltz model cache root to bind at /models/boltz.")
    p.add_argument("--chai-cache", default=None, help="Chai-1 downloads root to bind at /models/chai1.")
    p.add_argument("--torch-cache", default=None, help="Shared Torch Hub cache used by ESM2.")
    p.add_argument("--hf-cache", default=None, help="Shared Hugging Face cache used by ESM3/DPLM/ESMFold2.")
    p.add_argument(
        "--rhofold-assets",
        default=None,
        help="RhoFold checkpoint file or asset root containing checkpoint.pt.",
    )
    p.add_argument("--opendde-python", default=None, help="OpenDDE subprocess Python executable.")
    p.add_argument("--opendde-assets", default=None, help="OpenDDE checkpoint/database root.")
    p.add_argument("--esmfold2-python", default=None, help="Biohub ESMFold2 subprocess Python executable.")
    p.add_argument("--rapidock-python", default=None, help="RAPiDock subprocess Python executable.")
    p.add_argument("--rapidock-repo", default=None, help="RAPiDock repository path.")
    p.add_argument("--rapidock-weights", default=None, help="RAPiDock trained-model directory.")
    p.add_argument("--rf3-python", default=None, help="RF3 subprocess Python executable.")
    p.add_argument("--rf3-repo", default=None, help="External RF3/Foundry repository path.")
    p.add_argument("--rf3-checkpoint", default=None, help="RF3 checkpoint file.")
    p.add_argument("--rfd3-checkpoint", default=None, help="RFD3 initializer checkpoint file.")
    p.add_argument("--surfdesign-python", default=None, help="SurfDesign external Python executable.")
    p.add_argument("--surfdesign-repo", default=None, help="SurfDesign source repository path.")
    p.add_argument(
        "--surfdesign-experiment",
        default=None,
        help="SurfDesign trained experiment containing .hydra/config.yaml and checkpoints/best.ckpt.",
    )
    p.add_argument("--surfpro-python", default=None, help="SurfPro external Python executable.")
    p.add_argument("--surfpro-repo", default=None, help="SurfPro source repository path.")
    p.add_argument("--surfpro-msms", default=None, help="SurfPro MSMS executable.")
    p.add_argument(
        "--surfpro-pdb-to-xyzrn",
        default=None,
        help="SurfPro pdb_to_xyzrn executable paired with MSMS.",
    )
    p.add_argument(
        "--surfpro-model",
        choices=tuple(SURFPRO_ASSETS),
        default="cath42",
        help="Official SurfPro checkpoint variant to download (default: cath42).",
    )
    p.add_argument(
        "--surfpro-checkpoint",
        default=None,
        help="SurfPro checkpoint file or directory containing checkpoint_best.pt.",
    )
    p.add_argument("--carbondesign-repo", default=None, help="CarbonDesign repository with params/config assets.")
    p.add_argument("--rosetta-root", default=None, help="Rosetta public/tool root to bind at /rosetta.")
    p.add_argument("--molfile-to-params", default=None, help="Explicit Rosetta molfile_to_params.py path.")
    p.add_argument("--haddock3-bin", default=None, help="HADDOCK3 executable to bind at /usr/bin/haddock3.")
    p.add_argument("--haddock3-wheel", default=None, help="HADDOCK3 wheel to install into <root>/envs/haddock3.")
    p.add_argument("--autodock-gpu", default=None, help="AutoDock-GPU executable.")
    p.add_argument("--autogrid4-bin", default=None, help="AutoGrid4 executable.")
    p.add_argument("--dssp-bin", default=None, help="Optional DSSP/mkdssp executable override.")
    p.add_argument("--usalign-bin", default=None, help="Optional USalign executable override.")
    p.add_argument("--obabel-bin", default=None, help="Optional OpenBabel executable override.")
    p.add_argument("--vina-bin", default=None, help="Optional Vina executable override.")
    p.add_argument("--ananas-bin", default=None, help="AnAnaS executable.")
    p.add_argument("--meeko-python", default=None, help="Optional Meeko helper Python executable.")
    p.add_argument("--meeko-pythonpath", default=None, help="Optional Meeko helper PYTHONPATH.")
    p.add_argument("--dplm-python", default=None, help="DPLM subprocess Python executable.")
    p.add_argument("--dplm-repo", default=None, help="DPLM repository path inside the container.")
    p.add_argument("--nampnn-python", default=None, help="NA-MPNN subprocess Python executable.")
    p.add_argument("--nampnn-repo", default=None, help="NA-MPNN repository path inside the container.")
    p.add_argument("--rpxdock-python", default=None, help="RPXDock subprocess Python executable.")
    p.add_argument("--rpxdock-repo", default=None, help="RPXDock repository path inside the container.")
    p.add_argument("--willutil-repo", default=None, help="WillUtil repository path inside the container.")
    p.add_argument("--libgfortran3", default=None, help="Directory containing real libgfortran.so.3.")
    p.add_argument("--extra-bind", action="append", default=[], metavar="HOST:CONTAINER")
    p.add_argument("--env-default", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--prepend-env", action="append", default=[], metavar="KEY=VALUE")
    return p


def _parse_assignment(raw: str, option_name: str) -> tuple[str, str]:
    if "=" not in raw:
        raise SystemExit(f"{option_name} expects KEY=VALUE, got: {raw}")
    key, value = raw.split("=", 1)
    key = key.strip()
    if not key:
        raise SystemExit(f"{option_name} expects a non-empty KEY, got: {raw}")
    return key, value


def main(argv: list[str] | None = None) -> int:
    source_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(source_argv)
    if args.list_software or args.list_software_json:
        print_catalog(as_json=bool(args.list_software_json))
        return 0
    if args.cli_revision and args.prepare_base != "pose-free-cli":
        raise SystemExit("--cli-revision requires --prepare-base pose-free-cli.")
    if args.download_budget_bytes is not None and args.download_budget_bytes < 0:
        raise SystemExit("--download-budget-bytes cannot be negative.")
    if args.runner_backend == "cached-host":
        from installation.qualified_setup import install_cached
        permitted = {
            "--runner-backend", "--software", "--root", "--sif", "--apptainer-bin", "--af3-weights",
            "--opendde-v2-assets", "--hf-source-cache", "--download-cache", "--pip-source-cache",
            "--wheelhouse", "--offline", "--download-budget-bytes", "--extra-bind", "--no-activate-checkout",
            "--accept-license", "--preflight", "--json", "--dry-run", "--plan",
        }
        unsupported = [arg.partition("=")[0] for arg in source_argv
                       if arg.startswith("--") and arg.partition("=")[0] not in permitted]
        if unsupported:
            raise SystemExit(f"Unsupported cached-host option: {unsupported[0]}")
        try:
            selection = resolve_software(args.software or ("alphafold3,esmfold2,opendde-v2",))
            return install_cached(args, REPO_ROOT, selection, OPENDDE_ASSETS)
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(str(exc)) from exc
    overlays = [_expand(item) for item in args.overlay_layer]
    if overlays and args.runner_backend != "apptainer":
        raise SystemExit("Overlay layers require --runner-backend apptainer.")
    layered = args.runner_backend == "layered-host"
    if not layered and any((args.prepare_base, args.download_budget_bytes is not None, args.preflight, args.offline, args.micromamba_archive, args.pip_source_cache, args.download_cache, args.hf_source_cache, args.wheelhouse, args.opendde_v2_assets)):
        raise SystemExit("Shared host caches and v2 installation require --runner-backend layered-host.")
    if layered:
        _validate_layered_flags(args)
    elif args.profile == "layered-all":
        raise SystemExit("--profile layered-all requires --runner-backend layered-host.")
    elif args.json or args.skip_assets:
        raise SystemExit("--json and --skip-assets on scripts/install.py require --runner-backend layered-host.")
    if args.activate_checkout is None:
        args.activate_checkout = layered and not (args.download_cache or args.opendde_v2_assets or args.offline)
    args.task_requirements = None
    selection = None
    runner_commands: dict[str, str] = {}
    from_command = args.command is not None
    if from_command:
        if not args.command:
            raise SystemExit("--command requires Astrolabe subcommand arguments.")
        if any(value is not None for value in (
            args.task, args.config, args.config_dir, args.overlay, args.overrides, args.overrides_file,
        )) or not args.chdir:
            raise SystemExit("Place run configuration options within --command, or use --task/--config.")
    from_config = from_command or args.task is not None or args.config is not None
    if args.setup_host_envs is None:
        args.setup_host_envs = True
    full_needed = args.needed_softwares == "full"
    if (args.software and (full_needed or from_config)) or (from_config and full_needed):
        raise SystemExit("--command, --task/--config, --software and --needed-softwares full are alternative selection modes.")
    if from_config and args.submodule_set is not None:
        raise SystemExit("Task-driven setup does not allow an unrelated --submodule-set.")
    if layered and args.profile in SOFTWARE_PROFILES:
        if args.software or from_config or full_needed:
            raise SystemExit("Use only one of --profile, --software or --command/--task/--config.")
        args.software = [args.profile]
    if args.plan and not from_config and not layered:
        raise SystemExit("--plan requires --command, --task or --config.")
    try:
        if from_config:
            from omegaconf.errors import OmegaConfBaseException
            from hydra.errors import HydraException

            from astrolabe.cli.main import _compose_run_task, resolve_command_requirements
            from astrolabe.config.environment_plan import (
                _absolute_site_path, _command_path, _uses_runner_env, plan_command_environment, plan_environment,
                selected_configuration, selected_environment_paths,
            )
            from astrolabe.runtime.runtime_requirements import task_requirements
            from astrolabe.posthoc.paper import preview_protocol_inputs
            from astrolabe.config.startup_validation import validate_startup_config

            def plan_task(task):
                resources = []
                validate_startup_config(
                    preview_protocol_inputs(task), check_dependencies=False, resolve_environment=False,
                    record_backend_resource=resources.append,
                )
                rebound = {}
                selected_config = selected_configuration(task, runner_commands=rebound)
                requirements = task_requirements(selected_config, inspect_installation=False)
                requirements["backend_resources"] = resources
                requirements["required_commands"] = {
                    key: _command_path(command) for key, command in requirements["required_commands"].items()
                } | rebound
                plan = plan_environment(selected_config, requirements=requirements)
                requirements["backend_resources"] = [
                    item for item in plan["backend_resources"] if _site_backend_resource(item)
                ]
                plan["environment_paths"] = selected_environment_paths(task, requirements["required_env_keys"])
                protenix_paths = {}
                protenix_site_env = {}
                for rel_path, key in PROTENIX_CONFIG_BY_REL_PATH.items():
                    if key not in requirements["required_env_keys"]:
                        continue
                    section, field = key.split(".")
                    literal = (selected_config.get(section) or {}).get(field)
                    path = plan["environment_paths"].get(key)
                    if literal is None or _uses_runner_env(literal, PROTENIX_ENV_BY_REL_PATH[rel_path]):
                        protenix_paths[key] = None
                    else:
                        protenix_paths[key] = path if path and Path(path).is_absolute() else literal
                        if isinstance(literal, str) and (env_key := _protenix_site_env_key(literal)):
                            protenix_site_env[key] = env_key
                requirements["protenix_paths"] = protenix_paths
                requirements["protenix_site_paths"] = {
                    key: (_absolute_site_path(path), filename)
                    for key, (path, filename) in requirements["protenix_site_paths"].items()
                }
                for asset in resources:
                    key = f"{asset['scope']}.{asset['field']}"
                    if key in requirements["protenix_site_paths"]:
                        if env_key := _protenix_site_env_key(asset["literal"]):
                            protenix_site_env[key] = env_key
                requirements["protenix_site_env"] = protenix_site_env
                for database in plan["turboab_databases"].values():
                    path = database["path"]
                    if isinstance(path, str) and path.strip() and "${" not in path and path != "???":
                        database["path"] = str(Path(os.path.expanduser(os.path.expandvars(path))).absolute())
                _normalize_opendde_paths(plan.get("opendde_databases", {}), path_field="path")
                _normalize_opendde_paths(plan.get("opendde_model_assets", {}), path_field="checkpoint")
                for alias, model in plan["opendde_model_assets"].items():
                    model["python_bin"] = plan["required_commands"].get(f"{alias}.python_bin")
                return plan, requirements, rebound

            caller_directory = Path.cwd()
            try:
                if from_command:
                    task_plans, command_requirements = resolve_command_requirements(args.command, plan_task)
                    selection, runner_commands = plan_command_environment(task_plans, command_requirements)
                    args.task_requirements = [requirements for _, requirements, _ in task_plans]
                else:
                    task = _compose_run_task(argparse.Namespace(
                        task=args.task, standalone=args.config, config_dir=args.config_dir,
                        chdir=args.chdir, overrides=args.overrides, overrides_file=args.overrides_file,
                        hydra_overrides=[], overlay=args.overlay,
                    ))
                    selection, task_deps, runner_commands = plan_task(task)
                    args.task_requirements = [task_deps]
            except (HydraException, OmegaConfBaseException) as exc:
                raise ValueError(str(exc)) from exc
            finally:
                os.chdir(caller_directory)
            selected_software = tuple(selection["software"])
        else:
            values = args.software or (LEGACY_FULL_SOFTWARE if full_needed else ("core",))
            selected_software = _resolve_install_software(values, layered=layered)
    except ImportError as exc:
        if layered:
            raise SystemExit(f"Layered setup needs the Astrolabe CPU installation (pip install -e .): {exc}") from exc
        if not from_config:
            raise SystemExit(f"Software selection failed before installation: {exc}") from exc
        if not overlays and not (args.plan or args.dry_run or args.json) and isinstance(exc, ModuleNotFoundError):
            from astrolabe.cli.onboarding import prepare_cpu_runtime

            python = prepare_cpu_runtime(_expand(args.root), source=REPO_ROOT)
            if python is not None and Path(sys.executable).absolute() != python:
                source_argv = list(sys.argv[1:] if argv is None else argv)
                return subprocess.run(
                    [str(python), "-I", __file__, *source_argv],
                    env={**os.environ, "ASTROLABE_SETUP_CPU_PYTHON": str(python)}, check=False,
                ).returncode
        raise SystemExit(f"Task composition needs the AstroLabe CPU installation: {exc}") from exc
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.runner_backend == "native":
        return _install_native_protein(args, selected_software)
    if layered:
        try:
            return _install_layered_host(args, selected_software, selection=selection, argv=source_argv)
        except ModuleNotFoundError as exc:
            raise SystemExit(f"Missing layered-host setup dependency {exc.name} in {sys.executable}. "
                             "Use an installed Astrolabe CLI environment (or set ASTROLABE_PY for scripts/astrolabe).") from exc
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(str(exc)) from exc
    if args.apptainer_bin:
        engine = os.path.expandvars(os.path.expanduser(args.apptainer_bin))
        if os.path.dirname(engine):
            args.apptainer_bin = str(Path(engine).absolute())
        else:
            found = shutil.which(engine)
            if not found and not (args.dry_run or args.plan):
                raise SystemExit(f"Explicit Apptainer/Singularity command not found on PATH: {engine}")
            args.apptainer_bin = found or engine
    args.partial_runtime = from_config or bool(args.software) or bool(args.from_sif)
    command_deps = (selection or {}).get("command_requirements")
    unresolved_command_inputs = command_deps["unresolved"] if command_deps else []
    if unresolved_command_inputs and not args.plan:
        raise SystemExit("\n".join(unresolved_command_inputs))
    if from_config and args.doctor_task:
        raise SystemExit("The effective run configuration already selects the final doctor checks; omit --doctor-task.")
    if not from_config and not args.doctor_task:
        if args.skip_build and args.runner_backend == "apptainer" and set(selected_software) == {"alphafold3"}:
            args.doctor_task = "af3_explicit_core"
        elif args.partial_runtime:
            args.skip_doctor = True  # The selected import/tool probes still run.
        else:
            args.doctor_task = "container_smoke"
    site_software = set(args.site_software)
    if site_software - set(selected_software):
        raise SystemExit("--site-software must name software selected by this task or --software.")
    nupack_packages = None
    if "nupack" in selected_software:
        nupack_packages, _ = _expand_arg_or_env(args.nupack_site_packages, "GH_NUPACK_SITE_PACKAGES")
        site_software.add("nupack")
        if not args.plan and not args.dry_run:
            if nupack_packages is None:
                raise SystemExit("NUPACK requires --nupack-site-packages or GH_NUPACK_SITE_PACKAGES.")
            _require_path(nupack_packages / "nupack" / "__init__.py", label="authorized NUPACK 4 package")
    provided_env = dict(_parse_assignment(raw, "--env-default") for raw in args.env_default)
    hole_site_binary = hole_site_radius = None
    if "hole" in selected_software:
        use_site_hole, hole_site_binary, hole_site_radius = _hole_install_selection(
            selection, command_deps, provided_env,
        )
        if use_site_hole:
            site_software.add("hole")
    fpocket_aliases = {
        key: command for key, command in (selection or {}).get("required_commands", {}).items()
        if key.endswith(".fpocket_path") and key not in runner_commands
    }
    fpocket_site_default = args.fpocket_bin or os.environ.get("GH_FPOCKET") or "fpocket"
    fpocket_uses_default = not from_config or any(key.endswith(".fpocket_path") for key in runner_commands)
    fpocket_requested = list(fpocket_aliases.values())
    if fpocket_uses_default:
        fpocket_requested.append(fpocket_site_default)
    if "fpocket" in selected_software and not any(
        command == "fpocket" and shutil.which(command) is None
        for command in fpocket_requested
    ):
        site_software.add("fpocket")
    propka_site = os.environ.get("GH_PROPKA_PYTHON")
    if selection and "propka" in selected_software:
        from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY

        propka_site = selection.get("environment_paths", {}).get(PROPKA_PYTHON_KEY) or propka_site
    if "propka" in selected_software and (propka_site or "GH_PROPKA_PYTHON" in provided_env):
        site_software.add("propka")
    # Recognize an explicit install or a site executable without checking any
    # unrelated tool on PATH.
    if "hmmer" in selected_software:
        hmmer = args.hmmer_bin_dir or os.environ.get("GH_HMMER_DIR")
        programs = {key.split(".")[-1] for key in (selection or {}).get("required_env_keys", [])
                    if key.startswith("hmmer.")}
        if "af3-turboab" in selected_software:
            programs.add("jackhmmer")
            if any(requirement.get("external_pipeline")
                   for requirement in (selection or {}).get("turboab_databases", {}).values()):
                programs.update(("nhmmer", "hmmalign", "hmmsearch", "hmmbuild"))
        if "abnumber" in selected_software:
            programs.add("hmmscan")
        programs = sorted(programs) or ["jackhmmer", "nhmmer", "hmmalign", "hmmsearch", "hmmbuild"]
        found = [shutil.which(program) for program in programs] if hmmer is None else []
        if found and all(found) and len({Path(path).parent for path in found}) == 1:
            hmmer = str(Path(found[0]).parent)
        args.hmmer_programs = programs
        args.hmmer_bin_dir = hmmer
        if hmmer is not None:
            site_software.add("hmmer")
    for name, override in {
        "dssp": args.dssp_bin or os.environ.get("GH_DSSP"),
        "usalign": args.usalign_bin or os.environ.get("GH_USALIGN"),
        "openbabel": args.obabel_bin or os.environ.get("GH_OBABEL"),
        "autodock-vina": args.vina_bin or os.environ.get("GH_VINA"),
        "meeko": args.meeko_python or os.environ.get("GH_MEEKO_PYTHON"),
        "ananas": args.ananas_bin,
        "rosetta": args.rosetta_root or args.molfile_to_params,
    }.items():
        if name in selected_software and override:
            site_software.add(name)
    args.image_software = sorted((set(selected_software) & IMAGE_SOFTWARE) - site_software)
    command_image = None
    host_command_only = command_deps is not None and not command_deps["configuration_count"] and not selected_software
    parent_sif, inherited_software = (None, set()) if host_command_only else _setup_parent_sif(args)
    if parent_sif is not None:
        args.from_sif = str(parent_sif)
    reuse_parent = parent_sif is not None and inherited_software.issuperset(args.image_software)
    root = _expand(args.root)
    selected_set = set(selected_software)
    clone_root = _expand(args.clone_root) if args.clone_root else root / "repos"
    opendde_assets = clone_root / "opendde"
    if "opendde" in selected_set:
        supplied_assets, _ = _expand_arg_or_env(args.opendde_assets, "OPENDDE_ROOT_DIR")
        if supplied_assets is not None:
            opendde_assets = supplied_assets
    from astrolabe.cli.onboarding import absolute_bind_source

    args.extra_bind = [absolute_bind_source(bind) for bind in args.extra_bind]
    extra_bind_paths = _extra_bind_paths(args.extra_bind)
    opendde_databases = (selection or {}).get("opendde_databases", {})
    _resolve_opendde_databases(opendde_databases, opendde_assets, extra_binds=extra_bind_paths)
    opendde_models = (selection or {}).get("opendde_model_assets", {})
    opendde_runtime_assets = _managed_opendde_assets(opendde_models) if "opendde" in selected_set else ()
    opendde_bound_assets = {}
    for rel_path in opendde_runtime_assets:
        target = Path("/models/opendde") / rel_path
        host, supplied = _host_path_for_bind(target, opendde_assets / rel_path, extra_bind_paths)
        if supplied:
            opendde_bound_assets[rel_path] = host
    opendde_asset_rel_paths = tuple(rel_path for rel_path in opendde_runtime_assets if rel_path not in opendde_bound_assets)
    default_opendde_python = "opendde" in selected_set and (
        not opendde_models or any(
            model["python_bin"] is not None and "${" in model["python_bin"]
            for model in opendde_models.values()
        )
    )
    container_opendde_python = any(model["python_bin"] is None for model in opendde_models.values())
    explicit_opendde_pythons = {
        f"{alias}.python_bin": model["python_bin"] for alias, model in opendde_models.items()
        if model["python_bin"] and "${" not in model["python_bin"]
    }
    opendde_host_pythons = [
        _host_path_for_bind(Path(python), Path(python), extra_bind_paths, preserve_symlinks=True)[0]
        for python in explicit_opendde_pythons.values()
    ]
    runner_opendde_python = None
    if default_opendde_python and "GH_OPENDDE_PYTHON" in provided_env:
        from astrolabe.core.component_contracts import opendde_python_path

        runner_opendde_python = opendde_python_path(provided_env["GH_OPENDDE_PYTHON"])
        if runner_opendde_python is None:
            default_opendde_python = False
            container_opendde_python = True
            opendde_python = None
        else:
            provided_env["GH_OPENDDE_PYTHON"] = runner_opendde_python
            target = Path(runner_opendde_python)
            opendde_python, _ = _host_path_for_bind(target, target, extra_bind_paths, preserve_symlinks=True)
            explicit_opendde_pythons["env-default.GH_OPENDDE_PYTHON.python_bin"] = runner_opendde_python
    elif default_opendde_python:
        opendde_python, _ = _expand_python_arg_or_env(args.opendde_python, "GH_OPENDDE_PYTHON")
    else:
        opendde_python = None
    protenix_asset_rel_paths = PROTENIX_ASSET_REL_PATHS
    protenix_site_files = {}
    protenix_site_requests = {}
    protenix_site_env = {}
    protenix_site_ccd = {}
    protenix_unbound_links = {}
    if selection is not None and "protenix" in selected_set:
        managed_keys = set()
        for requirements in args.task_requirements:
            site_paths = dict(requirements["protenix_site_paths"])
            for key, path in requirements["protenix_paths"].items():
                if path is None:
                    managed_keys.add(key)
                else:
                    site_paths[key] = (path, None)
            for key, (path, filename) in site_paths.items():
                if not isinstance(path, str) or not Path(path).is_absolute():
                    protenix_site_requests[key] = {"kind": "file", "reference": path}
                    continue
                configured = Path(path)
                target = configured / filename if filename else configured
                host, supplied = _host_path_for_bind(target, target, extra_bind_paths)
                label = key
                if key in protenix_site_files and protenix_site_files[key][1] != target:
                    label = f"{key} ({target})"
                protenix_site_files[label] = (host, target, supplied)
                if supplied and (unbound := _unbound_protenix_link(target, extra_bind_paths)):
                    protenix_unbound_links[label] = unbound
                if env_key := requirements["protenix_site_env"].get(key):
                    protenix_site_env[env_key] = str(configured)
                if key.startswith("protenix.") or ".data." in key:
                    protenix_site_ccd.setdefault(key.rsplit(".", 1)[-1], {})[host] = str(target)
        protenix_asset_rel_paths = tuple(
            rel_path for rel_path, config_key in PROTENIX_CONFIG_BY_REL_PATH.items()
            if config_key in managed_keys
        )
        selection["components"]["protenix"]["sources"] = [
            PROTENIX_ASSET_URLS[rel_path] for rel_path in protenix_asset_rel_paths
        ]
        selection["components"]["protenix"]["site_files"] = {
            key: {"host_path": str(host), "container_path": str(target), "kind": "file"}
            for key, (host, target, _) in protenix_site_files.items()
        }
        for key, (link, _) in protenix_unbound_links.items():
            selection["components"]["protenix"]["site_files"][key]["unbound_link"] = str(link)
        if protenix_site_requests:
            selection["components"]["protenix"]["unresolved_site_files"] = protenix_site_requests
        if protenix_site_env:
            selection["components"]["protenix"]["site_environment"] = protenix_site_env
    protenix_dir, _, protenix_env_paths = (
        _protenix_root_from_arg_or_env(args.protenix_assets, asset_rel_paths=protenix_asset_rel_paths)
        if "protenix" in selected_set else (None, False, {})
    )
    if protenix_dir is None:
        protenix_dir = root / "repos" / "Protenix"
    for rel_path in protenix_asset_rel_paths:
        field = PROTENIX_CONFIG_BY_REL_PATH[rel_path].removeprefix("protenix.")
        if field in protenix_site_ccd:
            host = _protenix_asset_path(protenix_dir, rel_path, protenix_env_paths)
            protenix_site_ccd[field][host.resolve()] = _container_path_under_root(
                protenix_dir, host, "/models/protenix",
            )
    protenix_ccd_conflicts = {
        field: sorted(paths.values()) for field, paths in protenix_site_ccd.items() if len(paths) > 1
    }
    if protenix_ccd_conflicts:
        selection["components"]["protenix"]["ccd_conflicts"] = protenix_ccd_conflicts
    if args.profile is None:
        args.profile = "local"
        if from_command and not host_command_only:
            image_selection = [args.image_software, args.container_builder, str(parent_sif) if parent_sif else None]
            image_tag = hashlib.sha256(json.dumps(image_selection).encode()).hexdigest()[:12]
            command_image = f"Astrolabe_runtime-{image_tag}.sif"
            profile_selection = {
                "image": str(parent_sif) if reuse_parent else args.sif or command_image,
                "software": selected_software,
                "environment_paths": selection["environment_paths"],
                "required_commands": selection["required_commands"],
                "af3_weights": args.af3_weights,
                "turboab_databases": selection["turboab_databases"],
                "opendde_databases": selection["opendde_databases"],
                "opendde_model_assets": selection["opendde_model_assets"],
                "opendde_bound_assets": {path: str(host) for path, host in opendde_bound_assets.items()},
                "opendde_managed_root": str(opendde_assets) if opendde_asset_rel_paths and "opendde" in selected_set else None,
                "opendde_site_python": str(opendde_python) if opendde_python is not None else None,
                "services": selection["attached_services"],
                "command_inputs": [
                    command_deps["required_commands"], command_deps["required_paths"],
                ],
                "backend_resources": [
                    item for item in selection["backend_resources"] if _site_backend_resource(item)
                ],
                "bindings": args.extra_bind,
                "nupack_site_packages": str(nupack_packages) if nupack_packages else None,
                "hole": [hole_site_binary, hole_site_radius],
                "env_defaults": args.env_default,
                "runner_backend": args.runner_backend,
                "no_nv": args.no_nv,
            }
            if "protenix" in selected_set:
                profile_selection["protenix"] = {
                    "site_files": selection["components"]["protenix"]["site_files"],
                    "managed_root": str(protenix_dir) if protenix_asset_rel_paths else None,
                    "managed_bindings": {key: str(path) for key, path in protenix_env_paths.items()},
                    "site_environment": protenix_site_env,
                }
            profile_tag = hashlib.sha256(
                json.dumps(profile_selection, sort_keys=True).encode()
            ).hexdigest()[:12]
            args.profile = f"command-{profile_tag}"
    def check_selected(names: str) -> bool:
        return not from_config or bool(selected_set.intersection(names.split()))

    def site_path(names, raw, env_key):
        return _expand_arg_or_env(raw, env_key) if check_selected(names) else (None, False)

    def site_python(names, raw, env_key):
        return _expand_python_arg_or_env(raw, env_key) if check_selected(names) else (None, False)

    dplm_python, _ = site_python("dplm", args.dplm_python, "GH_DPLM_PYTHON")
    esmfold2_python, _ = site_python("esmfold2", args.esmfold2_python, "GH_ESMFOLD2_PYTHON")
    rapidock_python, _ = site_python("rapidock", args.rapidock_python, "GH_RAPIDOCK_PYTHON")
    rpxdock_python, _ = site_python("rpxdock", args.rpxdock_python, "GH_RPXDOCK_PYTHON")
    rapidock_repo, _ = site_path("rapidock", args.rapidock_repo, "GH_RAPIDOCK_REPO")
    prepare_rapidock_source = (
        rapidock_repo is None and args.setup_host_envs and "rapidock" not in site_software
    )
    if selection is not None and "opendde" in selected_software:
        selection["components"]["opendde"]["sources"] = [
            OPENDDE_ASSETS[rel_path][0] for rel_path in opendde_asset_rel_paths
        ]
        if opendde_bound_assets:
            selection["components"]["opendde"]["site_files"] = {
                rel_path: {"host_path": str(path), "container_path": f"/models/opendde/{rel_path}"}
                for rel_path, path in opendde_bound_assets.items()
            }

    managed = [name for name in selected_software if name not in site_software]
    skip_host_envs = set()
    if args.partial_runtime:
        skip_host_envs.update(
            name for name, python in {
                "dplm": dplm_python, "esmfold2": esmfold2_python, "opendde": opendde_python,
                "rapidock": rapidock_python, "rpxdock": rpxdock_python,
            }.items() if python is not None
        )
    if not default_opendde_python:
        skip_host_envs.add("opendde")
    if not opendde_asset_rel_paths or opendde_assets != clone_root / "opendde":
        skip_host_envs.add("opendde_assets")
    if not prepare_rapidock_source:
        skip_host_envs.add("rapidock_assets")
    host_env_only = tuple(
        name for name in selected_host_envs(
            name for name in managed if not (args.partial_runtime and name in IMAGE_SOFTWARE)
        ) if name not in skip_host_envs
    )
    default_sif_name = "Astrolabe_af3.sif"
    if args.partial_runtime:
        default_sif_name = command_image or f"Astrolabe_{args.profile}.sif"
    sif = _expand(args.sif) if args.sif else root / "images" / default_sif_name
    if reuse_parent:
        sif = parent_sif
    if overlays:
        if host_command_only or not (args.skip_build or reuse_parent):
            raise SystemExit("Overlay layers require a prebuilt SIF: pass --skip-build --sif or reuse a parent without rebuilding.")
        _validated_overlay_args(sif, overlays, args.runner_backend)
    if args.plan:
        for name in site_software:
            selection["components"][name]["install"] = "site"
        selection["image_software"] = args.image_software
        selection["site_software"] = sorted(site_software)
        selection["site_profile"] = None if host_command_only else args.profile
        if host_command_only:
            selection["cpu_environment"] = str(_expand(args.root) / "envs" / "cpu")
        selection["sif"] = None if host_command_only else str(sif)
        selection["submodules"] = list(selected_submodules(managed))
        selection["host_envs"] = list(host_env_only) if args.setup_host_envs else []
        selection["downloadable_assets"] = [
            name for name in selected_software
            if name in DOWNLOADABLE_ASSET_SOFTWARE or name == "af3-turboab"
            if not unresolved_command_inputs or selection["components"][name]["sources"]
            if name != "opendde" or opendde_asset_rel_paths
            if name != "protenix" or protenix_asset_rel_paths
        ]
        selection["site_inputs"] = {
            name: SOFTWARE[name].asset_source for name in selected_software
            if SOFTWARE[name].asset_policy.startswith(("manual", "restricted"))
            or name in site_software
        }
        if "nupack" in selected_set:
            selection["components"]["nupack"]["site_packages"] = (
                str(nupack_packages) if nupack_packages else None
            )
        print(json.dumps(selection, indent=2))
        return 0
    if host_command_only:
        from astrolabe.cli.onboarding import prepare_cpu_runtime, prepared_cpu_command

        _check_command_inputs(command_deps, dry_run=args.dry_run)
        if args.dry_run:
            print(f"+ prepare CPU environment if needed under {_expand(args.root) / 'envs' / 'cpu'}")
        else:
            python = prepare_cpu_runtime(
                _expand(args.root), source=REPO_ROOT, extras=command_deps["python_extras"],
            )
            bootstrap_python = os.environ.get("ASTROLABE_SETUP_CPU_PYTHON")
            if python is None and bootstrap_python == sys.executable:
                python = Path(bootstrap_python)
            prepared_cpu_command(python, args.command)
        return 0
    if protenix_site_requests:
        messages = [
            f"{key} requires a resolvable site file: {request['reference']}"
            if request["reference"] is not None
            else f"{key}: set load_checkpoint_path or load_checkpoint_dir."
            for key, request in protenix_site_requests.items()
        ]
        if not args.dry_run:
            raise SystemExit("\n".join(messages))
        for message in messages:
            print(f"Site dependency: {message}")
    if protenix_ccd_conflicts:
        conflicts = "; ".join(f"{field}: {', '.join(paths)}" for field, paths in protenix_ccd_conflicts.items())
        message = (
            f"Protenix initializes one CCD file per runner for each field. Selected paths conflict: {conflicts}. "
            "Supply the same CCD files or prepare separate site profiles."
        )
        if not args.dry_run:
            raise SystemExit(message)
        print(f"Site dependency: {message}")
    if not args.dry_run:
        for key, (host, target, _) in protenix_site_files.items():
            if key in protenix_unbound_links:
                link, link_host = protenix_unbound_links[key]
                raise SystemExit(
                    f"{key}: {target} links to an unbound container path {link}. "
                    f"Supply --extra-bind {link_host}:{link}:ro for the link target."
                )
            if not host.is_file() or not host.stat().st_size:
                raise SystemExit(f"{key} requires an existing nonempty site file: {host}")
    if command_deps:
        for item in command_deps["manual"]:
            print(f"Site dependency: {item}")
        if command_deps["required_commands"] or command_deps["required_paths"]:
            args.task_requirements.append({
                "required_commands": command_deps["required_commands"],
                "required_paths": command_deps["required_paths"],
            })
    # Once defaults/profiles are resolved, every plan has exact selection semantics.
    software_selection_explicit = True
    accepted_licenses = {
        token.strip().lower()
        for raw in args.accept_license
        for token in raw.split(",")
        if token.strip()
    }
    selected_license_requirements = {
        "pyrosetta": "pyrosetta-license",
        "ananas": "ananas-academic",
        "rosetta": "rosetta-license",
    }
    missing_selected_licenses = [
        license_id
        for name, license_id in selected_license_requirements.items()
        if name in selected_set and license_id not in accepted_licenses
    ]
    if args.download_public_assets and software_selection_explicit:
        license_requirements = {
            "esm3": "esm3-noncommercial",
            "esmfold2": "esmfold2-aup",
        }
        missing_acceptance = [
            license_id
            for name, license_id in license_requirements.items()
            if name in selected_set and license_id not in accepted_licenses
        ]
        if missing_acceptance:
            raise SystemExit(
                "Explicit license acceptance required before download: "
                + ", ".join(f"--accept-license {item}" for item in missing_acceptance)
            )
    opendde_database_binds = _prepare_opendde_database_binds(opendde_databases, dry_run=args.dry_run)
    opendde_model_binds, opendde_site_files = _prepare_opendde_model_binds(
        opendde_models, opendde_databases, extra_binds=extra_bind_paths, dry_run=args.dry_run,
    )
    if not args.dry_run:
        _require_opendde_site_files(
            {host: [rel_path] for rel_path, host in opendde_bound_assets.items()}, label="bound model assets",
        )
    opendde_site_files.extend(opendde_bound_assets.values())
    opendde_site_files.extend(Path(requirement["host_path"]) for requirement in opendde_databases.values())
    if parent_sif is not None:
        if reuse_parent:
            print(f"Reusing {parent_sif}: all requested image software is already installed.")
            args.skip_build = True
            args.from_sif = None
        missing_acceptance = inherited_software & LICENSED_IMAGE_SOFTWARE
        for name in sorted(missing_acceptance):
            if SOFTWARE[name].license_id not in accepted_licenses and not args.skip_build:
                raise SystemExit(f"Child will inherit {name}; record --accept-license {SOFTWARE[name].license_id}.")
    added_software = set(args.image_software) - inherited_software
    args.container_build_cache = (
        _expand(args.container_build_cache)
        if args.container_build_cache
        else root / "cache" / "container-build"
    )
    runner = _expand(args.runner) if args.runner else root / "tools" / f"gh_{args.profile}_container_python.py"
    site_profile = _expand(args.site_profile) if args.site_profile else root / "sites" / f"{args.profile}.json"
    software_manifest = (
        _expand(args.software_manifest)
        if args.software_manifest
        else root / "assets" / "software-manifest.json"
    )
    if args.container_builder == "docker" and args.remote:
        raise SystemExit(
            "--container-builder docker runs a local privileged Docker build; do not combine it with --remote."
        )
    if args.remote and args.fakeroot:
        raise SystemExit("--remote and --fakeroot are mutually exclusive build modes.")
    if args.fakeroot_bin and (not args.fakeroot or args.container_builder != "apptainer"):
        raise SystemExit("--fakeroot-bin requires a local Apptainer --fakeroot build.")
    args.docker_bin_resolved = None
    args.fakeroot_bin_resolved = None
    args.af3_build_data_inputs = []
    args.container_build_features = tuple(
        sorted(inherited_software | set(args.image_software))
        if args.partial_runtime else sorted(LICENSED_IMAGE_SOFTWARE & selected_set)
    )

    container_prefetch_selected = bool(
        args.download_public_assets
        and software_selection_explicit
        and selected_set & CONTAINER_PREFETCH_SOFTWARE
    )
    runner_needed = (
        (not args.skip_build)
        or (not args.skip_import_smoke)
        or (not args.skip_doctor)
        or container_prefetch_selected
        or bool(overlays)
    )
    if args.activate_checkout and not runner_needed:
        raise SystemExit("--activate-checkout requires a generated container runner.")
    docker_needed = (
        (not args.skip_build and args.container_builder == "docker")
        or (runner_needed and args.runner_backend == "docker-apptainer")
    )
    host_apptainer_needed = (
        (not args.skip_build and args.container_builder == "apptainer")
        or (runner_needed and args.runner_backend == "apptainer")
    )
    if (selection is not None and "alphafold3" in selected_set
            and not (command_deps and not command_deps["configuration_count"])
            and "weight_path.alphafold3" not in selection["required_env_keys"]):
        args.allow_missing_af3 = True
        # In attach-only mode the client still needs AF3 input chemistry, but
        # must not inspect weights supplied for an unrelated local run.
        af3_weights, af3_from_env = None, False
    else:
        af3_weights, af3_from_env = _expand_arg_or_env(args.af3_weights, "GH_WEIGHT_AF3")
        if af3_weights is None and selection is not None:
            configured_af3 = selection["environment_paths"].get("weight_path.alphafold3")
            if configured_af3 and "${" not in configured_af3 and configured_af3 != "???":
                af3_weights = _expand(configured_af3)
    af3_required = "alphafold3" in selected_set and not args.allow_missing_af3
    if af3_weights is None and af3_required:
        raise SystemExit("--af3-weights is required unless --allow-missing-af3 is set.")
    image_setup_started = time.monotonic()
    image_checks_seconds = 0.0
    prebuilt_container_identity = None
    if args.skip_build and runner_needed and not args.dry_run:
        _require_path(sif, label="prebuilt SIF")
        prebuilt_container_identity = _sif_identity(
            sif,
            build_features=None,
            require_build_metadata=True,
        )
        if set(selected_software) == {"alphafold3"} and af3_weights is not None:
            from installation.qualified_setup import AF3_ORIGINAL
            validate_file(af3_weights / "af3.bin", minimum_size=AF3_ORIGINAL[0],
                          expected_sha256=AF3_ORIGINAL[1], use_adjacent_stamp=False)
        image_checks_seconds = time.monotonic() - image_setup_started
        metadata = json.loads(Path(str(sif) + ".build.json").read_text())
        if args.partial_runtime and metadata["build_contract"].get("partial_runtime"):
            missing = set(args.image_software) - set(prebuilt_container_identity["build_features"])
            if missing:
                raise SystemExit(f"Prebuilt SIF lacks {', '.join(sorted(missing))}; use --from-sif to add it.")
    af2_params, af2_from_env = site_path("alphafold2", args.af2_params, "GH_WEIGHT_AF2")
    af2_data_dir = _normalize_af2_data_dir(str(af2_params)) if af2_params else None
    if af2_data_dir is None and (
        "alphafold2" in selected_set and (software_selection_explicit or args.download_public_assets)
    ):
        af2_data_dir = root / "assets" / "alphafold2"
    ligandmpnn_dir, ligandmpnn_from_env = site_path("ligandmpnn", args.ligandmpnn_params, "GH_WEIGHT_LIGANDMPNN",
    )
    if ligandmpnn_dir is None:
        ligandmpnn_dir = root / "assets" / "ligandmpnn"
    boltz_cache, boltz_from_env = site_path("boltz", args.boltz_cache, "GH_WEIGHT_BOLTZ")
    if boltz_cache is None and "boltz" in selected_set and software_selection_explicit:
        boltz_cache = root / "assets" / "boltz"
    chai_cache, _chai_from_env = site_path("chai1", args.chai_cache, "CHAI_DOWNLOADS_DIR")
    if chai_cache is None:
        chai_cache = root / "assets" / "chai1"
    torch_cache, _torch_from_env = _expand_arg_or_env(args.torch_cache, "TORCH_HOME")
    if torch_cache is None:
        torch_cache = root / "cache" / "torch"
    hf_cache, _hf_from_env = _expand_arg_or_env(args.hf_cache, "HF_HOME")
    if hf_cache is None:
        hf_cache = root / "cache" / "huggingface"
    rhofold_asset, _rhofold_from_env = site_path("rhofold", args.rhofold_assets, "GH_RHOFOLD_CHECKPOINT"
    )
    rhofold_checkpoint = (
        rhofold_asset
        if rhofold_asset is not None
        and (rhofold_asset.is_file() or rhofold_asset.suffix in {".pt", ".pth", ".ckpt"})
        else (rhofold_asset or root / "assets" / "rhofold") / "checkpoint.pt"
    )
    rosetta_root = _expand(args.rosetta_root) if args.rosetta_root and check_selected("rosetta") else None
    molfile_to_params = _expand(args.molfile_to_params) if args.molfile_to_params and check_selected("rosetta") else None
    haddock3_wheel = _expand(args.haddock3_wheel) if args.haddock3_wheel and check_selected("haddock3") else None
    haddock3_bin = None
    if "haddock3" in selected_set or (args.haddock3_bin and not from_config):
        candidate = args.haddock3_bin or os.environ.get("GH_HADDOCK3_BIN") or shutil.which("haddock3")
        haddock3_bin = _expand(candidate) if candidate else None
    if haddock3_bin is None and full_needed:
        candidate = root / "envs" / "haddock3" / "bin" / "haddock3"
        haddock3_bin = candidate if candidate.exists() else None
    autodock_value, grid_value = (
        (args.autodock_gpu, args.autogrid4_bin) if check_selected("autodock-gpu") else (None, None)
    )
    if "autodock-gpu" in selected_set:
        autodock_value = (autodock_value or os.environ.get("GH_AUTODOCK_GPU")
                          or shutil.which("autodock_gpu_128wi") or shutil.which("autodock_gpu"))
        grid_value = grid_value or os.environ.get("GH_AUTOGRID4") or shutil.which("autogrid4")
    autodock_gpu = _expand(autodock_value) if autodock_value else None
    autogrid4_bin = _expand(grid_value) if grid_value else None
    dssp_value = (args.dssp_bin if check_selected("dssp") else None) or (os.environ.get("GH_DSSP") if "dssp" in selected_set else None)
    dssp_bin = _expand(dssp_value) if dssp_value else None
    usalign_bin, usalign_from_env = site_path("usalign", args.usalign_bin, "GH_USALIGN")
    obabel_value = (args.obabel_bin if check_selected("openbabel") else None) or (os.environ.get("GH_OBABEL") if "openbabel" in selected_set else None)
    vina_value = (args.vina_bin if check_selected("autodock-vina") else None) or (os.environ.get("GH_VINA") if "autodock-vina" in selected_set else None)
    obabel_bin = _expand(obabel_value) if obabel_value else None
    vina_bin = _expand(vina_value) if vina_value else None
    ananas_bin = _expand(args.ananas_bin) if args.ananas_bin and check_selected("ananas") else None
    meeko_python, _meeko_from_env = site_python("meeko", args.meeko_python, "GH_MEEKO_PYTHON"
    )
    nampnn_python, _nampnn_from_env = site_python("nampnn", args.nampnn_python, "GH_NAMPNN_PYTHON"
    )
    surfdesign_python, _surfdesign_python_from_env = site_python("surfdesign", args.surfdesign_python, "GH_SURFDESIGN_PYTHON"
    )
    surfdesign_repo, _surfdesign_repo_from_env = site_path("surfdesign", args.surfdesign_repo, "GH_SURFDESIGN_REPO"
    )
    if surfdesign_repo is None:
        surfdesign_repo = REPO_ROOT / "vendor" / "surfdesign"
    surfdesign_experiment, _surfdesign_experiment_from_env = site_path("surfdesign", args.surfdesign_experiment, "GH_WEIGHT_SURFDESIGN"
    )
    if surfdesign_experiment is None:
        surfdesign_experiment = root / "assets" / "surfdesign"
    surfpro_python, _surfpro_python_from_env = site_python("surfpro", args.surfpro_python, "GH_SURFPRO_PYTHON"
    )
    surfpro_repo, _surfpro_repo_from_env = site_path("surfpro", args.surfpro_repo, "GH_SURFPRO_REPO"
    )
    if surfpro_repo is None:
        surfpro_repo = REPO_ROOT / "vendor" / "surfpro"
    surfpro_msms, _surfpro_msms_from_env = site_path("surfpro", args.surfpro_msms, "GH_SURFPRO_MSMS"
    )
    surfpro_pdb_to_xyzrn, _surfpro_pdb_to_xyzrn_from_env = site_path("surfpro", args.surfpro_pdb_to_xyzrn, "GH_SURFPRO_PDB_TO_XYZRN"
    )
    if rapidock_repo is None:
        repo_root = _expand(args.clone_root) if args.clone_root else root / "repos"
        rapidock_repo = repo_root / "RAPiDock"
    rapidock_weights, _rapidock_weights_from_env = site_path("rapidock", args.rapidock_weights, "GH_WEIGHT_RAPIDOCK"
    )
    if rapidock_weights is None:
        rapidock_weights = rapidock_repo / "train_models" / "CGTensorProductEquivariantModel"
    rf3_python, _rf3_python_from_env = site_python("rf3 rfd3", args.rf3_python, "GH_RF3_PYTHON"
    )
    rf3_repo, _rf3_repo_from_env = site_path("rf3 rfd3", args.rf3_repo, "GH_RF3_REPO")
    rf3_checkpoint, _rf3_checkpoint_from_env = site_path("rf3", args.rf3_checkpoint, "GH_WEIGHT_RF3"
    )
    if rf3_checkpoint is None:
        rf3_checkpoint = root / "assets" / "foundry" / "rf3_latest.ckpt"
    rfd3_checkpoint, _rfd3_checkpoint_from_env = site_path("rfd3", args.rfd3_checkpoint, "GH_WEIGHT_RFD3"
    )
    if rfd3_checkpoint is None:
        rfd3_checkpoint = root / "assets" / "foundry" / "rfd3_latest.ckpt"
    surfpro_asset_path, _surfpro_asset_from_env = site_path("surfpro", args.surfpro_checkpoint, "GH_WEIGHT_SURFPRO"
    )
    if surfpro_asset_path is None:
        surfpro_checkpoint = (
            root / "assets" / "surfpro" / args.surfpro_model / "checkpoint_best.pt"
        )
    elif surfpro_asset_path.is_dir() or not surfpro_asset_path.suffix:
        surfpro_checkpoint = surfpro_asset_path / "checkpoint_best.pt"
    else:
        surfpro_checkpoint = surfpro_asset_path
    if "surfpro" in selected_set and surfpro_checkpoint.name != "checkpoint_best.pt":
        raise SystemExit(
            "SurfPro checkpoint must be named checkpoint_best.pt so the generated "
            f"runtime config resolves it exactly: {surfpro_checkpoint}"
        )
    carbondesign_repo, _carbondesign_from_env = site_path("carbondesign", args.carbondesign_repo, "GH_CARBONDESIGN_REPO"
    )
    libgfortran3 = _expand(args.libgfortran3) if args.libgfortran3 and check_selected("dalphaball") else None

    if args.submodule_jobs < 1:
        raise SystemExit("--submodule-jobs must be >= 1")
    if args.host_env_jobs < 1:
        raise SystemExit("--host-env-jobs must be >= 1")
    if args.asset_download_jobs < 1:
        raise SystemExit("--asset-download-jobs must be >= 1")

    preflight_markers = _asset_markers(
        af3_weights=af3_weights,
        af2_data_dir=af2_data_dir,
        ligandmpnn_dir=ligandmpnn_dir,
        protenix_dir=protenix_dir,
        protenix_env_paths=protenix_env_paths,
        protenix_asset_rel_paths=protenix_asset_rel_paths,
        boltz_cache=boltz_cache or root / "assets" / "boltz",
        chai_cache=chai_cache,
        torch_cache=torch_cache,
        hf_cache=hf_cache,
        rhofold_checkpoint=rhofold_checkpoint,
        opendde_assets=opendde_assets,
        opendde_asset_rel_paths=opendde_asset_rel_paths,
        opendde_site_files=opendde_site_files,
        rapidock_weights=rapidock_weights,
        surfdesign_python=surfdesign_python,
        surfdesign_repo=surfdesign_repo,
        surfdesign_experiment=surfdesign_experiment,
        surfpro_python=surfpro_python,
        surfpro_repo=surfpro_repo,
        surfpro_msms=surfpro_msms,
        surfpro_pdb_to_xyzrn=surfpro_pdb_to_xyzrn,
        surfpro_checkpoint=surfpro_checkpoint,
        rf3_checkpoint=rf3_checkpoint,
        rfd3_checkpoint=rfd3_checkpoint,
        carbondesign_repo=carbondesign_repo,
        rosetta_root=rosetta_root,
        molfile_to_params=molfile_to_params,
        haddock3_bin=haddock3_bin,
        autodock_gpu=autodock_gpu,
        autogrid4_bin=autogrid4_bin,
        ananas_bin=ananas_bin,
    )
    _preflight_selected_resources(
        selected=[
            name for name in selected_software
            if name != "protenix" or protenix_asset_rel_paths
        ],
        markers=preflight_markers,
        download_assets=args.download_public_assets,
        dry_run=args.dry_run,
        skip_submodules=args.skip_submodules,
        allow_missing_af3=args.allow_missing_af3,
        prepare_rapidock_source=prepare_rapidock_source,
        opendde_assets=opendde_assets,
        rapidock_repo=rapidock_repo,
        rapidock_weights=rapidock_weights,
        rf3_repo=rf3_repo,
        rf3_checkpoint=rf3_checkpoint,
        rfd3_checkpoint=rfd3_checkpoint,
        rf3_python=rf3_python,
        carbondesign_repo=carbondesign_repo,
        surfdesign_python=surfdesign_python,
        surfdesign_experiment=surfdesign_experiment,
        surfpro_python=surfpro_python,
        surfpro_msms=surfpro_msms,
        surfpro_pdb_to_xyzrn=surfpro_pdb_to_xyzrn,
        rosetta_root=rosetta_root,
        molfile_to_params=molfile_to_params,
        haddock3_wheel=haddock3_wheel,
        haddock3_bin=haddock3_bin,
        autodock_gpu=autodock_gpu,
        autogrid4_bin=autogrid4_bin,
        ananas_bin=ananas_bin,
    )
    if missing_selected_licenses:
        raise SystemExit(
            "Explicit license acceptance is required for selected software: "
            + ", ".join(
                f"--accept-license {license_id}"
                for license_id in missing_selected_licenses
            )
        )
    _preflight_hf_credentials(
        selected=selected_software,
        markers=preflight_markers,
        hf_cache=hf_cache,
        download_assets=args.download_public_assets,
        dry_run=args.dry_run,
    )
    os.environ.setdefault(
        "GH_ASSET_VALIDATION_CACHE", str(root / "cache" / "asset-validation")
    )
    if not args.dry_run:
        early_validation = tuple(
            name
            for name in selected_software
            if name not in {"nampnn", "surfdesign", "surfpro"}
            and not (args.download_public_assets and name in DOWNLOADABLE_ASSET_SOFTWARE)
            and not (
                name == "alphafold3"
                and args.allow_missing_af3
                and af3_weights is None
            )
        )
        _validate_selected_assets(
            early_validation,
            preflight_markers,
            surfpro_asset=SURFPRO_ASSETS[args.surfpro_model],
            protenix_asset_rel_paths=protenix_asset_rel_paths,
            opendde_asset_rel_paths=opendde_asset_rel_paths,
        )

    if not args.skip_build or not args.skip_submodules:
        _prepare_source_archive(dry_run=args.dry_run)

    if not args.skip_submodules:
        submodule_set = args.submodule_set or (
            "needed_softwares" if full_needed and not software_selection_explicit else "runtime"
        )
        selected_only = args.partial_runtime and args.submodule_set is None
        if selected_only:
            needed_sources = set(selected_software) - (inherited_software | site_software)
            if args.activate_checkout:
                needed_sources |= set(selected_software) - site_software
            elif args.skip_build:
                needed_sources -= IMAGE_SOFTWARE - {"nampnn"}
            # Only host runtimes using their vendored default need submodules;
            # --site-software is an explicit policy to use an existing runtime.
            extra_submodules = selected_submodules(sorted(needed_sources))
            if (not args.skip_build and args.fakeroot and not args.fakeroot_bin
                    and not shutil.which("fakeroot")
                    and not (root / "tools/fakeroot/bin/fakeroot").is_file()):
                extra_submodules = (*extra_submodules, "vendor/fakeroot")
        else:
            extra_submodules = selected_submodules(selected_software)
        if not selected_only or extra_submodules:
            _run(
                ["git", "submodule", "sync", "--recursive",
                 *(("--", *extra_submodules) if selected_only else ())],
                cwd=REPO_ROOT,
                dry_run=args.dry_run,
            )
            submodule_cmd = _submodule_update_command(
                submodule_set=submodule_set,
                depth=args.submodule_depth,
                jobs=args.submodule_jobs,
                extra_paths=extra_submodules,
                selected_only=selected_only,
            )
            _run(submodule_cmd, cwd=REPO_ROOT, dry_run=args.dry_run)
            _validate_submodule_indexes(
                dry_run=args.dry_run, selected_paths=extra_submodules if selected_only else None,
            )
            _apply_vendor_patches(
                dry_run=args.dry_run,
                selected_paths=extra_submodules if selected_only else None,
            )

    args.docker_bin_resolved = _detect_docker(args.docker_bin) if docker_needed else None
    if host_apptainer_needed:
        apptainer_build_tools_needed = bool(
            not args.skip_build
            and args.container_builder == "apptainer"
            and args.fakeroot
            and not args.fakeroot_bin
            and shutil.which("fakeroot") is None
        )
        apptainer_bin = _detect_apptainer(
            args.apptainer_bin,
            dry_run=args.dry_run,
            root=root,
            bootstrap=args.bootstrap_apptainer,
            build_tools=apptainer_build_tools_needed,
        )
        _check_apptainer_site_support(
            apptainer_bin=apptainer_bin,
            root=root,
            dry_run=args.dry_run,
            requires_uidmap=(
                not args.skip_build
                and args.container_builder == "apptainer"
                and args.fakeroot
                and not args.remote
            ),
        )
    else:
        apptainer_bin = args.apptainer_bin or "apptainer"

    if haddock3_bin is None and haddock3_wheel is not None:
        haddock3_bin = _ensure_haddock3_from_wheel(
            root=root,
            wheel=haddock3_wheel,
            dry_run=args.dry_run,
        )

    if not args.dry_run and "surfdesign" in selected_set:
        _require_path(
            surfdesign_repo / "src" / "models" / "generator.py",
            label="SurfDesign source",
        )
    if not args.dry_run and "surfpro" in selected_set:
        for source, label in (
            (
                surfpro_repo / "fairseq" / "models" / "surface_protein_model.py",
                "SurfPro source",
            ),
            (
                REPO_ROOT / "vendor" / "sru" / "sru" / "__init__.py",
                "SurfPro SRU source",
            ),
            (
                REPO_ROOT
                / "vendor"
                / "protein_sequence_models"
                / "sequence_models"
                / "__init__.py",
                "SurfPro sequence-models source",
            ),
        ):
            _require_path(source, label=label)

    if (
        not args.skip_build
        and args.container_builder == "apptainer"
        and args.fakeroot
    ):
        if args.fakeroot_bin:
            # Site-owned fakeroot may only work inside Apptainer's user
            # namespace. Let the real build exercise it; do not require that
            # it emulate foreign ownership on the host outside that namespace.
            binary = _expand(args.fakeroot_bin)
            if not args.dry_run:
                _require_path(binary, label="explicit fakeroot binary", executable=True)
                _run([str(binary), "--version"])
            args.fakeroot_bin_resolved = str(binary)
        else:
            args.fakeroot_bin_resolved = _ensure_fakeroot(root, dry_run=args.dry_run)

    surface_env = {}
    if "surfdesign" in selected_set:
        surface_env.update(
            {
                "GH_SURFDESIGN_PYTHON": surfdesign_python,
                "GH_SURFDESIGN_REPO": surfdesign_repo,
                "GH_WEIGHT_SURFDESIGN": surfdesign_experiment,
            }
        )
    if "surfpro" in selected_set:
        surface_env.update(
            {
                "GH_SURFPRO_PYTHON": surfpro_python,
                "GH_SURFPRO_REPO": surfpro_repo,
                "GH_SURFPRO_MSMS": surfpro_msms,
                "GH_SURFPRO_PDB_TO_XYZRN": surfpro_pdb_to_xyzrn,
                "GH_WEIGHT_SURFPRO": surfpro_checkpoint.parent,
            }
        )
    _run_host_env_setup(
        args,
        root=root,
        only_envs=host_env_only,
        env_overrides=surface_env,
    )

    if "dplm" in selected_set and dplm_python is None:
        dplm_python = root / "envs" / "dplm" / "bin" / "python"
    if "rpxdock" in selected_set and rpxdock_python is None:
        rpxdock_python = root / "envs" / "rpxdock" / "bin" / "python"
    if default_opendde_python and opendde_python is None:
        opendde_python = root / "envs" / "opendde" / "bin" / "python"
    if "esmfold2" in selected_set and esmfold2_python is None:
        esmfold2_python = root / "envs" / "esmfold2" / "bin" / "python"
    if "rapidock" in selected_set and rapidock_python is None:
        rapidock_python = root / "envs" / "rapidock" / "bin" / "python"

    surface_selection = tuple(
        name for name in selected_software if name in {"surfdesign", "surfpro"}
    )
    if surface_selection and not args.skip_import_smoke:
        _run_selected_host_import_smoke(
            args,
            selected=surface_selection,
            dplm_python=dplm_python,
            opendde_python=opendde_python,
            esmfold2_python=esmfold2_python,
            rapidock_python=rapidock_python,
            rpxdock_python=rpxdock_python,
            rapidock_repo=rapidock_repo,
            rf3_python=rf3_python,
            rf3_repo=rf3_repo,
            surfdesign_python=surfdesign_python,
            surfdesign_repo=surfdesign_repo,
            surfpro_python=surfpro_python,
            surfpro_repo=surfpro_repo,
            hf_cache=hf_cache,
        )

    if args.download_public_assets:
        download_selected = (
            selected_software
            if software_selection_explicit
            else ("alphafold2", "ligandmpnn", "protenix")
        )
        download_selected_set = set(download_selected)
        for cache in (
            boltz_cache if "boltz" in download_selected_set else None,
            chai_cache if "chai1" in download_selected_set else None,
            torch_cache
            if download_selected_set & {"esm2", "esmif", "esmfold"}
            else None,
            hf_cache if download_selected_set & (CONTAINER_PREFETCH_SOFTWARE | HOST_PREFETCH_SOFTWARE) else None,
        ):
            if cache is not None and not args.dry_run:
                cache.mkdir(parents=True, exist_ok=True)
        _download_public_assets(
            root=root,
            af2_data_dir=af2_data_dir,
            ligandmpnn_dir=ligandmpnn_dir,
            protenix_dir=protenix_dir,
            protenix_env_paths=protenix_env_paths,
            protenix_asset_rel_paths=protenix_asset_rel_paths,
            rhofold_checkpoint=rhofold_checkpoint,
            selected=download_selected,
            jobs=args.asset_download_jobs,
            dry_run=args.dry_run,
            opendde_assets=opendde_assets,
            opendde_asset_rel_paths=opendde_asset_rel_paths,
            rapidock_weights=rapidock_weights,
            rf3_checkpoint=rf3_checkpoint,
            rfd3_checkpoint=rfd3_checkpoint,
            surfpro_checkpoint=surfpro_checkpoint,
            surfpro_asset=SURFPRO_ASSETS[args.surfpro_model],
        )
        _run_host_asset_prefetch(
            args,
            selected=(download_selected_set & HOST_PREFETCH_SOFTWARE),
            dplm_python=dplm_python,
            esmfold2_python=esmfold2_python,
            hf_cache=hf_cache,
        )

    if software_selection_explicit and not args.skip_import_smoke:
        _run_selected_host_import_smoke(
            args,
            selected=tuple(
                name
                for name in selected_software
                if name not in {"surfdesign", "surfpro"} and (name != "opendde" or default_opendde_python)
            ),
            dplm_python=dplm_python,
            opendde_python=opendde_python,
            esmfold2_python=esmfold2_python,
            rapidock_python=rapidock_python,
            rpxdock_python=rpxdock_python,
            rapidock_repo=rapidock_repo,
            rf3_python=rf3_python,
            rf3_repo=rf3_repo,
            surfdesign_python=surfdesign_python,
            surfdesign_repo=surfdesign_repo,
            surfpro_python=surfpro_python,
            surfpro_repo=surfpro_repo,
            hf_cache=hf_cache,
            explicit_opendde_pythons=opendde_host_pythons,
        )

    if full_needed:
        if af2_data_dir is None:
            raise SystemExit("--af2-params is required for --needed-softwares full unless --download-public-assets is used.")
        if dplm_python is None:
            dplm_python = root / "envs" / "dplm" / "bin" / "python"
        if rpxdock_python is None:
            rpxdock_python = root / "envs" / "rpxdock" / "bin" / "python"
        if nampnn_python is None:
            nampnn_python = Path(args.container_python)
        for rel_path in (
            "vendor/dplm",
            "vendor/na_mpnn",
            "vendor/rpxdock",
            "vendor/willutil",
            "vendor/usalign/USalign",
            "astrolabe/assets/DAlphaBall.gcc",
        ):
            _require_path(REPO_ROOT / rel_path, label=rel_path, executable=rel_path.endswith(("USalign", "DAlphaBall.gcc")))
        _require_path(
            REPO_ROOT / "vendor" / "na_mpnn" / "models" / "design_model" / "s_19137.pt",
            label="NA-MPNN design model",
        )
        if libgfortran3 is None:
            raise SystemExit("--libgfortran3 is required for --needed-softwares full.")
        _require_path(libgfortran3 / "libgfortran.so.3", label="libgfortran.so.3")

    if software_selection_explicit and "nampnn" in selected_set:
        if nampnn_python is None:
            nampnn_python = Path(args.container_python)
        _require_path(
            REPO_ROOT / "vendor" / "na_mpnn" / "models" / "design_model" / "s_19137.pt",
            label="NA-MPNN design model",
        )
    if software_selection_explicit and "dalphaball" in selected_set:
        _require_path(
            REPO_ROOT / "astrolabe" / "assets" / "DAlphaBall.gcc",
            label="DAlphaBall executable",
            executable=True,
        )

    binds: list[str] = []
    env_defaults: dict[str, str] = {}
    env_prepends: list[tuple[str, str]] = []
    if nupack_packages is not None:
        _append_bind(binds, nupack_packages, "/opt/gh-site/nupack:ro")
        env_prepends.append(("PYTHONPATH", "/opt/gh-site/nupack"))
    elif "nupack" in selected_set:
        print(f"Site dependency: {SOFTWARE['nupack'].asset_source}")
    runtime_cache = root / "cache" / "runtime"
    if not args.dry_run:
        runtime_cache = _ensure_runtime_cache(root)
    _append_bind(binds, runtime_cache, "/cache/gh-runtime")
    env_defaults.update(
        {key: f"/cache/gh-runtime/{dirname}" for key, dirname in RUNTIME_CACHE_DIRS}
    )
    if not args.no_nv:
        # Apptainer's legacy --nv path on this driver exposes devices and
        # nvidia-smi but CUDA initialization needs this standard visibility
        # marker. CUDA_VISIBLE_DEVICES can still select a subset.
        env_defaults["NVIDIA_VISIBLE_DEVICES"] = "all"
        env_defaults["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env_defaults["GH_CUDA_PREINITIALIZE"] = "1"

    selected_required = lambda name: software_selection_explicit and name in selected_set
    if not software_selection_explicit or "alphafold3" in selected_set:
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=af3_weights,
            container_path="/models/alphafold3",
            env_key="GH_WEIGHT_AF3",
            required=af3_required or af3_from_env,
            label="AF3 weights",
        )
    if af2_data_dir is not None and (
        not software_selection_explicit or "alphafold2" in selected_set
    ):
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=af2_data_dir,
            container_path="/models/alphafold2",
            env_key="GH_WEIGHT_AF2",
            required=full_needed or selected_required("alphafold2") or af2_from_env,
            label="AF2 data dir",
            dry_run=args.dry_run,
        )
    if (
        (software_selection_explicit and "ligandmpnn" in selected_set)
        or (
            not software_selection_explicit
            and (
                ligandmpnn_dir.exists()
                or args.download_public_assets
                or full_needed
                or ligandmpnn_from_env
            )
        )
    ):
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=ligandmpnn_dir,
            container_path="/models/ligandmpnn",
            env_key="GH_WEIGHT_LIGANDMPNN",
            required=full_needed or selected_required("ligandmpnn") or ligandmpnn_from_env,
            label="LigandMPNN params",
            dry_run=args.dry_run,
        )

    if selected_required("protenix") and protenix_asset_rel_paths:
        _append_bind(binds, protenix_dir, "/models/protenix")
        for env_key, host_path in protenix_env_paths.items():
            _require_path(host_path, label=env_key)
        for rel_path in protenix_asset_rel_paths:
            env_key = PROTENIX_ENV_BY_REL_PATH[rel_path]
            host_path = _protenix_asset_path(protenix_dir, rel_path, protenix_env_paths)
            env_defaults[env_key] = _container_path_under_root(
                protenix_dir, host_path, "/models/protenix",
            )
            if args.dry_run:
                print(f"+ set {env_key}={env_defaults[env_key]}")
    protenix_env_keys = {
        key: PROTENIX_ENV_BY_REL_PATH[rel_path] for rel_path, key in PROTENIX_CONFIG_BY_REL_PATH.items()
    }
    for key, (host, target, supplied) in protenix_site_files.items():
        if not supplied:
            _append_bind(binds, host, f"{target}:ro")
        if key in protenix_env_keys:
            env_defaults.setdefault(protenix_env_keys[key], str(target))
        if args.dry_run:
            print(f"+ use Protenix site file {host} for {key}")
    for key, path in protenix_site_env.items():
        env_defaults.setdefault(key, path)
    for field, paths in protenix_site_ccd.items():
        if len(paths) == 1:
            env_defaults.setdefault(protenix_env_keys[f"protenix.{field}"], next(iter(paths.values())))

    if boltz_cache is not None and (
        not software_selection_explicit or "boltz" in selected_set
    ):
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=boltz_cache,
            container_path="/models/boltz",
            env_key="GH_WEIGHT_BOLTZ",
            required=selected_required("boltz") or boltz_from_env,
            label="Boltz cache",
            dry_run=args.dry_run,
        )

    if selected_required("chai1"):
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=chai_cache,
            container_path="/models/chai1",
            env_key="CHAI_DOWNLOADS_DIR",
            required=True,
            label="Chai-1 cache",
            dry_run=args.dry_run,
        )
    if software_selection_explicit and selected_set & {"esm2", "esmif", "esmfold"}:
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=torch_cache,
            container_path="/models/torch",
            env_key="TORCH_HOME",
            required=True,
            label="Torch model cache",
            dry_run=args.dry_run,
        )
    if software_selection_explicit and selected_set & {"esm3", "dplm", "esmfold2"}:
        _append_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=hf_cache,
            container_path="/models/huggingface",
            env_key="HF_HOME",
            required=True,
            label="Hugging Face cache",
            dry_run=args.dry_run,
        )
        env_defaults["HUGGINGFACE_HUB_CACHE"] = "/models/huggingface/hub"
        env_defaults["HF_HUB_OFFLINE"] = "1"
        env_defaults["TRANSFORMERS_OFFLINE"] = "1"
        for name, env_key in (
            ("esm3", "GH_ESM3_MODEL_SNAPSHOT"),
            ("dplm", "GH_DPLM_MODEL_SNAPSHOT"),
            ("esmfold2", "GH_ESMFOLD2_1_MODEL_SNAPSHOT"),
        ):
            if name in selected_set:
                relative_snapshot = hf_runtime_snapshot_path(
                    hf_cache, name
                ).relative_to(hf_cache)
                env_defaults[env_key] = str(
                    Path("/models/huggingface") / relative_snapshot
                )
        if "esmfold2" in selected_set:
            ccd_snapshot = hf_runtime_snapshot_path(
                hf_cache, "esmfold2-ccd"
            ).relative_to(hf_cache)
            env_defaults["ESMCFOLD_CCD_PATH"] = str(
                Path("/models/huggingface") / ccd_snapshot / "ccd.pkl"
            )
    if selected_required("rhofold"):
        if not args.dry_run:
            _require_path(rhofold_checkpoint, label="RhoFold checkpoint")
        _append_bind(binds, rhofold_checkpoint.parent, "/models/rhofold")
        env_defaults["GH_RHOFOLD_CHECKPOINT"] = (
            f"/models/rhofold/{rhofold_checkpoint.name}"
        )
    if selected_required("opendde"):
        if opendde_asset_rel_paths:
            _append_bind(binds, opendde_assets, "/models/opendde")
        if opendde_runtime_assets:
            env_defaults["OPENDDE_ROOT_DIR"] = "/models/opendde"
        binds.extend(opendde_model_binds)
        binds.extend(opendde_database_binds)
    if selected_required("surfpro"):
        if not args.dry_run:
            _require_path(surfpro_checkpoint, label="SurfPro checkpoint")
        _append_bind(binds, surfpro_checkpoint.parent, "/models/surfpro")
        env_defaults["GH_WEIGHT_SURFPRO"] = "/models/surfpro"

    if selected_required("rosetta") and "rosetta" not in site_software:
        env_defaults["GH_MOLFILE_TO_PARAMS"] = "/rosetta/molfile_to_params.py"
    else:
        _append_molfile_to_params_bind(
            binds=binds,
            env_defaults=env_defaults,
            rosetta_root=rosetta_root,
            molfile_to_params=molfile_to_params,
            required=False,
        )

    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=haddock3_bin,
        container_path="/usr/bin/haddock3",
        env_key="GH_HADDOCK3_BIN",
        required=full_needed or selected_required("haddock3"),
        label="HADDOCK3 executable",
        executable=True,
    )

    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=autodock_gpu,
        container_path="/usr/bin/autodock_gpu_128wi",
        env_key="GH_AUTODOCK_GPU",
        required=full_needed or selected_required("autodock-gpu"),
        label="AutoDock-GPU executable",
        executable=True,
    )
    if autodock_gpu is not None and autodock_gpu.exists():
        _append_bind(binds, autodock_gpu, "/usr/bin/autodock_gpu")

    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=autogrid4_bin,
        container_path="/usr/bin/autogrid4",
        env_key="GH_AUTOGRID4",
        required=full_needed or selected_required("autodock-gpu"),
        label="AutoGrid4 executable",
        executable=True,
    )
    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=dssp_bin,
        container_path="/usr/bin/dssp",
        env_key="GH_DSSP",
        required=False,
        label="DSSP executable",
        executable=True,
    )
    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=obabel_bin,
        container_path="/usr/local/bin/obabel",
        env_key="GH_OBABEL",
        required=False,
        label="OpenBabel executable",
        executable=True,
    )
    _append_file_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_path=vina_bin,
        container_path="/usr/bin/vina",
        env_key="GH_VINA",
        required=False,
        label="Vina executable",
        executable=True,
    )
    if selected_required("ananas") and "ananas" not in site_software:
        env_defaults["GH_ANANAS"] = "/usr/local/bin/AnAnaS"
    else:
        _append_file_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=ananas_bin,
            container_path="/tools/ananas/ananas",
            env_key="GH_ANANAS",
            required=False,
            label="AnAnaS executable",
            executable=True,
        )
    if usalign_bin is not None:
        _append_file_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_path=usalign_bin,
            container_path="/usr/local/bin/USalign",
            env_key="GH_USALIGN",
            required=usalign_from_env,
            label="USalign executable",
            executable=True,
        )
    elif full_needed or selected_required("usalign"):
        env_defaults["GH_USALIGN"] = f"{args.container_repo_root}/vendor/usalign/USalign"

    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=meeko_python,
        container_prefix="/envs/meeko",
        env_key="GH_MEEKO_PYTHON",
        required=False,
        label="Meeko Python",
    )
    if args.meeko_pythonpath:
        env_defaults["GH_MEEKO_PYTHONPATH"] = args.meeko_pythonpath

    dplm_host_python = (
        dplm_python if dplm_python is not None and dplm_python.is_absolute() else None
    )
    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=dplm_host_python,
        container_prefix="/envs/dplm",
        env_key="GH_DPLM_PYTHON",
        required=selected_required("dplm") or (full_needed and dplm_host_python is not None),
        label="DPLM Python",
        dry_run=args.dry_run,
    )
    if dplm_python is not None and not dplm_python.is_absolute():
        env_defaults["GH_DPLM_PYTHON"] = str(dplm_python)
    if args.dplm_repo or full_needed or "dplm" in selected_set:
        env_defaults["GH_DPLM_REPO"] = args.dplm_repo or f"{args.container_repo_root}/vendor/dplm"

    nampnn_host_python = (
        nampnn_python if nampnn_python is not None and nampnn_python.is_absolute() else None
    )
    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=nampnn_host_python,
        container_prefix="/envs/nampnn",
        env_key="GH_NAMPNN_PYTHON",
        required=selected_required("nampnn") and nampnn_host_python is not None,
        label="NA-MPNN Python",
    )
    if nampnn_python is not None and not nampnn_python.is_absolute():
        env_defaults["GH_NAMPNN_PYTHON"] = str(nampnn_python)
    if args.nampnn_repo or full_needed or "nampnn" in selected_set:
        env_defaults["GH_NAMPNN_REPO"] = args.nampnn_repo or f"{args.container_repo_root}/vendor/na_mpnn"

    rpxdock_host_python = (
        rpxdock_python if rpxdock_python is not None and rpxdock_python.is_absolute() else None
    )
    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=rpxdock_host_python,
        container_prefix="/envs/rpxdock",
        env_key="GH_RPXDOCK_PYTHON",
        required=selected_required("rpxdock") or (full_needed and rpxdock_host_python is not None),
        label="RPXDock Python",
    )
    if rpxdock_python is not None and not rpxdock_python.is_absolute():
        env_defaults["GH_RPXDOCK_PYTHON"] = str(rpxdock_python)
    if args.rpxdock_repo or full_needed or "rpxdock" in selected_set:
        env_defaults["GH_RPXDOCK_REPO"] = args.rpxdock_repo or f"{args.container_repo_root}/vendor/rpxdock"
    if args.willutil_repo or full_needed or "rpxdock" in selected_set:
        env_defaults["GH_WILLUTIL_REPO"] = args.willutil_repo or f"{args.container_repo_root}/vendor/willutil"

    opendde_host_python = (
        opendde_python if opendde_python is not None and opendde_python.is_absolute() else None
    )
    if runner_opendde_python is None:
        _append_python_env_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_python=opendde_host_python,
            container_prefix="/envs/opendde",
            env_key="GH_OPENDDE_PYTHON",
            required=default_opendde_python,
            label="OpenDDE Python",
            dry_run=args.dry_run,
        )
    if selected_required("opendde"):
        env_defaults["GH_OPENDDE_REPO"] = f"{args.container_repo_root}/vendor/opendde"
        _bind_command_inputs(
            {"required_commands": explicit_opendde_pythons, "required_paths": {}},
            binds, args.extra_bind,
        )

    esmfold2_host_python = (
        esmfold2_python
        if esmfold2_python is not None and esmfold2_python.is_absolute()
        else None
    )
    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=esmfold2_host_python,
        container_prefix="/envs/esmfold2",
        env_key="GH_ESMFOLD2_PYTHON",
        required=selected_required("esmfold2"),
        label="ESMFold2 Python",
        dry_run=args.dry_run,
    )
    if selected_required("esmfold2"):
        env_defaults["GH_ESMFOLD2_ESM_REPO"] = f"{args.container_repo_root}/vendor/biohub_esm"

    if selected_required("surfdesign"):
        _require_path(
            surfdesign_repo / "src" / "models" / "generator.py",
            label="SurfDesign source",
        )
        _require_path(surfdesign_experiment, label="SurfDesign experiment")
        assert surfdesign_experiment is not None
        _append_python_env_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_python=surfdesign_python,
            container_prefix="/envs/surfdesign",
            env_key="GH_SURFDESIGN_PYTHON",
            required=True,
            label="SurfDesign Python",
        )
        _append_bind(binds, surfdesign_repo, "/ext/surfdesign")
        _append_bind(binds, surfdesign_experiment, "/models/surfdesign")
        env_defaults["GH_SURFDESIGN_REPO"] = "/ext/surfdesign"
        env_defaults["GH_WEIGHT_SURFDESIGN"] = "/models/surfdesign"

    if selected_required("surfpro"):
        _require_path(
            surfpro_repo / "fairseq" / "models" / "surface_protein_model.py",
            label="SurfPro source",
        )
        _require_path(surfpro_msms, label="SurfPro MSMS", executable=True)
        _require_path(
            surfpro_pdb_to_xyzrn,
            label="SurfPro pdb_to_xyzrn",
            executable=True,
        )
        assert surfpro_msms is not None and surfpro_pdb_to_xyzrn is not None
        _require_path(
            surfpro_pdb_to_xyzrn.parent / "atmtypenumbers",
            label="SurfPro atmtypenumbers",
        )
        sru_repo = REPO_ROOT / "vendor" / "sru"
        sequence_models_repo = REPO_ROOT / "vendor" / "protein_sequence_models"
        _require_path(sru_repo / "sru" / "__init__.py", label="SurfPro SRU source")
        _require_path(
            sequence_models_repo / "sequence_models" / "__init__.py",
            label="SurfPro sequence-models source",
        )
        _append_python_env_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_python=surfpro_python,
            container_prefix="/envs/surfpro",
            env_key="GH_SURFPRO_PYTHON",
            required=True,
            label="SurfPro Python",
        )
        _append_bind(binds, surfpro_repo, "/ext/surfpro")
        _append_bind(binds, sru_repo, "/ext/sru")
        _append_bind(binds, sequence_models_repo, "/ext/protein_sequence_models")
        msms = surfpro_msms.resolve()
        pdb_to_xyzrn = surfpro_pdb_to_xyzrn.resolve()
        _append_bind(binds, msms.parent, "/tools/surfpro/msms")
        _append_bind(
            binds,
            pdb_to_xyzrn.parent,
            "/tools/surfpro/pdb_to_xyzrn",
        )
        env_defaults["GH_SURFPRO_REPO"] = "/ext/surfpro"
        env_defaults["GH_SURFPRO_PYTHONPATH"] = (
            "/ext/surfpro:/ext/sru:/ext/protein_sequence_models"
        )
        env_defaults["GH_SURFPRO_MSMS"] = f"/tools/surfpro/msms/{msms.name}"
        env_defaults["GH_SURFPRO_PDB_TO_XYZRN"] = (
            f"/tools/surfpro/pdb_to_xyzrn/{pdb_to_xyzrn.name}"
        )

    rapidock_host_python = (
        rapidock_python
        if rapidock_python is not None and rapidock_python.is_absolute()
        else None
    )
    _append_python_env_bind_and_env(
        binds=binds,
        env_defaults=env_defaults,
        host_python=rapidock_host_python,
        container_prefix="/envs/rapidock",
        env_key="GH_RAPIDOCK_PYTHON",
        required=selected_required("rapidock"),
        label="RAPiDock Python",
        dry_run=args.dry_run,
    )
    if selected_required("rapidock"):
        if not args.dry_run:
            _require_path(rapidock_repo, label="RAPiDock repository")
            _require_path(rapidock_weights, label="RAPiDock checkpoint directory")
        _append_bind(binds, rapidock_repo, "/ext/rapidock")
        _append_bind(binds, rapidock_weights, "/models/rapidock")
        env_defaults["GH_RAPIDOCK_REPO"] = "/ext/rapidock"
        env_defaults["GH_WEIGHT_RAPIDOCK"] = "/models/rapidock"

    if selected_set & {"rf3", "rfd3"}:
        _require_path(rf3_repo, label="Foundry RF3/RFD3 repository")
        _require_path(rf3_python, label="Foundry RF3/RFD3 Python", executable=True)
        assert rf3_repo is not None and rf3_python is not None
        _append_bind(binds, rf3_repo, "/ext/rf3")
        _append_python_env_bind_and_env(
            binds=binds,
            env_defaults=env_defaults,
            host_python=rf3_python,
            container_prefix="/envs/rf3",
            env_key="GH_RF3_PYTHON",
            required=True,
            label="Foundry RF3/RFD3 Python",
        )
        env_defaults["GH_RF3_REPO"] = "/ext/rf3"
    if selected_required("rf3"):
        assert rf3_checkpoint is not None
        if not args.dry_run:
            _require_path(rf3_checkpoint, label="RF3 checkpoint")
        _append_bind(binds, rf3_checkpoint, "/models/rf3/model.pt")
        env_defaults["GH_WEIGHT_RF3"] = "/models/rf3/model.pt"
    if selected_required("rfd3"):
        assert rfd3_checkpoint is not None
        if not args.dry_run:
            _require_path(rfd3_checkpoint, label="RFD3 checkpoint")
        _append_bind(binds, rfd3_checkpoint, "/models/rfd3/model.pt")
        env_defaults["GH_WEIGHT_RFD3"] = "/models/rfd3/model.pt"

    if selected_required("carbondesign"):
        _require_path(carbondesign_repo, label="CarbonDesign repository")
        assert carbondesign_repo is not None
        for rel_path in (
            "params/carbondesign_default.ckpt",
            "config/config_model_mrf_pair_enable_esm_sc.json",
            "config/config_data_mrf2.json",
        ):
            _require_path(carbondesign_repo / rel_path, label=f"CarbonDesign {rel_path}")
        _append_bind(binds, carbondesign_repo, "/ext/carbondesign")
        env_defaults["GH_CARBONDESIGN_REPO"] = "/ext/carbondesign"

    if full_needed or selected_required("dalphaball"):
        env_defaults["GH_DALPHABALL"] = f"{args.container_repo_root}/astrolabe/assets/DAlphaBall.gcc"

    if libgfortran3 is not None:
        _append_bind(binds, libgfortran3, "/host-libs/libgfortran3")
        env_prepends.append(("LD_LIBRARY_PATH", "/host-libs/libgfortran3"))
        env_defaults["APPTAINERENV_LD_LIBRARY_PATH"] = "/host-libs/libgfortran3"

    runtime_markers = {}
    if "fpocket" in selected_set:
        managed = root / "envs" / "fpocket"
        if fpocket_uses_default:
            fpocket_aliases["GH_FPOCKET"] = fpocket_site_default
        for key, command in sorted(fpocket_aliases.items()):
            from_managed = command == "fpocket" and shutil.which(command) is None and "fpocket" not in site_software
            if from_managed:
                binary = managed / "bin" / "fpocket"
                if not args.dry_run:
                    _require_path(binary, label=key, executable=True)
            else:
                binary = _fpocket_host_binary(command, label=key)
            runtime_markers.setdefault("fpocket", []).append(binary)
            prefix = binary.parent.parent
            if from_managed or (binary.parent.name == "bin" and (prefix / "conda-meta").is_dir()):
                _append_bind(binds, prefix, f"{prefix}:ro")
                target = str(binary)
                if key != "GH_FPOCKET" and not Path(command).is_absolute():
                    _prepend_container_path(env_defaults, str(binary.parent))
                elif Path(command).is_absolute() and command != target:
                    _append_bind(binds, binary, f"{command}:ro")
            elif Path(command).is_absolute():
                target = command
                _append_bind(binds, binary, f"{target}:ro")
            else:
                target = "/tools/site/fpocket" if key == "GH_FPOCKET" else f"/tools/{command}"
                _append_bind(binds, binary, f"{target}:ro")
                if key != "GH_FPOCKET":
                    _prepend_container_path(env_defaults, "/tools")
            if key == "GH_FPOCKET":
                env_defaults["GH_FPOCKET"] = target
    if "propka" in selected_set and "GH_PROPKA_PYTHON" not in provided_env:
        from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY
        from astrolabe.structure_processors.propka_runtime import probe_propka_python

        python = Path(propka_site) if propka_site else root / "envs" / "propka" / "bin" / "python"
        if not args.dry_run:
            try:
                probe_propka_python(python)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        if python.is_file():
            runtime_markers["propka"] = [python]
            _bind_selected_site_environment(
                {PROPKA_PYTHON_KEY: str(python.absolute())}, binds=binds,
                env_defaults=env_defaults, overridden=set(),
            )
    if "hole" in selected_set and "hole" not in site_software:
        prefix = root / "envs" / "hole2"
        radius = prefix / "share" / "hole2" / "rad" / "simple.rad"
        if not args.dry_run:
            _require_path(prefix / "bin" / "hole", label="HOLE2", executable=True)
            _require_path(radius, label="HOLE2 radius table")
        _append_bind(binds, prefix, f"{prefix}:ro")
        runtime_markers["hole"] = [prefix / "bin" / "hole", radius]
        _prepend_container_path(env_defaults, str(prefix / "bin"))
        env_defaults["GH_HOLE_RADIUS_FILE"] = str(radius)
    elif "hole" in selected_set:
        if hole_site_binary:
            _append_bind(binds, Path(hole_site_binary), "/tools/hole:ro")
            _prepend_container_path(env_defaults, "/tools")
        if hole_site_radius and "GH_HOLE_RADIUS_FILE" not in provided_env:
            radius = _expand(hole_site_radius)
            if not args.dry_run:
                _require_path(radius, label="HOLE radius table")
            _append_bind(binds, radius, f"{radius}:ro")
            env_defaults["GH_HOLE_RADIUS_FILE"] = str(radius)
        if selection is not None:
            explicit_hole = {
                f"{item['consumer']}.{field}": asset["value"]
                for item in selection["required_hole_assets"]
                for field, asset in item["assets"].items()
                if asset["source"] not in {"PATH", "GH_HOLE_RADIUS_FILE"}
            }
            _bind_command_inputs({"required_paths": explicit_hole, "required_commands": {}}, binds, args.extra_bind)
    for service in (selection or {}).get("attached_services", []):
        from astrolabe.evaluators.inference_service import probe_socket

        socket = Path(service["socket"]).absolute()
        if not args.dry_run:
            try:
                probe_socket(socket)
            except OSError as exc:
                raise SystemExit(f"AF3 service {service['alias']} at {socket}: {exc}") from exc
        _append_bind(binds, socket.parent, str(socket.parent))
    if "hmmer" in selected_set:
        container_bindir = "/usr/bin"
        if args.hmmer_bin_dir:
            hmdir = _expand(args.hmmer_bin_dir)
            container_bindir = "/tools/hmmer/bin"
            for program in args.hmmer_programs:
                binary = _require_path(hmdir / program, label=f"HMMER {program}", executable=True)
                _append_bind(binds, binary, f"{container_bindir}/{program}:ro")
                runtime_markers.setdefault("hmmer", []).append(binary)
            # Apptainer prepends to the image's PATH, including its Python.
            _prepend_container_path(env_defaults, container_bindir)
        elif "hmmer" in site_software:
            raise SystemExit("Site HMMER is not on PATH; use --hmmer-bin-dir.")
        env_defaults["GH_HMMER_DIR"] = container_bindir
        for program in args.hmmer_programs:
            env_defaults[f"GH_{program.upper()}"] = f"{container_bindir}/{program}"
    if "af3-turboab" in selected_set:
        try:
            turboab_binds, turboab_env, turboab_files = _prepare_turboab_databases(
                root, (selection or {}).get("turboab_databases", {}),
                clone_root=args.clone_root, dry_run=args.dry_run,
            )
        except (OSError, ValueError) as exc:
            raise SystemExit(f"AF3-TurboAb setup failed: {exc}") from exc
        binds.extend(turboab_binds)
        env_defaults.update(turboab_env)
    if args.partial_runtime and "usalign" in selected_set and usalign_bin is None:
        env_defaults["GH_USALIGN"] = "/usr/bin/USalign"

    if selection is not None:
        _bind_selected_site_environment(
            selection["environment_paths"], binds=binds, env_defaults=env_defaults,
            overridden=set(provided_env),
        )
    if command_deps:
        _bind_command_inputs(command_deps, binds, args.extra_bind)
    if selection is not None:
        explicit = {
            f"{index}.{asset['scope']}.{asset['field']}": asset["path"]
            for index, asset in enumerate(selection["backend_resources"])
            if _site_backend_resource(asset)
            and f"{asset['scope']}.{asset['field']}" not in protenix_site_files
        }
        _bind_command_inputs({"required_paths": explicit, "required_commands": {}}, binds, args.extra_bind)
    binds.extend(args.extra_bind)
    for key, value in provided_env.items():
        env_defaults[key] = value
    for raw in args.prepend_env:
        env_prepends.append(_parse_assignment(raw, "--prepend-env"))

    resolved_boltz_cache = boltz_cache or root / "assets" / "boltz"
    markers = _asset_markers(
        af3_weights=af3_weights,
        af2_data_dir=af2_data_dir,
        ligandmpnn_dir=ligandmpnn_dir,
        protenix_dir=protenix_dir,
        protenix_env_paths=protenix_env_paths,
        protenix_asset_rel_paths=protenix_asset_rel_paths,
        boltz_cache=resolved_boltz_cache,
        chai_cache=chai_cache,
        torch_cache=torch_cache,
        hf_cache=hf_cache,
        rhofold_checkpoint=rhofold_checkpoint,
        opendde_assets=opendde_assets,
        opendde_asset_rel_paths=opendde_asset_rel_paths,
        opendde_site_files=opendde_site_files,
        rapidock_weights=rapidock_weights,
        surfdesign_python=surfdesign_python,
        surfdesign_repo=surfdesign_repo,
        surfdesign_experiment=surfdesign_experiment,
        surfpro_python=surfpro_python,
        surfpro_repo=surfpro_repo,
        surfpro_msms=surfpro_msms,
        surfpro_pdb_to_xyzrn=surfpro_pdb_to_xyzrn,
        surfpro_checkpoint=surfpro_checkpoint,
        rf3_checkpoint=rf3_checkpoint,
        rfd3_checkpoint=rfd3_checkpoint,
        carbondesign_repo=carbondesign_repo,
        rosetta_root=rosetta_root,
        molfile_to_params=molfile_to_params,
        haddock3_bin=haddock3_bin,
        autodock_gpu=autodock_gpu,
        autogrid4_bin=autogrid4_bin,
        ananas_bin=ananas_bin,
    )
    if "af3-turboab" in selected_set:
        markers["af3-turboab"] = turboab_files
    markers.update(runtime_markers)
    if not args.dry_run:
        deferred_prefetch = (
            selected_set & CONTAINER_PREFETCH_SOFTWARE
            if args.download_public_assets
            else set()
        )
        prebuild_selection = tuple(
            name
            for name in selected_software
            if name not in deferred_prefetch
            and (
                name != "alphafold3"
                or not args.allow_missing_af3
                or af3_weights is not None
            )
        )
        _validate_selected_assets(
            prebuild_selection,
            markers,
            surfpro_asset=SURFPRO_ASSETS[args.surfpro_model],
            protenix_asset_rel_paths=protenix_asset_rel_paths,
            opendde_asset_rel_paths=opendde_asset_rel_paths,
        )

    if not args.skip_build:
        if not args.partial_runtime or "alphafold3" in added_software:
            args.af3_build_data_inputs = _stage_af3_build_data_cache(
                root=root,
                build_cache=args.container_build_cache,
                ccd_pickle=args.af3_ccd_pickle,
                chemical_component_sets_pickle=args.af3_chemical_component_sets_pickle,
                components_cif=args.af3_components_cif,
                dry_run=args.dry_run,
            )
        if "pyrosetta" in (added_software if args.partial_runtime else selected_set):
            pyrosetta_input = _stage_pyrosetta_wheel_cache(
                root=root,
                build_cache=args.container_build_cache,
                wheel=args.pyrosetta_wheel,
                dry_run=args.dry_run,
            )
            if pyrosetta_input is not None:
                args.af3_build_data_inputs.append(pyrosetta_input)
        if "ananas" in (added_software if args.partial_runtime else selected_set):
            args.af3_build_data_inputs.append(
                _stage_ananas_archive_cache(
                    build_cache=args.container_build_cache,
                    dry_run=args.dry_run,
                )
            )
        if "rosetta" in (added_software if args.partial_runtime else selected_set):
            args.af3_build_data_inputs.append(
                _stage_rosetta_tools_cache(
                    build_cache=args.container_build_cache,
                    dry_run=args.dry_run,
                )
            )
        _build_sif(args, apptainer_bin=apptainer_bin, sif=sif, root=root)

    if runner_needed:
        _run(
            _container_inspect_command(args, apptainer_bin=apptainer_bin, sif=sif),
            dry_run=args.dry_run,
        )

    _write_site_profile(
        site_profile,
        profile=args.profile,
        apptainer_bin=apptainer_bin,
        sif=sif,
        runner=runner,
        binds=binds,
        env_defaults=env_defaults,
        env_prepends=env_prepends,
        container_repo_root=args.container_repo_root,
        container_python=args.container_python,
        use_nv=not args.no_nv,
        runner_backend=args.runner_backend,
        docker_bin=args.docker_bin_resolved,
        docker_image=args.runner_docker_image,
        overlays=overlays,
        dry_run=args.dry_run,
    )
    if runner_needed:
        _write_runner_from_profile(site_profile, dry_run=args.dry_run)
    else:
        print(
            "Skipped runner generation because build, import smoke, and doctor were skipped; "
            "install a supported runner backend before generating or using the runner."
        )

    prefetch_names = selected_set & CONTAINER_PREFETCH_SOFTWARE
    if container_prefetch_selected and not args.dry_run:
        missing_prefetch = set()
        for name in prefetch_names:
            try:
                _validate_selected_assets(
                    (name,),
                    markers,
                    surfpro_asset=SURFPRO_ASSETS[args.surfpro_model],
                )
            except (RuntimeError, SystemExit):
                missing_prefetch.add(name)
        prefetch_names = missing_prefetch
    if container_prefetch_selected and prefetch_names:
        _run_prefetch_command(
            args,
            python=runner,
            selected=prefetch_names,
            boltz_cache=resolved_boltz_cache,
            chai_cache=chai_cache,
            torch_cache=torch_cache,
            hf_cache=hf_cache,
            container_paths=True,
        )

    if software_selection_explicit and not args.dry_run:
        validation_selection = tuple(
            name
            for name in selected_software
            if name != "alphafold3" or not args.allow_missing_af3 or af3_weights is not None
        )
        _validate_selected_assets(
            validation_selection,
            markers,
            surfpro_asset=SURFPRO_ASSETS[args.surfpro_model],
            protenix_asset_rel_paths=protenix_asset_rel_paths,
            opendde_asset_rel_paths=opendde_asset_rel_paths,
        )

    import_checks_started = time.monotonic()
    if not args.skip_import_smoke:
        _run_import_smoke(
            args,
            runner,
            selected=selected_software if software_selection_explicit else None,
            opendde_uses_container_python=container_opendde_python,
        )

    if not args.skip_doctor:
        _run_doctor(args, runner)

    container_identity = (
        None
        if args.dry_run or not runner_needed
        else prebuilt_container_identity
        or _sif_identity(
            sif,
            build_features=args.container_build_features,
            require_build_metadata=True,
        )
    )
    if container_identity is not None:
        container_identity["import_smoke_passed"] = not args.skip_import_smoke
        container_identity["doctor_passed"] = not args.skip_doctor
    if protenix_site_files:
        site_markers = dict.fromkeys(host for host, _, _ in protenix_site_files.values())
        markers["protenix"].extend(path for path in site_markers if path not in markers["protenix"])
    _write_software_manifest(
        software_manifest,
        selected=selected_software,
        markers=markers,
        accepted_licenses=accepted_licenses,
        dry_run=args.dry_run,
        container_identity=container_identity,
        selected_asset_variants={"surfpro": args.surfpro_model},
        protenix_asset_rel_paths=protenix_asset_rel_paths,
        opendde_asset_rel_paths=opendde_asset_rel_paths,
    )

    if (args.skip_build and args.runner_backend == "apptainer" and not overlays and not env_prepends
            and args.partial_runtime and set(selected_software) == {"alphafold3"}
            and not args.dry_run and container_identity is not None and not args.no_nv
            and not args.skip_doctor and not args.skip_import_smoke):
        from installation.qualified_setup import publish_cached_af3_entry
        image_checks_seconds += time.monotonic() - import_checks_started
        entry = publish_cached_af3_entry(root, REPO_ROOT, site_profile, container_identity)
        _write_json(root / "assets/cached-af3-install.json", {
            "method": "prebuilt-image", "image": container_identity, "entry": str(entry),
            "af3_install_scope": af3_install_scope(), "validation_seconds": image_checks_seconds,
            "other_setup_seconds": time.monotonic() - image_setup_started - image_checks_seconds,
            "image_download_bytes": 0, "model_download_bytes": 0, "inference_executed": False,
        })
        print(f"Installed AF3 image entry: {entry}")
    _clean_dedicated_bootstrap_cache(root, dry_run=args.dry_run)
    if not args.dry_run:
        _ensure_runtime_cache(root)
        if runner_needed:
            _validate_runner_bind_sources(binds)

    if args.activate_checkout:
        _write_checkout_activation(runner, dry_run=args.dry_run)

    if args.dry_run:
        print("Dry run complete. No container was built or runtime validated.")
    elif not runner_needed:
        print("Source/profile preparation complete. No runnable environment was generated; "
              "rerun without the build/import/doctor skip flags to install and validate one.")
    elif args.activate_checkout:
        print("Bootstrap complete. Use: ./scripts/astrolabe ...")
    else:
        print(f"Bootstrap complete. Use: ASTROLABE_PY={runner} scripts/astrolabe ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

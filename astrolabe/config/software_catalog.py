#!/usr/bin/env python3
"""Declarative software selection for the GH container bootstrap."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
import json
from typing import Iterable

from astrolabe.evaluators.af3_turboab_assets import RELEASE, RELEASE_URL
from astrolabe.evaluators.rna_backend_catalog import RNA_BACKENDS


# Build features with concrete recipes. Names absent here either use a host
# environment, explicit site resources, or source/checkpoints already in-tree.
IMAGE_SOFTWARE = frozenset({
    "alphafold3", "alphafold2", "protenix", "rhofold", "chai1", "boltz",
    "esm2-runtime", "esm2", "esmif", "esmfold", "esm3", "ligandmpnn", "nampnn",
    "dssp", "openbabel", "autodock-vina", "meeko", "hmmer", "usalign",
    "pyrosetta", "ananas", "rosetta", "gemmi", "biotite",
    "anarcii", "abnumber", "prody", "kalign", "cxx", "viennarna", "openmm",
})
LICENSED_IMAGE_SOFTWARE = frozenset({"pyrosetta", "ananas", "rosetta"})


# Each Biohub v3.5.1 checkpoint bundles its own ESMC backbone.
ESMFOLD2_MODEL_REVISIONS = {
    "biohub/ESMFold2.1": "3d5aa4942daeadab5a45d5485193e59848a62100",
    "biohub/ESMFold2.1-Fast": "73e24c78cc3e437bb9b151a80abd375f24030c60",
}
ESMFOLD2_CCD_REPO = "biohub/ESMFold2"
ESMFOLD2_CCD_REVISION = "1ebf0e3481a5184eb6171d40615c79e384b48796"


MODEL_LICENSE_URLS = {
    "af3-terms": "https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md",
    "esmfold2-aup": "https://biohub.org/acceptable-use-policy/",
    "opendde-v2-community": "https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/LICENSE-OpenDDE-v2.md",
    "pyrosetta-license": "https://www.pyrosetta.org/home/licensing-pyrosetta",
    "rosetta-license": "https://github.com/RosettaCommons/rosetta/blob/main/LICENSE.md",
    "esm3-noncommercial": "https://www.evolutionaryscale.ai/policies/cambrian-non-commercial-license-agreement",
}


def af3_install_scope():
    """Installation policy only; never override a workflow's explicit MSA or template inputs."""
    return {"full_sequence_databases": {"download": False, "required": False, "bytes": 0},
            "external_msa": "task-supplied", "parameters": "authorized-local-original"}


@dataclass(frozen=True)
class SoftwareSpec:
    name: str
    summary: str
    asset_policy: str
    asset_source: str
    host_envs: tuple[str, ...] = ()
    submodules: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    license_id: str | None = None
    asset_urls: tuple[str, ...] = ()
    revision: str | None = None


SOFTWARE: dict[str, SoftwareSpec] = {
    "nupack": SoftwareSpec(
        "nupack", "NUPACK RNA secondary scoring runtime", "restricted-site",
        "Supply an authorized NUPACK 4 installation with --nupack-site-packages.",
        asset_urls=("https://docs.nupack.org/start/",),
    ),
    "viennarna": SoftwareSpec(
        "viennarna", "ViennaRNA secondary scoring runtime", "bundled-build",
        "Install the selected ViennaRNA Python wheel into the image.",
        asset_urls=("https://pypi.org/project/ViennaRNA/2.7.2/",),
        revision="2.7.2",
    ),
    "openmm": SoftwareSpec(
        "openmm", "OpenMM Amber relaxation runtime", "bundled-build",
        "Install the selected OpenMM Python wheel into the image.",
        asset_urls=("https://pypi.org/project/OpenMM/8.2.0/",),
        revision="8.2.0",
    ),
    "gemmi": SoftwareSpec(
        "gemmi", "Coordinate reader for native selectors", "bundled-build",
        "Use the shared container wheel lock or the selectors extra in the site Python runtime.",
    ),
    "biotite": SoftwareSpec(
        "biotite", "SASA and atom arrays for coordinate selectors and alanine preprocessing", "bundled-build",
        "Use the shared container wheel lock or the selectors extra in the site Python runtime.",
    ),
    "prody": SoftwareSpec(
        "prody", "Structure alignment and coordinate operations", "bundled-build",
        "Install ProDy from the shared Python runtime lock.",
    ),
    "anarcii": SoftwareSpec(
        "anarcii", "ANARCII CDR numbering", "bundled-build",
        "Add the pinned ANARCII 2.0.8 wheel to the shared image or use the "
        "antibody-selectors extra in the site Python runtime.",
        asset_urls=("https://pypi.org/project/anarcii/2.0.8/",),
        revision="2.0.8",
    ),
    "abnumber": SoftwareSpec(
        "abnumber", "AbNumber CDR numbering", "bundled-build",
        "Add AbNumber 0.4.4 and legacy ANARCI 2026.2.13.2 to the shared image. "
        "The selected HMMER installation must expose hmmscan on PATH.",
        requires=("anarcii", "hmmer"),
        asset_urls=("https://pypi.org/project/abnumber/0.4.4/", "https://pypi.org/project/ANARCI/2026.2.13.2/"),
        revision="0.4.4",
    ),
    "tmol": SoftwareSpec(
        "tmol", "TMol interface-energy scoring", "manual",
        "Use a site Astrolabe runtime with a compatible in-process TMol build. "
        "TMol 0.2.0 requires Torch >=2.11 and Biotite 1.6.0.",
    ),
    "hole": SoftwareSpec(
        "hole", "HOLE pore scan and verification of bound scan inputs", "managed-host",
        "For new scans without site settings, install the pinned HOLE2 executable and "
        "radius table together. Existing files or scan bindings use their configured pair.",
        host_envs=("hole2",),
    ),
    "mol1": SoftwareSpec(
        "mol1", "Molence Mol-1 automatic base/Constraint native evaluator", "manual",
        "Supply pinned external source, separate base/Constraint checkpoints, local common assets and isolated interpreter; see docs/mol1_constraint.md",
        host_envs=("mol1",),
        asset_urls=(
            "https://github.com/molence/Mol-1/tree/9e85ad16b3d7031dd92c34d99f895ee65547038b",
            "https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt",
            "https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-constraint.pt",
        ),
        revision="9e85ad16b3d7031dd92c34d99f895ee65547038b",
        license_id="Apache-2.0",
    ),
    "rfd4": SoftwareSpec(
        "rfd4", "RFD4 native sequence/structure mutator", "manual",
        "Supply the accepted RFD4 source, model.safetensors/config.json and isolated interpreter; no geometry guide",
    ),
    "vdm_ligand": SoftwareSpec(
        "vdm_ligand", "vdM Designer ligand-anchored proposals", "manual-assets",
        "Supply the selected Designer interpreter (python_bin), source (repo_path), "
        "COMBS database (database_path) and chemical-group atom map (cg_atommap). "
        "The selected Designer must support --defer_clashes when multi_site is enabled.",
    ),
    "vdm_pair": SoftwareSpec(
        "vdm_pair", "Local vdM pair geometry library", "manual-assets",
        "Supply a v1/v2 library through library_path or GH_VDM_PAIR_LIBRARY, "
        "and the lineage site_map if configured.",
    ),
    "proton_pottsmpnn": SoftwareSpec(
        "proton_pottsmpnn", "Proton-PottsMPNN joint design and state scoring", "manual",
        "Pinned patched source plus external checkpoint, EV6 labeller assets, HBPLUS and isolated Python; see docs/proton_installation.md",
        asset_urls=("https://github.com/christian-creator/ProtonPottsMPNN",),
        revision="09682abfa7d20e0abcdeea0490b7a4b1c190aee3",
    ),
    "propka": SoftwareSpec(
        "propka", "PROPKA 3.5.1 for Wyman endpoint integration", "managed-host",
        "Install the isolated propka host environment or supply its equivalent via "
        "GH_PROPKA_PYTHON or subprocess_envs.propka.python_bin.",
        host_envs=("propka",),
        asset_urls=("https://pypi.org/project/propka/3.5.1/",),
        revision="3.5.1",
    ),
    "bioemu2": SoftwareSpec(
        "bioemu2", "BioEmu2 native daemon / explicit subprocess evaluator", "manual",
        "Supply an independently installed BioEmu2 interpreter and populated bioemu2-preview cache; see docs/bioemu2.md",
    ),
    **{
        name: SoftwareSpec(
            name,
            f"{name} RNA evaluator" + (
                " with opt-in experimental multichain inference"
                if spec.experimental_multichain else " (single-chain only)"
            ),
            "manual",
            "Supply an upstream checkout, its model assets and an isolated interpreter",
            asset_urls=(f"https://github.com/{spec.source}",),
            revision=spec.revision,
        )
        for name, spec in RNA_BACKENDS.items()
    },
    "hmmer": SoftwareSpec(
        "hmmer", "Sequence search executables selected by data-pipeline options",
        "system", "Install the Ubuntu HMMER package in the container or bind an existing compatible bin directory.",
    ),
    "kalign": SoftwareSpec(
        "kalign", "OpenDDE template sequence alignment", "system",
        "Install the Ubuntu Kalign package in the selected image.",
    ),
    "cxx": SoftwareSpec(
        "cxx", "C++ compiler for selected runtime compilation", "system",
        "Install the Ubuntu C++ compiler in the selected image.",
    ),
    "af3-turboab": SoftwareSpec(
        "af3-turboab", "VHH and IgG search databases for AF3-TurboAb",
        "public", "Reuse the configured FASTAs or fetch the pinned AF3-TurboAb archive.",
        requires=("hmmer",), asset_urls=(RELEASE_URL,), revision=RELEASE,
    ),
    "openbabel": SoftwareSpec(
        "openbabel", "Small-molecule format conversion",
        "container", "Install the pinned Open Babel conda build or bind a compatible installation.",
    ),
    "fpocket": SoftwareSpec(
        "fpocket", "Pocket detection used by small_molecule method fpocket",
        "managed-host", "Install the isolated fpocket 4.2.2 host environment or expose "
        "the site executable via GH_FPOCKET or the predocker fpocket_path.",
        host_envs=("fpocket",),
        asset_urls=("https://github.com/Discngine/fpocket",),
        revision="4.2.2",
    ),
    "chemnet_placer": SoftwareSpec(
        "chemnet_placer", "PLACER ligand placement",
        "manual", "Install the PLACER runtime outside the SIF and bind its source, Python and weights using the selected Predocker settings.",
        asset_urls=("https://github.com/baker-laboratory/PLACER",),
    ),
    "alphafold3": SoftwareSpec(
        "alphafold3",
        "AlphaFold 3 evaluator",
        "restricted",
        "Original parameters obtained directly from Google; supply the authorized models directory. Setup never downloads or requires the full sequence databases.",
        submodules=("vendor/alphafold3", "vendor/abseil-cpp-source",
                    "vendor/pybind11-source", "vendor/pybind11-abseil-source",
                    "vendor/libcifpp-source", "vendor/dssp-source", "vendor/libmcfp-source",
                    "vendor/eigen-source", "vendor/boost-regex-source"),
        license_id="af3-terms",
        asset_urls=("https://github.com/google-deepmind/alphafold3",),
    ),
    "alphafold2": SoftwareSpec(
        "alphafold2",
        "AlphaFold 2/Multimer evaluator",
        "public",
        "Google DeepMind alphafold_params_2022-12-06.tar",
        submodules=("vendor/alphafold2",),
        asset_urls=("https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar",),
    ),
    "ligandmpnn": SoftwareSpec(
        "ligandmpnn",
        "LigandMPNN, ProteinMPNN, membrane and soluble mutators",
        "public",
        "Institute for Protein Design LigandMPNN checkpoint archive",
        requires=("prody",),
        asset_urls=("https://files.ipd.uw.edu/pub/ligandmpnn/",),
    ),
    "protenix": SoftwareSpec(
        "protenix",
        "Protenix v2 evaluator and constraint model",
        "public-upstream-currently-broken",
        "ByteDance Protenix dependency_url.py; the v2 endpoint currently returns HTTP 403",
        submodules=("vendor/protenix",),
        requires=("esm2-runtime",),
        asset_urls=(
            "https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix-v2.pt",
            "https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_constraint_v0.5.0.pt",
            "https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif",
            "https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif.rdkit_mol.pkl",
        ),
    ),
    "boltz": SoftwareSpec(
        "boltz",
        "Boltz evaluator",
        "public",
        "URLs owned by astrolabe.evaluators.wrappers.boltz",
        submodules=("vendor/boltz",),
        asset_urls=("https://huggingface.co/boltz-community/boltz-1",),
        revision="7c1d83b779e4c65ecc37dfdf0c6b2788076f31e1",
    ),
    "chai1": SoftwareSpec(
        "chai1",
        "Chai-1 evaluator",
        "public",
        "Chai upstream component URLs in chai_lab.utils.paths",
        submodules=("vendor/chai_lab",),
        asset_urls=("https://chaiassets.com/chai1-inference-depencencies/",),
    ),
    "esm2-runtime": SoftwareSpec(
        "esm2-runtime", "Shared vendored ESM2 code, without model checkpoints",
        "bundled-build", "Install the pinned vendor/esm2 package in the shared Python prefix.",
        submodules=("vendor/esm2",),
    ),
    "esm2": SoftwareSpec(
        "esm2",
        "ESM2 sequence mutator",
        "public",
        "Meta fair-esm model and regression URLs from vendor/esm2",
        requires=("esm2-runtime",),
        asset_urls=("https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",),
    ),
    "esmif": SoftwareSpec(
        "esmif",
        "ESM inverse-folding mutator",
        "public",
        "Meta fair-esm ESM-IF1 checkpoint used by vendor/esm2",
        requires=("esm2-runtime",),
        asset_urls=("https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt",),
    ),
    "esmfold": SoftwareSpec(
        "esmfold",
        "In-process ESMFold evaluator",
        "public-explicit-prefetch",
        "Meta fair-esm ESMFold checkpoint; GH intentionally disables lazy download",
        submodules=("vendor/openfold_esm2",),
        requires=("esm2-runtime",),
        asset_urls=("https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt",),
    ),
    "esm3": SoftwareSpec(
        "esm3",
        "ESM3 sequence/structure mutator",
        "gated",
        "EvolutionaryScale Hugging Face model; license acceptance and HF_TOKEN may be required",
        submodules=("vendor/esm3",),
        license_id="esm3-noncommercial",
        asset_urls=("https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1",),
        revision="47f0545b2b6daf26a93439a3cd610f4f7f3d5478",
    ),
    "rhofold": SoftwareSpec(
        "rhofold",
        "RhoFold RNA evaluator",
        "public",
        "ml4bio RhoFold checkpoint on Hugging Face",
        submodules=("vendor/rhofold",),
        asset_urls=("https://huggingface.co/cuhkaih/rhofold",),
        revision="4458c1c5484a3a10a7f3059b9f0e8ca0447b23ac",
    ),
    "dplm": SoftwareSpec(
        "dplm",
        "DPLM subprocess mutator",
        "public",
        "vendor/dplm scripts/install.sh plus airkingbd/dplm_150m on Hugging Face",
        host_envs=("dplm",),
        submodules=("vendor/dplm",),
        asset_urls=("https://huggingface.co/airkingbd/dplm_150m",),
        revision="49b7125a5d28c6418fcc2f3c4fe799352ac1488b",
    ),
    "nampnn": SoftwareSpec(
        "nampnn",
        "NA-MPNN mutator",
        "bundled",
        "Checkpoint and code are carried by vendor/na_mpnn",
        submodules=("vendor/na_mpnn",),
    ),
    "opendde": SoftwareSpec(
        "opendde",
        "OpenDDE evaluator",
        "public",
        "Pinned official OpenDDE checkpoint and common chemistry data on Hugging Face; search databases are optional",
        host_envs=("opendde", "opendde_assets"),
        submodules=("vendor/opendde",),
        asset_urls=(
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/opendde.pt",
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/common/components.cif",
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/common/components.cif.rdkit_mol.pkl",
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/common/release_date_cache.json",
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/common/obsolete_to_successor.json",
        ),
        revision="eddd563ce96571f784012edd8f045181c8f8627d",
    ),
    "opendde-v2": SoftwareSpec(
        "opendde-v2", "OpenDDE 2.0.0 native served evaluator", "manual",
        "Supply the isolated OpenDDE 2.0.0 interpreter and general-purpose local weights "
        "under the OpenDDE-v2 Community License; see docs/optimized_backends.md.",
        asset_urls=(
            "https://github.com/aurekaresearch/OpenDDE/releases/tag/v2.0.0",
            "https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2.pt",
        ),
        license_id="opendde-v2-community",
        revision="19bd569566c62e19879f1fd7cf77b55490336b69",
    ),
    "esmfold2": SoftwareSpec(
        "esmfold2",
        "Biohub ESMFold2.1 subprocess evaluator",
        "gated",
        "Biohub esm v3.5.1, bundled ESMFold2.1 checkpoint and shared CCD",
        host_envs=("esmfold2",),
        submodules=("vendor/biohub_esm",),
        license_id="esmfold2-aup",
        asset_urls=("https://huggingface.co/biohub/ESMFold2.1", "https://huggingface.co/biohub/ESMFold2"),
        revision=ESMFOLD2_MODEL_REVISIONS["biohub/ESMFold2.1"],
    ),
    "rapidock": SoftwareSpec(
        "rapidock",
        "RAPiDock standalone peptide docking runtime",
        "public",
        "Pinned RAPiDock source plus official Zenodo local/global checkpoints",
        host_envs=("rapidock", "rapidock_assets"),
        asset_urls=(
            "https://zenodo.org/records/14193621/files/rapidock_local.pt?download=1",
            "https://zenodo.org/records/14193621/files/rapidock_global.pt?download=1",
        ),
        revision="36b2f780cf60b6cd80c2ed128b79a7d5c3b29469",
    ),
    "rpxdock": SoftwareSpec(
        "rpxdock",
        "RPXDock symmetry canonicalizer",
        "bundled-build",
        "Build vendor/rpxdock and vendor/willutil in an isolated host environment",
        host_envs=("rpxdock",),
        submodules=("vendor/rpxdock", "vendor/willutil"),
    ),
    "autodock-vina": SoftwareSpec(
        "autodock-vina",
        "AutoDock Vina, Meeko and OpenBabel predocker",
        "container",
        "Install Vina and Meeko in the container or bind site copies.",
        requires=("openbabel", "meeko", "prody"),
    ),
    "meeko": SoftwareSpec(
        "meeko", "Docking ligand/receptor preparation",
        "container", "Install pinned Meeko in the shared Python prefix or bind a compatible installation.",
    ),
    "autodock-gpu": SoftwareSpec(
        "autodock-gpu",
        "AutoDock-GPU predocker",
        "manual-binary",
        "Supply licensed/site-compatible AutoDock-GPU and AutoGrid4 executables",
        requires=("openbabel", "meeko", "prody"),
    ),
    "haddock3": SoftwareSpec(
        "haddock3",
        "HADDOCK3 nucleic-acid predocker",
        "manual-wheel-or-binary",
        "Supply a reviewed HADDOCK3 wheel or executable",
    ),
    "ananas": SoftwareSpec(
        "ananas",
        "AnAnaS repeat-symmetry loss",
        "licensed-build-download",
        "INRIA AnAnaS 1.1 Linux academic binary; downloaded only into a private accepted build",
        license_id="ananas-academic",
        asset_urls=(
            "https://files.inria.fr/NanoDFiles/Website/Software/AnAnaS/1.1/Linux/ananas-linux.zip",
        ),
        revision="1.1",
    ),
    "rosetta": SoftwareSpec(
        "rosetta",
        "Rosetta command-line tools and molfile_to_params",
        "licensed-build-source",
        "Minimal molfile_to_params tree fetched from an exact official Rosetta commit",
        license_id="rosetta-license",
        asset_urls=("https://github.com/RosettaCommons/rosetta.git",),
        revision="80a0635615099e1b918474a63acba7b1de6fd107",
        requires=("pyrosetta",),
    ),
    "pyrosetta": SoftwareSpec(
        "pyrosetta",
        "PyRosetta losses, hooks and selectors",
        "licensed-build-download",
        "Exact official cp311 wheel installed in the default private SIF build",
        license_id="pyrosetta-license",
        asset_urls=(
            "https://west.rosettacommons.org/pyrosetta/quarterly/release/"
            "pyrosetta-2026.3+releasequarterly.5e498f1409-cp311-cp311-linux_x86_64.whl",
        ),
        revision="2026.3+releasequarterly.5e498f1409",
    ),
    "dynamicmpnn": SoftwareSpec(
        "dynamicmpnn",
        "DynamicMPNN mutator",
        "manual-assets",
        "Supply the DynamicMPNN source, checkpoint and resident backend_factory",
    ),
    "carbondesign": SoftwareSpec(
        "carbondesign",
        "CarbonDesign mutator",
        "manual-assets",
        "Supply a reviewed CarbonDesign repository, checkpoint and feature configs",
    ),
    "rf3": SoftwareSpec(
        "rf3",
        "RoseTTAFold3 evaluator",
        "public-checkpoint",
        "Official Foundry RF3 checkpoint; Foundry runtime source/environment remains explicit",
        asset_urls=(
            "https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt",
        ),
    ),
    "rfd3": SoftwareSpec(
        "rfd3",
        "RFD3 backbone initializer",
        "public-checkpoint",
        "Official Foundry RFD3 checkpoint; Foundry runtime source/environment remains explicit",
        asset_urls=(
            "https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt",
        ),
    ),
    "surfdesign": SoftwareSpec(
        "surfdesign",
        "SurfDesign surface-conditioned mutator",
        "manual-trained-checkpoint",
        "Vendored source is fixed, but upstream does not publish the trained SurfDesign checkpoint",
        host_envs=("surfdesign",),
        submodules=("vendor/surfdesign",),
    ),
    "surfpro": SoftwareSpec(
        "surfpro",
        "SurfPro surface-conditioned mutator",
        "public",
        "Official SurfPro CATH 4.2 and pretraining checkpoints on Google Drive",
        host_envs=("surfpro",),
        submodules=("vendor/surfpro", "vendor/protein_sequence_models", "vendor/sru"),
        asset_urls=(
            "https://drive.usercontent.google.com/download?id=1xl_3xUrzjZCYcl5C5eUKjJd5VoRG28NQ&export=download&confirm=t",
            "https://drive.usercontent.google.com/download?id=1F2M4yMVPlkKY5KXpp6GwJvopl3Qq8gRo&export=download&confirm=t",
        ),
        revision="upstream source gitlink; checkpoint variant recorded separately",
    ),
    "dssp": SoftwareSpec(
        "dssp",
        "DSSP-based losses",
        "container",
        "Install pinned DSSP in the container or bind a compatible mkdssp executable.",
    ),
    "odesign-tmscore": SoftwareSpec(
        "odesign-tmscore", "Upstream ODesign TM-score executable", "manual-binary-or-source",
        "Supply tmscore_bin, or supply tmscore_cpp and a C++ compiler (g++) for the first use.",
    ),
    "usalign": SoftwareSpec(
        "usalign",
        "USalign/TM-score losses",
        "bundled-build",
        "Build the vendored USalign source through gh_env_setup",
        host_envs=("usalign",),
    ),
    "dalphaball": SoftwareSpec(
        "dalphaball",
        "DAlphaBall-backed packing losses",
        "bundled-binary",
        "Executable is carried by astrolabe/assets/DAlphaBall.gcc",
    ),
}


SOFTWARE_PROFILES: dict[str, tuple[str, ...]] = {
    "core": (
        "alphafold3",
        "alphafold2",
        "ligandmpnn",
        "protenix",
        "boltz",
        "pyrosetta",
    ),
    "language": ("chai1", "esm2", "esmif", "esmfold", "esm3", "dplm", "esmfold2"),
    "rna": ("rhofold", "nampnn"),
    "docking": (
        "autodock-vina",
        "autodock-gpu",
        "rapidock",
        "haddock3",
    ),
    "symmetry": ("rpxdock", "ananas"),
    "surface": ("surfdesign", "surfpro"),
    "public": ("alphafold2", "ligandmpnn", "boltz", "chai1", "esm2", "esmif", "esmfold", "rhofold"),
}
# Catalog listings still describe every entry. A general setup must never
# download the separately licensed PyRosetta wheel merely because "all" was used.
SOFTWARE_PROFILES["all"] = tuple(name for name in SOFTWARE if name not in {"pyrosetta", "rosetta"})


def resolve_software(values: Iterable[str] | None) -> tuple[str, ...]:
    """Expand repeatable/comma-separated software names and profiles."""
    if not values:
        return ()
    selected: list[str] = []
    for raw in values:
        for token in str(raw).split(","):
            name = token.strip().lower()
            if not name:
                continue
            expanded = SOFTWARE_PROFILES.get(name, (name,))
            for item in expanded:
                if item not in SOFTWARE:
                    allowed = ", ".join(sorted(set(SOFTWARE) | set(SOFTWARE_PROFILES)))
                    raise ValueError(f"Unknown software selection {item!r}; choose from: {allowed}")
                if item not in selected:
                    selected.append(item)
    graph = {}
    index = 0
    while index < len(selected):
        name = selected[index]
        graph[name] = SOFTWARE[name].requires
        for dependency in SOFTWARE[name].requires:
            if dependency not in SOFTWARE:
                raise ValueError(f"Software {name!r} requires unknown software {dependency!r}")
            if dependency not in selected:
                selected.append(dependency)
        index += 1
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        raise ValueError("Cyclic software requirements: " + " -> ".join(exc.args[1])) from exc
    return tuple(selected)


def selected_host_envs(selected: Iterable[str]) -> tuple[str, ...]:
    names: list[str] = []
    for software in selected:
        for name in SOFTWARE[software].host_envs:
            if name not in names:
                names.append(name)
    return tuple(names)


def selected_submodules(selected: Iterable[str]) -> tuple[str, ...]:
    paths: list[str] = []
    for software in selected:
        for path in SOFTWARE[software].submodules:
            if path not in paths:
                paths.append(path)
    return tuple(paths)


def catalog_payload() -> dict:
    return {
        "schema_version": 1,
        "profiles": {key: list(value) for key, value in SOFTWARE_PROFILES.items()},
        "software": {key: asdict(value) for key, value in SOFTWARE.items()},
    }


def print_catalog(*, as_json: bool) -> None:
    if as_json:
        print(json.dumps(catalog_payload(), indent=2, sort_keys=True))
        return
    for name, spec in SOFTWARE.items():
        print(f"{name:16s} {spec.asset_policy:32s} {spec.summary}")

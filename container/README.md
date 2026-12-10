# Astrolabe container guide

Use this route for containerized model inference. For installation without
a container, see [layered host setup](../docs/getting_started.md#install-on-a-layered-host).
The [CPU installation](../README.md#install) needs neither a container nor model weights. The container isolates CUDA/Python
dependencies; large model weights stay on the host and are mounted at runtime.

## Requirements

- Linux x86-64, Python 3.11+, Git, and network access to the pinned third-party
  repositories and package registries.
- A working Apptainer/Singularity installation. The installer can provision
  Apptainer when absent, but cannot supply administrator-controlled user
  namespaces, uid mappings, or device permissions.
- For inference: an allocated NVIDIA GPU and a compatible host driver.
- Sufficient local disk for the image, build cache, and selected assets. Model
  storage is separate; see the [software matrix](../needed_softwares.md).
- AF3 parameters obtained under their own terms. They are not redistributed.

Do not use an HPC login node for model inference. Build/run within the site's
approved allocation; the exact scheduler/account/partition is site-specific.

## Mount a tool layer on a full SIF

Use a full built-in `base-v1` SIF with its matching base manifest. Partial/task-driven
images are not overlay bases, and this workflow does not build a `base-v2` SIF.
The installer can bootstrap Apptainer with `--bootstrap-apptainer auto`;
the site must still support the required kernel features and fakeroot for
local builds. Packaging the overlay also requires squashfs-tools.

From the checkout, with a full built-in image and its adjacent manifest:

```bash
export BASE_SIF="$HOME/.astrolabe/images/base.sif"
export TOOL=ligandmpnn
export OVERLAY="$HOME/.astrolabe/layers/$TOOL.sqsh"
python scripts/containers/apptainer_build.py --build-overlay-layer \
  --overlay-tool "$TOOL" \
  --overlay-base-manifest "$BASE_SIF.base-manifest.json" \
  --overlay-output "$OVERLAY"

astrolabe setup --sif "$BASE_SIF" --skip-build --overlay-layer "$OVERLAY" \
  --software "$TOOL"
```

Explicitly select the software: mounting an overlay does not dispatch a tool.
For a compatible non-AF3 parent profile that should use the mounted layer's
interpreter, add `--container-python "/opt/astrolabe-layers/$TOOL/bin/python"`
to **setup only**. The overlay builder's interpreter is the existing Python
inside the base SIF (by default `/alphafold3_venv/bin/python`); do not point
it back at the layer being built. The overlay packer requires `mksquashfs`, but a preinstalled
Apptainer is not needed for packing. Setup bootstraps Apptainer when the host
supports it; kernel user namespaces, fakeroot, and mount policy remain site
requirements. Overlay packaging and runner argument checks do not establish
that a real mount or GPU inference works at your site.

## Task-driven partial images

Use the CPU installation to compose a task before preparing its runtime. A
plan does not load models, initialize Git submodules, download weights or
create an image. It shows each tool, the configuration that requires it,
its source/build recipe and whether the installer will use it in the image
or at the site.

```bash
python scripts/install.py --task release_protein --plan
python scripts/install.py --config /path/to/run.yaml --overlay /path/to/site.yaml --plan
./scripts/astrolabe setup --dry-run --command run --task release_protein
```

Use `--command` with the full Astrolabe invocation. Installer options go
before `--command`. `refine interface` and `posthoc refold-run` resolve
requirements from their selected cases or manifest rows. CPU commands use the
CPU package and its selected extras. Model setup prints a runner for the
generated site profile. You can choose its name with `--site-name`.

`--config` uses the same layering as `astrolabe run --standalone`.
`--task` and `--config` may be combined to layer a standalone file over a
task template. `--overrides` and `--overrides-file` use run CLI syntax. The
installer checks stage selections, transition gates, initializer choices,
selected mutator Predockers and needed losses, not every component definition.
An AF3 service attachment needs the local AF3 input/chemistry package.
TurboAb still needs Jackhmmer and the antibody FASTAs on the coordinator.
The installer reuses `ASTROLABE_TURBOAB_DB` or the configured database when
supplied. It downloads the pinned archive containing both VHH and IgG when
no database is configured. Archived antibody paper protocols that specify an
external data-pipeline command still use the configured
`ASTROLABE_AF3_DATA_PIPELINE` script.

For Selector providers, see the [known installation-plan gap](../docs/architecture_convergence.md#selector-environment-handoff).
A current plan can omit the selected optional provider or list PyRosetta for
a non-Rosetta selector. Verify the provider against the effective Selector
configuration rather than treating the plan as proof of availability.

Build a foundation and add a task to a separate image:

```bash
python scripts/install.py --task profiling_cpu_example --profile shared \
  --fakeroot --no-nv --sif "$HOME/.astrolabe/images/shared.sif"

python scripts/install.py --task release_protein --profile af3 \
  --fakeroot --from-sif "$HOME/.astrolabe/images/shared.sif" \
  --sif "$HOME/.astrolabe/images/af3.sif" --af3-weights /authorized/af3/parameters
```

Use the same `--root` (or the same `--container-build-cache`) on both commands.
The first image has the common Python runtime but no optional evaluator or
docking tool. The second installs only the missing image software. Apptainer
writes a separate SIF; the parent is not changed. If the parent already
contains everything needed, the installer points the new site profile at the
parent and does not build. Copy each managed SIF with its adjacent
`.build.json` metadata. A legacy SIF is not an incremental parent. Local
Apptainer is required for `--from-sif`; Docker/remote builds can only build
a fresh image through this installer.

All managed images use **Torch 2.7.1, JAX/JAXLIB 0.4.34** and the same
locked CUDA plugins, shared Triton 3.3.1 and Conda prefix. The child inherits those
packages and rejects a parent with another lock or versions. Child packages
are resolved against the same lock. Larger weights, databases and unrelated
isolated Python environments are not copied into the SIF. External
interpreters with incompatible upstream requirements stay external; their
versions are not claimed to match the managed image.

AF3 images additionally create `/opt/af3-runtime` inside the image. This Python
3.11 venv inherits the image's shared packages and installs only the hash-locked
Triton 3.1.0 from `requirements.af3-runtime.lock`. Refresh that lock with
`just container-af3-runtime-lock`. The shared Torch interpreter keeps Triton
3.3.1; no AF3 path is added to its import path. The image sets
`ASTROLABE_AF3_PYTHON` for both the native AF3 daemon and the owned AF3 service.
Run AF3 through those process boundaries. An in-process AF3 request from the
shared interpreter fails before constructing a model with a diagnostic to use
the daemon or service. An in-process request using the AF3 interpreter itself
is supported. No host Python path, package mount or overlay is required.

Both full images and partial images selecting AF3 run the shared accelerator
contract and the isolated AF3 import contract in `%test`. The probe checks
Python 3.11, JSON Schema, AF3, JAX, Triton 3.1.0 and
`JITFunction._get_config`, and separately checks the shared Triton 3.3.1. It
also runs the existing native CPU smoke. These checks establish import and CPU
execution only. GPU inference requires an additional real canary:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/validation/sif_af3_smoketest.py --sif /path/to/new.sif \
  --af3-models /authorized/af3/parameters --nv --device 0 \
  --device-uuid '<GPU-UUID>' \
  --out-dir /path/to/acceptance-output
```

This command uses the image's `af3_explicit_core` task (seed 17/18, two samples
per seed, one recycle and Triton attention). It mounts parameters, the output
directory and the native broker's host UUID lock directory, preserves the host
PID namespace for NVML attestation, clears the host environment and tries GPU
admission once. The lock mount carries no Python packages or overlay.
The process uses container scratch for HOME and keeps its JAX compilation cache
under the writable acceptance output directory.
Admission refusal is a failed canary, with no queued retry. Building a SIF does
not establish successful AF3 inference.
Use the complete UUID reported for that physical device. The wrapper searches
`PATH` for Apptainer/Singularity, or accepts `--apptainer-bin /path/to/apptainer`.
The run is created under `out-dir/af3_explicit_core/###_run`; repeated invocations
verify the newly allocated directory rather than a previous run's outputs.

| Selected tool | Installation routes |
|---|---|
| AF2, AF3, Boltz, Chai-1, Protenix, RhoFold, ESM and MPNN families | Install the selected shared-prefix code; supply authorized assets or use the catalog's supported prefetch. |
| HMMER, Kalign, USalign, DSSP, Open Babel, AutoDock Vina, Meeko | Install the selected image tool. HMMER also recognizes selected executables on PATH when they share a bin directory. Supply site executables through the applicable path options. |
| fpocket, PROPKA, HOLE2 | Prepare a selected isolated host environment or reuse configured site tools. New HOLE scans without site settings use the pinned executable and matching radius table. Saved scans retain their configured inputs. |
| AutoDock-GPU/AutoGrid4, HADDOCK3 | Bind the site executables. HADDOCK3 also accepts an explicit wheel. |
| DPLM, Biohub ESMFold2, OpenDDE, RPXDock, RAPiDock, SurfDesign/SurfPro and Mol-1 | Use the applicable `--setup-host-envs` recipe or provide an existing compatible interpreter, source and assets. RAPiDock remains disabled as a Predocker. |
| RF3/RFD3, RFD4, BioEmu2, RNA evaluators, Proton-PottsMPNN, DynamicMPNN, CarbonDesign, vdM Designer and PLACER | Supply the selected site runtime and assets. RF3 and RFD3 can fetch their own checkpoints and share one site Foundry runtime. `--extra-bind` can map assets into an existing site layout. |
| PyRosetta, Rosetta CLI tools, AnAnaS, DAlphaBall | Keep the existing license gates for licensed build features. DAlphaBall is bundled; provide its compatible `libgfortran.so.3` directory if the loader needs it. |

Use `--site-software NAME` when supplying a selected image-backed tool through
a site installation instead. This does not install the upstream tool or invent
its paths: supply the appropriate path options or `--extra-bind` and
`--env-default`. See `--list-software-json` and
[third-party environments](../docs/third_party_envs.md) for per-tool owners.
A task-aware install validates the selected requirements in the generated
runtime before optional checkout activation. A plan is not an inference or
GPU-compatibility check.

## Install AF3

Extract the supplied `astrolabe-source.tar.gz` and enter `Astrolabe/`. Unlike the
Python sdist/wheel, this full source archive includes the installer and recipes.
Then run:

```bash
python3 scripts/install.py \
  --root "$HOME/.astrolabe" \
  --profile local \
  --software alphafold3 \
  --af3-weights /absolute/path/to/alphafold3/parameters \
  --fakeroot \
  --activate-checkout
```

Replace the parameter path with your authorized local directory. This example
does not select PyRosetta or download unrelated model weights. The image keeps the shared Torch/JAX foundations but does not install the other evaluator packages.

For a source archive, the installer verifies `SOURCE_EXPORT.json`, creates a
local Git index, and initializes exact `SUBMODULE_PINS.json` commits using
`.gitmodules`. Reviewed local changes are applied from `patches/vendor/`; the
source-owner inventory is `config/third_party_sources.yaml`. It does not fetch Astrolabe's main repository, add its remote,
or invent upstream commit history. Keep exported source files unchanged until
this first initialization; subsequent configuration edits are ordinary local
changes. A normal Git checkout uses its existing index instead.

The installer reuses its persistent build/download cache, builds or selects a
SIF, checks the image and selected assets, writes a site profile and runner,
and runs import/environment checks. `--activate-checkout` activates only after
those steps succeed. A failure is not a usable installation.

```bash
./scripts/astrolabe env doctor --task release_protein --strict
./scripts/astrolabe run --task release_protein
```

`release_protein` is a small AF3/random-substitution trajectory: one 80-residue
sequence, seed 1729, five steps. It is an installation example, not a validated
binder or reproduction of the paper's experimental results. Inspect the run's
`scores.csv`, structures, saved configuration and terminal status; merely
starting the GPU process is not acceptance.

## Installation modes and assets

```bash
python3 scripts/install.py --list-software
python3 scripts/install.py --help
```

| Need | Installer option |
|---|---|
| Select a backend | `--software <name>`; inspect the catalog for exact names |
| Reuse an image | `--skip-build --sif /absolute/path/image.sif` |
| Use a cached OCI base when Docker Hub is unreachable | `--oci-base-archive /absolute/path/base.oci.tar` (fresh local build; the archive must contain the exact pinned base manifest) |
| Use a site container engine | `--apptainer-bin /absolute/path/apptainer` |
| Use an existing fakeroot for the build namespace | `--fakeroot --fakeroot-bin /absolute/path/fakeroot` |
| Require an existing engine | `--bootstrap-apptainer never` |
| Reuse build downloads | `--container-build-cache /absolute/path/cache` |
| Download supported public model assets | `--download-public-assets` |
| Use existing AF2 / LigandMPNN / Protenix assets | `--af2-params`, `--ligandmpnn-params`, `--protenix-assets` |
| Expose another input/output directory | `--extra-bind /host/path:/container/path` |
| Pass explicit runtime settings | `--env-default KEY=VALUE`, `--prepend-env KEY=VALUE` |

Prebuilt SIF reuse requires matching build metadata, compatible Astrolabe
source/layout, and selected features. Keep adjacent build metadata with the
image; an arbitrary older image is not a substitute for a qualified release.

Restricted features require explicit opt-in. PyRosetta needs
`--accept-license pyrosetta-license` and the official pinned quarterly wheel;
use `--pyrosetta-wheel /path/to/authorized.whl` to provide it locally. Selected
AnAnaS and Rosetta tools have separate license gates. Keep images containing
restricted software private to the authorized site. See
[third-party environments](../docs/third_party_envs.md) and
[licenses](../THIRD_PARTY_LICENSES.md).

## Build or execution restrictions

| Failure | Action |
|---|---|
| `newuidmap` / `newgidmap`, user namespaces or fakeroot unavailable | Ask the site administrator for supported tooling, or use a compatible prebuilt SIF. Installing another engine alone does not grant kernel privileges. |
| Site provides Docker instead of usable host Apptainer | Use `--container-builder docker --runner-backend docker-apptainer`; Docker permission remains a prerequisite. |
| Direct OCI registry access is blocked | For Docker builds only, explicitly select `--docker-base-source docker-archive` to use a target-host Docker archive. |
| Remote Apptainer builds are configured | Use `--remote` instead of `--fakeroot`; a working client and remote service are still required. |
| No GPU is visible | Run inside the correct allocation and verify host driver/device access. Do not silently change the evaluator or precision. |
| Model assets or license acceptance missing | Supply the exact selected resources/consent. `--allow-missing-af3` is only for non-AF3 installation checks, not AF3 inference. |

For scheduler-based validation, `--srun 'srun ...'` prefixes validation commands
with the site's allocation command. Building a container and scheduling the
scientific trajectory are separate operations.

## Files, runners and source identity

With the installation root in the example above:

```text
~/.astrolabe/images/Astrolabe_af3.sif
~/.astrolabe/sites/local.json
~/.astrolabe/tools/gh_local_container_python.py
~/.astrolabe/cache/
```

The generated runner keeps its existing `gh_` filename because installed site
profiles already reference that asset. Activation writes the runner path to
`config/env/.astrolabe_python_path` and points `config/env/env_local.yaml` to the
portable container environment.

- Calling the generated runner directly uses the source frozen inside the SIF
  at `/opt/Astrolabe`.
- Calling `./scripts/astrolabe` after activation binds the current source tree
  into the container. Record local changes with the run; a bind-mounted source
  is not evidence that the image itself was rebuilt.
- Without activation, select the runner explicitly:

```bash
ASTROLABE_PY="$HOME/.astrolabe/tools/gh_local_container_python.py" \
  ./scripts/astrolabe env doctor --task release_protein --strict
```

## Maintainer builds

`scripts/install.py` is the supported complete entrypoint. The low-level
`scripts/containers/apptainer_build.py` consumes initialized, indexed source and
requires licensed/build inputs to be staged explicitly. `container/Astrolabe.def`
is the minimal skeleton; `container/Astrolabe.af3.def` is the AF3 runtime recipe.
Prefer the installer rather than invoking `apptainer build` on an unprepared
source directory, which may omit dependencies or copy unintended local data.

The AF3 image build runs a model-free native CLI workflow to exercise the
runtime's lazy dependencies before publishing the SIF. To check a candidate
checkout and image together, run `scripts/validation/sif_native_cpu_smoketest.py`
with the candidate runtime's Python and the checkout on `PYTHONPATH`.
A successful check completes three native evaluations with the dummy evaluator.

Keep vendor source revisions, image metadata, selected assets, configuration,
seed and native outputs with scientific execution records. Current validation
and outstanding release conditions are in
[release acceptance](../docs/release_acceptance.md).

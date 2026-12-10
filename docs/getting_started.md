# Getting started

Astrolabe has a packaged CPU path and a source-only model installation path.
Start with the CPU path to verify the package, then plan the scientific backend
you need.

## Install the CPU package

Start with Git and Python 3.11 or newer with venv and pip. These steps do not
assume uv, Conda, Apptainer, or just. Run the commands in the full
checkout and keep it in place. An editable install lets the same CLI find
`scripts/install.py` when you later select a model profile.

```bash
git clone https://github.com/Molaison/Astrolabe.git
cd Astrolabe
python3 --version  # Must be 3.11 or newer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
astrolabe --help
astrolabe setup
astrolabe doctor
astrolabe demo --out-dir outputs/cpu-demo
```

If `python3` is older, use `python3.11 -m venv .venv` instead.

`astrolabe setup` uses the `cpu` profile by default. The CPU profile downloads
no models, builds no container, and imports no model runtime. It reports the
package checks and the next commands.

`astrolabe doctor` checks Python, packaged configuration, the bundled demo
input, and source-installer availability. Add `--task TASK`, `--env PATH`,
`--strict`, or `--python-deps` to delegate task-aware path and import checks to
the existing `astrolabe env doctor` implementation.

`astrolabe demo` reads the bundled `9TP_cid.cif` prediction, computes contact
geometry for chains A:1-85 and B:1-87 at an 8 Angstrom cutoff, and runs the
existing posthoc collect, filter, and report commands. It performs no model
inference, downloads no data, and imports no Torch or JAX runtime. The output
directory must not exist.

The demo writes:

```text
outputs/cpu-demo/
  raw/9tp_geometry/001_run/
    config.yaml
    provenance.json
    scores.csv
    structures/step_000_ABC_model.cif
  logs/posthoc.log
  report/
  selected/
  onboarding.json
  scores.csv
  scores.sqlite
```

The input is an existing prediction. The demo verifies packaged analysis and
reporting behavior. It does not predict a structure or evaluate a new design.

## Repeat one configuration across GPUs

```bash
astrolabe run --standalone config.toml --gpus 0,1 --repeats 8 --seed auto
```

Use one shared TOML or YAML file, or select a repository template with `-t`.
`--repeats 8` sets the total across the listed GPUs. Use local indices from
`nvidia-smi` or GPU UUIDs. AstroLabe assigns repeats in GPU-list order and
runs each GPU's assigned repeats in sequence. Existing CUDA and scheduler
allocations limit which GPUs the command can use. For managed execution, use
`execution.devices: allocated` so each worker takes its allocation from
`--gpus`.

Add `--workers-per-gpu 2` to allow up to two child processes on each listed
GPU. In input YAML, use `repeat_plan.workers_per_gpu: 2`.
The value must be a positive integer. Explicit CLI and YAML values require
`--gpus`, including a value of `1`. Omitting the field retains one worker per
GPU without adding a `--gpus` requirement. Sharing requires
`execution.mode: adaptive` or `resident_serial`, or an inherited single-GPU
resource broker.

The parent owns one broker for each shared GPU. Sibling workers use that
broker's measured free VRAM, declared memory budgets and resource leases.
`--workers-per-gpu` sets a process limit. It does not increase VRAM budgets,
`execution.max_concurrency`, or backend concurrency certification. A worker
without capacity waits under the existing admission policy, or receives an
explicit rejection with `ASTROLABE_GPU_ADMISSION_WAIT=no-wait`. Unknown
memory requirements retain exclusive admission. The preview names each
worker. The execution log also records its PID and CUDA visibility.
The parent consumes this resource setting before the child saves its scientific
run config, so it does not introduce a repeat plan into single-run recovery.
Shared workers require distinct repeat seeds. GPU assignments, repeat seed
order, output naming and each repeat's scientific budget remain unchanged.
Legacy MCMC can produce different mutations when the same seed starts a fresh
process instead of following another repeat in a reused process. Changing
worker assignment does not establish numerical equivalence.

`--seed auto` samples a distinct seed per repeat for this invocation.
`--seed 17` uses 17, 18 and so on in repeat order. Omit `--seed` to keep the
configured seed policy. Add `--dry-run` to see the assignments and composed
config before launching. An automatic seed preview draws its own sample.
The command prints the seeds used for execution. Standard runs keep their
own `config.yaml` and `provenance.json` with the effective seed and repeat
index. Parallel runs receive directory numbers in startup order. Put CLI
flags before any trailing Hydra overrides.

## Inspect an installation plan

Run a setup plan before changing an environment.

```bash
astrolabe setup --profile protein --dry-run
astrolabe setup --profile protein --json
astrolabe setup --profile af3 --af3-weights /approved/af3/models --dry-run
```

`--dry-run` prints the selected software, each catalog asset source and URL,
required and missing licenses, AF3 weights, installer path, and exact argv.
It does not install, download, or write.

`--json` also prints a complete plan. JSON output is always plan-only, even
when `--dry-run` is omitted.

To prepare the environment for a particular invocation, put its full
Astrolabe argument list after `setup --command`. Installer arguments go
before `--command`. The JSON plan reports direct software choices, named
dependencies, selected host environments, Python extras, and inputs supplied
by the site. Each software entry lists `requires` and `required_by`.
The installer reuses the image for matching build features and gives different
site bindings separate default profiles. Set `--site-name` to choose a profile
explicitly. Relative host paths in `--extra-bind`, `--protenix-assets`, and
`--nupack-site-packages` start at the setup caller's working directory.

```bash
astrolabe setup --json --command run --task release_protein
astrolabe setup --json --command posthoc refold-run \
  --manifest refold.jsonl --out-root refold
```

CPU commands reuse the calling Python when its dependencies are ready. Setup
prepares an isolated `envs/cpu` under the installation root when packages are
missing, prints the command that uses it, and leaves the calling Python alone.
The `design vdm-library build` and `missing-originals` commands request the
`vdm-library` extra. `inspect` and the demo use the base CPU package.

Task-specific plans use the same input and output arguments as the target
command. Setup resolves them without running the analysis or predicting a
structure. An actual setup still needs any selected licensed weights, local
databases, or custom runtimes shown in the plan.

For Protenix, the plan lists the checkpoint and CCD files selected by the
effective configuration. `components.protenix.sources` lists managed asset
URLs. `site_files` lists configured paths and their host bindings, including
paths supplied through `--extra-bind`. A missing site setting appears in
`unresolved_site_files`. Supply the referenced setting before installation.
Use `--protenix-assets` to choose an existing Protenix asset root with
`release_model` and `release_data` directories.
Protenix initializes each CCD file once in the runner. If configurations
select different files for the same CCD field, setup lists the conflicting
paths before writing a site profile.

## Choose a profile

| Profile | Software selection | Intended use |
|---|---|---|
| `cpu` | None | CLI, configuration, diagnostics, and the bundled coordinate demo. |
| `protein` | `alphafold2`, `ligandmpnn` | A smaller public protein setup that combines structure evaluation with sequence design. |
| `af3` | `alphafold3`, `af3-turboab`, `hmmer` | AlphaFold 3 with user-supplied licensed parameters and the public TurboAb library. |
| `rna` | `rhofold`, `nampnn` | The existing catalog RNA profile. |
| `layered-all` | Layered-host compatible software, excluding PyRosetta | Broad layered install without external runtimes. |
| `all` | Every software ID in the installed catalog | Full inventory planning and explicitly prepared site installs. |

The `protein` profile is smaller than the catalog's `core` and `public`
profiles, but it still installs scientific runtimes and downloads public model
assets. It is not a CPU profile.

For container setup, `all` includes restricted, gated, public, bundled, container-provided, and
manual software. It requires the AF3 weights path, every applicable license
acceptance, source code for Astrolabe's installer, and any manual resources
listed by the selected software.

## Override the profile

Use repeatable or comma-separated `--software` values to select from the
installed catalog. Existing catalog profiles and the onboarding `protein`
profile are accepted.

```bash
astrolabe setup --software boltz,chai1 --dry-run
astrolabe setup --software rna --dry-run
astrolabe setup --software public --json
astrolabe setup --software all --accept-license pyrosetta-license --dry-run
```

`--software` replaces the selected profile's software list. It does not change
the source-installer, asset, license, or runtime requirements of those
software IDs.

The default installation root is `~/.gh_envs`. Select another persistent root
with `--root`.

## Install on a layered host

For a small real installation on x86-64 Linux (no model, GPU, or accelerator base),
use the bundled DAlphaBall executable. The host needs its shared libraries,
including libgfortran.so.3. Use a new root and do not activate the checkout:

```bash
ROOT="$PWD/dalphaball-install"
astrolabe setup --runner-backend layered-host --software dalphaball --root "$ROOT" --no-activate-checkout
printf 'NPOINTS 1\nCOORDS\n0 0 0 1\nEND\n' | "$ROOT/tools/DAlphaBall.gcc" surf_vol
```

The unit sphere gives area 12.56637 and volume 4.18879. This checks the installed
binary, not a Rosetta loss. For the complete selection and its missing prerequisites
without installing either accelerator base, run
`astrolabe setup --runner-backend layered-host --profile all --json`.
The plan names the base locks, incremental inputs, site requirements and license
gates. SurfPro, SurfDesign and RAPiDock remain supported through their existing
isolated recipes; none is a reviewed thin layer. See the [host installer](third_party_envs.md).

From the activated venv in the full Git checkout, choose one setup command
for the runtime you need:

```bash
astrolabe setup --runner-backend layered-host --profile protein
astrolabe setup --runner-backend layered-host --software boltz,chai1
astrolabe setup --runner-backend layered-host --software esmfold2 --accept-license esmfold2-aup
astrolabe setup --runner-backend layered-host --command run --task release_protein
```

The last command installs for the task; it does not run the task. For a task
that selects AF3, supply `--af3-weights /path/to/authorized/models` before
`--command`. Put `--json` before `--command` to preview the plan without
downloads or writes:

```bash
astrolabe setup --runner-backend layered-host --json --command run --task release_protein
```

Accepted `--runner-backend` choices are `apptainer`
(the default for container setup), `docker-apptainer`, `native`, and
`layered-host`. Container setup also forwards repeatable `--overlay-layer PATH`;
see the [SIF overlay workflow](../container/README.md#mount-a-tool-layer-on-a-full-sif).

For the broad layered install:

```bash
export ASTROLABE_ROOT="$HOME/.gh_envs"
export AF3_MODELS=/path/to/authorized/af3/models
export PROTENIX_ASSETS=/path/to/protenix/assets
export PROTON_CHECKPOINTS=/path/to/proton/checkpoints
export HBPLUS=/path/to/hbplus
astrolabe setup --runner-backend layered-host --profile layered-all \
  --root "$ASTROLABE_ROOT" \
  --accept-license esm3-noncommercial,esmfold2-aup \
  --af3-weights "$AF3_MODELS" \
  --protenix-assets "$PROTENIX_ASSETS" \
  --env-default "GH_WEIGHT_PROTON_POTTSMPNN=$PROTON_CHECKPOINTS" \
  --env-default "GH_PROTON_POTTSMPNN_HBPLUS=$HBPLUS"
```

`layered-all` selects 15 distinct thin layers and the consolidated `base-v1`
components, excluding PyRosetta. To install dependencies only, replace
the asset options with `--skip-assets --allow-missing-af3`. This yields a
partial receipt, not an inference-ready installation; the same explicit
license acceptances still apply. With `layered-host`, `--profile all` also
selects PyRosetta (add `--accept-license pyrosetta-license`). It reports
isolated/external entries such as `mol1`, `rf3`, `rfd3`, and `rfd4` and
manual dependencies rather than installing them. An external-only selection
fails if the required site runtime is missing.

On `layered-host`, `--software proteinmpnn` is an installation alias for
`--software ligandmpnn`. Either spelling, both together, or `--profile all`
plans one `base-v1` layer at `ROOT/envs/ligandmpnn`. The plan lists the
resolved software; its argv retains the original request. This does not change
the task's `mpnn.backend`, checkpoint, or model type: ProteinMPNN and LigandMPNN
share installation files, not model identity. Outside layered setup, select
the registered software ID `ligandmpnn`.

For the full catalog route:

```bash
astrolabe setup --runner-backend layered-host --profile all \
  --root "$ASTROLABE_ROOT" \
  --accept-license esm3-noncommercial,esmfold2-aup,pyrosetta-license \
  --af3-weights "$AF3_MODELS" \
  --protenix-assets "$PROTENIX_ASSETS" \
  --env-default "GH_WEIGHT_PROTON_POTTSMPNN=$PROTON_CHECKPOINTS" \
  --env-default "GH_PROTON_POTTSMPNN_HBPLUS=$HBPLUS"
```

`all` installs the compatible managed layers and records the manual or
licensed entries it cannot provision. Supply their documented site paths to
use them. For example, RF3/RFD3 use `--rf3-python`, `--rf3-repo`,
`--rf3-checkpoint`, and `--rfd3-checkpoint`; RFD4 and Mol-1 use their
`ASTROLABE_RFD4_*` and `GH_MOL1_*` settings. Proton still needs its separate
weights and HBPLUS executable. A missing external-only selection stops before
installation.

ESM3 and other Hugging Face downloads may need `HF_TOKEN` exported in the
shell before setup. Do not pass credentials through `--env-default`; runtime
receipts record those values.

The root defaults to `~/.gh_envs`; use `--root` to choose a different location.
Keep the root on one filesystem for hardlinked environments. Setup can
bootstrap uv under `ROOT/.bin` and micromamba for `base-v1` when needed. Use
separate roots for different immutable `base-v1` editions, including editions
with RPXDock or PyRosetta.

Look for `ROOT/config/env/env_local.yaml`, `ROOT/config/env/runtime_local.json`,
and the receipt `ROOT/assets/layered-host-install.json`. Successful setup
writes checkout configuration by default. Use `--no-activate-checkout` to
leave the checkout alone. Use `--skip-submodules` only when the selected
sources are already prepared. `--skip-import-smoke` omits import checks;
neither installation nor an import check runs GPU inference.

## Install without containers

For the combined public protein runtime and AlphaFold 3, select the native
backend explicitly. Supply a directory containing your authorized `af3.bin`:

```bash
astrolabe setup --software protein,alphafold3 \
  --runner-backend native --root /data/your-user/astrolabe-assets \
  --af3-weights /data/your-user/astrolabe-assets/weights/af3
```

This reuses the host environment installer and creates the isolated Python 3.11
environment `ROOT/envs/protein_native`. The environment includes AF2,
LigandMPNN, ProDy and AF3. It prepares the selected vendored sources, AF3 chemical
component data, and public AF2/MPNN parameters. It does not require Docker,
Apptainer, root access or user namespaces. Installation and compilation can take
tens of minutes and download several GB; rerun the same command to resume the
installer's completed dependency and asset steps.

Setup activates this checkout through its existing interpreter hint,
`config/env/env_local.yaml` and command-scoped `runtime_local.json`. The native
runtime profile provides the declared weight and cache paths to the selected
Python process. `setup` itself remains outside the scientific runtime profile.
The installation receipt is `ROOT/assets/native-install.json`.

To refresh the runtime configuration of an existing native environment, repeat
the same command with `--no-setup-host-envs`. This reuses the Python and model
assets already at `ROOT`, skips source preparation, dependency installation and
downloads, and checks the existing assets/imports before activating the profile.
Native profiles retain AF3's upstream `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`
setting; an explicit `--env-default XLA_FLAGS=...` can override it.

Native setup currently accepts exactly `protein,alphafold3`; other selections
and container image/build/bind options fail before installation. It uses a
Blackwell-capable CUDA 12 runtime rather than the older container dependency
resolution; those pins belong to `config/third_party_envs_native.yaml`. This
runtime choice does not establish numerical equivalence to the container.
Installation only checks imports and assets. It does not initialize models,
submit jobs or run GPU inference. A GPU prediction is a separate acceptance
step.

## Install AlphaFold 3

AlphaFold 3 parameters are restricted and require an authorized local
directory.

```bash
astrolabe setup \
  --profile af3 \
  --af3-weights /approved/af3/models \
  --dry-run
```

After reviewing the plan, run the same command without `--dry-run` from a full
source checkout. Source model setup activates the checkout after the installer's
build, asset, import-smoke, and doctor checks succeed. Pass
`--no-activate-checkout` to keep the existing interpreter selection.

The `af3` profile does not use `--accept-license`. Its catalog license ID,
`af3-terms`, is reported in the plan, and the installer requires the authorized
parameters directory.

## Accept licenses explicitly

Astrolabe itself uses `Apache-2.0`, recorded in [LICENSE](../LICENSE), and needs
no `--accept-license` flag. Model and tool terms are separate. Astrolabe never
accepts a license for you. The catalog can require these acceptance IDs:

```text
Apache-2.0 (Astrolabe package; no acceptance flag)
esm3-noncommercial
esmfold2-aup
pyrosetta-license
ananas-academic
rosetta-license
```

Pass each required ID separately:

```bash
astrolabe setup \
  --software esm3,pyrosetta,ananas,rosetta \
  --accept-license esm3-noncommercial \
  --accept-license pyrosetta-license \
  --accept-license ananas-academic \
  --accept-license rosetta-license \
  --dry-run
```

Unknown license IDs fail before the plan is accepted. A plan reports missing
licenses. Actual installation stops before the backend installer starts when a
required acceptance is missing.

## Use the source model installer

The wheel and Python source distribution support the CPU package, setup plans,
doctor, and demo. Model installation also needs `scripts/install.py`, container
recipes, and vendor source metadata from a Git checkout or the full
`astrolabe-source` archive.

If that installer is missing, `astrolabe setup --dry-run` and `--json` still
work from the packaged catalog. An actual model install explains how to obtain
the full source archive. It does not run a partial setup from the wheel.

The onboarding CLI forwards these installer controls as argv items:

```text
--setup-host-envs / --no-setup-host-envs
--fakeroot
--skip-build
--skip-import-smoke
--skip-doctor
--no-nv
--force
--apptainer-bin PATH
--sif PATH
--container-build-cache PATH
--container-python PATH
--from-sif PATH
--overlay-layer PATH
--skip-assets
--allow-missing-af3
--site-software NAME
--extra-bind HOST:CONTAINER
--env-default KEY=VALUE
--container-builder apptainer|docker
--runner-backend apptainer|docker-apptainer|native|layered-host
--bootstrap-apptainer auto|always|never
```

For non-AF3 profiles, onboarding adds `--allow-missing-af3`. The selected
software therefore reaches its own installation and validation path without
requiring an unrelated AF3 parameters directory.

`scripts/install.py` retains ownership of submodule initialization, asset
download and validation, license and credential preflight, container creation,
runner generation, import smoke, and environment doctor checks.

For a short model installation preview, compare the onboarding plan with the
source installer help:

```bash
python3 scripts/install.py --help
python3 scripts/install.py --list-software
```

## Check state and failures

Use these commands in this order:

```bash
astrolabe setup --profile protein --dry-run
astrolabe doctor
astrolabe demo --out-dir outputs/cpu-demo
```

After a model installation, use the task-aware check:

```bash
astrolabe doctor --task release_protein --strict
```

The CPU demo does not establish that a GPU predictor works. GPU correctness or
throughput requires the selected model weights, an allocated GPU, and a real
model smoke test.

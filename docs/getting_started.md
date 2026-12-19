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

`astrolabe doctor` checks the CPU installation. Any diagnostic option or
an explicit global `--config-dir` selects the same checks as `astrolabe env doctor`.
The latter also supports `--format json`. To select an environment file,
use `--env FILE`. Otherwise Astrolabe tries `env/env_local.yaml`, then
`env.yaml`, under the configuration directory. A malformed YAML root still
fails with `--soft-fail`. With no task selected, local path fields such as
`data_dir`, `input_file` and `tool_path` treat `tools/example` and
`./tools/example` alike. The check starts at the environment file's directory.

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
The terminal prints the report path and a viewer command. Use `demo --json`
with the same output option to print the metrics for a new demo. Redirected
stdout keeps the JSON format. Read `onboarding.json` for an existing demo.

## Upgrade an editable checkout

After updating the checkout, rerun `python -m pip install -e .` in the same
environment to refresh dependencies and console scripts. Existing scripts
that import `astrolabe.launcher:main` delegate to the current CLI.

## Optional vdM ligand sampler

Tasks that select `vdm_ligand` require a `vdm-design[sampler]` build that
ships `vdm_design/vdm_core`. Older builds also report version `0.2.0` but
lack that module. The task's `repo_path` cannot supply a missing package module.

With a local checkout of the compatible vdM source at commit
`165e158e625a78cc2e545f2efdbc2a9133245c15`, run the following commands
from the Astrolabe checkout in a Python 3.11 environment. Set `VDM_SOURCE`
to that checkout. This route requires access to the source commit.

```bash
test "$(git -C "$VDM_SOURCE" rev-parse HEAD)" = 165e158e625a78cc2e545f2efdbc2a9133245c15 &&
  python -m pip install "${VDM_SOURCE}[sampler]" -e '.[vdm-design]'
```

## Inspect existing runs

```bash
astrolabe explore outputs/cpu-demo
```

Open the printed URL on the same host. Keep the URL private. The server binds
to `127.0.0.1` and uses a fresh address token. Press Ctrl+C to stop it.
No model or additional web package is required.

1. Pass one or more run, task, output or demo directories before the options.
   The visible page checks for changes every six seconds. It does not submit,
   resume or retry work. A failed run can still have an unknown request.
2. Filter runs by name or state. Choose a metric to sort by its last recorded
   value. Missing values sort last. Select a point or a history row to see
   the assessment. Expand **序列**, **全部评分** or **原始产物** for details.
3. Use **对比轨迹** to add a second curve. Its horizontal axis shows each
   trajectory's record order, not a shared sample ID. Repeated steps keep
   separate rows. The viewer does not assign step-only coordinates to them.
4. Drag a structure to rotate it. Use the wheel to zoom. **叠加** draws a
   second file in the original coordinate frame without alignment. The viewer
   shows up to 12,000 points of the first model. Download the original for
   the other models or any omitted points.

Add `--profile SESSION_DIR` once per saved report and open **运行诊断**.
To open diagnostics without loading runs or their artifacts, omit the run
directories:

```bash
astrolabe explore --profile SESSION_DIR
```

Select **刷新** to reread the [saved reports](profiling.md). Add `--gpu` for
host-wide samples or `--daemon-directory DIR` for a verified daemon's queue.

```bash
astrolabe explore outputs/cpu-demo --json > runs.json
astrolabe explore outputs/cpu-demo --export review.html
```

`--json` emits `astrolabe.explorer/1` with the histories and artifact names.
When given run directories, the HTML snapshot embeds scores, sequences and
raw coordinates. Reports can also contain names and error messages. Share it
only with authorized readers. Use a new path outside the input directories.
The viewer refuses symlinks. Select narrower roots if you reach 256 runs,
4,096 directory entries or the 32 MiB attachment budget. Individual reports
and coordinate previews have an 8 MiB limit. A history above 10,000 rows
or 200,000 values gets a warning instead of a misleading partial total.

## Preview a task

Use `astrolabe run --task profiling_cpu_example --dry-run` for a short terminal
preview. Use `--explain` instead to inspect the execution plan. Neither starts
workers. For complete YAML, keep `--dry-run` and add `--print-config`.
Redirecting the dry run also writes YAML to stdout and the plan to stderr.
**Using `--print-config` alone does not prevent execution.**

For the bundled configuration directory, the template picker and shell
completion omit environment and installer files, profiling settings and
`.overlay.yaml` files. In a custom directory, only `env.yaml` is reserved.
Explicit names still use the existing resolver. The `config compose` editor shows the selected
component and edited fields.
Use `:show` to inspect the draft. The editor does not offer the model's
internal defaults as task options.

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
memory requirements retain exclusive admission. With `--gpus`, `--explain` lists
each repeat's seed and GPU. The CLI writes worker IDs to stderr. Each worker
also logs its PID and CUDA visibility at startup.
The parent consumes this resource setting before the child saves its scientific
run config, so it does not introduce a repeat plan into single-run recovery.
Shared workers require distinct repeat seeds. GPU assignments, repeat seed
order, output naming and each repeat's scientific budget remain unchanged.
Legacy MCMC can produce different mutations when the same seed starts a fresh
process instead of following another repeat in a reused process. Changing
worker assignment does not establish numerical equivalence.

`--seed auto` samples a distinct seed per repeat for this invocation.
`--seed 17` uses 17, 18 and so on in repeat order. Omit `--seed` to use the
configured seed policy. For two explicit seeds in YAML, set `repeats: 2`
and `repeat_plan: {seeds: [17, 18]}`. The planner requires a list, not a
number or string. The list does not set the repeat count. An automatic seed
preview draws its own sample.
The command prints the seeds used for execution. Standard runs keep their
own `config.yaml` and `provenance.json` with the effective seed and repeat
index. Parallel runs receive directory numbers in startup order. Put CLI
flags before any trailing Hydra overrides.

For Beam, `repeats: 2` and `--repeats 2` use the same directory rules.
Without an output pattern, each invocation gets a new batch directory.
Its repeats use `out_dir/batch_<id>/repeat_001`, `repeat_002`, and so on.
A custom `repeat_plan.output`
must not put two repeats in the same directory or nest one inside another.
Use `run --explain` to check the paths. Like `run --dry-run`, this preview
does not request GPU passthrough from Apptainer.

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
explicitly. Relative host paths in `--sif`, `--from-sif`, `--extra-bind`,
`--protenix-assets` and `--nupack-site-packages` start at the setup caller's
working directory. For `--apptainer-bin`, use `./engine` for a local executable
or a bare name such as `apptainer` to search `PATH`.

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
| `all` | Full catalog selection except opt-in Rosetta/PyRosetta | Full inventory planning and explicitly prepared site installs. |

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
astrolabe setup --software all,pyrosetta --accept-license pyrosetta-license --dry-run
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
license acceptances still apply. With `layered-host`, `--profile all` does not select PyRosetta.
For a historical workflow that actually consumes it, select `--software all,pyrosetta` and supply its separate acceptance. It reports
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
  --accept-license esm3-noncommercial,esmfold2-aup \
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

The published layered-host launcher and the activated checkout select
`env_local` through the generated runtime profile. This makes `hmmer.dir`
and its derived executable paths refer to the installed tools. Explicit
task or CLI settings still win. Use `env=env` to select the portable group.
Older profiles without this default can select `env=env_local` explicitly.

When you switch a checkout from native or layered-host to Apptainer, the
launcher keeps the local JSON but skips the complete installer-generated
host command group. Other custom commands still apply. An explicit
`ASTROLABE_RUNTIME_CONFIG` takes precedence. Reactivating the host restores
host command selection.

### Independent native roots for AF3, ESMFold2.1 Full and OpenDDE v2

Use a full checkout and its installed CLI, a new root, and a **dedicated writable**
download cache on the **same filesystem** as the root. Do not point that cache
at a shared read-only archive. Keep the checkout and all declared site input paths
available. This is a source installation, not a relocatable binary distribution.

```bash
# Operator supplies these paths. None is discovered from a developer's home.
setup=(astrolabe setup --runner-backend layered-host
       --software alphafold3,esmfold2,opendde-v2
       --root "$ROOT" --download-cache "$CACHE" --no-activate-checkout
       --af3-weights "$AF3_MODELS" --af3-components-cif "$AF3_CCD"
       --hf-source-cache "$READ_ONLY_HF_HOME"
       --opendde-v2-assets "$OPENDDE_V2_DATA"
       --pip-source-cache "$READ_ONLY_PIP_CACHE"
       --micromamba-archive "$MICROMAMBA_TARBALL")

"${setup[@]}" --preflight > preflight.json
# Only after the operator has accepted the applicable terms for this use:
"${setup[@]}" --accept-license esmfold2-aup --accept-license opendde-v2-community
```

Preflight without acceptance is intentional: it reads local files, writes JSON
to stdout and returns nonzero for missing consent/site inputs. It does **not**
install, resolve every dependency or prove that every package is cached.
Replace the three-ID selection with `--profile all` for the full catalog,
including required, manual and licensed components. Neither the targeted selection nor `all` includes PyRosetta or its dependent Rosetta tooling by default. Select `rosetta` explicitly for tasks that use its historical definitions. Never pass tokens or passwords as site settings.

- **AF3:** supply the original `af3.bin` obtained directly from Google under
  the [upstream parameter terms](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters).
  Google's original archive is `af3.bin.zst`; setup does not redistribute it,
  accept its terms, or choose SynthID or Leaving Atom parameters.
- **ESMFold2.1:** uses [Biohub esm v3.5.1](https://github.com/Biohub/esm/releases/tag/v3.5.1),
  the Full Hub snapshot and its shared CCD. The read-only HF source is the
  directory **containing** `hub/`; a missing file there fails instead of falling
  back to a different revision or downloading to that directory.
- **OpenDDE v2:** the managed isolated interpreter under `ROOT/envs/opendde-v2`
  requests `opendde==2.0.0` and CUDA 12.6 Torch `2.13.0+cu126`. The site
  data directory must contain `common/` and the [released general-purpose
  checkpoint](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/opendde/config/model_manifest.json)
  at `checkpoint/opendde_v2.pt`. The [v2 weight license](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/LICENSE-OpenDDE-v2.md)
  is independent of v1. Setup does not change an evaluator's `model_name`.
  When **both** versions are selected, the default OpenDDE environment stays
  v1; configure a v2 term with its installed `python_bin` and `opendde_root_dir`.

Read `preflight.model_files` for byte counts and checks, `source_checkouts` and
`managed_asset_markers` for source/asset presence, `site_not_installed` for
manual items, and `locked_wheels.without_verified_local_wheel` for base pins
not found in the declared archives. A missing wheel there is not a download
measurement: sdists, previous uv/Conda caches and the resolver can change the
transfer. The remaining package bytes are **unknown**, not zero.
`--pip-source-cache` can be repeated for pip `http-v2` archives.
`--wheelhouse DIR` offers an existing flat wheel directory; pins, compatible
tags and base-lock digests identify wheels eligible for direct preinstallation.
For offline preflight, a matching local build wheel can satisfy the locked
pin even if the download cache is empty. The preflight still reports missing
payloads and does not populate the cache.
The approved micromamba tarball is conda-forge linux-64 2.8.1 build 0.

For the three-ID selection, append `--offline` to prohibit remote package,
Git and Hub fetches. A cold offline install still needs the selected submodules,
Python versions, native package cache, toolchain and build requirements.
An interrupted package install can reuse the download cache; keep an
ambiguous/incomplete environment for inspection and use a new prefix rather
than forcing deletion. A completed install with a shared base publishes
`ROOT/bin/astrolabe` (call it from outside the checkout) and records the
interpreters in `ROOT/assets/layered-host-install.json`. Imports or a successful
setup do **not** qualify GPU inference or speed. With `--download-cache`,
`--opendde-v2-assets`, or `--offline` checkout activation is opt-in.

**AF3 full sequence databases are never a setup input, download or completion
condition (0 bytes).** This applies to both from-source and cached deployments.
A historical task may still explicitly supply its own MSA, or use its own
external search service; neither is reconfigured by installation. The small
chemical component dictionary and explicitly selected TurboAb data are not the
AF3 full sequence databases.

### Populate first, replay offline

For the ESMFold2.1 compute base only (no model weights or licensed backend
activation), initialize a dedicated cache with the byte ceiling approved for
your site. Do **not** pass `--offline` on a first fill that needs package bytes:

```bash
astrolabe setup --runner-backend layered-host --software esmfold2 --prepare-base base-v2 \
  --root "$ROOT" --download-cache "$CACHE" --pip-source-cache "$READ_ONLY_PIP_CACHE" \
  --download-budget-bytes "$APPROVED_PACKAGE_BYTES"
```

This preparatory stage uses the base lock and the official PyPI / PyTorch cu126
archives, not Git submodules. It checks local pip archives and the dedicated
cache first; remote file hashes must match the lock. The cache catalog records
per-file sources/sizes and `download-meter.json` accounts for partials and
bytes reserved before issuing a transfer. Environment construction itself is
offline. Repeat the same command with a different fresh root and `--offline`
to check replay. The installed interpreter is `ROOT/bases/base-v2/bin/python`;
this is a usable numerical runtime, **not** a prediction-ready ESMFold2.1 install.

For a separate installed fixed-structure CLI, use the same cache and budget
with `--software gemmi,biotite --prepare-base pose-free-cli`. Add
`--cli-revision COMMIT` when packaging a specific local committed version.
Setup builds a non-editable package from that revision, installs its CPU and
selector dependencies in a separate CPython 3.11 prefix, runs pip check, and
publishes `ROOT/bin/astrolabe`. This option is not a translation of any Rosetta
loss into Gemmi or Biotite.

The explicit prebuilt AF3 alternative is `astrolabe setup --software alphafold3
--runner-backend apptainer --sif "$SIF" --apptainer-bin "$APPTAINER" --root "$ROOT"
--af3-weights "$AF3_MODELS" --skip-build --skip-submodules --no-setup-host-envs
--no-activate-checkout`. It requires the build/sidecar identity, matching AF3
runtime imports and task-aware Doctor on the image. A plain qualified image
publishes the root CLI and its single Uplift `run` profile without installing
the nine C++/AF3 source trees. This is image deployment, not a new host build.

### One command using an immutable AF3 image and the two release environments

Use this alternative when the AF3 image has its matching build manifest and
checksum, and the authorized weight files are already on the machine.
`cached-host` uses the existing AF3 image installer and the same metered,
hash-locked dependency cache as `--prepare-base`. It does not build or require
AF3, its eight C++ source trees, or a Biohub Git checkout. The image-matched AF3
child is distinct from the two CPython 3.12 child environments installed under
the new root. Their package archives, not a site Python installation, are reused.

```bash
install=(astrolabe setup --runner-backend cached-host
         --software alphafold3,esmfold2,opendde-v2
         --root "$ROOT" --download-cache "$CACHE"
         --download-budget-bytes "$APPROVED_PACKAGE_BYTES"
         --sif "$AF3_SIF" --apptainer-bin "$APPTAINER"
         --af3-weights "$AF3_MODELS" --hf-source-cache "$READ_ONLY_HF_HOME"
         --opendde-v2-assets "$OPENDDE_V2_DATA" --no-activate-checkout)
"${install[@]}" --preflight
# Operator-supplied only, after reviewing the terms for this installation:
"${install[@]}" --accept-license "$ACCEPTED_LICENSE_IDS"
```

Source-build and cached-deployment receipts are **not interchangeable**. The
cached route checks the image identity, AF3 inputs and its real Doctor, validates
pinned local chemistry/weight files, and checks selected child imports inside the
image before marking `assets/cached-release-install.json` installed. Use
`ROOT/bin/astrolabe` and `ROOT/config/env/runtime_local.json` from outside the
checkout. The source checkout, verified SIF, CPython installations and declared
read-only input paths must remain available. A receipt does not certify numerical
equivalence or inference for an untested model. Do not invoke an incomplete root
if a required check failed.

To reuse the same cached site without a shell preamble, place the absolute
filesystem locations in a JSON object. Allowed keys: `download_cache`, `sif`,
`apptainer_bin`, `af3_weights`, `hf_source_cache`, `opendde_v2_assets`.
Then a fresh install is one invocation, from inside or outside the checkout:

```bash
/path/to/Astrolabe/scripts/astrolabe setup --cached-site /path/to/site.json --root /path/to/new-root --download-budget-bytes 6442450944 --no-activate-checkout
```

`--cached-site` selects `cached-host` and defaults to the three native models.
It cannot provide commands, consent, software selections, output roots or
spending limits. Conflicting explicit paths are rejected. With a missing
license this call stops rather than doing a partial three-model installation.
Use `--preflight` to see the actual outstanding payloads and licenses; the
operator can add the applicable `--accept-license` IDs to the install invocation
only after accepting them. `--software alphafold3` explicitly installs just AF3.
No full AF3 sequence databases are fetched or required.

Without weight consent, prepare only the public third-party dependencies:
`--runner-backend layered-host --software opendde-v2 --prepare-base opendde-v2-deps`
or `--software esmfold2 --prepare-base esmfold2-release-deps` with the same cache,
prefix and budget options as the compute-base example. These stages exclude
the model distributions and weights. The release locks describe separate
CPython 3.12 Linux x86_64 stacks: OpenDDE uses the stock 2.0.0 GPU reference
with Torch 2.13.0+cu126, and the ESM release variant uses the Biohub 3.5.1
site versions with Torch 2.11.0+cu126. The ESM release lock is not a new
resolution of the base-v2 thin layer. CUDA toolkit extras (including CUPTI)
are part of the closure. Existing full and optional software selections keep
their scientific definition.

| Catalog ID | Official terms or licensing endpoint |
|---|---|
| `Apache-2.0` | [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) for Astrolabe; no acceptance flag. |
| `af3-terms` | [Google model parameter terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md). Supply the local original weights; no installer acceptance flag. |
| `esmfold2-aup` | [Biohub Acceptable Use Policy](https://biohub.org/acceptable-use-policy/), referenced by the [official v3.5.1 release source](https://github.com/Biohub/esm/tree/v3.5.1). |
| `opendde-v2-community` | [Release 2.0.0 community license](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/LICENSE-OpenDDE-v2.md). Not the v1 terms. |
| `pyrosetta-license` (opt-in) | [PyRosetta licensing](https://www.pyrosetta.org/home/licensing-pyrosetta). |
| `rosetta-license` (opt-in) | [Rosetta license](https://github.com/RosettaCommons/rosetta/blob/main/LICENSE.md). |
| `esm3-noncommercial` | [Cambrian non-commercial agreement](https://www.evolutionaryscale.ai/policies/cambrian-non-commercial-license-agreement). This is not the ESMFold2.1 release. |

For `ananas-academic`, the catalog identifies the [official Inria 1.1 academic archive](https://files.inria.fr/NanoDFiles/Website/Software/AnAnaS/1.1/Linux/ananas-linux.zip).
This is a distribution URL, not independently verified standalone license text;
do not infer permission to install it from that URL.

An installed site or a prior manifest is evidence about that site only.
Having a readable file or token is not a new acceptance, nor a grant for
commercial or paid use.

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
opendde-v2-community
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

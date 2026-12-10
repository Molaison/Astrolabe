# Verify layered dependencies

This directory holds shared base locks and thin-layer inputs. To install a
task runtime, use [layered host setup](../../docs/getting_started.md#install-on-a-layered-host).
For dependency-only builds and configuration export, see the
[host environment manager](../../docs/third_party_envs.md#build-layered-dependencies-without-assets).
For a full SIF and optional read-only layer, see the
[SIF overlay workflow](../README.md#mount-a-tool-layer-on-a-full-sif).
Keep CPython 3.11 and 3.12 layers separate. A resolver plan (L0) does not
verify installation/import (L1), model inference (L2), or workflow parity (L3).
The AF3 subprocess alone may override the base Triton version.

From the activated Astrolabe venv, run the dependency verifier and inspect
the catalog plan. The verifier can bootstrap its pinned uv if needed:

```sh
python scripts/installation/layered_runtime.py plan --all
python scripts/validation/verify_layered_deps.py --bootstrap-uv --vendor-root vendor \
  --report-json layered_deps_report.json --report-md layered_deps_report.md
```

To build a partial host environment directly, without `just`, initialize only
the sources that the shared base records and build the requested layers:

```bash
git submodule update --init --recursive --depth 1 --jobs 4 \
  vendor/rpxdock vendor/willutil vendor/boltz
python scripts/installation/env_setup.py --profile layered \
  --only base-v1,boltz -y --jobs 1 \
  --write-env-yaml "$HOME/.gh_envs/layered-env.yaml" --verify-env-yaml
```

For a full SIF and one read-only layer, the overlay packer consumes the base
manifest and does not require a preinstalled Apptainer:

```bash
export BASE_SIF="$HOME/.astrolabe/images/base.sif"
export TOOL=ligandmpnn
export OVERLAY="$HOME/.astrolabe/layers/$TOOL.sqsh"
python scripts/containers/apptainer_build.py --build-overlay-layer \
  --overlay-tool "$TOOL" \
  --overlay-base-manifest "$BASE_SIF.base-manifest.json" \
  --overlay-output "$OVERLAY"
astrolabe setup --sif "$BASE_SIF" --skip-build \
  --overlay-layer "$OVERLAY" --software "$TOOL"
```

`mksquashfs` is required. Setup bootstraps Apptainer when possible. A real
overlay mount, kernel policy, and GPU inference remain site acceptance steps;
this directory only verifies the packed contents and generated runner argv.

Use `--tools boltz chai1` to select entries. Use `--audit-only` to inspect
upstream manifests without starting the resolver. If the worktree lacks
submodules, point `--vendor-root` at an initialized checkout's `vendor/`.
Manifest audit and L0 report separate results. A source can be missing from
the selected vendor root even when its reviewed candidate solves. Supply an
initialized vendor root or a directory of exact source manifests to repeat
that audit. The verifier does not fetch source repositories.

- `base-v1.in` and `base-v1.core.txt` project accelerator and ABI pins from
  the existing [runtime lock](../requirements.runtime.lock). That lock is
  still the full base install source.
- `base-v2.in` resolves to `base-v2.lock` for CPython 3.12 and
  x86_64-manylinux_2_28. Regenerate with the command in the lock's header.
  Keep `base-v2.core.txt` an exact projection of that lock. Pandas stays
  below 3 for Proton PottsMPNN's FLAML dependency.
- `relaxations.yaml` is the catalog. Its `bases` map names the interpreter,
  platform, core, lock and extra indexes. Each `tools` entry identifies its
  base, optional thin input, upstream manifests, dependency changes, and
  compatibility status. `lock_file` is relative to `container/`.
  `core_file` and `requirement_file` are relative to this directory.
  Manifest paths are relative to `--vendor-root`.
- `tools/*.in` contains named, incremental PEP 508 requirements only.
  A comment-only file is a source-only layer with no incremental Python
  wheels. A null `requirement_file` reports an explicit L0 skip, not a base-only
  pass. The verifier passes the base lock as roots and the core file as
  constraints to `uv`. AF3 reports the parent and subprocess graphs separately.

For integration, build and verify `base-manifest.json` with
`scripts/installation/layered_runtime.py`. Install only incremental wheels
into a staging prefix. Call `audit_thin_layer_site_packages` with the staged
and installed base `site-packages` paths before publishing.

Phase 3 adds opt-in assembly and launch support in
`scripts/containers/overlay_layers.py`: `apptainer_build.py --build-overlay-layer`
packs an audited staging tree, and `scripts/install.py --overlay-layer` adds the
validated read-only mount arguments to the Apptainer runner.
`manager: uv-thin-layer` builds a host thin layer through `env_setup.py`.
These paths do not switch the default runtime. Inspect packed contents with
`unsquashfs -ll <tool>.sqsh` before transporting a layer. A real Apptainer container mount, L2 GPU canaries, and L3 workflow
parity have not been exercised.

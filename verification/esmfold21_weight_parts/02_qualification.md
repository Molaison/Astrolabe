# ESMFold2.1 Full: qualify selected CPU weight parts, not a Full image

This offline command answers a specific setup question: can real published
Full weights be packed directly into the **existing** ESMC bf16 representation
and read with Biohub's original loader, without first making a fused fp32
matrix? It does not initialize a Full model, write a complete derived cache,
run a fold, change the installation, or enable reuse between repeats.

From this checkout, with the isolated esm 3.5.1 environment:

```bash
R=/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-7xn
P=/xcf26/zpzeng/scientific-tool-runtimes/esmfold2-3.5.1-cu126/bin/python
S=$(jq -r .hosts.local.model_assets.snapshot "$R/41_installed_doctor.json")
CCD=$(jq -r .hosts.local.model_assets.ccd "$R/41_installed_doctor.json")
rtk proxy env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$P" verification/esmfold21_weight_parts/01_qualify.py \
  --snapshot "$S" --ccd "$CCD" --output /tmp/zpzeng/ef21-weight-parts-new
```

Use a **new** private output directory, outside the source assets; the reference
execution used the existing a13 SIF with the same interpreter, weights, and CCD
mounted read-only. Source files are trusted only after checking independent
pins. The installation owner supplies the published shard/CCD lock from
`scripts/installation/asset_prefetch.py`; config and index match the release
bytes pinned for Full (the same lock as Uplift's esmfold2_assets). Only shards
needed for the selected tensors are content-verified, not every model shard.
The native CCD builder reads the verified original pickle. Its cache is a
process-local dictionary, not an inter-process CCD service.

## What runs

1. Ask esm 3.5.1's own ESMC layout converter for the output key and part order.
   Stream rows from original CPU safetensors slices into **one final bf16
   tensor**. The complete first-layer Q/K/V group is compared against the
   actual original converter followed by its native output dtype cast. This
   group stays entirely in RAM. No change to the trunk or other model families.
2. Explicitly prepare one small native LayerNorm weight, store the exact
   content identity and publish it without replacing another file. Reopen
   it with the expected identity, shape, dtype and independent receipt, then
   use Biohub's actual safetensors directory reader and the Full class's
   checkpoint normalizer with a genuine fp32 trunk bias. Compare keys, shapes,
   dtypes and actual tensor bytes. Do not substitute a matching checksum for
   that comparison.
3. Exercise a different requested key, incomplete Q/K/V group, same-length
   damaged part and wrong CCD. Each must be refused. `qualification.json`
   reports the observed scope, native weight names and results; the retained
   damaged fixture is NOT a model asset. `part-rng.json` records host generator
   states around **these selected CPU operations only**, not model initialization.

The original code still uses Biohub `EsmFold2Model.from_pretrained`, which
opens the indexed shards, normalizes the complete dictionary, loads parameters
with native strict key accounting, materializes missing/nonpersistent fields,
casts ESMC, and places the model. It has no input argument for a streaming
tensor converter or for an already initialized CCD/model object from another
process. The qualification is not on that production path; it neither
monkey-patches the vendor loader nor adds a runtime flag.

## Proposed full-cache boundary (not implemented or authorized here)

Keep the original Full revision, original CCD and published file pins as the
source of truth. A separately allocated setup owner could build a *derived*
immutable cache in staging only on explicit request: complete native key
roster, shapes, actual trunk fp32 and ESMC bf16, per-shard source provenance,
converter/build identity, and verified byte pins for derived files. Do not
infer completeness from a file named model.safetensors. Preserve the original
config and distinguish a derived cache ID from the Hugging Face revision.
Require an independent trusted receipt (not a self-asserted manifest in an
untrusted cache); publish only after complete native key/tensor validation
and readback. An explicit reader must reject changed source/CCD, precision,
layout/build, missing/extra keys, truncation, and wrong contents before use.
Never fall back silently or synthesize a missing tensor. The slice/part
functions here do not establish that full contract.

Full production acceptance would require original native model class,
construction, missing/nonpersistent initialization, post-init buffers and
ordered RNG effects unchanged, not just matching serialized parameters.
The one-use CPU proof is neither a speed measurement nor permission to write
the estimated 13.63 GB complete cache. Until explicitly accepted, ordinary
Astrolabe/Uplift runs continue to read the pinned original shards.

## Why cross-repeat initialized-model reuse stays disabled

- The actual daemon in `astrolabe/runtime/model_daemon.py:serve` surrounds
  the model factory with load-start/end **events**. These are not RNG receipts.
  `kernel_handler` in `runtime/model_execution.py` takes a supplied
  `_initial_random_state` or observes the child-local state, runs the loader
  under its RNG scope, and captures the initialized state afterwards.
  ESMFold2's `direct_payload=True` client neither supplies the typed
  initialization state nor restores the returned `describe.random_state`.
  Its normal loader does not publish the staged CPU/place transition.
- If instrumentation is added at the owning boundaries, record **observations**
  before any RNG-affecting import/construction, just before placement (where
  applicable), and immediately after the unchanged native load. Record
  process/owner epoch, exact factory/build/weights/config/placement, ordered
  visibility and generator presence. Preserve Python state, full NumPy legacy
  state including cached Gaussian, Torch CPU state and initial seed, and the
  full states for already-initialized visible CUDA generators. For lazy CUDA,
  retain the lazy marker/receipt; never initialize a device or call manual_seed
  just to observe it. Capture import transitions separately where needed.
  Custom generators or native RNGs outside capture_random_state are an
  unverified boundary, not implicitly equal.
- Only consider lending an idle, unfenced owner for a fully compatible next
  initialization with an exactly matched complete pre-state and verified
  identical native after-state. The existing `model_pool._rng_matches`
  permits one narrow lazy→materialized representation transition only with
  an observed before / cuda_before_place / after record and matching device
  mapping. A seed or model ID is insufficient. The local owner pool also
  requires matching interpreter/cwd/environment and excludes this direct
  transport. Do not switch protocols to force a hit: restoring an RNG state
  on the caller when the baseline did not restore it is a scientific change.
  No such cross-repeat qualification is claimed or enabled.

## Evidence / Gates

f102, CPU only, Python 3.12, esm 3.5.1, Torch 2.11.0+cu126, repository
base 463d8cfe; both original assets from astrolabe-7xn/41_installed_doctor.json.
The retained run from this entrance is in
`outputs/ef21/f102/22_weight_qualification{.log,/qualification.json}` of
the assigned worktree. The log includes the SIF command and actual bindings.
Per-part qualification is distinct from prior f102 GPU throughput/drift
measurements in `outputs/ef21/14_qualification.md`.

| Gate | Status and scope |
|---|---|
| B1, B3, D1, F1 | PASS: explicit verification only, same installation source pins, native readers, no second prediction/installation CLI. |
| B4, C6, D6, E8 | PASS selected part: declared Full/bf16 identity, original CCD, exact tensor names and refusals. Not a full-snapshot corruption audit. |
| C4, F5, G1 | PASS selected CPU conversion/serialization only. Full derived cache and its production execution remain BLOCKED. |
| C1, C5 | BLOCKED: no repeat reuse, full initialization RNG proof or GPU speed claim. |
| E1, F2, F3, G4, G6 | PASS scope: pinned sources, isolated tree, no original weights changed, GPU disabled, no production task submitted. |
| Other A–G rows | N/A to this verification-only change (no scientific task, selection, scheduling, public product CLI or algorithm change). |

# AF3 native CCD preparation — f102, 2026-12-10

**Historical first-round measurement (753ba036).** This was an empty-cache diagnostic, not the production-cache comparison. The [second round](02_af3_native_cache_qualification.md) restores the original CCD default and restricts reuse to explicit AF3 3.0.0 opt-in.

**Accepted scope: host preparation only.** On native AF3 3.0.0, the adapter
previously decoded the built-in chemical component dictionary on every folding
state. Use the installation's cached constructor and shallow-copy its wrapper
before applying any request-private CCD overlay. The newer vendored AF3 caches
the pickle inside Ccd() already; its path is unchanged. No concurrent forward,
change to GPU admission, or JAX/Triton installation change. The candidate did
not improve whole-run throughput on this three-request list, and its GPU
outputs did not match the baseline exactly.

## Workload and evidence owner

All raw commands, manifests, public receipts and comparisons are retained in
`/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/.af3-throughput` (E).
Keep this directory with the worktree. Base: 463d8cfe; candidate: base plus
the change to astrolabe/utils/af3_compat.py in this commit (18_candidate.patch).
Use E/15_fixed_list.yaml on both versions: one step with states A, B, C, each
an independent 20-residue monomer ACDEFGHIKLMNPQRSTVWY (not a complex).
Fixed order and model seed 17, two diffusion samples per state, one recycle,
256-token bucket, triton attention, no MSA search, mutation, or search.
Use the same native daemon for the three requests in each arm; one forward
at a time. For ordinary task delivery Uplift catalogs one selected coordinate
per state, not two independent delivered structures. E/03_single.yaml is the
separate explicit-Core diagnostic: seeds 17 and 18 with two samples each.

Every timed arm starts a **new process with an empty private compilation-cache
directory**; no per-request restart. Same GPU0 RTX 3090
GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192, shared no-wait 23,552 MiB,
one job, no Slurm. Same AF3 parameters, runtime, precision, CPU thread settings
and input/config except for run/cache paths. This is a native installation,
not the SIF nor a qualification of a new package install.

## Measurements

| Order / arm | Controller wall (s) | Registration → first synchronized forward done (s) | Subsequent forward completion intervals (s) | From first forward done to Uplift verified delivery (s) | Delivered structures/s (3/wall) |
|---|---:|---:|---|---:|---:|
| A baseline | 147.78 | 108.71 | 12.62, 12.59 | 38.21 | 0.02030 |
| B candidate | 150.96 | 121.32 | 7.16, 7.14 | 28.43 | 0.01987 |
| B candidate | 166.98 | 139.11 | 7.19, 7.16 | 26.24 | 0.01797 |
| A baseline | 165.73 | 122.92 | 13.08, 13.23 | 40.63 | 0.01810 |

The steady intervals include preparation of the next input and synchronized
device execution, **not final batch delivery**. Combined steady request rate
improved about 1.80x; combined end-to-end rate was 0.986x baseline. Model
stage alone on the first request took 74.81, 83.28, 98.37 and 83.94 s in
run order; the corresponding hot stages took about 6.5 s. Disk cache hits
for the full executable were not established. Baseline CPU preparation for
the two hot states took 5.93–6.57 s each, versus 0.49–0.51 s after the
change. Once that waste is removed, overlapping all remaining hot preparation
could hide at most about half a second per state in this input. No extra
prepared feature buffer, speculation across acceptance decisions, or CUDA
concurrency was introduced. The torch-only private endpoint of 9bce2330 is
not a JAX concurrency certification; the native AF3 synchronized stages,
one-slot limit and resource broker remain in force.

All four list arms delivered 3/3 selected structures; these are repeated
technical measurements, not independent biological samples. Float values in
12 Structset measurements and coordinates for 168 matching atom identifiers
per selected structure were compared, without alignment:
* A→B: maximum coordinate displacement 0.591 Å, largest score change 1.316
  pLDDT points; B→A: 0.073 Å and 0.118 points.
* Baseline→baseline: 0.073 Å and 0.141 points; candidate→candidate: 0.591 Å
  and 1.339 points. This establishes repeat drift, not its unique cause.
* Explicit Core, separate scope: 4/4 native-keyed structures delivered in
  both arms (126.49 s vs 122.14 s). Both selected 18/sample-0. Max atom
  displacements for 17/sample-0, 17/sample-1, 18/sample-0, 18/sample-1 were
  6.643, 0.117, 4.845 and 0.146 Å. Matching selection is not equivalence.
  Strict numerical equivalence **failed**. No retrospective tolerance.
* CPU-only replay of native preparation using the recorded monomer/seed 17
  and the two actual CCD loaders: all 59 numeric model-input fields
  (12,915,984 elements) matched in shape, dtype and value. This is not a
  comparison of live GPU buffers, nor qualification of custom ligands or
  a different AF3 version. See 33_feature_comparison.py and 33_cpu_features.json.

## Reproduce from the measured checkout on f102

Use a new empty run and cache path, never one of the failed or completed runs.
The following is the actual Uplift → checkout scripts/astrolabe run →
standalone native execution route. The scratch host profile explicitly binds
the checkout executable rather than using the site's older default checkout.

```bash
E=/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/.af3-throughput
D=$(rtk proxy mktemp -d "$E/replay.XXXXXXXX")
rtk proxy jq --arg cache "$D/cache" '.profiles[0].env.JAX_COMPILATION_CACHE_DIR=$cache' \
  "$E/18_runtime_B.json" > "$D/runtime.json"
rtk proxy env ASTROLABE_RUNTIME_CONFIG="$D/runtime.json" uplift run astrolabe \
  --input "$E/15_fixed_list.yaml" --config "$E/01_hosts.json" --hosts local \
  --backend local --devices 0 --jobs 1 --task-memory-mib 23552 \
  --gpu-admission shared --gpu-admission-wait no-wait --wait 0 \
  --queue-idle-seconds 1 --keep-worker-attempts --timing --output "$D/out"
rtk proxy uplift status "$D/out" --tasks
rtk proxy structset catalog init --store "$D/catalog.sqlite"
rtk proxy structset ingest uplift "$D/out" --store "$D/catalog.sqlite" --batch af3-replay
rtk proxy structset score list --store "$D/catalog.sqlite" --batch af3-replay --by-structure
```

**Setup handoff.** Tested host Python: /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
(AF3 3.0.0, jax/jaxlib/jax-cuda12-plugin 0.4.34, Triton 3.1.0,
Haiku 0.0.13, RDKit 2024.3.5, Hydra 1.3.2). PYTHONPATH overlay:
`/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106`;
CCD asset: `/xcf26/zpzeng/gitrepo/alphafold3/src/alphafold3/constants/converters/ccd.pickle`;
authorized parameters: `/xcfhome/pubdata/folding/alphafold3/models/af3.bin`.
The host import resolves through /xcfhome/zpzeng/gitrepo/alphafold3/src.
The repository's vendor gitlink is 4b154d922759c918dd4b5a4d5a779853100fd20e,
not evidence of the installed host source revision. For upstream code and
parameter acquisition use [Google DeepMind's official AF3 repository](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters).
No assets downloaded, installed or redistributed.

## Receipts and failures

List A/B/B/A run IDs: 24c51f394cb34d1a8479947cd630be1f,
bc51abeffd3244c69ad232628be23aa7, 98cf02455e094c8fbb616aced23097f1,
2462562e979b45f2a8af83c69b80c161. E/{15,18,21,24}_command* record the exact
commands; {17,20,23,26}_status/catalog/ingest/scores and 30_pair1/pair2/
baseline_repeat/candidate_repeat.json record outputs. Native profile location
is printed by the native log identified in each status. The 11_structset.sqlite
catalog owns all delivered score queries. Explicit-Core A/B: E/10_status.json
and 36_status.json, comparisons in 36_pair.json.

* Initial explicit-Core dispatch returned 127 before native execution:
  pinned Uplift --astrolabe-runtime-config requires a container engine and
  image; the host native profile caused KeyError: engine. See 07_attempt.json.
  08_run.log also retains a CLI syntax rejection with no dispatch. The
  successful retry used the same Uplift task and launcher-supported native
  environment profile, not a second observation (09_retry_command).
* The separate three-step diagnostic (run 0946236c8dd443c9b8a0b6e0cc21f62e)
  terminated after the initial AF3 prediction, inside the MCMC proposal.
  No delivered task; the internal slot f3fd1e6b97044aec4a1748aac43c9156062606ce3cad32bea2f823530f59ce80
  is OutcomeUnknown. See 14_attempt.json. Not retried, counted as a failed
  diagnostic, not pooled with the fixed list. No existing 4o9.5/5nt touched.
* Conservative GPU charge: 16.72 card-min counting the *full controller wall*
  for all eight dispatched attempts, including pre-native failure. No active
  requests or open GPU dispatch after 36_status.json.

## Gate disposition (environment, inputs and commands above)

| IDs | Status | Evidence / limit |
|---|---|---|
| B1, F1 | PASS | Existing request_ccd and native cached_ccd; source and profiles inventoried. No new inference loop or budget owner. |
| A1, C4 | PASS (measured preparation scope only) | Same configuration and dispatched input identities; native CPU feature replay and steady preparation times above. No new feature/result cache, persistent executable or custom-CCD claim. |
| C1, C3, G4 | PASS (serial GPU0 only) | One model-load end per three requests in each native trace, ordered cold/hot requests, same UUID and no-wait shared admission in each public status. No other devices or concurrency qualification. |
| C2 | N/A | No additional in-flight request, stage or queue. The fixed request list is consumed by the existing serialized daemon; CPU/GPU overlap is not claimed. |
| C5 | FAIL (end-to-end improvement / equivalence) | ABBA measurements, real delivery and numerical drift above. Hot preparation improved, whole-run throughput did not. |
| C7, G5 | BLOCKED (unknown recovery); fence preserved | 14_attempt.json; no automatic replay or GPU migration. |
| D7, E1, E2, E3, E5, E7, E8 | PASS (evidence scope above) | Frozen input, actual CLI from native worker workspace, per-attempt counts, no mixed batches, native status, managed Structset v3 ingest, scores and source paths. No scientific improvement claim. |
| F2, F3, F5, G1, G3 | PASS (package change) | Isolated perf/qualified-af3-1210 starting at 463d8cfe, only AF3 preparation/evidence changed, no main integration. Real GPU/CPU behavior and preserved failures. `python3 scripts/validation/architecture_ratchet.py`: exit 0, no regressions (31_ratchet.log). |
| F6, G6 | PASS (disposition only) | Code handed to parent for scoped preparation reuse, not a throughput or numerical-equivalence qualification. |
| A2–A6, B2–B5, C6, D1–D6, E4, E6, E9, F4, G2 | N/A | No output schema, algorithm, scientific sampling, deployment, general installer, public CLI or control changes. |

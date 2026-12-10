# AF3 3.0.0 native Triton specialization — f102, 2026-12-10

**Experimental patch, not registered for installation.** A second process
read the full model executable written by the first process. This is not a
warm-process JIT lookup: distinct Uplift attempts, model owners, model loads
and delivered sample receipts are recorded below. The model still executes
on every request. The CCD reuse option remained unset/off.

## What determines the specialization

[The AF3-only patch](../../patches/vendor/alphafold3/af3-3.0.0-triton-dot-specialization.patch)
replaces two callable constexpr inputs in FlashAttention with two **separate
native DotPrecision enum values**. The unmodified AF3 AttentionBase resolves
QK from query/key dtype and requested dot precision; it resolves PV from
value dtype and its separately requested precision. The Triton compiler
specializes on those values using its normal `tl.constexpr` mechanism.
The original single-pass extern is called during lowering with the resolved
precision; the three-pass TF32 case calls the original AF3 three-pass function.
Unsupported precision is rejected, not coerced. There is no custom symbol
mangler, callable repr, address mask, or key-writing code. See the
[Triton 3.1 native code generator](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/compiler/code_generator.py).

Only the two values change representation. All other arguments (including
shapes, strides, block sizes, layouts, masking, bias, scale and dtypes)
and native Triton launch options still flow through the original launcher.
JAX retains its ordinary computation/IR, compile options, jaxlib, device,
XLA flags and compression key components. **The precision string is not the
model cache key.** Haiku parameters are runtime arguments to the jitted
forward, not cached predictions or cached weight values. Each owner loaded
the same authorized af3.bin from /xcfhome/pubdata/folding/alphafold3/models;
the native parameter-file selection and internal model identifier are in the
private 03_selected_model.json. File identity and interpreter/backend/ABI
versions are in 03_weight.stat and 03_runtime_identity.json. No claim of
cross-checkpoint or cross-ABI compatibility is made.

## Measured conditions and evidence owner

R = `/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/.af3-throughput/r3`.
Runtime: native AF3 3.0.0, JAX/jaxlib/CUDA12 plugin/PJRT 0.4.34, JAX-Triton
0.2.0, Triton 3.1.0, Haiku 0.0.13, CPython 3.11.10 x86_64. RTX 3090 SM86
GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192, NVIDIA driver 575.51.03. One
GPU0 job, 23,552 MiB shared/no-wait, one forward at a time. Code baseline
3be41080; opt-in AF3 source deltas applied via a read-only bind inside
the engineering run only. Both arms use the same noise-print removal measured
in round 2; **the control is not the old host-callback main**. No PJRT binary
change. Input is unchanged: the existing 20-residue synthetic single chain,
seeds 17 and 18, 2 samples per seed, 1 recycle, Triton, bucket 256.

CPU compiler qualification: 02_lower.py lowers the real AF3 attention kernel
for SM86 with the installed Triton ASTSource entry, no GPU launch. With all
input shape/dtypes fixed, changing only QK TF32_F32 to F32_F32 changed QK's
`tt.dot` from TF32 to full FP32, while PV retained TF32. Reversing QK/PV
and changing head_dim also generated distinct specializations. All five
supported QK modes lowered; F16_F16 was rejected. Full IR and compiler
observations: 02_lower_all.json and *.ttir. This is discrimination evidence,
not GPU inference equivalence for seven configurations.

## Fresh writer and reader

The writer started from a private copy of the previously primed, callback-free
cache (not a forced empty directory), with no matching new specialization:
`jit_apply_fn` MISS. The writing owner actually produced a 1,535,928-byte
model cache entry under native key
`jit_apply_fn-6e7391f1a124cc7975fca3aeb66a671d2fc870103997aa9b6952069472ab90e3`.
For the timed reader and control, two independent copies of this post-write
directory were mounted at the **same absolute effective cache path**. They
contain both the prior control prewarm and the candidate executable. No
cache file was edited or re-keyed. The new reader explicitly logged a
persistent **model** cache hit with the same key. The 5.008 s JAX calls
“XLA compilation” on the hit is dispatch-layer load/deserialization time,
not a second full XLA codegen.

| Stage | Candidate cold write | Candidate warm read |
|---|---:|---:|
| JAX trace / lower / XLA stage (s) | 3.370 / 3.016 / 56.840 | 3.602 / 3.042 / 5.008 |
| Fresh weight load + placement (s) | 3.081 | 3.227 |
| Synchronized forward 1 / 2 (s) | 71.999 / 6.520 | 20.079 / 6.512 |
| Whole native CLI profile (s) | 107.83 | 53.81 |
| Controller through consumable result (s) | 122.22 | 70.81 |
| Four delivered native samples / wall (samples/s) | 0.03273 | 0.05649 |

Writer run 2d3af6fc81ce42c6956ac102960c7915; reader
70970b87033e4a6e85d50fee49d7aa48. 05_pair.json identifies distinct PIDs
via owner logs, attempts, physical GPU and actual key words [0,17]/[0,18].
The warm reader is **not** faster at the second in-process forward; the
benefit is in the first forward of a new process on a compatible cache.

| Seed/native sample | pTM (writer = reader) | Ranking score (writer = reader) | Max atom displacement |
|---|---:|---:|---:|
| 17/sample-0 | 0.047470 | 0.397470 | 0 Å |
| 17/sample-1 | 0.076445 | 0.451445 | 0 Å |
| 18/sample-0 | 0.059232 | 0.559232 | 0 Å |
| 18/sample-1 | 0.047565 | 0.097565 | 0 Å |

Selected 18/sample-0 in both arms. For each sample, all 168 delivered atoms
were matched by model, chain, residue, atom and altloc; coordinates and
B factors matched without alignment. All 25 native numeric metric fields
per sample matched (including NaN locations); no tolerance applied. See
05_samples.json. Structset ingest and score list are retained for each fresh
run; native Core receipts, not positions in lists, bind the sample scores.

## Matched prewarmed comparison (one pair, no reverse order)

The callback-free, original callable-specialization control was run after the
reader on an independent copy of the **same** prewarmed cache snapshot. Its
new owner missed the model (`jit_apply_fn-afd1e35b…`), spent 59.409 s in
the XLA stage, and delivered 4/4 in **116.18 s (0.03443/s)**. Candidate:
**70.81 s (0.05649/s)**, a 45.37 s reduction and **1.641x** throughput in
this pair. This is a comparison of specialization paths at equal cache
availability. **122.22 vs 70.81 s is a different comparison**: write vs
read of the same candidate, not a code-to-code speedup. The 463d8cfe path
with an actual host callback is not one of these two timed arms.

| Seed/native sample | Control pTM | Control ranking | Control vs candidate max atom displacement (Å) |
|---|---:|---:|---:|
| 17/sample-0 | 0.051215 | 0.476215 | 6.643 |
| 17/sample-1 | 0.076595 | 0.451595 | 0.117 |
| 18/sample-0 | 0.056693 | 0.556693 | 4.845 |
| 18/sample-1 | 0.049016 | 0.099016 | 0.146 |

The control selected 18/sample-0, but strict numerical parity with it
**failed**. Candidate write/read showed zero additional drift in this pair;
this does not explain or dismiss control-vs-candidate drift or establish
parity under other inputs. Keep it experimental; no default deployment.
Control run 07ff97f301cc4c6b8c5bdb7f4f465da2. Original run and score receipts
are in R/06_*.json; 06_vs_read_samples.json includes matched native scores,
coordinate drift and per-field changes. Scientific settings and native
forward keys remained fixed.

## Repeat with the original owners

The preserved R/{03,05,06}_command files show the **actual** `uplift run
astrolabe` production entry, with no-wait admission. To reproduce rather
than inspect/resume a completed run, use fresh OUT paths and private copies:
apply the print-only patch and (candidate only) specialization patch with
`patch --fuzz=0` to LF-normalized private copies of the *installed* 3.0.0
source files. Never patch the shared packages. Bind those files read-only
in the native process namespace as in the commands. Use the identical
03_single.yaml, 01_hosts.json and r2/01_stock.json from the preceding rounds,
and these flags in all arms:

```bash
# Within the corresponding recorded private bind environment
rtk proxy env ASTROLABE_RUNTIME_CONFIG="$E/r2/01_stock.json" uplift run astrolabe \
  --input "$E/03_single.yaml" --config "$E/01_hosts.json" --hosts local \
  --backend local --devices 0 --jobs 1 --task-memory-mib 23552 \
  --gpu-admission shared --gpu-admission-wait no-wait --wait 0 \
  --queue-idle-seconds 1 --keep-worker-attempts --timing --output "$NEW_OUT"
```

E is the worktree's .af3-throughput directory. Snapshot the private writer's
cache **after terminal success**; do not copy model entries by name to
construct hits. 03/05/06 status, catalog, ingest and score receipts retain
separate observations. Structset batches: af3-r3-write, af3-r3-read,
af3-r3-print-only. No failed, retried or unknown observations this round.
Total controller wall charged: **309.21 s = 5.15 card-min** out of 6.
The remaining 50.79 s is less than the shortest measured run; no reverse
pair, second input or different hardware was qualified.

| Applicable gates | Disposition |
|---|---|
| B1, B3, F1, G1, G3 | PASS: reuse AF3's precision resolver, dot implementation, native Triton compiler, JAX/PJRT cache and single model owner. Isolated source change only, no key rewriting. See experimental patch and real owner's logs above. |
| A1, B4, C4 | PASS within tested scope: unchanged formal input, supported enum lowering, unsupported precision refusal, independent new owner model HIT, actual key and sample delivery. No claim across other compiled environments or weight families. |
| C1, C3, G4, G5 | PASS for serialized requests on the one physical RTX 3090, one readiness/load per run, verified key words in each owner, official Uplift no-wait. No unknown work resubmitted. |
| C5 | PASS for timed cache reuse/throughput in the measured pair and exact writer/reader outputs; FAIL for strict candidate-vs-control numerical equivalence. |
| E1, E2, E3, E5, E7, E8 | PASS: matching post-write snapshots and sample denominators, separate cold-write, consumption by sample key, full native scores and managed Structset records. No selection of a more favorable reference run or post-hoc tolerance. |
| F2, F3, F4, F5, F6, G6 | PASS for isolated experiment and bounded handoff. `python3 scripts/validation/architecture_ratchet.py` also run with native Python 3.11 (R/08_ratchet*.log), no regression. No main merge or installer edit. |
| Other A–G rows | N/A: no public CLI, general installer, scoring contract, mutation policy, concurrency, restart, or production rollout change. |

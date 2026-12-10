# AF3 native cache qualification, f102, 2026-12-10

**Decision:** default CCD preparation is the 463d8cfe constructor again.
`ASTROLABE_AF3_REUSE_BUILTIN_CCD=1` explicitly selects 3.0.0's cached
built-ins and a fresh request wrapper. Unset or 0 uses Ccd(); a different
installed version refuses 1. No GPU concurrency change or automatic model
or runtime patch. For the measured sampler, the default persistent cache
reached the AF3 owner, but brand-new owners did **not** reuse its model
executable. Do not promote the diagnostic print removal as a speedup.

## Inputs and evidence

R = `/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/.af3-throughput/r2`.
Same native deployment, weights, precision, f102 GPU0 UUID, 23,552 MiB
shared/no-wait, and explicit Core input as the first round: one synthetic
20-aa monomer, seeds 17/18, two diffusion samples each, one recycle, bucket
256, Triton. CCD opt-in **off** on all GPU runs. One new resident owner per
run, two sequential forwards, four native-keyed delivered samples. No jobs
submitted to Slurm. No pre-existing run resumed.

Host default (JAX_COMPILATION_CACHE_DIR unset): `~/.cache/jax_cache` =
`/xcf26/zpzeng/.cache/jax_cache`. It already held about 299 MiB, including
other model keys. **Never write that shared cache.** A private HOME started
with a copy; the method option and JAX env override were both left unset.
Owner profile observed raw `~/.cache/jax_cache` and JAX's resolved absolute
`R/home/.cache/jax_cache`. This measures default path resolution with a
snapshot, not a write or live hit on the shared host directory itself.

Both arms have the same read-only forward-key profiler and native JAX
compile/miss logging. A executes the original scientific code path. B uses
only a private read-only bind of the host AF3 3.0.0 sampler with one
`jax.debug.print("{noise_levels}", ...)` removed. No math, RNG split,
attention implementation, binary/plugin, precision or weights changed.
The two **timed** arms A2 and B each received an independent writable copy
of the **same post-prime cache at the same path**. A1 and B-prime are
diagnostics; do not count their cold/warm difference as a code gain.

| Real run | Model executable | Load weights + place (s) | Trace / lower / XLA compile (s) | Synchronized forward 1 / 2 (s) | Controller wall (s) | Delivered |
|---|---|---:|---|---|---:|---:|
| A1, original/snapshot | miss, write refused | 3.49 | 3.33 / 5.91 / 57.21 | 75.18 / 6.53 | 126.96 | 4/4 |
| B-prime, no diagnostic callback | miss, wrote 1,549,060 bytes | 3.49 | 3.55 / 6.29 / 66.93 | see 07_prime.json | 132.68 | 4/4 |
| **A2, stock on primed copy** | **miss, write refused** | 2.96 | 3.49 / 5.96 / 59.50 | 77.68 / 6.54 | **118.13** | 4/4 |
| **B, patched on primed copy** | **miss, different key** | 3.29 | 3.62 / 5.93 / 58.18 | 76.40 / 6.53 | **121.75** | 4/4 |

End-to-end: **0.03386 → 0.03285 delivered samples/s** (0.970x).
Compile timings are *inside* forward 1, not additive to it. From registration
to native CLI profile start: A2 3.90 s, B 4.15 s (includes dispatch);
CLI profile start to model load start: 11.76 vs 12.78 s; whole native profile
107.67 vs 108.95 s. Profile end to Uplift verified delivery: 4.19 vs 7.72 s.
This is not a clean measurement of Python imports alone.

## Why the prewarmed file wasn't reused

1. In A1 and A2 the native JAX compiler explicitly logged that
   `jit_apply_fn` used a host callback and could not be written. The installed
   diffusion sampler unconditionally prints its noise schedule inside JIT.
   Removing only that print allowed B-prime to write the real model, under
   key `bea391ce…`. The existing PJRT serialization hotfix was **not** used.
2. New process B saw the same 42,661-character shape/type/signature record
   and had 110 auxiliary keys in common with B-prime, but requested
   `559d8631…`. Both model binaries exist after B. The model log says
   **miss**, not hit. Shape and a populated directory are not hit evidence.
3. AF3 flash_attention passes the local callable returned by
   `triton_utils.get_tl_dot_fn(precision)` as a Triton constexpr. Triton's
   `compiler/code_generator.py:mangle_fn` includes the constant repr in
   its symbol. The two measured Triton payloads contain process-local
   `_dot_fn at 0x…` addresses. In all 16 near-target payload pairs, the
   payload bytes match after masking only those addresses **in the offline
   observation**. JAX-Triton supplies TTIR along with compiled code to the
   native custom call. This is a concrete unstable input, not proof that
   there are no further key differences. No production key, callback
   safeguard or cached binary was rewritten.
4. A private, **unqualified** source candidate in R/12_candidate_not_qualified.patch
   preserves the original precision-specific extern callable but gives its
   compile-time representation a stable precision-specific name. The two
   native CPU interpreters reported the same distinct names for each
   supported precision (12_native_symbols_{1,2}.log). No inference, native
   GPU hit, or scientific equivalence is claimed for it. Not installed or
   included in the release.

## Same-key drift

Numerical comparisons use original native Core receipt seed/sample keys
and delivered Uplift mmCIFs, joined by atom identity (168 atoms/sample),
without alignment. Each new owner actually supplied **[0,17] and [0,18]**
to ModelRunner.run_model on the device. All selected 18/sample-0; equal
selection is not equivalence.

| Comparison / max per-atom displacement (Å) | 17/0 | 17/1 | 18/0 | 18/1 |
|---|---:|---:|---:|---:|
| First-round original vs A1 (historical A/A; cache/settings not identical) | 10.065 | 0.707 | 5.719 | 1.885 |
| A1 vs A2, same stock pathway and observed forward keys | 9.816 | 0.591 | 1.350 | 1.987 |
| Timed A2 vs B | 9.872 | 0.574 | 1.614 | 3.501 |
| B-prime vs B (both compiled; no model cache hit) | 0.711 | 0.073 | 0.709 | 2.567 |

A/A drift can exceed the first-round 6.643 Å. No tolerance change and no
attribution of drift to CCD. There was **no measured cached-model forward**;
added drift from a successful persistent read is unverified. Scores queried
from Structset, additional native pTM/ranking differences in R/09_AA.json,
10_AB.json and 10_prime_B.json.

## Reproduction, failures, and Gates

Re-run R/09_command (stock) or R/10_command (diagnostic B), **changing OUT
to a fresh directory and using a fresh copy of R/home/.cache/jax_cache**
per arm. Those are exact commands for `uplift run astrolabe` with the
checkout's canonical launcher and R/01_stock.json. The measured AF3-only
source delta is patches/vendor/alphafold3/af3-3.0.0-noise-schedule-print.patch;
not in the vendor installation registry. Apply with `patch --fuzz=0` to a
private LF-normalized copy of the **installed** diffusion_head.py, and bind
that file only. The checked stock installation is an editable 3.0.0, not
the vendored 3.0.1. Native stdio, cache path, model UUID, command, status,
catalog, Structset ingest/score receipts and timings are retained by prefix
02 (stock A1), 06 (B-prime), 09 (stock A2), 10 (B). R/07_evidence.py relates
each native PID to its original JAX log, profiling session and delivery.
Use the four source run IDs in those receipts; do not pool retries or runs.

First prime launch failed before claim/native exec: the initial private mount
did not expose a usable /dev/null. Evidence: 06_attempt.json,
06_prelaunch_status.json. After confirming terminal failure with no GPU
claim, a targeted technical retry bound the **original /dev**, retaining the
host PID namespace, physical NVIDIA device, /dev/shm and native GPU broker.
Do not use retry flags for fresh measurements. Actual charged controller walls:
126.96 + 1.63 + 132.68 + 118.13 + 121.75 = **501.15 s = 8.35 card-min**
(conservative; includes the prelaunch refusal). No open dispatch. Less than
99 s remains of the additional budget, below the shortest complete cold run
(118.13 s); no reverse pair or attempt to fill budget with a truncated run.

| Gate IDs | Status and evidence |
|---|---|
| A1, B1, B4, C4 (CCD), F1, G1 | PASS for explicit CCD policy. R/03_ccd_300.jsonl (host 3.0.0) and R/04_ccd_301.jsonl (actual 3.0.1 SIF, CPU only) used the production request_ccd loader. On 3.0.0, both settings read ALANINE → private overlay A → ALANINE → private overlay B → ALANINE; 44,689 entries throughout. On 3.0.1, default gave the same isolation with 52,302 entries; explicit 1 refused with the installed version. GPU A/B used the unset default. |
| C1, C3, G4 | PASS, one native owner per arm, two serialized forwards with explicit keys, same physical GPU and no-wait receipt. No multi-device/concurrent forward claim. |
| C4 (model executable reuse), C5 | FAIL. The write barrier was removed in the private diagnostic B only. A new real process missed; no whole-run improvement or numerical equivalence. |
| D2, D6, E1, E2, E3, E5, E7, E8 | PASS for measured settings, actual model-load cache field, profiling-only forward-key observation, per-attempt accounting, four-sample delivery and Structset records. |
| C7, G5 | N/A for new unknown work. Only proven pre-native terminal failure retried. Older unknown trajectories untouched. |
| F2, F3, F4, F5, F6, G3, G6 | PASS for isolated package handoff, scoped behavior record, CPU/native GPU split, concrete failure evidence and explicit negative performance conclusion. Ratchet: R/13_ratchet*.log. |
| A2–A6, B2, B3, B5, C2, C6, D1, D3–D5, D7, E4, E6, E9, G2 | N/A: no changed score definition, mutation/search, generic installer, public CLI, concurrent scheduling or backend replacement. |

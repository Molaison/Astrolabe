# Ordinary trajectory recovery acceptance

Goal: retain accepted candidate/stage boundaries, original budget/RNG and
external request fences without checkpointing Trial scratch state.

Owner: `Astrolabe-8pm.7.3`, `codex/arch-b2-recovery`, isolated worktree
`/tmp/astrolabe-b2/recovery`. Base commit: `a0e00a3`. This branch is active
and retained for the batch integrator. No push or integration into main is
performed by this worker.

The [consumer inventory](../../docs/architecture_convergence.md#trajectory-recovery-boundaries)
records every retained boundary and the removed `runtime_config` snapshot.
No `portable_native_state`, `native_scores`, prefetch transport or vendor
implementation is deleted. Their current consumers still need their records.
`Runtime` remains the attempt owner and `coordinator.drive` remains the control
loop.

## Environment and reproducible commands

Executed on f102 CPU with empty `CUDA_VISIBLE_DEVICES`, seed 17, four Trial
rounds plus root evaluation, and unchanged mutation budget 2 over a shared
Segment. Pool mode uses the existing real MCMC/XMix CPU daemon and Sequence
Evaluator. Ordinary mode uses the same scientific methods and accepts step 1.
Scores are measured sequence residue fractions; no predicted confidence or
folding quality is asserted.

The existing runtime is:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec \
  --bind /xcf26,/tmp \
  --env PYTHONPATH=/tmp/astrolabe-b2/recovery:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 \
  --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  verification/runtime_recovery/trajectory_replay.py run \
  /tmp/astrolabe-b2/recovery/.recovery-evidence/acceptance-v5 \
  --old-baseline /tmp/astrolabe-b2/recovery/.recovery-evidence/baseline/run/mutator_composition/001_run
```

Run this command from the assigned worktree. Choose a fresh output directory
for another execution. Every CLI child command is saved as `*-command.txt`,
stdout/stderr as `*.log`, and explicit daemon request events as
`*-requests.jsonl`. The command uses only the declared source, runtime and
configuration; no jobs are queued.

The helper cuts real durable writes with `os._exit(86)`, reopens through
`python -m astrolabe run`, and decodes the exact journal references through
their owning codecs. It compares actual Python/NumPy/Torch RNG words, accepted
candidate assignments, used/remaining rounds, scores, assessments and full
CSV rows. It neither runs unit tests nor compares file hashes. A deleted
result is simulated by moving its exact referenced blob aside; the helper
restores those original bytes after the diagnostic check.

## Observed results

The final command exited 0. Evidence root:
/tmp/astrolabe-b2/recovery/.recovery-evidence/acceptance-v5/.
The machine-readable findings are in receipt.json. Decoded accepted state is
in .recovery-evidence/final-state-summary.json. The original field inventory
is in .recovery-evidence/baseline/field-inventory.json.

| Case | Full / before cut / after resume | Observed result |
| --- | --- | --- |
| Pool | Evaluations 5 / 2 / 3; proposal requests 2 / 2 / 0 | Accepted step 0, score 0; 4/4 rounds; 5 CSV rows. Candidate, scores, actual RNG words and CSV equal. |
| Ordinary single proposals | Evaluations 5 / 2 / 3; proposal requests 8 / 2 / 6 | Accepted step 1, shared Segment WRHIK, score 1/13; 4/4 rounds; 5 CSV rows. All values equal. |
| Numeric initialization and stage switch | Evaluations 6 / 3 / 3; proposal requests 8 / 2 / 6 | Initializer samples AG on the shared numeric-length Segment. Accepted step 1, stage next, Segment WYGGA, score 2/13; 4/4 rounds; 6 CSV rows including reassessment. All values equal. |
| Original a0e00a3 baseline | Original and final uninterrupted pool | Same candidate, scores, budget, actual Python/NumPy/Torch RNG and complete 5-row CSV. |
| Completed Evaluator result before Trial commit | Cut 86; resume 0 | Same final state/RNG/CSV; committed step-1 result reused. |
| Missing completed result | Cut 86; resume 2 | Original attempt 825674ff539d9cb1bd47c4e0501ea02d66b8ae6b51106c9b963746f795cafb02 remains completed; journal unchanged; 0 new proposal requests and Evaluator calls; diagnostic names attempt, missing path and restore action. |
| Restored original result | Resume 0 after original bytes restored | Same final state/RNG/CSV as full pool. This restores evidence; it does not re-evaluate. |
| Issued without terminal evidence | Cut 86; resume 1 | One original unknown call; 0 new attempts, proposal requests and Evaluator calls. |
| Terminal recovery | Resume 0 | 0 new evaluations and proposal requests. |

Each recovery preserves initialization.json and emits no initializer span.
RNG comparisons cover actual Python and NumPy states, Torch CPU state and
stored seeds. The cuda_seed entry is a seed receipt, not evidence of GPU
computation or device-state restoration.

The public checkout wrapper also ran from /tmp/astrolabe-b2-recovery-entry,
outside the source tree. The command used the runtime prefix above, plus
PATH=/alphafold3_venv/bin:/usr/local/bin:/usr/bin:/bin,
ASTROLABE_PY=/alphafold3_venv/bin/python, ASTROLABE_RUNTIME_ACTIVE=1 and
ASTROLABE_MODEL_REQUEST_TRACE_PATH=/tmp/astrolabe-b2/recovery/.recovery-evidence/external-final-requests.jsonl,
each supplied with --env. The final Python executable in the prefix was
replaced with:

~~~bash
/tmp/astrolabe-b2/recovery/scripts/astrolabe run \
  --standalone /tmp/astrolabe-b2/recovery/verification/trial/composition.yaml --no-chdir -- \
  out_dir=/tmp/astrolabe-b2/recovery/.recovery-evidence/acceptance-v5/pool-full/mutator_composition/001_run \
  raw_model_results_dir=/tmp/astrolabe-b2/recovery/.recovery-evidence/acceptance-v5/pool-full-raw \
  ananas_path=null mutator.proposal_batch.mode=pool \
  ++recovery.mode=durable ++recovery.resume=true
~~~

It exited 0 with no new Evaluator or proposal request. Evidence:
.recovery-evidence/external-final.log. Wrapper --help and run --print-config
--dry-run also exited 0. Unsupported ++recovery.reevaluate_missing=true was
rejected at startup with exit 2. Logs are help.log, public-dry-run.log and
unsupported-reevaluation.log in .recovery-evidence/.

The final syntax and whitespace commands exited 0:

~~~bash
PYTHONPYCACHEPREFIX=/tmp/astrolabe-b2/recovery/.recovery-evidence/pycache \
  /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m py_compile \
  run.py astrolabe/design/runtime.py astrolabe/design/store.py \
  astrolabe/design/trajectory_recovery.py verification/runtime_recovery/trajectory_replay.py
git diff --check
~~~

The prescribed TSV awk format check also exited 0: 46 rows, seven columns and
unique IDs; evidence .recovery-evidence/checklist-format.log. The same compile
and whitespace checks are repeated on the final diff before commit. No
behavior test is repeated after the full CPU acceptance passes.

## Applicable acceptance gates

Pre-edit selection: A3/A6, B1/B5, C7, D6/D7, F1–F5 and G1–G6. D1/C6 apply to
the initializer startup repair exposed by real recovery. F6 records closure.
A2/A5 would apply to changing score codecs; those codecs were retained.

Evidence paths below are relative to the assigned worktree. R5 is the exact
final CPU command above and the public child commands saved under
.recovery-evidence/acceptance-v5/*-command.txt.

| Gate | Status | Command, actual consumer and evidence | Limit |
| --- | --- | --- | --- |
| A3 | PASS | R5 budgets, fixed/shared Segments, MCMC/XMix receipts; receipt.json and decoded states | Bounded CPU methods |
| A6 | PASS | R5 compare, AcceptedSuccessorPolicy, Runtime RNG/budget; receipt.json | No new policy |
| B1 | PASS | rg caller/field inventory, git worktree list, bd show Astrolabe-8pm.7.3; linked consumer inventory | No broad codec removal |
| B5 | PASS | Removed scratch-state writer/reader and obsolete defaults; R5 checkpoint fields omit runtime_config | Different-source journals reject rather than migrate |
| C6 | PASS | Invalid recovery field rejects at startup; existing preparation API restores initial boundary; startup/resume logs | No native asset/dependency change |
| C7 | PASS | R5 boundary/result cuts, missing original restore, unknown fence, terminal resume | CPU scope; prohibited unit/self-test suites not run |
| D1 | PASS | Public wrapper help, preview and final external-directory recovery logs | Existing flags |
| D6 | PASS | R5 full CSV equality, initializer receipt, original attempts, audit, saved config/provenance and journal | No new public schema/alias |
| D7 | PASS | Declared SIF/Python/dependency paths; public wrapper invoked outside source; external-final.log | Original durable directory is required for resume |
| F1 | PASS | DurableTrajectory, Runtime and coordinator.drive inventory and diff | No second control loop or request owner |
| F2 | PASS | Assigned branch, explicit diff paths, one local commit | Worktree active for integration; no push/merge |
| F3 | PASS | Compile, git diff --check, explicit staging; raw evidence retained | No vendor or other worktree edits |
| F4 | PASS | Mental model, consumer inventory, this record; relative links and anchor inspected | Historical native receipts remain historical |
| F5 | PASS | R5 exit 0; actual CSV/RNG/state consumers; compile and public wrapper | No unit/hash tests |
| F6 | PASS | Small migration and explicit missing-result rejection/native limits | General in-place re-evaluation remains unsupported |
| G1 | PASS | Implemented source changes and complete bounded CLI acceptance | Not architecture-wide completion |
| G2 | PASS | Ordinary/batch/initialization/stage/history/bank/prefetch/Score inventory; three real variants | Native/prefetch behavior not newly qualified |
| G3 | PASS | v1 initializer fault, v2 frozen-record error, v4 missing-blob type failure; R5 passes affected consumers | Technical failures retained, not new observations |
| G4 | N/A | Local f102 CPU only | No subagent, GPU, remote or scheduler dispatch |
| G5 | PASS | R5 issued→unknown and missing-result preservation, zero new attempts/requests | No reconciliation or automatic retry |
| G6 | PASS | Actual bounded counts/values and explicit unsupported boundaries | No quality, convergence or performance claim |
| A1/A2/A4/A5/A7, B2–B4/B6, C1–C5, D2–D5, E1–E7 | N/A | No affected identity/Core change, optional module, new public config, scheduling, model output or analysis claim | Real consumers retained |

## Failures retained

`.recovery-evidence/acceptance-v1/pool-resume.log` reproduced a baseline
integration fault. Ordinary recovery re-entered `apply_initializer`, whose
existing completed receipt correctly rejects replay. The fix adds one initial
candidate/initializer-result/RNG boundary and reuses
`prepare_pipeline_state(apply_initialization=False)` on resume. It preserves
the original initializer receipt. The four-line change in `run.py` delegates
preparation to this recovery owner.

`.recovery-evidence/acceptance-v2/pool-resume.log` records an implementation
error assigning to frozen `PreparedPipelineState`. The final implementation
uses `dataclasses.replace`. No existing run is retried across changed source
identity; each validation revision has a separate directory.

`.recovery-evidence/acceptance-v3` passed the full pool/cut/resume comparison.
The ordinary fixture then failed because its command omitted the documented
`recovery.owner=trajectory`; the final helper supplies that owner. This is a
validation-command correction, not a new recovery route.

`.recovery-evidence/acceptance-v4` passed all three state/RNG/CSV comparisons,
the pre-change baseline comparison, terminal recovery and completed-result
reuse. Its deleted-result check rejected continuation but exposed the wrong
exception assumption in the new diagnostic: `DataStore._load_bytes` raised
`KeyError`, not `FileNotFoundError`. The final store raises the specific
`BlobUnavailable(KeyError)`, and the recovery owner handles that type without
mistaking unknown codecs or malformed records for missing results.

## Boundaries

In-place missing-result Evaluator re-evaluation is unsupported. Recovery rejects
with the original boundary and missing path, preserving the old attempt. Restore
the original evidence to resume it. A separate evaluation must use a separate
output directory and record its source boundary as provenance; it is a new
run rather than an identical recovered result. Unknown issued requests remain
fenced.

This batch does not qualify native model/GPU execution, remote reconciliation,
ProteinMPNN, RFD4, native Predockers, live poses, numerical equivalence of
folding backends, or arbitrary cross-version journal migration. Portable-native
and configured-refinement entry points are not changed. Their historical codec
readers remain because real callers use them.

`release_cpu.py --suite execution` and
`verify_runtime_recovery.py --self-test` invoke prohibited unit/hash checks.
They were not run. Acceptance uses real bounded CPU workflows instead.
The local cursor-team-kit `/deslop` skill was not installed; the owned diff
was reviewed directly for dead code, duplicate state and unrelated edits.

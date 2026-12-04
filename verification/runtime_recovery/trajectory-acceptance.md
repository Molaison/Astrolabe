# Ordinary trajectory recovery replay

Goal: resume accepted candidate/stage boundaries with the original input, seed
and scientific budget. Explicitly authorized deterministic Evaluator
re-evaluation creates one linked new attempt. Issued or unknown work stays fenced.

Owner: `Astrolabe-8pm.7.3`, `codex/arch-b2-recovery`. The assigned worktree stays
active for integration. This helper does not merge, push, queue work or use a GPU.
The [boundary inventory](../../docs/architecture_convergence.md#trajectory-recovery-boundaries)
describes the retained state and its consumers.

## Recovery policy

The public entry is `astrolabe run`. Use the original task and scientific
overrides, set `recovery.mode=durable`, `recovery.resume=true`, and point
`out_dir` at the existing concrete run directory. For ordinary single
proposals, also set `recovery.owner=trajectory`.

`recovery.reevaluate_missing` is a task recovery authorization consumed by
`DurableTrajectory`, validated before component construction and excluded
from scientific identity. Its default is `false`. It is a boolean without
units. `true` permits one replacement computation for a missing completed
Evaluator result; it does not permit new search samples or unknown-call
resends. The effective default is saved in a new run's configuration.

To authorize the replacement during resume, append this Hydra override:

```bash
++recovery.reevaluate_missing=true
```

The selected Evaluator must declare `EvaluatorContract.deterministic_recovery`.
SequenceEvaluator opts in because it publishes the supplied assembly names
without a model, mutable backend state, external calls or RNG consumption.
Other backends, including native model backends and Dummy, reject this
policy before dispatch. A backend must prove reproducible outputs, terminal
RNG and absence of external side effects before declaring this capability.

`Runtime` retains the original attempt and creates at most one deterministically
addressed recovery attempt. Both attempts retain the same request, input
manifest, component, RNG before-state and scientific boundary. The new attempt
records `recovery.original_attempt`, `original_status`, `policy`, `missing`,
`result_source=explicit_reevaluation` and `budget_charge=0`. The extra computation
is recorded without adding a scientific sample or consuming a Trial round.
Its terminal RNG must match the original terminal RNG. A missing checkpoint,
input or original RNG is not permission to re-evaluate.

The new result envelope and public `execution.json` identify explicit
re-evaluation. `execution_audit.json` publishes its provenance and a distinct
`::reevaluation-of-<original-attempt>::` invocation ID. The original attempt's
result pointer is unchanged. The new response does not restore missing original
bytes. An issued/unknown recovery attempt stays fenced. A lost recovery result
does not authorize a second retry.

## Run the bounded CPU acceptance

Run the existing helper in an environment with the declared Astrolabe CPU
dependencies. Choose an unused output directory outside versioned files.
For the registered f102 environment, run from the assigned worktree:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec \
  --bind /xcf26,/tmp \
  --env PYTHONPATH=/tmp/astrolabe-b2/recovery:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 \
  --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  verification/runtime_recovery/trajectory_replay.py run /tmp/recovery-acceptance
```

`--old-baseline RUN` optionally compares the uninterrupted result with a pinned
prior run. The helper uses the real CLI, MCMC/XMix daemon and SequenceEvaluator.
The input is `verification/trial/composition.yaml`, seed 17, four Trial rounds
plus the root evaluation, mutation budget 2 and the original shared Segment.

The helper interrupts actual durable writes with `os._exit(86)` and checks
accepted boundaries, completed results, missing results, terminal resume and
issued/unknown fences. It compares candidate assignments, actual Python/NumPy/
Torch RNG words, rounds, scores, assessments and complete CSV rows. Ordinary
single proposals and a numeric initializer with a stage switch also run.

For missing completed results, it moves the exact referenced blob aside.
The default-policy check must reject with the explicit opt-in action and leave
the journal unchanged. The explicit-policy check must finish with one linked
new attempt, original records intact, equal input/seed/budget and baseline CSV,
and distinct public result provenance. Negative checks cover unsupported Dummy
and AlphaFold3 policies, original unknown calls, interrupted recovery attempts
and a missing recovery result. The helper restores moved blobs in `finally`.

The output directory contains exact `*-command.txt` commands, `*.log` output,
request traces, decoded boundary snapshots and `receipt.json`. These are run
evidence and remain uncommitted. The helper does not run unit or hash tests.

## Verification scope

Applicable checklist rows are A1/A2/A6, B1/B3/B4, C6/C7, D1/D2/D6/D7,
E1/E5, F1-F6 and G1-G6. Record actual statuses and commands with the uncommitted
run receipt. Other rows are N/A for this change.

This CPU replay does not qualify native model/GPU numerical equivalence,
remote reconciliation, native Predockers, ProteinMPNN, RFD4, live poses,
prefetch/lookahead re-evaluation or arbitrary cross-version migration. The
existing portable-native and configured-refinement recovery policies remain
unchanged. `release_cpu.py --suite execution` and
`verify_runtime_recovery.py --self-test` include prohibited unit/hash checks
and are not substitutes for this real CLI replay.

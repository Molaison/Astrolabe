# Explicit repeat workers per GPU

Goal: allow multiple repeat child processes on one GPU only by explicit opt-in,
while preserving the default one-child-per-GPU behavior.

Bead Astrolabe-8pm.7.4. Branch codex/arch-b2-gpu. Assigned worktree
/tmp/astrolabe-b2/gpu. Pinned base a0e00a3c846a24788e8abdf24616b87a5c652467.
No other worktree, vendor source, checkpoint, job or remote branch was changed.

## Ownership and public control

The existing RepeatRun planner owns repeat index, seed and output intent.
runtime/repeat_workers.py partitions that fixed plan into GPURepeatWorker
records. It preserves repeat-to-GPU round-robin assignment and divides only
each GPU's assigned repeats among its child processes. Every child has a
distinct worker identity and PID, explicit physical-UUID CUDA visibility, and
its original repeat indices and seeds. Existing run-directory allocation and
raw-output namespaces continue to own output uniqueness.

The CLI flag --workers-per-gpu N writes repeat_plan.workers_per_gpu into the
composed dispatch config. The child removes only this consumed resource field
before the scientific run owner saves its config. Other repeat-plan fields
remain unchanged. An otherwise empty plan is removed so ordinary single-run
recovery does not mistake this process policy for a second repeat scheduler.

| Parameter declaration | Contract |
| --- | --- |
| Consumer | GPU repeat planner and process dispatcher |
| Meaning | Maximum child processes per selected physical GPU |
| Units | Processes per GPU |
| Direction | A larger value permits more workers, capped by assigned repeats |
| Valid range | Positive integers; bool, float, string, null, zero and negatives fail |
| Default and owner | 1 when absent; repeat dispatcher owns this resource policy |
| Acceptance | Public previews, saved configs, CPU artifacts and broker leases below |

Sharing requires an adaptive/resident_serial resource policy or an inherited
single-GPU broker. The parent owns one ResourceBroker per GPU and all siblings
inherit that GPU's socket. No admission implementation was added:
runtime/admission.py remains the sole VRAM, resource-lease and process-epoch
owner. Worker count does not increase VRAM, max_concurrency, compute
certification or scientific budgets. Unknown byte requirements remain
exclusive. Explicit no-wait rejects an unfit request before compute.

The implementation reuses the existing signal handler and process-group
termination. It drains child processes before closing parent-owned brokers.
An ordinary worker failure is reported while its siblings finish their own
assigned work. The first signal retains the existing graceful current-repeat
boundary. A second signal forces cleanup of every sibling process group.

Before implementation, git branches/worktrees, bead, repeat planner, CLI,
resource_session, ResourceBroker and presets were inspected. Independent
brokers in every child would conflict on the GPU UUID lock and cannot account
for sibling reservations. The selected design reuses one broker per GPU
without adding a search loop, seed generator or budget owner.

## Executed commands and artifacts

All evidence is retained under /tmp/astrolabe-b2/gpu/output_gpu_acceptance.
The evidence drivers invoke real CLI subprocesses and resource RPCs. No unit
tests or hash tests were written or run. No SLURM jobs, GPU queues or model
inference were submitted.

Host f102.hn.org. Preview/host-admission interpreter:
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python, Python 3.11.10.
CPU trajectories reuse the existing image
/xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif,
/alphafold3_venv/bin/python, Python 3.11.14, Torch 2.7.1, NumPy 1.26.4,
Hydra 1.3.2 and OmegaConf 2.3.0, with the existing startup dependencies.
The native runtime launcher uses runtime.json in the evidence directory,
host_pid_namespace and the host GPU-lock mount. The GPU broker uses live
nvidia-smi telemetry. CPU sequence evaluation does not execute CUDA.

Run these commands from the assigned worktree. Each JSON receipt contains the
exact expanded child commands, input identities and observed outputs.

~~~bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/cli_previews.py
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/cpu_runs.py
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/durable_run.py
PYTHONPATH=/tmp/astrolabe-b2/gpu /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/baseline_durable.py
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/inspect_final.py
PYTHONPATH=/tmp/astrolabe-b2/gpu /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/baseline_runs.py
PYTHONPATH=/tmp/astrolabe-b2/gpu /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/run_runtime_probe.py
PYTHONPATH=/tmp/astrolabe-b2/gpu ASTROLABE_GPU_ADMISSION_WAIT=no-wait /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python output_gpu_acceptance/admission_capacity.py
PATH=/xcf26/zpzeng/miniconda/envs/alphafold3/bin:$PATH ./scripts/astrolabe run --help
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m py_compile astrolabe/cli.py astrolabe/runtime/repeat_workers.py
git diff --check
~~~

The final source also ran the canonical entry with two real CPU workers:

~~~bash
PATH=/xcf26/zpzeng/miniconda/envs/alphafold3/bin:$PATH \
ASTROLABE_RUNTIME_CONFIG=/tmp/astrolabe-b2/gpu/output_gpu_acceptance/runtime.json \
ASTROLABE_GPU_ADMISSION_WAIT=no-wait \
./scripts/astrolabe run -t profiling_cpu_example --gpus 0 --workers-per-gpu 2 \
  --repeats 2 --seed 17 \
  '+execution={mode: adaptive,devices: allocated,vram_bytes: 1073741824,ram_bytes: 4294967296,observe_resident_ram: false}' \
  out_dir=/tmp/astrolabe-b2/gpu/output_gpu_acceptance/cpu-final-two steps=3 profiling.enabled=false
~~~

| Evidence file | Result |
| --- | --- |
| cli-results.json | PASS. 21 public compositions/negative cases and four config/plan comparisons. Default, explicit 1, explicit 2, YAML policy and one-repeat previews. Invalid zero/negative/type cases exit 2. No-GPU, legacy sharing and duplicate shared seeds also rejected. |
| cpu-results.json | Three CPU runs exit 0. Default: six repeats on two processes/two explicit GPU UUIDs. Shared: the same six repeats on four processes/two UUIDs. Single repeat: one process despite a cap of three. Seeds 17–22 and 17 respectively. Every trajectory has three CSV rows and completed provenance. All worker PIDs exit. |
| baseline-results.json | PASS. A pinned-base source archive runs the same six default repeats. All sequence, score, acceptance, stage and budget rows equal the current default run. Original seed 19 in a fresh process matches the new shared worker's seed 19 and differs from original seed 19 after another repeat. |
| scheduler-lifecycle-results.json | PASS. A deliberate per-repeat output-file conflict makes one child fail and the batch exit 1; the sibling completes. Two SIGTERM signals during two running CPU trajectories yield exit 143. Both cases leave no child PID. |
| final-entry-results.json, final-entry-cpu.log | PASS. Final source, canonical entry, two distinct PIDs on GPU 0, two completed repeats at seeds 17/18. Consumed policy is absent from child configs. Full CSV rows match the corresponding pinned-base seeds; no worker PID remains. |
| durable-results.json, baseline-durable-results.json | Fresh durable CPU run exits 0 and saves no repeat_plan. Terminal resume exits 1 with ContractConflict after passing repeat validation; the pinned base reproduces the same exit and error. Original CSV rows remain unchanged. The diagnostic baseline comparison passes; terminal-resume qualification remains blocked by this existing behavior. |
| admission-results.json, admission-events.jsonl | PASS. Live GPU-0 telemetry reports 25,296,896,000 free bytes. A 1 GiB configured budget with unchanged compute cap 1 permits two distinct child owners to reserve 384 MiB each. A third 384 MiB request, an oversized 2 GiB request and an unknown-size request are rejected without waiting. Positive owner exit frees its reservation; a new owner can reserve that capacity. Final active/reserved counts are zero. No CUDA allocations or kernels occur. |
| entry-help.log, entry-preview.yaml, entry-preview.log | PASS. The checkout's canonical scripts/astrolabe entry exposes the flag and executes the same shared-worker preview. |
| external-cwd.yaml, external-cwd.log | PASS. A public preview runs with cwd /tmp using the declared source PYTHONPATH and interpreter. |
| syntax.log, py-compile.log, diff-check.log | PASS, exit 0. Compile syntax and whitespace checks. |

The CPU driver deliberately retains a FAIL for cross-partition numerical
equality. Four of six seeds match exactly; seeds 19 and 20 have different MCMC
sequences, and seed 20 also has a different composition score. The pinned base
reproduces the fresh-versus-reused-process difference for seed 19. This existing
behavior is not changed here. Default behavior is verified against the base;
exact trajectories across different worker assignments are not claimed.

Earlier diagnostic failures are retained. The first direct SIF command was
rejected for a missing host GPU-lock mount in cpu-shared.log. The native runtime
profile fixes that invocation, as cpu-shared-v2.log records. A first signal
alone did not finish a deliberately long current repeat within 30 seconds;
lifecycle-first-signal-timeout.log and scheduler-cancel-first-signal.log retain
it. The subsequent force signal cleaned those workers. An incorrectly quoted
Hydra output template was rejected before children launched;
scheduler-failure-invalid-override.log retains that command error. The corrected
real output-conflict run is the accepted failure receipt above.
The first durable invocation omitted owner=trajectory and reached the unsupported
portable-native SequenceEvaluator profile; durable-unsupported-native-profile.log
retains it. The corrected trajectory owner completed a real durable CPU run.

## Gate status for this change

These statuses cover the observed CPU dispatcher and live admission boundaries.
They do not certify GPU model concurrency or scientific equivalence between
worker partitions.

| ID | Status | Actual evidence |
| --- | --- | --- |
| B1 | PASS | Pre-edit branch/worktree/bead and owner inventory; pinned base above |
| B3 | PASS | Existing repeat planner, run lifecycle and ResourceBroker remain the only owners |
| B4 | PASS | Public rejection of shared legacy execution and incompatible device policy before children |
| C2 | PASS | Bounded process count, CPU artifacts, sibling failure and force-cancel cleanup |
| C3 | PASS | UUID masks, shared broker, live telemetry, positive byte leases, rejection and owner-exit release |
| C6 | PASS | Invalid public values and unsupported sharing fail before dispatch; broker startup failure retained |
| D1 | PASS | scripts/astrolabe help and public shared-worker preview use the canonical CLI |
| D2 | PASS | Seven-item declaration, absent/default-1 comparison, composed policy and consumed child config |
| D3 | PASS | Two-device CPU dispatcher run, unique PIDs, repeat/seed/output/provenance mapping |
| D6 | PASS | Six completed provenance/config/CSV artifacts per comparison arm; naming unchanged |
| D7 | PASS | /tmp public preview with only declared interpreter/source path |
| E1 | PASS | Fixed sequence input, seeds 17–22, six repeats and steps=3 for base/default/shared |
| E5 | PASS | Numerical difference retained and reproduced on base; no speed/equivalence claim |
| E8 | PASS | CPU provenance, expanded commands and pinned source archive identity |
| F1 | PASS | Astrolabe-8pm.7.4; single repeat/resource owners and unchanged scientific lineage |
| F2 | PASS | Assigned branch active for integration; no merge, push or foreign-worktree edit |
| F3 | PASS | Only owned source/docs staged; evidence and runtime artifacts excluded |
| F4 | PASS | Flag/config names, mental model and usage agree with executable previews |
| F5 | PASS | Real public CLI, CPU artifacts and socket admissions; failures retained |
| F6 | PASS | Requested process policy delivered; remaining qualification boundaries below |
| G1 | PASS | Implemented dispatcher and executed public entry points |
| G2 | PASS | Default/multi-GPU, uneven assignment, one-repeat, inherited-owner and signal/failure consumers inspected |
| G3 | PASS | Container/override failures diagnosed; existing numerical behavior checked against base |
| G4 | PASS | Immediate f102 CPU and live telemetry only; no queued work or subagents |
| G5 | PASS | Canceled/failed PIDs reaped; lease owner exit observed; no unknown replay |
| G6 | PASS | Scoped results, commands, preserved failures and unverified boundaries reported |

A1–A6, B2, B5, C1, C4–C5, C7, D4–D5, E2–E4, E6–E7 and E9 are N/A.
No model/input/Score/search contract, backend type, cache, checkpoint recovery,
installation procedure, interactive interface or structure catalog changed.

GPU model loading, simultaneous CUDA kernels, native-backend memory estimates,
OOM under real inference, numerical equivalence across arbitrary model/process
partitions, cluster execution and performance remain unverified. A live capacity
lease is not proof of actual GPU model work. The inherited-broker branch was
inspected but not separately run with a native model. The new policy is
committed only on the assigned branch for integration.
The saved-config terminal-resume ContractConflict also occurs at the pinned base
and is outside this repeat resource-policy change.

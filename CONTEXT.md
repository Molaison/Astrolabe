# Project Context

Updated: 2026-12-12

## Goal And Success Criteria

Astrolabe provides a single CLI for configured molecular design workflows.
Architecture and scientific acceptance are defined in
[the repository mental model](docs/repository_mental_model.md) and
[the engineering acceptance rules](docs/development/11_engineering_acceptance_rules.md).

## Strategy And Rationale

Reuse the registered components, shared execution owners and installation entry.
Installation prepares dependencies and assets; it does not establish successful
model inference or numerical equivalence between runtimes.

Ordinary views show task choices and actionable results, not model internals.
Keep full configuration in explicit exports and run records. Use the
[read-only Explorer](docs/getting_started.md#inspect-existing-runs) for local
history and the [acceptance ledger](docs/architecture_convergence.md#run-explorer-20261212)
for the limits of the CPU, host-timing and browser evidence.
The [standalone device report](docs/architecture_convergence.md#device-observation-20261212)
distinguishes sampled device utilization from job activity. Reopening completed
work is not evidence that interrupted work resumed.

The supervised AF3 SIF at frozen source `286ac178` passed build, clean imports
and the installed native CPU workflow. Its original dual-seed GPU canary failed
no-wait memory admission after one completed infer phase; structures and scores
remain unaccepted. The [acceptance ledger](docs/architecture_convergence.md#af3-sif-04_rebuild-supervised-acceptance-2026-12-07)
records its image identity, linked startup repairs and resource boundary.

The newer `7bf9fa4d` SIF also passed build, clean imports and installed native
CPU acceptance. Its one GPU0, 20 GiB no-wait canary was refused at model-load
admission while GPU0 had external occupancy: no AF3 inference request was
issued, all four planned samples remain unverified, and no structures/scores
were delivered. The [new SIF acceptance record](docs/architecture_convergence.md#af3-sif-7bf9fa4d-final-gpu0-acceptance-2026-12-07)
retains its image hash, actual command, failure/telemetry and next dependency.
The reviewed SIF implementation from `codex/sif-clean-v2@234e98ed` is merged
into local `main`; task `Astrolabe-5nt` remains blocked on GPU acceptance.
The source branch is retained as merged. The existing SIF was built from
`7bf9fa4d`; this integration does not rebuild it with the later validator fix.

The later **cached deployment** qualification exercised this 7bf9fa4d SIF in
two new prefixes on f102 GPU1, four native structures per prefix. This does
not reclassify the earlier GPU0 attempts or any historical unknown. The
[installation receipt](verification/installation/01_qualified_setup.md)
separates the image route, public dependency cache and remaining license gates.

## Key Decisions And Reasons

The complete setup must **never download the full AF3 sequence databases**.
Their absence is not an installation failure. This decision concerns installation;
it does not silently change the inputs or MSA protocol of an existing task.
The three GPU throughput targets are native AF3, ESMFold2.1 Full and OpenDDE v2.
Both comparable delivered outputs and measured end-to-end throughput are required
for a speedup claim; model substitution and stage-only timings do not qualify.

The combined `protein,alphafold3` installation supports an explicit native runtime
for sites without usable container privileges. The existing host environment
installer owns resumable dependency preparation; the standard launcher owns
direct Python dispatch and environment settings.

## Default output and checkpoint retention

Astrolabe-4o9.12 defines normal as the default retention policy. Its contract keeps the
effective configuration and input/component identities, per-attempt statuses,
scores and decisions, the final selection, and one content-addressed copy of
each delivered structure under structures/by-sha256. New framework checkpoints
use packed SQLite. Configured refinement does not create .framework in normal
mode; its shared score-evidence store is compacted to advertised score roots
on success. Request handles remain inspectable independently of checkpoints.
Normal mode omits per-step proposal and measurement input copies, duplicate
structures, legacy score projections, and unrequested full PAE or contact
matrices. resume retains the recovery frontier. durable retains full
.framework history. ASTROLABE_RETENTION_MODE overrides the default mode.
Existing historical run artifacts are never automatically deleted or migrated.
RetentionPolicy and PersistenceLayout own the policy and output paths. The
implementation ledger records which run owners apply each policy and compaction
step.

## Lasting Findings And Discontinued Approaches

The public `protein` profile means AF2, LigandMPNN and its ProDy dependency.
AF3 must be selected additionally and requires authorized parameters. A native
Blackwell runtime needs newer CUDA/JAX dependencies than the older container lock.

## Project Constraints And Assumptions

Keep scientific inputs, seeds, budgets and model identity explicit. Runtime setup
and import validation do not authorize or replace inference acceptance.

## Task Tracker And Evidence Locations

[Astrolabe-wdg](docs/architecture_convergence.md#p23-runtime-20261212) covers
the remaining review cases 08–19: compaction, daemon lifecycle and receipts,
mixed score scopes, repeat output paths, offline setup and launcher previews.

[Astrolabe-73z](docs/architecture_convergence.md#p1-runtime-20261212) records
the CPU regressions for packed checkpoint recovery, daemon drain and process
groups, sample availability, checkout activation and explicit repeat seeds.
The checks do not qualify model inference or cross-node recovery.

The P0 Cluster C/D fixture migration and retired verification-script cleanup
are complete on `codex/p0-cd`, based on `732b02ca`, for parent integration. The
[acceptance record](docs/architecture_convergence.md#p0-cluster-cd-test-migration-and-retired-verification-scripts-2026-12-08)
records the combined 60-test pass, unchanged-ceiling architecture ratchet and
two real CPU script-entry controls. No production code or GPU qualification
changed; the branch is retained without merge or push.

AF3 SIF acceptance remains owned by `Astrolabe-5nt`. The
[final local GPU capacity check](docs/architecture_convergence.md#af3-sif-final-gpu-capacity-check-2026-12-07)
links the frozen candidate, four-sample contract and durable evidence. The
[local main integration record](docs/architecture_convergence.md#af3-sif-local-main-integration-2026-12-07)
separates the merged code/build/import/CPU scope from the still-blocked GPU
workflow. `Astrolabe-4o9.5` also remains blocked; its prior internal unknown
attempts are not cleared by this merge.

Implementation evidence and open boundaries are maintained in
[the implementation ledger](docs/architecture_convergence.md). Installation
usage is in [getting started](docs/getting_started.md#install-without-containers).
Each native installation records its effective environment and outcome in
`ROOT/assets/native-install.json`; host-specific usage is recorded separately in
the operator's existing environment-paths record.

# Project Context

Updated: 2026-12-07

## Goal And Success Criteria

Astrolabe provides a single CLI for configured molecular design workflows.
Architecture and scientific acceptance are defined in
[the repository mental model](docs/repository_mental_model.md) and
[the engineering acceptance rules](docs/development/11_engineering_acceptance_rules.md).

## Strategy And Rationale

Reuse the registered components, shared execution owners and installation entry.
Installation prepares dependencies and assets; it does not establish successful
model inference or numerical equivalence between runtimes.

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
Existing task `Astrolabe-5nt` and branch `codex/sif-clean-v2` remain open.

## Key Decisions And Reasons

The combined `protein,alphafold3` installation supports an explicit native runtime
for sites without usable container privileges. The existing host environment
installer owns resumable dependency preparation; the standard launcher owns
direct Python dispatch and environment settings.

## Lasting Findings And Discontinued Approaches

The public `protein` profile means AF2, LigandMPNN and its ProDy dependency.
AF3 must be selected additionally and requires authorized parameters. A native
Blackwell runtime needs newer CUDA/JAX dependencies than the older container lock.

## Project Constraints And Assumptions

Keep scientific inputs, seeds, budgets and model identity explicit. Runtime setup
and import validation do not authorize or replace inference acceptance.

## Task Tracker And Evidence Locations

Implementation evidence and open boundaries are maintained in
[the implementation ledger](docs/architecture_convergence.md). Installation
usage is in [getting started](docs/getting_started.md#install-without-containers).
Each native installation records its effective environment and outcome in
`ROOT/assets/native-install.json`; host-specific usage is recorded separately in
the operator's existing environment-paths record.

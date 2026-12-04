# Execution plan CLI acceptance

Goal: describe the selected Astrolabe execution from effective configuration,
without model execution or changes to scientific defaults.

Task: Astrolabe-8pm.9.1. Assigned worktree: /tmp/astrolabe-b2/dryrun.
Branch: codex/arch-b2-dryrun. Base: a0e00a3. This worker does not merge or push.

## Ownership and representation

The plan is an immutable tuple of PlanFact(source, text). The CLI renders the
same facts on stdout for --explain and stderr for --dry-run or
--print-config --explain. YAML remains on stdout in configuration previews.

StageManager owns stage parsing, inheritance and weights. StagePlanView selects
which parsed stage to inspect without activating Loss, resolving a mutation
budget against an absent candidate or changing the process runtime store.
Component merging and repeat planning retain their existing owners. Generic
beam uses configured_refinement._search_settings. Protein and RNA adapters
expose their existing budget and selection settings, sharing the extracted
values with their execution consumers. The RNA adapter reports its native
component selection and objective, which are separate from trajectory stages.

Laziness Protocol determined the choice to reuse those owners instead of adding
a planner budget or selection policy. Prove It Works determined the use of
public CLI outputs and real CPU receipts rather than syntax alone. The
cursor-team-kit deslop and control-cli skills were not present in the available
skill/plugin paths; this adds no extra approval or acceptance gate.

## Reproducible public CLI evidence

Evidence directory: /tmp/astrolabe-b2/dryrun-evidence. All commands use immediate
f102 CPU resources. The existing interpreter is
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python, Python 3.11.10.
The checkout CLI is /tmp/astrolabe-b2/dryrun/scripts/astrolabe, selected with
ASTROLABE_PY. CUDA_VISIBLE_DEVICES is empty for the scripted previews.
No model weights, GPU allocation, SLURM submission, unit tests or hash tests
are used by these acceptance checks.

Run the public CLI acceptance driver from any directory:

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B /tmp/astrolabe-b2/dryrun-evidence/accept_cli.py
```

The driver launches the canonical checkout CLI from the repository-external
evidence directory. commands.json retains each exact argument vector, cwd,
environment, expected/actual exit code and stdout/stderr path.
accept-cli-final.log records PASS for 19 public CLI invocations. This is CLI artifact inspection,
not a unit-test suite. Inputs are the retained YAML files in that directory.

The beam input uses seed 37, two ordered Mutators protein_design/ProteinMPNN
and local_edit/MCMC, ProteinMPNN batch_size 2 and number_of_batches 3,
af3_scoring/alphafold3 with five samples and two recycles, width 3, four
proposals per parent, 19 evaluations, proposal cap 23, batch size 6, four
workers, in_flight 2 and max_generations 7. Its objective expression is
0.7 * confidence + 0.3 * fraction. The driver checks all these facts, ranking
and stop rules in the actual output and parses stdout as YAML.

The sequential preview uses seed 17, steps 3, MCMC, sequence evaluator and
the sequence_residue_fraction objective. Other previews cover dummy, stage
inheritance, entropy-ranked pool, CLI repeat/seed overrides, protein Pareto
selection and RNA mean-pLDDT selection. Identical beam explanations are
compared directly for stable text. Empty/missing/unknown search, unavailable
Feynman-Kac/MCTS and missing/unknown components must exit 2 without plan stdout.

## CPU execution is partial because the existing child environment lacks torch

Additional CPU execution used the original sequential.yaml, seed 17 and steps 3:

```bash
ASTROLABE_PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python ./scripts/astrolabe run --standalone /tmp/astrolabe-b2/dryrun-evidence/sequential.yaml
PYTHONPATH=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 ASTROLABE_PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python ./scripts/astrolabe run --standalone /tmp/astrolabe-b2/dryrun-evidence/sequential.yaml
```

The first command exits 2 before execution because jsonschema is unavailable.
The second reuses the registered dependency directory. It completes sequence
initialization and initial sequence evaluation, then exits 1 when the MCMC
child reports ModuleNotFoundError for torch. The initial fraction is 0.1,
two A/G residues among the 20 input residues. This is one initial evaluation,
not a completed three-step trajectory.

Public receipts are in
/tmp/astrolabe-b2/dryrun-evidence/cpu-output/sequential_plan/001_run, including
config.yaml, initialization.json, execution.json, execution_audit.json and
provenance.json. Provenance records state=failed and OutcomeUnknown.
cpu-run.stderr and cpu-run-deps.stderr retain both failures. The unknown
attempt f201343f9245a90264da6d1bd6c05bacbffcb1ea72bde96e28230bf0fc5c00d7
was not retried or relabelled.

Final source checks use the retained driver:

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B /tmp/astrolabe-b2/dryrun-evidence/inspect_source.py
git diff --check
```

Both commands exit 0. final-checks.log records in-memory AST/compile checks of
all four Python files, local links in all four documents, diff whitespace and
the assigned branch. A final protein preview after the optional AF3 call-budget
description change exits 0; its streams are protein-final.stdout/stderr.

## Gate disposition

| IDs | Status | Evidence and boundary |
|---|---|---|
| B1 | PASS | git branch/worktree inventory, Beads record and owner/source inspection before editing; assigned branch retained. |
| B3, F1 | PASS | No search loop, RNG owner or independent budget/selection policy added; shared settings consumed by preview and existing adapters. |
| B4, C6 | PASS | Actual invalid/missing/unsupported config previews exit 2 with actionable diagnostics and no fabricated plan. |
| D1, D2 | PASS | Canonical CLI help and --explain/--dry-run/--print-config combinations; flag meaning/default/consumer documented in developer guide. |
| D6 | PASS | Stable source-labelled plan text, independently parsed YAML and actual planned repeat seeds/output bases; scientific output format unchanged. |
| D7 | PASS | CLI invoked outside repository with explicit input/environment paths, no task-created output directory for pure previews. |
| F2, F3 | PASS | Assigned worktree/branch retained for integration; only owned source/docs staged; no push, foreign edits or vendor/protenix changes. |
| F4 | PASS | Developer guide, mental model and ledger describe the implemented stream/exit contract. |
| F5, G1, G2 | PASS | Public beam/sequential/dummy/pool/stage/native-variant previews, direct output assertions, AST/compile checks and diff checks; logs retained. |
| F6, G6 | PASS | Requested plan behavior delivered; native model/GPU/full-trajectory boundaries remain explicit. |
| G3, G5 | PASS | CPU dependency failures retained and diagnosed; unknown native attempt not replayed. |
| G4 | PASS | Immediate local CPU only; no queued work or delegation. |
| Additional complete CPU trajectory | BLOCKED | Existing MCMC child Python lacks torch after initialization and initial evaluation; outside this feature's write scope. |

A1-A6, B2/B5, C1-C5/C7, D3-D5 and E1-E9 are N/A to this presentation-only
change. Existing scientific control, native component contracts, installation,
GPU/recovery/performance and structure delivery are not modified or claimed
verified. The adapter edits only expose the same resolved values to preview
and execution. Real AF3/MPNN/RNA prediction, numerical equivalence, cluster
scheduling, full CPU trajectory completion and performance remain unverified.

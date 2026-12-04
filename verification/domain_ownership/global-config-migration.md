# Global-config domain ownership migration: CPU evidence

## Scope and provenance

- Work item: `Astrolabe-8pm.9.2`; branch: `codex/arch-b3-global`.
- Baseline: `02eb62ae5d36ae9cffe06499863332f3fc4b5a12`. The working tree had inherited dirty changes; they were retained. Final run provenance records 114 tracked dirty entries (untracked files are excluded), so that count includes this migration's tracked edits.
- Question: the registry must not own scientific state as a renamed flat blob; typed conditions must be projected to adapters or stopped before dispatch; the old runtime structure-start owner must be retired; PTM aliases, ligand aliases and custom CCD remain distinct.
- This record documents targeted CLI/CPU/API checks, not unit tests or hash tests. No GPU/SLURM run was authorized or performed.

The checked runtime was host `f102.hn.org`, Apptainer `/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer`, image `/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif`, interpreter `/alphafold3_venv/bin/python` (CPython 3.11.14). Commands below ran from `/workspace`, bind-mounted from `/tmp/astrolabe-b3/global`, with `/tmp` bind-mounted for run artifacts. Prefix: `apptainer exec --cleanenv --bind /tmp/astrolabe-b3/global:/workspace --bind /tmp:/tmp --pwd /workspace /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /alphafold3_venv/bin/python`.

## Executed checks

| ID | Status | Command / input | Result and scope |
|---|---|---|---|
| CLI help | PASS | Container prefix above + `-m astrolabe.cli --help`; repeat with `run --help` | Both returned 0. This checks the checkout's Python-module CLI argument wiring, not scientific execution. The container does not install a standalone `astrolabe` console script. The host script `/xcf26/zpzeng/.local/bin/astrolabe --help` returned 1 (`ModuleNotFoundError: No module named 'astrolabe'`); with `PYTHONPATH=$PWD`, it returned 1 because host `/usr/bin/python3.11` lacks `omegaconf`. |
| AST / owner / condition / alias smoke | PASS | Container prefix above + `/alphafold3_venv/bin/python /tmp/astrolabe-b3-global-direct-smoke.py` | Parsed 491 checkout Python files; confirmed `RuntimeState.owners` rejects mutation, a ligand-only alias is rejected as a PTM, required unsupported `FocusSites` reject before dispatch, and optional unsupported focus yields a skipped receipt. Script is a targeted smoke harness outside the repository; not a unit suite. |
| Run dry plan | PASS | `python -m astrolabe.cli run --standalone verification/domain_identity/case.yaml --no-chdir --dry-run --overrides 'out_dir=/tmp/astrolabe-b3-domain-identity seed=37'` | Returned 0; existing standalone configuration resolved to the plan. |
| Core condition boundary | PASS | Production `SequenceEvaluator.evaluate_core(EvaluationRequest(...))` with a required `FocusSites` condition and one protein residue | Returned `CoreProjectionRejected` before dispatch. Repeated with `required=False`: returned an explicit `skipped` receipt (`feature=focus`) and a valid score state. Direct API smoke, not a mocked adapter or unit suite. |
| Real CPU CLI | PASS | `python -m astrolabe.cli run --standalone verification/domain_identity/case.yaml --no-chdir --overrides 'out_dir=/tmp/astrolabe-b3-domain-identity-retry3 seed=37'` | Returned 0 using the production `SequenceEvaluator`; seed 37, two requested steps, input sequences A=`ADK`, B=`ADKGG`, C=`ACGU`, D=`ACGT`. The first attempt returned `UnsupportedLegacyState` because the legacy bridge did not yet map `protomers` and `segments` to `DesignState`; that evidence was retained under `/tmp/astrolabe-b3-domain-identity/`. After adding those explicit bridge mappings, the final verification retry completed under `/tmp/astrolabe-b3-domain-identity-retry3/`. |

## Run inspection and limits

The final retry wrote and was inspected at `provenance.json`, `execution_audit.json`, `initialization.json`, `execution.json`, `config.yaml`, and `logs/info.log`. Initialization reports run ID `c5a9db6ebc8c4e8bb67872e17ffc384d`, seed 37, completed status, sequences A=`ADK`, B=`ADKGG`, C=`ACGU`, D=`ACGT`. Provenance reports no error, the intended branch/baseline, dirty working tree, and 114 tracked dirty entries. Initial evaluation accepted at revision 0; step 1 rejected while retaining revision 0. Both assessments refer to the sequence evaluator; alanine fraction is 0.333 for both, and substitutions selected count is 0. This is identity/pipeline evidence only: it does not establish optimization, convergence, mutation efficacy, numerical model equivalence, or concurrent-run safety.

The production configuration does not resolve the unused Protenix `weight_path`, so a resolved-config SHA is unavailable. Provenance retains the raw `config.yaml` SHA-256 `859fb437f8db5af480662d3a1449d155ab73332b0f314dc6cebb5ec2f9d5ad05`; `config.yaml` is also retained with the run output. This check does not claim model-backend execution. The failed initial CLI attempt and subsequent identical verification retries are technical attempts at the same sample, not new observations.

## Selected acceptance-gate ledger

Statuses are bounded to the specific evidence above; they do not imply all adapters or deployment environments were qualified.

| Gate | Status | Evidence / boundary |
|---|---|---|
| A1 | PASS | `SequenceEvaluator.evaluate_core` required-condition rejection and optional skip receipt through the public Core API; does not cover every adapter. |
| B1 | PASS | Reviewed the existing bead, current branch and worktree inventory; continued the inherited owner migration without adding a competing state path. |
| B4 | PASS | Same required/optional production API probe; one CPU evaluator, no native model invocation. |
| B5 | PASS | Audited compatibility callers and the explicit `protomers`/`segments` mapping to `DesignState`; no runtime `structure_start` owner remains. Legacy config translation remains an explicit compatibility boundary. |
| C6 | BLOCKED | The real run exposed and preserved an initialization-time `UnsupportedLegacyState`, then passed after repair. A distinct malformed-config/missing-asset probe with model-load count and cleanup evidence was not run. |
| D1 | BLOCKED | Checkout module CLI help and run passed; standalone console-script verification is blocked by missing host dependencies and missing container script, as detailed above. |
| F1 | PASS | Bead ID, checkout baseline/branch, source owner, run identity and evidence path recorded here; no second implementation owner introduced. |
| F3 | PASS | `git diff --check` returned 0; inherited dirty files retained. Final status/diff review preceded the single commit. |
| F4 | PASS | Updated `AGENTS.md`, repository mental model and convergence ledger; command examples and relative links checked against the checkout. |
| F5 | PASS | AST parse, CLI help/dry-run, direct required/optional Core API checks, alias namespace check and completed CPU CLI run; no unit/hash test suite run. |
| F6 | PASS | Limitations and pending backend/concurrency boundaries are explicit in this record and the architecture ledger. |
| G1 | PASS | Completed CPU CLI run and direct production Core API calls, with artifacts retained under `/tmp/astrolabe-b3-domain-identity-retry3/domain_identity/001_run`. |
| G2 | PASS | AST audit of all direct `global_config` module accesses in `astrolabe/`: only registered owner names and registry lifecycle functions remain; retired `structure_start` appears only in migration/error/compatibility text and non-owner scientific identifiers. |
| G3 | PASS | First-run failure retained; identified missing legacy-state mappings, added explicit owner mapping, and reran the identical seed/input/step workload successfully. |
| G6 | PASS | Final delivery distinguishes CPU/control-flow evidence from native model, GPU, scientific-convergence and console-install evidence. |

## Relevant source-level evidence

- `core/global_config.py` maintains a fixed typed registry and read-only registry view; its run identity is read-only. `RuntimeContext` retains its originating registry across reset.
- Run state is held by domain owners, including `DesignState`; initializer references, input conditions and nonstandard-residue definitions remain in their owning modules. The compatibility bridge explicitly maps only supported legacy fields to those owners.
- `CoreInput` conditions are projected before dispatch; unsupported required conditions reject, optional unsupported conditions emit receipts, and projected folds do not retain unsupported conditions.
- The runtime `structure_start` owner is retired; structure references belong to the initializer/reference path. PTM aliases, ligand aliases, and custom CCD are separate owner fields; a ligand-only alias is rejected when parsed as a protein PTM.
- No claim is made here that every native backend supports every condition. Adapter-specific unsupported conditions must reject before dispatch or provide explicit optional-condition receipts.

## Proposal-time mutation-budget correction (2026-12-05)

The prior implementation of `current_mutation_count()` read `stage_manager`,
`mutation_num`, `mutable_protomers`, and `protomers` as flattened attributes.
`core.global_config` now exposes only registered owner names, so those lookups
fell through to defaults and resolved the configured budget as zero. The fix
builds/uses a `RuntimeContext`, reads the stage manager from
`context.components`, the current eligible graph from `context.design_state`,
and stores the resolved value in `context.current_run_state`. This reuses the
existing budget owner; it adds no proposal loop or policy.

The actual caller is `Mutator.n_mutations()` →
`current_mutation_count(runtime=global_config)`. The completed public CLI run
below exercised that proposal path with the existing `domain_identity` input,
seed 37, sequence evaluator, MCMC mutator, and `stages.default.mutation_num: 1`:

```bash
apptainer exec --cleanenv \
  --bind /tmp/astrolabe-b3/global:/workspace --bind /tmp:/tmp --pwd /workspace \
  --env CUDA_VISIBLE_DEVICES=,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python -m astrolabe.cli run \
  --standalone verification/domain_identity/case.yaml --no-chdir \
  --overrides 'out_dir=/tmp/astrolabe-8pm92-fix-cpu seed=37'
```

It returned 0 on f102 CPU (Apptainer image above; CPython 3.11.14). The public
receipt `/tmp/astrolabe-8pm92-fix-cpu/domain_identity/001_run/mutation_proposals/000001/00.json`
records `budget: 1` and one queued edit, shared segment `A_1`, position 1,
`A`→`K`; the resulting shared edit appears in both A and B sequences.
`execution.json` reports `state: completed`, one advance, and a completed
`native_proposal`. The sequence evaluator then scored the proposal and the
existing decision logic rejected it; this verifies budget lookup and proposal
execution, not mutation efficacy or acceptance. The input PDB is
`verification/domain_identity/input.pdb`. The run's `provenance.json` records
the branch, source commit, seed, input identity, CPU visibility and output path.

The `--proposal-only` variant was also invoked with this same config and returned
2 at its documented precondition because this mode requires the
`generated_structure` evaluator. It did not reach proposal generation and is not
counted as proposal evidence. `git diff --check` and an `ast.parse` syntax check
of `astrolabe/mutation_budget.py` passed. No pytest/unit test was run; the
unrequested untracked test file is not part of the commit. Native model, GPU,
convergence, concurrency, and broader mutation-contract coverage remain outside
this check.

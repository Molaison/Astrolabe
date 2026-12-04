# Selector consumers and parent-state reuse

2026-12-04, f102 immediate CPU. Tasks: `Astrolabe-8pm.5.3` and
`Astrolabe-8pm.5.4`; implementation delivered for integration, Beads left open.
Baseline: `7aa2924192a18a76989d3236ff8a58b5e37ae24a`.
Worktree: `/tmp/astrolabe-six/selector`, branch `codex/arch-six-selector`.

The [consumer and registration tables](../../docs/development/09_selector.md#selector-consumers)
identify the actual Mutator, Loss, score-summary, Beam proposal-validation,
sibling-supply and recovery readers. Public `chain` still means a design
protomer position. No new collection type, identity option, proposal field,
receipt version or `design/types.py` change was introduced.

Removed: the retired `selector.selector_terms` entries and their empty top-level
`selector` wrappers from base, ligand example and all 13 expanded fixtures;
the old registry expression-environment builder
and its two unused enumerators; duplicate registration `name`; unused native
Pose/path-only declarations; the unread expression string in Mutator score
contexts and its construction argument. Remaining score-context keys are
`mutator`, `positions`, `before`, all read by existing consumers. Config still
retains the actual selector expression.

Retained: all 31 registered callable leaves; 29 existing `parent_bound=true`
declarations and the two conservative false declarations (`pair_score`,
`pore_bottleneck`); both live readers of that declaration. Registration now
rejects non-boolean declarations rather than treating a string as true.
This is a registration/consumer audit, not new qualification of every backend.

## Environment and commands

Preflight and config inspection used the existing host interpreter
`/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python` (Python 3.11).
Execution used the existing Apptainer runtime below: Python 3.11.14,
NumPy 1.26.4, Gemmi 0.7.4, Torch 2.7.1+cu126 with CUDA hidden and CPU selected.
No installation, GPU allocation, Slurm job or native prediction was requested.
Logs/inputs/output directories are under
`/tmp/astrolabe-six/selector/.codex-tasks/selector-consumers/` (ignored artifacts).

Equivalent replay spelling of the executed public commands:

```bash
cd /tmp/astrolabe-six/selector
ROOT=$PWD
EVIDENCE=$ROOT/.codex-tasks/selector-consumers
CASE=$ROOT/tests/fixtures/daily_task_config/valid_protein.yaml
HOST_PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
CPU=(/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec
  --cleanenv --no-home --bind "$ROOT:$ROOT"
  --env "PYTHONPATH=$ROOT:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106"
  --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1
  --env CUDA_VISIBLE_DEVICES= --env JAX_PLATFORMS=cpu
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif
  /alphafold3_venv/bin/python -B)

"$HOST_PY" -B -m astrolabe run --standalone "$CASE" --no-chdir --print-config --dry-run
"${CPU[@]}" verification/selector/replay.py
"${CPU[@]}" -m astrolabe run --standalone "$CASE" --overlay "$EVIDENCE/chain.yaml" \
  --no-chdir -- "out_dir=$EVIDENCE/trajectory" \
  "raw_model_results_dir=$EVIDENCE/trajectory-raw" ananas_path=null
"${CPU[@]}" -m astrolabe run --standalone "$CASE" \
  --overlay "$EVIDENCE/durable-segment-batch.yaml" --no-chdir -- \
  "out_dir=$EVIDENCE/verified-batch" "raw_model_results_dir=$EVIDENCE/verified-batch-raw" ananas_path=null
"${CPU[@]}" -m astrolabe run --standalone "$CASE" \
  --overlay "$EVIDENCE/resume-segment-batch.yaml" --no-chdir -- \
  "out_dir=$EVIDENCE/verified-batch/daily_task_control/001_run" \
  "raw_model_results_dir=$EVIDENCE/verified-batch-raw" ananas_path=null

for case in stale unknown unused-spec complex; do
  "$HOST_PY" -B -m astrolabe run --standalone "$CASE" \
    --overlay "$EVIDENCE/$case.yaml" --no-chdir --dry-run -- "out_dir=$EVIDENCE/rejected-$case"
done
git diff --check
```

`chain.yaml` requests identity `chain` and expression
`positions("2-3", protomer="A") and not positions(3)`. The segment-batch overlay
changes identity to `segment`, sets `steps: 4`, `mutator.proposal_batch.count: 3`,
and `recovery: {owner: trajectory, mode: durable, resume: false}`.
The resume overlay changes only `resume` to true. The accepted-parent control
changes only `use_metropolis_acceptance` to true relative to this batch config.
All use seed 17, the existing 20-residue Sequence/MCMC fixture and one-edit
stage budget; the fixture's explicitly constant objective is not a predicted score.

The clean-directory preflight also ran Apptainer with `--pwd /tmp`, absolute
case/overlay paths, `--print-config --dry-run` and explicit output/raw paths.
The metadata integration replay used a real `SequenceEvaluator.evaluate()`
on `Input(A:ACDE, seed=17)` and `Protomer`/`SegmentManager`, then called
`prepare_exclude_sites()` with spec `{identity: chain, expression: positions(2)}`
and score-context recording, followed by `mutator_selector_score_delta_details()`.
No mock evaluator or fabricated confidence values were supplied.

## Observed behavior

| Entry / check | Result | Artifact under the evidence directory |
| --- | --- | --- |
| Public config, including clean `/tmp` working directory | Exit 0; effective config contains the requested expression/identity and no `selector_terms`; no output/raw directory created | `dry-run.log`, `final-clean-dry-run.log`, `preflight-no-output.log` |
| Config family inventory | Base and ligand example have no top-level `selector`; all 13 expanded fixtures lack it; the ligand example still calls registered `ligand_unsat()` | `config-inventory.log` |
| Original `e518aca` checks: stale namespace, unknown namespace field, unknown spec metadata, complex Mutator identity | All four public dry runs exited 2 with the relevant configuration path; none created run output. The top-level namespace rejection is superseded by the correction below | `negative-exits.tsv`, `{stale,unknown,unused-spec,complex}.log` |
| Public `select()` replay | Intersection on AB.A2/AC.A2: complex empty; chain both physical A2 copies; segment additionally AB.B1. Reversed input gives the same memberships. Ligand map/no-map cases also printed | `identity-replay.log` |
| Real chain selector → MCMC → decision | Two CSV rows (root + proposal); only A2 changes, C→A; proposal rejected under the existing objective/acceptance settings | `trajectory.log`, `trajectory/daily_task_control/001_run/{config.yaml,scores.csv}` |
| Segment selector → sibling supply → Trial | Four CSV rows; all three attempts rejected. One supply, draw indices 0/1/2, parent revision 0 throughout; every realized edit is A2. Three draw positions contain two distinct candidates and one duplicate | `verified-batch.log`, `verified-batch/daily_task_control/001_run/proposal_steps/`, `observed-public-results.log` |
| Accepted-parent control | Four accepted rows; supplies at steps 1/2/3 use parent revisions 0/1/2 and draw 0. Step 3 is a no-edit draw; it is not an independent changed sequence | `accepted-batch.log`, `accepted-batch/daily_task_control/001_run/proposal_steps/`, `observed-public-results.log` |
| Final-code durable run and cold terminal resume | Both exit 0; resume emits no Evaluator spans; original scores retain exactly four rows | `verified-batch.log`, `verified-batch-resume.log`, `observed-public-results.log` |
| Actual Mutator score-context producer and reader | A2 is recorded as zero-based `positions.A=[1]`; excluded positions `[0,2,3]`; context has exactly the three live keys, no expression string; downstream details reader succeeds | `verified-context.log` |
| Live `parent_bound` consumers | Actual MCMC owner: constants/positions/sequence give no supply blocker and pass selector portability; pore/pair-score expressions produce `MCMC.position_selector` blocker and fail portability. Native leaf backends are not executed in this check | `parent-consumers.log` |
| Final registration shape | 31 leaves, 29 true declarations; seven retained metadata fields; removed helpers absent; native file leaves retain their explicit backend requirements without old Pose/path flags | `final-registry.log` |

## Acceptance ledger

This table records the original consumer audit. The independent-review correction
and its applicable acceptance evidence follow below; the original rejection of
arbitrary top-level `selector` fields is not a retained contract.

| ID | Status | Command / entry and observation | Evidence / limit |
| --- | --- | --- | --- |
| A3 | PASS | Public Sequence/MCMC chain and segment trajectories; realized positions and one-edit budget checked from CSV and proposal records | `observed-public-results.log`; no new native Mutator qualification |
| B1 | PASS | Callable inventory plus Mutator/Loss/score/Beam/Trial/recovery caller audit | Consumer tables; `parent-consumers.log`, `final-registry.log` |
| B5 | PASS | Obsolete config namespace, expression-environment API and unread metadata retired; stale config rejected | Config negative logs and scoped diff |
| C6 | PASS | Four public negative dry runs exit 2 before creating run outputs | `negative-exits.tsv`, `preflight-no-output.log` |
| D2 | PASS | Public effective config and saved run config agree on explicit selector; base/example/13 expanded configs no longer declare aliases | `final-clean-dry-run.log`, `config-inventory.log`, saved `config.yaml` |
| D6 | PASS | Only unread internal context payload removed; existing readers, score CSV and same-code durable round trip remain usable | `verified-context.log`, `verified-batch-resume.log`; no new envelope/version fields |
| D7 | PASS | Public dry run from container `/tmp`, with explicit paths and selected CPU runtime | `final-clean-dry-run.log`; native model execution not covered |
| F1 | PASS | One occurrence-aware `select()` path; no parallel namespace or new collection abstraction | Scoped code and consumer table |
| F2 | PASS | Work remains on the assigned active branch/worktree, ready for integration | `codex/arch-six-selector`; no merge or push |
| F3 | PASS | `git diff --check`; only owned code/config/docs/fixtures staged; raw artifacts ignored | Final git status/diff; no vendor or `design/types.py` change |
| F4 | PASS | Consumer/parent-bound tables, handoff, mental model, ledger and config fixtures updated together | Linked docs and 13 fixture diffs |
| F5 | PASS | Actual public CLI trajectories and source API integration above; CSV and draw contents inspected | Listed artifacts; no unit tests or hash comparisons |
| F6 | PASS | Entire declared callable/config family audited; tasks explicitly left open for integration | 31-entry inventory and source/consumer table |
| G1 | PASS | Implemented changes and real selector-to-Mutator execution, not only a plan | Public run outputs above |
| G2 | PASS | Base, example, both expanded-fixture families, native/legacy declarations and both parent-bound readers covered | Config inventory and scoped diff |
| G3 | PASS | Before editing, public dry run accepted and printed the ignored namespace; after editing the stale-key control rejects it. Unread metadata traced from producer through every reader | Baseline CLI output in session; retained negative logs and consumer table |
| G6 | PASS | Executed inputs, environment, failures and unverified boundaries recorded here | This record and artifacts |
| A5 / A6 / C7 | N/A | No numerical reduction, search acceptance/retention policy, sibling-supply algorithm or recovery algorithm changed | Existing reuse/invalidation and terminal-resume paths were exercised, not newly generalized |
| GPU/model/scientific qualification and E7 | N/A | Sequence control produces no predicted structures or scientific confidence data | No scientific result or structure bundle delivered |

The acceptance TSV's existing seven-column/unique-ID check also passed (46 rows;
`gate-tsv.log`). This is a format check, not a unit test or scientific validation.

## Failed exploratory attempts and boundaries

- The host interpreter lacked Torch/Gemmi; execution used the existing recorded CPU container instead of installing a substitute stack.
- Multiple `--overlay` options selected only the last file; overlay also takes precedence over dotlist values on this baseline. Saved configs exposed this. Final batch and resume use one explicit overlay each; CLI precedence was not changed. Earlier logs/runs are retained, not counted as batch/resume acceptance.
- A resume attempted after source edits correctly failed with `ContractConflict`; `segment-batch-resume-final.log` retains it. The final-code `verified-batch`/resume pair passed without edits between them.
- The first inline metadata replay reached the real producer/reader but its print step failed on NumPy `int64`; `verified-context-output-error.log` is retained. Repeating with a scalar JSON serializer produced `verified-context.log`; application code was unchanged.
- The ligand example still emits its pre-existing Hydra `_self_` warning; this change does not alter that example's composition order.
- Cold **terminal** resume is covered; interrupted/in-flight native recovery is not. Loss axis/native geometry/PyRosetta/HOLE algorithms and GPU backends were source-audited where relevant but not newly run. Existing parent-bound declarations are retained promises, not numerical backend reproducibility claims.
- No unit tests, hash tests, subagents, pushes, main integration or Beads closure were performed.

## Independent-review regression: interpolation sources (2026-12-04)

Baseline `e518aca` rejected any top-level `selector` key, including a valid
OmegaConf interpolation source. The correction belongs solely to
`startup_validation.py::validate_startup_config`: reject the presence of the
retired `selector.selector_terms` path, including an empty mapping, while leaving
other top-level `selector` values available to actual consumers. No registry,
`parent_bound` declaration, sibling-supply or recovery code changed.

Both checked-in overlays use the existing 20-residue Sequence/MCMC fixture,
seed 17, two steps, one repeat and the unchanged one-edit stage budget.
[`startup-interpolation.yaml`](startup-interpolation.yaml) supplies
`selector.expression: 'positions("2-3", protomer="A") and not positions(3)'` and
the active `MCMC.position_selector` has `identity: chain` and
`expression: ${selector.expression}`.
[`startup-retired-terms.yaml`](startup-retired-terms.yaml) differs only by adding
`selector.selector_terms: {}`. The active Mutator's merged selector is resolved
and parsed by `selected_selector_backends()` during startup; this is a real
consumer configuration, not an unused string in an otherwise empty config.

Actual environment: f102.hn.org, existing host interpreter
`/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python` (Python 3.11).
The public module entry selects this worktree without changing the installed
launcher. No container, model, GPU, queue or subagent is used for these dry runs.
Raw logs are retained under
`/tmp/astrolabe-six/selector/.codex-tasks/selector-regression/`, outside the commit.
Exact command form, executed before and after the code change:

```bash
cd /tmp/astrolabe-six/selector
TASK_PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
TASK_EVIDENCE="$PWD/.codex-tasks/selector-regression"
# Before the correction TASK_PHASE=baseline; afterwards TASK_PHASE=fixed.
TASK_PHASE=fixed
"$TASK_PY" -B -m astrolabe run \
  --standalone tests/fixtures/daily_task_config/valid_protein.yaml \
  --overlay verification/selector/startup-interpolation.yaml \
  --no-chdir --print-config --dry-run -- \
  "out_dir=$TASK_EVIDENCE/$TASK_PHASE-valid-out" \
  "raw_model_results_dir=$TASK_EVIDENCE/$TASK_PHASE-valid-raw" \
  > "$TASK_EVIDENCE/$TASK_PHASE-valid.log" 2>&1
"$TASK_PY" -B -m astrolabe run \
  --standalone tests/fixtures/daily_task_config/valid_protein.yaml \
  --overlay verification/selector/startup-retired-terms.yaml \
  --no-chdir --print-config --dry-run -- \
  "out_dir=$TASK_EVIDENCE/$TASK_PHASE-retired-out" \
  "raw_model_results_dir=$TASK_EVIDENCE/$TASK_PHASE-retired-raw" \
  > "$TASK_EVIDENCE/$TASK_PHASE-retired.log" 2>&1
git diff --check
```

| Input | Baseline `e518aca` | Corrected behavior | Evidence under the regression directory |
| --- | --- | --- | --- |
| Active MCMC interpolates top-level `selector.expression` | Exit 2, blanket `selector: obsolete namespace` error | Exit 0; printed config retains both the expression and the active Mutator interpolation | `baseline-valid.log`, `fixed-valid.log`, `exit-codes.tsv` |
| Same input plus `selector.selector_terms: {}` | Exit 2 | Exit 2, `selector.selector_terms: obsolete namespace` | `baseline-retired.log`, `fixed-retired.log`, `exit-codes.tsv` |
| Output paths for all four invocations | No run/output directory created | No run/output directory created | `no-output.log` |

The rejected command reaches startup validation from `cli.py::_cmd_run` and
fails there; `_run_from_config` is reached only after the dry-run branch returns.
The successful control returns the composed config. These observations establish
configuration acceptance/rejection before model initialization, not model
execution or a newly qualified MCMC trajectory.

The same-class source search covered `astrolabe`, `config`, `scripts`, `docs`,
`verification` and `tests`, excluding vendor code. Searches for `selector_terms`,
obsolete-namespace messages, top-level `selector` claims and mapping
membership/get/pop/index uses found one blanket source rejection, now narrowed.
Both affected implementation-ledger paragraphs and the Selector consumer document
now distinguish the retired path from interpolation sources. Consumer-local Loss
selectors and Mutator expression/identity validation remain in their owners.

| Applicable ID | Status | Command / entry and observed result | Evidence / boundary |
| --- | --- | --- | --- |
| B1 / F1 | PASS | `git log`, `git worktree list`, `bd show Astrolabe-8pm.5.3`, `bd show Astrolabe-8pm.5.4`, scoped `rg` and source inspection; reuse the existing startup validator and active Mutator consumer | Existing owner and original open Beads records; no new execution path |
| B5 / C6 / D1 / D2 | PASS | Both public `run --print-config --dry-run` commands above; valid interpolation exits 0, retired path exits 2 before model initialization | Checked-in overlays, `fixed-valid.log`, `fixed-retired.log`, `no-output.log`; no new CLI/default |
| F2 / F3 | PASS | `git status --short --branch`, scoped `git diff`, `git diff --check`; retain the assigned branch/worktree and stage only the six correction files | `codex/arch-six-selector`; ignored raw logs, no main integration or push |
| F4 | PASS | Consumer documentation and both implementation-ledger paragraphs match the public CLI result | `09_selector.md`, `architecture_convergence.md`, both overlays and this record |
| F5 / G1 / G3 | PASS | Reproduced the valid input's exit 2 at `e518aca`; identical public command exits 0 after the correction, while the retired-path control remains exit 2 | All four before/after logs and `exit-codes.tsv`; no unit tests or hash checks |
| F6 / G2 | PASS | Scoped `rg` audit of retired-path messages and top-level selector mapping access; the sole blanket rejection and corresponding documentation corrected | Source diff and updated consumer/ledger paragraphs; `parent_bound` unchanged |
| G6 | PASS | Commands, exact inputs, environment, outcomes and qualification boundary recorded here | This correction establishes public startup behavior only |
| A1–A6 / B2–B4 / C1–C5 / C7 / D3–D7 / E1–E9 / G4–G5 | N/A | No component/proposal/scoring/search algorithm, backend capability, runtime, installation, output schema, scientific result or uncertain work changes | No native-model/GPU, numerical-equivalence, performance or production qualification claimed |

The broader original consumer review and its recorded limits remain as documented
above. This correction does not rerun its native or trajectory evidence. Beads
remain open; no subagents, unit tests, hash checks, vendor edits or push occurred.

## Independent re-review: effective selector mapping (2026-12-04)

Baseline `79118c859a01c9e12c1383708e5278d3587df471` passed the two direct-mapping
controls above but missed `selector_terms` when the entire top-level `selector`
was an interpolation. The original reviewer evidence is retained in
`/tmp/astrolabe-selector-rereview.FH6VSMJX/commands.txt` and
`raw-vs-effective.txt`. The latter shows the raw string `${selector_source}`
and the effective mapping containing `selector_terms: {}`. Before editing,
the exact aliased-retired public command below again exited 0; its printed
config is retained as `baseline-aliased-retired.log`.

The only implementation change is in
`startup_validation.py::validate_startup_config`. It uses
`OmegaConf.select(cfg, "selector", throw_on_resolution_failure=False)` for an
OmegaConf config and retains ordinary mapping access for plain mappings.
Selection dereferences that one node; it does not resolve its mapping leaves
or the rest of the config. Membership is checked through `selector.keys()`:
unlike `DictConfig` value membership, the key view does not resolve a value or
hide a present key whose value is `???`. An unavailable selector reference is
left to its actual consumer, preserving the existing selected-component boundary.
Only a mapping with the retired key receives this namespace error.

Environment: f102.hn.org, existing
`/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python`, Python 3.11.10;
public module entry imports the assigned worktree. Inputs remain the checked-in
Sequence/MCMC fixture (20 residues, seed 17, two steps, one repeat, one-edit
budget), the two unchanged overlays, and the reviewer's exact dotlist values.
The scope is startup validation; no trajectory or model is executed.
New raw logs and exit-code receipts are retained under
`/tmp/astrolabe-six/selector/.codex-tasks/selector-effective-node/` (ignored).
The reviewer's input and output path arguments are unchanged; redirections
below store the new logs separately without overwriting reviewer evidence.

All four commands were executed from `/tmp/astrolabe-six/selector`:

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B -m astrolabe run --standalone tests/fixtures/daily_task_config/valid_protein.yaml --overlay verification/selector/startup-interpolation.yaml --no-chdir --print-config --dry-run -- out_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/valid-out raw_model_results_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/valid-raw > .codex-tasks/selector-effective-node/valid.log 2>&1

/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B -m astrolabe run --standalone tests/fixtures/daily_task_config/valid_protein.yaml --overlay verification/selector/startup-retired-terms.yaml --no-chdir --print-config --dry-run -- out_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/retired-out raw_model_results_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/retired-raw > .codex-tasks/selector-effective-node/retired.log 2>&1

/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B -m astrolabe run --standalone tests/fixtures/daily_task_config/valid_protein.yaml --no-chdir --print-config --dry-run -- 'selector=${selector_source}' 'selector_source.expression=positions(2)' 'mutator.mutator_terms.MCMC.position_selector.identity=chain' 'mutator.mutator_terms.MCMC.position_selector.expression=${selector.expression}' out_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/aliased-valid-out raw_model_results_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/aliased-valid-raw > .codex-tasks/selector-effective-node/aliased-valid.log 2>&1

/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B -m astrolabe run --standalone tests/fixtures/daily_task_config/valid_protein.yaml --no-chdir --print-config --dry-run -- 'selector=${selector_source}' 'selector_source.expression=positions(2)' 'mutator.mutator_terms.MCMC.position_selector.identity=chain' 'mutator.mutator_terms.MCMC.position_selector.expression=${selector.expression}' 'selector_source.selector_terms={}' out_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/aliased-retired-out raw_model_results_dir=/tmp/astrolabe-selector-rereview.FH6VSMJX/aliased-retired-raw > .codex-tasks/selector-effective-node/aliased-retired.log 2>&1
```

| Public input | Baseline `79118c8` / reviewer | Fixed result | New evidence |
| --- | --- | --- | --- |
| Direct `selector.expression`, active MCMC reference | Exit 0 | Exit 0; both configured expressions retained | `valid.log`, `valid.exit.tsv` |
| Direct `selector.selector_terms: {}` | Exit 2 | Exit 2; `selector.selector_terms: obsolete namespace` | `retired.log`, `retired.exit.tsv` |
| `selector=${selector_source}`, valid expression and active MCMC reference | Exit 0 | Exit 0; mapping interpolation and active expression retained | `aliased-valid.log`, `aliased-valid.exit.tsv` |
| Same interpolation plus `selector_source.selector_terms={}` | Exit 0 (defect); reproduced before editing | Exit 2; same retired-path diagnostic as the direct case | `baseline-aliased-retired.log`, `aliased-retired.log`, `aliased-retired.exit.tsv` |

The two negative commands fail in `cli.py::_cmd_run` during startup validation,
before the dry-run return and `_run_from_config` model initialization path.
None of the eight requested output/raw paths was created. Success prints the
config with unresolved backend asset references retained.

The following additional public dry-run checks the explicit requirement to
preserve missing values and unrelated references, including unused values in
the effective selector mapping itself. It exited 0 and printed `pending: ???`,
`deferred: ${not_provided}`, `required: ???`, and
`deferred: ${also_not_provided}` unchanged; neither output path was created.

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -B -m astrolabe run --standalone tests/fixtures/daily_task_config/valid_protein.yaml --no-chdir --print-config --dry-run -- 'selector=${selector_source}' 'selector_source.expression=positions(2)' 'selector_source.pending=???' 'selector_source.deferred=${not_provided}' 'unrelated.required=???' 'unrelated.deferred=${also_not_provided}' 'mutator.mutator_terms.MCMC.position_selector.identity=chain' 'mutator.mutator_terms.MCMC.position_selector.expression=${selector.expression}' out_dir=/tmp/astrolabe-six/selector/.codex-tasks/selector-effective-node/missing-out raw_model_results_dir=/tmp/astrolabe-six/selector/.codex-tasks/selector-effective-node/missing-raw > .codex-tasks/selector-effective-node/missing-values.log 2>&1
git diff --check
```

| Applicable ID | Status | Executed command / entry and result | Evidence / limit |
| --- | --- | --- | --- |
| B1 / F1 | PASS | `git log -6 --oneline`, `git branch -a`, `git worktree list`, both original `bd show` records and scoped `rg` inspection reuse the sole startup owner | No new registry, preset, execution path or task; Beads stay open |
| B5 / C6 / D1 / D2 | PASS | Four exact public CLI dry-runs above exit 0 / 2 / 0 / 2; the retired key produces the existing actionable startup diagnostic | Logs and individual exit receipts; rejection occurs before model initialization |
| F2 / F3 | PASS | Assigned branch/worktree retained; `git status --short`, scoped `git diff`, `git diff --check` | Only startup code and three documentation/evidence files; raw logs ignored, no integration or push |
| F4 | PASS | Selector contract and implementation ledger describe effective-node selection and match the actual printed configs/diagnostics | `09_selector.md`, `architecture_convergence.md`, unchanged direct overlays and this record |
| F5 / G1 / G3 | PASS | Reproduced aliased-retired exit 0 before editing; exact replay exits 2 after fixing; both positive controls still pass | Baseline/fixed logs plus all four public dry-runs; no unit tests or hash checks |
| F6 / G2 | PASS | Scoped `rg` over startup validation, Selector, Mutator, Loss and config found the sole top-level retired-key check; inspected OmegaConf node selection and key-view behavior | Both literal and interpolated mappings use one guard; registry, consumers and `parent_bound` untouched |
| G6 | PASS | Inputs, exact commands, environment, results and retained missing values documented | `missing-values.log`, exit receipts, no-output check and this record |
| A1–A6 / B2–B4 / C1–C5 / C7 / D3–D7 / E1–E9 / G4–G5 | N/A | No component, scoring, search, model/runtime, installation, output schema, scientific result or uncertain work changes | No new native-model, GPU, trajectory, numerical-equivalence, performance or production qualification |

Prior selector behavior and `parent_bound` declarations/consumers are preserved;
the broader consumer evidence remains scoped to its original commits and inputs.
No unit tests or hash checks were written or run. No vendor edit, subagent,
queue, main merge, push or Beads closure was performed.

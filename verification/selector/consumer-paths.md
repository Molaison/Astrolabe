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

Removed: the unused top-level `selector` namespace from base, ligand example
and all 13 expanded fixtures; the old registry expression-environment builder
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
| Stale namespace, unknown namespace field, unknown spec metadata, complex Mutator identity | All four public dry runs exit 2 with the relevant configuration path; none create run output | `negative-exits.tsv`, `{stale,unknown,unused-spec,complex}.log` |
| Public `select()` replay | Intersection on AB.A2/AC.A2: complex empty; chain both physical A2 copies; segment additionally AB.B1. Reversed input gives the same memberships. Ligand map/no-map cases also printed | `identity-replay.log` |
| Real chain selector → MCMC → decision | Two CSV rows (root + proposal); only A2 changes, C→A; proposal rejected under the existing objective/acceptance settings | `trajectory.log`, `trajectory/daily_task_control/001_run/{config.yaml,scores.csv}` |
| Segment selector → sibling supply → Trial | Four CSV rows; all three attempts rejected. One supply, draw indices 0/1/2, parent revision 0 throughout; every realized edit is A2. Three draw positions contain two distinct candidates and one duplicate | `verified-batch.log`, `verified-batch/daily_task_control/001_run/proposal_steps/`, `observed-public-results.log` |
| Accepted-parent control | Four accepted rows; supplies at steps 1/2/3 use parent revisions 0/1/2 and draw 0. Step 3 is a no-edit draw; it is not an independent changed sequence | `accepted-batch.log`, `accepted-batch/daily_task_control/001_run/proposal_steps/`, `observed-public-results.log` |
| Final-code durable run and cold terminal resume | Both exit 0; resume emits no Evaluator spans; original scores retain exactly four rows | `verified-batch.log`, `verified-batch-resume.log`, `observed-public-results.log` |
| Actual Mutator score-context producer and reader | A2 is recorded as zero-based `positions.A=[1]`; excluded positions `[0,2,3]`; context has exactly the three live keys, no expression string; downstream details reader succeeds | `verified-context.log` |
| Live `parent_bound` consumers | Actual MCMC owner: constants/positions/sequence give no supply blocker and pass selector portability; pore/pair-score expressions produce `MCMC.position_selector` blocker and fail portability. Native leaf backends are not executed in this check | `parent-consumers.log` |
| Final registration shape | 31 leaves, 29 true declarations; seven retained metadata fields; removed helpers absent; native file leaves retain their explicit backend requirements without old Pose/path flags | `final-registry.log` |

## Acceptance ledger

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

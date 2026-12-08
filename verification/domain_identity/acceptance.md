# Scientific identity migration acceptance

Historical record: the component replay script was retired on 2026-12-08 with
the old sequence evaluator. The commands below describe the recorded source
revisions and are not runnable acceptance commands for the current checkout.
Removing that script does not establish replacement coverage for its identity,
mapping or condition-dispatch checks.

Task: `Astrolabe-8pm.2.1`; branch: `codex/arch-six-domain`; base: `7aa2924`.
Date: 2026-12-04. Worktree: `/tmp/astrolabe-six/domain`.
Scope: the [canonical graph and mapping rules](../../docs/repository_mental_model.md#分子身份层级与兼容边界),
implemented in the existing config/parser, typed design, evaluator, Selector and
Mutator owners. No alternative scientific loop or budget owner was added.

The [independent-review corrections below](#independent-review-corrections)
supersede the initial evidence for canonical score-axis promotion and add the
previously missing ordinary durable-MCMC coverage. The canonical hierarchy and
v1 design-wire compatibility remain unchanged.

## Executed environment and inputs

Host `f102.hn.org`, immediate CPU only, Python 3.11.14 / NumPy 1.26.4 in the
existing `/xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif`.
Engine: `/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer`.
Read-only startup dependency overlay:
`/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106`.
The source is explicitly bound to `/workspace` for the replay and the launcher's
normal `/opt/Astrolabe` for public CLI commands. One CPU thread per numerical
library; no GPU, scheduler, model weights, subagent, unit-test runner or file-hash
check was used. The continuation also records this environment's use in
`~/.agents/environment-paths.md`; the runtime paths above remain unchanged.

[`case.yaml`](case.yaml) fixes seed 37, a single shared-site mutation budget,
two complexes `AAB` and `ACD`, and four sequence templates. `A_1` is parsed as
`ADK` from [`input.pdb`](input.pdb), a **constructed CA-only coordinate fixture**,
and is shared with template B (`ADKGG`, with a fixed GG Segment). C and D are
RNA/DNA. The replay adds fixed CCD ATP as template E in complex `AE` to cover
the chemical leaf and the SequenceEvaluator's explicit unsupported boundary.
These are identity/control inputs, not a biological prediction or production
design version. No scientific structure batch or selected model output is being
delivered, so no production slot or Structset batch was created.

## Commands and observed results

All paths below are task-local. `DOMAIN_ROOT=/tmp/astrolabe-six/domain` and
`DOMAIN_RUNTIME=$DOMAIN_ROOT/.domain-validation/runtime.json`. That explicit
launcher profile uses the engine/image/overlay above, with `command: [run]`,
`PYTHONPATH=/opt/Astrolabe:/opt/startup:/alphafold3_venv/lib/python3.11/site-packages`,
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and
`PYTHONDONTWRITEBYTECODE=1`. The shared installed launcher points to other
worktrees, so the existing **checkout's public `scripts/astrolabe`** is used.

**R1 — public configuration preflight, exit 0:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" \
  --no-chdir --print-config --dry-run
```

Run from the worktree; log `.domain-validation/cli-dry-run.log`. Printed the
actual selector expression and identity, seed, leaf encodings, evaluator,
complex list and stage mutation budget without loading a prediction model.

**R2 — actual public proposal owner, exit 0:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" \
  --no-chdir --proposal-only 'mutator.proposal_batch={count: 1}' \
  out_dir="$DOMAIN_ROOT/.domain-validation/proposal-run"
```

Log `.domain-validation/proposal.log`; public receipt
`.domain-validation/proposal-run/domain_identity/001_run/proposals.json`.
Status `proposed`, returned 1 of 1 requested candidates, global mutation budget
1. The sole edit is `segment=A_1, position=1, A→F`. It yields template sequences
`FDK` and `FDKGG`; RNA `ACGU`, DNA `ACGT` and fixed GG remain unchanged. One
shared Segment edit is not two independent template edits or several independent
physical-copy edits. Saved `config.yaml` and `provenance.json` bind this run.

**R3 — bounded typed/CPU component path, exit 0:**

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind "$DOMAIN_ROOT:/workspace" \
  --bind /xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106:/opt/startup:ro \
  --env PYTHONPATH=/workspace:/opt/startup --env OMP_NUM_THREADS=1 \
  --env OPENBLAS_NUM_THREADS=1 --pwd /workspace \
  /xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif \
  /alphafold3_venv/bin/python -B verification/domain_identity/replay.py \
  --output /workspace/.domain-validation/typed-final
```

Log `.domain-validation/typed-final.log`; receipt
`.domain-validation/typed-final/receipt.json`; referenced axis and numeric data
under `.domain-validation/typed-final/data/`. The replay actually calls the
shared config loader, structure-backed Protomer parser, `SequenceEvaluator.evaluate_core`,
`standard_scores_to_evidence`, `ImmutableMeasurementView`, public `select` and
`construct_position_selector`, MCMC input preparation/probability production,
`System.edit` and `LegacyContext.apply_candidate`. The grouped MPNN owner is
checked for CPU Segment synchronization only; no MPNN runner is invoked.

Observed: 11 residue addresses in `AAB`; copies on chains A/B have the same
Segment but distinct `ProtomerRef`s. Structure-local `ResidueRef`, Core axis,
Selector, score axis and Mutator all resolve the first residue to
`{complex:AAB, protomer:A, position:1, segment:A_1, segment_position:1}`.
Native sample-axis gather selects index 0 through the real sample-confidence
consumer; measurement materialization retains exactly one label/identity entry.
The sequence alanine indicator is a directly computed 0/1 value, **not pLDDT**.
Its mean is 3/11 before a same-length `ADK→VDK` edit and 0 afterwards. Identical
declared inputs reuse their measurement identity; the edit changes the score
subject/value identity while preserving residue addresses and updating input
tokens. This establishes the changed dependency/key behavior, not a native
feature-cache hit or inference speedup.

The replay also verifies v1 Polymer decoding into the canonical class and
Candidate/System durable round trips, without a hash test. It rejects a physical
copy-only edit of a shared Segment, stale Mutator Segment input, stale Selector
sequence binding, missing axis labels, and SequenceEvaluator CCD input. An
unsupported required focus condition raises before evaluation; the optional
form records `skipped`.

**R4 — actual public trajectory from repository-external cwd `/tmp`, exit 0:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" --no-chdir \
  named_files.source="$DOMAIN_ROOT/verification/domain_identity/input.pdb" \
  out_dir="$DOMAIN_ROOT/.domain-validation/external-run-final" \
  raw_model_results_dir="$DOMAIN_ROOT/.domain-validation/raw-external"
```

Log `.domain-validation/external-run-final.log`; saved config, provenance,
`scores.csv` and `execution_audit.json` under
`.domain-validation/external-run-final/domain_identity/001_run/`.
Initial template-A alanine fraction is 1/3. One actual shared-site MCMC proposal
changes both template views, then receives score 0 and is **rejected** by the
unchanged decision owner. Rejected evidence remains in the CSV. This denominator
is template A, distinct from the 11 physical residues measured in R3. Proposal-only
and ordinary trajectories retain their existing different RNG-consumption paths;
their proposed amino acids are not asserted equal.

With `--no-chdir`, input paths are caller-relative. The first external attempt
omitting the explicit absolute named-file path failed preflight, exit 2, before
model execution; retained `.domain-validation/external-relative-rejected.log`.
Passing the declared input path above resolves that expected CLI requirement.

**R5 — invalid hierarchy level, expected exit 2:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" \
  --no-chdir --dry-run \
  mutator.mutator_terms.substitutions.position_selector.identity=system
```

Log `.domain-validation/invalid-identity.log`: config preflight rejects `system`
as a residue Selector projection before constructing any model. The supported
identity choices are complex/protomer/segment, plus the explicit legacy chain
synchronization view. Early fixture-development mistakes (stage key names,
CLI output flag syntax and a wrong expected exception class in the replay)
were corrected; none remains an unresolved runtime failure.

**R6 — repository checks:** `git diff --check`; scoped AST parsing of changed
Python sources; TSV seven-column/unique-ID check; relative documentation link
targets; `git status --short`; `git diff --stat`; vendor path status. No unit
tests or hash checks. Branch/worktree and `bd show Astrolabe-8pm.2.1` were read
before implementation; six sibling architecture worktrees already existed and
were retained. This task does not integrate or edit them.

## Applicable Gates

Each PASS is scoped to the concrete CPU/identity behavior above. It is not a
native-model qualification. Detailed runtime logs remain task-local and are
excluded from the implementation commit.

| ID | Status | Command / actual evidence | Boundary |
|---|---|---|---|
| A1 | PASS | R3 CoreInput dispatch, four leaf kinds, required rejection and optional skip | Sequence control only; chemical rejected |
| A2 | PASS | R3 score subjects, scoped copies, labelled axes and sample-axis gather | Missing attribution stays missing; no native prediction |
| A3 | PASS | R2 public proposal plus R3 real MCMC probabilities/shared masks | One shared-site budget; no native unknown-request behavior changed |
| A5 | PASS | R3 repeated input and same-length edit, score-axis projection/materialization | Dependency identity only; backend caches unchanged/unqualified |
| B1 | PASS | Git branches/worktrees, Beads, Fast Context and scoped caller/config inventory | Reused existing graph bridge, registries and proposal owner |
| B4 | PASS | R3 unsupported CCD/focus and R5 invalid identity | No native model request dispatched |
| B5 | PASS | Canonical first-party type imports, one `serialized_type_tag`, R3 v1 decode | Same-class import aliases retained for existing API/records |
| C6 | PASS | R5 config error and R3 stale mapping/unsupported condition rejections | No new parallel initializer or cleanup owner |
| D2 | PASS | R1/R2 effective config, saved R2/R4 config | New protomer identity; old chain default/syntax retained |
| D6 | PASS | R2 canonical Segment edit, R3 v2 map, R4 config/provenance/CSV | No inferred sample identity in old aggregate scores |
| D7 | PASS | R4 cwd `/tmp`, explicitly declared runtime and input paths | No hidden developer path in implementation |
| F1 | PASS | Config Segment → graph → axes → Selector → proposal/candidate paths | Task identity and input lineage recorded above |
| F2 | PASS | `codex/arch-six-domain` active at base, one scoped commit | Kept for integration; no main change/push |
| F3 | PASS | R6 scoped diff/status/check; explicit staging | Runtime evidence remains untracked; vendor untouched |
| F4 | PASS | Mental model mapping, ledger and executable case/replay match R1–R5 | No additional architecture authority |
| F5 | PASS | R1–R5 real public/component behavior and R6 | No unit-test or hash-test substitution |
| F6 | PASS | Explicit compatibility and pending native boundaries below | Beads task remains open |
| G1 | PASS | Implemented consumers plus R2/R3/R4 execution | Delivered code and observed outputs |
| G2 | PASS | Audited all first-party old typed imports and selector Segment-ID producer | Internal object pointers remain internal, not published identities |
| G3 | PASS | Name-vs-object-ID mismatch removed; stale-input negative controls | No synthesized prediction score or silent fallback |
| G6 | PASS | This record and ledger separate CPU, native and scientific evidence | No broader qualification claimed |

N/A: A4/A6 (joint generation/search control unchanged); B2/B3 (no backend,
registry or scientific control path added); C1–C5/C7 (no lifecycle/scheduling,
performance, native cache or recovery change); D1/D3–D5 (CLI entry/install/repeat/
completion unchanged); E1–E9 (no benchmark, scientific claim or structure batch
delivered); G4/G5 (no subagent/GPU/cluster dispatch or ambiguous issued work).

## Retained compatibility and unverified boundaries

V1 System/assignment/placement fields and class tags, config `seqs`/`types`/`oligo`,
native chain labels and historical score addresses remain boundary encodings.
Polymer/Occurrence/Domain imports alias SequenceEntity/SegmentPlacement/EditSpace;
they are not competing runtime types. `protomer=` and `protomer:A` retain their
legacy template meaning. Canonical physical copy selection uses `identity:
protomer` with explicit complex/chain filters. CCD and SMILES are chemical input
encodings; a bare ambiguous `types: chemical` is not introduced. Old template
aggregate scores cannot acquire missing physical-copy/sample attribution.
Atom axes without explicit chemical atom mappings, structure-backed RNA/DNA
sequence extraction and arbitrary named-complex configuration syntax remain
unsupported by these existing entry points.

Native evaluator and Mutator predictions, GPU/cluster behavior, numerical
equivalence against native baseline runs, live generated-coordinate publication,
chemical graph transformations, feature/compile-cache reuse and arbitrary
cross-version recovery were not run. Existing component owners retain these
qualification boundaries: each needs a real selected-backend request with its
original assets and samples. No deployment or production experiment was changed.
The commit is reversible through normal Git history; no Beads task was closed.

## Changed files

32 implementation, documentation and replay files; raw task-local logs are not staged.

```text
astrolabe/core/evaluation_conditions.py
astrolabe/core/folding_input.py
astrolabe/core/identity.py
astrolabe/core/protomer_config_parser.py
astrolabe/design/__init__.py
astrolabe/design/configured_refinement.py
astrolabe/design/generated_structure.py
astrolabe/design/legacy.py
astrolabe/design/measurements.py
astrolabe/design/native_mutation.py
astrolabe/design/native_mutation_state.py
astrolabe/design/native_refinement.py
astrolabe/design/native_refinement_runtime.py
astrolabe/design/portable_native_builder.py
astrolabe/design/portable_native_math.py
astrolabe/design/sampling.py
astrolabe/design/store.py
astrolabe/design/types.py
astrolabe/evaluators/contract.py
astrolabe/losses/sample_confidence.py
astrolabe/mutators/ligandmpnn.py
astrolabe/mutators/proposal_batch.py
astrolabe/mutators/random_substitution.py
astrolabe/selectors/selection.py
astrolabe/selectors/spec.py
astrolabe/selectors/utils.py
docs/architecture_convergence.md
docs/repository_mental_model.md
verification/domain_identity/acceptance.md
verification/domain_identity/case.yaml
verification/domain_identity/input.pdb
verification/domain_identity/replay.py
```

<a id="independent-review-corrections"></a>
## Independent-review corrections

2026-12-04; reviewed head `8198d5b2b02565b6043d2412144ccbb94b94801c`;
same branch/worktree and immediate-CPU environment as above. Task
`Astrolabe-8pm.2.1` remains open. The accepted graph, design class tags, stored
placement fields, mutation budget owner and RNG/acceptance policy are unchanged.
Only the files listed by this correction's commit are included; the existing
untracked `.domain-validation/` directory remains outside the commit.

### Four fixes and sibling-owner audit

1. `design/portable_native_state.py`: the existing numeric-tree owner explicitly
   encodes `SegmentRef(name)` as `{"$segment_ref": name}` and reconstructs the
   typed reference on decode. It does not accept arbitrary dataclasses. The
   ordinary trajectory's existing prepared-input persistence and the MCMC/Pore
   consumers remain intact. The replay persists real MCMC prepared features,
   cold-reads them through a fresh DataStore, and feeds the restored typed
   reference to the real probability consumer. Both active and inactive
   PoreBlocker preparation branches also round-trip and compute. Old numeric-tree
   v1 payload decoding/encoding and the existing design-wire checks pass.
2. `design/legacy.py`: `_verified_oligo_axes()` compares the Candidate's ordered
   physical chain IDs, molecular types and complete sequences with the actual
   EvaluationRecord inputs and any bound sample input. Missing observations or
   any conflicting observation prevent promotion. Explicit residue contributions
   retain `legacy_position` when the binding cannot be established. The sibling
   pLDDT/PAE/PDE adapter uses the same check and also requires matching explicit
   `residue_order`; shape or length cannot supply the missing order. The replay
   now captures actual dispatch inputs before invoking the evaluator and attaches
   them with the existing evidence owner. It never uses the consumer Candidate
   as a substitute for an evaluation observation.
3. `selectors/leaves.py`: only the shared `chain`/`segment` identity modes check
   mappings on unselected copies of a selected template. Physical `protomer`
   and `complex` check the copies explicitly selected. A selected copy of a
   mapped template must not silently vanish when its mapping is missing. Atom
   IDs stay scoped to each ligand template: a query naming different atoms on
   independent L and M templates does not require L's atom IDs on M or vice
   versa. Once both L copies have explicit maps, shared identities still expand
   to both copies. `SelectionContext.project()`
   continues to validate explicit maps and preserve concrete `ProtomerRef`s.
4. `core/identity.py`: the same `molecule_kind()` owner accepts structural
   `ligand` and canonical `chemical`. Its parser Segment/Protomer and Selector
   Chain callers were inspected; existing short/full protein, DNA, RNA,
   CCD/SMILES spellings remain unchanged. `from_structures()` reuses the existing
   `verification/selector/AB.pdb` fixture and returns chemical for chain L.

No second graph, selection projector, proposal loop, recovery path or codec
registry was added. Aggregate per-template values remain unmapped. No edits to
`design/types.py`, `design/store.py`, `vendor/protenix`, other worktrees or Beads
state were made.

### Exact correction commands and observed results

The following assignments are explicit command arguments, not application
defaults:

```bash
DOMAIN_ROOT=/tmp/astrolabe-six/domain
DOMAIN_RUNTIME="$DOMAIN_ROOT/.domain-validation/runtime.json"
```

**R7 — the review's actual public durable MCMC repro, cwd `/tmp`:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" --no-chdir \
  named_files.source="$DOMAIN_ROOT/verification/domain_identity/input.pdb" \
  'mutator.mutator_terms.substitutions.position_selector="True"' \
  '+recovery={mode: durable, resume: false, owner: trajectory}' \
  out_dir="$DOMAIN_ROOT/.domain-validation/review-final-durable-v2"
```

The seed 37, two steps (initial observation plus one proposal), mutation budget
1, sequences, shared Segment, SequenceEvaluator and objective are fixed by
`case.yaml`. The selector override is the review's legacy `True` expression;
it is present in the retained original review config. Before the fix, the same
command using `review-before-durable` as the output root exited 2 with
`unsupported numeric-tree value at $.segments_per_template.A[0]:
astrolabe.core.identity.SegmentRef`. This agrees with the retained review run
`/tmp/astrolabe-six-domain-independent-durable-8198d5b2`.

After the fix, R7 exits 0. Log `.domain-validation/review-final-durable-v2.log`;
public records under `review-final-durable-v2/domain_identity/001_run/` report
`state: completed`, two completed evaluation attempts and one completed proposal
attempt. The proposal receipt records budget 1 and one edit, `A_1:1 A→K`;
template views become `KDK`/`KDKGG`, then the existing decision owner rejects
the proposal at alanine fraction 0 versus initial 1/3. RNA/DNA and fixed GG
are unchanged. The one shared edit appears in both template views; it is not
two independent mutations.

The review baseline `7aa2924` already completed. Its public CSV and R7's full
CSV, including the initial row, rejected row and sequence columns, are identical:

```bash
diff -u \
  /tmp/astrolabe-six-domain-independent-durable-7aa2924/domain_identity/001_run/scores.csv \
  "$DOMAIN_ROOT/.domain-validation/review-final-durable-v2/domain_identity/001_run/scores.csv"
```

Exit 0, no differences. This compares actual numerical/decision rows, not hashes.

**R8 — cold terminal recovery, cwd `/tmp`, same fixed implementation:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" --no-chdir \
  named_files.source="$DOMAIN_ROOT/verification/domain_identity/input.pdb" \
  'mutator.mutator_terms.substitutions.position_selector="True"' \
  '+recovery={mode: durable, resume: true, owner: trajectory}' \
  out_dir="$DOMAIN_ROOT/.domain-validation/review-final-durable-v2/domain_identity/001_run"
```

Exit 0; log `.domain-validation/review-final-resume-v2.log`. No evaluator or Mutator
invocation occurs. The public execution and proposal receipts were copied before
resume as `review-final-execution-before-resume-v2.json` and
`review-final-proposal-before-resume-v2.json`; ordinary `diff -u` against the
post-resume receipts exits 0 for both. The same three completed attempts and
original request IDs remain. An earlier resume across intervening implementation
edits was correctly refused with `ContractConflict` before dispatch; log
`review-after-resume.log`. That source-bound refusal was not bypassed. This
checks prepared-input persistence, cold decoding and completed-run recovery;
it is not an injected mid-request crash or unknown-work qualification.

**R9 — bounded component/consumer repros for all four findings:**

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind "$DOMAIN_ROOT:/workspace" \
  --bind /xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106:/opt/startup:ro \
  --env PYTHONPATH=/workspace:/opt/startup --env OMP_NUM_THREADS=1 \
  --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --pwd /workspace \
  /xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif \
  /alphafold3_venv/bin/python -B verification/domain_identity/replay.py \
  --output /workspace/.domain-validation/review-final-components-v2
```

Exit 0; log `.domain-validation/review-final-components-v2.log`; public replay
receipt `.domain-validation/review-final-components-v2/receipt.json`:

- Cold-read MCMC prepared reference type is `SegmentRef`; PoreBlocker active
  branches are `[true, false]`, and both consumers run.
- Actual ADK EvaluationRecords paired with the same-length VDK Candidate yield
  `legacy_position`, with no token/address entries relabelled as V. The canonical
  measurement-selection consumer rejects that axis. Missing and conflicting
  ADK/VDK records also stay unmapped. Matching input/declared order retains
  canonical axes; pLDDT/PAE/PDE conversion controls with stale input, reversed
  order or missing order stay unmapped. These adapter controls reuse measured
  sequence indicators and elementary arrays; they are not model confidence or
  distance predictions and are not evidence of native numerical correctness.
- With only `AB.L.O1 → reference-O` mapped, physical-protomer selection of AB.L
  returns exactly `AB.L.O1`. The unselected AC.L needs no map. Shared `chain`
  and `segment` selections still reject the missing AC.L map. Explicitly
  selecting both copies also rejects; adding AC.L's explicit map restores
  two-copy synchronization for shared identity modes. A query selecting atom
  IDs from independent L and M templates returns the three mapped physical
  atoms for every identity without requiring one template's IDs on the other.
- `SelectionContext.from_structures({"AB": existing_AB_pdb})` returns
  `.by_chain["AB", "L"].kind == "chemical"`; both `molecule_kind("chemical")`
  and `molecule_kind("ligand")` return `chemical`.
- Existing matching-input measurement identity, concrete-copy selection,
  same-length edit invalidation, old design-wire decode and System/Candidate
  round-trip controls still pass. No unit-test runner or hash test was used.

**R10 — existing public proposal entry after correction, cwd the worktree:**

```bash
ASTROLABE_RUNTIME_CONFIG="$DOMAIN_RUNTIME" "$DOMAIN_ROOT/scripts/astrolabe" run \
  --standalone "$DOMAIN_ROOT/verification/domain_identity/case.yaml" \
  --no-chdir --proposal-only 'mutator.proposal_batch={count: 1}' \
  out_dir="$DOMAIN_ROOT/.domain-validation/review-final-proposal"
```

Exit 0; `review-final-proposal/domain_identity/001_run/proposals.json` reports
one of one requested candidates, budget 1 and the original `A_1:1 A→F` shared
edit (`FDK`/`FDKGG`). This separate proposal path keeps its existing RNG order;
its mutation is not asserted equal to the ordinary R7 proposal.

**R11 — change hygiene and retained ownership:** scoped AST parsing,
`git diff --check`, documentation-link/anchor and checklist-TSV validation,
`git status --short`, path-limited diff review, unchanged vendor paths and an
explicitly staged correction commit. No unit tests, file-hash checks, GPU,
queue, subagent, push, merge or Beads closure.

**R12 — independent continuation after the prior agent handle was lost:**

On 2026-12-04, starting at 15:15 +08:00, the continuation inspected branch/status,
the complete uncommitted diff, the existing failure/completion logs and public
receipts before rerunning. The code already addressed all four findings, so
the four implementation-file diffs and the bounded replay were retained. Only
this record and the implementation ledger needed continuation updates. R10's
previously written `-v2` output suffix had no matching run and is corrected
above to its actual retained path. No previous run was overwritten or retried
as unknown work.

R7–R10 were independently re-executed with the exact same commands, inputs,
seed 37, budget 1, selector overrides, CPU runtime and working directories,
changing only these output paths (and using matching `recovered-*.log` names):

| Command | Output argument relative to `$DOMAIN_ROOT/.domain-validation/` | Exit / observed result |
|---|---|---|
| R7 | `recovered-durable` | 0; completed, two evaluation attempts and one proposal attempt; `A_1:1 A→K`, `KDK`/`KDKGG`, rejected at 0 versus initial 1/3 |
| R8 | `recovered-durable/domain_identity/001_run` | 0; completed terminal recovery, original execution and proposal receipts unchanged |
| R9 | `/workspace/.domain-validation/recovered-components` (container path) | 0; `receipt.json` reports PASS, typed SegmentRef cold read, both Pore branches, ADK/VDK and native-axis controls, AB.L/AC.L and structural chemical kind |
| R10 | `recovered-proposal` | 0; one of one requested candidates, budget 1, `A_1:1 A→F`, `FDK`/`FDKGG` |

The R8 execution receipt and the single proposal receipt were copied before
resume to `recovered-execution-before-resume.json` and
`recovered-proposal-before-resume.json`. These exact ordinary comparisons
exit 0 with no differences (cwd `$DOMAIN_ROOT`):

```bash
diff -u \
  /tmp/astrolabe-six-domain-independent-durable-7aa2924/domain_identity/001_run/scores.csv \
  .domain-validation/recovered-durable/domain_identity/001_run/scores.csv
diff -u .domain-validation/recovered-execution-before-resume.json \
  .domain-validation/recovered-durable/domain_identity/001_run/execution.json
diff -u .domain-validation/recovered-proposal-before-resume.json \
  .domain-validation/recovered-durable/domain_identity/001_run/mutation_proposals/000001/00.json
```

The continuation rechecked the three prepared-reference producers in
`random_substitution.py`, the `trajectory_recovery` numeric-tree boundary,
both callers of `_verified_oligo_axes()`, all `molecule_kind()` callers, and
`SelectionContext.project()` / `measurement_selection()` consumers. It added
no second implementation or broader native-model claim. Final R11 checks
cover the eight explicitly staged paths; `.domain-validation/` remains
untracked and preserved. The source commit before the correction is
`8198d5b`; the effective code is its reviewed correction diff, recorded dirty
by the public run provenance.

### Correction Gate disposition

Each PASS below is limited to the actual inputs/environment and records above,
including the independently executed R12 continuation.
R7/R8 execute the installed runtime through the checkout's public CLI from
repository-external `/tmp`; R9 calls the existing component entry points. The
four retained review examples are fixed without claiming native qualification.

| ID | Status | Command / entry / result | Evidence / boundary |
|---|---|---|---|
| A2 | PASS | R9 matching and ADK/VDK contribution/axis consumer paths | `review-final-components-v2/receipt.json`; sample identity remains unavailable |
| A3 | PASS | R7/R10 budget-1 shared proposal; R9 typed MCMC/Pore consumers | Public proposal receipts; no sampling or budget policy change |
| A5 | PASS | R9 repeated input, same-length edit, stale/missing/conflicting input and order controls | Canonical versus legacy axes; no backend-cache claim |
| B1 | PASS | Before-edit branch/worktree inventory, `bd show Astrolabe-8pm.2.1`, existing owner inspection | Same graph/codec/projector/CLI reused; task remains open |
| B5 | PASS | R9 old v1 design and numeric-tree decode/encode | Explicit new leaf only; no arbitrary dataclass reconstruction |
| C7 | PASS | R7 persistence, R9 cold typed read, R8 completed-run recovery and source-change refusal | No new requests on terminal resume; mid-request crash/unknown behavior not changed or newly qualified |
| D6 | PASS | R7/R10 config/provenance/execution/proposal records; R9 axes/codec | Existing paths/v1 payloads preserved; additive typed leaf |
| D7 | PASS | R7/R8 from `/tmp` with explicit runtime/input arguments | No developer path added to implementation |
| E1 | PASS | R7 fixed seed/input/budget and full retained-baseline CSV comparison | Control-flow equivalence only, not a scientific benchmark |
| E3 | PASS | R9 rejects canonical promotion for stale/mixed dispatch inputs | No cross-context canonical value publication |
| F1 | PASS | Four existing owners plus shared canonical graph | No second identity or scientific-control owner |
| F2 | PASS | Original worktree/branch retained for integration | No main change, push or worktree retirement |
| F3 | PASS | R11 path-limited diff/staging and diff check | Runtime artifacts and original untracked files excluded |
| F4 | PASS | Updated mental model, existing ledger and this record; R11 links/TSV | Commands and retained input sources match execution |
| F5 | PASS | R7–R10 actual public/component behavior and R11 | No unit/hash-test substitute; native boundaries below |
| F6 | PASS | Sibling-owner audit and explicit unverified conditions above | All four findings covered; Beads left open |
| G1 | PASS | Implemented changes plus R7–R10 observed behavior | Same authorized branch; correction committed |
| G2 | PASS | MCMC/Pore leaf producers, all legacy residue-axis producers, all molecule-kind callers and shared/local atom projections | Class-wide owner audit described above |
| G3 | PASS | R7 retained pre-fix serialization failure and fixed run; R9 discriminatory counterexamples | No swallowed exception, silent retry or invented prediction |
| G6 | PASS | This record separates real CLI, CPU adapter controls and unverified boundaries | Exact commands, original failure and final results retained |

N/A: A1/A4/A6 (no evaluator capability, joint generation or search-policy change);
B2/B3/B4 (no backend, path or capability added); C1–C6 (no model lifecycle,
scheduling, resources, performance, feature cache or startup change);
D1–D5 (CLI/install/default/repeat/completion interfaces unchanged);
E2/E4–E9 (no scientific success rate, final evaluation, scientific claim,
representative structure selection, structure batch or ensemble delivered);
G4/G5 (no subagent/GPU/cluster dispatch or ambiguous issued work).

Remaining boundaries: real native-backend confidence/PAE/PDE numerics, GPU and
cluster execution, feature-cache behavior, performance, mid-request crash or
unknown-work recovery and arbitrary cross-version run recovery were not run.
They are not required to establish these four CPU identity/serialization fixes.
Recovery still binds implementation sources and refuses an incompatible run.

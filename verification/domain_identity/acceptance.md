# Scientific identity migration acceptance

Task: `Astrolabe-8pm.2.1`; branch: `codex/arch-six-domain`; base: `7aa2924`.
Date: 2026-12-04. Worktree: `/tmp/astrolabe-six/domain`.
Scope: the [canonical graph and mapping rules](../../docs/repository_mental_model.md#分子身份层级与兼容边界),
implemented in the existing config/parser, typed design, evaluator, Selector and
Mutator owners. No alternative scientific loop or budget owner was added.

## Executed environment and inputs

Host `f102.hn.org`, immediate CPU only, Python 3.11.14 / NumPy 1.26.4 in the
existing `/xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif`.
Engine: `/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer`.
Read-only startup dependency overlay:
`/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106`.
The source is explicitly bound to `/workspace` for the replay and the launcher's
normal `/opt/Astrolabe` for public CLI commands. One CPU thread per numerical
library; no GPU, scheduler, model weights, subagent, unit-test runner or file-hash
check was used. The scoped worktree instruction takes precedence over writing
the shared environment-use registry; these are the actual environment records.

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

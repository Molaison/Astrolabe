# Astrolabe working conventions

For every change to code, configuration, runtime behavior, CLI surfaces, scientific
outputs, or project development documentation, read
[`docs/development/11_engineering_acceptance_rules.md`](docs/development/11_engineering_acceptance_rules.md)
and select the applicable IDs from
`docs/development/11_engineering_acceptance_checklist.tsv`.

Before implementation, name the owning module, public surface, and observable
behavior, and check existing branches, worktrees, tasks, and implementations
before adding a new path. Before reporting completion, give every applicable
checklist row a status of `PASS`, `FAIL`, `BLOCKED`, or `N/A` with the actual
command, entry point, input identity, environment, result, and artifact path.
Keep untested model, GPU, cluster, numerical-equivalence, and scientific
boundaries separate from the checks that passed.

Do not add a second search loop, budget owner, task template, or method-specific
control branch when a registered component or existing framework path can own
the behavior. Do not expose a capability that the selected backend cannot
consume. Reject it before dispatch or return an explicit skip receipt. Do not
treat a configured cache, resident process, started job, successful exit, or
generated file as proof that the intended computation occurred. Do not hide
failures with fallback, swallowed exceptions, synthetic scores, or automatic
retries of unknown work. Do not change seeds, inputs, baselines, denominators,
thresholds, model identity, or scientific definitions to make a result look
better. Do not claim completion from a plan, dry-run, mocked backend, or partial
artifact when the requested result requires a real run.

Use `structset` to catalog delivered structures, inspect tasks and scores, freeze
selections, and export review material. Do not replace those public records with
ad-hoc directory scans or private state-file parsing.

Start with `docs/repository_mental_model.md`, compare the current commit to its baseline, and investigate only changed owners and consumers. A proposal, a test file, an executed test, a native-backend run, and a deployed capability are different evidence levels.

For changes that cross module boundaries, apply the [project-wide development rules](docs/repository_mental_model.md#cross-module-development-rules). Document reference scope, implicit state transitions and invalidation at the actual producer and consumer. Treat new reference syntax and speculative proposal supply as design requirements until the owning entry points are verified.

For configuration changes, read the mental model's **Configuration and mutation ownership** section. Assign each field to task intent, environment, backend invariant or current runtime state before exposing it. Trace composition, validation, factory, consumer and saved-config behavior together. Keep one public name for one concept; reject conflicting aliases, unsupported overrides and missing required values before model initialization. Model presets and checkpoint metadata own architecture and training settings.

Keep mutation policy in `stages.*.mutation_num` and resolve it through the shared policy owner for every proposal against current eligible positions. Preserve its distinction from native sample count and realized sequence differences. Native joint or reconstruction proposals must declare their budget semantics; trimming a coupled sample afterwards is not budget enforcement. A changed boundary needs a valid control and a failing configuration or changing-state reproduction, with executed results recorded in the implementation ledger.

Preserve shared Segment identity, fixed/locked/PTM/covalent constraints, mutator and pre-update order, RNG consumption, last-accepted comparisons, gates, prefix stopping and repeated-step assessment rows. Mutation acceptance and stage entry have separate commit boundaries; rejection still consumes randomness and creates history.

`RuntimeState` owns registered storage; the legacy facade forwards to the active store and explicit `RuntimeContext` instances stay bound to their store. Legacy global consumers are still process-scoped. Do not infer concurrent-trajectory safety from the new context type.

Use `StandardScores.score_field_names()` for numerical fields and the evidence helpers for metadata. Do not invent sample correspondence from array positions or equal sequence strings. Original prediction evidence and derived structures are distinct.

Reuse family registries and explicit resource ownership. Parallel implementation uses isolated worktrees and one integrator for shared orchestration. Scheduling must not silently replace K=1 with best-of-N or first-completed search.

Validate meaningful behavior, compare with a pinned baseline where possible, and independently rerun retained reviewer repros. Separate CPU/control-flow, real-backend, end-to-end and performance evidence; obey task-specific testing limits. An audit is not a checkpoint and bounded CPU work is not evidence of GPU speedup.

Update the mental model and implementation ledger incrementally rather than creating competing architecture documents.

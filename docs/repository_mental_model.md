# Repository Mental Model

The architecture-convergence work was based on
`b537b8a81ff0738922e80a997ffeb9700cdafe09` and merged in `2a8b72a`.
The runtime integration combines those owners with the locally qualified
`25a2b3a` source snapshot, using their original `261b240` release tree for the
three-way comparison. Both histories are retained. Check the current commit
and [runtime qualification](adaptive_runtime.md#qualified-release-boundary)
before reusing evidence. The older [implementation ledger](architecture_convergence.md)
records the scope of the convergence work.

The [module roadmap](development/module_roadmap.md) names the development
contracts and handoff checks for Evaluator, Selector, Loss, Predocker, Mutator,
and environment preparation. Open decisions are recorded there and in the owning
module pages, not treated as implementation defaults.

`configuration.py` also routes explicit typed search to `design/`, whose durable
raw/Score receipts and scientific identity checks own recovery. The observational
`execution_audit.json` described below remains a separate artifact; it cannot
authorize replay of an uncertain inference request.

```text
CLI / Hydra -> Astrolabe.run -> run_repeats -> _run_pipeline
  -> RuntimeState + shared Protomer / Segment graph
  -> initializer -> mutators / LossEngine / StageManager / evaluators
  -> isolated outgoing Input -> evaluator -> StandardScores + invocation evidence
  -> derived structure hooks -> DecisionScoreContext -> Decisions
  -> separate StageTransaction / gate / reassessment
  -> compatible scores.csv + provenance.json + observational execution_audit.json
```

| Change | Owner | Main invariant / validation |
|---|---|---|
| Environment preparation | `runtime_usage.py`, `environment_plan.py`, `scripts/install.py` | Compose the run selection, then prepare only its dependencies. The shared Torch/JAX lock and explicit SIF parent govern image additions; site assets stay external. |
| Runtime data | `core/global_config.py` | One store, facade forwarding, contexts remain bound across reset. Legacy callers still require process isolation. |
| Shared design / edits | `core/protomer_config_parser.py` | Object identity, pending vs accepted, pre-update rollback and locked/fixed/PTM/covalent constraints. |
| Selector identity | `selectors/{selection,utils,structure}.py` | Compose occurrence-local sites at declared complex/chain/segment identity. Mutation projects to design chains; confidence loss needs the evaluator's verified residue axis. See [Selector contract and CPU evidence](development/09_selector.md). |
| Opt-in proposal batches | `mutators/proposal_batch.py` | `run --proposal-only` can collect MCMC edits and MPNN probabilities through resident daemons, compose a bounded batch, and write `proposals.json`. It does not evaluate or accept these candidates. |
| Prediction / evidence | `core/folding_input.py`, `evaluators/{utils,evidence}.py` | Isolated outgoing transport graph; numerical and evidence fields merge separately; unknown sample alignment stays unknown. |
| Unified evaluator API | `core/evaluation_conditions.py`, `evaluators/{base,contract,registry}.py` | `CoreInput` retains `Input` identity. Project supported conditions before requests cross into the backend. Sample evidence never replaces legacy score reductions. Registry checks new daemon owners and their native stage declaration. See the [migration ledger](development/08_evaluator_score_execution.md#evaluator-统一迁移台账). |
| Scoring and acceptance | `losses/base.py`, `decision_context.py`, `decision_maker.py` | The target boundary is [observations → metrics → objective → decision](#scoring-architecture). The current acceptance policy uses a higher-is-better objective, the last accepted baseline and hard gates; rejected evidence can affect prefix stopping. |
| Stage entry | `stage_manager.py`, `stage_transaction.py`, `stage_transition.py` | Committed source may differ from execution target. A rejected direct stage entry does not undo an already accepted mutation. |
| Structure transformation | `structure_expressions.py`, `structure_processors/`, `post_eval_hooks/` | Predocker takes assembly-keyed structures and per-operation settings and returns structures. Changed geometry is not a new prediction; keep original confidence and derived paths distinct. |
| Resources / overlap | `runtime_support.py`, backend lifecycle methods, `run.py` | Explicit deduplicated cleanup; serial prediction, bounded ordered CPU finalization. |
| Persistence | `decision_maker.py`, `run_config_lifecycle.py`, `execution_audit.py`, `posthoc/` | Same CSV row/column semantics. Single-file atomic replacement is not exact resume. |
| Run Git provenance | `launcher.py`, `git_provenance.py`, `run_config_lifecycle.py` | For container runs, the launcher observes the host checkout at dispatch. Each run uses that record when it matches the imported source root. |
| AF3 compilation reuse | `af3_buckets.py`, `af3_compilation.py`, `launcher.py` | Native chemical token counts select the 40-token grid with inclusive 256/512/1024 windows. JAX owns executable compatibility; the launcher mounts its default disk cache outside ephemeral container HOME. Predictions and RNG remain fresh. See [cache controls](adaptive_runtime.md#af3-compilation-buckets-and-persistent-cache). |
| Profiling | `profiling/`, public application/repeat scopes and module spans | Optional observations, separate per-process files and bounded resource sampling; no RNG, synchronization, scheduling or recovery authority. See [profiling](profiling.md). |

<a id="scoring-architecture"></a>
## 评分架构：观测、指标与接受分开

**目标合同。** Evaluator 发布原结构、逐样本原始 PAE/pLDDT 和原生打分；Selector 为指定结构或样本解析物理链、区域和原子；Score 用一个方法入口为每个对象算指标；Loss 表达式绑定指标、归约、权重和门槛；Trial/Stage/Search 判定并提交，不让打分过程修改候选状态。共用 metric 方法不按 binder、hotspot 或外部流程复制算法。

PAE 矩阵是一次预测内的工作数据。无论目标是否引用，Score 都要在丢弃 PAE 前产出该样本的默认置信度摘要，以及声明的链组、区域和方法变体。新协议以派生结果交接和恢复，不交付 PAE 文件；已发布旧协议不据此改变选样、数值或恢复行为。依赖坐标的置信度选择绑定同一样本，或显式声明跨样本参考与对应关系；Predocker 的派生坐标不是新的原始证据。

结构指标（包括 `tmscore`）使用全局 Selector；pTM 仍是预测置信度。对接失败交给 Predocker 的执行回执，不进入 Loss；RosettaCrystal 的原生分量及状态统计由 Evaluator 发布，Loss 通过通用结果引用读取。默认清单、兼容迁移与分阶段验收见 [Loss 开发合同](development/loss.md)。

<a id="cross-module-development-rules"></a>
## 跨模块开发规则

这些规则适用于新增或改动模块的公开入口、模块间交接与执行路径。
每个模块的算法、配置细节和当前验收状态仍由[逐模块开发路线](development/module_roadmap.md)及对应合同维护。

1. **统一语义，保留后端能力差异。** 公共输入表达实际能力的并集；适配器只投影本后端能消费的部分。必需条件不支持时提前失败，可选条件跳过要有回执；结果没有的字段不填零。名称相似不等于等价，例如共价键、数值距离和关注位点不互换。用实际后端和消费端确认新发现，不把第一批示例当白名单。
2. **一份有效配置，一处解释。** `run`、启动预检、环境计划、保存配置和重放复用配置 owner 的解析与依赖判断；不按字符串另猜后端。区分任务意图、环境、后端不变量和实时状态。配置声明了条件可达的工具不表示该工具已执行；计划与实装分别记录。
3. **可跨模块消费的结果用层级引用寻址。** 例如 `<oligomer>.<evaluator_alias>.<metric>` 可供 Loss 与 Predocker 准入条件读取，`<evaluator_alias>.structure`、`<mutator_alias>.structure` 指向对应生产者的结构；它们是[目标引用合同](development/module_handoffs.md#references)，不是对现有入口可用范围的声明。统一解析器必须在明确的版本和作用域中找结果，不从文件名或当前位置猜来源。结果还带请求/样本、对象 identity、轴、单位和必要的归约说明。
4. **定义组合规则，也核对隐藏状态机。** 进入组合前明确对象范围、identity 投影顺序、概率值域和预算。对看似只读的查询、缓存、预处理和采样，检查是否消耗 RNG、推进候选池游标、写入动态位点或修改工作序列。写清哪个 owner 在何时改变哪份状态，接受、拒绝、回退、故障和恢复分别留下什么；以上行为不能被缓存、并发或重排隐式改变。见[源码例证和验收情形](development/module_handoffs.md#hidden-state)。
5. **生产、观测、归约和提交分开。** Mutator 提案 → Evaluator 评估 → Loss 归约 → Trial/Stage/Search policy 判定并提交。Predocker 发布派生坐标，不能替代预测证据。线程、daemon、资源调度器和回执只处理执行，不获得选样、接受或重发不明请求的权限。
6. **默认找可复用的工作，让生产者提前补位。** 在依赖可证明不变时优先复用常驻模型、稳定输入、中间特征及兼容的编译产物；分别定义失效条件和完成点。对 Evaluator 消耗的候选，Mutator 应能按搜索策略在同一有效父状态下多生产、限量缓冲和及时补位，不能因串行准备持续饿住 Evaluator。**新的评估结果被接受并提交为有效父状态后，旧父状态不再可用的候选退出派发队列**；不以评估完成、拒绝或试进阶段失败触发全局清空，也不把执行记录和仍可复用的准备结果一起丢弃。见[生产者—消费者合同](development/module_handoffs.md#proposal-supply)。
7. **从实际消费者验收，科学变化另记。** 至少用正常样例和能区分错误实现的对照，从公开入口核对下游读到的配置、对象和结果。分别标记配置预演、原生 CPU/GPU、端到端、性能和部署，不能相互替代。改变归约、采样／RNG、接受规则或后端科学定义时单独记录，不能以“接口统一”静默改变旧实验。

## Configuration and mutation ownership

The configuration migration is grounded at `09f0460feb733b4675923ee580c977c7f7423e13`.
The ownership contract below guides that work. Its implementation and acceptance
status are recorded in the [implementation ledger](architecture_convergence.md#configuration-and-mutation-boundaries).

| Configuration class | Owner | Examples and boundary |
|---|---|---|
| Task intent | Task/profile and stage | Inputs, optimization steps, scores, selectors, selected models and supported inference controls. `base.yaml` is the short entry point. |
| Environment | Environment config or local overlay | Interpreters, checkout/checkpoint locations, caches and execution resources. Published defaults remain portable. |
| Backend invariants | Adapter and checkpoint/model preset | Architecture dimensions, trained embeddings and training-only settings. Task files select a supported model instead of redefining its internals. |
| Current runtime state | Proposal/evaluation owner | Current sequences, structures, eligible positions, masks, token counts and resolved mutation budgets. Recompute these when the state changes. |

Hydra config groups organize composition; they do not make parameters private.
The selected-component boundary must validate public controls and reject
unsupported or contradictory overrides before constructing a model. Equivalent
controls can share a public name only when their semantics match; native
translation stays with the backend. A sampling count is not a mutation count,
and an inference recycle count is not an optimizer step count.

`component_config.merge_component_config` merges defaults and an alias before
resolving its interpolations into an independent snapshot. That is appropriate
for initialization settings, not for live scientific state. A config expression
referencing a mutable count does not become a proposal-time dependency after
this conversion. Pass current state to the runtime owner instead.

The mutation contract has one stage policy, `stages.*.mutation_num`, normalized
to a typed policy and resolved at each proposal. Supported intent is a
nonnegative integer, a percentage, or `all`; booleans, negative values and
nonintegral counts are invalid. Resolution uses the current eligible pool and
the selected-position cap, preserving shared Segment identity and the existing
fixed/locked/PTM/covalent constraints. Zero permits no point edits. The budget controls
eligible edits, not a promise that every proposed residue differs from its
starting identity.

For each resolved total, active mutators receive integer shares that sum to
that total. Give any remainder to the largest fractional shares and break
ties in stage order. An alias may appear once in the stage.

Backend-native joint or reconstruction operations need an explicit contract for
how they consume that policy. A joint sample cannot be made budget-compliant by
silently replacing some of its residues afterwards. Sample multiplicity,
trajectory acceptance and mutation-budget resolution remain separate owners.

`mutator.proposal_batch.count` limits composition draws, not mutation count or
native MPNN sample count. The default `unordered` batch mode uses canonical alias
order to settle equal budget remainders, then samples overlapping sites from
one equally weighted contribution per participating alias. The ordinary
trajectory retains stage order and its existing RNG path. `mode: stack` draws
one candidate; each subsequent MCMC alias sees the materialized sequence from
the previous step. Neither mode changes evaluator structures or acceptance.
See the [Mutator development contract](development/mutator.md) and
[CLI and acceptance](architecture_convergence.md#mutator-daemon-proposal-batch-v1).

User profiles may intentionally contain `???`. Preserve those missing values
until the actual case supplies them; validation must not invent inputs, scores
or defaults that change the scientific question. Validate only selected
components so unrelated backend assets can remain unresolved. Keep public
examples, saved configurations and CLI overrides aligned with the same
configuration boundary.

## Constraints that are easy to miss

- ESMFold2 may receive an unpaired target MSA via the existing homology input.
  The opt-in `preserveA3m` mode requires a wholly fixed chain and preserves the
  input A3M rows, headers and insertions; a separate paired MSA is rejected.
  `ipsae_min` is the minimum over both directions and all selected chain pairs.
  ESMFold2 chain pTM is derived from the prediction's PAE logits with a
  chain-length d0 and a maximum per-alignment mean; the diagonal of native
  `pair_chains_iptm` is a different statistic. These adapters do not establish
  that the optimized exact provider is active.
- Mol-1 (`mol1`/`mol-1`) defaults to automatic base/Constraint selection using the existing native family/client owner and strict protein/SITE/CONTACT/EXCLUSION translation. Config/durable identity freezes both switchable weights; each native client binds its actual selected model/checkpoint/source/references. Late input IR reselects per job; switching shuts down the old client, without clearing failure fences or retaining two local models. Real deterministic base → Constraint → base requests matched native coordinates/confidence exactly on the main integration tree; full recovery/service/performance qualification remains pending. See [Mol-1 usage](mol1_constraint.md).

- `RuntimeContext()` captures the active store; `reset()` replaces the facade's store without retargeting existing contexts. Use init/update/set methods, not registered public module assignments. This does not isolate native backend globals or make legacy concurrent runs safe.
- A frozen Input can contain mutable lists. Snapshotting at dispatch isolates caller inputs while preserving backend-expected types; it does not alter native inference or sample selection.
- StandardScores numerical/native values retain their existing shallow sharing semantics. Evidence has explicit clone/filter/merge rules. Equal metric names do not prove cross-backend scientific equivalence.
- Unaligned candidate groups remain evidence, not a new selection policy. Input seeds are observed values, not proof of backend RNG consumption or exact sample identity.
- Attempt identity, accepted revision and assessment identity differ. Same-step stage reassessment creates another observation without another accepted mutation. Rejected attempts and initial reference rejection must remain visible.
- Execution-stage observation does not enter backend runtime dictionaries. Native completion, observational failure and scientific acceptance are different statuses.
- Terminal audit is best-effort evidence, not a live checkpoint. Absence of a completed assessment does not prove no partial effect occurred; uncatchable termination may produce no current audit.
- Main-loop overlap evaluates serially and bounds outstanding CPU finalizations. Experimental candidate batch remains a separate subprocess-based search protocol, not unified GPU scheduling.
- `design.collection.CompletionPool` validates a finite generation before admission or dispatch. Job IDs remain unique across the pool lifetime, including failures and consumed results. A rehydrated job can be reconciled once using the owner's terminal admission proof, without execution; missing proof retains the unknown fence. Worker results must match the submitted job ID and generation and retain its input payload. These guards do not change collection selection, RNG or budgets.
- Explicit repeat seed increments by repeat index; missing seed derives deterministically from task/index; zero is invalid. Bare shared chain selectors are chain-first; `protomer:A` expands repeated A copies.
- `run --gpus` sends the composed config and planned repeat identities to one process per selected GPU. Each process owns its CUDA visibility and uses the usual repeat loop and run output lifecycle. CLI seed sampling happens once in the parent, before GPU dispatch. See [repeat usage](getting_started.md#repeat-one-configuration-across-gpus).
- `run --dry-run` stops before model execution; `--print-config` alone does not. Experimental candidate-batch dry-run still writes candidate configurations.

## Verification routing

Use affected-owner tests and real CPU boundary probes before broad checks. Decision changes require accepted/rejected history, CSV rows and RNG replay; evidence changes require clone/filter/merge and transformation provenance; resource changes require acquisition/cleanup faults and bounded scheduling. Native model, GPU, end-to-end and measured throughput claims need separate evidence and were not established in this change.

## P0 failure and cleanup protocols

- DPLM and RAPiDock freeze each request once. A lost, malformed, mismatched or
  unmaterializable response after send is `RequestOutcomeUnknown`; neither a
  daemon restart nor a cache hit may bypass that fence. DPLM does not draw a
  replacement seed. This adds no cross-process DPLM bank/cursor recovery.
- Socket inference likewise treats partial-send failure and unproven response
  identity/materialization as unknown. Explicit pre-execution server rejection
  remains a known failure. Collection propagates unknown exception chains to
  the durable owner instead of publishing a failed terminal job.
- `ResourceOwner` keeps per-resource `CleanupRecord` receipts and returns a
  `CloseReport`. Failed references stay reachable; ordinary repeated close
  does not retry them. Only an explicit `close(retry_failed=True)` does.
  A concurrent close reports draining, never successful release. Startup and
  run scopes preserve the original exception and attach cleanup diagnostics.
- Native refinement and NA-MPNN retain inner owners after cleanup failure.
  DPLM/RAPiDock clear process handles only after owned process-group exit.
  Cleanup is called outside lifecycle locks. Cleanup receipts prove adapter
  completion, not unmeasured GPU allocator release for every backend.
- The CLI retains raw artifacts if cleanup is unresolved. Durable prediction,
  Score, collection and control receipts remain separate; journal identities,
  RNG and charged attempts remain authoritative. Files, futures and logs
  cannot authorize replay. Arbitrary cross-version checkpoint migration and
  all-backend recovery are unsupported.

The release CPU suite includes protocol fault injection, raw-only Score
recovery and child-owner cleanup checks. Native scientific qualification and
deployment evidence are recorded for the exact release separately.

## Configured search limits and budget snapshots

Configured native branching stops normally when its `search.proposal_cap` is
exhausted, even when deduplication or scientific rejection leaves fewer than
`search.max_evaluations` scored members. `steps` remains the evaluation-budget
fallback, not a generation limit. Set `search.max_generations` explicitly:
generation zero is the evaluated root, and a limit of 12 prevents generation 13.
`null` preserves an unbounded generation count; zero evaluates the root only.

`astrolabe run --finalize-run RUN --finalize-output DIR` derives a budget-stop
beam from a terminal, drained configured refinement journal. The source run is
read-only; the separate output binds its checkpoint and completed measurements.
It does not resume the old policy, migrate a checkpoint, rerun a model or change
an original failed provenance to completed. `--dry-run` validates without
exporting. Missing, corrupt, pending or unknown evidence cannot be finalized.

## Scientific restoration and initialization protocols

Runtime contexts retain an immutable run identity. Old explicit stores remain
readable; pipeline/legacy-global operations reject an inactive store. Legacy
snapshots remain live-object projections and now validate their run/topology and
materialize the entire restore before writing any scientific field. Failed
capture does not leave an active context behind. The existing typed decision
state retains attempt, accepted revision, assessments and rejection history;
mutation acceptance and stage entry still commit separately.

Configured refinement checkpoints DPLM prefetch, pore activation and RFD4
feedback state in its original Runtime at proposal boundaries, including
consumption by rejected proposals. Recovery validates prior proposal receipts
before initialization and restores all selected projections before new mutation.
Missing/stale state cannot authorize continuation; unknown stays unknown.
An explicit top-level `root_prediction_receipt` can instead import a verified
original raw-only `evaluate/0` (generation/step 0, no parent) into **one fresh
isolated fixed-request run**, through `astrolabe run`. This is not checkpoint
migration. Preflight binds original config/protocol/assets and initialized
Candidate/System (including template/MSA content), sequence, assembly and seed;
only loss configuration and the stage's derived score expression may differ.
Unsupported evaluator assets or incomplete/corrupt evidence fail before model
loading, without inference fallback. Mutator/objective assets are not prediction
assets. The new run copies only reachable raw/RNG blobs and raw sidecars, keeps
their original hashes, and saves the exact source receipt under
`.prediction_workers/imports/`. Its new raw receipt has a
`root_prediction_import` provenance bridge and `inference_count: 0`; original
worker/timing metadata describe the historical inference, not new work. Score
and its receipt belong to the new epoch. Child jobs still predict normally.
Set this individual field to the absolute original
`.prediction_workers/receipts/<hash>.json` and choose a new output/task; do not
set `search.resume`. Old journals, checkpoints and unknown fences are untouched.
DPLM requires `response_cache=false` for this durable profile. Predocker bank
projections alone do not cover dynamic-site/sidecar state, so configured durable
refinement rejects predockers before initialization. The legacy trajectory,
pre-update stacks, dynamic stages and live poses retain their existing live-only
or explicitly qualified portable boundaries. No arbitrary checkpoint migration
is provided.

Initialization proof and current residency are separately observable.
Partially failed pipeline/model initialization cannot be retried by ordinary
access. A process-level PyRosetta owner verifies actual native readiness and
binds options, params contents, version and database location. Conflicting
explicit requirements fail; external initialization is unattested. Provider
activation/reset cannot erase applied patches or a poisoned process.
MSA entries publish only after complete loading. Score extraction binds working
sequences, dynamic sites, complete loss parameters and raw score contents
(including referenced structure bytes) to its run. Cached mappings are copied
for callers. Live poses and other values without a complete content codec bypass
this cache; array subclasses such as masked arrays require an explicit codec for
durable snapshots. This cache is not a durable Score receipt.

Initial DEBUG reuse requires `DEBUG=1`, an explicit stateless evaluator contract
and unchanged global RNG across the original evaluation. It binds implementation,
configuration, input and RNG identity and revalidates output structure contents.
Only raw results are cached; hooks and finalization still run on a hit. Unbound
legacy pickle files are ignored. First-party SequenceEvaluator declares this
contract; native/generated-coordinate backends do not. DEBUG remains an optional
shortcut, not a checkpoint or native RNG recovery mechanism. Cache publication
failure does not invalidate a successful evaluation.

Lazy native owners publish usable values only after construction, registration
and readiness binding complete. Access during construction or before readiness
fails, including the interval after the factory returns its object.

Posthoc collection binds input contents and derivation configuration. Records,
per-derivation outcomes and run completeness commit in one DB transaction;
PARTIAL is retried and successful independent derivations are reused.
Filter/export/archive completion is defined by the final content manifest;
multi-file promotion can remain PARTIAL. Original errors survive cleanup/proof
write errors. Backend adapters retain failed cleanup handles; shared Proton
requires one resource scope. Vendor training recovery is unchanged; only
reachable Proton fork-pool and Squashfs lifecycle boundaries were repaired.

## Proton integration boundary

`proton_pottsmpnn` / `Proton-PottsMPNN` are lazy, protein-only joint sequence
mutators registered through the existing factory and merged component defaults.
The persistent external runner also supplies fixed-context pH state scores;
private and explicitly shared runners attach to the active `ResourceOwner`.
Standalone posthoc callers still close their own runners. Raw extended tokens,
centres and native energies remain mutation evidence, not prediction confidence.
`ph_sensitive` and `ph_core` register through the existing loss loader. Posthoc
`proton-states` and `proton-parity` are explicit opt-in commands, not automatic
scientific acceptance. Patched source and external checkpoint/EV6 assets have
separate provenance; see [installation](proton_installation.md) and
[pH interfaces](ph_sensitive_design.md). No AF3 implementation is changed here.

`vdm_pair` and `vdm_proton` use the same native factory/selection boundaries.
The former searches natural pair geometry and supplies a fresh preview/role
packet; the latter consumes those validated roles for local Proton redesign.
Root site-map identity, fixed pair/target positions and the shared mutation
budget remain scientific inputs, not an opportunity to reuse stale previews.

Stage aliases divide each resolved mutation budget by largest remainder, with
stage order breaking ties. A vdM `ProposalInfeasible` is recorded as one
rejected attempt before evaluation. The serial loop records the rejection in
`scores.csv` with a blank candidate score and keeps the last accepted state.
Native refinement records the same rejection reason in its proposal journal.

The Proton request carries both the source structure's chain sequences and
the staged working chain sequences when pre-update is active. When the
resource broker is enabled, the Proton child owns load and compute admission.
The parent's readiness check binds the child PID and epoch to the broker's
resident model and resolved device. An ambiguous issued request quarantines
the runner until its owner closes it.
The qualified geometry and role helpers are retained rather than replacing
the current orchestration or Proton resource ownership.
The surface selector accepts explicit `core_cutoff`/`surface_cutoff` SASA
values in A^2. The vdM task selects its historical 20/40 values explicitly;
omitting them preserves the current defaults for unrelated tasks.

`ph_binding_endpoint` exposes raw local-His three-system S/P differences for
Proton H, ref2015 and fa_elec. Explicit frozen residue masks and disjoint
physical chain lists define the compared systems. Proton canonical reference
tokens are installed before encoding; Rosetta uses isolated, fixed-backbone
local repack/chi-minimization with matched bound/free seeds. Normalization and
metric combinations stay in existing `loss.expression_terms`. Archived-table
and same-saved-pose readout parity is distinct from new live model/relaxation
or end-to-end optimization qualification; none implies experimental pH efficacy.

## Opt-in refinement pipeline (r58 validated)

`search.execution.async_mutator` runs a cooperative, single-live-proposal
continuation: main prepares and applies scientific state/RNG; only a frozen
remote transport waits off-thread, outside LegacyContext activation. Local and
borrowed main-thread model owners keep synchronous fallback. Runtime's ordinary
issued/result/RNG journal also owns suspended calls; interruption is not replay
permission.

Positive `score_queue_size` separates Score waiting+running capacity from the
bounded prediction/raw-holding producer lane. Durable raw verification releases
prediction execution; full Score applies nonblocking, bounded handoff pressure.
Final evaluation still waits Score and ordered publication. Pending evaluations,
including completed unpublished suffixes, are capped at `in_flight +
score_queue_size`. Recovery replaces process-local stage occupancy with a new
credit-epoch snapshot; paid receipts remain authoritative. The closure-reuse,
async-mutator and separate-credit switches default to false/false/0.
The D5056_D15 workload passed exact candidates, structures, complete Rosetta
scores, selection and continuation RNG across six native runs. Staged proposals
and bounded credits were observed; Score's active peak remained one. Two
unprofiled repeats per version showed 2.29% lower mean CLI time, below the
predeclared 3% benefit threshold. Numerical equivalence and measured scheduling
behavior therefore have stronger evidence than a general throughput claim.

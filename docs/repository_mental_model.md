# Repository Mental Model

Native installation of the combined `protein,alphafold3` selection is owned by
`scripts/install.py` and the existing resumable host environment installer.
`config/third_party_envs_native.yaml` owns its dependency pins. The launcher
consumes a `backend: native` command profile by executing the declared Python
directly with the profile environment; no model, proposal or search owner is
replaced. Native setup records installation separately from GPU inference
qualification; see [the installation guide](getting_started.md#install-without-containers).

**Astrolabe 统一的是一次设计中各步骤交换的对象、允许的操作和提交规则，不是把不同方法改成同一种算法。** 同一个任务可以选不同的模型、结构方法和搜索策略；换执行位置不应改变这项实验，换科学方法则必须显式改变有效配置和结果来源。架构页定义职责与不变量；[逐模块路线](development/module_roadmap.md)定义交接顺序；模块文档定义方法和兼容条件；[实施台账](architecture_convergence.md)记录运行证据与未完成事项。

**实际科学执行的 owner：**`design/native_mutation.py` 执行有序提案、预算和编辑应用；
`design/native_flow.py` 执行初始化、单步推进和最后接受态判断；
`stage_transaction.py` 执行阶段入口、重评估与回退。三者使用 typed request/result，
`run.py` 的旧调用名只向这些 owner 转发，不再保存第二份科学实现。
`design/native_core_prediction.py` 核验实际 `CoreEvaluation` 的请求、状态集合和 canonical
`Scores`；原始条件、dispatch receipts 和样本身份先保留，再交付数值消费视图。
`evaluator: []` 是无预测的候选来源路径，不构造 SequenceEvaluator 或虚构模型样本。
Mutation 接受和阶段提交仍分开：阶段入口失败不能撤销已接受的编辑。

Loss 注册项显式声明实际返回作用域：按复合物键返回的映射为 `object`，
跨对象计算后返回的系统标量为 `aggregate`。这不是根据方法名或
`supports_oligomer_specific` 猜测的作用域。单位没有证据时保留原生 `unknown`。
表达式启动预检根据配置的 Loss 类型检查该作用域：`aggregate` 项必须按别名
引用，不能添加复合物前缀假装存在逐复合物结果；错误配置在运行前给出新写法。
缺键和显式 `None` 都是 unavailable；非标量、非有限结果和执行异常不作为数值零。
依赖缺失项的必需目标不能继续计算，定义中真实的零仍有效。作用域迁移并不代表
所有外部程序、物理能量或原生模型样本都已取得数值资格。

Loss 的当前请求由运行中的设计流程确认；脱离在线流程后，计算和阶段表达式
沿用 `Scores.bind_loss_input()` 保存的绑定，不从历史分项推断。默认 Loss 引用
只读当前请求，显式历史查询也不能更换候选。覆盖不全时，已测对象及其子集
均值保留在测量记录中，不把子集均值交给历史最优或差值计算。
见[回放和适用范围](architecture_convergence.md#loss-request-20261213)。

消费者先确定本次测量的对象、来源与状态，再取值。配置式评分和 Beam
用 `losses.base.project_loss_context` 投影已测分项；新 Beam 记录核对候选、
系统、请求和总分。新评分请求在不可变输入中声明是否必须有 Loss 收据；
必需收据遗失不能降级为旧格式，旧扁平记录不补造绑定。决策历史随 assessment 保存定义：
有证据表明分项或目标定义变化时，不跨定义算差值、沿用历史最优或直接比较目标。
结构选择器不能凭文件路径相同跨请求复用。离线记录用 CSV 原始行区分重复 step，
只有 step 的结构不能分配给其中任何一行。
见[逐模块范围与联合验收](architecture_convergence.md#score-consumers-20261213)。

<a id="design-model"></a>
## 设计对象、证据和提交

以下是模块长期遵守的边界，不要求新增同名类、进程或调度层。现有入口和例外见下方源码导航及模块文档。

| 对象或操作 | 谁负责、下游能依赖什么 |
|---|---|
| **设计对象**：protein/dna/rna/chemical → segment → protomer → complex → system | Core 定义稳定 Segment 和具体 Protomer 的引用；System 收集多个 Complex。共享 Segment 可以出现在多个具体分子副本中；共享序列不表示共享坐标、样本或测量。Selector 负责按明确层级和结构来源选出对象，不决定模型如何评分或序列如何修改。 |
| **工作候选**：初始输入，或基于某份父状态的编辑、概率或联合序列–结构提案 | Initializer/Mutator 提供起点或提案，Predocker 产生有来源的派生结构。本次工作序列、派生结构和父状态分别可寻址；产生候选、修改工作副本、提交新父状态是三件事。 |
| **观测与测量**：某次模型调用的结构、置信度、原生统计，以及从声明输入计算的指标 | Evaluator 和其他证据生产者发布自己的观测；Score 计算可从明确证据得出的指标。发布时区分作用域、对象/轴、单位、方法与样本归约；文件路径是交付地址，不是证据身份。Loss 将测量绑定到阶段目标，不负责补造缺失观测。 |
| **搜索与提交**：何时产生/评估候选、比较谁、何时提交 | Trial/Stage/Search policy 拥有预算、随机和接受语义；提交 owner 持久化接受的修订、拒绝尝试和阶段重评估。相同序列可对应多次独立评估；同一次评估返回也不等于接受。 |
| **执行与恢复**：模型常驻、GPU/CPU 放置、等待、缓存、回执 | 执行 owner 交付请求的实际结果或执行状态，并按原请求对账；调度器不选择科学结果。访问缓存、切换执行方式或恢复时，须能区分可用结果、尚未提交和执行下落不明。已验证的证据可重新消费；是否重发执行请求是另一个决定。 |

**生成模型扩展方向（2026-12-05，待实施）：**建立生成模型共同父类及骨架、序列、序列–结构联合生成的能力合同，使模型按已验证能力复用于 Initializer、Mutator 或结构处理角色；角色不复制模型 owner、搜索或预算。联合序列–结构不得拆配，结构生产者和样本通过统一 alias 引用；不同产物类型及来源仍保持独立。当前 RFD3、DPLM、RFD4 入口和跨角色待办见[Initializer 盘点](development/module_roadmap.md#initializer-实际入口与生成能力盘点2026-12-05)，结构集合的选取规则见[引用合同](development/module_handoffs.md#references)。

序列 Initializer 的 `aa_set`/`x_mix` 和 XMix Mutator 共用逐位点采样实现，
各自仍拥有位点、字母表和 RNG：未配置 X 比例时不抽 Bernoulli，显式零仍抽取，
两种模式不可当成随机数消耗相同。

**多 Mutator 目标方向（待实施）：**由各 Mutator 控制是否读取上游工作序列；每个 Mutator 先形成实际突变方案，不先跨 Mutator 平均概率。系统不预分配位点；用户需要指定范围时使用 Position Selector。线性组合中前面已突变的位点不再给后续 Mutator 突变，池中重叠的方案随机选一个。缺少可比评分时不自动跨模型排名。重复拒绝降权默认关闭；显式启用时配置衰减系数和窗口，只统计同父态完整方案或组合的确定性拒绝，不直接归罪单个突变。高熵 cutoff 默认关闭，使用真实分布的自然对数熵，缺少真实分布时明确报错；启用后只排除超阈值的独立位点，不可拆联合方案含超阈值位点时整份拒绝。不能把这些决定当成现有路径均已实现；差异及迁移边界见[Mutator 盘点](development/mutator.md#mutator-proposal-direction)。

重复拒绝降权目前只在普通轨迹的单 MCMC/XMix、`pool`/`realized`、多份
完整序列样本路径可用；其他模式启动拒绝。窗口计已评分的 mutation 决定，
只对同父态完整方案的确定性拒绝累计；批次准备时冻结历史和权重，已准备
的 draw 在恢复时沿用原游标。结构联合、多 alias 及原生执行中崩溃尚未验收。

**Beam 评价流水线方向（2026-12-05 提出，部分已实现）：**在既有 Search/Trial 和资源 owner 中，让不同候选的 CPU 准备、GPU 前向及 CPU Score 重叠；资源和后端资格允许时一张 GPU 可执行多个请求并及时补位。保持候选身份、预算、Beam 选择与 unknown 围栏；是否自动重试及次数仍待用户决定。源码缺口、各 owner 和验收条件见[待解决清单](development/10_evaluator_unification_remaining.md#beam-evaluator-open-work)。
普通 Beam 的冷热恢复、同父候选的有界供给和双端点 CUDA 租约已有分开实测。
队列上限只约束存留及在途工作，不改变原生每请求抽样数；
组内各成员保留独立调用和来源，组只提交一次候选评价。
[实施台账](architecture_convergence.md#six-package-architecture-integration-2026-12-10)
区分上述资格和仍未验证的模型/执行组合。

BioEmu2 的 daemon 共享声明与冷启动接线已沿真实 configured Beam 验证一个 root
及两个不同子候选。三次评价均用 repeat seed 17；在一次合成控制中观察到后续
候选 CPU 准备与前一候选 infer 租约重叠，并保持有序交付。设备 infer 峰值为一。
这一结果不证明同卡多 infer、CUDA kernel 重叠、吞吐提升或崩溃恢复。首次要求的
不同 seed 候选不符合现有单 root/fixed-seed 合同；两次控制及失败记录见
[Beam 验收记录](architecture_convergence.md#bioemu2-configured-beam-cold-start)。

### 分子身份层级与兼容边界

`core/identity.py` owns `SegmentRef(name)`, `ProtomerRef(complex, chain)` and
`ResidueIdentity(protomer, position, segment, segment_position)`. Both residue
positions are 1-based; the legacy index-map payload remains 0-based half-open.
`design/types.py` owns the immutable graph:

```text
System.complexes -> Complex.protomers -> Protomer.placements
                                             |
                            SegmentPlacement.segment -> SegmentRef
System.segments ------------------------------+
Candidate.assignments -> Assignment.segment -> SegmentRef
                       Assignment.value -> SequenceEntity(kind=protein|dna|rna)
                                           or Chemical(kind=chemical)
```

A Segment identifies an interval independently of its current sequence and
coordinates. An allowed bounded-length reconstruction retains its Segment
name and changes its interval mapping; it does not create a new molecular
copy. A Chemical is a leaf graph, not an assembly level. Its placement has one
logical molecular site; the letters in a CCD ID or SMILES are not residues.
For RF3, the [validated ZBV path](architecture_convergence.md#tmp15-rf3pocketv1--zbv-cpu-preflight-2026-12-09)
binds the folding input's CCD tables to a matching fixed-ligand conformer.
The worker reads that CIF component and explicit bond endpoints; the output
adapter checks the native connection without rewriting the ligand identity.
A Protomer is one concrete molecular copy. A Complex is a stable ordered
assembly of those copies. A System is a collection of Complexes (a single
complex is the one-element case). `System.complexes` is derived from the sole
stored placement topology, not a second topology to update independently.

| Existing term | Explicit decision and runtime consumer |
|---|---|
| `polymer` | No hierarchy level. `SequenceEntity.kind` is the tagged protein/dna/rna leaf value; Chemical is the fourth leaf. Native "polymer" predicates may still group those three sequence kinds. |
| `segment` / typed `variable` | Stable shared interval name. The mutable parser's Segment receives `SegmentRef` on its first manager registration. Aliases, selector spans, typed assignments, proposal sites and MPNN synchronization use that same name. `variable` remains the v1 wire field. |
| `occurrence` | A Segment placement on a concrete copy, **not** a whole Protomer. Canonical class `SegmentPlacement`; its old fields identify the complex, chain, shared Segment and interval map. |
| `protomer` | Canonical `design.Protomer.identity` is `ProtomerRef(complex, physical_chain)`. The old parser `Protomer` and configuration `seqs.A` remain mutable **design templates** at the legacy boundary, not an alternative scientific type graph. |
| `chain` | Coordinate/transport label inside a Complex. In config `AAB`, native chains A/B are separate copies of template A; chain C is a copy of template B. A bare chain letter is never globally unique. |
| `component` | In the old parser, a template-local Segment slot, possibly an alias of another slot's Segment. It is not an extra containment level. `AtomName.component` remains a chemical residue/CCD identifier. |
| `assembly`, `oligomer` / `oligo` | Complex identity at the one legacy configuration bridge. Existing concatenated-template syntax, score keys, native chain labels and durable fields remain readable. There is no new Assembly/Oligomer class. Arbitrary named-complex config syntax is not introduced. |
| `domain` | Not a biological hierarchy level. The old typed mutation domain is now `EditSpace`, retaining fixed tokens/atoms, allowed values and length bounds. Biological domains can be named Segments; no extra Domain entity is created. |
| `complex` | Stable assembly of concrete Protomers; `Subject.complex` projects its v1 `assembly` field. Candidate publication and StandardScores evidence group placements through this graph. |
| `system` | Multiple declared Complexes sharing Segment definitions and one Candidate assignment, never a synonym for one native model input. |

`translate_legacy_state()` is the explicit mutable-config → immutable-graph
boundary. Sequence, Segment and Chemical constraints retain their existing
owners. `serialized_type_tag()` is the sole wire-name translation shared by
content identity and `DataclassCodec`: SequenceEntity/SegmentPlacement/EditSpace
retain the v1 Polymer/Occurrence/Domain tags. Their old Python imports are
aliases to the same classes; first-party scientific consumers use the canonical
names. No historic paid request is renamed just to change vocabulary. This
codec compatibility is not a claim of arbitrary cross-version run recovery.
The numeric-tree persistence owner also recognizes `SegmentRef` as an explicit
leaf: it stores only the stable name and decodes that name back to `SegmentRef`.
Ordinary MCMC and both PoreBlocker preparation branches retain typed references;
existing v1 numeric-tree envelopes and design class tags keep their encodings.
`molecule_kind()` maps the structural reader's `ligand` and canonical `chemical`
to the same chemical leaf, alongside the existing CCD/SMILES encodings.

For selectors, `identity: protomer` addresses a physical copy using `complex`
and `chain` filters; `identity: segment` synchronizes the shared interval.
The old `identity: chain`, `protomer=` filter and `protomer:A` token retain their
documented **template synchronization** behavior at compatibility entry points.
They must not be interpreted as concrete-copy references. A physical-copy
mutation selection that differs between copies of a shared Segment fails;
callers must explicitly request Segment synchronization or use independent
Segments. `identity: complex` still cannot be projected into a mutable template
mask. Chemical atoms need an explicit atom map, not inferred residue positions.
For `complex` and physical `protomer` identity, required ligand atom mappings
cover the explicitly selected copies. Only `chain` and `segment` expand that
requirement to other copies sharing the selected template identity. An explicitly
selected but unmapped copy must not disappear merely because it yielded no sites.

Verified residue score axes now publish v2 ordered maps with canonical JSON
address labels, input tokens and placement provenance. Explicit residue-shaped
ScoreContributions, and verified confidence arrays, use that producer only when
the actual evaluation input observations match the Candidate's ordered physical
chains, molecular types and full sequences. Missing or conflicting observations,
including same-length ADK/VDK inputs, leave the arrays as `legacy_position`.
Confidence arrays additionally require an explicit matching `residue_order`;
their length alone cannot establish an axis. Selector
`measurement_selection()` checks the declared Complex, Segment mapping and
input sequence before creating a typed measurement mask. Measurement
materialization subsets both labels and identity entries. Unmapped native axes
and historical aggregate per-template scores stay explicitly unmapped; equal
sequence strings or equal array lengths cannot establish copy/sample identity.
The optional `CoordinateLabel.resolve()` accepts issued-input residue indices;
author-numbered coordinates must first use their explicit label-to-site map,
as the sample-confidence consumer does.

CPU evidence and remaining scientific boundaries are recorded in the
[implementation ledger](architecture_convergence.md#scientific-identity-hierarchy).

### 设计新接口时先定位变化

1. **只换了对象或用途**：新增输入选择、结果引用或配置组合，复用已有方法；一个名称不应同时编码测量、靶点角色和目标函数。
2. **换了求值方法、模型能力或输入限制**：在对应能力/方法 owner 增加可声明的变体。共同接口保留可比较部分，不把只有某后端支持的条件变成无条件通用，也不把两个不同物理量压进同一个含糊的名字。
3. **换了采样、跨候选归约、目标或接受条件**：由拥有该语义的 policy 处理，换版本或显式选择。执行并发、缓存命中、格式转换和观测代码不得代为修改这些决定。
4. **只换了运行方式**：在执行 owner 实现；只有实际入口证明请求、选样、浮点口径及提交行为保持约定，才可称执行替换。若后端、权重、精度或并行归约会改变定义或数值合同，则不是单纯搬设备。

**判断模块是否能交接，沿消费端回查。** 它必须能说明依赖哪份候选、哪个生产者、已知什么、何时可读及何时失效；还要能区分调用成功、候选得分可用、搜索接受三种结果。详见[跨模块交接合同](development/module_handoffs.md#artifact-contract)。

## 当前调用链与源码入口

评分合并以每个 `(assembly, metric)` 的最后一份发布替换所有旧 scope；同一发布
的摘要与位点量可以共存，原生样本保留明确身份。Confidence 选区使用观测自身
的行、列轴；旧映射不能覆盖 canonical 轴。Loss、快照和表达式标量共享显式单位
换算，原始 percent provenance 保留。归档 request 身份通过 `ScoreOrigin` 恢复。
同次发布的 protomer 残基观测优先供 hotspot 使用；单链唯一无标签数组只保留
旧位置语义，不生成 canonical 轴。PAE 摘要可消费与本次发布及结构匹配的完整
sidecar；结构来源随 artifact 保存，未知或跨请求来源不得补齐。合并保留的
protomer pLDDT 按来源单位换算，防止新摘要的 fraction 单位套到旧 percent 数值。
附加 producer/invocation 不改写结构来源；hotspot 的单样本判定按当前指标
的 producer/request 排除双方已知且冲突的历史记录；任一方对应字段未知
都不能据此排除该记录，仍保留多样本的保守拒绝。
混合来源的观测记录保留已有 request/publication。验收和撤回的旧 PASS
范围见[最终来源绑定修复](architecture_convergence.md#scoped-score-final-binding-fixes)。

数值评分的唯一 owner 是 [`evaluators/scores.py`](../astrolabe/evaluators/scores.py) 的 `Scores`：整体、逐残基/原生位点、残基对分别存储，结构位于 `artifacts`。`CoreEvaluation.scores`、Loss 和阶段读取共享这个合同。旧 `StandardScores` 仅为弃用导入别名，旧字段仅做委派投影；不再有第二个扁平存储类。原生轴可以是 residue/token/atom，未验证标签保持缺失，原生分布的辅助轴保留。详见[合同与迁移边界](development/08_evaluator_score_execution.md#canonical-scoped-scores)及[本批验收](architecture_convergence.md#scoped-score-migration)。

Mutator 的 Predocker 准备范围由各适配器决定：tied MPNN 包括负设计状态，
LigandMPNN 排除它们。变换坐标及部分 assembly 合并都会使派生 view 的旧 poses
失效，原始 Evaluator evidence 保留。Trial 恢复依赖 Runtime RNGReceipt 和 draw
游标；本地 composition RNG 仅留在 proposal-only 诊断中。对应审查复跑见
[普通 Trial 组成回放 harness](../verification/trial/composition_replay.py)。

架构收敛以 `b537b8a` 为基线，合入 `2a8b72a`；后续运行时整合保留了本地验收的 `25a2b3a` 和共同发布树 `261b240` 的来源。引用旧验收前核对当前提交、[运行时验收范围](adaptive_runtime.md#qualified-release-boundary)和[实施台账](architecture_convergence.md)，不从目标合同推断当前代码已支持。

`config/configuration.py` also routes explicit typed search to `design/`, whose durable
raw/Score receipts and scientific identity checks own recovery. The observational
`execution_audit.json` described below remains a separate artifact; it cannot
authorize replay of an uncertain inference request.
The ordinary synchronous `proposal_batch` Trial can explicitly select
[`recovery.mode=durable`](architecture_convergence.md#ordinary-trajectory-recovery)
for the supported CPU owners. It keeps the same accepted-successor policy and
uses Runtime to bind an evaluator invocation or proposal refill to its work,
input, result and RNG. The selected continuation binds the shared Segment
candidate, Decisions, stage references, proposal cursor and Predocker cache.
The trajectory checkpoint keeps generated-structure publication records, but
rebuilds pipeline settings from the verified configuration and Trial scratch
state from its producers. Missing committed evidence rejects continuation
with its original boundary and a restore action by default. The explicit
`recovery.reevaluate_missing=true` policy permits one linked new attempt for
a missing completed result only when the Evaluator declares deterministic
recovery. The former SequenceEvaluator is retired; selecting no evaluator
for sequence-only loss does not authorize another inference. Do not assume
a native backend declares deterministic replay. Original
records, input, seed, budget and unknown fences remain intact, and the new
response has distinct invocation identity and explicit provenance. This does
not migrate checkpoints across versions. See the
[boundary and consumer inventory](architecture_convergence.md#trajectory-recovery-boundaries).

Run logs provide human diagnostics. `execution.json` summarizes attempt IDs,
statuses and failures. `execution_audit.json` records observed evaluation
invocations, stage transitions, cache reuse and observation errors. Neither file
decides whether a scientific call can be replayed. The Runtime attempt record
owns request binding, budget charge, result and RNG receipt. Named candidate
checkpoints own accepted sequence, Decision history, stage references and
proposal state. They share a Runtime store but have separate recovery roles.

Only a Runtime created with a durable root persists these records. The ordinary
native path defaults to process-lifetime state. Ordinary trajectory recovery
uses `OUT/.trajectory/journal.sqlite` only when `recovery.mode=durable` is
selected. Read its committed attempt statuses with
`Runtime.inspect_attempts("OUT/.trajectory")`. That public inspection API
does not create an execution owner or invoke a model. It reports on-disk `issued` separately from `unknown`;
recovery treats a missing terminal receipt for either state as unknown and never
resends it. Reconciliation requires the owning component's matching request
binding, result and RNG proof. See [Runtime attempt semantics](development/08_evaluator_score_execution.md#runtime-调用账本与轨迹检查点).

`search.algorithm` is the sole search selector: `sequential`, generic `beam`,
`protein_beam` and `rna_beam` select their existing scientific adapters through
fixed lazy imports. `feynman_kac` and `mcts` select distinct algorithms in the
same configured-refinement owner: Feynman–Kac carries a weighted particle
population and systematic-resampling ancestry; MCTS persists a UCT tree and
requires serial one-at-a-time expansion. Both retain the shared evaluator,
mutator, weighted score, budgets and coordinator. No mutable search registry or
string factory lookup remains. Old `branching`/`owner` configs must follow the explicit
[migration table](developer_guide.md#search-algorithms); new configs and receipts
save only the algorithm. Read-only finalization interprets historical selectors
at its own boundary and preserves source routing and scientific identity;
this does not migrate historical journals. All execution paths retain
`coordinator.drive` as the single ask/admit/checkpoint/perform/tell loop. The
[batch-3 acceptance ledger](architecture_convergence.md#feynman-kac-mcts-batch3)
records the bounded CPU behavior and remaining recovery/provenance limits.

```text
CLI / Hydra -> Astrolabe.run -> run_repeats -> _run_pipeline
  -> fixed owner registry + DesignState (shared Protomer / Segment graph)
  -> shared named-file structure references
  -> initializer (sequence_sampling / from_mutator / generator)
  -> mutators / LossEngine / StageManager / evaluators / reference selection
  -> isolated outgoing Input -> evaluator -> Scores (overall / per_residue / residue_pair; artifacts separate) + invocation evidence
  -> derived structure hooks -> DecisionScoreContext -> Decisions
  -> separate StageTransaction / gate / reassessment
  -> compatible scores.csv + provenance.json + observational execution_audit.json
```

| Change | Owner | Main invariant / validation |
|---|---|---|
| Environment preparation | `cli.py`, `runtime/runtime_usage.py`, `config/environment_plan.py`, `scripts/install.py` | `setup --command` passes the command's effective configuration to the same dependency planner as `--task` and `--config`, before model initialization or output writes. Setup JSON and installation use the same host recipe selection after site interpreter and asset overrides. TurboAb selection belongs to the AF3 evaluator and its FASTA path belongs to the site environment. Active direct HOLE Loss terms share `hole_assets.py` across planning, Doctor, startup and scans. Selected RNA secondary losses declare the Python provider used by scoring. The shared Torch/JAX lock and explicit SIF parent govern image additions. [Verify declared dependency closure and configuration coverage](../.agents/skills/verify-setup-dependencies/SKILL.md). |
| Run registry / identity | `core/global_config.py`, `core/runtime_owners.py` | Holds a fixed set of typed owner references and read-only run identity only. Reset swaps the active registry; an existing `RuntimeContext` remains bound to its registry. Module-level compatibility access stays process-scoped; no concurrent-run guarantee follows. |
| Domain-owned run state | `core/runtime_owners.py`, `design/state.py`, `core/nonstandard_residues.py`, `core/folding_input.py` | Design graph, mutation policy, input conditions, PTM aliases, ligand aliases, custom CCD, initializer references, resource paths, components and decision/current-run/selector state remain in their owning domains; they are not flattened into `global_config`. |
| Shared design / edits | `core/protomer_config_parser.py`, `design/state.py` | Object identity, pending vs accepted, pre-update rollback and locked/fixed/PTM/covalent constraints. |
| Initial construction / references | `initializers/{config,registry}.py`, `config/mutator_config.py`, `config/structure_references.py`, `core/reference_selection.py`, `core/runtime_owners.py` | Three mechanisms only; sampling parameters are not algorithms. The initializer owner stores named files and structure references (not a runtime `structure_start` owner). One migration boundary translates old config and sampling interpolations, discarding only inactive default structure fields. Startup and factory share the effective MPNN variant selection. Every shared reference path/cache read validates the current sequence policy; unused references stay lazy. Generator post-Mutator composition is explicit. See [contracts](developer_guide.md#42-initializer) and [acceptance](architecture_convergence.md#canonical-initialization). |
| Selector | `selectors/{spec,selection,utils,structure,preparation,registry,requirements}.py` | [Consumers determine identity projection](development/09_selector.md#selector-consumers): complex retains physical Sites, public chain means design protomer positions, segment means shared Segment offsets. Mutator receives protomer masks; Loss indexes physical score/coordinate axes; search retention consumes scored candidates. Only sibling supply and recovery preflight consume `parent_bound`; neither is a cache of final selections. The runtime can [reuse preparation for verified representative structures](development/09_selector.md#代表坐标跨迭代复用), not select a previous sample or copy its scores. For [confidence Loss](development/09_selector.md#selector-loss-evidence), `source: sample` binds original coordinates and verified axes within one native sample; omitted source keeps the existing evaluation view. [Pore scans](development/09_selector.md#hole-selector-scan-binding) follow coordinate evidence, references and effective HOLE settings, not the step alone. Startup and environment planning resolve both sides and their callable backends without evaluating the selector. |
| Prediction / evidence | `core/folding_input.py`, `evaluators/{scores,evidence}.py` | Isolated outgoing transport graph; numerical and evidence fields merge separately; unknown sample alignment stays unknown. |
| Unified evaluator API | `core/evaluation_conditions.py`, `evaluators/{base,contract,registry,scores}.py` | `CoreInput` retains `Input` identity. Typed conditions are projected before dispatch; unsupported required conditions reject, while optional unsupported conditions return explicit receipts. `Scores` owns numerical scopes and separate artifacts; legacy fields and persisted envelopes are projections/translations. Explicit sample Loss reads canonical native observations and their original coordinates through `CoreEvaluation` or [configured Raw](development/09_selector.md#selector-loss-evidence). Registry checks new daemon owners and their native stage declaration. See the [migration ledger](development/08_evaluator_score_execution.md#evaluator-统一迁移台账). |
| Evaluator execution and resource admission | `runtime/model_execution.py`, `runtime/admission.py`, `runtime/model_daemon.py` | Generic `EvaluatorStages` is a backend-declared prepare/execute/finalize contract. AF3 additionally places CPU `host_prepare` before GPU admission and CPU `host_finalize` after device materialization/release. Unconfirmed stage-lease or capacity-reservation finish quarantines the owner, exposes release phase/error in lifecycle, preserves the broker fence, and refuses new admissions without marking inference `outcome_unknown`; teardown/rebuild is the recovery boundary. Daemon result supplementation accepts `Mapping` and copies only when adding fields. See [stage resource lifecycle](development/08_evaluator_score_execution.md). |
| Opt-in proposal batches | `mutators/{proposal_contract,proposal_composition,proposal_batch,structure_inputs}.py`, `run.py` | `run --proposal-only` writes bounded daemon-backed draws. Explicit `sequential` materializes the preceding proposal for the next alias; `pool` uses declared supply mass and entropy/confidence weighting. Verified Predocker preparation precedes native features. Ordinary Trial owns Decisions and can [dispatch several ready siblings](development/module_handoffs.md#proposal-supply) alongside the current evaluation; Evaluator calls and assessments remain sequential and budgeted. parent/stage/input changes disqualify the suffix. [CPU evidence and remaining boundaries](../verification/trial/composition-supply.md). |
| RFD4 Mutator | `mutators/rfd4_backend.py`, `mutators/wrappers/rfd4_worker.py` | Each serial repeat borrows a compatible native client from the repeat plan. The worker retains model weights across single-GPU requests. Selectors, seeds, CIF preparation and output validation belong to each proposal. [Residency and timing](rfd4_codesign.md#模型常驻与计时). |
| NeMO Mutator | `mutators/nemo.py`, `mutators/wrappers/nemo_{runner,worker}.py` | A [global native membrane tag](development/mutator.md#nemo-mutator) conditions the model. Selector edits the native fixed-position mask, not the tag. The resident external interpreter returns intact samples for the bound parent; the ordinary Mutator applies only the first sample when the stage allocation covers the entire edit mask. |
| Membrane composition audit | `posthoc/membrane_composition.py` | Replays retained LigandMPNN samples, masks and probabilities against explicitly supplied targets. Surface windows may include fixed sites. Outputs are offline diagnostics, not a second mutation policy. See [the replay record](development/mutator.md#membrane-composition-replay). |
| Scoring and acceptance | `losses/base.py`, `design/decision_context.py`, `design/decision_maker.py` | The target boundary is [observations → metrics → objective → decision](#scoring-architecture). The current acceptance policy uses a higher-is-better objective, the last accepted baseline and hard gates; rejected evidence can affect prefix stopping. |
| Static expression contracts | `config/expression_typecheck.py`, `config/stage_config.py`, `evaluators/evaluation_metric_reference.py`, `selectors/utils.py`, `posthoc/filtering.py` | Effective startup checks selected score/gate/Selector consumers before model initialization, with shared cached ASTs, declared signatures/types and YAML-path diagnostics. Original score, selection and posthoc filter evaluators retain runtime numerical/missing-data behavior. [Contracts and runtime boundaries](development/expression_typecheck.md). |
| Stage entry | `design/stage_manager.py`, `design/stage_transaction.py`, `design/stage_transition.py` | Committed source may differ from execution target. A rejected direct stage entry does not undo an already accepted mutation. |
| Structure transformation | `structure_expressions.py`, `structure_processors/`, `post_eval_hooks/` | Predocker binds each operation to its assembly, input role, coordinate revision and applicable references. Mutator checks the selected delivery before using the coordinate. Original prediction confidence stays attached to the evaluator result. [Delivery contract](development/module_handoffs.md#predocker-delivery) |
| RAPiDock response bank | `structure_processors/wrappers/rapidock_{runner,daemon}.py` | A bank binds the model files and ordered candidate bytes. Cache reads verify the published candidate references before consuming a cursor. A resident may issue a new bank only under its checked asset observation. See the [RAPiDock recovery boundary](architecture_convergence.md#rapidock-response-bank-integrity). |
| Resources / overlap | `runtime/runtime_support.py`, backend lifecycle methods, `run.py` | Explicit deduplicated cleanup; serial prediction, bounded ordered CPU finalization. |
| Persistence | `design/decision_maker.py`, `config/run_config_lifecycle.py`, `runtime/execution_audit.py`, `posthoc/` | Same CSV row/column semantics. Single-file atomic replacement is not exact resume. |
| Posthoc refold samples | `posthoc/refold.py`, `posthoc/refold_samples.py`, `posthoc/refold_receipts.py` | `posthoc refold-export` selects DB records; `posthoc refold-run` consumes the manifest; `posthoc collect` explicitly collects outputs into the same DB. The retired `posthoc refold` fails before dispatch. AF3/Protenix retain their legacy defaults; other explicit Evaluators use the same request slots through Core. Completed slots bind original samples and issued inputs; cross-directory reuse requires a verified identity and external code closure where applicable. See [refold sample delivery](development/08_evaluator_score_execution.md#refold-core-samples). |
| pH proposals and reporting | `design/ph_binder.py`, `mutators/proposal_coupled.py`, `mutators/wrappers/proton_pottsmpnn_daemon.py`, `posthoc/ph_batch*.py` | A bound structure or Selector supplies centres on physical chains; the patched engine resolves target-chain centres locally and edits only the binder. A reprediction cannot reuse a mismatched graft. Wyman takes the interpreter from the environment; Rosetta takes its packing seed from the active repeat, using the same seed for the compared states. Score normalization is report-only. |
| Run Git provenance | `launcher.py`, `utils/git_provenance.py`, `config/run_config_lifecycle.py` | For container runs, the launcher observes the host checkout at dispatch. Each run uses that record when it matches the imported source root. |
| AF3 compilation reuse | `af3_buckets.py`, `af3_compilation.py`, `launcher.py` | Native chemical token counts select the 40-token grid with inclusive 256/512/1024 windows. JAX owns executable compatibility; the launcher mounts its default disk cache outside ephemeral container HOME. Predictions and RNG remain fresh. See [cache controls](adaptive_runtime.md#af3-compilation-buckets-and-persistent-cache). |
| AF3 antibody MSA search | `af3_turboab_assets.py`, `evaluators/af3_turboab.py`, `evaluators/alphafold3.py` | Host setup installs the pinned VHH and IgG FASTAs and exports the site path. The selected folding state and physical chain bind the current antibody sequence to a subset. The coordinator replaces that chain's unpaired MSA before native featurisation. AF3 caches by sequence and search settings. Configured refinement records the selected database FASTAs and Jackhmmer executable as evaluator assets. |
| Profiling | `profiling/`, public application/repeat scopes and module spans | Optional observations, separate per-process files and bounded resource sampling; no RNG, synchronization, scheduling or recovery authority. See [profiling](profiling.md). |

CPU subcommands declare package extras in `CommandRequirements.python_extras`.
The package metadata in `setup.py` pins their dependencies. The vdM library
builder selects `vdm-library` when it reads COMBS Parquet, and inspection of
an existing library uses the base package.

### RAPiDock request coordinates

The runner owns the captured protein and peptide bytes used for cache lookup
and native dispatch. A dispatched request retains both coordinates by role
with its outputs. Consumers verify the published bank before drawing from its
cursor. See [request coordinate binding](architecture_convergence.md#rapidock-request-coordinate-binding).

<a id="scoring-architecture"></a>
## 评分架构：观测、指标与接受分开

**统一来源引用方向（2026-12-05，待实施）：**结构来源包含 Evaluator、Predocker、Mutator、Initializer 和 `named_files`；数值来源不限 Evaluator，也包括组件实际发布的原生测量。用户可按来源类别、alias、物理对象和指标引用；简写仅在有效作用域内含义唯一时允许，有歧义则 fail fast 并列出可用完整引用。静态可知的错误在模型加载前拒绝；动态身份、样本和数值须在消费前核验。精确语法和可省略字段仍待设计。结构集合选样及现有接口见[引用合同](development/module_handoffs.md#references)，Proton 能量现状见[数值迁移](development/loss.md#producer-metric-references)。

**指标回答“对哪个对象测到了什么”，目标回答“如何使用这些测量”，接受规则回答“哪个候选成为父状态”。** 先由发布者给证据，再由 Selector 定对象/投影、Score 定计算方法，最后由 Loss/Policy 定跨观测聚合、变换、权重与门槛；同样的数据可给不同阶段或报告消费，无须复制指标。方法自身需要的数学归约仍是指标定义的一部分；不因两个公式都含平均值就把它们移到目标函数。运行失败、证据缺失和定义内的数值零不得互换。

**需要原始证据的计算不能晚于证据释放。** 仍保存足量证据时，下游可以重新测量；只保留摘要时，生产者须在仍持有计算所需证据时完成有界默认项和额外声明项。保存哪些证据，就决定交付后还能回答哪些问题。PAE 是这一规则的实例：新协议在预测侧计算并发布覆盖清单，后续只消费冻结结果。已发布旧协议不据此改变选样、数值或恢复行为。

何时用 Selector、何时增加方法变体、何时应保留独立指标，见 [Loss 指标设计规则](development/loss.md#metric-design)。PAE、`tmscore`、对接失败和原生评分是该合同的迁移与验收对照，不定义架构的适用范围。现有 [双侧 PAE Loss](development/loss.md#selector-pair-pae) 在当前请求的逐样本证据上计算接触或全区块分数。

<a id="cross-module-development-rules"></a>
## 跨模块开发规则

这些规则适用于新增或改动模块的公开入口、模块间交接与执行路径。
每个模块的算法、配置细节和当前验收状态仍由[逐模块开发路线](development/module_roadmap.md)及对应合同维护。

**文件最小化规则（2026-12-05 用户决定）：**除非确有必要，不应生成或保留文件。新增或保留每种运行文件时，明确它被哪个实际消费者用于交付、恢复、安全对账或其他不可替代的用途；优先复用已有权威记录，不为同一信息另写逐步副本。运行中确需的临时文件在不再需要时清理；确需保留的科学结果、失败和未知状态证据、恢复数据及已有运行记录仍按各自合同保护。移除既有文件前核查消费者和恢复边界，不得以文件精简破坏科学可追溯性或删除历史数据。普通 Mutator 的 `mutation_proposals/<step>/<slot>.json` 是用户要求移除的具体候选；当前实现仍在生成，迁移前须核对其字段的真实消费者和必要信息的既有归属。

**跳过必须报警（2026-12-05 用户决定，待实施）：**已纳入本次执行的组件或操作因空选区、条件或可选失败而跳过时，不能静默，须在现有运行输出中给出可见警告，说明对象/alias、阶段或候选、原因及后续行为；可按批汇总重复警告，但不得丢失可定位信息。明确未配置或未启用的组件不是本次执行中被跳过，无须逐项报警。报警不改变跳过、失败与候选拒绝的区别，也不要求新建额外 JSON 或通知外部人员；已发出但结果未知仍须按原 owner 对账。各入口的现状和验收另行核对，不表示当前实现已全部满足。

**Loss 数值适配审视（2026-12-05，待实施）：**继续使用 `Scores` 分 scope 数值及独立 artifacts owner，typed `Measurement`/`Evidence` 是需要逐生产者核验的搜索/恢复交接；不另建平行分数库。各来源的候选、请求、样本、对象、轴、单位、定义和缺失要可绑定，Loss 再从这些值构成目标。旧基线的空分项归零在 `0b9d4f02` 已部分改变；当前状态与各数据结构的具体迁移见[Loss 盘点](development/loss.md#loss-data-structure-adaptation-20261205)。

1. **统一语义，保留后端能力差异。** 公共输入表达实际能力的并集；适配器只投影本后端能消费的部分。必需条件不支持时提前失败，可选条件跳过要有回执；结果没有的字段不填零。名称相似不等于等价，例如共价键、数值距离和关注位点不互换。用实际后端和消费端确认新发现，不把第一批示例当白名单。
2. **一份有效配置，一处解释。** `run`、启动预检、环境计划、保存配置和重放复用配置 owner 的解析与依赖判断；不按字符串另猜后端。区分任务意图、环境、后端不变量和实时状态。配置声明了条件可达的工具不表示该工具已执行；计划与实装分别记录。
3. **可跨模块消费的结果用层级引用寻址。** Loss 与 Predocker 准入条件可用 `<oligomer>.<evaluator_alias>.<metric>` 读取指定调用已发布的标量；`<evaluator_alias>.structure`、`<mutator_alias>.structure` 指向对应生产者的结构，支持范围见[引用合同](development/module_handoffs.md#references)。统一解析器必须在明确的版本和作用域中找结果，不从文件名或当前位置猜来源。结果还带请求/样本、对象 identity、轴、单位和必要的归约说明。
4. **定义组合规则，也核对隐藏状态机。** 进入组合前明确对象范围、identity 投影顺序、概率值域和预算。对看似只读的查询、缓存、预处理和采样，检查是否消耗 RNG、推进候选池游标、写入动态位点或修改工作序列。写清哪个 owner 在何时改变哪份状态，接受、拒绝、回退、故障和恢复分别留下什么；以上行为不能被缓存、并发或重排隐式改变。见[源码例证和验收情形](development/module_handoffs.md#hidden-state)。
5. **交付结果与提交状态分开。** 生产者负责产出类型、作用域和终态；消费者核对结果后才能使用；提交 owner 决定候选或阶段何时成为当前状态。派生坐标不是新预测，收到回执也不是候选已接受或未知请求可重发。见[产物合同](development/module_handoffs.md#artifact-contract)。
6. **按实际依赖复用，按搜索许可提前做。** Selector context、AF3 feature preparation 等有冷启动成本的准备阶段必须支持[迭代中的增量复用](development/module_handoffs.md#incremental-preparation)：首轮全量准备，后续输入小幅改动时复用未受影响的部分，只重建依赖已变的部分；只缓存完全相同的输入不算满足。常驻模型、中间特征、评分结果和待评估候选各按自己的依赖判定。可提前准备无须知道下一次接受结果的工作，并按预算限量补位。候选的父状态失效只撤销派发资格，不删除已执行记录或无关缓存。见[供给边界](development/module_handoffs.md#proposal-supply)。
7. **从实际消费者验收，科学变化另记。** 至少用正常样例和能区分错误实现的对照，从公开入口核对下游读到的配置、对象和结果。分别标记配置预演、原生 CPU/GPU、端到端、性能和部署，不能相互替代。改变归约、采样／RNG、接受规则或后端科学定义时单独记录，不能以“接口统一”静默改变旧实验。

## Configuration and mutation ownership

### 普通顺序轨迹的折叠前序列去重

在任务 YAML 的 `mutator` 下设置以下字段。示例展示默认值，开启时将 `enabled` 改为 `true`。

```yaml
mutator:
  deduplicate_proposals:
    enabled: false
    max_resample_attempts: 8
    temperature_boost_step: 0.0
    on_exhausted: skip
```

`SequenceDedupPolicy` 只接受以上四个键。开关必须是布尔值。重抽次数是非负整数，不含第一次提案。
温度增量是非负有限数，单位与 MPNN 采样温度相同。第 k 次重抽使用原温度加 k 倍增量，
仅影响采用 LigandMPNN runner 的 MPNN 家族，包括 ProteinMPNN 和带 `membrane_reference` 的
guided MembraneMPNN。返回或抛错均恢复原温度。
运行 seed、步号、已接受母本的版本和全部序列、重抽序号共同确定重抽种子。
每次重抽从原来的 `stack_pre_update` 和各 alias 的 `see_previous_mutations` 设置开始。
重抽使用独立随机流，不改变接受判定的温度或随机流。

去重仅支持使用 LigandMPNN runner 的 MPNN 家族（含 guided MembraneMPNN）和本地序列编辑
`mcmc`、`pore_blocker_mcmc`、`xmix`。LigandMPNN 常驻请求传递重抽种子和当前随机状态，
同一次重抽的多轮引导采样继续推进该随机流。启用去重时，启动校验拒绝其他实现，包括
ESM-IF1、VDM-Ligand、NA-MPNN、NeMO、Proton-PottsMPNN、DynamicMPNN 和 DPLM。

`NativeFlow` 在完整变异栈生成候选后、调用 Evaluator 前比较所有具名 protomer 的整条序列。
任一 protomer 有差异就不是同一个组合。历史覆盖初始序列和每个已评估候选，包括被拒者。
重复时先撤销工作序列和待应用编辑，再从同一已接受母本重抽。阶段切换所需的重评估不受此规则影响。
用尽重抽次数后，`skip` 跳过重复候选的评估，仍在当前步检查阶段入口。`stop` 直接结束轨迹。
两者均不为重复候选增加评分行或拒绝记录。若进入新阶段，原阶段事务仍可重评已接受母本。

适用于普通顺序提案，不与 `proposal_batch`、预取回调、联合 RFD4 提案、分支搜索、
`repeat_design` 或仅提案模式组合。持久化运行使用 `recovery: {owner: trajectory, mode: durable, resume: false}`，
省略 `search`，恢复同一运行时设置 `resume: true`。`DurableTrajectory` 从 journal 的 Decisions 评分历史和
assessments 重建序列集合，从同一 checkpoint 恢复累计计数。不支持仅凭旧版 `scores.csv` 恢复去重状态。

每个提案步的日志记录重抽次数 `duplicate_resamples`、拦截的重复提案数 `saved_evaluations`、
耗尽事件数 `duplicate_exhausted` 和对应的 `total_*` 累计值。`execution.json` 的 `sequence_dedup` 保存累计值。
例如，第一次提案和两次重抽都重复时，三个计数分别是 2、3、1。拦截次数不是相对于关闭去重的净耗时收益。

[界面与序列指标](development/loss.md#可选界面目标和序列门槛)由 Loss 计算。链合并在方向归约前执行，序列门槛读取当前候选，参考 Cys 位置不是上次接受态。权重与截断由表达式决定，不改写预测。
`smooth_ipsae` 是独立的连续、逐元素单调的界面势。它用固定半分距离和固定列数计算行均值，降低任一 PAE 不会降分。
硬 `ipsae_min` 按阈值内条目计数，新增条目可能拉低均值，两者不逐点等价。

`mutator.mutator_terms.<alias>.initial_structure_reference` 默认未设。
例如 `{_type: mpnn, backend: ligandmpnn, initial_structure_reference: seed}`
引用 `structure_references.seed: {file: template, oligo: AB, chain_map: {X: A, Y: B}}`，
其中 `named_files.template` 指向外部复合物。仅支持 probability 模式的
ligandmpnn、proteinmpnn 和 solublempnn，要求 strict 序列和单一匹配的活动复合物。
仅用于省略 `search` 或设置 `search: null` 的普通顺序轨迹，不支持普通轨迹 durable 恢复。
启动时拒绝所有显式搜索和 `mutator.proposal_batch`，也不能同时指定 `supplemental_structures` 或 `structure_source`。
不得开启 `mutator.stack_pre_update` 或活动 Mutator 的 `see_previous_mutations`，否则首步加载参考前工作序列可能已经改变。
`mutation_structure_input` 仅在全局 step=1 以具名参考的坐标副本作为主输入，
再执行既有 Predocker 和可见序列处理。参考无预测置信度。step=0 评价和随后步骤不替换，
首步拒绝也不延长有效期。`transition_consistency_gate` 的参考输入始终使用上一阶段的 `reference_scores`。
核对日志中的 step、alias 和路径，以及
`structure_references/<name>/manifest.json` 的原始文件、链映射和规范化路径。

`search.algorithm` 为 `beam` 或 `protein_beam` 时，`BranchingPolicy` 在每代工作收齐后选父代。以下是 `search` 下的默认值。

```yaml
selection_rule: score
min_beam_hamming: 0
elitist_archive_size: null
max_stagnant_generations: null
stagnation_min_delta: 0.0
stagnation_rescue_after: null
stagnation_ancestor_rescue: false
```

- `score` 保留原选择方式。`min_hamming_niching` 按分数降序、同分按评价 ID 升序，依次保留与已选成员距离均不小于 `min_beam_hamming` 的合格成员。该距离为非负整数。不足宽度时按同一排序补位。蛋白质 Pareto 选择不接受多样性选择或祖先救援。
- 距离按序列变量逐位比较，未配对的尾部每个 token 计 1，共享变量只算一次。通用 Beam 提取候选赋值，Protein Beam 提取 A 链设计序列。直接构造策略时，多样性选择和祖先救援要求显式提供 `member_sequences`，不能把任意成员键当成序列。
- 精英档案独立保留历代全部评价中按分数降序、同分按 ID 升序排列的前 K 名，K 默认为宽度。恢复时按完整评价记录重新计算，档案缺项或顺序不符都会报错。未通过门槛的评价可进入档案，不能作为父代，也不参与停滞判断。
- `best_score` 是历代合格成员的最高分。尚无合格成员时为 null，停滞计数为 0。首个合格分数建立基线。之后每代增益严格大于有限非负的 `stagnation_min_delta` 才清零计数，否则加一。较小的增益仍更新基线。达到 `max_stagnant_generations` 后不再救援。若同代已触发代数、预算或提案上限，保留原停止原因，否则以 `stagnant_generations_exhausted` 结束。
- 开启 `stagnation_ancestor_rescue` 后，每段停滞达到 `stagnation_rescue_after` 时尝试一次救援，未设或为 null 时在首个停滞代尝试。选取与当前所有父代距离至少为 `max(1, min_beam_hamming)` 的最高分合格历史成员，满员时替换最低分成员，沿用原评价。K 和两个代数阈值均为正整数或空值。
- 在 `search` 和 `protein_beam` 中重复指定同一 Beam 选项时，类型和值都必须相同。
- 通用 Beam 的 `03_final_beam.json` 和蛋白质的 `final_beam.json` 在 `generations` 中记录每代父代 ID、成对距离均值与最小值、不进步代数、分数档案和停止或救援原因。按分数选择时，未提供提取器、父代不足两个或任一父代缺少序列，两项距离均为 null。见[验收记录](architecture_convergence.md#beam-2du)。

在串行 beam 中，`search.proposal_mutator_cycle` 指定每个父本的 slot 顺序，不改变
父本选择和去重规则。配置解析校验 stage alias；configured refinement 从已加载的
mutator 中取一个，将该父本的 Scores 和完整 stage 位点预算交给原有提案入口。
未指定 cycle 时仍传入原有 stage mutator 列表。见[配置示例](beam_refinement.md#独立提案)。

RFD4 的 `position_selector` 使用 LigandMPNN 的序列选区入口。每个提案按当前母本分别解析序列、骨架、侧链和具名原子条件，结合预算与保护位点，然后冻结实际掩码。`generation.mode` 选择原生采样器；逆折叠保持蛋白输入 Cα。配体默认保留输入坐标；`movable_ligand_selector` 在当轮母本上选取配体原子，选中原子使用模型的坐标更新，未选中的配体原子保留原坐标。坐标条件和序列条件由同一份请求交给原生 worker，trajectory journal 重放该请求的发布记录。见[配置与示例](rfd4_codesign.md#固定骨架反向折叠)。

AF3 container dependencies have two process owners. The shared interpreter
retains the Torch/JAX accelerator lock. The image-owned `/opt/af3-runtime`
venv inherits that image's packages and selects a separate hash-locked Triton
3.1.0 for AF3. The native daemon and owned AF3 service consume the image's
`ASTROLABE_AF3_PYTHON`; other backends keep their existing interpreter selection.
Partial images export that setting only when the AF3 interpreter is executable.
Child launch preserves a venv's invocation path and removes host Python path/home
settings; library discovery includes both venv and base-interpreter sysconfig roots.
An in-process AF3 request in the shared interpreter is rejected before model
construction. Container build/import evidence and native GPU inference remain
separate acceptance levels; see [the container guide](../container/README.md).
The supervised `286ac178` SIF passed build/import/native CPU acceptance; one GPU
infer phase completed before the second request failed no-wait memory admission.
Complete original-canary structures and scores remain unaccepted; the
[acceptance ledger](architecture_convergence.md#af3-sif-04_rebuild-supervised-acceptance-2026-12-07)
records the exact image, commands and limits.

The newer `7bf9fa4d` SIF passed the same build/import/native CPU boundaries.
Its single GPU0/20 GiB no-wait canary was refused at model-load admission amid
external GPU use, before any AF3 inference request; all four planned samples
and their structure/score delivery remain unverified. See the
[new candidate record](architecture_convergence.md#af3-sif-7bf9fa4d-final-gpu0-acceptance-2026-12-07).
The reviewed implementation at `234e98ed` is merged into local `main`; this
does not qualify the GPU workflow or rebuild the frozen `7bf9fa4d` image. The
[final two-GPU capacity check](architecture_convergence.md#af3-sif-final-gpu-capacity-check-2026-12-07)
and [integration record](architecture_convergence.md#af3-sif-local-main-integration-2026-12-07)
retain the blocked boundary and recovery conditions.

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
`config/configuration.validate_execution_selection` owns the conflict between
`proposal_only=true` and an explicit search algorithm or non-null recovery
configuration. CLI flags translate into that same configuration before validation;
planning, startup and dispatch reuse the boundary.

Each shipped backend default block lives in
`config/components/<family>/<backend>.yaml`. The four family files only import
those files and set shared family controls. For Evaluator, Mutator and
Predocker, the Hydra defaults lists also define which backend blocks must exist
at selection; the merger rejects a missing declared block instead of accepting
alias options alone.
See the [component layout and merge order](developer_guide.md#component-default-layout).

`astrolabe.config.component_config.merge_component_config` merges defaults and an alias before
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

RFD4 inverse folding with `sequence_only` derives a sequence proposal, not
a joint sample. Freeze the eligible sites and their priority with the request;
apply the stage allocation to actual substitutions against the current parent.
Validate all native residues before staging and never attach native coordinates
to a derived sequence. Coupled structure and reconstruction contracts do not change.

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

- OpenDDE's `model_name: opendde_v2` selects the installed 2.0.0 native
  served runner and its general-purpose `opendde_v2.pt` checkpoint. v1 keeps
  its original staged and 1.1.1 served paths; neither v1 checkpoint nor the
  Anthropic exact kit is a substitute for v2. See the
  [OpenDDE v2 configuration](optimized_backends.md#native-opendde-v2-served-runner).
- ESMFold2 defaults to Biohub's 2.1 Full checkpoint with bundled ESMC. The
  2.1 Fast checkpoint, the separate-backbone 2.0 models and the 2.0-only
  optimization kit have distinct model identities. See the
  [ESMFold2 environment](third_party_envs.md) for replay and offline setup.
  Full may receive an unpaired target MSA via the existing homology input.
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
- Scores numerical/native values retain their existing shallow sharing semantics. Evidence has explicit clone/filter/merge rules. Equal metric names do not prove cross-backend scientific equivalence.
- `Confidence.read` resolves the [observation status](development/08_evaluator_score_execution.md#canonical-scoped-scores).
  `ConfidenceResult.require()` accepts only a recorded `present` status.
- `design.repeats.plan_repeat_runs` consumes `repeat_plan.seeds` as a resolved
  list, never as characters or mapping keys. CLI `--seed` still takes precedence.
- Unaligned candidate groups remain evidence, not a new selection policy. Input seeds are observed values, not proof of backend RNG consumption or exact sample identity.
- Attempt identity, accepted revision and assessment identity differ. Same-step stage reassessment creates another observation without another accepted mutation. Rejected attempts and initial reference rejection must remain visible.
- Execution-stage observation does not enter backend runtime dictionaries. Native completion, observational failure and scientific acceptance are different statuses.
- Terminal audit is best-effort evidence, not a live checkpoint. Absence of a completed assessment does not prove no partial effect occurred; uncatchable termination may produce no current audit.
- Main-loop overlap evaluates serially and bounds outstanding CPU finalizations. Experimental candidate batch remains a separate subprocess-based search protocol, not unified GPU scheduling.
- `design.collection.CompletionPool` validates a finite generation before admission or dispatch. Job IDs remain unique across the pool lifetime, including failures and consumed results. A rehydrated job can be reconciled once using the owner's terminal admission proof, without execution; missing proof retains the unknown fence. Worker results must match the submitted job ID and generation and retain its input payload. These guards do not change collection selection, RNG or budgets.
- Explicit repeat seed increments by repeat index; missing seed derives deterministically from task/index; zero is invalid. Bare shared chain selectors are chain-first; `protomer:A` expands repeated A copies.
- `run --gpus` sends the composed config and planned repeat identities to one process per selected GPU by default. `--workers-per-gpu` / `repeat_plan.workers_per_gpu` sets an explicit process limit and requires `--gpus`, including when the value is `1`. Shared workers on each GPU use one parent-owned resource broker; actual VRAM and leases still decide admission, and the process limit never changes compute certification or memory budgets. Each process owns explicit CUDA visibility and uses the usual repeat loop and run output lifecycle. CLI seed sampling happens once in the parent, before GPU dispatch. See [repeat usage](getting_started.md#repeat-one-configuration-across-gpus).
- `run --dry-run` validates the full plan before displaying a short terminal preview. Redirected stdout and explicit `--dry-run --print-config` retain composed YAML on stdout and a source-labelled plan on stderr. `run --explain` prints that plan and exits; with `--print-config`, its plan moves to stderr. `config/planning.py` materializes each repeat through the execution owner before reading StageManager inheritance, normalized component fields and the selected search owner's budget/selection settings. Planning and `run.py` share `configuration.selects_proposal_only`; that route describes initialization, the default-stage initial evaluation, bounded proposals and the receipt followed by return. It omits trajectory rounds, proposal evaluation and acceptance. Unresolved references retain their spelling as unavailable fields. RNA static input constraints are shared with execution; pool proposals use independent same-parent inputs, while ordered composition passes preceding edits. Runtime-dependent sites and automatic pool choices remain unavailable. `--print-config` alone still executes. Experimental candidate-batch dry-run previews candidate collection in memory without writing candidate configurations; its completed results are simulations, not model results.

### What the user sees

Task intent, selected method names, run mode, progress, exceptions and result
locations belong in the ordinary view. Model architecture belongs to the preset
or checkpoint. Do not flatten a backend's defaults into editable task fields.
`design_preset_builder.terminal_preview` projects the effective task and the
existing repeat plan. It does not edit either. `config compose` completes the
draft, not the model defaults. The public `profile` command and the main
parser share `profiling.cli.register_commands` and `run_command`.

`posthoc.explorer.RunCatalog` owns discovery for explicitly supplied directories.
It uses the existing CSV reader. The pair of run ID and source row identifies
one assessment, including repeated steps. A matching step alone cannot
associate a structure with more than one row. File metadata changes invalidate
the cached view. A transient read error has a distinct revision so the next
listing rereads unchanged files. `utils.report_io` pins directories and verifies file identity
while reading. The browser accepts a comparison only when both detail
versions match the listing. A failed refresh must not relabel old data.

`profiling.report.gpu_sampling` supplies [device samples](profiling.md) to the
terminal, HTML reports and Explorer. Reports-only mode has no run catalog or
artifact routes. See the [device observation checks](architecture_convergence.md#device-observation-20261212).

`profiling.explorer` projects published summaries. It checks the original
process and thread identities, time window and module statistics before
joining a host trace. The viewer never owns a daemon, retries a request or
changes recovery state. See the [integrated evidence](architecture_convergence.md#run-explorer-20261212).

## Verification routing

Use affected-owner tests and real CPU boundary probes before broad checks. Decision changes require accepted/rejected history, CSV rows and RNG replay; evidence changes require clone/filter/merge and transformation provenance; resource changes require acquisition/cleanup faults and bounded scheduling. Native model, GPU, end-to-end and measured throughput claims need separate evidence and were not established in this change.

The [repeat and startup regressions](architecture_convergence.md#p23-runtime-20261212)
cover configuration-only as well as CLI overrides. `plan_repeat_runs` owns
fresh Beam output isolation and rejects equal or nested destinations before
dispatch. The installer publishes `ASTROLABE_DEFAULT_ENV=env_local` only in
the layered-host runtime profile. Explicit environment choices override it.
Apptainer treats both `run --explain` and `run --dry-run` as CPU previews.

<a id="p0-failure-and-cleanup-protocols"></a>
## Runtime failures and cleanup

- In a checkout activated for Apptainer, the launcher skips the installer's
  complete native command group but honors explicit runtime profiles. The
  independent command supervisor cleans up its process group before publishing
  results. See the [P1 regressions](architecture_convergence.md#p1-runtime-20261212).
- Only SQLite opens live checkpoint and journal files for I/O. Closing another
  descriptor for the same file can release the process's POSIX locks. The packed
  store rechecks cached immutable roots in SQLite before reuse because another
  owner may have pruned them. Selective compaction records retained terminal
  references in `attempt_pruned`. Default compaction follows those references
  and mandatory recovery roots. Missing required objects still fail recovery.
- A clean [foreground daemon stop](adaptive_runtime.md#qualification) requires
  an acknowledged drain and a matching successful child exit. Neither a
  disconnect nor a log entry suffices. A handler close error fails shutdown.
  A validated queue-full refusal identifies the original request and counts
  as a known failure. Duplicate or damaged replies leave the outcome unknown.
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
- design/retention.py owns RetentionPolicy and PersistenceLayout. New framework
  checkpoint objects use packed SQLite at .framework/data.sqlite by default.
  ASTROLABE_FRAMEWORK_STORAGE=directory selects .framework/data; an existing
  checkpoint keeps its published layout when reopened, and mixed layouts fail.
  Runtime publishes journal references only after the referenced object
  closure is durable.
- The retention modes are normal, resume and durable. Normal is the default and
  retains effective configuration and input/component identities, per-attempt
  statuses, scores and decisions, the final selection, and one content-addressed
  copy of each delivered structure under structures/by-sha256. It omits per-step
  proposal and measurement input copies, duplicate structures, legacy score
  projections and unrequested full PAE/contact matrices. Resume retains the
  recovery frontier. Durable retains full .framework history.
  ASTROLABE_RETENTION_MODE overrides the default in
  resolve_retention_policy(). Runtime records its selected mode.
  Runtime.compact_storage() implements checkpoint closure compaction and
  preserves selected checkpoints, work and unresolved attempts. The active run
  owner determines the retained roots; Runtime.close() does not compact.
  Configured refinement uses an in-memory control journal in normal mode and
  compacts only the separate score/worker exchange store. Recoverable native
  Beam checkpoints share immutable vector prefixes and reference the admitted
  state from the pending action. Evaluator execution handles are separate
  from both the stored Scores and the recovery frontier.
  Existing historical run artifacts are never automatically deleted or
  migrated.
- PersistenceLayout also owns the framework journal, checkpoint data, worker,
  native-refinement, trajectory and delivered-structure roots.
  materialize_structure() writes one SHA-256-named copy under
  structures/by-sha256. Runtime callers derive these paths from the output
  directory instead of repeating hidden directory names. These framework rules
  do not change trajectory or posthoc sample stores. See the
  [checkpoint and retention record](development/06_unified_framework_implementation.md#archived-checkpoint-storage).

The release CPU suite includes protocol fault injection, raw-only Score
recovery and child-owner cleanup checks. Native scientific qualification and
deployment evidence are recorded for the exact release separately.

## Configured search limits and budget snapshots

`stages.default.trial.type: repeat_design` selects a fixed-sequence typed Trial,
not a search algorithm. The public config lowers its registered coordinate,
selection, packing, conditioning and assessment operations into `DesignRun`
and its existing Runtime. Sequential and beam reuse the respective shared
policies; budget the root and all predictions of an admitted Work before
entering its coordinate rounds. Optional unsupported conditioning leaves an
explicit skipped dependency; a required unsupported mechanism prevents execution.
`Runtime.inspect_attempts` reads committed receipts without restoring RNG or
bypassing the native-asset checks required for actual resume.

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
Historical `branching` configs with `native_refinement` or `archived_refinement`
owners are interpreted only here, through shared journal field validation.
Their original selectors still bind provenance and appear in derivative routing;
new runs continue to reject them. The exporter still requires its configured
refinement journal/measurement schema; RNA-specific or incompatible old codecs
are not converted.

## Scientific restoration and initialization protocols

Guided `MembraneMPNN` is an exclusive native sequence Mutator. It derives
per-residue membrane labels from the declared full-chain reference and its
surface geometry. The position selector only narrows the editable mask;
fixed surface residues still count toward layer composition. A stage allocation
must cover the entire editable mask before the first native draw. Commit exactly
one passing native sample, untrimmed. This is separate from the NeMO global tag.

For `bivalent_geometry` under `rna_beam`, the RNA adapter selects
the repeat's starting statement from `seqs.A`, the seeded random initializer,
or the selected archived start. Paper dry-run and setup validate a copy with
that input and the top-level `oligo` binding-site scope. The printed paper
configuration retains the caller's initialization and sequence statements.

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
In configured refinement, `active_loss_terms` controls which Loss definitions
must resolve. Inactive definitions remain available to OmegaConf references.
Readable values still participate in the original scientific identity. A
missing value reached from an active definition still fails before evaluation.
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
refinement rejects predockers before initialization. Ordinary durable
`proposal_batch` has its own qualified CPU profile. Pre-update stacks,
transition-consistency gates and live poses remain outside that profile.
Existing portable-native and refinement journals retain their own entry points.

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
legacy pickle files are ignored. The retired SequenceEvaluator is not an
available stateless backend; sequence-only stages select no evaluator. A
native or generated-coordinate backend must not infer this contract from
its name. DEBUG remains an optional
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

`design ph-binder` is a task preset, not a second search engine. It composes
one pH window and direction into native token pairs and the declared score
views. The ordered Mutator stack passes changed sequence, exact preview and
typed placed-residue identities together. Plain Proton can pin those existing
canonical identities without consuming canonical substitutions at the pins;
it does not require a vdM-specific consumer. The producer's geometry is not
republished as a prediction. Phase endpoints are not a titration model.
Protein residue pairs and fixed-CCD ligand groups are separate placement
providers behind the same preset. The latter uses the Designer chemical-group
map and COMBS templates carried forward from the ligand-vdM worktrees; the
generic stack records the graft, never discards ligand context to fit Proton.
The protein provider filters an unmodified v1/v2 pair library by two endpoint
identities. Proton centre selection identifies native placements or explicit
physical binder sites; target sites can participate in endpoint measurements
without becoming native sequence-redesign pins. Ordered pH stacks without
explicit quotas pass the remaining site budget downstream. Independent arms
can instead select in a single ranked pool using a comparable observation;
pool choices do not change how a Trial accepts its one evaluated candidate.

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

### Standalone pH batch

`astrolabe posthoc ph-batch` reads explicit physical partner, scoring mask,
pH window and sequence/design intent; it does not enter the trajectory
scheduler or build a composite loss. It reuses the fixed-geometry Proton and
two-round Rosetta endpoint producers. The standalone PROPKA/Wyman producer
ports the R70 chemical-group identity repair and fails closed for missing or
unmatched groups. Optional native v6 Gibbs sequence design uses a separate
explicit mutable mask and retains samples before validated Rosetta threading.
Its terminal ledger distinguishes blocked preparation, failed individual
metrics and finite scores with warnings. Uplift owns staging and collection.

## Prediction-free candidate source boundary

`stages.<stage>.evaluator: []` means no structure prediction; only Loss
families with a verified sequence-only contract are allowed. It does not create
an Evaluator record or prediction metric. Explicit initial and bound generated
structures are artifacts rather than predictions; their source helper checks
identity and sequence. Current runtime consumption records these in
`Scores.artifacts.sources`; structure references keep imported original and
derived coordinates distinct. The legacy `generated_structure` Evaluator still has
consumers and is not yet retired. Multiple Evaluators are currently gated at
startup until real native backend output and downstream Loss consumption have
been verified; the aggregation implementation alone is not a capability claim.

Protein Beam can consume shared `search` width/proposal/evaluation controls;
its original protocol still owns native request inputs, gates and budgets.
The old protein Beam settings and other Beam entry points remain active until
their protocol and migration contracts are independently verified.

DPLM's Initializer and selected Mutator can share one explicitly CPU-only
native execution owner when their model, native settings, cache and subprocess
environment match. Role-level sampling remains separate and owner cleanup is
transferred once. This does not establish GPU, concurrent inference or
interrupted-recovery compatibility.

## vdM interaction admission on main

The existing `VDMLigand` registry entry delegates proposal search, deduplication,
checkpoint state and admission to the [pinned vdM sampler](getting_started.md#optional-vdm-ligand-sampler). The Astrolabe adapter maps
the active physical chains, selectors, stage budget and covalent endpoints to
that one owner. `NativeValidationAdapter` starts the observer with the actual
runtime interpreter and loaded package roots. The existing interface analyzer
runs its optional preprocessing callback only on its private Pose clone.

The default `fast_physical` mode uses the bundled sampler. The built-in external observer requires PyRosetta. Nonstandard residue
parameterization remains with the existing params resource owner. The observer retains fixed heavy coordinates and native
chemical states, then reports the measured HBondSet, BUN and native pair/SC
energies. Acceptance policy belongs to the library, not this adapter. Source
connections use the existing qualified Cys--ligand loader; no posthoc CLI or
additional search control is introduced by this port.

The same-task CLI canary passed on an owned main checkout with the installed
0.2.0 wheel; its 545 Astrolabe Python files match the recorded source manifest.
Production activation remains a separate, recorded step: main must receive this
commit and the actual runtime package binding must select 0.2.0. Existing 0.1.0
installations and old runtime profiles do not change from a source diff alone.

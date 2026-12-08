# 统一框架当前实现

本页描述包含 `astrolabe/design/` 的开发树。
2026-11-06 按当前源码更新 API 和恢复说明；
文末测试结果保留原验收日期，不表示本次重跑。
发布分支与开发副本的差异见[源码版本边界](../developer_guide.md#source-version)。

在这份开发树中，Astrolabe 已形成一条公共控制面：
`astrolabe.design.coordinator.drive()` 是唯一搜索控制循环。现有默认运行、
直接分子组合、通用 branch/collection 以及兼容入口都通过这一驱动前进。
这不表示全项目已通过 GPU、真实模型 provider 或数值等价验收。

后续全仓复查补上了配置 factory 的真实通用装配、统一前置校验和保存配置的
重放路由，具体入口矩阵及能力边界见
[全仓入口与控制流复查](07_repository_control_audit.md)。通用
`search.algorithm: beam` 直接复用既有静态 stage、组件注册和 loss 表达式；
档案科学协议通过显式 `search.algorithm: rna_beam` 装配，不再占用通用默认。

本文描述当前可运行实现和明确边界；目标和用法仍未实现的部分见
[统一框架](03_unified_framework.md)、
[接口草图](04_unified_framework_sketch.py) 和
[使用方式草图](05_unified_framework_usage.md)。

## 公共入口和生命周期

| 入口 | 当前数据/职责 | 进入公共控制的路径 |
| --- | --- | --- |
| `Astrolabe(composed_cfg).run()` | 保留现有 repeat 生命周期、配置、组件和输出 | 每个 pipeline repeat 经 `run_optimization_loop()` 进入 `run_native_optimization()`、`coordinator.run()` 和共享 `drive()` |
| `Astrolabe(DesignRun(...)).run()` | 已完成 `System`/`Candidate`/`Trial`/`SearchPolicy`/`Runtime` 的分子组合 | `coordinator.run()` 执行预检、root、typed Trial 和同一 `drive()` |
| `Astrolabe(ControlRun(...)).run()`，`runtime=None` | 非分子或兼容 typed control；调用方声明 request/result 类型和初始状态 | 直接调用共享 `drive()` |
| `Astrolabe(ControlRun(...)).run()`，提供 `Runtime` 和三类 codec | 可记录状态、请求、结果和 RNG 的 typed control | control journal 包装 Trial 后调用同一 `drive()` |

`ControlRun` 不会把任意 external job、process payload 或 benchmark 结果包装成
合成分子 `Candidate`。它保留其真正的 typed action/event；分子科学工作使用
`DesignRun` 的完整身份校验。

`CompletionPool` 内部仍有一个 futures 等待循环。这是资源收集器等待已经提交
工作的实现，不是第二个搜索状态机；generation、预算、去重、父代选择和停止
原因由 policy 持有。`gather_ordered()` 的 free-slot refill 同样只处理执行资源。

## 已迁移的旧入口

- 默认 `run_optimization_loop()` 是薄兼容入口。root 初始化和单步推进分别是
  有界操作；兼容 wrapper 没有 while，也不持有独立 generation 搜索。
- 实验性 candidate batch 使用 `CollectionPolicy`、`CollectionTrial` 和
  `ControlRun`。真实 `ProcessCandidateWorker` 路径提供持久 Runtime 和
  receipts；dry-run 或其他 worker 的兼容路径不提供同样的持久恢复。
  `CandidateDecisionRun.run()` 经 `Astrolabe(...).run()` 进入同一驱动。
- native refinement 使用 `BranchingPolicy` 和 `ControlRun`。
- isolated protein beam 使用 `NativeBranchTrial`、`BranchingPolicy`，并提供
  Runtime/codec 以便恢复控制元数据；科学 worker 和输出 owner 留在原模块。
- RNA/bivalent-RNA 入口保留自己的科学 adapter，但搜索经
  `run_native_refinement()` 和 `ControlRun` 前进，不再拥有独立搜索循环。
- paper `_run()` 只负责配置、输入、路径和调用普通 run 入口；不按 execution
  engine 分派搜索，也不构造 RNA 专用搜索或按 `run_count` 驱动实验。为提供
  明确诊断，它可以读取 deprecated engine，仅用于在 non-trajectory 且缺少
  `cfg.search` 时拒绝该路径。

旧 `BeamSearchState` 预算 owner、`fill_generation()` 控制和
`protein_beam_dispatch.py` 已从迁移路径移除。结构化验收会拒绝这些符号或
控制循环重新出现在迁移入口中。

## BranchingPolicy

`BranchingPolicy` 是非分子公共策略；科学 adapter 只提供 proposal、evaluation、
measurement、selection 和 owner callback。策略拥有预算、去重、父代、frontier
与停止原因。

| 选项 | 当前语义 |
| --- | --- |
| `quota_mode="attempts"` | proposal attempt 在发出时占用父代配额；无效或重复 proposal 也消耗该配额 |
| `quota_mode="admitted"` | 只有合法、非重复且实际进入 evaluation 的 proposal 才计入父代 admitted 配额 |
| `expansion="balanced"` / `"round_robin"` | 在父代间分配 proposal slot；保留各 recipe 的父代顺序 |
| `proposal_batch_size` | 每个 proposal action 的逻辑批量；仍由 Trial 执行一次有界请求 |
| `evaluation_width` | policy 允许同时 pending 的 evaluation 数；不等于 GPU 并行能力 |
| `pipeline` | proposal 与 evaluation 两个 lane 可重叠，已完成的 evaluation 不等待完整 generation |
| `immediate_evaluation` | 每个 proposal 直接进入 evaluation；要求 proposal/evaluation 批量宽度均为 1 |
| `max_evaluations` / `proposal_cap` | 分离 effective evaluation 预算和 proposal 工作量上限 |
| `archive_selection` / `max_generations` | 选择 archive 或当前 frontier，并可显式限制 generation |

proposal seed 和 selection callback 的身份必须显式且稳定；capturing callback
需要 caller 提供 identity。只有相同 `comparison_context` 的成员才能排序；
改变 objective 或样本归约协议时，需要显式重新评价。

## CollectionPolicy 和 CompletionPool

`CollectionPolicy` 负责 decision generation、next job identity、selection 和
adoption callback；`CompletionPool` 只负责提交、等待和收集 typed job result。
外部 job/result 可以保持 process-specific 类型，不要求转成分子对象。

collection 保留以下旧语义：

- `min_completed` 统计所有 ready 结果，失败结果也计入 readiness。
- `max_wait_s` 是当前 collection window，不是 worker cancellation。
- window 内至少一个结果可用时返回部分 collection；零结果超时则报错。
- 未完成 job 原样 carry-forward，不重新编号、不重复提交。
- decision generation 结束后必须显式 `drain()` 未完成工作并聚合遗留结果。
- 结果保持实际完成/交付顺序；不为了显示或 tie-breaking 静默排序。

## 兼容面和科学输出

`astrolabe.experimental.candidate_batch_policy` 保留 candidate 命名的兼容别名；
generic 实现位于 `astrolabe.design.collection` 和 `collection_search`。
`CandidateBatchRun` 是 `CollectionRun` 的兼容名。

保留的兼容面包括：

- process candidate 的既有配置、CLI 参数、candidate 编号、结果表和 summary；
- protein beam 的 native proposal/evaluation、calibration、budget reserve/probe、
  checkpoint、CSV/JSON 输出和旧公开入口；
- RNA/bivalent-RNA 的 native mutator/evaluator、seed、去重、父代次序、指标和
  结果 writer；
- default native 的 stage、acceptance、mutation stack、early-stop 和原有摘要；
- legacy scientific translation、score/evidence adapter 与输出 consumer。

兼容入口可以保留原有名称和输出格式，但不能恢复第二份控制循环或第二个预算
owner。配置入口只通过 `search.algorithm` 的固定 typed 分派选择现有实现；
旧 owner 的显式迁移表和不可用算法见[搜索配置合同](../developer_guide.md#search-algorithms)。
未知或不可用选择在加载模型前报错。repeat 的起始序列、seed 优先级和目录模板归共享生命周期处理，
paper 不再维护专属分派或重复执行循环。

## 恢复边界

默认 native 运行使用内存 Runtime，恢复能力明确为 `process_lifetime`。
`execution.json` 记录 `runner=astrolabe.design.coordinator`、恢复能力和尝试状态。
PyRosetta 完整 Pose、活的 native scores 和模型 owner 不能在进程重启后伪造；
可表示的结构字节和指标进入 typed store；带 owner/candidate/revision 的 process
handle 仅在当前进程有效，禁止直接或间接落盘。再次推进科学状态前，旧 handle 失效。

`ControlRun(runtime=None)` 同样没有跨进程持久恢复。
不能据此推断所有 candidate batch 都只有 process lifetime。

当前 `experimental/candidate_batch_runner.py` 中，真实
`ProcessCandidateWorker` 且非 dry-run 的路径在 `.framework/journal.sqlite`
创建持久 Runtime，并使用 `ProcessCandidateReceipts`。
`--resume` 要求 journal 存在；已有 journal 而未指定 resume 时拒绝重新启动。
其他 worker 或 dry-run 的路径拒绝 durable resume。
缺少完整完成证据的 issued 请求保持 unknown，不能自动重发。
这些行为由 `tests/test_candidate_recovery.py` 和相关配置测试覆盖。

无论是否提供 durable Runtime，policy 的 `finished`、`ask`、`admit`、`tell`
和 `selected` 都必须是 RNG-pure transition。coordinator 会在 transition
前后捕获 Python/NumPy 等共享 RNG；检测到状态变化时恢复调用前状态并抛出
`ValueError`，且不会把请求交给 Trial。随机工作只能留在 Trial 的有界科学
调用中。该约束不要求为 opaque process payload 增加 journal，也不改变
process-lifetime control 不承诺跨进程恢复的事实。

显式提供 Runtime 和 state/request/result codec 时，control journal 原子保存
policy checkpoint 与 pending request，并为完成结果保存独立结果/RNG receipt。
恢复顺序为 state/request 与 result receipt 对齐后再交付；已 issued 但无结果的
native job 必须由所属 owner 的 probe/reconcile 返回原始 typed result 和 RNG
receipt。不能确认时不自动重发，也不把 PDB、空分数或 metadata 当成完整
科学状态。

<a id="archived-checkpoint-storage"></a>
### Checkpoint 存储与默认保留模式（2026-12-08）

design/checkpoint_blobs.py 选择 framework DataStore 的物理布局；
design/store.py 写入并压缩对象闭包；design/runtime.py 提交 journal 引用并提供
checkpoint 压缩；design/retention.py 定义 RetentionPolicy 和 PersistenceLayout。
新 framework checkpoint 默认写入 .framework/data.sqlite。设置
ASTROLABE_FRAMEWORK_STORAGE=directory 可选用 .framework/data。恢复时沿用 checkpoint
已发布的目录或 SQLite 布局；两种布局同时存在时报错，不转换既有对象。

RetentionPolicy 定义 normal、resume 和 durable。默认 normal 保留有效配置及
输入/组件身份、每次 attempt 的状态/分数/决定、最终 selection，以及每个交付结构
在 structures/by-sha256 下的一份内容寻址副本。它不保留逐步 proposal 和 measurement
输入副本、重复结构、旧 Score 投影或未请求的完整 PAE/contact 矩阵。resume 保留恢复
frontier；durable 保留完整 .framework 历史。ASTROLABE_RETENTION_MODE 覆盖默认模式。
normal 在成功完成后压缩 checkpoint 对象闭包，保留选定 checkpoint、work 和未解决
attempt 所引用的数据。历史运行产物不会被自动删除或迁移。

策略字段与执行能力有明确边界。resolve_retention_policy() 按显式配置、
ASTROLABE_RETENTION_MODE、resume 标志、normal 默认值的顺序解析模式。Runtime 接受
retention 参数并把有效值写入 journal 元数据。Runtime.compact_storage() 显式压缩
对象闭包；Runtime.close() 不会自动调用它。运行 owner 必须在成功终态调用该方法，
normal 才会执行策略声明的完成后压缩。PersistenceLayout 定义目录，
materialize_structure() 提供 structures/by-sha256 的原子内容寻址写入。

Wave 2B 将隐藏 runtime 根路径统一到 PersistenceLayout：protein Beam 及其恢复器、
RNA Beam 和 prepared checkpoint、posthoc refold 回执、portable native checkpoint、
default confidence、trajectory recovery 与 candidate batch runner 均从输出目录派生
.framework、.trajectory 等路径。architecture_ratchet.py 通过
hidden_runtime_root_literals 扫描生产 Python AST，并豁免 retention.py 与
checkpoint_blobs.py 两个 canonical owner。

#### Wave 2B implementation record (2026-12-08)

本分支只修改列入 Astrolabe-4o9.12 Wave 2B 范围的九个路径消费者、
architecture_ratchet.py、调用方验收测试及本组文档。迁移保持既有相对输出路径；
RetentionPolicy 声明 normal/resume/durable 保留字段，Runtime.compact_storage()
提供显式闭包压缩。压缩只有在运行 owner 于成功完成后调用时才会发生；
Runtime.close() 不会自行压缩。materialize_structure() 提供内容寻址写入入口。
因此这些策略和 helper 的存在不等同于每个运行入口都已采用相同的保留步骤。

| Gate | 状态 | 实际命令与结果 |
| --- | --- | --- |
| B3、D6、F1、G2 | PASS | 对九个生产模块运行 AST root-literal ratchet；这些模块 0 命中。`PersistenceLayout` 保持原输出路径。调用方测试覆盖 prepared index、trajectory root、portable-native manifest/journal、confidence pointer 及 refold slot。 |
| F4 | PASS | 更新 `CONTEXT.md`、本节及 `repository_mental_model.md`，分别记录 retention policy、packed SQLite 默认布局、既有 checkpoint reopen 规则与 caller compaction 边界。 |
| F5、G1、G6 | PASS（可用测试）/ BLOCKED（指定完整命令） | Astrolabe_a13_schema_runtime_20261118.sif 内运行新增聚焦测试、`test_retention_and_storage.py`、`test_protein_beam.py` 与 `test_rna_beam.py`：71 passed。用户指定的完整命令因仓库不存在 `tests/test_trajectory_recovery.py` 而在收集阶段退出 4；`tests/test_default_confidence.py` 也不存在。没有创建范围外测试文件。 |
| F5 | PASS | 同一 SIF 内运行 `python3 scripts/validation/architecture_ratchet.py --json`：新增指标 17，细节全部位于并行 refinement 所有的文件；现有 21 个 baseline 指标均未超 ceiling。九个迁移文件 0 命中。 |
| F3 | PASS | `git diff --check` 退出 0；提交只包含本次 14 个允许路径。 |

结构去重和 retention 模式的具体运行入口仍由各自运行 owner 接线。新增
architecture metric 当前还显示九个模块之外的 17 个 root literal；这些文件不属于
本分支写入范围，refinement owner 由并行 Wave 2B 分支负责。

#### Historical archive comparison

归档提交 c99d02b（refs/archive/branches/workspace/run-repeats-gpus-before-main-20261201）
已有打包实现；对照本次基线 a0e00a3 的消费者，DataStore 尚不能写入或重开该格式。
历史对照记录的是该归档功能首次恢复前后的结果，不代表当前布局默认值。当前新
checkpoint 默认使用 packed SQLite；显式 directory 模式和既有目录 checkpoint 仍按
其原布局工作。此 framework DataStore 规则不改变 .trajectory/data 或 posthoc 的
逐样本存储。

验收证据在 /tmp/astrolabe-archive-restore.dVggCy/evidence。使用 f102 即时 CPU，
Astrolabe_a13_schema_runtime_20261118.sif 的 /alphafold3_venv/bin/python，按证据目录
profile.json 启动；CUDA_VISIBLE_DEVICES 为空，未排队。先从仓库外运行
astrolabe run -t profiling_cpu_example --overlay archive-beam.yaml --no-chdir
--overrides out_dir=OUT，固定种子 17、20 残基示例和 3 次评价预算：
基线在 sqlite 环境设置下仍写目录，候选写 SQLite。两边最终保留的两条实际序列、
评价顺序与三次评价分数 0.10、0.05、0.05 均相同（packed-*-beam.json、
packed-*-evaluations.json）。对照只比较公开评分和候选，不用文件摘要代替行为。

使用相同输入另配 evaluator.evaluator_terms.sequence._type=dummy
profiling.enabled=false，让当前恢复入口能核实无权重的组件清单。两种存储各运行
一份；随后用 astrolabe run -t profiling_cpu_example --standalone RUN/config.yaml
--no-chdir --overrides search.resume=true out_dir=RUN，并给相反的环境设置。
两份均重开成功、沿用原存储，已有 2 个提案及 3 次评价，新增提案与评价均为 0
（dummy-*-resume.log 和各自的 01_evaluations.jsonl）。
原 SequenceEvaluator 的已完成运行被现行资产核验拒绝（packed-resume.log）；
本次修复没有放宽这一限制。混合布局和新运行中的未知环境值均被实际入口拒绝
（mixed-layout.log、invalid-layout.log）。

| 验收条款 | 状态与实际范围 |
| --- | --- |
| B1、B3、F1、G2、G3 | PASS。核对 git for-each-ref refs/archive、git log、归档实现和 .framework/DataStore 的调用点；基线忽略 sqlite，恢复后 Runtime 和 finalization 仍共用 DataStore。 |
| C6、D2、D6、D7、E1、E5、F4、F5、G1 | PASS。外部目录 CLI 的有效默认、打包、同输入对照、恢复读取和错误诊断如上；不是性能或模型数值结论。 |
| C7、G5 | PASS（公开 CLI 完成态重开）；BLOCKED（形式验收）。本轮未重新注入进程崩溃、同主机竞争或断电；不据此声称跨节点锁可靠或能恢复缺失的原生回执。原 Runtime 形式验收锚点早于本轮基线的 runtime.py、store.py、types.py；verify_runtime_recovery.py --self-test 含源码哈希校验和单元测试，按本任务约定未执行，也没有更新旧 coverage 回执来宣称已通过。 |
| F2、F3、G4、G6 | PASS。隔离分支 codex/restore-archived-capabilities，只提交本次负责的文件；使用本机即时 CPU，未修改其他运行或工作树。核对命令 git diff --check、git status --short 及本地 main 祖先。 |
| A1–A6、C1–C5、D3–D5、E2–E4、E6–E9 | N/A。没有改变搜索、模型、样本或评分合同，不交付科学预测、结构批次或性能结果。 |

<a id="remaining-archive-restoration"></a>

## 2026-12-05 · repeat_design、引导式 MembraneMPNN 与原生物理轴

归档源是 `135dfc1`／`42cb5d3`（typed repeat design）、
`1b6cfa2`（引导膜组成）和 `8103e85`（逐样本物理轴）。以
`1e78c36a` 对照归档补丁、现有注册表及消费者，合并候选还保留
`8dcad4ba` 引入的共用 RF3 stdio 控制。该主线提交将两段未解冲突
写进 `astrolabe/cli.py`，两次 Uplift 启动在创建模型前均报语法错误。
修复后只保留 `b3ac720c` 迁移后的 `posthoc refold-export`／`refold-run`
及注册后端，不复活旧 DB 一键 CLI 或解释器提示文件。另有一处启动表达式校验
仍引用已移除的 `source_specs`，改为读取同轮启动使用的 `loss_index()`；
两次同源失败的回执同样保留在 `integration/*-attempt2.json`，未发出模型请求。

完整证据在 `/tmp/astrolabe-remaining-restore.kJ3AA1/evidence`。CPU 与 GPU 验收均使用 f102 即时资源，
主程序 Python 为
`Astrolabe_a13_schema_runtime_20261118.sif:/alphafold3_venv/bin/python`；
RF3 继续使用原 stock Foundry 独立解释器。所有路径指向验证目录或只读原输入，
未提交生产作业。

### 固定归档 repeat_design

入口为 `astrolabe run --standalone CONFIG`。配置选
`stages.default.trial.type: repeat_design`，由现行 `DesignRun`、
`Runtime`、sequential/beam 预算和各家族注册操作执行。样例用一个两轮 Work，
算上根评价共 3 次评价、22 次带 RNG 回执的调用。C3 中 A/B/C 共 216 残基，
共享一个固定序列变量；packing 映射选中 A:2、B:2、C:2，以 B:2 为锚。

| 实际配置或控制 | 审查结果 |
| --- | --- |
| 三残基 PDB，sequential，seed 17 | 质心距 3.8／5.8／7.8 Å；完成后以 `recovery.resume=true` 重开，仍是原 22 次调用，改变平移参数拒绝。 |
| `01_C3_seed2503_step024_reference.cif`，beam，seed 17 | 质心距 0.89290149／2.47846184／4.41455242 Å。 |
| 同 C3，固定序列 PyRosetta 2026.3 repack | 两轮 216 个 Cα 最大坐标位移为 0 Å；每轮 792 个共有侧链原子中 702 个移动超过 0.01 Å。只验证几何和门槛，不声称 Rosetta 能量逐值重放。高能量门槛对照两轮为 `threshold_skipped`，公开 resume 拒绝无可移植原生状态。 |
| 归档 evaluator 未启用 `coordinate_frame` | 可选时两轮均保留显式 skip，质心距 3.8／3.8／3.8 Å；必需时退出 2，不创建已完成运行。 |
| C3 的 beam 预算改为 2 | 退出 2，因为根和一份两轮 Work 至少需要 3 次评价。 |

原 recipe、选中项、有效配置、Git／环境与输入身份见 `repeat_design.json`、
`config.yaml`、`provenance.json`。完整交互在 `landing-final/` 的逐项配置、
CLI 日志与 `retained-receipts.jsonl`；后者由
[`read_receipt.py`](../../verification/trial/repeat-design/read_receipt.py)
从 Runtime 读取，不恢复 RNG。未把原生 AF3 初猜或 LigandMPNN packed 提案伪装成
坐标回放；两项能力仍未迁入。`combined-cpu/` 保留实际 `setup` 对
Gemmi／PyRosetta 的依赖计划，以及普通 `container_smoke` 的 Dummy 对照（seed 17，
一条 assessment，pLDDT 0.9，目标值 0）。

### 引导式 MembraneMPNN

`BL1-MembraneAF3.v4-cFiveLayerComposition / trial-001` 的原 PDB、定向参考、
单 CCD 链 B、A:13 共价端点、原 checkpoint、seed 20261118、温度 0.1、
每轮 20 条、最多 12 轮均保留。以
`uplift run astrolabe ... --backend local --gpu-admission shared --gpu-admission-wait no-wait`
调用现行 `astrolabe run --standalone` 的 `proposal_only`。
同一 daemon 加载权重一次、完成两轮：66 个编辑位点和原膜标签一致，
联合通过数为 0/20 与 17/20；第二轮原生第 19 条与归档逐位一致，
61 个编辑都在掩码内，A:13 未动。原生结果没有裁剪。
合并候选 `7e20e8f4` 重新通过同一比较；运行
`0f8c22ac39354551a595e7909964f05e` 的对照、公开目录和两次模型请求在
`qualified-main/guided.compare.json`、`guided.catalog.json`、
`guided-model-requests.jsonl`。

把预算改为 65 的专门反例返回 `membrane_composition_budget_insufficient`，
`after_sequences=null`，模型 request_started 为 0；
错误使用全局标签权重在实际配置入口退出 2。见 `membrane/controls/`。
首两次启动分别因 trace 路径不可见和归档单 CCD 的旧 AF3-only 守卫失败，
均未发出模型采样，不计为原生样本。修复只允许 `generated_structure`
验证已给定的单 CCD 坐标，不给非 AF3 模型开启新的化学输入。没有启动后续 AF3
评价或恢复旧联合调度器。

### Boltz-1／RF3

从 `audit-15` 的记录和原命令恢复单链 `ACDEFGHIKLMNPQRSTVWY`、
请求 seed 17、原 checkpoint、两份 diffusion 样本和 `source: sample`
的 A:1／A:2 Loss。Boltz-1（`cb04aec`）是 1 recycle / 2 diffusion
steps，PAE 与 PDE 写出开启；RF3 stock Foundry（`4010e3e2e`）是 3 / 50。
其中只将已退役的路由语法换成 `search.algorithm: beam`；两个本机 GPU
使用原分配，各 18000 MiB 准入预算。原命令、环境和完成任务的回执分别
在 `axes/*.command.txt`、`axes/*.runtime.json`、`axes/*-status.json`；
主线新增 RF3 stdio 协议后的合并候选 `7e20e8f4` 用原条件再次通过。
最终两次命令、公开回执、逐样本冷读及 Structset 记录在 `qualified-main/`。

| 后端与合并候选 Uplift run ID | 原生 Raw 冷读 | Structset 的原目标值 |
| --- | --- | --- |
| Boltz-1 · `cbc72f2ce10d449b8c562cb2823480b3` | 2/2 均为 167 个原子，pLDDT 及 PAE/PDE 的各条轴都是 A:1…20。保留原生 ranks 0/1 和缺失的样本 seed；选 rank 0，代表 CIF 对齐原子后最大分量差 0.0005000000001018634 Å。 | 0.4604797512292862 |
| RF3 · `73c87cefa23f4922af9839cbe76a39bd` | 2/2 均为 167 个原子，pLDDT 及 PAE/PDE 的各条轴都是 A:1…20。保留 seed 17 的 sample-0/1；选 sample-0，代表 CIF 最大分量差 0 Å。 | 0.6877439548373222 |

两值均与归档一致。每份矩阵的两条轴来自同一原生样本，未按形状猜标签。
用 [`read_native_raw.py`](../../verification/evaluator_unification/audit15-physical-axes/read_native_raw.py)
在新 CPU 进程核对持久 Raw：通过交付的 `native_beam` 公开回执定位确切的原运行，
用 Runtime/DataStore 所有者读工作结果，未扫描 results 或重调模型。原 CLI
用关闭 PDE 写出的对照在模型派发前拒绝必需 PDE，并未填 0。
本轮不认证其他 Boltz/Foundry 版本、复杂多链、混合聚合物、压缩布局或性能。

当时的 Uplift 仍用旧 `branching/owner=native_refinement` 识别 beam，
因而在原生退出 0 后误找 `scores.csv`。隔离的 Uplift adapter 识别
`routing.algorithm: beam`，对原两次尝试执行
`uplift collect OUT --revalidate --results all --keep-worker-attempts`，
保持 attempt 不变、不重新推理；随后 `structset ingest uplift OUT --managed --batch NAME`、
`batch show NAME --tasks`、`scores list NAME --by-structure` 均走公开入口。
补丁与原诊断保存在 `axes/uplift-beam-route.patch`、
`axes/*-attempt1.json`。未修改全局 Uplift 或切换生产入口。

**Uplift 后续修复（2026-12-05）。** `custom_scripts` 本地 `main@a658a46`
的正式入口已能交付新版 `beam`；不再需要上述隔离收集器。新版 CPU
beam 首次运行直接交付；原先因回执被拒的 attempt 用正式
`collect --revalidate` 原地回收，旧 beam 和普通 `scores.csv` 路径也通过。
Boltz-1 和 RF3 在原科学设置下重新执行后，由同一个正式 CLI 回收各自的原
attempt；回收没有新增模型请求，Structset 的目标值和代表坐标解析均通过。
新增回执位于 `/tmp/uplift-beam-compat.zeeMI7/`，验收记录见
`custom_scripts/docs/uplift-validation.md#astrolabe-native-beam-routing`。

| 验收条款 | 状态与实际范围 |
| --- | --- |
| A1–A3、A6、B1–B5 | PASS（上述固定配置）。公开 CLI 实跑及持久读回证明组件映射、候选／样本身份、可选跳过、原生预算和必需拒绝。 |
| C1、C3、C6 | PASS（一个驻留 LigandMPNN 的两次请求、本机 shared/no-wait、错误权重和缺失 PDE 拒绝）。不把一次 GPU 校验推广为多卡并行或性能资格。 |
| C7、G5 | PASS（完成态重开、现有尝试重新验证、技术失败保留）；BLOCKED（本轮未注入新的中断，不重认证未知请求或跨节点恢复）。 |
| D1–D2、D5–D7、E1–E3、E5、E7–E8 | PASS。正式入口、有效配置和外部目录；无网络构建 wheel 并安装到空目标目录，安装版真实跑完单体样例、包含 MembraneMPNN preset 和参考资源（`wheel/`）。分别用原条件比较；Uplift 交付和 Structset 数值限于经修复的隔离收集器。 |
| F1–F6、G1–G4、G6 | PASS（本次目标）。各能力只合入实际拥有者；Git 冲突诊断和原生失败保留；`git diff --check`，只暂存本任务的改动。 |
| A4–A5、C2、C4–C5、D3–D4、E4、E6、E9 | N/A。未改联合结构生成、缓存调度、并行重复、CLI 补全或跨复制样本统计，不引入新排序规则或性能声明。 |

## 已记录的历史验证

以下数字来自原交付记录。文档同步没有重新运行这些测试；
当前验收按[验证阶梯](../developer_guide.md#validation)选择。

新增的 `tests/test_unified_control_surface.py` 使用轻量 typed stepper 和 AST
结构检查，不加载模型：

```text
6 passed
```

它验证 `Astrolabe(ControlRun(runtime=None))` 恰好调用一次共享
`coordinator.drive()`；process-lifetime policy 若消耗 Python/NumPy RNG，
必须抛出 `ValueError`、精确恢复 RNG 且不调用 Trial。迁移入口没有本地
while/薄 wrapper generation loop，
并以实际源码拒绝 `BeamSearchState`、`fill_generation` 和
`protein_beam_dispatch` 回退。RNA 三个公共 facade 必须存在并向其有界
scientific adapter 前向，同时整个模块不得恢复 while 控制循环；测试不依赖
私有 helper 名称。paper `_run()` 的 AST 不包含 RNA 专用字面量或 `run_count`
循环，也不按 execution engine 驱动循环或分派。

2026-10-31 的最终整合范围为 **469 个去重用例**，覆盖统一内核、所有迁移
入口、paper/repeat、默认阶段/接受、调用配额及既有结构的根校准/几何检查。
主批为 463 passed、6 failed；五处失败来自旧 pycache 中的容器挂载路径，
一处来自模拟运行缺少路径资产。用独立 `PYTHONPYCACHEPREFIX` 和明确的
仅供 metadata 测试使用的资产修正环境后，补验 9 passed，覆盖全部六处原失败。
该范围的每个用例均有通过记录；不是声称单次运行显示 469 passed。

测试使用真实 jsonschema 4.26.0、现有 Python 3.11 CPU 镜像；原工程输入及
已有预测结果只读绑定，未重新推理。工程 fixture 按字节复用原有文件；仅被
mock 的模型测试使用假资产验证路径/stat 合约，未将其用于科学计算。
candidate batch 单独 27 passed，控制 journal/branching/executor 等批次有重叠，
不额外相加作为总量。

各 wrapper 产生的 typed `Scored` candidate/evidence/assessment 身份、完整
history 和 domain 校验由对应领域回归覆盖；本控制面测试不重复这些科学测试。

这些结果只证明 CPU 控制结构、typed 交接和既有测试中的科学行为，不是 GPU
数值等价、吞吐、provider 部署、真实 checkpoint 或完整历史恢复的资格证明。
GPU/provider 验收仍待完成。

## Standalone pH batch boundary

`posthoc ph-batch` is a finite batch of independent construct operations, not
a search or a trial policy: it delegates physical scoring to the native endpoint
producers and sequence sampling to the pinned Proton Gibbs implementation.
Sequence threading publishes a derived PDB, never a prediction replacement.
The uplift adapter checks coverage and metric-failure receipts at collection.
The CLI checks the declared cases, samples, metric rows, failure records,
and completion counts before re-export. For local container operation the
launcher uses a matching `posthoc ph-batch` profile when supplied, otherwise
the existing `run` profile with GPU visibility disabled.

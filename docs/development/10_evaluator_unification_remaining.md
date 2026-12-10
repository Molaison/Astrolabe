# Evaluator 统一：未完成事项

**2026-12-10 主线更新。** 下方以 12 月 5 日为起点的表是需求和当时的缺口，
不是当前支持矩阵。普通轨迹和串行 refinement 已为指定的 ESMFold1 标量组及
CPU 控制组验证限定引用、预期来源分母和成员失败传播；
[已验收与仍拒绝的组合](../../verification/evaluator_unification/01_group_scalar_acceptance.md)按真实入口列出。
队列容量不等于原生抽样数。普通 Beam 的 CPU 补位、可恢复的同父供给、共享注册表
和无权重双 CUDA 端点分别有验收；不能拼接为所有模型都可并发且端到端提速。
见[六包实施台账](../architecture_convergence.md#six-package-architecture-integration-2026-12-10)。


本页登记以 `34f498b` 为起点的 Evaluator 统一改动留下的实现和验收缺口。已通过的原生 CPU 准备、AF3 归档重放、单卡单并发和 GPU 运行在[实施台账](08_evaluator_score_execution.md#实施验收)记录。它们不证明同卡多 worker、所有后端的权重前向或所有 Core 条件已经通过。后端支持与拒绝的现状见[逐后端矩阵](08_evaluator_score_execution.md#分后端支持拒绝和未验证)，这里不重复已经关闭的事项。

<a id="beam-evaluator-open-work"></a>
## 用户确认需要克服：Beam 的 Evaluator 流水线（2026-12-05，均待实施或待验收）

本清单由用户要求从[实际源码分析](08_evaluator_score_execution.md#evaluator-pipeline-review)明确落为待解决问题；不表示已授权修改代码，也不覆盖下方既有缺口。**目标：候选 1 的 GPU 前向期间，CPU 可准备候选 2、3、4；一张 GPU 在安全准入下可并发多个请求，完成后持续补位；Beam 保持原有评价预算、候选身份和选代语义。** 下表的 owner 是应扩展的现有代码位置，不是新增组件。状态是当前主线盘点，相关历史证据只覆盖各自注明的模型、环境和输入。

| 待克服的问题 / 现有 owner | 完成条件与依赖 | 状态 |
| --- | --- | --- |
| **统一 Evaluator 公共入口，退役伪 Evaluator。** [`evaluators/base.py`](../../astrolabe/evaluators/base.py)、[`evaluators/utils.py`](../../astrolabe/evaluators/utils.py)、[`run.py`](../../run.py) 仍有 `evaluate`、Core、sample Loss 等分歧，`sequence`、`generated_structure` 仍被配置和调用。 | 所有实际消费者迁到一个公共请求/结果合同；被退役旧入口直接报错并提示新写法。纯序列 Loss 不隐式预测；RFD4 及其他真实生成结构能经显式 alias 交接；保留候选–序列–结构绑定。清查 `--proposal-only`、恢复、posthoc、CLI/环境规划及现有配置，不按同名删除真实生成结构 owner。 | 待实施；逐后端/消费者验收待做。 |
| **多个 Evaluator、分数平均与引用。** [`StageUnit`](../../astrolabe/stage_manager.py) 当前只选一个 alias，[`Scores.merge`](../../astrolabe/evaluators/scores.py) 对同指标是后发布覆盖。 | 同候选可按配置运行多个 alias；可比同名分数先各自样本归约、再按 Evaluator 等权平均；配置阶段可能发生归约即警告；缺少预期来源时合并值不可用，限定值仍可用。显式结构来源与数值统一引用、唯一简写/歧义报错接通实际 Mutator/Score/Loss；除显式结构表达式外，结构测量只读 Evaluator 直接预测结构。预期来源具体声明和不兼容指标诊断仍待定。 | 用户主要规则已定；接口、来源口径和验证待完成。 |
| **CPU 预处理无法可靠跨候选提前并行。** AF3 [`prepare_input`](../../astrolabe/evaluators/alphafold3.py) 使用实例 `self.kwargs`，[`featurisation_environment`](../../astrolabe/af3_featurisation_settings.py) 有进程内锁。 | 冻结候选、结构/条件、模型配置与 seed；隔离候选的可变状态、环境和 RNG，复用适配的隔离 worker，避免每候选加载 GPU 权重。真实验证候选 2–4 的 CPU 准备与候选 1 的 GPU 前向区间重叠，且输入不串线；适当限制 CPU/RAM。实例交叉覆盖目前是源码推断，不是已复现缺陷。 | 待实施；AF3 及其他后端分别核对。 |
| **GPU 容量预留与纯 CPU 准备捆绑。** [`EvaluatorStages` / `run_evaluator`](../../astrolabe/model_execution.py) 在 prepare 前取得贯穿 finalize 的容量租约。 | 将真正不触碰设备的准备与上传/设备阶段按后端事实拆开；纯 CPU 阶段不无谓占 GPU 执行槽或请求工作区。GPU 真实完成才释放计算槽，权重/输入/原始输出等显存按实际存活期保留和计量；未经拆分的后端按真实资源保守执行。 | 待实施；原生边界和内存生命周期待验证。 |
| **CPU 准备、GPU 前向和 CPU Score 容量耦合。** [`configured_refinement`](../../astrolabe/design/configured_refinement.py) 要求 `in_flight <= workers`；[`parallel_refinement`](../../astrolabe/design/parallel_refinement.py) 两个 worker 池共用 `workers` 设置。 | 扩展既有搜索/资源 owner，分别控制 CPU 准备、每设备 GPU 请求和 CPU Score；就绪后及时补位。候选数和待处理字节数均有上限，队列满时对上游反压；不引入第二套预算/搜索循环。 | 待实施；有效配置、资源/队列对照待做。 |
| **单 GPU 多请求与共享准入未形成通用能力。** [`runtime/admission.py`](../../astrolabe/runtime/admission.py) 有物理 GPU 容量与围栏；[`runtime/evaluation.py`](../../astrolabe/runtime/evaluation.py) 当前拒绝 request-local AF3 owner 与 broker 组合。 | 在已授权主机/设备和资源预算内，分别核对同 owner 多请求与多 owner 权重副本的隔离、RNG、实际显存与完成点；扩展现有资源 owner，支持经过资格验证的同卡补位/动态并发，不绕过 broker 或干扰其他作业。AF3 指定设备/形状的历史双进程资格不能外推其他后端。 | AF3 固定条件有历史证据；通用实现及其他后端待验收。 |
| **乱序执行容易被有序交付或缓冲上限卡住。** [`BranchExecutor`](../../astrolabe/design/branch_execution.py) 有序交付，`_ScoreHandoff` 单独发布预测/Score credit。 | 区分设备完成/资源补位与按策略顺序提交；结果乱序也须绑定原 candidate/alias/请求，保持 Beam 选择、tie-break、预算和比较上下文。检查早序候选慢或 unknown、后续完成、缓冲满和反压，既避免无界缓存，也不因顺序要求无谓闲置已释放 GPU。 | 待实施/待验收；不得改变科学策略。 |
| **已确认失败、unknown 和重试未统一到候选级。** [`refinement_worker`](../../astrolabe/design/refinement_worker.py) 的 issued 后异常保守为 unknown；[`Runtime`](../../astrolabe/design/runtime.py) 对 failed slot 不自动再发。 | 已发出终态未知请求由原 owner 对账，不自动重投；仅在资源围栏安全且策略允许时，已批准且无依赖的其他工作才可继续，必需未知结果未解决前不提交依赖它的候选/选代。同卡共享 owner 或租约受围栏限制时，其他请求也可能必须等待。确认失败后的技术重试必须关联原 attempt、保留失败证据和相同科学条件；预测 Raw 已确认且私有 CPU Score 安全可重做时不得重推模型。Evaluator 失败不算候选科学拒绝。**默认是否重试、上限及哪些终态错误可重试仍待用户决定。** | 状态围栏局部已有；候选级隔离、可核对终态及重试待设计/验收。 |
| **必需/可选多 Evaluator 的依赖传播。** 当前 typed `required` 是输入条件，不等于整个 Evaluator 可选。 | 默认必需；允许显式配置独立可选 Evaluator，且仅无必需下游依赖时可在其确认失败后继续。可选不等于从已定义的预期平均分母中偷偷删除；执行失败、指标缺失、unknown 和可选跳过均分开呈现。 | 用户规则已定；实现及真实失败路径待验收。 |
| **非必要文件与恢复证据的边界。** 当前 [`execution_audit.json`](../../astrolabe/execution_audit.py) 是观察文件、不是精确恢复引擎；已有 Raw/状态由各自 owner 管理。 | 审核实际消费者，把非必要额外 JSON 列为退役候选；必要身份和恢复状态复用既有 owner，不按候选新增平行记录文件，不删除已有运行产物、检查点或未知请求证据。 | 待逐项审计，不能因压缩文件丢失可恢复性。 |
| **端到端正确性与吞吐未证明。** 历史 AF3 同卡双进程只在指定 GPU、权重和形状有范围有限的证据。 | 用同一批 Beam 候选、seed、权重、后端和选代策略，对照串行、CPU 预取、预取+同 GPU 多请求。验证候选身份、逐样本输出、最终 Beam 成员、真实 CPU/GPU 时间重叠、GPU 空档、稳态与端到端吞吐、RAM/显存/队列峰值；再对照失败、unknown、CPU Score 恢复和队列满。逐后端区分未支持、未验证和通过；测试不得排队。 | 待实际运行；不以已启动 worker 或现有单条件结果代替。 |

<a id="beam-evaluator-dependencies"></a>
### 依赖关系与实施顺序（设计，均待实施或验收）

**关键顺序：身份、已发出请求的 unknown 围栏和设备租约必须在并发派发前成立，而不是等流水线完成后补救。** 自动重试的默认策略尚待用户决定，但这不阻塞身份绑定、安全围栏、CPU 准备和不自动重试的流水线。下图的箭头表示上线该能力的前提，不表示所有实现工作只能串行；共同合同确定后，CPU、GPU 资格和 Beam 接口可并行调查。

```text
D0 固定候选/预算/seed/后端及搜索提交合同
 ├─ D1 请求身份、issued/unknown 对账与资源围栏
 ├─ D2 按候选隔离 CPU 准备、识别真正设备边界
 ├─ D3 盘点后端和设备的同卡并发资格
 └─ D6 梳理 Beam 提供候选和提交结果的现有合同

D1 + D2 → D4 单 GPU 执行槽：CPU 准备 → GPU → CPU Score 有界重叠
D1 + D3 → 安全进行新的同卡并发资格试验
D1 + D3 + D4 → D5 在通过资格的设备上启用同卡多个执行槽
D0 + D1 + D4 + D6 → Beam 接入并验证；D5 可随后增加同卡并发
D0 + D1 → D7 多 Evaluator、引用与预期来源；不阻塞单 Evaluator 流水线
D1 → D8 已确认失败的技术重试策略，默认和上限须由用户决定
```

| 阶段 / 现有 owner | 实施内容、前提与完成证据 |
| --- | --- |
| **D0 冻结工作与决策边界。** [`BranchingPolicy`](../../astrolabe/design/branching.py)、[`configured_refinement`](../../astrolabe/design/configured_refinement.py) | 固定同一代父节点、候选身份、预算、输入、模型/权重、精度、seed、原生样本数、打分和 Beam 的选择/停止规则；辨别 Beam width、候选供给量、CPU worker、GPU 并发和原生 batch，不互相替代。记录配置可用的资源与不支持的组合，派发前拒绝不满足的必需能力。**验证：**同一候选清单的搜索策略、tie-break、预算和 RNG 可追溯；不因加速而变成 best-of-N 或先完成先入选。 |
| **D1 请求与资源安全，跨越所有后续阶段。** [`Runtime`](../../astrolabe/design/runtime.py)、[`refinement_worker`](../../astrolabe/design/refinement_worker.py)、[`model_daemon`](../../astrolabe/runtime/model_daemon.py)、[`runtime/admission`](../../astrolabe/runtime/admission.py) | 沿现有 owner 绑定 generation/parent/candidate、Evaluator alias、请求、seed 和 attempt；复用必要状态及 Raw，不为每次执行新建额外 JSON。派发前确立 issued、失败、unknown、完成及租约/围栏责任；超时或连接丢失不能证明失败。原 owner 核对 unknown，不能重复派发；未知期间相关共享设备或 owner 受围栏约束。**验证：**断连、超时、完成回执丢失、进程重启时既不重复前向，也不把执行故障记成候选被拒；安全释放前不能重新使用有关资源。现有围栏只是基础，候选级隔离和对账并非已完成。 |
| **D2 可隔离的 CPU 准备。** [`alphafold3.py`](../../astrolabe/evaluators/alphafold3.py)、[`af3_featurisation_settings.py`](../../astrolabe/af3_featurisation_settings.py)、[`EvaluatorStages`](../../astrolabe/model_execution.py) | 确认每个后端真正纯 CPU 的输入解析、特征化与设备上传边界；准备结果绑定冻结后的候选、条件和 seed。AF3 的 `self.kwargs` 是实例可变状态，同进程特征化又受环境锁约束：需隔离请求状态并核对适配的进程/环境，不能假定增加线程就能同时准备；避免每个 CPU worker 重复加载 GPU 权重。纯 CPU 工作不应提前占用 GPU 执行槽，未证实的阶段保守处理。**验证：**使用不同候选检查输入无交叉覆盖，并设定 CPU/RAM 和待准备字节上限；与 GPU 前向的实际重叠在 D4 集成后验证，不把它设为 D4 的循环前提。 |
| **D3 同卡多请求资格。** [`runtime/admission`](../../astrolabe/runtime/admission.py)、[`runtime/evaluation`](../../astrolabe/runtime/evaluation.py) | 分别核对同 owner 多请求和多 owner/权重副本的隔离、RNG、实际前向重叠、显存峰值、设备完成与资源释放。D1 前可只读盘点，新的并发派发或资格试验必须先有 D1 安全围栏。对可用设备在已授权预算内准入；若后端不满足条件，保留单执行槽并说明原因。现有 AF3 request-local owner 与 broker 的拒绝是安全边界，不能直接删掉；过去特定条件下的 AF3 双进程证据不证明同 owner 或其他模型可并发。**验证：**有效并发和显存有实测、失败时围栏不被绕过；不从 worker 数推断 GPU 已并发。 |
| **D4 先接单槽流水线。** [`ParallelRefinementOwner` / `_ScoreHandoff`](../../astrolabe/design/parallel_refinement.py)、[`BranchingPolicy`](../../astrolabe/design/branching.py) | D1、D2 成立后，扩展现有 owner，把 CPU 准备队列、GPU 就绪队列、CPU Score 和结果交付接起来；分开控制 CPU 准备、GPU 执行、CPU Score 的容量。GPU 真正完成后才释放计算槽；权重、输入、原始输出或工作区仍存活时继续计入显存。队列按条数及字节有界，满时反压，不能以预取增加未授权候选。**验证：**单槽下 GPU 前向与其他候选准备及可并行 Score 的时间区间重叠；逐候选输出和串行基线匹配。 |
| **D5 在流水线上增加同卡执行槽。** 既有资源 owner 与 D4 流水线 | 依赖 D1、D3、D4；仅对已核验后端、设备、输入形状及内存预算使用 `k > 1`。有空槽时从同一就绪队列补位；设备计算完成和实际显存释放是不同事件。**验证：**记录多个请求的真实前向重叠、显存峰值、队列和端到端完成速率；无证据时不能宣称提速或自动增加槽数。 |
| **D6 Beam 对接与有序提交。** [`BranchExecutor`](../../astrolabe/design/branch_execution.py)、[`BranchingPolicy`](../../astrolabe/design/branching.py)、`_ScoreHandoff` | D0 后即可梳理候选供给和 generation 结束条件；最终接入依赖 D1、D4，D5 不是单槽 Beam 接入前提。允许 GPU/Score 乱序完成，设备空槽与原有 credit 可补位，但只按既有 Search 合同发布和选择，不能让最快候选改变父代、预算或选代。当前有序交付可能使慢的早序任务填满有界缓冲；Score credit 已能部分解耦，不能假设每次都会卡住。**验证：**改变完成顺序、让早序任务慢/unknown、填满缓冲，检查绑定、反压及最终成员与 tie-break；不能无界缓存或绕过未知结果。 |
| **D7 多 Evaluator 与引用。** [`StageUnit`](../../astrolabe/stage_manager.py)、[`Scores`](../../astrolabe/evaluators/scores.py) 和现有引用 owner | D0、D1 后可与单 Evaluator 流水线并行推进；多 Evaluator 端到端验收之前必须接通别名、预期来源、必需/可选依赖和用户已定的等权平均/缺失规则。配置阶段警告可能发生的归约，缺少预期来源的合并值不可用。**验证：**每个请求和指标属于正确 candidate/alias，失败不伪装成候选拒绝，显式限定值不被覆盖。来源具体声明等未决细节不得擅自定案。 |
| **D8 有条件的失败重试。** 现有 Runtime/attempt owner | D1 的安全对账从一开始就需要；只有确认原 attempt 终止且资源可安全释放后，才有资格按用户最终选择的策略重试。将新 attempt 关联到同一候选和原科学请求，保留失败证据并计入实际执行成本；不当成新候选或新样本。是否默认重试、上限和可重试错误仍需用户决定；在决定前不增加自动重试，保留现有 failed slot 不自动再发的行为，不阻塞 D2–D7 的独立工作。**验证：**unknown 不重发、已确认失败按已批准策略处理、Raw 已核实且私有 CPU Score 可安全重做时仅恢复 Score。 |

**请求怎样流动：**以同一父代已批准的 C1–C4 为例，CPU 把各自输入冻结并准备；C1 就绪后取得 GPU 准入，CPU 同时继续准备 C2–C4。C1 GPU 真正完成后进入有界 Raw/Score 交接，GPU 可从就绪队列取 C2，CPU 并行做 C1 的 Score 和剩余准备。若 D3 验证同卡可安全运行两个请求，可让 C1 与 C2 同时前向，任一真实完成后按可用资源补位；这是目标行为，不是现有通用能力，也不保证吞吐翻倍。C3 先于 C1 完成时，结果仍绑定 C3；Beam 按原有 generation 和选择合同决定何时提交，不按完成顺序选胜者。若 C1 unknown，原 owner 对账；能否继续同卡其他工作取决于围栏及策略，不得猜测资源已释放。

**验收对照：**同一批固定候选在相同模型、权重、精度、seed、原生样本数、搜索预算及资源条件下比较（1）串行 CPU/GPU，（2）CPU 提前准备加单 GPU 槽，（3）提前准备加已获资格的同卡多槽。分别记录冷/热、完整 wall time、完成候选数与吞吐、准备/前向/Score 区间、GPU 就绪等待和空档、队列与 RAM/显存峰值、失败/unknown/重试次数；比较逐候选结果、实际选代及 tie-break。要求精确一致，或遵循事先声明并经科学条件负责人确认的容差；不得在发现差异后擅自放宽。设备利用率、线程数、worker 启动和单段耗时均不能代替端到端证据。实际运行时使用项目公开入口和即时可用资源，测试不得排队；真实 GPU/原生后端验收需要另行实施授权。

## 尚未完成的实现和验收

| 优先级 | 项目与当前状态 | 完成条件 |
| --- | --- | --- |
| P1 | **AF3 已验证指定 GPU 和形状上的双进程前向。RF3、Chai-1 等仍有未拆开的原生调用。** AF3 的显式资格试验在共享 broker 下完成四轮前向重叠，第三条轨迹补位，12 份输出已与单 worker 对照。 | 其余候选后端分别接通 prepare、execute、finalize 和实际设备完成点，再按同模型、权重、输入及设备验证分段资源、并发、故障收尾和数值。AF3 资格仅覆盖试验绑定的 GPU、模型和形状。 |
| P0 | **Zfold 的 typed 二级结构缺 `both` 权重。** 完整核对固定源码随附归档（2,244,264,123 字节，34 个条目）及 `v0.0.8` 的六个发布分片（5,579,640,873 字节，50 个条目）。每套都只有一份 Zfold 权重。旧 `Zfold_checkpoint.pth` 的输入卷积为 `[32, 47, 1, 1]`，新版 `model.pt` 为 `[64, 47, 1, 1]`，两个版本的上游训练命令均指定 `LM`。固定源码的 `both` 需要 48 个输入通道。本地 `main@b62cbba` 已据此收窄 Core 能力。 | `Astrolabe-izo.54` 跟踪适配固定源码的 48 通道 Zfold 权重、对应 structRFM LM 与配置、原生前向和同路线 Rosetta 交付。旧包和新版的归档清单与张量形状分别在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo54-zfold-ss.p6t91rrm` 和 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo54-upstream-publication.q8102f34`。[原发布归档](https://doi.org/10.5281/zenodo.16754363) · [新版发布](https://github.com/heqin-zhu/structRFM/releases/tag/v0.0.8) · [固定源码的输入层](https://github.com/heqin-zhu/structRFM/blob/f0c1add19f8dfc786f16bc4abb7aa775dbadddbf/tasks/Zfold/src/Zfold/network/RNAformer.py#L254-L270) |
| P1 | **常驻迁移和失败收尾尚未覆盖全部兼容路径。** AF3、BioEmu2、OpenDDE 2.0.0 有同 owner 推理记录。Chai-1 stock GPU 有同 PID 连续请求记录，实测 stock 路径仍逐请求加载组件；Boltz-1 的 daemon ready 证据覆盖 CPU。部分 legacy subprocess、进程内和外接路径保留原行为。 | 逐个核对 registry 的模型执行路径，迁移仍逐请求加载模型的入口；实际使用的后端以两个兼容请求验证一次加载、同 owner 重用、逐请求结果身份、错误及退出后的清理。只完成 ready 的后端保留推理验收缺项。 |
| P1 | **RF3 与 Protenix 的逐链 MSA 复用已通过真实输入准备对照。** RF3 exact 的 8 对缓存开关坐标逐值一致。Protenix 双链各 301 行 A3M 通过准备与 RNG 对照，仅更换 B 的 A3M 时 A 命中、B 重新读取。已实际计量准备、传输、前向和写出。[配对与计时](../../verification/rf3_preparation/20261203_replay.md) | 端到端尚未取得稳定提速证据。Protenix 整段精确性另见下一行。 |
| P1 | **Protenix 原配置的精确对照失败。** 关闭复用后 8 对重复均超过原 0.001 Å 坐标阈值。恢复的单链 A20 已将首个差异定位到原生 CUDA `scatter_add_`，保留原配置和原阈值。[原生算子对照](../../verification/rf3_preparation/20261203_protenix_attribution.md) | 整段精确验收保持未通过。稳定的固定顺序聚合已在原算子输入上得到不同的浮点结果。若另行制定可复现的数值协议，须由科学条件负责人确认其比较口径。 |
| P1 | **BioEmu2 编译未达精确对照。** 本轮可选编译超过精确容差，仍默认关闭。AF3 只验证了已选签名下的等长序列变化。 | BioEmu2 在同后端环境固定编译器、精度及采样条件复验，达不到原口径时保持默认。其余适用后端分别核对冷/热执行、序列值变化复用及静态形状变化失效，报告实际样本数、输出偏差及完成耗时。 |
| P2 | **其余后端的输出轴、范围和经验性新能力继续补证。** `08` 的逐后端矩阵还有 CPU/归档以外的缺项，包括 RF3 / Chai-1 / Boltz-1 / Mol-1 / OpenDDE、ESMFold、RNA 后端和 Rosetta 的真实入口。独立跨模型复核没有返回可采信结果。 | 以目标分支真实 registry 为清单逐行关闭；沿公开入口、原生记录和实际调用核对字段、样本轴、单位及独有条件。新发现的等价语义纳入已有类型，不能等价则明确为专有能力。缺失字段保持缺失，天然不支持和本轮未验收分开记录。 |
| 未排期 | **Core 样本轴仍需补齐其他后端的原生布局。** AF3 已回放四份原生 pLDDT/PAE 样本，PDE 与显式配体轴已有 CPU 对照。`Astrolabe-izo.59` 已通过 typed Runtime 冷读两样本 pLDDT/PDE。配置型 AF3 Raw 的留存范围见 [Astrolabe-izo.29 合同](09_selector.md#raw-confidence-requery)。 | 按[交接合同](09_selector.md#selector-loss-evidence)核对其他后端的实际原子/残基/token 标签。配置型逐样本附件仍缺其他后端可验证的输入轴和原生多样本证据。 |

## 续做约定

本页不是切换模型、权重、种子、精度或部署的授权。使用即时可用资源和原有公开入口；无准入时保留缺项，不排队，不替换后端。每项关闭时在[实施台账](08_evaluator_score_execution.md#实施验收)更新目标提交、配置、对象数量、运行回执及能够支持的最窄结论。GPU 产物及预测分数沿 Uplift/Structset 公开入口核对。

已知不等价或不消费的能力，例如只有 learned CONTACT 而没有数值距离、只接受循环位置编码而没有共价闭合，保持现有明确拒绝；除非有原生证据，不作为待补的等价映射。

## 与本地 main 的合并核对

保留本地 `main` 的 AF2 `residue_order` 和 Evaluator 分支的逐样本结果。f102 CPU 对照使用同镜像、同一 `container_smoke` 配置及 seed 17；基线 `e5bf790` 和合并候选各完成一条 Dummy 起点评估，`scores.csv` 一致。用合并候选的实际 Sequence factory 核对可选 `FocusSites` 有跳过回执、必需 `FocusSites` 被拒绝；用之前的 AF2 单样本 CPU 归档重放坐标写出，确认返回四个可核对残基标签和一个选中样本。证据保存在 f102 `/tmp/astrolabe-evaluator-main-merge.6e59Pl`。这是 CPU 合并验收，不关闭本页任何 GPU 待办。

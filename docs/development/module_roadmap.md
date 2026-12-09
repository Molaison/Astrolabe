# Astrolabe 逐模块开发路线

**以一条能跑通并能区分错误的生产者 → 消费者交接作为开发单元。** 各模块可以并行开发，但共同身份、引用与提交规则先对齐。架构职责见[仓库架构](../repository_mental_model.md#design-model)，逐条实现和验收状态见[合同核对](#contract-audit)。

<a id="development-sequence"></a>
## 每条交接按四步开发

1. **先定边界与不变量。** 按[产物合同](module_handoffs.md#artifact-contract)写清输入、输出、负责发布和提交的 owner、允许的组合、依赖何时绑定及何时失效。用当前真实入口记录一个基线，区分要保留的科学行为和要改变的接口；不能先定一个新类名再去找职责。
2. **先接通一个完整调用，再提取共同入口。** 从有效配置到实际消费端走一遍正常用例，再做一个只改变身份、时序或关键输入的对照；不只验证适配器能返回对象。增加统一接口时，用另一种合法输入布局或后端接入同一条链，证明调用方没有依赖第一个样例的特例；实验语义不同的路径不要求数值相等。
3. **验收组合与可恢复边界。** 如果结果跨进程、跨阶段、落盘或参与状态提交，证明用过期对象、发生失败或中断、恢复后重读时，消费者不会串用结果或重复执行。再核对优化是否保留选样、预算和提交顺序；性能主张另量冷启动、稳态和吞吐，不能替代结果核对。纯计算模块只验其实际交接，不强加持久化或 daemon。
4. **先迁调用方，再退役旧入口。** 记录针对有效配置的映射、不可等价的旧定义、旧回执的读取与退出条件。兼容路径、新协议可用、默认切换和部署分别记录；不因新入口合并就删除旧口径。行为变更按[项目级开发规则](../repository_mental_model.md#cross-module-development-rules)独立验收。

<a id="module-handoffs"></a>
## 开发工作与交接条件

### 全局审视进度与下一轮（2026-12-05）

用户要求先记录目的与决定，继续审视仓库，暂不改代码。下列都是**待实施或待继续分析**，不是已经交付的能力：

1. **生成模型与 Initializer：**按骨架、序列、联合生成能力复用模型；序列采样的同类入口归并为模式，跨角色实际能力须逐项核对。本页下方有盘点。
2. **Mutator：**默认交付具体突变方案，而不是先合并概率；线性模式和池模式按用户确定的冲突规则处理。保留真实方案评分；高熵 cutoff 默认关闭，重复未接受的同父方案如何降权仍需确定。见 [Mutator 决定](mutator.md)。
3. **统一引用与 Evaluator：**结构和指标按生产者 alias 引用，唯一时可简写；移除用户指定的伪 Evaluator，统一接口，允许多个 Evaluator 并遵守已确定的平均、缺失与必需/可选规则。见[引用](module_handoffs.md#references)和 [Evaluator](08_evaluator_score_execution.md#evaluator-global-review-20261205)。
4. **Evaluator 吞吐和恢复：**目的为 CPU 提前准备、合格设备上的同卡多请求，以及 Beam 候选连续补位，同时保留原科学搜索语义；unknown 不自动重投。实施依赖见[待办](10_evaluator_unification_remaining.md#beam-evaluator-dependencies)。确认失败的默认重试策略仍待决定。
5. **接下来审 Search / Trial / Stage 和 Score / Loss：**从具体候选如何评分、进入搜索、接受或拒绝、阶段切换与缓存失效开始；再回查 Predocker、Selector、全局配置和旧入口迁移。上述模块是否合并、清理或改变策略须按实际代码和用户决定逐项审视。

**下一处需要判断的连接：**Mutator 的方案分数应如何进入后续筛选、排序或 Loss。当前 [`configured_refinement`](../../astrolabe/design/configured_refinement.py) 以 `LossEngine` 的加权结果作为搜索分数，[`BranchingPolicy`](../../astrolabe/design/branching.py) 默认按该分数选择；不同 Mutator 的熵、采样概率或能量不一定可比较。用户已要求真实方案分数作为后续依据，但未决定是否默认纳入目标、筛选或排名，不能将模型置信度直接等同设计目标，亦不能虚构缺失分数。

<a id="search-stage-review-20261205"></a>
### Search / Trial / Stage 与评分：实际入口初审（2026-12-05）

用户要求继续分析，不改代码。以下是 `main@89923f45` 的静态盘点，不是实际运行验收：

| 入口 | 实际行为 | 与统一目标的关系 |
| --- | --- | --- |
| **普通轨迹** | [`run.py`](../../run.py) 先取得 Mutator 提案、评价，再由 [`Decisions`](../../astrolabe/decision_maker.py) 按当前阶段的加权分数、hard gate、可选 Metropolis 或 soft threshold 决定接受；阶段入口是另一笔事务。 | 与 Beam 选择不是同一种算法。阶段转换可能改变 Evaluator、目标和分数；不能直接拿不同阶段的数值比较，或因试进失败撤销已接受的候选。 |
| **`search.algorithm: beam`** | [`configured_refinement`](../../astrolabe/design/configured_refinement.py) 将 Loss 的加权结果交给 [`BranchingPolicy`](../../astrolabe/design/branching.py)；默认按分数降序、ID 升序选择。明确拒绝启用 Metropolis，而不是把它静默忽略。 | 是共用搜索内核的一个配置化入口，但其能力与可恢复边界仍有拒绝项，不能说已经支持所有 Evaluator/Mutator/阶段组合。 |
| **`search.algorithm: protein_beam`** | [`protein_beam`](../../astrolabe/protein_beam.py) 接入同一个 `BranchingPolicy`，但额外限定 binder A/固定 target B、单阶段、单 AF3、单 LigandMPNN 和五项界面分数；支持 weighted 或固定指标方向的 Pareto，[`protein_beam_policy`](../../astrolabe/protein_beam_policy.py) 还按序列去重并执行相对根结构的门槛。 | 这些是特定蛋白界面协议及其现有结果定义，不是所有 Beam 搜索的通用前提。普通 Beam 默认排序不等于 Pareto；现有去重和 gate 不得因统一入口被丢掉。 |
| **`search.algorithm: rna_beam`** | [`rna_beam`](../../astrolabe/rna_beam.py) 也接入 `BranchingPolicy`，但保留归档 RNA 协议的 NA-MPNN、AF3 单 seed、指定分子布局及专用测量/输出条件。 | 共同的搜索控制可复用；已有 RNA 条件、计分、选样和结果交付需逐项迁移核对，不能把蛋白界面指标套到 RNA。 |

**评分边界：**[`LossEngine`](../../astrolabe/losses/base.py) 从 `Scores` 和已配置的 Loss 条目构造表达式上下文；Loss 条目目前既包括读取 pLDDT 等观测，也包括结构测量。搜索策略再消费目标值和/或多个指标。一个候选的预测成功、通过 gate、进入 Beam 前沿和普通轨迹接受，分别是不同事件；执行失败或 unknown 不能归为科学拒绝。

**用户选择 A，待实施：**将三种 Beam 入口收敛到共同 Beam 搜索合同，把蛋白界面及 RNA 的特定评分、gate、去重和输入约束放进显式可组合的协议/配置；保留已有科学算法，不把加权排序、Pareto、普通轨迹接受或 RNA 测量替换成同一个公式。迁移前须逐条核对配置、模型调用、候选去重、参考根、预算、恢复、选代和实际消费者；退役的旧入口报错并提示新写法，不静默改变旧运行或删除历史产物。具体公开语法及哪些协议能表达为通用组件仍待设计，不以共同调用 `BranchingPolicy` 推断整套入口已经统一。

**继续审 Score / Loss：**当前 [`evaluation_metric_reference`](../../astrolabe/evaluators/evaluation_metric_reference.py) 支持 Evaluator 的 `plddt`、`ptm`、`iptm` 报表标量，以及符合特定合同的 Rosetta scoped scalar；但不支持用户要求的统一 Mutator 原生能量和任意生产者的带轴数值引用。此前误写“仅覆盖三个标量”，已按 [`resolve_evaluation_scalar`](../../astrolabe/evaluators/evidence.py) 和 [`startup_validation`](../../astrolabe/startup_validation.py) 更正。[`LossEngine`](../../astrolabe/losses/base.py) 则同时提取观测、调用评分函数并计算目标表达式。来源、作用域、计算阶段和搜索消费边界见 [Score / Loss 分析](loss.md#score-search-review-20261205)。

### 全局审视顺序：Mutator 之后先看 Evaluator（2026-12-05，分析建议）

用户要求先按实际代码、文档和历史逐模块审视并记录，不授权开始改代码。已讨论 Initializer、跨角色生成模型、生产者引用及 Mutator 组合；**建议下一轮先审 Evaluator → Score/Loss 的交接，再审 Trial/Stage/Search 的候选领取、评价和接受**，随后逐项回查 Predocker、Selector 与全局配置/迁移。此顺序是分析建议，不代表这些模块已验收，或用户已决定要保留、合并或退役某个入口。

当前普通轨迹在 [`run.py`](../../run.py) 先领取或产生 Mutator 提案，再调用当前 Evaluator，之后经 Loss 和 Decision 决定是否接受；候选接受和阶段试进是两个提交边界。被接受或阶段变化时已有候选供给器失效逻辑，具体可复用条件见[候选供给](module_handoffs.md#proposal-supply)。因此若尚未明确候选如何得到结构、评分和对应样本，就不能准确决定池中候选的评价、反馈降权或接受语义。

实际 [`EvaluatorRegistry`](../../astrolabe/evaluators/registry.py) 的工厂在 [`evaluators/utils.py`](../../astrolabe/evaluators/utils.py) 登记，除 AF3、RF3、AF2、ESMFold、Chai、Boltz、Protenix、BioEmu、RNA 等后端外，还包含无需结构预测的 `sequence`、测试用 `dummy`、转交当前生成坐标的 `generated_structure` 和 Rosetta 结构测量。它们当前共享 Evaluator 角色，不代表输出相同：[`SequenceEvaluator`](../../astrolabe/evaluators/sequence.py) 不做结构预测；[`GeneratedStructureEvaluator`](../../astrolabe/evaluators/generated_structure.py) 校验并交付已有坐标而不推理；[`DummyEvaluator`](../../astrolabe/evaluators/dummy.py) 的固定分数是测试控制，不是预测证据。用户已决定移除前两类 Evaluator，其他入口尚待逐项审视。

共享路径尚非所有运行都走同一入口：[`Evaluator.evaluate_core()`](../../astrolabe/evaluators/base.py) 核对请求、输入能力和条件，必需不支持则拒绝、可选不支持则记录跳过；当前 [`run.py::_observe_evaluation`](../../run.py) 根据逐样本 Loss、输入条件等走 `evaluate_for_sample_loss`、`evaluate_core` 或旧 `evaluate`。数值由 [`Scores`](../../astrolabe/evaluators/scores.py) 分 scope 保存，结构在 artifacts；原始样本与派生结构不能凭序列或位置猜测配对。近历史 `217d9112` 统一分 scope 评分存储，`2f7cc9e2` 等继续修正坐标和样本来源；这些提交及[现状台账](08_evaluator_score_execution.md)不证明所有后端或入口完成统一。[未完成事项](10_evaluator_unification_remaining.md)将缺实现、缺原生验收和外部权重阻塞分开记录。

用户随后选择保留广义 Evaluator 工作流角色，同时要求移除 `sequence` 与 `generated_structure` Evaluator、统一对外接口和引用，并允许多个 Evaluator 的同名分数在各自样本归约后等权平均；配置阶段只要可能发生此归约必须警告，缺少预期来源时合并值不可用。Evaluator 默认必需，可显式选择独立的可选 Evaluator，执行失败不算候选被拒绝。不需要额外的非必要 JSON 等文件，运行时必要身份仍须保留。按后端实际输入、是否推理、输出结构/样本/数值、约束消费、配置与旧入口继续逐项盘点。候选、具体样本、产物来源、Loss 与接受决策不可混用；预期来源界定、不兼容指标、重试策略及批量搜索语义仍待确定。见[Evaluator 决定与迁移入口](08_evaluator_score_execution.md#evaluator-global-review-20261205)。

**2026-12-05 用户决定，实施待完成：**Initializer、Mutator、Predocker 是组件参与工作流的角色，不应按角色人为拆成不可复用的生成模型。RFD3、RFD4 等结构生成模型和 DPLM 等序列生成模型应按实际能力接入可支持的初始生成、候选修改或结构处理角色；同一原生模型与资源 owner 应复用，不能为不同角色复制模型或假定它们输入、输出和科学语义相同。RFD4 用作骨架初始化或结构处理仍需按原生能力及各角色消费者验收，不代表当前入口已支持。

随机序列、XMix、AA set 等同类初始采样应归并为一个序列采样后端的参数模式，而非重复的 Initializer 类别。当前 `sequence_sampling` 已是单一注册机制，`random`、`aa_set`、`mask_mix`、`pssm` 仍是现有参数族，旧 `x_mix` 映射到 `aa_set` 加 `x_fraction`；进一步合并须保留各自的固定数量/逐位置概率、字母表、PSSM 和 RNG 消费语义。DPLM 已能用于初态或 Mutator，现有实现仍需核查两条入口的配置、模型 owner 和样本交接，不能仅凭名称认定完全统一。

### Initializer 实际入口与生成能力盘点（2026-12-05）

**用户要求，设计待实施：**为生成模型建立可扩展的共同父类及能力合同，区分骨架、序列及序列–结构联合生成的能力；模型可按实际支持在 Initializer、Mutator、Predocker 等角色复用。类别描述能力，不以当前文件夹或调用阶段限定模型；同一模型可有多项能力。下表是当前主线源码盘点，不代表接口或跨角色能力已经实现。结构集合引用与选取见[引用合同](module_handoffs.md#references)。

| 当前入口或方式 | 实际输入和输出 | 合并、跨角色复用及限制 |
| --- | --- | --- |
| `sequence_sampling` 的 `random`、`aa_set`、`x_mix`/`all_a`、`mask_mix`、`pssm` | 从数值长度的可变蛋白 Segment 构造起点；random 使用解析时已消耗 RNG 的值；`aa_set` 支持字母表和逐 Segment 覆盖，`x_fraction` 逐位点采样 X；`mask_mix` 按 protomer 确定 mask 数；`pssm` 按逐位点权重采样。 | 已在同一个 [`SequenceSamplingInitializer`](../../astrolabe/initializers/builtin.py) 和 `sequence_sampling` 注册入口下；历史 `all_a`、`x_mix` 已归一化成 `aa_set` 参数。适合进一步作为序列采样能力的模式而非新模型；重排抽样或合并算法不得改变既有 RNG、mask 数、约束或共享 Segment 语义。[配置](../../astrolabe/initializers/config.py) · [执行](../../run.py)。 |
| `from_mutator` | 读取 [`structure_references`](../../astrolabe/structure_references.py) 指向的既有结构，调用所选 Mutator 的 `design_initial_sequences()`，按链映射提交初始序列。 | 这是结构读取与序列设计的组合，不是新模型。当前登记支持的 LigandMPNN／Grouped 及 canonical MPNN 的 probability/logits 路径可作为复用起点；tied 变体不支持该初始化。不能因此把任意 Mutator 都当成能从骨架初始化。 |
| `generator: dplm` | 使用 DPLM native runner 对可变蛋白 Segment 生成一个有 seed 的样本 bank，按配置质量筛选并选择首个通过样本；当前不产生坐标。 | 同模型也作为 Mutator，适合共用序列生成接口及模型 owner。当前初始化可借用 Mutator alias 配置，但 [`_apply_dplm_initializer`](../../run.py) 构造并关闭自己的 `DPLMRunner`，不能声称两角色已经共用常驻实例；初始生成与后续提案的 seed、样本选择和条件须分别保留。 |
| `generator: rfd3` | [`RFD3Initializer`](../../astrolabe/initializers/rfd3.py) 使用 RFD3 生成结构、按 `sample_index` 选择，并可选接一个后置序列设计 Mutator。 | 作为骨架生成能力接共同父合同；当前未选后置 Mutator 时，`StructureSequenceInitializer.apply()` 也读取该原生结构中的序列并检查固定残基，因此不能在迁移时丢弃该序列或改成重新设计。把 RFD3 接入其他角色需核对具体条件与原生输出，尚未验收。 |
| typed `structure_archive` | [`structure_archive`](../../astrolabe/initializers/typed_archive.py) 为固定蛋白的既有坐标、链映射及候选发布初始化证据，当前用于 `repeat_design`。 | 这是已有结构导入而非新模型；可复用统一结构产物与 alias 引用，但不应为了凑成生成器而伪造一次推理。当前条件为固定蛋白及明确链映射。 |
| RFD4（跨角色候选，不是当前 Initializer 注册项） | 当前 [`RFD4Mutator`](../../astrolabe/mutators/rfd4.py) 基于已接受结构请求序列–结构联合生成；其 [`GeneratedStructureRecord`](../../astrolabe/design/generated_structure.py) 将候选、样本、序列和坐标绑定。 | 适合作为联合生成能力供 Initializer、Mutator 或结构处理角色调用，但当前 `prepare_generation()` 依赖已接受的 evaluator 结构。无父结构的起始骨架以及 Predocker 角色需要真实原生能力和输入合同验收，不能因模型名称或 `inpaint` 配置就宣称现有入口已支持。同一生成请求不得因跨角色消费而重复生成，也不得拆配联合样本；独立请求仍可按其配置独立生成。 |

**能力分层建议，待设计：**共同父合同声明模型/权重与资源 owner、输入要求、原生产物和可审计请求；骨架生成、序列生成、联合序列–结构生成提供各自明确的操作和结果类型。角色适配负责初态构造、提案或结构交付，不在父类中增加第二套搜索、预算、接受或 RNG owner。RFD3 可按骨架生成用途分类，但保留实际已交付的原生序列；RFD4 的序列和结构为同一原生样本；DPLM 不得伪造结构。是否使用具体继承层级或可组合能力仍需在实际 producer/consumer 合同上设计，不以类名或草图替代验收。

| 模块 | 要完成的工作 | 能交给下游的条件 |
| --- | --- | --- |
| **配置与 Core** | 先落实[配置归属](../repository_mental_model.md#configuration-and-mutation-ownership)、候选/样本的身份与公共引用，区分静态声明和实际运行时绑定。 | 同一有效配置在运行、预检和保存处解释一致；共享设计位置能映射到物理链副本，但不会借此对齐不同预测样本。 |
| **Evaluator** | 先按[职责](08_evaluator_score_execution.md#evaluator-responsibility)区分 Core 条件、后端适配或执行改动；走 [E0–E4](08_evaluator_score_execution.md#evaluator-downstream-acceptance) 验收配置、原生输入、证据消费、执行恢复及搜索兼容。逐后端缺项见[未完成清单](10_evaluator_unification_remaining.md)。 | 模型实际消费的条件可核查；Loss 能绑定坐标、样本与数值轴，且旧选样与分数归约不受影响。CPU 准备、模型权重前向、并发和冷/热执行分别验收。 |
| **Selector** | 先按[职责](09_selector.md#selector-responsibility)判断改叶子、identity 还是消费者投影；走 [S0–S4](09_selector.md#selector-downstream-acceptance) 验收配置依赖、位置集合、编辑和评分消费、状态变更。[Core 样本轴支持 opt-in 实时 Loss 和从 typed Runtime Raw 显式恢复](09_selector.md#selector-loss-evidence)。仍需核对其他原生布局和默认存储边界。 | Mutator 实际编辑受选区和约束限制；Loss 从正确样本、轴和对象取值。无映射、空选区与错样本可以区分；不以同名链或相同长度对齐。 |
| **Loss / Score** | 按 [L0–L4](loss.md#loss-implementation) 锁定旧口径 → 接 Core 样本轴和 Selector → 发布默认置信度并撤掉新协议的 PAE 文件 → 合并结构指标 → 将失败状态及原生统计交还生产者。 | 未引用的默认分数仍能按样本交付及恢复；`tmscore` 的两侧均用全局 Selector；旧表达式的数值、门槛与接受结果不被静默改变。 |
| **Predocker** | 按[职责](../predockers.md#predocker-responsibility)区分输入更换、方法变体与结构交付变化；走 [P0–P4](../predockers.md#predocker-downstream-acceptance) 验收配置、结构变换到实际 Mutator 输入、结果状态与迁移。 | Mutator 读到正确派生结构，原坐标与置信度保留；不同输入的同名文件不会互相覆盖。原生成功、已声明回退与失败不混记。 |
| **Mutator** | 按[职责](mutator.md#mutator-responsibility)区分家族适配、提案表示与搜索策略；走 [M0–M4](mutator.md#mutator-downstream-acceptance) 验收请求、组合、Evaluator/Trial 消费及旧轨迹迁移。v1 是 opt-in 提案批次，不替代普通轨迹。 | 编辑/分布对应本次工作序列、位点、约束和预算；联合序列–结构不拆配。固定输入核对有序/无序、MPNN 档位后，再从搜索入口核对接受与父状态失效。 |
| **Trial / Stage / Search 与恢复** | 使用相同的工作候选、测量证据和执行回执，但由策略声明评估和提交顺序，保留候选接受与阶段切换两个边界。接入次序见[状态交接](module_handoffs.md#hidden-state)及 [Evaluator 恢复合同](08_evaluator_score_execution.md#rawscore-与成员提交)。 | 同一策略在正常、拒绝、试进失败及中断时仍按原规则记录接受修订、尝试、RNG 和已完成结果；未知请求没有因切换执行方式被自动重发。 |
| **环境准备** | 按有效配置选依赖，为每个选中工具声明受管镜像、已有环境或挂载路线。[Selector 后端预检和计划](../architecture_convergence.md#selector-environment-handoff)已接通；实际安装和条件工具仍按 [容器指南](../../container/README.md#task-driven-partial-images)分开核验。 | `run`、`doctor`、`install --plan` 对同一有效配置和实际会用的后端给出一致结果；计划说明资源为何被选中，实建区分受管运行时复用和外部挂载。 |

## 调用链上的共同边界

- **配置与 Core** 先提供序列、共享 segment、复合物中的物理链和后端选择。Evaluator 发布原始结构、样本与观测；Predocker 只生成派生结构。Selector 与 Mutator 必须明确取的是哪一份输入，不能用相同文件名或相同序列猜来源。
- **Loss、Stage 和 Trial** 是上述模块的下游验收点。Score 消费匹配的观测和选区，Loss 绑定分数、归约并计算目标，不改变候选；Evaluator 不负责接受。新路径走通后，用同一候选核对 Loss 分项，并用确定性输入核对正常接受、拒绝、stage 重评估与回退；不把阶段目标变化或不同样本归约成同一个分数。
- **安装计划和实际运行分开验收。** 计划、Doctor 与运行预演说明[条件工具及其消费端](../architecture_convergence.md#selector-environment-handoff)。等运行发布实际坐标后，再检查 HOLE 扫描是否命中及需要哪些站点文件。

## 怎样记录新增项

每个模块保留**已确认要求、当前实现、未实现或未运行、待决语义**四种信息。新发现如果只影响一个配置，记在模块迁移/验收；如果两个以上模块可能遇到同一交接问题，先写成项目规则，再用一个具体对照证明规则能要求出正确行为。用户尚未定义的科学选择写出不同结果，不改写为默认。验收记下基线、有效配置、执行入口、输入及样本数量和证据位置；保留原有配置、科学口径及失败回执。修改默认算法、部署或生产入口不属于文档补全。

交付默认合到本地 `main` 并在该工作树核验；不默认推送，不从旧工作树打包未提交改动，不切换生产运行入口。

<a id="contract-audit"></a>
## 现行合同逐项核对

**2026-12-02 · 初审基线 `main@bfad591`**。42 个可独立验收的条款中，24 项在表内列明的范围已通过，11 项实现不完整，1 项被外部检查点阻塞，1 项已有实测未达数值验收条件，4 项缺完整验收证据，1 项当时延期。初审共有 **18 项未闭合**。下表记录每项最新已验证范围，部分路径通过的条款仍列为未闭合。

相同交接在多份文档里的要求合并为一项。每行按消费者和可独立判断的验收条件计数。后端或样本变体共享一条条件时，在该行列出差异。现行合同明确要求的 opt-in、兼容读者及能力拒绝按其原范围核对。尚未选择的科学语义、草图中仅举例的后端及历史验收条目没有单列为未实现项。

Beads 的 `Astrolabe-izo` 有 78 个子工单，76 个已关闭，`.54` 阻塞，`.17` 延期。这个数量按工单计。`.18` 已完成冻结参考的语义选择，通用消费入口另见第 25 项。`.44` 按用户确认的隔离工具联调证据关闭，相关安装与切换条件见 [Evaluator 台账](08_evaluator_score_execution.md#2026-12-02-审查续验)。

### Core、配置与搜索控制

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 01 | 配置预检、执行和保存采用同一选中组件与搜索路由 | 通过 | 历史 CPU 验收保存配置重读仍选中 Dummy、seed 17。当前搜索选择为唯一 `search.algorithm`；旧 owner 报错并按[迁移表](../developer_guide.md#search-algorithms)显式编辑。[配置路由](../../astrolabe/configuration.py) |
| 02 | 候选保留共享变量、物理链副本和工作状态身份 | 通过 | typed 教程在两份状态共享序列赋值，固定尾段保持不变。普通 CPU 轨迹两条链同一共享位置同步变化，独立编辑数为 1。[typed 教程](../../examples/02_composable_sequence_search.py) · [Trial CPU replay harness](../../verification/trial/composition_replay.py) |
| 03 | 同一 typed Trial 可由多种策略调用 | 通过 | 正式 `DesignRun` CPU 示例跑通 trajectory、beam、population。已完成的 beam 可重新读取同一选择。[组合接口](../../astrolabe/design/composition.py) · [示例](../../examples/02_composable_sequence_search.py) |
| 04 | 各家族的初始化、结构变换、选取、conditioning、packing 和提案可组成完整 typed 任务 | 固定归档路径已迁入；原生联合路径未验收 | `stages.default.trial.type: repeat_design` 接入现有 sequential／beam；单体、C3、Rosetta repack 通过。未恢复退役的 `search.owner`、AF3 typed 初猜或 LigandMPNN 原生 packed 提案。[用法](05_unified_framework_usage.md#fixed-archive-repeat_design) · [复验](06_unified_framework_implementation.md#remaining-archive-restoration) |
| 05 | 默认轨迹、直接组合、branch 和 collection 共用搜索驱动 | 通过 | Dummy/Sequence 的 `execution.json` 记录 `astrolabe.design.coordinator`。兼容入口和 branch/collection 从配置或 `ControlRun` 汇入 `drive()`。[入口矩阵](07_repository_control_audit.md) · [驱动](../../astrolabe/design/coordinator.py) |
| 06 | 含普通提案批和 Predocker 的轨迹可跨进程恢复，保留父状态、RNG 和请求 | 15/16，活 Pose 阻塞 | MCMC/XMix CPU 预取及 Sequence 有序评价共用 Runtime。普通 ProteinMPNN、活阶段 gate、AF3 GPU、HADDOCK3 动态位点与缓存、按原生排名建立的 Vina 多 pose 缓存、定长和变长 RFD4 均有跨进程对照。Vina 场景 07 冷恢复沿用原 bank，领取顺序与连续运行一致，零新增 Vina 调用。活 Pose 场景 09 等待同修订的原生序列化构建与往返验收，由 `Astrolabe-izo.85` 跟踪。[恢复合同和验收](../architecture_convergence.md#ordinary-trajectory-recovery) |

### 安装、常驻和优化

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 07 | 公开 CLI 提供 CPU 首次使用、任务依赖计划和诊断 | 通过 | Python 3.11 禁用 site 包时可预览 CPU 安装，既有 a13 中 CPU demo、普通 Doctor 和 `container_smoke` 严格 Doctor 通过。本次基线的 `setup --json --command run -t container_smoke` 解析一个任务配置。[安装入口](../../astrolabe/cli/onboarding.py) · [入门](../getting_started.md) |
| 08 | 已登记模型后端可查执行策略 | 通过 | `daemon backends --json` 列出 57 条组件策略，包括 20 条 Evaluator 策略。Evaluator 中 16 条为 daemon、4 条为 local，Mol-1 两个别名同条。[后端目录](../../astrolabe/backend_catalog.py) |
| 09 | 启用的常驻模型路径跨请求复用已加载模型 | 实现不完整 | AF3、BioEmu2、OpenDDE v2 有同 owner 执行记录。固定 Chai-1 stock GPU 的两个请求同 PID，每次仍加载组件。BioEmu2 仍提供按请求运行的兼容 subprocess 模式。[常驻对照](08_evaluator_score_execution.md#exact-provider-gpu-qualification) · [BioEmu2 路径](../../astrolabe/evaluators/bioemu2.py) |
| 10 | 逐后端验证连续请求、请求错误、超时未知和停机 | 缺验收 | 通用 daemon 的状态、请求身份及 unknown 围栏已实现，CPU Mutator 有故障注入回放。仍缺其余模型逐项的一次加载、请求失败及退出清理组合证据。[daemon owner](../../astrolabe/runtime/model_daemon.py) · [运行剩余项](10_evaluator_unification_remaining.md) |
| 11 | 固定优化源、校验模式和模型身份 | 通过 | 固定 Anthropic kit revision。原 AF3、Boltz-1、ESMFold v1、通用 AF2、Mol-1 等无语义匹配时按原资产预检拒绝。允许接入的 provider 另查激活回执。[优化预检](08_evaluator_score_execution.md#当前主线其余入口的-provider-拒绝) |
| 12 | 已接入的优化在拟替换的原条件下达到数值验收 | 验收未通过 | RF3 的通过证据限固定 Foundry。Chai-1、ESMFold2 有指定确定性配方对照。Protenix v2 仍有扩散差异，BioEmu2 编译超原精确容差，OpenDDE v1 原数值设置未通过跨 runner 等价。各路径保持已验收范围。[扩散对照](08_evaluator_score_execution.md#protenix-v2-扩散阶段数值定位) · [OpenDDE 原设定](08_evaluator_score_execution.md#opendde-v1-原数值设置的重复性) |

### Evaluator

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 13 | E0/E1 条件在真实 factory 校验，原生推理只接收支持的输入 | 通过 | Sequence 的可选条件留跳过回执，必需条件在派发前拒绝。AF3 FeatureMask、AF2 初猜及 RF3 `REPLACE` 各有实际原生交接证据。RF3 `ADD` 依已确认能力拒绝。[兼容矩阵](08_evaluator_score_execution.md#分后端支持拒绝和未验证) |
| 14 | E2 区分 AF3 代表坐标和兼容分数的原生样本 | 通过 | 双 seed × 双样本归档中，代表 CIF 来自 18/0，旧置信度归约 seed 17。Core 发布四个独立身份及实际能核对的轴。[原生归档回放](../../verification/evaluator_unification/af3-native-archive-replay.log) |
| 15 | E2 其他后端交付可供逐样本 Selector 使用的原生轴及配置型 Raw | 部分完成 | Chai-1 捕获原生 CIF writer 的 token 标签。Protenix 用输入 entity、原生 atom/token 特征及逐样本坐标核对 rank。OpenDDE 已验收布局以原生 CIF serial 和全量 atom-to-token 连接指标。显式非 AF3 样本 Loss 使用配置型 Raw v2。Mol-1 双链归档通过 CLI 冷读。仅有摘要或缺少原生位置映射的布局保留缺项。[逐样本交接与覆盖](09_selector.md#selector-loss-evidence) · [样本 Raw](../../astrolabe/design/configured_sample_confidence.py) |
| 16 | E2 Refold 的直接 Evaluator 调用发布同等可消费的样本来源 | 注册入口已恢复，原生回归未重跑 | 仍默认 AF3／Protenix；显式选择其它注册类型时走 Core。CPU 实跑核对 Sequence、GeneratedStructure、Dummy 的派发、样本读回、复用与报表。历史 AF3／Protenix 的四份原生样本有原分支记录；不是当前主线 GPU 实跑。[交付与验收](08_evaluator_score_execution.md#refold-core-samples) |
| 17 | E3 后端按实际 prepare、execute、finalize 和设备完成点交付资源 | 未闭合 | AF3 native pipeline 已拆段。RF3、Chai、Boltz、RhoFold、Mol-1 和 OpenDDE 的候选阶段实现及适用原生回执由 `Astrolabe-izo.79` 跟踪，逐变体确认设备边界和数值。[阶段合同](08_evaluator_score_execution.md#阶段的资源与数据生命周期) · [待拆分入口](10_evaluator_unification_remaining.md) |
| 18 | E3 AF3 指定形状的设备完成、双 worker 和补位 | 通过 | `.26` 的固定 GPU/形状回放有四轮前向重叠、第三条轨迹补位、12 份代表坐标对照、51 笔租约释放。其他形状和后端另行取证。[AF3 验收](08_evaluator_score_execution.md#2026-12-02-审查续验) |
| 19 | E1 Zfold typed 二级结构进入所选权重并交付 Rosetta | 外部阻塞 | CPU 已投影两路输入。固定 `both` 模式需要 48 输入通道，已核对的两个上游发布包都只有 47 通道 LM 权重。真实前向与交付仍缺。[资产条件](10_evaluator_unification_remaining.md) |
| 20 | 跨迭代只复用依赖仍有效的 AF3 与 Selector 准备产物 | 通过 | AF3 只复用不可变 MSA/template 中间项，重建突变影响的特征。Selector 只变 D 链时复用 A/B 索引及无关几何，结果对照当轮全量准备一致。[AF3 回放](../../verification/evaluator_unification/af3-incremental-preparation.md) · [Selector 回放](../../verification/selector/preparation-replay.md) |
| 21 | RF3／Protenix 准备复用经过真实整段和更大输入对照 | 准备通过，Protenix 整段未通过 | RF3 8 对缓存开关和 8 对无缓存重复的原子坐标逐值一致。Protenix 在双链各 301 行 A3M 等输入上通过准备值和 RNG 对照。8 对无缓存重复也全部超过 0.001 Å，恢复的单链 A20 已定位到原生 CUDA `scatter_add_`。整段精确等价和端到端提速证据由 `Astrolabe-izo.79` 跟踪。[配对与计时](../../verification/rf3_preparation/20261203_replay.md) · [原生算子对照](../../verification/rf3_preparation/20261203_protenix_attribution.md) |

### Selector 与 Loss

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 22 | S1 每个叶子先在物理副本取位，按声明的 identity 求集合 | 通过 | 公开 `select()` 的相同交集在 complex 下为空，chain 下为 AB.A2/AC.A2，segment 下再包含 AB.B1。反序输入得同样的完整位置集合。[公开对照](../../verification/selector/README.md) |
| 23 | S2/S3、L1 的实际编辑及逐样本取值校验位置和轴 | 通过 | CPU Trial 读取共享位点并限制可变位置。本次 typed Raw 回放读两份样本，pLDDT 换区由 0.90 变 0.50，PDE 换区或交换方向由 4 Å 变为 8 或 14 Å。缺样本坐标或列轴标签均拒绝。[逐样本回放](../../verification/evaluator_unification/izo29-raw-requery/README.md) |
| 24 | S0/S4 HOLE 依赖、当前坐标和本地归档复用 | 通过 | 启动／安装计划区分实际启用的 Selector 和运行期条件。真实 HOLE 回放核对同路径替换、缺文件、原始和派生产物，保留可复用的本地归档验证。[HOLE 绑定](09_selector.md#hole-selector-scan-binding) · [依赖交接](../architecture_convergence.md#selector-environment-handoff) |
| 25 | S3 跨请求冻结参考并显式映射到被测样本 | 通过 | 公开 `freeze_reference` 绑定请求、装配、样本和原坐标。5 个样本 Loss 消费显式配对。10 个场景核对聚合物、配体、方向轴、缺失、歧义、错来源和坐标改写，typed Raw 冷读新增模型求值为 0。[冻结参考合同](09_selector.md#跨请求冻结参考与原子配对astrolabe-izo18) |
| 26 | L0 保留旧 iPAE 口径并拒绝同名覆盖 | 通过 | `LossRegistry` 拒绝重名，分别注册接触 `ipae_min` 和区块 `interchain_pae_block_min`。三链复合物、双样本的真实 LossEngine 对照区分两者并核对 gate。[L0 对照](loss.md#ipae-l0) |
| 27 | L2 显式 AF3 冻结评分、覆盖检查和冷恢复 | 通过 | typed 和配置型 AF3 在 Raw 前发布冻结查询。任务 alias 显式选权重目录时，已修复被覆盖的站点默认路径仍阻止启动的问题。原配置受控回放得 0.70，冷导入改分项权重得 1.60，新增 0 次求值。实际选中的权重目录缺失会在派发前拒绝，已签发但无 Raw 的请求继续保留 unknown。[冻结协议](loss.md#default-confidence) · [Raw 回放](../../verification/evaluator_unification/izo29-raw-requery/README.md) |
| 28 | L2 普通轨迹自动交付自身可用的默认逐样本置信度及无 PAE 矩阵协议 | 普通 AF3 恢复通过，家族覆盖未齐 | 主线普通 AF3 恢复交付可冷读的逐样本 Raw，指针引用 `.trajectory/data`，旧 AF3 归档仍用于兼容流程。配置型 AF3 可显式使用 `search.prediction_artifact: af3_frozen_confidence`。普通和隔离入口的统一 Raw 候选已有 30/40 实跑冷读，完整家族矩阵与 Protenix 配对差异由 `Astrolabe-izo.79` 跟踪。[默认产出合同](loss.md#默认产出) · [普通 AF3 恢复验收](../architecture_convergence.md#普通-af3-轨迹的逐样本-raw-恢复) |
| 29 | L2 混合 IPSAE2 覆盖剩余输入和归约边界 | 通过 | 同一 AF3 请求的两个原生样本对照 IPSAE2 0.1.13 的 16 个方向，包含 DNA、修饰核苷酸和混合归约，实测 `d0=3.08126 Å`。旧串行与隔离 Raw 均经公开冷恢复。独立根仅改目标权重由 0.83844 变为 0.90023，四种超覆盖请求在派发前拒绝。无帧缺项用真实样本的蛋白计分域做零参考帧控制。[验收](../../verification/evaluator_unification/20261203-mixed-ipsae2.md) |
| 30 | L3 更广结构指标复用同一选择及指标方法 | 通过 | 9 族 133 个有效 `_type` 逐入口核对，105 个通过局部 Selector，14 个通过整链限制及非法粒度拒绝，13 个复现既有协议，1 个修复 ODesign 原生 TM-score 读出。14 个旧 YAML 阶段保留分项、目标和判断，整链专用方法保留其原生作用范围。[逐入口和回执](../../verification/selector/structural-metrics/README.md) |
| 31 | L4 Loss 与 Predocker 读取指定发布者的限定标量 | 通过 | CPU 轨迹在两个阶段分别读取指定 Dummy alias 的 0.65 和 0.82，下一步同分拒绝。Rosetta 则按指定 reference state 或 replicate 发布已核验的标量。[共享解析对照](../../verification/evaluator_unification/qualified-score-reference.md) · [Rosetta 合同](loss.md#rosetta-scalar-reference) |

### Predocker 与 Mutator

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 32 | P0–P2 配置验证、变换隔离和实际 Mutator 输入 | 通过 | 实际结构输入回放覆盖同名文件、同路径换内容、条件、C2 和 Vina。Dimer 同名对照重读 Cα 的 x 为 3 → 13 → 3 Å。主线 `align` 对照走过实际 Mutator 准备入口。[结构准备回放](../../verification/predocker_state/README.md) · [原生路径台账](../architecture_convergence.md#predocker-unification-acceptance) |
| 33 | P2/P3 每步产物提供可直接供下游消费的派生关系与状态 | 交付已接通，部分原生路径待验 | 公开结果入口记录装配、输入角色、参考、坐标内容和状态。普通分数入口沿 `DerivedStructure` 传给 Mutator。CPU 实测覆盖逐步对齐、分数选参考、二聚体、对称、Vina、fpocket、HADDOCK3 接触短路以及错误与未知的交付边界。完整原生派发见 #36。[逐步交付](module_handoffs.md#predocker-delivery) |
| 34 | L4/P3 显式 Vina policy 区分成功、回退、跳过和失败 | 通过 | policy 启用时发布坐标绑定回执。已损坏或未经授权的失败副本在实际 Mutator 消费前拒绝。回退只在显式授权时交付进入该 alias 的坐标。[交付合同及回放](loss.md#3-迁移将执行状态和原生观测交还生产者) |
| 35 | L4 旧 Vina benchmark 迁离 `autodock_penalty` | 待决定失败语义 | 7 个分支各对照旧策略、提前拒绝和显式回退。软失败后，旧策略继续评价并读 100 惩罚，提前拒绝会改变调用数，显式回退可能改变接受结果。原基准保留现用目标，候选作为独立 overlay。[软失败对照](loss.md#vina-benchmark-的迁移取决于失败时的搜索语义) |
| 36 | P4 每个后端通过实际变换和下游消费对照 | 缺验收 | 原生 Vina 和几个几何处理器有通过证据。AutoDock-GPU、PLACER、HADDOCK3 实际命令及能产出有效 pocket 的 fpocket 还缺这里要求的下游对照。[逐后端验收](../architecture_convergence.md#predocker-unification-acceptance) |
| 37 | M0–M3 提案批使用统一 daemon 请求、预算和序列–结构 handoff | 通过 | 公开 `--proposal-only` 与普通 Trial 有 CPU、原生家族及已记录的 RFD4 GPU 实测。无序顺序对照和有序 stack 能核对实际下游候选。重构资格按长度范围管理。[提案批家族实测](../architecture_convergence.md#all-mutator-proposal-adapters) |
| 38 | M4／框架全量迁移完成后退役仍使用旧共享状态的提案入口 | 默认路径通过，旧入口可显式使用 | 22 对普通 CLI 对照保留抽样、预算、接受和阶段结果。新增原生复验覆盖 DynamicMPNN、NA-MPNN、DPLM、CarbonDesign、MotifBreaker、Proton、vdM 及 RFD4，包括动态候选、固定链、pre-update、状态诊断和阶段 gate。p10 按原 47 位点实跑 vdM 和 Proton v6，两条路径生成相同的三处联合编辑，原 gate 与 Decision 结果一致。C7 仍待 #06 提供显式重试与原尝试的关联回执，由 `Astrolabe-izo.86` 跟踪。仍可显式选择 `trajectory_mode: legacy`，完整退役待剩余框架调用方迁移。[Mutator 迁移验收](mutator.md#mutator-downstream-acceptance) · [p10 与最终验收](../architecture_convergence.md#all-mutator-proposal-adapters) · [框架退役范围](03_unified_framework.md#完整能力迁移与退役) |
| 39 | M2 三档 MPNN 使用本档真实输入和样本口径 | 通过 | 同两份结构和 ProteinMPNN 资产的 CPU 对照中，`probability` 各状态消费两批共六样本，`tied` 一次原生调用交付六份联合样本，`logits` 两次条件打分且无原生抽样。其他 MPNN 按各自支持范围拒绝切档。[三档实测](../architecture_convergence.md#mutator-daemon-audit-follow-up) |
| 40 | M3 同父供给、预取和换父停发保持 Trial 顺序 | CPU 范围已验 | 真实 CLI Sequence 与 Predocker/all-alanine/Dummy 的 dispatch_count=1/4 配对；各 arm 五次 Evaluator/assessment（初始状态+四候选），draws、sequences、scores 匹配。Sequence 7/10 槽就绪、3/4 handoffs 全就绪；barrier 0.379 ms、preparation overlap 26.682 ms、proposal latency 3.050 s serial / 2.946 s prepared。Predocker 同为 7/10、3/4；barrier 0.317 ms、overlap 50.273 ms、latency 3.421 s / 3.020 s。各配对为单次实跑，不构成性能结论。历史 accept/reject/stage/unknown-change async 对照见旧回执。仅限 CPU 路径，不是 GPU、resume、其他 Mutator 家族或推理吞吐资格。[Trial composition replay](../../verification/trial/composition_replay.py) · [历史 prefetch harness](../../verification/trial/prefetch/replay.py) 和[回执](../../verification/trial/proposal-prefetch.md) |

### 状态提交与发布

| # | 要求 | 状态 | 实际入口与边界 |
| --- | --- | --- | --- |
| 41 | 候选接受和阶段试进分别提交，试进失败保留当前父证据 | 通过 | 普通 Trial 的阶段 gate 对照核对父修订和实际供给，阶段回退续读原评价，已接受变体仍由 Decision 持有。[阶段事务](../../astrolabe/stage_transaction.py) · [真实 CLI replay harness](../../verification/trial/composition_replay.py) · [prior proposal-supply receipts](../../verification/trial/proposal-supply.md) |
| 42 | Posthoc 输出、回执与源数据库有独立的发布边界 | 通过 | 已执行公共入口的并发发布、`PARTIAL`、源 SQLite/sidecar 防覆盖和 CSV 失败时保留已提交 refold JSONL 的对照。[发布合同](module_handoffs.md#artifact-contract) · [实施台账](../architecture_convergence.md) |

本轮使用 f102 已登记的 Python 和 a13 CPU 镜像，运行公开 CLI 预检和现有 typed Raw 回放，并核对上轮在同一运行源码上的实际轨迹、Selector、USalign 与 Predocker 回执。实测和预检日志分别登记在
`/xcf26/zpzeng/.cache/astrolabe-contract-review.xdi9WhAf/evidence` 与
`/tmp/astrolabe-dev-audit.Him040gX`。模型 GPU 资格沿用各条已标注条件的历史回执。

### 已归档且不在主线的能力：2026-12-04 复查

以 `a0e00a3` 为基线，`git for-each-ref refs/archive` 枚举 335 条归档引用，
其中 274 条的 tip 不是该基线的祖先。对不在祖先链上的提交再检查补丁等价、
当前实现和实际消费者；引用或提交的数量不是缺失功能数。
归档引用仍可读；下面的遗漏是实现只在归档引用中可达、当时未进入主线消费者，
不是主线后来删除了已经合入的同一实现。没有证据确定归档操作者或动机。

| 归档能力 | 主线处置和核验入口 |
| --- | --- |
| `c99d02b`：SQLite checkpoint 打包与重开 | 恢复到 DataStore。目录仍是新运行默认；两种布局实跑重开且不新增提案或评价。[台账](06_unified_framework_implementation.md#archived-checkpoint-storage) |
| `534e15f`、`a283923`：注册类型的 posthoc refold 与 Protenix 请求范围坐标 | 恢复注册派发和归档边界；当前主线的原生模型多样本仍未复跑。[台账](08_evaluator_score_execution.md#refold-core-samples) |
| `1b6cfa2`：离线膜组成 | 恢复公开 `posthoc membrane-composition`。两批原生统计均复算；原始 NeMO 全局标签保留。[台账](mutator.md#membrane-composition-replay) |
| 引导式 MembraneMPNN | 恢复到原生独占 Mutator；原 BL1 冻结参考、设计掩码及第二轮选中序列复现。[边界](mutator.md#guided-membranempnn) |
| NeMO/LigandMPNN/AF3 联合反馈、OPM 参考重建 | 未迁入；不把原项目调度器当作普通 Mutator，不重新抓取参考。现行 raw NeMO 仍只用原生全局标签。 |
| `135dfc1`、`42cb5d3`：typed repeat design | 已迁入，使用现行 Trial 和 `search.algorithm`，见第 04 项。 |
| `8103e85`：Boltz-1／RF3 样本物理轴 | 已迁入并按原单链配置核对各两份原生样本。CIF 原子身份、PAE／PDE 两条物理轴及冷读沿用原生对应，不按矩阵形状补标签。[复验](06_unified_framework_implementation.md#remaining-archive-restoration) |
| 已有主线等价能力 | ESMFold2 MSA／链级 pTM／样本坐标（`ccd952f`、`2dc7df4`、`c912ffe`）、AF2 物理链标签（`0f7455b`）、HiPAE 配对复折叠（`009af73`）、Predocker 逐步坐标（`a45fce5`）、RF3 全准备控制（`939e4bb`）、逐通道 HOLE（`a8aaf65`）已到对应消费者，不重复合并。 |

该复查没有切换生产入口；也没有启用未发布的搜索算法、把待验收的性能实验当作
已部署功能，或重投旧作业。以上条目的父提交和接受范围见各自台账（F6 PASS）。

# Astrolabe 逐模块开发路线

**以一条能跑通并能区分错误的生产者 → 消费者交接作为开发单元，不以组件名或修了几个特例作为完成条件。** 各模块可以并行开发，但共同身份、引用与提交规则先对齐。架构职责见[仓库架构](../repository_mental_model.md#design-model)，实测结果由模块验收台账维护；下面的任务清单从本地 `main@311e7b5` 的需求审计演进，不把另一工作树的实现或旧测试当作主线结果。

<a id="development-sequence"></a>
## 每条交接按四步开发

1. **先定边界与不变量。** 按[产物合同](module_handoffs.md#artifact-contract)写清输入、输出、负责发布和提交的 owner、允许的组合、依赖何时绑定及何时失效。用当前真实入口记录一个基线，区分要保留的科学行为和要改变的接口；不能先定一个新类名再去找职责。
2. **先接通一个完整调用，再提取共同入口。** 从有效配置到实际消费端走一遍正常用例，再做一个只改变身份、时序或关键输入的对照；不只验证适配器能返回对象。增加统一接口时，用另一种合法输入布局或后端接入同一条链，证明调用方没有依赖第一个样例的特例；实验语义不同的路径不要求数值相等。
3. **验收组合与可恢复边界。** 如果结果跨进程、跨阶段、落盘或参与状态提交，证明用过期对象、发生失败或中断、恢复后重读时，消费者不会串用结果或重复执行。再核对优化是否保留选样、预算和提交顺序；性能主张另量冷启动、稳态和吞吐，不能替代结果核对。纯计算模块只验其实际交接，不强加持久化或 daemon。
4. **先迁调用方，再退役旧入口。** 记录针对有效配置的映射、不可等价的旧定义、旧回执的读取与退出条件。兼容路径、新协议可用、默认切换和部署分别记录；不因新入口合并就删除旧口径。行为变更按[项目级开发规则](../repository_mental_model.md#cross-module-development-rules)独立验收。

<a id="module-handoffs"></a>
## 开发工作与交接条件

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

# Astrolabe 逐模块开发路线

从 [Evaluator](08_evaluator_score_execution.md) 的输入、按样本输出和执行合同开始，再沿调用关系验收消费端。模块可以并行开发；**是否能交给下游由下表的可观察结果决定，不由合并顺序决定。** 架构职责以[仓库架构](../repository_mental_model.md)为准，实测结果由各模块验收台账维护。本页以本地 `main@311e7b5` 的需求审计为起点，不把旧工作树的走读或测试当作主线结果。

各模块遵守同一组[项目级开发规则](../repository_mental_model.md#cross-module-development-rules)；涉及结果引用、隐藏状态或 Mutator 提前供给时，使用[跨模块交接合同](module_handoffs.md)，在实际下游入口核对。

<a id="module-handoffs"></a>
## 开发工作与交接条件

| 模块 | 要完成的工作 | 能交给下游的条件 |
| --- | --- | --- |
| **Evaluator** | 实现 [八项接入要求](08_evaluator_score_execution.md#实施验收)：输入和输出并集、适配器、输入准备与环化、daemon、GPU 调度、后端特有条件、编译或融合。按运行时注册表和实际原生行为查新能力，不把八项示例当白名单。未完成的开发和验收见[单独清单](10_evaluator_unification_remaining.md)。 | 调用方能核对一个条件是否实际生效、一份坐标和一个分数数组来自哪个样本、每条轴映射到什么对象；不以新证据改写旧选样和分数归约。daemon 元数据、权重前向、同卡并发及冷/热耗时分别验收。 |
| **Selector** | 统一序列、结构和显式位置的选区表达式，区分 `complex/chain/segment` identity；新几何后端可不依赖 Rosetta，旧算法按配置保留。续做 [Core 样本轴与 Loss 的交接](09_selector.md#selector-loss-evidence)，按[后端替代比较](../thirdparty_tool_replace_rosetta.md)验证缺项。 | Mutator 收到可修改位置；Loss 按对应样本及数组轴取值。用同一组 AB/AC 坐标、共享 segment、配体原子映射与错误轴对照，验证没有把不同样本或不同原子当成同一对象。 |
| **Loss / Score** | 按 [L0–L4](loss.md#loss-implementation) 锁定旧口径 → 接 Core 样本轴和 Selector → 发布默认置信度并撤掉新协议的 PAE 文件 → 合并结构指标 → 将失败状态及原生统计交还生产者。 | 未引用的默认分数仍能按样本交付及恢复；`tmscore` 的两侧均用全局 Selector；旧表达式的数值、门槛与接受结果不被静默改变。 |
| **Predocker** | 用统一小分子入口和 `align` 处理坐标；按[结构交接和验收](../predockers.md#refactor-plan)追踪派生文件、方法参数和兼容例外。 | Mutator 实际读到派生结构，Evaluator 保留原坐标及置信度；不同输入的同名文件不会互相覆盖。记录所选后端及回退，区分配置通过和实际后端生成结构。 |
| **Mutator** | [Mutator 长期合同](mutator.md)定义结构引用、编辑与概率、daemon、有序与无序组合，以及 MCMC/MPNN 家族和三档 multistate。已有 v1 是 opt-in 提案批次，不替代普通轨迹。 | 提案携带可追溯的当前序列、位点、预算和请求；联合序列/结构不拆开。固定输入核对无序 alias 重排、stack 传递及三档 MPNN 的输出值域和请求数。候选验收仍由下游负责。 |
| **环境准备** | 按有效配置选依赖，为每个选中工具声明受管镜像、已有环境或挂载路线；按 [容器指南](../../container/README.md#task-driven-partial-images)验证部分安装和只读父 SIF 上的增量安装。补齐 [Selector 后端依赖](../architecture_convergence.md#selector-environment-handoff)。 | `run`、`doctor`、`install --plan` 对同一有效配置和实际会用的后端给出一致结果；计划说明资源为何被选中，实建区分受管运行时复用和外部挂载。 |

## 调用链上的共同边界

- **配置与 Core** 先提供序列、共享 segment、复合物中的物理链和后端选择。Evaluator 发布原始结构、样本与观测；Predocker 只生成派生结构。Selector 与 Mutator 必须明确取的是哪一份输入，不能用相同文件名或相同序列猜来源。
- **Loss、Stage 和 Trial** 是上述模块的下游验收点。Score 消费匹配的观测和选区，Loss 绑定分数、归约并计算目标，不改变候选；Evaluator 不负责接受。新路径走通后，用同一候选核对 Loss 分项，并用确定性输入核对正常接受、拒绝、stage 重评估与回退；不把阶段目标变化或不同样本归约成同一个分数。
- **安装计划和实际运行分开验收。** 同一个配置引用的后端可能仍受运行时条件控制；在条件尚未求值时要准备哪些依赖仍是[待决口径](../architecture_convergence.md#selector-environment-handoff)，不能把静态选中和实跑过等同。

## 怎样记录新增项

每个模块保留**已确认要求、当前实现、未实现或未运行、待决语义**四种信息。用户尚未定义的选择写出不同结果，不改写为默认。验收记下基线、有效配置、执行入口、输入及样本数量和证据位置；保留原有配置、科学口径及失败回执。修改默认算法、部署或生产入口不属于文档补全。

交付默认合到本地 `main` 并在该工作树核验；不默认推送，不从旧工作树打包未提交改动，不切换生产运行入口。

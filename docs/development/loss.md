# Loss 开发合同：默认打分、统一选区与旧指标迁移

**先定义测量，再决定在哪里算、如何保留和如何用于目标。** 默认置信度、几何指标和外部报告使用同一套对象、方法与归约合同；它们可以有不同的证据和执行成本。目标权重不决定原始观测的含义，也不决定默认可观测项是否交付。本文规定目标行为，不表示已经实现，也不改现有实验的默认口径。

源码基线为本地 `main@15ae92f`。用户指定的 [Codex 走读](codex://threads/01a23020-195f-7073-99a3-ad047c9a4021)使用另一个带本地改动的工作树；其组件清单用于定位，迁移以下面标注的主线源码为准。上层职责见[仓库架构](../repository_mental_model.md#scoring-architecture)。

### 分项、总分与历史使用同一次测量（2026-12-13）

[`LossEngine`](../../astrolabe/losses/base.py) 在每个分项返回时记录结果。
可用的实数标量才进入 `project_loss_context` 的 `mean` 和 `by_assembly`；
长度为一的数组不等于标量。没有匹配对象、测量失败、覆盖不全与真实零分别处理。
对象、系统、原始样本以及计算目标的请求不能相互替代。新 Beam 收据保留
`loss.binding`、`loss.measurements` 与 `loss.publication.weighted_score`。
加权与 Pareto 的排序规则不同，读取候选记录时核对同一组已完成分项。
新绑定任务在 `inputs.requires_loss_receipt` 声明必需收据。缺失整份收据、
缺少必需分项、布尔值冒充数值或跨请求复用均拒绝；未声明且没有收据的历史
扁平记录仍只检查已存数值，不据此推断来源。
见[归档回放与适用边界](../architecture_convergence.md#score-consumers-archive-20261214)。

阶段改变不自动使历史失效。若两次测量同名而定义不同（如
`bfactor_mean` → `bfactor_mean_norm`），不提供旧定义的 previous、delta 或 best。
已有快照没有定义时按历史格式兼容读取，不能据此证明方法一致。
见[逐模块检查和证据边界](../architecture_convergence.md#score-consumers-20261213)。

### 已绑定 Loss 的当前请求与不完整汇总（2026-12-13）

`compute_loss`、`eval_score` 和阶段上下文共用当前流程或从快照恢复的输入绑定。
同一候选有两次测量时，`loss.stored_bfactor.system.value` 默认取当前请求；
在表达式求值器中，`loss.stored_bfactor.system.value(request_id='measurement-1')`
显式查询历史。该筛选只约束 Loss，不把原始 Evaluator 的请求改写成评分请求。
不能用新请求 ID 重新发布已绑定的旧结果。尚无绑定时，不拿同名历史记录
冒充本次刚计算但尚未发布的分项。

逐对象分项只有在所有预期对象均有值时才向普通数值字典提供均值。
缺一部分时，`loss_measurements[alias]["aggregate"]` 保留 `partial` 及已观测均值，
普通汇总值为 `None`；可读取实际有值的对象。真实零不受影响。
见[验收记录](../architecture_convergence.md#loss-request-20261213)。

<a id="producer-metric-references"></a>
### 统一生产者数值引用与 Proton 能量（2026-12-05，待实施）

用户要求按组件类别、alias、复合物/物理链/残基等 identity 和 metric 引用已发布数值；简写仅在有效作用域内含义唯一时允许，有歧义则 fail fast 并列出可用完整引用。静态可知的错误在模型加载前拒绝，运行时才能确定的歧义在消费前拒绝。结构和数值引用的公共方向及动态检查边界见[跨模块引用合同](module_handoffs.md#references)。精确语法及可省略字段仍待设计，不把示意路径当成已可执行语法。

当前 [`evaluation_metric_reference.py`](../../astrolabe/evaluators/evaluation_metric_reference.py) 解析 `<oligomer>.<evaluator_alias>.<metric>` 形式的已发布 Evaluator 标量；[`expression_typecheck.py`](../../astrolabe/expression_typecheck.py) 对静态表达式做启动检查。标准 [`Scores`](../../astrolabe/evaluators/scores.py) 将数值分为 overall、per_residue、residue_pair，结构独立存于 artifacts。它们是扩展的现有 owner，不证明 Mutator 数值已经能按新方案被引用。

具体例子：[`ProtonPottsMPNNRunner`](../../astrolabe/mutators/wrappers/proton_pottsmpnn_runner.py) 返回 `selected` 和可选 `seed_energies`；[`ProtonPottsMPNNMutator`](../../astrolabe/mutators/proton_pottsmpnn.py) 将它们保存在 proposal telemetry，当前 capability 声明 `outputs_scores=False`。现有编辑元组还使用 `selected.get("final_potts_energy") or 0.0`：缺值会变成 0，不能把该兼容投影当作可靠的逐残基能量或统一数值发布。迁移时须从实际原生结果界定该值对应的候选、结构、质子化状态、请求、单位、计算方法及是否真有残基轴；没有证据的轴和单位保持未知，不将总能量复制为各残基独立测量。缺值不能默认为 0，也不能为满足引用隐式触发额外打分。`score_states` 的独立固定结构状态打分有自己的请求和状态身份，不得混为同一值。

<a id="loss-data-structure-adaptation-20261205"></a>
### Loss 打分数据结构与统一适配（2026-12-05，只读盘点与待实施方案）

用户要求重点检查数值结构和如何统一适配；原盘点基于 `main@9aad42c2`，逐项源码索引基于 `main@d7487ffe`。其后 `main@0b9d4f02` 已改变 Loss 的缺失值处理，见下方基线更新；本方案不表示新合同已经全部实现。**建议保留现有 `Scores` 的分 scope 数值 owner、`Scores.artifacts` 结构 owner，扩展其生产者/请求/候选和样本绑定；复用既有 typed Evidence 作为搜索和恢复的等价交接，不再创建一套独立分数数据库。** 原始观测、可引用测量、目标表达式、搜索决定仍是不同的数据和职责。

<a id="unified-score-concrete-plan"></a>
#### 可执行的统一方案：先把实际结果发布，再让 Loss 和 Search 消费

**目标边界：**凡是 Evaluator、Mutator、Predocker 或 Loss/Score 已对外产生的科学数值，即使本次目标表达式没有引用，也映射到当前候选或工作分支的同一个 `Scores` 数值合同；结构仍在 `Scores.artifacts`，执行失败、unknown、跳过、模型日志和进度计数归各自状态/诊断 owner，不伪造数值。原始大矩阵和分布在执行期间可寻址，持久化仍遵守用户已决定的按需保留、全部最佳候选及必要样本规则；“映射到数据结构”不要求每个内部中间对象落成额外文件，也不表示没有后查需求时要长期保存所有数组。

**现有结构需要补什么：**扩展 [`ScoreScope`](../../astrolabe/evaluators/scores.py) 与 [`ScoreObservation`](../../astrolabe/evaluators/scores.py) 的现有 owner，让一条记录能绑定 `(producer 类型与 alias, 请求/attempt, 原候选或 proposal/工作分支, 复合物/链/残基等对象, metric 与方法定义, 样本或归约身份)`；数值、单位和原生轴沿用 `Metric`，结构路径和样本归 `ScoreArtifacts`，未产出/不可用单独携带状态。缺少真实样本、单位或结构时标未知，不伪造 ID。现在 `ScoreScope.metrics`/`origins` 和 `availability` 按指标/对象索引、`units` 按指标索引，不能无损区分多个 alias 或定义；**只扩引用解析器不够**，需要先扩实际存储键和缺失作用域。`overall` 承载整体/链对等无位点轴值，`per_residue` 承载一个残基/token/atom 位点轴，`residue_pair` 承载两个位点轴；其他原生维度及超过当前可表达范围的数据须扩展同一 owner、保留轴，不能压平或丢弃。

**逻辑发布示意，不是当前可运行 API：**

```text
Scores 中的一条记录：
  producer = (evaluator, af3)             # 也可以是 mutator/predocker/loss
  context  = (candidate 或 proposal, stage, request, attempt)
  subject  = (AB, chain/residue/atom 等按结果实际提供)
  metric   = (名称, 定义/参数, 单位, 值或数组, 轴)
  sample   = (原生 seed/sample) 或 (明确的归约及其输入集合)
  state    = present / partial / unavailable 等实际结果状态
```

这是一条**可查询的数据合同，不是增加新的公共类型或独立存储的承诺**。同一个 proposal 的能量可以在结果阶段与最终候选建立来源关联，但如果后续 Mutator 又改变序列，不能把原方案分数重标成最终序列分数。各原始样本和归约结果必须分别有身份，不把数组位置、相同序列或同文件名当配对。

**引用示意，目标语义而非现有全部可执行语法：**`evaluator.af3.AB.iptm` 定位 AF3 的 AB 分数，`mutator.proton.AB.final_potts_energy` 定位 Proton 对该方案实际发布的能量，`predocker.haddock.AB.contact_count` 定位相应放置结果的接触数，`loss.interface_score.AB.value` 定位一个已计算的 Loss 分项。它们须在当前候选/请求上下文中再绑定实际样本或已声明归约；配置中的 `AB.af3.iptm` 等简写只有含义唯一时才解析。多 Evaluator 的同名默认平均是**独立、明确的聚合值**，不是把限定引用混为一个来源。引用不存在、歧义、身份未产生及不支持分别诊断；精确语法仍须与已确认的结构 alias 和表达式解析器统一设计。

| 生产/计算点 | 实际结果怎样进入现有结构 | 下游可怎样用 |
| --- | --- | --- |
| **Evaluator** | AF3 等的结构放 `artifacts`；每次原生样本的 ipTM 是 overall，逐残基 pLDDT 是 per-residue，PAE 是 residue-pair；保留该后端实际单位与 token/残基轴。兼容投影若没有样本对应，仍标未知。 | 可指定 alias/对象/样本；已选多 Evaluator 的可比同名项按各自已声明样本归约，再按预期 Evaluator 等权平均，原始分项仍可引用。 |
| **Mutator** | 将真实 proposal 及其分数接入同一 `Scores`：如 Proton 返回的 `final_potts_energy` 是该 proposal 的整体值；实际给出的位点概率/熵保留各自位置轴和条件。单位未由后端证明时标未知；缺值不写 0。 | 可按 alias 引用或显式启用预测前筛选；若分数只适用于原方案，则只允许引用原方案而非经过额外修改的最终候选。 |
| **Predocker** | 原始/派生结构与状态分别绑定；如 HADDOCK3 已计算的接触数、最小距离，可按实际输入或输出结构、cutoff 和单位发布。Vina 若实际结果没有发布某个能量，保持不可用，不能因路径存在就补造。 | 显式引用对应 alias、对象和结构；Predocker 跳过/失败是执行状态，不是零能量或候选拒绝。 |
| **Evaluator 后的 Loss/Score** | `LossEngine` 执行已有 registry 方法后，将**每个实际算出的**逐对象分项、明确的聚合分项和表达式结果发布回同一 `Scores`；按已有 `_for`、样本、选区、结构和方法参数绑定。标量只有真实 global 作用域时按 global 发布，不伪装为逐复合物独立测量。 | 同一数值可用于目标、gate、Beam/Pareto、后续 Selector、Predocker 条件及输出；按用户已有规定默认只测 Evaluator 直接预测结构，其他结构须显式引用。 |
| **目标与 Search** | 将阶段加权目标作为带 stage/表达式定义的数值发布；搜索的 `Assessment`、gate、接受/拒绝与 RNG 属于现有 Search/Decision owner，是绑定到这些值的决策及投影，不成为第二个独立可写的数值真源。 | 普通轨迹、Beam、Pareto、Feynman-Kac/MCTS 分别使用各自已声明的策略；不能让结构并发或新数据结构改变选样、方向、预算和提交顺序。 |

**Loss 分项回写的执行顺序：**冻结本候选和所引用输入 → 各 producer 发布实际观测 → `LossEngine` 按依赖顺序计算、发布每个实际分项 → 解析表达式并发布目标 → Search/Decision 消费。Predocker 可在 Mutator 之前执行，所以这是**依赖图**而非固定模块调用顺序。计算与发布需绑定同一请求快照：不能让回写改变正在读取的输入、反复触发自身，也不能把上一次候选的分项留在当前候选；已完成值可按实际依赖安全复用。配置阶段检查循环、未知 alias、类型/单位/作用域及必需能力，运行时检查样本映射与真实可用性。

**与当前实现的明确迁移差距：**`CoreEvaluation` 返回 `Scores` 及原生样本；现有 [`ScoreContribution`](../../astrolabe/evaluators/score_contributions.py) 走另一表达式快照；[`LossEngine._extract_scores_from_specs`](../../astrolabe/losses/base.py) 将函数结果收集到 `LossTerms` 而不是按生产者发布到 `Scores`；[`RefinementMemberRecord`](../../astrolabe/design/native_refinement.py) 又持有快照和结果视图。迁移时扩展这些**现有 owner 的交接**，把调用方逐条切换到同一结构；过渡投影只能服务迁移，旧公共入口依用户决定直接报错并提示新写法，不能长期维护两个各自可写的分数来源。typed `Measurement`/`Evidence`、native codec 和必要的 CSV/posthoc 导出需逐生产者核对，格式是投影/交接，不把数值存储变成逐步 JSON。

**必要的失败和状态适配：**`d7487ffe` 的 `LossEngine` 空分项可变 `0.0`，但 `0b9d4f02` 的相关路径已改为 `None` 和状态记录，见下文；Proton 兼容编辑元组仍可把缺失能量写 `0.0`；[`autodock_penalty`](../../astrolabe/losses/predocker.py) 找不到对应 sidecar 时也返回零。上述是不同路径，迁移需分别追溯真实值和状态：真实 0 保留；缺失、未运行、不可用和执行失败不得用相同 0 表示；已显式配置的罚分若作为目标变换使用，也要保留其定义，不能伪装成 Vina 原生能量。它们能否在实际配置出现及旧阈值怎样等价迁移，须沿真实调用方核对，本轮未做运行复现。

**仓库盘点范围与逐项表：**对 `astrolabe/`、`run.py`、`config/`、`scripts/`、`examples/`、`tests/`、`docs/` 做评分生产/消费关键词和注册点索引；只读测试源码，没有编写或运行测试，不扫描运行产物、模型权重或 `vendor/` 外部实现。`astrolabe/losses/` 命中 **22 个文件、168 处 `@loss_registry.register` 装饰器文本**；另在 `peptide_plug.py` 发现循环动态注册的 8 个名称。装饰器自身也有动态名称，因此这不是实际唯一指标总数，也不能仅凭文本确定运行时加载情况。源码模式在 Evaluator、Mutator、Predocker、Loss、Selector、Design 和 posthoc 分别命中 28、12、3、23、3、15、4 个文件，数字只表示特定模式命中的文件。下面的静态索引覆盖已找到的注册项，但具体配置调用、后端真实输出及逐项单位、轴和全部消费者仍需核验，**不能称为所有数据已经完整审计或适配**。

实施前必须在本合同增量维护逐项迁移表：每一注册方法/真实数值生产点记录 `文件/入口 → 原始字段及粒度/单位 → 目标 Scores scope、producer、对象/样本及定义 → Loss/Selector/Search/CSV/posthoc 消费 → 是否支持、缺失状态、迁移方式和验证结果`。除 registry 外还要按有效配置、数据传递、sidecar、telemetry、动态注册和写文件路径反向追查；检查 `run.py`、训练/批次入口、旧公开配置及测试中保存的行为，不凭关键词未命中认定不存在。非第一方 `vendor` 与归档产物按实际依赖定点核查，不把其所有文件当作本仓库拥有的可清理对象。

| 现有结构 | 承担的角色 | 统一适配缺口 |
| --- | --- | --- |
| [`Metric` / `Axis` / `SamplePrediction` / `CoreEvaluation`](../../astrolabe/evaluators/contract.py) | 后端原生样本的数值、单位、轴、`SampleKey` 和原始结构。 | `Metric` 本身不携带完整 producer/candidate/方法定义；须结合真实请求和样本，不把同序号数组猜成同一条样本。非 Evaluator 的原生分数也应能投影到同一数值合同，但不伪造一次 Evaluator 预测。 |
| [`Scores` / `ScoreScope` / `ScoreObservation`](../../astrolabe/evaluators/scores.py) | 数值按 `overall`、`per_residue`、`residue_pair` 保存，原生观测可携带 producer/request/sample；结构放 `artifacts`。 | 现有 evaluation view 主要按 `(metric, subject)` 存放，列表不代表样本身份；同名多生产者的 view 合并会被后发布覆盖。`ScoreOrigin` 有 producer/request/publication，但不是完整候选、语义或样本合同。须让各来源独立可寻址，并按用户决定计算独立的多 Evaluator 平均视图，不覆盖原值。 |
| [`ScoreContribution`](../../astrolabe/evaluators/score_contributions.py) | 当前可将组件数值以 global/oligo/protomer 加入评分上下文，支持若干归约。 | 投影按指标名展开，碰撞时报错；它缺少独立的样本/结构身份，不能按列表顺序补齐。应迁移实际生产者到同一 `Scores` 数值 owner，现有 contribution 作为迁移入口而不是永久平行存储；缺失单位/轴/来源保留未知，不能虚构。 |
| [`EvaluationRecord` / `ScopedScalar`](../../astrolabe/evaluators/evidence.py) | 当前限定 Evaluator scalar 引用可以在绑定 evaluation 里定位 alias、对象、调用和部分 state/replicate/reduction。 | 不能覆盖任意生产者、残基数组和所有对象；统一解析要接真实数值 owner 和声明能力，不能仅将更多名字加入现有三段语法。 |
| [`LossTerms` / `LossEngine`](../../astrolabe/losses/base.py) | 从已配置 Loss 函数读取或计算指标，组装对象分项、表达式和加权目标，供 gate/搜索消费。 | 当前同一 registry 混合原生观测读取、结构测量和目标变换；`LossTerms` 是计算用字典视图，不是有完整来源/样本身份的权威记录。迁移时将真实测量发布到同一数值合同，再由 Loss 显式组合，不复制公式或强制每个表达式都变成文件。 |
| [`Measurement` / `Subject` / `Evidence` / `Assessment`](../../astrolabe/design/types.py) 与 [`native_scores`](../../astrolabe/design/native_scores.py) | typed Search/恢复可表达候选、对象、样本、轴、来源、缺失、输入依赖及目标判断；native codec 保存/恢复真实 `Scores`。 | 这些已有交接类型不是另开一个数据 owner 的许可；[`scores_to_evidence`](../../astrolabe/design/legacy.py) 当前对缺失样本或结构身份的旧数据保留未知。逐生产者验证 `Scores` 到 typed 消费的投影及 `Scores` 自身恢复的语义、缺失和轴，不能先默认两者已完整等价或必须双向还原。 |

**一项可引用数值至少要说明什么：**① 哪个 producer 类别与 alias、哪次请求、哪个候选/工作分支及 stage；② 哪个复合物、物理链/共享 Segment、残基或原子；③ 原生样本/seed 与原始或派生结构（有则绑定，没有则明确未知）；④ 指标定义、方法参数、单位、数据轴及数据/缺失状态；⑤ 如已归约，哪些输入和归约方式。表达的是逻辑合同，不要求另造一个新类或逐项 JSON；固定数量的标量、带轴数组和其他可证明数据可以通过现有数据/交接 owner 承载。无法定位身份或单位的旧数据保持未知，不把它自动升级为逐样本值。

**基线更新：空分项处理已变化，完整适配仍待核验。** `d7487ffe` 的 [`LossEngine._extract_scores_from_specs`](../../astrolabe/losses/base.py) 会将空字典归约为 `0.0`。随后合入的 `38c1f313` 在 `0b9d4f02` 已将该路径的空值改为 `None`，并引入 `LossMeasurement` 的 unavailable/partial 状态；这不证明所有生产者、表达式和搜索入口均已正确消费这些状态。迁移仍需从真实调用验证 `_for` 无匹配、部分缺失、真实数值零和必需目标的行为；可选跳过须报警，运行失败/unknown 仍与科学 gate 拒绝分开。

**另一处粒度风险：**同一方法若返回一个 scalar，现有 `_extract_scores_from_specs` 会把它放到 evaluation 的每个 oligomer 名下；这是一种当前上下文投影，不证明方法实际逐复合物独立计算。迁移须先确认该值原来是全局值还是逐对象值；全局值不能伪装成每个对象都独立测量，旧表达式依赖的有效数值与归约要逐例迁移，不能静默改门槛。

**适配顺序与真实入口：**

1. **生产者发布：**Evaluator 将原生样本/数值接到 `Scores`；Mutator 将真实方案分数接到同一 owner；Predocker 的真实数值和独立结构测量按其实际作用域发布。保留来源、单位和缺失，不把 Vina 失败状态、Proton 缺值或外部文件路径当成数值。
2. **引用与验证：**扩展 [`evaluation_metric_reference`](../../astrolabe/evaluators/evaluation_metric_reference.py)、[`startup_validation`](../../astrolabe/config/startup_validation.py) 及实际消费者，解析生产者 alias、对象、样本和需要的归约；唯一时允许简写，多义列出完整引用。用户确认的多 Evaluator 可比同名平均是明确定义的聚合视图，不是任意生产者同名自动合并。
3. **测量和目标：**将 `confidence.py`、结构/序列测量等 registry 方法按真实输入输出逐项适配；保留原生 PAE 的 Å 单位及已配置 Loss 的 `normalize_factor` 等变换，不将同名但不同定义强行平均。Loss 和 gate 读取同一绑定值，数组先明确选区与轴/归约，统一表达式语义，不让取值隐式启动另一个模型。
4. **搜索和恢复：**普通 `Decisions`、Beam/Pareto、阶段入口、Predocker 条件与 Selector 使用同一候选/阶段绑定；保留加权表达式、Pareto 方向、tie、gate、样本和 RNG 的原科学定义。缓存按原始证据、结构/序列、选区、方法和阶段依赖失效；typed Evidence、native codec、CSV/posthoc 消费逐一迁移与核对，旧入口按已决定规则明确报错并提示新写法，不删除历史科学资产。

**后续验收：**同一候选使用 AF3/另一 Evaluator 同名指标及 Proton 方案分数，逐个检查完整引用与默认平均；固定数据对照原生 PAE、单位变换、真实零、缺失、无匹配 `_for`、多样本及 score/结构错配，再从实际普通轨迹与 Beam 消费入口核对 Loss 分项、门槛和选择。输入、模型、权重、seed、样本数和阈值保持一致；若存在不等价定义先说明并由用户决定，不用短跑、mock 或文档称为已验证。预留详细证据沿现有 owner 管理，不引入非必要 JSON。

<a id="score-producer-inventory-20261205"></a>
### 仓库评分生产者与现有结构对应表（2026-12-05，静态盘点、待实施）

本节以 `main@d7487ffe` 为源码基线。表中「目标」是迁移后的合同，**不是已经接通的功能**；同一行列出的字段是源码中可发现的输出或分支，并非每次运行均会产生。`O` 表示 `Scores.overall` 或其按真实 subject 扩展的数值记录，`R` 表示 `per_residue` 或有真实 atom/token 位点轴的记录，`P` 表示 `residue_pair` 或有两个真实位点轴的记录，`X` 表示现有 scope 无法无损容纳、须扩展同一数值 owner 的额外轴；`A` 表示 `Scores.artifacts`，`E` 表示既有 Evidence/结构交付/执行状态，`D` 表示诊断或原生中间数据。类型、单位或坐标不能从字段名或数组长度猜出。下表索引应与[分后端合同](08_evaluator_score_execution.md)和[Mutator 输入盘点](mutator.md#mutator-input-selector-audit-20261205)一起使用。

**共同缺口和适配：**所有行都必须绑定生产者类别与 alias、实际候选/proposal、真实 subject、输入依赖及实际样本或明确归约；当前 `ScoreScope` 的 metric/subject 键不足以区分所有这些维度。先扩展存储和 codec，再由各生产者在真正有值时发布；现有消费入口最后迁移。不存在的值用 unavailable，不把文件、日志、计数或状态一律包装成科学评分。多份同名结果不覆盖；跨 Evaluator 平均只用于可比字段，单 evaluator 先归约样本，再按预期 evaluator 等权，来源缺失时聚合不可用。搜索和 CSV 所见是所绑定记录的视图，不能倒过来把投影当新的真源。

**贯通例子（假设，不是实测或现有配置语法）：**候选 C 由 Proton 方案 P1 产生，AF3 和另一 Evaluator 分别预测其 AB 结构。P1 实际发布的 `final_potts_energy` 写入 P1 的 Mutator 数值记录；AF3 的每个已确认样本 `iptm`、PAE 和结构分别写 O、P、A，并保持相同样本身份。各 Evaluator 分别按声明归约得到 AB 的 ipTM，再生成单独的跨 Evaluator 等权汇总；如预期来源之一没有值，汇总 unavailable，两个 alias 已有值不丢。Loss 用指定的 AF3 结构和 PAE 计算 `contact_pae`，将原始输入和转换参数绑定到该 Loss 的 O 记录；stage 表达式再产生目标 O，Beam 根据同一候选的目标与 gate 做决定。若 P1 之后序列又变了，P1 的能量仍可追溯但不能冒充新序列的能量；如果配置依赖新序列的 Proton 能量，应重新实际计算或标不可用。以上数据在内存及必要的现有快照中交接，不要求逐项生成 JSON。

#### Evaluator：模型实际交付与目标 scope

| 后端与源码 | 静态可见的主要字段 → 目标 | 特别适配和缺口 |
| --- | --- | --- |
| AF3，[adapter](../../astrolabe/evaluators/af3_predictions.py) | `ptm`、`iptm`、`ranking_score`、`fraction_disordered`、`predicted_distance_error`、`ptm_iptm_average`、`ranking_confidence`、`ranking_confidence_pae` → O；`atom_plddt`、`residue_plddt` → R；`full_pae`、`full_pde`、`contact_probs` → P；chain-pair ipTM/PAE/PDE、intra/cross-chain 摘要 → O；结构 → A。 | `has_clash`、`reference_frame_mask` 保留布尔语义；token/atom/物理链映射及每个 seed/sample 的结构绑定必须有证据。部分兼容投影与输出选择使用的 seed 范围不同，不能按列表序号配对。 |
| AF2，[adapter](../../astrolabe/evaluators/alphafold2.py) | `plddt`、`ptm`、`iptm`、`ranking_confidence`、`chain_ptm`、`chain_pair_iptm` → O 或依实际轴；`pae` → P；结构 → A。 | 不把整体置信度与逐残基数组混为同一值；实际链和样本映射待逐字段核验。 |
| RF3，[adapter](../../astrolabe/evaluators/rf3.py) | `ptm`、`iptm`、`ranking_score`、`overall_plddt`、`overall_pae`、`overall_pde`、链对 PAE/PDE 摘要 → O；可用的 atom pLDDT、token PAE → R/P；结构 → A。 | 摘要不能冒充原始矩阵；额外样本字段只在适配器实际发布时可用。 |
| Chai1，[adapter](../../astrolabe/evaluators/chai1.py) | `ranking_score`、`ptm`、`iptm`、`chain_ptm`、`chain_pair_iptm` → O；`token_plddt` → R；`pae`、`pde` → P；结构 → A。 | token 和链身份及样本必须来自该后端的真实映射，缺失时不虚构。 |
| Boltz，[adapter](../../astrolabe/evaluators/boltz.py) | `ptm`、`iptm`、`ligand_iptm`、`protein_iptm`、`complex_plddt`、`complex_iplddt`、`complex_pde`、`complex_ipde`、从 `confidence_score` 得到的 ranking → O；可用 token pLDDT → R，PAE/PDE → P；结构 → A。 | 接口、全复合物和配体指标定义不同，不因名称相似合并。 |
| Protenix，[adapter](../../astrolabe/evaluators/protenix.py) | `ptm`、`iptm`、`plddt`、`gpde`、`ranking_score`、`chain_ptm`、`chain_iptm`、`chain_plddt`、`chain_gpde`、各 chain-pair ipTM/pLDDT/gPDE/PAE-min → O；`atom_plddt`、可映射的 `residue_plddt` → R；token-pair PAE/PDE → P；结构 → A。 | 注意后端所发布的百分数与 fraction、Å 单位及真实轴；部分缺输入路径会补置信度零，迁移时不能当真实预测。 |
| ESMFold / ESMFold2，[ESMFold](../../astrolabe/evaluators/esmfold.py)、[ESMFold2](../../astrolabe/evaluators/esmfold2.py) | pLDDT 平均、pTM，以及 ESMFold2 的 ipTM、链和链对摘要 → O；实际 token/残基 pLDDT → R；PAE、可用的 PDE → P；结构 → A。 | 逐后端判断是否实际包含 ipTM、PDE 和物理链映射，不以同族推断。 |
| Mol1 / `mol-1`，[adapter](../../astrolabe/evaluators/mol1.py) | `plddt`、`ptm`、`iptm`、`gpde`、链对指标 → O；atom/残基 pLDDT → R；token-pair PAE/PDE → P；结构 → A。 | 两个注册名不是两个独立观测；依实际输出校验单位和 sample。 |
| OpenDDE，[adapter](../../astrolabe/evaluators/opendde.py) | 当前输出路径中的 pLDDT、pTM、ipTM、PDE 和结构 → 按真实粒度 O/R/P、A。 | 兼容视图没有 PAE 不代表原始后端一定没有；原生额外字段及可用轴仍需核对，不凭名称补值。 |
| RhoFold，[adapter](../../astrolabe/evaluators/rhofold.py) | `plddt` → R；`ss_prob_map` → P；`dist_n`、`dist_p`、`dist_c` 为距离 bin × 位点 × 位点 → X；原预测结构和后处理结构 → 各自 A/E。 | 距离 bin 是额外轴，不能压成单个残基对标量；原始结构与 Amber 后结构不是同一条证据。 |
| RNA `drfold2`、`numonomer`、`zfold`、`rnabpflow`，[目录](../../astrolabe/rna_backend_catalog.py) | 结构 → A；后端实际提供的 pLDDT 才能按真实轴进入 O/R。 | 是动态注册的四个后端；DRfold2 没有原生置信度时不可补造，recycle/样本选择和模型可用性分别核验。 |
| BioEmu2，[adapter](../../astrolabe/evaluators/bioemu2.py) | 结构 frame、代表构象 → A；可用的 `physicality_passed` → E 中布尔状态。 | frame、代表选择和随机 seed 不能自动当独立预测样本；没有 AF3 置信度就不发布。 |
| Rosetta Crystal，[adapter](../../astrolabe/evaluators/rosetta_crystal.py)、[scoped metrics](../../astrolabe/evaluators/rosetta_crystal_metrics.py) | 实际 replicate、selected、state aggregate 的能量和统计 → O，按 state/replicate/reduction 绑定；结构 → A。 | `prepare_output` 中 pLDDT/pTM/ipTM 的零是占位，**不是** Rosetta 实测置信度。每个 Rosetta 键的 REU、方向和 state 身份按原定义保留。 |
| `dummy`、`sequence`、`generated_structure`，[factory](../../astrolabe/evaluators/utils.py) | dummy 零值仅属于显式测试控制；后两者的已有序列/结构分别归输入或 A。 | 用户已决定退役 `sequence` 和 `generated_structure` Evaluator 入口；不要把转交已有数据冒充一次预测。历史数据保留。 |

Rosetta Crystal 可进一步从现有注册表逐键定位：replicate 指标为 `protein_ca_rmsd`、`ligand_heavy_rmsd`、`ligand_heavy_atoms`、`total_score`、`interaction_energy`；选中 replicate 另发布 `interface_dg`、`interface_dsasa`、`shape_complementarity`、`contact_molecular_surface`、`interface_hbonds`、`buried_unsat_hbonds`、`packstat`；跨 replicate 的 `interaction_energy` 可指定 median/std，配对统计为 `paired_interaction_dde`、`paired_total_de`；跨 state 发布 `robust_interaction_dde`、`robust_total_de`、`robust_interface_dg`、`min_shape_complementarity`、`min_contact_molecular_surface`、`min_interface_hbonds`、`max_buried_unsat_hbonds`、`min_packstat`、`min_interface_dsasa`、`max_ligand_heavy_rmsd`、`max_protein_ca_rmsd`、`max_interaction_energy_std`。这些标量均进入 O，但 replicate/state/选中规则/统计口径是记录身份，Å、Å²、REU、count 或无量纲以 [单位表](../../astrolabe/evaluators/rosetta_crystal_metrics.py)为准。`per_residue_interface_dg` 是带残基轴的另一类值，不能通过当前 scalar 引用冒充上述标量；其真实产生和迁移单独验证。

#### Mutator 与 Initializer：方案、概率和分数不能混同

提案本体先对应 [`AliasProposal` / `AtomicSample`](../../astrolabe/mutators/proposal_contract.py)：真实替换、联合样本、预算、handoff 和输入身份属于 proposal；joint 结构进入 A 并记录 E；实际概率、熵和能量才进入对应 `Scores`。当前合同仍允许 `distributions`，用户决定的目标是每个 Mutator 产出真实突变方案；概率可作为证据，不再跨 Mutator 平均后作为唯一方案。下列是已找到的全部 27 个 factory 装饰器名称，逗号分组不是声明后端数值等价。

| 已注册入口 / 源码 | 当前可见数据 → 目标 | 迁移和边界 |
| --- | --- | --- |
| `mpnn`、`ligandmpnn`、`grouped_ligandmpnn`、`ProteinMPNN`、`MultistateProteinMPNN`、`multistate_proteinmpnn`、`FarApartTiedMultitargetLigandMPNN`、`far_apart_tied_multitarget_ligandmpnn`，[factory](../../astrolabe/mutators/base.py)、[proposal](../../astrolabe/mutators/proposal_batch.py) | `sampling_probs` 等实际概率及字母表、位点/样本轴 → R/X；经采样的替换 → proposal；原生样本数等 → E/D。 | 按先前用户决定收敛到 `mpnn` 及明确 backend/mode；保留多状态和 far-apart/logits 的实际语义，不把不同后端 logits 当概率。 |
| `membranempnn`，[实现](../../astrolabe/mutators/membranempnn.py) | 逐轮 `composition_score`、`count`、expected fraction、layer/window pass fraction、`entropy_mean_nats`、`predictive_perplexity` 等 → O/R/X（依真实对象）；选择样本和替换 → proposal。 | layer/window、round、selected/all mutable、样本归约分别标识；引导只是附加参数，不表示所有后端都实现它。 |
| `nemo`，[实现](../../astrolabe/mutators/nemo.py) | 采样概率、实际序列及可计算的位点熵/选中字母概率 → R/X 和 proposal。 | 只有实际概率和字母表充分时才计算熵；单位与归约明确。 |
| `proton_pottsmpnn`、`Proton-PottsMPNN`，[实现](../../astrolabe/mutators/proton_pottsmpnn.py) | `final_potts_energy`、可用的 Potts/contrast/selective energy、state observations、seed energies → O/X；替换 → proposal。 | 能量属于对应选中方案和模型状态，不是每个残基的独立能量。现有编辑元组中 `selected.get("final_potts_energy") or 0.0` 不能作为缺失值证据。 |
| `dynamicmpnn`、`nampnn`、`carbondesign`、`esmif`、`esm2`、`esm3`，[factory](../../astrolabe/mutators/base.py) | 源码存在 `sampling_probs` 输出或消费 → R/X；实际采样替换 → proposal。 | 按每个实现发布的字母表、位置和样本轴适配；不能保证都提供 logits、结构或可比较的熵。 |
| `dplm`，[实现](../../astrolabe/mutators/dplm.py) | 序列样本 → proposal；`quality_filter_stats`、`selection_score`、`entropy_norm` 等实际统计 → O/X 或 D。 | `selection_score` 为 kept/raw，不能当模型置信度；`entropy_norm_mean` 是质量过滤的序列组成统计，不能误称预测分布熵。 |
| `rfd4`，[实现](../../astrolabe/mutators/rfd4.py) | 联合序列和结构 → atomic proposal + A；实际启用并计算的 interface feedback → O；结构关系 → E。 | 原始生成结构与后来重新预测结构分开；不能拆分不可拆联合样本。 |
| `vdm_ligand`、`vdm_pair`、`vdm_proton`，[factory](../../astrolabe/mutators/base.py) | 实际 joint 结构/序列 → atomic proposal + A；实际 telemetry → E/D，确有科学数值时按定义入 O/R/P。 | 不能将角色、计数或参数当置信度；各实现具体输出字段和模型执行分支尚待逐项验证。 |
| `mcmc`、`pore_blocker_mcmc`、`motifbreaker`、`xmix`，[factory](../../astrolabe/mutators/base.py) | 实际替换或样本 → proposal；存在且有定义的选择信号 → 对应数值 scope；过程/随机状态 → E/D。 | 未看到真实概率或能量时不补造；当前各分支全部数值字段及消费者待追踪。 |
| Initializer，[RFD3](../../astrolabe/initializers/rfd3.py)、[DPLM 配置](../../astrolabe/initializers/config.py) 等 | 初始序列 → 初始状态，生成结构 → A；RFD3 可有原生 metadata，DPLM 可有质量筛选统计 → 先辨别后按 O/R/P 或 E/D。 | 模型既可初始化也可突变时，真实产物采用相同身份合同，但角色和候选上下文不同；未逐字段验证的 metadata 不假称均是评分。 |

当前源码还有未在上述 factory 注册的 `surfdesign`、`surfpro` 和核酸设计实现；它们是否启用、输出可否到达公开入口须另核，不因存在文件就宣称是生产后端。不同 proposal 的模型能量、熵及困惑度只有定义、条件和校准相同时才可直接比较；不能自动跨模型排名。

#### Predocker：结构交付、测量和失败状态分开

`StructureDelivery` 当前承载 path/status/detail/native receipt；`PredockerResult.records` 是 `DerivedStructure`，不是统一的数值发布接口。以下 11 个注册名来自各 `@register_structure_processor`；仅有坐标的处理器不能凭结构文件推断自己提供了 docking score。

| 入口 | 当前可见数据 → 目标 | 适配 |
| --- | --- | --- |
| `autodock_vina`、`autodock_gpu`，[实现](../../astrolabe/structure_processors/autodock.py) | 输出、fallback 或输入结构 → A/E；成功、跳过、失败、fallback → E；仅实际可读且有定义的原生数值 → O。 | 追查具体后端是否真的发布 binding energy，不能把旧 `autodock_penalty` 或缺 sidecar 的零当 Vina 能量。 |
| `haddock3`，[实现](../../astrolabe/structure_processors/haddock3.py) | `contact_count`、`min_distance_angstrom`、`contact_cutoff_angstrom`、`candidate_count` 等依实际分支 → O/E；结构 → A。 | 记录 cutoff、作用的输入或输出结构和选择方法；候选数量是过程统计，不自动等于科学得分。 |
| `ligand_fpocket_alignment`、`ligand_centroid_alignment`，[实现](../../astrolabe/structure_processors/autodock.py) | 结构 → A；fpocket center、rank、fallback 原因等 → 坐标几何的 X 或 E/D。 | center 是三维坐标，不是置信度；rank 的含义和失败分支需绑定输入和方法。 |
| `dimer_interface_placer`、`chemnet_placer`，[实现](../../astrolabe/structure_processors/ligand_interface_placer.py) | 放置结构 → A；交付和可见诊断 → E/D。 | 具体调用是否公开数值需再查，不能假设模型内部得分已发布。 |
| `symmetry_canonicalizer`，[实现](../../astrolabe/structure_processors/symmetry.py) | 变换结构 → A；实际 `contact_summary`、`heavy_contact_count` 等 → O/E。 | 接触定义、输入结构和变换后的结构分别绑定，不将过程 manifest 当额外科学结果。 |
| `hotspot_reference_align`、`align`、`all_alanine`，[hotspot](../../astrolabe/structure_processors/hotspot_reference.py)、[align](../../astrolabe/structure_processors/alignment.py)、[all alanine](../../astrolabe/structure_processors/all_alanine.py) | 派生结构 → A；原结构、参考结构及操作 → E。 | 默认只承诺结构交付，不构造预测置信度或虚假能量。 |

旧 `RAPiDock` 等未启用包装和 `small_molecule.method` 分发仍须按实际配置入口核对，不按磁盘上存在就当已注册。无需保存的中间 sidecar 在迁移实现并证明所有消费已转移后再处理；本盘点不删除任何已有产物。

#### Loss：注册名称逐项索引与统一适配

下表列出在 `astrolabe/losses/` 中静态找到的注册名称；每项默认按所属文件定义实际输入、选区、对象和返回值。它们**现在不因列在表里就已是 `Scores` 记录**：`LossEngine` 当前收集到 `LossTerms`，目标是函数实际返回的逐对象值按 subject 发布到 O，真正的全局 scalar 只在 global 发布；表达式和加权结果另附 stage/定义，布尔 gate 维持布尔状态。输入的 R/P 矩阵不能因最终 loss 是标量而丢掉原轴证据。不同方法对方向、归一化、阈值、selector 和单位的定义分别保留，尚未逐方法证实的单位标未知。

| 源文件 | 静态注册名称；其实际结果 → 按上述合同 |
| --- | --- |
| [confidence.py](../../astrolabe/losses/confidence.py) | `pae`, `pde`, `ptm`, `plddt`, `iptm`, `binder_iptm`, `chain_pair_iptm`, `binder_ptm`, `target_hotspot_plddt`, `intra_contact_lis`, `intra_iptm`, `intra_lis`, `intra_pae_min`, `cross_contact_lis`, `cross_iptm`, `cross_lis`, `cross_pae_min`, `ipsae`, `ipsae_min`, `smooth_ipsae`, `pae_min`, `scaled_pae_min`。原始置信度/PAE 的取值与经过 selector、归约及变换的 Loss 分开。 |
| [pair_pae.py](../../astrolabe/losses/pair_pae.py) | `contact_pae`, `interchain_pae`。保留两个选区、接触定义、方向和样本。 |
| [frozen_af3.py](../../astrolabe/losses/frozen_af3.py) | `frozen_af3_confidence`, `frozen_af3_region_ipsae2`, `frozen_af3_mixed_ipsae2`, `frozen_af3_mixed_ipsae2_summary`。保留 frozen 证据和各混合/区域归约定义。 |
| [structure.py](../../astrolabe/losses/structure.py) | `interface_backbone_rmsd`, `binder_pair_tmscore`, `tmscore`, `single_chain_rog`, `single_chain_ca_rog`, `secondary_structure_fraction`, `longest_secondary_structure_run_fraction`, `min_dssp_fractions`。绑定参考结构和 query/reference 选区。 |
| [interaction.py](../../astrolabe/losses/interaction.py) | `cd47_antibody_like_epitope_score`, `ipae`, `ipae_min`, `ipae_minimal`, `ipae_max`, `protomer_shape_complementarity`, `ligand_shape_complementarity`, `contact_molecular_surface`, `contact_molecular_surface_norm`, `interface_buried_unsatisfied_hbonds`, `ligand_protein_hbond`, `hotspot_dsasa`, `hotspot_buried_ratio`, `buried_contribution_diff`, `chain_holes_diff`, `ligand_delta_sasa_fraction`, `ligand_pocket_occupancy`, `ligand_protein_interface_ca90`, `ligand_protein_interface_occupancy`, `ligand_protein_interface_cb_alpha_shape_occupancy`, `ligand_aligned_reference_pose_distance`, `ligand_aligned_reference_pocket_box_occupancy`, `ligand_aligned_reference_pocket_cb_alpha_shape_occupancy`, `ligand_protein_iptm`, `ligand_local_holes`, `ligand_buried_unsat_hbonds`, `chain_buried_fraction`, `buried_fraction_allala`, `com_distance`。配体/蛋白侧、参考结构、面积或距离定义不能合并。 |
| [design_screening.py](../../astrolabe/losses/design_screening.py) | `bfactor_mean`, `bfactor_mean_norm`, `plddt_mean_norm`, `plddt_mean`, `bindcraft_binder_plddt_norm`, `halludesign_plddt`, `halludesign_plddt_chain_A`, `halludesign_plddt_chain_B`, `halludesign_key_res_plddt`, `odesign_tmscore`, `complex_rmsd`, `binder_rmsd`, `binder_bound_unbound_binder_rmsd`, `clash_pairs`, `clash_pairs_ca`, `bindcraft_hotspot_rmsd`, `bindcraft_binder_rmsd`, `bindcraft_target_rmsd`, `bindcraft_binder_loop_pct`, `bindcraft_interface_loop_pct`, `bindcraft_interface_plddt_norm`, `bindcraft_ss_plddt_norm`, `halludesign_af3_iptm`, `halludesign_af3_ipae`, `physical_interface_score`, `sap_score`, `bindcraft_interface_sc`, `bindcraft_interface_dG`, `bindcraft_interface_dSASA`, `bindcraft_interface_nres`, `bindcraft_interface_interface_hbonds`, `bindcraft_interface_delta_unsat_hbonds`, `bindcraft_binder_score`, `bindcraft_surface_hydrophobicity`, `bindcraft_interface_hydrophobicity`, `bindcraft_interface_aa_count_{A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y}`, `ipae_mean`, `interchain_pae_block_min`。B-factor 不一定是 pLDDT；最后一个注册名与实现函数名不同，动态氨基酸族不是单一指标。 |
| [sequence.py](../../astrolabe/losses/sequence.py) | `sequence_residue_fraction`, `sequence_region_identity`, `sequence_edge_region_identity`, `net_charge`, `hydrophobic_fraction`, `max_hydrophobic_patch`, `cys_count`, `conserved_cys_preserved`, `unpaired_cys_delta`。绑定具体序列、参考和选区，不要求虚构结构。 |
| [binding_site.py](../../astrolabe/losses/binding_site.py) | `binding_site_allowed_min_dist`, `dynamic_binding_site_allowed_min_dist`, `binder_target_min_dist`, `binding_site_framework_min_dist`。绑定所用几何与两侧选区。 |
| [interface_motif.py](../../astrolabe/losses/interface_motif.py) | `interface_motif_rmsd`, `interface_motif_rmsd_norm`。参考模板、配准和归一化分别绑定。 |
| [interface_holes.py](../../astrolabe/losses/interface_holes.py) | `interface_holes`。保留所用结构及方法配置。 |
| [rfd4_feedback.py](../../astrolabe/losses/rfd4_feedback.py) | `interface_shape_complementarity`, `interface_hbond_count`, `interface_polar_satisfaction`, `short_range_interface_pair_energy`。这类结构测量与 RFD4 原生输出分别记录。 |
| [rfd4_native.py](../../astrolabe/losses/rfd4_native.py) | `rfd4_native_ligand_reward`。实际依赖原生反馈，不能对没有该反馈的样本补零。 |
| [rosetta_crystal.py](../../astrolabe/losses/rosetta_crystal.py) | `rosetta_crystal_metric`。具体 metric/state/replicate/reduction 是定义的一部分，不把 wrapper 名当唯一数值。 |
| [ph_core.py](../../astrolabe/losses/ph_core.py) | `ph_core_network`。按实际化学状态和结构绑定。 |
| [ph_sensitive.py](../../astrolabe/losses/ph_sensitive.py) | `ph_score`, `ph_histidine_cation_acceptors`, `ph_positive_charge_count`, `ph_dddg_elec`, `ph_histidine_hbond_energy`, `ph_histidine_hbond_depth`, `ph_histidine_pair_energy`, `ph_histidine_cation_contacts`。酸碱、质子化和能量定义须分别保留。 |
| [ph_binding_endpoint.py](../../astrolabe/losses/ph_binding_endpoint.py) | `proton_state_gap`, `ph_binding_endpoint`。保留状态、结构、方法及端点的实际对应。 |
| [rna_secondary.py](../../astrolabe/losses/rna_secondary.py) | `rna_ensemble_defect`, `nupack_ensemble_defect`, `rna_structure_probability`, `rna_ensemble_free_energy`。序列、目标结构、条件和外部方法不可丢。 |
| [predocker.py](../../astrolabe/losses/predocker.py) | `autodock_penalty`。这是由运行状态转出的旧目标惩罚，不是后端原生 docking energy；已有显式迁移决定不能简单按同名数值替换。 |
| [channel_hole.py](../../astrolabe/losses/channel_hole.py) | `channel_hole`, `best_channel_effective_path_len`, `best_channel_min_radius`, `channel_softplus_radius`。孔道、半径、归一化及方法参数保留。 |
| [cyclic.py](../../astrolabe/losses/cyclic.py) | `circle_dual_cyclic`, `cyclic_radius_cv`, `cyclic_plane_rms_norm`, `cyclic_edge_cv`, `cyclic_symmetry_composite`, `separation_std`。环的成员、几何和归一化分别绑定。 |
| [cyclic_closure.py](../../astrolabe/losses/cyclic_closure.py) | `cyclic_closure_norm`, `cyclic_closure_max_excess`, `cyclic_all_bonds_closed`, `cyclic_max_bond_error`, `cyclic_all_bonds_within_error`, `cyclic_closure_distance_score`。闭合判定与误差分数的类型和阈值不可混同。 |
| [repeat_symmetry.py](../../astrolabe/losses/repeat_symmetry.py) | `repeat_unit_rmsd_raw`, `repeat_unit_rmsd_norm`, `pseudocycle_rotation_raw`, `pseudocycle_rotation_norm`, `pseudocycle_rise_raw`, `pseudocycle_rise_norm`, `pseudocycle_closure_raw`, `pseudocycle_closure_norm`, `point_group_orbit_rmsd_raw`, `point_group_orbit_rmsd_ratio`, `point_group_rotation_raw`, `point_group_symmetry_norm`, `ananas_rmsd_raw`, `ananas_rmsd_norm`, `dihedral_ring_sep_cv_raw`, `dihedral_pair_sep_cv_raw`, `dihedral_pair_contact_count_raw`, `dihedral_pair_contact_count_norm`, `dihedral_pair_contact_fraction_raw`, `dihedral_pair_contact_fraction_norm`, `dihedral_pair_min_distance_raw`, `dihedral_pair_min_distance_norm`, `protomer_rmsd_raw`, `protomer_rmsd_norm`。raw 与 norm 不能以同名自动归并。 |
| [peptide_plug.py](../../astrolabe/losses/peptide_plug.py) | 循环动态注册 `peptide_pore_occlusion`, `peptide_pore_occlusion_score`, `peptide_terminal_same_side`, `peptide_terminal_mouth_score`, `peptide_terminal_outward_score`, `peptide_scaffoldability`, `peptide_plug_score`, `peptide_terminal_distance`。遮挡、端点方向和复合分数保留各自定义与选区。 |

以上为注册点索引，不等于已逐一核对有效配置、全部字段及运行结果；同名注册的加载顺序、动态 import 和实际覆盖尤其要从真实入口确认，不能按表格顺序假定最终生效函数。

#### 消费端、恢复与需要补齐的证据

| 消费入口 | 静态现状及迁移动作 |
| --- | --- |
| [`LossEngine`](../../astrolabe/losses/base.py)、[`ScoreContribution`](../../astrolabe/evaluators/score_contributions.py) | 前者收集 LossTerms、表达式和 weighted score，后者提供组件数值投影；逐项追溯读取并改为同一候选 `Scores` 记录，保留原表达式、 `_for` 和归约语义。旧基线的空 dict 零值处理已改变；global 值复制到多个 oligomer 的兼容投影仍需迁移，见上文。 |
| [`evaluation_metric_reference`](../../astrolabe/evaluators/evaluation_metric_reference.py)、[`startup_validation`](../../astrolabe/config/startup_validation.py) | 不只扩展语法，还要读取实际 producer 能力及拓展后的存储键；不存在、不支持、歧义、缺失分别报告，歧义列出完整引用。 |
| [`design/native_scores.py`](../../astrolabe/design/native_scores.py)、[`design/legacy.py`](../../astrolabe/design/legacy.py)、[`design/types.py`](../../astrolabe/design/types.py) | 逐类核对 snapshot/restore 和 typed Evidence/Measurement 投影保留来源、缺失、单位和轴；未知来源维持未知，Assessment 只是决策快照。 |
| [`design/configured_refinement.py`](../../astrolabe/design/configured_refinement.py)、[`design/native_refinement.py`](../../astrolabe/design/native_refinement.py)、搜索/决策入口 | Loss 上下文、候选记录、beam/Pareto、普通接受与 stage 重评估须绑定同一候选及阶段；不能因为新调度或缓存改变 RNG、样本选择或接受规则。各入口逐条验收，不假设一处改动覆盖全部搜索。 |
| [`selectors`](../../astrolabe/selectors)、[`structure_processors`](../../astrolabe/structure_processors)、[`evaluators/per_residue_scores.py`](../../astrolabe/evaluators/per_residue_scores.py) | 检查数值引用、选区和结构来源；默认 Selector 跟随 Mutator 输入结构。下游配置看见前面修改时先同步派生结构，再对其选择，不能把原结构当已同步。 |
| [`posthoc`](../../astrolabe/posthoc)、`run.py`、`config/`、`examples/`、`scripts/`、`tests/` | 以调用及数据流逐项追查导出、旧字段和配置；文档、示例及测试只证明源码预期，不证明模型运行产生这些值。旧公共入口未来明确报错并提示新写法，历史结果不可改写。 |

**当前未闭合项：**本表是按源码注册点、部分实际 producer 和消费者完成的静态索引，并非逐条运行证明。尤其需要补齐每个 evaluator/Mutator 的条件输出和单位、每个 Loss 的真实返回值和有效配置、所有导出与旁路消费者、动态加载后的最终注册表，以及 codec 对新轴和多 alias 的可逆交接；其中需要模型、GPU 或外部后端的证据不能由静态阅读代替。以实际入口逐批建立“原字段 → subject/轴/单位 → 新记录 → 消费者 → 实测结果”核对表后才能声称迁移完整。本次不运行模型、不新增测试、不改代码、不提交。

<a id="score-search-review-20261205"></a>
### Score / Loss 如何统一引用并参与搜索（2026-12-05，分析及目标，待实施）

**现状。** 这不是从零开始：[`Scores`](../../astrolabe/evaluators/scores.py) 已分 overall、per-residue、residue-pair 和结构 artifacts；[`LossEngine`](../../astrolabe/losses/base.py) 把已配置 Loss、表达式和部分运行时 contribution 组装成分数上下文。`<oligomer>.<evaluator_alias>.<metric>` 当前可读取 `plddt`、`ptm`、`iptm` 报表标量，**也支持 Rosetta 声明的 scoped scalar**：例如 reference state 与 replicate/reduction 限定。此前路线页误称只有前三者；已按 [`resolve_evaluation_scalar`](../../astrolabe/evaluators/evidence.py) 和 [`startup_validation`](../../astrolabe/config/startup_validation.py) 更正。该解析器仍面向 Evaluator 标量，不能据此声称任意 Mutator 数值、残基数组及其他 producer 已统一引用。

[`ScoreContribution`](../../astrolabe/evaluators/score_contributions.py) 已能携带来源名、global/oligo/protomer、值和归约，也可进入运行时表达式，但快照以 metric 或 `flatten_as` 展开，并对重复键报错；`source` 没有自动形成唯一的生产者引用，且该结构本身没有样本/结构槽（见 [`legacy.py`](../../astrolabe/design/legacy.py) 的显式限制）。它可作为迁移线索，不等于用户要求的候选、alias、对象和样本绑定已实现。不能仅凭相同序列或数组位置补出缺失身份。

| 分数来源 | 当前或目标中的作用 | 必须保留的区别 |
| --- | --- | --- |
| Evaluator 原生观测，如 AF3 pLDDT、Rosetta 能量 | 按生产者 alias、对象与实际样本/已声明归约引用；多个 Evaluator 同名字段的平均遵守用户已定的预期来源与警告规则。 | 报表聚合值、单样本值和所选结构不一定来自同一样本；不能用报告均值冒充该结构的逐样本观测。 |
| Mutator 方案分数，如 Proton 能量、位点熵 | 将真实输出绑定该 Mutator、该次方案和输入条件，再供明确选择的下游筛选或目标消费。 | 方案级能量不是逐位点能量；不同模型熵/能量口径不一定可比。线性组合中后续 Mutator 又改了序列时，先前方案分数仍属于其原方案，不能无条件称作最终候选的分数。 |
| Score 结构测量，如界面形状互补性、TM-score | 对明确的结构、对象和方法计算后发布；默认结构来源遵守用户决定的 Evaluator 预测结构，其他来源由结构表达式显式指定。 | 结构测量可能需要另一个参考结构或额外计算；测量值属于实际输入结构，不能自动继承其他结构的模型置信度。 |
| Loss / 搜索目标 | 用声明的数值、对象归约和权重组成目标；gate、排序、Pareto 和普通轨迹接受各消费其声明的结果。 | 目标值不是新的原生置信度；一个标量目标不能替代 Pareto 的多维指标，也不能把统一引用当作统一接受算法。 |

**统一路径建议：**生产者发布有来源的原生值 → 共用引用解析器绑定候选、producer alias、对象与样本/已声明归约 → Score 按需从明确输入算测量 → Loss/策略明确选择筛选、组合或排序。`AB.Af3.iptm` 是现有限定 Evaluator 示例；其他生产者的完整形式和简写仍是目标语法，不能当成已支持的配置。静态可知的 alias、能力、作用域、类型错误在模型加载前拒绝；样本或实际值等运行时信息在消费前核对，歧义列出完整可用引用。数组进入标量目标前必须有合法且明示的对象选择/归约，不能按第一个值或长度猜测；不新增平行分数库或非必要 JSON。

**进入搜索的几个位置不能混淆：**①在预测前用 Mutator 分数筛选/排序候选，会改变有限预算下哪些候选获得 GPU 评价；②评价后把指定分数和结构测量带入 Loss 或多目标排序，会改变选代或接受；③仅保存分数供观察和显式引用，不改变搜索。**用户选择 A：预测前按方案分数筛选只在显式配置时启用，默认不启用。**不同后端没有可比标尺时不能自动跨后端排队。高熵 cutoff、线性/池冲突规则和同父方案重复拒绝的降权遵循已有 Mutator 决定，不能由这里重新定义。已批准的算法应在相同上下文内比较候选；阶段、输入结构、方法或目标改变时，不能直接比较旧数值，应按其实际依赖重新测量或明确拒绝。

**迁移和验收重点：**沿生产者、`Scores`/contribution、解析和静态检查、Loss、普通轨迹与 Beam 消费逐条核对；明确同名指标、多个 Evaluator 的完整引用与平均值、样本/残基轴、缺失值、单位及归约。对照真实配置 [`binder_interface_beam.yaml`](../../config/binder_interface_beam.yaml)：其 Pareto 有五个固定方向指标，不等价于同时存在的加权表达式；统一后应能明确配置和复现原选择。再对照 [`test_stages.yaml`](../../config/test_stages.yaml) 的跨阶段不同 Evaluator/目标，核对阶段重评估、目标及接受边界。技术失败/unknown 不当作不达标；缺失必需引用不得补零或自动换后端。上述是设计和将来的验收条件，本轮未改代码或运行模型。

<a id="multi-evaluator-metric-membership"></a>
### 多 Evaluator 同名指标：预期来源与可比性（2026-12-05，待实施）

**已有决定：**同一候选和对象的可比同名指标，先各 Evaluator 按自身声明的样本规则归约，再对预期的 Evaluator 等权平均；配置阶段可能发生合并时警告；缺少任何预期来源则合并值不可用，完整限定值仍可用。这里的预期集合不能从成功返回的结果倒推，否则一个 Evaluator 失败就会静默改变分母。

**实际缺口：**[`Scores.merge`](../../astrolabe/evaluators/scores.py) 当前对同对象同指标以较后发布覆盖，而非平均；[`EvaluatorContract`](../../astrolabe/evaluators/contract.py) 声明输入、条件和执行能力，但当前字段没有完整的输出指标能力表。`Scores.score_field_names()` 是旧字段词表，不是后端能力清单。现有 [`Metric`](../../astrolabe/evaluators/contract.py) 有名称、单位、轴，但单凭同名不能证明定义、对象范围或样本归约一致；例如 [`Protenix`](../../astrolabe/evaluators/protenix.py) 的输出含以 percent 表示的 pLDDT 摘要及以 fraction 表示的 atom pLDDT，需要按实际来源和轴核对转换，不能只对数值求平均。[`ESMFold`](../../astrolabe/evaluators/esmfold.py) 的该投影发布 pLDDT 和 pTM，因此不能只看“已配置 Evaluator”就假定所有模型都发布每项指标。

还有一个具体迁移风险：Protenix 常规 `prepare_output` 在 `full_data` 或对应 summary 缺失时，部分 pTM/ipTM 路径使用 `0.0` 作为默认值。该结论来自源码，尚未复现真实缺失输入；统一平均前必须区分真实零和缺失，沿普通入口、原生样本及下游消费核对，不能让默认零冒充有效来源。其他后端同类缺失投影也需逐项审计。

**示例（假设）：**指标 M 对当前对象有预期来源 A 和 B，两个已归约值为 0.8、0.6，则等权合并为 0.7；若 B 是预期来源但缺失，合并值不可用，A 的 0.8 仍可显式引用。若 B 从能力合同明确不发布 M，而最终规则仅将 A 列为预期来源，则 A 的值不是“少了一项的平均”；若 B 的能力未知，不能直接把未知当作不支持。

**用户选择 A，待实施：**默认从各已配置 Evaluator 的已验证指标能力、当前对象和归约合同推导预期来源，必要时显式指定；能力未知时要求消除不确定性或显式声明，不因缺值缩减集合。显式声明不能使已知不支持或不兼容的指标变得有效，也不能把未验证当成通过。派发前警告可能的归约、拒绝静态可知的无效或不兼容声明，在运行时发现缺失时按既定规则标不可用。不能以默认归约规则掩盖不可比较的口径。

**后续实现验收：**沿输出能力声明 → 配置预检及警告 → 绑定期望集合 → 原生输出及缺失状态 → 每来源归约 → 合并/限定引用 → Loss 和 Beam/轨迹，复用现有 owner；核对单位、对象、样本和定义，逐后端区分不支持与未验证。固定候选分别检查双来源完整、某来源缺失、已知不支持、能力未知、同名不同口径和有效零；同时保留用户已选择的可选 Evaluator 与失败/unknown 语义。这些是后续要求，不代表当前已实现或已运行。

<a id="score-evidence-retention-review"></a>
### 评分证据保留：预先算分与事后查询（2026-12-05，部分决定待细化）

**当前两种路径不同。** [`confidence.py`](../../astrolabe/losses/confidence.py) 的部分 PAE 指标读取当前观测或与同一次发布绑定的 AF3 sidecar；[`native_confidence_prediction.py`](../../astrolabe/design/native_confidence_prediction.py) 的部分 AF3 frozen-confidence 路径在预测时计算已声明的分数，并按计划覆盖恢复。下方现有新协议规定不保存完整 PAE；它不代表所有现有入口都已切换，也不等于用户已明确同意禁止为事后新查询保存必要的原始证据。

**具体影响：**假设运行时只计算并保存了链 A–B 的 PAE 平均，之后才要求计算 B–C 某段残基的 PAE；仅凭 A–B 的平均值不能还原 B–C 的结果。若没有同样本、带正确轴的完整矩阵或足够的已冻结覆盖，不能假装该分数可用，也不能静默重新预测；是否需要保留更完整的原始数据是工作流需求，不是创建逐步 JSON 的理由。

**用户决定及后续澄清，待实施：**原始评分证据按需保留；没有后查等实际需要时，只保存必要的已声明分数和恢复身份。需要原始数据时，默认保留整次搜索中**所有最佳候选**的必要原始证据，不强行压成一份：可比标量存在并列时保留并列最佳；Pareto 存在多个互不支配的最佳候选时都保留；跨 stage 的目标或评估上下文不可比较时，保留各比较上下文中的最佳候选及对应证据。此前选择“整次搜索最佳候选的一份”已被本条澄清覆盖，不得只留一个。也允许配置筛选条件保留符合条件的对象，不强制 JSON 或重复副本。这个范围针对所需原始评分证据，不等于删除其他候选已需交付的结构/分数、检查点或历史结果。不能把派生结构当作原始预测，不因缺分静默重推，也不能用不同样本凑对应。可选保留尚不是当前通用能力。

**现有选取发生在不同层级。** AF3 [`write_outputs`](../../astrolabe/evaluators/wrappers/alphafold3.py) 在一次请求的多个 seed/sample 中用原生 `ranking_score` 选择结构；`save_all_samples` 还可保存其他模型样本坐标。搜索侧 [`BranchingPolicy`](../../astrolabe/design/branching.py) 则根据策略选择一个或多个候选；[`protein_beam_policy`](../../astrolabe/protein_beam_policy.py) 的 Pareto 是多指标选取，不天然等于“加权总分最高”。因此模型内部最高 `ranking_score` 与搜索目标最高的候选不是同一选择；同一候选有多个 Evaluator 时也不能跨模型比较未声明可比的原生排名值。

**筛选和数据生命周期：**无论最终选哪个层级，保留规则必须绑定原生产者、候选、样本、结构、数据轴及比较口径；显式筛选条件需要的分数要在作判断时已存在。比如最终搜索分数在 CPU Score 完成后才知道，而完整 PAE 可能在 GPU 输出后即将释放：必须在有界内存或必要的暂存中安全交接，直到可按规则决定；不能过早丢弃，也不能把每次候选额外写成长期 JSON。未知请求、未完成筛选及恢复依赖尚未解决时，不得误清必要证据。无有效可比排名、分数缺失、并列、Pareto 和流式资源边界的具体策略仍待明确；不把执行故障当作低分。

**搜索最佳值与原始数据不能错配。** 普通轨迹的 [`Decisions`](../../astrolabe/decision_maker.py) 可以接受较差候选，因而最终接受态不一定是历史最高分；其 `best` 停止上下文对各字段分别取最大，可能来自不同候选，不能充当某一个真实候选。加权 Beam 可按可比目标选择全部并列最佳；Pareto 保留既定候选集合中完整的非支配最佳前沿，不因 Beam width 或稳定排序只取其中一个。不同 stage 若改变目标或评估来源，以各自比较上下文保留最佳及对应证据，而不是把不同口径强行排序。评估候选集合、目标及其对应证据必须明确；静态已知来源或规则无效时执行前报错，运行时才发现缺值或未知结果则不能猜测胜者或提早清掉所需证据。保留规则不得更改原搜索的选代、接受、预算或指标。

**多 Evaluator 的后查范围：**只保留部分生产者或样本的原始证据时，不能承诺以后还可对所有 Evaluator 在新选区重算并合并；已冻结的合并值仍可按其覆盖读取。用户已决定按下节 A 默认保留已声明后查及评分归约所需的多个来源和样本，不得把一份数据代替另一份。筛选条件可能选中多个对象，不应静默收缩为一份；筛选对象、来源、样本与比较指标仍需结合真实使用场景设计。若选择可以后查原始矩阵，下方冻结分数的新协议须增加明确的按需保留能力或与其受管证据 owner 接通，同时保留无矩阵默认路径、已有冻结结果和恢复身份；未覆盖/未保留的结果仍不能靠隐式重新推理补齐。

<a id="best-candidate-raw-sample-scope"></a>
### 最佳候选的原始证据：需要保留哪些模型样本（2026-12-05，待实施）

**源码证据：**最佳候选不等于一个模型样本。[`AF3 write_outputs`](../../astrolabe/evaluators/wrappers/alphafold3.py) 在一次请求的所有 seed/sample 中按 `ranking_score` 选结构，而同文件的 `get_af3_scores` 使用首个 seed 的样本生成已有分数投影；两者的样本集合可能不同。[`Scores`](../../astrolabe/evaluators/scores.py) 亦明确记录列表不天然是样本身份，[`StatePrediction`](../../astrolabe/evaluators/contract.py) 才分别携带样本及原生选中项。多个 Evaluator 的等权平均又先在各自样本内归约。因此候选的总分、所选坐标与某份 PAE 不一定来自同一原生样本，不能把一份矩阵当作所有样本或另一个 Evaluator 的证据。

**假设示例：**最佳候选的两个 Evaluator 各有两个样本，用户希望以后对新选区复算各自样本平均、再做 Evaluator 等权平均。只保留每个 Evaluator 的最高排名样本，即使这两份结构都正确，也不足以复算原先的四样本口径；要完成该后查，须保留各原始参与样本的必要数据及轴。若用户只需查看模型选中结构的 PAE，保留更多样本则未必必要。这不改变用户决定的候选范围：只针对所有最佳候选或显式筛选出的候选。

**用户选择 A，待实施：**对保留下来的最佳候选，默认保留所声明的评分归约和后查需求真正依赖的各 Evaluator/样本的原始证据，以便复算同口径的已选分析；不要求保留无关原始输出。这可能保留多份数据，但不是要求为没有后查需求的所有候选保存原始矩阵。明确所需数据的精确条件、所有权和实际成本仍需按后端核对；不用 JSON 数量冒充样本数，也不因模型未提供身份而猜测配对。

**共同要求：**保留的每项必须对上候选、stage/比较上下文、Evaluator alias、原生 sample/seed、原始结构、数据轴和方法；跨 Evaluator 的原始文件不能互换。同一候选在不同 Stage 若用不同输入或模型重新评价，不能把其中一份证据重标成另一份。每个独立 repeat 是独立搜索执行，其身份也须保留；跨 repeat 的汇总规则尚未定义。未保留证据的新查询标不可用，不能静默重推；所选对象未知或仍在执行时，不提前清掉可能需要的数据。

<a id="metric-design"></a>
## 指标设计：增加的到底是什么

先写指标的输入与输出合同：**要哪种证据、测量几个对象及其对应关系、得到什么量/单位、对哪些轴以何种顺序归约、缺失时怎么处理、由谁发布并由谁消费**。对按对象输出的指标，声明样本、对象和方向等轴；对聚合值，声明原值集合和分母。之后按实际变化选入口：

| 新需求只改变什么 | 怎么表达 |
| --- | --- |
| **测量对象或参考**：换链、区域、原子范围、结构样本或参考文件 | 用统一 Selector 或结构引用，不按任务名增加实现。若不同对象需要不同化学定义、对应规则或轴，方法显式声明适用范围。 |
| **同一测量的取样、配对或计算方法**：如距离采用不同原子代表、对齐采用不同约束 | 能仅靠选对象表达时放在 Selector；涉及配对、公式或算法时放在命名的方法/参数。若单位、分母或解释已经变成另一测量，则用不同指标名，允许共享底层计算。来源可写进 provenance，不能代替测量说明。 |
| **同一结果的用法**：阈值、目标方向、权重或阶段比较 | 保持发布的测量不变，在 Loss/Policy 表达。若“均值/最小值”是测量本身的定义，保留在指标签名；若只是使用者对多个已发布值的合成，则由消费者声明使用哪些值和如何归约。 |
| **已有原生证据，或必须新运行一个有独立结果的过程** | 已有观测直接引用；需要额外模型推理、结构变换或独立的外部评估时，用有自己请求、依赖和回执的生产者，不能藏在 Loss 的取值包装中。共享指标方法仍可使用声明的计算后端，但不能靠隐式补跑来填缺失结果。 |
| **失败、缺失或回退** | 不登记为测量。发布适用性或执行状态，工作流决定如何处理；只有按指标定义真实算出的 0 才是 0。 |

**判定等价的对象是输入合同到结果的映射，不是名字或一例数值。** 两个入口若只换选区或可表达的参数，应复用方法；若口径不同，就保留显式方法变体或独立指标。换计算后端要用能区分两种口径的输入核对对象、单位、归约、边界和缺失行为；一例对得上不能证明可以互换。反过来，多个指标可复用同一份对齐、邻接表或结构预处理，无须把不同结果合成一个指标。

**默认交付看证据和成本，不看目标是否引用。** 默认项是跨任务可解释、对象枚举有界、可用已有观测按稳定口径生成的摘要。需要昂贵计算、额外后端或项目特有对象的项显式声明，不藏在全局默认中。原证据会被释放时，协调生产者在释放之前完成已声明请求并记录覆盖；仍保存足量证据时，允许下游按声明的输入进行新测量。参见[跨模块产物合同](module_handoffs.md#artifact-contract)。例如，新增某段 RNA 的置信度门槛，只须区域选取、已有置信度归约和 gate；新增该段与参考的碱基配对保持率，则需要配对观测、参考映射和比例的分母定义，不能把置信度阈值换个名字当成这个指标。

<a id="default-confidence"></a>
## 1. 应用：默认置信度与 PAE 交付

### 原始观测

- **PAE 矩阵**是模型输出的期望误差，单位 Å，有方向；适配器声明两条轴及其方向，并携带原生 token、残基、原子和物理链的已知对应关系，不默认矩阵对称，也不把 AF3 的 legacy `pae_xchain` 当完整矩阵。可用的 frame-validity、token 层级及 PTM/配体映射与 PAE 同属一个样本；缺失映射时只能计算不需要该映射的指标。
- **pLDDT** 保留模型报告的标量、残基数组或原子数组及其单位。适配器明确百分数或比例，不按数值大小猜；原子级转残基须有明确映射。标量不能反推链或区域分数；普通实验结构的 B-factor 不是 pLDDT。允许保存带轴的 pLDDT 以支持后查。
- **pTM、ipTM 是衍生打分，不是 PAE 矩阵的通用归约。** 优先导入此样本的原生分数；后端有 logits/误差 bins 或等价充分统计量且已核对算法时，可在 finalize 计算同口径值。只有期望 PAE 时不把 TM 核作用于期望值并冒充 pTM/ipTM。参见 [AlphaFold confidence 实现](https://github.com/google-deepmind/alphafold/blob/main/alphafold/common/confidence.py)；坐标比对的 `tmscore` 是另外一个指标。

### 默认产出

下面的名字描述**按样本、按对象**保存的指标，不是每个对象一个注册类。对可用观测逐项计算；后端没有必需输入则交付缺失原因，不用默认零。自动枚举预测复合物、其每一条物理链和不重复的适用物理链对。区域与链组由配置声明；声明区域即预算其 `region_plddt`，涉及区域或链组的双侧评分则要求声明那一对对象，两者都不要求进入 Loss 表达式。不自动枚举具名对象的笛卡尔积，不把 Mutator 选区自动变成评分对象。

| 范围 | 默认结果 | 口径 |
| --- | --- | --- |
| 整个预测复合物 | `ptm`、`iptm`、`overall_plddt`、`pae_mean` | pTM/ipTM 取同样本原生或已核对的等价实现；仅单链时 ipTM 不适用。整体 pLDDT 对所有已映射聚合物残基等权，单位 `fraction`；只有原子 pLDDT 时先在同一残基内均值，不把配体原子计作聚合物残基。仅有整体标量且分母不明时另保留原生标量，不混入这条定义。PAE 均值是声明轴域中的全部有效条目（含同链、跨链及有效对角线），保存轴域和分母。 |
| 每条链、具名链组 | `chain_ptm`、`chain_iptm`（后端确实提供链界面量时）、链级 `region_plddt` | 全链 pTM 读取已核对轴的原生链值；具名链组可显式归约链值，不把链组平均冒充一次联合预测的 pTM。译成角色名的 `binder_ptm` 只是已声明 binder 链上的 `ptm(scope=chain)` 及其显式归约，不注册新算法，不默认猜链 B。binder-only 复折的整体 pTM 来自另一预测引用，不与复合物的链值互换。 |
| 每个适用链对、具名区域对或链组对 | `chain_pair_iptm`、方向 `ipsae`、方向 `ipae`、`ipsae` 对级摘要、`ipsae_min`、`interchain_pae`（两个方向各自的 mean/min） | 原生 pair ipTM 保留对称或有向语义；没有区域/虚拟组原生值就标不可用。仅在确认标准二链整体值等价于 pair 输出时才映射，不复制到两个方向。方向 `ipae` 取同方向 ipSAE 最佳参考 frame 的已计分单元平均 PAE，单位 Å。跨链子矩阵均值/最小值不走这个定义；同链不重叠区间另标明比较的是相对摆放，不输出名为 `interchain_pae` 的结果。 |
| 每个具名评分区域 | `region_plddt` | 用全局 Selector 定位；和整体同一残基归约。原 `target_hotspot_plddt` 的 hotspot 仅是选区来源，不在 metric 名中。实际没声明区域时没有区域结果，不虚构 hotspot。 |

默认的结构接触标记和方向计数供解释分数，不改样本集合。后端已输出的原生 chain/pair 摘要（例如 LIS 或 PDE）可照原方法携带，不要求从 PAE 无条件重算；LIS 不属于 IPSAE2。Raw 的 Å 值、误差方向、归约分母与 Loss 的变换分开保存；例如旧 `pae` 的归一化或负权重不改变发布的原始单位。默认出分不增加模型调用，不自动启用外部几何、能量或 docking 工具，不往旧 CSV 自动加目标列。

`binder_iptm` 同样不增加算法：旧定义是从已选 binder 链出发，对相应原生链对记录做行归约；迁移为选区和明确的链对归约，而不是替换为整体 `iptm` 或后端另报的 `chain_iptm`。

### ipSAE/iPAE 的 v1 参考

以 [IPSAE2 0.1.13 的固定源码](https://github.com/DunbrackLab/IPSAE2/blob/01b8a0e8d160e37de6b4d230a6b99c458ab26f59/src/ipsae/scores.py) 为新默认方向算法的对照，不把 CLI 当运行时依赖。记录算法版本、两侧物理对象、方向、有效单元数及适用的 cutoff。该版本的默认蛋白 `d0` 下限是 2 Å，聚合物 PAE cutoff 含 10 Å；仅含配体/离子的计分侧不做 PAE cutoff。PTM 多 token 仍按聚合物残基计权，配体、离子不当作蛋白残基。按参考实现的 `all_pairs` **不以空间接触删掉已纳入的链对**：上游默认 5 Å 是选报门槛，不是 PAE 单元掩码。`all_pairs` 不放开对象合法性：不计算 ion–ion 或两侧 token 相交的对象。Astrolabe v1 的聚合物选区按完整残基投影，不将同一 PTM 残基的不同 token 拆到两侧；配体仍按可验证的原子/token 映射选择。见 [IPSAE2 方向和区域约定](https://github.com/DunbrackLab/IPSAE2/blob/01b8a0e8d160e37de6b4d230a6b99c458ab26f59/README.md#how-scoring-works)。

- **`ipsae` 和 `ipsae_min` 不互为别名。** 按 IPSAE2，不含虚拟组的同类对象对取有效方向较大者，混型对固定以 `prot > nuc > lig > ion` 中较高一侧作参考；含组的对取有效方向较大者。按方向选择最佳 frame，同分取原生 token 轴中较早的一项，不随 Selector 枚举顺序改变；保存实际参考 frame、原始方向值与相应 iPAE。优先使用已验证的原生 frame mask；没有 mask 时，只有适配器已用同样本映射和固定版 [frame 识别规则](https://github.com/DunbrackLab/IPSAE2/blob/01b8a0e8d160e37de6b4d230a6b99c458ab26f59/src/ipsae/readers.py)完成等价验收才允许推断，并记录来源；不可验证则缺失。Astrolabe 的 `ipsae_min` 要求请求的**两方向**都定义后取较小值；若是显式多个链对，再取这些链对结果的最小值。不要隐式把一个多链复合物的所有对压成一个数；也不要把两个链组的 token 并集评分当成多个独立链对评分的均值。
- **有效零、方向缺失、没有计分单元分别记录。** 有有效 frame 但无 PAE 合格单元时 ipSAE 为 0、相应 iPAE 缺失；没有对齐 frame 时方向未定义，例如以离子为参考。不能在缺一方向时取剩下一条伪造 `ipsae_min`。选区为空、映射错误、后端不支持分别报告。
- **旧默认不静默替换。** [当前 `confidence.py`](../../astrolabe/losses/confidence.py) 的残基公式使用 1 Å 下限和严格小于 cutoff；`ipsae_min` 按样本取最小后再在样本间取均值。旧结果在兼容协议中保留其轴域、尺度、阈值、样本集合与归约，不给同名新值套用旧阈值。已发布的方向值及逐样本候选不是旧样本均值的替代物。

### 可选界面目标和序列门槛

以下片段用于已有的 ABCD 阶段。A、B、C、D 是物理链，D 也是此例的 protomer 名。
位点和阈值只是配置示例，不是经过验证的筛选标准。

```yaml
loss:
  loss_terms:
    smooth_ipsae: {_type: smooth_ipsae, chain_a: [A, B, C], chain_b: D, pool_chains: true}
    binder_ptm: {_type: binder_ptm, binder_chain: D}
    charge: {_type: net_charge, included_protomers: D, ph: 7.4}
    kept: {_type: conserved_cys_preserved, included_protomers: D, positions: "22,95"}
stages:
  default:
    weighted_score_expression: "smooth_ipsae + 0.5 * clamp(binder_ptm, 0.0, 0.88)"
    acceptance_gate: "kept == 1 and abs(charge) <= 4"
```

- `clamp(x, lo, hi)` 只限制该标量在表达式中的贡献，不修改原始测量。上下界可相等。`x`、`lo`、`hi` 都必须是有限数，且 `lo <= hi`。
- `ipsae_min` 和 `smooth_ipsae` 默认 `pool_chains: false`，逐链对计算两个方向。设为 true 时，先分别合并两个非空且不相交的选区，再计算两个方向。两者都先在样本内归约，再取样本均值。默认 `pae_level: residue`；`native_token` 需要逐样本 PAE 和参考帧掩码。
- `ipsae_min` 只计入 PAE 严格小于 `pae_cutoff`（默认 10 Å）的条目。每行按合格数计算 d0 和均值，无合格条目时为零。每个方向取最高行分，再取所有链对、方向的最小值。新条目进入均值时硬分数可能下降。
- `smooth_ipsae` 是独立的连续、逐元素单调的界面势，取值在 `(0, 1]`，与硬阈值指标 `ipsae_min` 不逐点等价。令 `c = pae_cutoff > 0`，每个非负 PAE 值 `x` 的分数为 `p(x) = 1 / (1 + (x/c)²)`。这里 c 是半分距离，不筛掉远端条目。每行对全部伙伴取算术均值，每个方向取最高行分。所有链对、方向的最低分和平均分各占一半。因此较弱方向权重更高，较强方向的改善也有贡献。
  对固定选区，`p′(x) = −2x / (c²(1 + (x/c)²)²) ≤ 0`。固定分母的均值、最大值、最小值和正权重求和都连续且保持单调。因此降低任一 PAE 不会降分，降低最高分行内的任一正 PAE 会提高分数。非最高分行改善后若仍未胜出，分数可不变。极值并列处不保证可微。
- 以下六个序列指标支持 `evaluator: []`，使用当前候选的 `mutated_sequence`，`included_protomers` 是逗号分隔的蛋白名。`net_charge` 是各链 Biopython ProtParam 电荷之和，各有独立末端，`ph` 范围 0 到 14。疏水集合为 `AVILMFWY`，`hydrophobic_fraction` 按总长度计算，`max_hydrophobic_patch` 不跨链拼接。`cys_count` 统计 C 总数。
- `conserved_cys_preserved` 要求所有指定的 1-based 位点均为 C，返回 1 或 0。`unpaired_cys_delta` 另需显式 `reference_sequence` 和不重复的 `pairs`，如 `reference_sequence: CAAC`、`pairs: [[1, 4]]`。每条链按 C 总数减去两倍完整参考对数，再减去参考游离数。该指标要求等长；两个指标均不证明实际成键。预检只在位置确定的序列片段中检查 Cys。关闭路径检查时不读取结构文件；变长片段之后的位点不按长度上界推算。发现至少两个未固定、未被 cyclization 锁定的 C 时提醒。此保守提示不判断几何、动态 Selector 或实际成键，不自动锁定。

### 数据生命周期和恢复

1. **请求前编计划。** 启动预检把所选 Evaluator、具名选区和所有阶段的 PAE 消费项编成带版本的请求计划，也包括不在权重里但应默认导出的分数。固定位置可先绑定；坐标依赖的 selector 在匹配样本的坐标可用时求值。跨结构/动态选区若需要同批其他坐标，可保留同批工作缓冲；若必须等以后阶段或尚未产生的输入，则该组合不能使用已释放的 PAE，不输出不完整的成功回执。
2. **预测侧完成 PAE 评分，再发布 Raw。** 预测 owner 在原生样本提取之后、样本坐标/轴与矩阵仍同时可用时，调用一次共用 Score 方法。此步骤使用与 `CoreEvaluation` 相同的请求、复合物、`SampleKey`、原始坐标、指标和轴合同，不要求将所有入口切成 `evaluate_core()`。当前[常规入口](../../run.py)无额外条件时走 `evaluate()`，有条件时只取 Core 的 `scores`；在这两条路径实际发布前接通统一方法，保留后端条件校验、选样和 RNG。不依赖 `save_all_samples` 才能取得各样本的内存坐标；禁止用最佳 CIF 补齐其他样本。串行及隔离预测 worker 同样在 Raw 前发布冻结的评分结果，隔离 CPU Score 恢复 Raw 后才启动，不承担矩阵归约。GPU owner 的设备生命周期仍遵守 [Evaluator 执行合同](08_evaluator_score_execution.md#阶段的资源与数据生命周期)；Predocker 的派生坐标不能重标原 PAE。
3. **当前无矩阵协议不留 PAE 文件；按需保留待扩展。** 现有该协议的用户输出、sidecar、预测到 Score 的交接、持久 Raw/Score 和 checkpoint 不保留整张 PAE 或等价稠密数据。仅在**预测内部**允许模型 RPC 走作用域内的内存缓冲（包括私有 tmpfs，退出该请求后清理），不将这些缓冲当作可恢复产物；已存在 [AF3 buffers](../../astrolabe/evaluators/af3_buffers.py) 不等于所有适配器都通过验收。用户已决定增加[按需保留](#score-evidence-retention-review)，具体选择范围待定，实现须避免把可选证据需求套用到现有无矩阵记录。依赖磁盘原生临时文件的旧 adapter 保持兼容，只把临时文件当该次输入而不纳入无矩阵协议。既有文件和旧回执不删除。
4. **校验计划覆盖，再恢复或导入。** Raw 绑定协议版本、请求和样本、算法/参数（包括 PAE 轴、对象、方向和 cutoff）、selector 定义及解析后的对象/依赖证据；覆盖清单逐项记录值或明确不可用的状态，不能只有分数名。恢复核对原计划和已提交、已校验的 Raw，只用冻结值，不再扫描 `full_data.json`、找最佳 CIF 或重推。预测已发出但没有完整 Raw 仍是 `unknown`，按现有围栏处理。旧 [root prediction 导入](../../astrolabe/design/configured_refinement.py)允许改变 Loss 配置和阶段表达式；新协议仍允许只改权重或复用已覆盖的评分请求，但必须在导入预检及实际发布前核对新计划：所有所需 PAE 请求有同语义、同对象和来源的覆盖，必需值可用，可选缺项有明确状态。跨协议导入到无 PAE 路径，或新增未覆盖的选区/阈值/算法，则明确拒绝，不复制旧矩阵 sidecar、不补零、不自动重推。默认项不可用不阻塞无关 Loss；必需项不可用时报告配置或结果缺失。

现有主线：[AF3 的逐样本证据](../../astrolabe/evaluators/af3_predictions.py)能输出 `full_pae` 和原生轴标签，但标签有不完整情形；[legacy 聚合](../../astrolabe/evaluators/alphafold3.py)的 pLDDT/PAE 不是同一类对象，常规最佳 CIF 与首 seed 的分数不保证来自同一样本。[当前 Score](../../astrolabe/losses/base.py)主要按配置抽取和归约；[旧 ipSAE 还能读取 AF3 sidecar](../../astrolabe/losses/confidence.py)。

#### AF3 typed Runtime 候选（Astrolabe-izo.3）

调用方通过 [`make_matrix_free_af3_operation`](../../astrolabe/design/native_confidence_prediction.py) 显式注册候选，仍用 `TypedPredictRequest`。Raw v1 限于未修饰蛋白链。在发出预测前绑定默认计划，收到 AF3 Core 的原生样本后逐份冻结整体与链级置信度、原生链对 ipTM、整体 PAE 均值及两方向的全链区块 PAE 均值和最小值。整体 PAE 使用声明轴域的全部条目，有非有限条目时记录缺失。链间 PAE 复用 `interchain_pae` 的区块归约，要求对应轴能唯一映射整条链。AF3 Core 缺少经验证的 frame mask 时，方向 iPSAE/iPAE、对级 iPSAE 和 `ipsae_min` 各自记录缺项。

Runtime 交付逐样本的轴域、方向、单位、分母、值或缺失原因，以及 AF3 Core 实际提供的样本坐标。新回执只发布这一份 Raw，不写入稠密数组或 legacy `StandardScores` 快照。`read_matrix_free_prediction` 核对 Raw、请求和计划，`required` 要求请求的每一项在该状态的所有样本上有精确覆盖和可用值。Runtime 重新进入已完成的调用时可直接读取这些冻结值，预测已发出但 Raw 未完成仍按 `unknown` 处理。

配置型 `native_refinement` 用 `search.prediction_artifact: af3_frozen_confidence`
显式选用同一份默认计划。串行与隔离 worker 都通过 AF3 Core 发布逐样本 CIF 和冻结查询。
Score 沿用 `LossEngine` 的阶段表达式。旧的 `plddt`、`ptm` 和适用的 `iptm`
保留首 seed 的归约。`frozen_af3_confidence` 按 `quantity`、`chains`、`direction`、
`reduction` 和 `cutoff` 核对覆盖，对同一复合物的所有已交付样本取等权平均，
并保留该项的发布单位。整体 PAE 均值以 Å 交付，可用以下配置计算。

```yaml
search:
  prediction_artifact: af3_frozen_confidence
loss:
  loss_terms:
    FrozenMeanPAE:
      _type: frozen_af3_confidence
      quantity: pae_mean
      reduction: mean
```

选用 `stages.default.weighted_score_expression: plddt - 0.05 * FrozenMeanPAE`
可组合旧 pLDDT 和该冻结值。隔离 `fixed_request` 根回执可导入到新运行，修改权重后复用原样本。
新评分请求超出原覆盖或必需值缺失时，导入会在开 Score worker 前拒绝。

#### 具名 Cα 接触 PAE

调用方通过 [`make_named_pae_af3_operation`](../../astrolabe/design/native_confidence_prediction.py) 和 `NamedPAEPredictRequest.contact_pae` 显式附加计划。每个 `NamedContactPAE` 指定预测状态、名称、左右 Selector、方向、归约和以 Å 为单位的 cutoff。v1 使用 `source: sample`、`identity: complex` 的 `positions()` 表达式。预测发出前冻结计划，在每个样本的原始坐标上解析选区，复用 `contact_pae` 的 Cα 距离 `< cutoff` 和有向 PAE 归约。缺原始坐标、无法验证轴映射或有链对无接触时，具名计划无法完成。

同一次 Runtime 调用发布默认 Raw 和版本化附加回执。附加回执保存计划、每个 `SampleKey` 实际选中的残基，以及各物理链对的接触数、方向摘要和归约结果。`read_named_contact_pae(required=...)` 只接受精确覆盖的计划项。恢复读取同一回执，改动已发出请求的 Selector、方向、归约或 cutoff 会触发 Runtime 的输入冲突。原有默认 Raw v1 仍由原入口恢复。

配置型 `af3_frozen_confidence` 可以直接使用 `contact_pae` Loss。将
`contact_method` 设为 `ca`，两侧使用 `source: sample`、`identity: complex`
的 `positions()` 选区。启用的 Loss alias 和适用复合物决定 Raw 中的具名计划。
Score 沿用各样本等权、原单位 Å 的归约。根导入在改变选区、方向、归约或
cutoff 后，只接受原 Raw 中已有的精确计划项。

当原生 token 能唯一映射到 PAE 行时，AF3 Core 在同一样本中发布 `reference_frame_mask`，其 token 轴与 PAE 的参考方向一致。对于原子化残基和非聚合物，Core 仅在原生 token 布局与该样本的坐标能共同确认标签时写入原子名。仍无法消解的重复标签或 query 位置跳号会使掩码缺失。`Astrolabe-izo.53` 的 GPU 样本含 36 个唯一 token 标签与 35 个有效参考帧，镁离子所在行标为无效。标准蛋白加镁的早期两样本 CPU 回放证据在 `/tmp/astrolabe-audit-af3-frame.TA0FJm1S/replay.log`。

具名计划在默认 Core 入口使用 `save_all_samples` 取得原始样本坐标，该入口生成的 `*_confidences.json` 含完整 PAE。显式调用 [`make_archive_free_named_pae_af3_operation`](../../astrolabe/design/native_archive_free_prediction.py) 时，每份样本的原始坐标作为 Runtime 产物交付，临时坐标目录在预测结束后清理。f102 CPU 回放在 `save_all_samples=False` 交付两份 CIF 及具名冻结值，原生调用累计一次。冷进程读取原回执，改 cutoff、Selector、名称或双向归约均拒绝。回放证据 `/tmp/astrolabe-audit-af3-named-archive-main.i9e4gy0R`。

[`make_frozen_named_af3_score_operation`](../../astrolabe/design/native_confidence_score.py) 读取具名计划及同批默认置信度的精确覆盖。每项先对指定状态的样本取等权均值，再按原单位加权。两份样本的接触 PAE 为 4.0 和 4.5 Å，均值 4.25 Å。对同一份 Raw，整体 pLDDT 为 0.75714286，pLDDT 和接触 PAE 分别按权重 `(1, −0.1)` 和 `(2, −0.05)` 组合，得到两个目标值 0.33214286、1.30178571。冷启动读取均值和两个组合 Score，预测调用仍累计一次。改动计划的 cutoff、Selector、方向、归约或名称时，Score 拒绝消费。证据 `/tmp/astrolabe-audit-af3-named-score-main.FphqTjU5/cold.log`。

#### 全蛋白链的 IPSAE2

[`make_archive_free_protein_ipsae2_af3_operation`](../../astrolabe/design/native_ipsae2_prediction.py) 是显式版本。它在无归档预测中为每份样本附加所有未修饰蛋白链对的双向冻结结果，使用原生参考帧掩码和 10 Å cutoff，不按空间接触过滤已纳入的链对。附加回执记录最佳帧、iPAE、计分残基数、`d0` 和链对最大、最小摘要。有效参考帧但无合格残基时，方向分数为零、iPAE 缺失。任一方向无参考帧时，对级最小值缺失。证据经 `read_protein_ipsae2` 回读，原 Raw v1 的 iPSAE/iPAE 覆盖仍记录缺项。

配置型 `af3_frozen_confidence` 会冻结每份样本中所有未修饰蛋白链对的 IPSAE2。
用 `frozen_af3_confidence` 请求
`quantity: ipsae`、物理链 `chains: [A, B]` 和 `cutoff: 10`，可读取该链对的
IPSAE2 冻结值。`direction: reference_to_scored` 按 `chains` 顺序选择方向，
同一方向也可用 `quantity: ipae`。`quantity: ipsae_min` 配合 `reduction: min`
要求两个方向均有定义。需要的值缺失时由 Score 报出样本身份。

f102 的两样本 CPU 回放直接对照固定 IPSAE2 0.1.13 的方向归约。样本 0 同分取 A1，10 Å 的单个残基计分，反向保留有效零。样本 1 计入 60 个 B 链残基，`d0` 约 2.61 Å，反向无参考帧，`ipsae_min` 缺失。两份样本附件分别交付原始 CIF，冷启动读取原回执时没有新增预测。证据 `/tmp/astrolabe-audit-af3-ipsae2.GBa8RBr4`。

#### 标准蛋白具名区间的 IPSAE2

在 `search.prediction_artifact: af3_frozen_confidence` 下，为所需复合物显式配置区域 Loss。区间按该次 folding input 的物理链和 1-based 闭区间选择完整标准蛋白残基。两个区间可位于同一条链上，允许相邻，要求互斥。同一复合物内的区间名对应唯一的区间。

```yaml
loss:
  loss_terms:
    PatchIPSAE:
      _type: frozen_af3_region_ipsae2
      quantity: ipsae
      left: {name: Patch1, chain: A, start: 1, end: 10}
      right: {name: Patch2, chain: A, start: 11, end: 20}
      direction: left_to_right
      cutoff: 10
```

`cutoff` 默认 10 Å，含边界。`ipsae` 可选 `left_to_right` 或 `right_to_left`，省略方向时取每份样本定义方向的最大值。`ipsae_min` 取每份样本两方向的最小值，要求两方向均有定义。`ipae` 要求指定方向，读取胜出帧在阈值内的平均 PAE，单位为 Å。Score 对所求值做样本等权平均。胜出帧有零个计分残基时方向 IPSAE 为 0，iPAE 缺失。参考侧没有有效帧时该方向缺失。

Raw 按 Loss 名和 `SampleKey` 保存两方向、参考帧、计分残基数和 `d0`，区间分别在原生 PAE 的行、列轴上核对。冻结时使用同一样本的原生参考帧掩码，Raw 只交付区间内的有效帧标签和归约证据。旧 Raw 或修改 Loss 名、区间、cutoff、方向或请求量的冷读要求精确覆盖。该入口限于未修饰的标准蛋白残基。

#### 混合化学的显式方向 IPSAE2

`search.prediction_artifact: af3_frozen_confidence` 下可显式配置 `frozen_af3_mixed_ipsae2`。每侧列出物理链，聚合物可加 1-based 闭区间。PTM 必须以完整残基选择。非聚合物使用完整的单 CCD 物理链，原生 token/原子标签必须逐项对应同一样本的原子。每个列表只在当前查询中定义。两侧及各成员的选择必须互斥。

```yaml
loss:
  loss_terms:
    RNAtoSEP_NAG:
      _type: frozen_af3_mixed_ipsae2
      quantity: ipsae
      left: [{chain: E}]
      right: [{chain: A, start: 2, end: 2}, {chain: D}]
      direction: left_to_right
      cutoff: 10
```

`direction` 必填，接受 `left_to_right`、`right_to_left`。`quantity` 接受 `ipsae` 或 `ipae`，后者读取同一胜出帧的 iPAE（Å）。有聚合物的计分侧对全侧应用含边界的 cutoff，默认 10 Å。仅含配体或离子时要求全侧 PAE 有限，计分不使用 cutoff。聚合物先对每个残基内通过阈值的 token 平均核值和 PAE，再对合格残基及合格非聚合物 token 等权平均。存在计分蛋白时 `d0` 根据合格蛋白残基数计算，下限为 2 Å，其余情况固定 2 Å。原生帧掩码缺失或参考侧无有效帧时方向缺失。有有效帧而分母为零时 IPSAE 为 0，iPAE 缺失。可识别的单原子 CCD 离子可在计分侧贡献一个 token，没有参考帧，两侧均仅含离子时拒绝。

显式混合项在同一次 AF3 请求中冻结。Raw 保存原生 token/原子轴、有效参考帧标签、胜出帧和计分证据。Score 使用各样本等权平均，冷读核对 Loss 名、两侧选区、方向、请求量和 cutoff。混合化学状态需要至少一个显式混合项，其 PAE 覆盖来自这些查询。标准蛋白状态沿用原默认计划。此处的非聚合物限于完整单 CCD 链。

#### 具名混合对象对与组摘要

同一冻结配置支持另一个显式 Loss `frozen_af3_mixed_ipsae2_summary`。每项声明一个对象对。每侧是带 `name` 的物理链、完整聚合物区间，或由至少两个这种物理选区组成的具名 `members` 组。组在查询中直接声明，计分使用成员的 token 并集。组内与两侧的成员必须互斥。对象名在同一复合物的摘要计划内绑定到同一定义。完整分子单位与原生标签的校验沿用显式方向查询。

```yaml
loss:
  loss_terms:
    SEPtoRNAGroup:
      _type: frozen_af3_mixed_ipsae2_summary
      quantity: ipsae
      left: {name: SEP, chain: A, start: 2, end: 2}
      right:
        name: RNAGroup
        members: [{chain: E, start: 1, end: 2}, {chain: E, start: 3, end: 4}]
      cutoff: 10
```

`ipsae` 对普通同类对象或含组的对取有效方向的最大值。普通混型对按 `prot > nuc > lig > ion` 固定较高侧作参考，该方向缺失时摘要缺失。`ipsae_min` 要求两向都定义后取较小值。最大和最小在方向分数相等时选 `left_to_right`。`ipae` 必须填写 `direction`，读取该方向胜出帧的 iPAE（Å）。Score 在每份样本选值后等权平均，所求值缺失时报出样本及方向。

摘要 Raw 在独立的版本记录中保存两方向的帧和计分证据。冷读校验对象及组定义、Loss 名、请求量、方向和 cutoff。旧显式方向和标准蛋白区间 Raw 继续覆盖原查询。摘要入口覆盖一项显式对象对，组内使用物理选区成员。

需要与 GPCR 历史面板比较时，可为一个完整蛋白链和一个完整 CCD 配体链显式选择两个兼容量。`legacy_native_token_ipsae_min` 在两方向只筛参考帧，不筛掉对方缺帧 token，用 PAE 严格小于 cutoff 的各行 token 数计算旧版 d0，取两方向最大行分的较小值。`legacy_ligand_contact_ipae_min` 不用胜出帧。它在原始 CIF 上识别距配体重原子 5 Å 内的蛋白残基，将配体 token 分方向聚合，再取每对较小的 PAE 并对所接触残基求均值。无有效接触时报缺失，不补零。两个兼容量均不改变已有 IPSAE2 量的定义或默认值。

<a id="selector-metrics"></a>
## 2. 迁移：共享 Selector 与指标方法

**统一的单位是算法，不是任务名。** 指标定义声明所需输入、几个选区、单位、方法/后端、可用归约和缺失行为。复用现有 registry 和 [Selector](09_selector.md)：先查指定评估器/结构引用，再按 `complex/chain/segment` 合同解析位置，再投影到该样本的残基/原子/token 轴，最后由指标计算。多个输入分别解析 `query`、`reference` 或 `left`、`right`；显式区别逐样本局部选区与冻结参考选区。前者默认配同一样本，后者必须声明参考及可核对的跨对象映射。等长、相同序列或同名链都不是对应关系。

### L3 物理坐标选区

结构指标的 `source: evaluation` 读取当前评价交付的坐标。`identity: complex` 选择坐标中的物理链，`chain` 和 `segment` 经过设计映射。选区在原结构中解析，空选区和无法对应的已选位置会报错。保留旧字段的配置继续使用原来的范围和归约。

- 回转半径和 DSSP 比例使用 `selector`。DSSP 先对完整的链进行二级结构分类，再按选区统计。最长连续段遇到选区间隔会断开。
- `binder_target_min_dist` 和 Rosetta 分子接触面接受 `left`、`right`。界面骨架 RMSD 的 `selector` 从原参考界面截取两侧拟合位置。Rosetta `short_range_interface_pair_energy` 仍声明 `binder_chains`、`target_chains`，可用 `left`、`right` 限定全复合物 EnergyGraph 中求和的跨组残基对。
- `ligand_pocket_occupancy` 的 `pocket_selector` 指定建盒的蛋白位置。动态界面盒和 Cβ alpha shape 的 `selector` 与按接触距离求出的界面相交，配体原子分母和 alpha shape 半径规则保持原值。
- 环形与点群评分的 `selector` 在装配各链上选择对应位置。化学闭合只汇总两个端点均落入 `selector` 的已配置键，并使用原闭合距离、阈值及归约。

原生 Pose 的读出以物理链、作者残基号、插入码和组分名定位残基。配体原子另按坐标原子名定位。RFD4 原生读入使用 mmCIF `label_asym_id` 时，先从同一份坐标将选中的作者链和残基映射到标签链。SASA 在完整结合态和原方法的分离态分别计算，再读取选区。原生氢键计数按两侧端点选取。RFD4 极性满足度在选中界面原子上取分母，完整复合物内原有的氢键仍可满足选中的原子。结合诱导 BUNS 沿用两条配分和原分离向量，配体局部 BUNS 沿用原邻域，ROI 仅限制原生过滤器的读出。

接触分子表面使用 Rosetta 原生两侧残基集合定义表面，保留其方向、距离权重、半径和原归一化。使用完整分子表面的形状互补、InterfaceAnalyzer 的分离重打包、以完整肽链定义端点的 plug 指标接受整链选择。对这些入口传入残基或原子 ROI 会在配置预检报错。`peptide_pore_occlusion`、`peptide_pore_occlusion_score` 和 `peptide_plug_score` 还接受 `selector`，只改变参与遮挡的肽链残基。孔道截面和 scaffoldability 仍取自完整目标链和肽链。HOLE 扫描保留整份孔道坐标和配置中的链配准。参考口袋盒、Cβ alpha shape 及 CA90 仍分别构形，蛋白选区改变建盒或构形的点，配体重原子分母保持原定义。

AnAnaS 接收同一对应列的全原子坐标，继续调用命名 C/D 群的原生程序。显式 Selector 将选中的 PDB 或 mmCIF 坐标按原生 PDB 字段交给 AnAnaS，保留链标签和残基顺序，坐标使用 PDB 的 0.001 Å 精度。无法用原生 PDB 字段表达的链、残基或坐标会报错。未提供 Selector 时沿用旧的文件传参与缺失值。点群与 D 群配对沿用原链顺序及接触归约。tandem 和伪环在原重复段对应上筛选相同的列。每条曲线的 raw 和 norm 共用原始计算，原来的单位、边界、布尔阈值和配置名均可继续使用。

```yaml
loss:
  loss_terms:
    proximal_surface:
      _type: contact_molecular_surface
      left: {source: evaluation, identity: complex, expression: 'positions("12-28", chain="A")'}
      right: {source: evaluation, identity: complex, expression: 'positions("8-24", chain="B")'}
```

<a id="sample-confidence-loss"></a>
### L1 已接通：逐样本置信度裁剪

在 `loss.loss_terms` 的选区里声明 `source: sample`。它只绑定坐标与分数轴的来源，不改变 Selector 几何或 `identity`。例如：

```yaml
loss:
  loss_terms:
    region_plddt:
      _type: plddt
      selector: {source: sample, identity: complex, expression: 'positions("1-10", chain="A")'}
    directed_pae:
      _type: pae
      left: {source: sample, identity: complex, expression: 'positions("1-10", chain="A")'}
      right: {source: sample, identity: complex, expression: 'positions("3-6", chain="B")'}
```

PAE/PDE 的 `left` 取原生矩阵第 0 轴（行），`right` 取第 1 轴（列）；两侧必须都声明 `source: sample`，且在**同一请求的同一个样本**内选区和裁剪。不转置、不补反方向、不排除对角线。也可以改用一个 `selector` 分别投影到两条轴，不能混用两种写法。每样本在选中元素上均值，再对该复合物的全部已发布样本等权平均；不同样本选区大小不改变样本权重。pLDDT 按声明单位转成比例，PAE/PDE 在跨样本均值后仍除以原有 `normalize_factor`（默认 20）。

每个 Selector 只看到当前 `SampleKey` 的原始坐标、该次发出的序列和所属复合物；不会用另一个复合物、最优结构或后处理结构。要求选中聚合物位置与坐标标签及每条轴一一对应；空选区、缺样本坐标、缺轴、无法唯一映射或选中非有限值均拒绝，不跳过坏样本。不解释多 token 残基的权重。后端只发布代表结构或未发布原生矩阵时，不能用摘要补齐。

无选区仍读取旧聚合。单个 `selector` 可写 `source: evaluation`，效果与不声明来源的旧 spec 一致：从当前评估的 `complex_paths` 解析一次，再按已验证的旧 `residue_order` 裁剪，成对指标两轴共用该选区。这不保证该坐标属于每个分数样本，也不指定外部固定参考。AF3 的逐样本 PAE/PDE 读 `full_pae/full_pde`，不是旧 `pae_xchain` 或 PDE 标量；不混用分数或旧阈值。

旧 Loss 项的 `selector_mode: sample` 仍可读：只为未声明来源的 Selector 补上 `source: sample`，与显式 `source: evaluation` 冲突时报错。预演输出和保存配置把可解析的旧项改写成 Selector 来源；如果其他保留字段仍可能插值引用旧键，就保留旧键以免重放改变值。旧文件不改写。重放仍需可核对的原生样本证据，配置不能代替坐标或分数。详见 [Evaluator 交接](09_selector.md#selector-loss-evidence)。

<a id="sample-ligand-atom-ids"></a>
#### 显式配体原子 identity

在 `source: sample` 的普通 Selector spec 中使用 `ligand_atoms(ids="anchor", chain="B")`。每个参与评分的样本都须提供从坐标局部原子 `Site` 到用户声明的 canonical ID 的映射；例如 `anchor` 在两样本中可以分别是 `O1` 和 `OX`。通过公开 Python 入口将映射附加到 `evaluator.evaluate_for_sample_loss(request)` 的结果，或附加到用 `bind_sample_loss_evidence` 绑定的原生归档：

```python
from astrolabe.evaluators.evidence import SampleLigandAtomIds, attach_sample_ligand_atom_ids
from astrolabe.selectors.selection import AtomName, Site

# sample 是 scores.sample_loss_evidence["AB"].prediction 中已核对的样本。
mapping = SampleLigandAtomIds(
    request_id=request_id, state="AB", sample=sample.key, structure=sample.structure,
    atom_ids={Site("AB", "B", AtomName(7, "", "LIG", "OX")): "anchor"},
)
attach_sample_ligand_atom_ids(scores, [mapping, *other_sample_mappings])
weighted, terms = loss_engine.compute_loss(scores, runtime_config)
```

映射只对该请求、复合物、`SampleKey` 和原始坐标文件有效。当前不从轨迹 YAML、路径名字或 seed 自动加载、复制映射。缺少所请求的 canonical ID（即使同个表达式还选中聚合物）、选中的局部原子没有显式映射、原子缺失或多义、同一配体链上同一 ID 对应多个原子，都报错。旧 Selector 不启用此强制约束。

配体 pLDDT 用已标注的原生原子 pLDDT（或已标注原子的 native pLDDT token），不与聚合物残基 pLDDT 混成一个选区均值。PAE/PDE 的每个配体侧要求 `atom` 轴或有具体原子名的 `token` 轴；`(chain_id, residue_index, atom_name)` 必须唯一指向当前样本局部坐标中的原子。canonical ID 不是 token 索引；仅有链和残基号的 AF3 配体 token 仍不能用于该裁剪。不推断对称等价、化学对应或聚合物原子权重。

<a id="tmscore-selectors"></a>
### L3 已接通：对 USalign 的两份坐标分别选区

[`tmscore`](../../astrolabe/losses/structure.py) 从当前评分视图的 `complex_paths` 读取 query，对每份明示模板独立运行同一个 `reference_selector`。用 `template_files` 或 `template_file_alias`（`named_files`）之一，不能为空。两侧的 Selector 可独立指定；没有 Selector 的一侧仍用旧 `query_chain` / `reference_chain` 或整个文件。不能在同一侧同时指定旧链参数和 Selector。

```yaml
loss:
  loss_terms:
    reference_tm:
      _type: tmscore
      _for: [AB]
      template_file_alias: initial
      query_selector:
        identity: complex
        expression: positions("2-12", chain="B")
      reference_selector:
        identity: complex
        expression: positions("2-16", chain="Target")
```

两侧都复用全局 Selector 语法，但每份文件独立建立坐标 context；`chain=` 是物理作者链 ID，`positions()` 是该链坐标聚合物序列的 1-based 位置，不是 PDB 作者编号。query 的 `complex=` 是当前复合物名，固定模板是 `reference`；没有跨文件设计链或 segment 映射，不能从同名链、相同序列或长度推断对应。评估坐标侧允许省略 `source` 或写 `source: evaluation`，固定模板侧省略 `source`；两者都不支持 `source: sample`。每个文件都必须能解析显式叶参数中的 `chain`、`complex`、`protomer`，即使表达式的并集还有其他位点。空选区、配体原子、含歧义作者残基标签或实际 USalign 归一化长度不等于裁剪残基数均拒绝，不跳过坏模板。

两入口即使选后只有一条链也固定 `-mm 1`，保持原有自由对齐。每次模板对齐用 Structure_2（reference）长度归一化，再按模板等权平均，按各 query 复合物出值。旧 `binder_pair_tmscore` 继续接受 `binder_chain`；不用它时，`oligo_a` / `oligo_b` 是既有 query / reference 坐标，且必须一起给出 `query_selector` 和 `reference_selector`。从**同一次、同顺序**的对齐取两个分母的分数后等权平均，再把同一值映射到全部输出复合物。旧 `binder_chain` 写法仍保留缺少指定复合物路径时返回零的行为；新 Selector 写法拒绝。见 [旧 YAML、新选区和拒绝行为的原生 CPU 回放](../../verification/selector/tmscore-replay.md)。

任意跨模块结构引用、派生结构选择、显式对齐约束和独立对齐/测量选区不在这次迁移内。不能仅因 [ODesign 实现](../../astrolabe/losses/design_screening.py)也叫 TM-score 就换成 USalign；先核对归一化、对应和数值。pTM 不并入。

| 源码中的分散入口 | 统一方向与不能混算的内容 |
| --- | --- |
| [结构形状、参考和二级结构](../../astrolabe/losses/structure.py)，[界面 motif](../../astrolabe/losses/interface_motif.py) | Rg 的全原子/CA 是 atom 选择；RMSD 共享对齐及残基对应，界面、motif、binder/target 只是不同选择。二级结构统一分类后取比例或最长连续段，保留分类算法和序列断点；`min_dssp_fractions` 的门槛归 Loss，不能令几何后端改分类。 |
| [绑定位点距离](../../astrolabe/losses/binding_site.py) | 用通用两选区距离加 atom mode/归约；允许位点、动态目标、framework 和 binder/target 是选择或补集，不是四种距离算法。动态位点的版本进入评分计划的绑定和缓存，不以同结构路径复用旧位点。 |
| [界面、配体占位和能量](../../astrolabe/losses/interaction.py)、[界面 holes](../../astrolabe/losses/interface_holes.py)、[单通道](../../astrolabe/losses/channel_hole.py)、[孔道占位](../../astrolabe/losses/peptide_plug.py) | 共用接触对、最近距离、SASA 及可复用结构准备；按指标选择数量/比例、是否排除本链或共价邻居。占位用明确的被测对象、参考坐标和体积定义；box、alpha shape、孔道截面不是同一个体积。形状互补、分子接触面积、接触计数、ΔSASA、氢键/埋藏未满足和能量各自保留可测量量；未加权 residue-pair term 不冒充解离/重排 ΔG。坐标/原子组改变则失效。 |
| [环形装配的几何](../../astrolabe/losses/cyclic.py) | 环上对象、链顺序或角度排序、端点排除及中心定义通过选择和方法声明；一次求中心、平面、半径和邻边，再输出其 CV、RMS 偏离及与目标半径差。组合权重放在表达式，不注册每一种组合的类。 |
| [环化键闭合](../../astrolabe/losses/cyclic_closure.py) | 用配置中的确切键及原子端点，一次计算每键长度与目标偏差。最大超长、最大绝对误差分别归约；配置中的全部键和有效编码范围不能互换。闭合布尔、Gaussian 及线性 quality 从数值与门槛获得。键端点缺失、无配置键、真实超限必须可区分；不把环形装配几何当共价闭合。 |
| [重复单元与对称](../../astrolabe/losses/repeat_symmetry.py) | 重复单元与对应残基通过 Selector 和显式映射指定；共享对齐变换、点群映射及成对接触内核，分别输出 RMSD、旋转、轴向位移、边距离和接触数。raw/norm 复用同一数值，变换归 Loss；相对装配半径的比值仍记录分母。伪环变换闭合、点群拟合和化学闭合不是同一问题。 |
| [外部方法和筛选入口](../../astrolabe/losses/design_screening.py)、[RFD4 feedback](../../astrolabe/losses/rfd4_feedback.py) | `plddt_mean` / `plddt_mean_norm`、重复的 RMSD/接触/界面项优先核对后合并。没有通用项但确有不同测量的指标，按物理量登记（如原子平均 B-factor、二级结构占比），去掉 BindCraft、HalluDesign、PXDesign、ODesign、RFD4 等方法品牌作为公共指标名；可保留可核对的后端和版本来源。原子平均 B-factor、残基平均 pLDDT、百分数和比例不可直接互换。只在算法、参数、对象、单位和归约都等价时去重。 |
| [序列](../../astrolabe/losses/sequence.py)、[RNA 二级结构](../../astrolabe/losses/rna_secondary.py)、[pH 端点](../../astrolabe/losses/ph_binding_endpoint.py)与其他原生观测 | 序列/二级结构有各自证据，不塞进坐标 metric。原生分数、对照状态差等优先由发布该数据的 Evaluator 或对应 provider 声明与交付，Loss 绑定状态和变换；不能把 pH 差值、一般界面能、外部反馈当同一个量。 |

<a id="ipae-l0"></a>
**iPAE 迁移按有效 `_type`、参数和基线实际注册项，不按分项别名。** [v1.3 refine](../../config/benchmark_binder_v1_3_refine.yaml)、[surface-only refine](../../config/benchmark_binder_v1_3_refine_surface_only.yaml) 和 [omni refine](../../config/benchmark_binder_omni_optimize_refine.yaml) 的 `ipae_min` 分项实际用 `_type: pae_min`（`chain_a: A`、`chain_b: B`），YAML 不变。`pae_min` 优先等权平均 evaluator 的 `chain_pair_pae_min` 矩阵，再取两方向中较小值；若无适用摘要，则使用残基级 PAE。不能因为分项同名就改成接触或全区块算法。

| 当前 Loss `_type` | 计算与配置 |
| --- | --- |
| [`ipae_min`](../../astrolabe/losses/interaction.py) | 保留正常导入时的旧接触版。只取跨链坐标接触，对每个接触取 `min(PAE[i,j], PAE[j,i])`，再平均。默认 `contact_method: sc`、`sc_cutoff: 5.0` Å、`ca_cutoff: 8.0` Å，两个链选择可省略。无链选择时，每个样本汇总全部接触再跨样本平均；显式选多对链时，每对先独立跨样本平均，再对链对等权平均，任一要求的链对无有效样本则返回 NaN。残基级 PAE 缺失时仍可读旧 AF3 confidence sidecar。 |
| [`interchain_pae_block_min`](../../astrolabe/losses/design_screening.py) | 原来被覆盖的全区块版。要求两个物理链 ID `chain_a`、`chain_b`，不使用接触选择或 cutoff。每个样本取 AB、BA 两个 PAE 子矩阵的全局最小值（含非接触），再等权平均样本。仍只读已交付的全量 PAE；没有可用矩阵或任一链为空时保留旧值 0，不回退到 AF3 sidecar。 |

在 `aa91b35` 的完整环境里，`design_screening` 先注册、`interaction` 后覆盖；只反转 Loss 模块发现顺序即得到区块版。实际发现 194 次注册、193 个名称，只有 `ipae_min` 重复。现在 [LossRegistry](../../astrolabe/losses/utils.py) 拒绝同名注册，错误报告两处实现；缺少接触版依赖时也不会把区块版当作回退。只有旧运行证据确认用了区块定义时才把旧配置显式指定为 `interchain_pae_block_min`；不能只根据裸名称为来源不明的旧结果选择方法。

**L0 CPU 回放（f102，既有 a13 SIF、CPU-only）。** `astrolabe run --dry-run` 生成有效 YAML，真实 `LossEngine` 用它计算分项、目标和 gate。合成 ABC 坐标每链两个 CA，依次置于 x = 0、4、−3、−18、6、7 Å；两个不对称 PAE 样本均使用 A1/A2/B1/B2/C1/C2 的轴。默认 SC 的 AB 只有 A1–B1 一个接触（双向 PAE 为 12/2、14/4 Å）；AC 有 A2–C1、A2–C2 两个接触（双向最小值分别为 8/6、10/8 Å）；BC 无接触。AB 的最低 PAE 在非接触 A1–B2，分别为反向 0.5 Å、正向 0.75 Å。

- 同一份 A/B 旧配置在基线正常/反向导入时得到了接触 3.0/区块 0.625 Å；目标 `1 - 0.1*x` 为 0.7/0.9375，`x > 2` 为通过/拒绝。修复后导入顺序不再改变旧配置；显式区块版仍得 0.625 Å。
- 基线和修复后，默认全接触为 6.333333 Å（每样本合并 3 个接触）；A 对 `others` 为 5.5 Å（AB/AC 各半权重）；改用 CA 8 Å 为 6.25 Å。将 C 移走后，显式 A 对 `others` 仍为 NaN。独立提供的 AB 链对摘要两方向在两样本分别为 7/2、1/14 Å，故别名 `ipae_min` 的有效 `pae_min` 为 4.0 Å，默认 `scaled_pae_min` 为 0.6。上述五项（缺失链对对照除外）按权重 0.10/0.20/0.30/0.40/0.50 组合，第四项先作 `max(0, 1 - pae_min/10)`，目标均为 4.148333，gate 均通过。
- 并列显式计算接触、区块及 `pae_min`，两样本加摘要时三项为 3.0/0.625/4.0 Å；仅保留第一样本的合成 AF3 sidecar 时为 2.0/0.0/0.5 Å。按权重 0.25/0.50/0.75，目标为 4.0625/0.875，`pae_min > contact > block` 为通过/拒绝。CLI 和 LossEngine 均拒绝区块缺链、对区块传接触 cutoff、或对旧接触版传未定义的 `reduction`。

<a id="selector-pair-pae"></a>
### 双侧 Selector 的接触 PAE 与全区块 PAE

在 `loss.loss_terms` 显式配置 `contact_pae` 或 `interchain_pae` 后，LossEngine 用[当前请求的逐样本证据](09_selector.md#selector-loss-evidence)解析 `left` 和 `right`。两侧都必填 `source: sample`，各自在同一样本的原始坐标上选择聚合物残基，展开后须落在互不重叠的物理链组。每个请求方向分别对照其原生行轴、列轴，矩阵可为不等长轴。`left_to_right` 取左侧行、右侧列，`right_to_left` 取右侧行、左侧列，`both` 要求两方向都能映射。`reduction` 显式选 `mean` 或 `min`，最后对每个复合物的已发布样本等权平均，返回 Å。

```yaml
loss:
  loss_terms:
    ab_contact:
      _type: contact_pae
      _for: AB
      left: {source: sample, identity: complex, expression: 'positions("1-3", chain="A")'}
      right: {source: sample, identity: complex, expression: 'positions(1, chain="B")'}
      direction: both
      direction_reduction: min
      reduction: mean
    ab_block:
      _type: interchain_pae
      _for: AB
      left: {source: sample, identity: complex, expression: 'positions("1-3", chain="A")'}
      right: {source: sample, identity: complex, expression: 'positions(1, chain="B")'}
      direction: both
      reduction: min
```

- `contact_pae` 在每个样本的蛋白质选区之间逐物理链对找接触。默认 `contact_method: sc`，用旧接触核的标准重原子范围和 `≤ 5 Å`。`contact_method: ca` 用 Cα 距离 `< 8 Å`。`cutoff` 可以指定该方法使用的 Å 门槛。`direction: both` 必须声明 `direction_reduction: mean|min|max`，先合并同一接触的两个方向，再在该链对的接触上做 `reduction`，最后等权平均链对。`mean/mean`、`min/mean`、`min/min`、`max/mean`（依次为方向和接触归约）对应显式链对的旧 `ipae`、`ipae_min`、`ipae_minimal`、`ipae_max`。旧版未指定链时按所有接触汇总，原 YAML 继续使用该口径。
- `interchain_pae` 对所请求方向的所有单元归约，包括非接触位置。`both + mean` 平均两个区块的全部单元，对应旧 `ipae_mean`。`both + min` 取两个区块的全局最小值，对应旧 `interchain_pae_block_min`。这两个对应关系要求选区与旧链范围相同且样本及轴相符。
- 缺失原始坐标、物理链、请求方向的轴映射或有效选区都会使分项失败。接触 PAE 还要求每个请求链对在每个样本中有接触。两个新入口只消费已绑定的原生 PAE，错误包含 Loss alias、复合物、请求与样本身份（若已取得）。`sample_pae` 日志记录请求、样本、seed、物理链组、方向、归约、各方向的数值及单元数或接触数。缺失策略和样本坐标来源与旧入口有差别，迁移时需核对实际数据。

这些是 Loss 在样本证据可用时计算的显式分项。预测侧发布默认指标、持久 Raw 覆盖与恢复由 [§1 的交付合同](#default-confidence) 和 `Astrolabe-izo.3` 跟踪。该合同中的方向 `ipae` 使用 IPSAE2 最佳 frame。

## 3. 迁移：将执行状态和原生观测交还生产者

- **删除新协议的 `autodock_penalty` 指标。** [现在](../../astrolabe/losses/predocker.py)它读取 step/oligomer JSON，甚至会把 JSON 读取错误当惩罚分。[AutoDock 软失败](../../astrolabe/structure_processors/autodock.py)可返回输入的副本或硬链接；能读路径不等于有对接成果。Predocker/运行器的交付回执必须在下游接收坐标前核对状态和来源：只有成功派生或明确配置的回退可以作为可消费结构。失败副本只作诊断；无有效回退、回执损坏或状态未知不交付为成功。是否终止这一提案或跳过可选步骤，由工作流声明；不在 Loss 填一个分数。仓库[现有配置](../../config/benchmark_ligand_v1_pocket_redesign.yaml)确实引用该项；须先验证相应失败分支的准入，再迁移表达式，不能只删一项。
- Vina 显式交付协议 v2 在发布回执时绑定所选坐标的内容，并在交回 Mutator 前核对。同一路径的成功坐标被非空原输入覆盖时，受控 CPU 回放拒绝提案，序列 runner 调用为零，最后接受者仍为 step 0。证据 `/tmp/astrolabe-audit-predocker-coordinate.ERdwhucU`。

<a id="rosetta-scalar-reference"></a>
**Rosetta 观测通过通用限定引用进入 Loss。** `rosetta_crystal_metric` 优先读取唯一的 dispatch 汇总；直接调用使用同一次 scoped 发布，旧记录没有发布时才读 `rosetta_metrics`，两者冲突时拒绝。新表达式使用一个具体复合物、配置中的 Evaluator alias 和下表中的取值范围。每个值在附加 dispatch 记录时绑定本次评估。Loss 读取发布单位下的数值，单位与分母保留在 dispatch 记录中。[引用合同](module_handoffs.md#references)

| 要读取的 Rosetta 观测 | Loss 表达式和口径 |
| --- | --- |
| 一次候选 replicate | `AB.Rx.interaction_energy(reference_state="minus2", replicate=0)`。replicate 从 0 起，发布记录带实际 seed。`total_score`、`interaction_energy` 使用 REU 且不按原子数归一化。RMSD 用 Å，记录实际参与计算的 Cα 对或配体重原子对数量。`ligand_heavy_atoms` 是计数。 |
| 一个 reference state 的代表构象 | `AB.Rx.interface_dg(reference_state="minus2", reduction="selected")`。按候选 interaction energy 升序取索引 `n // 2`，偶数样本取中间两项中的后一项。选中的 replicate 也可按其编号读取。界面指标只对该构象发布，带各自的 REU、Å²、计数或无量纲单位。 |
| 一个 reference state 的候选统计 | `AB.Rx.interaction_energy(reference_state="minus2", reduction="median")` 或 `reduction="std"`。分别取该状态全部候选 replicate 的中位数、总体标准差（分母为候选 replicate 数）。 |
| 一个 reference state 的配对统计 | `AB.Rx.paired_interaction_dde(reference_state="minus2")` 或 `AB.Rx.paired_total_de(reference_state="minus2")`。分别用候选和原参考的中位数相减，单位 REU，分别记录两组 replicate 数。 |
| 全复合物跨状态统计 | `AB.Rx.robust_interaction_dde` 等原包装支持的 12 个数值键均可直接限定引用。保留原定义的状态最差值方向（各键对应的 min 或 max）和参与的 reference states。可把旧 `loss.loss_terms` 分项改为同名 `loss.expression_terms` 分项，值写为 `AB.Rx.<metric>`，`<metric>` 沿用旧分项的 `metric`。外层权重和目标式可原样保留。 |

限定符必须是字面量。Rosetta 预检核对指标、reference state、replicate 范围和可用归约。未发布的归约、缺失观测和带残基轴的 `per_residue_interface_dg` 均无法作为标量输入。旧回执中兼容包装和旧限定标量仍按原字段读取，新增 Rosetta 引用需要该次调用实际发布的观测。按 `_for` 过滤时只保留对应对象的发布；旧记录如果没有保留该对象的汇总，则不能恢复。

f102 CPU 合成回放使用两份 alias，每份两种状态，每个状态各有四次候选和四次参考 replicate。`First` 的 `neutral` 中位数为 −8 REU，代表构象的同一指标为 −6 REU。两个 alias 的全部 12 项跨状态统计与 `8abe4dd` 对照一致。回放还覆盖缺失及歧义拒绝和 score envelope 回读，PyRosetta 数值由合成观测替代。

<a id="loss-implementation"></a>
## 4. 按可交接结果逐步开发

所有步骤保留可独立核对的输入、源码基线、实际算法和样本数。下表是完整验收要求；已通过的实时逐样本切片单列在[实施台账](../architecture_convergence.md#loss-development-status)。先用实际 CPU 入口和已有/合成预测证据，原生后端覆盖另记；不以 YAML 预演替代数值验证。

| 顺序与 owner | 开发工作 | 交接验收 |
| --- | --- | --- |
| **L0 · Loss/config：锁定旧口径** | 列出现有注册项、有效配置调用、默认参数、sample 和单位；特别记录两个 `ipae_min` 的实际覆盖、旧 AF3 回退、旧归一化、活动 YAML。新增注册不允许重名；兼容层集中解释旧名。 | 同一输入通过当前 LossEngine 录下实际分项、加权分与 gate；以不对称 PAE、接触掩码、三链和不同样本区分重名口径，不能只对照两个旧函数名称。 |
| **L1 · Core/Evaluator + Selector：接样本与选区** | 复用 `CoreEvaluation` / `Metric` / `SampleKey` 的证据合同；补齐物理链、token、原子及 frame 的可验证映射，冻结默认和显式 PAE 请求；适配器不复制 metric 公式。 | 常规入口和带条件入口均能交接证据；多 seed AF3 在 `save_all_samples=false` 时仍配对每个样本。对照至少一个非 AF3 原生布局和缺轴情形；PTM/配体、错样本、反向轴和空区域不误配。 |
| **L2 · Score：默认置信度与无 PAE 交付** | 在预测侧通过同一方法出分，持久 Raw 带协议和覆盖清单；涉及 PAE 的后置 CPU Score 只读冻结的衍生值。按同一合同验收串行、隔离 worker、恢复和显式 root 导入。 | Loss 未引用仍出默认分；对照固定 IPSAE2 的方向、同分 frame、cutoff 边界、有效零、无 frame、非接触及不合法对象。完整无矩阵 Raw 能恢复，未完成 Raw 仍 unknown；root 导入仅改权重可用，改 cutoff/选区缺覆盖或跨协议则拒绝，均不自动重推或复制矩阵。旧 score 和 gate 不变。 |
| **L3 · Selector/结构指标：先 TM/RMSD，后按族迁移** | 先迁 `tmscore`/RMSD，再迁形状/二级结构、距离/接触、占位/能量、环形几何/闭合/对称。对照外部方法语义，去重后从新表移除来源名。 | 用不等长、不同选区和多个模板区分模式、query/reference 分母、模板等权及对应约束；用不等接触数和缺失链对核对旧 iPAE。CA/重原子、box/alpha shape、过短/过长闭合及 C/D 装配分别能区分方法。只有数值和依赖都等价才退役别名。 |
| **L4 · Evaluator/Predocker + LossEngine：切职责** | 接通通用数值引用和命名空间，写迁移表和预检诊断，再将 docking 失败与 Rosetta 包装移出新表。将确认等价的旧 YAML 分项映射到新入口，保持已观察科学行为。 | 相同分数名但不同 Eval alias/state 不串线；Rosetta 原生分量及状态摘要可读。用实际 Mutator 输入核对成功、声明回退、无回退的软失败和坏回执；可读的失败副本不进入提案，不生成惩罚分。对照正常接受、拒绝和 stage 重评估，保留 last-accepted、样本归约与 RNG。 |

**切换条件：** L0 是兼容对照，L1/L2 是撤掉 PAE 文件的前置，L3 按指标族分批验收，L4 只在对应生产者与消费者都具备目标行为后启用。后端缺轴、审计只找到旧聚合、原生临时文件尚未替换等都逐项记在[实施台账](../architecture_convergence.md#loss-development-status)，不把文档合同或通过预演记作后端已迁移。

常规 Mutator 可在 AutoDock Vina alias 下显式设置 `docking_failure_policy: reject`。每次交付在 `OUT/predocker/docking-*/receipt.json` 记录 alias、装配、步号、输入、所选坐标及其来源。`success` 交付选中的对接坐标。只有 `docking_failure_policy: fallback_to_input` 授权 `fallback` 交付进入该 alias 的原始坐标。已有 `_condition` 判为假时，`skipped` 记录条件跳过并传递输入。无回退软失败或回执无效时，普通提案流程在 Mutator 使用坐标前拒绝提案，沿用上次接受的状态。启用该设置的 alias 不产出数值惩罚。省略设置时继续使用旧回执和 `autodock_penalty`，`benchmark_ligand_v1_pocket_redesign.yaml` 仍沿用旧路径。

#### Vina benchmark 的迁移取决于失败时的搜索语义

**2026-12-05 用户决定，实施待完成：**`benchmark_ligand_v1_pocket_redesign` 的 Vina 软失败采用显式 `fallback_to_input`：继续使用进入 Vina 的原始坐标进行提案和评价，并将结果标为回退而不是对接成功；迁移时从新目标中移除 `autodock_penalty`。这会改变失败分数，并可能改变接受结果和后续调用，不得声称与旧惩罚轨迹等价；历史配置、运行和结果保持原始口径。当前模板尚未改动。

[隔离候选 overlay](../../examples/benchmark_ligand_v1_pocket_redesign_delivery_candidate.yaml) 保留 benchmark 的输入、阶段以及 `ligand_burial < 0.7` 条件。它启用 `reject` 并移除目标中的惩罚项。两份配置都经过公开 CLI 组合。坐标和观测受控回放使用同一个 Decision 入口。父分数为 1.9 时，旧软失败仍把坐标交给 Mutator，并对评价结果加 100 惩罚，子分数为 −97.9。`reject` 在准备坐标前结束该提案，不产生子分数。使用显式 `fallback_to_input` 的对照则交付 Vina 输入坐标，移除数值惩罚后得到 2.1，并接受该候选。

旧损坏 JSON 同样映射为 100。旧 JSON 缺失时惩罚为 0。显式回执无效时拒绝把坐标交给 Mutator。更换这一策略前须确定软失败时应该继续执行序列提案和评估、在准备前结束提案，还是允许未对接坐标参与无惩罚的接受判断。benchmark 模板本身不指定历史蛋白序列、配体和初始坐标，受控回放的绝对分数只用于区分这些决定。


<a id="scoped-score-input"></a>
### 分 scope 的评分输入

`LossEngine.compute_loss` 和阶段 `eval_score` 接收 canonical `Scores`。
普通 `plddt/ptm/iptm/pae/pde` Loss 通过统一 confidence 入口读取；PAE/PDE 的
整体摘要不能冒充选择器所需的残基对矩阵。逐样本 Loss 只使用同一 request、
显式 `SampleKey`、匹配原始 artifact 的指标；不会按兼容列表位置配样本。
缺失/部分置信度和缺失链 confidence 报错，真实数值 0 不报缺失。
`structure_start` 的参考坐标不再生成占位 pLDDT=1。
结构 Loss 从 `scores.artifacts` 取交付坐标，protomer/链统计从各自 scope 读取。
完整字段归属及兼容限制见[唯一评分合同](08_evaluator_score_execution.md#canonical-scoped-scores)。

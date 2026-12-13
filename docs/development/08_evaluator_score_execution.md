# Evaluator 与 Score 的执行合同

**Evaluator 回答“这份输入交给这个后端，实际上得到了什么”。** 它交付原始结构、模型分数或原生统计及其来源，不回答候选应否接受。下面的开发步骤定义完成条件；已有实现、拒绝和未验证项分别见[实施台账](#实施验收)与[未完成事项](10_evaluator_unification_remaining.md)。

<a id="evaluator-global-review-20261205"></a>
## 全局审视：Evaluator、Mutator、Score/Loss 的边界（2026-12-05）

用户要求先根据当前代码、文档和历史分析并记录，不改代码。用户随后选择广义的 Evaluator 工作流角色，同时明确移除 `sequence` 和 `generated_structure` 两个 Evaluator 入口；新决定和待定细节见下文。本节现状表基于 `main@a81c4c46` 的只读盘点，不代表运行验收。

### 用户决定：Evaluator 统一与移除伪入口（2026-12-05，待实施）

1. **移除 `sequence` 和 `generated_structure` Evaluator。** 不保留兼容旧入口或换名的等价伪 Evaluator；退役配置直接报错并提示新写法。移除它们不等于删除 RFD4 等生成的真实结构，结构由统一的生产者 alias 引用；也不等于自动增加一次结构预测。纯序列阶段如何直接运行原有 Loss、已有生成坐标如何作为显式结构输入，须迁移并在真实消费者核对，不把这两项当前尚不可用的目标说成已实现。
2. **统一 Evaluator 的对外入口，不遗留多套分歧接口或 legacy。** 当前 `evaluate`、`evaluate_core`、`evaluate_for_sample_loss` 及特殊捕获分支须逐调用方梳理迁移到一套公共请求/结果合同；后端内部适配可以不同，但不可为了共用接口丢弃条件、样本、轴、数值或真实能力。退役入口直接报错并提示迁移；已运行的科学资产和检查点不因此删除。
3. **同一阶段允许指定多个 Evaluator。** 对同一候选、同一对象及定义和单位可比的同名分数，先按各 Evaluator 自身已声明的样本归约得值，再对参与的 Evaluator 等权平均；显式限定引用（如 `<oligomer>.<alias>.<metric>`）仍读取各自产出。配置阶段只要可能发生这种跨 Evaluator 归约，就必须在模型派发前警告；警告说明所属阶段、可能参与的 alias、可静态识别的指标及等权规则。后端能力或作用域不足以静态证明是否重叠时，不得因尚无实际结果而静默，须说明仍不确定的范围。用户决定：**缺少预期来源时合并值不可用**，不得用剩余来源的值冒充完整平均；其他来源的有效限定值仍可单独引用。预期来源如何声明、各后端具体样本归约、不兼容指标、执行依赖及故障行为仍待确认；不能将现有 `Scores.merge` 的后者覆盖默认为已满足平均。统一引用也覆盖 Mutator、Predocker、Initializer 及 named files。
4. **结构测量默认仅消费 Evaluator 直接预测的结构。** 要消费 Mutator、Predocker、Initializer、named files 或其他结构时，由结构表达式显式指定；不把路径可读、同序列或同名结果当来源证据。无预测结构时哪些结构测量应报错或可选跳过，按所需能力和实际配置明确处理，不能偷偷选择别的坐标或触发预测。
5. **不生成或保留非必要的额外 JSON 等文件。** 用户澄清“不需要记录”指这类额外文件，不是取消运行时用于 alias、样本配对和恢复的必要身份。当前 [`EvaluationRecord`](../../astrolabe/evaluators/evidence.py) 是 `Scores` 中的结构化字段，不一定是单独文件；它保存 alias、输入与标量，现有 [`LossEngine`](../../astrolabe/losses/base.py)、Selector 和候选供给器有消费者。按统一结果 owner 审计重复字段和实际消费者，可移除无必要文件或重复机制，但不新增平行回执、不以记录为由生成非必要文件，也不未经确认删除已有运行证据或破坏已决定的限定引用与恢复。
6. **接通统一结构与数值引用。** 沿[引用合同](module_handoffs.md#references)复用现有 owner，唯一含义才支持简写，歧义时 fail fast 列出可用完整引用；上面的 Evaluator 限定写法不能替代其他生产者的目标引用。

**预期来源的后续决定，待实施：**用户选择根据已验证的后端指标能力、对象与归约合同自动确定预期 Evaluator，必要时显式声明；能力未知不能当成不支持，也不能因结果缺失缩减分母。声明语法、逐后端能力和不可比项诊断仍待落实。详见[多 Evaluator 指标来源](loss.md#multi-evaluator-metric-membership)。

**本轮迁移入口盘点（只读，非完整工作量承诺）：**[`config/rna_secondary_to_joint.yaml`](../../config/rna_secondary_to_joint.yaml) 的初始阶段用 `sequence` 运行 RNA 二级结构 Loss，再切换 AF3；[`config/profiling_cpu_example.yaml`](../../config/profiling_cpu_example.yaml) 用 `sequence` 运行序列组成 Loss。这两条没有预测结构，不能迁移成隐式 AF3，也不能简单移除纯序列评分能力。[`config/rfd4_mol1_partial.yaml`](../../config/rfd4_mol1_partial.yaml) 声明但未启用 `generated_structure` 作为初始结构入口；应通过已确认的 named-files 结构引用衔接。当前 [`run.py::_propose_from_initial`](../../run.py) 的非批次 `--proposal-only` 要求 `generated_structure`；[`mutator_config.py`](../../astrolabe/mutator_config.py) 的提前派发和 RFD4 限制、[`trajectory_recovery.py`](../../astrolabe/design/trajectory_recovery.py) 的恢复分支、[`refold_receipts.py`](../../astrolabe/posthoc/refold_receipts.py) 的后处理控制类型、CLI/doctor/环境清单均依赖这两个名字，需要分别迁移或退役，不能只删除 factory。 [`design/generated_structure.py`](../../astrolabe/design/generated_structure.py) 包含真实生成结构与候选的绑定/校验，不是同名 Evaluator 本身；其各项内容是否必要，应按新接口的消费和恢复需要审计，不能按名称整文件删除。

**用户确认的合并示例：**若同一候选的 `AB.Af3.plddt=0.8`、`AB.Rf3.plddt=0.6` 已各自完成样本归约且对象、单位和定义可比，则默认等权平均为 `0.7`；`AB.Af3.plddt` 和 `AB.Rf3.plddt` 分别仍为 `0.8` 和 `0.6`。如果 RF3 是该合并的预期来源但它的 pLDDT 缺失，合并值不可用，不能直接用 `0.8` 代替；AF3 的限定值仍可取。配置阶段只要存在这种归约的可能就必须提前警告，而不是等第一次推理后才提示。未限定名称代表明确定义的聚合，不冒充单个生产者简写；其余简写仍遵循唯一含义规则。平均是新科学口径，不能按完成顺序或不同原生样本数悄悄改变 Evaluator 权重；预期来源和不兼容项的具体诊断仍待定义。

### 多 Evaluator 执行失败：用户决定与现状（待实施）

**当前单 Evaluator 的执行证据：**[`evaluate_core`](../../astrolabe/evaluators/base.py) 在派发前投影条件，不支持的必需条件拒绝，可选条件有 `skipped`；这只定义**条件**，不是整个 Evaluator 可选执行策略。[`run.py`](../../run.py) 的评价异常会向上抛出；启用候选供给时清理其待处理编辑并失效供给，预更新路径按拒绝回退，不把执行异常交给 Decision 当作普通的候选拒绝。候选接受与阶段试进是不同提交边界，不能回滚已提交的接受。[`design/runtime.py`](../../astrolabe/design/runtime.py) 的持久 Runtime 会区分完成、已确认终态失败和 unknown；已发出后超时、断连或结果提交不明确时不能仅凭异常认定失败或自动重发，须由原 owner 对账。覆盖范围限于实际使用这些入口的运行，不能推断所有后端的失败恢复已验收。

**失败类型不能互换：**配置错误/必需能力不支持应在可判断时派发前拒绝；Evaluator 已确认失败与模型成功但缺少某个指标不同；请求发出但终态未核对是 unknown；独立的运行日志/观测失败也不等于原生模型失败。对于用户已决定的平均，任何预期来源缺项均使对应合并值不可用，不能补 0、借用其他候选或只按成功者算平均。可引用的成功来源应保留独立身份，但是否允许整个工作流继续由下面的策略决定。Evaluator 执行失败不是候选科学质量差，不进入此前“重复未接受方案”的负反馈。

**2026-12-05 用户选择 A：**默认所有已配置 Evaluator 必需；允许显式声明独立且非必需的 Evaluator，确认失败后仅在下游不依赖其结构、限定分数或完整合并值时继续，必需依赖不可用则停止；Evaluator 执行失败不能算候选被拒绝。如果可选 Evaluator 仍是某个均值的预期来源，缺失使该均值不可用，不能以“可选”偷偷更改分母。对 unknown，已发出请求不自动重试；先核对原请求，独立且不依赖该结果的工作可继续。不能将其他已发出请求重标为已取消或已完成，已完成结果的身份和必要恢复状态仍需保留。具体重试次数及可重试错误仍待决定。

**文件审计：**[`write_execution_audit`](../../astrolabe/execution_audit.py) 当前在运行结束尝试写 `execution_audit.json`，其自身标明只用于观察、`exact_resume: false`，不是恢复引擎；其 `EvaluationJournal.finish` 将异常标作 `failed`，不能单凭这张观察表证明发送后的请求已终态失败。按用户“不产生非必要文件”的要求，将此文件列为清理候选；是否可删除该生成路径须先核对现有调用者、公开交付及必要的原生失败/恢复证据，不能删除既有运行产物，也不能以文件省略为由丢掉 unknown 围栏。是否保留/合并某项必要状态由所属运行 owner 决定，不新增第二套日志文件。

<a id="evaluator-pipeline-review"></a>
### 单个 Evaluator 的批量执行、CPU/GPU 队列与重试（分析中）

用户明确指出，仅将工作分为 CPU/GPU 队列不足以提高利用率：**候选 1 的 GPU 推理进行时，应同时准备候选 2、3、4 的 CPU 输入，使 GPU 完成后立即从就绪队列领取；具备容量和安全条件时，同一 GPU 也应能并行处理多个请求。** Beam Search 有一批可独立评价的候选，适合作为优先审视和验证场景；这不是要求把其他搜索静默替换为 Beam。此处先盘点现状与目标，不授权改变搜索算法、资源预算或代码。

**先区分四种数量。** 候选数是 Proposer 产生并由搜索策略允许评价的不同工作对象；每候选模型调用数是发给该 Evaluator 的独立请求；原生 sample/seed 是单请求内部的采样配置；attempt 包括同一请求的失败和技术重试。假设 100 个候选各有一次模型请求，每次原生请求计划 5 个样本，且所有请求成功，则是 100 次请求、500 个原生样本；如果其中一次确认终态后技术重试一次，是 101 次 attempt，不是第 101 个候选或一份新的独立科学观察。实际交付数以各次结果为准；不能把多个候选动态拼成原生 batch 或改变 sample/seed 语义当成纯调度。

**当前已有的入口及边界：**

| 能力 | 当前实际位置 | 限制和待迁移点 |
| --- | --- | --- |
| 普通轨迹候选供给 | [`proposal_batch`](../../astrolabe/mutators/proposal_batch.py)、[`run.py`](../../run.py) 的 `count` 和 `dispatch_count` | 同父候选批可按顺序领取；`dispatch_count>1` 仅支持 `Sequence`、`GeneratedStructure`、不写坐标的 `Dummy`，前两者已决定退役。实际 GPU 预测后端不能仅靠该参数泛化为可提前批量评价。依赖新父态或 step 的候选不能跨状态挪用。 |
| 候选级搜索和并行 | [`coordinator`](../../astrolabe/design/coordinator.py)、[`configured_refinement`](../../astrolabe/design/configured_refinement.py)、[`parallel_refinement`](../../astrolabe/design/parallel_refinement.py) | 既有 branching/isolated 路径按 Search/Trial 策略产出工作并有独立预测与 Score worker；[`pipeline_overlap.yaml`](../../config/pipeline_overlap.yaml) 的 `score_queue_size` 限 Score 等待与运行，不是 GPU 推理并发。该路径依赖已声明的执行和 RNG 协议，不能宣称普通轨迹或所有 Evaluator 都已支持。 |
| 模型阶段资源 | [`EvaluatorStages`](../../astrolabe/model_execution.py) 和后端阶段 adapter | prepare、完整设备执行、finalize 有各自资源声明，资源 owner 管准入与完成点。阶段类型不保证自动拆分，也不保证 GPU 并发；内存容量从准备前保留到 finalize，不能因释放推理槽就假定显存已释放。未分类的原生调用保持整体，不伪造 CPU/GPU 边界。 |
| 后端实际差异 | [BioEmu2 worker](../../astrolabe/evaluators/wrappers/bioemu2_worker.py)、[AF3 pipeline](../../astrolabe/evaluators/af3_pipeline.py) | BioEmu2 目前声明 CPU prepare/finalize、按设备执行。AF3 在 [`predict_structure`](../../astrolabe/evaluators/alphafold3.py) 有先于模型调用的 featurisation，[原生 stages](../../astrolabe/evaluators/wrappers/alphafold3.py) 也有 CPU feature filtering 和设备上传；当前 owner 将 model 前的多个原生阶段打包为按所选设备资源准入的 prepare，不能据此说 AF3 没有 CPU 工作，也不能声称跨请求 CPU/GPU 重叠已经端到端接通。部分其他后端仍未拆分；[固定条件下 AF3 双进程证据](10_evaluator_unification_remaining.md)不外推为所有后端/设备均可同卡并发。 |
| Raw 与 CPU Score | [`_ScoreHandoff`](../../astrolabe/design/parallel_refinement.py) 和[Raw/Score 恢复合同](#rawscore-与成员提交) | 特定 isolated/shared 路径已提供有界交接及独立 CPU Score，完整 Raw 后恢复 Score 不等于重推预测。只有所需原生数据能安全交付的操作才可移到 CPU；需在 GPU 原生结果释放前计算的指标先按其真实依赖处理。不能为了排队强留 PAE 或逐候选新增无必要 JSON。 |

**目标衔接方案（不决定搜索策略）：**沿已有唯一 Search/Trial owner 发放允许的候选 → 有界 CPU 准备队列（可同时准备多个候选）→ 有界已准备队列 → GPU 前向准入 → 按真实资源运行 finalize 和 CPU Score → 按候选身份回交 Search/Trial。CPU 准备、GPU 前向和完成候选的 CPU 评分可以跨**不同候选**同时运行，而不是一条候选走完整段后才启动下一条。准备好的候选应在 GPU 完成后及时补位，不等待整个 Beam 批次的 CPU 处理完成；队列空或受准入限制时如实报告，不承诺一定零空闲。模型和权重能安全复用时常驻；限住候选数、排队字节、CPU/GPU 并发及尚未消费的 Raw，满时反压 Proposer。实际可复用的组件与队列延伸既有实现，不另造第二个搜索循环、预算 owner 或多份每候选日志。

**具体差距和实现边界：**目前 [`run_evaluator`](../../astrolabe/model_execution.py) 在 prepare 前取得贯穿 finalize 的容量租约；若纯 CPU 准备也必须先占用 GPU 容量，就可能限制准备候选 2–4。应按实际后端把纯 CPU 的生成特征与需要设备上传/内存的步骤拆开：前者用有界 CPU/RAM 容量提前执行，真正需 GPU 时才准入并核算驻留权重、每请求输入/工作区和原始结果的整个存活期。现有普通 `EvaluatorStages` 没有通过通用 `rng_free_host_stages` 把 `pipeline_slots` 扩大；AF3 有单独的 request-local 路径，不应据此推断其他 Evaluator 支持多请求。AF3 的 [`prepare_input`](../../astrolabe/evaluators/alphafold3.py) 重置实例 `self.kwargs`，`run_function` 随后读取它；如果多个候选并发复用同一可变实例，存在交叉覆盖风险（源码推断，尚未构造复现）。应先使每个候选的输入、mask、结构、条件和随机状态隔离，或使用经过核对的隔离 worker，不能以一个覆盖整个请求的全局锁消除 CPU 与 GPU 的预期重叠。计时须覆盖前处理、准入等待、设备真实完成、后处理和队列空窗，而不只是 Python 派发。

**同卡多请求是独立于 CPU 预取的第二项能力。** GPU 1 个推理任务时，CPU 可以准备多个后续输入；当同一设备的实际剩余显存、驻留权重/每请求峰值及计算负载允许，且对应后端的请求隔离、随机流和数值已核验，GPU 并发上限可以大于 1。应在已有共享资源准入下支持已授权设备的多请求，不因偏好单卡独占而闲置经核验容量；同进程共享权重与多进程重复加载权重是不同实现，须分别核算和验收。队列容量、CPU 并发和每 GPU 的实际计算并发不能用一个参数混为一谈。后端/形状尚无并发资格或资源不够时保守限流，并报告原因；不能绕过共享准入或影响已有独占作业。

**Beam 的具体用法：**一次 generation 从当前 frontier 按既定 `width`、`proposals_per_parent`、预算与约束生成可独立评价的候选；只要候选准备完成且属于已批准的评价范围，立即进入 CPU→GPU→Score 的流水线，不要求等本批所有候选先完成 CPU 准备。多个请求可在设备资格允许时同卡并行。各候选结果按身份汇总，Beam 用原定义的评分、tie-break、预算和 generation 边界选择下一代，不按任务完成先后选父代。当前 [`branching`](../../astrolabe/design/branching.py)、[`configured_refinement`](../../astrolabe/design/configured_refinement.py) 和 [`_ScoreHandoff`](../../astrolabe/design/parallel_refinement.py) 已有前沿、`evaluation_width`、`score_queue_size` 和有界 Raw 交接；实际 CPU 前处理跨 GPU 的重叠、worker 状态隔离及每后端的同卡并发仍须沿这些 owner 逐一接通和验证。

#### 分阶段工作如何由 Beam 和资源 owner 接起来（2026-12-05，设计分析）

本小节为 `main@7f503a56` 的源码与既有验收记录核对；没有实际启动 CPU/GPU 任务，目标能力仍待实施和逐后端验证。

**当前 Beam 在做什么。** [`BranchingPolicy`](../../astrolabe/design/branching.py) 从当前 parents 生成有 parent、generation、slot、proposal ID 和 seed 的工作；`pipeline` 允许 proposal 尚未全部完成时派发已就绪评价。其 `_dispatch_plan` 按 `evaluation_width` 与 `score_queue_size` 预留预测/Raw 和 Score 容量，默认选择按 score 降序、member ID 升序处理同分；`_advance_generation` 在该策略许可的工作收集完成后选择下一代。并行 owner 使用 [`BranchExecutor(ordered_results=True)`](../../astrolabe/design/branch_execution.py)，同一 phase 较早 ID 未完成时不能向策略发布其后结果；`_ScoreHandoff` 可独立发布预测完成/Score 准入等 credit，不等整个结果有序交付。完成 credit 与 Beam 选择是两个边界，不能推断 head-of-line 等待完全不会耗尽有界缓冲或影响 GPU 补位。

当前配置限制还耦合了几个不同数量：[`configured_refinement`](../../astrolabe/design/configured_refinement.py) 要求 `search.execution.in_flight <= workers`，isolated 模式要求 `fixed_request` RNG；[`run_parallel_native_refinement`](../../astrolabe/design/parallel_refinement.py) 为预测池和独立 Score 池使用同一个 `workers` 数。`proposal_batch_size` 是提案工作批次，`width` 是 Beam 保留的成员数量，`in_flight` 是已有路径的评价在途上限，`score_queue_size` 是 Score 交接容量；它们都不是每张 GPU 的真实前向并发数。不能只增大 `width` 或 `workers` 就宣称 CPU 预处理和 GPU 计算并行。迁移应在既有 Search、worker 和资源 owner 中拆开需要独立控制的容量，不添加第二个 Search 或预算 owner。

**CPU 提前准备的输入和现有限制。** 一条工作只有在所属 Beam parent、generation、candidate、物理链/约束、结构来源、模型设置和 seed 已确定，且不依赖未完成的接受结果时，才能冻结其输入并提前准备；动态 Selector/Predocker 所依赖的状态也必须先绑定。AF3 的 [`prepare_input`](../../astrolabe/evaluators/alphafold3.py) 把逐候选信息写入实例 `self.kwargs`，`predict_structure` 中 `featurisation.featurise_input` 又进入 [`featurisation_environment`](../../astrolabe/af3_featurisation_settings.py) 的进程内锁；同实例并发有覆盖风险（尚未复现），同进程多线程也不能仅靠增加线程数突破被锁住的 featurisation。可复用已存在的隔离 worker/进程，在实际 adapter 内改为候选私有输入及明确的环境/RNG 所有权；CPU worker 不应为了准备每个候选都加载一份 GPU 模型。共享不可变 MSA/template 项必须按实际输入与配置核对，不能以相同长度判定可复用。

CPU 完成的请求只占有已计量的 host RAM/队列容量；纯 host 准备不应提前占用每请求的 GPU 执行槽或无关 GPU 工作区。设备上传及之后实际使用 GPU 的步骤仍须准入，模型常驻权重与请求中间量各自计费。已准备特征与 Score/输出回压都需按候选数 **和字节数**有界；不应为了消除一次队列空窗无限预生成。以 CPU 准备平均 6 秒、单个 GPU 请求 4 秒、每任务恰占一个 CPU 槽为**假设示例**：单 GPU 并发 1 时理想 GPU 需求为 `1/4=0.25` 候选/秒，两个并发为 `2/4=0.5`；3 个 CPU 准备槽理论上才有 `3/6=0.5` 候选/秒。这里未计 Score、I/O、模型加载和竞争，且同卡两请求的耗时可能不再是 4 秒，故需实测余量，不能据此设置生产默认。

**同一 GPU 的两种不同并发实现。** 一是多个请求共享一个常驻模型 owner，只有后端能隔离 request state、RNG 和设备流时才能并行；二是同一物理卡上的多个 owner/进程，每个可能重复持有权重，需把所有常驻权重与工作区一起计入。原生模型 tensor batching 是第三种不同的计算方法，不能把它等同于并行多个原请求；仅在后端支持且样本/seed/数值协议经过核对时才可显式采用。资源准入按物理 GPU、模型与形状估计/实测每请求增量和设备剩余，计算时不能把已反映在设备空闲量中的驻留内存再次扣除；为内存波动和已有作业留余量，actual device completion 后才释放执行槽，仍存活的 output/workspace 容量要持有到真实释放。

现有 [`runtime/admission.py`](../../astrolabe/runtime/admission.py) 能管理 CPU/GPU 租约、驻留/临时容量和安全围栏；默认未经资格核验的 GPU 计算保守串行，并允许对固定 AF3 配置、形状和两 owner 做显式同卡资格试验。[`runtime/evaluation.py`](../../astrolabe/runtime/evaluation.py) 另有 AF3 request-local 自适应 owner，但当前它与资源 broker 组合会在启动时拒绝，因为并发准入和失败 drain 未获资格；不是调整参数就能把两套控制一起启用。目标应扩展既有资源 owner，在获得同模型/形状/设备的资源与正确性证据后，在用户授权上限内按准备队列、吞吐、显存和共享负载进行受限增减；缺证据或内存不足时说明限流原因，不绕过 broker、改科学输入或打断已有独占作业。

**乱序完成与 Beam 提交。** GPU 任意候选完成后，其真实计算槽和已释放的工作区应可补位；候选结果则暂存在有界结果区，按 Search 所需顺序和 generation/比较上下文提交。不得为了保持确定性让所有 GPU 一直等待最早 ID 的 CPU Score；反过来也不得让最快完成者直接成为下一代。当前有序输出与预测/Score credits 已是局部基础，`evaluation_width + score_queue_size` 会约束 pending 总量，缓冲满时正确的反压可能让 GPU 等待；需在复用同一条流水的同时核对 head-of-line 和 byte cap，不能无界暂存。多 Evaluator 时每个候选可以有多个独立 `(candidate, alias, request)`；Beam 可按既有预算继续处理其他已批准候选，但某候选的必需依赖、预期均值或 generation 选择条件未满足前不能提交该候选为有效成员。

**失败、重试和 unknown 的候选级处理（目标，尚未实现）：**

| 位置/状态 | 动作与边界 |
| --- | --- |
| CPU 准备前的配置/能力错误 | 不派发 GPU；按必需/可选能力规则报告。不得把候选当作被评价后拒绝。 |
| 已确认终态的暂时性准备或模型故障 | 按待用户确定的次数/错误类别重试**同一候选和原请求**，关联失败 attempt；能复用已核对的 CPU 输入时避免重复准备。不得改变模型、权重、精度、种子和原生采样数量；同 seed 在非确定性后端也不保证结果逐位相同。OOM 或设备异常先确认请求和设备终态，待资源安全释放后再按已授权容量调整并发；不据此静默减样本或换后端。 |
| 已发送模型请求，终态 unknown | 保留同一候选、alias 和请求身份，联系原 owner 对账，不自动重投或占用另一个 slot 冒充新样本。已批准且无依赖的候选可继续，但同一 generation 需要该必需结果时不得选择下一代；若错误使共享 owner/GPU 被隔离，必须等真实释放或核对，不能保证同卡继续。已发出的其他请求也须核对，不能因停止等待当作取消。 |
| 预测 Raw 完整，私有无副作用 CPU Score 确认失败 | 仅在对应现有恢复合同支持、Raw 和评分输入核对一致时重做 Score，不再跑 GPU；有外部副作用或已发出且结果未知的 Score 仍由原 owner 核对。 |

当前 [`refinement_worker`](../../astrolabe/design/refinement_worker.py) 在写出 issued 之后、发布完整 Raw 之前遇到异常，会保守抛 `OutcomeUnknown`；因此不是所有表面异常目前都能识别为可重试终态。[`Runtime`](../../astrolabe/design/runtime.py) 重进同一已失败 slot 会抛 `RecordedFailure`；现有 `recover_completed` 只针对完成后结果丢失，不是通用失败重试。未来要支持有限技术重试，必须扩展现有 attempt owner，以独立关联的 attempt 保存原失败与资源开销，并等原 owner 可证明终态；不能另启第二个重试器。当前 [`BranchExecutor`](../../astrolabe/design/branch_execution.py) 对已观察到的错误向上抛出，不能声称已具备“一个 unknown 只暂停一个候选、其他候选自动继续”的完整能力。如何定义确认终态、可重试错误和默认次数尚待决定。

**已有可量化的同卡证据，不是普遍两倍：**历史 f102 RTX 3090 的同条件 AF3 验收中，两个进程的四轮前向确有重叠，12 份输出与单 worker 对照。包含首轮的推理窗口，单 worker 完成 4 次用 19.17 s，双 worker 完成 8 次用 27.60 s，吞吐比约 `(8/27.60)/(4/19.17)=1.39`；排除各 owner 首轮的对应窗口为 `3/7.98` 对 `6/14.34`，约 1.11 倍。各为一批次，计时仅是所定义的 infer 窗口，不是整条 Beam 端到端吞吐或所有配置的预期。[原验收记录](#实施验收) 说明同卡多任务有时可提高利用率，也说明要实际测量并发等级，不能根据 worker 数承诺翻倍。

Proposer 一次生成很多候选，不自动决定必须全部评价、最早完成胜出或 best-of-N：若策略明确要求评价一个固定批次，就按该批次、预算及既定停止规则评价；如果是依赖接受状态的顺序轨迹，父态变化可使未派发旧候选失效，预派发上限和可计入结果由策略显式决定。真实未派发、已发出、已完成和终态不明分别处理，保留原候选与 attempt 对应。队列只是执行方式，不擅自改变数据、模型、权重、seed、原生 sample、目标、接受顺序或预算。

**重试与结果未知的现状：**[`Runtime`](../../astrolabe/design/runtime.py) 对已发出未确知终态调用保留 `unknown`，需原 adapter 的可验证终态证据才能对账，不因等待超时自动重发。已完成预测的 Raw 经核对后，可在所支持的 isolated 私有 CPU Score 路径恢复评分而不重复预测；串行 Score 已发出后未知则由原 owner 核对，两条边界不同。`recovery.reevaluate_missing=true` 仅针对已确认完成但结果遗失、声明 deterministic recovery 的后端，且是显式关联的新 attempt，不是恢复原响应，不适用于 unknown。技术重试只针对已确认失败、可重试的原请求；保持同一候选、模型、权重、精度、种子、原生采样及预算，保留失败证据，不把重试记为新设计。默认是否重试、次数和可重试错误仍待用户选择。

**验证范围：**后续如实施，用同一批 Beam 候选、每候选 seeds/原生 samples、模型权重和既定选择规则，至少比较（1）串行 CPU+单 GPU 请求、（2）CPU 预取流水+单 GPU 请求、（3）CPU 预取流水+经准入的同 GPU 多请求。分别核对每个请求的身份、坐标/分数和最终 Beam 成员；用请求级时间区间证明候选 2–4 的 CPU 准备确与候选 1 的 GPU 前向重叠，且后续请求能及时补位。计量稳态完成候选数/时间、端到端耗时、GPU 空档、显存/RAM 和队列峰值、失败/unknown 与无效工作；包含冷启动并另报稳态，避免只看 GPU 利用率或一小段计时。再分别检查队列满、原始结果已完成后 Score 失败、已发出模型请求断连/unknown、明确终态失败及恢复。仅在测试资源可即时准入时做小规模验收，不能排队测试；生产运行仍遵循其授权资源与监督规则。队列开始工作、任务启动和单批短跑均不是吞吐或并发正确性证明。

| 环节 | 当前真实入口与输入 | 输出或消费 | 边界和缺口 |
| --- | --- | --- | --- |
| **配置和阶段** | [`construct_evaluators`](../../astrolabe/evaluators/utils.py) 按 `evaluator_terms` 的 alias/`_type` 建 factory；[`StageUnit`](../../astrolabe/stage_manager.py) 的 `evaluator` 指向一个 alias。不同阶段可以选不同 alias；构造多个已登记 alias 不等于普通单步同时执行多个 Evaluator。 | 当前运行通过 stage 的 `current_evaluator` 选择实例。 | 同候选多 Evaluator 的触发、依赖和结果绑定不能仅凭多个 alias 已配置就假设存在；须按实际搜索入口及用户选择定义。 |
| **Evaluator 输入** | [`CoreInput`](../../astrolabe/core/folding_input.py) 表达具体链、蛋白/RNA/DNA、SMILES/CCD、修改、MSA/template、seed 与条件；[`EvaluationRequest`](../../astrolabe/evaluators/contract.py) 增加请求 ID 和运行上下文。[`evaluate_core`](../../astrolabe/evaluators/base.py) 按声明的输入及条件投影。 | 必需但不支持的 typed 条件在派发前拒绝；可选不支持记录 skipped。 | Core 类型能表达的字段不等于每个后端都消费。现有 registry 同时有结构预测、构象采样、结构测量、已有结构转交和无模型控制；逐后端以[证据矩阵](#分后端支持拒绝和未验证)核验。 |
| **实际派发路径** | [`_build_evaluation_work_items` 与 `_observe_evaluation`](../../run.py) 根据配置将复合物整体或增量准备，按条件、样本 Loss 和捕获路径选择 `evaluate()`、`evaluate_core()`、`evaluate_for_sample_loss()` 或专门捕获。 | Core 提供 `CoreEvaluation`/条件回执；普通路径通常消费 `Scores`。 | 路径有不同的证据与生命周期；不能因为一个 Core adapter 通过就宣称普通轨迹、多样本 Loss 和恢复都通过。`_observe_evaluation` 当前对输入观测或 `attach_evaluation_records` 部分异常记日志后继续返回结果；这说明来源附加可能失败但执行继续，不能推断每个失败都会影响数值或现有调用必然出错；需要在真正依赖该证据的消费边界单独确定必需失败与可选诊断行为。 |
| **Evaluator 输出** | [`CoreEvaluation`、`StatePrediction`、`SampleKey` 与 `Metric`](../../astrolabe/evaluators/contract.py) 可表达请求、原生样本、选中结构、单位及轴；[`Scores`](../../astrolabe/evaluators/scores.py) 的 overall/per_residue/residue_pair 是数值视图，artifacts 承载结构。 | 指标、结构和原生观测可带 producer/request/sample 及物理映射；缺失不等于 0。 | 后端并非都发布同样字段或经验证样本轴。`Scores.merge` 的 `(assembly, metric)` evaluation view 由后一个发布替换，而原生观测保留各自身份；不能用这个视图或同序列自动完成多 producer 配对。历史 AF3 旧首 seed 分数与跨 seed 胜出坐标可能不是同一样本；既有归约不能静默改成逐样本值。[迁移台账](#evaluator-统一迁移台账) |
| **Mutator 消费** | 普通主循环从最后接受的评估或显式 transition context 准备 Mutator 输入；[`mutation_structure_input`](../../astrolabe/mutators/structure_inputs.py) 在需要时运行 Predocker，核对派生交付。提案批有自己的 `structure_refs` 和工作分支。 | Mutator 可消费对应序列、结构和现有选择器所需观测，之后形成候选；生成结构不可与其他候选的序列拼接。 | 现有引用和新目标引用不等价：跨 Initializer/Mutator/Predocker/Evaluator/`named_files` 的统一 alias 及简写消歧仍待实施；派生结构不能被重标为新的预测，旧预测分数不能自动当作派生坐标的观测。 |
| **Score / Loss 与接受** | [`LossEngine.compute_loss`](../../astrolabe/losses/base.py) 消费 `Scores` 和配置的指标/表达式；[`evaluation_metric_reference.py`](../../astrolabe/evaluators/evaluation_metric_reference.py) 目前解析限定的 Evaluator 标量。普通执行的可复用目标中仍有 Loss 函数直接计算测量。 | Loss 得到目标值及分项，Decision/Trial 决定接受，Stage 另管阶段进入。 | 目标架构要将原生观测、独立测量、目标表达式与接受决策分开，不表示这些方法已经全部迁出 Loss。现有数值引用不能覆盖任意 Mutator 数值或任意跨生产者 identity；[统一引用合同](module_handoffs.md#references)待实现。 |

**角色现状：**[`sequence`](../../astrolabe/evaluators/sequence.py) 不推理且不交付结构；[`generated_structure`](../../astrolabe/evaluators/generated_structure.py) 校验并交付当前已有坐标，不产生预测置信度；[`dummy`](../../astrolabe/evaluators/dummy.py) 是测试控制；[`rosetta_crystal`](../../astrolabe/evaluators/rosetta_crystal.py) 执行参考结构测量；AF3 等执行预测。当前类别共享 registry；用户已决定移除前两个 Evaluator，其他入口是否合并或退役仍待逐项审视。无论角色命名如何，RFD4 结构不隐式触发 AF3，只有配置明确要求另一次预测才执行。

**拟迁移/验收顺序（非实施授权）：**先沿现有 registry、stage 配置、Core request、后端 adapter、`Scores`、Mutator 与 Loss 列出逐后端输入输出与依赖；明确旧入口到新路径的映射，被决定退役的旧入口直接报错并给出新写法，不能等价映射的科学行为须明确说明并由用户决定。按用户决定统一结构与数值引用，保留真实 producer、候选、样本及单位；补齐入口间所需的 fail-fast 和结果状态，不补算缺失观测。用同候选固定 seed、模型/权重与后端对照正常预测、已有结构、两别名同指标、样本错配、缺失条件和结果，分别核对迁移后有效配置、模型调用次数、Loss 分项和接受结果。CPU/归档、原生模型/GPU、恢复及旧轨迹数值证据分别列出，不以只读审查声称通过。新增证据只保留真实必要内容，不引入无必要逐步文件。

<a id="evaluator-responsibility"></a>
## 职责与接口扩展

Evaluator 从 `EvaluationRequest` 取得各复合物的序列、结构条件和请求范围。适配器投影后端**实际会消费**的输入，保留原生采样、样本选择和输出定义；通过 `CoreEvaluation` 将原始结构、指标和轴绑到请求与 `SampleKey`，由同一 `Scores` owner 交付分 scope 的数值和独立的结构 artifact。是否有样本、坐标、置信度或逐样本轴分别声明，不用聚合值或其他样本补齐。Score 计算通用指标，Loss 绑定阶段目标，Predocker 从坐标生成派生结构，搜索决定提交；这些都不应由 Evaluator 选择。若指标需要马上释放的原生观测，Evaluator 在交付前调用共用 Score 方法，不复制指标公式。

<a id="canonical-scoped-scores"></a>
### 唯一评分合同

`evaluators/scores.py::Scores` 是当前评分存储 owner；`CoreEvaluation.scores`、
所有仓库内 Evaluator、`LossEngine`、决策默认分项和阶段快照使用同一类型。

| 容器 | 数值/身份 | 不作的推断 |
| --- | --- | --- |
| `overall` | pTM、ipTM、pLDDT/PAE/PDE 的整体摘要、链/链对统计、标量 contributions | 链对矩阵不是残基对矩阵；摘要分量没有 residue 轴 |
| `per_residue` | pLDDT、其他逐位点量及既有 protomer 投影 | 原生 token/atom 轴不改名为 residue；protomer 投影不等同于物理链副本 |
| `residue_pair` | PAE/PDE 矩阵、逐位点对量；可带显式的分布 bin 等辅助轴 | Chai 的 candidate batch 先在生产者拆成矩阵 series，不把 batch 当作残基轴 |
| `artifacts` | 当前结构交付、原始 `ScoreArtifact`、原生选样键和活 Pose 槽 | 派生结构路径不重新绑定原始 confidence；文件名和列表位置不是样本身份 |

`scope.publish(metric, assembly, values, unit=..., axes=..., origin=...)` 发布
有明确 scope 的 evaluation view。series 是归约视图，不带隐含的 `SampleKey`。
原生 `ScoreObservation` 保留 `Metric`、producer、request、`SampleKey` 和原始
artifact；`bind_predictions` 从同一次 `StatePrediction` 的显式键发布。
维度必须符合所声明的轴，PAE/PDE 矩阵必须有两个位点轴；辅助分布轴原样保留。
只有生产者明确给出的 `residue_order` 或原生轴标签才能提供物理映射。

统一 confidence 入口是 `scores.confidence.read(name, assembly, scope=...,
sample=..., producer=..., request_id=...)`，覆盖 `plddt/ptm/iptm/pae/pde`。
不指定 sample 时只读 evaluation view；指定时只读匹配的原生观测，绝不从
旧 series 索引配对。原生常见命名在一个别名表中声明，原始名称和单位不覆盖。
pLDDT/PAE/PDE 在同一发布中同时有整体摘要和位点量时，默认优先位点量；整体摘要仍可用
`scope="overall"` 独立读取。合并时，每个 `(assembly, metric)` 以最后一份
`Scores` 发布为准：先移除更早发布在所有 scope 中的值、轴、单位和 origin，
再加入当前发布声明的 scope；显式 missing/unsupported 也替换旧值。原生样本
保留各自身份。跨 producer/request 的同名 sample 需要显式消歧。

旧属性写入摘要或向量时，只在实际收到值的 scope 登记单位。不同对象的摘要和
向量可以按任一顺序合并；同一 scope 内的真实单位冲突仍报错。
`scaled_pae_min` 按当前对象解析链对，也只在该对象上读取对应值。
例如合并 AB 和 ABC 后，ABC 的 C 链不要求 AB 也有 C；当前对象缺少显式要求的链仍报错。

`read` 仅在观测值完整、有限时判为 `present`，真实 0 保持为 0。
有限值不能把 `partial` 提升为 `present`，空值也不能把 `unsupported` 改为 `missing`。
同一读取范围内状态不一致时返回 `partial`。`require()` 只检查该次读取的状态
是否为 `present`，不复查数值。
`confidence.values/mean` 要求完整数据；共享 `confidence_scale` 按显式
percent/fraction/angstrom 单位转换消费值。Loss、默认快照、调用标量及表达式
使用同一换算，pLDDT 的消费值为 fraction。`read` 和持久记录保留原始值及
percent provenance；已声明 fraction 的生产者不再次缩放，不按数值大小猜单位。
合并保留的 protomer pLDDT/命名 pLDDT 按来源单位换算到目标 scope 的单位，
旧对象的数值和 provenance 保持原样；兼容属性替换也执行此换算。
缺失或部分置信度不能作为 0 进入普通 confidence Loss。
选区 Loss 逐条读取观测自身的 canonical 轴，分别构建行、列索引；已有 canonical
轴时，旧 `residue_order` 不得覆盖。缺标签、重复标签或选中位置缺失直接拒绝。
hotspot 首先消费同次发布、覆盖所选链副本的 protomer 残基观测；整体摘要或
无标签 assembly 数组不能屏蔽这些观测。缺少此投影时，assembly 残基数组须有
canonical 轴。唯一例外为单链、单条、无标签的旧数组，且其当前有效发布不能
绑定多个原生样本。样本数按该指标的 origin 筛选 native 观测和 artifact，
不按合并后的 assembly origin 或所有历史记录计数；已知 producer/request
不匹配的历史样本不参与判断。只有双方对应字段均已知且冲突才排除记录；
指标 origin 或原生记录任一方缺少 producer 或 request 时，该字段不能证明
来源不同，对尚不能排除的记录保留多样本拒绝。沿用旧数组的位置语义，
但不发布新的残基标签或样本身份。
派生 PAE 消费者按两条轴分别投影到结构中的物理残基顺序。同次发布的 PAE
摘要可与完整的当前 sidecar 共存：核对 score/结构发布来源、原生与交付结构
内容、矩阵完整性和残基覆盖，再将 sidecar 聚合得到的标签重排到物理结构顺序。
旧请求的结构、未知发布边界、不同内容、残缺或缺位点的 sidecar 均不补齐当前
摘要；missing/unsupported 也不能由 sidecar 补成已观测值。
新发布的 `ScoreOrigin.publication_id` 仅标识一个 Scores 发布容器，不是 request、
SampleKey 或 residue 轴；clone/filter/merge 和持久化保留它。结构来源单独保存在
`artifacts.origins`，避免新摘要重新给旧结构绑定来源。旧记录缺少这些字段时
保留未知值，不能通过恢复、合并、`bind_producer` 或附加 invocation 补造
结构来源。`bind_producer` 只绑定评分视图；`attach_evaluation_records` 在
混合来源分支补 producer 时也须保留已有 request、publication 和 definition。
逐样本 Loss 从 canonical scope 取指标，并核对其原始 artifact 与 sample
坐标一致；现有选择、等样本归约和接受策略由原 owner 保持。

`utils.StandardScores` 已移除，所有新旧调用方统一使用 `astrolabe.evaluators.scores.Scores`。旧构造字段/属性仅向 scope 和 artifact
委派，只有旧构造入口保留原有 pLDDT 比例启发式；新 scope 发布必须给单位。
`snapshot_scores/restore_scores` 继续承接既有 v2 wire envelope，以
`scoped_score_contract` 的 `astrolabe.scores/scoped-v1` payload 保存当前完整
scope、单位、轴、origin、选样与原生坐标。扁平 wire 行是兼容投影，不是第二个
运行时 owner。旧 v2 无 scoped payload 时只做一次翻译，不重复缩放，不补样本。
新 scoped 扩展要求当前读取器；不承诺旧版本读取新增扩展或完整旧 checkpoint 迁移。
旧扁平高阶 tensor 若没有足够轴声明、不能表达为合法 scope，会明确拒绝；不会
猜测额外维度是 sample。Chai 当前生产者显式拆分其原生 candidate batch。

`design.legacy.scores_to_evidence` 从 scope 生成 `Measurement`，保留声明的轴、
单位和 producer。旧 `samples=` 的按位置映射已拒绝；内部调用已移除该参数。
需要 design `Sample` 时必须提供显式 `native_sample_bindings`；原始 native seed
未知时不会补 0。`standard_scores_to_evidence` 只保留函数别名。

实际 CPU 命令、字段迁移表、未验证模型路径及剩余兼容消费者见
[实施台账](../architecture_convergence.md#scoped-score-migration)。

| 需求改变了什么 | 应扩展哪里 |
| --- | --- |
| **已有输入换了链、值或数据表示**，或新后端以不同字段表达同一条件 | 复用现有输入类型与 [EvaluatorRegistry](../../astrolabe/evaluators/registry.py)，在后端适配器转换编号、单位和原生格式。只有输入、约束及有效范围等价才复用条件类型；不能消费的必需项在派发前拒绝，可选项给跳过回执。 |
| **出现已有条件不能表达的新约束**，或已有结果无法标注新的原生量/轴 | 扩展 [Core 条件或结果合同](../../astrolabe/evaluators/contract.py)，定义对象、单位、映射和作用域，再声明哪些后端实际支持。若只是这个后端的控制参数或文件格式，留在适配器；若只是用已有观测导出新指标、排序或门槛，交给 Score/Loss/搜索，不加预测字段。 |
| **换加载、驻留、设备或编译执行方式** | 扩展原生 runner、阶段声明或资源 owner，不改公共样本类型。只有样本定义、RNG、精度和原生归约均保持合同，才能作为执行替换；换权重、模型科学方法或样本协议须显式选择。 |
| **下游要跨进程、重启或以后阶段读取原生结果** | 先判断当前证据是否只限调用内，再由生产者与持久协议共同版本化新增字段和覆盖范围。不能让文件路径或兼容分数承担不存在的样本证据。 |

<a id="evaluator-downstream-acceptance"></a>
## 逐步开发与下游验收

| 步骤 | 从哪个消费者检查，什么才算通过 |
| --- | --- |
| **E0 · 配置与能力** | `astrolabe run --dry-run` 核对所选 alias、`_type` 和有效配置；用相应注册 factory 创建 Evaluator，经公开 `evaluate_core()` 对照可投影、可选跳过、必需拒绝三条路径。记录回执，并确认必需拒绝没有派发原生请求；预演本身不证明模型消费了输入。 |
| **E1 · 原生输入** | 在实际后端的 prepare/模型入口核对原生特征、坐标或拓扑。固定序列与模型，只改一个条件或它绑定的物理链；证明实际消费字段按定义改变。测链局部条件时，以同序列的未选链核对没有误施加该条件，再用不合法对象对照拒绝路径。原生 CPU 准备与带权重运行分开记录。 |
| **E2 · 结构与数值** | 用 `astrolabe run` 的 Loss 分项或 [`evaluate_for_sample_loss()` → `LossEngine.compute_loss()`](loss.md#sample-confidence-loss) 验收。对照多个样本、轴等长但排列不同、以及选中坐标不对应旧摘要的情形；查下游实际读哪个样本、轴和单位。缺轴应拒绝所需测量，不改旧版选样、汇总分数和结构路径。归档重放只能证明交付与计算，不证明新推理。 |
| **E3 · 执行与恢复** | 让实际调用方连续领两份兼容请求，再改变一个准备依赖；核对当前 owner 的加载次数、准备复用及失效、设备完成和租约释放。若改持久路径，分别在 Raw 尚未发布和 Raw 已提交后中断，通过正式恢复入口检查前者不自动重发、后者只续所需消费，不增加模型调用。 |
| **E4 · 搜索兼容** | 用固定输入、后端、权重、精度、seed 与资源条件对照公开 `astrolabe run`；核对候选序列、选中结构、分项、接受和恢复后的 RNG。另按实际后端登记尚缺的原生 GPU/并发/性能证据，不以单卡单并发或 CPU 等价代表这些结果。 |

目前普通轨迹可直接使用旧 `evaluate()`、有条件时走 Core 投影、实时逐样本 Loss 用 `evaluate_for_sample_loss()`。验收改变的入口，不把启用了一个入口的结果推广到其他入口。更换持久协议还须满足[跨模块产物合同](module_handoffs.md#artifact-contract)。

<a id="refold-core-samples"></a>
### Posthoc refold 逐样本归档

`astrolabe posthoc refold-export` 从数据库导出 manifest，`astrolabe posthoc refold-run`
消费 manifest，两者都接受已登记的 Evaluator 类型。显式传 `--evaluators` 选择，默认仍为 `af3,protenix`。
AF3、Protenix 保留原 `evaluate()` 的代表结构和兼容分数，从同一次原生响应归档
Core 样本。其余后端使用来源配置（或 `--config-yaml`）构造已有 Evaluator，
并通过 `evaluate_core()` 调用；同一类型有多个 alias 时须提供只选择一个的配置。
`refold-export --evaluators` 使用同一目录识别缺失指标需要的后端。
Core 路径每个输出 step 只接受一条目标记录；不能从来源重建的一般共价键和动态
结合位点在派发前拒绝，不降级成无约束预测。

交付包括请求 ID、物理链输入与请求 seed、原生 `SampleKey`、选中样本、原始坐标及
`Metric` 的单位和轴。缺失的坐标、指标和轴标签保留缺失。
AF3 的样本坐标在 `save_all_samples=false` 时也随此归档交付。Protenix 兼容路径在
同一次响应中写出请求范围的原生坐标供样本归档。两者的原生文件保留和报表格式不变。
其它后端的 `outputs/evaluation.json` 记录 `astrolabe.posthoc-refold.core-output/v1`、
该次请求的代表坐标、条件回执及后端限定的标量。`posthoc collect` 只把该后端自身的
标量映射到其 configured alias。Sequence、Dummy 没有原生 Core 样本；GeneratedStructure
只归档与输入匹配的显式坐标，不产生预测置信度。

完成的 `astrolabe.posthoc-refold.receipt/v1` 可以引用 `astrolabe.posthoc-refold.core-samples/v1`，两者和样本数据一起位于运行目录的 `.framework/refold/<backend>/step_<step>_<oligo>/`。交接运行目录时保留整个 slot。回执提交前，样本数据对读者不可见。匹配既有科学身份和原生文件合同的 source reuse 复制同一个样本归档和请求 ID。AF3、Protenix 及三个本地控制类型允许匹配的跨目录复用；其余类型的外部源码闭包未被此回执核定，拒绝自动跨目录复用。样本归档有单独的可用状态，原生预测完成后证据写出失败则在回执中记录 `unavailable`。

消费端用 `astrolabe.posthoc.refold_samples.read_refold_sample_scores(run_dir, backend=..., step=..., oligo=...)` 读取 slot，并将返回的 `Scores` 视图和匹配的 protomer 上下文交给 `source: sample` 的 Loss。视图持有样本坐标的临时副本，保留视图直到测量完成。样本视图的数值由归档中的逐样本指标提供，兼容标量继续由旧 CSV 或原生文件读取。已完成的旧回执或 `unavailable` 返回 `None`。无回执、已发出但无完成回执，以及已发布引用缺失分别报错。重新读取样本归档无需加载模型或提交请求。

历史条款 16 验收曾回放 2 份既有原生样本及 8 份受控样本。归档分支
`refs/archive/branches/audit-16` 中，`a283923` 还记录原权重 AF3 和 Protenix 各
一次、各 2 样本，CPU 冷读四份 CIF 和物理轴；`534e15f` 扩展到注册类型，通过
注册路由和交付控制，不等于 20 种原模型运行。本次原验收目录已不在记录位置，
不把历史 GPU 验收写成当前主线实跑。

**2026-12-04 归档恢复验收。** 基线 `a0e00a3` 的实际 `refold-run` 拒绝
`sequence,generated_structure`（退出 2）。候选在 f102 即时 CPU，
`Astrolabe_a13_schema_runtime_20261118.sif` 的 `/alphafold3_venv/bin/python`，
从仓库外执行：

~~~bash
astrolabe posthoc refold-run --manifest refold-controls.jsonl \
  --out-root OUT --evaluators sequence,generated_structure --format json
~~~

`refold-controls.jsonl` 固定一条 3 残基 A 链、同一归档 PDB、两条 step 记录、
seed 17。首次生成 4 个后端回执，2 个 Evaluator 实例各处理 2 条。原目录重开
命中 4 个回执；跨目录交接也复用 4 个，均未构造 Evaluator。公开样本读口
`read_refold_sample_scores` 冷读两份 GeneratedStructure 坐标，核对原请求 ID、
序列、seed、选中 `initial` 和 A:1–3 的 Cα 标签；Sequence 无坐标或置信度。
同批按两个独立 run、`--workers 2` 运行，实际处理两条，后端计数正确。
序列与坐标不匹配退出且无完成回执；再次打开按 issued 围栏拒绝、0 次构造。
同 step 多条记录及不能重建的动态结合位点分别在派发前拒绝。
未显式选类型时，基线与候选在 `--dry-run` 都只选 AF3、Protenix，无原生请求。

数据库入口另用一条 A:1–3 的真实 CPU 控制记录检查
`refold-export → refold → collect`。缺少 `dummy_control.plddt` 的一条记录
导出时明确要求 `dummy`；`refold` 运行并回收一条。曾出现
`collect --required-metric dummy_control.plddt` 在 alias 投影前报缺；
修正后，同一份输出的严格收集通过，CSV 同时给出 `dummy.plddt` 和
`dummy_control.plddt`（控制值 0.82，不是模型置信度），无额外模型调用。

证据在 `/tmp/astrolabe-archive-restore.dVggCy/evidence`：
`refold-{baseline,qualified-*,transfer,mismatch*,duplicate,dynamic,parallel,default-*,db-route-*}` 和
`refold-profile.json`。原生模型、外部守护进程与 GPU 没有在本轮重新验证。

| 验收条款 | 状态与范围 |
| --- | --- |
| A1–A2、B1–B5、C6、D1–D2、D6–D7、F1、F4–F5、G1–G3 | PASS（控制类型）。使用真实 factory、Core、发布、读口、外部目录 CLI 和拒绝回执。不新增可选条件语法，也不把缺失的指标填成零。 |
| C1、C7、G5 | PASS（CPU 复用、issued 围栏）；外部模型加载、关闭与新推理未验收。 |
| E1–E3、E5、F2–F3、G4、G6 | PASS。对照保持同输入；隔离分支 `codex/restore-archived-capabilities`，核对 `git diff --check`；仅即时 CPU，未改生产。 |
| A3–A6、C2–C5、D3–D5、E4、E6–E9 | N/A。未改搜索、部署、编译或分配，不交付新科学预测。 |

## 来源与迁入范围

本批复用 `generic-evaluator-pipeline` / `evaluator-stages` 开发线的
`KernelStages`、`EvaluatorStages`、完成等待、资源准入和 Score worker，
保留本树的构造 RNG 隔离、构造失败回滚及既有 NativeModelClient。
来源是包含未提交实现的源码副本，因此交付证据使用冻结文件 SHA256 与增量补丁，
不能仅用其旧 Git HEAD 表示来源。

| 路径 | 当前职责 | 不属于该路径的工作 |
| --- | --- | --- |
| `model_execution.py` | 原生 owner 内的阶段执行、全局 RNG 串行区和真实完成等待 | proposal、成员选择、评分公式 |
| `runtime/admission.py`、`telemetry.py` | 已显式启动 broker 时的容量、设备占用与生命周期 | 创建科学运行、改变搜索预算 |
| `runtime/loading.py`、`evaluation.py` | 复用阶段实现所需的加载/执行控制类型；默认未启用自适应 | 宣称模型已支持并发或有吞吐提升 |
| `evaluators/af3_pipeline.py`、`native_daemons.py` | AF3 native daemon 的完整模型边界与协议验证 | 根据通用声明替其他 backend 认证 |
| `design/native_refinement_runtime.py` | 持久 raw、Score、member 三个完成点及身份核对 | 将未完成的设备请求自动重发 |
| `design/refinement_worker.py` | 进程私有的候选、路径、Pose、评分上下文与回执 | 父控制流程的 proposal 和成员提交 |
| `design/configured_refinement.py` | 串行及显式 isolated 配置入口；与 worker 共用 `measure_configured_scores` | 隐式改变旧配置的搜索和 RNG |
| `design/parallel_refinement.py` | 有序 proposal 前缀、预测/Score 交接和单一成员提交者 | 根据 worker 完成速度选择候选 |
| `runtime/session.py`、`model_pool.py` | 资源 owner 的生命周期和兼容模型复用 | 把 CPU worker 数当作模型推理并发数 |

日常配置默认保留既有搜索入口。显式 `search.execution.mode: isolated` 启用常驻
预测和 CPU Score 流水线；省略该字段时保留串行、`continuation` RNG。
并行模式要求 `fixed_request`，其数值证据不能直接外推到旧随机流。
后端须提供实际阶段实现；未分类 callable 继续按完整调用执行。

## 阶段的资源与数据生命周期

通用 `EvaluatorStages` 的 `prepare → execute → finalize` 是后端声明的三段式
接口：`prepare` 可做特征准备与输入转移，`execute` 覆盖完整模型算法，
`finalize` 按后端既有顺序完成归约、dtype 处理和输出物化。它不是所有后端都必须
增加的额外主阶段，也不隐含固定的 CPU/GPU 放置。

AF3 在这条通用接口外有专用的 host 钩子，不应把它们泛化为所有 Evaluator 的
三阶段要求：GPU 请求先在 GPU 容量准入前由 `host_prepare` 完成 CPU 特征阶段
（`af3_features`）；准入后 `prepare` 执行 `af3_upload`，`execute` 执行
`af3_model`，`finalize` 等待并运行 `af3_materialize`，将结果物化到 host 并丢弃
请求的设备数组及 RNG 闭包；随后释放 GPU 容量，再由 `host_finalize` 在 CPU 上
运行可选的 `af3_extract`。CPU 提取只消费已物化的 host 结果；AF3 的这些专用钩子
与普通后端的三阶段接口是不同层次的合同。

1. 通用三阶段请求在 prepare 前取得容量、finalize 后释放。AF3 的专用
   `host_prepare` 在 GPU 准入前运行；GPU 容量从设备 prepare 持有至 native
   materialize，释放后才运行 CPU `host_finalize`。
2. 推理占用只覆盖完整模型 execute，包含 `Pending` 的真实完成等待。
3. GPU prepare/finalize 仍占容量，但不占模型推理槽。
4. 原始 tensor 进入原生 finalize 前不做通用 host 转换。
5. 无 broker 时仍保持完成等待与默认 RNG 串行；不凭空声称已执行容量准入。
6. 设备完成失败时，不把异步 dispatch 当作成功；存在未知设备工作时隔离 owner，
   不自动重发。lease 或容量 reservation 的 `finish` 未获 broker 确认时也隔离 owner，
   保留 broker 围栏并拒绝后续请求，直到 teardown/rebuild；将 `BrokerClosed` 和
   lease 的 `finish_unconfirmed` 状态报告为资源释放错误，而不改成科学结果
   `outcome_unknown`。协议错误应在设备准入前拒绝，健康模型可继续接收正确请求。
7. 已确认模型推理后的 native 物化仍在设备容量/执行槽内完成；AF3 物化后移除
   request 的设备数组及持有 RNG key 的阶段闭包，再释放设备容量。CPU 结构提取
   只消费 host 结果，在设备槽外运行；设备未知完成时隔离，不重放。
8. 阶段记录区分 attempted、dispatched 与 confirmed：准入前失败是已知失败；
   GPU 阶段 dispatched 后的 Pending completion 失败是未知，必须隔离 owner 并保留
   capacity/reservation。只有 inference 已 confirmed 后 finalize callable 同步抛出的
   普通异常，以及 finalize completion confirmed 后的物化或 CPU extraction 异常，才是
   已知失败并 finish 一次；finalize 自身返回 Pending 后的 completion 失败仍是未知。
   已知 GPU lease 在仍处于 lease context 时 finish，防止异常退出路径取消已知失败。
   普通 evaluator 继续使用进程级 RNG fence；request-local 路径须在加载前、后声明一致。
9. Daemon 响应输出和 drain 不依赖 stdout 事件写入成功；输出 telemetry 异常只累积
   诊断计数/类型，不吞掉响应发送错误或改变请求执行结果。

本 checkpoint 的 CPU 控制回放保存在
[`verification/evaluator_unification/cpu-gpu-stage-release/`](../../verification/evaluator_unification/cpu-gpu-stage-release/)：`01_cpu_stage_replay.py` 调用真实 stage/owner 与 daemon output-loop 代码；配对的 `02_broker_release_control.py` 控制 stage/capacity release 断连、owner quarantine、后续拒绝及 immutable `Mapping` 补充。AF3 runner、资源 broker 与 GPU completion 由 doubles 控制；不是原生 AF3 权重或真实 GPU 验收。基础回放覆盖普通/resident/adaptive RNG 声明、pre/post-load 声明不一致、两组独立请求的 native stage 顺序与 payload、CPU owner 链路、known/unknown/predispatch 错误及不重试、lease context 顺序、resident 推理槽先于 CPU extraction 释放，以及真实 socketpair 上 telemetry sink 失败仍发送/排空响应。回放日志同目录保留。它没有验证真实 broker、普通 RNG 并发 fence、真实 GPU 数值/吞吐、完整 daemon accept/drain/handler-close 生命周期；这些仍待验证。

AF3 原生 owner 加载时按配置的可见设备 ordinal 放置权重，并等待放置完成；
每次请求的 seed 在 owner 中创建，seed 与输入转移在 prepare 完成。
结构提取属于 owner 的 finalize，调用方只消费返回结果。显式 GPU 不可用时报错。
公共 RPC 保留原执行路径，但复用同一权重加载函数。

AF3 owner 的 cyclic 配置固定。请求配置不同必须显式报错，不能就地修改共享模型
或回退到未分类调用。需要 cyclic 输入时，在构造 owner 的模型配置中预先设置
`cyclic_asym_ids` / `cyclic_relative_patches`，请求必须与之匹配；不同配置使用不同 owner。
显式配置、输入、权重、seed 和源码身份仍须随科学验收保存。

## Raw、Score 与成员提交

Boltz-1 的 Core 样本用实际 writer 的原生 rank、tokenizer 和 CIF 同源标记；
没有公布的样本 seed 继续留空。RF3 用同一次 native confidence 编译的
atom-to-token、原子标记及 CIF B-factor 校验原生样本。只有可核对的物理标签
才能被 `source: sample` Loss 读取。Boltz-1 使用 mmCIF 时，按需开启
`write_full_pae`／`write_full_pde`；没有写出的矩阵不能用摘要或 0 代替。
原两样本的 GPU 和持久化复验见
[归档恢复台账](06_unified_framework_implementation.md#remaining-archive-restoration)。

显式 [TypedRefinementTrial](../../astrolabe/design/native_typed_trial.py) 可组合
[无 PAE 文件预测](loss.md#default-confidence)、冻结 Score 和现有搜索策略。
预测 owner 在 Raw 发布前计算每个样本的衍生值，保存样本坐标、分数所用标签及
查询覆盖。冷恢复核对原请求和完整 Raw，沿用已交付的 Score 或继续提交成员。
预测已发出但没有完整 Raw 时，仍按下表处理。旧 `RefinementTrial` 保留原请求和回执。

配置型 refinement 现有持久路径如下。对无 PAE 文件的配置型 root 导入，仍需核对
目标 Score 计划是否受源 Raw 覆盖。

串行 durable refinement 使用以下持久轮次：

```text
prediction → RawPredictionReceipt
score      → ScoreReceipt
measurement → BranchMember
```

`ScoreReceipt` 包含 `request_identity`、`raw_scores`、`scoring_identity`、
`measured_scores`、`measurement` 和 `after_rng`。串行 owner 的请求身份由
job、prediction blob、protocol 和 output 共同计算；worker 回执使用其父请求
`_request_hash`。并行 owner 先校验原始任务、raw、Score 和 sidecar，再生成
采用 durable 请求身份的不可变回执，保留原 worker 回执。此转换不重新评分，
也不改变评分后的 RNG；未经校验的不同命名空间回执不能直接互换。

评分恢复独立的 `Scores` 和候选上下文，调用原 `LossEngine`，不改变
loss 注册顺序、归约或表达式。成员提交核对 Score 的请求、raw 和 protocol，
恢复评分后的 RNG，不再加载 evaluator 或再次计算已完成评分。

| 中断位置 | 必须保留的行为 |
| --- | --- |
| 预测已发出、无完整 raw 证据 | unknown，禁止自动再推理 |
| raw 完整、Score 尚未发出 | 从 raw 进入 Score，不重复推理 |
| Score 已发出、终态不明 | 串行 Runtime 保留 unknown，由原 owner 核对 |
| Score 完整、member 尚未提交 | 使用 ScoreReceipt 提交，不重复评分或推理 |
| worker 的 raw 完整、私有 CPU Score 失败 | 核对 raw、sidecar、请求与进程锁后，允许只恢复 Score |
| 任一身份、blob 或 sidecar 不匹配 | 拒绝消费，不将其当作成功结果 |

worker 的“不重复评分”以完整 `.score.json` 发布为界。发布前中断时，既有
恢复路径从完整 raw、原预测 RNG 和冻结评分上下文重新计算私有 CPU Score，
不会重推模型。这不同于串行 Runtime 对已发出 Score 的 unknown 围栏；
不支持带外部副作用的评分回调，也不能声称每次 CPU 计算在所有故障窗口内至多一次。

本批 durable owner 版本为 `astrolabe.native-refinement-recovery/v2`。
旧 codec 内容仍由既有读取器解释，但旧运行不能跳过 owner/protocol 核对而直接续跑。
历史科学输出和失败回执保持原身份。

## Runtime 调用账本与轨迹检查点

`Runtime` 只为显式指定 `root` 的实例写持久记录。普通 native 流程默认构造
`root=None`，其 Runtime attempts 和 DataStore 只在当前进程存活；
`ControlRun(runtime=None)` 也不提供跨进程恢复。普通轨迹只有选择
`recovery.mode=durable` 时才使用 `OUT/.trajectory/journal.sqlite`。其它调用方
是否持久，取决于其 owner 是否向 Runtime 提供持久 root，不能从输出目录或
`execution.json` 是否存在推断。

普通轨迹的首个 evaluator 调用使用 `native_prediction/0` 这一稳定轮次。Runtime
先冻结请求、输入清单、组件身份、付费边界及 RNG before，写入 `reserved`；
派发前先提交 `issued`。Sequence evaluator 返回后，Runtime 保存 typed result 和
`RNGReceipt(before, after, protocol)`，再把 attempt 提交为 `completed`。恢复时，
相同轮次和请求读取原 result，并恢复 after RNG，不再调用 evaluator。

attempt 状态的含义如下。

| 状态 | 含义和下一步 |
| --- | --- |
| `reserved` | 请求与预算边界已固定，外部调用尚未派发。相同绑定可以继续派发。 |
| `issued` | 派发前已持久提交。尚无可验证终态时，不得再次发送。 |
| `failed` | 原 owner 按其错误合同确认调用已终止。再次进入只返回 `RecordedFailure`。 |
| `unknown` | 超时、断连、中断或终态记录失败使外部效果不确定。Runtime 拒绝重发，保留原预算占用。 |
| `completed` | typed 结果与匹配的 RNG receipt 已提交，可按原请求重用。 |

`issued` 与 `unknown` 不同。`Runtime.inspect_attempts(ROOT)` 是公共检查入口，
直接读取已提交的真实状态，所以可在关闭模型 owner 后检查持久运行。`Runtime.attempts()`
用于活动 Runtime 的恢复控制，会把尚未完成的 `issued` 投影为 `unknown`；
下一次相同请求还会把磁盘状态提交为 `unknown` 并抛出 `OutcomeUnknown`。
该方法用只读事务打开 journal，不执行 owner 操作或修改 attempt 行；它按注册 codec
读取关联 payload，不需要构造执行 owner、模型或组件。

`Runtime.reconcile(attempt_id)` 只调用该 attempt 所属组件的 `reconcile`。
组件必须返回同一 attempt 的 `Reconciliation`；其 owner proof 必须匹配原 binding。
完成或失败证明还必须携带与原 before、当前 scientific contract 匹配的 RNG receipt；
完成证明必须引用可按该组件 result codec 解码的 result。缺少或不匹配的证明拒绝
更新 attempt。Reconcile 只核验 owner 已观察到的终态，不调用 evaluator 或 mutator。
没有 reconcile owner 或没有匹配证明时，非终态仍被围栏：原始磁盘记录可以仍为
`issued`，活动 Runtime 会将其投影为 `unknown`；不会重发请求，也不会退还预算。

`journal.sqlite` 中的 `attempt` 行只负责组件请求身份、付费边界、状态、结果引用
与 RNG 收据。`checkpoint` 行另存 `trajectory/initial`、`trajectory/state/<digest>`
等恢复边界；候选 checkpoint 保存已接受候选、Decision 历史、stage 引用、proposal
供给游标和可恢复的 Mutator 状态。checkpoint 让搜索控制从已接受状态继续，attempt
让科学调用避免重复或回收原结果。两类记录由 Runtime 写入同一 SQLite 文件，但
职责不同。请求准备时的 `preflight` 只保存在活动 Runtime 内，并在恢复时从当前
组件合同重新计算，不再写入没有读取方的 checkpoint。

`control_journal.py` 保存更高一层的 policy 状态、pending request 和 Trial 结果/RNG
回执。它处理 ask/tell 之间的中断，不替代 Runtime 的 component attempt。普通日志
用于人读诊断，不证明调用是否发送或完成。`execution.json` 是终态摘要；每条
attempt 记录都包含 component、boundary 和 status。只有 Runtime 有持久 `root`，且
记录身份能匹配 `runtime.attempts()` 返回的持久记录时，摘要才会附上 attempt ID、
work ID 和 call 名，并以持久记录的状态覆盖摘要状态。`root=None` 的进程生命周期
运行不写这些 ID。原记录状态为 `failed` 且带有错误文本时，摘要会附上 `error`。
显式重新评估记录会附上 `recovery`、`result_source=explicit_reevaluation` 和
`budget_charge`。该摘要不是恢复授权。`execution_audit.json` 记录评估
invocation、stage transition、cache reuse 和观察错误，也不是精确恢复账本。
不要从日志或 audit 推断 issued 请求可以重发。

## 测试与验收标准

需要验收 Runtime 账本时，先运行 typed CPU owner 生命周期探针，再运行真实
Sequence evaluator 和现有 trajectory owner 回放；后者不构造替代搜索循环。
为避免覆盖证据，两条命令都要求各自输出目录尚不存在。

~~~bash
python -B scripts/validation/runtime_journal_replay.py /tmp/runtime-journal-replay
python -B verification/runtime_recovery/trajectory_replay.py run /tmp/trajectory-replay
~~~

第一条命令使用有限 CPU FunctionOperation 检查完成结果与 RNG 复用、已确认失败、子进程在 owner 回执后中断、
issued 到 unknown 的状态迁移、owner binding 校验、未知调用预算，以及内存 Runtime。
第二条命令通过公开 astrolabe run 入口比较无中断与中断恢复的接受状态、分数、
RNG 和 CSV。它还检查完整结果复用、显式重评、恢复过程再次中断及 unknown 不重发。
两条命令写入新建的 scratch 目录，不运行单元测试或哈希测试。

需要查看现有 durable run 的真实 Runtime 状态时，调用公开检查入口：

~~~python
from astrolabe.design.runtime import Runtime

attempts = Runtime.inspect_attempts("OUT/.trajectory")
for attempt in attempts:
    print(attempt.identity, attempt.key.work_id, attempt.key.named_round, attempt.status)
~~~

该方法读取已提交状态，且不构造执行 owner。issued 会保持为 issued；
运行中的 Runtime.attempts() 则将该状态投影成 unknown，供恢复控制使用。

以下是既有 CI 和恢复检查清单，不代替 [E0–E4 下游验收](#evaluator-downstream-acceptance)；任务禁止单元测试或哈希测试时不运行相应清单。

验收触发规则见[开发指南的验收配置](../developer_guide.md#validation)。
持久 prediction 和 Score 共用的 `Runtime.call` 另由
[`verify-runtime-recovery`](../../.agents/skills/verify-runtime-recovery/SKILL.md)
检查已发出工作不自动重放、预算不退还。
运行 `python scripts/validation/verify_runtime_recovery.py --self-test`。
该形式模型不覆盖 ScoreReceipt 内容、member 提交或科学数值，仍须执行下表测试。

| 测试文件 | 验收标准 |
| --- | --- |
| `tests/test_evaluator_stages.py` | 内存和推理占用生命周期分开；Pending 完成前不 finalize；错误释放或隔离符合合同 |
| `tests/test_evaluator_runtime_stages.py` | 调用真实 AF3 factory 和 adapter、使用 vendor doubles；保持原始输出类型，错误协议不准入且健康 owner 可继续 |
| `tests/test_inference_pipeline.py` | 真实线程池、Pending 生命周期、错误传播与 RPC 响应；等待服务的 `service_ready` 后调用，socket 出现不代表权限设置已完成 |
| `tests/test_af3_execution_boundary.py` | 实际 wrapper 的设备选择、权重放置、seed 转移和结构提取边界；synthetic devices，不加载权重 |
| `tests/test_refinement_worker.py` | 实际 spawn、候选/路径/RNG 隔离；raw 与 Score 分离；损坏和 unknown 不导致重新推理 |
| `tests/test_native_refinement_recovery.py` | 各完成点 crash/resume 与不中断路径的候选、成员、分数和最终 RNG 相同；错误 Score 身份拒绝提交 |
| `tests/test_configured_refinement.py` | 实际配置 wiring、完整候选分配、科学配置与资产变更拒绝、已有回执恢复 |
| `tests/test_resource_admission.py` | 真实本地 broker/RPC 与合成设备采样下的容量和清理合同 |
| `tests/test_parallel_refinement.py` | 乱序完成、有序提交、评分身份转换、raw 恢复与不重推 |
| `tests/test_design_data.py`、`test_design_runtime.py` | 编码校验、损坏数据、日志回滚与进程中断 |

这些文件由[同一验证入口](../../scripts/validation/release_cpu.py)分层执行：

```bash
python scripts/validation/release_cpu.py -q                    # 发布 CI / just test-cpu
python scripts/validation/release_cpu.py --suite execution -q  # just test-execution
```

发布清单包含阶段合同、资源准入、SC 和持久化的 CPU 检查，不要求模型安装。
execution 是发布清单的超集，补充 kernel、并行 worker、持久恢复、配置 wiring、
模型复用、RNA adapter、日常启动和 AF3 回归。
execution 需既有科学运行时及 Torch、AF3 依赖；后端缺失引起的 skip 不是验收通过。
两套清单均透传 pytest 参数和退出码，`--collect-only -q` 可核对实际选择。

允许运行发布检查时，改动共享核心按开发指南选择相应清单；缺依赖、历史 fixture
缺失和未通过项单独记录。真实后端验证必须使用同一科学配置、输入、权重和 seed，
经公共 `astrolabe run` 入口比较预测、分数、选择、RNG 和恢复产物。
本页描述验收标准，不将源副本的旧 GPU 测量转述成本树已通过的结果。

### 运行环境和证据保留

CPU 执行测试使用 Unix socket、进程锁、SQLite 和真实文件同步。
在计算节点运行时，为每次检查分配独立的节点本地临时目录；容器内的
`/tmp` 也须指向该目录。共享目录用于保留日志和 JUnit。改变临时目录后重跑
受影响的完整清单，保留原失败；一次定向重跑通过不能证明间歇失败的唯一原因。
不要通过放宽超时或删除断言取得成功结果。

`test_gpu_v5_persistent_checkpoint_rehydrates_proposal_report_ids` 读取已有
`outputs/rna-archived-gpu-acceptance/gpu_v5/recovery/configured-output/001_seed_67101/.framework`。
独立工作树通过只读挂载使用经过内容核对的完整副本，包含 journal 及其引用的 blob。
挂载必须覆盖实际运行该测试的每个容器。只有空目录不构成 fixture；缺失时记录
未验收，不能生成一个替代的“历史”运行。检查前后确认原始数据没有变化。

真实 AF3 对照同时设置 `save_all_samples=true` 和持久的
`raw_model_results_dir`，否则成功后的临时目录清理可能移除样本证据。
记录每个样本、排名、选中结构、Score、RNG 和恢复结果；只比较最终总分不充分。
当前 AF3 prepare 在 CPU 上建立 seed，GPU 验收环境须同时提供 CUDA 和 CPU
JAX backend。容器、JAX、JAX-Triton、Triton 及只读覆盖依赖共同定义运行环境；
使用兼容覆盖层取得通过时，不能将其记作原始镜像也已通过。

## Evaluator 统一迁移台账

仍需实现或验收的条目见[未完成事项](10_evaluator_unification_remaining.md)。

基线：`34f498b0b1e784ab82cb34f55edc0dc0acdcab25`，本工作树开始时与本地
`origin/main` 无差异。范围以 `EvaluatorRegistry` 的运行时条目为准，包括
共享 RNA factory、Mol-1 别名、生成结构、Rosetta、无模型对照。已知基线证据：
`/tmp/astrolabe-evaluator-docs.2fJTFE/main-34f498b.log` 的 Dummy CLI 完成；
`/tmp/astrolabe-evaluator-merge.IWGFv2rd` 的 Uplift 公开回执记录了 ESMFold2
daemon 和 AF3 恢复。历史验收不算本修改后的 GPU 验收。

| 阶段 | 假设与可观察的通过条件 |
| --- | --- |
| A. 固定基线 | 用 registry 的运行时名称确定范围；读取源回执、配置和可用环境；复跑同条件 CPU CLI 作为选样/接受对照。 |
| B. 定纵向合同 | 对照路径从 `CoreInput` 经现有注册 factory、条件投影到既有 `evaluate`，返回旧分数与新的样本证据。必需条件拒绝时未进入模型，返回的可选跳过列表可审计；不更改候选序列。 |
| C. 迁移原生路径 | 用 AF3 全 seed/sample 的原始证据与 legacy 首 seed 的数值对照，核实选中结构归属；随后检查每个注册 factory 的实际投影、证据轴、执行模式和特殊能力。不把适配器声明视为模型运行。 |
| D. 准备与执行 | 一次常驻初始化后连续兼容请求；保留请求/响应身份和已发出请求的失败围栏。报告全量与复用准备的实际耗时、候选值变化后的失效，以及执行段租约；设备没有即时准入时不排队。记录不能因长度相同而复用的特征；编译由后端按真实 tensor 和静态签名验证，而不是复用预测结果。 |
| E. 复核 | 对照相同输入、后端、权重、精度和 seed；核对输出、分数和接受行为。逐项和逐后端区分通过、拒绝与未验证；未验证不能计为通过。 |

两种边界：将所有归约改由一个新输出类型驱动，或在现有 factory/adapter 旁增加
类型化观测，不让观测主导旧归约。选择后者。保留 `Scores` 和旧公开入口，
避免给首 seed 的置信分数和跨 seed 的胜出坐标制造错误对应，也避免变更原 RNG
顺序和持久回执。新接口复用现有输入对象和模型所有者，不加模型 registry。
准备缓存是内容和准备依赖问题；编译复用是执行签名问题。两者分别验收。

### 实施验收

本轮输出与回执根目录为 `/tmp/astrolabe-eval-unification.1R42jS0z`（下文
`$E`），f102 节点本地，原有归档只读。独立的 ESMFold2 GPU 回执在 f101
的 `/tmp/astrolabe-esmfold2-unification.9cPbS7xt`。开发决策见
[决策记录](09_evaluator_unification_decisions.tsv)，主要实测数值保存在
[`verification/evaluator_unification`](../../verification/evaluator_unification/)。
各级证据不可互换：
CPU 原生准备不等于模型推理，已归档预测重放不等于新后端实跑。

| 项 | 通过的边界及对应证据 | 尚未验收或明确拒绝 |
| --- | --- | --- |
| 1. 输入 | 统一输入、条件与必需/可选检查；AF3 CPU 原生特征中保留 SG–CCD 键和 CCD 环闭合，对特定链屏蔽 MSA/template 特征，候选序列及相同序列的另一链不变。Chai-1、Boltz-1、Protenix、Mol-1、OpenDDE、RF3 的投影见矩阵。 | 不把 learned CONTACT 冒充数值距离，不把循环相对位置编码冒充成键。AF3 原生管线丢弃多肽首尾共价键，所以 Core 拒绝；原生组合为何拒绝写在适配器和回执。 |
| 2. 输出 | AF3 原生双 seed × 双样本交付及适配器重放：胜出 CIF 是 18/0；旧数值只归约 seed 17 的两个样本。Core 保存 4 个身份，路径按原生实际物化为 1 或 4。每样本有 168 原子 pLDDT、20 残基 pLDDT 与 20×20 token PAE；该归档没有全量 PDE。 | 不为未落盘样本填坐标路径；不把只按 token 排列的矩阵标成残基矩阵。部分模型没有可复查的多样本原生归档。 |
| 3. 接入 | 复用一个 `EvaluatorRegistry`。新注册必须声明输入/条件、模型执行方式和编译或融合；构造检查真实常驻进程和阶段元数据。CPU 通过当前 Sequence factory 的 Core 正常路径、必需拒绝和可选回执；Dummy 旧 CLI 同镜像分数表无差异。 | 现有 factory 的兼容模式不做全局强制切换。Core 显式条件不属于旧 v1 耐久预测回执，v1 拒绝写入。主线旧轨迹构造单 seed 的行为未改。 |
| 4. 准备 | AF3 只复用不可变的 MSA/template 缓存条目，固定输入 59 个数值特征数组逐值相同；同长度变更仍改动 15 个数组。RF3 按完整 mmCIF 文本复用不可变源模板原子，按当前候选重写原生 PDB；更改候选或模板坐标均改写正确结果。Protenix 可在相同内容时复用物化文件，变更 A3M 后重写；原生特征和参考坐标仍重新生成。 | 尚未把 RF3/Protenix 的 native featurizer 变成公共缓存；参考坐标生成、native feature cache 以及其余全原子路径未完成全量/复用性能验收。 |
| 5. 常驻 | AF3 同一个进程依次完成四次预测；BioEmu2 从每请求子进程改为默认常驻，两个请求在同一进程成功。相同结构模式的旧子进程与驻留路径四个代表的 153 原子坐标一致。RNA/其他已有 daemon 仍由原来的 owner 执行。 | 未逐后端验证多 worker、崩溃关闭及重复领取。现有显式 subprocess、in-process 和外接路由保留。 |
| 6. GPU | AF3 用一张 RTX 3090 的真实 broker 分开授予容量、prepare、infer 与 finalize，infer 截至实际设备完成。17 次租约均释放，1 个 model owner 已回收；峰值采样 2346 MiB，固定推理上限 1。BioEmu2 文件准备和物理检查位于独立 CPU 阶段，execute 等待 CUDA 完成。 | NVML 进程采样不是单请求峰值校准。未认证同卡多 worker、按已验证显存曲线准入或真实动态 refill；单轨迹不猜后续提案。RF3/Chai-1 等仍有整段原生调用。 |
| 7. 特有能力 | 固定 RF3 在 GPU 前向读取显式 `REPLACE` 写入的配体 `ref_pos`。AF2 带权重对照在首个 recycle 中观测 `initial_prev_pos`，并单独核对 template-only 特征。BioEmu2 传播起点与 RNAbpFlow 二级结构已通过指定权重的小规模对照。 | RF3 原生 `ADD` 只填 `ref_pos_ground_truth`，两组 `ref_pos` 逐值相同，见 `Astrolabe-izo.45`。Zfold 默认 `LM` 模式只向权重传 structRFM 矩阵，`both` 模式仍需实际权重验收。 |
| 8. 编译/融合 | AF3 GPU 同一 JAX 可执行缓存 0→1，然后三次 1→1，四条 20 残基序列的值均不同；CPU 原生上传签名在同 bucket 变化序列不变，40→80 token bucket 才改变。BioEmu2 原生可选编译完成冷/热各一次，物理检查相同但坐标非精确，默认仍关闭。 | 未实测所有后端；未认证跨精度、不同 MSA/template 维度的 GPU 缓存行为。冷/热或融合不能外推为并发吞吐。 |

AF3 的对照固定同一 RTX 3090、SIF、`/models/alphafold3/af3.bin`、模型默认精度、
cuDNN attention、recycle 1、每次原生调用两个 diffusion 样本、seed 17 的
四次旧轨迹评估。基线位于 `$E/af3-trace-fixed-pinned`，候选为
`af3-final`。该轨迹的 input 构造每次只发一个 seed；不同于显式双 seed 的
`af3-native-2x2`。Structset 入库比较的四个 objective 值、父索引和选择
均相同；4 对胜出 CIF 的坐标最大绝对差均为 0 Å，允许误差分别为
`1e-6`（objective）和 `0.001 Å`（坐标）。参见
`final-gpu-numerical-comparison.txt`、`trace-final/model-requests.jsonl`
与两边的 `*.catalog.json` / `*.structset-scores.json`。空磁盘编译缓存下，
单设备固定 one-slot 的完成推理耗时基线首个 32.82 s、三个热请求
1.897–1.905 s；候选首个 33.57 s、三个热请求 1.893–1.898 s。
这些是各一次冷启动，不构成性能回归或提升结论。

另外用同样科学参数、磁盘编译缓存已有的 `execution.mode=resident_serial`
运行 `af3-broker`。同一设备完成 4 次容量、prepare、infer、finalize 加
1 次 load 租约。没有经验证的显存 profile，broker 保守地保留设备余额，
没有据 2346 MiB 采样峰值自动放行同卡并发。日志
`trace-broker/device-leases.jsonl`；公开 run `124a87551a124c0497b7884962b85d7e`。

BioEmu2 同一 RTX 3090，使用预览权重快照
`dd4b0c1b69984b68edcb6200a544213be4d75242`、`bf16-mixed`、TF32
`high`、EDM、seed 17、相同 20-aa 蛋白 `NLYIQWLKDGGPSSGRPPPS`，
每 arm 两个请求，每请求 1 帧。Uplift 公开目录未列出该 legacy evaluator
的坐标，所以由 attempt 公开回执定位显式 raw 输出，比较实际 CIF 和
physicality/representative 回执。关闭编译的常驻路径完成两次 RPC
用时 15.08、13.42 s（不含模型加载，包含 CPU 与 IPC）。开启
`compile_denoiser` 后为 53.64、5.12 s；两帧仍通过物理检查并选
frame 0。与 eager 的 153 原子坐标比较，最大差 0.0481 Å，按坐标分量
计算 RMS 0.00432 Å，不满足本轮采用的逐坐标 0.001 Å 精确对照。
不将一次热请求或配套编译器环境差异外推为加速比例。回执
`bio-uplift-{pinned,head,compile}.catalog.json`，请求计时位于
`bio-{head,compile}/model-requests.jsonl`。

RF3 CPU 模板验证对基线与候选各执行 7 轮，每轮写原候选、同长度
替换、改变源坐标三份模板。第二至第七轮中位数 22.01 ms → 2.37 ms
（每轮三次），候选总计 19 次命中、2 次缺失。三个对应 PDB 均与基线
逐字节相同；两种输入改变也各自产生预期差异。该短模板测量只包括
RF3 适配器的解析和 PDB 物化，不包括 Foundry。AF3 固定 homology
暖态整段 CPU 准备，中位数 85.18 ms → 49.49 ms，各三次，来源与配置
见 AF3 交接说明；不与 GPU 时间相加。Protenix 单链适配器在节点本地
保留同一内容的两个 A3M（每个 301 行序列、8618 字节），基线迭代
间替换 inode 8/8，候选 0/8，落盘内容相同。各 1 次冷调用、
8 次暖调用的转换中位数为 0.176 ms 与 0.068 ms。不包括 native
featurizer、RDKit 参考坐标或模型阶段，也不外推到 Lustre。

Protenix GPU 用同一张 RTX 3090、同一 a13 SIF 和
`protenix-v2.pt`，固定 `ACDEFGHIKLMNPQRSTVWY`、seed 17、bf16、
recycle 1、2 diffusion steps、每次 1 个样本。基线
`52145750e69d4ddc8917952670d9aee7`、同一未改代码的复跑
`7cbc5835f18a47ff9c997abf195e3b03` 和候选
`9d16c88bfbcb4193b149b28ca1ae9b4a` 各交付两个 168 原子 CIF。
候选/基线刚体对齐后的全原子 RMSD 为 0.0781/0.0699 Å，基线复跑
自身为 0.0711/0.0746 Å。两组都没有通过 0.001 Å 的未对齐逐坐标
精确对照，现有样本不足以将差异归因于本改动。候选同一模型 PID 两个
完成推理耗时 3.70/0.668 s，基线为 2.21/0.649 s，各只有一次冷/热；
不作为加速结论。Structset 没有导入这些预测分数，不比较置信度。
三次此前的启动/准备失败保留原回执（CCD 挂载不全或路径未展开），
没有推理请求；完整重跑只修正同一 CCD 和同一 checkpoint 的挂载。

ESMFold2 f101 legacy 验证用原归档的固定 20-aa 链、相同 unpaired A3M、
seed 17、1 recycle、3 diffusion steps、1 sample、ESMC bf16，
既有 Biohub ESMFold2/ESMC-6B 快照
`1ebf0e3481a5184eb6171d40615c79e384b48796` /
`45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`，一张 RTX 3090、并发 1。
Uplift run `858ff221572e446db477502258fb5a79` 交付 1 个 CIF。
Structset 已入库坐标，但没导入预测分数，因此不报告本轮 GPU 分数。

### 2026-12-02 审查续验

| 工单 | 实际入口与结果 | 回执与覆盖范围 |
| --- | --- | --- |
| `Astrolabe-izo.22` | 本地 `main` 的 `c177437`、`1755d30` 接通公开 `Runtime.call` 的显式 typed factory。AF2 单样本 CPU 归档回放读回 v1 无条件输入。v2 恢复读回初猜附件、已应用与已跳过条件、选中 `SampleKey` 和对应坐标。原 Raw 不完整或来自另一有效请求时不能消费，恢复新增前向为零。 | `/tmp/astrolabe-audit-typed-raw-main.4MZbr9Uy`。配置型 refinement 和无矩阵 Raw 仍由 `Astrolabe-izo.3` 跟踪。 |
| `Astrolabe-izo.3` | 显式 [`make_archive_free_af3_operation`](../../astrolabe/design/native_archive_free_prediction.py) 沿用 AF3 的条件投影和原生打分，冷读经 Runtime 保留两份样本的坐标与冻结值。此入口仅在请求暂存区物化 CIF，完整 PAE 在冻结后释放。CPU 回放未写原生置信度文件或 legacy 坐标投影，冷读新增预测为零，缺 Raw 保持 `unknown`。 | `/tmp/astrolabe-audit-af3-archive-operation.sWUiSkFt`。旧 typed 入口对照仍读到两份 7×7 PAE。配置型串行与隔离 Score、成员提交和 root 导入仍待接通。 |
| `Astrolabe-izo.3` | 显式 [`make_frozen_af3_score_operation`](../../astrolabe/design/native_confidence_score.py) 从已提交 Raw 读取指定复合物的冻结查询。每项先在样本间等权平均，再按原发布单位应用调用方给出的权重。`Assessment` 绑定原证据、评分项及权重的版本、置信度计划和历史。 | f102 CPU 两样本对照的整体 pLDDT 为 0.75714286，A→B 全区块 PAE 为 6.25 Å。权重 `(1, -0.05)` 和 `(2, -0.05)` 得到 0.44464286 和 1.20178571。重启后均读原 Score，累计一份预测请求。未覆盖的 12 Å cutoff 和在 10 Å 缺 frame mask 的必需查询分别拒绝。证据 `/tmp/astrolabe-audit-af3-frozen-score.msFD1FKC`。 |
| `Astrolabe-izo.3` | 本地 `main@fe61f2d` 从 `DesignRun` 验收 typed 根和提案子成员。根在 Raw 发布后中断，恢复从持久 Raw 评分并提交。子成员在 Score 发布后中断，恢复用原 Score 提交。缺 Raw 的已发出请求仍为 `unknown`，旧 v1 成员与分数可冷读。 | `/tmp/astrolabe-audit-typed-trial-main.CTLMuEnh`。每次根预测返回两份合成 AF3 样本，根恢复累计一份预测。根加子成员累计两份。具名 Score 回放为 0.3546428571，改 cutoff 时恢复拒绝。 |
| `Astrolabe-izo.3`、`Astrolabe-izo.41` | 本地 `main@a4b656a` 从配置型 `astrolabe run` 分别跑串行和隔离。f102 RTX 3090 使用同一 20 残基合成输入、有效 seed 17、两份 diffusion 样本。两模式的 Structset 目标均为 0.4756802997998893。原隔离回执冷读可验证两份 CIF、各 7 个查询及单链界面置信度的缺失。`7cc3d60` 用仅 Score 的 CPU worker 导入该根，将 pLDDT 权重从 1 改为 2，目标为 1.2023194513730704，模型加载和前向均为零。 | Uplift GPU 批次 `1089ecfc872a46879474aee51ae39b06`、`9a6619807cba482ca401485a2f6f21b7`，CPU 仅根批次 `57bb920f25a44122b9e421314b1cee66`。导入缺少 12 Å 查询时在 Score 前拒绝。证据 `/tmp/astrolabe-audit-configured-frozen-af3.KnEtBolj`。 |
| `Astrolabe-izo.3` | f102 RTX 3090 配置型串行和隔离使用同一合成输入（两个 20 残基蛋白链、seed 17、两份 diffusion 样本）。Structset 目标均为 −0.32375234980332235。冷进程验证两份样本 CIF、每样本 21 个默认查询及附加证据。具名 Cα 接触 PAE 使用 A1–20、B1–19 和 100 Å cutoff。两份样本各覆盖 380 个接触，均值 20.02060425657975 Å。10 Å IPSAE2 的各方向都有参考帧且无合格计分残基，分数为 0。`main@25c3e7c` 从同一隔离 Raw 仅将 pLDDT 权重从 1 改为 2，CPU 目标为 0.35352551322234294，模型加载和前向均为零。改接触 cutoff 到 99 Å 或 B 选区到 B1–18 均在 Score 前拒绝。 | GPU Uplift `2905569ccd3a43f9985809bb808cdd3d`、`93eedb3fa00b474d940db884c1fee936`，CPU 根导入 `5fcc938062cd45d3a43c828afe612bd3`。证据 `/tmp/astrolabe-audit-configured-frozen-af3.KnEtBolj/query-main.cold.json` 及同目录公开 Uplift 和 Structset 回执。 |
| `Astrolabe-izo.3` | 在实际 `scripts/astrolabe run --standalone` 配置型入口，以固定 AF3 原生响应做 CPU 恢复。Raw 后中断只重算 Score 并提交成员，Score 后中断只提交成员，最终根候选及 −6.25 目标与不中断组一致。已发出但缺 Raw 的请求恢复时保留 `OutcomeUnknown`。三个中断场景各首次调用原生边界一次，恢复零次。 | `/tmp/astrolabe-izo3-configured-cpu.YNLlyrHU/receipt.md`。Typed Trial 子成员恢复见 `/tmp/astrolabe-audit-typed-trial-main.CTLMuEnh`。 |
| `Astrolabe-izo.24` | 本地 `main@c88b32c` 的 `run` 和 `run --dry-run` 在初始化前报告 BioEmu2 的隔离共享能力，拒绝 `shared` 和独立 Score 队列。显式 `replicated`、队列为 0 的预演通过。 | `daemon backends --json` 提供同一能力声明。BioEmu2 保留每 worker 一个私有 owner。 |
| `Astrolabe-izo.25` | RF3 的 33 组 CPU 对照在设备交接前逐值一致。相同输入的 MSA loader 中位数由 20.81 ms 到 1.34 ms，完整准备中位数从 3.753 s 到 3.776 s。`main@64d5525` 在 f102 的 RTX 3090 验收固定 Foundry/权重，两次前向复用同一 owner。两次均收到 3×20 A3M 数组，第一次调用原生 loader，第二次由缓存交付。两份坐标的 pTM 都为 0.2794742584，pLDDT 都为 0.7604745429。 | [原生 CPU 对照](../../verification/rf3_preparation/README.md)。GPU 批次 `0fda59546c824fa4b1be3e718b1f61da`，回执 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-audit-rf3-a3m-main.hWLsQhFY`。独立无 A3M 对照连续两次调用原生 loader。现有计时覆盖各一对冷热请求，可验证缓存命中。 |
| `Astrolabe-izo.25` | Protenix v2.0.0 的 Evaluator 在原生配对与 token 映射之前复用逐链 MSA 编码。两链均有 301 行时，原输入复用两条链，单链改序列、A3M 或长度只重编码该链。完整重算与复用的 13 组对照各有 90 个张量、数组或坐标注解，逐值一致。同输入三次暖态准备中位数从 55.45 ms 到 40.01 ms。 | `/tmp/astrolabe-audit-protenix-msarows.RHFecf1O/comparison-final.log`。f102 CPU、原生准备到设备交接前，使用原 CCD；本次未运行权重或测模板复用。 |
| `Astrolabe-izo.26`、`Astrolabe-izo.32` | f102 原 Uplift 批次单 worker 交付 3/3。同卡原批次的两个初始任务在 `evaluation_memory` 前等待约 86 分钟，随后因遥测错误终止，第三项补位并交付。沿用原 RTX 3090、权重、输入、seed 和每任务 8192 MiB 做主线复验。单 worker 交付 4 个坐标，4 项 Beam objective 与原批次逐项一致。两个 Uplift 槽共享一个宿主 broker，内层预算每模型 4096 MiB 驻留和 4096 MiB 工作区。第二项在已有加载时立即被拒绝，第三项补位。第一、三项交付 8 个坐标，8 项 Beam objective 与原单 worker 逐项一致，34 笔租约均释放。 | 原批次 `/tmp/astrolabe-af3-same-card.IKfp1xJI` 已清理。当时读取原队列 JSON、原 Uplift 尝试及遥测故障的摘录保存为 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo26-public-qualification.408fJxW6/original-*-transcript.*`。主线分段复验原记录为 `/tmp/astrolabe-audit-af3-same-card-main.leDH9nuw`。0.1 秒间隔的加载期、评估期进程采样最大值分别为 2302、2346 MiB，原证据路径 `/tmp/astrolabe-audit-af3-phase-envelope.e9mZuuCL/phase-observations.json`。 |
| `Astrolabe-izo.26` | f102 原 RTX 3090、a13 SIF、AF3 权重、三份输入，每槽 8192 MiB 即时准入。共享 broker 串行放行两次加载。两个 AF3 进程的四轮前向完成区间各重叠 11.84、3.99、3.99、4.01 秒，第三条轨迹随后补位。交付的 12 份代表坐标对应原单 worker 的 12 次评估。Beam objective 逐项相等，入选标记相同，USalign 对每对均对齐 20/20 个 Cα，RMSD 显示 0.00 Å。两 owner 在场时设备采样峰值 5159 MiB，51 笔租约全部释放。 | `main` 合入 `befb804` 和 `41cdc7b`。正式候选 Uplift `23e5529beecf487b9da0766d45d8c206`。包含首次前向的窗口内，单 worker 4 次/19.17 秒，双 worker 8 次/27.60 秒。每 owner 去掉首轮后分别是 3 次/7.98 秒和 6 次/14.34 秒。各一批，计时从窗口首次 infer 获准到末次 infer 完成。公开回执及比较保存在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo26-public-qualification.408fJxW6/`。首次试验两边仅完成首轮，候选的浅复制计数故障原回执位于 `/tmp/a26pair.xohOAGOJ`。 |
| `Astrolabe-izo.30` | 本地 `main@5080474` 在 AF3 原生 writer 后为每次 Core 调用留存已物化 CIF。同 step/state 两个受控请求分别读回各自样本和置信度。移走并重写旧 native 和投影路径后，两份 Core 回执仍可读取。 | `/tmp/astrolabe-audit-af3-coordinates.yZVdnmj7/replay.log`。CPU 原生写盘回放。 |
| `Astrolabe-izo.31` | 本地 `main@29dc2ae` 沿用持久 journal 中的原科学身份，从已交付 Score 恢复。公开隔离 Dummy CLI 的自动暂存目录对照与显式目录对照各提交 1 个成员，恢复新增前向为零。改变 seed 的对照在提交前退出。 | `/tmp/astrolabe-audit-raw-scratch.M6gjgBRr`。旧暂存目录保留，源 Raw 可在不同的目标暂存目录导入。 |
| `Astrolabe-izo.38`、`Astrolabe-izo.39` | 分段 infer 和旧式设备运算经同一物理 GPU 准入门。`5538f3d` 的公开 Unix RPC 回放覆盖 43 个场景，26 次即时拒绝都保持原状态。`4d3c629` 在已退出 PID 被 NVIDIA 返回时整次重采，僵尸和回收的 PID 均恢复准入。重复陈旧行或损坏记录继续拒绝。 | 共享门使用受控遥测，见 `audit-device-inference-admission-20261202/outputs-izo38/main-replay.NwlbTh`。退出检测使用真实 `/proc`，见 `/tmp/astrolabe-audit-gpu-telemetry-exit.Ctt0cbN5`。 |
| `Astrolabe-izo.40` | `main@38d62d7` 在 AF3 前向前报告配置数与输入实际 seed 的差异。CPU 原生适配器回放配置 `num_seeds: 3`，实际收到原有的 `[17, 29]` 并交付回放坐标。 | `/tmp/astrolabe-audit-af3-seed-diagnostic.xQsOh7py/main`。旧轨迹从运行 seed 只构造一个值，显式 Core 输入可携带多 seed。 |
| `Astrolabe-izo.42` | `main@32503f4` 经 `uplift run astrolabe` 读取 [`af3_explicit_core.yaml`](../../config/af3_explicit_core.yaml)，每组在 step 0 发出一次 Core 请求。f102 RTX 3090 用原 a13 SIF、`af3.bin`、Triton、1 recycle 和同一合成 20 残基单链。seed 17、18 各交付两份可用 CIF，同组的两次前向由同一 AF3 进程完成。无条件组代表为 17/1，A:2 必需 MSA 遮罩组和 `main` 遮罩复跑均为 18/0。两组旧分数均只归约 seed 17 的两个样本。`main` 原生请求交接的 A:2 有效非查询 MSA 行两 seed 均为 0，无条件 CPU 同输入均为 1。重复 seed 和越界 A:21 在模型交接前拒绝。 | 无条件和遮罩 Uplift 批次 `42c9b0a0662245949a5a979f28d4086e`、`5aa0e589736f4bf59b3072c809c5f921`，证据 `/tmp/astrolabe-izo42-explicit-core.K6ihlgbj`。同一 AstroLabe wrapper 的逐 seed 旧入口对照中，每 seed 的代表坐标逐原子一致，pLDDT 归约一致。与官方 CLI 的旧无条件归档相比，胜出样本不同，四对 Cα RMSD 为 2.19、0.06、2.28、0.86 Å，对齐 18–20/20 个位置。两条 runner 的 GLU 设置不同，偏差来源未单独验证。`main` 遮罩复跑 `3fe372eef260418094e2e96b3ff14ec0`，证据 `/tmp/astrolabe-audit-af3-core-gpu.iYvipcjB`。逐样本指标和轴可从 `native_provenance` 定位，Structset 当前只入库四份坐标，分数索引由 `Astrolabe-izo.44` 跟踪。 |
| `Astrolabe-izo.47` | `main@de9987b` 的运行、预览、Doctor、安装计划共用显式 Core 的配置检查。基线的 dry-run、Doctor、install plan 都接受 `[17,17]`；修改后均报告 seed 必须互异。实际运行在模型启动和新建运行目录之前拒绝同一错误。有效 AF3 预览、缺站点模型变量的计划仍可生成。旧 `profiling_cpu_example` 的三行分数与基线一致。 | f102 即时 CPU 证据 `/tmp/astrolabe-izo47-preflight.PeqbdH0V/final` 和 `/tmp/astrolabe-izo47-main.MgUjzPUA`。链内遮罩的动态范围在实际 Core 绑定时检查。 |
| `Astrolabe-izo.45` | f102 GPU1 同一 Foundry `4010e3e2e`、a13 SIF、exact provider 和原 remapped 权重。20 残基合成输入加 NAG，固定 seed 17、3 recycles、50 diffusion steps。空选区与显式 conformer 各交付 1 份结构。原生 30 个 NAG 原子分别为 `IGNORE` 和 `ADD`，两组模型输入 `ref_pos` 的 15 个 NAG 重原子坐标逐值一致。GPU 复跑确认 15 个重原子的 `ref_pos_ground_truth` 均非零，模板注入和 `ref_pos` 替换均为零。 | 条件与无条件 Uplift `e2e2fff2ba8b45c485590c15caead35d`、`b856f1c16b444c93b48862cfaf7bf138`，额外张量交接 `8aa3262c52e245fd8d17911b3a31456c`。固定 stock 和 exact 模型源码中未发现读取 `ref_pos_ground_truth` 的入口。代表结构的对齐是 19/20 个 Cα、RMSD 1.50 Å，差异来源未隔离。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo45-rf3-core.RghKT4hE`，诊断候选 `5cbfeea`。 |
| `Astrolabe-izo.45` | `main@979b314` 的 RF3 Core 停止声明 typed `groundtruth_conformer`。必需条件在原生提交前拒绝，非必需条件回执为 `skipped`。同一 GPU、同一模型设置下，非必需条件交付的代表结构与未提供 typed 条件的对照均对齐 20/20 个 Cα，USalign RMSD 显示 0.00 Å。 | 拒绝批次 `ce24aa8d1c27446895ab8965b8c4e267`，跳过批次 `6f5b6fc65e9f47f395ca15d0fe2b4e0d`，未提供 typed 条件的对照 `b7be0f4bec19471fb44379d39e8b072d`。诊断使用临时 standalone 适配入口，交付的修复位于公开 Evaluator Core。实际耗用构象的科学路径仍由此工单跟踪。 |
| `Astrolabe-izo.45` | `main@0760371` 接通显式 RF3 配体参考构象替换。f102 RTX 3090 GPU 1、Foundry `4010e3e2e` exact、原 remapped 权重及同一合成 20 残基链与 NAG，固定 seed 17、3 recycles、50 diffusion steps。四组各交付 1 份结构。`REPLACE` 替换 15/15 个配体重原子的 `ref_pos`，重原子两两距离与输入构象最大差 `9.72 × 10⁻⁷ Å`。GPU Pairformer 用转换为 BF16 的坐标计算原子对位移。原生 `ADD` 填入 15 个重原子的 `ref_pos_ground_truth`，与 `IGNORE` 的 `ref_pos` 逐值相同。 | Uplift `05557fcfcd1c42c6b5fb84001d340263`，REPLACE 成功 attempt `70b42db1cd58408c9219de367b871e10`。首次失败原因是原生氢占位，仅重试原条件位置。已提交的隔离 CLI Uplift `9a3f59b`、Structset `e08ba71` 可从 4 份结构各回填 6 个原生标量。主线 CPU 冷读保留 `ADD` 与 `REPLACE` 各自类型，缺参考文件于模型提交前拒绝。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo45-rf3-replace.1zPYNTAo`。 |
| `Astrolabe-izo.46` | `main@077d67c` 经 Uplift 接收 typed mmCIF 传播起点。f102 RTX 3090 GPU0 上用固定 BioEmu2 `0.1.0rc0` 预览权重、单个 20 残基蛋白链、seed 17、EDM、`bf16-mixed` 和 1 ns 的单步传播对照旧 `initial_cif`。两组各产出 1 帧，均通过物理检查。153 个同名原子的起点、两组端点及 typed 原生与公开 CIF 的最大绝对坐标分量差均为 0 Å。 | 旧入口 `cff9b8508dbc4b3eab565c5d0965c9d2`，`main` 复跑 `6b6bfab3877447ca980506771242bc17`。公开结果上 `frame:0` 绑定代表 CIF，布尔物理检查随原生回执交付，Structset 入库 1 份坐标、0 项指标。CPU 预览提前拒绝缺起点、多 seed、seed 冲突和模式错误。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo46-delivery.NHSlNbuQ`。 |
| `Astrolabe-izo.48` | `main@7341dcb` 将必需 typed 条件在提交前的投影拒绝记录为 `failed`，在运行摘要与 Uplift 公开诊断保留原因。RF3 CPU 原生入口复现基线为 `unknown`。同一 `prediction` 阶段的传输对照中，接单后响应丢失和接单后抛出的普通 `UnsupportedCondition` 均仍为 `unknown`，正常响应完成。 | RF3 复验的临时 standalone 入口仅用于诊断。Uplift attempt `ae741a9e6d6d48228837baaf49bb0e79` 和对照见 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo48-core-rejection.d2f3PkQM`。 |
| `Astrolabe-izo.49` | 公开 `Evaluator.evaluate_core` 的 f102 CPU、RTX 3090 GPU1 三臂均使用原 AF2 `4a959ff`、`model_3_multimer_v3`、同一 20 残基输入、seed 17、一条有效 MSA 行和 3 recycles。仅初猜臂首轮距离分箱收到与参考逐元素相同的 `initial_prev_pos`，380 个有序残基对入箱。空条件和仅模板臂的首轮 recycle 坐标全零。仅模板臂在模板张量中看到 99 个参考原子。 | GPU Uplift `94b5e1bdba39413abf84e8129dda4ccd`，3 份代表坐标在诊断适配中转成 mmCIF 并受管入库，每份 167 个原子的坐标、占据率和 B 因子与原 PDB 一致。源码与回执 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo49-af2-first-recycle.Wt9bq9eK`。 |
| `Astrolabe-izo.50` | `main@c912ffe` 提供 ESMFold2 typed standalone。f102 RTX 3090 GPU0 用原 ESMFold2/ESMC-6B 快照、20 残基合成链、同一 A3M、seed 17、bf16、1 recycle、3 diffusion steps。SER 和 SEP 各从一次请求交付两份 CIF。SER 每样本 20 token，A:16 为 1 个；SEP 每样本 29 token，A:16 为 10 个。`plddt`、PAE、PDE 保留原生 token 轴，`residue_plddt` 用 20 残基轴，两个样本均通过 A:16 Selector 冷读。 | Uplift `9705091af7be438b84549ae5b11963d6`，受管入库 4 份坐标。每臂 `diffusion:0` 为代表，`diffusion:1` 有独立坐标。两个样本共享请求级 seed，样本级 seed 缺省。证据 `/tmp/astrolabe-audit-esmfold2-ptm.ZzrUIU3M`，包括实际启动差异和 `main` CPU 预览。 |
| `Astrolabe-izo.51` | `main@bc94d62` 支持配置型 `frozen_af3_region_ipsae2`。f102 CPU 从 seed 17 的两份原生 AF3 样本重放同链 A:1–10 与 A:11–20 的 PAE，用同输入重建参考帧，逐方向与固定 IPSAE2 0.1.13 对照。每个胜出帧各计 10 个残基，四个方向均使用 2 Å `d0`。串行和一位隔离 worker 的 Score 均为 `1.201454713781778`。 | AF3 原归档 `5ee33893d2d746d69fa620ef92eeba12`，回放材料 `/tmp/astrolabe-izo51-region-af3.2WVfZpbH/receipt.md`。仅改 Score 权重从 Raw 冷读得到 `0.5610752444194643`，新增预测 0。改 cutoff 或选区、换代表 CIF 均被拒绝。验证覆盖归档样本及配置型发布、冷读；原归档自身缺参考帧掩码。 |
| `Astrolabe-izo.52` | 启动校验与动态注册使用同一份 RNA 后端目录。用原 a13 环境、RNAbpFlow `e8b1c07`、RNA3DB 权重和 f102 CPU，比对同一条合成 9 残基 RNA、seed 17、50 个时间点的旧配置与 typed 二级结构请求。两臂的原生条件、通道、样本 seed 和 PDB 一致。typed CIF 中 195 个原子的标识及坐标与原生 PDB 一致，最大绝对分量差为 0 Å。 | Uplift 旧入口 `6e946986af68421a98ca2f0cb6e11d43`、typed `2c484e7414904b01b3c6ea4eab369dd8`。typed 回执将投影条件、`Sample_0` 和 CIF 关联，Structset 入库 1 份结构。错链、错长度退出 2，均未派发模型。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo52-rnabpflow-core.Fa0oHsEl`。 |
| `Astrolabe-izo.53` | `main@55650f3` 以 AF3 原生 token 布局及同一样本坐标确认原子名。f102 CPU 对照中，旧 Core 将 36 个 token 折合为 14 个标签并漏掉整条参考帧掩码。修复后收齐 36 个标签，原有 24 项指标的数值逐项一致。f101 RTX 3090 使用原 AF3 权重、seed 17 和 1 recycle 真实交付 1 份混合化学 CIF。PAE 行列和 35/36 个有效参考帧均有对应标签，SEP 有 10 个原子 token、NAG 有 14 个，Mg 是唯一无效帧。 | Uplift `e3c9b6bcc33d4282be37ca2e597fe685`，attempt `9f922d56d97745638bc25acf89d42bac`。Structset 受管入库 1 份坐标，指标仍由公开 `native_provenance` 定位，见 `Astrolabe-izo.44`。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo53-af3-token-labels.ZZfI34BO`。 |
| `Astrolabe-izo.44` | 隔离的 Uplift `a023190` 和 Structset `70bd287` 沿公开 JSON `catalog`、`ingest uplift --managed`、`scores list --by-structure` 和 `selection export` 联调。现有 AF3 的 1 份坐标补 9 条逐样本标量和 3 条独立的首 seed 汇总，BioEmu2 的 1 份坐标补 1 条布尔测量，两批实际筛选各返回 1 份坐标。RNAbpFlow 保留 1 份带 `SampleKey` 的坐标，原回执无可投影标量。旧 Beam 的 12 条测量逐项一致，四批均可无新增导入地重复同步。 | 受控多 seed 对照核对代表坐标与旧首 seed 归约的独立来源。原四样本 typed AF3、ESMFold2 的 OUT 已无法读取，用户接受现有证据。现存两批旧 ESMFold2 各保留 2 份坐标，只覆盖兼容性。候选保留在两工具的隔离工作树。验收 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo44-core-scores.CMeRct75/upgrade.tI6zxR41`，受控对照 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo44-structset-core.13AQWA9o`。 |
| `Astrolabe-izo.55` | `main@fc48325` 让 AF3 Core 样例作为公开任务模板继承基础配置。CPU `run --task af3_explicit_core` 与 `run --standalone config/af3_explicit_core.yaml` 的默认预览内容一致。f101 的实际 `--astrolabe-template af3_explicit_core` 小跑通过初始配置并交付 1 份 CIF。 | 成功批次 `bae1cff251b141e7bf65773b86ff9949`、attempt `9fdf30800e1d46b2a653eea9b1c0d571`。旧模板 attempt `21a436023c814b389f105e6dfb9042cd` 在模型请求前因缺 `mutator.selector_expression` 退出。两次均使用 `.53` 的混合输入和原权重设置。 |
| `Astrolabe-izo.56` | `main@139459e` 增加显式方向的 `frozen_af3_mixed_ipsae2`。使用 `.53` 的同一份 AF3 GPU 样本在 f102 CPU 回放。与固定 IPSAE2 0.1.13 对照，16 个方向中，14 个可定义方向的 IPSAE、iPAE、胜出参考帧、计分单位数和 `d0` 一致，两个以 Mg 为参考的方向都缺少有效帧。SEP 的 10 个原子 token 计为 1 个聚合物残基，NAG 的 14 个原子 token 计为 14 个单位。 | 配置型 CLI 发布冻结 Raw。冷读将表达式改为 `2*IPS15` 后得到 `0.6549418230369741`，推理数为 0。候选复验确认改变已冻结的方向、阈值或区间时拒绝请求，`.51` 的标准蛋白归档继续可读。本次对照有一个 seed、一份混合样本，`d0` 均为 2 Å。证据 `/xcf26/zpzeng/gitrepo/Astrolabe__worktrees/audit-frozen-af3-mixed-ipsae2-20261202/outputs-izo56`。 |
| `Astrolabe-izo.43` | `main@81c10aa` 增加 `frozen_af3_mixed_ipsae2_summary`。在 f102 用 `.53` 的同一份样本对照固定 IPSAE2 0.1.13 的两个方向、计分分母、`d0`、iPAE 和胜出帧。同一 SEP↔RNA token 集合，普通异类对象按类别选择 SEP→RNA，IPSAE 为 `0.13977273719038097`。显式组取 RNA→SEP 的有效最大值 `0.17321167141997001`。Mg 缺参考帧，要求 Mg→蛋白的 iPAE 或双向最小值时拒绝。 | 本地主线公开 CLI 发布冻结 Raw。组成员换序冷读 `2*GroupMax` 得 `0.34642334283994003`，推理数为 0。改变组成员范围拒绝。仅回放一个混合样本，未重新运行 AF3 前向。独立核验和旧 Raw 回放见 `/xcf26/zpzeng/gitrepo/Astrolabe__worktrees/audit-frozen-af3-mixed-summary-20261202/outputs-izo43/receipt.md`。主线回执见 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo43-main-81c10aa.kR37bd4n/`。 |
| `Astrolabe-izo.59` | `main@8ffb9e3` 的 `NativeBindings.scores_for(..., sample_evidence=True)` 在全新 f102 CPU 进程恢复 `.29` 的两份 seed 17 样本给 LossEngine。更换 pLDDT 选区，分项从 `0.90` 到 `0.50`。更换 PDE 左选区或交换方向，原始 `4 Å` 分别变为 `8 Å` 和 `14 Å`。冷读取已有预测，新增 Dummy 推理数为 0。 | 必需逐样本查询拒绝缺坐标或原生列标签。普通入口仍给代表结构，过滤复制后最后一份视图释放即删除临时样本坐标。候选另核对 AF2 v1 与既有 configured CLI。已核对的是 CPU 合成样本的持久读取和旧回执，配置型默认留存另由 `.29` 跟踪。证据 `/xcf26/zpzeng/.cache/astrolabe-verification/izo59.6rGOw20A/receipt.md` 和同目录 `main-8ffb9e3.6xRyaVS1/`。 |
| `Astrolabe-izo.29` | `main@1631027` 的配置型 AF3 Raw 保留样本坐标和可验证的一维聚合物 pLDDT。PDE 默认保留原请求中已声明的有序查询，启用 `search.retain_pde_matrix: true` 才可用独立行列轴重算新选区。两份 seed 17 受控样本经公开 CLI 验证串行和隔离发布、重加权、恢复及根导入。原始 PDE 为 `4 Å`，新选区在默认模式拒绝，在矩阵模式从 `4 Å` 重算为 `8 Å`，反向为 `14 Å`。冷读新增预测为 0。 | 独立回放 `.53` 的一份原生 AF3 样本并从已签发 Raw 冷改选区，A:1 和 B:1 的 pLDDT 比例分别为 `0.82403656` 和 `0.79573967`，均与原生标签和值相符。PDE 留存验收使用受控样本。需未归档依赖的 Selector，例如 HOLE 孔壁，须在新签发的 Raw 上显式保留 PDE 矩阵才可重算。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo29-configured.mKh6EGp4`。 |
| `Astrolabe-izo.78` | `main@bd5b8ba` 在配置型根请求签发前，对已准备的折叠输入校验冻结 AF3 覆盖。f102 CPU 公开 CLI 上，混合 `ABCDE` 缺指定覆盖或 `IPS00` 区间越界时，实际回放和签发回执均为 0。基线缺覆盖时，回放为 0，已留下 1 份签发回执并报告 `OutcomeUnknown`。 | 普通 `AB` 和有显式 `IPS00` 的 `ABCDE` 各一次回放即可发布。后者使用 `.53` 的原生归档。主线用 `1631027` 已发布的 Raw 和其原环境参数冷读，pLDDT 与 `IPS00` 同值，新增 0 次预测。真正已签发但缺 Raw 的受控中断仍报告 `OutcomeUnknown`，冷恢复累计回放保持 1 次。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo78-frozen-af3-preflight.nblqBrfX` 与 `.29` 证据目录中的 `main-1631027-native-af3.eId7qWzc/main-bd5b8ba-*.log`。 |
| `Astrolabe-izo.57` | `main@f4e0480` 的独立 Core 启动入口复用实际执行的样本 Loss 判断。对于适用于当前复合物的实时逐样本 pLDDT，预览、实际运行、Doctor、安装计划均指出同一 Loss alias。实际运行在创建目录之前拒绝。 | 普通运行配置与现有逐样本 Loss、独立 Core 无冲突的三个预览通过。两组既有 ESMFold2 GPU 交付的四份样本再次通过 A:16 Selector。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-explicit-core-loss-preflight.ok0efdpF`。 |
| `Astrolabe-izo.58` | Zfold `LM` 原生准备允许缺少 `ss_path`。f102 CPU 从公开 Core API 复放合成的 9 残基 RNA。未提供旧文件或跳过可选 typed 二级结构时，均向原生几何模型入口发送一通道 structRFM 矩阵，与旧 `ss_file` 对照逐值相同。`both` 有 typed 或旧文件时均交接两个通道，缺二级结构仍拒绝。 | 使用固定原生解析代码和受控模型张量。212 残基裁剪路径在有无旧文件时归约结果逐值相同。错 MSA、旧文件维度不符、必需 `LM` typed 条件仍拒绝。权重前向与 Rosetta 交付见 `Astrolabe-izo.54`。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo58-zfold-lm.GKTT8AzZ`。 |

### 分后端支持、拒绝和未验证

表中“支持”指实际适配器接口和证据级别，不表示任意科学条件通过。
未列为可投影的 Core 条件由能力检查拒绝。分段、同卡并发、模型常驻与
数值等价各有验收范围。表后保留精度和部署固定的原生对照。

| 注册类型 | 支持及核验入口 | 明确拒绝的示例 | 尚未验证 |
| --- | --- | --- | --- |
| `alphafold3` | 原生多聚合物/配体/CCD，AF3 MSA/template、条件屏蔽、可保留的 CCD 键及独立的环编码；原生 prep、四样本归档重放和 GPU 前向、同条件新 GPU 轨迹和 JIT。显式 Core GPU 验证覆盖一个 20 残基蛋白链、两个 seed 各两样本，以及 A:2 MSA 遮罩。CCD request overlay 的原生字典经两个同名定义和空请求核对，无泄漏。 | 被原生删除的聚合物间键、SMILES 的无可靠原子端点键、不消费的核酸 MSA、与 resident owner 不匹配的循环配置。 | 新权重前向仅验证这一项 typed 遮罩。逐样本标量已用 Structset 候选入库，真实单样本及受控多 seed 证据见 `Astrolabe-izo.44`。 |
| `alphafold2` | 蛋白、可用 MSA/template、初猜坐标或 template 和独立的循环位置编码。原生 CPU/GPU 权重对照观察到 `initial_prev_pos` 进入首个 recycle，见 `Astrolabe-izo.49`。 | 不消费初猜/template 的型号、未证实的共价条件和核酸。 | GPU 循环位置编码和实际签名复用。 |
| `rf3` | 蛋白/RNA/DNA 与可投影配体，蛋白 MSA/完整模板、单键；实际 Foundry 输入、模板 cache 和 GPU 权重交付。显式 `REPLACE` 在固定部署进入 `ref_pos`，已用单 CCD 配体核对权重前向。 | 非单键、被过滤的 CCD、无法映射的模板或 ligand。Core 对必需 `ADD` 拒绝，可选 `ADD` 记录 `skipped`。固定模型只读取 `ref_pos`。 | 复杂 MSA/模板条件的 GPU 对照、原生 resident 整段拆分。 |
| `chai1` | 原生 FASTA、unpaired MSA、CCD/SMILES 与原生 pocket、距离上限、键；真实 CPU context、单样本 NPZ/CIF。固定 stock wheel 的 GPU 常驻请求已验证，显式确定性对照见[启动修复与同条件数值复查](#chai-1-启动修复与同条件数值复查)。 | 正下界、不能证明配对语义的 MSA、未声明循环支持的实际 owner。 | Dense 样本轴、原生模板 hits 的通用投影、GPU 拆段与默认部署的 `exact` 资格。 |
| `boltz` | Boltz-1 的 native pocket、键和独立计算的周期/offset；CPU 原生 YAML/dataloader 两个对照和 daemon ready，没有代用 Boltz-2。 | 核酸修改/MSA 和实际 owner 未证实的显式 offsets。 | Boltz-1 新 GPU 数值、多样本归档、首请求外的模型分段时延。 |
| `protenix` | 原生 CPU 读到 pocket/残基距离/原子距离/共价条件、RNA 5MC、循环 offsets；同内容 A3M 复用。SDF 输入经真实原生 atom builder，乙醇三个重原子坐标与参考最大差 `1.43e-8 Å`。同条件 GPU 运行交付两结构。 | 非 Constraint 权重的 pocket/contact，丢弃的 MSA/template；多 conformer 或无可核对原子名的 SDF 键；输入 SMILES 与文件图不一致。 | 数值精确等价未通过，基线也不可精确复现；多样本排名、native feature cache/融合未验收。 |
| `mol1`、`mol-1` | 一套 resident owner，蛋白、可消费的 MSA、SITE/CONTACT/EXCLUSION；归档 base→Constraint→base 上三个具体样本的 1204 原子、152 残基标签核对。 | 数值距离、键/拓扑及 adapter 未能消费的模型输入。 | 此修改后的 GPU 固定条件复跑和融合/并发。 |
| `opendde` | 原生 atom builder 证实 N1–C8，已有 CIF 可回读 335 原子 pLDDT 与 40×40 PAE/PDE。OpenDDE 2.0.0 有 stock CPU/CUDA 常驻实测；1.1.1 served 有同卡 `off`／`exact` 及确定性对照。 | 未消费的约束、关闭时的 MSA、未声明的模板 hits/外部 FILE conformer，以及与模型或 runner 不匹配的 kit。 | 旧 1.0.0 默认设置到 1.1.1 served 的等价资格，以及更宽模型与输入条件下的融合复用。 |
| `esmfold` | 实际 runner 声明 daemon 或 local；蛋白查询、单样本置信度，保留旧归约。 | 不消费的 MSA/template/化学条件。 | 本轮真实权重、序列链接场景及 GPU 复跑。 |
| `esmfold2` | 蛋白 unpaired MSA、PTM、原生扩散样本。显式 standalone 使用 `schema: astrolabe.esmfold2-explicit-core/v1`、一个 `rng_seeds` 值和 `conditions: []`，PTM 写入 `seqs`。SER/SEP 双样本 GPU 对照见 `Astrolabe-izo.50`。 | 独立 paired MSA、未消费的 distogram conditioning、未知 CCD、显式请求种子冲突。 | 其余 PTM、复杂组装以及其他联合扩散样本数缺权重验证。 |
| `rhofold` | 单链 RNA 查询、原生置信度；Amber 前置信度与原预测而非松弛坐标绑定。 | RNA 多链、paired MSA/化学条件。 | 本轮完整后端及松弛轨迹没有重跑。 |
| `drfold2` | 原生 daemon 单链，最终精修结构无模型置信度；双链 CPU 入口前拒绝。 | 多链、RNA 修改、未消费的 MSA。 | 本轮权重与 CPU 精修无重跑。 |
| `numonomer` | 单链与显式实验性多链，保留所选 recycle 和置信度；单链 Core 循环编码投影到原生 topology，不增加键。 | 多链 circular、未消费的配对 MSA、显式 offset。 | 这次新增 topology 的真实模型运行、原生置信度前缀的 GPU 重验。 |
| `zfold` | 单链。CPU adapter 在 `stru_feat_type: both` 下将 typed 二级结构写入原生 `ss_path/ss_fmt`，保留配置 sidecar 和 refinement 路由。 | 默认 `LM` 模式只向模型传 structRFM 矩阵，必需 typed 二级结构在提交前拒绝，非必需条件标为 `skipped`。多链、paired MSA 或重复提供二级结构来源也会拒绝。 | `both` 模式的原生权重前向和 Rosetta 交付由 `Astrolabe-izo.54` 跟踪。 |
| `rnabpflow` | 单链或显式实验性多链，CPU 双链归档重放保留多个 native seed 与样本。typed dot bracket 经原生 CPU 解析，并在固定权重的一条 9 残基单链上通过真实对照。NPY maps 走原接口。 | 链次序/长度不相符、重复条件来源、paired MSA。 | typed 多链的权重和交付复验、GPU 资源和冷暖。 |
| `bioemu2` | 默认 resident、显式旧 subprocess；查询 MSA、传播起点或结构/平衡采样；真实 f102 两请求和逐帧物理检查。typed 传播起点经 CPU 映射及 GPU 单帧权重对照，公开结果带原生帧 ID、布尔物理检查及可用坐标。 | 非蛋白、修改、不可映射的传播起点、未消费的 MSA/template/bond。 | 多帧 typed 交付、两 worker 同卡、精确编译等价。 |
| `generated_structure` | 既有生成坐标，保留未复折叠语义；已交付 CIF CPU 重放及条件拒绝。 | 不使用的预测条件、置信度。 | 不适用 GPU 模型；不同生成器的资产认证不在本轮。 |
| `rosetta_crystal` | 保留参考态、重复号和原生评分；只给写出的重复附坐标，不把跨重复归约归给单一样本。 | 不消费的推理条件和 AF-style confidence。 | 本轮未重跑原生 Rosetta 数值。 |
| `sequence` | 同一 registry 的受控 factory；显式 Core 正常、可选跳过、必需拒绝已复验。 | 预测条件、置信度。 | 无 GPU 模型。 |
| `dummy` | 同配置、同 SIF 的 CLI 烟测分数与基线一致。关闭结构生成时，结果没有坐标路径。 | Core 不为烟测数值生成真实置信度或样本。 | 无 GPU 模型。 |

适配器证据入口位于 `$E/af3-source/.af3-cpu-evidence/HANDOFF.md`、
`$E/conditioning-source/.conditioning-evidence/handoff.md` 和
`$E/reference-source/.reference-{rf3,af2}-review.*/review.log`。
公开目录与 Structset 入库、实测对照使用不同回执；原生 AF3 个别详细
置信数组不被 Structset 自动导入，重放用公开 catalog 指向的具体附件。

## OpenDDE 2.0.0 原生常驻验收（2026-12-02）

`model_name: opendde_v2` 显式选择 [OpenDDE 2.0.0](https://github.com/aurekaresearch/OpenDDE/releases/tag/v2.0.0)
（`19bd569566c62e19879f1fd7cf77b55490336b69`）和
[manifest](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/opendde/config/model_manifest.json)
登记的通用 `opendde_v2.pt`。官方 Hub revision
`e37b53cd1a703bb96a51daa48981126721768369` 上的权重为 2,043,703,343 bytes。
常驻路径保留现有输入投影，用原生 `build_predict_config` 建立
`InferenceRunner`，再由同一实例通过 `run_jobs` 处理各请求。worker 启动时
固定 `OPENDDE_KERNEL=0`。

f102 上通过 Uplift `direct --cpu` 调用真实 Astrolabe CLI。输入为单链
`ACDEFGHIK`，两步不改序列，实际投影的 `modelSeeds` 均为 `[17]`。
每次请求使用 FP32、1 recycle、3 diffusion steps、1 sample，不运行
MSA/template 搜索。父进程设置 `OPENDDE_KERNEL=auto`，两次请求均成功，
worker PID `2313649`、`loader_count=1`；交付 1 个 Uplift 任务的 2 个 CIF。
Structset 受管入库确认 2 个结构。后续导入的逐结构分数均为 pLDDT
0.9020154572（0–1）、pTM 0.0350901484、iPTM 0、全局 PDE 0.0404310256 Å。

证据目录为 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-v2.vIjZOtvY`。
Uplift run ID `24cb25ecb7ce4e548b260c8c526bf2f8`，attempt ID
`94d0df0ab29943a489fbb5922567c669`。复核 `smoke.yaml`、`run-status.json`、
`run-catalog.json`、`model-request-trace.jsonl` 和 `structset-batch.json`。
`doctor-v2_*.json` 和 `plan-v2_*.json` 显示 v2-only 任务检查 v2 解释器和
权重。`doctor-v1_v2_mixed.json` 确认混合任务的 v2 解释器和权重，并报告
缺失的 v1 checkout 和权重。
`negative-kernel-1.log` 记录显式启用插件被拒绝。

从本地 `main` `316ed28` 在 f102 RTX 3090 GPU 0 复跑 stock CUDA 路径。
父进程沿用 a13 SIF，子进程使用 OpenDDE 2.0.0、CPython 3.12.12 和本机
PyTorch 2.13.0+cu126。原 CPU 批次为 PyTorch 2.12.0+cpu。两步实际输入
JSON 分别与 CPU 批次逐文件一致，沿用同一权重、seed、采样设置和 FP32。
Uplift `local` 使用 `shared/no-wait`，准入时 24125 MiB 空闲，预留
23552 MiB。重试前两次分别发现容器缺 CPython 3.11 的 JSON Schema
扩展及 CCD 符号链接的目标挂载，均在推理前退出。修复这些依赖后，严格
`doctor` 及推理均通过。

成功的 attempt `ffa853b9699c4492b6eb208ffff042fe` 交付 1 个 Uplift 任务的
2 个 CIF。两个请求在 `cuda:0` 复用 PID `2488458` 和一次模型加载。
加载耗时 19.27 秒，首次和后续 `execute.run_seconds` 为 33.72、0.78 秒，
各观测一次。两个 GPU CIF 仅请求 ID 不同。Structset 读到两份 GPU
结构的 pLDDT 均为 0.9028030396（0–1）、pTM 0.0350400917、iPTM 0、
全局 PDE 0.0637357175 Å。CPU 和 GPU 分数有差异，本轮验证范围为
stock CPU 和 CUDA 路径的通用单链预测及常驻复用。

GPU 证据和两档的 Structset 评分保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-v2-cu126.Jn0rcpi4`。
GPU run ID `f5c8086233764f5f92680b235a20e2be`。复核
`smoke-stock.yaml`、`runtime-stock-assets.json`、`run-attempt.json`、
`run-catalog.json`、`model-request-trace.jsonl`、`gpu-structset.json`、
`gpu-scores.json`、`cpu-scores.json` 和 `gpu-cif-requests.diff`。

<a id="exact-provider-gpu-qualification"></a>
## 常驻 Evaluator 的 `exact` GPU 验收（2026-12-02）

kit 固定在 `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`。本轮沿用
`Astrolabe-izo` 的运行记录与合成单链输入。Uplift 的 `status --attempt`、
`catalog`、常驻请求 trace、USalign 表及 Structset 数据库保存在 f102
`/tmp/astrolabe-evaluator-exact.E64Mum`。原始模型默认值与生产配置照常使用。

| Evaluator | 已核验的真实入口和结果 |
| --- | --- |
| ESMFold2 Full | TY3 H800 GPU 4，用同一 65 残基单链、Biohub ESMFold2 和 ESMC-6B 快照、`fused` 无分块、seed 17、3 recycles、50 diffusion steps、1 sample。`off` 和 `exact` 各交付 1 份，attempt 分别是 `62e565137f994e119e2a6cc3952c2b84`、`84550f50e51d49f7b898736435e996d4`。`exact` 报告 `configured`。USalign 对齐 65/65 个 Cα，RMSD 0.14 Å。两组整链 pLDDT（0–1）为 0.460680、0.460635，pTM 为 0.190234、0.190118。同卡 `off` 重跑相差 0.09 Å。GPU 6 双请求对照两对 RMSD 都是 0.01 Å，`off` 两个固定 seed 请求自身相差 0.00 Å（USalign 精度）。两组各复用同一 PID 和 model ID。首个/后续请求往返耗时为 8.78/1.64 s（`off`）、4.43/0.59 s（`exact`），每档各 1 次，均从 worker 就绪后计时。attempt `8a7a44d8b4e74487af1bd2198e94f817`、`b24d7757f14a403e9945c33d986b5fea`。 |
| Protenix v2 | 在 TY3 同一张 H800 GPU 6 上，修正 CUDA 初始化时序并核验 sampler graph 和 `pred_release` 安装后，`exact` 显示 `applied`。两组使用相同的 65 残基单链、任务 seed 17、3 recycles、50 diffusion steps、每请求 1 sample，各交付 2 份结构。`off`/`exact` 的对应 Cα RMSD 为 1.49/0.31 Å，均对齐 65/65 个 Cα。两步整链 pLDDT（0–1）分别为 0.517603→0.521647、0.554096→0.555185。两组各 1 个 PID、1 次加载和 2 次成功请求。加载耗时 69.71 s（`off`）、35.71 s（`exact`）。`infer.run_seconds` 的首个/后续请求分别为 6.52/3.64 s（`off`）和 15.11/5.05 s（`exact`）。每档耗时各 1 次。attempt `45c644b366f04f76a27f7620706a2f06`、`af27a37ad11b4f8e907918034d3ac89f`。runner 修复保留在候选 `537989d`。 |
| RF3 | f102 同一张 RTX 3090，固定 Foundry `4010e3e2e` 与两套解释器，共用原 `rf3_foundry_01_24_latest_remapped.ckpt`。同一 20 残基单链、任务 seed 17、3 recycles、50 diffusion steps、每请求 1 sample。`off`/`exact` 各交付 2 份结构，attempt `30929735960c4a6c9d82cb5fd497cfbd`、`e3ffc2e1c2e64ce29aed60f3ac5d06ab`。`exact` 通过 graph 和 FPF 激活检查。两对 CIF 内容仅写入时间不同，整链 pLDDT 均为 0.7597895872，pTM 均为 0.2816172242。首轮首个/后续 Evaluator 调用耗时为 44.26/10.21 s（`off`）和 88.98/8.03 s（`exact`）。编译缓存已有的追踪复验重复得到相同坐标和分数，两组各 1 个 PID、1 次加载、2 个请求，请求往返分别为 43.59/12.29 s（`off`）和 36.47/7.28 s（`exact`）。每档各 1 次。追踪 attempt `77689bf5e2934a988cd968d2bb271539`、`fa0f3c0d08fa402f908dea9b3095e54c`。证据在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-rf3-exact.ugDp0W`。 |
| Chai-1 | f102 RTX 3090 上，固定 stock wheel 的 `off` 用同一个 PID 处理两个 20 残基单链请求，均交付，attempt `e84bd86d6f194ab482359b4365a5c13f`。stock 每次请求加载组件，trace 证明 worker 复用。`exact` 在 Astrolabe 将 kit 调用提前后仍拒绝 `alloc`，因为 kit 的 GPU 检查先调用 `torch.cuda.get_device_properties(0)`，attempt `ab8de14672a14101adb9dcb3cfb3556a`。stock 对照修改保留在候选 `1bfbfa7`。 |
| 原 AF3、Boltz-1、ESMFold v1、OpenDDE | 本地 `main` 的真实 CLI 均在加载前拒绝。当前 AF3 用已授权的原生 `ModelRunner` 与权重，kit 用 OF3-converted P2。Boltz-1 用 `boltz1_conf.ckpt`，kit 用 Boltz-2。ESMFold v1 和 ESMFold2 属于不同模型家族。OpenDDE 用 vendored `266ce4c` 和分段 forward，kit 固定 OpenDDE 1.1.1 的 served runner。 |

置信度由 Structset 的表映射从交付的 `scores.csv` 按轨迹步读取。ESMFold2 和
Protenix v2 均测得数值差异，现有样本不足以建立原生随机波动范围。kit 发布的
确定性配方另有适用条件。RF3 的结果适用于固定 Foundry 环境和已测单链。
合入 `3ad822e` 后，从本地 `main` 的 `28718d4` 复跑 RF3 `exact`。
attempt `4a945534b04b4158977c462a26535f45` 在同一张 RTX 3090 交付两份
CIF，与带 trace 的 `off` 对照仅写入时间不同，pLDDT 和 pTM 同值。
两个 `configured` 请求共用一个 PID 和一次模型加载。

从本地 `main` 的 `61eb48d` 复核 16 个其余注册入口。无 GPU 的真实 CLI 对
4 个模型或 runner 不匹配的后端、8 个无同模型 kit 的后端及 4 个无神经推理的
入口分别返回对应的启动拒绝。OpenDDE 的既有安装实际加载 `1.0.0`
（`266ce4c`），固定 kit 的版本检查要求 `1.1.1`。f102 的常规 Foundry 工作树为
`e760139`，RF3 GPU 验收使用独立固定的 `4010e3e2e` 环境。拒绝记录与 kit
版本检查在 `/tmp/astrolabe-evaluator-exact.E64Mum/main-compatibility.C4NkiO`。

本地 `main` 的 `e479df7` 复验挂载了原 AF3 权重目录及 OpenDDE 的原解释器、
源码和权重目录。两个 `astrolabe run` 启动检查均只报各自的 provider
不兼容，退出码均为 2。AF3 JAX kit 的参数检查也确认，已有 `af3.bin`
的目录缺少 P2 转换文件 `of3_ported_weights.bin.zst`。Boltz-1 的 loader
调用 `Boltz1.load_from_checkpoint`，默认读 `boltz1_conf.ckpt`，而固定 kit
登记的是 `boltz2_conf.ckpt`。ESMFold v1 的 loader 使用
`esmfold.v1.esmfold.ESMFold` 和默认 `esmfold_3B_v1.pt`，固定 kit 登记的是
`biohub/ESMFold2` 和 `biohub/ESMFold2-Fast`。本地 `main` 的 `125f740`
另用 f102 原 `esmfold_3B_v1.pt` 和 TY3 已验收的 Boltz-1 Python、源码与
`boltz1_conf.ckpt` 分别复跑 `astrolabe run`。两次也都只报各自的 provider
模型不匹配，退出码均为 2。实际部署路径的启动和参数检查记录在
`/tmp/astrolabe-evaluator-exact.E64Mum/deployed-source-compatibility.u8fap2`。

原部署的三项启动诊断另有持久副本，位于
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-exact-followup.uStxZG`，
分别为 `af3-startup.log`、`boltz1-startup.log` 和 `esmfold-v1-startup.log`。
发布版 `f4f62fa` 的源码给出了继续适配所需的边界。AF3 JAX 的
`variants.model_flags` 固定传入 `--of3_weights`，Astrolabe 的原生
`ModelRunner` 从已授权目录读取原始 AF3 参数。Boltz-1 与发布的 Boltz-2 kit
使用同一上游包提交 `cb04aecc`，但 kit 把 exact 采样器挂在
`boltz.model.modules.diffusionv2`，原 evaluator 使用 `Boltz1` 和
`boltz.model.modules.diffusion`。ESMFold v1 使用旧 checkpoint 和
`esm.esmfold.v1.esmfold.ESMFold`，Biohub kit 的安装钩子绑定
`esm.models.esmfold2.processor.ESMFold2InputBuilder.fold`。要保留这三项
原模型，需要分别在原生参数加载、采样器和前向入口实现并验收优化。

#### 原 AF3、Boltz-1 和 ESMFold v1 的 `exact` 复验

用本地 `main` 的 `f0603f1`、原模型资产和既有 smoke 配置，分别在原 f102
容器和 TY3 Boltz 环境中运行 `astrolabe run`。三项沿用 seed 17，均在加载
模型前因 provider 不兼容退出，退出码为 2。

| Evaluator | 原部署源码与权重 | 固定 kit `f4f62fa` 的兼容性边界 |
| --- | --- | --- |
| AF3 | AstroLabe `ModelRunner` 在原 AF3 容器中使用 `alphafold3.model.params` 读取 `af3.bin`。 | JAX kit 的 `model_flags` 强制 `--of3_weights`，kit 参数检查在原目录找不到 `of3_ported_weights.bin.zst`。Torch kit 同样使用 OF3 Preview 2 转换权重。 |
| Boltz-1 | TY3 Python 3.11.14 读取原 vendored Boltz 源码，AstroLabe 选择 `Boltz1`、`diffusion` 和 `boltz1_conf.ckpt`。 | AstroLabe 的子模块与 kit 记录相同的 Boltz 上游提交 `cb04aecc`。kit 的采样钩子绑定 Boltz-2 的 `diffusionv2.AtomDiffusion.sample`，worker 读取 `boltz2_conf.ckpt`。 |
| ESMFold v1 | 原容器实际导入 `esm2.esmfold.v1.esmfold.ESMFold`，使用 `esmfold_3B_v1.pt`。 | kit 的 hook 绑定 Biohub `ESMFold2InputBuilder.fold`，对应 ESMFold2 的 checkpoint 和前向。 |

三项均缺少保持原模型语义的 `exact` 路径。同条件坐标及置信度、`exact`
进程复用和冷暖耗时均未达到运行验收阶段，默认切换条件未满足。
本次 CLI、实际源码入口及固定 kit 证据保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-legacy-exact-compat.3pVqpnFM`。

#### 通用 AF2 和 Mol-1 的 `exact` 预检

在 f102 的原 a13 容器执行真实 `astrolabe run`。AF2 沿用
`Astrolabe-izo.49` 的单链输入、seed 17、`model_3_multimer_v3` 权重和三次
recycle。Mol-1 指向原 Molence 源码、解释器及 base/Constraint 权重，以
原 `auto` 选择和 `daemon` 路径完成配置检查。两项均在加载前以状态码 2
退出，仅报告 `no semantic Anthropic provider`。AF2 的 `af2ig` kit 固定
`dl_binder_design` 和 `model_1_ptm` 的 PDB initial-guess 推理。Mol-1 的
原生 worker 调用 `mol.runner.inference.infer_predict`，固定 kit 清单中没有
对应模型。这两项使用原模型资产的拒绝回执保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-af2-mol1-exact.653rIBBR`。

#### 当前主线其余入口的 provider 拒绝

在 f102 的 a13 SIF 上，用 `main@769cd74` 的真实 `astrolabe run` 分别请求
`exact`。RhoFold、DRfold2、NUMonomer、Zfold、RNAbpFlow、BioEmu2 均以
状态码 2 退出，并逐项报告缺少语义匹配的 provider。Sequence、Dummy、
GeneratedStructure、RosettaCrystal 同样退出 2，各入口的工作范围没有
神经模型推理。此处为 provider 启动复验。部分 smoke 配置另报缺少
原生后端资产，相关日志保留全部诊断。

另用已交付的 OpenDDE 2.0.0 GPU 批次的 `smoke-stock.yaml`、原解释器和
权重路径请求 `exact`，退出码 2。原生启动错误明确指出当前 kit 固定 v1。
两组启动结果见
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-exact-provider-current.JKL5mITe`。

#### 原模型前向可接入的优化位置

| Evaluator | 原部署与候选优化的交界 |
| --- | --- |
| AF3 | a13 中实际安装 AF3 3.0.1、JAX 和 jaxlib 0.4.34。`GLUT` 的接入点是原 `TriangleMultiplication` 的 GLU 投影，发布实现依赖 Tokamax 0.0.12 和 JAX 0.10.2，而原容器没有 Tokamax。用原 JAX 版本请求共享 Pallas provider 的 `glut` 命名行，RTX 3090 和 H800 的计算能力均返回 `outside every measured cell`。当前 Astrolabe 在 RTX/GeForce 上还会禁用原模型的 GLU kernel。迁移该算子需要针对原投影、掩码及参数布局的新接入和验收。 |
| Boltz-1 | TY3 的原 Python 安装了 Torch 2.7.1 和 Triton 3.1.0。可单独评估的公共前向算子是 LayerNorm，但发布的 `exactln` 核对 Torch 2.12.0 的 ATen 算术，版本不匹配时退出该 kernel 路线。V1 的 `diffusion.AtomDiffusion.sample` 自己有默认关闭的 `use_inference_model_cache`，每次采样建立独立的 `model_cache`。这提供了原 sampler 的接入点，仍需在 V1 前向上实现并验证所需优化。 |
| ESMFold v1 | 原容器的 Torch 为 2.7.1。`_compute_language_model_representations` 调用 ESM2，`forward` 在该调用前应用 `masking_pattern`，再将序列和 pair 表征送入原 folding trunk，`num_recycles` 由 trunk 消费。可移植的接入边界在 ESM2 表征与 V1 trunk 之间。发布 kit 的 `apply_to` 把 Biohub 模型和 builder 交给 `ef2_server.configure`，其表征缓存和前向安装均绑定 ESMFold2。 |

原容器、TY3 解释器及 Pallas 选择记录保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-legacy-source-boundaries.Rs3sUZiZ`。

#### RF3 固定部署复原

从原存档的 Foundry `4010e3e2` 和 kit `f4f62fa` 复原独立的 stock 和
patched 解释器，沿用部署依赖 Torch 2.7.1。kit 安装器通过原包来源
校验，并确认 stock/patched 对应五个文件的状态。Astrolabe `8d94d5b`
使用原冻结任务、remapped checkpoint 和独立的缓存目录，在 f102 RTX
3090 GPU 1 各交付两份结构。发布的 `execution_audit.json` 确认每步输入
均为同一 20 残基链、seed 17。两档保留 3 个 recycle、50 个扩散步和
每请求 1 个样本。

| 模式 | Uplift attempt | 模型加载（秒） | 首请求 / 暖请求往返（秒） |
| --- | --- | ---: | ---: |
| `off` | `667a39270e2b451a87534197a58fc379` | 19.47 | 114.88 / 9.38 |
| `exact` | `6c6de2636a5240cb84aa551adbc27535` | 17.78 | 32.69 / 6.02 |

两档每组一个 PID、一次加载。两份 `exact` 回执均为 `configured`，
匹配 `rosettafold3:foundry@4010e3e2`。同一步的两份 CIF 仅 `_entry.time`
不同，Cα RMSD 0.00 Å（20/20），整链 pLDDT 均为 0.7597895872，
pTM 均为 0.2816172242。每档一次，首请求的往返包含初始化差异。
验收适用于固定 Foundry 部署。原站点默认使用的 `e760139` 仍在固定
源码门拒绝。双解释器、有效配置、Uplift 交付和 Structset 评分保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-rf3-pinned-resume.ngIygwAG`。

RF3 的常规 Foundry `e760139` 和已验收 `4010e3e2` 在 RF3 推理引擎、
模型前向与 Pairformer 源码上均有差异。`4010e3e2` 的同条件结果适用于
已验收的固定部署。再次用本地 `main` `079a78b`、归档冻结输入、原 remapped
checkpoint 和当前 Foundry 环境进入实际 RF3 worker。首个请求在模型加载前
报告 kit 要求 `4010e3e2`、当前源码为 `e760139`。已验收版本的原隔离解释器
位于已清理的临时目录，归档仍保留交付结构和原 trace。该版本的主线 `exact`
有 1 次加载（25.44 秒）、两个请求（47.90 和 8.89 秒，按 RPC 往返计）。
当前部署的拒绝回执位于
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-rf3-deployed-exact.pHkgHsoV`。
其余无同模型 kit 和没有神经前向的注册入口见
[迁移状态表](../optimized_backends.md#evaluator-migration-status)。

### Chai-1 启动修复与同条件数值复查

本轮公开回执、配对坐标表和 Structset 评分保存在 f102 的
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-exact-followup.uStxZG`。
回读之前的 Uplift 运行确认 ESMFold2、Protenix v2、Chai-1 `off` 和 RF3 均已
交付，原 Chai-1 `exact` 失败已终止。

- **Chai-1**。隔离 kit 提交 `4cbaad6` 将 allocator 的导出移到 Torch 查询
  GPU 属性之前，保持设备、原 wheel、权重和推理参数。RTX 3090 上的 attempt
  `85298216a41247e1aa0112ff7fb815e6` 进入 `applied`，首个请求在发布响应时
  失败。kit 的异步写入器用函数内定义的 `StructureCandidates` 替换了 stock
  类型，`b9f19a8` 保留其公开限定名，供 daemon 序列化。两个修复在隔离
  Astrolabe `46fa859` 上通过 GPU 交付，attempt `bce2db724a2d47a49685b8cede6ac351`
  用同一个 PID 3127403、一次加载处理两个请求，两个请求均报告 `applied`。
  同一候选、同一 GPU 上的 `off` attempt `651b383af4764073ac701cda0950df15`
  也用一个进程处理两个请求。`off`／`exact` 的两对结构各对齐 20/20 Cα，
  RMSD 为 0.81 和 0.01 Å，pLDDT（0–1）为 0.560804→0.557815、
  0.545614→0.543793，pTM 也有差异。加载为 8.40／56.54 秒，首次和后续
  `execute.run_seconds` 为 `off` 67.18／68.82 秒、`exact` 33.45／6.96 秒，
  每档各一次。较早的 `off` 与本次 `off` 相差 0.95／0.03 Å，两次使用的
  Astrolabe 提交有差异，尚未形成可用于验收的原生波动范围。
  stock 对照接入合入 `fb4c771` 后，本地 `main` 用发布版 kit 的 `off`
  在同卡交付两份结构，attempt `d1dd94d567564747a47f2b2ddc001f1e`，
  两个请求共用 PID 3199876 和一次 daemon 加载。与隔离候选的 `off`
  配对，RMSD 为 0.81／0.08 Å，pLDDT 为 0.559599、0.546134。相对同一
  候选 `off`，`exact` 的两次 pLDDT 差值仍大于本次 `off` 复跑的差值。
  Astrolabe 的 `exact` 选择器接受可从发布版复现的修复提交 `b9f19a8`，
  `off` 选择器继续核对发布版 `f4f62fa`。用原 a13 SIF 验证了两个模式的
  CLI 配置读取，并复现了发布版提交在 `exact` 选择器中的拒绝。GPU
  的数值记录来自上面的同一 kit 修订和原 GPU 候选。
  此后原续传进程交付固定的 5,678,940,466 字节 ESM 文件。本地 `main`
  `879a9db` 留用同一份冻结配置、权重和 f102 RTX 3090。`off`
  （attempt `c8e12945e18849bc9c81fb33b1a15d27`）和 `exact`
  （`4a82db5483884f038ac1bf6321e9c372`）各交付两份 CIF，逐步实际输入
  FASTA 相同。`exact` 两次均为 `applied`，同一个进程加载模型一次。
  `off` 的两次请求共用 stock worker，仍按 stock 方式加载和移动组件。
  两步 RMSD 为 0.71 和 0.05 Å（各 20/20 Cα），pLDDT（0–1）为
  0.559870→0.560076、0.542832→0.543310，pTM 为
  0.093319→0.093436、0.095431→0.095626。`off` 的 worker 初始化为
  7.92 秒，首请求及后续 `execute.run_seconds` 为 70.37 和 68.69 秒。
  `exact` 的模型加载为 55.50 秒，两次请求为 30.99 和 6.64 秒。
  原 a13 SIF 默认实际导入 vendored Chai，其 `run_inference` 接受
  `cyclic_subchains`，固定 stock wheel 缺少该参数。GPU 回执、配对、
  Structset 评分及源码探针见
  `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-chai-served-exact.hzFLWmhY`。
- **ESMFold2 Full**。在原 TY3 H800 GPU 6 的归档上，以残基编号限制 USalign 的
  对应关系。两对 `off`／`exact` 均是 65/65 Cα、0.01 Å。`off` 两请求之间为
  0.00 Å，`exact` 两请求之间为 0.01 Å，均按 USalign 的显示精度。对应
  pLDDT（0–1）从 `off` 的 0.460603、0.460669 变为 0.460244、0.460256。
  原 GPU 4 的同卡对照为 0.14 Å，原生重跑为 0.09 Å。现有对照仍未确认坐标
  和置信度等价。
  又在 TY3 H800 GPU 4 用原冻结双请求配置、固定 Biohub/ESMC 权重、
  `fused` 和 `chunk_size: null` 各运行一组 `off`、`exact`。两组各交付
  两份结构，各组使用一个 PID 和 model ID。`exact` 两次均为 `configured`。
  对应两步 Cα RMSD 为 0.00 和 0.14 Å，各对齐 65 个 Cα。`off` 进程内及
  `exact` 进程内的同输入两次请求分别相差 0.08 和 0.11 Å。两步整链
  pLDDT（0–1）为 0.460500→0.460636、0.460806→0.460522。
  从 worker 就绪后计，首个及后续请求为 `off` 6.59、1.53 秒和
  `exact` 9.66、1.14 秒。attempt `da782c5c9c8946d4bbe8a3be85b87cd1`、
  `0305c9b8791344f491ef1fd639a5b0cd`。公开回执保存在
  `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-esmfold2-paired-replay.UtWnKKnk`。
- **Protenix v2**。TY3 同一张 H800 GPU 6 以原输入、模板、权重和种子重新启动
  `off`，attempt `5df2c85e23774e4cbd84545f00dbcdfd` 交付两次请求。与原 `off`
  逐步骤配对，65/65 Cα 的 RMSD 分别为 4.28 和 1.23 Å，原 `off`／`exact`
  对应值为 1.49 和 0.31 Å。原 `off` 与新 `off` 的 pLDDT（0–1）分别为
  0.517603→0.520921、0.554096→0.553871。原 `off` 在同一轨迹的不同步骤
  之间相差 10.43 Å，不能作为同一步重跑的波动。新的同一步对照确认在原
  数值设置下，`off` 自身也会产生变化，一次重跑不足以界定等价范围。
  基于本地 `main` 的后续候选把 kit 激活移到 CUDA RNG 初始化之前，并核对
  原生 runner 的 sampler graph 和预测钩子。在相同 H800 GPU 6、原 SIF、
  checkpoint 和冻结输入上，`off`（`476aa735e6124a81b8b937170107326a`）
  和 `exact`（`a305fd576d544a8790f1cb096334924e`）各交付 2 份结构，
  各用 1 个 PID 和 1 次模型加载。`exact` 记录 `applied`。两对结构各对齐
  65 个 Cα，RMSD 为 2.44 和 1.65 Å。pLDDT（0–1）为
  0.519783→0.524378、0.556665→0.549282。加载、首个及后续
  `infer.run_seconds` 为 `off` 38.61、4.73、2.64 秒和 `exact`
  36.06、9.72、0.99 秒，每档各一次，使用已部署的 JIT 缓存。
  同一候选、同一 GPU 再复跑一组，跨模式 RMSD 为 4.09 和 0.34 Å。
  与各自模式的上一组逐步比较，`off` 自身为 2.08 和 1.09 Å，`exact`
  自身为 4.38 和 0.96 Å。第二组 pLDDT 为 0.522288→0.517926、
  0.552777→0.553896，两个步骤的差值方向都和第一组相反。
  首请求及暖请求的 `infer.run_seconds` 为 `off` 3.64、2.53 秒和
  `exact` 6.31、1.02 秒。attempt `a08ed8a0b2a94c988d0579a2fce8b67b`、
  `809b114710374bc5aca532e04ba86e3c`。两组同条件复跑显示模式内和
  模式间都有波动。公开回执在
  `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-protenix-main-exact.itSWb4VI`。
  在同一 TY3 SIF 的 Torch 2.13.0+cu130 中，以 seed 17 构造固定的
  Protenix v2 模型。启用 kit 的 `skip_random_init` 时替换了 13 个初始化
  函数绑定，构造后的 Torch CPU RNG 状态和普通初始化不同，两路下一次
  均匀抽样分别为 0.06219953（普通初始化）和 0.43424124（跳过初始化）。
  该诊断只构造模型。
  Astrolabe 的常驻客户端会恢复 worker 构造后发布的 RNG 状态，分段
  `predict_prepared` 沿用每次请求携带的状态。请求中标记的 seed 也由
  `dumper` 用来标记交付路径。上游 CLI 在 `predict` 外按 `modelSeeds`
  重置 RNG，常驻调用不经过这个循环。该 CPU 诊断无法将坐标差归因于
  某个 kernel。
  原部署诊断见同目录 `original-initialization-rng.log`。
- **原 AF3、Boltz-1、ESMFold v1、OpenDDE**。用本地 `main` 的 `1be81d1`
  在已登记的原生模型资产上走真实 `astrolabe run`，四项仍均只报 provider
  不兼容并以 2 退出。复验保留原 1.0.0 OpenDDE runner、原 AF3 权重和两项
  原 checkpoint，没有调度 GPU。

本轮默认切换核对覆盖 Chai-1、ESMFold2、RF3、Protenix v2，四者均继续通过
显式 provider 配置启用 `exact`。Chai-1 和 Protenix v2 已测得坐标和置信度
差异。ESMFold2 在 `fused`、不分块的对照中也有差异，且项目默认配置仍为
`kernel_backend: null`、`chunk_size: 64`。RF3 的等价证据对应固定 Foundry
`4010e3e2`，当前部署的 `e760139` 已在实际 worker 中被源码检查拒绝。

#### 原配置复跑与确定性对照

- **Chai-1**。在 f102 同一张 RTX 3090，用原冻结的两次 20 残基请求、
  固定 Chai 0.6.1 wheel、权重及 seed 17 比较。只关闭 TorchScript profiling 时，
  `off`／`exact` 的两对 RMSD 为 0.41、0.03 Å（每对 20/20 Cα），pLDDT
  和 pTM 有差异。完整 kit 确定性配方附加了 cuBLAS 工作区和 Torch/cuDNN
  确定性设置，且 exact 使用 eager。两对 CIF 的 167、169 条 ATOM 记录
  逐行相同，对应 pLDDT（0–1）为 0.55948949、0.54713148，pTM 为
  0.09343226、0.09560195。两个模式各用一个 worker，`exact` 加载模型一次。
  诊断回执分别为 `4661cdd17beb4d3292c0b7ef1aa9cd0c`、`4935591ca0034ab49daf087e3f030daf`，
  证据在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-chai-numerics.xeckkFhO`。
  正式常驻入口显式设置 `CHAI_DETERMINISTIC=1` 后得到相同坐标和评分。
  `off` 在 PID 115898 的初始化为 6.31 秒，首个／后续 `execute.run_seconds`
  为 70.58／72.24 秒，该路径在每次请求中加载组件。`exact` 在 PID 147689
  的单次模型加载为 59.88 秒，两个请求均为 `applied`，执行为
  35.42／8.86 秒。attempt 为 `9344483ea5d14168a3f2831965769d7e` 和
  `7b0f682b58eb4d309d4e65da0f6e11d4`。
  数值一致的范围是固定 stock wheel 和该配方。vendored `cyclic_subchains`
  入口和原设置的资格判断沿用上面的部署记录。
- **ESMFold2 Full**。TY3 H800 GPU 4 使用原冻结的双请求、65 残基链、Biohub/ESMC
  权重、seed 17、3 recycles、50 diffusion steps、1 sample 和 fused unchunked。
  双臂都应用 kit 的一级确定性设置，包括关闭 MSA 列 masking。两个模式分别用
  PID 663631、771217 处理全部请求，两次 `exact` 均为 `configured`。
  两对 CIF 的 ATOM 记录逐行相同。两次请求的 pLDDT（0–1）均为 0.46107578，
  pTM 均为 0.19335090。worker 就绪后的首个／后续请求往返为
  `off` 15.43／1.75 秒，`exact` 5.18／1.30 秒，每档各一次。attempt
  `cdd2d1fc2a774a36915c76ba12ad8d2b`、`2678b196eef040329f09f1573f98651f`。
  禁用 MSA 列 masking 改变了原配置下的采样条件，该项用于定位差异。
  原配置下，旧 `exact` worker 在 H800 GPU 5 报告 `configured`，但 raw
  回执的 `alloc_export` 记录 allocator 已初始化，未导出 `expandable_segments`，
  attempt `6a097c0bbe28451fa62389d68a86fca5`。新 worker 在 load lease 内先
  arm kit，再恢复 CUDA RNG 和加载模型。H800 GPU 4 的实际回执确认
  `alloc_export: exported`，PID 940636 两次均以 `configured` 交付，
  worker 就绪后的请求往返为 4.69／1.18 秒，attempt
  `f54d5592faeb4a46b38719afb57c9ea6`。与同卡已归档的原设置 `off`
  `da782c5c9c8946d4bbe8a3be85b87cd1` 比较，两对 Cα RMSD 为 0.07、0.03 Å
  （65/65），pLDDT 为 0.46050036→0.46094927、0.46080565→0.46064517。
  allocator 启动修复和原设置的坐标、评分等价是两项独立验收。
- **Protenix v2**。在 TY3 H800 GPU 6 的原 65 残基、seed 17、3 recycles、
  50 diffusion steps 和 1 sample 的同卡双请求中，模型就绪和前后向共 5 次
  采集的 Torch CUDA RNG 状态逐字节相同，CPU RNG 状态不同。两对 `off`／`exact`
  RMSD 为 1.42、0.95 Å（每对 65/65 Cα）。次轮把两个 `exact` 请求前向前的
  Torch CPU RNG 恢复为对应 `off` 状态，保留相同 CUDA 状态。实际请求的 MSA
  有两行，两次前向前后对应的 CPU 和 CUDA 状态均相等。两对 RMSD 仍为 1.51、
  0.68 Å，pLDDT 和 pTM 仍有差异。CPU RNG 偏移无法单独解释差异。`off`、
  `exact`、CPU replay 的 attempt 分别为 `ffbf1142fe404b9ebd9d0062d79cd23b`、
  `8673d553f5954fb9a03fd8d46cac22b7`、`3078f321796e47c19f18aae0a702d41e`。
  另在同一 H800 GPU 6 为两档设置 kit 的一级确定性配方，将参考 scatter 放入
  只读容器 bind，保持原输入、权重及算术精度。`off` 在解释器启动时加载配方，
  `exact` 由 worker 调用 kit 时加载。若在 `exact` 的解释器启动时预加载 kit
  `sitecustomize`，kit 会把它当作另一条激活入口，返回未激活报告，见
  `2d05190f7a784e9d98f283704fa1a846`。切回 worker 入口后两档均交付两份结构。
  两对 Cα RMSD 为 0.81、0.63 Å（65/65），pLDDT（0–1）为
  0.51722703→0.51934154、0.54861066→0.55265302，pTM 也有差异。两档各一次加载、
  一个 PID。首个／后续 `infer.run_seconds` 为 `off` 4.28／3.10 秒，
  `exact` 9.01／1.20 秒，各计一次。attempt 为 `4e6afcce341e452d929ca0a5934ce5c9`、
  `706b1956f47a4535ad162b6999358add`。诊断的两个请求进出前向时 CUDA RNG
  相同，Torch CPU RNG 仍有差异。
  在同一确定性配方下再逐请求恢复 `off` 的 Torch CPU RNG，
  attempt `01a847c0807e430e9fb4f6a5bc041bc6` 的两次前向前后 CPU 和 CUDA
  状态均对应相同。与同一份确定性 `off` 相比，RMSD 收窄至 0.05、0.04 Å，
  CIF ATOM 记录仍不同。pLDDT（0–1）为 0.51722703→0.51723043、
  0.54861066→0.54888212，pTM 为 0.33303851→0.33294001、
  0.32743901→0.32757676。`exact` 两次均为 `applied`，一次加载处理两次请求，
  `infer.run_seconds` 为 8.56／1.15 秒。该对照说明两项数值条件一起收窄了
  这两次请求的差异，残差来源尚未确定。

两项 TY3 诊断的 Uplift 公开回执、配对坐标、worker trace 和 Structset 评分
保存在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-ty3-worker-numerics.SAGAkGwd`。

#### Protenix v2 扩散阶段数值定位

在同一张 TY3 H800 GPU 6，沿用冻结的 65 残基任务、权重、任务 seed 17、
3 recycles、50 diffusion steps、1 sample 和实际 BF16。隔离探针 `a0c9b80`
沿用前述一级确定性配方，并在 `exact` 每次前向前恢复相应的 stock Torch
CPU RNG。`off` 和 `exact` 分别由 attempt
`bd27c6214b9045ae8750152ec0223d78`、`30fa776279d64696b3bd43e5f3a0eb61`
各交付两个请求。每次记录 68 个张量。两对的输入特征、Pairformer 输出、
扩散入口张量、Python dropout 决策均逐值一致。首次观测到的差异出现在
`sample_diffusion` 返回的坐标，早于置信度头。两对的 1,377 个坐标分量
均不同，未刚体对齐的最大差为 0.32915、0.75341 Å。按残基编号对齐后的
Cα RMSD 为 0.05、0.04 Å（各 65/65）。

另将同一 `exact` 诊断的 `PTX_SAMPLER_GRAPH_MAXTOK` 设为 `1`，让 65-token
输入走 kit 的 stock sampler 回退。attempt `7be64a566334436582221dfc8c945c62`
在一个 PID 内加载一次模型，两个请求均报告 `applied` 并交付。扩散采样
返回的坐标仍有差异，最大差为 0.13888、0.75341 Å，对齐后的 Cα RMSD 为
0.03、0.04 Å。Structset 的整链 pLDDT（0–1）由 `off` 的
0.51722703、0.54861066 变为 0.51725495、0.54888212，pTM 从
0.33303851、0.32743901 变为 0.33308980、0.32757676。移开扩散 CUDA
graph 未消除差异。

用隔离探针 `fc7c262` 增加对 NumPy 全局 RNG 的记录和回放。新 `off`
attempt `4b2d75676084475f94f56639221f2202` 复现原 `off` 的两个 CIF 的
ATOM 记录和 Structset 评分。`exact` 在
`501682ecec984a2aaa3e9e97e17a43c6` 中同时回放对应的 Torch CPU 和 NumPy
状态，复用同一个 PID 和一次加载。模型就绪时 NumPy 与 CUDA 状态已和
`off` 一致，Torch CPU 状态仍不同。回放后，两次前向前后对应的三组 RNG
都一致。两个 `exact` 请求的阶段差异、Cα RMSD、pLDDT 和 pTM 与只回放
Torch CPU 的对照相同。补齐 NumPy 状态仍未恢复坐标和置信度等价。
另一路将 `PTX_LAZY_INIT` 设为 `0`，attempt
`2db7d7ef129e48fabf5e7ae74691ba7e` 在 worker 就绪前因 `lazy_init`
缺少 kit 的激活标记而拒绝。该路径没有交付结构。

Eager 路径的隔离探针 `cd2e019` 在 `709e45f3bd5e48ba9b5b4b871e1a9820`
（`off`）和 `a464703bb58548958412e8e37f986191`（`exact`）各观测两次
请求。每个请求实际调用 denoiser 50 次，记录前两次的输入和模块输出。
第一轮的噪声坐标、噪声标量、diffusion conditioning 和 atom attention
encoder 输出逐值一致。最早观测到差异的是第一轮 token
`diffusion_transformer` 输出，49,920 个分量中两次分别有 49,920 和
49,917 个不同，最大绝对差分别是 0.46017、0.67500。第二轮进入 denoiser
的坐标已不同。`exact` 两次均报告 `applied`，一次加载后使用同一 PID。

在相同 eager 对照中仅设 `PTX_SAMPLER_FUSE=0`，attempt
`1e4ef931133a46c1b531667771f35d8a` 仍以 `applied` 交付两个请求。
两次请求中的逐阶段差异、Cα RMSD 和 Structset 的 pLDDT、pTM 均
复现 `a464703bb58548958412e8e37f986191`。移开这条逐元素融合路径
仍保留了首轮 token transformer 的输出差异。

这些对照使用带张量记录的诊断代码。公开 Uplift 回执、逐阶段比较和
Structset 评分位于
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-protenix-forward.4sM0eqfb`。

### OpenDDE 1.1.1 served runner 的同卡验收

Astrolabe 的 `anthropic` provider 用 OpenDDE 1.1.1 的
`get_default_runner()` 加载 `opendde_v1`，再让常驻 runner 处理每次请求。
`off` 是这条路径的 stock 对照，默认 native evaluator 仍走原 vendored
分段推理。`exact` 在加载 checkpoint 前启用 kit，并在推理后检查 kit
回执。配置见 [OpenDDE provider](../optimized_backends.md#opendde-111-served-runner)。

f102 的同一张 RTX 3090 运行了 `off`（attempt
`aee86b7328d5435ba733b59fbef38aa2`）和 `exact`（attempt
`7414668e68114026a6178db3eb1df45a`）。每档交付两份结构，两个请求共用
一个 PID 和一次模型加载。两档逐步核对的输入 JSON 相同，使用同一
`opendde.pt`、seed 17、FP32、2 个 recycle、20 个扩散步，每个请求
采样 1 份。`exact` 两次均报告 `partial=false`。例如，FPF TriMul 的
加速分支在 20 token 下走 kit 声明的 stock 路径。

| 步骤 | 同残基编号 Cα RMSD（Å） | pLDDT（0–1），`off` → `exact` | pTM，`off` → `exact` |
|---|---:|---:|---:|
| 0 | 0.00（20/20） | 0.773442 → 0.773515 | 0.185879 → 0.185880 |
| 1 | 0.01（20/20） | 0.776686 → 0.776603 | 0.187019 → 0.187003 |

步骤 0 的早期 `off` 单请求使用同一输入，和 `off` 双请求的步骤 0
相差 0.00 Å（USalign 显示精度），pLDDT 为 0.773370。验收范围是
这两对短链。加载、首请求和后续请求实测为 `off` 14.18、15.56、2.62 秒，
`exact` 16.79、79.33、2.52 秒。首次 `off` 单请求此前已运行，后续对照
共享编译缓存。这些时间记录各 worker 的加载和请求耗时。
公开回执、输入配对、USalign 和 Structset 评分保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-served.VbM7sVeg`。

使用同一张 RTX 3090 和原冻结配置，交替重放两次 `off`、两次 `exact`。
每次启动一个 worker，使用空的独立 Torch 扩展、Triton 和 kit JIT 缓存，
随后在同一进程中处理两个请求。四次各加载一次并各交付两份结构。按步核对
四次实际输入 JSON 均同值。`exact` 的四份推理回执均为 `active=true`、
`partial=false`，并记录 `stepgraph`。

| 重放 | Uplift attempt | 模型加载（秒） | 首请求（秒） | 暖请求（秒） |
|---|---|---:|---:|---:|
| `off-a` | `ed9b634d59ba4368b964e8e29ea9d2c1` | 15.22 | 89.10 | 2.81 |
| `exact-a` | `3dbde80097ae46df9d93e642ab358141` | 17.08 | 84.26 | 2.56 |
| `off-b` | `e3053eb144e74921836cf8888f77690e` | 14.52 | 80.83 | 2.91 |
| `exact-b` | `45c9c0f428c94523ba4ebb16e48fc256` | 22.34 | 91.09 | 3.40 |

两次 `off`／`exact` 配对的 Cα RMSD 都是步骤 0 为 0.00 Å、步骤 1 为
0.02 Å。两次 `off` 自身和两次 `exact` 自身的步骤 1 各相差 0.01 Å，
所有配对均为 20/20 个 Cα，按 USalign 显示精度。步骤 1 的整链 pLDDT
（0–1）从 0.776671、0.776699 降到 0.776605、0.776615。两次 `off`
相差 0.000028，跨模式差为 0.000066 和 0.000084。pTM 同步测得差异。
这两次复跑不足以确立等价容差或稳定的加速幅度。当前配置仍显式启用
1.1.1 served runner，省略 provider 时使用原 1.0.0 路径。本次重放的
`off` 对照也是 1.1.1，未覆盖从默认 1.0.0 路径迁移时的结果等价。
公开回执、Structset 评分、配对坐标和 kit 报告保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-replay.Flu3QOHS`。

另在 f101 的同一张 RTX 3090 上比较默认 1.0.0 原生路径和 1.1.1
served `off`。两档共用原 `opendde.pt`、冻结任务配置和采样设置，各交付
两个请求。原生 attempt 为 `3c8a1b4e48b24ffb917b78384d054ede`，
served attempt 为 `1f1257ebe4f44f739a592732867df9a3`。首步的实际输入
JSON 同值，Cα RMSD 为 0.00 Å（20/20，USalign 显示精度），整链 pLDDT
（0–1）为 0.773361→0.773430，pTM 为 0.185877→0.185872。
第二步的两条候选序列已分化，1.0.0 为 C2F，1.1.1 为 A1G。这一步不纳入
坐标或置信度等价比较。该对照记录版本和运行路径一并切换时的可观测差异，
不足以将差异归因于某个 kernel。公开交付和评分位于同一复跑目录。

补齐逐请求的 `exact` 激活检查后，使用原 `container_smoke` 模板、冻结输入和
独立冷缓存，在 f102 的原 RTX 3090 复跑。`off`（`5bdcdb19f42c48dc859fffcc07a4a395`）
和 `exact`（`98a403a5effb405a83bac78760e8c424`）各在一次模型加载后交付
两份结构，两步的实际输入 JSON 均同值。两份 `exact` 回执均为
`active=true`、`partial=false`，`stepgraph` 累计计数为 19、37。
按步骤的 Cα RMSD 为 0.00、0.03 Å（各 20/20，USalign 显示精度），
整链 pLDDT（0–1）为 0.773387→0.773483、0.776716→0.776603。
加载、首请求和暖请求分别是 `off` 13.65、77.56、2.65 秒和 `exact`
16.50、80.15、2.52 秒。原命令省略模板的启动失败记录与本次交付回执同存于
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-served-attestation.vi3V2o5N`。

#### 固定两个请求的输入跨版本复验

在 f102 的 RTX 3090 GPU 0 上分别运行原 `266ce4c` 1.0.0、1.1.1 served
`off` 和 1.1.1 served `exact`，各用空的独立编译缓存。验收配置将
`mutation_num` 设为 0，让每个 worker 的两个请求都使用原步骤 0 的
20 残基序列。发布的输入 JSON 逐步骤同值，模型与 checkpoint 均为
`opendde_v1`、原 `opendde.pt`。三档均为 seed 17、FP32、2 recycles、
20 diffusion steps、每请求 1 个样本。每档交付两 CIF 并使用一个模型
PID，`exact` 的两个请求均通过 worker 的逐请求 `active` 和完整性检查。

| Runner | Uplift attempt | 首请求 / 暖请求往返（秒） | pLDDT（0–1），首 / 暖 | pTM，首 / 暖 |
| --- | --- | ---: | ---: | ---: |
| 1.0.0 | `8b8f2ca1526e4846b52561e85c002e40` | 15.73 / 11.44 | 0.773444 / 0.773396 | 0.185877 / 0.185885 |
| 1.1.1 `off` | `2c70c9391ffc4f0585d1b62c2238e696` | 79.58 / 2.76 | 0.773491 / 0.773474 | 0.185882 / 0.185882 |
| 1.1.1 `exact` | `7c4777198f0c486197ecae53b54c6a4b` | 79.10 / 2.51 | 0.773459 / 0.773475 | 0.185878 / 0.185886 |

计时从 worker 就绪后开始，包含客户端请求往返，每档一次。三档两两逐步配对
以及每档的两个请求互相比对，Cα RMSD 均为 0.00 Å（20/20 个 Cα，
USalign 显示精度）。两种基线与 `exact` 的两步 CIF 各有 168 条原子
坐标记录出现序列化值差异，逐步的置信度也有差异。当前结果可以确认同一
输入下的短链结构接近、完整激活与进程复用。1.0.0 默认迁移所需的数值
等价性仍未得到确认。公开交付、Structset 评分、输入和坐标比对保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-fixed-input.7hMX25jW`。

<a id="opendde-deterministic-replay"></a>

#### OpenDDE 逐位等价的确定性对照

原三档 Uplift 回执均记录 f102 RTX 3090 GPU 0、共享 `no-wait`、
每进程 23552 MiB 预算，准入时均有 24125 MiB 空闲。原配置保留
`deterministic: false`，其坐标及置信度差异仍以原交付为准。

固定 kit 的[逐位等价声明](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/opendde/README.md#notes)
以 1.1.1 stock 和 `--det 1` 为条件。用本地 `main` `7bd504b` 在同卡
另作诊断。沿用同一 20 残基输入、`opendde_v1`、`opendde.pt`、seed 17、
FP32、2 recycles、20 diffusion steps 和每请求 1 个样本。按上游配方
显式设置 `deterministic: true` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
三档沿用同一 GPU 和共享 `no-wait` 预算，各用独立空编译缓存。
各档交付的模型输入 JSON 与该档原请求逐步骤同值。

| Runner | Uplift attempt | worker PID / 可见加载次数 | 模型加载（秒） | 首请求 / 暖请求往返（秒） |
| --- | --- | ---: | ---: | ---: |
| 原生 1.0.0 | `8e177d4dc7da4902b73d0a09be3c6665` | 2094513 / 未发布 | 未发布 | 17.28 / 13.47 |
| 1.1.1 served `off` | `94ba1c50264a4a37935fabf5cd9b8b76` | 2031569 / 1 | 16.15 | 86.39 / 3.73 |
| 1.1.1 served `exact` | `5f90d55a8d144ff78e74e040bd8fde0b` | 2050517 / 1 | 17.64 | 86.94 / 3.19 |

首请求从 worker 就绪后起算，每档首、暖各一次。从 Uplift 分配
任务到 worker 就绪，三档依次为 156.42、27.29、33.21 秒。
各档交付 2 份 CIF，同一进程的两份 CIF 仅请求名称不同。1.1.1
served `off` 和 `exact` 的 CIF 按请求配对逐文件一致。
Structset 的 4 项已发布置信度在这 4 个 served 请求中逐项
同值，pLDDT（0–1）为 0.7734510040，pTM 为 0.1858816594，iPTM
为 0，全局 PDE 为 0.0457388401 Å。`exact` 两次均
`active=true`、`partial=false`，`stepgraph` 累计计数为 19、37。
20 token 触发 kit 的短输入规则，三角乘法（低于 101 token）和
三角注意力（低于 300 token）走 stock 路径。

原生 1.0.0 与 served `exact` 的两对 CIF 各有 168 条原子记录出现
坐标差异，均对齐 20/20 个 Cα，USalign RMSD 显示为 0.00 Å。
原生两次的 pLDDT 为 0.7734094238，pTM 为 0.1858843267，
全局 PDE 为 0.0457348406 Å。确定性配方使各档在本输入上重复一致，
跨版本仍有差异，原配置的默认切换条件尚未满足。Uplift 终态、Structset
评分、请求追踪及坐标对照保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-determinism.6oscJUGK`。

<a id="opendde-v1-layernorm-and-cif-publication"></a>

#### OpenDDE v1 的 LayerNorm 和 CIF 写出差异

原生 1.0.0 的镜像未设置 `LAYERNORM_TYPE`，vendored 源码在该条件下用
PyTorch LayerNorm。Astrolabe 1.1.1 served provider 默认给 `off` 和 `exact`
都设置 `fast_layernorm`。本轮用本地 `main` `7a4497e` 在同一 f102 RTX 3090
GPU 0 对齐为 `LAYERNORM_TYPE=torch`。沿用原 `opendde.pt`、20 残基输入、
seed 17、FP32、2 recycles、20 diffusion steps 和每请求 1 样本。每个请求的
实际模型输入 JSON 均与对应归档逐文件一致。两套运行环境均为 PyTorch
2.7.1+cu126，但 Python 和 cuEquivariance 版本不同。LayerNorm 的对照只在
同一 1.1.1 运行环境内改变这一项。

沿用前一节的确定性设置时，PyTorch LayerNorm 的 `off` 和 `exact` 两对
CIF 完全一致，四项发布置信度恢复到原生 1.0.0 的值。`exact` 在该设置下与
原生每份 CIF 的 168 条原子记录中有 167 条相同，唯一差异是末端 Tyr20 的
`OXT`。与采用 fused LayerNorm 的 1.1.1 `exact` 相比，每份有 168 条原子
记录不同。OpenDDE 1.1.1 在序列化前修复自由 C 端的异常 `OXT`，1.0.0 的
CIF writer 直接保留该原子的采样坐标。[OpenDDE 1.1.1 发布说明](https://github.com/aurekaresearch/OpenDDE/releases/tag/v1.1.1#fixed)

隔离候选 `91d0b22` 在 1.1.1 served worker 内保留 1.0.0 的 `OXT` 写出
行为。沿用确定性配方和 PyTorch LayerNorm 后，两份候选 CIF 分别与原生
1.0.0 逐文件一致，Structset 四项分数逐请求同值。原 `deterministic: false`
设定下复跑同一候选，每对仍有 168 条原子坐标记录发生差异。两次 pLDDT
（0–1）分别从 0.7734443665 变为 0.7733764648、从 0.7733960724 变为
0.7734076691，pTM 也不同。同一原生 1.0.0 进程两次处理同一输入时，
168 条原子坐标记录和置信度本身也有差异。原设定下的 `off` 与 `exact`
只对齐 LayerNorm 时同样出现这些差异。

| 设置与 runner | Uplift attempt | PID | 加载（秒） | 首请求 / 暖请求往返（秒） |
| --- | --- | ---: | ---: | ---: |
| 确定性 `off`，PyTorch LayerNorm | `42f7085108f34b52943a131c4b2efd3c` | 3270982 | 17.11 | 15.86 / 3.44 |
| 确定性 `exact`，PyTorch LayerNorm | `d265c439f00d4ebf93a67c1147ba6fe9` | 3272725 | 17.77 | 15.51 / 3.45 |
| 原设定 `off`，PyTorch LayerNorm | `0ec6e9c5f5064028ae302f8c122e388a` | 3278584 | 15.45 | 13.27 / 2.14 |
| 原设定 `exact`，PyTorch LayerNorm | `2e060e5024dc46ca9ca57bf6001de03f` | 3280218 | 16.19 | 13.49 / 2.50 |
| 确定性 `exact`，PyTorch LayerNorm 和旧写出 | `193c6426ff864248ad1cf4b41da2196c` | 3283443 | 16.54 | 14.48 / 2.86 |
| 原设定 `exact`，PyTorch LayerNorm 和旧写出 | `5e6e74f837ba46c5a8da95da374d16a3` | 3285299 | 15.88 | 14.48 / 2.89 |

各组用 Uplift `shared/no-wait` 即时准入，卡上空闲 24125 MiB，预留
23552 MiB。各组一次加载、两个请求、交付两份 CIF，使用独立空编译缓存。
首、暖请求各测一次，均从 worker 就绪后起算。四组 `exact` 的请求回执均为
`active=true`、`partial=false`，`stepgraph` 累计为 19、37。原设定仍未通过
跨 runner 等价验收，旧写出候选留在隔离分支，生产默认沿用原设定。
证据保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-v1-layernorm.dx7tYP2Z`。
`legacy-publication/` 内保留候选补丁、两组运行回执、Structset 评分和逐文件
对照。AF3、Boltz-1、ESMFold v1 复用上面的原资产启动拒绝记录，当前主线
仍保留相同的模型兼容性检查。

<a id="opendde-v1-original-numerics"></a>

#### OpenDDE v1 原数值设置的重复性

1.1.1 kit 的逐位等价验收使用 `--det 1`，同时开启上游 PyTorch 确定性算法
并在 Python 启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。在原
`deterministic: false` 下，`stepgraph` 对新输入的回放使用实测 eager 波动
作为误差界。[固定 kit 的确定性说明](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/opendde/README.md#notes)

从前一节的原生 1.0.0 和 `91d0b22` 候选出发，两档只增加 cuBLAS workspace
这一项。沿用原 `deterministic: false`、`opendde.pt`、seed 17、FP32、
2 recycles、20 diffusion steps 和每请求 1 个样本。实际投影输入 JSON
与原归档逐请求一致。两档在 f102 RTX 3090 GPU 0 以 `shared/no-wait`
完成，各 1 个常驻 PID，各交付 2 份 CIF。

| Runner | Uplift attempt | PID | 加载（秒） | 首请求 / 暖请求往返（秒） |
| --- | --- | ---: | ---: | ---: |
| 原生 1.0.0 | `a3f73f983c8941f4acdf78abca60776a` | 3301577 | 该回执未提供 | 19.13 / 13.57 |
| 1.1.1 served `exact`，PyTorch LayerNorm 和旧写出 | `24f5aefd1b1d480c8d6d03b66d12c306` | 3306117 | 16.37（1 次） | 14.21 / 2.94 |

两组对应的 CIF 各有 168 条原子坐标记录不同。每组自己的两份 CIF 也有
168 条原子坐标记录不同。Structset 的 pLDDT（0–1）、pTM 及全局 PDE
均在两档间出现差异，iPTM 均为 0。两个 `exact` 请求均报告
`active=true`、`partial=false`，`stepgraph` 累计为 19、37。单独增加
cuBLAS workspace 后，两档仍未达到逐位等价。

隔离探针 `d059f9b` 使用原生 1.0.0、原 `deterministic: false` 和未设置
cuBLAS workspace 的环境。每次扩散调用原生 `aggregate_atom_to_token`
求均值时，用同一组 CUDA 输入张量额外执行 8 次，并把首次原生结果交回
模型。attempt `a1105ac17fdb4c74b92480218bd57f0a` 在同卡即时准入，
同一 PID `3307875` 处理两个请求，各交付 1 份 CIF。两次请求各有
20/20 次聚合发生差异。单次聚合结果共 29,952 个 FP32 元素，两个请求
分别最多有 180 和 193 个元素在重算时变化，最大绝对差均为
`7.6294 × 10⁻⁶`。这直接复现了原生扩散前向中的一个非确定性算子。
kit 源码将此处追溯到 CUDA `scatter_add_` 的浮点原子累加。探针额外执行
了算子和 GPU 同步，耗时不参与性能对照。
[固定 kit 的 stepgraph 实现](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/opendde/opt/opendde_opt/stepgraph.py)

OpenDDE v1 原设定仍未达到默认切换条件。AF3、Boltz-1 和 ESMFold v1
沿用真实启动拒绝和原源码证据。官方参考发布的 AF3 JAX/Torch 两档绑定
OpenFold3 P2 权重，另外两项只提供 Boltz-2 和 ESMFold2 的源码入口。
[官方 kit 清单](https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e#kits)

Uplift、Structset、请求 trace 及逐文件对照保存在
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-opendde-v1-numerics.kdgUXLLG`。
`aggregation-probe.jsonl` 和 `aggregation-probe-summary.jsonl` 分别保留
逐次聚合和逐请求的诊断数据。

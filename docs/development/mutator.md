# Mutator 开发合同

**普通 Trial 省略 `proposal_batch` 时，各启用家族在本次 alias 的 Segment 队列中准备和核对编辑。** 协调器按配置顺序发布队列，`stack_pre_update` 在下一 alias 准备前物化。默认路由复用原生计算、本地兼容 owner、状态冲突诊断和 transition-consistency gate 的主输入与参考输入。接受与换阶段由原 Trial 提交。显式 `proposal_batch` 继续按原批次规则组合候选。逐家族的原生验收和环境限制见[实施验收台账](../architecture_convergence.md#all-mutator-proposal-adapters)。

`mutator.trajectory_mode: legacy` 显式选择兼容普通入口，和 `proposal_batch` 互斥。默认入口的 `mutation_proposals/<step>/<slot>.json` 关联已接受修订、执行阶段、实际工作序列、当前 alias 的共享 Segment 编辑、整段替换和各阶段原生请求。已发布的诊断 CSV 仍沿用原字段并由提案回执引用。正式接受与阶段结果查 `scores.csv` 和运行审计。启用持久恢复时，只有当前 Runtime 对该家族和准备数据的接线支持恢复，且已发请求身份可核对，才继续使用提案结果。

**2026-12-05 用户决定，实施待完成：**

- 合法 Position Selector 空选区跳过该 Mutator、继续其他 Mutator，并发出可定位的警告；不能回退到所有可变位点。全部无方案须明确报告，不伪造突变或分数。项目级[跳过报警规则](../repository_mental_model.md#cross-module-development-rules)及实际源码差异见 [Selector 盘点](09_selector.md#selector-empty-review-20261205)。
- 彻底退役普通 Mutator 的 `mutator.trajectory_mode: legacy` 路径；旧配置直接报错并给出迁移建议，不静默转译。先核查调用方、配置和依赖，迁移仍需支持的能力，完成行为与恢复边界对照，再移除旧路径。历史结果读取和旧 checkpoint 跨版本恢复不是此决定的隐含承诺。
- 移除普通 Mutator 逐步生成的 `mutation_proposals/<step>/<slot>.json`。先核查真实消费者与恢复边界，必要信息由已有权威记录承载，不为替代它而默认新增另一套逐步文件。当前实现仍生成该文件；历史运行记录不因这个决定删除。
- MPNN 使用统一的 `_type: mpnn`，通过 `backend: nemo`、`membranempnn`、`ligandmpnn`、`solublempnn` 或 `proteinmpnn` 选择对应后端。旧入口直接报错并提示新写法，不静默转译。保留原生模型、膜条件、权重、样本和约束的差异，不把名称统一解释为科学方法等价。现状是 NeMO 已支持 `_type: mpnn` 加 `backend: nemo`，MembraneMPNN 仍是独立 `_type`，soluble 模型仍通过 `model_type` 选择；五后端统一尚未实施和验收。
- 引导式 MembraneMPNN 通过同一 `membranempnn` 后端的额外参数表达，与原生膜标签用法共用后端入口。保留原生膜条件和引导式的参考、组成筛选及完整样本语义；未启用引导时不得引入组成筛选或额外采样。
- 双目标及多状态方式并入通用 MPNN 配置，由同一个模式参数选择 Far apart 原生联合推理、对各状态分别推理并按共享 identity 合并概率，或按共享 identity 合并条件 logits 后采样。归档 soluble 权重的 Far apart 路径也在保留范围；三种模式的采样、条件和输出不等价，迁移时保留原有方法并逐后端验收，未支持的组合在派发前明确拒绝。本段描述目标而不是已实现能力。

<a id="mutator-input-selector-audit-20261205"></a>
### 逐 Mutator：序列、结构与 Selector 一致性（2026-12-05，只读盘点）

用户要求逐个核对序列可见性、结构来源与 Selector，不改代码。本表以本地 `main@9aad42c2` 的 [`base.py` 工厂注册](../../astrolabe/mutators/base.py)及实际准备路径为范围，斜杠分隔的旧名都是现有入口，不表示迁移后保留。表述是源码事实或限定范围内的推断，**不代表已经运行或已接入新 alias**；显式 proposal batch、普通 Trial、参考 gate 与原生后端还须分别验收。`proto.sequence` 是当时 segment 物化后的序列；普通 stack 的 `stack_pre_update` 是整体开关，不是每个 Mutator 已有自己的上游序列可见性参数。

| 已注册入口 | 当前序列、结构与选区的实际关系；迁移要点 |
| --- | --- |
| [`mcmc`](../../astrolabe/mutators/random_substitution.py) | 原生随机替换不要求结构，使用当时 protomer 序列；`prepare_exclude_sites` 的位置 selector 可以依赖传入的结构/评分。普通调用未关闭该 helper 的历史空选区回退，显式 mapping 例外；要统一为空选区报警并跳过，不能把序列模型误认为其 Selector 永远不需要结构。 |
| [`pore_blocker_mcmc`](../../astrolabe/mutators/random_substitution.py) | MCMC 的孔道模式，必须指定选区；按激活日程和本次孔道结构选择，并明确关闭全可变位置回退。结构或日程变化会影响选区，不能只因序列相同复用。 |
| [`xmix`](../../astrolabe/mutators/x_mix.py) | 从当前 `proto.sequence` 和可编辑位点采样 X/指定字母；原生替换不需要结构，但配置的 selector 可能需要，且普通路径调用共享 helper。不要与 Initializer 模式共享状态或改变样本含义。 |
| [`esm2`](../../astrolabe/mutators/esm2.py) | 用当前蛋白序列及 selector 排除位点构造掩码序列；原生前向不需要结构，但 selector 可用结构。多 Mutator 时仍要让序列掩码、已占位点和本 alias 的可见性一致。 |
| [`esm3`](../../astrolabe/mutators/esm3.py) | 当前适配器构造掩码序列 prompt，再提取序列概率；不能因 ESM3 模型具备其他潜在模态就声称当前路径消费坐标。选区可依赖 evaluation，掩码与本 alias 所见序列要同源。 |
| [`dplm`](../../astrolabe/mutators/dplm.py) | 从当前蛋白序列、selector 排除位点和预算构建序列生成输入，输出完整样本；原生模型不需要结构，但 selector 可以。初始化角色与 Mutator 的序列条件、样本和运行 owner 要单独绑定。 |
| [`ligandmpnn`](../../astrolabe/mutators/ligandmpnn.py)、`mpnn` 的 probability 及相应 Ligand/soluble/protein 权重 | 准备主结构、可选 supplemental 结构、固定/对称位点与 selector；通用 `BaseMutator` 可先准备 Predocker。普通旧字符串 selector 空集可能回退。原生结构解析所见的残基、工作序列和坐标须逐模式验证，不能因统一后端名断言都消费相同的工作序列。 |
| [`grouped_ligandmpnn`](../../astrolabe/mutators/ligandmpnn.py) | 复用 Ligand 结构和 selector 输入，按共享 protomer 分组多个状态；每个状态的来源及可编辑 identity 必须对齐，不能按同序列猜共享关系。 |
| [`ProteinMPNN`](../../astrolabe/mutators/proteinmpnn.py) | ProteinMPNN 的现有适配继承 Ligand 结构/固定位置准备，模型权重不同；不能把同一入口内的不同权重当作相同输出或不同坐标可自动配对。 |
| [`MultistateProteinMPNN` / `multistate_proteinmpnn`](../../astrolabe/mutators/proteinmpnn.py) 与 `FarApartTiedMultitargetLigandMPNN` / `far_apart_tied_multitarget_ligandmpnn` | 走多状态布局、坐标与状态权重，并在同步位置上形成联合输入；沿继承的结构和 selector 边界核对每状态实际顺序、映射及正负状态。Far apart 旧入口调用对应 tied 变体；不可把其联合推理当各状态概率平均。 |
| [`mpnn` 的 logits 模式](../../astrolabe/mutators/mpnn_logits.py) | 继承结构/selector 准备，额外构造各链条件序列；proposal 的 `compute_proposal(..., working_sequences=...)` 已有显式工作序列入口，但普通入口与不同后端不因此自动具备独立可见性。按共享 Segment 校验残基，不改变已确定的 logits 科学口径。 |
| [`nemo`](../../astrolabe/mutators/nemo.py)，含当前 `mpnn.backend: nemo` | 仅一个活动骨架装配和可设计蛋白链，selector 转成 editable mask，关闭空集回退；传递 `proto.sequence` 和坐标。其 [runner](../../astrolabe/mutators/wrappers/nemo_runner.py) 校验坐标链序列与 parent 一致；当前普通 stack 标记 exclusive，不能与别的 Mutator 直接串联。 |
| 引导式 [`membranempnn`](../../astrolabe/mutators/membranempnn.py) | 单装配/蛋白链，当前序列必须与坐标残基一致；还从结构、膜参考、表面和深度求可编辑位置，与 selector 求交。当前普通 stack 标记 exclusive；不能将引导模式的选择/组成约束误当作所有原生膜标签模型行为。 |
| [`dynamicmpnn`](../../astrolabe/mutators/dynamicmpnn.py) | 使用 Ligand helper 准备结构、固定位置和 selector，再送**独立 DynamicMPNN runner** 进行多个同步构象联合推理；其 Predocker owner 也是 helper。每一状态和共享位点都要绑定，不能仅改外层 alias 就声称工作序列及结构均已统一。 |
| [`nampnn`](../../astrolabe/mutators/na_mpnn.py) | 当前 protomer 序列与选定坐标用于构建蛋白/RNA/DNA 物理链轴，selector 约束位点；需要明确的链/残基映射，且当前要求不同物理链有独立 protomer。普通和提案准备均有不同代码路径，逐路径核对 Predocker 和来源。 |
| [`esmif`](../../astrolabe/mutators/esm_if1.py) | 以选定结构的 N/CA/C 坐标及当前序列的固定位置构造条件输入；selector 输出影响固定位置，不能只核对序列长度就认定结构/位置身份一致。其结构可以经过 Predocker。 |
| [`carbondesign`](../../astrolabe/mutators/carbondesign.py) | 根据结构准备单链输入、模型返回概率后再用 selector 冻结位置；普通路径缺结构或模型时有警告并跳过。`BaseMutator` 的 input 准备可传 Predocker 结果，但 output 阶段又收到原 evaluation：如果 selector 依赖被 Predocker 改变的几何，模型与 selector 可能读不同结构；这是静态调用链推断，尚未复现。批次路径与普通路径需分别核对。 |
| [`motifbreaker`](../../astrolabe/mutators/motif_breaker.py) | 读取结构二级结构及 `helix_selector`/`loop_selector` 生成 motif 编辑。普通类在初始化保存 `position_selector`，本文件的普通 prepare/output 没有消费它；[`proposal_batch._motif_proposal`](../../astrolabe/mutators/proposal_batch.py) 则显式应用该 selector。普通路径可否突破所配置选区需真实入口复现；迁移要消除两条路径差异，不静默忽略通用 selector。 |
| [`rfd4`](../../astrolabe/mutators/rfd4.py) | 从当前装配序列与 `evaluation_scores.complex_paths` 构造联合生成请求，严格检查结构链序列与输入一致；常规局部生成读取 selector，但 variable reconstruction 目前明确拒绝 `position_selector`。该类覆写 `mutate()`，不能仅凭通用 `BaseMutator` 的 Predocker 包装推断它已支持相同结构来源；当前 ordinary stack 也标记 exclusive。 |
| [`proton_pottsmpnn` / `Proton-PottsMPNN`](../../astrolabe/mutators/proton_pottsmpnn.py) | 当前序列、结构、可变掩码和 selector 形成联合完整提案，并对 binder、链映射、共享/固定等设置专门校验；普通多 Mutator stack 要求 pre-update。能量属于原方案及其输入状态，不能自动移给后续改变后的最终序列。 |
| [`vdm_pair`](../../astrolabe/mutators/vdm.py) | 读取指定复合物、当前序列、坐标与 selector，并校验结构序列、binder 和位置映射；输出耦合编辑及 preview 结构。此 preview 与该方案是同一来源，后续消费不得配到其他候选。 |
| [`vdm_ligand`](../../astrolabe/mutators/vdm_ligand.py) | 当前要求一条蛋白受体和固定 CCD 配体，selector 作用于受体位置；同时维护配体原子/共价约束。普通 stack 标记 exclusive，输出结构、位置及序列不得随意拆配。 |
| [`vdm_proton`](../../astrolabe/mutators/vdm_proton.py) | 继承 Proton 的输入与 selector，并额外要求当前 `vdm_pair` roles/preview 或显式 packet；preview 坐标、配对身份、原始结构和工作序列要一起核对，不能自动用其他候选的 preview。 |

**范围核对：**上述覆盖 `base.py` 中 27 个工厂装饰器（大小写/下划线旧别名合并显示）。当前 [`mutator_implementation`](../../astrolabe/mutator_config.py) 还将 `mpnn.backend` 的 `dynamicmpnn`、`nampnn`、`proton_pottsmpnn` 映射到各自工厂；它们当前使用的输入仍按上表对应独立后端核对，不因此改变用户选择的五后端目标或推断不同模型已归并。[`surfpro.py`](../../astrolabe/mutators/surfpro.py) 与 [`surfdesign.py`](../../astrolabe/mutators/surfdesign.py) 虽有类，但在 `mutator_config.py` 被明确禁用、不是可直接使用的已注册入口；[`nucleic_acid_design.py`](../../astrolabe/mutators/nucleic_acid_design.py) 是存在的类但本工厂清单未登记。不能因文件存在就当作已启用能力，也不能据此自行删除。

**共同迁移问题：**① 为每个 Mutator 的上游序列可见性绑定同一份有效工作状态，并分别传给 selector、原生模型和结果对账；② 将所选结构 alias、Predocker 交付、Selector 使用的坐标和模型实际读取坐标同时核对；③ 保留联合样本及共享 Segment 身份；④ 对不支持的输入/模式在能确定时 fail fast，不静默替换模型、结构或未显式请求的预测；⑤ 用户已决定空选区跳过并报警，普通/批次/专用入口都要接入。NeMO、膜引导、RFD4、vdM-ligand 的 ordinary exclusive 标志与多 Mutator 目标存在明确差距，能否解除须逐后端验证原生预算、联合性及源数据，不能简单删除保护。

**示例：**前一个序列 Mutator 将 A10 由 A 改为 V，后一个 NeMO 配置为读取前面的工作序列，但所选父结构 A10 仍为 A。当前 NeMO runner 发现序列与结构不一致会拒绝；RFD4 和引导膜后端也有明确的一致性检查。用户已纠正先前决定：目标行为不是因为这个不一致直接报错，而是先将所选结构同步为包含 A10V 的派生结构，再交给下游 Mutator 和默认 Selector。当前不支持的组合、无法安全映射或同步失败时仍明确报错，不得悄悄改用旧序列、伪造坐标或当成候选科学拒绝。

**用户决定，待实施：**（1）Mutator 显式选择 Vina/RFD4 等输入结构时，依赖结构的 Selector 默认跟随同一份实际输入；可显式指定其他 selector 结构来源，两者各自核验并绑定。（2）Mutator 配置为看见上游序列时，若所选结构的序列落后，直接在该结构上应用对应修改，交付与工作序列一致的**派生结构**；此前“默认仅报错、不自动适配”的选择已由用户更正。没有看见上游序列的 Mutator 仍按其允许的序列和所选结构绑定，不能把其他分支编辑带入。此操作不是新结构预测，不把父预测的置信度重标给派生结构；不静默触发 AF3 等额外预测，不改写原始结构或已接受父状态。

**直接改结构的实现线索与边界：**[`mutate_structure_to_sequence`](../../astrolabe/posthoc/rosetta_direct_channel.py) 已有 PyRosetta `MutateResidue` 的结构按序列修改路径；[`_thread_worker`](../../astrolabe/losses/ph_binding_endpoint.py) 在特定 posthoc 场景使用 `SimpleThreadingMover`，仅替换修改位点的侧链并保留主链和未编辑原子，且明确检查二硫键。这是已有实现线索，不表示任何一种方法已是 Mutator 通用入口或支持全部化学状态。应先检查位点/链与共享 Segment 映射、旧新氨基酸、固定/PTM/共价和配体约束，按后端真实需要生成正确残基与原子；保持未修改部分，避免将仅改残基名当作正确结构。同步产物绑定原结构、工作分支、应用的编辑和实际方法，在 Selector/Mutator 消费前核对序列与坐标；不支持的约束或无法可靠同步时显式拒绝。是否保留骨架、如何处理侧链构象和依赖后端的额外条件是待设计及逐后端验收，不把 posthoc 方法直接宣称为已验证的通用解。

### 普通提案请求与结果应用

`BaseMutator._mutate_steps` 先准备当前 alias 的有效输入。`OrdinaryMutationProposals` 随后用 `native_call("mutation", ...)` 包住计算。主输入和 gate 参考输入各有自己的 `OrdinaryProposalBinding`。`OrdinaryProposalComputation` 交付原始输出、已有原生请求回执，以及可选的确定不可行原因。alias 队列应用和 `stack_pre_update` 留在该调用返回之后。显式 `legacy` 仍以整个 alias 调用进入原兼容路径。两条路径保持现有公开回执格式。

| 持久化数据 | 现有协议及用途 |
| --- | --- |
| 有效请求 | `PreparedTrajectoryCall` 的输入身份绑定当时的 stage、执行阶段、父修订、alias、slot、主输入或参考输入、工作序列、待提交编辑和评价调用。恢复 owner 保留已准备的参数与实际结构来源，数值树使用 `NUMERIC_TREE_CODEC`，结构和评价引用使用所属 codec。 |
| 计算结果与 RNG | Runtime 在同一个 `completed` 尝试保留结果和 `RNGReceipt`。完成重读恢复 `after` RNG 后交付原 `OrdinaryProposalComputation`，避免再次调用原生计算。原有下游采样和约束从这份结果与 RNG 继续，alias 队列只在应用成功后发布。 |
| 计算期的科学状态 | 对计算过程中会变更科学游标的 owner，保存该阶段的 `ScientificState.to_dict()`，沿 `design_codec` 持久化，并由家族 `restore_state` 验证协议、版本和请求绑定。恢复 owner 在结果应用前重建这份状态。队列提交和接受产生的状态仍随原 Trial 检查点保存。只有具有对应投影的家族可声明此阶段支持恢复。 |
| 联合生成 | 通过 `GeneratedStructureRecord` 和已有的生成文件 codec 保留原候选、生成候选、样本、已验证坐标与请求来源。重读时由同一记录提供坐标和序列给原 apply 与 Evaluator，公开生成索引仍沿用原格式。 |

只有终态 `completed` 能交付原计算结果。已发出且缺可信终态的原生尝试继续由 Runtime 标记为未知。显式重试及其关联回执由恢复 owner 管理。

<a id="mutator-responsibility"></a>
## 输入、输出和归属

**Mutator 回答“在这份父状态、下一步输入和编辑约束下，可以提出什么候选”**。它拥有提案算法及原生采样；阶段策略决定总编辑预算，Selector 表达选区，Predocker 提供派生结构，搜索决定消费哪个候选及何时提交。Mutator 可以物化工作序列给有序的下一步，不能就此替换已接受状态，也不能在评估失败时自行重抽一个候选冒充原请求。

| 边界 | 合同 |
| --- | --- |
| 结构 | 默认使用本轮 Evaluator 结构，可用 `.<module_alias>.structure` 显式选已评估 alias，也可在 Mutator 前经 [Predocker](../predockers.md)。保留原结构与实际消费的派生结构引用，不能把派生结构冒充新的预测证据。 |
| 序列和位置 | 传入本请求真正使用的工作序列和 [Selector](09_selector.md) 选区；按已声明的 shared Segment identity 对齐。同一可变设计位点的副本不是独立编辑预算，不能越过固定、锁定、PTM 或共价约束。 |
| 数量 | `stages.*.mutation_num` 约束可修改的独立设计位点，和模型原生样本数、批次抽样次数、最终实际替换数不同。每个候选都核对其预算；联合提案不能先超预算再随意删改。 |
| 已采样编辑 | 返回能映到设计位置的编辑及来源请求。MCMC 已采出的替换不需要伪造模型置信度。改变结构的操作须把实际序列、坐标与同一个提案绑定。 |
| 原生联合样本 | 一个 `AtomicSample` 持有不可拆的 Segment 序列、可选坐标和原生来源。具备结构的样本只有在坐标仍对应整份工作序列时才可交接。RFD4 重构须声明可变长度范围，不把插入/删除当成逐位替换。 |
| 待采样分布 | 明确位置 identity、字母表、数值口径（概率、logit、log probability 或经验频率）和它所依赖的序列/解码条件及样本。先核对可比较性，再合并；不能把任意 model score 当作概率。 |
| 混合输出 | 可以给部分位点具体编辑，剩余位点给分布。v1 MPNN 可配置 `commit_probability` 物化达到阈值的非原残基编辑，不等于所有模型已有统一“高确定性”。同一 alias 在同一位点不能因同时返回编辑和分布而重复占权。依赖不同已采样前缀的分布不能直接混用。 |

提案回执不是预测结果、接受决定或 stage commit。显式零预算、无合法编辑、后端失败和已发出但结果未知必须可区分。

## 什么变化需要扩展接口

| 需求改变了什么 | 应扩展哪里 |
| --- | --- |
| **只换输入结构、可编辑位置、激活条件或数量** | 复用结构引用、Selector、stage 预算与现有配置。按请求重新绑定工作状态和有效设计位置，不把原生每次采样条数当突变预算，也不为特定靶点增加 Mutator 类型。 |
| **同族新后端、同种原生输出** | 复用 [MutatorRegistry](../../astrolabe/mutators/registry.py) 与家族合同，适配坐标输入、输出编号、字母表及值域；后端专有参数留在适配器。换计算位置、进程或常驻方式改资源 owner，不借机改抽样顺序、随机流或提案数量。 |
| **出现消费者无法表达的提案** | 例如从独立位点分布变为条件联合分布、或同时生成坐标时，在请求/回执明确实际解码前缀、预算语义和序列–坐标绑定，连同组合器及 Evaluator 消费端一起扩展。旧消费者不支持时明确拒绝，不截断耦合提案、不擅自用旧坐标。 |
| **改变候选如何组合、评估或接受** | 有序/无序归约、分布融合和组合抽样属于提案组合；评估数、先后、接受及父状态切换属于 Trial/Stage/Search 策略。换档位或策略要独立选择，不能用 daemon 返回顺序或可用 GPU 数暗中决定。 |

## 组合与候选批

<a id="mutator-proposal-direction"></a>
### 用户确定的多 Mutator 新方向（2026-12-05，待实施）

以下会改变现有提案分布和部分旧配置的行为，不是已经实现的等价迁移；下方现状盘点和历史规则只描述当前代码。新配置的名称、默认值和迁移对照须在方案确定后共同核对。

1. **各 Mutator 显式声明输入序列。** 是否读取前面 Mutator 已形成的工作序列，由该 Mutator 的参数控制；需要上下文时开启，不需要时关闭。后者应绑定对应父态而非意外读取可变工作序列；前者必须有明确的执行依赖和工作分支。序列、结构和参考身份均要一致；如果上游改变序列使结构失效，不能借用旧坐标。参数名称、缺省及旧配置映射待定。
2. **先形成各自的实际突变方案，再组合或选择。** 不再把多个 Mutator 的概率分布平均后统一抽样作为目标方案；各后端可以使用自己原生的概率分布实现其内部采样，但输出必须能识别实际编辑或不可拆的原生联合序列–结构方案、来源和条件。共享编辑预算、固定位置、联合样本及明确的依赖仍须遵守；不以裁剪耦合样本代替预算约束。
3. **给方案提供可解释的打分证据，用于后续选择或排名。** 熵、困惑度等是候选指标；用户决定保留真实分数，缺少可比依据时不自动做跨模型排名，不能以零或虚构置信度补缺。池中重叠冲突按下条用户选择随机解决；精确指标及其在其他筛选或排名环节的作用仍待确定。模型不确定性不是突变对目标有利的证明，不能把父态 pLDDT、没有原生概率的已实现方案、或单条样本的经验熵冒充统一的模型置信度。
4. **不自动分配或预分割位点。** 需要限定各 Mutator 的工作区域时由用户配置 Position Selector。线性模式中，一条工作分支内，前面 Mutator 已经实际突变的共享 Segment 位点，后续 Mutator 不得再突变；这与后续 Mutator 是否读取上游工作序列的独立参数分开。池模式中，实际突变方案发生位点重叠时，在冲突方案之间随机选一个，不按分数默认跨模型排名、不平均概率。涉及不可拆的联合方案时保持整份方案和其结构绑定，不能为了处理单个位点把它拆开；不支持安全组合的后端明确拒绝。随机选择应绑定 seed、实际来源和 RNG 状态以便复现，不依赖后端完成先后；不声称迁移后随机流与旧算法数值等价。
5. **重复未接受的突变方案需要降权。** 用户确认先针对同父态下重复出现的完整方案或组合降权；有额外证据后再考虑归因到单个突变。选择完整方案还是组合的精确身份、次数窗口、衰减、恢复、跨父态范围和是否默认启用仍待确认。候选未通过模型评价与原生请求失败、提案不可行、未知状态不是同一种拒绝；一次含多个编辑的整体拒绝也不自动证明每个编辑各自有害。
6. **提供可选高熵 cutoff，默认关闭（用户决定，待实施）。** 启用时，对于可以独立选择的位点，只排除熵超过阈值的位点，不因其超阈值而丢弃同一方案中其他独立位点；对于不可拆的联合方案，只要其中有位点超过阈值，就拒绝整份联合方案，不能裁剪后保留其余部分。这里“超过”是严格大于，等于阈值不因这一规则被排除。联合序列–结构必须一起保留或拒绝；整份联合方案被拒绝不等于自动拒绝候选中其他无关的独立方案。熵定义、数据来源、阈值单位及缺少所需分布时的行为待定；所有位点被排除后的具体状态也需明确。高熵表示所用模型分布较分散，而不是证明该突变一定不好；阈值不能静默套到没有同口径分布的后端。

**实现线索与差异：**现有 [`AliasProposal`](../../astrolabe/mutators/proposal_contract.py) 同时可承载分布、离散样本和不可拆联合样本，但不保证每种后端都有可比的逐编辑置信度；DPLM 的 [`entropy_norm` 遥测](../../astrolabe/mutators/dplm.py)是已有质量统计，不能未经核对当成每个编辑的熵。现有 LigandMPNN 的 `entropy_cutoff` 默认 `None`，但它不是所有后端通用合同：普通路径 [`select_mutation_sites`](../../astrolabe/mutators/utils.py) 用自然对数计算熵，批次路径 [`_entropy`](../../astrolabe/mutators/proposal_batch.py) 用以 2 为底的对数；现有 ranked pool 对已有具体编辑的 cutoff 分支也不同。数值阈值不能直接跨这些路径复用。`Decisions` 有接受/拒绝 assessment，但需要核对 proposal 来源和单个编辑之间的对应才能做降权，不能从整体接受记录直接推断因果。

#### 各 Mutator 的分数证据与默认提案边界（2026-12-05）

用户确认“反复未接受的突变方案”，并要求默认每个 Mutator 交付具体方案而不是向组合器交付待跨 Mutator 平均的概率。这里是**组合边界**：模型内部可以先计算概率再采样；零预算、无合法编辑、不可行和执行未知应有各自状态，不强造突变。DPLM、NeMO、引导式膜模型、vdM 和 RFD4 等可能输出不可拆的整组或序列–结构联合样本，必须整体保留。先前已决定的单个 MPNN 内部多状态 `probability`、`logits` 和 `far_apart` 模式与跨不同 Mutator 的平均是不同边界，本次决定不取消这些模式。

下表依据 [`base.py` 的注册工厂](../../astrolabe/mutators/base.py)及相应提案/遥测路径盘点；“可计算”不表示当前已作为统一分数发布，不表示可以跨行直接比较。类型别名按实际工厂归组，不代表后端迁移已完成。

| 注册类型/家族 | 当前代码可见的提案和分数证据 | 边界与适配 |
| --- | --- | --- |
| `mpnn`、`ligandmpnn`、`grouped_ligandmpnn`、`ProteinMPNN`、`MultistateProteinMPNN`、`FarApartTiedMultitargetLigandMPNN`，含 Ligand/soluble/Protein 模型及多状态 | [Ligand 适配器](../../astrolabe/mutators/ligandmpnn.py)和[批次适配器](../../astrolabe/mutators/proposal_batch.py)交付 `sampling_probs`，部分路径还有 logits/log_probs；可从实际使用的概率行计算熵和采样残基概率。 | 温度、bias、mask、多状态归约及自回归条件会改变口径。当前批次仍向组合器输出分布，迁移时需先按该 alias 原生条件形成实际方案，并绑定当次分布；不可假设概率行代表完整联合概率。 |
| `membranempnn` | [引导路径](../../astrolabe/mutators/membranempnn.py)输出完整样本，记录每位点采样分布的熵和所选残基概率，也记录膜组成分数和窗口统计。 | 组成分数是特定设计目标，不是通用置信度；`predictive_perplexity` 是 `exp(平均预测分布熵)`，不是所选序列的负对数似然困惑度。普通原生膜模型与引导模式分别核对。 |
| `nemo` | [NeMO](../../astrolabe/mutators/nemo.py)选择一条完整原生序列，按其返回概率计算每位点自然对数熵和所选残基概率。 | 当前为单活动链和完整样本；不得拆分改变原生样本或假设已支持共享池。 |
| `dynamicmpnn`、`nampnn` | [DynamicMPNN](../../astrolabe/mutators/dynamicmpnn.py)返回联合状态 `sampling_probs`；[NA-MPNN](../../astrolabe/mutators/na_mpnn.py)返回蛋白/RNA/DNA 概率行。 | 单独成方案后可计算声明口径的位点熵；状态归约、物种字母表及允许字符不同，不能把原始熵或分数当作跨后端统一标尺。 |
| `proton_pottsmpnn` / `Proton-PottsMPNN` | [Proton-Potts](../../astrolabe/mutators/proton_pottsmpnn.py)交付完整序列编辑及 selected、可选 `seed_energies`、`final_potts_energy` 遥测。 | 能量是模型及状态特定的方案级量，不是概率或逐位点熵。旧编辑元组把缺失能量变为 0，且将同一个值投影到多个位点；不能据此宣称逐位点能量。 |
| `esm2`、`esm3`、`esmif`、`carbondesign` | 分别见 [ESM2](../../astrolabe/mutators/esm2.py)、[ESM3](../../astrolabe/mutators/esm3.py)、[ESM-IF1](../../astrolabe/mutators/esm_if1.py)、[CarbonDesign](../../astrolabe/mutators/carbondesign.py)；现有路径提供采样概率，可计算熵和所选残基概率。 | mask、温度、结构输入和解码条件不同。ESM-IF1 的概率依赖实际采样前缀，不能拿来自不同前缀的行拼成未经证实的联合 likelihood。 |
| `dplm` | [DPLM](../../astrolabe/mutators/dplm.py)和[适配器](../../astrolabe/mutators/proposal_sequence.py)提供完整采样序列；质量过滤遥测有 `entropy_norm_mean`、通过数等。 | 此 `entropy_norm_mean` 来自**序列氨基酸组成的经验熵**并在样本间汇总，不是生成模型逐位点预测熵，也不是逐方案似然。[质量过滤实现](../../astrolabe/mutators/wrappers/dplm_quality_filter.py)；缺分不得当成 0 熵。 |
| `mcmc`、`pore_blocker_mcmc` | [随机替换](../../astrolabe/mutators/random_substitution.py)使用随机/配置氨基酸分布，可有规则生成概率及 parent 选位信息；pore 变体另记录激活情况。 | 随机策略分布的熵不是训练模型对突变的置信度。不能因它均匀或熵高，就默认禁止用户明确选择的随机探索。 |
| `xmix`、`motifbreaker` | [XMix](../../astrolabe/mutators/x_mix.py)给出随机具体序列及位置/X 数量；[MotifBreaker](../../astrolabe/mutators/motif_breaker.py)按规则给出 motif 编辑。 | 当前没有声明可比的模型概率或方案置信度；规则触发、X 比例和候选质量不是统一分数。 |
| `rfd4` | [RFD4](../../astrolabe/mutators/rfd4.py)输出联合生成结果；输入可携带父评估的逐位点分数。 | 输入的父态选位分数不是生成样本分数；当前 `GenerationResult` 未声明通用序列熵/困惑度。不得拆开坐标和序列。 |
| `vdm_pair`、`vdm_proton`、`vdm_ligand` | [vdM pair](../../astrolabe/mutators/vdm.py)与 [vdM proton](../../astrolabe/mutators/vdm_proton.py)交付几何相关方案及元数据；[vdM ligand](../../astrolabe/mutators/vdm_ligand.py)还记录 placement 的 `ligand_rmsd`、`template_c_score`。 | 几何/template 分数按其原生定义适用，非氨基酸熵；必须绑定完整 placement 与来源，不能假装联合方案具有零模型熵。 |

**熵与困惑度的使用建议（未决）：**对同一模型、概率定义、温度、允许字母表、上下文和位点作用域，预测熵 `H(p)=-Σp log p` 可用于识别预测分布是否分散及可选 cutoff；它对同一分布中任意被抽中的残基都一样，因此不能单独区分同一位点的两个具体替换。实际替换的 `-log p(选中残基)` 或与原残基的 log 概率差可提供另一种证据，但必须核对是否正是采样时的条件分布，且并不等于目标函数改善。20 种氨基酸均匀分布为 `ln(20)` nats；不能拿没有与之同一语义的随机规则、核酸四字母表、Potts 能量或几何分数硬排。熵底数可转换，温度、掩码和模型语义不能仅靠归一化消除。

困惑度有两个不同定义：预测熵的 `exp(H)` 是分布有效选择数，与同口径熵排序完全相同；所选序列的 `exp(-mean(log p(所选残基|上下文)))` 是序列条件似然/交叉熵的变换，会随所选残基变化。多位点需要真实联合分解或明确的伪似然协议，不能把不相容前缀的概率行当联合似然。蛋白模型似然与实验适应度可能相关但不等价，且依赖模型和数据；见[蛋白模型与变异效应研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC12068927/)和[模型缩放研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC12330683/)。不增加隐式外部评分或捏造缺失分数。

#### 重复未接受的方案：用户选择完整方案或组合降权（待实施）

用户选择先对同父态下重复出现的完整方案或组合降权，不因组合被拒绝就将责任分摊给每个突变；有额外证据后才考虑单突变归因。以下软降权公式是待讨论的实现建议，不是用户已选定的算法、参数或默认启用状态。

1. 保留已消费候选与其精确方案集合、父修订、有效序列/结构、stage、目标和具体评估的对应；只在完成真实评价且 Decision 给出未接受时记一次负反馈。不可行、模型失败、未知、尚未评价、未领取的重复抽样和技术重试不算新的负反馈；重复使用同一评估结果不冒充新的独立评估。Metropolis 随机拒绝是搜索决定而非证明方案有害，应单列并由策略决定是否采用；stage-entry 与 mutation acceptance 也不可混淆。
2. **优先对相同条件下重复出现的完整方案或完整组合降权**，不将一次组合拒绝归因于每个编辑；即使事先分割位点，也只能知道每个编辑来自哪个 Mutator，不能证明哪个导致拒绝。只有存在额外可核对对照或明确归因模型时才考虑逐位点/逐替换反馈。精确身份包含父态和相关依赖；跨父态推广须用户单独选择。
3. 可选公式示意：`有效权重 = 原始权重 × exp(-λ × 近期拒绝计数)`；`λ`、窗口和最低保留权重均待确定，避免把示例当默认。只影响尚未派发的相同父态候选选择；已派发/已领取候选不回改，不丢弃回执。若全部权重不可用，明确报告而非偷偷补分或重抽。是否压低同一批次中的其他不同方案、何时恢复和父态变化后如何处理仍需决定。
4. 这会改变抽样概率、RNG 消费及搜索轨迹，不是实现层优化；要与 Trial/Search 的接受和预算 owner 共用记录与恢复合同，不能另建不可追溯状态或大量逐步文件。若用户需要严格的 Metropolis-Hastings 平稳分布，还须审查前后提议概率、反向概率及自适应条件，不能声称当前接受规则自动满足。

### 多 Mutator 抽样与候选供给盘点（2026-12-05）

以下是代码现状，不是新的默认策略。用户要求进一步统一多 Mutator 的最终序列采样和候选池；组合策略、冲突权重和迁移时的默认行为仍待讨论，不得把策略改动称为等价迁移。配置解析见 [`ProposalBatchConfig`](../../astrolabe/mutator_config.py)，批次生成与逐次领取见 [`proposal_batch.py`](../../astrolabe/mutators/proposal_batch.py)，不可拆样本及冲突见 [`proposal_composition.py`](../../astrolabe/mutators/proposal_composition.py)。

| 入口或配置 | 各 Mutator 看到什么；怎样形成候选 | 影响 |
| --- | --- | --- |
| 未配置 `proposal_batch` 的普通路径 | 按 stage 的 Mutator 顺序调用并排队；`stack_pre_update` 可先将待处理编辑应用到工作序列，再让后续 Mutator 读取。 | 不等于默认把所有 Mutator 的概率行平均，也不预先生成一池候选；同一 Segment 位点已有待处理编辑时，`Segment.add_mutations` 不加入后来的编辑。是否预更新会影响下游条件和随机流。 |
| `sequential`，默认 `remaining` | 每次抽样在独立工作分支按顺序调用；下游读取上游后的序列，可显式读取同分支结构；按当前生效编辑计算剩余共享预算。 | 次序、条件、结构绑定和预算都会影响候选；后续改序列可使上游坐标失效。`allocated` 则使用逐 alias 配额。 |
| `unordered`，`allocated` | 共同父态准备提案；同一位点有提案的 alias 各一票混合离散编辑或概率行，再抽样。 | 原生返回更多条不意味着该 alias 自动得到更多票；原生联合样本与冲突处理不能拆成独立位点。 |
| `unordered`，默认 `auto` | 多个支持入池的独立 Mutator 且无显式权重、结构交接和预取时，选择共享 ranked pool，以可用父 pLDDT 排序；否则回到 `allocated`。 | 添加 alias、显式权重或其他条件可能切换整个组合规则。缺父 pLDDT 的项目排在有值项目之后；父态分数不是候选预测分数。 |
| `pool`，默认 `ranked_pool` / `entropy` | 各 alias 基于共同父态供给，用共享预算按位点或不可拆联合方案抽样；显式 pool 按下文质量加权。 | 与 `unordered` 的自动 ranked pool 不同：后者按排名采样；低熵只是该算法的偏好，不证明不同模型的置信度可直接比较。 |

以下数量不可互换：`stages.*.mutation_num` 是当前共享可编辑位点预算；模型自己的采样数是原生调用参数；`proposal_batch.count` 是组合抽样次数上限（1–256），不是唯一候选数，也不是 Evaluator 次数；`dispatch_count` 是受支持场景下可推测派发的评估上限，默认 1，不是自动 best-of-N。候选按抽样顺序交给 Trial，接受决定仍由 Trial 执行；推测派发的结果可能因父态变化而不用作决定。已领取、已派发与最终接受是不同状态。

去重键由序列、结构记录及 generated 的键组成，并非只按序列去重；每次抽样仍保留顺序、来源和不可行原因。重复或不可行也占用抽样次数，不自动补抽到指定唯一数。可复用的候选受父修订、实际序列、评估、位点约束和依赖等限制；接受或其他相关状态变化时必须重新检查，不能把旧父态候选当作当前父态样本。联合序列–坐标必须绑定同一原生样本，不靠序列相同推断结构对应。

**待用户决定：**组合与候选供给的具体接口、实际方案的指标、重复拒绝的降权公式与生效范围、cutoff 的熵口径及缺分行为，以及旧配置如何在保留科学行为或明确提示变更之间迁移。无可比分数时不自动跨模型排名、池内冲突随机选择、线性分支已突变位点不可再突变、先对完整方案或组合降权，以及 cutoff 对独立位点和不可拆联合方案的处理，均已是用户决定。不要为候选池引入无必要的逐步文件；实际必须保留的请求身份、抽样顺序、失败和恢复证据仍须能核验。

#### 不预分配位点：线性与池模式（用户决定，待实施）

当前 [`mutator_position_selector`](../../astrolabe/mutator_config.py) 可为各 alias 指定选区，但不会因此自动证明它们互不重叠。用户不要求系统分区：有区域要求就由用户配置 Selector。[`prepare_exclude_sites`](../../astrolabe/mutators/utils.py) 将选区与可变掩码相交；部分旧调用对空选区可退回全部可变位点。迁移时须核对各入口的空选区语义，避免显式限定范围后被隐式扩大；空区是跳过还是错误，按能力和配置明确诊断。

位点选区与编辑预算是两件事：前者规定某 alias *可以*处理哪些共享 Segment 位点，后者规定实际一次提案最多可使用多少位点。当前 [`current_mutation_count`](../../astrolabe/mutation_budget.py) 按 stage 的 `mutation_num` 和 alias 权重计算配额，并非不重叠分区。像 [DPLM](../../astrolabe/mutators/proposal_sequence.py) 对共享位点的全部出现位置联动遮罩；[NeMO](../../astrolabe/mutators/nemo.py)、[引导式 MembraneMPNN](../../astrolabe/mutators/membranempnn.py)及 [RFD4](../../astrolabe/mutators/rfd4.py) 当前具有独占或整体样本限制，不能宣称它们已经能任意与其他 Mutator 并用。

当前线性批次在每个 Mutator 后应用工作序列并重新建立 `_Base`；不能仅由此认定它已跨调用屏蔽先前实际改动位点。[`Segment.add_mutations`](../../astrolabe/core/protomer_config_parser.py) 对同一尚未应用队列中的位点不加入后来的编辑，但队列应用后的行为需要另外实现和验证。当前池路径既有跨 alias 概率平均，也有按 entropy/pLDDT 选择的 ranked pool；它们均不等于新要求的“实际方案重叠时随机选择”。新行为须覆盖共享 Segment、固定/PTM/锁定约束、实际改动位点和不可拆联合样本；显式报告不支持的组合，旧配置迁移不得静默声称数值等价。

**显式组合模式。** `mutator.proposal_batch.mode: sequential` 在临时工作副本中依序应用
每个 Mutator 的提案，下一个 alias 读取前一个产生的工作序列；接受仍由 Trial 决定。
默认 `selection: remaining`，每次从当前工作序列重新计算剩余共享位点预算；需要旧的
逐 alias 配额时显式选择 `allocated`。`mode: pool` 则让各 alias 从同一父态供给，
默认 `rank_by: entropy`，每个候选仍受同一个 `stages.*.mutation_num` 限制。
旧 `stack`、`unordered` 名称及其默认选择规则保留，避免静默改变旧运行。

新 `pool` 的采样质量为 `n * exp(-h / rank_temperature)`：`n` 是该位点实际提供的
离散替换条数（包括重复），一行待采样分布算一个供给项；`h` 为概率行或实际离散替换
经验分布的 Shannon 熵除以 `log2(字母表大小)`。不把原生联合采样概率改称边际概率。
vdM 等已经实现的不可拆联合方案，各作为一个条件熵为 0 的供给项；这不声称其生成器的
原生熵为 0。它们不受“缺少概率行”排除，合法且能放进剩余预算时始终有正采样质量；
正权重不保证在有限次数中必被选中。冲突和放不下的整组不拆分。
同位点先按各 alias 的上述质量混合替换，再在可容纳的位点/联合方案间按质量抽样。
选 `rank_by: parent_plddt` 时以所改位点父 pLDDT 均值替代 `h`，缺值拒绝；它偏向父态
低置信度区域，不是候选置信度。`rank_temperature` 默认 1，必须正且有限，越低越偏好
低熵/低父 pLDDT。极小权重截到 `exp(-700)` 以保持合法零熵和非零熵供给项可表示。
`pool_eligibility`、每抽的 `ranked_selection` 和 `composition_rng` 记录实际供给、
权重、预算、选择概率及本地 composition RNG 前后状态。压缩重复序列不会覆盖每抽的来源。
此显式模式改变组合抽样规则，不是旧无序模式的数值等价优化。

**共享预算的 ranked pool。** 已使用 `mutator.proposal_batch` 的无序阶段，如果有多个
支持入池的独立 Mutator、且没有显式 `mutator_weights`、结构交接或异步补货，就默认使用同一池。
默认按有可比数据的父 pLDDT 排名；未测提案没有数值，排在有值项之后，彼此同级。
也可显式配置 `mutator.proposal_batch: {count: 1, mode: unordered, rank_by: entropy}`，
或指定严格的 `parent_plddt`（缺值则报错）。各生产者最多按同一个全局 `mutation_num` 提供提案；这是
提案上限，不是各自实际消耗的编辑配额。已知不可行的生产者留下原因，其他生产者仍可供料。
按共享 Segment 位点去冲突，然后按全局排名有种子地抽样，累计占用不超预算。联合序列–坐标
提案作为完整组进入；整组放不下或冲突就跳过，不拆分。重构和依赖上一步的提案不走无序池。

- `parent_plddt` 先选父态低 pLDDT 区域；联合组按所改位点父态 pLDDT 的均值排名。
  这不是突变后的置信度，也不启动额外预测。 `entropy` 则以同口径的已发布概率行计算归一化熵，
  低熵优先；离散编辑用经验熵，已实现的联合方案用条件熵 0，两者均不冒充原生模型概率。
- 同分同级；抽样权重随名次下降（`rank_temperature` 控制下降速度）。`proposals.json`
  记录每一抽的名次、分值、来源和实际花费。普通 Trial 仍只评估该次抽到的一份候选。
  后续候选局部 pLDDT、全局差和抽样历史需要绑定真实被测的候选，并不从父 pLDDT 推导。
- 有上游坐标依赖时用 `stack`。`selection: remaining` 只从当前候选预算扣去已生效的编辑；
  预算为零的下游保留跳过记录。新的 `design ph-binder` 两步协议未声明权重即使用此模式。
  普通默认路由沿用其原配额；已启用提案批的旧轨迹可显式设 `selection: allocated` 重放原配额。

- **有序 stack**：每条分支独立物化序列；下游可用 `.Pair.structure` 消费同分支的 vdM 坐标和工作序列。同一步的分支若工作序列、坐标来源和上游联合样本交接相同，共享一次原生响应；分歧后单独请求。坐标不继承父候选的预测分数。若后续纯序列编辑使坐标过期，最终候选不再携带该坐标；中间记录保留。违反任一已选择样本的参考序列预算时，整条分支不送 Evaluator。
- **无序组合**：先收齐本批参与者的可用结果，复用现有共享位点对齐和概率归约，再组合概率或已采样编辑，最后抽样。没有该位点提议的 alias 不作为一票。v1 在同一冲突位点对每个参与 alias 等权，而不是按返回条数投票。例如 A 只提议 L，B 对 I 和 V 各给一半，则在该位点未施加其他约束前是 L 50%、I 25%、V 25%。这不是经过候选去重、预算和联合约束后的最终频率。无序模式应核对调整 alias 声明或完成顺序不改变固定 seed 的结果。
- **联合样本冲突**：独立位点继续按每个 alias 一票合并；涉及不可拆样本时，默认共享池依据上文排名消解冲突，旧配额组合各 alias 等机会抽取优先次序。输了的联合样本整份不进入候选；输了的独立提案只移除冲突位点。不能交付同时来自不同候选的坐标和序列。
- **候选批**：`mutator.proposal_batch.count` 是组合抽样次数上限，不保证唯一数量。默认共享池每抽重新应用排名；旧配额组合中的原生联合样本先不放回地消费，耗尽才重复。结果记录每次抽样实际选中的原生样本，包括不同原生样本生成同一序列的情况。返回批次本身不评估也不接受候选。

**候选批数量采用抽样预算。** CLI 和现有 v1 回执保留 `count` 与
`requested_candidates` 的抽样语义。`draw_attempts` 保留抽取顺序和不可行原因，
`draw_order` 把有效抽样指向压缩后的 `candidates`，`returned_candidates`
报告候选数。依序消费的 Trial 在本批抽样用完后，才根据当前父状态和下一步预算
请求新批次。重复候选与已确定不可行的抽样都占用本批抽样位置，尝试结果未知则保留
原回执并停止继续消费。已有 seed、抽样顺序和原生调用预算因此可复核。

f102 的 `run --proposal-only` 以 seed 17 对同一 CPU MCMC 配置发出一次
`count=32` 请求。实际得到 32 次有效抽样、2 个唯一候选，每个出现 16 次，
回执中有 30 次重复。若要求 32 个唯一候选，该请求需要追加未知数量的抽样，也可能
一直达不到目标。v1 在第 32 次结束，CLI 正常交付这两个候选。回执在
`/tmp/astrolabe-proposal-count.jP3jIilF/out/trial_prefetch/001_run/proposals.json`。

**历史状态：**v1 的每 alias 概率等权仍是当前部分路径的行为；用户已决定目标方案不再先平均多个 Mutator 的概率分布。具体方案权重和冲突处理待定。
有序 stack 已按候选分支保留工作序列与对应坐标，各分支继续按当前 Trial 策略消费。

### Predocker 在 Mutator 输入准备之前完成

普通 `Mutator._mutate_steps` 与批次 `_adapter` 共用 `mutation_structure_input()`。
它先为当前 alias 的主输入、显式 supplemental 输入运行 Predocker，再进入 native
feature 准备。DynamicMPNN 通过已有 `proposal_input_owner` 指向真实的结构准备 owner。
边界核对每个 assembly 的别名顺序、输入/输出坐标绑定、引用坐标和最后实际交付路径。
缺结构、失败、未知或交付路径被换回原路径均拒绝；不退回未处理的结构。
适配器内的兼容 runner 在本次调用作用域内复用已经验证的交付，避免再次消费候选池。
gate 参考输入有独立准备作用域，原始 Evaluator 分数不随坐标变换重写。
MCMC 的既有 `predocker` 参数现在保留并由该 Mutator 消费。仅无条件的
`all_alanine` Predocker 路径允许普通 Trial 候选输入准备；条件式、带状态或
依赖候选池的 Predocker 不复用父输入，其他未声明能力的 Evaluator 也会在派发前拒绝。
此并发只准备候选及其 Evaluator 输入，不提前执行 Evaluator。

delivery 的 JSON 外壳只写 records。`DerivedStructure` 保留别名、装配、输入角色、状态、
输入和输出坐标、参考坐标及恢复所需回执。角色和名称标签、诊断 detail 与未读取的
协议键不写入记录。坐标以路径和 SHA-256 内容身份绑定，不另存 revision。
删除没有读取方的外壳 operation、input_role、step、总 status、request_id、generation 重复字段，
以及无调用者的旧单路径 runner 和按 Mutator 名称挂接的 assign 函数。
普通 Trial 输入准备的当前 CPU 组成回放由[验收 harness](../../verification/trial/composition_replay.py)提供；
较早的详细 Mutator/Predocker 实跑记录保留在[历史交付报告](../../verification/trial/composition-supply.md)。

在普通 `run` 中，启用 `mutator.proposal_batch` 的所有已接入 Mutator 使用同一个 Trial
供给器。Trial 按抽取顺序每次只消费一个候选，不选 best-of-N。父修订、评估证据、工作序列、
屏蔽位点、配额、参与的复合物以及坐标和库文件均未改变时，继续领取同一批次。
Selector 可以声明只读绑定的父证据，比单纯判断它是否使用坐标更准确。依赖每次尝试的
Predocker 消费或条件、轮转选区、PoreBlocker 激活日程或 RFD4 反馈修复仍逐步准备；
无条件的 `all_alanine` 显式声明可复用父坐标，其他 Predocker 默认不批量复用；
`supply-*.json` 的 `parent_batch_blockers` 说明是哪项条件。未设激活日程的单一
PoreBlocker 在静态选区下可以备货，但激活游标只随实际领取推进。
普通默认路由为每次实际 alias 调用生成提案。它沿用普通轨迹的随机流，不将任意多个候选预取给 Trial。
见[供给与失效规则](module_handoffs.md#proposal-supply)。

<a id="trial-proposal-prefetch"></a>
### 普通 Trial 的异步补货

```yaml
mutator:
  proposal_batch:
    mode: unordered
    count: 3
    prefetch: true
```

`prefetch` 默认为 `false`。启用后，普通 Trial 将本批最后一次有效抽样派给
Evaluator 时，可以同时把下一步的同父候选请求交给已常驻的 Mutator daemon。后台只发送
在主线程准备好的请求；它不读取可变的工作序列、推进全局 RNG、应用突变或发布候选分数。
前台仍按原 step seed 和抽样顺序消费，**每步最多评估一个候选**。

当前支持无序组合的 `mcmc` 和 `xmix` 以及只读序列的 Selector；不接受坐标、轮转选区、
`structure_refs`、有序 stack 或 `--proposal-only`。在途最多一个批次、本批上限
仍为 `count`。拒绝当前候选后，只有父修订、具体评估证据、阶段和实际请求仍匹配，下一步
才消费预备结果；接受、换阶段或结束运行会停发旧候选，也停止该批次内尚未发送的 alias 请求。
已经发送的结果归原 owner 记账，不能把未知请求重发。运行结尾不为不存在的下一步发送请求。
运行回放见[普通 Trial CPU 预取 harness](../../verification/trial/prefetch/replay.py)及[先前预取验收记录](../../verification/trial/proposal-prefetch.md)。

## MPNN 原生执行与参数兼容盘点（2026-12-05）

本节是对 `main@6f81a63d` 的源码与默认配置盘点，不是新接口已经实现的声明，也不撤销上方用户决定。**同一原生 runner、统一配置入口和共同 Mutator 交接是三个不同边界。** 用户要求先比较代码和参数，再决定后端归并；Q6 的 backend/model 层级和 Q7 的顶层入口仍待用户决定。本轮未运行模型或验证数值等价。

| 方法 | 当前原生执行与结果 | 可共享的参数或交接 | 必须保留的差异和未验收范围 |
| --- | --- | --- | --- |
| LigandMPNN、ProteinMPNN、SolubleMPNN、原生 MembraneMPNN | 同一个 [`LigandMPNN` runner](../../astrolabe/mutators/wrappers/ligandmpnn_run.py) 按 `model_type` 选择五种 checkpoint 并构造同一个 `ProteinMPNN` 类；逐残基和全局膜标签是两种模型类型。runner 输出原生样本和采样概率。 | 结构、链/位点、固定掩码、温度、batch/批数、bias、seed 和请求生命周期可先在共同边界核对，再由模型类型投影。 | ligand 使用原子上下文；protein/soluble 使用蛋白特征；膜类型使用膜特征。不同 checkpoint、膜标签和条件不是等价值。`probability`、`logits`、`tied` 的实际支持矩阵需要逐模型验证，不能从共享类推断。 |
| 引导式 MembraneMPNN | [`MembraneMPNNMutator`](../../astrolabe/mutators/membranempnn.py) 继承 LigandMPNN 适配器，使用逐残基膜权重，并在原生请求周围计算参考膜几何、表面组成、偏置和多轮筛选。 | 原生 runner 与逐残基膜模型复用；按已确认决定，以额外参数表达引导。 | 默认原生膜用法不能增加引导、多轮采样或组成筛选。引导路径当前需要单活动复合物和设计链、完整选区预算，交付完整样本；不支持批组合或持久恢复。哪些限制可放开须另有实际证据。 |
| NeMO | 独立 [`NeMORunner`](../../astrolabe/mutators/wrappers/nemo_runner.py) 和 [`nemo_multimer` worker](../../astrolabe/mutators/wrappers/nemo_worker.py)，使用外部源、解释器和 checkpoint；NeMO 采用 ProteinMPNN encoder，但不是仓库 LigandMPNN runner 的模型类型。 | 需要父结构、设计选区、固定掩码、seed、温度、样本计数和资源生命周期；选区及预算可以共享 Astrolabe owner。 | `membrane_protein` 是全局标签；原生温度可为列表，batch size 固定 1；当前仅单链、独占，Trial 消费第一个完整原生样本。不支持以概率重组、截断或替代膜标签模拟其他后端。通用三模式未验收。 |
| NA-MPNN | 独立 [`NAMPNNRunner`](../../astrolabe/mutators/wrappers/na_mpnn_runner.py) 调用上游 NA-MPNN 的原生推理与 checkpoint；[`NAMPNNMutator`](../../astrolabe/mutators/na_mpnn.py) 将蛋白、RNA、DNA 的序列及概率映射到各自位置。 | 结构、设计链、固定位点、seed、温度、batch 和批数有可对照的含义，可共享请求身份及选区合同。 | 字母表及 `design_na_only`、`parse_na_only`、`na_shared_tokens` 不能套成蛋白 MPNN；普通入口选择原生 FASTA 的 best entry，统一 proposal 路径保留多样本 ID 和 specificity，不可擅自换选样。三个蛋白多状态模式未验收。 |
| DynamicMPNN | 独立 [`DynamicMPNNRunner`](../../astrolabe/mutators/wrappers/dynamicmpnn_run.py)；内置 [multi-chain 工厂](../../astrolabe/mutators/wrappers/dynamicmpnn_multichain.py) 加载指定上游和 GVP-GNN checkpoint，以联合构象执行原生解码。 | 通过 LigandMPNN 的结构/固定位置 helper 准备输入；温度、seed、样本数和逐位置概率可以在有已验证轴时交给共同提案合同。 | 内置工厂要求两份不同构象及可核验共享目标轴，`num_samples` 是原生抽样数；其他自定义工厂能力不同。原生联合解码不是 Far apart、逐状态概率平均或条件 logits 平均；不得自动替换。 |
| Proton-PottsMPNN | 独立 [`ProtonPottsMPNNRunner`](../../astrolabe/mutators/wrappers/proton_pottsmpnn_runner.py) 和 pH 引擎；[`ProtonPottsMPNNMutator`](../../astrolabe/mutators/proton_pottsmpnn.py) 校验完整联合选择。 | 父坐标、链身份、固定位置、预算、seed 和请求状态可接共同合同。 | v6 使用 30-token 质子化词表、binder、centres、Potts/网络 criteria 和专用 checkpoint；`criteria.temperature` 属于其设计算法，不能仅凭名称等同其他模型温度。输出是联合选择而非普通概率行，不允许拆样本配预算；通用三模式未验收。 |

**参数归属建议，待用户选择配置边界：**在 `stages.*.mutation_num`、Selector、父结构引用和 Runtime 中复用已存在的预算、选区、坐标与请求身份；只有实际语义一致的温度、seed、批量或 bias 才用相同公开字段，且保留各自默认、取值和采样含义。膜标签、核酸词表、构象集合、质子化状态和原生样本类型由各模型适配器保留。是否把这些独立 runner 暴露在同一 `_type: mpnn` 下，与是否合并原生执行代码分别决定。

**后续核验：**若用户授权实施，Mutator 配置与 factory owner 应用每个保留的旧配置和有效新配置，从预检到真实原生请求核对模型/权重、输入、样本、采样顺序、预算及下游消费；对不支持的参数或模式组合核对加载前拒绝。将后端列入共同入口不证明完成这些核验。

## 家族与三档 MPNN multistate

`_type: mcmc` 可显式选择 `mode: pore_blocker`；历史 `pore_blocker_mcmc` 保留原激活和空选区语义。MPNN 可写为 `_type: mpnn`，通过 `backend` 选择 `ligandmpnn`、`proteinmpnn`、`dynamicmpnn`、`nampnn`、`nemo` 或 `proton_pottsmpnn`；旧的启用类型名仍生效。下列三档属于 LigandMPNN/ProteinMPNN 实现；其他后端不接收该参数，也不退回普通 MPNN。**multistate 是选择执行语义，不是三个名字互换。**

| 档位 | 输入、计算与验收 |
| --- | --- |
| **1 · 分状态概率平均** | `probability` 分别推理各结构；同一状态内先归并共享 Segment 的各出现位置，再在有该位点输出的状态之间等权平均采样概率。原生已解码的多批样本均进入相应状态的归约；这些概率不是 logits。 |
| **2 · 对齐 logits 后采样** | `logits` 用共同工作序列进行留一设计位点条件评分：遮蔽同一 Segment 位点的全部物理副本，按状态等权平均原始 logits，再应用偏置、屏蔽和温度，最后由组合器抽样。此档没有原生抽样，不是逐步同步自回归生成。LigandMPNN 在此档不接受侧链输入上下文。 |
| **3 · 原生打包与 tied positions** | `tied` 用 `model_type: protein_mpnn` 将两份兼容结构打包到一个原生输入，由模型绑定 identity；沿用原有带符号 state betas。组合器使用联合推理返回的位点概率；原生联合样本计数不等于组合器最终的候选数。仅支持后端明确可配对的两状态与共享链，不把其他 MPNN 的概率算法当作 tied。 |

验收同一组状态时，记录输入/位置对齐、输出值域、权重、样本、原生请求数和所选实现；未提供可比 logits 的后端要明确不支持第 2 档。

DynamicMPNN 的内置双状态工厂使用
`backend_factory: astrolabe.mutators.wrappers.dynamicmpnn_multichain:create_backend`，
并显式配置上游 `repo_path`、`multi_chain_reload.ckpt`、带图计算依赖的
`python_bin` 和 `torch_device`。两份结构须对齐同一条完整设计链；
额外链只提供固定上下文。原生联合解码保留两状态身份和固定残基，
随后以概率行接入组合器；不接受 LigandMPNN 的 `multistate` 切档。

<a id="nemo-mutator"></a>
### NeMO：全局膜标签与设计选区分开

`_type: mpnn` + `backend: nemo`（兼容 `_type: nemo`）使用 NeMO
2025.02.24 的 ProteinMPNN encoder 和膜标签 checkpoint。以下片段加入已有父坐标
来源的普通 `run` 配置。只提案时可用 `run --proposal-only` 和
`generated_structure.initial_structures`，不评价或接受生成的序列。

```yaml
mutator:
  mutator_terms:
    membrane:
      _type: mpnn
      backend: nemo
      membrane_protein: 1
      position_selector: positions("4-8", protomer="A")
stages:
  default:
    mutators: [membrane]
    mutation_num: 5
```

| 字段 | 实际消费者与默认行为 |
| --- | --- |
| `membrane_protein` | 一个输入一个全局标签，`1`（默认、跨膜）或 `0`（可溶）。NeMO 将该条件广播到整个输入，不接受逐残基标签。 |
| `position_selector` | Astrolabe 计算可编辑位点；未选、固定、锁定及 PTM 位点保留。未设置时使用全部可编辑位点；空选区不派发，不回退到全链。 |
| `temperature`、`number_of_batches` | 默认 `0.1`、每温度 `1` 条。支持有序正数温度列表；原生 batch size 固定为 1。Trial 只消费首个完整样本，其他样本保留，不作 best-of-N。 |
| `omit_AAs`、`seed` | 缺省禁用 `CX`，只约束设计位点，不修改固定 C。必须禁用 `X`。seed 默认继承本次 repeat，接受正 uint32；常驻请求恢复原生 CLI 初始化后的 RNG。 |
| `device`、超时 | `cuda`（默认、分配中的首卡）或显式 `cpu`，不自动回退；`startup_timeout` 默认 600 秒，`request_timeout` 默认 300 秒。 |

站点在 `subprocess_envs.nemo.runtime_dir`、`subprocess_envs.nemo.python_bin`
和 `weight_path.nemo` 提供原生源目录（或归档的 `source/ + deps/` 布局）、
Python 和 checkpoint。也可在 alias 上绑定 `runtime_dir`、`python_bin`、
`checkpoint`。`astrolabe setup --dry-run --command run --standalone CASE.yaml`
列出这些站点资产，不下载私有源码或权重；
容器需把站点资产显式只读绑定到同名路径。

NeMO 要求一个活动复合物中有一条带完整 N/CA/C/O 的蛋白链；其他分子不进入模型。
阶段预算必须覆盖整个实际可编辑掩码，否则在原生派发前记为不可行，不截断联合样本。
本入口不支持 tied 或共享 Segment 编辑、阶段内 Mutator 栈、BL1 组成反馈、
`proposal_batch`、typed search 或持久恢复。原生请求回执给出父坐标、
原始残基 ID、固定位置、全局标签、seed、worker PID 和 `samples.npz`。
要在成功运行结束后保留原生数组，显式配置 `raw_model_results_dir`；
默认临时 raw 目录遵守 Astrolabe 的成功清理规则。

<a id="mutator-downstream-acceptance"></a>
<a id="membrane-composition-replay"></a>
## 离线复核 LigandMPNN 膜组成

`astrolabe posthoc membrane-composition` 读取已经保留的 LigandMPNN
`input.json`、原生张量、提案清单、模板和当轮配置，核对样本顺序、种子、
温度、固定掩码及采样概率，再输出 JSON。命令不调用模型、不提交作业，
不写回原运行。默认只在当时的设计位置统计；
`--surface-only` 用原参考坐标和 PyRosetta 蛋白链表面选区，把固定表面位点也计入
窗口分母。至少传入两个不同序列的原生样本编号。提供 `--targets` 才计算目标偏差和
bias 建议；`--bias-update capped` 为默认，`inverse` 沿用旧的概率反算。
`--selected-structures` 的坐标数和顺序须与 `--selected` 一致，程序还会核对原提案
序列和坐标的残基编号。PyTorch 以 CPU 模式读原生张量；表面分支才需要 PyRosetta。
容器 profile 须能访问配置中引用的原参考坐标。

~~~bash
astrolabe posthoc membrane-composition \
  --native-input INPUT_JSON --stats STATS_PT --proposal PROPOSAL_JSON \
  --structure TEMPLATE_PDB --config ROUND_CONFIG --targets TARGETS_JSON \
  --selected 12 13 --bias-update inverse
~~~

**2026-12-04 归档恢复验收。** a0e00a3 退出 2，拒绝该子命令。按
`1b6cfa2` 恢复只读审计，由 `posthoc.membrane_composition` 读取输入，
继续复用 PyRosetta 的 LayerSelector，不改主线普通 surface selector 的默认选区。
不恢复旧 MembraneMPNN 采样循环、NeMO/LigandMPNN 与 AF3 的项目专用调度器，
也不重新下载 OPM 参考。NeMO 的全局膜标签不变。

f102 即时 CPU，`Astrolabe_a13_schema_runtime_20261118.sif` 的
`/alphafold3_venv/bin/python`，外部目录用 run profile 的 CPU fallback。
原记录在 `/xcf26/zpzeng/project_run_log/zewu_task/004_optimize_tmregion_and_pocket/runs`，
验收在 `/tmp/astrolabe-archive-restore.dVggCy/evidence`。

| 原配置与实际输入 | 复验结果 |
| --- | --- |
| `BL1-MembraneAF3.v1`，原 `membrane-feedback-af3-f102/round-07/composition.log` 引用的 20 条原生样本、126 个设计位置；seed 20261118、温度 0.1，选样本 12、13 | 8 个窗口的原生计数、目标和停止判断一致（分数 50、停止）。共同数值字段最大绝对偏差 `2.22e-16`。重复选 12、12 被拒绝。 |
| `BL1-MembraneAF3.v2-cSurfaceSplitWY`，原 `membrane-feedback-af3-surface-wy-f102/round-01/closest-samples-composition.json` 引用的 20 条原生样本、66 个设计位置；同 seed、温度，选 12、10，带 `--surface-only --project-fixed-targets --require-presence W W_outer Y Y_outer` | 10 个窗口的表面计数、固定计数和允许区间一致；`K_outer` 受固定残基限制。共同数值字段零差异，复现 12.5 和不停止。原选中的两份 AF3 样本坐标已裁剪（`*-catalog.json`）；另外用公开目录中同两条序列的现存代表坐标，验证 `--selected-structures` 的身份和输出，不把代表坐标当作原样本。 |

| 验收条款 | 状态 |
| --- | --- |
| B1–B4、D1–D2、D6–D7、F1、F4–F5、G1–G3 | PASS。基线拒绝、同输入报告、外部目录的 CLI 及明确拒绝如上；唯一输出入口是 `astrolabe posthoc membrane-composition`。 |
| E1–E3、E5–E6、E8 | PASS。分别按原报告及公开 Uplift catalog 锁定输入与分母；未交付新预测，不把两个对照合成同一科学比较。 |
| F2–F3、G4、G6 | PASS。隔离分支 `codex/restore-membrane-composition-audit`；`git diff --check`；仅 f102 即时 CPU，没有推理或生产变更。 |
| A1–A6、C1–C7、D3–D5、E4、E7、E9、G5 | N/A。在已保留材料上复算，不引入新的模型请求、安装、科学筛选或续跑，不交付新结构。 |

<a id="guided-membranempnn"></a>

## 引导式 MembraneMPNN

在 `mutator.mutator_terms` 选择 `_type: MembraneMPNN`，将 alias 配为
阶段唯一的 Mutator。提供可读的全长定向 `membrane_reference`，
`membrane_reference_chain` 默认为 `A`。使用 LigandMPNN 原生
`per_residue_label_membrane_mpnn` 权重，默认温度 0.1、每轮 20 个原生样本，
最多 `membrane_rounds: 12` 轮。五层频率使用随组件登记的冻结参考。

`position_selector` 只缩小可编辑掩码；膜标签由参考框架和表面坐标计算，
不是 NeMO 的全局 0/1 标签。固定、锁定、PTM 和选择器排除的位点不可编辑，
但可计入原表面组成分母。阶段 `mutation_num` 必须覆盖合并后的全部可编辑位点；
不足时报不可行，不采样。每次只发布一个同时通过五层和十个窗口的完整原生样本，
不把样本截成符合预算的局部改动。没有通过样本时保留不可行原因，不返回近似样本。
本组件不接受 proposal 批组合、概率混合或持久恢复，不替代原 raw NeMO。
见[实际入口与原 BL1 回执](06_unified_framework_implementation.md#remaining-archive-restoration)。

## Daemon 与逐步验收

**所有统一后的 Mutator，包括纯 CPU MCMC，都通过 daemon 请求执行。** 复用已有家族 owner 和资产；不为每个 alias 或每个候选重新启动进程、加载模型。回执关联请求、实际输入、编辑/分布及失败状态。调用方负责聚合、抽样、预算核对及交给 Trial；daemon 不提交候选。已发请求结果未知时按当前 owner 的恢复规则处理，不冒充空结果或自动重复抽样。

| 步骤 | 从哪个消费者检查，什么才算通过 |
| --- | --- |
| **M0 · 请求绑定** | 从 `astrolabe run --dry-run` 查 alias、结构引用、组合模式和有效配置；在实际准备入口核对传给原生 Mutator 的工作序列、坐标、共享 Segment 与约束。固定候选分别改变选区、预算和来源，确认只改应改的字段；不支持的输入不发送原生请求。 |
| **M1 · 提案和 daemon** | 走[公开 `run --proposal-only`](../../.cursor/skills/verify-astrolabe/features/proposal-batch.md)，在真正的候选组合器输入及 `proposals.json` 核对请求归属、编辑/分布、零预算和候选边界。在同一 owner 发两个兼容请求核对加载次数和各自回执；无编辑、失败和未知不能看成同一结果。真实模型与 CPU 控制分别登记。 |
| **M2 · 组合与家族扩展** | 让两个 alias 提议同一共享位点，固定 seed 比较无序模式的 alias/完成顺序变化；有序模式在第二个 Mutator 的实际输入验证首步物化的工作序列，需要坐标时跟踪同一联合提案。按三档 MPNN 的真实调用核对字母表、对齐、权重和请求数。`logits` 档核对共同工作序列和被遮蔽的共享位置。 |
| **M3 · Evaluator 与 Trial 消费** | 用实际评估入口核对同一候选的序列–结构与请求对应；联合候选不得在提交前拆配。普通 `astrolabe run` 在固定条件下对照接受、拒绝与试进阶段失败，检查实际编辑数、已接受父修订和 RNG。启用提前供给或持久恢复时，再由搜索入口核对父状态失效后的停发、晚到结果记账和未知不重抽。 |
| **M4 · 迁移与退役** | 记录各注册 Mutator 的入口、限制、原生证据及保留的旧路径；以相同配置比较旧、新轨迹的有效输入、候选、预算与决策。只看到 `proposals.json` 不证明默认轨迹已迁移，也不能认证另一档 multistate、GPU 或持久恢复。 |

**后端边界：** DynamicMPNN 需要配置能返回核验过的状态轴的常驻工厂。SurfDesign 和 SurfPro 已禁用，历史类型和 `mpnn.backend` 写法都在启动前拒绝。RFD4 保留阶段内独占生成，不截断重构，也不把生成坐标当独立预测。原生能力限制和未实测方法见[实施验收台账](../architecture_convergence.md#all-mutator-proposal-adapters)。

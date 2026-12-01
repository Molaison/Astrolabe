# Loss 开发合同：默认打分、统一选区与旧指标迁移

**目标：一份预测只提取一次原始置信度，同一算法只注册一个计算入口。** Evaluator 交付可核对的逐样本观测；Score 用全局 Selector、统一的 metric 方法和显式归约计算分数；Loss 表达式只决定如何使用分数。默认置信度打分不依赖 loss 权重、gate 或筛选是否引用它。本文规定目标行为，不表示已经实现，也不改现有实验的默认口径。

源码基线为本地 `main@15ae92f`。用户指定的 [Codex 走读](codex://threads/01a23020-195f-7073-99a3-ad047c9a4021)使用另一个带本地改动的工作树；其组件清单用于定位，迁移以下面标注的主线源码为准。上层职责见[仓库架构](../repository_mental_model.md#scoring-architecture)。

<a id="default-confidence"></a>
## 1. 先定默认分数，再丢弃 PAE 矩阵

### 原始观测

- **PAE 矩阵**是模型输出的期望误差，单位 Å，有方向；适配器声明两条轴及其方向，并携带原生 token、残基、原子和物理链的已知对应关系，不默认矩阵对称，也不把 AF3 的 legacy `pae_xchain` 当完整矩阵。可用的 frame-validity、token 层级及 PTM/配体映射与 PAE 同属一个样本；缺失映射时只能计算不需要该映射的指标。
- **pLDDT** 保留模型报告的标量、残基数组或原子数组及其单位。适配器明确百分数或比例，不按数值大小猜；原子级转残基须有明确映射。标量不能反推链或区域分数；普通实验结构的 B-factor 不是 pLDDT。允许保存带轴的 pLDDT 以支持后查。
- **pTM、ipTM 是衍生打分，不是 PAE 矩阵的通用归约。** 优先导入此样本的原生分数；后端有 logits/误差 bins 或等价充分统计量且已核对算法时，可在 finalize 计算同口径值。只有期望 PAE 时不把 TM 核作用于期望值并冒充 pTM/ipTM。参见 [AlphaFold confidence 实现](https://github.com/google-deepmind/alphafold/blob/main/alphafold/common/confidence.py)；坐标比对的 `tmscore` 是另外一个指标。

### 默认产出

下面的名字描述**按样本、按对象**保存的指标，不是每个对象一个注册类。对可用观测逐项计算；后端没有必需输入则交付缺失原因，不用默认零。默认对象是预测复合物、其每一条物理链和不重复的物理链对；另加入**声明为评分对象**的链组和区域。不会把每个 Mutator 选区自动变成评分对象，也不枚举任意残基子集。

| 范围 | 默认结果 | 口径 |
| --- | --- | --- |
| 整个预测复合物 | `ptm`、`iptm`、`overall_plddt`、`pae_mean` | pTM/ipTM 取同样本原生或已核对的等价实现；仅单链时 ipTM 不适用。整体 pLDDT 对所有已映射聚合物残基等权，单位 `fraction`；只有原子 pLDDT 时先在同一残基内均值，不把配体原子计作聚合物残基。仅有整体标量且分母不明时另保留原生标量，不混入这条定义。PAE 均值是声明轴域中的全部有效条目（含同链、跨链及有效对角线），保存轴域和分母。 |
| 每条链、具名链组 | `chain_ptm`、`chain_iptm`（后端确实提供链界面量时）、链级 `region_plddt` | 全链 pTM 读取已核对轴的原生链值；具名链组可显式归约链值，不把链组平均冒充一次联合预测的 pTM。译成角色名的 `binder_ptm` 只是已声明 binder 链上的 `ptm(scope=chain)` 及其显式归约，不注册新算法，不默认猜链 B。binder-only 复折的整体 pTM 来自另一预测引用，不与复合物的链值互换。 |
| 每个适用链对、具名区域对或链组对 | `chain_pair_iptm`、方向 `ipsae`、方向 `ipae`、`ipsae` 对级摘要、`ipsae_min`、`interchain_pae`（两个方向各自的 mean/min） | 原生 pair ipTM 保留对称或有向语义；没有区域/虚拟组原生值就标不可用。仅在确认标准二链整体值等价于 pair 输出时才映射，不复制到两个方向。方向 `ipae` 取同方向 ipSAE 最佳参考 frame 的已计分单元平均 PAE，单位 Å。跨链子矩阵均值/最小值不走这个定义；同链不重叠区间另标明比较的是相对摆放，不输出名为 `interchain_pae` 的结果。 |
| 每个具名评分区域 | `region_plddt` | 用全局 Selector 定位；和整体同一残基归约。原 `target_hotspot_plddt` 的 hotspot 仅是选区来源，不在 metric 名中。实际没声明区域时没有区域结果，不虚构 hotspot。 |

默认的结构接触标记和方向计数供解释分数，不改样本集合。后端已输出的原生 chain/pair 摘要（例如 LIS 或 PDE）可照原方法携带，不要求从 PAE 无条件重算；LIS 不属于 IPSAE2。Raw 的 Å 值、误差方向、归约分母与 Loss 的变换分开保存；例如旧 `pae` 的归一化或负权重不改变发布的原始单位。默认出分不增加模型调用，不自动启用外部几何、能量或 docking 工具，不往旧 CSV 自动加目标列。

`binder_iptm` 同样不增加算法：旧定义是从已选 binder 链出发，对相应原生链对记录做行归约；迁移为选区和明确的链对归约，而不是替换为整体 `iptm` 或后端另报的 `chain_iptm`。

### ipSAE/iPAE 的 v1 参考

以 [IPSAE2 0.1.13 的固定源码](https://github.com/DunbrackLab/IPSAE2/blob/01b8a0e8d160e37de6b4d230a6b99c458ab26f59/src/ipsae/scores.py) 为新默认方向算法的对照，不把 CLI 当运行时依赖。记录算法版本、两侧物理对象、方向、有效单元数及适用的 cutoff。IPSAE2 0.1.13 的默认蛋白 `d0` 下限是 2 Å，聚合物 PAE cutoff 含 10 Å；仅含配体/离子的计分侧不做 PAE cutoff。混合对象、PTM 多 token/一个聚合物残基、有效对齐 frame 按固定版规则核对，不能无依据把配体、离子当成蛋白残基。采用其 `all_pairs` 的枚举口径：空间接触用于标记或单独筛选，不在默认表中悄悄删掉非接触链对。上游默认 5 Å 接触条件是选报条件，不是 PAE 单元掩码。见 [IPSAE2 方向和区域约定](https://github.com/DunbrackLab/IPSAE2/blob/01b8a0e8d160e37de6b4d230a6b99c458ab26f59/README.md#how-scoring-works)。

- **`ipsae` 和 `ipsae_min` 不互为别名。** 按 IPSAE2，普通同类链对的 `ipsae` 取有效方向较大者，异类普通链对使用上游规定方向，虚拟组取有效方向较大者；同时保存原始方向值。Astrolabe 的 `ipsae_min` 要求请求的**两方向**都定义后取较小值；若是显式多个链对，再取这些链对结果的最小值。不要隐式把一个多链复合物的所有对压成一个数；也不要把两个链组的 token 并集评分当成多个独立链对评分的均值。
- **有效零、方向缺失、没有计分单元分别记录。** 有有效 frame 但无 PAE 合格单元时 ipSAE 为 0、相应 iPAE 缺失；没有对齐 frame 时方向未定义，例如以离子为参考。不能在缺一方向时取剩下一条伪造 `ipsae_min`。选区为空、映射错误、后端不支持分别报告。
- **旧默认不静默替换。** [当前 `confidence.py`](../../astrolabe/losses/confidence.py) 的残基公式使用 1 Å 下限和严格小于 cutoff；`ipsae_min` 按样本取最小后再在样本间取均值。旧结果在兼容协议中保留其轴域、尺度、阈值、样本集合与归约，不给同名新值套用旧阈值。已发布的方向值及逐样本候选不是旧样本均值的替代物。

### 数据生命周期和恢复

1. 启动预检把所选 Evaluator、具名选区和所有阶段的 PAE 消费项编成评分计划，包含不在权重里但应默认导出的分数。早于 PAE 释放解析需要的显式选择：固定位置可先绑定，坐标依赖的 selector 在匹配样本的坐标可用时求值。跨结构/动态选区若需要同批其他坐标则保留同批工作缓冲；若必须等以后阶段或尚未产生的输入，必须在丢弃前说明该组合不受支持，不能输出不完整的成功回执。
2. Evaluator 提供 `CoreEvaluation` 的请求、复合物、`SampleKey`、原始结构、数值、单位与轴；共用 Score 方法在内存算完全部计划内 PAE 项，再发布可持久化的派生结果，最后释放矩阵。预测后的新几何产物可以单独评分，不能用这些坐标重新标注原 PAE。能分块则按样本/链对复用，不额外存一份全矩阵；GPU owner 的设备生命周期仍遵守 [Evaluator 执行合同](08_evaluator_score_execution.md#阶段的资源与数据生命周期)。
3. **新协议默认无 PAE 文件**：用户输出、sidecar、worker 交接、持久 Raw/Score 和 checkpoint 不应保留整张 PAE 或等价稠密数据；需跨进程时移交派生结果而不是先把 PAE 落盘。若旧 adapter 必须靠原生临时文件获取 PAE，迁移期间仅作为该次调用的短时输入、不归档；这不等于该 adapter 已通过无 PAE 落盘验收。既有文件和旧回执不删除。已完成 Raw 的恢复读取冻结的分数与来源，不再扫描 `full_data.json`、找最佳 CIF 或重推模型。新协议要先验证从无矩阵 Raw 能恢复 Score，才允许撤掉旧协议的矩阵依赖。
4. 新增从未计划过的 PAE 选区、阈值或方法，不能从已有均值、最小值或交付坐标反解。可重放的是已存分数以及仅依赖仍保留证据的变换；其余明确报告缺失。默认项即使缺失也不阻塞无关 Loss；被必需的目标/gate 引用时按配置或该次结果缺失报错，不将执行错误变成科学得分。

现有主线：[AF3 的逐样本证据](../../astrolabe/evaluators/af3_predictions.py)能输出 `full_pae` 和原生轴标签，但标签有不完整情形；[legacy 聚合](../../astrolabe/evaluators/alphafold3.py)的 pLDDT/PAE 不是同一类对象，常规最佳 CIF 与首 seed 的分数不保证来自同一样本。[当前 Score](../../astrolabe/losses/base.py)主要按配置抽取和归约；[旧 ipSAE 还能读取 AF3 sidecar](../../astrolabe/losses/confidence.py)。上述数据生命周期仍待接通。

<a id="selector-metrics"></a>
## 2. 一个 Selector、一套指标方法、各自保留科学定义

**统一的单位是算法，不是任务名。** 指标定义声明所需输入、几个选区、单位、方法/后端、可用归约和缺失行为。复用现有 registry 和 [Selector](09_selector.md)：先查指定评估器/结构引用，再按 `complex/chain/segment` 合同解析位置，再投影到该样本的残基/原子/token 轴，最后由指标计算。多个输入分别解析 `query`、`reference` 或 `left`、`right`；显式区别逐样本局部选区与冻结参考选区。前者默认配同一样本，后者必须声明参考及可核对的跨对象映射。等长、相同序列或同名链都不是对应关系。

**`tmscore` 只留一个新入口。** 两侧都使用全局 Selector，可指向预测→具名参考文件，也可指向两份评估或两份派生结构；复用同一套位置、链组和原子选择。方法声明 USalign 的单链/多链、可自由求对应或显式约束，以及 query/reference 长度归一化；同一次可用输出中提取两侧分母，若要双向平均，显式归约两种归一化结果。多模板独立评分，再明确模板归约；对齐和测量不同区域时单独指定集合。旧 `query_chain`/`reference_chain` 转物理链选区；旧 `binder_pair_tmscore` 迁到两结构引用加同定义的双向均值，保留原实验读取方式。不能仅因 ODesign 也叫 TM-score 就换成 USalign；[当前两实现](../../astrolabe/losses/structure.py)与 [ODesign 实现](../../astrolabe/losses/design_screening.py)先对照归一化、对应和数值，再决定同方法或显式后端变体。pTM 不并入。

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

**iPAE 迁移要按用途，不按拼写。** [`interaction.py`](../../astrolabe/losses/interaction.py) 的 `ipae` 和一个 `ipae_min` 在接触对上先归约两个方向，再对接触求均值；[另一个 `ipae_min`](../../astrolabe/losses/design_screening.py) 和 `ipae_mean` 用完整跨链块。前者迁为独立通用指标 `contact_pae`，显式 `direction_reduce` 和 `pair_reduce`；后者迁为 `interchain_pae` 的区块聚合。新版方向 `ipae` 指 IPSAE2 的最佳 frame 定义。新协议不接受裸 `ipae_min`；旧协议要按基线**实际注册项**及有效参数固定解释，遇到不能确定的历史调用报迁移错误，不能继续靠导入顺序覆盖。当前 [LossRegistry](../../astrolabe/losses/utils.py) 会覆盖同名注册，应在新表拒绝重复。

## 3. 从 Loss 移出运行状态和 Evaluator 转接

- **删除新协议的 `autodock_penalty` 指标。** [现在](../../astrolabe/losses/predocker.py)它读取 step/oligomer JSON，甚至会把 JSON 读取错误当惩罚分。接手处是 Predocker/运行器的结构交付回执：区分真实派生结构、已声明可用替代结构、没有结构或执行失败。被要求的派生结构不可用时，下游按工作流现有准入/失败协议处置；无论采用哪种编排，都不伪造一个分数。仓库[现有配置](../../config/benchmark_ligand_v1_pocket_redesign.yaml)确实引用该项；新协议须显式迁移，不能静默删除旧表达式中的一项。
- **删除新协议的 `rosetta_crystal_metric` Loss 包装。** [RosettaCrystalEvaluator](../../astrolabe/evaluators/rosetta_crystal.py) 已能按 reference state/replicate 发布一组原生 `Metric`，但 legacy 的多状态统计仍在 `rosetta_metrics`。由 Evaluator 发布原生分量和有定义的状态聚合，保留 scope、replicate 和归约来源；Loss 用[通用限定引用](module_handoffs.md#references)取值，不需要一个 Rosetta 专用的读取函数，也不把统计量冒充单样本值。单独验收旧包装能读到的统计项，否则不能移除旧入口。几何 Loss 可以评估同种物理量，但不能重跑这个 Evaluator 来取它的结果。

<a id="loss-implementation"></a>
## 4. 按可交接结果逐步开发

所有步骤保留可独立核对的输入、源码基线、实际算法和样本数；下表是验收要求，尚未执行。先用实际 CPU 入口和已有/合成预测证据，原生后端覆盖另记；不以 YAML 预演替代数值验证。

| 顺序与 owner | 开发工作 | 交接验收 |
| --- | --- | --- |
| **L0 · Loss/config：锁定旧口径** | 列出现有注册项、有效配置调用、默认参数、sample 和单位；特别记录两个 `ipae_min` 的实际覆盖、旧 AF3 回退、旧归一化、活动 YAML。新增注册不允许重名；兼容层集中解释旧名。 | 同一输入通过当前 LossEngine 录下实际分项、加权分与 gate；以不对称 PAE、接触掩码、三链和不同样本区分重名口径，不能只对照两个旧函数名称。 |
| **L1 · Core/Evaluator + Selector：接样本与选区** | 使用现有 `CoreEvaluation` / `Metric` / `SampleKey`；补齐物理链、token、原子及 frame 的可验证映射，冻结默认和显式 PAE 请求；适配器不复制 metric 公式。 | 多 seed 的 AF3 坐标和数值一一对应；至少一个非 AF3 的原生布局与缺轴对照；PTM/配体多 token 与无 frame 对象不误配，错样本、反向轴、空区域可区分。 |
| **L2 · Score：默认置信度与无 PAE 交付** | 实现共享置信度方法、一份按样本/对象的派生表及状态；在 Raw 提交前算完需要矩阵的分数并验证恢复；并行的预测/CPU Score 入口遵守同一协议。 | loss 表达式不引用这些值，交付仍有可用的默认项；用固定 IPSAE2 参考对照两方向、cutoff 边界、已定义零、无 frame 与非接触对；比对串行/并行和中断恢复，不重推且无 PAE 文件或矩阵 blob。旧实验的 legacy score 和生效 gate 保持不变。 |
| **L3 · Selector/结构指标：先 TM/RMSD，后按族迁移** | 先迁同构输入上的 `tmscore`/RMSD，再迁形状/二级结构、距离/接触、占位/能量、环形几何/闭合/对称。对照外部方法语义，去重后从新表移除来源名。 | 用不同长度及不同区域的双结构区分 query/reference 分母、匹配和约束；同一结构的 CA/重原子、box/alpha shape、过短/过长闭合及 C/D 装配分别能区分方法。只有数值和依赖都等价才退役别名。 |
| **L4 · Evaluator/Predocker + LossEngine：切职责** | 接通通用数值引用和命名空间，写迁移表和预检诊断，再将 docking 失败与 Rosetta 包装移出新表。将确认等价的旧 YAML 分项映射到新入口，保持已观察科学行为。 | 相同分数名但不同 Eval alias/state 不串线；Rosetta 原生分量及状态摘要可读；对接成功、声明回退、软失败及损坏回执各有独立状态，没有惩罚分。用实际入口核对正常接受、拒绝和 stage 重评估；不改变 last-accepted、样本归约与 RNG。 |

**切换条件：** L0 是兼容对照，L1/L2 是撤掉 PAE 文件的前置，L3 按指标族分批验收，L4 只在对应生产者与消费者都具备目标行为后启用。后端缺轴、审计只找到旧聚合、原生临时文件尚未替换等都逐项记在[实施台账](../architecture_convergence.md#loss-development-status)，不把文档合同或通过预演记作后端已迁移。

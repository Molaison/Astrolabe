# 09｜Selector：按位置配对，不把结构或分数合并

**Selector 回答“在指定输入上，哪些位置符合条件”**。输入是该请求的序列、明确来源的坐标或显式位置，结果是复合物中的物理链、聚合物位置或配体原子集合。Mutator 把集合投影到可编辑的设计位置，Loss 投影到样本的分数轴；两者复用 [`select()`](../../astrolabe/selectors/utils.py)，不各自解释集合表达式。初版在本地 `main@68c4122` 基线上接入；后续实现和复核见[下文](#selector-loss-evidence)。

<a id="selector-responsibility"></a>
## 职责与接口扩展

消费者选择读已接受状态、工作分支、原始样本还是派生坐标，并交给 Selector。Selector 核验本次请求的位置和映射，在物理副本上执行叶子，按声明的 `complex/chain/segment` identity 运算再展开。它不决定编辑预算、配对距离的评分归约、结构变换或候选接受；选空与无法选区也不是一回事。

<a id="selector-empty-review-20261205"></a>
### Position Selector 空选区与多 Mutator（2026-12-05，用户决定待实施）

**2026-12-05 实施进度：**逐 Mutator 的上游序列可见性，以及已确认点突变的派生结构同步，已在 `main@ff63d269` 接入。下游可见时，默认 Selector 与 Mutator 输入准备使用同一派生坐标；不显式绑定时不自动同步。派生结构的 B-factor 不能作为新序列的预测置信度，相关消费者会拒绝。实际普通入口、proposal batch、约束与残留缺口见[实施台账](../architecture_convergence.md#mutator-visibility-structure-sync)。以下空选区 skip/警告仍未全部实现，不能据此放宽对旧回退行为的判断。

用户决定不由系统预分配 Mutator 位点；需要限定范围时，由用户显式配置 Position Selector。当前统一选区表达式可供 Mutator 与部分 Loss 使用，但两者投影不同：Mutator 取可编辑设计位置，逐样本 Loss 取该样本的物理位置和分数轴。相同表达式在不同结构、样本或 identity 下不保证选中相同位置，不能按相同序列或数组长度猜配。

**发现的迁移风险（静态源码，未复现）：**[`LigandMPNNMutator`](../../astrolabe/mutators/ligandmpnn.py) 的 `fallback_to_all_mutable_if_selector_empty` 默认 `True`；其 [`prepare_exclude_sites`](../../astrolabe/mutators/utils.py) 对非 mapping 形式的 selector，在某 protomer 没有选中可变位点时会警告并回退到该 protomer 的全部可变位置。显式 mapping selector 不触发这个分支。NeMO、部分其他 Mutator 及 proposal batch 则明确关闭回退。这意味着同一目标在旧字符串写法和 mapping 写法之间可能得到不同编辑范围；如果用户用选区隔开 Mutator，回退可能突破其范围。统一 MPNN 及 selector 迁移时须逐调用路径审计，不能把该旧默认当作已满足用户要求。

**建议的共同边界：**显式选区只允许其中可编辑且未被固定/锁定的位置；为空时不能自动扩大为全可变区域。非法表达式、未知来源或无法映射是错误，应在可确定时 fail fast；合法但当前选区为空是另一种状态，例如在线性组合中前面的 Mutator 已占用所有被选位置。未指定选区时，按实际约束使用可编辑位置，不视为显式空选区。

**用户选择 A，待实施：**合法空选区跳过该 Mutator，继续其他可产生方案的 Mutator；同时必须依照[跳过报警规则](../repository_mental_model.md#cross-module-development-rules)发出可见警告，标明 Mutator alias、阶段或候选、空选区原因及继续行为。不得静默扩大用户选区。所有 Mutator 都无方案时明确报告无可用方案，不伪造突变或分数；是否将无方案按哪种现有策略计入搜索预算与历史，还需按 Search/Trial 消费边界设计，不能当作 Evaluator 执行失败。实际多 Mutator 路径、报警和各后端的空选区行为均待验收。

**继续盘点：选区的序列和结构来源。** 当前 [`construct_position_selector`](../../astrolabe/selectors/utils.py) 从传入的 evaluation 建立选择上下文，[`SelectionContext.from_evaluation`](../../astrolabe/selectors/selection.py) 的 Mutator 路径读取当时的 protomer `sequence` 和该 evaluation 的结构路径；[`BaseMutator`](../../astrolabe/mutators/base.py) 在准备 Mutator 输入前可用 [`mutation_structure_input`](../../astrolabe/mutators/structure_inputs.py) 接入该 Mutator 的 Predocker 交付。普通 stack 的 `stack_pre_update` 可将上游编辑物化到工作序列后再调用后续 Mutator，不是每个 Mutator 独立配置是否看到上游序列，也不等于结构已经重新预测。

迁移时需把用户已决定的每 Mutator 序列可见性与显式结构 alias 接到**实际 Selector 及原生 Mutator 输入**：序列相关选区读取该 Mutator 被允许看到的序列；依赖坐标的选区默认跟随 Mutator 实际输入结构，也可显式指定其他来源。若 Mutator 要看到上游序列而输入结构落后，先直接同步结构中的对应残基，默认 Selector 跟随同步后的派生结构；不能将修改冒充一次新预测。不能可靠同步或需要的结构/序列组合不受支持时明确报错，不能悄悄换回其他来源。固定两份不同结构和一次上游序列编辑，核对 Selector、模型实际输入、已占用位置及回退后的接受状态；这些是待实施验收，不代表现有路径已支持全部组合。

逐工厂盘点在[Mutator 输入和选区表](mutator.md#mutator-input-selector-audit-20261205)。其中 CarbonDesign 的普通输入与输出阶段可能使用不同几何来源；MotifBreaker 普通路径与 proposal batch 对通用 `position_selector` 的处理不同。用户决定的跟随默认和可显式另选来源都待实施，不能根据当前调用链说已经支持。

| 需求改变了什么 | 应扩展哪里 |
| --- | --- |
| **只换来源、对象、阈值或集合组合** | 复用已有叶子、参数和表达式。消费端解析所引用的结构/样本；不要按项目、新指标或 Mutator 名另写选区解析。 |
| **新增叶子判据或原生计算后端** | 从 [SelectorRegistry](../../astrolabe/selectors/registry.py) 接入。叶子声明需要序列、坐标或其他证据、返回的位置类型和有效参数；实际后端与依赖同样由注册项解析。若同名后端的方法定义不同，须显式区分并保留旧默认。 |
| **新增位置种类、映射来源或结构作用域** | 扩展 `SelectionContext`、位置/identity 或消费端投影，只修改真正变化的层。先确定本地标签、跨副本 identity、缺失与歧义处理，并保持现有投影与集合运算顺序。新的预测轴由 Evaluator 交付，不由 Selector 从长度或同名链猜测。 |
| **只改变位置之外的动作** | 如何修改/抽样归 Mutator，如何对位置求分归 Score，如何平移或重写坐标归 Predocker；不向 Selector 增加这些动作。 |

<a id="selector-downstream-acceptance"></a>
## 逐步开发与下游验收

| 步骤 | 从哪个消费者检查，什么才算通过 |
| --- | --- |
| **S0 · 有效配置和依赖** | 同一任务用 `astrolabe run --dry-run` 核对配置，用 `astrolabe env doctor --strict` 和 `python scripts/install.py --plan` 核对已启用调用的后端依赖。对照覆盖默认、alias 覆盖和未启用分支；不在预检求选区。实际运行再核对所选后端和位点，不把依赖规划当成工具已运行。 |
| **S1 · 叶子和 identity** | 从公开 `select()` 比较完整位置集合，不仅比较数量。用两份复合物在同一共享位置分别命中 X/Y 的 `X & Y`，区分先投影和先求交；再对照物理副本、共享 Segment 和无映射的同名对象。原生算法替换时固定结构及参数，另报后端差异和缓存冷暖。 |
| **S2 · 供 Mutator 编辑** | 用[公开 CPU 轨迹](../../.cursor/skills/verify-astrolabe/features/cpu-trajectory.md)或选定原生 Mutator 的准备入口，核对实际编辑位置、固定/锁定位点和选区约束。对照显式空选区与不支持的 `complex`，二者不能回到全可变区域；一次抽样不证明整张可变掩码都正确。 |
| **S3 · 供评分/结构调用方取对象** | 对当前置信度路径用 `LossEngine.compute_loss()` 核对逐样本分项：改变一个样本的坐标或轴顺序，手算实际所取元素；另给同尺寸缺标签、歧义原子或空集，不能猜配或补零。新几何消费者（如统一选区后的 `tmscore`）另从该消费者核对左右结构及实际原子，不以置信度验证代替。 |
| **S4 · 状态变更和迁移** | 同一消费路径只改它声明的坐标、序列、动态快照或 provider 参数，检查选区或中间结果是否应失效；无关改变仍可复用。旧配置与新配置各跑一次，对照位置、默认与空选区行为；实时样本路径通过不等于已支持持久恢复。 |

## 语法、identity 与来源

新 spec 用 `expression` 和 `identity`。支持来源选择的置信度 Loss 可另加 `source`：

```yaml
mutator:
  mutator_terms:
    MCMC:
      _type: mcmc
      position_selector:
        identity: segment
        expression: positions("2-5", protomer="A") & ~hotspot("fixed_motif:1-2")
loss:
  loss_terms:
    selected_plddt:
      _type: plddt
      _for: [AB]
      selector:
        source: sample
        identity: chain
        expression: >-
          positions("2-12", protomer="A") &
          interface(5.0, source="protomer:A", side="source")
```

- `|` / `or` 取并集，`&` / `and` 取交集，`-` 取差集，`^` 取对称差，`~` / `not` 取相对输入位置全集的补集。混用运算符时写括号。只允许已登记的 selector 调用与字面量参数；历史 `+` 仍是交集，不将它重新解释为并集。
- spec 的 `source: sample` 绑定同一样本的原始坐标与分数轴；`source: evaluation` 表示用当前评估解析一次选区。未声明来源的旧配置维持原行为。这个键不改变 `identity`，也不同于 `interface(..., source=...)` 的叶子参数，后者选的是界面的一侧。
- `positions()` 用 **1-based 序列位置**，不是 PDB 作者编号；`sequence()` 匹配字面序列片段；`segment()` 使用声明的共享 segment ID，Astrolabe 配置中的 segment 别名可继续用 `hotspot()`。链可以用 `chain=`（物理链 ID）、`protomer=`（设计链）或 `complex=` 限定。直接 Python 输入用 [`SelectionContext`](../../astrolabe/selectors/selection.py)：序列可用 `from_sequences`，结构文件可用 `from_structures`，需要为不同文件声明同一条链或同一 segment 时显式传入 `Chain`、`SegmentSpan`。
- 每个叶子先在物理副本上取位置，再把位置提升到所选 identity 并执行表达式，最后展开到物理副本。假设叶子选中 `AB.A:2` 和 `AC.A:5`：

  | identity | 展开后的选区 |
  | --- | --- |
  | `complex` | `AB.A` 只取 2，`AC.A` 只取 5；同一复合物内的同源链副本也独立。 |
  | `chain` | 两份 A 都取 {2, 5}；不同设计链不会因序列相同而合并。 |
  | `segment` | 将 2、5 换算到声明的 segment 内位置，再投影到引用该 segment 的所有链和副本。 |

  例如 chain identity 下的 `not interface()` 是各副本界面并集的补集，不是先在各副本取补集再合并。`complex=` 约束叶子的来源；若选了共享 identity，位置仍可传播给其他复合物。
- 小分子不占用序列位置。`ligand_atoms(names=...)` 选坐标本地原子（残基编号、插入码、组件名、原子名）。跨复合物只按 `SelectionContext.ligand_atom_ids` 中显式、在各副本内一对一的参考原子 ID 配对；不按文件顺序、原子名相同或同元素猜配对。旧置信度 Loss 只消费聚合物轴；`source: sample` 可用[显式配体原子映射](loss.md#sample-ligand-atom-ids)消费可验证的原子轴或带原子标签的 token 轴，不补配未标注轴。

## 消费方与后端边界

| 入口 | 本轮行为 |
| --- | --- |
| Mutator `position_selector` | 映射接受 `chain` / `segment`，不接受 `source`；不把 complex-local 掩码压成单一突变名单。显式映射选空时不回到全可变区域；历史字符串仍用 chain identity 和它原有的空选区回退配置。 |
| Loss `plddt` / `pae` / `pde` | 旧配置按已验证的 `residue_order` 取位置。PAE/PDE 对两条轴都用同一选区；每个样本独立裁剪再求均值，`_for` 只限制出分复合物，不提前丢弃用于并集的复合物。无轴、形状不符、选区为空不补零。AF2 在输出链索引和残基序列都能核对时提供轴；不按 AF3 数组长度或最佳 CIF 猜轴。旧结构 selector 使用指定坐标定义区域，不声称该坐标与每个分数样本是同一个预测。新的 opt-in 逐样本和两侧选区见[交接](#selector-loss-evidence)。 |
| `interface`、`bfactor`、`surface` | Gemmi 按请求读取坐标；SciPy cKDTree 计算最近重原子距离；同一请求复用原子表和距离。Biotite 以 Gemmi 元素半径和 1.4 Å probe 算 SASA，`interface(mode="buried_sasa")` 取解离单链和成对结合的面积差，`surface` 默认取单链 SASA ≥20 Å²。不是原 Rosetta 数值定义；仓库原有相关模板显式固定 `backend='rosetta'` 保留原算法。 |
| `interface_energy` | 可选 TMol CPU 从原文件构建化学拓扑，核对链及残基标签后，仅提取用户指定的 residue-pair term，例如 `fa_ljrep`、`fa_elec`、`hbond`。数值是指定一侧残基与另一组链的未加权跨链项之和，不是复合体解离或重打包 ΔG。初版限标准蛋白。FoldX 尚未接入；其 [AnalyseComplex](https://foldxsuite.crg.es/command/AnalyseComplex) 的链组分项与 [SequenceDetail](https://foldxsuite.crg.eu/command/SequenceDetail) 的逐残基总量不能直接当成同一个量。 |
| `cdr` | 默认可选依赖 ANARCII，显式指定 `scheme="imgt" / "chothia" / "kabat"`；按 [IMGT 边界](https://www.imgt.org/IMGTScientificChart/Nomenclature/IMGT-FRCDRdefinition.html)及 [AbNumber 的 Chothia/Kabat 区间](https://raw.githubusercontent.com/prihoda/AbNumber/master/abnumber/common.py)将编号映回输入位置。CPU 单线程、speed 模式、进程常驻与按序列/协议缓存。单次只接受能映回输入的一段可变结构域；不要用它猜 scFv 两个结构域的切分。另有 AbNumber adapter（可用 North，未实跑）；[SAbR](https://github.com/delalamo/SAbR) / IMGT DomainGapAlign 未接入。 |
| 配体与膜孔 | 常规小分子接触走 `interface(source="polymer", partner="ligand")`，旧 `ligand_contact` 走相同的距离内核。`membrane()` 默认按[环状蛋白复合物的物理链](#membrane-outer-occurrences)选膜外表面。`membrane(region="pore")` 与旧 `hole_surface()` 等价；两者与保留原排名的 `pore_bottleneck()` 都按物理链取位，再按指定 identity 投影。膜外和膜孔都可直接读结构文件，不必先构造 Rosetta Pose；孔壁和瓶颈只复用[绑定到本次坐标和扫描设置的产物](#hole-selector-scan-binding)。`surface()` 只管溶剂暴露。 |
| `buried_unsat` 和旧别名 | `buried_unsat(backend="rosetta", target="polymer" / "ligand_neighbors")` 集中现有入口；旧配体算法选的是周边残基，不冒充配体原子埋藏。独立后端须核对逐原子 SASA、donor/acceptor 与链内和跨链氢键；尚未接入。`long_helix_core` / `long_loop` 保留给旧配置，不作为新语法推广；`sse`、SAP、cavity 的旧实现不在本轮换算。 |

<a id="selector-consumers"></a>
### 身份由实际消费者解释

`chain` 是现有配置对 **设计 protomer 身份** 的名称，不是物理链 ID，
也不新增 `protomer` 配置别名。`complex` 的键就是 `(complex, physical chain,
position/atom)`；`chain` 的聚合物键是 `(protomer, sequence position)`；
`segment` 的键是 `(shared Segment identity, segment-local position)`。
相同序列或同名物理链不建立共享身份。表达式按这些键运算，返回的仍是物理 `Site`。

| 实际消费者 | 从哪里请求及读取 | 身份合成之后做什么 |
| --- | --- | --- |
| Mutator 位点准备 | `mutators/utils.py::prepare_exclude_sites` → `selectors/utils.py::construct_position_selector` → `Selection.by_protomer` | `chain` 合并同一 protomer 的物理副本，`segment` 还传播到共享段的其他链位置；产出各 protomer 掩码，SegmentManager 再处理共享编辑。`complex` 在配置解析时拒绝，不能无损压成共享序列编辑。 |
| 置信度 Loss | `losses/confidence.py::_selected_confidence`、`losses/sample_confidence.py` → `select().sites` | 三种身份都可请求；展开后按当前评估/样本的实际轴索引，再执行 Loss 自己的数值归约。Selector 不合并分数、坐标或样本。 |
| 几何/结构 Loss | `selectors/measurement.py::CoordinateSelection.from_evaluation`、`selectors/frozen_reference.py` | 消费物理残基/原子及显式配对；缺少链、分段或分数轴的情形由对应消费者拒绝，不猜映射。 |
| Mutator 选区的分数汇总 | `evaluators/per_residue_scores.py::mutator_selector_score_delta_details` | 读取准备时冻结的 protomer `positions`（0-based）及 `before`，对相同位置报告修改前后数值；不重跑 Selector，也不改变 Loss 或接受规则。 |
| Mutator 的逐位置分数聚合 | `mutators/utils.py::aggregate_per_proto_scores` → `evaluators/per_residue_scores.py::combine_per_proto_mutator_scores` | 消费 Evaluator 的逐链/protomer 数组及其实际映射和权重；不消费 Selector 的 identity 键，也不把集合投影当成数值归约。 |
| Beam 提案合法性检查 | `protein_beam.py::worker_task` | 用评分上下文的 `positions` 核对实际编辑是否落在允许位点及预算内；这发生在候选评分/保留之前。 |
| Loss 聚合和搜索保留 | `losses/base.py::LossEngine.compute_loss`、`design/{search,branching}.py` | 前者消费 Loss 的数值结果，后者消费已评分候选；没有另一个 Selector 集合接口，也没有 Selector 直接选父代/保留成员的路径。 |

表达式配置只保留 `expression`、`identity` 和由对应 Loss 支持的 `source`。
旧 `selector.selector_terms` 命名空间没有消费者，启动时拒绝，
包括顶层 `selector` 经 OmegaConf 插值取得映射的情况。
此检查只解引用 `selector` 节点并读取映射的键，不解析叶值或其他配置，
因此未使用的 `???` 和插值保持原样。
顶层 `selector` 可保存 OmegaConf 插值来源，例如 Mutator 的
`position_selector.expression: ${selector.expression}`，不因此被拒绝；
可调用叶子来自 `SelectorRegistry`，配置不能创建别名或声明 `parent_bound`。
旧注册表 `construct_environment`、`pose_required_variables`、`path_only_variables`
没有应用调用方，已移除。旧叶子仍由 `select()` 的 `_legacy` 适配器调用，
因此保留其真实使用的 context、Pose 和 path-only 元数据。
`pair_score`、`hole_surface`、`pore_bottleneck` 直接读取 context，移除它们无人读取的
旧 Pose/path-only 声明；所需依赖仍由各自显式 backend 声明。
叶子名称只保留为注册表查找键，删除没有消费者的重复 `SelectorRegistration.name`。

<a id="selector-parent-reuse"></a>
### `parent_bound` 的两个消费者

这不是最终选区缓存，也不是普通单候选每步计算的开关。
`mutators/proposal_batch.py::_parent_batch_blockers` 仅在批次 `count > 1` 时使用它，
让 `TrajectoryProposalSupply.stage_next` 判断是否可继续领取同父、同阶段、同预算、
同证据与外部输入下的剩余候选。父状态提交变化会失效，即使所有叶子都声明为真。
`design/trajectory_recovery.py::_portable_selector` 则要求该声明 **且** 后端属于
sequence/native-coordinate/native-distance：恢复后从证据重算，不保存最终 `Selection`。
不能从这个恢复预检推断所有原生后端都已通过恢复验收。

| 注册声明（完整分组） | `parent_bound` | 真实依赖与消费边界 |
| --- | --- | --- |
| `positions`、`segment`、`sequence`、`hotspot` | true | 父序列及共享段/别名布局；候选批次可用。恢复还须满足所选 Mutator 的其他限制。 |
| `ligand_atoms`、`ligand_contact`、`interface`、`interface_energy`、`bfactor`、`surface`、`membrane`、`cdr`、`buried_unsat` | true | 声明后端读取绑定坐标/序列；只有前三类可移植后端允许通过恢复预检，声明本身不授权恢复。 |
| `sse`、`legacy_cdr`、`legacy_bfactor`、`legacy_interface`、`legacy_surface`、`surface_high_sap`、`legacy_buried_unsat`、`cavity_neighbor`、`ligand_unsat`、`legacy_ligand_contact`、`membrane_outer_surface`、`long_helix_core`、`long_loop`、`rosetta_interface_energy` | true | 旧叶子仍通过 Mutator 的 protomer 掩码适配器执行；读取父 Pose/坐标/评分，供候选批次判断，不自动进入可移植恢复。 |
| `hipae_interface`、`hole_surface` | true | 绑定 PAE/坐标，或绑定 HOLE 扫描与外部文件；可用于候选批次，但各自 backend 不在普通恢复范围内。 |
| `pair_score` | false（默认） | 注册的评分 provider 没有统一的父状态依赖保证；阻止批尾跨步沿用，也不属于当前恢复范围。 |
| `pore_bottleneck` | false | 叶子可读 step/activation；保守地连静态配置也逐步准备，不能用坐标未变证明选区未变。 |
| 外部注册叶子；常量 `None`/`True`/`False` | 默认 false；常量无叶子依赖 | 外部实现必须显式承诺布尔值；字符串等真值不算声明。常量没有外部状态。 |

注册表的名称键用于查找，注册项的 `module/class_name/context` 由
`_SelectionEvaluation.call_provider` 消费，`pose_required/path_only` 由旧叶子适配器消费，
`backend` 由后端与依赖解析消费；
`parent_bound` 只由上面两个调用点消费。依赖记录的
`consumer/source/selector/backend/required_imports/conditional_software` 分别供诊断、
安装计划和启动检查使用。候选供给已有的 `selector_contexts` 仍供
`_stage_draw` 发布 Mutator 评分上下文并参与恢复；其中仅保留有读取方的
`mutator/positions/before`，删除无人读取的 `selector` 字符串及构造参数。
前者的依赖记录中 `selector` 是被诊断的叶子名称，后者被删除的字符串是整段表达式，
不是同一份元数据。没有添加新的提案字段。

结构输入初版要求一个坐标模型；结构所含聚合物残基须与声明序列对齐。未声明同一物理链的不同文件不共享身份。聚合物与配体共用同一个作者链 ID 的结构，需要先提供分开的坐标链。常驻 ANARCII 和请求内结构缓存与模型调度无关。

### 何时创建 Selector context

`SelectionContext` 规定这次计算能看哪些复合物、物理链、共享 segment、坐标和显式配体原子映射。补集以它给出的全集为准，身份合并以它声明的对应关系为准。它不是 Rosetta Pose，也不拥有 Evaluator 或 Mutator 的运行状态。

| 输入从哪里来 | 谁创建 context、何时可复用 |
| --- | --- |
| 直接提交序列，或只写序列位置 | 调用 `from_sequences`；不读坐标。跨复合物要共享设计链或 segment 时，调用方显式提供相应 `Chain` 和 `SegmentSpan`，不能靠等长、同名或同序列推断。 |
| 直接提交一批结构路径 | 调用 `from_structures`；Gemmi 读取坐标并建立物理链表。同一批坐标与映射未变时，同一 context 可以复用坐标、原子表、距离、SASA 和 TMol pose；切换结构证据或链映射时重建。文件路径不变不等于文件内容不变。 |
| CLI 中的 Mutator 或 `source: evaluation` 置信度 Loss | 消费者按当次评估自动建 context，用户不单独配置。常量选区仍不建 context；可核对的 Evaluator 代表结构使用当前运行的准备缓存，同一评估的 Loss 分项仍可共用一次 context。 |
| 置信度使用原始样本来源 | Loss 按该请求的每个 `SampleKey` 创建独立 context。即使两个样本的序列相同，也不能借用另一份坐标或把代表 CIF 当成全部样本。 |

#### 代表坐标跨迭代复用

普通 Mutator 和 `LossEngine` 从同一 `RuntimeState` 取得准备缓存。Selector 先查当前路径是否对应唯一的 Evaluator 代表结构记录，且派发的物理链、类型和序列与本次 context 一致。只有同一次运行、同一执行阶段及 Evaluator alias 下的同一复合物才会共享准备产物。不把候选组的未核对坐标、原始样本、派生结构或没有生产者记录的旧坐标纳入缓存。

对可跨 context 复用的代表坐标，内容相同可跳过 Gemmi 解析；内容改动时仍需读和解析整份 PDB/mmCIF 来确认各链的状态。Selector 只为原子内容、声明的链/序列或映射有变化的链重建原子表和几何索引。跨连接触和 SASA 按参与链重新核对依赖，任何参与链改变都会重算；最终选区、投影和 Loss 仍属于本轮。

对 `.pdb`、`.ent`、`.cif` 和 `.mmcif`，每个 context 在首次读取坐标时绑定文件字节及解析后的来源路径，包括 `from_structures`、原始样本和没有生产者记录的结构。跨 context 准备缓存仍只用于符合前述来源条件的代表结构。HOLE、TMol 及 `select()` 的膜外表面选择器使用同一份绑定字节。HOLE 或膜外表面先读取坐标可只使用 Bio，之后同一 context 的 Gemmi 选区按已绑定字节解析。文件来源的 Rosetta Selector 从绑定的字节构建 Pose，已有 Pose 仍直接使用；mmCIF fallback 沿用当前运行的设置，临时转换随 Pose 构建结束清理。TMol pose 和能量矩阵只在当前 context 内复用。其他后缀（如 `.cif.gz`）沿用后端原有的路径读取行为，不保证同路径替换后仍读到原内容。

Astrolabe-izo.73 用真实 PyRosetta 对 1BRS 构造的 C2 回放。原坐标先绑定且路径随后替换或删除，原 context 的 Rosetta B-factor 掩码在 PDB 和 mmCIF 上均为 A/B 各 0 位，新 context 对替换坐标各选 11 位。Rosetta 首读后，Gemmi 也使用同一份坐标。受控 native mmCIF 导入失败时，启用 fallback 可以产出同样掩码，禁用时保留明确的失败。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-rosetta-selector-context.2Sje7iYx/`。

`hipae_interface()` 使用当前 context 的接触坐标，并核对它与同次预测发布的 PAE 坐标一致。已绑定发布坐标的 context 可在原路径替换或删除后继续判断接触。已绑定其他坐标的 context 会拒绝该 PAE，即使原路径随后恢复。预测调用、残基轴、PAE 矩阵和 AF3 原生置信度仍各自核对。f102 用合成 AB 两链对照，接触距离从 3 Å 改为 30 Å 后复现并核对两个方向的错配。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-hipae-context-pairing.geoS2e0A/`。

在 1BRS 单独移动 D 链的 f102 CPU 回放中，A/B 原子表和索引、A↔B 距离及不含 D 的 SASA 均未重建；有关 D 的项目重算，Mutator 掩码与 Loss 分数和本轮全量重建逐位一致。计时、失败对照和复核入口见[代表坐标准备回放](../../verification/selector/preparation-replay.md)。这不是原生模型吞吐量。

`positions`、`sequence` 和 `segment` 不需要 Rosetta，也不需要坐标；CDR 的 ANARCII 路径只读序列。Gemmi/SciPy/Biotite、TMol 与 HOLE 不需要构造 Rosetta Pose。Selector 只有在明确选择 Rosetta 或调用依赖它的旧入口（如 `buried_unsat`、`sse`）时才需要 Pose。f102 在同一 CPU 进程依次实跑序列位置、ANARCII CDR、B-factor、4 Å 界面、Biotite SASA 和 TMol 单项，均未加载 `pyrosetta`；输入与实际位点数见 `/tmp/astrolabe-selector-context.Hk7TXD/public-select.json`。

<a id="selector-loss-evidence"></a>
## Selector 与 Evaluator、Loss 的交接

**逐样本裁剪**：用 Selector 的 [`source: sample`](loss.md#sample-confidence-loss) 让 pLDDT/PAE/PDE 读取 `CoreEvaluation` 中的 `SampleKey`、原始坐标与 `Metric` 轴；不把 legacy 分数数组与 CIF 对号入座。每次普通或带显式条件的轨迹评估只派发一次。AF3 普通评估沿用原生输入准备；带条件时沿用 Core 条件投影。AF3 即使 `save_all_samples=false`，也临时提供每个原生样本的独立坐标；不多写任何 PAE 文件。其他适配器只使用其原本已发布的 Core 样本证据。

[双侧接触及全区块 PAE](loss.md#selector-pair-pae) 沿用同一绑定，两侧分别做 Selector identity 投影，再用当前样本的行列轴索引实际物理残基。选择相同方向时，接触 PAE 在所选链对的接触位置取值，全区块 PAE 在两侧选区的全部单元取值。启动和安装计划检查两侧表达式各自所需的后端，两侧均需 Gemmi 核对坐标标签。接触 PAE 核还需 SciPy，使用纯 `positions()` 选区时也会申报这个依赖。

实时 `SampleLossEvidence` 随当前结果及持有它的筛选、复制视图存活，独立于后处理结构。同复合物换成新结果时，合并视图只交付新请求的证据。旧 native score envelope 和 debug initial cache 延用代表结果。可核对的原生归档可用 `bind_sample_loss_evidence` 接入同一 LossEngine。AF3 结构起点 soft-select 的单候选视图须使用自身证据。配置型 refinement 和显式 typed Runtime 都可以从已交付的逐样本证据恢复评分。

配体原子可经 [显式原子 identity 入口](loss.md#sample-ligand-atom-ids) 接入同一个 Loss：先把该样本坐标中的局部原子交给 `SelectionContext.ligand_atom_ids`，再核验实际分数轴。跨结构的冻结参考、新几何指标的两侧选区和未标注原子的 token 仍按 [Loss 目标合同](loss.md#selector-metrics) 分开处理。Evaluator 证据侧见[未完成事项](10_evaluator_unification_remaining.md)。

**混用 Evaluator 不要求原生数组同序。** 每份样本单独把物理链和位点标签映射到自己的行或列；断言映射唯一后，用物理链和 1-based 序列位置（配体用显式 canonical atom ID）的顺序取值。不会重排发布的原生数组，也不按同 seed 或样本序号跨 Evaluator 配对。各样本保持等权。缺少标签、重复标签或换生产者后没有同次样本证据会拒绝，不拿旧轴补新数组。f102 的公共 LossEngine 对照同时打乱两条轴并反转样本返回顺序，各分项与目标值一致；另用能显示浮点累加顺序差异的数据核对了规范顺序，见 `/tmp/astrolabe-selector-canonical-order.R2PcP8/loss-order.log`。在 [AF2/AF3 回放](../../verification/evaluator_unification/mixed-evaluator-replay.md) 中发现并修复 AF2 Core 多链写出错标：先由原生 `asym_id` 定位物理链，再写 PDB 链名，不改变原生数组。调度次序单独见[跨阶段真实 CLI 对照](../../verification/evaluator_unification/stage-order.md)：每个 stage 一个 alias，按各自声明的复合物顺序派发，而不是让不同 stage 强制采用同一个顺序。

<a id="raw-confidence-requery"></a>
### 已签发 Raw 的 pLDDT 和 PDE 重查边界（Astrolabe-izo.29）

| 同一份 Raw 上改变什么 | 公开入口与实测结果 |
| --- | --- |
| 只改权重 | `astrolabe run` 的 `root_prediction_receipt` 可把已核验、原始的 isolated `fixed_request` 根 Raw 导入一个新运行，预测输入、候选、seed 和 Evaluator 资产仍须匹配。Score 从同一 Raw 读已交付的观测，按新的 Loss 和阶段表达式出分。CPU Dummy 的 pLDDT 保持 0.9，目标从 0.9 到 1.8，新根记录 `inference_count: 0`。同一运行的 resume 仍按原配置。 |
| 改旧 `source: evaluation` Selector | 从当前评估视图取位，按已核验的 `residue_order` 和相符数组裁剪。需要几何时使用该视图的坐标。PDE 两轴共用此选区，只有标量的 PDE 仍可按旧方式聚合，裁剪时报错。上述 Dummy 根的标量 pLDDT 缺残基轴，导入成功后 Score 拒绝裁剪，导入推理数仍为 0。 |
| 在配置型 refinement 改 `source: sample` 的 pLDDT Selector | AF3 新签发的 Raw 保留可核对的逐样本原始坐标、输入中的物理链和序列、带单位的原生一维值及标签。根导入可在各样本共同支持的范围内重算选区。旧 Raw 缺该附件时会在导入预检报告具体 Loss。 |
| 在配置型 refinement 改 `source: sample` 的 PDE Selector | 默认仅覆盖发出预测前声明的逐样本 PDE 查询。Score 核对复合物、左右 Selector 及顺序，读取原单位 Å 的冻结值。新运行明确设 `search.retain_pde_matrix: true` 后签发的 Raw 才可用各样本矩阵和独立行列轴重算，覆盖范围取决于留存的坐标与轴。 |
| 通过显式 typed Runtime 冷读后改 `source: sample` Selector | 对 `Runtime.call` 恢复的 `Evidence` 调用 `NativeBindings.scores_for(evidence, sample_evidence=True)`，结果可直接交给 `LossEngine.compute_loss()`。入口使用 `read_typed_prediction()` 核对 `typed-prediction-raw/v1` 的发出证明和原生样本，再将已交付的 `SampleKey`、原始坐标、`Metric` 值、单位及独立轴与原请求的输入观察绑定。两样本 CPU 回放在同一请求上改权重、改 pLDDT/PDE 选区及交换 PDE 方向，额外 Dummy 调用为 0。普通 `scores_for()` 继续恢复兼容 envelope。 |

逐样本重算要求所有参与样本都保留原始坐标、同一次请求的物理链和序列、所请求的原生指标和可核验标签。pLDDT 用一条轴，PDE 的行列轴分别对应 `left` 和 `right`。需要共享 Segment 或配体原子 identity 的请求还须有对应的显式映射和 Selector 依赖。每个样本独立选择、裁剪和求均值，再等权平均。引用缺失或损坏时，typed 读取失败。合法 Raw 中若有样本缺坐标或查询所需轴标签，Loss 会拒绝对应分项。

`scores_for(..., destination=...)` 的目标目录仍用于代表结构。逐样本坐标在独立的临时目录中，最后一个持有样本证据的结果或过滤、复制视图释放时清理。同一次读取在校验和绑定之间复用已解码的数组。旧无条件 `folding-input/v1` 和 native score envelope 继续使用兼容入口。缺 typed Raw 的回执拒绝显式 `sample_evidence=True`。归档调用方也可用 `bind_sample_loss_evidence()` 直接绑定原生证据，由调用方保证评分期间文件可读且内容固定。

AF3 的 `configured-sample-confidence/v1` 随原请求原子提交。普通 AF3 使用已有的逐样本评估路径保留原生输入准备和兼容分数。`search.prediction_artifact: af3_frozen_confidence` 从同一份原生响应补充该附件，并核对两个 Raw 记录中的请求、折叠输入、复合物、选中样本和各样本的坐标。Astrolabe-izo.3 的无矩阵 PAE 计划和普通 AF3 的兼容归档各自沿用原合同。使用 `hipae_interface()` 的兼容运行仍按原 PAE 路径评分。适用的 PAE 合同见 [Loss](loss.md#default-confidence)。

非 AF3 的 `configured-sample-confidence/v2` 在配置有活动的 `source: sample` 置信度 Loss 或显式留存 PDE 矩阵时签发。它从 `CoreEvaluation` 读取请求、样本、原始坐标和轴。Chai-1 的 pLDDT 使用原生原子到 token 的聚合索引，PAE/PDE 使用原生 token mask。两者都从同次 CIF writer 的 asym ID 和位置取标签，并按完整样本路径及实际写出的内容核对坐标。Mol-1 检查原生原子标识和 CIF B-factor 后发布带轴观测。只交付矩阵形状、摘要或代表结构时，逐位置查询需要的观测可能缺失。Refold 可通过原 Core 合同消费样本证据。

`v2` 保存可核验的一维 pLDDT 和各样本已有的原始坐标。当活动项请求逐样本 `pae` 时，Raw 为相应复合物保留其有效矩阵和两条轴。PDE 沿用冻结覆盖与 `search.retain_pde_matrix` 的政策。原始坐标也可关联到缺置信度的样本。缺项时 Loss 报告对应的复合物和样本。同一请求可在留存的轴域内冷读新选区。配置型 Raw 的配体原子仍缺显式 canonical atom ID 映射。

冻结 PDE 覆盖键包含复合物和有序的规范化 Selector。一条 `selector` 与两条相同的 `left`、`right` 表达同一查询。每份样本保存 `SampleKey`、原始坐标摘要、实际取值的两条物理轴标签，以及 Å 均值或不可用原因。Loss 别名、权重和 `normalize_factor` 可变化。变动任一侧的 Selector 或交换两个不同的侧会请求另一项覆盖。冻结值回答的是发布时坐标上解析出的查询。样本一律等权，任何必需样本的证据缺失都会使分项失败。

默认冻结支持以本次样本输入和坐标为依据的 Selector，例如 `positions()`、原生 `interface()` 和 `membrane(region="outer")`。HOLE 孔壁和 `pair_score()` 可能读取归档之外的依赖，输入路径相同也可能选出不同位置。冻结模式会在发出预测前拒绝这类后端。若已有依赖能在原始样本上重新运行，可用新请求显式留存 PDE 矩阵，Score 时按其实际依赖重算。

样本坐标和需要重算的数组跟随 Raw 保存，Score 临时还原的文件用完即释放。原始隔离根的导入沿用源请求的留存模式，先核对新查询的覆盖，再发布新运行的 Raw、Score 和成员。已发出请求缺完整 Raw 时仍为 `unknown`。已有 configured Raw 继续读取原 envelope 及其冻结 AF3 覆盖，显式 typed v1 继续读取其原先交付的矩阵和样本。回放命令及配置型验证结果见 [Astrolabe-izo.29 回放](../../verification/evaluator_unification/izo29-raw-requery/README.md)。

### 已有行为与待定语义

| 问题 | 当前行为 | 尚未决定 |
| --- | --- | --- |
| identity 与集合运算的先后 | **已确认（交互 03）：先投影，再做集合运算。** 每个叶子先在物理副本上选位置，再投影到指定 identity。`chain` / `segment` 在各自的共享 identity 空间做集合运算，`complex` 保持各物理副本独立；运算结束后才将结果展开到物理副本。 | — |
| 结构选区与分数样本 | 未启用 sample 时，旧结构选区裁剪共享已核验轴的多个分数样本；PAE/PDE 两轴同区域。启用 sample 时，每样本重新选区、按各自轴裁剪，PAE/PDE 可选不同左右区域。 | 现有入口采用上述行为。跨请求冻结参考的约定见下节。 |
| 配体原子 | 只接受显式一一对应。缺失或有歧义的必需原子使该测量失败。 | — |
| CDR 协议与旧入口 | 当前 `scheme` 选择相应 CDR 定义；旧 `long_*` 和独立膜孔别名仍可读。`membrane()` 管膜，`surface()` 只管溶剂暴露，`pore_bottleneck()` 独立保留。 | 是否把编号 scheme 和 CDR 边界定义拆开配置；是否迁移旧别名。 |

#### 跨请求冻结参考与原子配对（Astrolabe-izo.18）

`source: sample` 默认对各样本重新求值。跨请求冻结时，从 `astrolabe.selectors.frozen_reference` 导入 `ReferenceSample`、`freeze_reference` 和 `use_frozen_references`。对参考和每一份被测结构，调用 `ReferenceSample.bind(scores, request_id=..., assembly=..., sample=..., coordinates=..., protomers=...)`，显式给出预测请求、复合物、原 `SampleKey` 和原坐标。代表结构如需用作参考，也须指定其原 `SampleKey`。`freeze_reference(spec, reference)` 在该坐标上应用一次公开 Selector 及其 `identity`。每个目标用 `frozen.pair(target, [(reference_site, target_site), ...])` 声明物理位置的对应，再在 `with use_frozen_references(*pairs):` 内照常调用 `LossEngine.compute_loss`。

在这个调用范围内，`plddt`、`pae`、`pde`、`interchain_pae` 和 `contact_pae` 的 sample Selector 都要求覆盖每份消费的样本及每个选区。`pae` / `pde` 分别按两侧的原生轴取数。`contact_pae` 在被测坐标内计算所选位置间的 CA 或 SC 接触。读 `NativeBindings.scores_for(..., sample_evidence=True)` 可以从已签发的 typed Raw 恢复被测坐标和留存的原生指标，也可用它恢复参考坐标。调用方在恢复的原样本上重新绑定并提供原配对。仅留存标量或预计算查询的配置型 Raw 无法重新裁剪，因此此入口要求有逐样本轴和数值。

在两份合成 AB 坐标上使用 4 Å 的 A→B 界面选区。第一份选 A1，pLDDT 为 80%，第二份选 A2，pLDDT 为 100%，逐样本重选的均值为 0.90。若在第一份坐标上冻结 A1，且为两份被测样本各自明确提供 A1→A1，两份 A1 的平均值为 `(80% + 20%) / 2 = 0.50`。[两份坐标与原始 Loss 回放](../../verification/evaluator_unification/izo29-raw-requery/README.md)

每个必需位点在两侧坐标和被测指标轴上都必须有唯一对应。出现缺原子、重复对应、原坐标替换或身份错配时，拒绝整项测量。化学对称性可能使同一个参考原子有多个可选对应。调用方须明示唯一对应且在各样本上使用同一配对规则，未消歧时拒绝。通过 `pair(..., ligand_states={(reference_chain, target_chain): LigandStates(...)})` 声明配体两侧状态。质子化不同时，只有显式允许 `compare_heavy_atoms_across_states=True` 且能够核对重原子的一一对应时才可比较。配体状态与其可比性由调用方提供。配对或轴引用氢原子时拒绝测量。

配体对照使用两份合成坐标及原子 pLDDT。第一份的 O1 为 90%，第二份的 OX、OY 分别为 20%、80%。显式把 O1 对应到 OX 或 OY，等权结果分别为 0.55 和 0.85。把 OX 和 OY 指向同一 canonical ID、映射缺失的 OX、复用另一请求的映射，或把映射绑定到另一份坐标，均被拒绝。向合成酸式坐标加一个氢后，重原子轴和显式重原子映射仍得 0.55。把该氢加入原生轴则在坐标映射处拒绝。结果见 `Astrolabe-izo.18`。

`complex=` 只限制叶子的取位来源。若 X 只在 `AB` 选中 `A2`，Y 只在 `AC` 选中同一设计链的 `A2`，`X & Y` 在 `chain` 下选中两份 A2，在 `complex` 下为空；`X | Y` 在两种 identity 下都选中两份 A2，并集不能单独区分运算顺序。共享 identity 不是先在各结构中运算再汇总，也不新增这种计算选项。见 [TLA+ 有限模型、错误顺序反例和公开 `select()` 对照](../../verification/selector/README.md)。

后端替代不只换依赖名：比较同一输入上的实际位点、科学定义、首轮和跨轮耗时。候选工具和 f102 基准见 [Rosetta 替代比较](../thirdparty_tool_replace_rosetta.md)。安装计划、环境诊断和运行启动复用实际启用的 Selector 后端解析；依赖来源和预检边界见[后端安装交接](../architecture_convergence.md#selector-environment-handoff)。

## f102 CPU 验收

- 公共 `astrolabe run`：用仓库现有 Sequence/MCMC CPU YAML、seed 17、每步 1 次编辑预算；有效表达式为 `positions("2-3", protomer="A") and not positions(3)`。实际 MCMC 只提案 A2:C→G；随后按原权重拒绝，流程成功。相同配置将 identity 改成 `complex`，在启动校验被拒绝。
- 公共 LossEngine：AB、AC 分别给定一列人工 pLDDT，故意颠倒 AB 的 A1/A2 轴顺序。complex、chain、segment 下 AB/AC 的平均值依次为 `0.1/0.7`、`0.5/0.5`、`0.6/0.5`；第三种多出的值来自 AB 的 B 链对共享 segment 的引用。核对了 `_for=AB` 仍纳入 AC 的选区以组成链并集、轴能随原生回执恢复、缺轴结果不能继承上一生产者的轴。该检查不是模型准确性验证。
- [1BRS](https://www.rcsb.org/structure/1BRS) A/D：4 Å 重原子接触选中 16 / 14 个残基，和同坐标的穷举距离结果一致。ΔSASA >10 Å² 也选中 30 个，但两套选区仅重合 27 个，不能视为同一指标。单次 f102 CPU 进程中首次接触调用含依赖加载约 367 ms；同一坐标请求复用缓存的 12 次中位数 1.14 ms（不含首次文件读取）。没有和 Rosetta 做速度比较。
- 同一对 1BRS 链，TMol 0.2.0 对 A 链取未加权跨链贡献 >0.1：`fa_ljrep` 选 12 个，`fa_elec` 选 4 个。每个项从 A、D 两侧分别求和的差均低于 2×10⁻⁶。首次读取并准备 TMol pose 约 18 s，复用同 pose 换分项约 24 ms，重复同已缓存项约 1.5 ms；每种只计一次，不是批量吞吐。
- 真实 ANARCII 2.0.8 对仓库 `vhh__boltzgen_7eow` 一条序列：IMGT 37 个选中位点、Chothia 32 个、Kabat 41 个（`/tmp/astrolabe-selector-context.Hk7TXD/cdr-schemes.log`）。协议结果不能混用。合成配体对照调换原子顺序和名字：无显式映射只选 `AB.O1`，提供映射后同时选中 `AC.OX`。
- 证据目录：`/tmp/astrolabe-selector-acceptance.5yTG02`。未进行 AF2/AF3 原生推理、真实膜孔回放或生产部署。
- `membrane()` 改名验收（基线 `c33d543`）：从 1BRS A 链生成两条各 108 残基的 C2 几何对照，`membrane()`、显式 `membrane(region="outer")` 和旧 `membrane_outer_surface()` 选中同样的 58 个物理位置。CLI 预演接受新语法并拒绝 `surface(region="membrane_outer")`；孔壁选项通过预检，未执行 HOLE 扫描。证据：`/tmp/astrolabe-membrane-entry.Z8xunZ`。

### f102 原生 HOLE 膜孔回放（`86c4f76`）

在项目已登记的光控通道预测坐标 `R13SB__e1_112__152_9_9_mpnn` 上，公开 `select()` 的孔壁和瓶颈入口均能从无缓存目录执行 HOLE。只回放 selector 叶子：不执行配体接触扣除、Mutator、结构预测或膜外选择；不把坐标回放当作实验孔径验证。

- **原输入与配置**：取 `/xcfhome/tlwang/light_gated_channel/13_hallucinaction/input_0515/02_medium_strict/R13SB__e1_112__152_9_9_mpnn/` 下的同名 PDB 和 `x04_y03_spheres.pdb`；同一 PDB 作为参考与待测结构。PDB 有一套坐标，A 链的 234 个序列位置与作者编号 1–234 逐一对应，B 链的 R13 配体 20 个原子仍参与 HOLE 扫描；对齐产物的 1,867 个原子标签与坐标均与原结构一致（PDB 精度）。按 `20260620-pocketfixed-poreselector/raw/00_configs/config_audit.tsv` 的已记录参数，以 A 链对齐，`identity: chain`，孔壁 `surface_gap_max=1.5`，瓶颈 `scan_kind='best_channel', top_n=9999, target_min_radius=1.2, sidechain_only=True`；完整表达式见回执。按同任务的 `raw/02_smoke/tasks_smoke.txt` 使用 `/xcfhome/tlwang/hole2/exe/hole`（2.2.005）与 `/xcfhome/tlwang/hole2/rad/simple.rad`；没有用 f102 默认 PATH 的 2.3.1 替代。
- **实际选区**：在同一份生成的 scan 上，`membrane(region="pore")` 与旧 `hole_surface()` 两次回放均逐位相同，每次选中 A 链 59/234 位；不同回放的 59 位不是同一集合。第一次在同一 scan 上 `pore_bottleneck()` 选 13 位：A42、45、49、52、111、114、118、121、152、160、202、205、207；它自己从空目录起扫则选 10 位（不含 A202、205、207）。第一次的孔壁、瓶颈冷跑各 9/9 条 scan 有 profile，胜出分别为 `x04_y03__dx+1_dy+0`（有效长度 48.25 Å、最小半径 0.46826 Å）和 `x04_y03__dx+0_dy+0`（47.125 Å、0.98488 Å）。同偏移的原生输入卡一致，但 HOLE 的种子由程序决定，冷跑观测到半径和入选 scan 改变；alias 等价只在同一 scan 上比较，不把新扫描与历史参考球或另一次冷跑视为同一观测。
- **失败行为**：保留真实 summary 和对齐结构，但不提供所选 spheres 文件时，两入口均报 `FileNotFoundError`；用空半径文件使真实 HOLE 不产 profile，孔壁入口报 `ValueError: No HOLE profile rows found` 且没有写 summary。无坐标、孔壁用 `complex`、瓶颈用 `segment` 均报错；没有覆盖这些 identity 下的选区。

证据目录 `/tmp/astrolabe-selector-membrane-hole.FnbiZI`：`provenance.txt` 记录原任务配置和二进制来源，`selection.json` / `selection-02.json` 记录完整位点、所选 scan 和拒绝原因；对应 `replay-01/` / `replay-02/` 内保留四组 `scan_summary.tsv`、原生 HOLE 日志与 spheres 文件。f102 上从检出的仓库根目录复跑（只写新临时目录）：

```bash
evidence=/tmp/astrolabe-selector-membrane-hole.FnbiZI
replay=$(mktemp -d /tmp/astrolabe-membrane-replay.XXXXXX)
bash "$evidence/replay.sh" "$replay/native" > "$replay/selection.json"
```

<a id="hole-selector-scan-binding"></a>
### 膜孔扫描只跟随当前坐标，不跟随 step 中上一次扫描

选择器使用当前 `SelectionContext` 首次读取时绑定的待测坐标内容和来源路径。新 context 首次读取缺失路径时报错。旧 evaluation 入口无指定文件时可以导出当前 Pose，`source: sample` 只读取样本坐标。每次取位核对已对齐 PDB 的物理链 ID 和聚合物残基数，按该链的序列位置生成掩码，不按 PDB 链出现顺序或 protomer 名猜物理副本。公开 `select()` 默认让集合运算按 `complex`、`chain` 或 `segment` 的通用规则处理这些掩码；显式旧选项 `merge="all"` 仍只允许 `chain`（先对同复合物的同 protomer 副本取并，再跨复合物取交）。

每个绑定发布到 `raw_model_results/channel_hole/step_<NNN>_<complex>/selector-scans/<binding-id>/`。`scan-binding.json` 记录以下证据：

- **待测坐标**：解析后的源路径和文件内容标识；Pose 使用本次导出 PDB 的内容标识。
- **参考**：参考结构和参考 spheres 分别记录源路径和内容标识；它们不能充当待测坐标。保留参考 spheres 文件名，因为 HOLE scan ID 由该名产生。
- **有效设置**：参考系、对齐链、网格偏移、终止半径、有效半径截断、选取最佳通道的路径长度门槛，以及实际 HOLE 可执行文件和半径表的路径及内容标识。随机种子继续用原生 HOLE 默认设置；不指定新种子。
- **发布的扫描产物（v2）**：对齐 PDB、扫描摘要，以及摘要内每条扫描的 spheres 文件。回执记录相对路径和内容标识。

扫描使用绑定时保存的坐标、参考与半径表副本，在独立目录运行；完成后才发布绑定和产物。孔壁、瓶颈、别名或不同 `top_n` 读取同一个有效绑定时共享 scan。结构被换成另一文件、同路径内容被替换、参考或有效设置变化时另扫。原有 step/复合物根目录的 `scan_summary.tsv`、aligned PDB、spheres 和原生日志不被选区读取、迁移、覆盖或删除；仍可从原有历史报表入口读取。由于同 step/复合物下可以有多份 selector scan，历史报表不会把新目录中任意一份赋给整个 step/复合物。

读取 v2 扫描时逐项核对其输入和发布产物。文件缺失、为空、内容变化或回执残缺均报告实际路径并拒绝使用，保留现场。v1 扫描继续按原绑定验证输入并复用原产物。v1 回执只有输入证据，没有可用于核对输出的内容标识。

Astrolabe-izo.64 用 f102 的真实 HOLE 和合成 204 位点结构复验。只平移已发布的对齐 PDB，基线复用同一绑定并从 204 位点变为 0。v2 分别拒绝被替换的对齐 PDB、扫描摘要和选中 spheres 文件。恢复原文件、维持工具禁执行后，仍返回完整的 204 位点。原 v1 缓存也通过禁执行回放。回执见 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-hole-artifact-integrity.7NfzwXpt/`。

Astrolabe-izo.65 起，在同路径替换输入坐标并禁执行后，原 context 仍读取先前绑定的 204 位点，新 context 会尝试冷扫并报告执行权限。先用 HOLE 读取坐标，再改符号链接指向的坐标，使 B-factor 超阈位点从 0 增至 1。原 context 的 B-factor 选区仍为 0，且链接移除后仍能用原坐标取得 204 位点。无 Gemmi 的 Bio 环境和旧 Pose 导出也通过真实 HOLE 控制。1BRS 的原生接触、SASA 和 TMol 回放保持原结果。证据见 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-hole-context-snapshot.kjQrmfTf/`。

Astrolabe-izo.62 确定扫描归档只支持在本地核对原绑定后复用。核对需要读取原工具文件和半径表，并确认坐标、参考及有效设置与回执一致。单独携带扫描产物或发布者声明不足以复用。工具不可读时保留原归档并报告实际路径。缓存未命中需要冷扫时，HOLE 文件还须可执行。Selector 的 `hole_executable` 和 `hole_radius_file` 优先，随后使用站点 YAML 的 `hole_path` 和 `hole_radius_file`，最后分别查 `PATH` 和 `GH_HOLE_RADIUS_FILE`。公开依赖提示和检查时点见[环境准备](../architecture_convergence.md#selector-environment-handoff)。

f102 的公开 `select()` 用原生 HOLE 2.2.005 发布一份绑定，选中全部 204 个合成位点。移除工具文件执行权限后，仍从同一绑定返回相同位点。移走文件时，同一坐标请求报告无法验证该工具的原路径。恢复可读文件即可再次复用。更换待测坐标在每次复用对照中都触发冷扫，并因工具不可执行而退出。证据 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo62-hole-local.a1xQivxc/`。

**f102 CPU 对照（基线 `aa91b35`）：** 用前节同一登记结构和 HOLE 2.2.005，保持原半径表、对齐和默认种子；原生日志显示种子设置为 0（由程序决定）。公开 `select()` 的基线冷跑产出 9 条 profile，但同 step/AB 再给平移 B 链配体 10 Å 的结构或不存在的路径，两种调用均原样返回首次位点（孔壁 58、瓶颈 9）。修复后：

- 原坐标上孔壁、旧别名、瓶颈、`top_n` 对照和旧 `construct_position_selector()` 读取同一份 9 条 profile 的绑定；这次孔壁选中 A 链 59/234 位，瓶颈选中 10/234 位。其他结构路径及同路径替换分别另扫；后者保留原 151,713 字节大小和 mtime。对齐产物中 B 链 20 个配体原子的 +10 Å 平移与输入一致。两入口拒绝不存在的路径及未提供的样本坐标。
- 分别换参考结构、参考 spheres、指定半径表的内容或把门槛在对照请求中从默认 40 改为 41 Å，均发布新绑定。空半径表由原生 HOLE 返回无 profile，未发布绑定。复制到验证目录的 38 个 legacy 文件逐文件保持不变；原历史报表仍只读根目录那份旧 summary。
- 将同序列 C 链移到距原位置 150 Å，PDB 链按 B/C/A 写出。在同一份三链 scan 上，`complex` 的孔壁和瓶颈只选 A 链 57/234 和 9/234 位，C 链均为空；声明 A、C 为同一 protomer 后，`chain` 将对应位置扩到 C；改为不同 protomer 但声明共享 Segment 后，只有 `segment` 扩到 C。这个对照可以区分真实物理链掩码与预先合并的 protomer 掩码。

完整位点、`scan-binding.json`、原生日志及公开入口回放见 `/tmp/astrolabe-hole-scan-provenance.8PtzWzbw/` 的 `baseline.log`、`candidate-final.log`、`replay.sh` 和相应产物目录。它们验证的是坐标绑定和 identity，不把独立 HOLE 扫描的掩码逐位比较，不验证新结构预测或膜孔实验。

<a id="membrane-outer-occurrences"></a>
### 膜外表面：先按物理链测径向位置，再投影 identity

`membrane()` 与 `membrane(region="outer")` 默认对物理链分别记录入选位置，再按 `complex`、`chain` 或 `segment` 做集合运算。新旧入口共用同一套几何：用已有的 Cₙ Cα 拟合轴，在膜厚范围内分轴向区间，取每区最大径向距离减去表面深度作下限。默认仍为膜厚 30 Å、表面深度 5 Å、区间宽 4 Å，径向原子为 Cα。旧 `membrane_outer_surface()` 和显式 `membrane(merge="any" / "all")` 保持原来的 chain-only 聚合。

默认语义入口要求已声明的 Astrolabe 环状蛋白复合物（例如 `AA` 表示物理链 A、B 都属于设计链 A），以及一套与声明相符的坐标。可以由 evaluation 构建 context，也可以显式声明相同的物理链到 protomer 的映射。算法按坐标链出现顺序拟合过渡，因此要求实际物理标签与声明顺序一致；不按文件名推断成员，不重排坐标。每条链必须包含可对应到声明序列的标准氨基酸和 Cα，复合物至少两条蛋白链；同长度但序列不同、遗漏 Cα、成员或顺序不符都拒绝。仅用 `from_structures()` 推断链不声明环状成员。evaluation 可导出已有的 Pose；sample 不从 evaluation Pose 补坐标。

Astrolabe-izo.71 在 f102 用 1BRS A 链构造两条各 108 位的 C2，分别以 PDB 和 mmCIF 验证。B-factor 先读取坐标后，原路径替换并删除，`membrane()` 在原 context 保留 A27/B27 位的完整掩码。新 context 读替换坐标后选 A21/B23 位。公开旧 merge 保持各自的原掩码，原评价的 Pose 路径映射保留。膜外表面先读取时，随后 B-factor 仍读同一份坐标。已复查无 Gemmi 的 Bio 路径、216 残基的原生 Rosetta Pose 回退、以及 `.cif.gz` 按后端原路径读取的兼容行为。回执参见 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-membrane-input-binding.JA5kyu8D/`。

**f102 CPU 回放（基线 `5aefae7`）：** 固定原登记的 1BRS A 链 C2 PDB，两条链各 108 位。旧链模式在默认几何下选 58 个物理位置、在膜厚 20 Å / 深度 3 Å / 区间宽 5 Å / 径向原子 N 下选 34 个；新入口在两种设置上都逐位置相同。把同一 PDB 的 B 链四个位点沿径向移动，保持成员和序列不变。在这份非对称 C2 对照上：

- `complex` 在 A、B 各选 34 位，但 A 独有 29、35、52，B 独有 27、44、61。两份链声明为同一 protomer 时，`chain` 各选并集 37 位；声明为不同 protomer 时，`chain` 保持不合并，只在声明共享 Segment 后由 `segment` 各选 37 位。用 `membrane() & positions(29, chain='B')` 复核：`complex` 为空，重复 protomer 的 `chain` 同时选两条链的第 29 位。
- 两个复合物上的旧 `merge="any"` 和 `merge="all"` 分别产生不同结果，新旧调用各自逐位置一致。也验证了同长度错序列、缺 Cα、交换链顺序或缺样本坐标会报错。回放未导入 PyRosetta，未运行预测或生产。

完整证据、原位点、派生对照和回放脚本在 `/tmp/astrolabe-membrane-outer-occurrences.NNTcPgT1/`。f102 从修改后的 checkout 根目录复跑：

```bash
evidence=/tmp/astrolabe-membrane-outer-occurrences.NNTcPgT1
replay=$(mktemp -d /tmp/astrolabe-membrane-outer-replay.XXXXXX)
mkdir "$replay/baseline-source"
git archive 5aefae7 astrolabe | tar -x -C "$replay/baseline-source"
(cd "$replay/baseline-source" && bash "$evidence/replay.sh" baseline "$replay") > "$replay/baseline.log"
bash "$evidence/replay.sh" candidate "$replay" > "$replay/candidate.log"
```

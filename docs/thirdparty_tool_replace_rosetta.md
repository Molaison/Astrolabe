# Selector 与 Loss 的非 Rosetta 后端比较

**目标是让 Selector 能用经过验收的非 Rosetta 后端直接计算位置，并让历史配置能显式保留原 Rosetta 定义。** 下表汇总候选，不是待安装清单，也不承诺不同算法的阈值或选区等价。已合入的选项、运行限制和实测见 [Selector](development/09_selector.md)。

| 用途 | Astrolabe 当前做法 | 备选与比较对象 |
| --- | --- | --- |
| `interface`、`surface` | Gemmi 读坐标，SciPy 计算重原子近邻，Biotite 计算 SASA。几何接触和 ΔSASA 是不同选区。 | 比较 FreeSASA、Arpeggia、protein-interface；需要接触面积时可比较 Voronota-LT。分别记录距离、面积、相对暴露及判定阈值，不混用 Rosetta LayerSelector 的历史阈值。 |
| CDR | ANARCII 为默认可选依赖，可选 AbNumber；支持范围按协议记录。 | ANARCI、IMGT DomainGapAlign、SAbR 是备选。分别核对编号与边界规则、插入码、VH/VL/VHH、多结构域和不同输入类型能否映回序列位置；只凭同名协议不判定结果等价。 |
| `interface_energy` | TMol 的标准蛋白跨链 residue-pair term 可独立提取。 | FoldX 是备选；它的链组分项不能冒充逐位点跨链能量。若后端不能按目标粒度返回分项，就不宣布该能力可用。记录单位、加权、条件和是否重打包。 |
| `buried_unsat` | 现有 Rosetta 路径，配体兼容项返回配体周围残基，不是配体原子埋藏状态。 | 比较原子 SASA 加氢键判据的方案；SASA 可比较 FreeSASA/Biotite，氢键可比较 HBPLUS 或 Reduce/Probe 路线。分别核对聚合物及配体的 donor/acceptor、链内和跨链满足、局部埋藏、缺原子和质子化；不把元素距离当作已验证的氢键。 |
| `sap`、空腔邻居 | 旧路径未迁移。 | 可比较 Arpeggia 的 SAP 路线、pyKVFinder 等空腔路线；先对齐算的是暴露疏水性、空腔邻居还是 packing，再比较输出。 |

## 比较与验收

1. **记录实际位点。** 给同一份坐标和明确的链/原子 mapping，保留位置 ID、连续量、参数、单位和选中的掩码。对历史 Rosetta 和替代后端，只有方法与判据确实相同才要求等价；定义变化单独记录。
2. **区分首轮成本、同一输入缓存与跨轮运行。** 固定结构组和机器配置，分别记录读取坐标、准备拓扑/编号、实际计算及投影耗时；包含改变构象或序列但不改变模型大小的对照，验证缓存该失效时失效。不能把请求内缓存的单次时间当作整个搜索的吞吐。“越快越好”是方向，当前没有给出跨后端的数值门槛。
3. **核对两条入口。** 运行时只调用实际选中的后端；安装计划也要列同一个后端及它的可用来源。没有条件匹配或安装证据的候选保留为备选，不自动装上或默默回退。见[后端安装交接](architecture_convergence.md#selector-environment-handoff)。

## 2026-12-10｜指标层 CPU 资格与未替代项

**能逐项替换的是有明确原子和位点定义的坐标测量，不是全部 Rosetta 能量。** 对标准蛋白，可用 `protein_ca_centroid_distance` 代替整链 `com_distance`；对普通连续蛋白链，可用 `bfactor(lo, hi, sequence_flank=1)` 复现本轮历史 B-factor 掩码。两项都不需要 Pose。原 Loss、显式 Rosetta Selector、老模板均保留。不要机械地把配体、混合组分、显式局部 ROI 或历史物理阈值改成这两种写法。

**盘点范围。** 从实际 `LossEngine.registry`、`SelectorRegistry`、`PerResidueScoreRegistry` 枚举了 202 个 Loss、32 个 Selector 和 22 个逐残基 Score 名称（含别名）；42 个 Loss 在原 Pose/条件依赖表中。[完整逐名记录](../verification/selector/qualified_metrics/05_registry_presets.jsonl)给出实现位置，不是 256 项实跑。对仓库 `config/*.yaml` 任务和 `config/paper/*.yaml` 用 `load_composed_config` → `task_requirements(inspect_installation=False)`：126 份中 66 份规划需要 PyRosetta、52 份规划不需要、8 份缺 overlay/引用或配置表达式未通过，均保留原因。排除环境、安装、测试、profiling、容器 smoke 和需附加的 overlay 文件。规划只表示选中/条件可达，不是有作业已执行，也不含仓库外生产 overlay。

- `base.yaml` 与 `release_protein.yaml` 的指标规划不要求 PyRosetta；`interface.yaml` 明确选择 BUNS、界面 Holes、SC；`benchmark_cid_generate_v1` 选择 all-Ala 埋藏、配体质心、Holes 差值，不能改为标准蛋白质心。`paper/protein_binder_sap.yaml` 同时选 SC 和 SAP。
- `benchmark_binder_omni_optimize_refine` 没有有效参考列表时不能运行；它的阶段即使补齐参考，还通过 Mutator 选区、后处理和表达式间接引用 SAP、cavity、BUNS、InterfaceAnalyzer 等。`benchmark_ligand_omni_optimize_refine` 的 ligand_unsat 选区、配体氢键、ΔSASA、局部 Holes 与 DSSP 是不同调用。不能从 YAML 存在、`enable_pyrosetta` 的值或某一次 dry-run 推断所有分支实跑。

| 消费家族与真实 owner | 状态、替代边界与证据 |
|---|---|
| `selectors/leaves.py`：positions/sequence/segment/hotspot、ligand_atoms、interface、ligand_contact、bfactor | 序列/标签、Gemmi、SciPy；不需 Pose。1AAR 上两种 CA 接触定义在 8 Å 的 32 个位点逐个相同。重原子/侧链距离不保证等于 Rosetta 补原子后的距离。bfactor 细节见下表。 |
| solvent surface / buried_sasa；膜外/孔壁/瓶颈 | Biotite 孤立链 SASA 与 Rosetta LayerSelector 不等价。界面 ΔSASA 两种实现本例阈值掩码相同，不证明面积、半径、probe 或多链定义相同。膜外几何及 HOLE 已有独立文件入口，不能替代 Holes packing；本轮未实跑 HOLE。 |
| CDR、interface_energy、rosetta_interface_energy、hipae_interface、pair_score | ANARCII/AbNumber 编号协议、TMol 指定项已有独立选择；本轮未重测，既有证据见下节。TMol 未加权跨链项 ≠ ref2015 重打包 ΔG。后三个消费已发布证据/数组，读回不等于产生了 Rosetta 能量；FoldX 未接入。 |
| `sse`、long_helix_core / long_loop / long_loop_terminal、legacy_* | 显式历史选区仍可走 Pose。Rosetta DSSP 的 H 在整份 1AAR 上选 33 个位置；不是切出链 A 后跑 mkdssp 的同一输入。保留旧 CDR、界面、surface、B-factor、ligand_contact 适配器，不通过统改别名迁移历史条件。 |
| surface_high_sap、buried_unsat / legacy_buried_unsat、ligand_unsat、cavity_neighbor | 原生 SAP 本例选 15/152；SAP 失败或没有有限的表面位点值不再以氨基酸疏水性或零补齐。显式/默认 `method='filter'` 失败不改算埋藏极性代理；六残基实跑返回空集。原生后端未声明的 buried_unsat 拒绝。历史显式 auto/代理策略仍有不同定义；cavity 的 Holes、PackStat 和配体未满足极性原子的邻居也不是同一个可迁移量。本轮未触发原生 SAP/BUNS 外部程序失败分支。 |
| 整链几何、Ligand occupancy / aligned distance、回转半径、RMSD | 新 Loss 读 Gemmi 单模型的完整声明链集，每残基一个无替代构象的标准蛋白 Cα，以两个组的**残基数**加权取中心，单位 Å，不做质量加权、不补原子。新 Loss 不接受水/配体/缺 Cα，也不接受 left/right 局部选区。Pose 的非 Cα 残基则取所有 Pose 原子的中心。已有单链 CA Rg、几何占据、Bio.PDB/Kabsch/USalign 可读文件；全原子 Rg、BindCraft 的重原子 RMSD/对齐与文件 CA RMSD 不等价。[原生 RMSD 定义](https://github.com/RosettaCommons/rosetta/blob/main/source/src/core/simple_metrics/metrics/RMSDMetric.hh)。 |
| `interaction.py`、`interface_holes.py`、BindCraft、RFD4 feedback | SC/CMS 与其归一化、hotspot/chain/ligand SASA 与 all-Ala 变换、界面氢键/BUNS/Holes、IAM 的 dG/dSASA/能量、物理组合分、SAP、局部配对 EnergyGraph 与极性满足均保留原后端。Biotite 的面积或 TMol 的单项不能直接替代。BindCraft 接触组成/nres、DSSP、target CA RMSD 另有坐标入口，不应因为同文件而强加 IAM。此次未配对这些能量或重打包。 |
| pH 网络、端点、晶体场景 | pH 质子化/重打包、氢键深度、rotamer、电静力差、网络与释放分项有方法特定前处理。`ph_binding_endpoint` 按 metric 分到 Rosetta/fa_elec、Proton 或 Wyman；不能因为注册名在依赖表里就说每个分支都算 ref2015。`rosetta_crystal_metric` 只读上游晶体 evaluator 的原生证据。未替换/未实跑。 |
| `evaluators/per_residue_scores.py` → Mutator/搜索 | 现成 pLDDT/existing 不新算 Pose；注册的 SASA/侧链/埋藏差、SAP、BUNS、Holes、PackStat、HB 数、短程能量、未满足极性数读取 Pose。不能把独立 Selector 的布尔掩码作为这些连续分项。未给未运行的原生 Score 发分。 |
| 结构 I/O、预处理及搜索（运行时 owner 的交接项） | `ComplexPoses.construct_complex_poses` 读文件、可加载 params/显式 mmCIF fallback；需要 Pose 的旧 Selector 从当前绑定快照构建。Rosetta minimize/repack、晶体 evaluator、配置 refinement 的初始/派生 Pose、MotifBreaker 的 `_proto_secstruct_map`、MembraneMPNN 直接调用 `protein_chain_surface(...,use_sc_neighbors=True)`、Proton 的条件网络/保护位点均须按所选路径判断。此包不改 Pose 存放、默认配置、预检或安装。规划 owner 需将新质心的依赖标为 Gemmi，而非 PyRosetta；另应核对 `DALPHABALL_LOSSES` 对 BindCraft 非 BUNS 字段与实际 `_bindcraft_interface_scores(field=...)` 是否相符。 |

### 同一份 1AAR 的完整位置集合比较

[牛二聚泛素 1AAR](https://www.rcsb.org/structure/1AAR)，两条链各 76 残基；只保留原 ATOM 记录。不是优化靶标。下列“差异”是两个 mask 的对称差大小，完整位置在[CPU 回执](../verification/selector/qualified_metrics/04_receipts.jsonl)。

| 定义 | 坐标后端位点 | Rosetta 位点 | 差异 |
|---|---:|---:|---:|
| CA 界面 ≤8 Å | 32 | 32 | 0 |
| B-factor [10,25]，既有默认不扩张 | 119 | 141 | 22 |
| B-factor [10,25]，显式 `sequence_flank=1` | 141 | 141 | 0 |
| B-factor [17,18]，同一扩张 | 9 | 9 | 0 |
| 孤立链 SASA ≥20 Å² vs LayerSelector | 116 | 152 | 36 |
| 配对埋藏 SASA >10 Å² | 31 | 31 | 0 |

`bfactor` 的 `sequence_flank` 属于**选区定义**：整数 0 或 1，每侧增加的链内序列位置数，先按物理链扩张、再投影 identity。省略时 native 为 0；显式 Rosetta 固定为 1，要求 0 则预检失败。依据是[原生 BFactorSelector 构造和 apply](https://github.com/RosettaCommons/rosetta/blob/main/source/src/core/select/residue_selector/BFactorSelector.cc)：它读取 Pose 原子索引 2，并扩张连续命中区间。此处验证普通标准蛋白 Cα；没有验证链断点、核酸/异构体的原子索引或所有阈值边界，不自动改老表达式。

### DSSP：有效的原生分数与方法失败分开

在 1AAR 链 A，显式 Biotite 的 **DsspApp 调用 mkdssp 4.5.7** 得到 H 分数 15/76；PATH 仅发现同一个真实二进制时，旧 `-i/-o` 参数失败，主线却用 Biotite **几何估计**交付了 10/76。候选在该错误下仍调用同一二进制的 adapter，得到 15/76；不再将几何估计记为 DSSP。对 CA-only 样例没有原生 assignment，保留失败。`min_dssp_fractions` 对本结构另遇到 DSSP 的 P 类型，主线 KeyError，候选明确拒绝：其历史三类表没有 P。**若要支持此 Loss，请决定 P 计入 helix 还是 other**；改变此归类会改变比例和 gate，未自行决定。[DSSP 4 的 polyproline 定义](https://github.com/PDB-REDO/dssp)。

### CPU 配对：从坐标入口到 Loss 和位点结果，不是完整搜索吞吐

对照为归档的原始主线 `463d8cfe`；CPU 单进程固定 f102 Xeon Silver 4210R 的逻辑核 5、线程 1。用同一 a13 SIF、Python 3.11.14、float64 距离、seed 17、结构缓存 64、同一空进程缓存、未清 OS 页缓存。无模型/权重/物理 GPU，无 Uplift 推理或生产。固定请求为链 B 沿 x 平移 0、+6、+24、−6 Å 的四份输入文件，仅作几何扰动，不推断生物学可行性。每个请求都重新创建 Scores、读取坐标、经 LossEngine 计算整链质心距，并经 select 求 8 Å CA 界面。对照构建本请求所需 Pose；候选不构建 Pose。没有复用不同请求的 Pose，不能外推给已经为其他物理指标持有 Pose 的任务。

| 指标 | 原始主线 | 候选 |
|---|---:|---:|
| AB/BA 独立进程中首次取得两种结果，秒（含 Python 模块导入，不含容器启动） | 13.042 / 12.765 | 3.560 / 3.492 |
| 两次进程中随后 6 个请求合计有效请求/s | 9.08 | 67.10 |
| 启停容器和 Python 在内，整份 4 请求列表，秒 | 15.42 / 15.09 | 4.24 / 4.27 |
| 有效请求/s，含冷启动与退出 | 0.262 | 0.940 |

**3.59× 是这四项 CPU 请求的进程端到端吞吐比，不是搜索/GPU 加速。** 两臂各 8/8 成功，失败、未知和排除各 0；4 种坐标，不是 8 个独立分子。质心距依次为 21.996362、21.753111、29.551168、23.800883 Å；两对未舍入的最大绝对差 0，逐位 mask 差 0。新旧采用同样的原子/链/距离规则，没有把另一种能量分数算作等价工作。首次诊断时旧回放配方调用已删除的 `global_config.init_const`，进程退出 1，四个请求均未发出；修复回放 owner 后，初对进程 15.18 / 10.17 s。发现 Loss 仅为识别已有 bool Tensor 就导入 Torch 后改为查询已加载模块；真实标量/非标量 Torch gate 仍分别接受/拒绝，随后才作上表 AB/BA。初对、适配失败均在回执中，不作额外独立样本。

### 复核入口及 Gate

工作树内 `.qualified/` 是 f102 原始 stdout/status、镜像启动命令和输入；持久记录为[逐请求回执](../verification/selector/qualified_metrics/04_receipts.jsonl)和[注册/预设清单](../verification/selector/qualified_metrics/05_registry_presets.jsonl)。三项独立入口为 [配对测量](../verification/selector/qualified_metrics/01_pair.py)、[后端边界](../verification/selector/qualified_metrics/02_boundaries.py)、[配置盘点](../verification/selector/qualified_metrics/03_inventory.py)。Python 运行环境取同一 `/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif` 的 `/alphafold3_venv/bin/python`，PyRosetta 2026.03/5e498f14，Torch 2.7.1+cu126；关闭可见 GPU。基线用 `git archive 463d8cfe astrolabe config scripts/astrolabe resources run.py` 解包。容器内命令如下；R 指候选源码树，BASE 指归档根，Q 为独立可写目录，PY 为该容器 Python：

```bash
rtk proxy mkdir -p "$Q/inputs" "$Q/tmp"
rtk proxy curl -fsSL https://files.rcsb.org/download/1AAR.pdb -o "$Q/inputs/1AAR.pdb"
rtk proxy env TMPDIR="$Q/tmp" "$PY" -B "$R/verification/selector/qualified_metrics/01_pair.py" prepare "$Q/inputs" "$Q/inputs/1AAR.pdb"
# 两臂共用环境，唯 PYTHONPATH 的源码根和等价域内的距离实现不同
export TMPDIR="$Q/tmp" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=17
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ASTROLABE_STRUCTURE_CACHE_SIZE=64 ASTROLABE_LOSS_WORKERS=1
export DEPS=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
rtk proxy env PYTHONPATH="$BASE:$DEPS" taskset -c 5 "$PY" -B "$R/verification/selector/qualified_metrics/01_pair.py" baseline "$Q" "$Q"/inputs/{0,1,2,3}.pdb
rtk proxy env PYTHONPATH="$R:$DEPS" taskset -c 5 "$PY" -B "$R/verification/selector/qualified_metrics/01_pair.py" candidate "$Q" "$Q"/inputs/{0,1,2,3}.pdb
# 反序执行 candidate 再 baseline；原测量从宿主 /usr/bin/time 包住整个 apptainer exec。
rtk proxy env PYTHONPATH="$R:$DEPS" taskset -c 5 "$PY" -B "$R/verification/selector/qualified_metrics/02_boundaries.py" "$Q/inputs" "$R/examples/input/repeat_design_A.pdb"
rtk proxy env PYTHONPATH="$R:$DEPS" "$PY" -B "$R/verification/selector/qualified_metrics/03_inventory.py" "$R/config"
```

| Gate ID / 状态 | 实际入口与边界（证据同上） |
|---|---|
| B1/B2/B3/B5/F1/F3/F4/G1/G2 PASS | 本地 main 与指定树起点一致；`git worktree list`、Rosetta 分支/Beads、注册表/预设与消费方盘点。复用原 LossRegistry、Gemmi 结构缓存、Selector backend resolver、LossEngine、DsspApp，没有另建搜索/缓存/任务系统或修改生产模板。 |
| B4/C6/D2/D7 PASS（指标边界） | 仓库外工作目录，`astrolabe run -t container_smoke --print-config --dry-run --overlay ... -- seed=17` 明示两项实际配置；同命令要求 Rosetta flank 0 时在 startup 退出 2，没加载模型。`02_boundaries.py` 对原始含水 1AAR、CA-only、未指定 BUNS provider 保留错误；合法输入从实际组件入口算分。无新可选 skip 类别。 |
| C5/E1/E2/E3/E5/E6/E8/E9/F5/G3/G4 PASS（CPU 组件） | `01_pair.py` 固定整份请求的配对数据，不以单函数计时或退出码代替实际输出。反序、条件失败、初始失败、全位置与指标均保留。固定 CPU 即时执行；没有子代理或排队。工作流端到端不在本包验收范围。 |
| F2/G6 PASS | 隔离分支 `perf/qualified-rosetta-1210`，交父集成；不推送/不合主线。最后 `python3 scripts/validation/architecture_ratchet.py`（Python 3.11）退出 0，零回归。 |
| F6 BLOCKED（完整物理迁移） | 八个预设未完成依赖求解；DSSP P 的三类归约、配体补氢/质子化、重打包及 BUNS/packing/能量的替代定义或独立等价证据仍缺。此表不授权替换它们。 |
| A1–A6/C1–C4/C7/D1/D3–D6/E4/E7/G5 N/A | 未改 Evaluator/Mutator 合同、分数 scope/缓存、搜索预算、模型/调度/恢复、公共 CLI/安装或产物格式。没有结构生成、科学推理、筛选/入库或未知作业。因而无 GPU admission、Uplift 或 structset run handle；也不据此声称 GPU、生产与整条搜索已验收。 |

## Astrolabe 05｜现有后端的 f102 CPU 基准

**新建一轮选区时，TMol 即使读取同一份坐标也要重新读文件、建 pose 和算分项；ANARCII 则可跨 context 命中同序列的编号缓存。** 同一进程内，新 context 的 TMol 中位耗时约 1.07 s，远高于复用原 context 的 1.21 ms。ANARCII 新 context 复用原序列约 0.334 ms，换成同长的新序列后约 280 ms，本例主要耗在编号而非 CDR 边界投影。

### 公共入口与输入对照

基线为 `86c4f76`。主基准使用公开 Python 入口 `SelectionContext.from_sequences/from_structures` 和 `select(..., identity="complex", ligand_atoms=False)`，不经过 `run.py`。复用 [原 f102 验收](development/09_selector.md#f102-cpu-验收)的输入和后端定义，只改变下列对照输入；同一后端的表达式在所有轮次保持不变。

| 后端与表达式 | 原始输入与选区 | 仅改变输入后的选区 |
| --- | --- | --- |
| ANARCII 2.0.8：`cdr("A", scheme="imgt", backend="anarcii")` | 仓库 `vhh__boltzgen_7eow` 的 A 链，128 aa；选中 37 个 1-based 序列位置：26–33、51–58、97–117。 | A 链 V2I，仍为 128 aa，选中同一组 37 个位置。缓存计数和调用跟踪都确认重新编号；选区相同不表示命中缓存。 |
| TMol 0.2.0：`interface_energy(term="fa_ljrep", source="chain:A", partner="chain:D", min_energy=0.1, side="source", backend="tmol")` | 原始 1BRS mmCIF（A 108 aa、D 87 aa）。A 链逐残基对 D 的未加权跨链 `fa_ljrep > 0.1` 选中 12 个位置：25、35、36、54、57、58、80–83、100、101。全 A 链该分项和为 12.704138。 | 仅把作者链 D 的坐标沿 x 平移 +50 Å，保留链、残基、原子标签及数量。A/D 的 ATOM x 区间相隔至少 31.577 Å；A 链逐残基该分项均为 0，选中 0 个位置。 |

ANARCII 沿用适配器的 CPU 单线程 speed 模式。TMol 沿用 CPU、`no_optH=True`、`packer_seed=0`，不做重打包。TMol 数值和阈值使用原始分项记分单位（权重 1），不是 kcal/mol 的换算值或解离 ΔG。平移对照用于检验 TMol 确实读取了改变后的坐标，不代表搜索中常见的构象变化。

### 耗时：同一 context 的毫秒数不能当作跨轮耗时

每个后端串行启动 7 个独立 Python 进程。每个进程先对原输入调用一次，再复用原 context 调用 12 次，最后分别对同内容和改变后的输入创建新 context 并调用一次；后两项交替先后。表中是墙钟毫秒，报中位数 **[P25–P75]**（线性插值）。冷启动从 Python 入口计时到首次取得选区，含 Selector 导入、context 构建和后端首次加载，不含解释器启动及退出；其余行从本轮构建 context（如有）前到取得选区。未清理 OS 页缓存，冷启动只指进程冷。84 次复用来自 7 个进程内的重复，不是 84 个独立进程。

| 场景 | 每后端调用数 | ANARCII CDR（ms） | TMol `fa_ljrep`（ms） |
| --- | ---: | ---: | ---: |
| 新进程，原输入首轮 | 7 | 3057 [2899–3651] | 17 580 [17 140–17 980] |
| 同一 context，重复原输入 | 84 | 0.311 [0.307–0.319] | 1.21 [1.15–1.23] |
| 同一进程，新 context、原内容 | 7 | 0.334 [0.330–0.386] | 1072 [1069–1080] |
| 同一进程，新 context、改变内容 | 7 | 280 [278–283] | 1077 [1065–1078] |

首轮单计 `select` 的中位数为 ANARCII 2.77 s、TMol 17.25 s；Selector 模块导入分别约 278、275 ms。TMol 的 `from_structures` 读取整份 1BRS 并建立链表，冷首轮约 31.7 ms，新 context 约 12 ms；ANARCII 的 `from_sequences` 不读坐标，首轮约 0.021 ms。复用原 context 的计时仍包含公开调用的表达式求值、筛选及位置投影；TMol 还要从缓存分项矩阵归约 A/D 块，不是一次裸缓存查找。

**分段诊断**另开进程观测实际函数调用，不纳入上表。下列各分段取 3 个进程的中位数，内部阶段是外层调用的子区间：

- **ANARCII：** 冷进程导入 PyTorch 约 1.76 s，随后导入 ANARCII 约 39 ms。首次 `number()` 约 696 ms，其中两次模型构建和权重加载合计 34 ms，编号模型执行（含分批和后处理）约 660 ms。V2I 后，Astrolabe 复用进程内的 `Anarcii` 对象，但 ANARCII 2.0.8 的 `number()` 仍执行两次模型构建和权重加载（合计 28 ms），编号模型执行约 242 ms。原序列在原 context 或新 context 均命中 CDR 结果缓存，不调用 `number()`。
- **TMol：** 冷进程导入 PyTorch 约 1.75 s，随后导入 TMol 和加载原生读写入口约 3.34 s。首次原生读坐标并补充化学注解约 3.25 s，构建 CPU pose 约 8.00 s，构建 scorer 并计算分项矩阵约 25 ms。对同内容重建 context 后，原生读取约 588 ms、构建 pose 约 412 ms、算分项约 25 ms；坐标平移后也走这三步。仅复用原 context 时没有再次读取、建 pose 或计算分项矩阵。

**环境和适用范围。** 2026-12-01 在共享 f102（Xeon Silver 4210R，20 个逻辑 CPU）使用现有 `rfd4-proteina` Python 3.12.12、Gemmi 0.7.5、PyTorch 2.14.1+cu126 的 CPU 路径。进程固定在 CPU 5，PyTorch 实测 intra/inter-op 均为 1 线程；未占用 GPU 或排队。主基准进程起止的整机 1 分钟负载为 5.62–8.03；首对冷启动是较慢的观测（ANARCII 13.2 s、TMol 31.9 s），均保留在统计中。没有独占机器或隔离文件缓存，不能从本次记录确定慢首轮的成因。本基准不估计其他结构大小、CDR 协议、其他 TMol 分项、多样本并发或整条设计流程的吞吐，也未比较 Rosetta、FoldX 或改变后端默认值。

**复核入口。** 证据目录：`/xcf26/zpzeng/.local/state/astrolabe/selector-backend-benchmark-20261201.nhF7F7`。从 `REPLAY.md` 重跑；`primary/*.json` 保存逐进程、逐调用耗时与完整选区，`trace/*.json` 保存分段计时和 A 链连续分项值，`summary.json` 汇总；`inputs.txt`、`environment.txt` 记录输入对照和运行环境。

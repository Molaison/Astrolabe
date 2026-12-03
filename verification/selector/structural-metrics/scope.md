# 第 30 条 L3 Selector 和结构测量验收范围

固定 `e0ae2f48334ab29edcf5a76adc5f1c6e82ed938a`，隔离 `audit-30`。a13 provider 实际发现的 `LossRegistry` 为 201 个不同名称，逐项调用入口、owner、参数保存于 `registry-baseline.jsonl`，不会把名称相同视为科学等价。`legacy-yaml.tsv` 是对应 `_type` 的 190 行实际旧配置引用；选择的有效代表经过正常配置工具组合并保存。当前普通轨迹的缺省归约、临时结构/原始结构范围、失败值、RNG、native 实现保持固定。#25 持有 frozen reference 和 PAE 裁剪，#28 持有默认样本置信度与 Raw。旧配置的别名保持可用。

分母固定 9 个实际 L3 家族。每族先从固定点执行旧入口和负对照，再用同坐标、同工具和同归约核对候选。显式 ROI 另报分母、丢失映射或变更范围的错误。无注明通用迁移的专用变体保留原方法签名，完成验收时逐条标记各族的已迁移入口和余项，不能把一项代表验收换算为全部类型通过。

| 家族 | 已有有效 YAML／源码对象 | 预登记正向与范围 | 预登记负向 |
| --- | --- | --- | --- |
| 01 形状/参考 RMSD | `monomer`、`benchmark_ligand_v1_refine`、`binder_interface_beam`；Rg 全原子/CA，interface backbone/motif 和已完成双侧 TM-score | 全链选区与其等价旧配置，非平凡 residue ROI 及显式原子法；USalign 继续用已定两侧和分母 | 空 ROI、跨文件同名链当同源、缺模板；全原子和 CA 数值差异须保留 |
| 02 二级结构 | `benchmark_ligand_v1_refine`、`benchmark_binder_idr_v1`；DSSP 比例、最长段、门槛，BindCraft 度量另见登记 | 用同一已装 DSSP 和原输入分类，连续 ROI、带间隔 ROI，保留每链后归约和整分母 | 非法类别或无有效位点，旧缺失函数的原值保持；隔断不得拼最长段 |
| 03 距离/接触 | `benchmark_binder_v1_4_hotspot`、`config/paper/dual_target_af3.yaml`；静态/动态/框架/整靶点距离、COM、接触与保留 distinct PAE | 手工可导出的两选区距离，CA/CB/all 与现有原内核一致，动态位点换来源后实际变化，接触 cutoff 后区分数值 | 任一侧空／错来源、缺原子、缺动态配置保持原错误；专门接触口径不与最小距离混算 |
| 04 界面接触面积与 SASA | ligand benchmark、`benchmark_channel_v1_refine`；SASA、邻接、分子接触面积和相关氢键 | 全链与局部选择在相同原生物理量下比较，报告面积或比例分母和留在复合物中的环境 | 不把 area、count、SASA 互换，缺 atom identity／工具时拒绝适用新参数 |
| 05 空间体积/占位/HOLE | `benchmark_ligand_omni_optimize_refine`、`benchmark_channel_v1_refine`；ligand pocket/alpha shape/reference box、channel/interface/peptide plug | 一次已安装方法执行核对选区、边界和空口袋缺证据，保留每种算法的定义 | 缺 reference/原子/可执行程序不能置零冒充成功，旧定义内的零值保持 |
| 06 能量及接触化学 | Rosetta 接触面、供体/受体、埋藏未满足、形状互补、公示的库物理量 | 调用原后端，选入/排除指定残基时验证方法只变范围，权重及归约不变 | 缺 pose/参数时原语义，抽取子结构不能悄悄加入/删除环境贡献 |
| 07 环形装配 | `benchmark_oligomer_morphology_cyclic_v1`；半径、共面、边 CV、组合、separation | 原有终端排除、相邻定义及可观测 RNG，固定 C3 对照同一坐标在全/局部 ROI | 环上对象不足／退化，原既有函数区别零、不可算和错误 |
| 08 化学闭合 | `config/paper/cyclic_peptide_bound.yaml`、multiring；六种闭合登记 | 两个实际配置键，各保留端点及其 pose 序号，实际最大超长、最大绝对误差、规范化和布尔不同 | 无配置、坐标缺端点和物理超阈三者分开，无错误补零 |
| 09 重复与点群 | `benchmark_pseudocycle_v2`、tandem、dihedral、`config/paper/symmetry_c3.yaml`；AnAnaS、RMSD/旋转/轴向位移/口径配对 | 同坐标的原内核和明确对应，C/D 点群及伪环各自范围，配置保留归约；已登记原工具可调则实际运行 | 缺显式对应、少链、错位点数与外部工具缺失；不以几何枝等于化学闭合 |

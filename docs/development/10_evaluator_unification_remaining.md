# Evaluator 统一：未完成事项

本页登记以 `34f498b` 为起点的 Evaluator 统一改动留下的实现和验收缺口。已通过的原生 CPU 准备、AF3 归档重放、单卡单并发和 GPU 运行在[实施台账](08_evaluator_score_execution.md#实施验收)记录。它们不证明同卡多 worker、所有后端的权重前向或所有 Core 条件已经通过。后端支持与拒绝的现状见[逐后端矩阵](08_evaluator_score_execution.md#分后端支持拒绝和未验证)，这里不重复已经关闭的事项。

## 尚未完成的实现和验收

| 优先级 | 项目与当前状态 | 完成条件 |
| --- | --- | --- |
| P1 | **AF3 已验证指定 GPU 和形状上的双进程前向。RF3、Chai-1 等仍有未拆开的原生调用。** AF3 的显式资格试验在共享 broker 下完成四轮前向重叠，第三条轨迹补位，12 份输出已与单 worker 对照。 | 其余候选后端分别接通 prepare、execute、finalize 和实际设备完成点，再按同模型、权重、输入及设备验证分段资源、并发、故障收尾和数值。AF3 资格仅覆盖试验绑定的 GPU、模型和形状。 |
| P0 | **Zfold 的 typed 二级结构缺 `both` 权重。** 完整核对固定源码随附归档（2,244,264,123 字节，34 个条目）及 `v0.0.8` 的六个发布分片（5,579,640,873 字节，50 个条目）。每套都只有一份 Zfold 权重。旧 `Zfold_checkpoint.pth` 的输入卷积为 `[32, 47, 1, 1]`，新版 `model.pt` 为 `[64, 47, 1, 1]`，两个版本的上游训练命令均指定 `LM`。固定源码的 `both` 需要 48 个输入通道。本地 `main@b62cbba` 已据此收窄 Core 能力。 | `Astrolabe-izo.54` 跟踪适配固定源码的 48 通道 Zfold 权重、对应 structRFM LM 与配置、原生前向和同路线 Rosetta 交付。旧包和新版的归档清单与张量形状分别在 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo54-zfold-ss.p6t91rrm` 和 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo54-upstream-publication.q8102f34`。[原发布归档](https://doi.org/10.5281/zenodo.16754363) · [新版发布](https://github.com/heqin-zhu/structRFM/releases/tag/v0.0.8) · [固定源码的输入层](https://github.com/heqin-zhu/structRFM/blob/f0c1add19f8dfc786f16bc4abb7aa775dbadddbf/tasks/Zfold/src/Zfold/network/RNAformer.py#L254-L270) |
| P1 | **常驻迁移和失败收尾尚未覆盖全部兼容路径。** AF3、BioEmu2、OpenDDE 2.0.0 有同 owner 推理记录。Chai-1 stock GPU 有同 PID 连续请求记录，实测 stock 路径仍逐请求加载组件；Boltz-1 的 daemon ready 证据覆盖 CPU。部分 legacy subprocess、进程内和外接路径保留原行为。 | 逐个核对 registry 的模型执行路径，迁移仍逐请求加载模型的入口；实际使用的后端以两个兼容请求验证一次加载、同 owner 重用、逐请求结果身份、错误及退出后的清理。只完成 ready 的后端保留推理验收缺项。 |
| P1 | **RF3 与 Protenix 的逐链 MSA 复用已进入真实 GPU 前向。** 固定输入分别以 3 行和 301 行 A3M 完成冷、暖两次权重推理。Protenix 的模板、化学和拓扑变更另经过原生 CPU 特征对照。 | 两条原生管线仍按当前请求重建下游特征。整段吞吐及更大输入的缓存收益仍缺独立对照。 |
| P1 | **Protenix 数值对照不确定，BioEmu2 编译未达精确对照。** Protenix 候选和未修改基线复跑都超过原精确坐标阈值，当前不能归因。本轮 BioEmu2 可选编译超过精确容差，仍默认关闭；AF3 只验证已选签名下的等长序列变化。 | Protenix 先建立同条件基线复跑的可重复范围，再用事前确定的比较指标评估候选；BioEmu2 在同后端环境固定编译器、精度及采样条件复验，达不到原口径时不改默认。其余适用后端分别核对冷/热执行、序列值变化复用及静态形状变化失效，报告实际样本数、输出偏差及完成耗时。 |
| P2 | **AF3 混合 IPSAE2 的部分输入仍缺实测。** `Astrolabe-izo.56` 的显式方向和 `Astrolabe-izo.43` 的对象对与具名组已用 `.53` 的 AF3 样本对照固定 IPSAE2，覆盖蛋白 PTM、RNA、单 CCD 配体及离子。完整未修饰蛋白链对和标准蛋白具名子区间见 `Astrolabe-izo.3` 和 `Astrolabe-izo.51`。 | 仍缺 DNA、修饰核苷酸、混合多样本归约和高于 2 Å 的 `d0` 对照。已交付范围及原始证据见[执行验收](08_evaluator_score_execution.md)。 |
| P2 | **其余后端的输出轴、范围和经验性新能力继续补证。** `08` 的逐后端矩阵还有 CPU/归档以外的缺项，包括 RF3 / Chai-1 / Boltz-1 / Mol-1 / OpenDDE、ESMFold、RNA 后端和 Rosetta 的真实入口。独立跨模型复核没有返回可采信结果。 | 以目标分支真实 registry 为清单逐行关闭；沿公开入口、原生记录和实际调用核对字段、样本轴、单位及独有条件。新发现的等价语义纳入已有类型，不能等价则明确为专有能力。缺失字段保持缺失，天然不支持和本轮未验收分开记录。 |
| 未排期 | **Core 样本轴仍需补齐其他后端的原生布局。** AF3 已回放四份原生 pLDDT/PAE 样本，PDE 与显式配体轴已有 CPU 对照。`Astrolabe-izo.59` 已通过 typed Runtime 冷读两样本 pLDDT/PDE。配置型 AF3 Raw 的留存范围见 [Astrolabe-izo.29 合同](09_selector.md#raw-confidence-requery)。 | 按[交接合同](09_selector.md#selector-loss-evidence)核对其他后端的实际原子/残基/token 标签。配置型逐样本附件仍缺其他后端可验证的输入轴和原生多样本证据。 |

## 续做约定

本页不是切换模型、权重、种子、精度或部署的授权。使用即时可用资源和原有公开入口；无准入时保留缺项，不排队，不替换后端。每项关闭时在[实施台账](08_evaluator_score_execution.md#实施验收)更新目标提交、配置、对象数量、运行回执及能够支持的最窄结论。GPU 产物及预测分数沿 Uplift/Structset 公开入口核对。

已知不等价或不消费的能力，例如只有 learned CONTACT 而没有数值距离、只接受循环位置编码而没有共价闭合，保持现有明确拒绝；除非有原生证据，不作为待补的等价映射。

## 与本地 main 的合并核对

保留本地 `main` 的 AF2 `residue_order` 和 Evaluator 分支的逐样本结果。f102 CPU 对照使用同镜像、同一 `container_smoke` 配置及 seed 17；基线 `e5bf790` 和合并候选各完成一条 Dummy 起点评估，`scores.csv` 一致。用合并候选的实际 Sequence factory 核对可选 `FocusSites` 有跳过回执、必需 `FocusSites` 被拒绝；用之前的 AF2 单样本 CPU 归档重放坐标写出，确认返回四个可核对残基标签和一个选中样本。证据保存在 f102 `/tmp/astrolabe-evaluator-main-merge.6e59Pl`。这是 CPU 合并验收，不关闭本页任何 GPU 待办。

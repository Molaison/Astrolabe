# Astrolabe #30 结构指标验收

按 [原范围](scope.md) 的九族逐项核对。集成基线 `4f66946` 的实际 `LossRegistry` 和预登记各有 201 个名称，候选仍为同一批名称。[逐入口台账](registry.tsv) 的九族分母是 133 个 `_type`，其中 105 个实测了局部 Selector，14 个实测整链 Selector 和局部粒度的拒绝，13 个回放既有专用协议，1 个修复并验证原生 ODesign TM-score 读出。其余 68 个注册名由置信度、RNA、序列或其他既有协议的 owner 管理。旧名和 YAML 项继续可读。raw 与 norm 走同一个原始计算，保持原先的归约、单位、阈值和布尔口径。

| 族 | `_type` | 实测对照 |
| --- | ---: | --- |
| 01 形状和参考 RMSD | 14 | 同一原生 pose 的全原子 Rg 13.77327065 Å，Cα Rg 12.99522901 Å。USalign 两种入口全范围 0.99974，局部 0.99915。ODesign 官方执行器对齐 85 残基，stdout 与修复后的 `LossEngine` 均为 0.9992。 |
| 02 二级结构 | 5 | 宿主 mkdssp 3.1.2 的整体 DSSP 阈值误差旧新同为 0.39302326，A15–65 为 0.38823529。普通比例、跨间隔最长段和两种 BindCraft 归约另有各自的逐项读出。 |
| 03 距离和接触 | 9 | 静态、动态、框架和整组距离各自保留原始输入。动态位点刷新前后分别为 17.08278817 和 20.23099485 Å，原缺输入回退值仍由配置决定。CID 的 COM 仍对原生残基中心取均值。 |
| 04 界面面积和 SASA | 32 | 9TP 完整配体埋藏分数 0.990488，三个明确选中的重原子为 0.957447。Rosetta 分子接触面为 537.003662 Å²，ROI 为 255.525070 Å²。BindCraft dSASA 原生总量 2174.25 Å²，取原生逐残基差的 ROI 为 1417.85 Å²。 |
| 05 占位、通道和 Holes | 21 | HOLE 2.2.005 的原参考球框架最小半径 3.89612 Å，有效长度 4.5 Å，缺半径表明确拒绝。CA90 由 1 降到 28/46，动态 Cβ alpha shape 由 20/46 降到 0，配体 46 个重原子分母按原口径。肽 plug 正对照的孔道遮挡由 0.335025 降到 0.131980，目标孔道和完整肽链端点保持同一输入。 |
| 06 原生能量和接触化学 | 16 | 9TP 氢键饱和分数 0.2，ROI 为 0。配体局部 BUNS 饱和分数从 0.571429 到 0.333333，完整结合诱导 BUNS 从 1 到 0。RFD4 ref2015 短程跨组 EnergyGraph 从 182.863913 到 43.237449 REU。另验证 mmCIF 作者链 X/Y 映射到原生标签链 A/B 后仍得到同一测量。 |
| 07 环形装配 | 6 | `circle_dual_cyclic` 按旧默认每端排除 5 位置，整圈 ROI 与旧值约为 6.511923 Å，12 位置范围为 7.037654 Å。旧新各消耗一次相同的抽样并读取一致的下一随机值。只剩 10 位置和少链分别拒绝。 |
| 08 化学闭合 | 6 | 两个真实旧 YAML 的目标和软阈值逐项相同。缺配置、已配置但坐标缺一个端点、局部只含一个端点、正常数值分别有回执。缺坐标时原 norm 为 0，旧最大误差继续用原浮点哨兵，布尔关闭为 0。 |
| 09 重复和点群 | 24 | 原生 AnAnaS C3 从 0.038565 到 0.019761 Å，D3 从 0.049640 到 0.042705 Å。D3 的 7 Å 接触控制平均配对计数从 5 到 0，量化保留 `mean` 和原分母。tandem 的 raw RMSD 从 0.02170779 到 0.00021848 Å，对齐列不一致分别在重复、共享核心和点群入口拒绝。 |

[逐次 LossEngine 回执](measurements.jsonl) 包含有效参数、单项值、加权目标、软阈值、硬 gate、早停和故障位置。[逐命令回执](commands.jsonl) 指向带退出码和原始 stdout 的外部目录。旧 YAML 有 14 个实际阶段回放，其中 13 个另以等价全范围 Selector 重放。HOLE 的阶段保留整份原结构和链配准，用同一原执行器复跑旧 YAML。两个公开 `astrolabe run --dry-run` 用同一 AB 声明，完整分子表面接受整链定义，残基 ROI 退出 2。PyRosetta 保留完整结合态与原计算定义的分离态。SASA、BUNS、CMS、SC、两种能量和各自的单位分别记账。ODesign 的旧解析器拒绝已输出数字的原生 stdout，修复验证保留该故障，并以官方执行器的读出作为基线。 [ODesign 原生 TMscore 源码](https://github.com/OTeam-AI4S/ODesign/blob/87b67dec1a26c0915286bf47c3dc7102635ea0cc/src/model/modules/invfold/evaluation_tools/utils/TMscore.cpp)

a13 AnAnaS 直接读取 C3 mmCIF 时走旧的缺失值。显式 Selector 把 mmCIF 的同列坐标写成原生 PDB 读入格式，整圈和局部结果分别为 0.038565 Å 与 0.019761 Å，两项均与同坐标的 PDB 对照相同。这个回放用了 PDB 可表示的标签和精度。

合入前独立复跑的 18 条配体与 32 条对称回执复现了分数、阈值、gate 和早停。另一次原生 HOLE 重扫在主线与候选分别得到 3.89586 和 3.89593 Å，有效长度均为 4.5 Å，判断和失败类型相同。两次独立重扫的半径在原留存的 3.89612 Å 附近波动，HOLE 后端实现未改动。

输入为仓库 `examples/input/9TP_cid.cif`、其保留对应的 PDB 转存，以及明确标记的 C3、D3、tandem、闭合和孔道坐标控制。少量旧 YAML 目标需要置信度时，两侧使用同一固定输入。全部为 f102 即时 CPU，包含已登记 a13 PyRosetta、宿主 mkdssp、HOLE、a13 AnAnaS、USalign 和官方 ODesign TMscore 的实测。新增预测和队列派发均为零。测试保留 `a508322` 的 RFD4 `pair_residues` 接口，新增的 RFD4 ROI 归约在 Loss owner 完成。

复跑可从 `git archive 4f66946 astrolabe config examples/input setup.py` 恢复基线配方。沿用 `commands.jsonl` 中的平台、输入选项和 `PYTHONPATH`，将脚本换为本目录下的 `replay_close.py`，给新回放指定独立输出目录。`hole`、`legacy-protocols` 等消费历史归档的场景使用 `ASTROLABE_STRUCTURE_REPLAY_ARCHIVE`，将其设为 f102 留存的 `/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/30`。容器须能读取该路径。[旧 YAML 引用索引](legacy-yaml.tsv) 与 [预登记注册快照](registry-baseline.jsonl) 保留原分母。数值对账对同单位有限浮点值使用绝对和相对容差各 `1e-6`，配置 gate 和布尔状态逐项比较。

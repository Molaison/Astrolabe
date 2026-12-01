# Selector 的非 Rosetta 后端比较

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

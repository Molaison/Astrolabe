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
3. **核对两条入口。** 运行时只调用实际选中的后端；安装计划也要列同一个后端及它的可用来源。没有条件匹配或安装证据的候选保留为备选，不自动装上或默默回退。见[安装交接缺口](architecture_convergence.md#selector-environment-handoff)。

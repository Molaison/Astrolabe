# Selector 形式验证：先按 identity 投影，再做集合运算

每个叶子先从物理副本取位。令 `U` 为当前请求的物理位点全集，
`q` 为所选 identity 的位点映射。叶子 `X` 投影为
`q(X ∩ U)`：同一类中**只要有一个副本被叶子选中，该类就入选**。
并、交、差、异或及补集都在类上计算，补集以 `q(U)` 为全集。最后展开：
如果某个类入选，返回 `U` 中属于该类的**所有**物理副本。展开只返回位点，
不合并坐标、测量值或预测样本。

| identity | 哪些位点属于同一类 |
| --- | --- |
| `complex` | 仅同一个物理位点；不同复合物或不同物理链互不传播。 |
| `chain` | 同一声明的设计链、同一 1-based 链位置；序列相同不建立 identity。 |
| `segment` | 同一声明的 Segment、同一 1-based 段内位置（链位置 − 段起点 + 1）；可跨链、跨偏移。 |
| 配体（`chain` / `segment`） | 同一设计配体、同一显式参考原子 ID；无映射的原子保留物理身份，不按原子名配对。 |

**能区分顺序的反例**：`X = {AB.A2}`，`Y = {AC.A2}`。两者在
`chain` 下投影到同一类 `(A, 2)`，交集展开为 `{AB.A2, AC.A2}`；
先在物理副本求交得到空集，事后投影和展开仍为空。在 `complex` 下空集反而是
正确答案，因为该 identity 不合并副本。两种顺序的 `chain` 并集都返回两份 A2，
不能仅凭并集判断顺序。类似地，`chain` 下 `~X` 同时排除两份 A2；
先对每个物理位点取补集会保留 `AC.A2`，之后投影反而把 A2 类加回来。

## 复跑入口

从仓库根目录执行。用已有 TLC 2.19（TLA+ 1.7.4）JAR 的**绝对路径**设置
`TLA2TOOLS_JAR`，用含 NumPy、Gemmi 和 Astrolabe 导入依赖的现有解释器设置
`PY` 的绝对路径。下列命令只在新建的证据目录写 TLC 状态和日志，无需作业调度器。

```bash
: "${TLA2TOOLS_JAR:?set the absolute path to tla2tools.jar}"
: "${PY:?set the absolute path to the existing Python interpreter}"
evidence=$(mktemp -d /tmp/astrolabe-selector-formal.XXXXXX)
(
    cd verification/selector
    for cfg in SelectorIdentity PhysicalFirst; do
        rc=0
        java -XX:+UseParallelGC -Xmx768m -cp "$TLA2TOOLS_JAR" tlc2.TLC \
            -workers 1 -metadir "$evidence/$cfg" -config "$cfg.cfg" SelectorIdentity.tla \
            > "$evidence/$cfg.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$evidence/$cfg.exit"
    done
)
rc=0
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 "$PY" verification/selector/replay.py \
    > "$evidence/public-select.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$evidence/public-select.exit"
printf 'Evidence: %s\n' "$evidence"
```

`SelectorIdentity` 应退出 0，检查完所有状态且没有错误；`PhysicalFirst` 应退出
12，日志须出现 `MatchesClassLogic` 的初始状态反例，并显示 `left = {"AB.A2"}`、
`right = {"AC.A2"}`、`intersection |-> {}`。解析错误或依赖缺失不是负对照成功。
公开复演应退出 0，但它只打印实际位点，不用退出码代替对照。对照下文的结果和
`select source:` 路径，确认调用的是当前检出的代码。

## 模型范围与检查

[模型](SelectorIdentity.tla)每个状态是一份独立请求，不模拟时间演进。两套
固定输入分开检查：

- **8 个聚合物物理位点**：`AB.A`、`AC.A` 是同一条序列 `AC` 的设计链副本；
  它们的 A2 与 `AB.B1`（设计链 B 的序列为 `CA`）都对应 `Shared:1`，但
  Segment 在 A 从第 2 位开始，在 B 从第 1 位开始。`AC.C` 同样是序列 `AC`，
  但设计链和两个 Segment ID 都不与 A 共享。
- **5 个配体物理原子**：`AB.L.O1`、`AC.L.OX` 显式映射到设计配体 L 的
  同一参考 ID；`AC.M.OX` 即使使用同一参考 ID 字符串也属于设计配体 M。
  两份 L 的 C1 具有相同局部原子标签但未映射，始终分开。

对每套输入、每种 identity，`left` 和 `right` 各遍历全集的全部子集，
并在两叶中各加入一个不属于全集的哨兵，以检查投影时过滤。每个状态计算五种
运算（补集只用左叶）。模型从声明计算键；判断对错时另写预期类成员，
用「该类是否与左叶／右叶有交」的布尔真值决定每个位点是否应选中。
这避免用实现投影生成自己的预期类。

| 不变量 | 检查内容 |
| --- | --- |
| `OnlyUniverse` | 所有结果均是当前物理全集的子集，不返回外来位点。 |
| `Saturated` | 每个预期等价类只能全选或全不选。 |
| `MatchesClassLogic` | 逐 identity、逐物理位点检查结果与类上的布尔运算一致。 |
| `ComplexIndependent` | 对 `complex`，先在每个复合物的局部全集上运算，与全局运算后限制到该复合物相同。 |
| `TraversalIndependent` | 对投影及展开分别检查空累积结果和单步插入：对任一已遍历子集，加入任一位点等于把该位点的单独贡献取并集。右叶遍历全部子集，所以其投影涵盖每一种类选区。由此归纳得到模型内任意位点遍历顺序的结果相同，无需逐一枚举排列；不改变差集等运算的左右操作数。 |

`PhysicalFirst.cfg` 仅保留上述 AB.A2/AC.A2 反例输入，并启用错误顺序：先在物理
全集运算，再投影并展开。正向枚举包括完全相同的输入，故不用改变科学条件就能
看到结果分叉。

## 与实际入口的对应和边界

源码锚点：本地 `main` 的 `61a3f234fa8850548799cb918af49a79126ec0a4`。
[Selector 模块文档](../../docs/development/09_selector.md)记载现行 identity 规则。

| 模型 | 源码 |
| --- | --- |
| `Universe`、`Key` | [`SelectionContext.universe()` / `project()`](../../astrolabe/selectors/selection.py) |
| `Project`、`Apply`、`ExpandFrom` | [`_SelectionEvaluation.call_provider()` / `resolve()`、公开 `select()`](../../astrolabe/selectors/utils.py) |
| 手工输入的物理子集 | 公开复演使用 [`positions()` 和 `ligand_atoms()`](../../astrolabe/selectors/leaves.py)，不替换 provider；两份合成 PDB 只提供配体原子标签。 |

有限模型不证明 Python 的全部实现。它枚举固定声明上的两个叶子和一次运算，
不枚举表达式语法、任意结构或映射、聚合物与配体混合输入、坐标几何后端、
Evaluator 来源或 Loss/Mutator 消费行为。公开复演只实测所列表达式、正序与反序
两种上下文；配体读取经过真实 Gemmi 入口，但不以此声称验证几何算法或任意
坐标记录顺序。不调用预测、模型权重、GPU、生产入口、单元测试或哈希测试。

## 已执行的 TLC 检查

2026-12-01 在 f102 用现有 OpenJDK 8u514 和本地 TLC 2.19（rev `5a47802`）
运行单 worker。原始日志和退出码如下；[运行环境](evidence/environment.txt)
记录实际 JAR、解释器和临时证据根目录。

| 配置 | 结果 | TLC 原始记录 |
| --- | --- | --- |
| [SelectorIdentity.cfg](SelectorIdentity.cfg) | 退出 0；生成 399,360 个状态（含自循环），其中 199,680 个不同状态；队列余量 0，图深度 1。五项不变量均未发现反例。不同状态数对应 3 × (2⁸ × 2⁸ + 2⁵ × 2⁵) 个请求。 | [日志](evidence/selector-identity.txt) · [退出码](evidence/selector-identity.exit) |
| [PhysicalFirst.cfg](PhysicalFirst.cfg) | 退出 12；在唯一指定的初始输入即违反 `MatchesClassLogic`。日志给出实际错误交集 ∅，并集仍是两份 A2；TLC 在初始检查处停止，未输出全图状态统计。 | [反例日志](evidence/physical-first.txt) · [退出码](evidence/physical-first.exit) |

## 已执行的公开 `select()` 对照

同一批输入只改变 identity 或上下文的遍历顺序。下表使用上文的 X、Y；
`U` 是模型的 8 个聚合物物理位点。完整位点、解释器和实际导入路径见
[公开入口输出](evidence/public-select.txt)。

| 表达式 | `complex` | `chain` | `segment` |
| --- | --- | --- | --- |
| `X & Y` | ∅ | AB.A2、AC.A2 | AB.A2、AB.B1、AC.A2 |
| `X \| Y` | AB.A2、AC.A2 | AB.A2、AC.A2 | AB.A2、AB.B1、AC.A2 |
| `X - Y` | AB.A2 | ∅ | ∅ |
| `X ^ Y` | AB.A2、AC.A2 | ∅ | ∅ |
| `~X` | U 去掉 AB.A2 | U 去掉 AB.A2、AC.A2 | U 去掉 AB.A2、AB.B1、AC.A2 |

以 `{AB.B1}` 替换 Y 时，只有 `segment` 下交集非空，返回三份
`Shared:1`。以同序列、不同设计身份的 `{AC.C2}` 替换 Y 时，三种 identity
的交集均为空。对配体，`chain` / `segment` 有映射时从 AB.L.O1 展开到
AC.L.OX，但不选 AC.M.OX；删除映射后，在同一坐标上只返回 AB.L.O1。
保留映射但选未映射的 AB.L.C1，同名的 AC.L.C1 不入选。日志中的 30 组
表达式与 identity 的组合在反转上下文顺序后，返回相同的物理集合。

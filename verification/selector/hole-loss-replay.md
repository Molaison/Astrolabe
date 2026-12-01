# LossEngine：HOLE 选择器必须读到本次 activation 和参考文件

基线 `77c68fe` 已包含 HOLE 扫描绑定修复 `2a071b2`。本次确认，公开
`select()` 已正确判断扫描能否复用，但 LossEngine 的最终分数缓存可能在
调用 Selector 之前直接返回旧值。评分输入快照没有孔道 activation 和外部参考内容。

修复只在实际评分的 Loss 选区里找到 HOLE 后端时，绕过 LossEngine 的最终分数缓存。
沿用 `selector_backends()` 识别组合表达式里的 `pore_bottleneck()`、
`membrane(region='pore')` 和历史 `hole_surface()`。非 HOLE 选区仍使用最终分数缓存；
HOLE 输入绑定、扫描复用、底层坐标准备和几何算法没有改动。识别使用现有置信度与
TM-score 选区解析；下表实跑的是 `plddt`，不对 TM-score 或独立 channel Loss 作验收结论。

## 实测

f102 读取原公开 HOLE 回放的有效输入记录，使用同一份 234 位蛋白 AB 的归档坐标
和 `x04_y03_spheres.pdb`。原回放第一次扫描的当前构象是参考 PDB 的原样副本；
本次直接用该原始 PDB，不使用原回放后来改写过的 `sample.pdb`。
现有原生 HOLE **2.2.005** 生成一次绑定扫描（3×3，9/9 行成功），修复前后共享
同一份已发布的扫描。每个进程内，固定运行上下文、step 0、同一个 `StandardScores`
对象和评分配置；`pore_bottleneck` 使用 `region_offset_source='activation'`、
`region_stride=2`。逐位数值使用人工梯度 `i/234`，只用于观测真实掩码变化，
不是归档预测质量。

| 对照 | 公开 Select／非缓存评分 | 基线最终评分 | 修复后最终评分 |
|---|---|---|---|
| activation 0 → 1 → 0 | 物理 A 链 8 → 5 → 8 位；掩码均值 0.466346 → 0.420513 → 0.466346 | 三次都为 0.466346 | 与公开 Select 的掩码均值逐次相同 |
| 保留路径，只把参考球文件替换为无球记录的副本 | 三种 HOLE 写法都报 `No sphere records found` | 三种写法都返回替换前的分数 | 三种写法都报同样的错误；还原参考后恢复原值 |
| 只选 `positions(1, chain='A')`，未启用已定义的 HOLE Loss | 同一对象调两次 | pLDDT 计算一次 | pLDDT 仍只计算一次 |

评分入口为 `LossEngine.score_context()`、`eval_score()` 和非缓存的
`score_context_for_expressions()`。整个对照只保留一份 `scan_summary.tsv`，
修改时间未变；坏参考未发布新扫描。未修改原归档；没有结构预测、GPU、生产或排队。

回执：[基线](/tmp/astrolabe-hole-loss-paired.U7DWzdEK/baseline.log)、
[修复](/tmp/astrolabe-hole-loss-paired.U7DWzdEK/fixed.log)。两份日志记录有效表达式、
每次所选的位点和评分、原生扫描路径。

## 复跑

从修复工作树根目录运行。本命令只在同一 scratch 中写扫描和参考球副本；基线应以 1
退出，修复应以 0 退出。用相同 scratch 重放才能使用同一份原生扫描，避免将独立
HOLE 调用的原始随机性混入比较。

```bash
out=$(mktemp -d /tmp/astrolabe-hole-loss-replay.XXXXXXXX)
mkdir "$out/baseline-source"
git archive 77c68fe astrolabe | tar -x -C "$out/baseline-source"
startup=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
archive=/tmp/astrolabe-hole-main.msTyV9qv/replay.log
python=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
baseline=0
PYTHONPATH="$out/baseline-source:$startup" "$python" verification/selector/hole-loss-replay.py \
  "$archive" "$out/outputs" >"$out/baseline.log" 2>&1 || baseline=$?
test "$baseline" = 1
PYTHONPATH="$PWD:$startup" "$python" verification/selector/hole-loss-replay.py \
  "$archive" "$out/outputs" --reuse-native-scan >"$out/fixed.log" 2>&1
```

# AF2 / AF3 原生结果交给 Selector / Loss：CPU 回放

以 `61a3f23` 为基线。**同一物理位置表达式由各请求独立求值；未提供轴或原始样本坐标时拒绝。** AF2 multimer 原来会把 native asym ID 当成 PDB 链名。修复只修改 Core 坐标写出副本上的链名，不移动结构或分数数组的行；非 Core AF2 写出保持旧行为。

## 同一选区分别读自己的样本

所有正向 pLDDT 选区均为 `identity: complex`、`positions('1-2', chain='A')`，读取物理链 A 第 1–2 位。当前重跑使用 `source: sample`；`--baseline` 只对旧源码使用兼容的 Loss 级写法。AF3 PAE 另对 A:1–2 → A:4–6 及反方向分别出分，`normalize_factor: 1`，单位 Å；下表两个区间是**同一条物理链**上的不同选区。pLDDT 用 0–1，样本内对选区取均值，再等权平均样本。逐样本回执以 **request / state / SampleKey** 标识，不拼接两个模型的样本。AF2 的 4 残基输入与 AF3 的 20 残基输入不是同一个候选；这里只验证同一物理位置表达式，不比较模型分数。

| 来源 | 输入与样本 | pLDDT | PAE 正向 / 反向 |
| --- | --- | ---: | ---: |
| AF2 既有单链 writer 回放 PDB | A = AGGC；`prediction-0` / seed 23，1 份坐标 | 0.92 | 无可回放全量 PAE |
| AF3 Uplift 原生归档 | A = ACDEFGHIKLMNPQRSTVWY；`sample-0` / 17 | 0.691362 | 6.166667 / 4.350000 |
| 同一 AF3 归档 | `sample-1` / 17 | 0.725408 | 3.966667 / 2.733333 |
| 同一 AF3 归档 | `sample-0` / 18（选中坐标） | 0.664010 | 5.000000 / 2.966667 |
| 同一 AF3 归档 | `sample-1` / 18 | 0.605787 | 6.050000 / 5.166667 |
| AF3 四样本均值 | 等权 4 份，不仅取胜出样本 | 0.671642 | 5.295833 / 3.804167 |

基线和候选均调用生产适配器的 `evaluate_for_sample_loss` 和 `LossEngine.compute_loss`。AF2 单链由既有 PDB 的 CA B-factor 恢复 writer 输入，原始标签与新发布轴均为 A:1,2,3,4；该 PDB 源自旧 CPU writer fixture，分数恒定，不能单独鉴别错位。AF3 回放从公开目录精确定位每份 CIF、原生置信度、摘要和输入，按原生 ID 恢复 `InferenceResult`。CIF 原子 B-factor 与置信度附件核对（原附件与 CIF 允许 0.011 pLDDT 舍入误差）；实际交给 Loss 的各样本临时 CIF 按该 key 对回源 CIF，坐标和已舍入 B-factor 逐值相等。归档没有全量 PDE；旧 facade 必需、归档没有的摘要字段用 NaN 占位，不用于本次 Loss。

- **归档原序**：AF3 样本为 17/0、17/1、18/0、18/1；原生残基 pLDDT 轴和两个 PAE token 轴都是 A:1–20。**人为改变返回顺序**：单独一次回放把 `ResultsForSeed` 组颠倒为 18、17，但保留 seed 内顺序（生产接口在组内按原生序号生成 ID）。两次独立请求的选中 key 均为 18/0；颠倒组后，4 个 key 下的原始坐标、pLDDT 和双向 PAE 不变。这里只确认 sample Loss，不承诺使用首 seed 的旧 AF3 摘要对组次序不敏感。
- **人为改变已交付布局**：保留每份已带 key 的指标与坐标，翻转样本列表、pLDDT 标签与同轴数据、PAE 行标签与同轴数据，再把列标签与同轴数据循环移 3 位。四份各自及均值与原生参照相符，容差为绝对 `3e-8`、相对 0。这不把人工乱序当成 AF3 原生轴序。
- **同名 state 结果合并**：调用 `run._merge_standard_scores`，分别让 AF2 / AF3 后到。结果保留后到请求完整的 `SampleLossEvidence`，分别返回 0.92 / 0.6716416740；不借另一请求的坐标、轴或样本。固定输入状态名来触发数值/证据合并，不验收实际切换阶段或调度顺序。
- **负对照**：AF3 18/1 缺原始坐标时即使 18/0 仍在也拒绝；右轴缺标签、右轴出现未知物理链 Z 均拒绝，错误指出请求和 key。同名 Dummy 后到提供 0.37 但不提供轴、坐标和样本，`merge_evidence_metadata` 移除旧 sample evidence 和不再可核对的 legacy 共用轴。sample 和 legacy Selector Loss 均拒绝，不给 0.37 强配早先的 AF2/AF3 轴。

## AF2 multimer：真实适配器错标及修复

用原生 AF2 `pair_and_merge`、multimer `RunModel.process_features`、Astrolabe `run_function` 中的结构转换、AF2 PDB writer 和真实 Loss 消费者。**只替换 `af2_stages.staged_predict` 的返回**：每残基一个 CA，x = 原始 asym ID，pLDDT = `30 + 10 × asym_id`。不载权重、不执行模型。本次授权的旧 AF2 资料只有该原生准备链序和单链坐标回放；没有匹配可读的真实 multimer 预测归档。

| 输入状态 | 位于 native 第 1 / 2 / 3 段的物理链 | Core PDB 链名，修复前 → 后 | 物理 A / B / C 各自第 1–2 位 pLDDT |
| --- | --- | --- | --- |
| ABC（AGGC / AC / CGGG） | A / B / C | A / B / C → A / B / C | 0.40 / 0.50 / 0.60，前后一致 |
| ABA（AGGC / AC / AGGC） | A / C / B | A / B / C → A / C / B | 修复前 B 因坐标链为 AGGC（4 vs 2 残基）被拒绝；修复后 0.40 / 0.60 / 0.50 |

ABA 中两份 AGGC 同序列，**不按序列相等识别 A 与 C**：原生装配从各自的 `auth_chain_id` / `asym_id` 建出 A→1、C→2、B→3；两份 AGGC 的 x 和 pLDDT 不同。基线 Core 指标轴已按这个映射使用 A/C/B，但 `run_function` 归零 asym ID 后，`protein.to_pdb` 把原生编号 1/2/3 写为 A/B/C。候选在 `AlphaFold2Evaluator._core_multimer_pdb_protein` 把已验证映射换算成 writer 的 PDB ID，校验原生 asym 段、输入序列与预测行、PDB 可表示的标签及原子张量形状，再单独复制 `Protein.chain_index` 用于写盘。结构记录的原生行顺序、pLDDT 行、seed、选中样本和旧 AF2 写出不变。

不规范化 `residue_index`。要求 native 原始行是每个物理链从 0 起连续的输入位置，且 PDB 残基编号就是各链的 1-based 输入位置。回放还观察到 +9 的 query offset 原样到达推理边界，Core 发布拒绝把它冒充输入位置；多字符 PDB 链名、截断的坐标张量也显式拒绝。本修复没有增加 seed 或为未落盘样本补坐标。非 Core `evaluate` 的 ABA 对照仍写 A/B/C，不能当作正确标注的 Core 样本。ABC、ABA 两份非 Core PDB 均逐行对照修复前后，记录相同。

## 回执与重跑

- [基线收据](mixed-evaluator-baseline.log)、[修复后收据](mixed-evaluator-fixed.log)。脚本日志记录每次适配器写出的坐标路径；`astrolabe-sample-loss-*` 路径只在本次回放的消费窗口可用。AF3 原始目录和 AF2 原 PDB 均只读。
- AF2：`/tmp/astrolabe-evaluator-main-merge.6e59Pl/core-af2-final.log` 与该目录的 `af2-replay/structures/step_002_A_model.pdb`；既有原生 CPU 证据见 [AF2 prepare](af2-native-prepare.log)、[Evaluator 实施台账](../../docs/development/08_evaluator_score_execution.md#实施验收)、[未完成项](../../docs/development/10_evaluator_unification_remaining.md)。
- AF3：`/tmp/astrolabe-eval-unification.1R42jS0z/af3-native-2x2.catalog.json`，Uplift run `5ee33893d2d746d69fa620ef92eeba12`。复用 `/tmp/astrolabe-sample-loss.KJPljd/af3-replay.py` 的原生回放装配口径；另有 `/tmp/astrolabe-sample-loss-main.0sDTwq/af3-replay.log` 的原公开轨迹 Loss 回执。当前脚本只读取该公开 catalog 指定附件，不搜索 worker 或整个结果目录。

在 f102 从目标工作树根目录运行以下命令，旧归档需仍可读。重跑基线时，从另一个已经固定到 `61a3f23` 的源码树运行相同脚本（`PYTHONPATH` 和 `--pwd` 指向基线树，脚本用绝对路径并在最后加 `--baseline`），不用切换 main 或覆盖原回执。

```bash
set -o pipefail
E=$(mktemp -d /tmp/astrolabe-mixed-evaluator.XXXXXXXX)
HOMEBASE=/xcf26/zpzeng
VENDOR="$HOMEBASE/gitrepo/Astrolabe/vendor/alphafold2"
EXT="$HOMEBASE/.gh_container/envs/astrolabe-startup-deps-20261106"
"$HOMEBASE/.gh_container/envs/_gh_apptainer/bin/apptainer" exec --cleanenv --no-home \
  --bind "$PWD:$PWD:ro,$VENDOR:$VENDOR:ro,$EXT:$EXT:ro" --pwd "$PWD" \
  --env "PYTHONPATH=$PWD:$VENDOR:$EXT,CUDA_VISIBLE_DEVICES=-1,JAX_PLATFORMS=cpu,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,PYTHONDONTWRITEBYTECODE=1" \
  "$HOMEBASE/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif" \
  /alphafold3_venv/bin/python -u verification/evaluator_unification/mixed-evaluator-replay.py "$E" 2>&1 | tee "$E/replay.log"
```

这不是模型或生产跑分验收：不保证跨模型数值相等、不推断任意 producer 自报标签都正确；未验收其他后端、阶段调度和持久恢复。没有启动预测、GPU、生产或队列，没有编写或运行单元或哈希测试。

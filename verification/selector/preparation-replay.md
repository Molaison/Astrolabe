# Selector 代表坐标准备：1BRS 本机 CPU 回放

基线 `aa91b35` 每创建一次 Selector context 就重新打开坐标、建立候选链原子表和空间索引。普通 Mutator 和标准 Loss 分别创建 context，原来的缓存到 context 结束就失效。新实现让两者使用同一运行内的准备 owner，但每次仍独立求选区和投影分数轴。

## 实际入口和对照

- 从既有 f102 基准归档取原始 1BRS 和只将作者 D 链沿 x 平移 +50 Å 的对照；原文件 5153 个原子记录，D 有 772 个（含水）。不改归档；回放在输出目录反复覆盖同一个 `published.cif`。另从原始 coordinates 只改 D 的首个聚合物作者编号和相应残基名，分别检查合法映射变化及序列错配。
- 使用真实 `Protomer`、`StandardScores`、`attach_evaluation_records`、`prepare_exclude_sites` 和 `LossEngine.compute_loss`。归档结构代替模型调用；输入 pLDDT 为固定的人工数组和显式残基轴，仅用于识别评分选区。有效配置记录在各 JSON 的 `effective_config`。Mutator 使用 chain identity 和 4 Å 原生重原子接口；Loss 读 evaluation 源、complex identity，另计算 Biotite ΔSASA >10 Å²。接触与 SASA 都只让 A、B、D 参与。
- 在同一组运行中，用没有跨 context 准备合同的同一改动输入走真实全量入口；此外在 `aa91b35` 源码上重跑所有几何对照。连续值以浮点十六进制逐位置比较，不用结构文件哈希。

| 代表结构输入 | 实际建表/计算（Mutator 与 Loss 合计） | 输出 |
| --- | --- | --- |
| 第一次读原输入 | 1 次 Gemmi 解析，A/B/D 各 1 张原子表和 1 棵树，6 个有向距离表，6 组 SASA | Mutator 入选 A 21、B 5、D 14 位。 |
| 字节相同（相同或不同路径） | 核对当前文件字节；以上解析和计算全跳过 | Mutator 每位掩码、Loss 两项及实际位置与首轮一致。 |
| D 平移，同路径覆盖 | Gemmi 解析 1 次；仅建 D 表和 D 树，计算 AD/DA/BD/DB 距离、D/AD/BD SASA。A/B 表、树、双向距离、A/B/AB SASA 均重用。 | A 5、B 5、D 0 位；接触距离、SASA、掩码、Loss 与移动后全量重建逐位一致。 |
| 只改 D 作者编号 | D 表和树、含 D 的距离及 SASA 重建；当前 D 首位作者编号更新，旧 context 的编号不变 | 本轮距离、SASA、掩码、Loss 与相同编号的新建 context 逐位一致。 |
| D 坐标残基名与派发序列不一致 | 严格序列校验在缓存和全量路径都拒绝 | 不输出选区或 Loss。 |
| 未核对的候选组 / 不同 producer | 不复用原 producer 的准备 | 同字节时几何输出仍一致。 |

TMol 原生对照固定 CPU、`no_optH=True`、`packer_seed=0`、无重打包，使用 A→D 的未加权 `fa_ljrep > 0.1`。为让 D 移走时 Loss 仍有明确非空位置，表达式同时保留 A1。原结构在 A 链有 12 个能量过阈位点（加 A1 为 13 位），移动后能量全为 0（仅保留 A1）；连续分项与全量对照逐值一致。两消费者仍各完整读并建立一次 TMol pose、算一次 term，包括完全相同输入。代表坐标反例：让第一候选 context 仅读 A 的原子表，随后覆盖发布地址，再请该 context 第一次计算能量；`aa91b35` 错误读到第二候选的几何，代表坐标准备保留了旧 context 当初绑定的坐标。

## 计时范围

在 f102 上固定同一共享 CPU 核串行运行。各臂先调用一次全量入口以预热模块、后端和文件系统，再为每个重复重新创建 RuntimeState。下面是 7 次的中位墙钟毫秒；计时从构造本轮结果及派发记录前开始，到 Mutator mask 和两项 Loss 返回为止，包含读和确认输入、全部准备、实际计算及投影，不含输入的文件复制、换轮初始化或进程冷启动。每隔一轮反转 D 平移后两路径的测量顺序。计数跟踪另开进程。

| 两个消费者（Gemmi/SciPy/Biotite） | 新代码 | 固定基线 `aa91b35` |
| --- | ---: | ---: |
| 首轮 | 267 | 306 |
| 同字节新结果 | 24 | 304 |
| 仅移动 D | 154 | 305 |
| 移动 D、仍全量 | 296 | 305 |

比较同版本改动后的 154 和 296 ms，避免以跨版本固定差异估计收益。重新读入/解析修改过的整份 mmCIF 仍必要，节省的是 Selector 没有为 A/B 重建的表、索引和下游量；没有验证整条设计轨迹、并发吞吐或 GPU。没有来源记录的结构、派生结构、未核实候选和原始样本不复用其他 context 的准备产物，不推测跨样本 identity。

## 复核

实测回执：`/tmp/astrolabe-selector-preparation.VMeb4HCB/`。读取 `review-{integrated,pinned}-{geometry,tmol}.json` 的调用计数、完整掩码、连续值、拒绝原因和已绑定但未算完的 context 的覆盖对照（`integrated` 为本工作分支）。统计原始样本在 `final-{integrated,pinned}-measure.json`；`pdb-mmcif.log` 另用从 1BRS 转出的 PDB 核对同格式内准备缓存与全量路径的 Mutator/Loss 结果。

在隔离仓库根目录，用已有归档和 Python 环境重跑（仅写新临时目录）：

```bash
archive=/xcf26/zpzeng/.local/state/astrolabe/selector-backend-benchmark-20261201.nhF7F7
e=$(mktemp -d /tmp/astrolabe-selector-preparation-replay.XXXXXXXX)
deps=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
appt=/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer
sif=/xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif
tmol_python=/xcfhome/yhliu/002_software/001_conda/envs/rfd4-proteina/bin/python
replay="$PWD/verification/selector/preparation-replay.py"
mkdir "$e/pinned"
git archive aa91b35 astrolabe | tar -x -C "$e/pinned"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMOL_USE_JIT=0 TMOL_JIT_FALLBACK=0

for src in "$PWD" "$e/pinned"; do
  label=$(basename "$src")
  for mode in trace measure; do
    args=()
    if [ "$mode" = measure ]; then args=(--measure 7); fi
    taskset -c 5 "$appt" exec --cleanenv \
      --env PYTHONPATH="$src:$deps",CUDA_VISIBLE_DEVICES=,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
      "$sif" /alphafold3_venv/bin/python -B "$replay" \
      "$archive/1BRS.cif" "$archive/1BRS-D-shift.cif" "$e/$label-$mode" "${args[@]}" \
      > "$e/$label-$mode.json"
  done
  taskset -c 6 env PYTHONPATH="$src:$deps" "$tmol_python" -B "$replay" \
    "$archive/1BRS.cif" "$archive/1BRS-D-shift.cif" "$e/$label-tmol" --backend tmol \
    > "$e/$label-tmol.json"
done
```

几何环境：已有 a13 SIF 中的 Python 3.11.14 / Gemmi 0.7.4 / SciPy 1.17.0 / Biotite 1.5.0。TMol 用历史基准同一已登记的 `rfd4-proteina` 环境（TMol 0.2.0），未安装依赖、提交新预测或排队。

## 同路径替换：直接结构、原始样本和没有来源记录的评估

固定基线 `77c68fe` 中，三个入口都已读取原 1BRS 的模型或 A 链原子表，但第一次运行公开 `select` 的 TMol 项时，读到了同路径替换后的 D 链。在原 mmCIF 和由原/移动后 mmCIF 各自转出的 PDB 中，这三个旧 context 都只返回 A1；修复后均返回原结构的 13 位，且 A 链每位 `fa_ljrep` 与同格式原结构全量计算逐值一致。有来源记录的代表坐标对照修复前后均返回 13 位。重置 RuntimeState 后重新读取发布地址，或者在替换前仅做位置选择、未读坐标，均返回移动后全量对照的 A1 和零跨链能量。

每个非代表入口用完全相同的输入新建 context，仍各解析一次 Gemmi 模型、各建立一次 A 链原子表。压缩 `.cif.gz` 对照仍用原生路径读取，未修改文件时与原 mmCIF 的 TMol 结果一致；不为该后缀扩展字节绑定。

实测目录：`/tmp/astrolabe-selector-context-tmol.TXxJhHNp/`。`baseline-final.json` / `candidate.json` 记录选区、每位能量对照和准备调用计数；对应 `.log` 是原生 stderr。`existing-{geometry,tmol}.{json,log}` 记录原有回放。

沿用上面的 `archive`、`deps`、`tmol_python`、`replay` 和 CPU 环境变量，从修复分支工作树运行：

```bash
e=$(mktemp -d /tmp/astrolabe-selector-context-tmol.XXXXXXXX)
mkdir "$e/baseline"
git archive 77c68fe astrolabe | tar -x -C "$e/baseline"
for label in baseline-final candidate; do
  if [ "$label" = baseline-final ]; then src="$e/baseline"; mode=baseline
  else src="$PWD"; mode=fixed; fi
  taskset -c 6 env PYTHONPATH="$src:$deps" "$tmol_python" -B "$replay" \
    "$archive/1BRS.cif" "$archive/1BRS-D-shift.cif" "$e/$label-inputs" --context-overwrite "$mode" \
    > "$e/$label.json" 2> "$e/$label.log"
done
```

# Astrolabe-izo.29 已签发 Raw 的 CPU 回放

## 配置型 Raw 的交付

实现基线为本地 `main` 的 `b900886`。基线已能通过 `NativeBindings.scores_for(..., sample_evidence=True)` 冷读 typed Raw。配置型 `_validate_configured_losses()` 仍拒绝 `source: sample` 的 pLDDT/PDE，AF3 的冻结发布拿到了原生逐样本指标，但配置型 Score 只读兼容 envelope 和既有冻结 PAE 计划。

在 f102 的既有 a13 镜像用公开 `astrolabe run` 发布、评分和冷恢复 `[AG, G]`，共一个原生 seed 17、两个样本。配置入口、AF3 准备输入、样本发布、Raw/Score 和成员提交均实际执行。回放在 AF3 原生返回处供应合成 `InferenceResult`，并重排两个样本各自的 PDE 行列以检查独立标签。每条源请求执行一次受控 AF3 调用。冷导入和两项中断恢复均新增 0 次调用。所有情形都使用 CPU。

| 原 Raw 或运行阶段 | 改动与结果 |
| --- | --- |
| 默认留存，串行和隔离各发出一份 Raw | 4 Å 界面分别选中 A1、A2。pLDDT 为 0.90，PDE 为 `(2 + 6) / 2 = 4 Å`，Loss 分项 0.20，目标 0.70。每份 Raw 有两份原始坐标和两条带标签 pLDDT 向量。默认 PDE 只有两个冻结值及各自的选择依据。 |
| 导入同一份默认 Raw | pLDDT 权重 1→2 得 1.60。pLDDT 选区换成 A1 得 0.50，PDE 保持 4 Å，目标 0.30。PDE 的 `normalize_factor` 从 20 改为 10 得 0.50。PDE 左侧改成 A1 时在导入预检退出 2，没有发布新根回执。 |
| 源请求未声明逐样本 Loss | 旧全域 pLDDT 得 0.633333。增加逐样本界面 pLDDT 查询后，冷导入同一 Raw 得 0.90。 |
| 导入显式矩阵 Raw | `search.retain_pde_matrix: true` 的源请求交付两个 `3 × 3` PDE 矩阵，各维标签独立。把 PDE 左侧换成 A1 得 `(2 + 14) / 2 = 8 Å`，目标 0.50。交换原来的左右侧得 `(16 + 12) / 2 = 14 Å`，目标 0.20。 |
| 普通 AF3，兼容归档 | 同一输入得 0.70。样本附件仍按默认 PDE 政策发布，兼容归档照原合同交付。两份 `af3_frozen_confidence` 对照的原生 sidecar 均为 0，冻结 PAE 均值均为 6 Å。 |
| 第二样本缺 PDE 列标签 | 默认留存记录第二样本不可用原因。显式矩阵留存仅保存第一份矩阵。两种情形均完成 Raw，随后 Score 拒绝必需分项。 |
| 仅完成 Raw 后中断 | 冷恢复从已发布 Raw 补齐 Score 和成员，目标 0.70。隔离的 `replicated` 设置下重新构造了一次回放对象，累计受控调用仍为一次。 |
| 请求已发出但 Raw 未发布 | 冷恢复报告 `evaluate/0` 为 `unknown`，保留 issued 记录，累计受控调用仍为一次。 |
| 历史兼容入口 | Dummy 根兼容 pLDDT 0.90，冷导入加倍权重目标 1.80，新增 0 次 Dummy 调用。加 `source: sample` 的两项旧根导入在预检报具体 Loss。历史 AF2 `folding-input/v1` 冷读恢复四个 92% CA pLDDT。历史 typed Raw 用 `NativeBindings.scores_for(..., sample_evidence=True)` 冷读得 0.70 和改权重后的 1.60，释放最后一个视图后两个临时坐标文件清理。 |

回放输入见 [configured.yaml](configured.yaml)，原生响应与 Raw 查看入口见 [replay_configured.py](replay_configured.py)，阶段、实际调用次数及回执摘录见 [configured.log](configured.log)。f102 完整命令、日志及运行目录为 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo29-configured.mKh6EGp4/`。在下文的 `cpu` 函数中绑定 `$scratch`，将回放脚本复制到 `$scratch/hook/sitecustomize.py` 并将 `$scratch/hook` 加到 `PYTHONPATH`。给容器内进程和它派生的 worker 传 `ASTROLABE_IZO29_REPLAY_EVENTS`，其值为本用例事件日志路径。`ASTROLABE_IZO29_REPLAY_ASSET_DIR` 指向含一个可读标识文件的本次回放目录。用 `configured.yaml` 替换 `dummy.yaml` 即可复核 AF3。把 `ASTROLABE_IZO29_REPLAY_STOP` 设为 `score` 或 `raw` 可在对应回执发布前中断。再次调用时清除该变量，设 `search.resume=true`，并将 `out_dir` 指向原运行的 `001_run`。

## 历史对照

历史基线为 `c88b32c`，在 f102 用已登记的 `Astrolabe_a13_schema_runtime_20261118.sif`、只读 `astrolabe-startup-deps-20261106` 和镜像内 `/alphafold3_venv/bin/python` 执行。新样本使用合成 `AGG` 或 `AG`、`G`，坐标和置信度为人工对照。每条发布路径各执行一次 Dummy 求值。回读旧 AF2 回执只消费既有的四残基 CPU writer 产物。所有查询和回读的新增预测数为 0。

## 同一份 legacy 根 Raw

从 `astrolabe run -t container_smoke --standalone dummy.yaml` 发布一个 isolated `fixed_request` 根。保留原始 `evaluate/0` issued 记录、完成 Raw、代表 PDB 和后续 Score 回执。用原始完成 Raw 设置 `root_prediction_receipt`，每次选新 `out_dir`。根目标由 `plddt` 改成 `2*plddt` 时，pLDDT 仍为 0.9，目标从 0.9 变为 1.8。源运行记录一次 Dummy 求值，导入回执和事件记录 `inference_count: 0`，导入运行中无新的 issued 文件。将同一份 Raw 用于 `source: sample` 的 pLDDT 或 PDE 时，两个配置都在预检退出，分别报告 `loss.loss_terms.SamplePLDDT` 和 `loss.loss_terms.SamplePDE`，尚未发布任何根预测回执。换成 `source: evaluation` 后，导入本身完成，后续 Score 因缺已验证的残基轴退出。串行配置也用同样的 sample Loss 做了启动对照。[CLI 回执摘录](legacy.log)

另将 Astrolabe-izo.22 留存的实际 v1 journal 复制进审查工作树，通过其原公开 `Runtime.call` 复读。返回 `folding-input/v1` 的空条件和旧代表结构，A 链 `AGGC` 的四个 CA B-factor 字段均为 92。回读前后各只有原来的一次受控 AF2 求值和构造记录。[历史回执回读](retained-v1.log)

## 同一份 typed Raw

`replay_typed.py` 通过 `make_typed_evaluator_operation` 和 `Runtime.call` 发布 Raw，另启进程从同一已完成 `predict/0` 读取。两份样本同属一个请求、复合物 `AB` 和 seed 17，使用不同的 `SampleKey`。在冷读前将 Dummy 的原始输出目录移到留存位置，读取时从 Raw 的 blob 取出样本坐标。`scores_for()` 单独只能恢复 native score envelope，两个逐样本 Loss 均提示缺 Core 样本证据。显式从 `read_typed_folding_inputs()` 恢复输入观察，按原 `SampleKey` 组回坐标和 `Metric`，经 `bind_sample_loss_evidence()` 绑定后，再调用 `LossEngine.compute_loss()`。[typed Runtime 和 Loss 输出](typed.log)

| 查同一原请求 | pLDDT 比例 | PDE 原始均值（Å）及 Loss 分项 | 目标 |
| --- | ---: | ---: | ---: |
| A 链中距 B 链 4 Å 内的位置，PDE 从该位置指向 B1 | 0.90 | 4 / 20 = 0.20 | 0.70 |
| 同选区，只把 pLDDT 权重从 1 改成 2 | 0.90 | 4 / 20 = 0.20 | 1.60 |
| 只把 pLDDT 选区改为固定 A1 | 0.50 | 4 / 20 = 0.20 | 0.30 |
| 只把 PDE 的左侧改为固定 A1 | 0.90 | 8 / 20 = 0.40 | 0.50 |
| 保持几何选区并交换 PDE 左右 | 0.90 | 14 / 20 = 0.70 | 0.20 |

首行几何选区在两个样本中分别命中 A1、A2，pLDDT 分别为 80%、100%，PDE 正向分别为 2、6 Å，反向分别为 16、12 Å。固定 A1 的 pLDDT 分别为 80%、20%，正向 PDE 分别为 2、14 Å。每个数都是两样本等权平均，PDE 再除以旧默认系数 20，目标为 `region - distance`，唯改权重一行用 `2 * region - distance`。两个样本各用不同的数组顺序，PDE 行列也不同序。兼容 envelope 的几何 pLDDT 使用代表结构给两数组统一选择 A1，得到 0.50。该 envelope 的 PDE `[3, 7]` 可按旧公式给 0.25，拿来裁剪会因数组形状 `()` 报错。

回放另外移除绑定视图中第二样本的原始坐标、单独移除其 PDE 列轴标签，两种查询均报错。坐标临时目录由绑定的实时结果持有，释放原始结果后，过滤后的复制视图仍能评分。该视图释放后目录清理。冷读、兼容查询、显式绑定和失败对照前后，Dummy 的累计事件都只有一次构造和一次求值。

## Astrolabe-izo.29 的留存政策与历史备选

采用第一项，沿用已有 PAE 文件与覆盖合同，保留旧读入口和原回执。所有必需查询缺同语义覆盖或充分原始证据时明确拒绝。重查只使用已发布证据。

| 选择 | 新签发 Raw 保留什么 | 今后可重查什么 |
| --- | --- | --- |
| **已选：保存带轴 pLDDT，PDE 默认存已声明覆盖** | 对可校验的 pLDDT 保留逐样本原始坐标、物理位置映射和带单位的一维原生值。PDE 默认保留声明的冻结结果及覆盖。用户若明确需要新任意 PDE 选区，可为新请求设置 `search.retain_pde_matrix: true` 保存 PDE 矩阵及独立两轴。 | pLDDT 在已保存域内可换选区。PDE 默认可改权重和复用同语义覆盖。保留 PDE 矩阵的请求可以重算其覆盖域内的新选区。 |
| pLDDT、PDE 均冻结 | 发布前解析已声明请求，保留每项覆盖、值或不可用原因。重查无需保留逐样本原始坐标和原生数组。 | 可改权重、复用同语义覆盖。未覆盖选区明确拒绝。 |
| pLDDT、PDE 均存足量证据 | 每个有证据的样本保存可供 Selector 使用的原始坐标、输入映射、原生 pLDDT 数组与 PDE 矩阵和各自的轴。 | 两种指标均可在已保存域内重算。坐标和数组随样本数增长，PDE 值的存储量随每样本行数乘列数增长。 |

完整 PDE 的存储成本源于选区可以把一行一列分别缩到单个位点，读出该单元。只保留配对均值无法回答这类查询。子域可显式缩小存储量，实际查询也限于该子域。建议所选档案的坐标、轴、原生值或冻结覆盖随 Raw 一起发布，并在 Raw 可重查期间一同保留。样本临时坐标可在可靠交付后立即释放，归档保留期限作为显式运行策略。已有 typed v1 逐项读其原本已交付的证据，已有 legacy 继续读原 envelope。该回放未验证真实模型的 PDE 轴、各后端的归档覆盖、配体原子档案、生产保留期或 Astrolabe-izo.3 的无 PAE 交付。

## 复核入口

以下命令从仓库根运行。f102 的镜像和依赖路径已在环境记录中登记。

```bash
evidence=$PWD/verification/evaluator_unification/izo29-raw-requery
mkdir -p outputs-izo29
scratch=$(mktemp -d "$PWD/outputs-izo29/replay.XXXXXX")
mkdir -p "$scratch/tmp" "$scratch/cache"
repo=$PWD
site=/xcf26/zpzeng/.gh_container
deps=$site/envs/astrolabe-startup-deps-20261106
cpu() {
  "$site/envs/_gh_apptainer/bin/apptainer" exec --cleanenv --pwd "$repo" \
    --bind "$repo:$repo,$deps:$deps:ro" "$site/images/Astrolabe_a13_schema_runtime_20261118.sif" \
    env PYTHONPATH="$repo:$deps" ASTROLABE_RUNTIME_ACTIVE=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TMPDIR="$scratch/tmp" MPLCONFIGDIR="$scratch/cache" XDG_CACHE_HOME="$scratch/cache" \
    /alphafold3_venv/bin/python "$@"
}
cpu "$evidence/replay_typed.py" publish "$scratch/typed"
cpu "$evidence/replay_typed.py" requery "$scratch/typed"

cli=(cpu -m astrolabe.cli.main run -t container_smoke --standalone "$evidence/dummy.yaml" --no-chdir)
"${cli[@]}" "out_dir=$scratch/source" "raw_model_results_dir=$scratch/raw/source"
source="$scratch/source/sif_container_smoke/001_run"
issued=("$source"/.prediction_workers/receipts/*.issued.json)
receipt=${issued[0]%.issued.json}.json
"${cli[@]}" "out_dir=$scratch/weights" "raw_model_results_dir=$scratch/raw/weights" \
  "root_prediction_receipt=$receipt" 'stages.default.weighted_score_expression=2*plddt'

for metric in plddt pde; do
  "${cli[@]}" "out_dir=$scratch/$metric" "raw_model_results_dir=$scratch/raw/$metric" \
    "root_prediction_receipt=$receipt" stages.default.weighted_score_expression=sampleTerm \
    "loss.loss_terms.sampleTerm._type=$metric" loss.loss_terms.sampleTerm.selector.source=sample \
    loss.loss_terms.sampleTerm.selector.identity=complex \
    'loss.loss_terms.sampleTerm.selector.expression=positions(1)'
done
```

历史回执来自 `/tmp/astrolabe-izo22-reverify.gsqxLo` 的 `retained-v1/`、`retained-af2.pdb` 和 `replay22.py`。将这三项复制到新工作目录后，运行 `cpu /path/to/copy/replay22.py legacy resume /path/to/copy/retained-v1`。

# Loss 和 Predocker 的限定标量引用：CPU 验收

基线 `aa91b35` 的调用记录只关联输入和结构，不保留按发布者读取的分数。Loss 把 `AB.DummyCPU.plddt` 当成 Python 属性链，实际报缺属性 `DummyCPU`；同一份输入的 `AB.plddt` 返回 0.65。候选在真实 evaluator 派发处、合并及后处理前，将每个复合物原有报表标量冻结到调用记录，Loss 与 Predocker 共用这一记录和解析器。

| f102 实际入口 | 结果 |
| --- | --- |
| `astrolabe run --standalone` | `AB` / `First` 初始 0.65，随后 `next._entrance` 读取当时的 First。step 0 / `Second` 重评估 0.82；step 1 Second 同分拒绝，接受门通过。相同配置改成旧 `AB.plddt` 并启用该 Loss 得到相同评估、分数及接受记录。 |
| `_evaluate_with_observability → _merge_standard_scores → LossEngine` | 相同输入 `AB` 下的两个独立 Dummy 发布者分别给 0.65 和 0.82。派发后把原始 First 分数改成 0.13、实例 alias 改名：限定读取仍为 0.65 / 0.82；旧 `AB.plddt` 及与 alias 同名的旧 `AB.First` 读合并后的 0.82。零分 `AB.Second.ptm` 仍为 0.0。 |
| `initialize_predockers → StructureProcessor.eval_condition` | 使用同一合并评估。最后接受的 Second 是 0.82，较晚拒绝的 Second 是 0.25；Predocker 没有改读较晚结果。引用、旧两段式及分数缺省的对照均可区分。显式绑定未含 First 的提案基础时拒绝，不回退到最后接受。 |
| 启动预检 + 运行期负对照 | CLI 对未定义 alias、未知复合物和 Predocker 的 PAE 限定引用退出 2；合法 Predocker 条件预演通过。真实运行入口区分未派发 alias、已派发的 Sequence 未给分、同 alias 两次调用多义、仅匹配显示名，以及非布尔条件。 |
| Mutator 原结构消费 `_structure_scores` | 已有 CPU writer 归档由 GeneratedStructureEvaluator 验证链和序列后发布。原消费者对 `Archive.structure` 和 `.Archive.structure` 都选同一路径；未改 Mutator。 |

只验证交接、配置和判定。没有启动模型或安装软件，不使用 GPU；不把 Dummy 数值当科研分数，也不更改科学默认、PAE、采样或 Predocker 生命周期。不据此承诺精确恢复，或在普通单 stage 中调度多个 evaluator。

## 重跑入口

配置：[qualified-score-reference.yaml](qualified-score-reference.yaml)。在目标工作树根执行，输出使用新的临时目录。

```bash
E=$(mktemp -d /tmp/astrolabe-qualified-reference.XXXXXXXX)
H=/xcf26/zpzeng
EXT="$H/.gh_container/envs/astrolabe-startup-deps-20261106"
PY="$H/miniconda/envs/alphafold3/bin/python"
CASE=verification/evaluator_unification/qualified-score-reference.yaml
export PYTHONPATH="$PWD:$EXT" ASTROLABE_RUNTIME_ACTIVE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m astrolabe run --standalone "$CASE" --no-chdir -- \
  "out_dir=$E/out" "raw_model_results_dir=$E/raw" > "$E/run.stdout" 2> "$E/run.stderr"
jq -c '[.assessments[] | [.step,.stage,.kind,.accepted,.weighted_score]]' \
  "$E/out/qualified_reference/001_run/execution_audit.json"
# 宿主解释器缺 ProDy；同一 CPU 上用已登记 a13 运行含 Mutator 消费的对照。
ARCH=/tmp/astrolabe-evaluator-main-merge.6e59Pl
"$H/.gh_container/envs/_gh_apptainer/bin/apptainer" exec --cleanenv --no-home \
  --bind "$PWD:$PWD:ro,$E:$E,$EXT:$EXT:ro,$ARCH:$ARCH:ro" --pwd "$PWD" \
  --env "PYTHONPATH=$PWD:$EXT,ASTROLABE_RUNTIME_ACTIVE=1,CUDA_VISIBLE_DEVICES=-1,JAX_PLATFORMS=cpu,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,PYTHONDONTWRITEBYTECODE=1,MPLCONFIGDIR=$E/mpl" \
  "$H/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif" \
  /alphafold3_venv/bin/python -u verification/evaluator_unification/qualified-score-reference-replay.py "$E" \
  > "$E/replay.log" 2>&1
```

实测回执：f102 `/tmp/astrolabe-qualified-reference.D3BuR8aR/`。基线见 `before.log`，正/反例见 `audit-comparison.log`、`final-replay-a13.log` 和 `{unknown-alias,unknown-oligomer,unsupported-predocker,valid-predocker}.stderr`；限定值轨迹实际读取和保存的配置在 `out2/qualified_reference/001_run/config.yaml`，发布者和 assessment 见同目录 `execution_audit.json`。

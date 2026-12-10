# 多 Evaluator：来源、分母和失败（ae871673 上的独立工程回归）

入口仍是 `astrolabe run`。阶段的 `evaluator: [E1, E2]` 固定预期来源。
实测的原生路径是 **ESMFold1 / esmfold_3B_v1 / in_process / CUDA**；
同类 Dummy 只用于 CPU 控制。两类不能混用。保持每个模型的原生样本归约，
再对同对象、同定义、同单位的预期来源等权。不要按成功成员数重算均值。
E1 和 E2 的原生样本分别属于自己的 alias，不合成一个样本或一份坐标。
缺一个预期来源时，均值不可用；仍可读取幸存来源的限定值。

默认每个成员都是必需的。`stages.default.optional_evaluators: [E2]` 表示
**仅此阶段**的 E2 可以在确认执行失败且无必需下游依赖时缺席，不是禁用 E2。
至少保留一个必需成员。活动的整体 Loss、引用 E2 的表达式和不能证明独立的
阶段转换均不能跳过其失败。本次可对账的执行故障仅限同步 Dummy 要求创建输出目录、
操作系统返回该路径的 FileExistsError、且该路径实际是普通文件。单个可选成员的已确认失败在日志和来源归约记录中保留；
不是一次候选拒绝。构造失败、取消、失联、未分类异常或完整原生捕获请求不降级。
ESMFold2、隔离式精化 worker、proposal-batch slot、需要选区/样本 Loss、
结构后处理和冻结置信度不在最初单根验收的放行范围内。普通单槽的后续原生资格见下文。

## 输入和结果

证据目录 `/tmp/zpzeng/evaluator-1210-evidence`，主机 f102.hn.org。
科学输入是 1 个初始候选、A=ACDE、请求 seed 71，E1/E2 各 1 次前向，无提案。
GPU1 RTX 3090、单 worker、显存预留 23500 MiB，领取时空闲 24125 MiB。
新 run `8f36322246ac454c8414fa672cf49f11`，attempt
`187db8c32035480e9371229c9d8504e0`，登记到验证交付 125.393 秒。
与历史 run 和历史 unknown 无执行关联。冻结的 SM86 ESMFold1 SIF、原生模型设置、
三份 checkpoint 的只读绑定、实际解释器和 donor 依赖见 runtime.json；
启动入口和源树见 hosts.json。未更换权重或修改分数定义。

- 同一实际请求 `122d1a39-db35-40d5-b09b-a9202b81b25c` 的两个
  `SampleKey(native_id='prediction', seed=None)` 各有自己的 producer 和坐标。
  seed 71 属于输入，不补为样本级 seed。pLDDT 两来源及普通搜索的 P、weighted_score
  均为 0.5831782913208008；pTM 两来源及均值为 0.01603771559894085。
- 独立 CPU 进程按 delivery manifest 的 native_path 重建目录布局，从原交付的
  32 个文件冷读。去掉 E2 重新归约，不重新推理：pLDDT/pTM 均 missing，
  E1 的简写和 producer/request 限定读取均不变，E2 读取报 unavailable。
  用 serial configured refinement 的实际 measurement 入口处理该原生回复，
  P 和 pTM 分别得到上述两个数。传入不一致的 Loss 请求 ID 被拒绝。
- 普通搜索与串行 Beam 均另跑了真实 CPU Dummy 工厂、一个根、无子候选。
  两个控制值 0.65、0.85 ⇒ P=0.75；P+A.E1.plddt−A.E2.plddt=0.55。
  E2 向已经存在的普通文件建目录导致 FileExistsError；仅引用 E1 时，显式
  可选 E2 缺席，两入口均得到 0.65。必需 E2、引用 E2、依赖整体 P 三种普通入口
  都以非零退出，未发布拒绝分或缩分母。必需/可选 focus 输入条件分别拒绝
  或逐成员留下 skip receipt；这是输入条件资格，不是模型成功的证明。
- Uplift 的公开 catalog 判定为 non_coordinate_outputs；受管 structset 入库
  1 个批次、0 份可选结构、0 个受管分数。成员 PDB 来自原生 Scores 冷读，
  不冒充 Uplift 交付的坐标清单。

## 命令与证据

以下变量取本次实际路径。所有 GPU 证据均来自**上述唯一新 run**。GPU 命令
仅作来源说明，不可对历史或本次 OUT 重投。

```bash
W=/tmp/zpzeng/worktrees/arch-remaining-evaluator-1210
P=/tmp/zpzeng/evaluator-1210-evidence
PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
D=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
AP=/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin
rtk proxy env PATH="$AP:$PATH" TMPDIR="$P" uplift run astrolabe --input "$P/01_esmfold1.yaml" --output "$P/uplift" --config "$P/hosts.json" --astrolabe-runtime-config "$P/runtime.json" --backend local --devices 1 --jobs 1 --results all --keep-worker-attempts --task-memory-mib 23500 --gpu-admission shared --gpu-admission-wait no-wait --wait 0 --format jsonl
rtk proxy uplift status "$P/uplift" --tasks --json
rtk proxy uplift status "$P/uplift" --attempt 187db8c32035480e9371229c9d8504e0 --json
rtk proxy uplift catalog "$P/uplift" --json
rtk proxy structset catalog init --store "$P/structset.sqlite" --json
rtk proxy structset ingest uplift "$P/uplift" --batch ESMFold1-group-ACDE --store "$P/structset.sqlite" --json
# Cold input consists only of delivery.all.files entries under native_scores,
# linked from their delivered paths under cold-input/<original native_scores relative path>.
for t in 04_read 05_measure 06_conditions; do
  rtk proxy env TMPDIR="$P" CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W:$D" "$PY" "$P/$t.py"
done
for t in 02_control optional dependent mean required; do
  rtk proxy env TMPDIR="$P" CUDA_VISIBLE_DEVICES= PYTHONPATH="$D" ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$P/$t.yaml" --no-chdir out_dir="$P/final/$t" raw_model_results_dir="$P/final/raw-$t"
done
for t in 03_refinement refinement_optional; do
  rtk proxy env TMPDIR="$P" PATH="$AP:$PATH" CUDA_VISIBLE_DEVICES= ASTROLABE_RUNTIME_CONFIG="$P/runtime.json" "$W/scripts/astrolabe" run --standalone "$P/$t.yaml" --no-chdir out_dir="$P/cpu-sif/$t" raw_model_results_dir="$P/cpu-sif/raw-$t"
done
for t in 01_esmfold1 unsupported unqualified daemon mixed invalid-optional isolated implicit-loss unqualified-ref; do
  rtk proxy env TMPDIR="$P" CUDA_VISIBLE_DEVICES= PYTHONPATH="$D" ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$P/$t.yaml" --dry-run --no-chdir
done
rtk proxy "$PY" "$W/scripts/validation/architecture_ratchet.py"
rtk git -C "$W" diff --check
```

| Gate | 状态及证据（路径相对上述证据目录） |
|---|---|
| A1/A2/B4/C6/D1/D2 | PASS，限上述 backend、对象和消费者。cpu-baseline.log 为旧门禁；negative.txt、conditions.log、final-*.log、sif-*.log 记录实际生效或拒绝。 |
| A5/D6/E3 | PASS，限来源归约、请求/候选身份与缺成员冷读；不涉及 cache 加速。final-04_read.log、final-05_measure.log、cold-input/native_scores/receipt.json。 |
| B1/B3/F1/G1/G2 | PASS，审查旧分支 1cccbe39、fbc109f5 及 4o9.1/.5/.6。StageManager、既有 lazy factory、EvaluatorGroup、Scores 和 LossEngine 共用原入口；未复制 search loop。 |
| C3/G4/E7 | PASS，限此卡即时准入及非坐标批次登记。attempt.json、status.json、catalog.json、library-ingest.json。 |
| F3/F4/G6 | PASS，按独立工作树验收，未改共享台账；命令、失败和边界如上。ratchet311.log。 |
| F5/G3 | PASS：原生根评估、冷读、来源缺失、独立可选失败及下述 CPU 外层终态。1bb91f9d 的 FAIL 证据仍在 final-required.log、final-dependent.log、final-mean.log。 |
| F6 | PASS：两个 prediction operation 仅新增 ConfirmedMemberFailure 这一种终态异常，未改 Runtime、registry、预算或 proposal supply。 |
| G5 | PASS：串行精化的 failed/unknown 冷开均不重新派发；普通进程内模式只支持冷读摘要，对多来源 resume 派发前拒绝。真实断连、GPU 故障及历史 unknown 的恢复未验证。 |
| 其余 | N/A：未修改其他后端、模型、权重、种子、优化、并发/性能或安装；未执行分子优化、单位测试或哈希测试。 |

宿主 CPU 环境缺 torch，直接使用它的 Beam 调用未通过（final-03_refinement.log）；
CPU Beam 实际通过的是同一代码和输入的受支持 SIF（sif.rc）。本次没有在 GPU
上执行 Beam、缺成员故障注入或第二个候选。GPU 证据属于 canary 时的生产者；
之后的失败策略与绑定收紧用同一份真实原件和 CPU 正反对照验收，不是第二次原生前向。

## F5/G3：成员失败不等于结果回执写入失败

增量基线 `1bb91f9d`，证据目录是上文 P 下的 `08_terminal`。沿用同一
A=ACDE、seed 71、一个根、无提案。普通 CLI 用上述宿主 Python 3.11 与 donor，
串行 Beam 用同一 SIF 里的 CPU（CUDA_VISIBLE_DEVICES 为空）；没有 GPU 调用。
没有把 ESMFold 或 daemon 的文件异常猜成已完成的失败；也没有放开集体恢复、
修改模型、断连判定或未知尝试的重发规则。

| 实际 CLI 输入 | 原故障、外层状态、是否提交候选 | 冷重开 |
|---|---|---|
| ordinary-required / ordinary-mean | E2 试图把现有 02_control.yaml 当目录；必需 E2 或整体 P 依赖 E2。两者 execution.json 中 prediction 和 initial 均 failed，保留原请求、alias 和 FileExistsError；0 assessment、0 advances，无 scores.csv。 | 新进程冷读原 execution.json。ordinary-required 显式请求在原 OUT 以 recovery.resume 打开：exit 2，原多来源恢复门禁拒绝，0 Core 调用。process_lifetime 不是 durable，不能用重新启动一个新 run 冒充续跑。 |
| serial-required / serial-dependent | 同一文件冲突；后者把 E2 标为可选，但目标直接读 A.E2.plddt。两个独立 run 的 prediction attempt 均 failed、无 result，也无评分或候选提交。 | search.resume=true，两者均抛 RecordedFailure，错误带原 E2 请求。各自 prediction slot 和状态不变，evaluation_started 原来 1、冷开后仍为 1。 |
| serial-receipt | 两个成员各完成一次真实 CPU Core 调用。只有在写 **RawPredictionReceipt** 时，目标 codec 目录是普通文件，触发 NotADirectoryError。外层 prediction 为 unknown、无 result、无评分。 | 同一目录再次 resume 仍为 OutcomeUnknown；evaluation_started 仍为 1，无新 Core 调用。这里不是一次 E2 失败。 |
| optional | 同一 E2 文件冲突，但只有独立的 A.E1.plddt 被消费。 | 一次运行成功，1 个 assessment，实际 weighted_score 为 0.65。没有把缺席的 E2 变成成功样本。 |

attempt 身份以 **输出根 + slot** 区分；不同根的同名轮次不互作重试。
`before-cold.txt`、`receipt-before.txt`、`after-cold.txt` 来自公开
`Runtime.inspect_attempts`、execution.json 和 01_evaluations.jsonl；对应
`cold-*.log` 保留原生异常。`native-cold.log` 用前一轮真实原件读取成员、均值
及缺 E2 对照，不是本次新推理。

复现命令如下（W、P、PY、AP、D 同上；只在新的工程输出根运行首次调用）。
普通与串行负例首次退出码 1，冷开串行退出码 1 为原 failed/unknown fence，
独立 optional 正例退出码 0。故障设置和每个有效 YAML 均保留在 E 中。

```bash
E="$P/08_terminal"
export TMPDIR="$E" CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W:$D" PATH="$AP:$PATH"
for t in ordinary-required ordinary-mean; do
  rtk proxy env ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$E/$t.yaml" --no-chdir out_dir="$E/out" raw_model_results_dir="$E/raw-$t"
done
for t in serial-required serial-dependent; do
  rtk proxy env ASTROLABE_RUNTIME_CONFIG="$P/runtime.json" "$W/scripts/astrolabe" run --standalone "$E/$t.yaml" --no-chdir out_dir="$E/out" raw_model_results_dir="$E/raw-$t"
done
# Sets the native documented directory storage mode for this fresh run only.
# After CLI allocates its run directory, create a regular file at the raw-reply
# codec directory before Scores are returned. Never edit existing records.
rtk proxy "$PY" "$E/02_block_raw_receipt.py"
rtk proxy "$PY" "$E/01_inspect.py" ordinary-required ordinary-mean serial-required serial-dependent serial-receipt
t=ordinary-required
rtk proxy env ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$E/$t.yaml" --no-chdir out_dir="$E/out/$t/001_run" raw_model_results_dir="$E/raw-$t" ++recovery.mode=durable ++recovery.resume=true
for t in serial-required serial-dependent serial-receipt; do
  profile="$P/runtime.json"
  if [ "$t" = serial-receipt ]; then profile="$E/directory-runtime.json"; fi
  rtk proxy env ASTROLABE_RUNTIME_CONFIG="$profile" "$W/scripts/astrolabe" run --standalone "$E/$t.yaml" --no-chdir out_dir="$E/out/$t/001_run" raw_model_results_dir="$E/raw-$t" ++search.resume=true
done
rtk proxy "$PY" "$E/01_inspect.py" ordinary-required ordinary-mean serial-required serial-dependent serial-receipt
rtk proxy "$PY" "$P/04_read.py"
rtk proxy env ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$P/optional.yaml" --no-chdir out_dir="$E/out" raw_model_results_dir="$E/raw-optional"
rtk proxy "$PY" "$W/scripts/validation/architecture_ratchet.py"
rtk git -C "$W" diff --check
```

## 普通 MCMC 的单个 staged ESMFold1 group slot

基线 `919ae4ed`，复用 `1db5e9f5` 的 group/member 同槽绑定；不改 supply、
缓存或成员失败分类。只放行两个必需的原版 ESMFold1（in_process CUDA）、
一个普通 unordered MCMC substitution mutator、无结构引用、无 Predocker、
count=dispatch_count=1、prefetch=false。消费已 staging 的当前 slot **不**等于支持
提前准备 sibling。普通多来源 recovery、isolated refinement、eager native dispatch、
ESMFold2 和混合模型的原门禁不变。

[实际输入](02_esmfold1_staged_slot.yaml)：A=ACDE，请求 seed 71，一个 repeat，
一次初始化和至多一个 MCMC 子候选，编辑预算 1。没有活动 Loss；目标恒为 0，
pLDDT/pTM 仅作观测。新 OUT，不重试历史样本。
此前根 run `8f36322246ac454c8414fa672cf49f11` 提交前已确认 terminal / delivered。
本次 Uplift run `9eb90b549684466bb06fd31a6fa99d61`，唯一 attempt
`42f8690c5bb343cdb20870b600e1759e`，1/1 delivered，0 failed、0 unknown。
f102 GPU1 RTX 3090 shared/no-wait，领取时空闲 24125 MiB，预留 23500 MiB，
worker=1，实际 proposal buffer size=1。相同 SIF 和三份只读原权重；
登记到验证交付 125.09 秒，这是本次成本，不是性能比较。

| 实际 step | 候选 | 两来源各自 pLDDT / pTM（fraction） | 记录 |
|---|---|---|---|
| 0 | ACDE | 0.5831782913208008 / 0.01603771559894085 | 根，2 次成员 Core 前向 |
| 1 | VCDE | 0.6018943023681641 / 0.012080766260623932 | 1 个同父 slot，2 次成员 Core 前向；不是新的接受态 |

step 1 的组只完成一次。冷读通过以下 **ID 连接**，不按数值相同或数组次序猜配对：

- slot `0ac89ae83c428004b02feb63`；供给的 candidate identity
  `e875e7f64e0160ecfc811035b016417a342c210e77a817f47f662ad7490bca54`。唯一
  handoff 的 ready_slots、dispatch_capacity、configured_dispatch_count 都是 1。
- group request `411c5dd4-4a23-46c6-97e4-eb443e435059`；打分 owner 绑定的
  正式 Candidate `e23f4617aa7c6dc48a374a2762418d56e9952ac288e69914f1e146ffe4ed47a8`。
  供给层的提案身份与正式 Candidate ID 不互相替代。
- E1 的本运行 invocation 为 `evaluation-000003`，E2 为 `evaluation-000004`。
  两者都记录上述 slot、同一输入身份和同一个 group request；两个 Core 均实际返回
  各自的 `SampleKey(native_id='prediction', seed=None)`。71 是请求 seed。
- 独立的无 GPU 进程读取公开 delivery manifest 指定的 execution_audit、info.log、
  step proposal、readiness 和 scores.csv。审计的 group_slots 保存已绑定 Scalars 的
  producer、单位、归约、候选/请求与实际值；这不是恢复用的 Scores checkpoint。
  逐成员的值与各自的 assessment record 一致；两来源等权均值与输出 CSV 一致。
  Uplift 将本 run 列作 non_coordinate_outputs，structset 已同步任务、0 份受管坐标。

**命令和证据。** W/P/PY/AP/D 同上；E=`$P/09_native_slot`。`01_native.yaml`
为本节保存的输入。`verified-step1.json` 中有完整 invocation ID、样本、候选、父本、
输入身份、group 及成员数值。下面的 GPU 命令仅作来源说明，不应对该 OUT 重发。

```bash
E="$P/09_native_slot"
rtk proxy env TMPDIR="$E" PATH="$AP:$PATH" uplift run astrolabe --input "$E/01_native.yaml" --output "$E/uplift" --config "$P/hosts.json" --astrolabe-runtime-config "$E/runtime.json" --backend local --devices 1 --jobs 1 --results all --keep-worker-attempts --task-memory-mib 23500 --gpu-admission shared --gpu-admission-wait no-wait --wait 0 --format jsonl
rtk proxy uplift status "$E/uplift" --tasks --json >"$E/status.json"
rtk proxy uplift status "$E/uplift" --attempt 42f8690c5bb343cdb20870b600e1759e --json >"$E/attempt.json"
rtk proxy uplift catalog "$E/uplift" --json >"$E/catalog.json"
rtk proxy env CUDA_VISIBLE_DEVICES= "$PY" "$W/verification/evaluator_unification/03_read_staged_group.py" "$E/status.json"
rtk proxy structset ingest uplift "$E/uplift" --batch ESMFold1-ACDE-staged-slot --store "$P/structset.sqlite" --json
for t in 01_native 03_eager 04_prefetch 05_recovery; do
  rtk proxy env TMPDIR="$E" CUDA_VISIBLE_DEVICES= PYTHONPATH="$D" ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$E/$t.yaml" --dry-run --no-chdir
done
rtk proxy env TMPDIR="$E" CUDA_VISIBLE_DEVICES= PYTHONPATH="$D" ASTROLABE_RUNTIME_CONFIG="$P/cpu-runtime.json" "$W/scripts/astrolabe" run --standalone "$E/01_native.yaml" --dry-run --no-chdir ++mutator.mutator_terms.MCMC.mode=indel
rtk proxy env TMPDIR="$E" PATH="$AP:$PATH" CUDA_VISIBLE_DEVICES= ASTROLABE_RUNTIME_CONFIG="$E/runtime.json" "$W/scripts/astrolabe" run --standalone "$E/02_control.yaml" --no-chdir out_dir="$E/cpu" raw_model_results_dir="$E/raw-cpu"
rtk proxy "$PY" "$W/scripts/validation/architecture_ratchet.py"
rtk git -C "$W" diff --check
```

A2/A3/A6/B1/B3/B4/C3/C6/D6/E3/E7/F1/F3–F6/G1/G4/G6 **PASS，仅限上述输入和边界**：
preview.rc / final.rc（原配置 0，eager、prefetch、recovery、indel 各 2），
CPU 控制（0.65 和 0.85，均值 0.75），原生 status.json / attempt.json、
verified-step1.json、library-ingest.json 与 ratchet.log。C5 和端到端优化比较 N/A。
没有验证多步 native prefetch、跨进程恢复、并发或其他模型，没有将 CPU 对照计作
原生样本，也不包含父分支的 mkdir 故障来源修正。

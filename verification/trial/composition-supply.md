# Mutator / Predocker / Runtime CPU 交付记录

Owner：`codex/arch-six-mutator`，工作树 `/tmp/astrolabe-six/mutator`，基线 `7aa2924`。
2026-12-04，f102，使用环境登记中的
`/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif`，
解释器 `/alphafold3_venv/bin/python`，空 `CUDA_VISIBLE_DEVICES`，OMP/OpenBLAS 各 1。
没有新建环境、子代理、GPU 作业、模型权重下载、unit test 或 hash test；没有修改
其他工作树、`vendor/protenix`、Evaluator score 类型或 Beads 状态。

## 实现与任务边界

| 任务 | 本分支交付 | 尚未认证／集成依赖 |
| --- | --- | --- |
| `Astrolabe-8pm.4.1` | `Mutator._mutate_steps` 和 batch `_adapter` 共用 `mutation_structure_input`；先准备并核对 Predocker 交付，再进入 native 特征准备。已准备输入支持实际装配过滤；同作用域再次请求不再抽一次池。MCMC 不再丢弃已有 `predocker` 参数。 | AllAlanine、实际 LigandMPNN 特征入口已验证；其他原生 Predocker/Mutator 仍需各后端验收。 |
| `.4.2` | 审计实际消费者，删除无人调用的单路径 runner、按类名挂接函数，以及 delivery 外壳六项重复/无读取字段；不增加 revision/role/alias 层。 | `StructureReference.role/name` 和 `DerivedStructure.detail` 尚无控制行为读取方；位于共享 Evaluator 证据类型，遵守本任务禁止修改该类型的边界，交其 owner 清理。不是宣称所有元数据已清完。 |
| `.6.1` | 显式 `sequential` 默认剩余预算；`pool` 按实际供给数量和声明熵/父 pLDDT 加权。确定的联合方案条件熵 0，不因缺概率行排除；每抽保留选择和 RNG，重复候选按 draw 计数。旧 stack/unordered 默认保持。 | 实测 MCMC/XMix；未运行原生 vdM 库、DPLM、MPNN 推理、联合坐标生成或 PTM/共价化学。vdM `sample_bank` 等原先仅能 stack 的 profile 仍仅支持 stack/sequential，没有扩大未验证能力。 |
| `.6.2` | 现有 `TrajectoryProposalSupply` 提供最多 count 个 ready draw；`ready_draws` 由实际消费端读取。已有 ready draw 直接走游标；只在空池、父态/阶段/证据/输入失效时补货。prefetch 至多一个原 owner 的 pending batch；dispatch_count 限制原 Evaluator lookahead。 | 不新增 scheduler，不声称 GPU 吞吐提升或总内存有界。prefetch 仍在最后一个有效 draw 发出后启动，count 不是原生运行总请求配额。|
| `.7.2` | 检查实际 SQLite attempt 字段的恢复/对账读取方；completed/failed 重用前核对 RNGReceipt 的 before/protocol，再恢复 after。未知状态不能当 reserved 重新执行。prefetch 错误用共享异常链分类。 | 未扩展自动重试或 exactly-once。终态失败的原生 resolver、显式 linked retry 仍由既有执行 owner 管理，本次未做原生终态 reconcile/重试验收。 |

`require_verified` 原函数会调用 `Future.result()`，但基线未将它接入消费路径；
本次把它改为只检查已完成 future 后接入 stage_next。故不能把本次称为消除了一个已经实测的
基线卡顿。实际证明的是：合法同父 ready draw 不调用 producer；观察到后台失败立即立 fence，
尚未完成时不在这个检查中等待。

## 可复跑入口与结果

正式证据根 `/tmp/astrolabe-six/mutator/output_arch_mutator/` 被 gitignore，未提交运行产物。
所用任务为本目录的 `composition.yaml`：seed 17，A/B 固定两端并共享 5 个可变位点，
两个 alias 分别选择其中一个共享位点，阶段总预算 2；MCMC 允许 W，XMix 允许 Y/R。
Sequence 不预测结构，Dummy 的 pLDDT 是显式 CPU 控制值，不是模型观测。

在工作树运行：

```bash
runtime=/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer
image=/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif
source_path=/tmp/astrolabe-six/mutator
"$runtime" exec --bind /xcf26,/tmp --env CUDA_VISIBLE_DEVICES= \
  --env "PYTHONPATH=$source_path" --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  "$image" /alphafold3_venv/bin/python verification/trial/composition_replay.py \
  "$source_path/output_arch_mutator/new-replay"
```

该脚本实际调用 `python -m astrolabe run --standalone ... --no-chdir`；proposal 场景添加
`--proposal-only`，其余走完整 Trial。每例把原 CLI 命令写入 `command.txt`，
保留生效配置、provenance、原生请求 trace、原始日志和 SQLite 的只读转储。
子进程 cwd 位于证据目录，依赖只有显式任务文件、声明的源码路径和已登记 runtime。
可用 `--cases` 限定场景，用 `--inspect-only` 对已有输出重新做实际内容核对。

| 场景／产物 | 真实结果 |
| --- | --- |
| `final/sequential/` | CLI 0；4 draw、1 唯一候选、2 次实际 daemon 请求。XMix 的 before_sequences 等于 MCMC 的输出；总编辑 2，共享投影一致，固定两端不变。 |
| `final/pool/`、`final/pool-repeat/` | 各 CLI 0；4 draw、2 唯一候选、各 2 次请求。候选内容、每抽记录、本地 RNG 前后状态完全相同；不是比较文件 hash。 |
| `final/pool-confidence/` | CLI 0；严格 parent_plddt 路径从 DummyCPU 的实际 per-protomer 数组读取值。与 entropy 场景分开，不混成模型置信度结论。 |
| `final/trial-sequential/`、`final/trial-pool/` | 各 CLI 0；父修订均 0，步骤 1–4 消费 `(supply_step,draw)=(1,0),(1,1),(1,2),(1,3)`。各 2 次 Mutator 请求、5 次评价、5 条 assessment（含根）。pool 使用 dispatch_count=2，仍只有四个 Trial 候选；实际 Evaluator 输入逐项等于派发回执。 |
| `final/prefetch/` | CLI 0；count=1，4 次真实请求、5 次评价、5 条 assessment；无步骤 5 的额外预取。12 个 Runtime attempts 均 completed。 |
| `final/predocker/` | CLI 0；Dummy 写控制结构，真实 AllAlanine 先变换，随后 1 次 MCMC 请求供 4 draw。 |
| `final/predocker-missing/` | CLI 2；Sequence 无结构，准备边界拒绝；0 次 Mutator 原生请求，无 proposals.json。 |
| `final/predocker-bypass/` | CLI 2；`predocker_fault.py` 只把已完成变换的交付路径换回源路径，保留真实 record；公共 CLI 的准备边界拒绝，0 次 Mutator 请求，无 proposals.json。 |
| `commands/prefetch-predocker.log` | 公共 CLI 启动预检退出 2，明确拒绝 step-dependent Predocker 与 CPU prefetch 的不支持组合；未进入评价或模型调用。 |
| `intake/intake.json` | 真实 `LigandMPNNMutator.prepare_mutation_input` 的 pdb_path 为 AllAlanine 派生坐标；源路径未改；AB 只准备一次，显式忽略的 BA 未执行 Predocker。没有加载序列模型。 |
| `replay2/trial-accept/` | 第 1 步接受；下一步 parent_revision=1，从新 supply_step=2 的 draw 0 开始；没有继续旧父的后缀。 |
| `stage/` | CLI 0；第 1 步 Sequence mutation 被拒，同步 DummyCPU 阶段重评估在 step 1 单独入账并进入 retry。6 次评价、6 行 scores（step 1 两行），四个 mutation attempt；parent_revision 仍 0，步 2 从新阶段批次 draw 0 开始。 |

`final/receipt-inspection.json` 核对实际序列、共享位点预算、固定端、供给游标、Evaluator 输入、
请求数、池权重和固定 seed 的 RNG 内容。`final/runs.json` 记录 10 例全部预期退出；负例的
退出 2 是拒绝证据。早期 `replay1/` 的嵌套 override 写法错误、`replay2/` 对负例退出码
预期错误及其脚本退出 1 均保留，不算产品成功或模型失败，也没有删去失败日志。
最终检查保持原 `next_draw >= len(draw_attempts)` 的耗尽边界（`ready_draws <= 0`），
之后再次运行 `post-review/trial-pool/`：CLI 0，真实 2 次请求、5 次评价和同父 draw 0–3
内容核对通过。语法解析、46 行 Gate 状态和新增链接检查见 `docs-check.json`；
`git diff --check` 通过。`cleanup-inspection.json` 按实际 CPU owner PID/epoch 检查退出。

### Runtime 终态复用与 unknown fence

`runtime_cut.py` 通过真实 Runtime 写入 completed 后、交给 Trial 前中断，退出 86。
原生 batch 已完成 2 次 CPU 请求。随后用普通 `python -m astrolabe run`，相同任务、
seed、pool 模式和 raw 路径，`out_dir` 指到原 `cut/mutator_composition/001_run`，
显式 `recovery.mode=durable`、`recovery.resume=true`；退出 0，**0 次新原生请求**，
四个 Trial 候选及评分完成。它实际走 completed-result + RNG 的复用读取方。

unknown 回放复用现有 `prefetch/inject.py --request-ms 0 --evaluate-ms 0 --withhold-reply 2`，
向其转发真实 `run --standalone verification/trial/prefetch/task.yaml --no-chdir`，
开启 prefetch 和 durable recovery。它扣留第二个已经由 daemon 真实返回的回复，
原 run 退出 1、共 2 次请求；普通 CLI 恢复仍退出 1，**0 次新请求**。
SQLite 保留 completed 根/首批及 unknown prefetch/第二次 refill，不自动重投。
原始日志为 `commands/{cut,cut-resume,unknown-final,unknown-final-resume}.log`，
请求 trace 为同名 `*-requests.jsonl`，只读内容对账见 `recovery-inspection.json`。
断点复用不表示外部程序 exactly-once。

`dispatch-control.json` 另把这条 dispatch_count=1 的中断恢复轨迹和 final 中
dispatch_count=2 的轨迹对照：相同任务/seed/count/位点预算下，四个有序候选、实际原生
seed、composition RNG 前后内容和科学 assessment 列相同。它隔离派发宽度的行为，
不提供未中断的延迟或性能对照。

阶段对照使用上述 runtime 的真实 CLI、`composition.yaml` 加现有 `prefetch/stage.yaml`，
override 为 `mutator.proposal_batch.mode=pool` 和 `++stages.retry.acceptance_gate=1==1`；
生效配置、step 回执和重复 step 行都保留在 `stage/mutator_composition/001_run/`。

## 保留字段与真实读取方

delivery 外壳删去重复的 operation/input_role/step/总 status/request_id/generation；
记录仍由 `PredockerInvocation.publish` 写入已有 DerivedStructure，不新造镜像合同。

| 字段 | 读取方／改变的行为 |
| --- | --- |
| operation、assembly、input_role、status | `mutation_structure_input` 核对配置 alias 顺序；`verify_delivery` 按装配、角色及 success/skipped/fallback 决定是否可消费；不是只看路径非空。 |
| source_path、input_coordinate | 准备边界核对当前输入和上一步输出，验证来源坐标；错误来源或已被改写的来源拒绝。 |
| output_path、output_coordinate | `PredockerResult.verified_paths`、Mutator 输入准备、`verify_score_structure_inputs` 验证实际读取坐标。 |
| references.coordinate | `PredockerInvocation.apply` 及新准备边界验证实际引用坐标。 |
| receipt、native_receipt | `DurableTrajectory.predocker` 把实际 sidecar 放入 DataStore，恢复时核对原 sidecar；坐标状态恢复与原始 Native receipt 保留各自职责。 |
| references.role/name、DerivedStructure.detail | 仅标注/诊断，目前没有控制行为消费者；共享证据类型 owner 待清理，未假造读取方。 |

实际 SQLite completed attempt 的 11 项字段全部保留，有以下现存读取方；error 仅失败/未知时出现。

| Runtime attempt 字段 | 实际读取方 |
| --- | --- |
| binding | `_call_owned_slot` 拒绝同 work/call 的异输入或异组件；`_reconcile_owned` 核对原生终态证明。 |
| component | reconcile 选择注册的原生 resolver；`native_flow._write_execution_summary` 逐组件报告。 |
| boundary | `_call_owned_slot` 从已保留 attempts 计算付费预算；不是按成功结果扣费。 |
| status | completed 复用、reserved 可发送、issued/unknown 禁止重发、failed 还原 RNG 后报告原失败；未知 status 明确 ContractConflict。 |
| key | `Runtime.attempts(work_id)` 恢复 CallKey/work/named_round；不是 accepted revision。 |
| request | `native_refinement_runtime` 的真实 resolver 核对原请求和终态 receipt；`refinement_finalization` 验证可交接来源。 |
| references、inputs | `refinement_finalization` 在接受来源 journal 前读取所有实际引用和 input manifest；不能用 request hash 替代来源证据。 |
| before、rng | reserved 续发还原 before；`_terminal_rng` 核对 RNGReceipt 的 before/科学合同，再恢复 after；reconcile 同样核对并读取终态 RNG。 |
| result | completed 使用组件 codec 交付冻结原结果；reconcile 与 finalization 验证其可读性。 |
| error（可选） | failed 复用的 RecordedFailure、终态执行摘要；unknown 不把诊断文字当终态证明。 |

work 的 entry/payload/rng 由 `bind`、`work_entry` 读取以重入同一 Trial；checkpoint 由
coordinator 和 DurableTrajectory 的实际 load/restore 消费。meta 的 contract 用于拒绝异科学配置。
没有给 Runtime 再加审计镜像、revision、alias 或假想 retry 字段。显式原生 retry 仍由已有
`branch_owner._restore` 读取递增 attempt，保存原 attempt 回执并核对 charge token；
issued/unknown 不进入该重试分支。本次没有扩展其语义或宣称运行过真实 linked retry。

## Gates 和未验证边界

逐项状态见 [composition-gates.tsv](composition-gates.tsv)。PASS 仅限表中 CPU／内容检查范围。
共享 evidence label 清理、真实 vdM/MPNN/Proton/RFD4 生成、GPU、PTM/共价化学、跨后端科学
等价、原生终态失败 reconcile/linked retry 与生产吞吐仍 pending。没有用配置预演或这组
MCMC/XMix 控制运行代替这些验收；不关闭 Beads，不推送或合并其他分支。

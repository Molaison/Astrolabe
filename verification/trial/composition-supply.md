# Mutator / Predocker / Runtime CPU 交付记录

Owner：`codex/arch-six-mutator`，工作树 `/tmp/astrolabe-six/mutator`，基线 `7aa2924`。
2026-12-04，f102，使用环境登记中的
`/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif`，
解释器 `/alphafold3_venv/bin/python`，空 `CUDA_VISIBLE_DEVICES`，OMP/OpenBLAS 各 1。
没有新建环境、子代理、GPU 作业、模型权重下载、unit test 或 hash test；没有修改
其他工作树、`vendor/protenix`、Evaluator score 类型或 Beads 状态。

<a id="review-fixes-20261204"></a>
## 2026-12-04 审查修复与独立复跑

接续已接受的 c56338f，保留原八文件工作差异。生产修复仍由 Mutator、
mutation_structure_input、StructureProcessor.transform_scores 和原 Trial supply
拥有，没有增加控制循环或后端。工作树保持 active，留在 codex/arch-six-mutator
等待集成；本次只提交，不合入 main、不推送、不关闭 Beads。

本轮证据根为 /tmp/astrolabe-six/mutator/output_arch_mutator/review-final-20261204/。
环境与上文一致：f102 即时 CPU，PyRosetta 2026.03，seed 17，空 CUDA visibility。
结构输入固定为先前 reviewer 留存的
/tmp/astrolabe-six-review-c56338f/raw-predocker/repeat_001/evaluators/alias-Sequence/dummy/AB_dummy.pdb，
两条链各 13 残基。该 Dummy 坐标只用于准备与 Selector 回归，不是预测质量证据。

| 检查与入口 | 实际结果 | 本轮证据（相对证据根） |
| --- | --- | --- |
| predocker_intake.py --case multistate | 退出 0；AB/AC 的 primary 与 supplemental 特征消费 AllAlanine 交付，beta 分别 +1/-1；BA ignored、AD 阶段外，均不准备；原路径、pLDDT、derived evidence 不变。 | multistate/intake.json |
| predocker_intake.py --case ligand | 退出 0；只准备 AB 一次，忽略的 BA 和负设计 AC 不进入 LigandMPNN 特征。序列模型调用 0。 | ligand/intake.json |
| predocker_intake.py --case surface | 退出 0；真实 PyRosetta 的旧 pose 排除 A/B 的索引 5（第 6 残基），交付/重建 pose 均不排除。partial merge 清除旧 pose 映射，按 AB 交付路径和 BA 保留路径重建，实际 exclusions 与重建一致；原 scores 未改。 | surface/intake.json |
| base、intake、迁移后的 symmetry 模块 import | 退出 0；定义 43 个测试函数，执行 0 个。源码、verification、tests、scripts 已无旧 run_nested_predocker 调用。 | commands/import-with-declared-tools.log |
| sequential / pool proposal-only | 均退出 0；各 2 次真实 CPU sampler 请求、4 draws，唯一候选分别 1/2；预算 2、固定端和共享 Segment 检查通过，保留 composition_rng 诊断。 | cli/receipt-inspection.json、各例 command.txt |
| sequential / pool ordinary Trial | 均退出 0；各 2 次 sampler 请求、5 次评价、5 条 assessment；同父 supply step 1 的 draws 0–3 被消费。已持久化 batch 没有 composition_rng，Runtime RNGReceipt 的 before/after 可读。 | cli/receipt-inspection.json |
| completed-batch 中断 / 普通 CLI resume | 注入退出 86；恢复退出 0，无新 Mutator 请求。恢复 payload 无 composition_rng；4 个候选、draw、父修订与未中断 pool 对照相同，assessment 5 条。各目录分别绑定自身的 evaluation-000001。 | commands/cut-payload-before.json、commands/cut-resume.log、recovery-inspection.json |

以下参数与实跑一致；运行目录为 /tmp/astrolabe-six/mutator。各命令的 stdout/stderr
保存在本轮 commands/，组合 CLI 的完整子命令另保存在各场景 command.txt。
再次执行需使用新的输出目录。公共前缀为：

~~~bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --bind /xcf26,/tmp --env CUDA_VISIBLE_DEVICES= --env PYTHONPATH=/tmp/astrolabe-six/mutator --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /alphafold3_venv/bin/python
~~~

以 INPUT 指代上述完整结构输入路径，OUT 指代本轮完整证据根。公共前缀之后的实跑参数为：

~~~bash
verification/trial/predocker_intake.py INPUT OUT/multistate --case multistate
verification/trial/predocker_intake.py INPUT OUT/surface --case surface
verification/trial/predocker_intake.py INPUT OUT/ligand --case ligand
verification/trial/composition_replay.py OUT/cli --cases sequential pool trial-sequential trial-pool
verification/trial/composition_replay.py OUT/cli --inspect-only
verification/trial/runtime_cut.py run --standalone verification/trial/composition.yaml --no-chdir -- out_dir=OUT/cut raw_model_results_dir=OUT/raw-cut ananas_path=null mutator.proposal_batch.mode=pool ++recovery.mode=durable ++recovery.resume=false
-m astrolabe run --standalone verification/trial/composition.yaml --no-chdir -- out_dir=OUT/cut/mutator_composition/001_run raw_model_results_dir=OUT/raw-cut ananas_path=null mutator.proposal_batch.mode=pool ++recovery.mode=durable ++recovery.resume=true
~~~

resume 的公共前缀另加 --env ASTROLABE_MODEL_REQUEST_TRACE_PATH=OUT/resume-requests.jsonl。
import 使用同一前缀，在 PYTHONPATH 加入已登记的只读
/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/scratch/001_execution_architecture/01_shared_contracts/27_development_contracts/test-tools，执行：

~~~bash
-c 'import importlib, runpy; importlib.import_module("astrolabe.structure_processors.base"); importlib.import_module("verification.trial.predocker_intake"); module = runpy.run_path("tests/test_predocker_symmetry.py", run_name="migration_import_only"); print("PASS: base, intake, migrated module imported;", sum(name.startswith("test_") for name in module), "test functions defined; zero tests executed")'
~~~

composition_replay.inspect_trial_payload(run) 用已有 DataStore / numeric-tree codec
读真实持久化 batch 和 RNGReceipt；本轮新增该内容检查，并接入现有 Trial 检查器。
恢复核对逐条比较四个 proposal_steps/step-NNNNNN.json，分别验证各目录的父 evaluation
ID 后比较其余所有字段；读取 scores.csv 计数及显式开启的请求 trace，结果见
commands/recovery-inspection-scoped.log。没有进行文件哈希相等检查。

失败证据原样保留：surface-before.log 证明 40 Å² 下两份 pose 的 exclusions 都为空；
surface-geometry.log 的原生 LayerSelector 掩码显示固定 80 Å² 可区分该输入的 Gly/Ala，
因此只调整回归的 Selector 条件，不改生产默认值或科学阈值。import.log 记录 SIF 缺
pytest，加入上述已登记路径后通过。recovery-inspection.log / -v2.log 是验收命令转义
错误；-final.log 是跨目录直接比较 invocation 路径的检查错误；-scoped.log 通过，
未重投或更换运行输入。上述文件均位于本轮 commands/。

本轮适用 Gate 状态只覆盖四项审查修复，不替换原实现的原生模型待验边界：

| ID | 状态 | 命令／实际消费入口与证据 | 限制 |
| --- | --- | --- | --- |
| A3 | PASS | 三种 intake、四个公开 CLI 场景、真实 batch payload 检查 | CPU 特征/采样/预算；未执行 MPNN 权重前向。 |
| A5 | PASS | surface intake 的直接 Predocker、完整/部分 assembly 消费 | 仅派生 view 的 pose 失效；原分数不变。 |
| B1 | PASS | git worktree list、git branch -a、bd show Astrolabe-8pm.4.1/.6.1/.7.2、已有 owner/registry/调用族检查 | 只读盘点；不关闭任务。 |
| B5 | PASS | base 和迁移模块 import；rg 核对旧单路径 runner 调用方 | 不扩大共享 evidence label 清理范围。 |
| C7 | PASS | runtime_cut → 普通 CLI resume → payload/有序候选/请求检查 | 本轮仅复跑 completed-batch，unknown 沿用之前证据。 |
| D6 | PASS | proposal-only 保留诊断，Trial batch 不持久化该字段；消费者检查 | 不主张任意跨版本迁移。 |
| D7 | PASS | composition_replay 在仓库外场景目录启动真实 CLI | 显式源码、任务和既有 SIF。 |
| E5 | PASS | intake、CLI 和恢复计数逐项留存 | 无速度或模型质量结论。 |
| F1 | PASS | 原 Mutator/Predocker/Trial owner；mental model、台账同步 | 单一实现。 |
| F2 | PASS | 保留指定 active 分支与工作树，交付提交 ID | 不合并或推送。 |
| F3 | PASS | git diff --check、明确 owned paths 暂存、提交后 git status --short | 运行产物忽略；保护其他工作树与 vendor。 |
| F4 | PASS | 旧调用 inventory、import、文档与实际入口核对 | 无全站文档或单位测试。 |
| F5 | PASS | 指定真实 CPU 回归、持久化 payload、公开 CLI/恢复 | 无 unit/hash tests。 |
| F6 | PASS | 审查 Multistate/Ligand/Grouped/Dynamic helper、完整/部分 merge、ordinary/batch 和迁移调用方 | 未认证后端边界保留。 |
| G1 | PASS | 实现、指定回归、差异检查及 coherent commit | 不以计划代替运行。 |
| G2 | PASS | per-adapter assembly 选择和变换/合并处 pose 失效 | 无新搜索 owner。 |
| G3 | PASS | 旧 pose 对照与交付坐标重建；纠正无判别力的旧验收条件 | 未吞异常或伪造模型成功。 |
| G5 | PASS | 在 completed Runtime attempt 后中断并恢复，零新请求 | 未执行 unknown 重试。 |
| G6 | PASS | 本节输入、环境、命令、结果、失败与未验证边界 | 不宣称原生/GPU/生产验收完成。 |

其他 IDs 为 N/A：A1/A2/A4/A6、B2/B3/B4、C1–C6、D1–D5、E1–E4/E6–E9、G4。
本轮不改这些协议、后端类型、调度、资源准入、安装、科学输出或性能条件。
真实 PyRosetta/AllAlanine 已执行；ProteinMPNN/LigandMPNN 权重前向、其他原生
Predocker/Mutator、GPU/集群、PTM/共价、跨后端数值等价和生产吞吐未验证。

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

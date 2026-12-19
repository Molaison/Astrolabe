# Architecture convergence implementation ledger

## Upgrade, recovery and daemon fixes (2026-12-19)

Baseline `3e3dc772`, integration `94e12e8d`, daemon queue fix `2babf04c`.
Six isolated worktrees covered configuration, Beam recovery, selection cost, reports,
startup and shutdown. A second reviewer checked each failure path. The input review
caught a rejected stage transition. The daemon review found cross-client blocking in
the output queue. Both cases now have regression coverage.

* The [recovery guide](beam_refinement.md) distinguishes old configuration defaults
  from an existing control journal. Keep the original executable and inputs for
  runs bound to an older implementation. An unknown request remains ineligible
  for automatic replay. Finalization preserves the original algorithm and owner
  in provenance while interpreting retired Beam settings.
* A stage reassessment with AB coordinates records `reassessment_AB_sha256` on its
  score row. The compliance report uses the latest accepted observation only
  when its structure is bound to the row. Repeated observations without proof
  stay in `runs_total` and remain flagged `ambiguous_step_structure`.
  Ordinary mutations do not hash extra files. Imported Beam roots get a local
  structure and a fresh snapshot while retaining provenance from the source.
* Explicit first-step MPNN references are checked against the known active
  assemblies at startup. Score-dependent transitions use actual runtime scores.
  Daemon shutdown requires a matching drain receipt and a clean child exit.
  Independent client generations can make progress while each retains FIFO
  response order and rejects duplicate request IDs.
* The old editable entry point forwards to the canonical launcher. The
  [vdM extra](getting_started.md#optional-vdm-ligand-sampler) pins the runtime source
  including its sampler. The 66 packaged runtime files match the local milestone.

### Acceptance evidence

f102, Python 3.11, CPU, A13 schema runtime with pytest. Logs below are relative
to the local verification directory `/tmp/astrolabe-sync-3e3dc772-Nzcqdj/repair`.
The four disjoint groups total 379 passed, 4 skipped. Each group runs
`python -B -m pytest -p no:cacheprovider -q --disable-warnings --tb=short`
with the test paths below. No GPU, model-quality or end-to-end throughput claim.

| Gate | Status | Scope and evidence |
|---|---|---|
| A1, A2, A3, A4, A5, A6, B1, B3, B4, B5 | PASS | CPU contract tests and recovery comparisons. Existing assertions and exception checks retained. See `pass2-main.log` and `pass2-extra.log`. |
| C1, C2, C6, C7, D6, D7 | PASS | Real CPU child shutdown, request order and replay, checkpoint and source checks, reassessment outputs. See `pass2-daemon.log`, `runtime-fifo-drain.log` and `pass2-extra.log`. |
| C5 | PASS | Single Beam state check at width 8, random seed 42, 10,000 records. Median of five groups of four on f102 was 17.795 ms at baseline and 11.017 ms after integration. Exact ordering checked against full sort. See `merged-audit.log` and `perf_bench.py`. |
| D1, D2, D5 | PASS | Editable wrapper, installed sampler, Git commit identity and packaged resources. See `config-editable.log`, `pin-install.log`, `remote-wheel.log` and `fresh.log` (12 overlapping checks in a fresh Python 3.11 installation). |
| E2, E5, F1–F6, G1–G6 | PASS | Scoped CPU checks, git branch and worktree inventory, independent review, preserved rejected and unknown outcomes, `git diff --check` and `python3 scripts/validation/architecture_ratchet.py`. |
| RFD4 optional integrations | BLOCKED | Three AtomWorks checks and one Proteina integration skipped because their runtimes were unavailable in A13. |
| Other rows | N/A | No new model, GPU scheduling, production campaign, benchmark or dataset. |

```text
pass2-main.log
tests/test_beam_diversity_and_stagnation.py
tests/test_protein_beam_routing.py
tests/test_sequence_dedup.py
tests/test_smooth_objective_and_gates.py
tests/test_rfd4_feedback.py
tests/test_rfd4_mutator.py
tests/test_design_branching.py
tests/test_configured_refinement.py

pass2-extra.log
tests/test_branch_archive_validation.py
tests/test_beam_historical_config.py
tests/test_native_refinement_recovery.py
tests/test_phase2_refinement_retention.py::test_refinement_finalization_layout_and_mode_compatibility
tests/test_phase2_refinement_retention.py::test_resume_recovery_matches_uninterrupted_run_and_preserves_rng_continuity
tests/test_phase2_refinement_retention.py::test_resume_refuses_silent_replay_of_unknown_evaluation_outcome
tests/test_reassessment_and_root_import.py
tests/test_protein_beam.py
tests/test_decision_assessments.py
tests/test_portable_decision_assessments.py
tests/test_beam_reporting.py
tests/test_mpnn_seed_assemblies.py

pass2-daemon.log
tests/test_daemon_signal_exit.py
tests/test_daemon_cli.py
tests/test_model_daemon.py
tests/test_evaluator_startup.py
tests/test_model_daemon_concurrency.py

remote-wheel.log
tests/test_vdm_ligand_sync.py
tests/test_editable_upgrade_and_vdm_package.py
tests/test_native_launcher.py
tests/test_packaging_and_run_module.py
```

## RFD4 sequence-only actual edit budget (2026-12-18)

Baseline `e7d9a776`, local branch `zewu/rfd4-edit-budget-20261218`. Only the
RFD4 planner and decoder change. No new public options. Old frozen requests
without deferred priority retain their original selection.

CPU replay on f102: A13 `Astrolabe_a13_schema_runtime_20261118.sif`,
`/alphafold3_venv/bin/python -B -` using the project BVBP58 trial-001
(`BVBP58-RFD4AF3.v1-cCavitySCDRing`, Uplift `f78f0f5ea6874160bd2997226698f39c`).
Inputs: the respective YAMLs and existing `source.cif`, `generated.cif`,
`manifest.json` under their `cache_dir` for
`bvbp58_04_p31_warm12_m14_chb_t1` seed 40561009 and
`bvbp58_02_p23_warm12_m12_chb_t1` seed 40561005.
Loaded each recorded current parent and covalent topology, ran
`RFD4Mutator.prepare_generation(..., allocation=8)`, then replayed the saved
native output through `apply_prepared_generation`. These are archived outputs,
not predictions with the broader masks.

| Gate | Result | Evidence |
|---|---|---|
| A3, B4, F5, G2, G3 | PASS (CPU) | Before: 31 eligible, 8 released. After: 31 and 23 released; 10 and 7 actual changes yielded 8 and 7. Zero allocation returned no request. Protected A20 caused rejection with no pending changes. |
| A4, D6 | PASS (CPU boundary) | Structure mode still released 8. Both restored requests reproduced the selected edits. Replaying the first case with its original 14-site allowlist and stage budget 8 through prepare_native_mutation, restore_prepared_request and backend request serialization retained 14 released and 8 applied. No derived sequence published native coordinates. |
| B1, B3, F1–F4, F6, G1 | PASS (local scope) | Branch/worktree and task inventory, shared stage allocation unchanged, ordinary and coupled adapters use the same decoder. See rfd4_codesign.md. |
| E5, G6 | PASS (scope) | No GPU inference, full trajectory, multi-model comparison, speedup or design quality claim. No edits to MPNN, global mutation policy, acceptance or run configuration. |
| Other rows | N/A | No new backend, evaluator, worker, scheduling, deployment, dataset or production run. |

<a id="beam-2du"></a>
## Wave 1 审计复验 · Astrolabe-8gn、kb4、2du（2026-12-18）

比较基线为 `bfdb4e5a`，审计对象为其后至 `da1fb13d` 的三次修改。以下结果来自
`fix/opt-wave1-trim-and-harden` 工作树，取代此前三个开发分支各自的验收结论。
在 f102.hn.org 使用 A13 Apptainer 容器的即时 CPU 资源。架构检查用宿主 Python 3.9.21。
pytest 在临时目录内创建并读取检查点、结构输入和导出文件。

```bash
cd /tmp/zpzeng/astrolabe-opt-wt/wt-fix
../run_pytest.sh "$PWD" -q \
  tests/test_sequence_dedup.py tests/test_native_flow_parity.py \
  tests/test_native_refinement_recovery.py tests/test_smooth_objective_and_gates.py \
  tests/test_loss_registration.py tests/test_losses_boundary_hygiene.py \
  tests/test_sequence_residue_fraction.py tests/test_phase6_losses_pure.py \
  tests/test_beam_diversity_and_stagnation.py tests/test_design_branching.py \
  tests/test_design_branch_owner.py tests/test_beam_reporting.py \
  tests/test_protein_beam.py tests/test_protein_beam_routing.py tests/test_rna_beam.py
../run_pytest.sh "$PWD" -q tests/test_decision_assessments.py
python3 scripts/validation/architecture_ratchet.py
git diff --check bfdb4e5a..HEAD
git diff --check
```

### 生效范围和证据

- [8gn 顺序轨迹去重](repository_mental_model.md#普通顺序轨迹的折叠前序列去重)。
  `validate_proposal_batch` 只允许 LigandMPNN runner 和本地 MCMC、xmix 编辑重抽。
  `test_sequence_dedup.py` 以 seed 23、AAAA 起步，检查同一母本重抽、被拒候选、预更新、
  guided MembraneMPNN 的种子和温度，以及中断后从 trajectory journal 恢复历史和 `execution.json` 计数。
  `Decisions` 仍用 `_snapshot_result(result, details)` 保存损失定义。
- [kb4 界面目标和序列门槛](development/loss.md#可选界面目标和序列门槛)。
  `smooth_ipsae` 是独立的连续单调界面势，与硬阈值 `ipsae_min` 不逐点等价。
  `test_smooth_objective_and_gates.py` 使用合成 AB、ABCD 的 PAE 和结构，覆盖方向归约、
  未解析插值、非有限上下界和初始参考。仅普通顺序轨迹可在第 1 步使用参考；
  显式搜索、显式批次和预更新均被拒绝。关闭路径检查时不读结构。
  `5-10 CAAAC` 保留长度上界 15，但不据此报告 Cys 位点。
- [2du 通用和蛋白质 Beam](repository_mental_model.md#configuration-and-mutation-ownership)。
  `test_beam_diversity_and_stagnation.py` 以 seed 7、评价 seed 13 驱动 `BranchingPolicy`。
  多样性选择和祖先救援都要求显式序列提取器。救援仅在启用时触发，
  `stagnation_rescue_after` 默认首个停滞代，也验证了延迟到第 2 个停滞代。
  历代全部评价构成审计档案，但只有合格成员参与停滞判断。
  第 1 代不合格的 100 分原来把四代最高分变成 5、100、100、100；
  修复后为 5、6、7、8，四代停滞计数均为 0。恢复时预期前两名为 0、1，
  实际为 1、2 或空档案均被拒绝。原生回执仍须包含已准入的 `phase` 和 `charge_token`。

### 复验结果

| Gate | 状态 | 上列命令的结果及范围 |
|---|---|---|
| A3、B4、C6、D2 | PASS | 去重后端白名单、参考条件、正整数阈值和预览插值由配置入口及正反例验证。 |
| A5、A6、C7、D6 | PASS | Loss 表达式、合格分数、恢复和选择由上述用例验证。通用 `03_final_beam.json` 和蛋白质 `final_beam.json` 区分父代、档案和距离。 |
| B1、B3、F1、F3、F4、G1、G2、G3、G4、G5、G6 | PASS | 用 `git diff bfdb4e5a` 核对既有 owner，未另建搜索循环。原生回执缺失字段的问题在测试输入修正，身份冲突仍保留 unknown。两项差异检查通过。架构检查 23 项均未回退，`posthoc/explorer_web.py` 和 `utils/base.py` 仅做 token 检查。 |
| F5、F6 | FAIL | 指定 15 文件为 `2 failed, 227 passed in 60.69s (0:01:00)`。单跑决策测试为 `1 failed, 6 passed in 4.82s`。未达到全绿。 |
| A1、A2、A4、B2、B5、C1–C5、D1、D3–D5、D7、E1–E9、F2 | N/A | 本次不新增预测或生成后端，不改调度、安装、CLI、重复运行或分支生命周期，不交付科学批次或性能结论。 |

`tests/test_rna_beam.py:59` 的 factory 和 public 两个入口均拒绝了冲突宽度。
基线消息以 `Conflicting` 开头，原测试只匹配小写 `unsupported|conflicting`。
`tests/test_decision_assessments.py:158` 的单参数替身收到两个参数，因而记录
`TypeError` 而不是替身想抛出的 `RuntimeError`。两份测试均保留基线原文。
未验证真实模型推理、GPU、集群、跨版本生产恢复、数值等价或科学收益。

<a id="score-consumers-archive-20261214"></a>
## Astrolabe-4o9.6 · 归档回放与评分收据完整性（2026-12-14）

本地基线 `95a97b87`，分支 `codex/score-consumer-archive-1214`。
本条取代[上一轮](#score-consumers-20261213)可选归档工作流的 F5 失败结论。
旧运行在读归档之前已失败：脚本将仅含 CA 的字面量矩阵当成了整个结构的矩阵。
原始归档没有该矩阵。生产读取仍要求完整物理标签，异常现在列出具体缺失位置。
未改模型、归约、原始文件或比较规则。

环境：f102，A13 CPU，Python 3.11、CUDA 不可见、单线程，使用下节同一 `PY` 命令数组及挂载。
`T=/tmp/zpzeng/astrolabe-archive-1214.asNVEyqr`，重跑应另用空输出目录。输入 `examples/input/9TP_cid.cif`，ABC，seed 17。

```bash
"${PY[@]}" "$PWD/scripts/validation/scoped_scores_cpu.py" --output "$T/final" --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
rtk proxy /usr/bin/python3.11 -B scripts/validation/architecture_ratchet.py
rtk proxy git diff --check 95a97b87 -- astrolabe docs scripts/validation/scoped_scores_cpu.py
```

| Gate | 状态 | 结果与范围；除注明外见 T/final/receipt.json，日志 T/final.log |
|---|---|---|
| A2, C6, F5 | PASS | 旧 172×172 字面量原样拒绝，报告缺少 C:1。独立完整字面量按 173 个物理标签构造，列反序可恢复；相同来源侧文件可读，7 类无效输入拒绝。不是给归档补数，不是实测预测置信度。 |
| A5, D6, E2, E3 | PASS | read_refold_sample_scores 重开原有 step=0 / ABC / af3 记录，request=independent-refold-storage-repro，1 个 initial 样本，无原生置信度，坐标字节未变。review_counterexamples.source_binding 中 143/143 对照通过，不代表 143 个样本。 |
| A6, C7, F1, G2 | PASS | 仅收据边界：真实 B 因子分项经 LossEngine、project_loss_context、JSONCodec 和新 DataStore 读回，measurement-2 值 83.85216735253756。换成同值 measurement-1 收据被拒；_native_request_record 声明必需收据后删去整个 loss，validate_score_record 明确拒绝，不能按旧扁平报表处理。 |
| A3, A6, C7 | BLOCKED | 完整原生五项正例、排序与任务中断恢复、真实 Mutator 仍无本轮证据。查 Astrolabe-4o9.11、受管 verification 和 f101/f102 的记录路径：/tmp/astrolabe-4o9/protein-beam-native-control/ 下 REPORT.md 及 integration-qualification-3b1a4eb2-ksv7j6gi/REPORT.md、pareto-retention 对应验收记录均不可用。历史摘要和单项回放不能代替原始五项收据、终态及检查点。 |
| B1, B3, B5, F2, F3, F4, G1, G3, G4 | PASS | 核对分支、工作树、Beads、旧收据和原读取入口。复用现有回放、不可变输入及两种排序共用的读取器，保留老格式。git diff --check；T/delivery.log：23/23，无回退或可收紧项。 |
| E5, E8, F6, G6 | PASS | 仅 CPU 和存档边界；未运行模型、GPU 或集群任务，未证明原生数值等价。原任务保持开放。 |
| A1, A4, B2, B4, C1–C5, D1–D5, D7, E1, E4, E6, E7, E9, G5 | N/A | 不涉及新后端、生成器、CLI、安装、性能、实验批次、结构交付或重投。 |

<a id="score-consumers-20261213"></a>
## Astrolabe-4o9.6 · Score / Loss 的消费与恢复（2026-12-13）

基线 `0bcac188`。5 个隔离分支分别检查发布与快照、分项与预检、决策与历史、
选择器与结构、离线与候选，集成者核对跨模块投影和验收。仅本地 main，不切换运行入口。
[逐文件定位表](../verification/evaluator_unification/01_score_loss_consumers.tsv)
覆盖 `git ls-files 'astrolabe/*.py'` 的 541 个文件（38 个修改）。表中是静态定位，
不是 541 个运行结果：按 Score、Loss、metric、objective、置信度字段等直接符号，
再按 evaluation、context、artifact、snapshot 等关联符号归类，排除整行注释，
保留至多三个非 import 行供定位。无命中不证明没有动态依赖。
范围不含第三方库、实验目录或所有配置组合；根目录 run.py 仍委托正式入口。

| 模块 | 文件数 | 审查对象与结论（未在下表列为 PASS 的行为仅静态检查） |
|---|---:|---|
| 包入口 | 2 | 导入与 CLI 转发，不拥有数值。 |
| analysis | 8 | constraint_compliance 保留行号，拒绝非法 step；重复 step 不配结构。论文报表的统计定义独立。 |
| cli | 16 | main、交互提示和导出选项调用配置或 posthoc，不新增第二套引用解析。 |
| conditioning | 2 | 提供输入条件，不把约束当作已测值。 |
| config | 28 | 表达式类型、启动能力、来源别名、目标对象与限定符在模型前核对。 |
| core | 29 | 引用结构的未测 TM 值不作实测报告，运行状态仍由原 store 持有。 |
| design | 91 | 决策快照保留定义；核对阶段、前缀、恢复、配置式测量、收集及两类 Beam。新记录验证绑定、数值、比较上下文；旧扁平记录无来源证明。 |
| evaluators | 93 | 分 scope 读取、缺失掩码、分组、报告、缓存、原始样本与派生结构分离；原生包装与显式旧报表仍有兼容投影。 |
| experimental | 4 | 父进程和子进程均保留候选来源行；多文件、坏列和非有限候选值不能静默取首条或补零。 |
| initializers | 14 | 生成初始状态，未引入评分或历史持有者。 |
| losses | 30 | 核对注册、公共执行与各方法返回作用域。统一有限标量、对象覆盖、链摘要、样本、Rosetta 发布和外部收据；未运行全部方法。 |
| mutators | 80 | 检查提案批次、显式结构来源、链到 protomer 歧义；不改原提案算法、位点默认值或预算。 |
| post_eval_hooks | 3 | 结构/Pose 派生与清理，不把派生文件重新标成原始样本。 |
| posthoc | 25 | 收集、派生、refold 和 CSV 校验作用域、来源行、重复键及缺值；schema 4 需显式开启。 |
| pre_eval_hooks | 2 | 调度前处理输入，不发布本轮评价分数。 |
| profiling | 9 | 耗时与运行遥测，不能作科学分项。 |
| runtime | 31 | 无 journal 时每次调度生成独立身份；核对 pipeline 的输入、结果和输出转发。 |
| selectors | 32 | 准备、坐标测量、显式 PAE 发布及选择上下文检查来源，路径相同不足以复用。 |
| structure_processors | 24 | 检查坐标、Pose、报表流转；不从文件名推断原始预测身份。 |
| utils | 18 | 日志给定快照时不混入实时字段；保留兼容输出。 |

**环境与复现。** f102，CPU、单线程、CUDA 不可见。下列 T 是实际日志根，重跑用新输出路径。
A13 与下节共用同一镜像和只读挂载。旧归档只读，E1/E2 不代表两个独立实验。

```bash
T=/tmp/zpzeng/astrolabe-consumers-1213.ZI8VrLzv
S=/tmp/zpzeng/evaluator-1210-evidence
GH=/xcf26/zpzeng/.gh_container
PY=(rtk proxy "$GH/envs/_gh_apptainer/bin/apptainer" exec --cleanenv
    --bind /tmp/zpzeng:/tmp/zpzeng --bind "$PWD:$PWD:ro"
    --bind "$GH/envs/astrolabe-startup-deps-20261106:/deps:ro"
    --env "PYTHONPATH=$PWD:/deps" --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
    --env PYTHONDONTWRITEBYTECODE=1 --env CUDA_VISIBLE_DEVICES=
    "$GH/images/Astrolabe_a13_schema_runtime_20261118.sif" /alphafold3_venv/bin/python -B)
"${PY[@]}" "$PWD/scripts/validation/scoped_scores_cpu.py" --output "$T/final"
"${PY[@]}" "$T/final-group/04_read.py"
"${PY[@]}" "$T/final-group/05_measure.py"
CLI=(rtk proxy env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
     PYTHONPATH="$GH/envs/astrolabe-startup-deps-20261106" ASTROLABE_RUNTIME_CONFIG="$S/cpu-runtime.json" ./scripts/astrolabe)
"${CLI[@]}" run --standalone "$S/02_control.yaml" --no-chdir out_dir="$T/joint-run" raw_model_results_dir="$T/joint-raw"
"${CLI[@]}" run --standalone "$T/bad.yaml" --no-chdir --dry-run out_dir="$T/joint-bad" raw_model_results_dir="$T/joint-bad-raw"
for d in joint-run duplicate; do
  "${PY[@]}" -m astrolabe posthoc collect --out-root "$T/$d" --db "$T/$d-final.sqlite" --assessment-rows --export-csv "$T/$d-final.csv" --workers 1 --format json
done
"${PY[@]}" "$PWD/scripts/validation/scoped_scores_cpu.py" --output "$T/archive" --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
rtk proxy /usr/bin/python3.11 -B scripts/validation/architecture_ratchet.py
rtk proxy git diff --check 0bcac188 -- astrolabe docs scripts/validation/scoped_scores_cpu.py verification/evaluator_unification
```

| Gate | 状态 | 实际行为及证据（相对 T） |
|---|---|---|
| A2, A5, D6 | PASS | final/receipt.json：原 9TP ABC，seed 17。A 链 85 个位置同请求复用，换请求同文件拒绝；不变输入缓存复用，数值改变不复用；两次评分各发布 3 行，快照重开保留。 |
| A6, E2, E3 | PASS | history-before.log 里跨定义 delta = −83.01364567901219；final/receipt.json 中同定义 83.85216735253756 → 同值差 0，切换归一化后 previous/delta 不可用，best 和重开后均 0.8385216735253757。仅覆盖 1/2 时保留对象，不提供完整均值。 |
| A2, B5, C6 | PASS | final-group/{04_read,05_measure}.log：既有 ESMFold1 快照，A/ACDE，seed 71，request 122d1a39-db35-40d5-b09b-a9202b81b25c。完整 pLDDT 0.5831782913208008、pTM 0.01603771559894085；去除 E2 后二者汇总 missing，E1 可读、E2 拒绝。复用 S 下同名脚本、配置和 cold-input，不是重新推理。 |
| B4, C6, D1, D7 | PASS | joint-run.log：内置 Dummy E1/E2 的单条 CPU 控制，P=0.75，总分 0.55；joint-bad.log：同配置仅 A.E1 改 A.E9，预检退出 2。默认容器未绑定 T 时收集失败，显式绑定后从同一 CLI 读取，未换数据。 |
| D6, E2, F1 | PASS | joint-run-final.csv、duplicate-final.csv：单行与复制末行的控制，分别 1、2 条；后者为原行 2、3，结构和派生量均不可用。A13 ProcessCandidateOutputReader.read_best_score 在 cli/ 读第 2 行，留空 weighted_score 的 missing/ 拒绝；evaluate_run 对 duplicate/ 返回 ambiguous_step_structure。见 reader.log、reader-missing.log、analysis.log。 |
| A6, C6 | PASS | select_beam 与 pareto_select 各读同一 cli.csv 首行的数值映射，缺少所需分项均拒绝。见 select_beam.log、pareto_select.log。只证明缺项拒绝。 |
| A3, C7 | BLOCKED | 本轮没有执行真实 Mutator 或任务中断恢复。没有可复用的五项原生 Beam 完整收据，不能验证原生正例、两种排序或恢复一致性；不以旧 CSV 或 Dummy 替代。 |
| F5 | FAIL | 可选旧审查回放：review.log 暴露字面量样例缺 Segment。只给该样例显式声明 A 段，archive.log 随后在 172×172 旧矩阵处拒绝：3932cbb7 后坐标要求 A85+B87+C1。未改输入、补值或放松检查，后续案例未跑到。单独 read_refold_sample_scores(step=0, oligo=ABC, backend=af3) 成功读取 independent-refold-storage-repro / initial，见 archive-read.log，不能代替整套回放。 |
| B1, B3, F2, F3, F4, G1, G2, G3, G4 | PASS | 检查工作树、分支、Astrolabe-4o9.1/.6、现有注册与调用。五个分支已集成。git diff --check；ratchet.log 23/23，当前值均等于上限，无需收紧。未新增调度器、排序方法或模型。 |
| E5, E8, F6, G6 | PASS | 只交付上述代码、CPU 和已存档记录证据；保留失败和未验证项，Astrolabe-4o9.6 不关闭。Rosetta、外部程序、其余原生后端、GPU、集群及科学等价未验收。 |
| A1, A4, B2, C1–C5, D2–D5, E1, E4, E6, E7, E9, G5 | N/A | 未改联合生成、模型输入格式、安装、设备、批次、基准、结构交付或重投策略。 |

<a id="loss-request-20261213"></a>
## Astrolabe-4o9.6 · Loss 请求归属与不完整汇总（2026-12-13）

基线 `1beef3dc`，本地分支 `codex/4o9-loss-request-scope-1213` → main。
f102，既有 A13 CPU 环境，固定 `examples/input/9TP_cid.cif`、ABC、seed 17。
读取文件中实际 B 因子，不做模型预测。保留证据根目录
`T=/tmp/zpzeng/astrolabe-4o9.6.23ATffaw`。从仓库根执行，OUT 每次使用新的目录：

```bash
OUT=$(rtk proxy mktemp -d /tmp/zpzeng/astrolabe-4o9.6.XXXXXXXX)
GH=/xcf26/zpzeng/.gh_container
rtk proxy "$GH/envs/_gh_apptainer/bin/apptainer" exec --cleanenv \
  --bind /tmp/zpzeng:/tmp/zpzeng --bind "$PWD:$PWD:ro" \
  --bind "$GH/envs/astrolabe-startup-deps-20261106:/deps:ro" \
  --env "PYTHONPATH=$PWD:/deps" --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env PYTHONDONTWRITEBYTECODE=1 --env CUDA_VISIBLE_DEVICES= \
  "$GH/images/Astrolabe_a13_schema_runtime_20261118.sif" /alphafold3_venv/bin/python \
  -B "$PWD/scripts/validation/scoped_scores_cpu.py" --output "$OUT/projection"
rtk proxy /usr/bin/python3.11 -B scripts/validation/architecture_ratchet.py
```

下表 CPU 结果均来自 `T/projection/receipt.json`，完整输出 `T/projection.log`。
基线使用同一工作流加入相应回放后、修改对应生产代码前的失败日志。

| Gate | 状态 | 实际入口、输入和结论 |
| --- | --- | --- |
| A2, A5, D6 | PASS | GeneratedStructureEvaluator → Scores → LossEngine → Evidence。两次独立评分请求各保留对象、系统、目标三条记录，六条投影均保留请求。原始轴、样本及快照不变；原工作流相同输入一次复用，改变显式数值不复用。 |
| A6, E2, E3 | PASS | build_decision_score_context → Decisions 前缀历史。预期 ABC、D，实际 1/2。ABC 和部分均值仍为 83.85216735253756，D unavailable；汇总、best、前后两次 previous/delta 均不提供部分均值。完整门槛 >80 通过、>90 拒绝；独立字面量零仍为零。 |
| B1, B3, B5, F1, F2, G4 | PASS | git branch/worktree、bd show Astrolabe-4o9.1/.6、现有 bfactor_mean 注册及表达式调用盘点。单一集成者复用原 Scores、Loss 和标量解析器；只读代理核查决策消费者。未增加评估器、任务或搜索循环。 |
| C6, C7 | PASS | snapshot_scores → 新 DataStore → restore_scores；未指定请求时计算和阶段均读取 measurement-2，显式历史仍可读取 measurement-1。冲突请求、换请求重发及首条发布前跨候选投影均拒绝。仅验证评分入口和快照重开，不代表任务恢复。 |
| F3, F4, F5, G1, G2, G3 | PASS | git diff --check；同步架构和 Loss 合同。T/coverage-before.log 记录旧均值泄漏、冷读回 pending 和阶段歧义，T/projection-before.log 记录错误投影。修正后同一回放退出 0。T/ratchet.log：23/23，无回退。 |
| E5, F6, G6 | PASS | 仅上述 CPU 数据交接。完整多来源、跨阶段同名不同定义比较、Pareto、各原生后端和派生结构仍由 Astrolabe-4o9.1/.6 追踪，不据此关闭。 |
| A1, A3, A4, B2, B4, C1–C5, D1–D5, D7, E1, E4, E6–E9, G5 | N/A | 未改输入适配、生成、模型能力、资源与性能、安装或 CLI；无生产批次、结构交付、重投或科学比较。 |

<a id="prune-20261213"></a>
## Astrolabe-1b8: CLI and Explorer cleanup (2026-12-13)

Reviewed the 55 changed paths in `622ce317..003ae1b2`. The behavior baseline
is **003ae1b2**, not the pre-P1 tree. Executable candidate **595f0fca**.
On f102, `T=/tmp/zpzeng/Astrolabe-1b8.VOgXA0aJ`. See `12_checks.json` for
commands, inputs, environments and exit codes. Replay in separate checkouts
and fresh output directories. Checkout Python 3.11.13, CUDA disabled.

Two counterexamples justify changes beyond deletion. With one read failing,
the catalog reused the failed summary indefinitely because the file metadata
never changed. An error revision now expires at the next listing. A partial
last row also hid all earlier CR-delimited rows because only LF was sought.
Reader recovery never retries the job. Normal results remain unchanged.

| Gate | Status | Evidence relative to T |
| --- | --- | --- |
| B1, B3, B5, F1, F2, G4 | PASS | `git diff`, worktree and caller inventory, `bd show Astrolabe-1b8`. Six GPT-6.3 review areas, separate comment pass, isolated branches and one integrator. One compose menu, no new public route. `decisions.tsv`. |
| C6, D1, D2, D4 | PASS | `run --task profiling_cpu_example --dry-run`: 7 terminal lines, full YAML on pipe or explicit request. Invalid counts still exit 2. Both interactive menus, help, Bash/Zsh completion, and `env doctor` success/error match. `cli/03_comparison.log`, `01_orig/`, `08_current/`. |
| D5, D7 | PASS | `git archive 595f0fca`, offline wheel, 30 pinned dependencies, `uv pip check`, fresh HOME under `env -i`. Installed help, preview, mixed history and exported device view passed. `03_install/`, `10_*`. Not an online or accelerator installation. |
| D6, E2, E3, E5, G5 | PASS | All five supplied histories retained (1/3/3/0/1 rows, including a failure and unknown outcome); two read the same example. Three saved reports have 805/159/1 spans. Single and comparison report files unchanged. `06_profile/`, `profile/03_checks.txt`. No job retried or speed claim. |
| F3, F4 | PASS | `git diff --check`; obsolete fixture references removed without adding a production alias. `02_p1_runtime.py --daemon-only` exercised local CPU echo processes including long paths, crash and timeout (`06_daemon_*.log`). Four edited guides: 179 valid local references after repairing or retiring 14 stale links (`docs/07_integrated_links.tsv`). |
| F5, G1 | PASS | Chromium 145, live and offline, 390 px and desktop: selection, 131058-byte original download, overlay, rollback and refresh recovery. Two saved device series of 24 readings each, not task activity. `09_*.log`, `10_device.log`, `ui/`. |
| G2, G3 | PASS | `strace` injected one EIO per control on scores or status. Two subsequent overview reads recover three rows or the unknown-outcome warning without changing the file. `05_once_*`, `05_status_*`. Incomplete CR/LF/CRLF inputs now retain 2/2/2 rows instead of 0/2/2. `04_eol/`. |
| F6, G6 | PASS | Independent GPT-6.3 replay: complete 108626-byte `explore --json` unchanged, complete fields equal across line endings, no partial attachment. `review/05_receipt.json`. `python3 scripts/validation/architecture_ratchet.py` and Python 3.11 full AST pass 23/23 with unchanged ceilings (`11_ratchet.log`, `11_ast.log`). |
| A1–A6, B2, B4, C1–C5, C7, D3, E1, E4, E6–E9 | N/A | No scientific, model, scheduling, production recovery or performance qualification in this cleanup. |

**Outside this comparison.** The recovery coverage manifest still names
`astrolabe/model_execution.py`, absent at both endpoints. Formal coverage
remains unverified until its owner reconciles the source list and evidence.
No unit or hash tests were run. The production limits below still apply.

<a id="device-observation-20261212"></a>
## Astrolabe-4o9.16: distinguish recorded GPU samples from task activity (2026-12-12)

The operator can open a saved report without exporting an unrelated trajectory.
This is a reporting and general CLI change. It does not implement production
scheduling or establish a throughput gain. Baseline `main@e595bdfc`. Integrated
code `abbb34e6` includes the two independent CLI changes and review corrections.

**Observed counterexample.** On f102 the ordinary repository architecture
check took 14.976 s inside one observation window. No accelerator work was
requested. Each of two device series contained 24 samples. Both recorded a
time-weighted device mean of 0% with 98.9981% sampling coverage. At baseline
the Explorer showed neither series. The new CLI, HTML and viewer use one
projection of the original report. They keep measured zero, missing intervals,
disabled collection and an unreadable report distinct. There is no job-level
active-time denominator or claim of GPU starvation. The host clock difference
and missing inference boundary remain in the report warnings.

**Evidence.** On f102, `T=/tmp/zpzeng/Astrolabe-4o9.16.kyg75dCq`.
`S=$T/01_host/profile/d599ecaecc6f4152942ae84a76d2a6da`. The documented
`profile_session` API observed `/usr/bin/python3.11 scripts/validation/architecture_ratchet.py`
under `repository.architecture_check`, with device observation enabled and
0.5 s nominal interval. Checkout interpreter
`/tmp/zpzeng/arch-clean-main-OI5VCL/venv/bin/python`, Python 3.11.13.
`decisions.tsv` and `01_baseline.log` retain the context. Replay from outside
the checkout with the installed wheel, using a new export name:

```bash
T=/tmp/zpzeng/Astrolabe-4o9.16.kyg75dCq
S="$T/01_host/profile/d599ecaecc6f4152942ae84a76d2a6da"
A="$T/16_install/venv/bin/astrolabe"
rtk proxy "$A" explore --profile "$S" --json
rtk proxy "$A" explore --profile "$S" --export "$T/device-review.html"
rtk proxy "$A" explore --profile "$S" --gpu
```

In another terminal at the checkout root, paste the printed loopback address:

```bash
read -r URL
S=/tmp/zpzeng/Astrolabe-4o9.16.kyg75dCq/01_host/profile/d599ecaecc6f4152942ae84a76d2a6da
rtk proxy /xcf26/zpzeng/miniconda/bin/python -B scripts/validation/06_explorer_browser.py \
  "$URL" --device-report "$S" --host-samples --interrupt
```

**Independent findings.** A monitor response erased a failed report read
(`11_fresh.log`). A manual refresh during a later poll was silently dropped
(`21_overlap.log`). The report warning now belongs to the report and clicks
during a read result in one pending reload. An initial template fix also
hid user-defined `profiling.yaml`. The built-in support-file list now applies
only to the bundled directory. Review also found that `python_bin` escaped
the generic path check. Removed one redundant comment and reused the existing
field classifier. No suppressions or outstanding comment exceptions.

| Gate | Status | Public check, result and evidence relative to T |
| --- | --- | --- |
| A1–A6, B2, C1, C4, E4, E6–E9 | N/A | No scientific contract, backend, model, compilation, selection, delivery or replicate change. |
| B1, B3, F1, F2 | PASS | `git branch -a`, `git worktree list`, `bd show Astrolabe-4o9.16`, existing CLI and projection callers. One integrator, isolated templates and diagnostic worktrees. No new collector. |
| B4, C6, D1 | PASS | `astrolabe doctor --env FILE` and `env doctor --env FILE --format json` with `paths/` and `18_cli/`. Existing ordinary files exit 0. Both missing relative spellings exit 2, soft failure reports the missing item and exits 0. URLs and labels excluded. `paths/04_acceptance.txt`, `18_cli/19_diag-*`, `25-missing.json`. |
| B5, D2, D4 | PASS | `completion complete --shell bash --cword 3 -- config compose --task ""`, Zsh and PTY `config compose --base template`. Built-in non-tasks hidden. Custom `--config-dir` shows both user templates and still omits `env.yaml`. `templates/`, `20_before-bash.log`, `22_custom.tty`, `25_{custom,default}-*.log`. Explicit resolution unchanged. |
| D5, D7 | PASS | `git archive abbb34e6`, `uv build --offline --wheel --python /usr/bin/python3.11 --out-dir dist src`, fresh `uv venv`, prior 30 pinned CPU packages from `/tmp/zpzeng/Astrolabe-4o9.15.LcJU8KWC/15_clean/pinned-deps.txt`, `uv pip install --offline --python venv/bin/python dist/*.whl`, `uv pip check` (31 compatible). `env -i`, isolated HOME, no PYTHONPATH, `16_install/`. |
| D6, E1–E3, E5 | PASS | `profile report`, `profile compare` and `explore --profile` on the same source and the earlier two non-model control sessions. `02_original.json`, `03_original.json`, `04_report.tty`, `05_compare.tty`, `15_fields.log`, `17_missing.json`, `25_device.json`. Both series preserved, no combined figure. Missing input and explicitly empty run roots exit 2. |
| F3, F4, F5 | PASS | `git diff --check e595bdfc`, [user guide](getting_started.md#inspect-existing-runs), [profiling](profiling.md), public CLI and browser. `python3 scripts/validation/architecture_ratchet.py` and the Python 3.11 run exit 0 with no regressions or lower ceilings (`24_ratchet.log`, `24_ast.log`). No unit or hash tests. |
| G1–G4 | PASS | Chromium 145, live and offline. `23_concurrent.log` covers a failed read, a new monitor timestamp, and a click while another real poll was pending. `15_mixed.log` checks existing history and comparison rollback. `13_portable.log` retains an initial screenshot error. A separate same-input attempt succeeded (`14_portable.log`), not a new observation. Installed `25_device.html`, `25_browser.log` and the published frame show two series and no run attachments. |
| F6, G5, G6 | PASS | Only this bounded reporting outcome is closed. No unknown attempt resumed or resubmitted. The production items below are not passed. |
| C2, C3, C5, C7, D3 | BLOCKED | No production scheduling, throughput, job-level active time, starvation attribution, multi-GPU repeat, native Beam interruption or checkpoint recovery qualification here. |

**Historical limits.** The r58 device means in [profiling](profiling.md)
are not a current production active-time measurement. The native Beam record
covered reopening finished work. The interruption control used a non-native
evaluator. Neither establishes native mid-run recovery on this version.
Existing owners remain open for evaluator evidence (`Astrolabe-4o9.1` and
`.5`), proposal composition (`.3`), loss coverage (`.6`), compatibility
retirement (`.8`), Beam (`.11`), persistence (`.12`) and isolated backend
qualification (`.14`). No production threshold or method was changed.
To recover the view, reread the same saved report. Closing the viewer does
not change a job or checkpoint. The software rollback reference is `e595bdfc`.

<a id="run-explorer-20261212"></a>
## Astrolabe-4o9.15: read-only Run Explorer, concise CLI and CPU demo (2026-12-12)

Give the operator a short answer to what is running, where its results are,
and what needs attention. The full configuration is evidence, not the default
view. The local comparison starts at `main@bb70c03a`. The timed implementation
is `a4c0037a`. The integrated code at `6570114b` also fixes review findings in
the text views. This entry covers the software slice, not the production
performance target.

- **Experience First.** `run --dry-run` shows the mode, task, inputs where
  available, stages, method, budget, seeds and output location. It never
  expands model architecture on a terminal. `--dry-run --print-config`
  and redirected dry runs still provide full YAML. `--print-config` by itself
  is not a dry run. `config compose` edits the draft. `:show` is explicit.
  The viewer opens on the current score. Sequences, other scores, files and
  diagnostic samples are on demand.
- **Laziness Protocol.** The launcher reuses the selected interpreter and
  checks a changed interpreter before dispatch. The demo runs the original
  collect, filter and report handlers in process, with isolated plotting
  canvases. It does not fork three more CLIs. Both profile entries use
  `profiling.cli`. The existing report reader and `posthoc.explorer.RunCatalog`
  own history. The browser has no separate database or scheduler.
- **Fix Root Causes.** A CPU-only handler asked the kernel to initialize an
  optional Torch device. Removing that declaration did not change its proposal
  logic. Both doctor forms now respect the selected environment and reject a
  non-mapping YAML root. Failed reads cannot relabel stale comparisons.
  Repeated steps retain row identity. Trace joins check process, thread,
  origin, window and statistics. A missing queue or span is not zero.
- **Prove It Works.** Independent review reproduced hidden execution modes,
  missing skip reasons and unhelpful missing-profile errors. The final PTY
  shows all three modes separately, the actual skip reason and missing input
  names. The browser exercise includes a failed refresh, not just a screenshot.

### Evidence and replay

All relative evidence paths below are under `T=/tmp/zpzeng/Astrolabe-4o9.15.LcJU8KWC`
on `f102.hn.org`. The local evidence directory is not shipped in the wheel.
`decisions.tsv` records the decisions and retained failures. Run each checkout
from outside its source directory. Use a fresh output label and the same warm
Matplotlib cache for each timed invocation.

```bash
T=/tmp/zpzeng/Astrolabe-4o9.15.LcJU8KWC
P=/tmp/zpzeng/arch-clean-main-OI5VCL/venv/bin/python
cd "$T"
# tree = absolute checkout path, lab = unused output name
rtk proxy /usr/bin/time -f '%e %U %S %M %I %O %x' -o "$lab.time" \
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ASTROLABE_PY="$P" CUDA_VISIBLE_DEVICES= TMPDIR="$T" MPLCONFIGDIR="$T/mpl" \
  "$tree/scripts/astrolabe" demo --out-dir "$T/$lab" >"$lab.out" 2>"$lab.err"
```

**Explain the Number.** Five interleaved A/B pairs, A first in each pair,
new process each time, same bundled input and CPU-only Python 3.11.13
(Biopython 1.88, Matplotlib 3.11.2, no Torch). No model, sample selection
or independent designs. Source files `22_{A,B}{1..5}.{time,out,err}` and
`22_load.txt`. Each timing covers entry to exit, including output. Profiling
and tracing were separate invocations.

| Measure | A, bb70c03a | B, a4c0037a |
| --- | --- | --- |
| Elapsed seconds, pair order | 5.63, 5.64, 5.60, 5.79, 5.55 | 4.10, 4.06, 3.74, 3.90, 4.42 |
| Median seconds | 5.63 | 4.06 (−27.9%) |
| Completed workflows / minute, 300 / total seconds | 10.63 (28.21 s) | 14.84 (20.22 s, +39.5%) |
| Median user / system seconds | 5.23 / 0.34 | 3.87 / 0.13 |
| Median maximum RSS, KiB, not summed process-tree memory | 96,684 | 114,844 (+18.8%) |
| Filesystem input / output counts, not bytes | 0 / 1,888 | 0 / 1,888 |

All 10 executions completed all three posthoc commands. Compared the tables,
JSON, report text (normalized output paths) and rendered pixels of both PNGs.
No work was removed. The higher peak RSS is a cost. The unpaired first launch
(`01_cold_demo`, 10.90 s) is not a cold-start comparison. The earlier
`baseline-demo` environment lacked dependencies and failed before timing.
No long-run memory or steady-state model claim follows from these samples.

`strace -f -ttt -e trace=execve,exit_group` records the launch timeline.
Times are seconds from the first launch in each trace. They include useful
work and instrumentation, not idle-time estimates.

| Evidence | Python execs | Launch and posthoc boundaries | Exit |
| --- | ---: | --- | ---: |
| `04_before_trace.trace` | 8 | startup through 0.184, collect 2.629–3.738, filter 3.744–4.554, report 4.559–6.265 | 6.381 |
| `23_final_trace.trace` | 4 | selected interpreter at 0.107, no posthoc child execs, three successful command receipts | 4.569 |

`17_demo.pstats` separates report work from startup. `18_reads_all.trace`
shows five CSV reads for five histories in the JSON view, down from ten.
The second catalog pass had evicted entries before reuse.

### Public-entry verification

- `astrolabe run --task profiling_cpu_example out_dir=$T/02_cold_cpu`
  failed on the old CPU declaration. Its `profiling_cpu/001_run/execution.json`
  remains unknown and was not retried. A distinct no-model workload,
  `astrolabe run --task profiling_cpu_example --repeats 2 --seed 31 out_dir=$T/03_two_cpu`,
  completed two trajectories with seeds 31 and 32 and three assessments each.
  The two profile sessions below contain 805 and 159 host spans, respectively.
  Errors in nested calls do not count as separate failed jobs.
- `rtk proxy script -qec 'astrolabe run --task profiling_cpu_example --dry-run' /dev/null`
  changed from 749 to 7 lines. `25_{normal,proposal,beam,invalid,product}.tty`
  show 7/6/6-line previews, an invalid repeat exit 2, and a 7-line documentation
  preset preview with the method name only. `19_explicit.yaml` and `25_pipe.yaml`
  retain the full YAML. `25_log.tty` and `25_live_events` distinguish warnings
  and skip reasons from detailed file events. `obs-dx.nowm1D/updated-integrated`
  covers interactive `:validate` and `:write-all`.
- Built `git archive 6570114b` with `uv build --offline --wheel --python /usr/bin/python3.11 --out-dir dist-integrated src-integrated`
  in `15_clean`. The first offline install lacked cached jsonschema. Used the
  original 30 pinned CPU dependencies, then `uv pip install --offline --python venv/bin/python dist-integrated/*.whl`
  and `uv pip check --python venv/bin/python` (31 packages). The installed CLI
  ran under `env -i`, a fresh HOME and no checkout on PYTHONPATH. See
  `26_setup.log`, `26_demo` and the browser evidence. This is not evidence
  of an independent online install or GPU dependencies.

```bash
T=/tmp/zpzeng/Astrolabe-4o9.15.LcJU8KWC
A="$T/15_clean/venv/bin/astrolabe"
inputs=("$T/01_cold_demo" "$T/03_two_cpu" "$T/02_cold_cpu" "$T/05_after_trace"
  --profile "$T/03_two_cpu/profile/3d4c403d349a45cba38baf366aa0af3f"
  --profile "$T/02_cold_cpu/profile/6d0367e25e82457f8e5e5b95c6902f17")
rtk proxy "$A" explore "${inputs[@]}" --json
rtk proxy "$A" explore "${inputs[@]}" --export "$T/review-new.html"
rtk proxy "$A" explore "${inputs[@]}"
```

In another terminal at the checkout root, paste the loopback URL or the
absolute path of the exported HTML:

```bash
read -r url_or_path
rtk proxy /xcf26/zpzeng/miniconda/bin/python -B scripts/validation/06_explorer_browser.py "$url_or_path"
```

`26_runs.json` and `26_explorer.html` contain five records, with 1, 3, 3, 0
and 1 rows. Two are analyses of the same bundled coordinates. They are not
independent samples. Chromium 145 with Playwright 1.58 exercised the live
server and the offline file. Filtering, sorting, points, history, two curves,
rotation, original-frame overlay, raw CIF (131,058 bytes), CSV, diagnostics
and a 390 px viewport passed. See `26_browser.png` and `26_live.png`.
`--interrupt --host-samples --wait-new` exercised refresh failure and discovery
of a sixth record in `26_watch` (a copy, not a new observation). The published
frame also rotated the 1,458-point view, overlaid two files, opened row 2,
showed both sessions and the unknown outcome, and downloaded `scores.csv`.
No structural alignment or cross-run sample matching is implied.

### Gate disposition

The evidence above supplies the environment, commands, inputs and outputs for
the rows below. PASS covers only the named software checks.

| Gate | Status | Check, result and evidence |
| --- | --- | --- |
| A1–A6, B2 | N/A | No change to scientific inputs, outputs, proposal composition, scores, search controls or registered backend. The CPU dependency change is covered by B4/C6. |
| B1, B3, F1 | PASS | `git branch -a`, `git worktree list`, `bd show Astrolabe-4o9.15`, existing entry, registry and report-reader inventory. One CLI, no new execution loop. |
| B4, C6 | PASS | CPU dependency failure and distinct control above. Both doctor forms reject malformed YAML even with `--soft-fail` and invalid paths (exit 2), valid input exits 0. `23_{list,soft,absent,badpath,good}.log`. |
| B5, D1 | PASS | Public `profile --help`, `profile` report and `--json`, checkout interpreter switch and installed CLI. `integration-eR52Dt1L/07_commands.txt`, `20_setup.json` and `26_setup.log`. No new private CLI. |
| C1, C4 | N/A | No model residency, compilation or feature cache changes. |
| C5, E1, E2, E5 | PASS | Fixed CPU demo only. All five pairs, outputs, process timeline, peak RSS cost and exclusions above. |
| C2, C3, C5, D3 | BLOCKED | No production scheduling, native GPU, two-device repeat, beam execution, long-run memory, queue-wait or device-active trace. A preview and a host sample cannot establish starvation or an 80% target. |
| C7, G5 | PASS | Unknown retained, no replay. `scripts/validation/verify_runtime_recovery.py` rejects both diagnostic modes together in either order with `--help` (exit 2), single-mode help exits 0. Parser and reader only. |
| C7, F5 | BLOCKED | No crash/resume or production checkpoint qualification. The suite and self-test routes were not run under the no-unit-test rule. |
| D2, D4 | PASS | PTY, YAML and saved-draft checks above. Installed `completion complete --shell bash --cword 2 -- astrolabe explore --` and the Zsh variant returned the same six options. |
| D5, D7 | PASS | Isolated wheel, external working directory, setup, doctor, demo, export and live browser above. |
| D6, E3 | PASS | `astrolabe.explorer/1` consumer and `18_edges.json`. Repeated steps, step 1000, renamed and partial inputs, mismatched trace and size limits. `26_monitor.json` shows two host devices, unverified daemon queue null. Invalid host, token and traversal rejected; POST not supported. |
| E4, E6–E9 | N/A | No scientific comparison, new design outputs, selection, managed delivery, paper figures or replicate analysis. |
| F2, F3, F4 | PASS | Isolated implementation branches and one integrator. `git status --short`, scoped diff, `git diff --check bb70c03a`, [CLI guide](getting_started.md#inspect-existing-runs), mental model and anchors. |
| F5, G1–G4 | PASS | Direct CLI and browser checks above, retained reviewer cases, separate owner per lane. `python3 scripts/validation/architecture_ratchet.py` and `/usr/bin/python3.11 scripts/validation/architecture_ratchet.py` exit 0, zero regressions and unchanged ceilings. `27_ratchet.log` and `27_ratchet311.log`. |
| F6, G6 | PASS | This scoped delivery is recorded in `Astrolabe-4o9.15`. Production qualification is not closed. |

**Boundaries and recovery.** Stop the loopback reader with Ctrl+C. Reopen
the same source directories without resubmitting anything. Preserve the
unknown request for its original owner. Use `bb70c03a` as the software
rollback reference, not as authority to rewind run state. Production device
evidence (`Astrolabe-4o9.5`), wider compatibility retirement (`.8`),
persistence (`.12`) and backend environment qualification (`.14`) remain with
their existing owners. No evaluator, mutator policy, loss or model settings
were tuned. The [usage guide](getting_started.md#preview-a-task) distinguishes
explicit reproduction output from the default view.

<a id="p23-runtime-20261212"></a>
## Astrolabe-wdg: ten P2 and two P3 regressions (2026-12-12)

Baseline: local `main@0e578479`, including cases 01–07 below. Four isolated
worktrees reproduced the failures before changing production code. The first
commit(s) in each row add the failing checks. The last implements the fix.
The integration branch reached `738277c8` with all four fixes.

| Cases | Regression → fix | Owner and observable result on f102 |
|---|---|---|
| 08 | `14c7632e` → `29c52214` | After selective checkpoint retention, cold default compaction raised `BlobUnavailable`. Runtime now preserves the retained subset. Cold reopening and repeated compaction succeed; losing a required CallKey still fails. Unknown work remains fenced. |
| 09 | `d13a10f4` → `69dc9805` | A CPU handler used to close during a call or pending output. It now closes after both. A controlled close exception changes stop from 0/drained to 2/error and the child exits 1. |
| 10 | `d13a10f4` → `69dc9805` | A full queue returned unknown only with a queue receipt. A validated refusal now produces `DaemonRequestFailed` and queue state `failed`. Duplicate and damaged replies stay unknown. |
| 11 | `d13a10f4` → `69dc9805` | With a long TMPDIR, automatic discovery found zero services and explicit status exited 2. Now it finds the one owned service, explicit status and stop succeed and an unrelated directory still returns 2. The short path used /tmp, not /dev/shm. |
| 12 | `d13a10f4` → `69dc9805` | A log write error previously left a child terminated with -15. The same stop now drains, reports the OSError separately and exits 0. Crash and stall still fail. |
| 13 | `9d0037a3` → `ac801eb1` | Reading ABC used to require C on AB. Combined and reversed literal inputs now match separate reads (AB 0.8, ABC 0.4); an explicitly missing chain is still refused. |
| 14 | `9d0037a3` → `ac801eb1` | An empty scope introduced a false unit conflict. Legacy summary and vector cases now give A 0.8 and B 0.6 in both orders. Conflicting units in a populated scope still fail in both orders. |
| 15 | `14c7632e`, `d07a5dc3` → `29c52214` | Configured repeats used one Beam directory twice. Config and CLI now use distinct repeat directories under one batch and reject duplicate or nested paths before dispatch. Seeds, explicit patterns, single resume and ordinary runs are controls. |
| 16 | `a950ff4e` → `75e1e3b0` | Published and checkout layered-host commands now compose the installed bin directory instead of /usr/bin. Explicit task, env and path overrides still take precedence. |
| 17 | `a950ff4e` → `75e1e3b0` | Offline preflight used to demand a cache entry for wheel 0.47.0. Fresh-cache wheelhouse and pip-body inputs now yield JSON, without creating the install or cache root. A damaged copy is refused. |
| 18 | `a950ff4e`, `deef4d8b` → `75e1e3b0` | Relative image and engine paths now refer to the caller rather than the checkout. A bare executable name resolves on PATH, including in the installer plan. |
| 19 | `a950ff4e` → `75e1e3b0` | The Apptainer command for `--explain` previously included `--nv`. Both previews now omit it, hide CUDA and select CPU. The ordinary run command still includes it. |

### Reproduce the integrated checks

Use the [P1 commands and A13 image below](#p1-runtime-20261212) with the
current checkout, not the older commit. Host Python is 3.11.10. For the
activation script supply the existing locked build wheel, not a download.
The scripts use temporary SQLite stores, processes, sockets and a disposable
checkout. Their exit codes were all 0. Run at the checkout root:

```bash
PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
WHEEL=/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/cache/archives/wheel-0.47.0-py3-none-any.whl
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/tmp/zpzeng
rtk proxy env TMPDIR="$PWD" "$PY" -B scripts/validation/01_p1_checkpoint.py
rtk proxy env CUDA_VISIBLE_DEVICES= ASTROLABE_RUNTIME_ACTIVE=1 "$PY" -B scripts/validation/02_p1_runtime.py
rtk proxy "$PY" -B scripts/validation/03_p1_activation.py --wheel "$WHEEL"
rtk proxy "$PY" -B scripts/validation/05_p1_repeats.py
rtk proxy python3 scripts/validation/architecture_ratchet.py
rtk proxy "$PY" -B scripts/validation/architecture_ratchet.py
rtk proxy git diff --check 0e578479 HEAD
```

The integrated daemon run at `5fcbb86f` also checked leader exit 0, exit 7
and timeout. None left a live descendant. At `9fce13e9`, preflight with just
the build wheel still reported 3,747,150,730 bytes missing for
`opendde-v2-deps` and 3,761,800,852 for `esmfold2-release-deps`.
Neither is a complete offline installation. The host and container previews
at `738277c8` both reported 51102 → repeat_001 and 51103 → repeat_002 under
one new batch per invocation. To repeat from outside the checkout, create
a temporary profile using the same A13 image and read-only dependencies:

```bash
ROOT="$PWD"
OUT=$(rtk proxy mktemp -d /tmp/zpzeng/Astrolabe-wdg.XXXXXXXX)
rtk proxy tee "$OUT/01_preview.json" >/dev/null <<'JSON'
{"version": 1, "profiles": [{
  "command": ["run"], "backend": "apptainer",
  "engine": "/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer",
  "image": "/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif",
  "python": "/alphafold3_venv/bin/python",
  "binds": ["/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106:/deps:ro"],
  "env": {"PYTHONPATH": "/deps", "PYTHONDONTWRITEBYTECODE": "1",
          "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
}]}
JSON
(
  cd "$OUT" || exit 1
  preview=(run --explain -t paper/rna_oligomer_4 repeats=2 out_dir=preview repeat_plan.output=null)
  rtk proxy env -u PYTHONPATH ASTROLABE_PY="$PY" "$ROOT/scripts/astrolabe" "${preview[@]}"
  rtk proxy env -u PYTHONPATH -u ASTROLABE_RUNTIME_ACTIVE ASTROLABE_PY="$PY" \
    ASTROLABE_RUNTIME_CONFIG="$OUT/01_preview.json" JAX_COMPILATION_CACHE_DIR= \
    "$ROOT/scripts/astrolabe" "${preview[@]}"
)
```

The A13 `scoped_scores_cpu.py` command below was run at `ff13a212` with
`--output $OUT/scoped-a13`. Receipt:
`/tmp/zpzeng/Astrolabe-wdg.wMAXRMHO/scoped-a13/receipt.json`.
Input `examples/input/9TP_cid.cif`, request `9tp-score-contract-cpu-17`:
the measured mean was 83.85216735253756 before and after restoration.
The >80 and >90 checks accepted and rejected respectively. The mixed-scope
counterexamples in `mixed_scope_literal` are literal inputs, not predictions.

### Acceptance scope

| IDs | Status | Evidence and limits |
|---|---|---|
| A2, A5 | PASS | Cases 13–14 plus the coordinate receipt, availability, cache invalidation, snapshot and stage consumers. No backend output format change. |
| B1, F1 | PASS | Branch, worktree, task, preset and consumer inventory at 0e578479. Reused existing Runtime, planner, daemon, Scores and installer owners. |
| C1, C2, C3, C7, G5 | PASS | Cases 08–12, 15 and 19: local processes, shared filesystem on one host, sockets, output ordering, shutdown and explicit failure vs unknown. No replay, GPU admission or multi-host recovery claim. |
| C6, D1, D2, D3, D6, D7 | PASS | Cases 09–12 and 15–19: CLI receipts, fail-fast planning, seed and directory identities, isolated setup and previews. Repeat dispatch used a CPU directory consumer, not a model. |
| D5 profile and preflight | PASS | Cases 16–19, host → Apptainer → host controls, real A13 preview. No change to active installations. |
| D5 clean installation | BLOCKED | Only the local build wheel was supplied. No fresh install, complete dependency cache, asset provisioning or inference was requested or qualified. |
| F2, F3, F4, F6 | PASS | Local merge and branch lifecycle in Astrolabe-wdg, scoped diff checks, updated runtime, score, CLI and mental-model documentation. |
| F5, G1, G2, G3, G4, G6 | PASS | Four isolated regression-first branches. The affected CPU cases and prior P1 controls passed. Both ratchets exited 0: 23 metrics, no regression or lower ceiling. Python 3.9 used a token fallback for utils/base.py; 3.11 completed the AST check. |
| F5 extended suites | BLOCKED | Local rules prohibit unit and hash tests. The P1 release-suite and recovery-manifest limitations below still apply. |
| A1, A3, A4, A6, B2–B5, C4, C5, D4, E1–E9 | N/A | No model capability, search policy, migration, compilation, performance, completion, scientific comparison or structure delivery change. |

<a id="p1-runtime-20261212"></a>
## Astrolabe-73z: seven P1 fixes and CPU regressions (2026-12-12)

The baseline is local `main` at `622ce317`. Four isolated branches and the
integration branch use the existing storage, service, process, score, launcher
and repeat owners. Each row identifies the failing regression commit before
the fix. All seven original failures were exercised on f102. No training,
model dispatch, GPU or production job was part of this check.

| Case | Regression → fix | Before | After on the same boundary |
|---|---|---|---|
| 01 | `4a0c04d4` → `b359aad8` | A second process acquired `BEGIN IMMEDIATE` while the first still owned a transaction. | Both data and journal block it until commit. A fresh Runtime reads the subsequent save. Missing, symlink and FIFO controls pass. |
| 02 | `4a0c04d4` → `b359aad8` | Save through the original store after a different owner compacted it, then cold load raised `RecoveryDataUnavailable`. | The immutable root is checked in SQLite. An intact root is reused without rewriting. The pruned root and nested object survive cold reopening after resave. |
| 03 | `e23459e3` → `90baa5dd` | External stop interrupted the active foreground request. Child exit was -15. | The same CPU child completed both requests and exited 0. Stop and foreground reported drained. Crash and stall retained `RequestOutcomeUnknown`. |
| 04 | `e23459e3` → `90baa5dd` | A live descendant remained after successful and failed command leaders exited. | Neither case has a live descendant at publication. Leader codes 0 and 7 are retained. Timeout remains `outcome_unknown`. |
| 05 | `474c0101` → `833a591a` | A finite partial sample passed `require()`. Unsupported became missing. | Both declarations survive and are refused. Zero passes. Nonfinite values, missing and mixed series and ambiguous sources are checked separately. |
| 06 | `993328cb` → `83c5a09b` | A stale generated profile selected host Python after container activation. | Temporary checkout selects the Apptainer runner even after host Python removal. Explicit and custom profiles, reactivation and invalid JSON are checked. |
| 07 | `c05f26eb` → `81cfa5d7` | The string `"17"` silently planned seeds 1 and 7. | String, number and mapping return CLI exit 2. The list `[17,18]` and `--seed 17` both plan 17 then 18. |

### Reproduce the checks

Run at the checkout root. The first four use the existing Python 3.11.10
environment. Each script creates its own temporary inputs or uses preview
only. The checkpoint check below uses the project filesystem as in the
integrated run. The local SQLite control also passed under `/tmp/zpzeng`.

```bash
PY=/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/tmp/zpzeng
rtk proxy env TMPDIR="$PWD" "$PY" -B scripts/validation/01_p1_checkpoint.py
rtk proxy env CUDA_VISIBLE_DEVICES= ASTROLABE_RUNTIME_ACTIVE=1 "$PY" -B scripts/validation/02_p1_runtime.py
rtk proxy "$PY" -B scripts/validation/03_p1_activation.py
rtk proxy "$PY" -B scripts/validation/05_p1_repeats.py
rtk proxy env ASTROLABE_PY="$PY" ./scripts/astrolabe run --explain -t paper/rna_oligomer_4 --repeats 2 out_dir=preview '+repeat_plan.seeds=[17,18]'
rtk proxy python3 scripts/validation/architecture_ratchet.py
rtk proxy git diff --check 622ce317 HEAD
```

Run the last CLI preview with `'+repeat_plan.seeds="17"'` instead of the
list to reproduce the rejected input. The checkout launcher was also invoked
from outside the repository with `PYTHONPATH` unset.

The existing coordinate acceptance script failed on both the baseline and
the integration tree before reaching the new status check. It attributed CPU
distances to the original structure producer and used the removed
`global_config.init_const` API. `861c0ff1` records the input origin separately,
checks the recovered original artifact and uses the runtime resource owner.
The host Python lacks Gemmi. The full check used the existing A13 CPU image:

```bash
ROOT="$PWD"
GH=/xcf26/zpzeng/.gh_container
OUT=$(rtk proxy mktemp -d /tmp/zpzeng/astrolabe-73z.XXXXXXXX)
rtk proxy "$GH/envs/_gh_apptainer/bin/apptainer" exec --cleanenv \
  --bind /tmp/zpzeng:/tmp/zpzeng --bind "$ROOT:$ROOT:ro" \
  --bind "$GH/envs/astrolabe-startup-deps-20261106:/deps:ro" \
  --env "PYTHONPATH=$ROOT:/deps" --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --env PYTHONDONTWRITEBYTECODE=1 --env CUDA_VISIBLE_DEVICES= \
  "$GH/images/Astrolabe_a13_schema_runtime_20261118.sif" /alphafold3_venv/bin/python \
  -B "$ROOT/scripts/validation/scoped_scores_cpu.py" --output "$OUT/scoped-a13"
```

Receipt: `/tmp/zpzeng/astrolabe-73z.laDTMdhU/scoped-a13/receipt.json`,
produced on `801f6f91` with the script corrections committed as `861c0ff1`.
Input `examples/input/9TP_cid.cif`, request `9tp-score-contract-cpu-17`.
The stored B-factor mean was 83.85216735253756 before and after restoration.
The original >80 and >90 gates respectively accepted and rejected. Literal
confidence values used to exercise availability are not model predictions.

### Acceptance scope

| IDs | Status | Evidence and limits |
|---|---|---|
| A2, A5 | PASS | Case 05 and the coordinate receipt cover confidence reads, sample identity, unchanged cache reuse, snapshot, Loss and stage consumers. |
| B1, F1 | PASS | Branch/worktree inventory, active Beads tasks, presets and call sites checked against `622ce317`. Reused owners above. No second scheduler or public command. |
| C1, C2, C3, C7 | PASS | Cases 01–04 cover host processes, one CPU handler instance, real sockets, manifest supervision, locks and recovery. No claims about VRAM, model residency, cross-node locking or long GPU runs. |
| C6, D1, D2, D3, D6, D7 | PASS | Cases 03–07 cover receipts, explicit seeds, launcher selection, preview diagnostics and isolated working directories. No changes to GPU mapping or automatic seed generation. |
| D5 checkout activation | PASS | Case 06 exercises publication, runner selection, switch-back and explicit overrides without modifying the working installation. |
| D5 clean-room installation | BLOCKED | A new host environment, model assets and an Apptainer installation are outside the authorized checkout-switch regression. No fresh installation is qualified. |
| F2, F3, F4, F6 | PASS | Local integration record in Astrolabe-73z, scoped diffs and `git diff --check`. CLI, score, runtime and architecture docs updated. |
| F5, G1, G2, G3, G4, G5, G6 | PASS | Direct regressions above, local CPU only, no replay of unknown requests. Architecture ratchet exited 0 with no regressions. |
| F5 extended suites | BLOCKED | Local rules prohibit unit and hash tests. No pytest release/execution suite or `verify_runtime_recovery.py --self-test` was run. The baseline coverage manifest also names the retired `astrolabe/model_execution.py`; the current module is under `astrolabe/runtime/`. No coverage records were rewritten. |
| A1, A3, A4, A6, B2–B5, C4, C5, D4, E1–E9 | N/A | No new backend, search policy, migration, model input, compilation, completion, benchmark, scientific run, structure delivery or scientific comparison. |

## Native model throughput, optional PyRosetta and cached setup (2026-12-10)

Local baseline: `463d8cfe`. Compare the **same** model, input, weights, precision,
sample list, seed and physical GPU in both arms. Retain initialization and final
publication time in the delivery rate. Report first-request latency and warmed
native time separately. A faster arm with missing or unmatched scientific output
does not pass. Do not compare AF3 to ESMFold or OpenDDE and call it a speedup.

**CPU and dependency boundaries already verified:** `d0dda31f` corrected the
planner/doctor and startup paths for components not selected by the task. With
PyRosetta absent, the fixed ACD structure was read and written unchanged by a
real CLI run; the explicitly Pose-dependent writer was rejected before dispatch.
The PyRosetta-installed control produced the same original 327 ATOM records.
Commands and per-gate results: `/tmp/zpzeng/posefree-1210.npsGTC/01_acceptance.tsv`.
`27386387` added a restricted standard-protein centroid metric and a B-factor
sequence flank. On four matched 1AAR inputs the centroid + CA interface-mask
pair ran at 0.262 → 0.940 valid requests/s (8/8 per arm, AB/BA, same CPU);
masks and distances agreed. This is not a whole-pipeline or physical-energy
speedup. See the [registry/preset inventory and method boundaries](thirdparty_tool_replace_rosetta.md).
`0effa980` reuses pinned read-only Hub snapshots without modifying or downloading
them. An individual cached wheel or an installed site environment is **not** a
complete new installation. No new full AF3 database download is part of setup.

**Previous decisions, not a new equivalence definition.** Arena 224,
[slot 39 alternatives](/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/inputs/001_execution_architecture/01_shared_contracts/39_score_kernel_optimization/01_alternatives.md)
compared CCP4 SC and TMol against the actual Rosetta definitions. The
[accepted slot 39 implementation](/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/publish/001_execution_architecture/01_shared_contracts/39_score_kernel_optimization/README.md)
retained Rosetta LJ radii and molecular surfaces; it accelerated SC neighbour
search with SciPy and optimized native BUNS. The historical 4.710 → 2.095 s
(2.248×) refers to **hot Score on 13 inputs, still using Rosetta**. It is not
a PyRosetta-free implementation. Among 35 benchmark presets examined this
turn, 22 planned a Pose dependency (12 selected protomer SC), 12 were already
Pose-free, one lacked required binding inputs. A paper all-atom Rg changed
from 2.624521 to 2.430640 Å when the Pose route adding atoms was disabled:
old physical definitions/thresholds are not anonymously switched to a proxy.

`183a6f7a` qualified grouped/ROI standard-protein Cα centroid distances with
exact per-input agreement and 4.01× CPU component throughput, and separately
named `biotite_interface_delta_sasa`. This area is not SC or CMS. The
[method matrix, input bindings and actual CLI comparisons](thirdparty_tool_replace_rosetta.md#roi-sasa-qualification)
record the disjoint scopes. `e9b1fc00` supplies a
[Pose-free structural example](../examples/07_fixed_protein_centroids.yaml)
and makes its Gemmi requirement visible. No benchmark preset was counted as
newly migrated merely because it already ran without Rosetta.

### First paired GPU measurements (f102, RTX 3090, existing installations)

Each arrow is baseline → candidate on the **same physical card** for the same
fixed list. The second pair was executed in reverse order. Times are end-to-end
Uplift delivery, not just Python return or CUDA enqueue. Counts below describe
original measured arms; startup/admission failures outside them remain in each
package record and are not successful samples.

| Model and fixed work per arm | Pair 1: seconds | Reverse pair: seconds | Observed numerical/performance boundary |
|---|---:|---:|---|
| AF3 original model, three single-chain states, seed 17, two diffusion samples/state, one selected coordinate/state | 147.78 → 150.96 | 165.73 → 166.98 | All four arms delivered 3/3. Native CCD reuse shortened warm completion intervals from 12.59–13.23 to 7.14–7.19 s, but pooled full delivery rate was 0.01914 → 0.01887 structures/s. In a separate two-seed comparison same-native-sample atom displacement reached 6.643 Å. Not a qualified default or end-to-end speedup. |
| ESMFold2.1 Full, snapshot 3d5aa494, two single-chain states, seed 17, one loop/two steps/one sample per state | 117.26 → 80.04 | 82.51 → 74.87 | 8/8 delivered across the four arms; Structset recorded 40 measurements. The warmed second job took 0.3482 → 0.3399 s. Exact numerical comparison failed. For state A even baseline vs baseline had 0.345 Å aligned RMSD; this is not a waiver of the original criterion. |
| OpenDDE v2 stock general-purpose checkpoint, two fixed ACDEFGHIK requests, seed 17, FP32, one sample each | 120.98 → 63.74 | 63.75 → 64.59 | 2/2 delivered per compared arm, 71 atoms/sample, max coordinate difference 0 Å and scores matched. The apparent first-pair 1.90× gain did not reproduce (reverse 0.987×); no accepted code speedup. |

Per-run qualification, gate statuses, artifacts and actual commands:
AF3 `/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/verification/evaluator_unification/01_af3_native_ccd_throughput.md`;
ESMFold2.1 `/tmp/zpzeng/worktrees/astrolabe-qualified-ef21-1210/outputs/ef21/14_qualification.md`;
OpenDDE2 `/tmp/zpzeng/worktrees/astrolabe-qualified-dde2-1210/.dde2/04_acceptance.md`.
These cases do not address long inputs, multi-GPU scaling or saturation of all three models together.

**AF3 follow-up.** Stock CCD construction remains the production default.
`ASTROLABE_AF3_REUSE_BUILTIN_CCD=1` is an explicit host-preparation option
for native 3.0.0; an ALA override did not leak into the next request; 3.0.1
rejects that opt-in. Separately, the non-installed experimental patches removed
a print host callback and used the two actual native dot-precision constants
to specialize Triton. With independent copies of the same warmed cache, new
owners with stable specialization vs original closure naming delivered four
samples in **70.81 vs 116.18 s** (1.64×). The full model executable hit in the
new candidate owner; XLA reported 5.01 vs 59.41 s. Candidate cold writer and
hot reader matched in coordinates, B factors and 25 native numerical fields;
**candidate vs control did not** (up to 6.643 Å). Repeated baseline owners
also drifted despite identical actual forward keys. Do not enable this patch
by default, infer changed precision, or treat same-candidate reproducibility
as proof of baseline equivalence. Per-arm receipts, complete sample identities
and negative specialization checks: [AF3 qualification](../verification/evaluator_unification/03_af3_semantic_triton_cache.md).

**ESMFold2.1 follow-up.** The 53.82 s measured CPU load included 17.53 s
of weight rearrangement, 12.15 s of the model’s *existing* ESMC bf16 conversion
and 6.94 s of CCD unpickling. Source shards were already page-cache hot.
The fold seed reached native CUDA sampling; the baseline’s variability is
not explained away as a seed override or a pure rigid transform. The
[offline qualification](../verification/esmfold21_weight_parts/02_qualification.md)
exercised a real fused tensor, a small packed piece and native reload, **not**
a complete model cache or whole-model init RNG receipt. No production wrapper
change or cross-repeat pool was enabled on that evidence.

**OpenDDE v2 follow-up (accepted).** The staged owner in `6af59fee`
separates CPU request binding, native prediction/device completion and output
validation; its two-state AB/BA result above is not a speedup claim.
`e13e6cd2` indexes the offsets of all 48,965 native CCD components rather
than expanding the entire text dictionary at first use. Query/atom/bond,
order, duplicate/override, missing-component and modified-source behavior
were checked. Index size 9.13 MiB; no persistent copy of the dictionary.
Fresh CPU open through the first chemistry queries: 5.72 → 1.01 s.

For the CCD increment only (control `6af59fee`), same f102 GPU1 and eight-state
input, native first infer phase fell **13.06 → 8.75 s** in forward order and
**12.63 → 8.20 s** in reverse order. Eight delivered structures took
58.79 → 53.47 s and 58.95 → 58.87 s respectively. Neither pair improved warm
publication rate. Each arm delivered 8/8 with matching atom fields and 40
scores; max coordinate difference 0 Å. Do not report the CPU CCD ratio as GPU
throughput. Reproduce from `/tmp/zpzeng/worktrees/astrolabe-qualified-dde2-1210/.dde2/15_ccd_acceptance.md`,
also `11_gpu1_acceptance.md` for the rejected IPC batching experiment and
`10_cache_eligibility.md` for why native trunk caching was not enabled (missing
dependency identity and different RNG consumption).

**Installation from verified local inputs.** `3bc0a299` and the later
checkout bootstrap fix separate immutable cached inputs, software package
downloads, installation, imports and GPU qualification. No full AF3 sequence
database is downloaded or required. The AF3 image/cache route held inputs
fixed and delivered 4/4 native structures from each of two independently
deployed prefixes (0 Å maximum coordinate difference, 16 matching catalogued
measurements). A new Pose-free CLI prefix measured both the 1AAR ROI distance
(34.360623 Å) and heavy-atom two-sided area (1466.196776 Å²). `--profile all`
does not implicitly install PyRosetta; this is not a claim that all 62 selected
tools or all old Rosetta-dependent science workflows were executed.

New public software payloads totaled **4,206,036,640 B** across all prepared
components; new model weights **0 B**. For the ESM compute base alone, the
first prefix took 1,703.93 s (including fetching packages), an offline second
prefix 5.95 s (0 new bytes). Both native model dependency environments were
built independently and imported; that does not install or qualify the missing
model distributions. In the budgeted three-model preflight, the only blockers
were missing explicit acknowledgements for Biohub AUP and the OpenDDE-v2
Community License. With those approvals, 3,247,573 B of *distribution wheels*
remain; full new-prefix ESMFold2.1/OpenDDE v2 inference was not performed.
[f102 single command, per-prefix receipts and Gate rows](../verification/installation/01_qualified_setup.md).
A complete bare-shell, offline AF3 cache deployment took 41.44 s at the
specified fixed SIF; no site license is inferred from that success.

## Six-package architecture integration (2026-12-10)

Base: local main `ae871673` (already contains the evaluator journal layout fix
`416ba466`). The pre-existing WIP trees were used as read-only sources.
This is not blanket native backend, scientific-equivalence or throughput qualification.

| Owner / commit | Exercised behavior on f102 | Gate evidence and limits |
|---|---|---|
| Storage / `794c09f2` | SQLite and directory stores refused compaction of malformed delivered Raw receipts. Concurrent publication created one object for 32 equal writes; three writers retained 30/30 checkpoints after compaction and cold reopen. A transitional prepared RNA record written by `17260d44` cold-read successfully. | B1/B4, C6/C7, D6/D7, F1–F3/F5/F6, G1–G3/G5/G6 PASS for the controlled CPU cases. `/tmp/zpzeng/arch-storage-1210-ODB8Ff/{05_commands.txt,06_gates.tsv}`. F4: retired SequenceEvaluator recovery documentation corrected in `aa911043`. Neither an unknown original GPU call nor a lost live Pose was reissued. |
| Native contracts / `2175dd02` | Four pooled wrappers drained in-flight CPU requests for both concurrent shutdown callers. Two independently owned CPU daemons reported distinct request identities, remained usable after lease release and each loaded once. Warm and cold native configuration selected the same 32,711,181-byte asset. | A3, B1/B4, C1/C2/C6, F1–F3/F5/F6, G1–G4/G6 PASS at CPU scope; GPU C3 not established. Exact commands, interpreter and outputs: `/tmp/zpzeng/arch-remaining-native-1210-evidence/08_acceptance.tsv`. |
| Installation / `f9a90a8f` | New CPU venv ran installer CLI, doctor and demo. Installed DAlphaBall measured a unit sphere (area 12.56637, volume 4.18879); an actual PROPKA layer imported Bio from its selected base without system site packages. SquashFS packing succeeded, not a mount. | B1/B3–B5, C6, D1/D2/D5–D7, F1–F6, G1–G4/G6 PASS for the exercised installation subset. `/tmp/zpzeng/worktrees/arch-remaining-install-1210/.install-acceptance/{01_acceptance.md,02_overlay_admission.md}`. Full GPU environment/overlay execution BLOCKED: no verified matching full base-v1 SIF with a build-issued manifest; partial AF3 SIFs are not equivalent. |
| Beam and posthoc / `117da8e7` | Generic, protein and RNA planners share width, per-parent supply, evaluation budget and proposal batch width. Incompatible old/new fields fail at entry. RNA ran to a prepared candidate and reopened it, not a final selection. Posthoc retained interpreter flags and rejected unregistered/isolated launch paths. | `/tmp/zpzeng/arch-handoffs-1210.Xnb3tV/25_acceptance.txt` gives per-row checks, original CLI inputs and environment. Do not infer scientific equivalence of the three Beam protocols from equal budgets. |

**Integrated qualification.** At local main `b70d1310`, f102 system
`/usr/bin/python3.11` created a new venv with a fresh HOME, unset
PYTHONPATH and no CUDA devices. From outside the checkout the installed
commands `astrolabe setup`, `astrolabe doctor` and `astrolabe demo` passed.
`astrolabe setup --runner-backend layered-host --software dalphaball --root ROOT --no-activate-checkout`
built the binary; `DAlphaBall.gcc surf_vol` returned 12.56637061435917
and 4.18879020478639 for one unit sphere. The `--profile all --json` output
is a plan, not a GPU installation. Logs, sphere input/result and plan:
`/tmp/zpzeng/arch-clean-main-OI5VCL` (input is
`printf "NPOINTS 1\nCOORDS\n0 0 0 1\nEND\n"`). Software names
`proteinmpnn` and `ligandmpnn` now resolve to one installation layer without
changing either model selector; `8f3ed77c` reduced distinct layers in
the full plan from 16 to 15. D5/D7 PASS for the clean CPU installation.

Ordinary Beam (A6/C7 PASS, native CLI with an explicit Dummy evaluator,
not model inference): baseline `ae871673` vs `117da8e7`, seed 17. The single
parent case matched all 21 evaluations. The two-parent case matched the
order/parent/deduplication of all 90 proposals and all 32 evaluated candidates;
both stopped at the proposal cap, not the 50-evaluation ceiling. Reopening
after evaluation 7 executed only 8–20 and matched the terminal RNG states.
Commands and per-candidate evidence:
`/tmp/zpzeng/arch-handoffs-1210.Xnb3tV/26_a6/15_A6_receipt.txt`.

The refinement bootstrap now publishes both sockets through the production
resident registry (`8f41af32`); two owned CPU daemons were reached by the
reader and survived reader shutdown. Both sockets, processes and the registry
were removed only on owner shutdown. C1/C2 PASS for that CPU fixture;
the 15 vs 16 MiB rejection/admission for a two-slot budget is not a GPU
memory measurement. See
`/tmp/zpzeng/arch-remaining-native-1210-evidence/13_publisher_acceptance.tsv`.


**Supply, group and slot integration.** `88ecae6b` keeps native batch count,
dispatch count and buffering separate on ordinary and recoverable trajectories.
With count=2, dispatch_count=2 and seed 17, capacities 2/3 both issued three
requests (two draws each), consumed four draws, and produced five assessments.
Peak occupied slots were 2/3; increasing the limit admitted two more prepared
sibling inputs, not two more model samples. Both interrupted arms reused the
committed first batch. For the exact four CLI runs and A3/A6/C2/C7/D2/D6
controls see `/tmp/zpzeng/ab1210-credit/10_handoff.txt`.

The ESMFold1 group scope is documented in the
[multi-source acceptance record](../verification/evaluator_unification/01_group_scalar_acceptance.md).
Root native qualification and ordinary **batched CPU controls** are separate.
For the latter the group verifies the staged input, each member invocation
records its backend and the same slot/input identity, and only the group
consumes that permission. With the two Dummy aliases on `A=ACDE`, seed 71,
count/dispatch_count=2, limits 2 and 3 each completed three assessments,
six member calls, objective 0.55 and no journal observation errors. With E2
failing on a real filesystem operation, the E1-only objective continued and
all three E2 failures were observable. At that integration snapshot the batched ESMFold1 group was rejected
at startup (exit 2). The narrower later single-slot qualification below does
not enable the multi-slot preparation path.
No throughput or GPU equivalence claim follows from the CPU run.

Reproduce from the integrated checkout in the existing f102 a13 SIF
(`/alphafold3_venv/bin/python`, checkout on PYTHONPATH, no CUDA):
`ASTROLABE_PROPOSAL_BUFFER_SIZE=2 python -m astrolabe run --standalone P/02_control.yaml --no-chdir -- out_dir=OUT raw_model_results_dir=RAW steps=3 ++mutator.proposal_batch.count=2 ++mutator.proposal_batch.dispatch_count=2 ++mutator.proposal_batch.mode=unordered`.
Use fresh OUT/RAW for the capacity-3 and `P/optional.yaml` arms.
P=`/tmp/zpzeng/evaluator-1210-evidence`; audit and score outputs are under
`/tmp/zpzeng/arch-remaining-evidence-1210/{group-linked-cap2,group-linked-cap3,group-optional-sif}`.
A2/A3/A6/B3/B4/C6/D6/F5/G3 PASS only for these controls.
The first optional run on the host lacked the daemon Torch dependency; the
SIF attempt is the same control, not an additional outcome.

**GPU and failure boundaries.** `9bce2330` qualified a weight-free PyTorch
private-kernel control (two daemon processes) on f102 RTX 3090 GPU0, no-wait.
Two concurrent infer leases returned 52 and 56 with device synchronization,
separate tokens and no change to default CUDA RNG. An extra MiB beyond the
1,664 MiB broker envelope was denied. A client disconnect left the lease
with the executing owner. An error after CUDA enqueue but before sync fenced
both leases; detach did not free them; owner termination released resources
without changing the unknown scientific outcome. C3/C7 PASS for this control
only, not permission to enable AF3 or evidence of GPU throughput. Exact
invocations and lease events:
`/tmp/zpzeng/arch-remaining-native-1210-evidence/24_cuda_acceptance.tsv`.

`c0ccb6a9` distinguishes a confirmed required-member error from loss of
the prediction receipt after model calls. The former yields failed, the
latter stays unknown. No inferred terminal result or automatic resend.
See the F5/G3 section of the linked group record. On the integrated code,
the reference CPU-only profiling task (seed 17, same SIF as the baseline)
produced the same three score, sequence and decision rows as `ae871673`
(`/tmp/zpzeng/arch-remaining-evidence-1210/{baseline,integrated}/profiling_cpu/001_run/scores.csv`).

The combined group/slot failure check at `919ae4ed` exposed an integration
regression: the control creates a per-slot subdirectory, so a file in an ancestor
raises NotADirectoryError instead of the root case’s FileExistsError. The old
attempt remains unknown and was not reopened. The fix identifies the conflict
at the synchronous control’s own mkdir, not by interpreting arbitrary I/O
errors. A separate input with an accessible root directory and a file at
`proposal_slots` completed at step 0 for both members; at steps 1 and 2 E1
completed, optional E2 failed, and both retained the corresponding group
slot ID. All three E1-only objectives were 0.65; missing group means stayed
missing. No model or receipt-writer error became a confirmed failure.
See `/tmp/zpzeng/arch-remaining-evidence-1210/{group-terminal-integrated.log,group-slot-output-conflict}`;
same SIF and ordinary CLI as above, E2 structure_dir set to the fixture directory.

**Ordinary retry and Pose (C7).** At `c162af3f` the public ordinary CPU
MCMC recovery entry dispatched exactly one linked replacement only after
explicit approval of the original ID and native daemon terminal proof.
An interruption after the replacement was committed caused zero duplicate
issues; all five decision rows matched the uninterrupted control. With missing
proof or missing old mapping explicit approval added no sends. Commands, exit
codes and cold receipts: `/tmp/zpzeng/ordinary-mcmc-86-diAHfS/04_handoff.txt`;
public flag and exclusions in [reproducibility](reproducibility.md#explicit-retry-of-an-ordinary-cpu-mcmc-proposal).
This is not retry permission for unknown model requests.

Live Pose recovery remains BLOCKED. Two registered images at the original
PyRosetta revision `5e498f1409` require a serialization-enabled build for
native pickle/PackedPose. A real 48-atom two-chain control retained coordinates
on binary reopen but lost its one AtomPairConstraint, reset the energy-updated
flag and changed the cached total from 70.1695 to 0. No lossy substitute was
integrated. Evidence: `/tmp/zpzeng/arch-storage-native-1210-oD1iME/04_handoff.txt`.
The registered historical fixture path was missing; this is a reconstruction
of its contract, not the original run or proof of the next Decision.

**Final native group slot.** Commit `4ec6412e` admits a single staged
ordinary unordered MCMC substitution with two required ESMFold1 sources,
count=dispatch_count=1, prefetch=false. New independent Uplift run
`9eb90b549684466bb06fd31a6fa99d61` delivered its only attempt on
f102 GPU1, 23,500 MiB no-wait. Root ACDE and child VCDE (seed 71) made
four member forwards; the objective was constant zero, not an optimization.
The two child invocation IDs join to a single formal candidate, input, request
and slot. Offline verification on the integration tree read the public
delivery manifest via `verification/evaluator_unification/03_read_staged_group.py STATUS.json`;
output `/tmp/zpzeng/arch-remaining-evidence-1210/integrated-native-slot-cold.json`.
[Input](../verification/evaluator_unification/02_esmfold1_staged_slot.yaml)
and [exact commands and gates](../verification/evaluator_unification/01_group_scalar_acceptance.md).
This run took 125.09 s from registration to delivery. It is not an A/B:
no claim of increased throughput, eager multi-slot native preparation,
native group cold resume, cross-model equivalence or multi-GPU scaling.
Older unresolved native attempt IDs were not retried or reclassified.

**Gate roll-up (per-entry, not blanket platform certification).** A1–A3/A5/A6,
B1–B5, C1–C3/C6/C7, D1/D2/D5–D7, E1–E3/E5/E7/E8, F1–F6 and G1–G6
have entry-specific receipts and limitations in the per-package records above.
A4, C4, E4/E6/E9: N/A to these changes (no new joint generator, compiler
optimization or scientific ranking/replication study). D4: existing CPU
config and full installation *plan* exercised; no missing scientific settings
were inferred. C5 and the multi-GPU part of D3: unverified, no like-for-like
native scaling or speed experiment. C7 live Pose, D5 full matched GPU base
and unqualified evaluator/resource combinations remain blocked or guarded
as specified; passing narrower rows does not close them.

## Configured refinement retention, Beam refill and evaluator handles (2026-12-10)

**Scope.** f102 CPU only; real local-source `python -m astrolabe --config-dir "$PWD/config" run --task beam_refinement --no-chdir`, seed 17, no GPU/Slurm submission. The old serial baseline was extracted with `git archive 257482d5 -- astrolabe config run.py scripts/astrolabe`; no other worktree was used. The two-slot timing control used the same modified code on both sides, restoring only the old zero-ready predicate. Historical production runs were not resumed or reclassified.

**Serial, 20 generations.** One root + 20 evaluations, 20 proposals, one worker and one in-flight item. The explicit synthetic evaluator assigned `0.25 + 0.02 * step`; all 21 ordered candidate identities, parents, generations, scores and selection matched. Single-run elapsed time includes SIF/Python startup. Persistence time measures the body of `DataStore._persist_references`, not every filesystem write.

| Mode | Wall s | Closure calls / seconds | First / last 5 complete dispatch intervals (s) |
|---|---:|---:|---:|
| 257482d5 normal | 20.11 | 710 / 2.942 | 0.479 / 0.908 |
| New normal | 14.89 | 1 / 0.018, at final delivery | 0 / 0 |
| New explicit resume, uninterrupted | 18.55 | 710 / 1.575 | 0.374 / 0.381 |

Default configured refinement never creates a framework directory. A separate two-worker `Dummy.write_structure=true` run delivered all 21 advertised coordinate paths under `structures/by-sha256`; no exchange directory remained. The packed recovery path visited 3,405 members (including 2,122 proof hits) instead of the old 25,619 member visits. The store can stop at a verified *immutable subtree* rather than re-enqueuing every descendant. The branch state references immutable vector prefixes; the action references the state instead of containing another full copy. Storage still grows with new attempts/scores; these timings do not prove an asymptotic bound for every policy or backend.

**Interruption.** The controller was interrupted after committing evaluation 7 (8 including root), exit 130. Reopening the same output issued evaluation IDs 8–20 only, exit 0. The final Python, NumPy and CPU Torch RNG states, seeds, scores and selection matched the uninterrupted run. Wall times for the two invocations were 14.85 and 16.60 seconds; this is one interrupted trajectory, not two independent samples.

**Beam.** Two isolated CPU workers; 90 proposals, 32 evaluations including root on both sides. Synthetic frozen proposal transport: 18 ms per proposal plus 660 ms at the start of each six-proposal batch; dummy infer: 430 ms. Compare adjacent nonempty proposal batches within the same generation after both workers have completed an inference. Gap is max(0, earliest new-batch infer start minus latest prior-batch infer end), using actual start/end timestamps, not the sleep requested. At starts 31/37/43/49/85 the old ready depths were all zero; new depths were 1/2/0/0/1. Old gaps: 286/282/576/331/335 ms; new: 0/0/563/329/102 ms. The median fell from 331 to 102 ms. An empty supply or a genuine generation barrier can still leave idle time; this is not GPU utilization evidence.

**Failure and ownership.** A synthetic CPU handler failed inside the real OwnedModelDaemon via the isolated configured CLI. Evaluation 0, worker PID 3118674, outer request `227a69d4c12b1df8751547218af163211dfb7ee6be37028446cf885eec91fbbc`. `.trajectory/evaluators.sqlite` recorded issued/running/failed; `daemon_handles` mapped the attempt to daemon PID 3118979, generation `5f3c6e1ba8124a3fba704e04f69a5db6`, RPC `62439c9196ed40b599818fceda8821f2`. The daemon committed `failed` in its own socket-directory outcomes DB before response delivery. The process exited. Reopening returned `RecordedFailure` and did not submit a second RPC. Missing native terminal proof remains uncertain, never an automatic retry. No inner Slurm submitter exists on this code path.

**Repeat the runs.** Exact f102 runners, frozen base, raw CLI stdout and timestamp streams: `/tmp/zpzeng/astrolabe-root-cause.aoz4sg`. Set a **fresh** label for each new initial output. The wrappers use the existing Astrolabe SIF and local config, not the system CLI shim pointing at a different worktree. The explicit acceptance-only timing/fault adapter is retained at `verification/runtime_recovery/01_configured_refinement_cpu/`; place this directory on the CLI interpreter's PYTHONPATH **only for these runs**. For Apptainer set the variables using its APPTAINERENV_ prefix.

```bash
D=/tmp/zpzeng/astrolabe-root-cause.aoz4sg
S=(search.execution.mode=serial search.execution.workers=1 search.execution.in_flight=1
   search.width=1 search.proposals_per_parent=1 search.proposal_batch_size=1 search.proposal_cap=20)
export APPTAINERENV_ARENA_STEP_SCORE=1 APPTAINERENV_ARENA_TRACE="$D/repro-normal.jsonl"
"$D/run_metrics" repro-normal "${S[@]}"                    # run_base_metrics: pinned baseline
export APPTAINERENV_ARENA_TRACE="$D/repro-cut.jsonl" APPTAINERENV_ARENA_CUT=1
"$D/run_metrics" repro-cut "${S[@]}" +search.execution.retention=resume  # expected 130
unset APPTAINERENV_ARENA_CUT
"$D/run_metrics" repro-cut "${S[@]}" +search.execution.retention=resume search.resume=true \
    out_dir="$D/repro-cut/out/beam_refinement/001_run"
unset APPTAINERENV_ARENA_STEP_SCORE
B=(search.width=2 search.proposals_per_parent=18 search.proposal_batch_size=6
   search.proposal_cap=90 search.max_evaluations=50 +search.execution.async_mutator=true)
export APPTAINERENV_ARENA_PROPOSE=0.018 APPTAINERENV_ARENA_BATCH_DELAY=0.66 APPTAINERENV_ARENA_INFER=0.43
APPTAINERENV_ARENA_OLD=1 APPTAINERENV_ARENA_TRACE="$D/repro-zero.jsonl" "$D/run_final" repro-zero "${B[@]}"
APPTAINERENV_ARENA_TRACE="$D/repro-low.jsonl" "$D/run_final" repro-low "${B[@]}"
unset APPTAINERENV_ARENA_PROPOSE APPTAINERENV_ARENA_BATCH_DELAY APPTAINERENV_ARENA_INFER
APPTAINERENV_ARENA_DAEMON=1 APPTAINERENV_ARENA_TRACE="$D/repro-daemon.jsonl" \
    "$D/run_daemon" repro-daemon +search.execution.retention=resume    # expected failure
```

Gate C2/C5/C7, D1/D2/D6, E1/E2/E5 and G3/G5: PASS at the CPU configured CLI scope above. No unit/hash tests, model/GPU numerical validation, live Slurm, historical unknown reconciliation, or cross-version checkpoint migration. Standalone architecture-ratchet execution was excluded by the entry-only verification restriction.

## TMP15-RF3Pocket.v1 · ZBV CPU preflight (2026-12-09)

**Result:** the tmp15 CCD input reaches the configured Foundry constructor and native
CPU input parser. The frozen search is **not runnable** with its original loss.
Baseline: `b34890956e5bb9731f93506f3d9fec74037efd52`; historical reference:
`269234b3:run.py::_validate_nonstandard_backend_compat` (ligand-only override gate).
No old scorer, daemon loop, inference defaults or scheduling code was imported.

**Contract.** Runtime aliases become `Input.user_ccd` and a single CCD ligand.
RF3 accepts a matching `fixed_ligands.<physical chain>` mmCIF override: the
non-polymer definition and supplied heavy-atom conformer must agree. This
bounded route requires neutral atoms, explicit internal bonds/leaving flags and
no heavy leaving group. It is not RF3 PTM or general CCD-code lookup support.
`evaluate_core` projects the required CovalentBond. Both RF3 transports already
consume the same prepared JSON path: its ligand component now contains the
request's CCD tables plus the verified atom sites, not just a residue code.
The selected native CIF must contain the ligand atoms and the declared single
bond before publication; keep its `_struct_conn`, rather than round-tripping
the atoms through a structure-only writer.

### Measured receipts

- Frozen CLI dry-run: **exit 2**, retired `LigandMPNN` spelling and
  `unknown loss 'ligand_sample_weighted_score'`. The startup-only diagnostic
  changes the spelling to `mpnn/backend: ligandmpnn` and uses `iptm` solely to
  reach the evaluator; it never evaluates proposals or an acceptance rule.
- Before the patch, that diagnostic reached `prepare_pipeline_math` and failed
  with `nonstandard_residues ... RF3=rf3` (exit 1).
- After the patch, keeping the unused legacy `sample_scoring` field reached the
  **real** Foundry constructor, then failed (exit 1):
  `BaseInferenceEngine.__init__() got an unexpected keyword argument 'sample_scoring'`.
  Only the isolated positive probe omits that field. Neither change is a
  scientific substitute for the old five-sample score.
- Positive probe: **exit 0**. The configured sequence, seed, checkpoint path,
  protein-template setting, ZBV source and Cys13 SG–CAB declaration were not
  changed. Real production stage validator, folding-input builder, evaluator
  projection, stdio transport, daemon parser/cache and Foundry constructor.
  The harness substitutes inspection/replay **instead of** loading the checkpoint
  or calling model inference. The worker compared named heavy atoms and all 46
  internal bonds including aromatic order, not just atom/bond counts.

Worker receipt (parameters in order: recycles, diffusion steps, samples):
```json
{"ccd_leaving_atom":"HLNK","native_heavy_atoms":43,"internal_bonds":46,"interchain_bonds":[[["A/CYS/13/SG","B/ZBV/1/CAB"],1]],"sampling":[10,50,5],"seed":20274993,"native_json":"step_000_AB","add_missing_atoms":false}
```

AtomWorks warned that ZBV is absent from its built-in CCD and it cannot use that
dictionary to infer leaving groups/charges. The path component retained the
declared leaving hydrogen HLNK; the observed atom array contained the 43
explicit heavy atoms, not HLNK. This is **not** a validation of downstream
reference features, protonation or arbitrary ligand chemistry.

| Actual negative input | Refusal observed |
|---|---|
| Override CCD ID `BAD`, alias ZBV | startup validator: `RF3=rf3` unsupported |
| Same ID, different internal bond order | `differs from USER_CCD in _chem_comp_bond.` |
| Unknown SG or CAB atom name (separate inputs) | `Missing RF3 protein bond endpoint A/CYS/13/BAD_SG`; `Missing RF3 ligand bond endpoint B/ZBV/1/BAD_CAB` |
| Retained CIF with the CAB connection changed only in a scratch copy | `Missing RF3 output covalent bond or endpoint` |

The unaltered historical step-146, seed-20274993, sample-2 CIF passed output
parsing; its complete native `_struct_conn` was retained in the canonical CIF.
This tests a file format, **not** sequence correspondence to the canary.
Zero new predictions, scores for design decisions, GPU jobs or SLURM jobs.

### Reproduce on f102 (CPU only)

Run from the specified Astrolabe worktree. Foundry source checkout at validation:
`3a6be09795f805a999dbb5ef1fe2c4d8a44a24f7`; daemon interpreter and checkpoint
are taken from the canary. No changes to that checkout or to the project inputs.

```bash
W="$PWD"
P=/xcf26/zpzeng/project_run_log/zewu_task/004_optimize_tmregion_and_pocket
R=002_tmp15_pocket_optimization/02_rf3_covalent_loop_temp03/02_rf3-perf-and-fixed-backbone-mutators
cfg="$P/config/$R/01_TMP15-RF3Pocket.v1-canary.json"
model="$P/runs/biliverdin-closed-loop-20261119/posthoc/interim-20261119-205928/review-zbv/structures/tmp15-a-zbv_step_146_AB_seed-20274993_sample-2_model.cif"
s=$(rtk proxy mktemp -d /tmp/zpzeng/rf3-ccd-cpu.XXXXXX)
gh=/xcf26/zpzeng/.gh_container
deps="$gh/envs/astrolabe-startup-deps-20261106"
host() { rtk proxy env CUDA_VISIBLE_DEVICES= TMPDIR="$s" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W:$deps" /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python "$@"; }
probe() { rtk proxy env APPTAINERENV_CUDA_VISIBLE_DEVICES= APPTAINERENV_TMPDIR="$s" APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_PYTHONPATH="$W:$deps" "$gh/envs/_gh_apptainer/bin/apptainer" exec --bind /xcf26,/xcfhome,/tmp/zpzeng "$gh/images/Astrolabe_a13_schema_runtime_20261118.sif" /alphafold3_venv/bin/python scripts/validation/01_rf3_ccd_preflight.py "$1" "$model" "$2"; }

host -m astrolabe run --standalone "$cfg" --profile --dry-run    # expected 2
rtk proxy jq --arg o "$s/out" '.mutator.mutator_terms.Pocket |= (._type="mpnn" | .backend="ligandmpnn" | del(.model_type)) | .loss.loss_terms.comp={"_type":"iptm"} | .out_dir=$o | .raw_model_results_dir=($o+"/raw")' "$cfg" > "$s/probe.json"
host -m astrolabe run --standalone "$s/probe.json" --profile --dry-run > "$s/resolved.yaml"
probe "$s/resolved.yaml" "$s/scoring-field"                     # expected 1
rtk proxy jq 'del(.evaluator.rf3.sample_scoring)' "$s/probe.json" > "$s/ccd-only.json"
host -m astrolabe run --standalone "$s/ccd-only.json" --profile --dry-run > "$s/ccd-only.yaml"
probe "$s/ccd-only.yaml" "$s/acceptance"                        # expected 0
host scripts/validation/architecture_ratchet.py                 # expected 0
```

**Gate status for this scope.** A1/A2, B1/B4, C6, D6, E1/E5, F1–F5,
G1–G4/G6: PASS at the CPU boundaries above (including expected refusals).
`python3 scripts/validation/architecture_ratchet.py`: exit 0; repeated under
the host Python 3.11 for full AST checking, exit 0 with zero regressions.
Unchanged scheduling, cache speed, GPU inference, model numerics and scientific
search outcomes: N/A to this CPU-only change; none measured. Original scoring
chain: BLOCKED outside the CCD scope. No merge or deployment.

## 2026-12-10 · RFD4 per-proposal selectors

Baseline `f7844dcf`, including the accepted RF3–ZBV covalent input. f102 used the Astrolabe Python in
`Astrolabe_a13_schema_runtime_20261118.sif`, Proteina source `ed63183a7f27`,
and the `a06e2509c7033b010fc43614e9fd840303588502` weights snapshot.
The [selector configuration and CPU reproduction](rfd4_codesign.md#固定骨架反向折叠)
use the accepted structure as the coordinate source for each proposal.

| Gates | Observed behavior |
|---|---|
| A3, A4, B1–B4, D2 | `scripts/validation/01_rfd4_inverse_folding_cpu.py` on tmp15–BLA recovered the 55-site legacy mask and independently specified backbone and sidechain masks. Moving ligand B by 100 Å in a scratch copy changed a nonempty 6 Å interface to an empty mutation selection. |
| C6, D6, D7 | Readback of the native annotated CIF recovered the ligand OB/OC acceptors, protein A1 N donor and a 0.25 alanine condition. Excluded cysteine received zero on released sites while unspecified phenylalanine retained its native unset value. Cached and journal-replayed requests retained the frozen plan. |
| D1, F1, F3–F5, G1, G3, G6 | `astrolabe run --standalone case.yaml --overlay examples/01_rfd4_inverse_folding.overlay.yaml --dry-run` resolved the overlay. `python3.11 scripts/validation/architecture_ratchet.py` passed. |
| Covalent integration | The actual TY3 step-0 parent and ZBV CCD produced a native 2,039-atom dataset item on CPU. In the collated model batch, SG–CAB connected tokens 12 and 276 with order 1, path length 1 and bound CAB charge −1. Selecting A9–17 released eight residues, protected A13 and conditioned 43 ligand atoms. |

The f102 GPU qualification used one RFD4 proposal per case with the local weights
and native inverse-folding preset. The free-BLA case used only a sequence-based
diagnostic loss. In its 6 Å pocket, nine A-chain sites were released and six
changed, all inside the mask. For the 48 conditioned heavy atoms, the maximum
raw coordinate difference was 32.514 Å and the aligned RMSD was 0.054 Å. The
raw difference includes the model frame translation. The optional RMSD gate
uses the aligned measurement. No coordinates were copied back to the output.
Uplift run `6c75558fdf8944a4ae3d2339ddacebc8` delivered the parent and the
generated proposal. The first technical attempt lacked GCC; the next sampled
output exposed the inherited 0.001 Å source-frame gate. These were retries of
the same sample. Runtime and receipts: `/tmp/zpzeng/rfd4-dynamic-selectors.hlAz6M/`.

On the TY3 Stage C input, f102 GPU run `4993a8f229b64f73b084c4cdfa4a67fc`
used the original `bootstrap_structures` file, `structure_source: mutator.rfd4.structure`,
A9–17, the two ligand HB acceptors and the native inverse preset. The trajectory
seed was 17 and the sampled proposal seed was 18, as in the free-BLA run. With
both protein coordinate selectors omitted, the loaded model consumed the eight-site
release and the 43-atom ligand coordinate mask. Six residues changed (R11K, A12M,
K14E, R15I, D16T, R17K). The native CIF retained the Cys13 SG–ZBV CAB single
bond and CAB charge −1. The parent and generated distances were 1.119 and
1.142 Å, respectively. The short parent distance predates generation. The
sequence-only diagnostic stage produced no RF3 prediction. Uplift delivered the
native records; the generated structure is in the RFD4 request cache under
`704e9a63bd17799203e46020a1ee56602970c3d9a580f34a491451036da2a3c9/generated.cif`.
The CPU canary also resolved a real publication after acceptance, rejected a
subsequent attempt and verified that the next request still used the accepted parent.

## 2026-12-09 · RFD4 fixed-backbone inverse folding (CPU acceptance)

Baseline `b34890956e5b`, branch `zewu/rfd4-inverse-folding-20261209`. Reused the
existing mutator, startup schema, native request, resident loader and trajectory journal.
The [overlay](../examples/01_rfd4_inverse_folding.overlay.yaml) contains the sequence
allowlist; neither the worker nor the planner contains a tmp15-specific site.
[Behavior and commands](rfd4_codesign.md#固定骨架反向折叠).

On f102: Astrolabe host `/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python` (3.11);
native `/xcfhome/yhliu/002_software/001_conda/envs/rfd4-proteina/bin/python` (3.12),
source `/xcfhome/yhliu/002_software/123_RFD4_Proteina` at `ed63183a7f27`,
local model snapshot `a06e2509c7033b010fc43614e9fd840303588502` (fingerprinted,
not loaded). Accepted input: `config/rfd4-partial/tmp15-bla-start.cif` in the
`004_optimize_tmregion_and_pocket` project. The 55 one-based A-chain ordinals
match both the historical `tmp15-a-bla.yaml` pocket selector and the complement
of the 183 `sequence_locked` sites in `bla-conditions.json`. Seed 17.

| Gates | Status and evidence |
|---|---|
| A3, A4, B1–B4, C6, D2, D6, D7 | PASS (CPU). `CUDA_VISIBLE_DEVICES='' python scripts/validation/01_rfd4_inverse_folding_cpu.py` composed the example, prepared the real input and round-tripped AtomWorks conditions. 238 Cα fixed (also N/C/O), 183 protected, 55 sequence-release, 43 fixed ligand atoms; one legal fixture substitution was applied. Mask/mode conflicts, covalency, backbone or ligand displacement, altered CCD stereo, wrong chain and protected substitution rejected. Legacy partial parameters and full-noise inpaint remained distinct. |
| C1, C7 | PASS at the loader/request and disk-replay boundaries. Installed `rfd4-generate --cfg job generation=inverse_folding` returned true / resampled_forward_marginal, no partial times. The CPU canary substituted weight loading and numerical sampling, used Proteina's actual CIF writer, checked the backend cache hit, closed/reopened the ordinary trajectory journal and recovered the proposal with a producer that would fail if called again. Not a GPU daemon or whole-trajectory interruption test. |
| D1, F1, F3–F5, G1, G3, G6 | PASS. Public `./scripts/astrolabe run --standalone "$TMPDIR/case.yaml" --overlay "$PWD/examples/01_rfd4_inverse_folding.overlay.yaml" --dry-run` resolved the inverse preset and exact mask. An initial standalone preset tripped the retired evaluator marker; the delivered overlay owns no evaluator. `python3 scripts/validation/architecture_ratchet.py` passed without raising ceilings. Scratch transcripts: `/tmp/zpzeng/rfd4-if-cpu.fFIKuDAm/{overlay-dry-run,writer-canary,final-ratchet}.log`. |
| E5, F6, G4 | PASS for scope: no GPU/Slurm dispatch. Numerical sampling, GPU admission/performance and whether an actual model output passes the strict source-frame displacement limit remain **unverified**. The fixture is not a design or evidence of fitness. |

## 2026-12-06 · Native protein installation on Huahui

**Status: native installation and strict doctor passed; the original GPU
acceptance task is being repaired and retried with authorization.** The public entry is `astrolabe setup --software
protein,alphafold3 --runner-backend native --root ROOT --af3-weights AF3_DIR`.
`scripts/install.py` reuses the existing selected-submodule preparation,
repository patches, host environment installer and public AF2/MPNN downloads.
The native dependency recipe contains only this selected stack and does not
install PyRosetta or another prediction model. The launcher executes the
declared native Python and profile environment directly; model consumers and
scientific controls are unchanged.

On `HH-GPUSVR-01` (Ubuntu 24.04), the existing source checkout and authorized AF3
parameters are reused under `/data/zengzhengpeng`. The installation invocation is:

```bash
cd /data/zengzhengpeng/Astrolabe
.venv/bin/astrolabe setup --software protein,alphafold3 \
  --runner-backend native --root /data/zengzhengpeng/astrolabe-assets \
  --af3-weights /data/zengzhengpeng/astrolabe-assets/weights/af3
```

The original installation process exited successfully. Its single-owner lock
is `ROOT/.locks/native-install.lock`, receipt is
`ROOT/assets/native-install.json` (`installed`, import smoke `passed`) and log is
`ROOT/protein-native-setup.log`. CUDA devices are hidden during installation.
The receipt's `inference_executed: false` describes setup, not later acceptance.
The prepared environment includes Python 3.11.17, PyTorch 2.8.0, JAX 0.6.0,
AF3 3.0.1, AF2 2.3.2 and ProDy 2.6.1. AF3 C++ build and `build_data` completed;
the actual resource package reads a 52,302-entry CCD.

Strict `astrolabe doctor --task release_protein --python-deps --strict
--show-ok` passed in the activated environment. Editable AF3 installations can
split their top-level search paths: checks now locate the data through the
same `alphafold3.constants.converters` resource package used by the model,
rather than assuming the first top-level package location owns the pickles.

GPU acceptance retains one Uplift run and one frozen input under
`ROOT/cache/native-check`: run `6d9de079e7ef4a389263981c79e2101c`, output
`03_huahui_native`, task `02_release_protein`. The input keeps seed 1729, one
80-residue protein, AF3 one sample and three recycles, with `steps: 3` and
the canonical `mpnn` mutator backend `ligandmpnn`. Three steps mean the initial
AF3 evaluation plus two mutation/evaluation rounds. AF3 explicitly selects
logical CUDA device 0. The physical device is RTX 5090
`GPU-3ec7eab5-bb9a-5a8c-75e8-2603f09fd292`, with a 24,576 MiB shared reservation
and no-wait admission. No Slurm job or new installation is submitted.

The first two attempts (`b2d13b964d7842aa91a779225030211e` and
`aa461bd7d36044cc90fa0acc6043f032`) exited before model loading because two
initialization paths directly resolved the unused mandatory `ananas_path`.
Both paths now use the existing optional-resource selection semantics. Public
attempt diagnoses are retained as `11_attempt_diagnosis.json` and
`13_retry_diagnosis.json`; original failures remain in the same run. The user
explicitly authorized further technical retries of this task. A GPU claim alone
does not establish GPU inference.

Attempt `b29c1a13a4174c5380ec35535ca3087f` passed both initialization sites and
reached AF3 inference, but structure extraction rejected NaN/inf coordinates.
Its public diagnosis is `16_retry_diagnosis.json`; a targeted native-log check
identified the underlying error hidden by the outer `OutcomeUnknown` wrapper.
The model process had exited and no owned GPU process remained. Native setup
now retains AF3 v3.0.1's upstream
`XLA_FLAGS=--xla_gpu_enable_triton_gemm=false` setting. The existing
`--no-setup-host-envs` option refreshes activation from the installed Python and
assets without source preparation, bootstrap, dependency installation or
downloads. That actual configuration refresh and import check passed
(`19_native_config_refresh.txt`), and the active profiles contain the flag.
Its effect on the NaN failure remains under GPU acceptance in
`20_gpu_retry.jsonl`; the seed, model, attention implementation and input are
unchanged.

Applicable acceptance boundaries:

| IDs | Status | Evidence / boundary |
|---|---|---|
| B1, B3, F1 | PASS | Scoped owner/consumer inventory; existing host installer, downloads, launcher and model consumers retained. Isolated branch `codex/huahui-native-setup` from `96170988`. |
| B4, C6 | PASS for CLI controls | Actual source installer rejects unsupported native software. An invalid native Python path exits 2 before CLI/model initialization. |
| D1, D2 | PASS for plan/dispatch | Public `setup --dry-run` selects native; complete source installer dry-run lists native Python, sources and assets. Actual native-profile `astrolabe doctor` succeeds with the existing CPU Python. |
| D5, D7, F5 | PASS for installation | Original native setup completed, AF3 C++/CCD preparation and import smoke passed, and activated strict doctor passed. Existing checkout, not a new clean clone. |
| F3, F4, F6 | PENDING | Commit integration, final documentation and installation outcome to be recorded at completion. |
| C3, E8 | PENDING | Authorized retry of the same three-step input is in progress; actual GPU/model completion is not yet qualified. |

The recipe's unified pip dependency resolution and existing `env_setup.py
--plan` succeeded on Python 3.11. Installation checks do not establish GPU
execution, three design steps, numerical equivalence or model quality. AF2/AF3 use `--no-deps` to retain the explicit
Blackwell runtime pins; upstream distribution metadata still declares older
dependencies, so `pip check` alone is not the acceptance criterion.

<a id="typed-science-and-branch-pipeline-closure"></a>
## Typed science and branch-pipeline migration

`Astrolabe-8pm.8.1`, `.6.3` and `.1.6` now use the domain scientific owners,
same-parent bounded supplies, shared native request queues and independent CPU
Score capacity. The registry has 201 explicit Loss scopes (194 object,
7 aggregate); unknown units stay unknown. Required unavailable values reject
instead of becoming numerical zero. Mutation acceptance and stage entry keep
separate commits. A deduplicated proposal retains its own scoring context,
not the context whose ordinal happens to equal its evaluation ID.

Independent read-only review and actual CLI checks cover the clean source at
`7d8c3459`: fixed-seed ordinary/stage/prefix controls, multi-parent batch Beam,
native CPU queue overlap and unknown/cancellation, and FK/MCTS startup/recovery.
The final BioEmu2 Uplift no-wait canary on f101 RTX3090 delivered one root and
two children with the existing preview snapshot, seed17, bf16/EDM and one
frame per evaluation. All three coordinates and measured objectives were
managed into Structset. Exact commands, Gate evidence, retained failures and
specialized-method limits are in
`/tmp/astrolabe-final-evidence/22_acceptance.md` and its linked records.

This does not qualify same-card simultaneous inference, multi-GPU execution,
all specialized native numerical methods, convergence or speedup. AF3's
same-instance serialization and broker fence remain; count>1 crash resume is
explicitly rejected, and Score receipts are count-bounded rather than covered
by a new byte/RSS admission policy. Existing unseeded Rosetta repacking remains
numerically unqualified in its broad comparison; scope declarations do not
change its algorithm or native seed protocol.

<a id="mutator-visibility-structure-sync"></a>
## 2026-12-05 · Mutator visibility and structure synchronization

**Status: partial.** `Astrolabe-4o9.3` and `.4` bind each Mutator's
`see_previous_mutations` to its input sequence. Explicit `true` reads confirmed
upstream edits; explicit `false` reads the parent. Omission preserves the
existing route-specific default. Already edited shared sites remain protected
against a second mutation. No residue allocation is introduced.

On local `main@ff63d269`, the public CLI ran the same synthetic shared-Segment
input, seed 17 and budget 2 twice. At the first accepted step, the A sequence
was `ACDEWRHIKLMNP` with XMix visibility enabled and `ACDEWGHIKLMNP` with it
disabled; see `/tmp/astrolabe-4o9/main-visibility-true/mutator_composition/001_run/scores.csv`
and the corresponding `main-visibility-false` path. This is a sequence-only
CPU control, not a model prediction.

When a Mutator is explicitly allowed to see confirmed upstream point edits,
the structure-input owner can synchronize those edits using the existing
PyRosetta `MutateResidue` route. Original coordinates remain separate. A
binding records the actual producer, edit and parent constraints. A temporary
sampling lock prevents a second edit without being mistaken for an original
fixed-site constraint. The original combined implementation failed on that
distinction; the corrected real ordinary and proposal-batch input paths, along
with fixed/locked/PTM/covalent rejection controls, are recorded in
`/tmp/astrolabe-4o9/visibility-sync-constraints/astrolabe/mutators/logs/visibility-sync-constraints/reproduction.md`.
No sync JSON sidecar is added. B-factor confidence consumers reject the derived
coordinates rather than treating newly modeled atoms or parent confidence as
measurements for the edited sequence.

**Acceptance:** A3/B4/F5 PASS for the listed CPU sequence, coordinate-input,
constraint and rejection controls. A3/A5/C7/F6 remain BLOCKED for complete
native-model inference, all Mutator families, transition-gate inputs, full
search/recovery and PyRosetta C++ RNG equivalence. The empty-Selector warning
and skip rule is still being implemented; it is not implied by this result.

## 2026-12-05 · Best-candidate sample evidence

**Status: partial.** For serial configured refinement with a declared native
sample plan, `Astrolabe-4o9.7` binds existing saved samples to the actual
candidate, producer and comparison context, and retains all candidates tied for
the highest scalar score. It does not change Beam width or selection. In a
four-evaluation CPU control with scores `0.2, 0.8, 0.8, 0.4` and width 1,
both best candidates' saved two-sample evidence survived scratch cleanup and
cold DataStore reopening. The original and missing-reference controls are in
`/tmp/astrolabe-4o9/retention/outputs/4o9-7-retention/acceptance.txt`.

If sample retention is required but the isolated handoff is not implemented,
or a best candidate's saved reference or field coverage is incomplete, the
existing raw directory is retained with a warning and an unavailable cleanup
status. This does not turn a successful evaluation into a scientific rejection.
With no native sample retention requirement, the existing cleanup rule remains.
The real cleanup controls and their inputs are recorded in
`/tmp/astrolabe-4o9/retention/outputs/4o9-7-retention/cleanup-fix-acceptance.txt`.
No per-candidate provenance JSON is added. Existing historical data was not
removed.

**Acceptance:** C7/D6/F5 PASS only for the recorded serial native sample and
cleanup controls. A6/C2/D6/F6 remain BLOCKED for the full contract: isolated
handoff, ordinary trajectory, Pareto fronts, incomparable stage contexts,
additional user filters and other raw formats are not covered. A saved Raw's
coverage is the declared sample fields, not arbitrary future Loss queries.

<a id="bioemu2-configured-beam-cold-start"></a>
## 2026-12-05 · BioEmu2 configured Beam cold start

**Status: partial; the later three-evaluation Beam control is recorded below.** Starting
from `3a6e4147`, the actual `astrolabe run --standalone ... --dry-run` rejected
BioEmu2 `model_sharing: shared` because its static isolation declaration still
described the old private client. The declaration now permits daemon registry
attachment; shared subprocess mode still fails before dispatch. The existing
`parallel_refinement._shared_models` collector now calls the root Evaluator's
`prepare_shared_model()` as it already did for nested Evaluators. This changes
no search loop, evaluation seed, candidate admission, ordering or GPU slots.

The real configured Beam CLI completed the legal root `ACDEFGHIKLMNPQRSTVWY`,
seed 17, on f102 RTX 3090 GPU0 using the existing BioEmu2 preview snapshot,
`bf16-mixed`, `matmul_precision: high`, EDM, one sample and no compilation.
Admission remained no-wait with a 10 GiB GPU budget, two CPU slots, 24 GiB RAM,
1 GiB output and one device execution slot. Native owner PID 3903720 loaded
once; predictor PID 3908392 attached through the published resident registry,
and CPU Score PID 3903683 consumed the raw receipt. Evaluation 0 retained
candidate `ef7e43d1d6d3a16b10fe2e2baba7db3c8831ad8f152438c5478d655252359550`,
System, seed, request and scoring identity across raw and Score receipts. The
declared request-contract metric `sequence_residue_fraction(W)` was 0.05 and
the final Beam selected evaluation 0. One real frame passed native physicality.
All leases released, the owner was reaped, pending peaked at zero, and observed
owner VRAM peaked at 2432 MiB; this is not a request-memory qualification.

Evidence and exact configuration are in
`/tmp/astrolabe-4o9/beam-bioemu2-evidence`: `root-run-cache.log`,
`root-contract-cache.yaml`, `runtime-cache.json`, `observed.json`, raw/Score
receipts, native owner logs and `admission-cache.jsonl`. The first startup
failed on a read-only container cache before any infer; `root-run.log`, its
ledger and `attempts.json` retain that failure and the linked cache-only
technical attempt. Profiling's 0.1 s NVIDIA probes timed out and observed
process exit; the healthy admission ledger supplies resource evidence. No
validation scripts, unit/hash tests or queued jobs were added or run.

The frozen pairs `(ACDEFGHIKLMNPQRSTVWY, 17)` and
`(WYVTSRQPNMLKIHGFEDCA, 18)` cannot form the requested simultaneous batch
under the existing configured Beam contract: policy starts with one root,
only admits child proposals after a measured parent exists, deduplicates the
root's candidate label, and fixes every evaluation to the repeat seed. With
only those two candidate sequences, at most one unseen child remains; a
second seed is not a second candidate. The second frozen request was not
issued. Input/seed-policy expansion requires a scientific decision, not a
runtime fallback. The existing owner remains the implementation location.
Multi-candidate ordered delivery, cross-candidate host/infer overlap, crash
recovery and throughput are unverified. No CUDA-kernel or multi-infer overlap
is claimed; the earlier 108 ms native infer-lease observation is not a Beam
observation. B3/B4/C3/F3/F5 PASS for the stated wiring and single-root
request. At that checkpoint A6/C1/C2/C7/F6/G1 remained blocked for the
two-candidate run.

### Follow-up: one root and two children on configured Beam

The first request to reuse two independently sampled sequences with different
seeds could not represent one Beam run: the existing policy starts from one
root and uses the repeat seed for all evaluations. A separate synthetic control
therefore used the existing policy with one root, two distinct MCMC children,
and seed 17 for each of the three evaluations. The configured BioEmu2 preview
model and weights, `bf16-mixed`, EDM, `matmul_precision=high` and one frame per
evaluation were unchanged within this control. It used f102 RTX 3090 GPU0,
no-wait admission, a 10 GiB GPU budget, 24 GiB RAM, two CPU slots and one infer
slot. The three candidates completed in evaluation order 0, 1, 2; the Beam
retained 0 and 1 under its existing tie rule. Each of the three actual sequences
had one W among 20 residues, so the configured sequence-fraction score was
`0.05` for each. The native sample for each candidate passed physicality.

One resident model PID loaded weights once. For this single three-evaluation
control, evaluation 2's CPU preparation lease overlapped evaluation 1's infer
lease by approximately `0.742 ms`; evaluation 1's CPU Score lease overlapped
evaluation 2's infer lease by approximately `37.984 ms`. Peak active infer
leases were one. All 22 issued leases were released and the owner was reaped.
See `/tmp/astrolabe-4o9/beam-bioemu2-synthetic-evidence/handoff.md` and
`observed.json` in that directory for identities, request intervals, input
configuration and failures. These are lease intervals, not CUDA kernel traces,
and one control is not a throughput comparison. It does not establish concurrent
infer on one GPU, general backend support, a speedup, or crash/unknown recovery.

## 2026-12-05 · Initializer modes and BioEmu2 preparation

**Status: partial.** `Astrolabe-4o9.10` unifies random, amino-acid-set and
XMix sampling under `initializer.kind: sequence_sampling` and explicit
`sampling.method`. `mask_mix` and PSSM retain their distinct algorithms.
Retired `initializer.mode`, top-level sampling fields and old interpolations
fail before dispatch with migration guidance. On the recorded synthetic CPU
inputs, twelve baseline/candidate CLI pairs with seed 17 preserved the initial
sequences and first MCMC proposal; commands and results are in
`/tmp/astrolabe-4o9/initializer-evidence`. XMix at zero probability still
consumes its Bernoulli RNG, so it is not declared equivalent to random.
DPLM/RFD3/RFD4 cross-role reuse is not covered by this change.

`Astrolabe-4o9.5` extends the existing BioEmu2 resident owner with a two-request
bounded CPU preparation pipeline and one model-execution thread. On f102 RTX
3090, two distinct candidates each produced one native frame with the existing
BioEmu2 model, `bf16-mixed`, `matmul_precision=high`, no compilation and
no-wait admission. The native request record observed 108.346 ms of CPU
preparation overlapping another request's infer lease; peak device execution
was one. A separate real `BioEmu2Evaluator.evaluate_core` call for each
candidate attached to one model PID and returned one frame each. Evidence is
`/tmp/astrolabe-4o9/cpu-prepare/.v1-bioemu2-native/observed.json` and
`/tmp/astrolabe-4o9/cpu-prepare/.v1-bioemu2-evaluator/observed.json`.
The public-evaluator observation did not itself record overlap. These runs do
not prove a CUDA-kernel overlap, concurrent GPU tasks, Beam/Score pipelining,
memory-byte bounds, end-to-end recovery or throughput improvement.

**Acceptance:** B4/F5/G1 PASS for the tested Initializer CLI inputs and
retired-config diagnostics. C1/C3/F5/G1 PASS only for the specified BioEmu2
native and public Evaluator requests. A2/A3/A6/C2/C7/D6/F6 remain BLOCKED at
the full cross-role and Beam-pipeline boundary. Other models, precisions,
weights, sample sizes and GPU scheduling behavior were not tested here.

## 2026-12-05 · `Astrolabe-4o9` first integration batch

**Status: partial.** The six independently owned worktrees started from
`0b9d4f02`; their accepted changes are integrated on `codex/4o9-integration`.
The task, dependencies, worktree paths and remaining work are recorded in
`bd show Astrolabe-4o9`. Original runs, inputs and the separately modified
`vendor/protenix` worktree were not changed.

| Boundary | Evidence obtained | Not established |
|---|---|---|
| Scoped Scores and Loss | CPU `LossEngine → measure_configured_scores → snapshot/restore → scores_to_evidence → ObjectiveRegistry.scalar` preserved actual candidate, request, alias, units and missing status. A real serial Sequence/MCMC Beam run evaluated one root and one proposal with seed 17 and read the configured Loss at `/tmp/astrolabe-4o9/serial-integration-v1/trial_prefetch/001_run`. Observation provenance is inline in the existing typed record; no per-observation provenance file is added. | Most registered Loss methods lack reviewed scope declarations. Multiple Evaluator averaging and ordinary decision/stage bindings are not implemented. The real isolated Score worker has not been verified. |
| MPNN family | The CPU native runner compared ligand, protein, soluble, per-residue membrane and global membrane weights against `0b9d4f02`; the tested probabilities matched. Three backends' conditional logits and protein/soluble far-apart calls also matched on the recorded inputs. Global membrane label 1 is an intentional fix: the baseline did not forward the configured label. | NeMO did not become ready within the 45-second initialization attempt; the normal 600-second limit was not tested. Guided membrane composition screening and GPU execution remain unverified. Eight `config/test*.yaml` legacy examples are not migrated. |
| Mutator composition | Real `astrolabe run --proposal-only` on `verification/trial/composition.yaml` with `mode=pool`, seed 17 and budget 2 produced one unique candidate from four draws, with independent MCMC and XMix edits; public receipt `/tmp/astrolabe-4o9/merged-pool/mutator_composition/001_run/proposals.json` reports `selection=realized`. The worker also checked overlap, cutoff, joint samples, and ordinary durable recovery at `/tmp/astrolabe-4o9/proposal/outputs/4o9-proposal-check`. New ordinary `mutation_proposals/<step>/<slot>.json` files are not written. | Per-Mutator visibility and all ordinary combination paths remain incomplete. High-entropy cutoff units and unavailable probabilities are not interchangeable across all backends. Existing historical files were not removed. |
| Selector structure source | CPU `construct_position_selector`, `prepare_exclude_sites` and `PredockerInvocation` used two explicit coordinate inputs; configuration rejected a missing or ambiguous alias before dispatch. Commands and inputs are in `/tmp/astrolabe-4o9/structures/astrolabe/selectors/logs/source-c73301f1/reproduction.md`. | Category-qualified references, structure-set selection, upstream sequence-to-structure synchronization and all empty-selection warning/skip paths remain incomplete. |
| Branch completion and recovery | `NativeBranchTrial.perform/recover` on CPU observed jobs 2 then 1 while delivering 1 then 2; a completed suffix survived durable Runtime reopen. An unknown earlier request remained unknown and was not resent. | CPU preparation overlapping GPU inference, same-GPU multi-request qualification and throughput are not established. A real isolated shared-Score attempt with Sequence exited because that evaluator has no shareable native model client; see `Astrolabe-4o9.5` and `Astrolabe-4o9.6`. |

The public CLI preview on `verification/trial/composition.yaml` showed
`mode=pool`, `selection=realized` and no cross-Mutator ranking. An explicit
old `rank_by=entropy` was rejected with a migration message. The synthetic CPU
runs used the existing a13 Apptainer runtime and no GPU or queue. The preceding
isolated attempts that lacked a shared owner, contained an unsupported gate,
or selected the non-shareable Sequence backend are failures, not successful
evaluations or new scientific samples.

**Acceptance:** A2/A5 pass only for the explicit Score/Loss/typed projection
and snapshot inputs above; full multi-producer and invalidation coverage is
blocked. A3 passes only for the described CPU proposal and recovery paths;
ordinary visibility and native GPU samples are blocked. A6/C2/C3 remain
blocked on complete Beam behavior and real staged GPU execution. B4 passes for
the exercised MPNN, ranking and Selector startup diagnostics; the remaining
legacy callers and backend combinations are not closed. C7 passes only for the
described Runtime and ordinary trajectory recoveries. D6/F4/F5/F6/G1/G6 are
BLOCKED at the full-migration level; evidence and pending owners are linked in
the Beads children. No GPU speedup, full numerical equivalence or complete
retirement of legacy paths is claimed.

This is in-place migration on baseline `b537b8a`, not a second engine. Public CLI, Hydra/Python entry points, family registries, search rules and CSV consumers remain the compatibility boundary. No end-to-end model or GPU test was run for this change.

The [module roadmap](development/module_roadmap.md) links the current development
contracts, handoff checks, and open decisions. This ledger records acceptance
evidence separately from those contracts.

**2026-12-05 · Open, design only:** The user requires Beam candidates to overlap
CPU preparation, GPU inference and CPU scoring, and to use multiple concurrent
requests on one GPU when safe. The [Evaluator open-work checklist](development/10_evaluator_unification_remaining.md#beam-evaluator-open-work)
records the actual owners, known gaps, retry/unknown fences, and closure criteria;
the [pipeline analysis](development/08_evaluator_score_execution.md#evaluator-pipeline-review)
distinguishes existing AF3 evidence from unimplemented or unverified capabilities.
The [implementation dependency order](development/10_evaluator_unification_remaining.md#beam-evaluator-dependencies)
places issued/unknown reconciliation and resource fencing before concurrent dispatch;
CPU preparation, GPU qualification and Beam interface work can then progress in
parallel. Retry defaults remain a user decision. Full staged execution remains
pending; bounded completion-receipt work is recorded in the integration batch
above. No GPU run or new performance qualification is claimed here.

| Area | Implemented | Limit |
|---|---|---|
| Registered state | RuntimeState owns constants/variables; RuntimeContext binds a store; facade has no per-field mirrors. | Legacy globals and native backend state are not independent concurrent trajectories. |
| Mutation decision | One commit helper and ordered attempt/revision/assessment observations. | Existing policy, RNG and stage transactions remain authoritative. |
| Evidence | Isolated input dispatch; immutable request observations; clone/filter/merge provenance; unknown sample groups. | Not a complete native prediction-batch or chemical-state archive; do not infer sample identity. |
| Structural derivation | Rosetta hook records source-to-derived paths and operation. | Other processors are not automatically assigned invented provenance; confidence belongs to the original prediction. |
| Lifecycle | Deduplicated explicit shutdown/close, RF3 and peptide runner delegation, factory-failure cleanup. | Backend-internal construction failures and full device-memory release require backend-specific verification. |
| CPU overlap | Serial evaluator calls, ordered finalization, backpressure, propagated context. | No GPU scheduler or changed search policy. Final results remain retained; not a total-memory bound. |
| Persistence | Atomic compatible CSV/provenance plus additive terminal execution audit. | No cross-file transaction, power-loss durability or exact checkpoint/resume. |
| CPU dependency | NumPy confidence losses register without importing Torch. | Real tensor/device paths need their own environment evidence. |
| Cold preparation | [Incremental preparation is a cross-module design requirement](development/module_handoffs.md#incremental-preparation). Selector representative coordinates reuse unchanged chain preparation. AF3 and RF3 reuse unchanged native MSA rows before evaluation. | Unproven dependencies trigger a full rebuild. A cache hit does not reuse predictions, scores or sample identity. See the CPU replays for [Selector](../verification/selector/preparation-replay.md), [AF3](../verification/evaluator_unification/af3-incremental-preparation.md) and [RF3](../verification/rf3_preparation/README.md). |
| AF3 compilation reuse | Immutable 40-token policy at native tokenisation; inclusive preferred 256/512/1024 windows; JAX disk-cache setup/reset and a persistent host mount for native containers. | Explicit old bucket lists retain nearby/exact behavior. No output cache or same-result promise across different padding; JAX 0.4.34/cuDNN still needs its qualified PJRT serialization fix. |
| Module profiling | Opt-in shared configuration, spans across execution owners, process/resource sampling and offline HTML/JSON/Perfetto reports. | Diagnostic host spans and device samples do not prove kernel parallelism, scientific equivalence or performance improvement; original scientific and cleanup owners remain authoritative. |
| Fresh root raw import | Explicit `root_prediction_receipt`, original worker validation, new raw/import/Score evidence; root inference count zero. | Not checkpoint migration; fresh isolated fixed-request root only, unchanged prediction inputs/assets. Child predictions and old unknown fences unchanged. |
| Predocker structure boundary | Assembly-keyed structures in/out; `small_molecule.method` selects the existing engine, optional AutoDock all-alanine preprocessing, one HADDOCK3 default block, and shared `align(...)` expressions. New operations do not consume confidence arrays. | The historical score-selected hotspot adapter is kept explicitly for compatibility. Existing Vina penalty metadata and HADDOCK3 dynamic binding-site behavior stay on their existing owner paths. |
| Static expression preflight (`Astrolabe-8pm.9.4`) | Shared type/signature contracts and cached ASTs for active score dependencies, stage/Predocker/reference gates, Selectors and posthoc filters. Parameter contracts distinguish scalar arguments, container elements and nesting; integer operations preserve their type. Posthoc numeric functions forward the declared parameter element contracts; NumPy clip keyword bounds accept null when exposed by the installed signature. Known unsupported constants fail before model construction. Original evaluators and decision policy remain authoritative. | [Contracts and runtime boundaries](development/expression_typecheck.md). Static acceptance does not establish native numerical equivalence, GPU execution or throughput. |
| Mutator preparation and composition supply (`Astrolabe-8pm.4.1/.4.2/.6.1/.6.2/.7.2`) | `dispatch_count` bounds candidate-input preparation, never speculative Evaluator calls; the fixed Trial budget and sequential Decision path are preserved. Parent/stage/input changes revoke unused permissions while retaining completed execution observations. | [CPU CLI replay harness](../verification/trial/composition_replay.py) covers matched Sequence and Predocker/all-alanine/Dummy CPU controls, candidate draws, score/budget parity, stale-slot handling, and isolated candidate coordinates. Historical acceptance material remains available: [composition report](../verification/trial/composition-supply.md), [gate matrix](../verification/trial/composition-gates.tsv), [same-parent supply](../verification/trial/common-parent-supply.md), [prefetch](../verification/trial/proposal-prefetch.md), and [vdM bank](../verification/trial/vdm-bank-supply.md). No native vdM/model/GPU, interrupted-resume, broad Mutator, PTM chemistry, or performance qualification. |

<a id="canonical-initialization"></a>
### Canonical initialization and shared references — Astrolabe-8pm.3.1/.3.2

Baseline `7aa2924192a18a76989d3236ff8a58b5e37ae24a`; worker branch
`codex/arch-six-initializer`, worktree `/tmp/astrolabe-six/initializer`.
The branch remains active for integration. This worker does not merge, push, close
Beads, edit `configuration.py`, edit vendor/Protenix, or run unit/hash checks.
The existing [mental model](repository_mental_model.md) and
[initializer/reference contracts](developer_guide.md#42-initializer) are updated in place.

**Implementation.** The registry has only `sequence_sampling`, `from_mutator`,
`generator`. Sampling modes become method/parameter choices; `all_a` and `x_mix`
normalize to `aa_set`. From-Mutator calls the existing capability-declared
`design_initial_sequences`; generator backends retain the existing DPLM/RFD3
runners, and RFD3 native sequence output does not require a Mutator. An explicit
post-generator Mutator is supported for RFD3. DPLM's single native bank has an
explicit sample count and seed, preserves fixed/shared constraints, and cannot
silently redraw or keep the old random sequence on failure.

`initializers/config.py` is the sole normalization boundary. CLI, task startup,
dependency/environment planning, argument pruning, config persistence, durable
profile guards and paper helpers delegate or consume the normalized form.
`structure_start` is retired as a runtime owner; an input-only null placeholder
preserves Hydra overrides, and old config/marker translation has no loop.
Named-file references are owned by `StructureReferences`; initializer, Mutator,
Predocker, reference Loss/gate and AF3/Protenix soft-select use that shared registry.
The actual TM-score/hotspot formulas and candidate selection remain on their
existing algorithms, now under `reference_selection.py`.

**Environment and input.** Final real checks use the existing
`GuidedHallucination_af3_licensed_a13_20260722.sif` image, Python 3.11.14,
Biopython 1.86, NumPy 1.26.4, OmegaConf 2.3.0, and the already available
jsonschema 4.25.1 site package (the lock requests 4.26.0; no environment was
installed or altered). `CUDA_VISIBLE_DEVICES` is empty and CPU thread counts
are one. Host Biopython 1.78 lacks the existing alignment consumer's
`is_nucleic` import; the retained failed host probe led to using the declared
SIF runtime rather than changing the alignment algorithm. A first API probe
also passed a processor where the native API required an alias; the corrected
probe registers and calls the actual processor owner.

The input is public LigandMPNN example `inputs/1BC8.pdb`, protein chain C, 93
residues. The known source is
`/xcf26/zpzeng/gitrepo/ligandmpnn/inputs/1BC8.pdb`; the local `reference.pdb`
contains that chain, `native.pdb` only renames it to A. The alignment control
adds `[15,-7,9]` Å. A declared nonrigid control adds per-residue
`[120*(i%3),70*(i%5),-80*(i%7)]` Å, retaining sequence and length. These are
engineering coordinate controls, not predictions or scientific performance
samples. No fabricated confidence or scores are injected.

**Executed evidence** is retained, untracked, in
`/tmp/astrolabe-six/initializer/acceptance/initializer/`; runtime artifacts and
raw PDBs are excluded from the implementation commit.

- `verify_cli.py` invokes the real `scripts/astrolabe run` in fresh processes.
  `cli-checks.json` records 21 commands and matching exit expectations: four
  canonical previews (including both generator engines), two sequence runs
  from `/tmp` with `--no-chdir`, the real-coordinate reference run, four
  fixed-segment sampling controls, seven config negatives, old-owner migration,
  duplicate-owner rejection, and an actual step-0 TM gate rejection.
- Seed 17, mutable length 12, aa_set AG produces `GGAAAAAAGAAG` on both runs,
  with distinct run/candidate identities. For `+MK 12 +GG`, mask fraction .5
  produces `MKXXXAAXXAXGAAGG` (six X); all-A and PSSM unit-A give
  `MKAAAAAAAAAAAAGG`; x_fraction 1 gives `MKXXXXXXXXXXXXGG`.
- `runs/sequence_verified/003_run/initialization.json` was read back after the
  structured budget addition: candidate limit 1, mutable sites 12, search
  steps/mutations charged 0, completed status, seed 17 and the same AG sequence.
  The saved `config.yaml` contains canonical kind/sampling fields.
- `consume_reference.py` uses actual `prepare_structure_input_scores`, the
  registered Predocker alignment processor, shared reference scores,
  `evaluate_reference_gate` and `select_reference_candidate`.
  `reference-behavior.json` records the same reference object, missing reference
  confidence `{}`, zero maximum CA alignment error, TM-score 1.0 for the
  unchanged/rigidly translated structure and 0.01075 for the declared nonrigid
  control. The binary is actual USalign Version 20241108. At threshold .95 the
  positive passes and the negative fails; soft-select chooses index 1 from two
  candidates. The CLI negative also exits 2 with the real TM gate diagnostic.
- `final-boundaries.json` records successful native-RFD3-without-Mutator and
  unresolved DPLM-option previews, incapable-Mutator rejection, and invalid
  reference-identity rejection. Its malformed-chain-key row initially exposed
  a real omission: an integer key passed preview. The original output is kept;
  after fixing the shared reference validator, the isolated public regression
  in `bad-chain-key-corrected.json` exits 2 before dispatch. The initial failure
  is not relabeled as a pass or erased.
- `boundary-readback.json` records lazy public preview module loading,
  initializer-only alias retention in parsed/saved config, and the native-RFD3 registry requirement with `mutators=None`. The actual
  constructor passed the Mutator check and stopped at the missing RFD3 repo
  asset; `boundary-readback-assets.log` preserves this blocked attempt. No
  successful native constructor or model execution is claimed.
- `git diff --check`, changed-module syntax parsing, changed-document local
  links and the untouched checklist TSV format are checked before commit.

Representative exact CLI commands (all fixture/config paths are declared):

```bash
./scripts/astrolabe run --standalone acceptance/initializer/sequence.yaml --print-config --dry-run
./scripts/astrolabe run --standalone acceptance/initializer/from-mutator.yaml --print-config --dry-run
./scripts/astrolabe run --standalone acceptance/initializer/generator.yaml --print-config --dry-run
./scripts/astrolabe run --standalone acceptance/initializer/dplm.yaml --print-config --dry-run
./scripts/astrolabe run --standalone acceptance/initializer/reference-consumer.yaml
./scripts/astrolabe run --standalone acceptance/initializer/negative-reference-gate.yaml
```

For the real checks the existing image was invoked via
`/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv`
using image
`/xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif`
and `/alphafold3_venv/bin/python`. Explicit `PYTHONPATH` entries were the
worktree and the existing JSON-schema dependency directory
`/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/config/001_execution_architecture/01_shared_contracts/10_evaluator_stage_real_validation/af3_cli_env/lib/python3.11/site-packages`.
The drivers set the selected interpreter first on PATH; output and raw paths
are explicit worktree-local directories. No site path was added to production code.

| Gate IDs | Status | Evidence / limit |
|---|---|---|
| A1, A6 | N/A | No CoreInput projection, new evaluator, or search/acceptance policy is introduced. |
| A2 | PASS | At the reference boundary, the actual shared consumer has coordinates and no prediction confidence; soft-select returns the real chosen candidate. Native evaluator numerical output is not revalidated. |
| A3, A4 | BLOCKED | Mutator initialization and RFD3 native sequence/structure integration are implemented; real native MPNN/RFD3 outputs and joint request/cache canaries were not run. This does not extend the worker's required CPU acceptance bar. |
| A5 | BLOCKED | Same-owner reference reuse and distinct-geometry consumers are checked; cross-process invalidation is not established, and no hash-only test is substituted. |
| B1, B3 | PASS | Existing owner inventory and one canonical registry/normalizer/reference store; no second search loop. |
| B5 | FAIL at reviewed `75e4d23` | Independent review found rejection of a real baseline-saved all-A configuration and stale live XMix interpolations. The hand-authored legacy sampling fixture did not cover the saved default structure block. Corrected by the review-fix acceptance below. |
| B2 | BLOCKED | Public previews, actual CPU sampling and real reference consumption pass; model-backed native dispatch/output remains unverified. |
| B4, C6 | FAIL at reviewed `75e4d23` | The listed negative cases passed, but alias-only capability checking incorrectly rejected the supported default canonical `mpnn` variant. Alignment also bypassed strict shared-reference validation; the previous reference probe used `length_only`. Corrected below. Parallel-init scheduling is unchanged. |
| C1 | BLOCKED | No real two-request DPLM/RFD3/MPNN residency/cleanup run. No load-count, performance or device-release claim. |
| C2–C5 | N/A | No queue, device admission, compile/feature cache or performance change is claimed. |
| C7 | BLOCKED | Canonical config/initializer payload and unsupported-profile guards are migrated; interruption/resume is not revalidated. Existing serialized result fields are retained. |
| D1, D7 | PASS | Launcher/parser and the recorded repository-external CPU run; installed model environments are not certified. |
| D2, D6 | FAIL at reviewed `75e4d23` | Earlier canonical fixture runs did not establish baseline-saved-config reload or live XMix parameter consumption. Both real caller paths failed independent review and are corrected below. |
| D4 | BLOCKED | Compose field hints and partial-overlay checks are migrated; interactive and Bash/Zsh completion round trips are not run. |
| D3, D5, E1–E9 | N/A | Repeat/device seed assignment and installation are unchanged; no scientific comparison, success-rate claim or scientific structure bundle. Targeted known worker files are read only as acceptance/debug evidence; no private structset scan. |
| F1–F3, G1, G3 | PASS | Existing owners, retained active worktree, scoped implementation commit and recorded real positive/negative checks. |
| F4–F6, G2, G6 | FAIL at reviewed `75e4d23` | The caller/variant/reference audit was incomplete; broad PASS claims exceeded the executed fixtures. Historical commands and failures are retained, with corrected coverage and native limits recorded below. |
| G4 | N/A | No subagents or GPU/cluster dispatch. |
| G5 | PASS | The operator reported the prior agent's HTTP 503 and loss of its replacement handle. Existing diffs, logs and receipts were inspected before continuing; new CPU checks use separate run directories. No unknown native request was replayed. The 503 is an agent-service failure reported by the operator, not a model result. |

**2026-12-04 continuation acceptance.** The existing worktree changes were
retained after the operator-reported HTTP 503 and lost replacement handle.
The owner migration remains the original scope; no production job, subagent,
unit test or hash check was started. The final implementation is committed on
`codex/arch-six-initializer` for integration; local `main` remains at the supplied
base and the worker does not push or close Beads. New evidence is retained under
`acceptance/initializer/finish-20261204/`, outside the implementation commit.

The following environment prefix was used for each command below, from
`/tmp/astrolabe-six/initializer`, except the two sequence runs executed from
`/tmp` using absolute launcher/config paths and `--no-chdir`:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --env 'PATH=/alphafold3_venv/bin:/usr/local/bin:/usr/bin:/bin,PYTHONPATH=/tmp/astrolabe-six/initializer:/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/config/001_execution_architecture/01_shared_contracts/10_evaluator_stage_real_validation/af3_cli_env/lib/python3.11/site-packages,CUDA_VISIBLE_DEVICES=,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1' \
  /xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif
```

| Command after environment prefix | Exit | Observable result / evidence in `finish-20261204/` |
|---|---|---|
| `./scripts/astrolabe run --standalone acceptance/initializer/sequence.yaml --print-config --dry-run` | 0 | Canonical `sequence_sampling`; `preview-sequence.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/from-mutator.yaml --print-config --dry-run` | 0 | Named reference plus initializer-only Mutator; `preview-from-mutator.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/generator.yaml --print-config --dry-run` | 0 | RFD3 with explicit post-generator Mutator; `preview-generator.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/native-rfd3.yaml --print-config --dry-run` | 0 | RFD3 without post-generator Mutator; `preview-native-rfd3.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/dplm.yaml --print-config --dry-run` | 0 | DPLM generator; `preview-dplm.log`. |
| `/tmp/astrolabe-six/initializer/scripts/astrolabe run --standalone /tmp/astrolabe-six/initializer/acceptance/initializer/sequence.yaml --no-chdir` (twice) | 0 | Seed 17, 12 mutable sites, `GGAAAAAAGAAG`, distinct candidate/run IDs, candidate limit 1, zero search steps/mutations charged; `run-sequence.log`, `run-sequence-repeat.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/reference-consumer.yaml` | 0 | Exact 93-residue chain through generated-coordinate evaluator and real USalign gate; `run-reference.log`; `runs/reference_consumer/005_run/scores.csv` records TM-score 1.0 and acceptance. |
| `/alphafold3_venv/bin/python acceptance/initializer/consume_reference.py` | 0 | Same named reference in Mutator input and actual alignment Predocker; zero CA alignment error; TM scores 1.0/0.01075 pass/fail threshold .95; soft-select chooses index 1 of two candidates; `reference-consumers.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/negative-reference-gate.yaml` | 2 | Actual step-0 rejection, TM-score .01075 below .95; `run-reference-rejected.log`, `runs/reference_rejected/003_run/scores.csv`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/sequence.yaml --overrides 'initializer.sampling.aa_set=Z task_name=initializer_failed'` | 2 | Real initializer failure, explicit error and original partial sequence retained; `run-initializer-failed.log`, `runs/initializer_failed/001_run/initialization.json`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/finish-20261204/legacy-reference.yaml` | 0 | Supported old reference fields translate to the shared registry; real gate still passes; `run-legacy-reference.log`. |
| `./scripts/astrolabe run --standalone acceptance/initializer/finish-20261204/legacy-sampling.yaml` | 0 | Old `mode: all_a` saves as `kind: sequence_sampling`, `method: aa_set`, `aa_set: A`; real output `AAAAAAAAAAAA`; `run-legacy-sampling.log`. |

The two new legacy fixtures copy the existing sequence/reference configurations
and change only task identity and the fields being migrated. The original
`legacy.yaml` also supplies `supplemental_structures` to MCMC, which has no such
constructor input; its retained real run fails with exit 1. The attempted
Hydra deletion in `run-legacy-supported.log` is reapplied by the standalone
overlay and still fails. These are failed checks, not evidence of successful
legacy execution. Supported legacy reference execution uses the separate
fixture above. The invalid MCMC configuration was already unsupported at base.

Eleven public pre-dispatch negatives were independently rerun with the command
`./scripts/astrolabe run --standalone acceptance/initializer/NAME.yaml --print-config --dry-run`.
Each exits 2 with its cause and no native dispatch: NAME is
`negative-unknown-kind`, `negative-ambiguous-mode`,
`negative-unsupported-post-mutator`, `negative-dplm-redraw`,
`negative-duplicate-reference-owner`, `bad-chain-key`,
`bad-reference-identity`, `negative-unregistered-path`, `incapable-mutator`,
`recovery-inactive-rfd3`, or `recovery-conflicting-backend`.
Logs use the corresponding NAME under `finish-20261204/`.
The final `git diff --check` exits 0. With the same environment prefix,
`/alphafold3_venv/bin/python acceptance/initializer/review_tree.py` exits 0:
43 changed/new Python modules parse, 111 local documentation file links exist,
and the unchanged checklist has 46 unique rows with seven columns. Evidence:
`finish-20261204/tree-review.log`. These are syntax/document checks, not unit
tests or native model qualification.

**Open validation / owner / exit criterion.** The initializer/native-backend
owner still needs real bounded RFD3, DPLM and LigandMPNN samples with fixed seeds,
model assets and request/sample/cleanup receipts, including RFD3's native branch
and its explicit post-Mutator branch. The reference/Loss owner still needs a
real hotspot-enabled multi-chain input through the unchanged expression and
threshold formula. The reference/cache owner needs the full cross-process
identity/invalidation check. Recovery and interactive owners still need their
public interruption/resume and completion round trips. These remain unverified,
not silently passed.
Legacy direct paths/partial structure mappings, DPLM post-Mutator composition
without coordinates, and model-backed durable recovery are explicitly
unsupported rather than pending hidden fallbacks. Beads stays open for integrator review.

**2026-12-04 independent-review corrections (parent `75e4d23`).** All four
findings are fixed on the same active `codex/arch-six-initializer` branch.
The three mechanisms and the existing sampling, native-model, search and
acceptance algorithms are retained. Evidence is in the existing untracked
`acceptance/initializer/review-fixes/` directory (`R` below). No unit tests,
hash checks, subagents, queued jobs or native model calls were used.
The historical FAIL rows above describe the reviewed head, not the corrected
CPU results below. Original failures and intermediate checks remain available.

The environment is the existing f102 a13 SIF and JSON-schema site described
above, with immediate CPU resources, empty CUDA visibility and one thread.
The exact prefix for the commands below is:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv --bind /tmp:/tmp \
  --env 'PATH=/alphafold3_venv/bin:/usr/local/bin:/usr/bin:/bin,PYTHONPATH=/tmp/astrolabe-six/initializer:/xcf26/zpzeng/practice_arena/224_astrolabe_architecture_handoff/config/001_execution_architecture/01_shared_contracts/10_evaluator_stage_real_validation/af3_cli_env/lib/python3.11/site-packages,ASTROLABE_PY=/alphafold3_venv/bin/python,ASTROLABE_RUNTIME_ACTIVE=1,CUDA_VISIBLE_DEVICES=,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1' \
  /xcf26/zpzeng/.gh_container/images/GuidedHallucination_af3_licensed_a13_20260722.sif
```

`ASTROLABE_PY` and `ASTROLABE_RUNTIME_ACTIVE` bind the already selected
interpreter; they avoid dispatching a second container from a site launcher.
The initial baseline attempt without them failed during site runtime setup
because an inherited model mount was unavailable; its log is retained as
`R/baseline-generate.log`. The corrected baseline run used the same prefix
with `PYTHONPATH=/xcf26/zpzeng/gitrepo/Astrolabe:<same schema site>`, source
`7aa2924`, and the absolute baseline launcher and `R/baseline-input.yaml`.
It exited 0 and actually saved the legacy all-A configuration, including the
inert default structure block, under
`R/baseline-runs/review_baseline_all_a/001_run/config.yaml`.

| Required public/CPU reproduction (after prefix) | Exit and observed result | Evidence |
|---|---|---|
| `./scripts/astrolabe run --standalone acceptance/initializer/review-fixes/baseline-runs/review_baseline_all_a/001_run/config.yaml --print-config --dry-run` | 0; canonical `sequence_sampling`, `method: aa_set`, `aa_set: A`, empty structure registry and no initial structure selection. | `R/final-baseline-saved.log` |
| `./scripts/astrolabe run --standalone acceptance/initializer/review-fixes/xmix-canonical.yaml` | 0; real SequenceEvaluator CPU trajectory constructs and calls XMix. The fixture takes its initializer and XMix term directly from the live preset; seed 17, length 12, steps 2. | `R/after-xmix-canonical.log`; `R/runs/review_xmix_canonical/001_run/config.yaml` and `scores.csv` |
| `/alphafold3_venv/bin/python acceptance/initializer/review-fixes/reference-consumers.py` | 0; actual registered AlignmentProcessor, `mutator_path` and `scores()` all reject strict C→A against 93 A residues with the same actionable mismatch. | `R/final-reference.log` |
| `./scripts/astrolabe run --standalone acceptance/initializer/review-fixes/mpnn.yaml --print-config --dry-run` | 0; `from_mutator`, alias `initial_mpnn`, `_type: mpnn`, default probability variant is accepted. Unsupported tied/backend variants still exit 2. | `R/final-mpnn.log`; `R/public-previews.json` |

The XMix old-interpolation fixture also runs through the real CPU trajectory:
`./scripts/astrolabe run --standalone acceptance/initializer/review-fixes/xmix.yaml`
exits 0 (`R/after-xmix-legacy.log`). Actual `build_mutators` readback via
`/alphafold3_venv/bin/python acceptance/initializer/review-fixes/xmix-readback.py`
exits 0 and reports `XMixMutator`, `x_fraction=0.8`, `aa_set=null`, and the
19 allowed residues (C excluded) for both fixtures. Their saved configs use
only canonical sampling interpolations. Both original trajectories produced
`XXQXXXXXWXIX` at initialization and selected zero mutation sites at step 1;
these establish interpolation consumption and invocation, not nonzero-edit
or native-model qualification. The absolute canonical command was also run
from `/tmp` with `--no-chdir`, exit 0 (`R/final-xmix-outside.log`).

The structure probe has five declared controls, all observed: strict mismatch
at length 93, permissive same-length redesign, length-only mismatch at 92,
strict exact sequence, and a strict reference cached before changing the
current sequence to 93 A residues. The three consumers agree in every case.
The mismatch includes reference `seed_reference`, mapping `C->A`, lengths
93/93, first difference 1 (M/A), and the instruction to check sequence/mapping
or explicitly select `length_only` for intentional same-length redesign.
`R/before-reference-reset.log` preserves the original alignment bypass and
the cached-score bypass; `R/before-reference.log` retains the initial driver
failure from omitting the required RuntimeState reset, corrected before use.

**Sibling audit.** The implementation reuses the existing configuration
normalizer, registry, MPNN factory and shared reference owner. All 63 live
preset blocks using old modes (including archived paper recipes) now declare
canonical mechanisms; the only live parameter interpolations are canonical
XMix references. Two child sampling presets explicitly clear inherited DPLM.
`/alphafold3_venv/bin/python acceptance/initializer/review-fixes/preset-inventory.py`
uses the actual composed-config loader and normalizer for all 66 presets
declaring initializer. `R/presets-before.json` and `R/presets-final.json` have
identical effective initializer configurations and no errors; the intermediate
two inheritance failures remain in `R/presets-after.json`. The changed preset
paths are recorded in `R/migrated-presets.json`.

Searches covered `config`, `docs`, `tests/fixtures`, `astrolabe` and `run.py`.
Legacy input fields remain in the compatibility defaults, migration boundary
and fixtures that exercise old inputs/invalid aliases; no fixture contains a
live interpolation into deleted top-level sampling fields. The explicitly
unimplemented framework sketch remains a proposal. The RFD3 environment guide
and structure-initializer diagnostics now use canonical public field names.
Shared-reference consumers audited are ExistingStructureInitializer, Mutator
supplemental score projection, AlignmentProcessor, reference-selection score
construction, and the TM/hotspot/soft-select consumers of that validated score
snapshot. `source_path` validates sequence policy on each read; lazy named-path
resolution avoids validating unrelated declarations, and cached `scores()`
rechecks the source/sequence contract before reuse. No raw shared-reference
path bypass remains in these consumers.

`/alphafold3_venv/bin/python acceptance/initializer/review-fixes/public-previews.py`
exits 0 for 22 public CLI cases: 15 MPNN configurations (8 supported variants
accepted, 7 unsupported or invalid configurations rejected), six active or
malformed legacy structure requests rejected, and the real saved all-A config
accepted. The six structure requests change source, chain_map, partial mapping,
unknown fields, numeric false, or null chain_map separately; none is discarded
as an inactive default. A real complete legacy source/map still migrates:
`./scripts/astrolabe run --standalone acceptance/initializer/review-fixes/legacy-active-structure.yaml --print-config --dry-run`
exits 0 (`R/legacy-active-structure.log`).
The initial 20-case preview attempt had two incorrect positive expectations:
logits with the default side-chain context is invalid. Its 18 matching cases
and two failures are preserved in `R/public-previews-initial.json`; the final
22 cases retain those rejections and add explicit valid logits controls with
`ligand_mpnn_use_side_chain_context=0`. They are separate configurations, not
additional independent scientific samples. No failures were deleted.

| Checklist IDs | Current status | Evidence / boundary |
|---|---|---|
| A1, A2, A4, A6 | N/A | No Evaluator projection/output, joint-generator algorithm or search-control change in these review fixes. |
| A3 | BLOCKED (native); CPU boundary PASS | Real XMix instance/config consumption and MPNN pre-dispatch variant selection above; native MPNN initialization/proposal output is not run. |
| A5 | BLOCKED (full); in-process guard PASS | Cached strict-score/current-sequence reproduction passes; cross-process content/mapping invalidation is not qualified. |
| B1 | PASS | Branch/worktree inventory, read-only `bd show Astrolabe-8pm.3.1`, caller/preset/source inventory, retained existing owners. |
| B2, B3 | N/A | No new backend, task path, registry family or control loop. |
| B4, B5, C6 | PASS | Four reproductions, full 22-case startup denominator, complete legacy mapping control, and canonical/legacy real XMix consumption. No native dispatch in rejected CLI cases. |
| C1–C5, C7 | N/A | No lifecycle, resource, performance or recovery changes or claims. |
| D1, D3–D5 | N/A | No new CLI surface, GPU repeats, completion, installation or bootstrap implementation. Existing installation is not recertified. |
| D2, D6, D7 | PASS (CPU scope) | 66 composed initializer configs unchanged, actual saved legacy reload, canonical saved XMix interpolations, and repository-external CPU run. |
| E1–E4, E6–E9 | N/A | Engineering config/coordinate controls only; no scientific batch, benchmark rate, selected structure set or figure delivered. |
| E5 | PASS | Claims are confined to exact CPU fixtures and preflight; no native-model, speedup or scientific-efficacy claim. |
| F1, F2 | PASS | Same single owners and active requested branch/worktree; Beads remains open, no merge/push or production entry change. |
| F3–F6, G1–G3, G6 | PASS | Scoped source/preset/docs changes; four real reproductions and sibling audit; historical claims corrected; `git diff --check` and syntax/document checks recorded in R. |
| G4, G5 | N/A | CPU-only immediate work, no subagents/cluster/native requests or unknown issued work. |

The remaining native-model, multi-GPU, residency/cleanup, hotspot and durable
recovery qualification stays with the owners and exit criteria already listed
above. These four corrections do not establish any of those capabilities.

Mutator review fixes (2026-12-04, accepted predecessor c56338f): retain tied MPNN
negative-state preparation; invalidate derived poses through partial assembly
merges; migrate the retired runner caller; omit diagnostic composition RNG from
Trial recovery. AB/AC intake, real PyRosetta surface selection, imports, four
bounded CPU CLI cases and completed-batch recovery passed, with zero new proposal
requests on resume. The retained CPU CLI harness is [composition_replay.py](../verification/trial/composition_replay.py). The dated, detailed predecessor evidence is retained in the [composition report](../verification/trial/composition-supply.md#review-fixes-20261204) and its [acceptance matrix](../verification/trial/composition-gates.tsv); those receipts document their original runs, not new qualification of the current implementation.
No MPNN weights, GPU, cluster, PTM or production throughput qualification; Beads
remain open and this branch remains active for integration.

### Predocker unification acceptance

Baseline `34f498b`, f102, 2026-12-01; actual f102 CPU runtime and three
hand-authored structure inputs (PDB reference, PDB mobile, and its mmCIF copy)
were used for alignment. The PDB/PDB and named-file/mmCIF routes returned the
reference atom positions to file precision, including an unselected chain
and the ligand; the original path and coordinates stayed unchanged. Mutator
input preparation consumed the derived path without changing source scores.

Native `small_molecule` calls delivered PDBs for centroid placement,
dimer-interface placement and one Vina request (one CPU and one requested pose).
In the Vina output only the selected protein chain was changed to alanine; the
ligand and other chain were present. The native fpocket invocation on the
small input did not return a pocket file: the existing centroid fallback
returned a readable structure. The prior same-basename regression read
8, 18, then 8 Å for chain B Cα through two writes and the first input's cache
hit. CLI dry-runs covered valid combined configuration and both HADDOCK3
spellings, as well as rejection of a missing named reference, unsupported
alanine preparation and active RAPiDock. The valid HADDOCK3 spellings
resolved to the same class; the native executable was not run.

The interactive `astrolabe config compose` entry wrote a `small_molecule`
alias with `method: centroid` and an `align` alias with the explicit
expression, after the prompts were driven through a terminal. The migrated
`container_ligand_matrix_smoke` template passed the native CLI dry-run.

The geometry, Vina, fpocket, editor and configuration logs were retained
with the developer's acceptance artifacts, not in the source tree.
AutoDock-GPU and PLACER inference, a positive fpocket pocket, and production
deployment are not verified by these checks.

The [Predocker bank ownership replay](../verification/predocker_state/README.md)
uses baseline `aa91b35` and the real LigandMPNN input preparer. It verifies
same-name and rewritten inputs, C2 case ownership, all native Vina poses before
ranking, the next cached draw after an owner-state restore, and per-step
penalties for the current request's fallback. No prediction or Trial resume
was performed.

### RAPiDock response bank integrity

The runner keys v5 banks by the score checkpoint, the configured confidence
checkpoint if present, and the model parameter files alongside them. It reuses
a file reference when the path and its sub-second change time remain stable.
For whole-second change times, each asset check reads file contents because
an equal-size rewrite can leave the file metadata unchanged. The readiness
exchange brackets score model loading. Dispatch and receipt checks
also cover the confidence model, which can load on its first use. A cache miss
retires a resident whose asset observation changed. An asset or output change
detected after dispatch leaves an unknown receipt and blocks replay.

The daemon publishes references to the ranked PDBs. The runner verifies the
ordered bank before returning or consuming any row. A missing or changed
candidate leaves the bank and its cursor intact and causes an explicit failure.
V4 disk records stay in their own key space. A fresh request can create a v5
bank. A legacy snapshot provides no weight provenance, so restoring its
cursor is refused. Current snapshots restore the exact bank and cursor under
the same model asset identity, and preserve provenance for previously seen
asset revisions.

The f102 CPU replay used the public runner and native JSONL daemon with a
controlled RAPiDock API. Two requests shared one resident model load. Warm and
cold hits and cursor restore issued zero native requests. Same-path score and
confidence checkpoint replacements each produced one new request on a new
resident. Candidate edit and loss preserved the cursor with zero new requests.
A change during lazy confidence loading, a disconnect, and a publication
failure each kept the original unknown request ID with no replay. Commands and
observations are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo69-rapidock-bank.3lsHt5MP`.

### RAPiDock request coordinate binding

The runner captures both coordinate files once per call. A v6 cache key uses
the captured bytes and file suffix for each role. A native request stages those
bytes under its retained request directory. The protein and peptide keep their
resolved target filenames in separate directories. A suffixless symbolic link
to a PDB therefore reaches the daemon with the target's `.pdb` suffix.
The daemon's output directory is separate from both inputs so its ranked-PDB
scan only sees outputs.

A verified cache hit does not stage files or send a request. A v6 bank
records both staged coordinate references with the ordered candidates.
Snapshot and restore verify these references and preserve the consumption
cursor. V5 disk receipts stay in their own key space. V5 snapshots cannot
restore a cursor because they cannot identify the coordinates read by the
daemon. A dispatch retains its staged coordinates even if the response is
unknown. The existing transport owner continues to fence replay.

The f102 CPU replay used a controlled RAPiDock API through the native JSONL
daemon. The baseline read B after the original peptide file was replaced
following dispatch. V6 read A when both original files were replaced after
dispatch, including with response caching disabled. A cold hit for renamed
copies and a v6 cursor restore each issued zero additional dock requests.
The recorded paths, receipts and commands are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo70-rapidock-inputs.mZ02nIqS`.
The suffixless-link replay verified `.pdb` dispatch and zero additional docks
on cold reads through the link or target for both relative and absolute links.
Its receipts are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo70-rapidock-links.5qgpRk3J`.

### RAPiDock resident source binding

V7 uses the same source identity for a response bank and for daemon reuse.
The identity covers `RAPiDock/API.py`, `inference.py`, the configured daemon
script and its Astrolabe runtime, plus Git `HEAD` and the worktree contents
of tracked source paths in `HEAD` or the index. These paths include Python,
Cython, native Python libraries such as `Geometry.so` and `PeptideBuilder.so`,
and shell, YAML, JSON and TOML files. The runner reads those files directly
even when Git reports the same status. Coordinate files and model checkpoints
keep their existing request and model asset identities.

Before issuing a native request, the runner retires a daemon whose loaded
source identity differs from the current source. Each new process receives
an empty, private Python bytecode cache prefix with bytecode writes disabled.
The bundled daemon requires those settings before model loading. This
bypasses timestamp-based bytecode for source-backed imports and preserves the
existing environment's bytecode files. The maintained runtime verifies that
Python resolved its API import to the configured checkout. A source change
observed around startup is rejected before dock. A change observed after
dispatch preserves the request ID and daemon generation as unknown, leaves
its request directory in place, and prevents bank publication and replay.

In a source tree without Git metadata, the source identity covers the named
entry files, including when Git is absent from `PATH`. A `.git` marker at
the configured path or its resolved target requires working Git enumeration.
Git metadata in an ancestor also requires enumeration. Empty `.git`
directories in ancestors, such as mount placeholders, are ignored.
Git errors other than the ordinary source-only
diagnostic also stop source observation. Keep untracked helpers, installed
packages, submodule contents, and dependencies outside the listed types
fixed while using the runner.
Custom daemon scripts must honor the Python launch flags. The checks observe
source at startup, dispatch and receipt boundaries. A temporary edit reverted
before the next observation can escape detection.

V6 disk receipts and staged coordinates remain in their original key space.
V6 state cannot restore a cursor because it cannot establish what the daemon
loaded. A V7 state restores under its current source identity and retains
each historical bank's source identity and cursor.

The f102 CPU replay used the native JSONL daemon with a controlled RAPiDock
API on Python 3.9 and 3.11. Two compatible requests shared one PID. Two
equal-size writes to a tracked helper produced B and C on separate PIDs with
the old timestamp bytecode still in place. Cold cache and current cursor
restore issued zero docks. A confirmed source change after dispatch issued
one dock and published no bank. The commands and receipts are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo74-rapidock-source.qh8So2Un`.

## Compatibility and recovery

`scores.csv` keeps its columns and multiple-assessment-per-step rows. Its existing full-history rewrite is now an atomic single-file replacement. The `incremental` argument remains accepted. The writer preserves destination permissions and symlink targets; serialization/replace failure preserves the old file and removes the temporary output.

`execution_audit.json` schema 1 separates invocation outcome, assessment acceptance, observed stage transitions, cached origins and observational errors. IDs are run-scoped, unknown native sample relationships are not guessed, and large array contents are explicitly omitted from this compact file. It declares `exact_resume: false`. Terminal publication errors are logged without changing scientific decisions; this file is neither a live checkpoint nor an all-or-nothing transaction with CSV/provenance.

Explicit contexts stay bound across a facade reset. Other legacy readers still use the active process-wide store. Migration must replace a writer and its consumers as one owned slice rather than maintaining two writable representations.

Normal direct stage rejection keeps the previously accepted mutation while restoring source-stage assessment. Consistency-gate seed/active attempts have their own boundaries. Rejected mutation attempts keep RNG consumption and can contribute to prefix early stopping.

The overlap default bounds unconsumed finalizations to `max_workers + 1`. Success results preserve request order. Errors are now surfaced in request order and backpressure stops later submission after an observed failure; this is an explicit error-handling improvement, not a claim of identical simultaneous-error precedence to the old unbounded producer loop.

### Ordinary trajectory recovery

<a id="trajectory-recovery-boundaries"></a>
#### 2026-12-04 boundary simplification

`Astrolabe-8pm.7.3`, branch `codex/arch-b2-recovery`, baseline `a0e00a3`.
`DurableTrajectory` remains the sole ordinary trajectory recovery owner.
`coordinator.drive` commits Trial successors and `Runtime` fences external
requests. A rejected Trial still consumes a round and RNG and retains its
assessment. The checkpoint represents the accepted candidate and committed
stage after that Trial, rather than a saved Python execution frame.

The field/consumer audit selected the following durable boundary.

| Stored data | Consumer and reason | Decision |
| --- | --- | --- |
| Initial candidate, initializer result and RNG after local initialization | `DurableTrajectory.prepare_pipeline` restores the initial input through `prepare_pipeline_state(apply_initialization=False)` before loading components; the initializer receipt is not replay permission | Retain one initial accepted boundary |
| Candidate, step, current/last stage, current scores, stage references, transition gate | `DurableTrajectory._restore`, `LegacyContext.apply_candidate`, `StageManager.restore_trajectory_stage`; preserves accepted sequence, stage reassessment and rollback seed scores | Retain |
| Decision scores, sequences, details, rows, assessments, attempt/revision counters and unscored rejections | `Decisions.make_mutation_decision`, prefix stopping, stage reassessment, `dump_results`, execution audit | Retain; historical scores are part of published evidence |
| Policy round budget, pending work, entry RNG and completed-call RNG receipts | `coordinator`, `AcceptedSuccessorPolicy`, `Runtime.bind` and `Runtime.call`; rejects and recovery consume the original random stream and budget | Retain under existing owners |
| Request binding, component, prepared references, reserved/issued/unknown/completed status and result | `Runtime.call` and owning adapter reconciliation; distinguishes reusable completion from uncertain execution | Retain; unknown is never an automatic retry |
| Proposal supply receipt, selector contexts, draw cursor, input files, prefetch request identity and pending state | `ProposalSupply.restore_checkpoint`, `_stage_draw`, `ProposalPrefetch.restore`, `PrefetchJournal.execute`; resampling would change proposals or RNG | Retain |
| Predocker banks, dynamic binding site, RFD4 state and retained generated publications | Predocker/Mutator restore methods and `_verify_generated`; bank cursors, feedback and published coordinates are not derivable from sequence alone | Retain |
| Evaluation audit invocations, transitions, cache reuses, observation errors | Terminal `execution_audit.json` and invocation numbering | Retain to preserve output semantics |
| Whole `runtime_config` numeric-tree snapshot | Its only checkpoint consumer was `_restore`; other consumers use live producer output | Remove |
| `publish_hipae_pae`, stack pre-update settings and conflict diagnostics | Built once by `_run_pipeline`; validated config is already part of the scientific contract | Reconstruct from the current verified pipeline configuration |
| Step, oligo, outprefix, updated sites, ignored/negative complexes, current alias and gate scratch state | `_advance_optimization_state`, `build_mutator_runtime_config`, mutation preparation and stage transaction owners overwrite them before consumption | Reconstruct at the next Trial |
| Mutator selector observations and pre-update source sequences | Mutation owners clear/rebuild them before evaluation and Decision within the same Trial; supply retains its own undispatched selector contexts | Do not checkpoint a second copy in `runtime_config` |
| `chain2proto` and `oligo2complex` scratch entries | `make_evaluation_runtime_config` inserts unset mapping placeholders on this route; it receives no explicit mapping, and mutation consumers derive mappings from restored input/evidence | Reconstruct as needed, without storing unset placeholders |
| `generated_structure_records` | Evaluator request binding checks the generated candidate's coordinate publication | Keep as an explicit checkpoint field |

#### 2026-12-04 Runtime attempt journal audit

`Runtime` owns typed component attempts, their call binding, paid-boundary
accounting, and RNG receipts. `DurableTrajectory` owns accepted candidates and
search progress. `ControlRun` owns policy state and pending Trial work. These
records share a Runtime store on durable runs, but each owner controls its own
recovery decision.

| Persisted Runtime field | Consumer and reason | Decision |
| --- | --- | --- |
| `key` and `binding` | `_call_owned_slot` checks work, named round, component, input manifest, request, paid boundary, and immutable references before it reuses an attempt | Retain; changed inputs conflict |
| `request`, `inputs`, and `references` | Operation preparation binds the frozen request and required evidence; completed recovery verifies the original references | Retain |
| `before` and `rng` | `Runtime.call`, `_terminal_rng`, and `recover_completed` restore or verify entry and terminal random state | Retain |
| `status`, `result`, and `error` | `Runtime.call` reuses completed results, reports recorded failure, resumes reserved work, or fences uncertain issued work | Retain; issued work is never resent automatically |
| Owner `Reconciliation.evidence` and optional `recovery` metadata | `_reconcile_owned` validates the owner proof, persists its evidence blob before publishing a terminal status, and records any linked completed-result recovery for idempotent reuse | Retain the owner evidence before terminal commit and the recovery metadata |
| `budget_charge` | Resume accounting keeps reserved, issued, failed, unknown, and completed calls charged; explicit recovery has zero additional charge | Retain |
| Persisted `preflight` checkpoint | No restore or runtime consumer reads it; `Runtime.preflight` rebuilds declarations from the active operations and contract | Remove the write; retain live preflight validation |

`Runtime.inspect_attempts(root)` exposes committed statuses without creating an
execution owner. It differs from `Runtime.attempts()`, which projects an issued
call to unknown for active recovery. `execution.json`, `execution_audit.json`,
and logs remain reports and diagnostics, not replay authority. Memory-only
Runtime state lasts for the process; the ordinary trajectory persists Runtime
records only when `recovery.mode=durable` selects `.trajectory`.

The current refill producer always writes `input_files`, `mutators` and
`generated`; the checkpoint always writes `dynamic_binding_site` and
`mutators`. Their consumers now require those fields rather than silently
substituting empty historical state. Optional `generated` and `transition_gate`
checkpoint records still correspond to real conditional
producers. Existing portable-native Decision and native Score codecs have
real portable-flow, refinement and archived-result consumers and are retained.
This change does not add a codec conversion path. Source identity already
rejects a journal created by a different implementation.

A missing completed result, RNG blob or checkpoint now raises
`RecoveryDataUnavailable` with the original attempt/checkpoint or trajectory
boundary and the missing path.
`DataStore` distinguishes a missing blob with `BlobUnavailable`, retaining
the existing `KeyError` catch contract. Unknown codec and invalid content
errors remain separate. Restore that original data from a verified
backup and resume the original directory. An issued-but-unknown request keeps
its original fence even if no result file exists.

The fix round adds the default-off `recovery.reevaluate_missing` authorization
to this same owner. `EvaluatorContract.deterministic_recovery` declares exact
output/RNG replay without external side effects. The registry validates that
capability before constructing components; SequenceEvaluator opts in. Other
backends, including native model backends, reject the explicit policy with an
unsupported reason. Missing input, RNG or accepted-boundary checkpoints still
reject continuation.

For a missing completed Evaluator result, explicit authorization permits
`Runtime.recover_completed` to use the existing call lifecycle once. The original
attempt, status, binding, inputs and RNG stay unchanged. A separate recovery
attempt links to it with `result_source=explicit_reevaluation`, missing-data
provenance and zero additional scientific budget charge. Recovery restores
the original before-state and verifies the original terminal RNG. Its result
envelope, public execution receipt and evaluation audit identify the new
response. The evaluation invocation ID contains `reevaluation-of-<original>`.
A lost recovery result never creates a second recovery attempt; an
issued/unknown recovery attempt retains the same zero-resend fence.


#### 2026-12-05 Runtime journal owner audit — Astrolabe-8pm.7.2

Worktree `codex/arch-b3-journal`, baseline `02eb62ae5d36ae9cffe06499863332f3fc4b5a12`.
This change retains the existing `Runtime` attempt owner and adds the public
`Runtime.inspect_attempts(root, work_id=None)` reader. It removes only the unused
persisted `preflight` checkpoint; live preflight validation remains. The reader
reports exact committed status, including `issued`, and decodes key/RNG through
registered codecs without creating an execution owner. Packed checkpoint-object reads
may let SQLite perform normal hot-journal recovery; the guarantee is no attempt-row
write or owner/model execution, not absolute filesystem immutability.

The CPU runs used the existing a13 container and startup dependencies, with CUDA
hidden and numerical libraries single-threaded. No model weights, GPU, cluster queue
or new dependency was used.

| Gate | Result | Evidence and limit |
| --- | --- | --- |
| B1, B3 | PASS | Existing Runtime, trajectory and control owners retained; persisted fields and consumers audited; acceptance uses the public Runtime reader rather than SQL for attempt status. |
| C7 | BLOCKED (formal checklist) | Real public-CLI crash/resume and no-resend cases passed below. The prescribed release execution suite and Runtime hash/self-test include prohibited tests, so formal C7 output was not run or claimed. |
| F1 | PASS | One attempt owner; trajectory checkpoints and ControlRun policy journal remain separate owners. |
| F3 | PASS | Scoped source/doc change; no evidence, logs, caches or other worktrees committed. |
| F4 | PASS | API, lifecycle, config distinctions and portable scratch commands match the implementation. |
| F5 | PASS (scoped) | Real CPU public-entry lifecycle and interruption/recovery exercised; limits are explicit. |
| G1 | PASS | Durable and memory-only public CPU lifecycles completed; interrupted trajectory resumed. |
| G5 | PASS | Issued/unknown fences, retained attempts and no-resend behavior checked; expected fault exits retained in scratch logs. |
| G6 | PASS | Commands, environment, evidence locations, expected rejections and unverified boundaries are recorded. |

The unchanged `config/profiling_cpu_example.yaml` ran through the public
`scripts/astrolabe run` entry. The durable arm selected
`recovery.mode=durable`, `recovery.resume=false` and
`recovery.owner=trajectory`; it exited 0 and exposed five completed attempts
with RNG receipts through the public reader. The same CPU configuration without
those overrides exited 0 with matching outcomes and no `.trajectory` journal.

The typed harness `python -B scripts/validation/runtime_journal_replay.py SCRATCH`
exited 0: completed result/RNG reuse, terminal failure reuse, child interruption
after an fsynced owner receipt, `issued -> unknown -> completed` reconciliation,
proof rejection, retained budget, no resend and memory-only behavior passed. This is
supplementary typed CPU evidence, not a model or distributed-owner qualification.

The real trajectory replay `python -B verification/runtime_recovery/trajectory_replay.py run SCRATCH`
exited 0. Uninterrupted and cut/resumed runs matched accepted state, scores, RNG and
CSV rows for pool (5), ordinary (5) and numeric-stage (6). Completed results reused;
explicit missing-result reevaluation retained the original attempt and created one
linked attempt with zero extra sample budget and explicit provenance. Unknown original
and interrupted recovery calls made zero repeat requests/evaluations. Expected fault
and rejection outcomes included cut exit 86, missing-data exit 2, unknown-fence exit 1,
unsupported-backend exit 2, and interrupted-recovery resume exit 1 or 2; these were
intentional controls, not unexpected failures. Outputs remain outside the repository.


Exact commands (all outputs were written only under the evidence root):

~~~bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --bind /tmp,/xcf26 --env PYTHONPATH=/tmp/astrolabe-b3/journal:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /alphafold3_venv/bin/python -B scripts/validation/runtime_journal_replay.py /tmp/astrolabe-b3/journal-evidence/runtime-replay-v2

/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --bind /tmp,/xcf26 --env PYTHONPATH=/tmp/astrolabe-b3/journal:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /alphafold3_venv/bin/python -B verification/runtime_recovery/trajectory_replay.py run /tmp/astrolabe-b3/journal-evidence/trajectory-replay-final3

/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --bind /tmp,/xcf26 --pwd /tmp/astrolabe-b3/journal --env ASTROLABE_RUNTIME_ACTIVE=1 --env PYTHONPATH=/tmp/astrolabe-b3/journal:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /tmp/astrolabe-b3/journal/scripts/astrolabe run -t profiling_cpu_example --no-chdir --overrides out_dir=/tmp/astrolabe-b3/journal-evidence/cli-durable raw_model_results_dir=/tmp/astrolabe-b3/journal-evidence/raw ++recovery.mode=durable ++recovery.resume=false ++recovery.owner=trajectory

/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --bind /tmp,/xcf26 --pwd /tmp/astrolabe-b3/journal --env ASTROLABE_RUNTIME_ACTIVE=1 --env PYTHONPATH=/tmp/astrolabe-b3/journal:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 --env CUDA_VISIBLE_DEVICES= --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif /tmp/astrolabe-b3/journal/scripts/astrolabe run -t profiling_cpu_example --no-chdir --overrides out_dir=/tmp/astrolabe-b3/journal-evidence/cli-memory raw_model_results_dir=/tmp/astrolabe-b3/journal-evidence/raw-memory
~~~

CLI durable and process-lifetime runs both exited 0. Their three score rows and
proposal decisions were identical (0.10 initial, 0.10 rejected, 0.05 rejected);
Runtime inspection returned five completed durable attempts, while the memory-mode
execution summary's 15 entries include non-Runtime coordinator receipts. A direct
inspection check returned five completed attempts, one `root` match, verified the
journal mtime and SHA-256 were unchanged, and confirmed a missing journal path was
not created. The replay's first scratch attempt (`trajectory-replay-final2`) found
an acceptance-helper selector bug (a proposal attempt was selected instead of a
completed prediction). The selector was narrowed to the persisted prediction
component and successful `trajectory-replay-final3` rerun above; failed logs remain
in `trajectory-replay-final2` and were not overwritten.

Not established: formal C7 checklist output, unit/hash suites, GPU or native-model
numerical behavior, remote reconciliation, cross-version migration, and absolute
filesystem immutability during SQLite packed-blob hot-journal recovery.

The [CPU replay instructions](../verification/runtime_recovery/trajectory-acceptance.md)
define the real interrupted/recovery comparisons and negative controls.
Run logs, decoded states, exact commands and Gate statuses belong in that
execution's uncommitted output directory. No run evidence is versioned here.

普通 `mutator.proposal_batch` 可通过 `astrolabe run` 显式选择
`recovery.mode=durable` 和 `recovery.resume=false`。在普通单次提案路线上，
另设 `recovery.owner=trajectory`，由现有单次提案生产者提供已准备请求及回执。
恢复时沿用原任务与覆盖项，
设 `recovery.resume=true`，并把 `out_dir` 指向已有的具体运行目录，例如
`OUT/TASK/001_run`。运行目录保留 `.trajectory/journal.sqlite`、配套数据和原坐标。
恢复会核对有效配置、实现来源、命名输入及选用的 ProteinMPNN 权重。编排器默认仍为
`process_lifetime`。旧 `execution.json`、`execution_audit.json`、`scores.csv`
和 `proposal_steps/` 可以读历史。恢复要求新运行的 `.trajectory` 日志。
显式 portable-native 和 configured refinement 各自使用原恢复协议。

Runtime 在发出求值或补充提案批次前登记请求。完成回执携带结果和调用后的 RNG。
发出后缺终态的批次整批保持 `unknown`，包括批次内部分调用已经返回的情形。
恢复时从已提交的候选、Decision 历史、阶段与引用、提案游标及 Predocker 缓存重建运行态。
已完成的求值和补货从回执交付。同一 Trial 内的 Decision 和直接阶段试进仍由原 owner
执行，阶段回退保留已经接受的突变。换父、换阶段或证据变化继续按提案供给器的现有规则弃用未领取的抽样。
坐标原地址参与缓存键，恢复会核对源坐标，保留原地址。损坏坐标导致拒绝时，已完成的运行保留原有终态回执。
`StandardScores.derived_structures` 的三字段旧证据包可继续读取。第 33 条的派生交付
提供状态、坐标和参考证据时，科学状态 codec 保留它们的类型，Decision 观测保留其字段。
提案补货仍以每个 assembly 的 `source` 和 `prepared` 验证坐标。

恢复范围包括 CPU Sequence／Dummy、定长共享 Segment、序列 Selector、绑定到父坐标的
Gemmi 坐标或距离 Selector、同步 MCMC、XMix 和 ProteinMPNN。支持 ProteinMPNN 前置的
`all_alanine` 和 `align`，以及 `plddt`、`sequence_residue_fraction` 和阶段表达式。
普通单次提案的 ProteinMPNN 回执可保存连续排列的数值 Torch 张量，保留 dtype、形状、
设备和数值字节。梯度状态、稀疏布局和不连续排列会明确拒绝。
独占 RFD4 联合生成适用于普通默认单次提案和显式非预取批次。两条路线都将序列候选、
生成坐标和发布索引绑定到同一个 `GeneratedStructureRecord`。普通快照按
`Decision.last_accepted` 保留已接受产物，批次还保留等待领取的生成产物。
变长 RFD4 从同一个带长度界限的 Segment 声明重建链映射。当前恢复范围仍要求可编码的
评分和启动配置。
MCMC/XMix 无序 CPU 预取仍由原 worker 异步发送。每个槽由同一个 Runtime
排他领取，发送前和返回后分别记录状态，
重启后以同父身份和原请求输入重新接上前台领取。完成槽交付原结果，保留原报告中的
request ID。已发而缺终态的槽变为 `unknown`，后续 alias 仍可辨认为尚未发送。
普通 Trial 的 `dispatch_count > 1` 只为 Sequence、GeneratedStructure 和 Dummy 准备候选
Evaluator 输入。准备与当前候选的真实评价和最终化重叠；没有 sibling 提前进入 Evaluator，
也没有额外 prediction journal 操作。接受或换阶段时撤销旧槽资格，slot 回执保留其状态；
实际观测只来自 Trial 正常派发的 Evaluator 调用。补货回执同时记录实际观测的外部文件状态，
恢复沿用记录时验证原路径。
接受或换阶段后只结算原父槽的状态，候选不再有派发资格。普通单次提案的已准备输入、
结果与调用后 RNG 可独立恢复，原采样和编辑应用负责消费完成结果。活 transition-consistency
gate 随阶段记录保存引用、回退和 seed 分数，以及活动尝试次数。AF3 原生 daemon
绑定实际折叠输入、模型文件和执行设备映射，提交有独立坐标地址的评价结果。
独立 Predocker 调用保存派生交付、处理器 bank 和动态位点，联合 RFD4 refill 用
`GeneratedStructureRecord` 绑定候选及生成坐标。原生验收覆盖 AF3 GPU 短链，
1URN 的 HADDOCK3 动态位点及单交付缓存，和使用 CFF 历史输入的定长、变长
RFD4 普通轨迹。普通 ProteinMPNN 也能恢复使用已缓存对齐参考、Vina 原生排名和
`fallback_to_input` 的 Vina 处理器。处理器保留每个 pose 的坐标、bank 游标及
NumPy 生成器的状态，恢复后继续用既有 bank 选择 RNG。显式 `vina_seed` 会传给
原生可执行文件。科学合同绑定有效的 Vina 和 Open Babel 可执行文件、对齐参考，
以及通过 `BABEL_LIBDIR` 显式指定的插件。

场景 07 在 f102 CPU 用 #33 的 A/B/C 夹具实测。Vina 和 Open Babel 发布了 5 个
配体坐标各异的 pose，原生排名首位为 pose 0。NumPy RNG 在连续和冷恢复两臂都按
`3、4、3、3` 从 bank 领取，首次领取后切断的对照与连续运行的 5 行 Decision 一致。
连续臂调用 Vina 一次，切断臂在重启前调用一次，冷恢复新增调用 0 次。独立的已发未知
对照也在冷恢复时新增调用 0 次。同路径修改对齐参考时，Runtime 在派发前拒绝，
还原参考后完成冷读。回执见 `evidence/06/close/vina/comparison.json` 和
`evidence/06/close/vina/reference-bound`。

场景 09 的两件 a13 镜像均为 PyRosetta `5e498f1409`，登记的 `2025.43` 对照和
这两件镜像对已计分、带约束的双链 Pose 均在 `__cereal_getstate__` 抛出
`NotImplementedError`，提示需要 `--serialization` 构建。启动预检继续拦截活 Pose
恢复。启用前须用原修订的 PyRosetta 序列化构建和匹配数据库实际保存并冷读已计分
Pose，核对原子与残基身份、折叠树和链映射、约束的类型和参数，以及未经重新计分的
权重、能量状态、总能量和分项值。探针与门槛见
`evidence/06/close/pose-capability/README.md`，后续由 `Astrolabe-izo.85` 跟踪。

f102 CPU CLI 使用 `e0ae2f4` 基线，每组固定 seed 17 与每 Trial 一个共享位点预算。
Sequence/Dummy/MCMC 对照各完成 1 次根评价、4 次 Trial、4 次阶段重评和 2 次 MCMC
真实请求。第一步接受，后三步拒绝，四次试进回退。第 2 步提交后以 `SIGKILL`
终止，恢复领取批次 2 的第 1、2 抽，索引从零开始。Dummy/ProteinMPNN 对照各完成
1 次根评价、4 次 Trial 和 4 次原权重 CPU ProteinMPNN 请求。第 2 步完成求值后中断，
恢复只调用第 3、4 步，缓存消费从 2 接续到 3、4。26 个配对 Cα 的实际坐标与不中断组一致，
对齐后相对原坐标的最大位移为 42.171 Å。两组的 CSV、Decision 记录、候选、
预算和 Python／NumPy／Torch 下一组 RNG 取值一致。已发无终态、改步数上限、改参考文件、
改已提交原坐标及旧目录各有拒绝对照。验收未运行结构预测。
证据目录为 `/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/06`。

旧 portable-native AF3 和 configured refinement 也各自完成了原配置冷读。
portable-native 使用 Uplift `82299cd5b04d4b03b88041abeaea5255`，完成一次根评价、
两次 Trial，随后原目录冷读新增模型调用 0 次。见 `evidence/06/close/gpu` 与
`evidence/06/close/legacy-owners`。

#### 普通 AF3 轨迹的逐样本 Raw 恢复

普通可恢复轨迹用同一次 AF3 `CoreEvaluation` 交付旧分数和逐样本置信度 Raw。
Runtime 将 Raw 引用、原生坐标和轴域与该次分数共同写入 `.trajectory/data`。只有
该次预测提交后，才在 `.framework/default-confidence` 发布 `store: trajectory`
指针。冷恢复时从原请求记录重新发布指针。公开
`astrolabe.design.default_confidence.read_default_confidence` 可在独立进程核对请求、
样本、坐标和查询覆盖。早期省略 `store` 的指针沿用 `.framework/data`。

f102 的连续和切断恢复对照各交付 3 次 AF3 请求、6 个原生样本及 3 行 Decision。
在第 1 步预测已提交、指针尚未发布时切断，冷启动交付同一请求和 Raw，并只派发
后续一步。两臂的样本键、原生选样、坐标、PAE/PDE 两轴与冻结置信度逐项一致，
代表坐标与所选原生样本匹配。Decision 同时复现 #06 原连续对照。在 Native 已发、
Runtime 尚无完成记录时切断，冷启动返回 `OutcomeUnknown`，该请求未发布 Raw 指针，
重新派发 0 次。

当前接入覆盖使用 AF3 原生 daemon 和旧聚合分数的普通可恢复轨迹。Raw 携带样本的
PAE/PDE 轴域和已冻结的默认指标。旧 AF3 归档及打分沿用现有读取口径。具名区域、其他
Evaluator 的默认发布及新协议去除旧矩阵文件由 `Astrolabe-izo.79` 跟踪。
组合验收见
`/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/06-28-trajectory-raw/final`。

## Evidence levels

Mol-1 is a narrow native-family adapter port (source `9e85ad16`, separate base/Constraint weights), not a legacy runtime merge. Auto selects from merged request constraints and dynamic hints, freezes both switchable assets, and replaces the current native client only after normal shutdown. Constraint-only legacy configuration remains supported. Real deterministic base → Constraint → base requests on the main integration tree matched their native atom coordinates/confidence exactly and stopped the previous process at each switch; 13 selection/input routes and 15 existing checks passed. Non-deterministic comparisons are retained as failures. Full recovery/service/performance qualification and daily promotion remain pending ([usage](mol1_constraint.md)).

| Evidence | Interpretation |
|---|---|
| Pinned baseline | Original commit, supported Python and targeted failures recorded before implementation. |
| Real-class CPU checks | State isolation, decisions, input/evidence transformations, lifecycle, scheduling and atomic output. |
| Differential replay | Baseline/current decision outcome, CSV, segment operations and next RNG draw compared; no native inference equivalence implied. |
| Real consumer checks | Existing CLI/config and paper-score consumers exercised without predictor execution. |
| Backend lifecycle methods | Real adapter methods with controlled owned runners, without model loading. |
| Native model / GPU / end-to-end | Not run under the task constraint; no scientific-success, numerical-equivalence or GPU-speedup claim. |
| Other feature branches | Not merged or treated as verified main capabilities. |

Use supported Python plus the repository's dev dependencies, `CUDA_VISIBLE_DEVICES=''`, and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. Focused regressions cover runtime context, decision/stage transactions, pre-update, score normalization, structure initialization, dry-run configs and paper-score consumers. New boundary checks cover assessments, evidence, runtime support, backend lifecycle, execution observations and optional Torch behavior. Exact commands and final counts are recorded in the delivery report/PR, not implied by a test file's existence.

Broader backend migration, native sample reconstruction, exact recovery and adaptive GPU scheduling remain separately qualified capabilities. Lack of end-to-end verification must not be hidden by green local checks.

### Proton/pH main-interface port

The Proton joint mutator, lazy external runner and pH losses now use existing
factory/default/startup/resource owners. Only original product code and its
unit/control-flow checks are in scope; model/GPU/parity/release qualification is
owned separately. Historical pH branch reports do not establish current-main
acceptance. See [Proton/pH guide](ph_sensitive_design.md) for the consumer contract.

The separate `posthoc ph-batch` command owns batched reporting, not loss or
mutator policy. Its opt-in acid-on/acid-off view preserves raw values and
records the fixed or user-supplied scale source. The f102 CPU qualification used
the direct CLI on a real score case and a local design/thread case (6/6 raw scores
matched the retained results), uplift collection on the same blocked manifest as
the direct CLI, and byte comparisons on HTML re-exports from persisted ledgers.
This is not calibration or whole-chain design qualification.
The f102 launcher used the existing `run` container profile for this CPU
command. Complete and all-blocked ledgers both rendered all three metric rows;
re-export rejected a missing row and a stale summary without writing HTML.

### Candidate identity extraction

The current `design.collection.CompletionPool` owns whole-generation validation,
pool-lifetime job ID uniqueness and submitted-job attribution of worker results.
The candidate-named facade continues to alias that owner. Restored jobs require
terminal admission proof to reconcile without execution; unknown work cannot be
resubmitted through this guard. Selection, budgets and RNG remain unchanged.
Deterministic identity regressions and the existing candidate/recovery checks
are included in the release CPU suite. This is a correctness fix, with no model
or performance qualification claim.

The legacy Mol-1 base adapter remains on the independent
[`research/mol1-qualification-20261108` branch](https://github.com/Molaison/Astrolabe/tree/research/mol1-qualification-20261108);
its [qualification contract](https://github.com/Molaison/Astrolabe/blob/research/mol1-qualification-20261108/docs/mol1-qualification.md)
separates historical native canaries from the outstanding current-main gates.
That preservation branch includes old runtime dependencies and is not intended
for a whole-tree merge.

### P0 request, cleanup and recovery boundaries

DPLM/RAPiDock no longer replay an uncertain scientific request or draw another
seed after transport failure. Shared stdio transport binds the response ID and
bounds partial writes/lines when a request timeout is configured. Socket
response serialization and identity failures remain unknown after send.
Collection preserves unknown through wrapped exceptions, leaving reconciliation
and budget accounting with Runtime.

ResourceOwner and StartupScope now publish cleanup receipts instead of marking
an attempted close successful. Failed handles survive; explicit cleanup retry
visits failed children without closing successful children again. Native
refinement, NA-MPNN and stdio process adapters retain their inner owners until
teardown succeeds. The CLI reports unresolved cleanup, preserves raw data, and
keeps the original scientific exception when both operations fail.

Release CPU coverage includes real process disconnect/malformed/identity/
timeout injection, post-compute publication failure, cleanup/reentrancy faults,
durable unknown accounting and raw/Score restart recovery. No scientific
selection, mutation/stage commit, RNG policy or scoring algorithm was changed.
The raw optional `candidate_scores` assertion now requires `None`, matching the
existing data class; this is not permission to persist finalized scores in raw.
Cross-version state migration, DPLM proposal-cursor persistence and lifecycle
qualification of every backend remain outside this P0 change.

### Scientific state, initialization and remaining boundary repairs

The subsequent P1 integration binds live restoration to one Runtime run and
stages restore data before mutation. Pipeline and lazy model initialization
retain failures, distinguish proof from residency, and reject ordinary replay.
Loss extraction and startup validation use configuration revisions rather than
object identity alone. Native PyRosetta initialization is process-owned;
MSA loading is atomic; provider pollution survives reset.

DPLM/pore/RFD4 expose validated scientific projections. Configured refinement
stores them with the existing Runtime at the proposal boundary and restores
before the next mutation, without rolling back rejection consumption or RNG.
Shared DPLM response caches and incomplete predocker sidecars are rejected by
the durable profile. Legacy live graphs, arbitrary stages/poses and unsupported
cross-version records are not upgraded by these adapters.

Astrolabe-izo.66 applies the static stage's explicit `active_loss_terms` to
configured refinement's asset manifest, scientific config, and isolated
worker handoff. A disabled Loss may have unavailable values. The original
definitions remain available for interpolation, and readable values still
participate in the same scientific identity. On f102, the public CPU CLI
completed with pLDDT 0.9 and the disabled HOLE setting unset. The same setting
failed at startup when selected. An active RMSD Loss resolved its reference
from the disabled definition. The candidate resumed a completed `5ad3be2`
run with its original installation value and rejected a changed objective or
unavailable historical value. Receipts are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo66-refinement-inactive-loss.3KS1oXdT/`.

Score memoization now requires the native raw content identity, including array
bytes and referenced structure contents, as well as run/configuration bindings.
It returns caller-owned mappings; values without a full codec bypass reuse.
Masked arrays and unencoded array metadata cannot silently lose state in a
native snapshot. Lazy native owners reject access until readiness is bound,
including the construction-to-registration interval.

The optional initial DEBUG cache has a separate stateless evaluator contract.
It binds source/config/input/global RNG and verifies raw output contents before
reuse; evaluation that advances global RNG cannot publish a reusable entry.
Hooks and finalization run on both paths. Native backends without this contract
and legacy unbound pickles are excluded. Cache write/cleanup errors remain
observational and cannot turn a successful model operation into a retry.

Posthoc PARTIAL/COMPLETE receipts, derivation reuse and records now commit
together. Final content manifests identify filter/export/archive publication.
Cleanup and publication failures preserve original errors/evidence. Remaining
backend cleanup, shared Proton ownership, signal reentry, installation
completion and download-stamp guards are repaired; the sixth reversible Proton
patch records fork-pool and Squashfs cleanup changes. Unused vendor training
protocols remain outside the application release.

Astrolabe-izo.75 serializes posthoc publication by manifest on filesystems
with `flock` support. The public CLI replay on f102 reproduced the mismatched
receipt and CSV at `42cd536`. With the lock, both filter publishers committed
matching receipts, CSV rows, SQLite records and coordinates in sequence
while an independent target completed during the pause. SQLite open failure
preserved an intact `COMPLETE`. An interrupted promotion left `PARTIAL` and
the waiting publisher acquired the lock after `SIGKILL`. Explicit outputs
that targeted the manifest or its lock directory were rejected with the
prior bundle intact. Public CSV export also serialized two publishers.
Raw archive creation and reuse succeeded. The replay command and receipts
are in `audit-posthoc-publication-race-20261202/outputs-izo75` in the
candidate worktree.

Astrolabe-izo.76 preflights prune and refold-export output paths before
opening the source SQLite database. On f102, all 20 public CLI conflict
cases exited with code 2 before the SQLite connection or a removal call.
The copied `5687927` source still supported a filter preview. A normal prune
preview reported one target and deleted zero paths. Refold-export wrote
one valid JSONL record and, in a second run, a separate CSV diagnostic for
a row with a missing sequence. See the replay and receipts in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo76-prune-refold.9saDfm8h/`.

Release CPU checks include the new protocol suites and a configured-refinement
cut after proposal terminal publication: the resumed next proposal matches the
uninterrupted baseline. Native scientific canary, CI and deployed commit
identities are recorded separately in release evidence.

## Configuration and mutation boundaries

### Per-backend Hydra default files

Astrolabe-8pm.9.3, baseline `a0e00a3`, worker branch `codex/arch-b2-config`.
All 29 existing backend blocks now live under
`config/components/{evaluator,mutator,predocker,initializer}/`. The four family
files import them through Hydra and retain only shared controls. The same import
lists identify required blocks in the shared merger. RFD3's normalization
consumer reads its independent file. No YAML backend block remains in a legacy
aggregate, and no new backend invariant or task field is introduced.
See [layout and merge order](developer_guide.md#component-default-layout).

PASS: all four Hydra family compositions and all 29 standalone backend files
equal the baseline values. The real checkout CLI's `--print-config --dry-run`
outputs also equal the baseline for `release_protein`, `profiling_cpu_example`,
and `benchmark_ligand_v1` with fixed protein/ATP inputs and seed 1729. Setup and
Doctor consume the new composition; saved CPU configuration replays from outside
the repository. Missing defaults and unknown types fail with exit 2, including
ordinary runs before output creation. A task override of Protenix `model.c_s`
remains rejected as owned by the native model preset.

On f102's existing a13 SIF, the unchanged seed-17 CPU example completed the
initial Sequence evaluation and two MCMC proposals, wrote three score rows,
and recorded `execution.json` state `completed`. The host Conda environment
lacks jsonschema/Torch; those failed attempts are retained separately.
Evidence and exact commands are in `/tmp/astrolabe-b2/config-evidence/`, including
`equivalence.log`, `cpu-artifacts.log`, and `acceptance.json`. No unit/hash tests,
GPU inference or queued work were used. Native LigandMPNN, docking, RFD3 and
GPU evaluator execution remain unverified. The branch is retained for operator
integration; this worker does not update main or push.

### Bivalent RNA input preview

On f102, `paper run bivalent-rna --dry-run` and `setup --json --command paper
run bivalent-rna` accepted a configured shared 20-nt repeat and rejected a
19-nt repeat. Both accepted `A:40` and rejected `A:41` for direct binding sites
and for sites keyed by `ABC`. At `36e4185` both entries accepted the 19-nt
repeat and the direct `A:41` site. The setup planner already rejected the
explicit `ABC` site at position 41. The CPU receipts, including the random
and archived initialization controls, are in `/tmp/astrolabe-bivalent-startup.mvsvNy`.

### Same-parent supply for all proposal adapters

The common Trial queue no longer uses a Mutator-family allowlist. A batch
may remain eligible across rejections if its parent, structure/evaluator
evidence, task conditions and budget still match. Selector registrations
declare whether they read only the bound parent. Attempt-local schedules,
feedback, and Predocker consumption keep the next request step-local.
Ligand vdM now supplies a separate combination per draw from its existing
geometry pool. Neither asynchronous refill eligibility nor K=1 evaluation
changed. See the [CPU composition replay harness](../verification/trial/composition_replay.py) and the [historical same-parent CPU acceptance](../verification/trial/common-parent-supply.md).

### Sampled vdM placement bank

`placement.sample_count` controls draws per parent batch, not edit budget
or the number of pairs installed in one candidate. The resident vdM proposer
keeps one bounded, exact-input bank and records its remaining indices. The
existing Trial supply consumes ready branches in order, and must stop
dispatching old-parent branches after acceptance or a change of evidence.
Proton receives one request on each selected graft. This does not enable
asynchronous refill or change K=1 evaluation. See the [vdM intake harness](../verification/trial/vdm_bank_intake.py) and the [historical vdM bank CPU replay](../verification/trial/vdm-bank-supply.md).

### BioEmu2 isolation preflight

Astrolabe-izo.24, f102 CPU, baseline `f8d26e6`. The baseline dry-run accepted
the isolated default, and the actual run constructed the BioEmu2 evaluator
before `_shared_models` rejected it. On the candidate, both public entry
points exited with code 2 for default `shared` and positive `score_queue_size`,
identified the relevant configuration field, and created no run directory.
Dry-run accepted explicit `replicated` and reported private daemon ownership.
The actual replicated route reached the resource-owner check with
`execution.mode=legacy`. The Dummy control kept the unselected BioEmu2 alias
in the config and completed one root evaluation each with queue sizes 0
and 2. `daemon backends --json` exposed the same private/replicated capability.
That historical preflight did not verify native execution or common-owner
attachment. The later [configured Beam cold-start entry](#bioemu2-configured-beam-cold-start)
records daemon attachment and the remaining fixed-input batch boundary.

### Mutator daemon proposal batch v1

The [Mutator development contract](development/mutator.md) records the long-term
request, daemon, composition, and multistate requirements; this section documents
only what v1 implemented or exercised.

This opt-in route starts from the default stage's evaluated base. It uses the
existing daemon owner: one CPU worker for MCMC/PoreBlocker point sampling, and the
selected family runner for existing LigandMPNN/ProteinMPNN variants. MPNN inputs
come from evaluation or an explicit `.<module_alias>.structure` reference
to the evaluated alias. A configured nested Predocker can supply a derived
structure; the receipt separates that path from the original. The probability
adapter uses the existing chain/protomer reduction and aligns rows to shared
Segment identities. A configured `commit_probability` converts the top qualifying
non-current residues into concrete edits within that alias's budget; other rows
retain probabilities. Neither field is an evaluator confidence score.

```bash
./scripts/astrolabe run --task container_smoke --proposal-only -- \
  'mutator.proposal_batch={count:8}' 'stages.default.mutation_num=2' \
  +evaluator.evaluator_terms.Sequence._type=sequence stages.default.evaluator=Sequence
```

The CLI writes `proposals.json` with separate request receipts, concrete edits,
probability rows and candidate draws. It can return fewer unique candidates than
requested. `mode: stack` requires `count: 1`: it passes along the temporary
sequence and restores the base before returning. An MPNN operation may be first
in this stack; v1 does not automatically condition an MPNN model on a sequence
that disagrees with its structure input. The independent-structure probability
path and existing native tied-state path are distinct; separate-state synchronized
logit fusion and structure-changing Mutators are not migrated. Regular trajectory
and the prior single generated-structure proposal entry retain their behavior.

**Behavior acceptance (f102, baseline `68c4122`, resident CPU owners).**
Receipts and logs: `/tmp/astrolabe-mutator-v1-final.1sQquu/`.

| Case | Observed |
| --- | --- |
| Unordered MCMC conflict | Two alias requests used the same CPU owner and distinct request IDs. A shared site produced W in 14 and Y in 10 of 24 draws (two distinct candidates); reversing the alias list preserved the candidate receipt, and fixed fragments did not change. This is one replay, not an estimate of convergence or performance. |
| Ordered MCMC and zero budget | The second alias read the first alias's edited sequence (F → W → Y on the same shared site). Zero budget produced only the original sequence. The ordinary two-step MCMC CLI matched the previous baseline's A/B sequences and acceptance decisions. |
| PoreBlocker activation | With a constant selector, activation at step 1 produced one edit and activation configured only for step 2 produced no edit at step 1. Both used the CPU owner; pore geometry selection was not tested. |
| Real ProteinMPNN on two synthetic structures | Independent probability reduction used two requests on the same model owner; the tied-state input used one. Both returned 2 concrete MPNN edits and 10 probability rows at the validation threshold of 0.25. Fixed target sequences remained unchanged and each final candidate respected the four-edit stage budget. |
| Nested alignment | The retained example `AAA` CIF passed through `LineUp` (`align`) to a separate prepared CIF; the ProteinMPNN daemon used it and returned probabilities for the two mutable identities. |
| Rejected config | `--dry-run` rejected stack count 2 and an unknown structure alias before loading the proposal backends. |

No candidate was evaluated or accepted by the new route. None of these runs
qualify GPU scheduling, GPU numerics, throughput, or recovery.

### Prior configuration migration

The run CLI composes a shared YAML or TOML once. The repeat planner freezes
each repeat index and seed, and the runtime assigns each requested GPU its
share of the plan in an isolated process. On f102, the existing
`profiling_cpu_example` case completed five repeats with distinct sampled
seeds and three with fixed seeds. The run provenance matched the requested
GPU UUID and seed in all eight outputs. Duplicate selectors and a device
outside the CUDA mask were rejected. These runs exercised process dispatch
and artifact isolation with the sequence evaluator.

This work starts from `09f0460feb733b4675923ee580c977c7f7423e13`. The requested
outcome is a usable task configuration surface, clear parameter ownership,
effective agent conventions and one mutation-policy interface. The
[ownership contract](repository_mental_model.md#configuration-and-mutation-ownership)
records the implemented boundary. The reviewed code snapshot is
`686e3fb53a13f877001b7be3c8e611b14e40d34f`; the later ledger update changes
documentation only.

### Baseline evidence

| Observation | Evidence | Meaning |
|---|---|---|
| Architecture/training overrides pass backend preflight. | Executed `validate_backend_settings('evaluator', 'protenix', ..., check_paths=False)` for `c_s=1` plus `adam.lr=42`, `model.pairformer.n_blocks=1`, and `data.train_sets=['invented_train_set']`; all returned no errors. | The public boundary accepts values that are outside the intended inference interface. This does not prove that native inference uses each value. |
| The adapter already restores much of the model preset. | `evaluators/wrappers/protenix.py::_normalize_protenix_configs` builds upstream defaults and model-specific settings, then merges selected overrides. | Many exposed settings are silently ignored; `data` and `model.constraint_embedder` still receive whole nested mappings. Removing misleading fields and rejecting overrides are separate requirements. |
| Component interpolation becomes an initialization snapshot. | Executed a merge with `count: ${budget}` and budget 10, then changed the source budget to 3. The source resolved to 3 and the selected component remained 10. | Live mutation state needs proposal-time resolution. An initialization interpolation cannot supply that contract. |
| Published environment defaults contain a personal installation. | `config/env.yaml` contains `/xcf26/zpzeng/scientific-tool-runtimes/...` for Mol-1 paths. | Machine paths belong in local environment choices, with portable defaults or explicit missing assets. |
| Checkpoint ownership already has a local precedent. | `mutators/wrappers/ligandmpnn_run.py` reads `num_edges` and `atom_context_num` from the checkpoint and constructs the fixed architecture internally. | Reuse backend ownership rather than inventing a universal schema for every vendor's internal config. |

The two executed probes used Python in the task's isolated CPU environment.
They did not initialize a model, allocate a GPU or invoke a native backend.

### Design decisions

Retain Hydra composition, family registries and the existing startup boundary.
Keep the task base small, move backend defaults to their owner, and keep
environment-specific values in environment configuration. Internal defaults are
not public overrides merely because they are represented in YAML. The selected
backend validates the supported surface before model construction.

A full migration to Structured Config classes was considered. It can improve
type checks, but would add a parallel schema across many dynamic aliases and
vendor interfaces before fixing ownership. Prefer a bounded public contract
now. Splitting the large YAML without rejecting unsupported fields was also
rejected because it only relocates the existing ambiguity.

Mutation policy keeps one stage input and one typed resolver. Resolve the
policy for each proposal using current eligible positions and the selected cap.
Treat negative sentinel values, booleans and nonintegral counts as explicit
migration errors. Preserve native joint/reconstruction semantics and existing
scientific constraints rather than truncating a coupled output after sampling.

Common public names require actual semantic equivalence and a conflict rule.
Similar backend names alone do not establish equivalence. The uploaded RFD4 /
Mol-1 profile contains deliberate missing inputs and unconnected scores; its
migration must preserve them as missing values.

### Acceptance status

The implementation is integrated. `base.yaml` is 61 lines; base plus the four
component files is 640 lines, down from the original 1,075-line base. Training
and model-architecture copies were removed, while supported inference controls
remain with their adapters. The public names `recycles`, `samples` and
`diffusion_steps` normalize per layer; conflicting spellings fail. All nine
evaluator families retain their configured inference defaults against the
pinned baseline. Portable `env` is now the default; existing local installations
select `env=env_local` explicitly. RFD4 paths are present in both portable and
container environments.

Mutation policy is owned by `mutation_budget.py`, with stage input resolved
against current shared positions for each proposal. Tests cover shared-site
deduplication, locked/PTM exclusion, same-stage length changes, zero and empty
eligibility, stage switching, weighting and no added RNG consumption. MCMC's
per-alias `max_mutations` remains a distinct local ceiling required by existing
paper protocols; it uses the same resolver. Proton's native cap is derived per
proposal. Equal-length RFD4 budgets released positions; explicitly enabled
variable reconstruction remains a whole joint proposal governed by its own
length/structure constraints, not a point-edit cap. Portable native/beam
profiles still require integer budgets.

| Executed check | Result and scope |
|---|---|
| Baseline startup/backend/merge/stage/factory/RFD4 CPU set | 194 passed at `09f0460`; no model execution. |
| Final affected CPU regression set | 1,358 passed, 3 failed, 2 deselected at `686e3fb` (84.45 s). Failures and deselections are specified below; this is not an all-green full-repository claim. |
| Independent fixed-snapshot review | 163 passed across public contracts, mutation budgets, CLI command families/repeat symmetry and environment defaults; no retained reproducible finding. |
| Native shell startup boundary | 40/40 corpus cases passed: 32 invalid cases and 8 valid controls. The sensitivity control confirmed that the observer detects entry into scientific runtime. |
| Real CPU CLI trajectory | The sequence evaluator and MCMC completed root plus two proposals: 20 eligible sites with `25%` produced 5 changed positions in each proposal. No model weights or GPU were used. |
| RFD4 factory and uploaded-profile probe | Actual registry factory received all four environment paths. All 12 original `???` paths, effective generation controls and scoring intent were preserved. The profile remains incomplete. |
| Protenix request ownership | Direct native ConfigDict and serialized daemon paths passed CPU fake-native probes. Large→medium→small requests derive independent precision flags; external architecture overrides still fail before native imports. The integrator independently reran both reviewer probes. |
| Configuration and installation | 78 paper profiles composed in the configuration worktree. Final wheel-content and extracted-install tests passed with all four component files. |

The final affected set covered `test_public_component_contracts`,
`test_mutation_budget`, backend/task formal corpus, startup/backend validation,
merge diagnostics, CLI dry-run/command/repeat suites, environment wiring,
selected evaluator/mutator factory suites, the six changed validation-harness
suites, wheel resources, RFD4, ESM3, Proton, MCMC/PoreBlocker, mutator runtime and
pre-update behavior, stage defaults, complex-pose consumers and Protenix wrapper
CPU tests. The two `normalize_protenix_v2` tests were explicitly deselected
because the native Protenix runtime is unavailable.

The three failures were independently reproduced unchanged at `09f0460`:
`test_ligand_preparation_is_cpu_and_does_not_consume_rng` lacks `prody`,
`test_carbondesign_actual_stages_keep_probabilities_and_mask_slicing` lacks
`ml_collections`, and
`test_cpu_model_factory_with_real_broker_releases_failed_request` cannot create
an AF_UNIX socket in this execution environment. No production check was
weakened to hide these limits. A separate pre-existing typed-recovery fixture
used an undeclared weight-free backend name; its test now uses the existing
`fake` contract so the crash/resume test can exercise recovery while preserving
production asset verification.

Reproduce the startup boundary with:

```bash
python tests/run_formal_config_cli.py --filter startup --jobs 4 \
  --report /tmp/astrolabe-config-startup.json
```

Reproduce the real CPU trajectory in a configured CPU environment with:

```bash
ASTROLABE_RUNTIME_ACTIVE=1 GH_CUDA_PREINITIALIZE=0 CUDA_VISIBLE_DEVICES='' \
python -m astrolabe.cli run \
  --standalone tests/fixtures/formal_config/startup/valid_minimal.yaml --no-chdir \
  env=env out_dir=/tmp/astrolabe-mutation-smoke task_name=mutation_budget_smoke \
  steps=3 'stages.default.mutation_num=25%' ananas_path=null
```

The five-agent workflow separated configuration analysis, configuration
implementation, mutation policy, prior-art/governance and independent review.
Implementation worktrees were isolated; the integrator owned shared CLI,
consumer migrations and final evidence. No native numerical-equivalence,
real-model end-to-end or GPU-performance claim follows from these CPU checks.

### Merge review follow-up

The independent merge review reproduced a startup regression in
`container_protenix_smoke` and `container_ligandmpnn_smoke`: their retained
`diffusion_batch_size` and `diffusion_chunk_size` fields were not consumed by
the old wrapper and were rejected by the new public contract. Both fields
were removed from these profiles and the Protenix branch of
`container_ligand_matrix_smoke`. The configured recycle, sample and diffusion
budgets are unchanged. All three actual CLI dry-runs passed with Protenix
selected, and a control confirmed the unsupported fields still fail validation.
The reproduced issue now has three CLI regression cases.

Two existing test consumers now read `samples`, retaining the value of five.
AF3 lifecycle checks use the existing cold asset fixture and local structure/MSA
inputs instead of `/case`. The registry construction check uses composed
defaults and path-only cold assets; Mol-1's missing source is explicitly rejected
without bypassing its pinned-source or checkpoint contract. Other registered
families retain their descriptor and unloaded-owner assertions.

The recorded recovery dependency diff from
`c8cdc4b5f7e393a26bd0b1fe7fb00e92c9759d99` to
`eec8ee27caccdcfc109b15ee19bf3cacb06a5901` changes only
`NativeModelClient.poolable`, which selects private versus pooled model ownership.
The four journal dependency files and `Runtime.call` transaction ordering are
unchanged. After checking that correspondence, the coverage hash and skill
review anchor were advanced. The full recovery self-test passed: both normal
models, all three named counterexamples, the real crash tests and their three
broken variants, and the restored source. Each real-code invocation ran all
18 cases without skips. The bounded model and its invariants were unchanged.

Review evidence uses the licensed a13 SIF's Python 3.11.14 with the existing
read-only startup/test overlays, a private zsh runtime and mounted OpenJDK 8u504;
no model or GPU was invoked. The separate migration, registry and environment
control suites passed 53, 20 and 83 cases respectively; these sets are not added
together. An eight-case `09f0460` comparison reproduced the Mol-1 missing-config
failure and four `/case` failures on the baseline. Full repository regression
and GitHub release checks remain required before merge.

### Primary-source checks

The repository pins Hydra 1.3 and OmegaConf 2.3. Research first established
composition and schema behavior, then checked the versioned OmegaConf docs and
native Protenix construction to distinguish documented behavior from inference.

- [Hydra Defaults List](https://hydra.cc/docs/advanced/defaults_list/) documents `_self_` and composition order.
- [Hydra Structured Config schema](https://hydra.cc/docs/tutorials/structured_config/schema/) describes validation of YAML against a schema.
- [OmegaConf 2.3 usage](https://omegaconf.readthedocs.io/en/2.3_branch/usage.html) distinguishes lazy interpolation from resolved conversion and explains read-only/struct flags.
- [OmegaConf 2.3 resolvers](https://omegaconf.readthedocs.io/en/2.3_branch/custom_resolvers.html) documents caching by resolver argument strings, which does not supply a live runtime dependency.
- [Protenix model presets](https://github.com/bytedance/Protenix/blob/main/configs/configs_model_type.py) and [inference construction](https://github.com/bytedance/Protenix/blob/main/runner/inference.py) establish the model-name/preset boundary. [Inference controls](https://github.com/bytedance/Protenix/blob/main/configs/configs_inference.py) are defined separately.
- [Pinned Protenix model implementation](https://github.com/bytedance/Protenix/blob/2475421477ab414b571149ad4a875c390ff8a35d/protenix/model/protenix.py) confirms noise/guidance controls are consumed by inference, while mini-rollout counts belong to training; the latter and request-derived precision are not public task overrides.

## Native vdM and normalized pH metric integration

### PROPKA environment and repeat-owned pH seeds

`design ph-binder` binds the Wyman worker to `subprocess_envs.propka.python_bin`
and the Rosetta loss to the generic repeat's `seed`. An enabled Wyman loss
surfaces the interpreter through environmental requirements and startup checks.
The Rosetta adapter projects the uint32 run seed to int31 and reuses it for
each state/system of a paired score; the Proton proposal seed stream
and the deterministic Proton endpoint encoding are unchanged.

Immediate f102 CPU qualification (`/tmp/astrolabe-ph-env-seed.hp3g89t/`):
the design CLI preview planned consecutive seeds straddling the int31 limit;
`env doctor` listed the selected interpreter, and normal startup rejected
a missing one before model execution. The standalone batch preview derived
Rosetta seed 1 and Proton design seed 2147483648 from one seed and rejected
a conflicting legacy per-case override. The native p10 three-descriptor run
used the same structure, local keys and weights for new (`seed: 17` and
`GH_PROPKA_PYTHON`) and legacy (explicit archived input fields) manifests;
all three raw scores were identical and all six evaluations passed. No
normalization scales, production providers or model parameters were changed.

### Interface pairing, physical centres and shared proposal budgets

The common builder/reader (ported from `b1319e3`) keeps one v2 COMBS library
across experiments. `pair_types` select both canonical sidechain endpoints,
independent of their order; `anchor` fixes their placement orientation.
The pH preset keeps previous location aliases readable and records new
`interface` placement in the protocol. A centre Selector is bound to the
current candidate/parent structure. In the original qualification below,
target-chain residues were scoring endpoints only. The chain-qualified
redesign follow-up now supports them as fixed-sequence microstate centres.

Immediate CPU acceptance (`/tmp/astrolabe-placement-pool.pPe1X0/`):

- The public CLI composed both `--standalone TASK --protocol PROTOCOL` and
  `--task base --overlay TASK --protocol PROTOCOL`; each effective YAML
  resolved the interface's K–D allowlist entry to D–K. The overlay declared
  a new evaluator alias and `default` stage without Hydra CLI overrides.
- The registered library command indexed 212,342 records across 79
  families. It selected 10,963 D–K, 23,364 E–R and 743 H–H records in one
  inspection. A separate COMBS build using one source table and one archive
  PDB recovered one D–K record; the other 11,716 annotated instances did
  not have an available source in that deliberately narrow input.
- The interface CLI used that same unfiltered full library on a retained
  natural two-site fragment with a substituted binder Ala. It selected a
  D–K placement, delivered A1 A→D, and left target B1 K unchanged.
- The two-step CLI used a 5-site budget: vdM used two canonical edits,
  the next alias could use three. The actual v6 Proton request selected
  A53/A64 on the new preview as HIS-S pins, preserved both, and returned
  two further edits. A separate target B15 His endpoint selected by the
  registered Selector matched the explicit PDB key's Proton gap exactly.
- A public proposal run with a uniform-pLDDT Dummy parent and two native
  MCMC arms selected the ranked pool with no `selection`, `rank_by` or
  stage weights. All eight draws used three edits; four used one arm only.
  Adding explicit weights recovered the old 2/1 allocation. An ordinary
  Trial on the same input used the same default shared-pool policy.
- The retained interface fragment offered a D–K preview and a competing
  MCMC edit at the same site under a one-site cap. Four of eight draws used
  each producer. Only the D–K candidate retained the preview coordinates;
  absent parent pLDDT was explicitly null for all draws.
- A native CPU ProteinMPNN entropy draw used ranks 1 and 3 from the
  published probability rows (two-site budget); concrete MCMC proposals
  without comparable entropy failed explicitly. These checks qualify
  ranking and budgeting, not a biological advantage or legacy runs that
  have not enabled proposal batches.

### Interface anchors and chain-qualified Proton centres

The current host interprets fixed anchor identities from the input structure
and filters them against the loaded pair families before backbone fitting.
No `anchor_type` is required; explicitly filtered saved protocols still replay
their original restriction. An optional same-identity anchor repack uses the
existing geometry engine, not a new type or a target sequence mutation.

An upstream structure proposal supplies both physical pair endpoints. The
Proton adapter locks placed binder identities but lets either endpoint be a
microstate centre. With a target centre, the native Potts block-descent engine
resolves `(chain_id, res_id)` on the actual token axis, keeps target canonical
identity and masks all nonbinder edits. It publishes the selected sequence's
actual centre token, tested contrast tokens and local selective energy. The
daemon checks these against the request before publishing a successful design.
An older upstream source tree without the patch is fenced off for a target
centre, not allowed to bind its residue number on the binder.

Immediate f102 CPU acceptance (`/tmp/astrolabe-ph-target-centers.pakzrru/`):

- Four real vdM→Proton proposals used archived 1AOF (H–K) and 1BUU (H–R)
  coordinate fragments, the shared full library, `anchor: B`, and no
  `anchor_type`. Each installed the requested counterpart, passed the graft
  to the unchanged v6 weights, and preserved the target sequence and placed
  residue. Proton returned one or two additional binder edits per proposal.
  Both reverse orientations reported B8 `HIS-S` vs `HIS-P`, not A8. The
  target-Arg control retained the first rejected receipt/log for mutable,
  excluded native Cys, then fixed those two unchanged Cys on the same frame
  and passed under the same exclusion policy.
- Independently of vdM, a Selector on the retained assembly used B15
  `HIS-P` vs `HIS-S` and B10 `ASP-P` vs `ASP-D` in separate redesigns;
  target sequences were unchanged. The legacy external backend rejected the
  target-centre request explicitly. An explicit anchor repack also proposed
  a geometry without changing the target sequence.
- These are controlled geometry/model-interface checks, not estimates of
  full-scaffold hit rates or experimental acid response. Revisit pH metric
  scales on a larger paired benchmark in **Astrolabe-a76**; the historical
  bH1 scales and default reporting were not changed.

### Design preset and ligand chemical-group placement

`design ph-binder` composes the host task with one direction/window. Protein
pair scans and the fixed-CCD Designer path use the same Mutator proposal
stack. The latter ports the group-map/sampler integration and combination
preview from `81bea13`, `65c9d7a` and `48afcc3` without importing the older
trajectory or replacing evaluator input with a graft. It requires the
Designer version supporting deferred clashes for joint placement. Proton
consumes a generic placed-residue record, not a vdM role packet; old
`vdm_proton` replays retain their existing semantics.

Immediate f102 CPU qualification (`/tmp/astrolabe-design-ph.XLfHNN/`):

- CLI preview routed acid-off to `HIS-S`/positive preference and acid-on to
  `HIS-P`/negative preference. A malformed anchor failed before model startup;
  Bash and Zsh completion both exposed the preset.
- On a retained protein frame with Ala substituted at A53/A64 for this
  control, one and two scan workers chose the same His/His pair and edits.
  In the full proposal stack, the stock-v6 Proton request bound the published
  graft, pinned both existing His identities as `HIS-S`, and changed A54
  T to R without changing either endpoint. No prediction or acceptance ran.
- The separate ADRB2–NVP control used the retained root and existing atom map.
  Designer returned 14 options; the selected graft encoded A86 V to D,
  matched NVP C6/C7/N8 to `ccn`, and retained NVP. A nonexistent mapped atom
  was rejected before Designer started. This did not rerun the previous
  single-site ranking or an AF3 trajectory.
- The registered Proton sequence gap and its sum of self/directed terms
  agreed on the two-His context; the generic Selector consumed the pair
  records and returned 16 residues at the demonstration threshold of
  0.1 model-energy units. The registered Rosetta static two-state and
  Wyman pH 6.0–7.4 entry points returned finite scores on the retained frame.
  No scaling threshold, GPU throughput, nucleic-acid anchor, or experimental
  pH response was qualified.

The qualified vdM pair proposal, role projection and local Proton adapter are
integrated through the existing native mutator factory rather than restoring
the historical base/runtime wholesale. Fixed/target constraints, starting-root
site identity, proposal budgets and current ResourceOwner/seed boundaries remain
owned by their existing components. Frozen historical runs are not migrated.

The follow-up repair on `04cd241` aligns the startup and factory contracts for
`vdm_pair` and `vdm_proton`, partitions the live stage mutation budget across
aliases, and passes the source-structure sequences through the Proton JSONL
runner. Known vdM infeasibility uses the existing refinement rejection type
and is also recorded by the serial optimization loop. Cached pairsets use
manifest-declared parent IDs and still recognize the flat single-parent layout.

The CPU CLI controls exercised all three daemon-option validators. The budget
control produced two edits from the first alias and one from the second under
a shared budget of three. The empty vdM library control used an existing
structure and recorded two no-match attempts after one initial evaluation.
Both attempts retained the accepted sequence and left the candidate score
blank. Native refinement completed two rejected proposals at the proposal
cap with only its initial evaluation. A zero-budget vdM control recorded
the corresponding budget rejection.

The configured Score worker used the real Proton checkpoint on CPU with
one broker CPU slot. It completed one state-scoring request and one
evaluation. A separate CPU pre-update control changed one position before
Proton. The Proton response recorded different source and working sequences
for the binder, matching source and working sequences for the context
chains, and eight engine candidates. The control used a root-only structure
evaluator, which stopped at the following evaluation.

The raw `ph_binding_endpoint` loss supplies local three-system Proton-H,
Rosetta and fa_elec S/P descriptors. Shared normalization/ensemble expressions
use the existing LossEngine; they do not introduce a second optimization loop.
Saved float32 Proton tables are promoted before changed-entry subtraction.
Old/new Rosetta readouts agree on the same saved poses; serialized-pose versus
original in-memory differences are retained separately. These checks do not
establish live model/relaxation parity or experimentally calibrated pH release.

### Opt-in cooperative refinement pipeline (r58 validated)

The configured native owner shares Runtime's durable call lifecycle with a
main-thread continuation. It freezes LigandMPNN daemon requests before leaving
legacy activation and moves transport wait only, preserving ordered application
and private intermediate RNG. Unsupported stacks and main-thread-only local or
borrowed owners retain explicit synchronous fallback. Score waiting+running and
prediction/raw-holding use independent bounded lanes; completed unpublished
results still occupy a fixed reorder window. Recovery rebases occupancy via a
credit epoch without replaying unknown inference. All three execution toggles
remain off by default. CPU checks and six native D5056_D15 AF3/Rosetta runs
passed exact scientific and continuation-RNG comparison. The profiled candidate
used staged proposals 12/12 and overlapped main control persistence with remote
wait; Score concurrency remained one. Two unprofiled replicates per version
averaged 347.722 s before and 339.769 s after (2.29% observed reduction).
This fell below the predeclared 3% benefit threshold; it is not a confirmed
throughput improvement or qualification for other workloads.


## 2026-11-10: configured budget stop and read-only finalization

The TNFa p10/p14 run produced 66 complete Scores, but the configured builder
forced `cap_error=True` and did not expose a generation stop. The builder now
uses normal proposal-cap termination and accepts explicit
`search.max_generations` (root generation zero); `steps` is not reinterpreted.

An explicit native CLI budget-snapshot export validates a terminal/drained old
journal and completed measurement evidence, then writes a separate result.
It neither bypasses source-bound resume contracts nor writes old checkpoints,
receipts or failed provenance. The historical generation-13 overrun remains
reported. Scope: CPU/control-flow checks and read-only export from the actual
retained run; no new AF3/Proton inference or pH experimental validation.

### PR #16 integration with current main

The merge against `38bf2d4` retains root prediction receipts, profiling
validation and vdM component defaults alongside the new configuration layout.
Native asset verification now follows the SurfDesign and SurfPro checkpoint
locations used by their runners. The registry check uses an empty working
directory and model-free fixture files at those locations.

The registry, AF3 lifecycle, startup validation and Proton mutator selection
passed 157 local CPU cases. The recovery coverage manifest matches the seven
affected-source hashes from main. The earlier unrestricted test run encountered
storage errors and missing external fixtures. Release verification uses the
repository's clean-install CI matrix on the merged source.

### Task parameter defaults

Tasks composed from `base.yaml` inherit `steps: 20`, `repeats: 1` and
`seed: null`. The repeat planner derives a stable seed from the task name and
repeat index when the seed is omitted. Task and CLI overrides take precedence.
The RFD4/Mol-1 partial template inherits these three fields and keeps its
required case inputs and scoring placeholders.

The public CPU CLI with the dummy evaluator recorded steps 0–19 in one run
with a derived seed. Explicit overrides recorded steps 0–2 in two runs with
seeds 42 and 43. The saved configs and provenance matched both runs. A dry run
of the incomplete RFD4/Mol-1 template still rejected missing case inputs.
The configuration routing and CLI dry-run suites passed all 31 cases.

### Loss, evaluator, and mutator review

The local review started at `04cd241`. A retained RFD4 structure crashed
PyRosetta when the B-chain slice lost the connection between residues 69 and
101. The same input produced a finite `ph_core_network` value of `0.0` after
the slice preserved the bond. Preflight and `LossEngine` now accept the same
oligomer selector forms and identify invalid fields by their configuration
paths. The holdout `A=0.25`, `AA=0.75` selected `0.75` for `AA` in all three
tested selector forms.

The Protenix output check used two step directories with the same native CIF
filename. A missing current-step CIF now produces an error with the step,
oligomer, seed, and sample. The AF3 output check recovered two pLDDT values,
50 and 60, where the baseline merged residues numbered `1` across chains
and returned 55. These evaluator checks ran against local output fixtures.

A local `steps=20` run used the sequence evaluator and two equal-weight MCMC
aliases with budget 1. It saved 20 score rows, including initialization. Each
of its 19 proposal rounds changed one position in the first alias and zero
in the second. A separate XMix CLI run specified budget 9 over two independent
segments. A and B share the first segment, and C owns the second. The same
input changed 16 unique sites before the fix and nine after it. The Protenix
CUDA-only check was skipped in the CPU environment.

### Container Git provenance

On f102, the linked worktree at `b02c892` completed the AF3 smoke run with
`git.available` set to false. Its `.git` pointer referred to host metadata
outside the source mount. The launcher now reads the mounted checkout's Git
state on the host. The container records `git.source` as `host_launch` along
with the host and container source roots. When matching launch metadata is
unavailable, the run reads Git from its local source root.

With the same container profile, the candidate completed `astrolabe run -t
container_smoke` from outside the checkout. The recorded commit was `b02c892`
on `main` with `git.dirty` set to true, matching the tracked edits at launch.

From a second checkout, `astrolabe run --help` initially loaded that directory's
CLI through Python's implicit import path. The container launch now keeps the
caller's working directory for inputs while importing AstroLabe from the source
mount on `PYTHONPATH`.

# Changjiang ESMFold2 MSA and confidence adapter

An isolated branch adds opt-in fixed-chain A3M preservation, native ESMFold2
MSA transport, directional and cross-chain `ipsae_min`, and per-chain pTM
from native PAE logits. Seven real target A3M queries match the original Full
screening manifest. The original IL7R A3M built a 961-by-333 native CPU MSA
feature with no binder MSA. Real Full IL7R and TL1A PAE results produced
0.58579149 and 0.26163294, respectively, consistent with the minimum of the
existing directional records. Seven target overlays passed the native CLI
dry-run with example input sequences. These observations do not verify chain
pTM against a live model, optimized exact activation, GPU inference, or the
full mutation/acceptance workflow. Existing Full outputs do not contain PAE
logits or binder pTM; do not rank them by a fabricated substitute.

## Selector acceptance

The Selector change is scoped and verified in [09 Selector](development/09_selector.md):
the public Astrolabe CLI exercises the explicit mutation mask, and the LossEngine
uses explicit residue axes for position filtering. Those observations do not
establish real AF2/AF3 inference or membrane-pore acceptance.

**跨迭代增量准备（基线 `aa91b35`）**：普通 Mutator 和标准置信度 Loss 使用同一运行内的代表坐标准备 owner。1BRS 同路径改动 D 时，复用 A/B 原子表、树和不含 D 的距离/SASA；所有受影响项目与全量重建的掩码、逐位置值和最终 Loss 相同。TMol 跨 context 仍全量准备，但不会把已绑定的旧坐标标签与下一候选覆盖后的坐标配对。未核对的候选和 `source: sample` 不共享准备。见[CPU 回放及限制](../verification/selector/preparation-replay.md)。

**HOLE 扫描归属（基线 `aa91b35`）**：[f102 原生 CPU 回放](development/09_selector.md#hole-selector-scan-binding)区分同一步的两个 AB 构象，检测同路径替换，并保留历史产物。孔壁和瓶颈共享同输入扫描，先返回物理链位点，再按 identity 投影。远移 C 链的对照区分了 complex、chain 和共享 segment 三种结果；没有启动新预测或生产运行。

# Configuration-driven environment preparation

The installer composes the same task, standalone file, overlay and Hydra
overrides as the run CLI. It uses stage evaluator/mutator aliases, transition
gates, initializer choices, selected mutator Predocker chains, losses and
backend options to choose software and vendor source. The run initializes only
Predockers referenced by its selected mutators. Environment planning does not
load models or require unselected environment interpolations.

`setup --command` hands the parsed subcommand's effective config to that
planner before run output or configuration dumps are written. The VHH
antibody preset selected AF3-TurboAb and Jackhmmer when enabled. The same
command with plain AF3 or Protenix omitted both. The host `runtime` profile
selected the antibody database and exported its path. A separate `run`
configuration selecting TurboAb IgG fetched the public archive into an
empty installer root and reused it on retry. With a prebuilt AF3 image and
the site's CPU startup dependencies, the generated runner imported AF3,
read the mounted IgG database, ran Jackhmmer and passed strict Doctor.
An explicitly supplied VHH-only directory was rejected for the IgG task.
The check reused an existing image and ran no GPU inference.

Standalone commands declare their own Python extras, executables, site paths,
and model configurations. `refine interface` and `posthoc refold-run` can
select multiple configurations without launching the workflow. Software plans
show which component requested each dependency and which host recipes will
run. Configuration fields that point to explicit resources carry their
consumer paths through to the generated runner's Doctor checks. OpenDDE v1
selects template and RNA FASTAs independently. Protenix selects weights from
the effective constraint options and resolves the selected CCD files.
Explicit files are checked through the effective bind table before
installation. A configured checkpoint directory requires the file named by
the effective model. Refold setup retains portable resource references so
the installer can prepare them under the selected asset root.

The shared image owns a single locked Python/CUDA runtime. A partial image
installs selected roots and their locked dependency closure. An incremental
image adds missing software to an explicit read-only parent SIF; an image
already covering a task is reused. Source and checkpoints for site-owned
runtimes stay external, and incompatible external interpreters are not
silently converted to the shared stack. See the
[container guide](../container/README.md#task-driven-partial-images).

The CPU package's `vdm-library` extra pins Polars 1.35.1 for the public
`build`, `extract` and `missing-originals` leaves. In an isolated f102
CPython 3.11 venv, the base package ran `inspect` and the bundled demo,
including posthoc collection, filtering and reporting. Both Parquet leaves
reported the missing extra before writing outputs. After the extra was added,
`missing-originals` found 337 source IDs and 336 absent originals in the
archived COMBS ARG table. `build` reproduced the archived single H–R pair
from 343 reciprocal annotations, with 342 skipped for absent original PDBs.
The CPU venv used neither PyArrow nor the model runtime packages.

[Setup dependency verification](../.agents/skills/verify-setup-dependencies/SKILL.md)
checks the declared software graph and replays the real planning entry points.
The verifier enumerates 90 public command spellings and requires a concrete
setup plan for each. It records the consumer of all 160 tracked `config/`
files and 212 tracked example YAML files. Cases that require caller-owned
inputs retain their exact missing fields and any dependency preview that can
be evaluated before the inputs are supplied.

The full verification at `32a8e60` returned zero findings across 6,186 graph
checks, 63 option cases, 112 public plans, and the two file inventories.
Of the 88 configurations that require caller inputs, 86 still allowed a
dependency preview. The self-test detected all 18 injected faults and
reproduced the original results in all five sections after restoring the files.

The review at `e0ae2f4` found configuration errors and plan discrepancies.
The setup changes align the OpenDDE asset recipe with the selected site root,
retain the unresolved source requirements for DB-only refold, and reject
installation before it writes when a required site input is missing. CPU
preparation checks exercised the Protenix site profile and asset receipt with
small local files. A CPU container check also read a singly bound checkpoint
and confirmed that absolute links within a directory bind require a reachable
target. These checks establish routing and file visibility. They leave asset
content, upstream transfers, new image builds, and GPU inference unverified.

<a id="selector-environment-handoff"></a>
## Selector backend and installation handoff

**The three entry points now resolve Selector backends from effective calls.**
The Selector registry and leaves own backend dispatch and package requirements;
the dependency resolver binds literal call arguments and defaults without invoking
the Selector. The resolver considers the Mutators and explicit confidence Losses
(`plddt`, `pae`, `pde`) selected across configured stages. For Mutators it uses
the same merged term/type defaults and legacy `mutator.selector_expression` alias
lookup as construction. A position selector supplied by the merged term takes
precedence. The derived `mutator.selectors` map is not a second public selector
namespace. The retired `selector.selector_terms` namespace is removed from
base/example configs and generated fixtures and rejected at startup. Other
top-level `selector` values may supply OmegaConf interpolations to actual
consumers. Startup checks the effective `selector` mapping's keys, including
when the node itself is interpolated, without resolving its leaves or unrelated
missing values. Callable leaves come from `SelectorRegistry`.

| Sequence/MCMC control (PyRosetta global flag off) | `86c4f76` plan | New plan |
| --- | --- | --- |
| `cdr("A", scheme="imgt")`, string | PyRosetta | ANARCII (site) |
| Same CDR, explicit chain-identity mapping | None | ANARCII (site) |
| `surface(backend="biotite", min_sasa=20)` | PyRosetta | Gemmi and Biotite (managed lock) |
| `surface(backend="rosetta")` | — | PyRosetta (existing licensed route) |
| Active `plddt` with an AbNumber CDR selector | — | AbNumber (site) |
| Inactive Mutator and Loss selectors requesting AbNumber | — | No Selector package requirements |

TMol also needs a site-supplied runtime; the Gemmi and Biotite modules it uses
have managed recipes from the unchanged shared lock. The plan does not attest
software availability. `env doctor --strict` and run startup check whether
Selector modules are discoverable in the running Python before model setup.
This is not an import, version, or native-readiness check. `run --dry-run`
continues to validate configuration without probing dependencies. No geometry,
identity projection, or scientific backend defaults changed.

Confidence Loss with Selector `source: sample` also declares Gemmi for verifying
native coordinate labels, even when both selections are explicit positions.
The same resolver inspects either the single `selector` or each of `left` and
`right`. The prior integration control used ANARCII on the left and Biotite on the
right: the plan and Doctor agreed on both routes and the Gemmi dependency;
run rejected missing modules before creating either configured output path.
Receipts: f102 `/tmp/astrolabe-sample-loss-integration.RAWjoS/`.

**Selector source 迁移（基线 `61a3f23`）**：`run --dry-run` 与
`install --plan` 接受新旧语法，拒绝混配来源、缺右侧、冲突的旧别名及
Mutator 来源声明。Doctor 与安装计划在两侧报告相同的依赖；运行预检在创建
输出前拒绝缺失的 ANARCII、Biotite 和 Gemmi。`config.yaml` 的真实保存入口
将旧别名写成各选区的 `source: sample`，CLI 再读通过。
用既有 AF3 归档在 CPU 重放普通初评、带条件初评和轨迹步：各发一次归档请求，
分别消费 4、4、2 个样本（轨迹步复用同一归档的首 seed）。旧别名、新字段及
保存后重读的 pLDDT、正反向 PAE 值一致。原生归档无 PDE；PDE 与逐样本
坐标选区变化另在双样本 CPU 证据重放中核对，未启动新预测。
回执：f102 `/tmp/astrolabe-selector-source.gEk33n86/`。

**CPU CLI evidence (f102):** baseline plans in
`/tmp/astrolabe-gap-review.T9Jqg1/`; new plans, input overlays, effective config,
Doctor JSON and run startup transcripts in
`/tmp/astrolabe-selector-deps.6YArkw/final/`. Plan and Doctor reported identical
Selector backend records, including the Mutator type default and named alias
control. Startup rejected missing selected modules before creating run outputs;
the inactive control completed with Sequence/MCMC and proposed only position A2.
The invalid identity and invalid backend controls both failed config-only preflight.
Explicit Rosetta was discoverable but not executed. No package installation,
image build or scientific Selector backend execution was tested.

**Installation, attachment and Doctor.** Standalone `run` and `install`
compose relative overlay and override files from the same directory, with
`--no-chdir` selecting the caller directory. The installer rejects unknown
search routes and missing selected backend fields before performing setup.
Plan and Doctor read the effective fpocket or OpenDDE command after applying
type defaults and alias overrides. AF3 null and empty socket spellings require
local weights. An explicit socket is resolved relative to the standalone
directory and its same-user transport is checked by Doctor. The f102 controls
used `install --plan`, `run --dry-run` and `env doctor --strict`, an executable
path/command and a listening Unix socket. Receipts are in
`/tmp/astrolabe-install-cli-fixes.kGYpNaKj/`,
`/tmp/astrolabe-onboarding-effective.C3hnCdiz/` and `/tmp/afsock.2BVyyIpm/`.

The Astrolabe-izo.8 and Astrolabe-izo.10 follow-up used `81f559e` as the
baseline. Doctor applies the site YAML before collecting selected commands.
An explicit `fpocket` alias searches `PATH`. The packaged fpocket default
uses `GH_FPOCKET`, and installer preview errors name the affected alias.
The final Doctor receives the selected aliases and resolves the installer-managed
fpocket and OpenDDE references inside the generated runner. The f102 records in
`/tmp/astrolabe-doctor-resolution.buQjTSXk/verified/` cover public CLI controls
and final Doctor runs using temporary profiles and an existing CPU SIF. The
OpenDDE run controls stopped at startup before inference.

HOLE is a conditional site component for an active pore Selector. Use
`hole_executable` and `hole_radius_file` on the Selector or set `hole_path`
and `hole_radius_file` in the site YAML. The fallbacks are `hole` on `PATH`
and `GH_HOLE_RADIUS_FILE`. Explicit paths such as `./hole` resolve from the
effective run working directory before HOLE enters a scan directory.

| HOLE condition | `install --plan`, `env doctor --task … --strict`, and `run --dry-run` | `run` |
| --- | --- | --- |
| No active pore Selector | No Selector HOLE requirement. | No Selector HOLE check. |
| An active pore Selector may read future evaluation coordinates | Report HOLE as conditional, with the consuming Selector and the checks it will make. The tool and radius table are outside the startup requirements. | Check the bound scan inputs when the Selector receives coordinates. |
| Matching, readable bound scan | The preview still reports the runtime condition. | Verify the binding against the inputs, including the readable executable and radius file, and reuse the scan with the executable's run bit unset. |
| No matching scan | The preview still reports the runtime condition. | Require a runnable HOLE executable at the first scan. A missing asset or insufficient execution permission fails the Selector with the affected path. |

Making every reachable tool a startup requirement would prevent execution
with a valid cached scan and a readable binary whose execute bit is unset.
The runtime check uses the actual coordinates, references, radius file and
tool. Astrolabe-izo.62 tracks transport to a site that lacks the original
executable file.

For Astrolabe-izo.4 and Astrolabe-izo.61, the f102 CLI replay supplied one
204-residue synthetic trace and labeled pLDDT values through Dummy. Native
HOLE 2.2.005 produced the bound scan. With the same site YAML and its
executable bit unset, the CLI reported the same 0.90 selector Loss with a
cache hit and failed at the first scan with the binding removed. An explicit
Selector setting also took precedence over deliberately unavailable site
paths. The saved configuration retained the site paths. The baseline failed
to consume them. Receipts are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo4-hole-site.BmO5GKLV/`.

Astrolabe-izo.63 makes HOLE a startup dependency for active direct Loss terms
`channel_hole`, `best_channel_effective_path_len`, `best_channel_min_radius`
and `channel_softplus_radius`. The installation plan lists each consumer and
asset source. Strict Doctor and `run` check an executable and readable radius
table using the same selection as the scan. Loss options take precedence over
site settings, then `hole` on `PATH` and `GH_HOLE_RADIUS_FILE`. Proposal-only
runs without search or recovery skip these asset checks because they stop
before computing the objective. Active pore Selectors keep the coordinate-time
checks above.

On f102, the four direct Loss terms completed on one 204-residue synthetic Gly
trace using native HOLE 2.2.005. The process and radius staging events show that
the bare Loss command and its radius table took precedence over missing site
assets. Each missing site asset caused strict Doctor and `run` to exit 2 when
selected. The inactive direct Loss and Selector-only plans had no required
startup HOLE assets. Receipts are in
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-izo63-hole-direct.Y5bNqDro/`.

Direct Loss scans publish under `channel_hole/step_<NNN>_<complex>/direct-scans/`.
The binding records the evaluated coordinates and known evaluation request,
the reference inputs, the selected tool and radius table, and the effective
scan and reduction settings. Identical bindings share one scan. Each binding
stages its own native inputs and publishes its aligned PDB, scan summary and
spheres together. Failed native scans keep their partial logs in hidden
directories outside the set of published scans. The reference-spheres and
`exact_cyclic` frames retain the native HOLE random seed setting.

Posthoc reports use the legacy step summary when it is the only published
direct scan. For a single bound scan, they verify its receipt and use its
recorded reduction settings. When multiple direct scans qualify for one step
and complex, the report records the ambiguity and leaves the derived values
unset. Each bound scan remains available through its own receipt.

`posthoc channel-screen` also publishes a bound scan for each variant. Its
`channel_hole_dir` column points to the verified scan from that invocation.
Running a screen again in the same output root gives the new invocation its own
scan directory and leaves earlier scans accessible. Each invocation still
uses HOLE's native default random seed.

Native Trial now takes its objective configuration from `LossEngine` after stage
setup. It includes active Loss definitions and the expression aliases they use.
On f102, `run -t container_smoke --standalone` completed with the environment
variable for an inactive Loss absent. Enabling that same Loss exposed the missing
variable at startup, before evaluator initialization. CPU Dummy receipts are in
`/tmp/astrolabe-stage-audit-fixes.c6mlYVfe/`.

<a id="loss-development-status"></a>
## Loss 开发状态

**普通轨迹可显式使用 L1 逐样本裁剪，AF3 已有显式冻结评分和无 PAE 矩阵恢复。**
typed Runtime 和配置型 `native_refinement` 的适用范围见 [Loss 合同](development/loss.md#default-confidence)。
下面是 L1 逐样本切片从 `86c4f76` 基线开始的验收记录：

- f102 用真实 AF3 归档 `5ee33893d2d746d69fa620ef92eeba12` 的 2 seed × 2 sample，通过 `load_or_evaluate_initial` 重放无条件和显式 FeatureMask 两种交接；`perform_evaluation` 另消费 seed 17 的两条归档样本。无新推理，FeatureMask 只验证传到原生调用边界，不验证对模型输出的影响。四样本 pLDDT 为 0.671642（比例）；A1–2→A4–6 和反向 PAE 分别为 5.295833 Å 和 3.804167 Å。原生归档没有 full PDE；没有补成逐样本 PDE。AF3 的 `save_all_samples=false` 路径保持归档文件清单，每请求临时样本 CIF 随活跃结果释放。
- 公开 LossEngine 用 AB 的两份 CPU 坐标，分别选 A1 与 A2/A3；独立打乱两条矩阵轴。pLDDT 0.475；PAE 正向/反向和 PDE（均除以 20）为 2.0/4.125/4.0。正向取样本等权 2.0，合并全部 3 个选中单元则会得到 2.333333。缺/多义轴、空选区、重复使用另一 `SampleKey` 的坐标路径和同状态替换时的旧证据全部被拒绝。相同旧 YAML/输入在 `86c4f76` 和候选均给出 0.25/0.6875/0.8125，目标值 −1.25。
- 回执：f102 `/tmp/astrolabe-sample-loss.KJPljd/{af3-replay.log,loss-live.log,loss-baseline.log}`。未重跑 AF3 权重、未扩展其他原生布局或跨进程恢复覆盖。
- 配体原子独立切片：f102 公开 LossEngine 接收 AB 两组 CPU 结构及标签，配体坐标顺序从 `O1,C1` 改为 `CY,OX`，原生轴另行打乱。将 O1/OX 显式绑定为同一 canonical ID，得到配体 pLDDT 0.65、配体→聚合物和反向 PAE 0.4/1.15、配体原子 PDE 0.4（PAE/PDE 均以 20 归一化）。错请求、错样本/坐标、缺和多义映射、无原子名的 token 与重复轴标签均拒绝。旧 Selector 的宽松 ID 过滤不变。回执同目录 `ligand-loss-live.log`；这是人工分数和坐标的 CPU 验收，不是带配体的模型推理或 AF3 token 归因。
- 与 Selector 后端依赖解析合并后，原样复跑上述旧口径、双样本裁剪、AF3 归档和配体对照；含运行侧缺依赖拒绝的合并验收证据见 f102 `/tmp/astrolabe-sample-loss-integration.RAWjoS/`。
- L0 的 `ipae_min` 重名已拆开：保留 `aa91b35` 正常发现的接触版，原区块版显式用 `interchain_pae_block_min`。三链、双样本、方向非对称 PAE 的 [CLI + CPU LossEngine 对照](development/loss.md#ipae-l0) 保持旧分项、加权目标和 gate；没有改动 evaluator 默认或启动新推理。
- `Astrolabe-izo.28` 接通显式 [双侧 PAE Loss](development/loss.md#selector-pair-pae)。用 f102 既有 a13 SIF 和公开 CLI / LossEngine 对照 `7a4df64`。基线与候选的旧接触、区块最小值和 `_type: pae_min` 摘要分别为 3.0、0.625、4.0 Å，组合目标 4.0625，gate 均通过。用同一份 ABC 输入，新入口复现 3.0、0.625 Å，A 对 B/C 的两个链对各有 1、2 个接触，等权结果为 5.5 Å。AB 两个样本的独立坐标给出 1、2 个接触，接触值 20、60 Å 等权得到 40 Å，两个全区块方向均值分别为 45 和 85 Å，双向均值和最小值为 65 和 25 Å。单样本对照把两个接触的较小值分置在相反方向，旧、新接触入口均得 30 Å，同一批接触的两个方向均值分别为 60、50 Å。缺反向轴、缺坐标链、第二样本缺 A–C 接触均按用例拒绝。有效配置、退出码、逐样本与逐方向日志见 f102 `/tmp/astrolabe-audit-pae-final.EUNk2NZ0/`。此回放使用合成证据，预测发布、Raw 和恢复仍见 `Astrolabe-izo.3`。
- 以 `aa91b35` 为基线，Loss 与 Predocker 准入新增[限定标量引用](development/module_handoffs.md#references)。f102 两次跨阶段 Dummy CPU 轨迹的限定/两段式对照均为初始 0.65、重评估 0.82、同分候选拒绝；合并的两份同复合物调用仍分别读取 0.65/0.82，Predocker 继续取最后接受的评估。配置与回执见 [CPU 验收记录](../verification/evaluator_unification/qualified-score-reference.md)。未接通 PAE/Rosetta 扩展指标或新预测。
- 阶段预检沿评分表达式和分项别名查引用。只会在其他阶段发布的装配与 alias 在模型构造前拒绝，入口条件按前序阶段检查，Predocker 执行时仍核对绑定的评估。f102 的直接、间接、继承及入口配置对照和 Predocker 已接受评估回放见 `/tmp/astrolabe-stage-audit-fixes.c6mlYVfe/`。

- L3 #30 以 `4f66946` 和九族 133 个注册名为分母，逐入口在真实 `LossEngine` 回放局部 Selector、整链限制和旧专用协议。九族覆盖 14 份实际旧 YAML 阶段回放，比较原指标、组合目标和判断状态。f102 即时 CPU 调用原有 PyRosetta、DAlphaBall、mkdssp、HOLE、AnAnaS 和 USalign，并以官方 ODesign TMscore 输出验证原生解析修复。[逐入口、配置及命令回执](../verification/selector/structural-metrics/README.md)

后续验收包括 [双侧 TM-score 与原生 USalign](../verification/selector/tmscore-replay.md)、
[Rosetta 限定标量](development/loss.md#rosetta-scalar-reference)及
[Vina 显式失败交付](development/loss.md#3-迁移将执行状态和原生观测交还生产者)。
现行缺口见[开发路线的逐项核对](development/module_roadmap.md#contract-audit)。

### Mutator daemon audit follow-up

The #38/#39 replay retains its public CLI runs under
`/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/38`.
The same AB/AC layouts and original `proteinmpnn_v_48_020.pt` ran in three
ordinary default trajectories and three explicit-batch trajectories. Each
default trajectory contains four Trial candidates and matches the pinned
ordinary run's delivered samples, candidate order, decisions and RNG.
For the first parent, explicit `probability` returned six samples on each of
two structural requests, `tied` returned six samples from one four-chain
request, and `logits` returned two conditional scoring results with zero
native samples. The records identify the exact coordinates and native calls.
The ordinary default preserves the runner's historical delivered sample axis,
including its single returned sample row for the configured legacy batch count.

The ordinary default now prepares each registered alias against its current
working sequence and stages changes on a local copy of its shared Segments.
The coordinator publishes the verified queue in stage alias order and keeps
the existing pre-update and Decision commit points. Active transition gates
bind the primary and reference inputs independently. State-conflict CSV rows
compare sites for which both states report a probability distribution.
NA-MPNN maps fixed residues using author identifiers from the prepared coordinate.
The built-in DynamicMPNN joint factory supplies its verified physical axes to
the ordinary sampler. The old ordinary entry could not call that factory
without a joint request. The configured native sample count and the ordinary
edit budget are reported separately. The optional ordinary request journal
uses the existing trajectory Runtime; native or process-owned state beyond the
recovery capability remains subject to startup validation.

Two independent source reviews at `78ed7cd` found that the first proposal
batch was disconnected from Trial, excluded non-editable chains from Selector
context, and had no accepted-score binding for conditional Predockers. They
also found that native MPNN returned only the last batch on the old runner
path and that ordinal residue labels could mask the wrong residues.

- **Trajectory.** The opt-in batch path stages exactly one draw for the existing
  decision. A rejected ordinary MCMC proposal can consume the next draw from
  the same parent supply when its Selector is known to read sequence only.
  Acceptance or a new stage invalidates that supply. A per-run owner retains the
  CPU worker across independent requests. It takes explicit request seeds
  instead of transferring the coordinator RNG for MCMC/XMix; native MPNN retains
  its compatible RNG transport. Per-step receipts link each evaluated draw to
  its supply and accepted parent revision. On a Decision or stage-entry error,
  invalidate the supply and discard queued edits without undoing an acceptance
  the Decision already committed. The saved config retains `proposal_batch`.
- **Structure and Selection.** Selectors see the full assembly, including
  ligand context, before projection onto editable Segments. A proposal-only
  Predocker condition reads the evaluated base explicitly, not a fabricated
  acceptance. MPNN uses actual author residue IDs for fixed positions and ties
  and checks native sequence and chain rows. A vdM stack exports a validated
  coupled preview to the run directory and supplies that geometry and working
  sequence to a downstream alias. An infeasible vdM is not an empty successful
  proposal, and a prior step's preview is not reused. Subsequent aliases must
  also stay within the original-reference budget of every preceding vdM step.
- **Families.** `_type: mcmc` may use `mode: pore_blocker`. The CPU proposal
  worker also serves XMix. `_type: mpnn` exposes named
  `probability`, `logits`, and `tied` modes. Only the unified probability/tied
  request consumes the full configured sample axis; old calls retain their
  historical return. Logits use identical-parent conditional scoring, not
  autoregressive synchronized decoding.

**Executed CPU acceptance** (f102, existing Astrolabe SIF and genuine
ProteinMPNN assets, no production task):

| Entry | Observation and evidence |
| --- | --- |
| Ordinary `run`, Sequence/MCMC | Four rejected proposals kept parent revision 0 and drew from supplies 1, 1, 1, 4; four accepted proposals changed parent revisions 0→1→2→3→4 and used supplies 1, 2, 3, 4. The tests select their corresponding existing accept/reject policy explicitly; both used the same worker across requests within a run. |
| `--proposal-only`, same AB/AC starting structures | Requested 2 native batches × 3 samples: `probability` returned six samples per state in two calls; `tied` returned six coupled samples from one call; `logits` made two scoring calls and zero native draws. The independent real runner replay also checked identical fused rows for shared sites, equal state weight with unequal copy counts, and different outputs when conditioning residues differ. |
| Coupled structure stack | A synthetic `AAAA` fixture produces one vdM proposal `HAAH` and a matching CIF; the following real ProteinMPNN daemon reports `HAAH` from that exact prepared path. The empty library control reports `vdm_site_map_no_match`, an issued CPU request, zero candidates, and no downstream ProteinMPNN request. |
| Conditional Predocker and offset positions | Explicit alias references of the same retained AAA structure with `align` condition true/false selected a derived/original path respectively. In both runs the model mask contained exactly A104–105, B104–105, C104–105, not ordinal residue IDs. |
| Ligand Selector and CPU alias composition | On a synthetic protein–ATP structure, an explicit sequence position and a ligand-contact Selector both ran without editing ATP. XMix and MCMC returned competing X and W edits at one shared site through the same CPU owner. |
| Unordered MPNN/MCMC with a mixed result | ProteinMPNN returned one high-confidence edit and 11 probability rows. Two runs with the stage alias order reversed and the same seed produced identical 32 draws and two unique candidates. The shared site received 19 M and 13 W draws in both runs; the finite draw frequencies are not the configured weights. |
| Ordered reference budget and request seeds | From `AAAA`, a vdM `HAAH` proposal followed by MCMC at position 2 returned no candidate with reference budget 2; budget 3 returned `HWAH`. On a separate two-MCMC stack, two same-seed Trial runs matched per-draw edits and request seeds; the four steps had integer supply steps and distinct downstream seeds. |
| Replay and Decision boundaries | Reading a saved run config restored `proposal_batch.count=3` and `mode=unordered` without restating them. A controlled failure of the Decision gate left accepted revision 0; a controlled failure on the first post-accept stage entrance reported accepted revision 1. The opt-out initial/rejected evaluation inputs and acceptance rows matched the earlier baseline. |

Public receipts: `/tmp/astrolabe-mutator-audit.1ededr/` and the integrated
main worktree replay under `/tmp/astrolabe-main-mutator-audit.DbChRp/final/`.
Native numerical replays: `/tmp/astrolabe-mpnn-logits.pjbuwbbR/{native,shared-segment}.json`.
The coverage is intentionally partial: other scientific adapters, cross-alias
MPNN weight sharing, background supply, transition gates, durable recovery, GPU
performance and multi-candidate structure stacks were not qualified.

<a id="nemo-mutator-acceptance"></a>
### Native NeMO Mutator restoration

The detached BL1 worktree at `1b6cfa2` was captured in `467b5c0` before
the 2026-12-03 cleanup removed it. It was not an ancestor of the checked
`main` baseline `7aa2924`; the archive records the removal, not a decision
that NeMO failed qualification. The baseline public CLI rejected both
`_type: nemo` and `mpnn.backend=nemo`. This reinstates the native backend
on the current registry, selector, stage budget and queue. The archived BL1
composition controller, pocket-specific stack and RF3 edits are not restored
by switching the backend. Unsupported historical settings are rejected.

The [NeMO configuration contract](development/mutator.md#nemo-mutator) separates
`membrane_protein` (one global tag) from `position_selector` (the native fixed
mask). One external Python worker loads the site-provided checkpoint. Load and
inference use its own GPU lease when a broker is active. The Mutator consumes
the first intact native sample in temperature order; the stage owner keeps
its existing acceptance rules.

**Engineering acceptance (f102, 2026-12-04).** Evidence root:
`/tmp/astrolabe-nemo.qlXILq/evidence/`. Public CLI uses the existing a13 SIF
with read-only bindings for the supplied NeMO source and weight
`1.0_0.20_0.20_162_v5_mpnn_encoder_TMP_mask_first_1D.pt`; its worker uses the
supplied Python 3.8.0/Torch 1.13.0. The proposal case is a six-residue backbone
(`parent.pdb`, chain A; sequence positions 2–3 correspond to A24/A25), seed 37,
stage allocation 2. The ordinary run supplies coordinates with the Dummy
evaluator and is a control-flow check, not a folding or design-quality benchmark.

| Gate IDs | Status | Command, result and evidence relative to the root |
| --- | --- | --- |
| A3, B2, E1, E5, F5, G1 | PASS | `run --standalone proposal.yaml --proposal-only`: CPU tag 1, `CX`, 8 draws per temperature at 0.1/0.2/0.3. 24/24 ordered samples matched the original `nemo_run.py` on the same normalized backbone and fixed JSONL, with identical native mask. The CPU max absolute deltas were 4.17e-6 for sampling probabilities and 3.81e-6 for log probabilities; no general numerical tolerance is asserted. The published proposal changed only positions 2 and 3. See `cpu-run/nemo_cli_boundary/001_run/proposal.json`, `cpu-parity.log` and `native-cli-reference.log`. |
| B1, B3, B5, F1 | PASS | Compared `7aa2924`, `1b6cfa2`, `467b5c0` and their shared base `35c8afd`. No archived controller enters the new Trial. The legacy alias with explicit tag 0 passes `run --dry-run` (`alias-soluble-preview.log`). |
| B4, C6, G2, G3 | PASS | Public preview rejects tag 2, per-position tags, archived guided mode, a missing checkpoint and proposal_batch (`bad-tag.log`, `per-site-guidance.log`, `old-composition.log`, `no-asset.log`, `batch.log`). On the real proposal entry, two editable sites with budget 1 produce `native_design_mask_exceeds_budget`; both an empty selector and budget zero preserve the parent. All three skip the worker (`{budget,empty,zero}-final-run/`). |
| C1 | PASS | Ordinary `run --standalone proposal.yaml --overlay ordinary-overlay.yaml` with `steps=3`, seed 37, one sample and the S/F residue-fraction control consumes two native requests in one PID, load count 1. After the first candidate is accepted, request 2 uses the changed working sequence and returns zero edits. See `resident.log` and the two public `resident-run/nemo_cli_boundary/001_run/mutation_proposals/<step>/00.json` receipts. |
| C3, G4 | PASS | Same public proposal entry on f102 RTX 3090 GPU 0, tag 0, one draw, seed 37, `resident_serial` and no-wait admission. Worker PID and GPU UUID agree with load, register and infer events; only the selected sites change. `gpu-run/nemo_cli_boundary/001_run/proposal.json`, `gpu-admission.jsonl`. No other GPU allocation or concurrency qualified. |
| D1, D2, D6, D7, F4 | PASS | `run` and `setup --dry-run --json --command run --standalone proposal.yaml --proposal-only`: selected NeMO requires exactly the supplied source, native Python and checkpoint, with no managed downloads. Existing LigandMPNN still selects only its soluble checkpoint in the sibling control. `setup-final.json`, `sibling-setup.json`, saved proposal and worker receipt. |
| D5 | BLOCKED | A clean source worktree and an external case directory ran with declared borrowed assets. A fresh third-party environment installation is not qualified; the source, checkpoint and environment are site-provided. |
| F2, F3, F6, G6 | PASS | Short-lived integration branch, explicit staged code/docs only, `git diff --check`. Archived composition/stack, proposal batches, typed search and durable recovery remain outside this entry. No production launch or entry change. |

The first SIF attempt lacked source/env/weight mounts (`cpu.log`). The first
mounted cold CPU attempt hit a 95-second shell timeout (`cpu-mounted.log`);
the final attempt used the same model/weight and finished. These are not new
scientific observations. No unit or hash tests, multi-GPU, cluster, throughput,
structural prediction or scientific acceptance runs were performed.

### All Mutator proposal adapters

This extends the `aa91b35` proposal-only and ordinary Trial paths without
changing legacy execution for a run that omits `mutator.proposal_batch`.
At this cut, all 24 enabled built-in registered names resolved to a proposal
adapter. The later NeMO restoration above supports ordinary and single-proposal
paths only.
SurfDesign and SurfPro are disabled at startup and not advertised by the
registry; neither a historical type name nor `mpnn.backend` can activate them.
The `mpnn.backend` discriminator resolves the same active implementation in
preflight, environment planning and construction; saved configurations retain
the selected backend defaults.

- **One request, two composition rules.** Independent rows combine one vote
  per alias per site. A native correlated sample supplies complete Segment
  replacements, its native sample identity and optional sequence-bound
  coordinates; it is accepted into the combination as a whole or not at all.
  Ordered branches apply each alias on a temporary working copy. Identical
  branches share a native response only while sequence, coordinate identity,
  allocation and previous joint handoffs match. Siblings from one native bank
  are consumed without replacement before reusing a sample. Trial evaluates
  one candidate and accepts it under its original Decision, not by batch rank.
- **Generated geometry.** A bounded RFD4 reconstruction does not consume an
  arbitrary number of point edits. The configured variable Segment bounds own
  its length. RFD4 stays exclusive within a stage and generated coordinates
  are published with their native request and exact proposed sequence. Trial
  can evaluate an unchanged parent's previously prepared geometry without
  relabeling the originating request. Attempt-driven RFD4 feedback remains
  one actual Trial proposal at a time.

**Executed acceptance** (f102; no production or queued test):

| Family / entry | Observation |
| --- | --- |
| Sequence/MCMC and MPNN/vdM CPU CLI | Ordinary Trial reused supplies `1,1,1,4` in unordered and stack modes after four rejections. Four equal vdM→ProteinMPNN branches shared one producer and one downstream proposal call. A separate six-branch MCMC→ProteinMPNN logits run made one MCMC request and two downstream proposal calls, one for each distinct working sequence. |
| MotifBreaker CPU CLI | Native Rosetta DSSP on the retained AAA fixture supplied the same motif targets at budgets 1 and 2. The daemon returned zero edits at budget 1, the complete two-edit motif at 2. |
| DPLM and ESM2 CPU CLI | DPLM masked two independent sites and returned all three native sample identities once, producing three unique candidates with no coordinate record. ESM2 reported one CPU request and one selected probability row. Native replay also checked ESM-IF1, ESM3 and CarbonDesign, including resident process reuse and a missing-Cα alignment control. |
| ESM-IF1 with Predocker | A public CPU run used the derived coordinates both for its Selector and for the native request and logged the original and prepared paths separately. The exact selected range had two design rows. |
| NA-MPNN CPU CLI and native replay | Canonical `mpnn.backend: nampnn` read 1BNA and returned 12×4 DNA rows and four native samples; a stale configured base was rejected by the retained-coordinate evaluator. The mixed RNA/protein replay returned 40×4 RNA rows, four native samples and no fixed-protein rows. |
| Proton CPU native replay and CLI | Original v6 checkpoint and registered EV6 assets produced two whole 2-edit genotypes on one loaded worker; matching legacy seed yielded the same result. The public vdM→Proton stack read the pair preview and produced `AAAA → HAAH → HHAH` at budgets 2 and 1. A lower total budget or stale geometry was rejected before a Proton request. |
| RFD4 GPU ordinary Trial | Two local no-wait Uplift tasks completed on the registered native checkpoint. The fixed-topology task released A3 and A5 and returned unrefolded coordinates with zero substitutions. The separate bounded caffeine fixture changed the mutable `A_1` from 100 aa to 99 aa within [98,102], kept CFF, and recorded a reconstruction rather than point mutations. Both retained the generated CIF, annotated input and backend record. |
| DynamicMPNN CPU | An isolated dependency layer on a13 enabled the exact upstream `1f3e326` and `multi_chain_reload.ckpt`. The public CLI and the independent native replay used the original 1K2H-4/1ZFS-13 structures; the daemon returned 91×20 probability rows from 3 native draws over a 93-residue shared target. Both locked sites were verified in the decoded samples and excluded from the published rows. Same-seed replay with reversed states was bit-identical; stale coordinates and a singleton state were rejected before another native request. The public CLI initially exposed the parent's PyG ahead of the venv; the built-in daemon now isolates that import path. |

Integrated CLI receipts: `/tmp/astrolabe-unify-all.d0uWboEQ/`.
Independent native replays: `/tmp/astrolabe-mutator-seq.6ZSXBUEM/`,
`/tmp/astrolabe-mutator-specialized.APllHbSa/`, and
`/tmp/astrolabe-coupled-adapter.tHhTOmeV/`.
DynamicMPNN native receipts: `/tmp/astrolabe-dynamic-multichain.SctWdveU/`;
runtime and dependency lock:
`/xcf26/zpzeng/scientific-tool-runtimes/dynamicmpnn-1f3e326-a13-cpu-20261201/README.md`.

The #38 ordinary CLI follow-up used the archived p10 request from source
`1c0f1a8` with seed `2026110310`. Production job `31124` stopped before
dispatch because its runner bind was missing. Job `31130` ran the vdM
producer through `--proposal-structure` and delivered the archived pair.
The current Selector resolved to 35 mutable positions. The live follow-up
froze the 47 archived positions and checked all 15 archived request fields
before native dispatch. Each ordinary route generated the original two-edit
pair and passed its live preview to one native Proton v6 request. Both
native replies added the same third edit, both candidate evaluations
consumed the full sequence, and both Decision records rejected it under
the same gate. The archived-input comparison is recorded in
`p10-frozen-comparison.json`. The cached handoff and the earlier live
controls with no native design have separate receipts.

A cut after the durable ordinary MCMC compute returned and before its apply
reused the original completed request ID, issued no duplicate, and produced
the same Decision records as the continuous run. Early and normal
ProteinMPNN exits each recorded one load and teardown. The prefetch check
covered the declared single outstanding CPU batch. Detailed commands and
receipts are under `evidence/38/close-20261203/followup` in the integration
evidence directory.

Both completed 98-residue RFD4 runs were read from their original cache on
f101 with shared LossEngine fix `7765d19`. The only changes in each Decision
table were `A_length` from 100 to 98 and `AB_length` from 101 to 99 on the
candidate row. Both repaired tables matched exactly and reused the original
generated coordinates with zero new model calls.

The final #38 checklist has 48 entries, with 33 passed, 14 not applicable
and one blocked. C1 covers early and normal teardown, and C2 covers one
prefetched CPU batch. B3 is inapplicable because ordinary Mutator declares
no optional execution capability. C7 still needs a public #06 Runtime
receipt linking an explicit retry to its original attempt. The completed
request replay and the issued-unknown fence both passed.
`Astrolabe-izo.86` tracks the retry check. The checklist is
`evidence/38/close-20261203/engineering-acceptance-4c19815-followup.tsv`.

The integrated local `main` tree replayed `mpnn.backend: dynamicmpnn`
with the same 91 editable rows, 3 native draws and 2 verified locks.
Its separate Trial rollback replay kept the original parent invocation
and supply order `(1,0), (1,1), (1,2), (4,0)` across five rejected
stage-entry attempts; evaluator inputs and acceptance matched the
previous rollback control. The ESM-IF1 Predocker replay also retained
the source and prepared path binding on this tree. Release receipts:
`/tmp/astrolabe-all-mutators-main.CAm230FY/`.

### Ordinary Trial candidate-input preparation

`mutator.proposal_batch.dispatch_count` bounds candidate inputs prepared in
advance, not Evaluator calls or speculative Decisions. The current step alone
enters the Evaluator; Loss, finalization, and acceptance remain sequential and
within the fixed run budget. Readiness and overlap metrics describe preparation,
not throughput. Parent, stage, or input changes revoke unused slots while
preserving recorded execution observations. See the
[supply contract](development/module_handoffs.md#proposal-supply) and
[CPU CLI replay harness](../verification/trial/composition_replay.py).

Sequence and Predocker/all-alanine/Dummy CPU controls exercise matched
`dispatch_count=1` and `4` configurations. Each matched pair verifies unchanged
draws, sequences, scores, and five Evaluator calls/assessments (the initial
state plus four Trial candidates), plus parent invalidation and isolated
per-slot coordinates. In the reproduced paired run, Sequence preparation had
7/10 candidate slots ready across four handoffs and three fully ready handoffs
(readiness ratios 0.70 per requested slot and 0.75 per handoff); the recorded
preparation barrier wait was 0.379 ms with 26.682 ms overlapping the evaluation
window. Predocker/all-alanine recorded the same readiness counts, 0.317 ms of
barrier wait, and 50.273 ms of preparation overlap. Summed proposal-request
latency was 3.050 s serial vs 2.946 s with preparation for Sequence, and
3.421 s vs 3.020 s for Predocker/all-alanine. Each arm had five Evaluator
calls and five assessments; Sequence used two proposal requests per run,
Predocker one. One run per arm is not a stable performance estimate or
evidence of general speedup. These are CPU preparation and handoff observations,
not native folding, GPU, interrupted-resume, or general Mutator-family
qualification. Exact readiness and receipt values are in the run's
`proposal_steps/readiness.json`; the temporary replay outputs are not committed.

## AF3-TurboAb in the trajectory evaluator

`design antibody --af3-turboab VHH|IgG` selects AF3 and binds `AB.A`
to the selected subset. In an AF3 alias, `turboab` maps folding states and
physical protein chain IDs to subsets. The coordinator supplies the current
sequence to the native protein search before AF3 featurisation. It replaces
the selected unpaired MSA and passes through paired MSAs and templates.
The existing paper hook retains its separate near-sequence reuse policy.

On f102, the two CLI selections produced AF3 configurations and the control
selected Protenix. The VHH original and mutant queries and the IgG original
query initiated three native search rounds. Repeating the original VHH query
issued no additional search. Native AF3 CPU featurisation consumed two MSA
rows for one seed. The startup checks rejected a missing database and a
simultaneous full data pipeline. The saved task configuration reproduced
the selected chain, database and Jackhmmer path. The initial acceptance used
local one-sequence FASTAs in each database slot. Evidence in
`/tmp/astrolabe-turboab.CZJ1aj/`.

The host `af3_turboab_assets` setup step installed the authors' Zenodo 17153101
archive and exported `af3_turboab_db_dir`. A repeat setup reused the database.
An explicit existing single subset was accepted and a missing override was
rejected. With `ASTROLABE_TURBOAB_DB` unset, the public antibody command read
the installed path from `env_local.yaml`, and a saved config retained it.
Native CPU search and AF3 featurisation consumed 10,891 and 11,137 alignment
rows for one VHH and one IgG query, respectively. These checks stop at
featurisation. Evidence in `/tmp/astrolabe-turboab-setup.4xPjYs/`.

<a id="explicit-search-algorithm-20261204"></a>

## Explicit search algorithms and owner retirement (2026-12-04)

Scope: `Astrolabe-8pm.1.1`–`.1.5`, branch `codex/arch-six-search`, pinned base
`7aa2924`. This work does not close those Beads records or integrate/push the
branch. The branch and worktree remain active for the integrator.

`configuration.py` now owns an explicit `SearchAlgorithm` and fixed lazy imports
at the dispatch call site. The mutable catalog, registration API and dynamic
string lookup are removed. `search.algorithm` alone selects `sequential`, generic
`beam`, `protein_beam` or `rna_beam`; the latter two are named beam variants with
their original adapters, not new algorithms or control loops. FK and MCTS have
explicit vocabulary entries but no implementation; both fail before runner/model
imports. Old `branching`/`owner` configs are rejected with the exact manual
replacement, including mixed or mandatory-missing old owner fields. They do not
remain accepted aliases. See the [algorithm and migration contract](developer_guide.md#search-algorithms).

Actual consumers migrated: repeat planning/materialization, common and isolated
startup checks, protein/RNA/configured-refinement routing, bivalent paper preview,
canonical saved configs, routing receipts and GPU acceptance-command fixtures.
The `cf9b879` inventory omitted acceptance imports/owner fixtures and read-only
finalization; the review follow-up below corrects those gaps.
`coordinator.drive`, BranchingPolicy, Decisions, `run.py` and `base.yaml` are
unchanged. The owning guide now describes finished → ask → optional admit →
pending checkpoint → perform → tell → completed checkpoint → selected, with
policy RNG purity and the original Runtime/budget boundary.

Metropolis already reads the configured switch, temperature and NumPy RNG in
the real serial Trial. No acceptance implementation or default was changed:
`use_metropolis_acceptance` stays false; its temperature formula, last-accepted
comparison, gates and RNG consumption remain intact. All beam variants now
explicitly reject this incompatible acceptance switch in common preflight,
including variants that previously could ignore it.

### Executed evidence and its limits

Evidence root: `/tmp/astrolabe-six/search/outputs/search-control-acceptance/`.
`COMMANDS.md` contains the exact CLI commands, runtime-prefix arguments, input
files, observer source and diagnostic boundaries; `exit-codes.tsv`,
`negative-receipts.json`, `missing-receipts.json` and `environment.json` retain
the machine-readable results. These are ignored validation artifacts, not new
production batches or extra design versions.

Environment: f102 immediate CPU, existing a13 schema SIF,
`/alphafold3_venv/bin/python` 3.11.14, NumPy 1.26.4, Torch 2.7.1+cu126,
`CUDA_VISIBLE_DEVICES=''`; config-only CLI checks also use the existing CPU
Python 3.11.10. All edited source and retained verification inputs/outputs belong
to the specified worktree.
No unit tests, hash checks, GPU inference, queue, subagent or vendor change.

- The five migrated presets and explicit sequential/config overlays pass real
  `astrolabe run --print-config --dry-run`. The legacy overlay retained alongside
  its edited replacement fails with the exact `algorithm: beam` migration.
- Fifteen recorded public CLI negative cases, plus four missing/empty selection
  cases, exit 2 before importing the runner, Torch or any search implementation.
  They cover FK/MCTS (including non-dry startup), retired/mixed owners, unknown
  algorithms and incompatible config. Protein and RNA beam also reject enabled
  Metropolis through their actual CLI configurations.
- The live CPU beam uses actual daemon-backed MCMC, SequenceEvaluator and
  sequence-residue-fraction Loss at seed 17, width 2, two proposals, evaluation
  budget 3 including root and generation limit 1. It scores root/children
  `0.1, 0.05, 0.05`, retains evaluation IDs `0, 1`, and stops with
  `generation_limit`, `budget_complete=true`. Standard cProfile records exactly
  one selected dispatch, one configured refinement and one `coordinator.drive`;
  ask/admit/tell each execute seven times. Ordered events and actual outputs are
  in `beam-live/profiling_cpu/001_run/{01_evaluations.jsonl,03_final_beam.json}`.
  The final-source-head run from the saved configuration additionally exercises
  CLI repeat planning/materialization with `--repeats 1 --seed 17`; the same
  counts, numeric results and actual selected sequences are retained in
  `final-head-evidence.json` and `beam-final-head/search_head/001_run/`.
- Re-executing the saved owner-free configuration in a fresh process with
  container cwd `/` reproduces its actual sequence/score/parent/generation and
  selected-member projection. Configs and provenance are retained in each run.
  This is fresh execution, not checkpoint migration or a hash-based comparison.
- Separate-process serial CLI observations use seed 17 and the same first
  proposal (A2:A→F, fraction 1→0.95). With T0=100, T(1)=104.71285480508993 and
  p=0.9995226176902013, draw 0.31388748900192964 accepts; T0=0.0001 gives
  p=7.994382871365138e-239 and rejects with the same draw. Full NumPy states
  verify exactly one uniform in both cases. With the switch off, it rejects
  without RNG consumption. A separate improving-score case (0.1→0.15) accepts
  without an acceptance draw. Exact argv, locals and complete states are in
  `rng-isolated-{hot,cold,off,better}.json`; the profiler only observes real CLI
  calls, without replacing components, return values or RNG.
- Repeat consumers materialize RNA starts without owner and keep separate
  protein/RNA output roots with seeds 17/18. Bivalent paper preview selects its
  existing copy-based input adapter. This is configuration evidence only; no
  protein/RNA predictor is claimed as exercised.

An initial small-environment run failed at MCMC daemon startup for missing Torch;
the original failure/unknown receipt is retained and was never resumed or
overwritten. The same validation case was executed in the existing complete CPU
image in a fresh namespace after confirming startup failure. A repeat-planning
probe without required out_dir failed as expected for that incomplete input;
the recorded successful CLI supplies out_dir. Neither is counted as a scientific
observation. The preliminary repeated-in-process RNG observation is retained but
is not used for matched-seed conclusions; the independent-process records above
are authoritative.

### Applicable Gate results

Each grouped ID below has the stated status, commands/entry point, input,
environment and evidence scope above; exact argv and absolute artifact paths are
in the evidence root's `COMMANDS.md` and JSON receipts.

| IDs | Status | Actual check and evidence |
| --- | --- | --- |
| A6 | PASS | Real CLI beam and serial Trials; ordered events, cProfile single-loop counts, configured acceptance and full RNG observations. |
| B1 | PASS | Before edits: branch/worktree inventory, Beads parent/leaf records, mental-model baseline and scoped source/preset/registry inventory. Existing three adapters reused. |
| B3 | PASS | No new control loop or budget owner; real call path dispatch → refinement → existing BranchingPolicy → drive, with source owner files unchanged. |
| B4, C6 | PASS | Real CLI unavailable/unknown/missing/legacy/conflict negatives before runner, Torch and selected implementation imports; all expected exit 2. |
| B5 | PASS | Runtime/preset migration, explicit legacy errors and owner-free saved-config replay. Acceptance-consumer and historical-finalization gaps are addressed in the review follow-up below. |
| D1, D2 | PASS | Existing canonical `astrolabe run`, preset/overlay print-config dry-runs, explicit enum/default/unavailable behavior, saved effective config. No second CLI. |
| D6 | PASS | `config.yaml`, `provenance.json` and public routing receipts save algorithm-only selection; fresh saved-config execution reproduces the actual sequence/score projection. |
| D7 | PASS | Fresh public CLI run from container cwd `/` using declared image/dependencies and absolute input/output paths; no source-directory cwd dependence. |
| E5, E8 | PASS | Claims confined to CPU control/config/acceptance; actual configs, seeds, runtime versions, inputs and provenance retained per run. No structural or performance inference. |
| F1, F2 | PASS | One search selector and dispatch owner, original single coordinator; branch/worktree retained active for integrator, no main/foreign-tree edit or push. |
| F3, F4 | PASS | Scoped diff/status and `git diff --check`; examples, implementation ledger, owner docs and acceptance-command fixtures updated; artifacts/vendor excluded. |
| F5, F6, G1, G2 | PASS | Runtime entries executed and runtime owner sites audited; acceptance fixtures and historical finalization are covered by the review follow-up below. Unsupported FK/MCTS remain rejected. Beads remain open for integrator. |
| G3, G5 | PASS | Missing-Torch daemon startup diagnosed; original failed/unknown attempt preserved, no replay/resume; complete CPU environment and distinct run identity used for the technical rerun. |
| G6 | PASS | Implemented behavior, commands, failures, supported/unavailable algorithms and evidence boundaries recorded here and in delivery. |
| A1–A5, B2, C1–C5, C7, D3–D5, E1–E4, E6–E7, E9, G4 | N/A | No evaluator/mutator/scoring contract, component backend, residency/cache/performance, device/seed algorithm, completion/install, scientific benchmark, structural delivery, production recovery, GPU/cluster or delegation change. Existing native/GPU/checkpoint qualifications are not re-established. |

Changed files: `astrolabe/{configuration,task_startup,startup_validation,paper,protein_beam,rna_beam}.py`,
`astrolabe/design/{repeats,configured_refinement}.py`,
`config/{beam_refinement,binder_interface_beam}.yaml`,
`config/paper/{bivalent_rna,rna_oligomer_4,rna_oligomer_5}.yaml`,
`scripts/validation/{unified_gpu_acceptance,rna_archived_gpu_acceptance}.py`,
`docs/{developer_guide,beam_refinement,repository_mental_model,architecture_convergence}.md`,
and `docs/development/{06_unified_framework_implementation,07_repository_control_audit,11_engineering_acceptance_rules,module_roadmap}.md`.
FK/MCTS implementation and old-journal migration remain unavailable; native
protein/RNA model, GPU/cluster, numerical-equivalence and performance qualification
are outside this CPU acceptance. Those require their actual backends/resources;
this branch does not substitute sequence-only execution for such evidence.

### Independent-review fixes: historical finalization and acceptance consumers

Follow-up on `cf9b879`, same active branch/worktree and task scope. No push,
main integration, Beads closure, vendor change or subagent. Runtime ownership
remains with `configuration.py` and the existing coordinator. The changed
runtime surface is only finalization's interpretation of recorded settings:
`configured_refinement._search_settings` retains new-run selection validation
and delegates field validation to `_search_setting_values`;
`refinement_finalization._historical_search_settings` alone interprets retired
`branching`/`native_refinement` or `archived_refinement` selectors. It removes
the owner only from a field-validation view, without changing source config,
scientific identity, journal or provenance. Derivative routing uses the original
selector, replacing the incorrect hardcoded native owner. This adds neither an
execution compatibility route nor a journal/codec migration.

Existing acceptance consumers now use `SearchAlgorithm`, explicit selection and
the fixed dispatch API. Related valid/invalid task inputs select the current
beam variants so they reach their intended parameter validators. No test cases
were added or executed; only existing callers/assertions/fixtures were migrated.
The former missing-owner fixture is now an explicitly named retired-algorithm
negative. Removed registration/catalog APIs have no remaining consumers.

Evidence root: `/tmp/astrolabe-six/search/outputs/search-review-fixes/`.
`COMMANDS.md` contains exact commands, native image/overlay arguments, fixture
assembly and observer source, results and residual-owner classification.
`changed-files.txt` contains the complete commit path inventory. Environment:
f102 immediate CPU, existing a13 schema image Python 3.11.14, existing read-only
pytest 8.4.2 overlay, CUDA invisible; config previews also use the existing host
CPU environment. No environment was installed.

| IDs | Status | Executed entry, input and result; evidence in the root above |
| --- | --- | --- |
| A6, B3 | PASS | Real CLI MCMC/SequenceEvaluator beam, seed 17, width 2, two proposals, three evaluations, scores 0.1/0.05/0.05, selected IDs 0/1, generation-limit stop. cProfile: one dispatch, one configured refinement, one `coordinator.drive`; `beam-live-evidence.json`. Control/Decisions/Metropolis source remains unchanged. |
| B1, F1, F2 | PASS | Branch/worktree and Beads inventory reused the existing owners; branch stays active, no main integration or Beads closure. |
| B5, G2 | PASS | Removed-API scan has no matches; `residual-owner-scan.txt` and `COMMANDS.md` classify all retained owner sites. Runtime dispatch and all active acceptance selections use current algorithms. |
| B4, C6, D1, D2 | PASS | Five preset print-config dry-runs exit 0. Three retired owners, unavailable FK/MCTS and beam+Metropolis each exit 2. Migrated valid execution fixture exits 0; invalid width reaches `protein_beam.width` and exits 2. `preset-*`, `legacy-*`, `unavailable-*`, `fixture-*` logs. |
| D6, D7 | PASS | Existing synthetic receipt fixture, assembled without test functions, passes full CLI finalization dry-run from cwd `/` with the source mounted read-only: three evaluations, IDs 1/2, failed source retained, no destination/new inference/new Score. `representative-native-dry-run.log`. CLI return observation preserves native and archived owner/routing values; `observed-{native,archived}.log`. |
| F3, F4 | PASS | Scoped diff, `git diff --check`, unchanged dispatch/coordinator/BranchingPolicy/Decisions/vendor paths, migrated manifests and current documentation. Generated evidence excluded from commit. |
| F5, G1, G3 | PASS | Original CLI failure reproduced (`historical-before.log`). Fixed schema-matched CLI dry-run and live CPU beam pass. Primary two modules collect 45 items; all 12 affected modules collect 642 items, exit 0; `collection-{primary,all-migrated}.log`. Collection does not execute or qualify migrated assertions. |
| E5, E8, F6, G6 | PASS | Actual source/config/seed/output and all limitations recorded. No GPU, backend, performance, structural or FK/MCTS implementation claim. |
| A1–A5, B2, C1–C5, C7, D3–D5, E1–E4, E6–E7, E9, G4–G5 | N/A | No component/scoring/constraint, residency/cache/performance, scientific benchmark/structure delivery, seed/device, install/completion, resume/retry, cluster or delegation change. |

Real-source boundary: the retained TNFa p10 `006_run` was also checked with its
project mounted read-only and its original Proton resolver values. The retired
selector now parses, but complete finalization still **FAILS** at an existing
`BranchingState` field/codec mismatch (`historical-final-p10.log`); these codec
types were not changed relative to the base. Source evidence was not rewritten.
The separately constructed archived-owner config-only fixture deliberately has
incomplete provenance and exits 2 after successful interpretation, proving it
cannot be exported without evidence. Full archived journal export, RNA-specific
journals and incompatible old codecs remain unqualified. The 642 collected
tests were not run; neither the full CPU suite nor migrated assertion bodies
were behaviorally validated by pytest.

Retained old-owner sites: historical finalization and its frozen fixture; the
two immutable
`verification/evaluator_unification/izo29-raw-requery` YAML records; new-run
migration guards and explicit rejection fixtures/assertions; migration and
historical-boundary documentation. The old in-memory protein-recipe migration
test was retired with the test-suite compression. Only the historical
finalization boundary accepts an old selector at runtime. All new-run legacy
selectors still fail.


<a id="scientific-identity-hierarchy"></a>
## Scientific identity hierarchy (Astrolabe-8pm.2.1)

2026-12-04, branch `codex/arch-six-domain`, base `7aa2924`. The canonical graph
is protein/dna/rna/chemical → segment → concrete protomer → complex → system.
The [type graph and term-by-term mapping](repository_mental_model.md#分子身份层级与兼容边界)
define the retained config and wire boundary. Runtime Segment registration,
structure-derived sequence parsing, dispatched copy references, typed Candidate
edits, score-axis publication, Selector projection, shared proposal sites and
MPNN synchronization now agree on stable Segment names and scoped physical
copy references. `System.complexes` groups the sole stored placement topology;
publication preserves the original placement order. The v1 class tags translate
through one function shared by content identity and durable encoding.

The [bounded CPU replay and exact commands](../verification/domain_identity/acceptance.md)
record a public CLI dry-run, an actual sequence-evaluation trajectory with a
shared-site proposal and rejection, a proposal-only receipt, and typed
configuration → evaluator → score/axis → selection → Mutator → candidate-edit
consumption. The coordinate input is an explicitly constructed CA-only fixture;
the per-residue values are measured sequence alanine indicators, never fabricated
prediction confidence. The replay also rejects partial-copy edits, stale
Segment bindings, stale sequence-to-score bindings, unmapped axes and unsupported
SequenceEvaluator chemistry, and retains an optional-condition skip receipt.

Native prediction, all-family Mutator numerics, live generated-coordinate
publication, GPU/cluster behavior, feature/compile-cache reuse and arbitrary
cross-version recovery remain **unverified** by this CPU change. Those boundaries
remain with their existing component owners and require a real selected-backend
request with original assets and samples before broader qualification. Historical
aggregate template scores remain explicitly unmapped; this migration cannot
recover absent physical-copy or sample attribution. Beads stays open. This
worktree remains active for the operator's integration; no merge or push is
performed by this task.

Independent review of `8198d5b` found four regressions in these consumers; the
[review correction record](../verification/domain_identity/acceptance.md#independent-review-corrections)
supersedes the original unqualified axis-promotion result. Numeric-tree
persistence now stores and restores the explicit `SegmentRef` leaf without
changing existing v1 encodings. Canonical residue axes require matching actual
dispatch chains, kinds and sequences; native numerical fields also require
matching declared residue order. Unbound, stale or conflicting inputs retain
`legacy_position`. Physical ligand selection requires mappings only on selected
copies, while shared `chain`/`segment` identity still requires complete mappings
on the copies it expands to. Structural `ligand` and canonical `chemical` both
resolve to the chemical leaf. The accepted type graph and v1 design tags remain
unchanged. The retained replay covers same-length ADK/VDK, AB.L/AC.L, the existing
ligand coordinate reader and both PoreBlocker preparation branches. Public
durable MCMC uses the review's seed 37 and mutation budget 1; the record separates
full trajectory completion and recovery from CPU score-axis conversion controls.
After the previous agent handle was lost, an independent continuation inspected
the pending diff and retained evidence, kept the four owner fixes, and reran
the public durable trajectory, cold terminal recovery, bounded component replay
and proposal-only entry. All four commands exited 0; the full durable CSV
matched the retained `7aa2924` baseline, and terminal recovery preserved the
original execution/proposal receipts. R12 in the correction record gives the
new output paths and the audited sibling consumers.


<a id="scoped-score-migration"></a>
## Scoped score owner migration — score worktree

Implementation: `575cee82b0d86b703837f2caf588ba9f10b8470b`, followed by
archive-source attribution fix `aee7c2d987a464be7c3d8e9cb22c58ea535b4afa`;
historical R1/R2 executions are on `aee7c2d`. Independent review found four
consumer defects those runs did not exercise; their broad acceptance claims are
superseded by the review-fix receipt below. Based on
`7aa2924192a18a76989d3236ff8a58b5e37ae24a`, branch `codex/arch-six-scores`,
worktree `/tmp/astrolabe-six/scores`. This section qualifies the bounded CPU
paths below. It does not qualify native-model numerical equivalence, GPU work,
throughput, or complete checkpoint/crash recovery. Beads `Astrolabe-8pm.5.1`,
`Astrolabe-8pm.5.2`, and `Astrolabe-8pm.8.1` remain OPEN for the integrating owner.
No push, task close, subagent, unit test, hash check, or `vendor/protenix` edit
was performed.

### Owner and field migration

`evaluators/scores.py::Scores` now owns numerical storage. The former
`utils.StandardScores` class body/storage was deleted; module `__getattr__`
returns the same `Scores` type with a deprecation warning. Legacy constructors,
properties, pickle state and v2 wire fields translate/delegate; they are not a
second live container. Native `Metric`, `Axis`, `CoordinateLabel` and `SampleKey`
are reused from `evaluators/contract.py`, rather than introducing another native
metric type. `CoreEvaluation.scores` is this same owner.

| Former field | Canonical location / interpretation |
| --- | --- |
| `names` | Root assembly identity list; stable union when merging overlapping states |
| `plddt` | `overall.metrics` for scalar summaries, `per_residue.metrics` for per-site series; confidence reads explicit units |
| `ptm`, `iptm` | `overall.metrics`; real 0 is present |
| `pae`, `pde` | `overall.metrics` for scalar/summary components; `residue_pair.metrics` for two-site matrices; never label a summary vector as residue data |
| `chain_pair_scores` | `overall.chain_pair_metrics`; known units retained, physical chain labels absent in legacy views remain unknown |
| `per_proto_scores` | `per_residue.protomer_plddt`; unknown physical occurrence, assembly and sample remain unknown |
| `per_proto_score_terms` | `per_residue.protomer_metrics`; separate origins from the other protomer projection, preserving first-wins versus per-term last-wins merge behavior |
| `complex_paths`, `complex_poses` | `artifacts.structures`, `artifacts.poses`; never mixed into numerical metric dictionaries |
| Native samples / selected native key | `scope.native`, `artifacts.samples`, `artifacts.selected_predictions`; explicit producer/request/SampleKey and original coordinate artifact |
| `score_contributions` | `overall.contributions`; retain original contribution records and their existing scope/definition; that legacy protocol itself has no physical-unit field |
| `candidate_scores` | Root list of canonical `Scores`; selection policy unchanged |
| Hook reports, derived structures, invocation records, candidate groups | Existing root evidence records/helpers; no inferred sample alignment |
| `residue_order` | Existing explicit evidence extension; observations may use it only as declared and dimensionally valid; no length-based guess |

Canonical scopes contain typed units, axis and origin metadata. Residue, token,
atom and unmapped positions keep their actual names. Auxiliary native axes such
as RhoFold's distance bins remain alongside the two site axes. Missing values,
partial values and unsupported confidence remain distinguishable from numerical
zero. Scalar summaries and resolved pLDDT/PAE/PDE can coexist and remain explicitly
addressable by scope. Evaluation series are not automatically joined to native
samples, structures or request samples by index.

### Actual producers and consumers

| Family | Migration / evidence level |
| --- | --- |
| `evaluators/base.py`, `contract.py`, `evidence.py` | Producer/request/native sample publication into the one owner; direct dispatch attribution preserves already-declared metric origins; sample-loss coordinate rebinding republishes the same explicit keys |
| Sequence and generated-structure Evaluators | Actual CPU entry points executed. Neither supplies invented confidence placeholders. Generated structures publish artifacts separately |
| AF2 and Boltz | Direct scoped publication; Boltz preserves the existing legacy B-factor projection normalization at ingestion. Static source review/compilation only; no native inference executed |
| AF3, Protenix, Chai, ESMFold/2, RNA, RhoFold, Mol1, RF3, BioEmu, Rosetta, OpenDDE, dummy | Use the canonical class. Existing legacy field adapters translate at construction; no old storage class survives. Chai explicitly separates its native candidate-batch PAE/PDE into unbound matrix series. Native model runs remain unverified |
| `losses/confidence.py`, `design_screening.py`, `sample_confidence.py` | Unified confidence access; common missing confidence/chain confidence no longer becomes fabricated zero. Sample metrics come from canonical scopes and must reference the same original coordinates as the explicit sample evidence |
| Structural/interaction Loss families | Canonical `artifacts` / scope access; numerical formulas and registered objectives retained |
| `LossEngine`, default `score_snapshot`, invocation scalar publication, `DecisionScoreContext` | Canonical type at the real Loss/stage boundary; missing confidence is excluded from default snapshots or explicitly rejected by an objective |
| `stage_transition.py`, `structure_start.py` | Stage snapshots clone the contract and rebind only delivery coordinates. Reference coordinates no longer get placeholder pLDDT=1. Actual accept/reject gates and stage snapshot consumption executed below |
| `design/native_scores.py` | Existing v2 envelope accepts one versioned `scoped_score_contract` payload (`astrolabe.scores/scoped-v1`); typed arrays, units, axes, origins, selected native key and sample-coordinate bytes survive a fresh DataStore read. `preserve_paths=True` validates and retains original native paths as well as current delivery paths |
| `design/legacy.py` | `scores_to_evidence` projects scope observations and actual producers. `_samples_for` and shape-based synthetic residue axes were removed. Legacy `samples=` positional binding is rejected; native callers no longer pass it. Explicit `native_sample_bindings` is required for design Sample attribution; a missing native seed is not replaced with 0 |
| `posthoc/refold_samples.py` | The initial follow-up passed an unsupported request_id constructor argument and broke completed archives. The review fix uses existing bind_producer/backend/request provenance; the retained completed 9TP storage archive now reads successfully. R1/R2 alone never qualified this reader or native refold inference |
| Native prediction/refinement/portable score seams | Canonical imports/type checks and converter delegation. `copy.copy` clones scope containers while sharing underlying numerical arrays; the private-score path walker understands the new containers. No new proposal/search loop or budget owner |
| Mutator files | Imports, annotations/type checks/type-name diagnostics only. No mutation algorithm, ordering, budget or sampling change |
| `protein_beam.py` | Mechanical score-write repair: resolved PAE goes through `residue_pair.publish`; it cannot mutate a detached legacy property projection. No Beam policy or loss-formula change |

The v2 compatibility reader is one-way translation of representable legacy
fields, with no repeated pLDDT normalization and no fabricated provenance.
Unknown higher-rank flat tensors without declared axes fail explicitly. New
scoped extensions require the current reader. This is not a claim that every old
checkpoint or arbitrary Python extension can be migrated.

### Reproducible CPU acceptance on the implementation commit

Host: `f102.hn.org`. Parent interpreter:
`/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python` (Python 3.11.10),
NumPy 2.1.3, Biopython 1.78, OmegaConf 2.3.0. Both final commands ran from `/tmp`,
outside the repository, using only the declared checkout, bundled input and
environment. No shared package installation/environment change was made.

Declared environment for both commands:

```bash
export PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd /tmp
```

**R1 — actual coordinate Evaluator → canonical scopes → actual Loss/default
snapshot/stage gates → durable restore → actual Loss, exit 0:**

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python \
  /tmp/astrolabe-six/scores/scripts/validation/scoped_scores_cpu.py \
  --output /tmp/astrolabe-six/scores/.score-acceptance/final-aee7c2d/scoped
```

Input is the committed `examples/input/9TP_cid.cif`: protein A85, protein B87,
CCD 9TP on C. Request seed list is `[17]`; `GeneratedStructureEvaluator` reports
its actual native key `initial`, seed **None**, rather than pretending that an
input RNG seed describes a new inference sample. Metrics published in this run
are actual CA-coordinate measurements, with explicit physical labels and
Angstrom units: overall CA-distance mean, 172 per-residue nearest-partner CA
distances and a 172×172 CA-distance matrix. Distance is not called PAE/PDE.

Observed results from `scoped/receipt.json`:

- `bfactor_mean = 83.85216735253756` on the supplied coordinates, exactly the same
  after the stage snapshot and fresh-DataStore restore. This is a B-factor readout,
  not a reinterpretation as prediction pLDDT.
- Stage expression `stored_bfactor > 80` accepts; `> 90` rejects.
- Two public `compute_loss` calls on unchanged explicit input yield 1 hit / 1 miss
  and the same returned value. The separate **literal contract input** ptm=0
  returns 0; changing only that value to 1 recomputes 1 (2 misses total), and the
  repeated call hits once. These literal inputs are not model predictions.
- Missing ipTM raises `missing confidence in overall`; residue-pair pTM raises
  `ptm belongs in overall, not residue_pair`; declared unsupported PAE stays
  `unsupported`. Actual source confidence is missing, not a generated zero.
- Cold restore retains all measured arrays, physical axes, native key/unknown
  seed, native artifact content, selection, and requested original paths.
- Scope observations project into 5 design Measurements, without fabricating a
  design Sample from the request's sample list or the unknown native seed.

Earlier bounded runs on `575cee8` are retained separately in
`.score-acceptance/final-575cee8/`; they are not substituted for the final-head
results above.

Final artifacts/logs are under
`/tmp/astrolabe-six/scores/.score-acceptance/final-aee7c2d/`:
`commands.json`, `scoped.log`, `scoped/receipt.json`, `scoped/store/`,
`scoped/restored/`, `scoped/stage/`. These local runtime artifacts are ignored by
Git; the reproducible program and bundled input are tracked.

**R2 — public CLI SequenceEvaluator → same owner → actual registered Loss →
ordinary initial decision/export, exit 0:**

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m astrolabe.cli run \
  -t profiling_cpu_example --seed 17 \
  --overrides 'task_name=score_contract_eval_only out_dir=/tmp/astrolabe-six/scores/.score-acceptance/final-aee7c2d/sequence steps=0 profiling.enabled=false raw_model_results_dir=/tmp/astrolabe-six/scores/.score-acceptance/final-aee7c2d/sequence-raw'
```

`steps=0` deliberately verifies evaluation/decision, not Mutator/Search behavior.
Saved sequence is `ACDEFGHIKLMNPQRSTVWY`, A/G fraction is `0.1`; `scores.csv` has
one accepted initial row, `weighted_score=0.1`, `A.fraction=0.1`, length 20, stage
`default`, with no fabricated confidence columns. Evidence is `sequence.log` and
`sequence/score_contract_eval_only/001_run/{scores.csv,config.yaml,provenance.json}`.

**Hygiene/static checks:** all 81 changed Python files compiled using the declared
Python, and the archive-attribution follow-up was recompiled; `git diff --check` and staged `git diff --cached --check` passed. No test
runner, pytest wrapper or hash comparison command was used. These checks do not
establish native-model scientific equivalence.

### Preserved failures and qualification limits

- Preflight exposed incompatible default Python 3.9 / a bare Python 3.11 without
  NumPy. The registered alphafold3 environment above was selected explicitly.
  An exploratory `DataStore(codecs=...)` call was invalid for the existing API;
  actual validation uses the owning `DataStore(root)` API, without a new shim.
- The first direct CLI attempt stopped before the pipeline because the selected
  parent environment lacked `jsonschema`. Its existing, declared startup-deps
  directory was supplied via PYTHONPATH; no package was installed.
- A preliminary `profiling_cpu_example` **three-step** run completed initial
  evaluation and actual fraction scoring (`0.1`), then exited 1 on the first
  mutation: the configured native child failed startup with
  `ModuleNotFoundError: No module named 'torch'`. This is not a passing
  three-step run. Original attempt
  `015e7f0a823de522a3063e87629b2cee2fc3f78fe77484634de00809e5f2e97e` remains
  `OutcomeUnknown` in its existing owner; it was not resubmitted or relabeled.
  Original records remain under `.score-acceptance/sequence/profiling_cpu/001_run/`,
  `/tmp/gh_profiling_cpu_001_run_4`, and
  `/tmp/astrolabe-model-daemon-x5gjqvqv/owner.jsonl`. The independent R2 evaluation-only
  run is not a resume or replacement of that mutation. Native child environment
  repair belongs to the Mutator/runtime owner and was not attempted here.
- Native model, GPU and interrupted distributed/long-running recovery runs were
  not performed. Historical code/model behaviors are not inferred from this CPU
  acceptance or static adapter migration.

### Applicable Gate status

All PASS entries below are restricted to the actual bounded paths/inputs and
committed implementation above; BLOCKED entries do not imply that unperformed
checks passed. The initial CPU checks omitted the review counterexamples and did
not establish correct confidence replacement, canonical crop axes, unit agreement
or completed archive reading. Use the review-fix receipt below for those behaviors.

| Gate | Status | Command/evidence and boundary |
| --- | --- | --- |
| A2 | PASS | R1 canonical output/scopes/axes/artifact cold-read and actual Loss/stage consumers; explicit zero/missing/wrong-scope observations |
| A5 | BLOCKED | R1 storage granularity and actual Loss request hit/miss/value invalidation pass. Existing cache is still whole-evaluation/all-active-losses; selective only-affected-consumer caching is not implemented or claimed by this storage change. Loss/cache owner integration remains pending |
| B1 | PASS | Pre-edit branch/worktree/task/registry and old consumer inventory; reuse existing Core Metric, Loss registry, native score codec and stage owners; no new backend/task/search path |
| B5 | PASS | Old owner deleted; old import/fields/pickle/wire delegate or translate; real consumers use Scores. Remaining semantic/compatibility callers listed below |
| C7 | BLOCKED | R1 durable fresh-store restore and preserve-path behavior pass; full native crash/resume/re-inference fencing qualification was not executed. No claim that CPU serialization proves full recovery |
| D6 | PASS | R1 receipt/commands include commit, declared configuration/input/seed distinction, dependencies, host, paths and observed values; R2 saved config/provenance/CSV consumed |
| D7 | PASS | Both final commands executed in `/tmp` with explicit PYTHONPATH/interpreter and bundled input; no hidden developer intermediate or package installation |
| E3 | PASS | Real coordinate readout, literal API inputs, sequence CLI and failed mutation run are separate contexts; no cross-batch/sample-index join or denominator substitution |
| F1 | PASS | One Scores owner plus immutable native/evidence records; fixed source/task identity and no other task owner modified |
| F2 | PASS | Score branch active with implementation commit; other five worktrees retained under their own owners, no merge/push/cleanup/Beads close |
| F3 | PASS | Purpose-grouped implementation commit; exact file list below; ignored local runtime output; no tests/vendor modifications; clean diff checks |
| F4 | BLOCKED | Current docs/API/CLI/links are synchronized; unit-test assumptions that introspect old flat dataclass fields remain for the test/integration owner. User explicitly prohibited writing/running unit tests in this task |
| F5 | PASS | Actual R1/R2 entry execution plus values, axes/artifact round-trip and true stage accept/reject, beyond exit-code checks; failure evidence retained |
| F6 | PASS | Field/consumer migration table, retired owner evidence and pending owner/criteria table below; Beads stay OPEN rather than asserting blanket native coverage |
| G1 | PASS | Actual public CLI and Evaluator/Loss/stage execution on implementation commit; no plan-only deliverable |
| G2 | PASS | Family-wide type/import audit, all structural Loss accesses, default/stage consumers, Chai native batch, RhoFold auxiliary axes, clone/copy/path-walk and per-field origin merge reviewed; no unsupported native equivalence claim |
| G3 | BLOCKED | Parent preflight issues resolved by explicit environment; original child-Torch startup failure retained and diagnosed, not fixed by unrelated Mutator/runtime edits. R1/R2 score paths pass |
| G5 | PASS | Original unknown mutation attempt preserved, not retried; R2 is explicitly a separate evaluate-only task with no mutation |
| G6 | PASS | Exact commands/results/source/input/env/artifact scope and unverified boundaries recorded here; no claim that every Gate or native backend passed |

A1/A3/A4/A6, B2–B4, C1–C6, D1–D5, E1/E2/E4–E9 and G4 are N/A to this
bounded storage/consumer migration: no new model/backend, scientific comparison,
public command, concurrency/device mode, resource submission, subagent or design
review collection was introduced. Existing input coordinates are validation
inputs/copies, not newly delivered scientific designs; this is not an ad-hoc
replacement for a `structset` catalog.

### Pending consumers, owners and acceptance criteria

| Status / owner | Remaining item | Completion criterion / dependency |
| --- | --- | --- |
| pending · Loss/cache integration owner | Whole-evaluation cache remains coarse | Explicit dependency graph and two-request evidence that unrelated consumers remain reusable; do not infer it from this schema migration |
| pending · backend owners + integrating owner | AF2/Boltz direct scoped producers and other translated producers lack native-model/GPU evidence | Actual fixed-input/weight/precision/seed runs through each selected backend and relevant real Loss; preserve source sample/axes/units and compare under declared conditions |
| pending · native runtime/recovery owner | Full durable crash/resume/old checkpoint coverage | Formal owner recovery with issued-unknown and completed-Raw boundaries, no added inference, original attempt linkage; CPU cold restore is only a sub-check |
| pending · Mutator/runtime owner | Preliminary child lacks Torch | Repair the selected child environment via its owning deployment path; reconcile the original unknown attempt before any authorized retry |
| pending · test/integration owner | `tests/test_evidence_boundaries.py` and related old StandardScores flat-field assumptions | Update to canonical fields/delegation assertions in a separately authorized testing task; no tests were edited/run here |
| pending · Score/backend consumers | `binder_ptm`, `binder_iptm`, `chain_pair_iptm`, HalluDesign/ligand summary losses retain legacy chain-order conventions; `ipsae`/`pae_min` can read historical AF3 sidecars | Require verified per-source labels/request/artifact mapping for stricter native-only semantics; current metadata honestly keeps absent labels unknown. No native sample correspondence was invented to bypass this gap |
| compatibility retained · integrating owner | Model adapters still using legacy kwargs; `rna_beam.py`, `explicit_core.py`, posthoc/refold and structure-processor consumers still reading field projections; Mutator field accesses beyond mechanical type migration | Move each caller to scopes/artifacts in its own owning task, verify the native method, then retire the external property/kwargs alias only after consumer/saved-run inventory. They already share the same numerical owner |
| explicit boundary · design Sample bridge owner | Native seed None cannot be guessed into design `Sample(seed: int)` | Supply actual qualified mapping via `native_sample_bindings` or extend the owning identity contract; until then keep design Subject.sample absent and preserve native identity in canonical records/axis metadata |
| explicit boundary · contribution source owners | Legacy ScoreContribution has no physical-unit slot | Preserve original objects/definition; producer must supply qualified units before claiming physical-unit normalization of those legacy quantities |

Potential integration overlaps are the Mutator type/import-only edits,
`design/{native_core_prediction,native_prediction,native_flow,portable_native_flow,
refinement_worker,native_refinement_runtime,portable_native_state}.py` score seams,
`protein_beam.py`'s required score-write adaptation, shared docs and the updated
canonical-score instruction in `AGENTS.md`. No independent Mutator/Search
functionality was added.

Read-only final six-worktree inventory (other owners may advance independently):

| Active branch / worktree suffix | Observed commit | Decision |
| --- | --- | --- |
| `codex/arch-six-domain` · `domain` | `8198d5b` | retain; no writes |
| `codex/arch-six-initializer` · `initializer` | `7aa2924` | retain; no writes |
| `codex/arch-six-mutator` · `mutator` | `c56338f` | retain; type-import overlap only in this score branch |
| `codex/arch-six-scores` · `scores` | `aee7c2d` implementation, plus this documentation receipt | retain for integration; no push |
| `codex/arch-six-search` · `search` | `cf9b879` | retain; no writes |
| `codex/arch-six-selector` · `selector` | `e518aca` | retain; no writes |

The exact 85-file main implementation inventory from
`git show --format= --name-only 575cee8` is retained below. Follow-up `aee7c2d`
only adjusts the already-listed `astrolabe/posthoc/refold_samples.py`. The later documentation
receipt commit only updates this ledger, the canonical-score instruction in
AGENTS, and the explicit legacy tensor compatibility note.

```text
.gitignore
astrolabe/decision_context.py
astrolabe/decision_maker.py
astrolabe/design/configured_frozen_af3.py
astrolabe/design/configured_refinement.py
astrolabe/design/legacy.py
astrolabe/design/native_core_prediction.py
astrolabe/design/native_flow.py
astrolabe/design/native_mutation.py
astrolabe/design/native_prediction.py
astrolabe/design/native_refinement.py
astrolabe/design/native_refinement_runtime.py
astrolabe/design/native_scores.py
astrolabe/design/native_support.py
astrolabe/design/portable_native_flow.py
astrolabe/design/portable_native_state.py
astrolabe/design/refinement_worker.py
astrolabe/evaluation_metric_reference.py
astrolabe/evaluators/alphafold2.py
astrolabe/evaluators/alphafold3.py
astrolabe/evaluators/base.py
astrolabe/evaluators/bioemu2.py
astrolabe/evaluators/boltz.py
astrolabe/evaluators/chai1.py
astrolabe/evaluators/contract.py
astrolabe/evaluators/dummy.py
astrolabe/evaluators/esmfold.py
astrolabe/evaluators/esmfold2.py
astrolabe/evaluators/evidence.py
astrolabe/evaluators/generated_structure.py
astrolabe/evaluators/mol1.py
astrolabe/evaluators/opendde.py
astrolabe/evaluators/protenix.py
astrolabe/evaluators/rf3.py
astrolabe/evaluators/rhofold.py
astrolabe/evaluators/rna.py
astrolabe/evaluators/rosetta_crystal.py
astrolabe/evaluators/score_snapshot.py
astrolabe/evaluators/scores.py
astrolabe/evaluators/sequence.py
astrolabe/evaluators/utils.py
astrolabe/losses/base.py
astrolabe/losses/binding_site.py
astrolabe/losses/channel_hole.py
astrolabe/losses/confidence.py
astrolabe/losses/cyclic.py
astrolabe/losses/cyclic_closure.py
astrolabe/losses/design_screening.py
astrolabe/losses/interaction.py
astrolabe/losses/interface_holes.py
astrolabe/losses/interface_motif.py
astrolabe/losses/peptide_plug.py
astrolabe/losses/ph_binding_endpoint.py
astrolabe/losses/ph_core.py
astrolabe/losses/ph_sensitive.py
astrolabe/losses/repeat_symmetry.py
astrolabe/losses/rfd4_feedback.py
astrolabe/losses/rfd4_native.py
astrolabe/losses/sample_confidence.py
astrolabe/losses/structure.py
astrolabe/mutators/carbondesign.py
astrolabe/mutators/dplm.py
astrolabe/mutators/esm2.py
astrolabe/mutators/esm3.py
astrolabe/mutators/esm_if1.py
astrolabe/mutators/ligandmpnn.py
astrolabe/mutators/motif_breaker.py
astrolabe/mutators/na_mpnn.py
astrolabe/mutators/proposal_batch.py
astrolabe/mutators/proton_pottsmpnn.py
astrolabe/mutators/random_substitution.py
astrolabe/mutators/structure_inputs.py
astrolabe/mutators/x_mix.py
astrolabe/posthoc/hipae.py
astrolabe/posthoc/refold_samples.py
astrolabe/protein_beam.py
astrolabe/stage_transition.py
astrolabe/structure_processors/haddock3.py
astrolabe/structure_processors/hotspot_reference.py
astrolabe/structure_start.py
docs/development/08_evaluator_score_execution.md
docs/development/loss.md
docs/repository_mental_model.md
run.py
scripts/validation/scoped_scores_cpu.py
```

<a id="scoped-score-review-fixes"></a>
### Independent-review fixes — 2026-12-04

**Second-review correction:** the R3–R5 commands below exercised their recorded
inputs, but did not qualify scalar-plus-protomer hotspot precedence, a current
scalar-plus-sidecar PAE publication, or retained protomer units after merge.
All three failed at `a399a6a`. The former broad A2/F6/G2/G3/G6 PASS claims are
withdrawn below; current evidence is [R6–R8](#scoped-score-second-review-fixes).

Source parent: `9ea0eca` (initial implementation `575cee8`, archive follow-up
`aee7c2d`), same `codex/arch-six-scores` worktree. The former archive-constructor
claim and blanket confidence acceptance were false: the exact review inputs
below failed on that head. This receipt supersedes those claims. No Beads task
was closed; no other branch, vendor, remote or production entry was changed.

The existing owners now implement these rules:

- `Scores.merge` replaces every earlier scope for each newly published
  `(assembly, metric)`, including explicit unavailable publications; other
  metrics/assemblies and explicitly keyed native observations remain separate.
  Same-publication scalar and detailed views may coexist. Effective axes are
  frozen before legacy evidence metadata is merged. Legacy property replacement
  clears the previous axis/unit/origin rather than reusing it.
- Selector confidence reads the axes on each canonical observation, and selects
  matrix rows and columns independently. Missing, ambiguous and incomplete
  labels fail rather than being replaced by an old `residue_order`.
- `confidence_scale` owns declared unit conversion for evaluation/native Loss,
  scalar publication and default reports, including named protomer and chain
  pLDDT. Raw percent values/units remain in observations and durable storage.
  Already-normalized fraction inputs are unchanged.
- The refold reader uses existing `bind_producer(backend, request_id)`; it adds
  no competing request field to the canonical schema.
- The sibling audit covers pLDDT/PAE/PDE scope replacement, pTM/ipTM scalar
  consumers, named protomer/chain reports, native crops, legacy property writes,
  clone/filter/durable restore, hotspot pLDDT and derived PAE. Labelled PAE is
  projected independently along both axes into physical structure order before
  `pae_min`/ipSAE/interface consumers use it. A new scalar/unsupported PAE does
  not revive an older sidecar. Historical unlabelled chain/protomer conventions
  remain explicitly legacy; no physical or sample identity is inferred.

Evidence directory: `/tmp/astrolabe-six/scores/.score-acceptance/review-fixes/`.
`before.log` retains the original failures; `after.log` contains the same exact
counterexamples after correction. These are literal API inputs, not predictions:

| Input / consumer | Before | Corrected result |
| --- | --- | --- |
| Array `[0.9,0.9]` then scalar `0.1`, pLDDT / PAE / PDE | 0.9 | 0.1; reversed merge order gives 0.9 |
| pLDDT axis `(A2,A1)`, values `(0.9,0.1)`, select A1 | no legacy mapping: error; conflicting legacy mapping: 0.9 | both 0.1; hotspot also 0.1 |
| PAE/PDE `[[1,2],[3,4]]`, rows `(A1,A2)`, columns `(A2,A1)`, select A1×A1 | 1 | 2 |
| 80 percent pLDDT in Loss / report / invocation scalar / expression | 0.8 / 80 / 80 / 80 | all 0.8; fraction 0.8 stays 0.8 |
| Native literal crops: pLDDT percent / PAE / distinct PDE values | not qualified | 0.1 / 2 / 12; original axes retained |
| Completed retained 9TP archive | TypeError wrapped as incomplete archive | successful read; original producer/request/key/coordinate bytes retained |

**R3 — real generated-structure path plus exact counterexamples, exit 0.**
Run from `/tmp` on f102, using the already registered CPU SIF, no GPU or install:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind /tmp:/tmp --bind /xcf26:/xcf26 \
  --env PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  /tmp/astrolabe-six/scores/scripts/validation/scoped_scores_cpu.py \
  --output /tmp/astrolabe-six/scores/.score-acceptance/review-fixes/final-scoped-v2 \
  --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
```

The receipt records NumPy 1.26.4, Biopython 1.86, OmegaConf 2.3.0. Original
9TP input A85/B87/CCD C and request `[17]` are unchanged. Actual B-factor mean
is `83.85216735253756` before/after stage and fresh-store restore; >80 accepts
and >90 rejects. The measured 172-site and 172×172 arrays, axes, zero/missing
distinction and original sample identity survive. Literal merge counterexamples
also pass cold restore → clone → filter, and native identity/axes survive
evaluation-view replacement. A literal 172×172 PAE column reversal on the real
coordinates is restored by labels; `pae_min(A,B)` returns its expected 85.
`final-scoped-v2/receipt.json` and `final-scoped-v2.log` retain all values and paths.

**R4 — retained real sequence CLI, exit 0.** From `/tmp`, using the original
Python 3.11.10 / NumPy 2.1.3 / Biopython 1.78 environment and the same declared
PYTHONPATH/OMP/OPENBLAS variables as historical R2:

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m astrolabe.cli run \
  -t profiling_cpu_example --seed 17 \
  --overrides 'task_name=score_contract_eval_only out_dir=/tmp/astrolabe-six/scores/.score-acceptance/review-fixes/sequence-final steps=0 profiling.enabled=false raw_model_results_dir=/tmp/astrolabe-six/scores/.score-acceptance/review-fixes/sequence-final-raw'
```

`sequence-final.log` and `sequence-final/score_contract_eval_only/001_run/` retain saved
config, provenance and CSV: one accepted initial row, the same 20-residue
sequence, `A.fraction=weighted_score=0.1`, and no invented confidence columns.

**R5 — baseline and candidate read of the same retained archive, both exit 0.**
`bash .../review-fixes/baseline-command.sh` uses the unchanged local main
`7aa2924`; `bash .../review-fixes/review-counterexamples.sh` uses this worktree.
`baseline.log`/`after.log` retain results. Backend af3, step 0, assembly ABC,
request `independent-refold-storage-repro`, native `initial/seed=None` and original
coordinate bytes agree. This storage-only archive has **no confidence metrics**:
its values/axes are empty in both reads, not evidence of native AF3 confidence
or a new refold. Literal canonical and native metrics above separately exercise
nonempty values/axes. Baseline last-publication pLDDT is also 0.1.

Preserved intermediate failures: the first extended run exposed an eagerly
declared legacy fraction unit; corrected so empty legacy mappings do not claim
a unit. The acceptance invocation then needed the existing Input's required
`rng_seeds`. The minimal parent environment lacks Torch/gemmi for geometry;
the richer sibling path therefore uses the registered SIF above. No package was
installed, no failed attempt was counted as another sample, and old logs remain.

| Gate | Status | Evidence / remaining boundary |
| --- | --- | --- |
| A2 | FAIL | R3/R5 covered the listed inputs only; second review reproduced three consumer regressions at a399a6a. Superseded by R6 below |
| A5 | BLOCKED | R3: replacement, value reuse and cold restore pass; selective per-consumer dependency cache remains unimplemented by its owner |
| B1 | PASS | Pre-edit branch/worktree/Beads/owner inventory; existing scopes, provenance, readers, Loss and CLI reused |
| B5 | PASS | Compatibility writes delegate to the same scopes; replacement clears stale metadata; original native/legacy boundaries remain documented |
| C7 | BLOCKED | R5 completed-slot read and R3 durable restore pass; native interrupted/unknown-request recovery was not executed |
| D6 | PASS | R3/R4 receipts, saved config/provenance/CSV, original archive request and retained commands/logs |
| D7 | PASS | R3/R4/R5 run outside repository in /tmp using explicit existing environments; no install or manual metric fallback |
| E3 | PASS | Real coordinate readouts, generated archive, literal metrics and sequence CLI remain separate contexts |
| E5 | PASS | Correction table names exact inputs/consumers/baseline; no inference, speed or scientific superiority claim |
| F1 | PASS | One Scores owner, one conversion helper, existing request provenance and CLI merge delegation |
| F2 | PASS | Same active score branch/worktree; other worktrees/main retained, no integration/push/cleanup |
| F3 | PASS | git diff --check and staged diff check; only owned source/validation/docs staged, no runtime/vendor/test artifacts |
| F4 | BLOCKED | Current affected docs/API/commands updated; pre-existing flat-dataclass test assumptions remain for integration owner, unit-test edits/runs prohibited |
| F5 | PASS | R3–R5 exercise real entry behavior, literal negative/zero cases and cold consumers, not file existence or hashes |
| F6 | FAIL | The prior sibling audit missed the three second-review cases; the class-wide closure claim is withdrawn. Superseded by R6 below |
| G1 | PASS | Implemented changes plus real CLI/generated-structure execution |
| G2 | FAIL | Earlier hotspot/PAE/unit checks did not exercise co-publication and retained projections. Superseded by the explicit R6 audit below |
| G3 | FAIL | Original exact cases passed, but consumer precedence and retained-unit root causes remained at a399a6a. Superseded by R6 below |
| G5 | PASS | Read existing completed slot; no re-dispatch, retry of unknown work or mutation-attempt changes |
| G6 | FAIL | R3–R5 logs remain valid; blanket consumer acceptance and audit coverage overstated their evidence. Superseded by R6–R8 below |

A1/A3/A4/A6, B2–B4, C1–C6, D1–D5, E1/E2/E4/E6–E9 and G4 are N/A:
no new backend/CLI/config/device/scheduling, scientific comparison or delivered
design collection. Native model/GPU/cluster behavior, numerical equivalence of
new model inference, performance, full crash recovery and the inherited unit
suite remain unverified. No unit tests or hash checks were written or run.

<a id="scoped-score-second-review-fixes"></a>
### Second independent-review fixes — 2026-12-04

Source parent: `a399a6a5db008f6ace0ae3bad52fdefcea6fa24d`, same active
`codex/arch-six-scores` branch in `/tmp/astrolabe-six/scores`. This receipt
supersedes the broad R3–R5 PASS claims identified above. R1–R5 remain evidence
for their exact historical inputs only. The following are engineering
counterexamples with declared literal confidence values; the 9TP coordinates
are real, but the constant PAE matrix is not a new model prediction.

The owning surfaces are `Scores.merge`, compatibility field replacement,
`target_hotspot_plddt`, the shared derived-PAE resolver, and the existing
snapshot codec. Branch/worktree and Beads inventory retained the existing
owners (`Astrolabe-8pm.5.1`, `Astrolabe-8pm.5.2`, `Astrolabe-8pm.8.1`
remain OPEN). No new backend, registry, task, search loop or CLI was added.

| Exact counterexample | Observed at a399a6a | Corrected public consumer result |
| --- | --- | --- |
| `plddt={'A':[0.5]}, per_proto_scores={'A':[[0.9,0.1]]}`, hotspot A:2 | scalar-summary rejection | 0.1; same result with an unlabelled assembly vector present |
| One unlabelled `[0.9,0.1]` array, one chain, hotspot A:2 | verified-axis rejection | 0.1, including an overall summary-component array; no canonical labels added |
| 9TP A85/B87/CCD C, PAE scalar 2.0 plus matching full 172×172 sidecar | zero matrices | one matrix; `pae_min(A,B)=2.0` Å, ipSAE 0.7382241251517785, interface PAE 2.0 Å |
| Percent array/protomer/named protomer `[80,80]`, then fraction scalar 0.1 | overall 0.1 but protomer report 80.0, raw 80 with fraction unit | overall 0.1; retained raw projections and report means 0.8 with fraction unit; original percent source remains 80/percent |

Fresh publications have a `ScoreOrigin.publication_id` and independent
`artifacts.origins`. These identify one publication container, not a request,
sample or residue axis. Merge freezes metric, protomer and structure origins
before combining other metadata; clone/filter and the existing scoped snapshot
carry them. Old scoped payloads without these optional fields still restore,
but missing structure/publication provenance stays unknown. Known request and
producer identity can establish compatibility; explicit conflicting requests
always fail. A new scalar never gives the retained old structure a new origin.

Retained protomer pLDDT and named pLDDT are converted from each source's actual
declared unit to the merged scope's unit. Legacy pLDDT replacement uses the same
conversion helper. This preserves old source arrays and the existing first
protomer/last named-metric merge policy; it does not choose a different sample.

The hotspot audit covered summary/vector plus protomer data, clone/filter,
chain:B versus protomer:A over repeated A copies, multiple unlabelled series,
multiple physical chains, multiple bound native samples, stale retained
projections and explicit conflicting requests. Protomer observations must
cover all selected copies. Assembly-level residue observations still require
their verified canonical axis; the sole single-chain legacy vector retains
its position convention without gaining labels or native sample identity.

The PAE audit covered `pae_min`, ipSAE, interface PAE and their shared resolver.
A current direct matrix takes precedence over a sidecar. The sidecar path must
bind the published structure; exported and native structure bytes must agree,
the token matrix must be full and finite, and aggregated labels must cover the
physical polymer residues. The aggregation's returned labels, including its
lexical ordering, are projected into structure order. Stale structure after a
new PAE scalar, different request, unknown publication or structure origin,
incomplete matrix, wrong residue labels and exported/native mismatch all reject.
An unrelated assembly merge, clone/filter, and a cold read preserving the
original paths continue to consume the current sidecar.

**R6 — CPU SIF generated-structure and public Loss/Score counterexamples, exit 0.**
Executed on f102 from `/tmp` with the existing Python 3.11.14, NumPy 1.26.4,
Biopython 1.86 and OmegaConf 2.3.0; no queue, GPU or package installation:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind /tmp:/tmp --bind /xcf26:/xcf26 \
  --env PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  /tmp/astrolabe-six/scores/scripts/validation/scoped_scores_cpu.py \
  --output /tmp/astrolabe-six/scores/.score-acceptance/second-review/scoped-final-v3 \
  --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
```

The existing `GeneratedStructureEvaluator.evaluate_core` path still measures
the original 9TP coordinates: B-factor mean 83.85216735253756, >80 accepted,
>90 rejected, and the same value after stage snapshot and fresh-store restore.
The 172-site/172×172 measured distances and original request/sample bindings
survive. The retained completed 9TP archive is read with its original af3
request; it contains no native confidence values and is not counted as a new
prediction. R3's exact axis/unit/merge/replacement/native-crop counterexamples
also run in R6. Outputs are
`.score-acceptance/second-review/scoped-final-v3/receipt.json` and
`.score-acceptance/second-review/scoped-final-v3.log`; the nested
`review_counterexamples.second_review` records the new cases. The receipt's
commit is the source parent; this run includes this fix's working-tree diff.

**R7 — real public CPU sequence CLI, exit 0.** From `/tmp`, reuse the existing
Python 3.11.10 environment and the same declared PYTHONPATH/OMP/OPENBLAS values:

```bash
/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m astrolabe.cli run \
  -t profiling_cpu_example --seed 17 \
  --overrides 'task_name=score_contract_eval_only out_dir=/tmp/astrolabe-six/scores/.score-acceptance/second-review/sequence steps=0 profiling.enabled=false raw_model_results_dir=/tmp/astrolabe-six/scores/.score-acceptance/second-review/sequence-raw'
```

`sequence.log` and `sequence/score_contract_eval_only/001_run/scores.csv` under
the same evidence directory retain one accepted initial row, unchanged
20-residue sequence and `A.fraction=weighted_score=0.1`. Saved configuration
and provenance remain alongside the CSV. This is sequence scoring, not model
inference. The original failures are retained in `second-review/before.log`;
`scoped-01`, `scoped-02`, `scoped-final` and `scoped-final-v2` are intermediate engineering
replays, not extra scientific samples. The final replay also covers canonical
overall-only publication after percent protomer data; its report mean is 0.8.
The percent-source hotspot also returns 0.8. A nonconstant 172×172 sidecar
with physical-order values `arange(172*172)` survives aggregation's lexical
residue ordering and the projection back to physical order; entries (0,1) and
(1,0) remain 1 and 172 respectively.
The retained first-review public API command
`bash /tmp/astrolabe-six/scores/.score-acceptance/review-fixes/review-counterexamples.sh`
also exited 0 in the host CPU environment; `second-review/public-api.log`
records its original axis, unit, scope and completed-archive results.

**R8 — hygiene and owned diff.** `git diff --check` and the staged diff check
pass. Only the three source owners, existing CPU validation workflow and three
affected development documents are part of this fix. Runtime artifacts remain
ignored. Commit stays on the same branch; no main integration, push, vendor
edit, subagent or Beads state change is part of this delivery.

| Gate | Status | Evidence and scope |
| --- | --- | --- |
| A2 | FAIL | R6 covers its exact inputs; final review reproduced provenance rebinding and historical sample contamination at aed13be. Superseded by R9–R10 below |
| A5 | BLOCKED | R6 replacement and cold reuse pass; selective per-consumer dependency caching remains outside this fix, with its original owner |
| B1 | PASS | Pre-edit branches/worktrees and three existing Beads tasks inspected; existing Score, Loss and codec owners reused |
| B5 | PASS | Legacy field replacement and scoped codec delegate to the existing owner; old metadata restores as unknown rather than gaining an axis/publication |
| C7 | BLOCKED | R6 completed-slot and fresh-store reads pass; native interruption/unknown-dispatch recovery was not executed |
| D6 | PASS | R6/R7 retain source parent, exact input/env/seed distinction, new origin metadata, saved CLI config/provenance/CSV and output paths |
| D7 | PASS | R6/R7 executed outside the repository from declared existing environments and bundled input |
| E3 | PASS | Literal metrics, real coordinate measurements, old archive and sequence CLI remain separate contexts; no new native sample inferred |
| E5 | PASS | Counterexample table states baseline, literal inputs, consumer and exact corrected values; no scientific/performance claim |
| F1 | PASS | Scores owns scope/protomer/artifact provenance and conversion; existing derived-PAE consumer and snapshot codec reused |
| F2 | PASS | Same score branch/worktree retained; other worktrees/main are unchanged |
| F3 | PASS | R8 owned diff and staged whitespace check; runtime, tests, vendor and other task changes excluded |
| F4 | BLOCKED | Affected contract, mental model and ledger corrected; inherited flat-dataclass test migration remains for the integrator, with unit tests prohibited in this task |
| F5 | PASS | R6/R7 verify actual values, rejection, stage and restore behavior, beyond file existence or exit codes |
| F6 | FAIL | R6 missed post-restore invocation binding and effective-publication sample counting. Its unknown-artifact case cleared origins after binding, masking the defect. Superseded below |
| G1 | PASS | Implemented code and executed public CPU/SIF consumers plus real CLI/generated-structure path |
| G2 | FAIL | The listed exact cases remain recorded, but the source-binding sibling audit was incomplete. Superseded by the explicit final audit below |
| G3 | FAIL | Original fixes remain valid for their inputs; missing artifact rebinding and historical native counts still failed at aed13be. Superseded below |
| G5 | PASS | Existing completed archive read only; no unknown-work retry, new prediction or production attempt modification |
| G6 | FAIL | Literal/coordinate distinctions remain valid, but blanket provenance and sibling closure overstated R6. Superseded by R9–R12 below |

A1/A3/A4/A6, B2–B4, C1–C6, D1–D5, E1/E2/E4/E6–E9 and G4 are N/A:
no new backend/config/CLI/device/scheduling, benchmark, delivered design
collection or remote execution. Native Boltz/AF3/other model inference, GPU,
cluster behavior, native numerical equivalence, throughput and complete crash
recovery remain unverified. A cold read with preserved original sidecar paths
does not qualify exporting sidecars into a new directory. Unit tests and hash
checks were neither written nor run; the old cache/native/test boundaries do
not qualify the post-restore binding and historical-sample cases documented below.

<a id="scoped-score-final-binding-fixes"></a>
### Final source-binding fixes — 2026-12-04

Source parent: `aed13be1a4aa9e0ea054f9abeb658ca113cfe871`, same active
`codex/arch-six-scores` worktree `/tmp/astrolabe-six/scores`. The two reported
defects and a sibling attachment defect are fixed in the existing owners;
no backend, registry, preset, task or public command was added. Existing
Beads `Astrolabe-8pm.5.1` and `Astrolabe-8pm.5.2` remain OPEN. Branch/worktree
inventory and the mental model's `b537b8a` baseline comparison were inspected.

`Scores.bind_producer` now leaves `artifacts.origins` untouched, including a
missing entry and an explicit `ScoreOrigin()` with unknown identity. Binding
the score view cannot attest where retained coordinates came from. The mixed
source branch of `attach_evaluation_records` uses `dataclasses.replace`,
retaining an already-known request/publication/definition when it supplies a
missing producer. Its bulk path and candidate path use the corrected binding.

Hotspot's single-vector eligibility filters native pLDDT observations in all
scopes (including scalar summaries without structure artifacts) and
sample artifacts against the effective **metric** origin's known producer and
request, before counting distinct native sample identities. A later unrelated
metric may update the assembly origin without changing the pLDDT publication.
Known conflicts are excluded; unknown source fields remain conservative. No
native publication ID or residue labels are invented, and multiple samples of
the current request still reject the unlabelled vector.

**R9 — exact source-parent reproduction, SIF CPU, exit 1 (expected failure).**
The existing `scripts/validation/scoped_scores_cpu.py` workflow was extended
before the source fix. The baseline receipt
`.score-acceptance/source-binding/before/binding-review.json` records all
observed failures rather than stopping at the first one.

| Input / consumer | Observed at aed13be | Corrected result in R10 |
| --- | --- | --- |
| Real 9TP coordinates, literal scalar PAE 2.0 and full 172×172 sidecar; snapshot → new DataStore → restore; then attach new invocation | cold read 0 matrices, after attachment 1 | 0 before and after; missing/unknown structure origins unchanged |
| Same unknown structure; direct bind, candidate attachment, clone/filter and a second cold restore | wrongly accepted 1 matrix | 0 throughout, for absent and explicit unknown artifact origins |
| Genuinely known matching structure/score origin, cold restore then unrelated observational invocation | 1 matrix, PAE minimum 2.0 Å | 1 matrix, `pae_min(A,B)=2.0`; original request retained |
| Old request's 2 samples plus current request's 1 unlabelled `[0.9,0.1]` vector, merge → hotspot A:2 | verified-axis error | 0.1, also clone/filter and cold restore |
| Another producer's 2 historical samples with the same request string | verified-axis error | 0.1; native-only and artifact-only histories checked separately |
| Mixed origins, A has known request/publication but no producer; attach later invocation | original request replaced, publication erased | both retained while producer is supplied |

The baseline finished the retained generated-structure, Loss/stage and prior
review scenarios before the new counterexamples failed. Its full log remains
at `.score-acceptance/source-binding/before.log`. The previous workflow's
post-bind manual `artifacts.origins = {}` reset was removed; that reset had
hidden the actual binding defect. The old R6 broad PASS rows above are
withdrawn; their exact earlier numerical results remain historical evidence.

**R10 — corrected complete SIF CPU workflow, exit 0.** Execute from `/tmp` on
f102 with existing Python 3.11.14, NumPy 1.26.4, Biopython 1.86, OmegaConf 2.3.0:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind /tmp:/tmp --bind /xcf26:/xcf26 \
  --env PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  /tmp/astrolabe-six/scores/scripts/validation/scoped_scores_cpu.py \
  --output /tmp/astrolabe-six/scores/.score-acceptance/source-binding/final-v2 \
  --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
```

R9 used the same command with output `source-binding/before`. The initial
corrected replay used `source-binding/after`; `source-binding/final` also checks
an explicit conflicting known structural request and a later unrelated pTM
publication. The final `final-v2` replay adds scalar-only native sample
coverage without structure artifacts: current multiple samples reject and
historical summaries do not suppress a new single-sample vector. All 37
source-binding observations pass. Logs are
`source-binding/{before,after,final,final-v2}.log`; the final
`receipt.json` and `binding-review.json` live in `source-binding/final-v2/`. These
are repeated engineering executions, not additional scientific samples.
The receipt's commit identifies the source parent; R10 includes the working
tree source changes committed with this delivery.

The retained `GeneratedStructureEvaluator.evaluate_core` path reads committed
`examples/input/9TP_cid.cif`, protein A85/B87 and CCD 9TP on C, request seed
`[17]`, native key `initial` with no invented native seed. Its measured
B-factor mean remains 83.85216735253756, with >80 accepted and >90 rejected.
Stage snapshot and fresh-store restore preserve that Loss value, 172-site and
172×172 coordinate distances, axes and original sample identity. The completed
refold archive is read under its recorded af3 request without new inference.
Literal PAE/pLDDT values in the counterexamples are not model predictions.

The sibling audit covers both `bind_producer` callers in `Evaluator`
(`evaluate` and `evaluate_core`), the completed refold reader, both branches
and candidate updates in `attach_evaluation_records`, and
`bind_sample_loss_evidence` → `bind_predictions`. It also covers construction,
clone/filter, merge, scoped snapshot/restore and both hotspot native-sample
collections. `Scores.confidence.read(sample=...)` retains explicit optional
producer/request filters and rejects ambiguous request/producer matches; it
does not use hotspot's heuristic. Native sample Loss separately checks
request/sample and the original artifact coordinates; this task does not
qualify cross-producer collisions under identical request/sample/coordinates.
No new defect was observed in the retained generated-structure or completed
archive consumers. This audit does not
qualify unexecuted native backend inference or legacy checkpoint migration.

**R11 — retained host CPU public consumers and real sequence CLI, exit 0.**
From `/tmp`, using the existing host Python 3.11.10 and the declared source/
startup-dependency PYTHONPATH, OMP/OPENBLAS=1:

```bash
bash /tmp/astrolabe-six/scores/.score-acceptance/review-fixes/review-counterexamples.sh
env PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m astrolabe.cli run \
  -t profiling_cpu_example --seed 17 \
  --overrides 'task_name=score_contract_eval_only out_dir=/tmp/astrolabe-six/scores/.score-acceptance/source-binding/sequence steps=0 profiling.enabled=false raw_model_results_dir=/tmp/astrolabe-six/scores/.score-acceptance/source-binding/sequence-raw'
```

Logs: `.score-acceptance/source-binding/public-api.log` and `sequence.log`.
Sequence output remains one accepted initial row with unchanged 20-residue
sequence and `A.fraction=weighted_score=0.1`, with saved configuration and
provenance in `sequence/score_contract_eval_only/001_run/`.

**R12 — owned diff.** `git diff --check` and `git diff --cached --check` pass.
Only the three source owners, existing CPU validation workflow, this ledger,
mental model and affected Score contract are committed. Runtime outputs are
ignored. Same branch retained; no main merge, push, vendor edit, subagent,
unit/hash test, package installation, queue submission or Beads state change.

| Gate | Status | Evidence / remaining boundary |
| --- | --- | --- |
| A2 | PASS | R10: exact public Loss consumers, known/unknown structure provenance, current source/sample isolation, real generated-structure entry and fresh-store reads |
| A5 | BLOCKED | R10 replacement/value reuse pass; inherited selective per-consumer dependency cache remains outside this fix with its existing owner |
| B1 | PASS | Existing branch/worktree/task and owner inventory; no alternate implementation added |
| B5 | PASS | Existing compatibility and codec paths retained; missing origins survive later binding |
| C7 | BLOCKED | Completed archive/cold reads pass; native interrupted/unknown-dispatch recovery not executed |
| D6 | PASS | R9/R10 receipts retain source parent, exact commands, input, environment, and score/sample/structure identities; R11 saved config/provenance |
| D7 | PASS | R10/R11 run from /tmp with declared existing environments, bundled input and retained archive |
| E3 | PASS | Literal confidence, real coordinate measurements, completed archive and sequence CLI remain separate |
| E5 | PASS | R9 comparison names exact baseline, inputs and public consumers; no new inference/performance/scientific claim |
| F1 | PASS | Existing Scores owner, evidence attachment and Loss consumer; no duplicated storage or execution |
| F2 | PASS | Existing score branch stays active for integration; other worktrees and main retained |
| F3 | PASS | R12 whitespace and owned staged diff; runtime artifacts and foreign edits excluded |
| F4 | BLOCKED | Contract/mental model/ledger corrected; inherited flat-dataclass unit-suite migration stays with integrator, unit edits/runs prohibited |
| F5 | PASS | R9 fails before source fix, R10/R11 observe actual values, rejection, stage and cold restore |
| F6 | PASS | Two requested defects and mixed-origin sibling fixed; misleading reset and broad R6 PASS claims corrected; old cache/native/test gaps retained |
| G1 | PASS | Implemented fixes plus complete CPU/SIF and host consumer runs |
| G2 | PASS | Explicit binding, attachment, native-sample, clone/filter/merge and codec audit above |
| G3 | PASS | R9 failures retained; R10 passes exact inputs without inference fallback or synthetic native scores |
| G5 | PASS | Only completed archive read; no unknown request retried or new prediction submitted |
| G6 | PASS | Results, commands, original failures and unverified boundaries recorded explicitly |

A1/A3/A4/A6, B2–B4, C1–C6, D1–D5, E1/E2/E4/E6–E9 and G4 are N/A: no new
backend/config/public CLI/device/scheduler, scientific benchmark or delivered
design collection. Native model/GPU/cluster inference, native numerical
equivalence, performance, full crash recovery, exporting PAE sidecars to new
directories and old checkpoint/unit-suite migration remain unverified.

<a id="scoped-score-symmetric-source-matching"></a>
### Symmetric unknown-source matching — 2026-12-04

Source parent: `b486da57d8ee367887bba6e913cabc610e67faee`, existing active
`codex/arch-six-scores` worktree `/tmp/astrolabe-six/scores`. The preceding
37-observation PASS did not exercise unknown identities on the native-record
side. Its G2 audit was incomplete for that case. This correction supersedes
that audit's claim of complete source-filter coverage.

The sole behavior change is in
`confidence.py::_resolve_plddt_arrays_for_selector.in_current_source`.
For each of producer and request, exclude a native observation or artifact
only when both compared values are known and differ. Unknown on either side
cannot establish a different source. A known conflict in the other field still
excludes the record. No identity, metric value, axis or sample correspondence
is filled in. Both native collections already share this predicate.

**R13 — same-head defect reproduction, existing SIF CPU, exit 1.** The existing
`scripts/validation/scoped_scores_cpu.py` workflow retains the original 37
observations and adds 106 observations: unknown producer/request on either
side, unknown fields on opposite sides, known conflicts with the other field
unknown, a known single-sample control, scalar native summaries without
artifacts, and the sibling `bind_sample_loss_evidence` path. The matrix checks
native records and artifacts together and separately, then clone/filter and
fresh-DataStore restoration. Mixed assembly producers make the sibling binder
publish producer `None`; its A-only consumer avoids treating a missing B score
as a rejection of A.

The first execution, `.score-acceptance/source-unknown-before.log`, stopped at
the existing unsupported `SampleLossEvidence` durable-codec boundary. That
class is explicitly a live input view. The workflow now persists a clone's
bound native records/artifacts without that live extension; live and
clone/filter consumers still retain it. This is not serialization or recovery
qualification for `SampleLossEvidence` itself.

The completed baseline `source-unknown-before-v2/binding-review.json` records
86 PASS and 57 FAIL, including the requested two unknown-producer samples,
artifact-only and sibling-binder paths. All original 37 observations still
pass. A known different producer remains excluded, and the current known
single sample returns 0.1 for A:2.

**R14 — corrected full workflow, existing SIF CPU, exit 0.** From `/tmp` on
f102, execute:

```bash
/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer exec --cleanenv \
  --bind /tmp:/tmp --bind /xcf26:/xcf26 \
  --env PYTHONPATH=/tmp/astrolabe-six/scores:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106 \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  /alphafold3_venv/bin/python \
  /tmp/astrolabe-six/scores/scripts/validation/scoped_scores_cpu.py \
  --output /tmp/astrolabe-six/scores/.score-acceptance/source-unknown-after \
  --review-archive /tmp/astrolabe-scores-independent.ZeR9mC/refold
```

R13 used the identical command with output `source-unknown-before-v2`, before
editing the source predicate. Corresponding logs are
`.score-acceptance/source-unknown-{before-v2,after}.log`. All 143 observations
pass after the change; every original 37 expected/observed/status row is
unchanged, and all 57 previously failing rows pass. The known
`literal/current-request` unlabelled `[0.9,0.1]` vector now rejects A:2 with
two producer-`None` samples in all three collection variants and after
clone/filter and cold restore. Known conflicting histories remain excluded;
the known current single-sample control remains 0.1.

The same full execution repeats the retained generated-structure path on
bundled `examples/input/9TP_cid.cif` (A85/B87, CCD 9TP on C, request seed
[17], native key initial with unknown native seed). B-factor Loss remains
83.85216735253756 through stage snapshot and fresh-store restoration; >80
accepts and >90 rejects. The 172-site and 172×172 coordinate measurements,
axis/unit/merge/sidecar counterexamples, and completed archive read all pass.
Literal pLDDT/PAE inputs remain separate from coordinate measurements and
are not new predictions. R14's `receipt.json` records environment, inputs,
source parent and consumer results; `binding-review.json` retains every row.

The sibling source-filter audit also inspected `Scores.observations` and
`Confidence.read`, `same_score_publication`, `bind_producer.retain_declared`,
`attach_evaluation_records`, `bind_sample_loss_evidence` → `bind_predictions`,
sample Loss's request/sample/original-coordinate checks, completed refold
reading, and the snapshot codec. Explicit query filters still require an
exact declared identity; publication reuse still requires positive evidence;
binding preserves known origins. Those are not possible-sample exclusion
predicates and remain unchanged. No other asymmetric ambiguity filter was
found in this call family.

| Gate | Status | Evidence / scope |
| --- | --- | --- |
| A2 | PASS | R13/R14 exercise actual hotspot consumers, native/artifact sample attribution and generated-structure output |
| B1 | PASS | Pre-edit branch/worktree, existing Beads and changed-owner inventory; existing predicate and CPU workflow reused |
| D7 | PASS | R13/R14 run from /tmp with the declared existing SIF, dependency directory and input/archive paths |
| E3 | PASS | Current, conflicting historical and unknown identities remain distinct; no invented native correspondence |
| F1 | PASS | Both ambiguity collections consume the existing Loss owner's single predicate |
| F3 | PASS | Owned diff and staged whitespace checks; runtime receipts excluded from the commit |
| F4 | PASS | Score contract, mental model and this ledger describe symmetric unknown handling; no public CLI/schema change |
| F5 | PASS | R13 fails on the specified head; R14 verifies values, rejections and retained real-coordinate consumers |
| F6 | PASS | Missing native-side cases and sibling binder now covered; preceding audit overclaim explicitly narrowed |
| G1 | PASS | Implemented source change and complete bounded CPU execution |
| G2 | PASS | Sibling predicate audit and native-only/artifact-only/evidence-binder execution above |
| G3 | PASS | R13/R14 retain identical inputs and all failures, without inference fallback |
| G6 | PASS | Commands, source parent, results and unverified native boundaries retained |

All other checklist IDs are N/A for this focused predicate correction: no
cache policy, recovery protocol, backend, CLI, configuration, scheduler,
scientific benchmark, delivered design collection or branch integration
changes. The preceding cache, legacy unit-suite and recovery limitations
remain outside this fix. No native model/GPU/cluster inference, new confidence
prediction, native numerical equivalence, throughput, interrupted-backend
recovery or live-evidence serialization was verified. No unit/hash checks,
vendor edits, push, subagent or Beads state change were performed. The branch
remains active for its integrating owner; local main is unchanged.

<a id="selector-consumer-audit"></a>
## Selector consumers and parent-state reuse (2026-12-04)

Baseline `7aa2924`, `Astrolabe-8pm.5.3` / `Astrolabe-8pm.5.4`.
The [consumer table](development/09_selector.md#selector-consumers) makes public
`chain` identity explicitly mean design-protomer positions, with physical
`complex` and shared-offset `segment` projections retained. Mutator masks,
Loss axes, score summaries and Beam proposal validation keep their respective
consumers; no collection layer or direct Selector-based search retention was added.

The unused `selector.selector_terms` config namespace is removed from
base/example/13 expanded fixtures and rejected at startup. Other top-level
`selector` values remain valid as OmegaConf interpolation sources for real
consumers. Unused registry environment helpers, duplicate
registration name, native Pose/path declarations and unread expression strings
in Mutator score contexts are removed. The two actual `parent_bound` readers
remain: same-parent sibling supply and the stricter portable-recovery preflight.
No new proposal fields or receipt versions were introduced.

Immediate CPU public CLI evidence covers stale-key rejection, real A2-only
chain/segment MCMC proposals, same-parent reuse on rejection, invalidation on
accepted-parent change and same-code cold terminal recovery without new
evaluation. See [commands, results, acceptance IDs and limits](../verification/selector/consumer-paths.md).
The independent-review correction narrows startup rejection to
`selector.selector_terms`; the same public `run --dry-run` accepts a top-level
`selector.expression` interpolated by active MCMC and rejects the retired path
before model initialization. A further re-review at `79118c8` found that a
mapping-valued interpolation for the top-level node bypassed this check. Startup
now selects only the effective `selector` node with OmegaConf and checks its
keys without resolving values. The linked record retains the exact four
re-review commands: direct and interpolated valid selectors exit 0; both forms
of the retired namespace exit 2. A public dry-run also preserves explicit `???`
and unresolved references inside the mapping and an unrelated section.
No `parent_bound` declaration or consumer changed.
No native structure backend, GPU, unit or hash test was run. Beads remain open;
the assigned worktree is ready for integration, not merged or pushed.
## Posthoc refold CLI retirement (2026-12-04)

Baseline `a0e00a3c846a24788e8abdf24616b87a5c652467`, `Astrolabe-8pm.8.3`.
`astrolabe/cli.py` removes the nested argv rewrite and the high-level `posthoc refold`
parser/handler. The shared parser rejects that retired command with exit 2 and names
`posthoc refold-export` and `posthoc refold-run`; setup uses the same rejection.
Real filter diagnostics, setup dependency verification, CLI smoke callers and guides
now use those commands. Collection back into the source DB is explicit.
The canonical options/defaults and `refold-prepare` / `refold-predict` aliases are retained.
No prediction, DB, manifest, receipt, journal or sample-reader implementation changes.

Immediate CPU evidence is under `/tmp/astrolabe-b2/posthoc-evidence/`: `baseline/`,
`candidate-final/`, `preset/`, and `setup-refold-{config,preview}.json`.
Public CLI checks cover help, old-command rejection without output creation, a
nonempty manifest export, one-item dry-run without model execution, setup preflight,
and Bash/Zsh completion. Both expression and preset diagnostics produce executable
canonical commands; the preset case includes paths with spaces. The two focused
setup checks each inspect 86 command/plan entries and report no findings.
Acceptance IDs and exact commands are in `acceptance.json` beside those logs.
No unit/hash test, native model, GPU, Slurm queue, archived-journal replay or
clean-environment install was run. The assigned branch stays active for its
integrator; no merge or push is performed by this worker.

## Explicit repeat workers per GPU (Astrolabe-8pm.7.4)

`run --workers-per-gpu N` / `repeat_plan.workers_per_gpu` sets a positive
per-device child-process limit. An explicit CLI or YAML value requires `--gpus`,
including a value of `1`. Absence retains one worker per GPU without adding
that requirement. The fixed repeat plan still owns seed order, GPU assignment
and output identity. Shared workers inherit one parent-owned ResourceBroker
per GPU. Existing VRAM and resource leases decide admission without changing
compute concurrency or byte budgets. Legacy execution without a broker rejects
sharing before children.
The child removes the consumed resource field before scientific execution;
single-run recovery therefore receives no new repeat plan.

## Source-labelled execution plans

The run CLI exposes --explain as a
read-only plan and adds the same plan to dry-run stderr while preserving YAML
stdout. Each repeat is materialized by the execution owner before its search,
initializer, components and stages are described. StageManager, component
merging, INFERENCE_FIELDS normalization and existing beam adapter settings
retain ownership. Unresolved configuration references retain their spelling
and are marked unavailable per field. RNA planning and execution share static
input constraints. Ordered proposal composition consumes preceding edits;
pool composition prepares independent same-parent proposals and delegates
merging and ranking to the existing supply owner. Candidate-dependent sites
and automatic pool choices remain unavailable; unsupported searches and
missing components fail before output. Planning and execution share
`configuration.selects_proposal_only`; the proposal-only plan describes
initialization, one default-stage initial evaluation or validated cache reuse,
one bounded batch or single proposal and its receipt followed by return. It omits
trajectory stages, proposal evaluation and candidate acceptance.
The shared `configuration.validate_execution_selection` boundary rejects
`proposal_only=true` with any explicitly selected search algorithm or non-null
recovery configuration. The CLI flag only sets the same effective configuration;
CLI composition, startup validation, planning and search dispatch consume that
single conflict condition before rendering or execution.
Third-fix CPU replay on `Astrolabe-8pm.9.1` verified the same exit-2 diagnostic
for beam and durable recovery through explain, print-config/dry-run and real run
with both proposal-only spellings. Conflicting requests wrote no stdout and
created no requested output directories. The valid two-proposal sequential
batch retained identical CLI/config plans and effective YAML, including its
`proposals.json` return. Native proposal generation was not run in this check.
These descriptions establish no native-model, concurrency,
numerical-equivalence or performance evidence.

<a id="feynman-kac-mcts-batch3"></a>
## Configured Feynman–Kac and MCTS integration (2026-12-04)

**Scope and owner.** Batch 3 implements `feynman_kac` and `mcts` as distinct
policies behind configured refinement, the shared `BranchingPolicy`, and the
sole `coordinator.drive` ask/admit/checkpoint/perform/tell loop. Proposal,
Evaluator, weighted Loss score, scientific RNG, acceptance and paid-evaluation
budgets retain their existing owners. Feynman–Kac updates a width-sized particle
population using `exp(beta * (child_score - parent_score))`, splitting one
parent's prior mass among eligible offspring, normalizes in log-space, performs
deterministic systematic resampling, and retains candidate/resampling ancestry.
MCTS stores evaluated members as tree nodes, uses unvisited-first UCT
`mean + c * sqrt(log(parent_visits) / child_visits)`, deterministic identity
tie-breaks, and ancestor visit/value backpropagation. Each MCTS generation
admits at most one evaluated expansion. MCTS requires serial one-at-a-time
execution (workers/in-flight/batch = 1, no Score queue or async Mutator); invalid
combinations fail at startup.

The implementation branch is `codex/arch-b3-fkmcts` in worktree
`/tmp/astrolabe-b3/fkmcts`, based on `02eb62ae5d36ae9cffe06499863332f3fc4b5a12`.
Acceptance runs used the bounded CPU Sequence evaluator from
`config/profiling_cpu_example.yaml` (seed 17, input `ACDEFGHIKLMNPQRSTVWY`,
MCMC mutation budget 1, weighted `fraction` score; AF3/PyRosetta disabled).
For controlled selection evidence only, FK/MCTS fixtures changed the fraction
residue set from `A,G` to `A,K`, yielding unequal deterministic scores; this is
not a model or efficacy benchmark. Python 3.12.12; Torch 2.15.0+cpu, NumPy
2.5.5, SciPy 1.18.1, Hydra 1.3.8, OmegaConf 2.3.1, Biopython 1.88. Runs used
the CPU Sequence evaluator and CPU-only Torch. Their provenance records the
baseline commit with a dirty checkout. Run-local config digest, seed,
dependencies, platform/CPU, inputs and artifact paths are present, but the
resolved persisted-config digest is null because unused mandatory
`weight_path.protenix` is unresolved; full D6 provenance is not claimed.

**Real public-CLI receipts.** FK's final artifact is
`/tmp/astrolabe-b3/runs/fk_control/005_run/03_final_feynman_kac.json`:
3 evaluations, 2 proposals, `generation_limit`. Scores are root 0.10 and
generation-1 children 0.10 and 0.05. At inverse temperature 10, candidate
weights are 0.6224593312018547 and 0.3775406687981454. The receipt records
ancestry `[[2,0],[3,1],[4,2],[5,3]]` and two equal-weight final particles.
The equal-score `004_run` is retained as a control, not substituted for this
unequal-score receipt.

MCTS's tree artifact is
`/tmp/astrolabe-b3/runs/mcts_control_gen3/001_run/03_final_mcts.json`:
4 evaluations, 3 proposals, generation limit 3. Its rows
`(id,generation,parent,score)` are `(0,0,null,0.10)`, `(1,1,0,0.10)`,
`(2,2,0,0.05)`, `(3,3,1,0.05)`. Root visits/value are 4/0.30; node 1 is
2/0.15000000000000002; nodes 2 and 3 each have one visit/value 0.05. The
bounded-generation artifact `/tmp/astrolabe-b3/runs/mcts_fix/002_run/03_final_mcts.json`
configured max_evaluations 3 and max_generations 1; it stopped after its one
generation-1 child (2 evaluations), rather than expanding a second child.
Both corresponding public run --explain commands exited 0 and described
typed effective policy semantics before dispatch: FK reports equal-mass
particles, beta weighting, systematic resampling and ancestry; MCTS reports
serial root-to-leaf UCT, visits/value backpropagation and leaf recommendation.
Captured plans are `/tmp/astrolabe-b3/explain-fk.txt` and
`/tmp/astrolabe-b3/explain-mcts.txt`.
A real bounded MCTS run launched from working directory `/tmp` with absolute
CLI/config paths wrote
`/tmp/astrolabe-b3/external-cwd-runs/mcts_external/001_run/03_final_mcts.json`
and completed root plus one child. This checks that invocation's independence
from repository cwd, not clean-room installation.

Compatibility controls remain at
`/tmp/astrolabe-b3/runs/seq_cpu/001_run/` (initial evaluation plus two
proposals; equal-score candidate accepted, lower-score candidate rejected)
and `/tmp/astrolabe-b3/runs/beam_cpu/001_run/03_final_beam.json` (2
evaluations, 1 proposal, generation limit). These are not cross-algorithm
performance comparisons.

Terminal resume succeeded for FK `005_run` and MCTS `mcts_fix/002_run` using
the existing run directories plus `search.resume=true`; no new evaluation
events were added and the final scientific receipts remained unchanged. The
older failed `mcts_cpu/001_run` has a pre-change asset manifest and is retained;
no silent legacy-manifest migration is claimed. Public CLI negative runs for
`search.max_evaluations=0`, unknown field `search.unknown_field=1`, and MCTS
`execution.mode=isolated, workers=2` each exited 2 without creating the
requested output directory. Logs are under
`/tmp/astrolabe-b3/invalid-{budget-live,field-live,mcts-parallel}.log`.

**Reproduction commands** (from repository root; run paths were allocated by
the CLI):

```bash
PATH=/tmp/astrolabe-b3/fkmcts-env/bin:/usr/bin:/bin timeout 120s ./scripts/astrolabe run --standalone config/profiling_cpu_example.yaml --overrides 'search.algorithm=feynman_kac search.width=2 search.proposals_per_parent=1 search.inverse_temperature=10 search.max_evaluations=3 search.proposal_cap=2 search.proposal_batch_size=2 search.max_generations=1 search.execution.mode=serial search.execution.workers=1 search.execution.in_flight=1 loss.loss_terms.fraction.residues="A,K" out_dir=/tmp/astrolabe-b3/runs task_name=fk_control profiling.enabled=false'
PATH=/tmp/astrolabe-b3/fkmcts-env/bin:/usr/bin:/bin timeout 120s ./scripts/astrolabe run --standalone config/profiling_cpu_example.yaml --overrides 'search.algorithm=mcts search.width=2 search.proposals_per_parent=2 search.max_evaluations=4 search.proposal_cap=3 search.proposal_batch_size=1 search.max_generations=3 search.execution.mode=serial search.execution.workers=1 search.execution.in_flight=1 loss.loss_terms.fraction.residues="A,K" out_dir=/tmp/astrolabe-b3/runs task_name=mcts_control_gen3 profiling.enabled=false'
```

For terminal resume, repeat the corresponding complete settings and set
`search.resume=true` and `out_dir` to the already completed run directory.
The external-cwd command used the same absolute script/config and environment
from `/tmp` with MCTS, max_evaluations 2, proposal_cap 1, max_generations 1,
serial workers/in-flight/batch 1, and output under
`/tmp/astrolabe-b3/external-cwd-runs`.

Exact D7 invocation:

```bash
cd /tmp
PATH=/tmp/astrolabe-b3/fkmcts-env/bin:/usr/bin:/bin timeout 120s /tmp/astrolabe-b3/fkmcts/scripts/astrolabe run --standalone /tmp/astrolabe-b3/fkmcts/config/profiling_cpu_example.yaml --overrides 'search.algorithm=mcts search.width=2 search.proposals_per_parent=1 search.max_evaluations=2 search.proposal_cap=1 search.proposal_batch_size=1 search.max_generations=1 search.execution.mode=serial search.execution.workers=1 search.execution.in_flight=1 out_dir=/tmp/astrolabe-b3/external-cwd-runs task_name=mcts_external profiling.enabled=false'
```

| Gate | Status | Evidence / boundary |
| --- | --- | --- |
| A6 | BLOCKED | Real CLI traces cover budgets, scores, ancestry/tree statistics and stop reasons; `test_design_coordinator.py` policy-contract checks and the complete ordered proposal/evaluation/acceptance/RNG trace were not run under verification limits. |
| A1–A5 | N/A | Evaluator core input/output, Mutator contracts, joint generators and Score/cache semantics are unchanged; only search-policy lineage metadata is carried through existing proposal/evaluation records. |
| B1, B3 | PASS | Existing BranchingPolicy, coordinator.drive, refinement dispatch and branch/worktree inventory were reused; no second search loop or budget owner. |
| B2 | N/A | No backend, Evaluator adapter or component type was added; Sequence evaluation uses the existing registry. |
| B4 | PASS | MCTS isolated/worker-2 configuration fails at public startup before model load and output creation; no optional unsupported capability is newly exposed. |
| B5 | N/A | No prior public algorithm was retired and no historical journal migration is claimed; the pre-change manifest is explicitly not migrated. |
| C1–C5 | N/A | No resident model, runtime pipeline, GPU/resource admission, compile-cache or performance behavior is changed or claimed. |
| C6 | BLOCKED | Zero evaluation budget and unknown-field configs fail exit 2 before output creation; MCTS isolated/worker-2 is rejected. Missing-asset and parallel-initialization cleanup checks were not run, so the full C6 contract remains unverified. |
| C7 | BLOCKED | Completed-run terminal resume passes for FK/MCTS; process-crash recovery, unknown issued-call reconciliation, linked retry, `release_cpu.py --suite execution` and `verify_runtime_recovery.py --self-test` were not run. |
| D1, D2 | PASS | Public CLI explain: ./scripts/astrolabe run --standalone config/profiling_cpu_example.yaml --explain --overrides 'search.algorithm=feynman_kac search.width=2 search.proposals_per_parent=1 search.inverse_temperature=10 search.max_evaluations=3 search.proposal_cap=2 search.proposal_batch_size=2 search.max_generations=1 out_dir=/tmp/astrolabe-b3/explain-fk task_name=explain' and analogous MCTS command (algorithm=mcts, max_evaluations=2, proposal_cap=1, max_generations=1, same input/config) both exited 0 and emitted respective policy plans. Saved config.yaml/finals also record effective knobs, budgets and stops; the developer-guide table specifies consumer, meaning, units/direction, range/default and acceptance. |
| D3–D5 | N/A | No multi-GPU/repeat, completion, installation/bootstrap or README entry changed. |
| D6 | BLOCKED | Config digest, seed, dependencies, CPU/platform, input and artifact paths exist, but resolved-config digest is null for the mandatory-value reason above. |
| D7 | PASS | Actual bounded MCTS run succeeded from /tmp with explicit absolute CLI/config/output paths; this does not establish clean-room installation. |
| E1–E7, E9 | N/A | No structural benchmark, superiority, cross-seed, multi-context, independent-evaluator or structure-selection claim; controlled residue-score fixtures are algorithm-control evidence only. |
| E8 | BLOCKED | Bounded Sequence control runs preserve seed, local config digest and artifact/input metadata, but resolved-config provenance digest is missing; full run provenance is not established. |
| F1, F3–F5, G1–G3, G6 | PASS | One implementation owner; owned diff contains search integration/docs only; real CPU CLI paths and cold errors were inspected; CPU resources only; root causes fixed without synthetic scores or fallbacks. A6/C6/C7/D6/E8 remain separately blocked. |
| G4 | N/A | No subagent, GPU, cluster or remote-host dispatch was used. |
| F2 | PASS | Branch `codex/arch-b3-fkmcts` remains active in the named worktree, with baseline, task and remaining C7 dependency recorded; not merged. |
| F6 | PASS | Open A6/C6/C7/D6/E8 checks and required next evidence are explicit; the shared policy class has no sibling public selector. |
| G5 | N/A | No timed-out or lost-handle work; completed-run resume was checked and the known failed attempt retained. |

No GPU/native-model run, scientific efficacy, cross-platform replay, parallel
MCTS, FK concurrency equivalence, throughput, long-run convergence, full
crash/unknown recovery or clean-room install is established. The receipts
validate this bounded Sequence-evaluator control path only.

## Test suite deletion merge

On 2026-12-05 the test pruning from `codex/test-suite-cleanup` was merged onto
`main@0b9d4f02`. The four `cleanup-r2-w1` through `cleanup-r2-w4` worktrees were
based on `7aa2924`; `main` already contains their integrated result in
`7c7e23e2`. Reapplying their file states would have reintroduced old tests, so
the merge used test-node sets instead. A test remains when both the current
`main` and `08aeb940` retain it, plus tests newly added to `main` after the
shared `28664b60` baseline.

The resulting suite has 138 files and 533 declared tests, down from 342 files
and 1,662 tests on `main`. Relative to the 4,073 declarations at the original
baseline, 86.9% are removed. The release runner keeps 80 retained files and the
execution suite keeps 100. The merge does not copy old test file bodies over
newer `main` code and does not reintroduce files removed by `7c7e23e2`.

## 2026-12-05: empty selections and prediction-free candidate sources

On `main@69f479c2`, an explicitly empty Position Selector warns and skips its
Mutator instead of widening its selection. The integration with visibility and
occupied-position protection was checked through the real CPU CLI using
`verification/trial/composition.yaml`, seed 17: both ordinary and sequential
batch paths skipped MCMC and continued to XMix, which changed the sequence.
Commands, environment and broader controls are in
`/tmp/astrolabe-4o9/empty-selector/astrolabe/mutators/logs/empty-selection/reproduction.md`;
the combined-tree logs are `/tmp/astrolabe-4o9/empty-integrated-{ordinary,batch}.log`.
CarbonDesign and MotifBreaker have not yet been qualified for pre-inference
skipping. All-empty rounds still follow the existing search evaluation and
acceptance policy; this change does not decide a new budget or history rule.

On `main@c083018e`, a stage can select `evaluator: []` for explicitly
sequence-only losses without constructing a pseudo Evaluator. Old
`_type: sequence` configurations fail with a migration hint. On the combined
tree, the real CPU composition CLI produced the initial state and four
candidates; old Sequence and structure-dependent Loss without a producer each
failed during startup (exit 2). Logs and results are under
`/tmp/astrolabe-4o9/source-integrated-{normal,old,missing}.log` and
`/tmp/astrolabe-4o9/source-integrated-run`. Independent baseline, durable
completion and completed-resume details are in
`/tmp/astrolabe-4o9/evaluator-retirement-evidence/verification.json`.

Candidate-source helpers can also read bound initial or generated structures
without pretending they are predictions. A real retained RFD4 publication was
checked for source, step, attempt, assembly and sequence; the non-batch
proposal-only CLI no longer invokes an Evaluator for its explicit initial
structure. See `/tmp/astrolabe-4o9/evaluator-retirement-evidence/generated-source/verification.json`.
The `generated_structure` legacy Evaluator and its old configuration remain
active: typed generated-candidate recovery and all consumers are not yet
migrated. No new RFD4 inference or unknown-attempt recovery is claimed.

Multiple Evaluator aggregation is present as guarded implementation, **not an
available capability**: startup and StageManager reject more than one alias
until real backend output and the Loss consumer are qualified. The combined
tree's public `--explain` rejects `[E1,E2]` with the explicit qualification
message (exit 2). `[]` and one alias remain available. The native qualification
limits and checks are recorded in
`/tmp/astrolabe-4o9/evaluator-mean/outputs/01_native_qualification/`.

| Applicable gates | Status | Actual evidence and limitation |
| --- | --- | --- |
| A1, A3, A5 | PARTIAL | Real CPU sequence and Mutator paths above; additional backends, full Loss publication and multi-Evaluator native consumer remain unverified. |
| B1, B3, B4 | PASS for exercised paths | Existing candidate, proposal and CLI owners reused; unsupported sequence-only structure Loss and gated multi-alias fail before model dispatch. |
| B5 | PARTIAL | Sequence Evaluator configuration retired; generated-structure configuration and other consumers remain. |
| C1–C7 | BLOCKED where applicable | No GPU throughput, model concurrency or interrupted unknown-attempt recovery demonstrated by these changes. |
| D1, D2 | PASS for exercised paths | Actual CLI and saved run output above; multiple-alias startup gate checked on the combined tree. |
| E1–E9 | N/A | No structural benchmark or scientific superiority claim. |
| F1–F6, G1–G6 | PARTIAL | Isolated owners, integrated real CPU checks and explicit pending boundaries; full native backends and all affected consumers remain open. |

### Current retained-structure consumption

`main@d5fc68e9` connects a declared retained candidate source directly to the
current runtime and canonical `Scores.artifacts.sources`, without a prediction
invocation. Explicit structure resolution can distinguish that original source
from a subsequently derived structure; the native Scores codec preserves and
restores the source binding. An actual historical RFD4 publication was used
for a CPU initial evaluation and a proposal-only batch with a structure-based
Selector: 3/3 proposals, draws, budget and native seeds matched the recorded
baseline. Initial CLI scores matched and Evaluator invocations changed from 1
to 0. The original `.Retained.structure` and derived `.AllA.structure` were
observed separately. Commands, inputs, failures and limits are recorded in
`/tmp/astrolabe-4o9/current-structure-source-evidence/verification.json`.

Gates A1/A2/A3 and B1/B3/B4 are PASS for these named CPU/source paths; A4,
B5, C7 and F5 are BLOCKED for native typed RFD4 production and interrupted
recovery. The old `generated_structure` class, factory and declaration remain
active. This is not a full alias-scheme migration or a fresh RFD4 run.

### Isolated CPU Loss identity

`main@227725c7` passes the admitted Candidate, System and native request
identities to the existing configured Loss publisher in the isolated Score
worker. The original completed BioEmu2 root task was rescored on CPU: its
sequence fraction and weighted objective remained 0.05, both canonical records
survived native persistence and a cold typed-Evidence read, and the decoded RNG
state remained unchanged. Missing or conflicting identity was rejected; a
different request without a completed receipt remained `OutcomeUnknown`.
Existing completed pending receipts were not fabricated into new evidence.
Actual commands, input identity and positive/negative results are in
`/tmp/astrolabe-4o9/loss-runtime-binding/astrolabe/design/logs/loss-runtime-binding/reproduction.md`.

A5/B4 and F5 PASS for the actual isolated Score worker and Evidence consumer;
full isolated CLI remains BLOCKED by the baseline root-import asset provenance
gate before dispatch. Ordinary Decision/Stage binding, other Loss methods,
AF3-specific paths and multi-Evaluator consumers remain unverified. This is not
a new BioEmu2 inference or proof of full end-to-end recovery.

### Specialized Mutator empty-selection preflight

`main@e41a3af9` makes CarbonDesign and MotifBreaker check provably empty
positions before native inference. MotifBreaker's existing whole-helix/loop
center semantics are retained; a motif requiring edits outside an explicit
selection errors instead of widening it. Missing geometry and incorrect
mappings also remain errors. In the actual prepared ordinary owner, empty
CarbonDesign and MotifBreaker warned and skipped; XMix alone received a CPU
request and produced `WGSLK`. CarbonDesign's original scoring source remained
distinct from its AllAlanine-derived structure. The same checks passed on the
combined tree after retained-source integration. Commands and controls:
`/tmp/astrolabe-4o9/specialized-empty-selector/astrolabe/mutators/logs/specialized-empty-selection/`;
the exact combined-tree record is
`/tmp/astrolabe-4o9/specialized-empty-selector/astrolabe/mutators/logs/specialized-empty-selection/integration-b0cca936/reproduction.md`.

Gates A3, B1/B3/B4 and F5 PASS for the exercised input, preparation and ordinary
owner paths. CarbonDesign native model inference is BLOCKED/not run. The
pre-existing `long_loop_terminal()` default was not registered at that commit
and errored; it was not silently changed to `long_loop()`. The registration was
subsequently repaired at `844929d8`, as recorded below.

### Evaluator alias parsing

`main@c55b6cc9` collects stage Evaluator aliases as individual names and keeps
`None` inheritance distinct from explicit `[]`. Seven actual CLI controls
cover empty, singleton, inherited and multi-alias-gated configurations; nine
additional actual `parse_arguments` calls cover composed inputs. Commands and
results: `/tmp/astrolabe-4o9/evaluator-alias-parser/outputs/01_native_qualification/05_parser_fix_receipt.json`
and the adjacent `06_actual_commands.txt`. Gates B4/D1/D2 PASS for the exercised startup
paths; native multi-Evaluator and downstream Loss remain BLOCKED, so the public
multiple-alias gate remains in force. A subsequent related Uplift attempt got
past this parser but found another tuple-as-alias defect in the initial AF3
check; its failed attempt is retained, not counted as a new sample.

### NeMO native retry

The earlier NeMO ready timeout used an explicit 45-second limit and sent no
inference request. A linked technical retry at `cb9948f3`, with the component's
600-second startup and 300-second request defaults, succeeded on CPU: actual
`_type: mpnn, backend: nemo` native model load and one request, 1BC8 chain C,
seed 17, mutation budget 2, editable positions C1/C2. It changed M→K and D→G
and kept the other 91 positions fixed. Model load count and native sample count
were each one; the owner closed its worker. This is one observation, not two,
and does not establish numerical equivalence to another backend. Exact command,
settings, environment, original failure and result:
`/tmp/astrolabe-4o9/nemo-ready-evidence/01_retry/validation.json`.
Gate A3/F5 PASS for this native CPU backend path; guided membrane filtering,
other NeMO inputs and full search integration remain separately unverified.

### MotifBreaker's default loop selector

`main@844929d8` registers the existing `long_loop_terminal()` provider with the
unified Selector. This resolves the earlier default-entry error without
substituting `long_loop()`: the retained implementation selects the middle
three residues of a continuous loop of at least ten residues, not the whole
loop. On an actual 12-residue loop Pose the old class and unified entry both
selected residues 5–7; default MotifBreaker and the prepared ordinary owner
produced `PPPPPGSPPPPP`. A nine-residue loop skipped with a warning and the
next XMix proceeded. Invalid arguments and missing coordinates still error.
Gates A3/B4/F5 PASS for these CPU paths; full model or search results are not
claimed. Commands and baseline failure:
`/tmp/astrolabe-4o9/loop-terminal-selector/astrolabe/selectors/logs/loop-terminal/reproduction.md`.

### Native recovery roots across stores

`main@323f8c32` lets the existing root-prediction importer copy the explicitly
referenced immutable codec closure across DataStores without re-encoding it or
transferring source ownership. The combined tree imported an actual older AF3
completed receipt, preserved its request, Candidate/System, Scores and RNG,
and restored the structure and finite pLDDT in an independent process without
access to the source. An actual issued-only receipt was rejected without
creating the target. Evidence and exact commands:
`/tmp/astrolabe-store-import-integration-taqvqge_/evidence.txt`.

Gates A2/D6/F5 PASS for that existing native receipt. Its missing attempt,
sample identity and PAE publication were not invented. This receipt has no
`configured_sample_raw` and no retained-source records, so typed per-sample
Raw handoff, unknown reconciliation, terminal Pareto retention and selective
reclamation remain BLOCKED. No model inference or asset deletion occurred.

### Evaluator preflight on the combined runtime

`main@31a73390` normalizes Evaluator selections in AF3/nonstandard backend
preflight through `StageManager.resolve_stage_evaluator`, preserving explicit
`[]`. After conflict integration with retained candidate sources, actual
sequence-only and retained-structure CPU CLI controls both exited 0; logs are
`/tmp/astrolabe-4o9/evaluator-runtime-{seq,source}.log`. The related
multi-alias native attempt progressed through parser, initialization and two
model placements but failed on an ESMFold `RuntimeContext` access before a
qualified Loss result; see
`/tmp/astrolabe-4o9/evaluator-native-qualification/outputs/01_native_qualification/33_run_fixed_attempt.json`.
The multiple-Evaluator gate remains in place. B4/D1 PASS for these CLI
controls; A1/A5/F5 remain BLOCKED for native multi-Evaluator completion.

`main@65d9ccab` subsequently binds ESMFold/ESMFold2 state and segment lengths
to their explicit runtime context rather than nonexistent/global context
fields. The original failed owner was confirmed stopped with its GPU lease
released before a linked technical retry. In an isolated qualification tree
with only the multi-alias gate temporarily removed, the same request completed:
ESMFold1 aliases E1 and E2 each ran once on A=`ACDE`, seed 71; each reported
pLDDT 0.5831782913208008 and pTM 0.01603771559894085. The public CSV Loss
`P` and weighted score were 0.5831782913208008. Four prior terminal attempts
remain attached to this one candidate; they are not additional observations.
Attempt and owner shutdown evidence:
`/tmp/astrolabe-4o9/evaluator-native-qualification/outputs/01_native_qualification/`.

The saved audit has `sample_identity=null` and no canonical Scores snapshot;
qualified lookup, complete native request/sample identity and missing-E2
aggregation were not verified. Therefore multi-Evaluator remains gated despite
the successful two-alias inference. A1/F5 PASS for the specified ESMFold1
native calls; A5 and the full multi-source Loss contract remain BLOCKED.

### Guided MembraneMPNN actual sampling and filtering

`main@1efc31cf` fixes six stale molecular-state accesses to the existing
`design_state` owner. With the recorded BL1 v4 PDB, reference, checkpoint,
seed 20261118 and identical CPU settings, the valid old `7e20e8f4` owner and
canonical `mpnn`/`membranempnn` component both produced 0/20 then 13/20
joint-filter passes and selected sample 12 in round 2. The final sequences and
1,444 telemetry values matched exactly; 61 edits stayed within 66 allowed
positions, and A:13/ZBV remained unchanged. The canonical component used the
old owner's actual prepared inputs; this is not an end-to-end CLI result.
Exact commands, native outputs and both startup failures:
`/tmp/astrolabe-4o9/guided-membrane-evidence/validation.json` and
`compare.json` in that directory.

A3/F5 PASS for the specified native sampling/filter/output CPU comparison.
Full current CLI remains BLOCKED: the retained-source owner rejects its
required covalent bond, and the hotspot Selector accesses a stale context field.
Neither bond nor Selector was silently removed. B5/full migration and other
inputs remain pending.

`main@6f98cff1` subsequently fixes the hotspot Selector to read explicitly
bound `SelectionContext.protomers`, without global fallback. The original
guided expression on actual input returned 171 selectable and 67 excluded
positions, including excluded Cys13, even after the global map was cleared;
bad alias, length and missing-binding controls errored. A3/B4/F5 PASS for that
Selector path. Details:
`/tmp/astrolabe-4o9/retained-covalent-source/astrolabe/selectors/logs/guided-hotspot/reproduction.md`.
The covalent condition remains BLOCKED: the original PDB has the named atoms
but no LINK/CONECT/SSBOND or Gemmi cross-chain connection, and component-internal
CCD bonds do not prove the required Cys13–ZBV bond. Source does not infer it
from distance or drop the condition. Evidence:
`/tmp/astrolabe-4o9/retained-covalent-source/astrolabe/evaluators/logs/retained-covalent-source/reproduction.md`.

After the hotspot fix, the actual `execute_mutation_step →
MembraneMPNNMutator.mutate` path was run from the bound source through current
input preparation, native CPU sampling/filtering and Segment output, without
reusing old prepared parameters. Against the same recorded `7e20e8f4` BL1 v4
control, 1,446 values and the final sequence matched exactly; two rounds gave
0/20 then 13/20 passes and selected round-2 sample 12. Full CLI still rejected
the required covalent condition before inference (the model client was already
ready). No bond was inferred or removed. A3/F5 PASS for that actual Mutator
path; full CLI/required-source condition remains BLOCKED. Evidence:
`/tmp/astrolabe-4o9/guided-membrane-evidence/selector-fixed/validation.json`.

### Protein Beam shared controls: one native protocol

`main@61c5ec3a` accepts common `search.width`, `proposals_per_parent`,
`max_evaluations` and `proposal_batch_size` for the existing protein Beam
owner, rejects conflicting old/new values and preserves the existing budget,
gates and RNG owners. It also adapts admitted immutable native inputs versus
mutable output status at the protein boundary; the shared native receipt
identity checks remain unchanged. Old protein Beam fields still work and this
is **not** retirement of old search entries or general Beam unification.

The fixed old/public-config control each performed one real LigandMPNN
proposal and two AF3 evaluations under the same input, weights, seed 20261028,
precision and gate settings. Candidate sequence/order, mutation positions,
gate decisions and all five metrics plus weighted objective matched. A new,
separately identified qualification on the combined source repeated two AF3
evaluations and one proposal, agreed on 24 metric comparisons (maximum observed
absolute difference 0), and its own completed resume made zero additional
prediction requests. The gate-rejected child was retained in the Structset
record. Across all these efforts nine AF3 inference calls and their earlier
failures are retained in the cost history; the combined run's initial long
socket-path failure caused one model load but no inference. This is not nine
independent scientific samples, a performance claim or general equivalence.

Gates A2/A3/A6, B1/B3, C1/C3, D6 and E7 PASS for the specified native control;
C7/B5 and F5 remain BLOCKED for active crash/unknown recovery, geometry gates,
other seeds and complete migration/retirement. Both legacy and public old
completed runs correctly refuse the changed implementation's scientific
fingerprint and were not rewritten. Details, exact commands, Structset and
resource release:
`/tmp/astrolabe-4o9/protein-beam-native-control/integration-qualification-3b1a4eb2-ksv7j6gi/REPORT.md`.

### Remaining LigandMPNN example configurations

`main@8ca2d2fe` migrates 15 retired `_type: LigandMPNN` entries in eight
`config/test*.yaml` examples to `_type: mpnn` and `backend: ligandmpnn`.
No sequences, scientific parameters, mutation budgets, weights or stage
choices were changed. Before migration, the actual public `--explain` for
`config/test_af2.yaml` exited 2 with the expected old-entry migration hint.
After migration the public CLI `--explain` exited 0 for all eight examples
and displayed the selected Mutator as `mpnn` with `backend="ligandmpnn"`.
The host was f101, using
`/xcf26/zpzeng/miniconda/envs/alphafold3/bin/python` (OmegaConf 2.3.0),
`PYTHONDONTWRITEBYTECODE=1`; no models or GPU were run.

The exact command pattern, from the checked-out repository, was:

```bash
rtk proxy env PYTHONDONTWRITEBYTECODE=1 /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python -m astrolabe run --standalone config/test_af2.yaml --no-chdir --explain
```

The other seven checked files were `test.yaml`, `test_autodock.yaml`,
`test_autodock_gpu.yaml`, `test_ligand_bun.yaml`,
`test_predocker_condition.yaml`, `test_smiles.yaml` and `test_stages.yaml`.
Gates B4 and D1/D2 PASS for these configuration previews and the explicit old
entry error. A3/F5 are BLOCKED for model inference and end-to-end scientific
behavior of these examples; a preview is not an executed design run.

### Direct generated-source consumption on f101

`main@f1c6620d` allows the existing `GeneratedStructureSource` object to enter
the current work-item/initial source path directly, without an Evaluator
wrapper. It also rejects populated Core fields such as legacy bond or cyclic
encoding that a retained source cannot satisfy; required covalent conditions
remain rejected rather than inferred from distance.

On f101, the actual historical R14 publication was consumed by the real work
item, `.rfd4.structure` reference and `clash_pairs` Loss, without an Evaluator
invocation. Its original attempt, request and coordinates were retained;
incorrect request, attempt, step, sequence and unsupported required conditions
were rejected. The artifact's B-factor was nonfinite, so a confidence-like Loss
was not reported as available. Full commands and results:
`/tmp/astrolabe-4o9-source-f101-evidence/11_delivery.json` and adjacent
`14_actual_commands.txt`.

A1/A2/A3, B4 and F5 PASS for these specified CPU source/consumer controls.
B5/C7 remain BLOCKED for complete retirement of the old generated-structure
Evaluator, typed RFD4 production and interrupted recovery: the provided
publication does not contain their Proposal/Sample/checkpoint identities.
No new RFD4 model inference, synthetic identity or change to the original input
is claimed.

### RNA startup and rooted checkpoint path

`main@eaabfa6f` makes the generic task preflight stop requiring a
`stages.default` placeholder for the existing RNA-native workflow, while
preserving that requirement for ordinary sequence-driven workflows. It also
resolves the NA-MPNN repository interpolation against the rooted configuration
before constructing the real default checkpoint path. An RNA configuration
preview succeeded; an ordinary workflow with `stages=null` was rejected.

The original RNA Uplift task had three terminal pre-model failures. A further
attempt to retry it using the changed executable was rejected by Uplift as a
runtime change before creating an attempt; its records remain untouched.
An explicitly separate software-qualification run used the same RNA input,
seed 67101, AF3/NA-MPNN weights, precision and evaluation budget, with the
previous default `search.proposal_batch_size: 1` written explicitly. Its first
attempt failed before model use because a detached interpolation made the
NA-MPNN checkpoint path relative. After the rooted-path fix and a verified
closed prior queue, a linked technical retry reached actual AF3 and emitted
five sample-ranking rows. No child proposal or successful objective was
delivered: bivalent scoring could not find the raw result under its expected
path and the internal Score call is `OutcomeUnknown`. The native raw output
is under `raw_model_results/evaluators/alias-Alphafold3/alphafold3`, whereas
the current resolver looks under `raw_model_results/alphafold3`. This is a
diagnosed path mismatch, not proof that an arbitrary file can be substituted.

Uplift reports the outer attempt terminal/failed, while the internal Score
request remains unknown. After confirming no running Uplift tasks or held
queue resources, the two queues created for this qualification were drained
using the native `uplift queue --stop` command; both subsequently reported
`alive=false` and `resources={}` in `13_queue_closed.json`. Draining did not
reconcile the internal Score request. No retry or acceptance was performed
after the unknown result; the original owner and evidence must be reconciled
before any replay. Receipts, configuration and queue observation:
`/tmp/astrolabe-4o9-rna-parent-f101-evidence/`, run
`d3fdb4f5f2014e1ba0d5b9ff43f7c75f`, attempt
`bd62b7fe957c4f30812125e78ae14b6e`. B4/C6/D1 PASS only for the fixed
startup/path boundaries; A5/A6/C7/F5 remain BLOCKED for actual bivalent Score,
selection and unknown recovery. The proposed public RNA batch-size change is
not part of this merge and remains unqualified.

### Initializer generation capabilities

`main@91d58427` declares the currently implemented generation roles: DPLM is
sequence-only and has Initializer/Mutator adapters; RFD3 is a backbone
Initializer whose selected native structure retains its sequence; RFD4 has a
joint sequence–structure Mutator adapter requiring a matching parent structure.
Initializer configuration and factory reject undeclared roles and a post-DPLM
operation requiring coordinates. These declarations do not provide the
requested shared generator execution superclass or shared resident instances.

An actual f101 CPU DPLM-150M Initializer request, seed 17 and one 48-residue
sample, preserved 40 fixed positions and filled eight masks; sequence Loss
consumed the same output and returned WFrac 2/48. The CLI negative configurations
and actual native command/receipt are recorded in
`/tmp/astrolabe-4o9-init-f101/outputs/01_generation_capabilities/05_verification.json`.
At that commit, the separate DPLM-only Initializer plus MCMC configuration
still had an environment-pruning defect and was not covered by that canary.
RFD3/RFD4 native generation and cross-role reuse remain unverified.

**Verification limitation:** the delegated worker also wrote and ran
`03_factory_qualification.py`, a unit-style boundary check using artificial
arguments. This violated the user's prohibition on unit tests. Its result is
not used as acceptance evidence; the file is retained as the record of the
mistake. B4/F5 PASS only for the actual CLI configurations and the actual
DPLM native path; A4/B5 remain BLOCKED for the full generator/role migration.

`main@cbb6bcb9` subsequently fixes the persisted-config owner to retain DPLM
defaults when the normalized Initializer needs DPLM, even if the stage enables
only MCMC. With the same 48-aa input, seed 17, original 150M weights and CPU
settings, the actual public CLI changed from a pre-model missing-default error
to one native sample and WFrac 2/48. A real non-DPLM CLI control still pruned
the DPLM defaults. No DPLM Mutator alias was added. B3/C6/D1/D2/F5 PASS for
these actual CLI paths; cross-role resident reuse is not established. Exact
commands, outputs and the retained failed attempt:
`/tmp/astrolabe-4o9-init-f101/outputs/02_dplm_initializer_dependencies/08_acceptance.md`.

## 2026-12-06 · Biohub ESMFold2.1 (Astrolabe-7xn)

The existing `esmfold2` evaluator now defaults to Full, not the Fast checkpoint or
the legacy exact kit. Biohub [esm v3.5.1](https://github.com/Biohub/esm/releases/tag/v3.5.1)
owns the staged native forward and decode; the six 2.1 shards include ESMC. Only
the CCD dictionary comes from the original release. Explicit 2.0 IDs and the two
paper reproduction presets retain the old model identity. Source, environment
and offline selection are documented in [third-party environments](third_party_envs.md).

**Evidence.** Baseline `3fbc4708`; f101 RTX 3090, esm 3.5.1, Torch 2.11.0+cu126,
Transformers 5.16.0. Evidence root `R=/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-7xn`.
`03_evaluator.yaml` specifies two fixed single-chain states (20 and 12 residues),
task seed 17, one loop, two sampling steps and one sample per state; it does
not specify a model name. The run used the version-pinned Full snapshot and
local CCD, with Hub networking disabled. The separate direct Uplift check used
the same 20-residue input, seed 17, one loop, two steps and **two** samples.
These are interface checks, not a quality or numerical-equivalence benchmark.

| Gates | Status and exercised boundary |
| --- | --- |
| B1, B3, F1 | PASS: existing evaluator registry, subprocess runner, installer catalog and Uplift pool retained. The explicit model ID selects the native implementation; no second design loop. Git source pin and checkpoint revisions are distinct. |
| A1, A2, B4, B5, C6 | PASS for Full proteins and sample/state binding: `uplift run astrolabe --input "$R/03_evaluator.yaml" --output "$R/10_evaluator" --config "$R/04_host.json" --hosts local --backend local --devices 0 --gpu-admission-wait no-wait` used the a13 application profile `16_profile.json` and the isolated model interpreter. One delivered task, two structures. CPU native preparation additionally exercised a two-chain MSA and SEP; Fast rejected supplied MSA before daemon creation. The old exact kit does not serve 2.1. No new molecular input capability is claimed. |
| D2, D6, D7, F4 | PASS for effective defaults, local execution and provenance: `astrolabe run --standalone "$R/03_evaluator.yaml" --print-config --dry-run` selects Full 2.1, whereas `-t paper/evaluate_esmfold2` selects 2.0. The delivered native provenance records 1/2/1 for A and B. `python scripts/installation/asset_prefetch.py --software esmfold2 --hf-cache PATH --dry-run` selects six shards, index, config and the separate CCD. |
| E7, F5, G1, G4 | PASS for the above real GPU routes. `uplift catalog OUT --format json` and `structset ingest uplift OUT --managed --batch BATCH` → `structset scores list BATCH --by-structure`: `evaluator-full-2-1` has two structures and ten measurements; `direct-full-2-1` has two structures and eight measurements. Public receipts: `R/19_direct_tasks.json` through `23_direct_scores.json`, `R/29_eval_tasks.json` through `33_eval_scores.json`. No queued runs. |
| F3, G2, G3, G5 | PASS: the Astrolabe canary kept the same input and run ID through two terminal failures. Its first application interpreter lacked jsonschema; the next attempt received a daemon write error because a relative result path was interpreted under the read-only source checkout. The native process exited and Uplift reported no live, unknown or delivered task before explicit retry. The client now resolves output paths before both dispatch modes. Success: attempt `67e013af5ff242a497e18d23373a6de6`; all three attempts remain in `R/29_eval_tasks.json`. They are one task, not replicates. Owned paths only; `git diff --check` clean. |
| C1, D5 | BLOCKED beyond this scope: this run does not measure load count across separate daemon requests, and the full container bootstrap was not rebuilt. Actual inference used a fresh model environment and the existing a13 application image. |
| F6, G6 | PASS for disclosure: Fast has a distinct checkpoint and offline asset preflight; the above GPU receipts are Full only. Legacy 2.0 GPU replay, all remote deployments and speed/accuracy comparisons were not exercised. No production job or saved paper baseline was migrated. |

**Integrated entry points (F2/F5/G1/G6).** The candidate was replayed onto the
concurrently consolidated local `main` without importing its previous history.
The actual `main@9f497d06` launcher ran the same two-state input in the a13
profile (`R/34_local_main.json`, run `ce7a981d286c45df97bc41e3ae800544`).
Its terminal provenance names that commit; Structset recorded both structures and
ten measurements (`R/37_main_batch.json`, `R/38_main_scores.json`). This is an
integration check, not a second scientific replicate. Uplift's final direct
`full_msa_2_1` route also delivered one structure/four measurements with the
two-row `R/39_input.a3m` and no model-path or CCD overrides
(`R/44_full_msa_catalog.json`, `R/46_full_msa_batch.json`).
The installed Uplift selected pinned local assets (`R/41_installed_doctor.json`,
`R/43_global_preview.json`); [custom_scripts PR 18](https://github.com/Molaison/custom_scripts/pull/18)
was merged without publishing unrelated local commits. Fast inference was not
attempted with an incomplete snapshot; it requires a complete existing Fast
snapshot. No further weights were downloaded after the user's clarification.

### DPLM Initializer and Mutator execution owner

`main@c45641d7` reuses the Initializer's DPLM daemon for the selected DPLM
Mutator only when both explicitly use CPU and match on native model, paths,
sampling parameters, timeout, cache and subprocess environment. Other
configurations keep separate owners. An Initializer lease transfers the sole
cleanup responsibility to the Mutator; a failed cleanup is not automatically
repeated by a second owner. No model, generation loop or sample bank is copied.

The actual f101 CLI with the original 48-aa/8-mask input, DPLM-150M weights,
seed 17, 500 iterations and temperature 1.0 made two distinct requests on
one model process. Against the prior two-process baseline, Initializer and
proposal records matched after removing only request/model/PID identities;
the composition RNG record and native seeds matched. A separate actual control
with Initializer temperature 1.0 and Mutator temperature 0.9 used two distinct
model processes, as required. The final matching control was also executed
on the subsequently published `main@6efbbe6a` base; it exited 0 and its model
process was no longer present after completion. The mismatch control was not
repeated after that unrelated `run.py` refactor.

Across baseline, preliminary and final controls there were six workflows and
12 native DPLM requests. These are engineering controls, not independent
scientific samples or a throughput/convergence claim. A3/B3/D1/D2/E1/F5 PASS
for the specified CPU paths; C7 and full A4/B5 remain BLOCKED for forced
failure/unknown recovery, GPU sharing and the wider generator migration.
Actual commands, sample/request identities and comparisons:
`/tmp/astrolabe-4o9-dplm-clean-integration/outputs/07_dplm_combined/03_acceptance.md`
and `/tmp/astrolabe-4o9-dplm-share-parent/outputs/05_dplm_shared_final/03_acceptance.md`.

| Applicable gates | Status and evidence boundary |
| --- | --- |
| A3 | PASS for the specified DPLM point-edit proposal, budget and recorded composition RNG; unknown-request behavior was not exercised. |
| B1/B3/F1 | PASS for this change: inspected the existing Initializer, DPLMRunner, Mutator, ResourceOwner and native receipts; no second sampling or budget owner was added. |
| C1 | PASS for two actual seed-bound requests on one CPU model ID and observed process exit; other devices and concurrent inference are not covered. |
| B4/C6 | PASS for the actual temperature-mismatch control using separate processes; failure injection and every unsupported configuration were not exercised. |
| C7/G5 | BLOCKED for unknown native requests, forced cleanup failure and interrupted resume. The baseline's lost shell handle was not reconstructed; completed native audit, output and absent model PIDs are retained instead. |
| D1/D2/D6 | PASS for the actual existing CLI, saved configuration, two request receipts and proposal output; no public knob or output schema was added. |
| D7 | BLOCKED: a clean repository-external working-directory qualification was not run. |
| E1/E2/E3/E5/E8/E9 | PASS within the declared engineering comparison: baseline and matching run retain the same input, model, seed and parameters; the temperature mismatch is a separate control, failures are not converted to observations, and no speedup or sample-independence claim is made. |
| F2/F3 | PARTIAL: the implementation branch was integrated cleanly without touching the foreign vendor edit; historical f102 worktrees remain unpruned because their owner status is unknown. |
| F4/F6/G1/G2/G3/G6 | PARTIAL: this ledger and Beads record the CPU path and open work; the shared generator hierarchy, other backends and failure/recovery behavior are not closed by this DPLM case. |
| G4 | PASS for the immediate f101 CPU execution and recorded owners; no GPU or queue was used for these controls. |
| A1/A2/A4/A5/A6/B2/B5/C2–C5/D3–D5/E4/E6/E7 | N/A to this bounded sequence-only owner-reuse change; no Evaluator, joint generator, search policy, structure delivery, benchmark or performance claim was introduced. The wider generation migration remains open. |

### Candidate-batch dry-run files (Astrolabe-4o9.8)

`main@a68bdd91` removes the experimental candidate-batch dry-run's unused
per-candidate configuration writes; normal execution and recovery still keep
their required configurations and receipts. On f101, the real CLI using
`verification/trial/composition.yaml`, two candidates and the existing a13
CPU container exited 0 on the integrated tree without creating the fresh
output root. The previous baseline wrote two configurations; the worker also
verified that preview against an existing output did not alter those files.
The preview's completed candidates and scores are simulated, not model runs.
Applicable B1/B3, D1/D2/D6, F1–F5 and G1/G2/G3/G6 pass for this bounded
change; D7 clean-room installation and other legacy retirement remain outside
this check. Commands, controls, environment and full Gate boundary:
`/tmp/astrolabe-4o9-dry-run-files-evidence/04_handoff.md`.

### Loss aggregate scope preflight (Astrolabe-4o9.6)

`main@da368fba` carries each registered Loss's `result_scope` into expression
startup validation, resolving configured aliases by their actual Loss type.
An aggregate-only term cannot be referenced as a complex-specific measurement:
`AB.WFrac` now fails before dispatch with the actionable `WFrac` spelling.
The worker checked six invalid objective, derived-expression, gate and best
references, plus alias collisions and a valid object-scope preview. A real
seed-17 sequence-only run retained all five baseline CSV rows and real zero.
After integration on f101 a real invalid CLI returned 2 and the valid original
input completed its initial candidate and four proposals. CPU only; no native
Evaluator or multi-producer aggregation was qualified. Applicable A5, B1/B3,
D1/D2, F1–F5 and G1/G2/G3/G6 pass for this scoped change; the larger Loss
and multi-Evaluator tasks remain open. Commands, controls and Gate boundaries:
`/tmp/astrolabe-4o9-loss-scope-f101/outputs/01_loss_scope_preflight/02_verification.json`.

### Ordinary Mutator occupancy (Astrolabe-4o9.3)

`main@50e412dd` protects sites already edited by earlier Mutators before later
sampling even when visibility is omitted. It retains the existing visibility,
Segment lock and budget owners. On the real CPU CLI, same seed 17 and budget 2,
an MCMC → XMix overlap changed from one shared-site edit to two distinct edits;
the shared Segment remained synchronized across A and B. Explicit true/false,
non-overlap, MCMC/MCMC and three rejected-step controls passed against the
baseline; the integrated main reproduced the two-edit result. A3, B1/B3,
D1/D2, E1/E5 and F1–F5 pass for these paths; C7 recovery and other native
Mutator families remain unqualified. The altered conflict draw is intentional,
not a claim that the original RNG trajectory is identical. Commands and gates:
`/tmp/astrolabe-4o9-mutator-occupied-evidence/11_delivery.md`.

### Shared sequence sampling (Astrolabe-4o9.10)

`main@43324193` extracts one per-position sequence sampling owner for the
Initializer `aa_set`/`x_mix` and XMix Mutator; selection, RNG, budgets and
validation remain with their existing callers. Six actual fixed-seed CPU CLI
baseline/current pairs retained initialization, proposals, RNG and complete
Trial output; `aa_set` and explicit XMix zero intentionally retain different
RNG consumption. The combined main also completed a real XMix-0.8 proposal
workflow. A3, B1/B3/B5, E1/E5/E8 and F1–F5 pass for these CPU paths; native
RFD3/RFD4, GPU and interrupted recovery are not qualified. Commands and
boundaries: `/tmp/astrolabe-4o9-initializer-sampling/outputs/01_shared_sequence_sampling/07_delivery.md`.

### Membrane MPNN selector configuration (Astrolabe-4o9.2)

`main@31d0a7c0` rejects simultaneously active `membrane_selector` and
`membrane_label_selectors` rather than silently ignoring one; duplicate
normalized labels are also rejected. Existing empty/null settings remain
valid. Public startup rejects conflicting, duplicate and unknown labels before
dispatch. Four real f101 CPU membrane-backend configurations used a separate
1BC8 chain C-derived 93-residue input, original weights, seed 17 and budget 2;
the mapping control matched its baseline and fixed residues remained fixed.
The integrated main repeated the real mapping proposal and conflict preflight.
A3, B1/B3/B4, D1/D2, E1/E5/E8 and F1–F5 pass for these paths; guided BL1's
missing covalent evidence, GPU and interrupted recovery remain unqualified.
Exact conditions and Gates: `/tmp/astrolabe-4o9-mpnn-label-contract-evidence/18_reproduction.md`.

### RNA confidence objective configuration (Astrolabe-4o9.11)

`main@783604b9` rejects non-null `search.objective_weights` when RNA Beam uses
`measurement: confidence`: that objective is mean pLDDT and never consumed
the weights. The actual public CLI now exits 2 with a correction before model
dispatch; absent/null weights and the existing bivalent geometry weights pass
configuration preview. Both invalid and null controls were repeated on the
integrated main. B1/B3/B4, D1/D2, E1/E5 and F1–F5 pass for this configuration
boundary only. No model was run; the prior RNA Score `OutcomeUnknown` and raw
structure path remain unresolved. Commands and Gates:
`/tmp/astrolabe-4o9-beam-config-f101-evidence/15_verification.json`.

### CPU Beam selected-resource preflight (Astrolabe-4o9.5)

`main@fbbbbe53` uses the existing selected-component manifest for isolated
Beam resource preflight; an unselected ESMFold term no longer blocks an
`evaluator: []` CPU stage. The isolated result event reports zero inference
for a no-Evaluator candidate. In the real f101 CPU CLI, seed 17 and the
original budget produced three evaluated candidates and four proposals;
candidate identities, seeds, Loss and final Beam matched the valid baseline.
Actually selecting ESMFold still requires a shared resource owner. The same
three-candidate workflow also completed on integrated main. A6, B1/B3/B4,
C6, D1/D6, E1/E2/E5 and F1–F5 pass only for this CPU boundary. GPU overlap,
concurrent inference and unknown recovery are not established. Evidence:
`/tmp/astrolabe-4o9-cpu-beam-evidence/12_delivery.md`.

### Refold preview files (Astrolabe-4o9.8)

`main@55899152` makes `posthoc refold-run --dry-run` inspect existing slots
without creating output directories, scores or lock files; an existing held
lock is reported without waiting. Execution retains the original exclusive
lock and rechecks before dispatch. Preview failures remain in CLI output and
retain step 0 rather than rewriting it as -1. A two-record real CLI preview
on integrated main returned 0 and created no output root; the baseline wrote
one score table and four locks. B1/B3/C6, D1/D6, F1–F5 and G1/G2/G3/G4/G6
pass for the preview boundary. The separate normal refold control encountered
an existing boolean configuration parsing failure before dispatch; real model
execution, receipt reuse and interrupted recovery remain unqualified. Evidence:
`/tmp/astrolabe-4o9-refold-preview-evidence/31_handoff.md`.

`main@bfd0711c` subsequently fixes that boolean parsing defect: ordinary
scalar configuration values are kept unchanged, while OmegaConf containers
still resolve as before. The same real CLI with the original sequence manifest,
seed 17 and dummy backend completed one item on the worker branch and integrated
main; reopening the worker output reused its completed receipt without another
dummy call. Explicitly enabled dynamic binding-site conditions still fail before
dispatch. This is a CPU control, not real model inference; pretrained models
and interrupted/unknown recovery remain unqualified. B1/B3/B4/C6, D1/D6 and
F1–F5 pass for this bounded configuration fix. Commands and evidence:
`/tmp/astrolabe-4o9-refold-config-evidence/09_handoff.md`.

### CPU Score worker readiness (Astrolabe-4o9.5)

`main@3a71f4a2` waits for all existing CPU Score pool residents to initialize
before candidate dispatch, while allowing their initialization to overlap model
bootstrap. A failed initializer surfaces its cause instead of letting a candidate
reach a broken pool; cleanup releases startup barriers. On f101 with two Score
workers, the original runtime completed three candidates and four proposals;
the integrated main repeated this real CPU Beam. A separate deliberately
missing-package control failed before dispatch, with no producer reservation and
workers exited. The fixed-seed results match the valid baseline. B1/B3/C6,
D1/D6, E1/E2/E5 and F1–F5 pass for these CPU startup controls; hung startup,
GPU, saturated backpressure and unknown recovery remain unqualified. Evidence:
`/tmp/astrolabe-4o9-cpu-backpressure-evidence/11_delivery.md`.

### RNA bivalent raw publication binding (Astrolabe-4o9.11)

`main@d4f8c5a3` binds the actual selected AF3 evaluator alias, Candidate ID,
and ranking-selected model/confidence publication into Scores before relocation;
the geometry consumer checks that binding, producer, publication directory and
restored structure instead of inferring the producer from a restored filename.
One independent no-wait f101 RTX3090 qualification completed the real AF3
root evaluation and geometry ScoreReceipt, including native Scores persistence
and restore. This publication is not a native SampleKey or request identity;
sample identity remains unavailable. The root objective was 1.8586804277657487
and `structure_review_pass=false`; no structural quality claim follows.

The complete Beam failed before its child candidate: the NA-MPNN checkout's
resident-patch version did not match its adapter. The new qualification run
`153ef63e345c4aa2a310ffdfe3b14b33` left proposal slot `b319920b...` unknown;
the earlier run `d3fdb4f5f2014e1ba0d5b9ff43f7c75f` retains its own unknown
Score slot `bc21a071...`. The same slot string in the new Runtime is a distinct
rooted request, not reconciliation of the old one. Neither unknown was
retried. A2/B1/B3/C3, D1/D6, E1/E2/E3/E8 and F1–F5 pass only for the actual
root path; C7 and full Beam remain blocked. Commands, resource and evidence:
`/tmp/astrolabe-4o9-rna-raw-binding-evidence/31_delivery.md`.

### RFD3 planned sample selection (Astrolabe-4o9.10)

`main@b83814c0` validates the RFD3 batch counts and selected zero-based index
before constructing a native runner. With an explicitly known diffusion batch
size, the bound is the requested `n_batches * diffusion_batch_size`; actual
output count is still checked after generation. `main@d56e3f69` removes a
duplicate startup check on unresolved interpolation text and uses the resolved
configuration owner's validation instead. Real CLI preview on integrated main
accepted a valid interpolated index and rejected an index outside one planned
sample. The runner's bound was inspected in the original source, not proven
by GPU inference; no new RFD3 role or model output was qualified. B1/B3/B4,
D1/D2 and F1–F5 pass for these startup paths. Evidence and all controls:
`/tmp/astrolabe-4o9-generation-role-contract/outputs/02_rfd3_interpolation/12_verification.json`.

### Native MPNN entropy cutoff (Astrolabe-4o9.3)

`main@4759aed4` implements optional per-alias cutoff using genuine native
sampling-probability entropy `-sum(p*ln(p))` in nats; null disables it.
Only independently editable sites strictly above the cutoff are excluded;
missing or unqualified distributions and unsupported backend/mode combinations
fail explicitly. On real f101 CPU ProteinMPNN probabilities for 1BC8-derived
93 aa, seed 17 and budget 2, H(A1)=0.21515673867968066 and
H(A2)=1.3318024868956586 nats; cutoff 0.25 kept A1 and excluded A2 in both
ordinary and batch entry paths. Equality and one-float-step-below boundaries
were checked, and LigandMPNN, SolubleMPNN and native MembraneMPNN real CPU
weights were also exercised. The integrated main repeated the actual 0.25
batch proposal. No-distribution and unqualified modes fail before dispatch.

`main@f2dd4c0d` preserves old sampling control and RNG consumption at near-zero
probability while reporting and filtering by true nats entropy. On one real
low-temperature ProteinMPNN case, the uncorrected conversion changed choice
calls from 35 to 34 and changed the proposal; the fix restored 35 calls and
the baseline proposal. This does not prove all backends or full RNG state.
A3/B1/B3/B4, D1/D2, E1/E5/E8 and F1–F5 pass for these CPU controls. Actual
indivisible joint samples with qualified per-site distributions, GPU and
recovery remain unverified; they are not exposed as qualified capabilities.
Full commands, failures, environment and Gates:
`/tmp/astrolabe-4o9-entropy-evidence/08_delivery.md`.

### Complete-plan rejection weighting (Astrolabe-4o9.9)

`main@2434325e` records classified deterministic rejections and actual parent
assessment/revision, stage, alias and complete sequence plan in the existing
DecisionState. `main@df08f045` connects the existing sample choice to weights
`exp(-decay*n)`, disabled by default. Enabling requires explicit positive finite
decay and a positive window of completed scored mutation decisions. Only
matching deterministic rejections contribute to `n`; stochastic rejections
age the window but do not increment it. A new parent does not inherit the old
parent's count. Existing request and sample index are recorded without inventing
a SampleKey. One batch freezes its history and resumes through its existing
supply cursor; no candidate is redrawn or budget trimmed.

The qualified configuration is deliberately narrow: ordinary trajectory,
one MCMC or XMix alias, `pool`/`realized`, at least two concrete sequence samples;
unsupported distributions, joint structures, multi-alias, prefetch and search
modes fail explicitly. Real seed-29 CPU controls verified unchanged default-off
CSV and Python/NumPy/Torch RNG, an enabled batch with n=[3,0,3,3] at decay=0.7
and window=3, exclusion of 12 random Metropolis rejections, parent reset and
checkpoint/cursor recovery after a committed step. Integrated main completed
the same enabled 13-step real CLI input. A3/A6, B1/B3/B4, C6/C7, D1/D2,
E1/E5/E8 and F1–F5 pass only for these paths; GPU, multi-alias, structure/joint
and hard-crash unknown recovery remain unqualified. The canary attempt
`58de7ea1...` remains unknown after an earlier mapping failure; it was not
retried. Full conditions, commands, gates and evidence:
`/tmp/astrolabe-4o9-rejection-decay-selection-evidence/11_handoff.md`.

An independent review subsequently identified an empty-proposal boundary:
enabled weighting rejected zero mutation budget or a legally empty Selector.
`main@7d04e661` preserves the existing empty Draw without constructing a
weight selector; infeasible nonempty proposals still fail through their owner.
Real CPU CLI controls reproduced both original failures and confirmed zero
native proposal calls, retained empty-Selector warnings, unchanged Decision
rows and RNG versus the old disabled path. The original enabled/nonempty and
committed-step resume controls also passed. A separate reviewer examined the
actual receipts and call path; integrated main repeated a zero-budget enabled
13-step run, exit 0. A3/A6/F5 pass for this boundary; multi-alias, joint,
cross-stage and unknown recovery remain unqualified. Commands and evidence:
`/tmp/astrolabe-4o9-empty-proposals-evidence/03_handoff.md`.

### DPLM-only generator execution contract (Astrolabe-4o9.10)

`main@e0096e8b` introduces `NativeGenerator` and routes DPLM's existing
`design_proposal_bank` through a typed request and one native dispatch. The
existing DPLM owner retains its model, RNG, sample selection, budget and
cleanup. RFD3/RFD4 execution and role declarations remain unchanged. A first
broader patch that also rerouted RFD3/RFD4 was withheld after independent
review because neither new path had native qualification; the DPLM-only
replacement was independently reviewed against the actual artifacts.

On f101 the original 48-aa input, 40 fixed residues, DPLM-150M weights,
seed 17, 500 iterations and CPU completed one Initializer and one Mutator
request in the same model process. Against the prior real workflow, products
matched after excluding only native request/model/PID identities. Integrated
main repeated the actual two-request workflow from an external working
directory; proposal status, initial sequence, candidate sequences and
composition RNG matched the reviewed execution. A3, B1/B3/B5, C1, D1/D6/D7,
E1/E2/E3/E5/E8 and F1–F5 pass only for this CPU path. RFD3/RFD4 new-role
dispatch, GPU, hard-crash and unknown recovery remain unqualified. Evidence:
`/tmp/astrolabe-4o9-dplm-generator-contract/outputs/01_dplm_contract/06_acceptance.json`.

### RNA final summary and original-record recovery (Astrolabe-4o9.11)

The independent no-wait run `18dfbc6cbbf2448bb67d19971f39680d` recorded two
completed evaluations but failed at final summary with `NameError: af3_conf`;
Uplift delivered no task and Structset received no structures or measurements.
`main@383928fa` reads the sample count from the existing validated merged AF3
configuration instead. The real original configuration preview reports five
samples and two evaluations, but the affected final-summary path has **not**
completed on the fixed source; the code change is partial, not an end-to-end
qualification.

Native resume correctly rejects the changed source identity before dispatch.
The original checkpoint has eight completed calls and a drained two-member
frontier, but `rna/prepared/v1` did not persist independently verifiable
original config/source/asset manifests, and the Scores did not persist native
request/sample and selected-prediction bindings. A real read-only finalization
attempt explicitly rejected export without creating output; ranking files are
not a substitute for the missing committed identities. The original Uplift
failure and all unknown fences remain unchanged. D1/F5 and full finalization
remain BLOCKED for the fixed final-summary behavior; the original record's
provenance cannot be recovered by inventing bindings. Evidence:
`/tmp/astrolabe-4o9-rna-summary-config-evidence/26_finalization_delivery.md`.

### Composed membrane label validation (Astrolabe-4o9.2)

`main@92f5e1cc` validates the merged MPNN defaults and alias configuration:
an explicit `membrane_label` requires a single `membrane_selector` and cannot
be combined with per-label mappings. Those three label fields are routed to
the adapter even when they originate in the defaults layer. `main@71294217`
allows the inherited `entropy_cutoff: null` in guided mode; non-null cutoffs
and other unsupported guided options still fail before dispatch. An independent
review examined both diffs, saved effective configuration, original BL1
constraints and native controls; it found no integration-blocking defect.

The worker's real CPU 1BC8-derived 93-residue, seed-17, budget-2 controls
exercised both cross-layer directions and changed only A2 D→S; integrated main
repeated one actual native proposal with that result. The original guided BL1
CLI still fails at its required covalent-source guard, before model sampling;
no bond was inferred or input changed. A3/B3/B4/C6, D1/D2, E1/E2/E3/E5/E8 and
F1–F5 pass only for the recorded configuration/CPU paths; full guided execution,
GPU and unknown recovery remain blocked. Evidence:
`/tmp/astrolabe-4o9-mpnn-followup-evidence/39_handoff.md` and
`/tmp/astrolabe-4o9-guided-null-evidence/15_handoff.md`.

### CPU Score startup deadline (Astrolabe-4o9.5)

`main@f485a95c` plus `main@97142f5b` add an optional CPU Score startup
deadline. Omitted or null leaves the prior unbounded-wait behavior unchanged;
an explicit positive deadline is an execution setting, excluded only at
`search.execution.score_startup_timeout_s` from scientific identity. For the
unqualified root Score-only path, an explicit deadline fails before dispatch.
The deadline does not interrupt synchronous GPU bootstrap or bound the whole
CLI. Cleanup targets only this Score pool's resident processes and reports
unresolved cleanup; it does not claim to terminate descendant processes.

An independent reviewer first rejected the initial patch because its default
and scientific identity would break legitimate resume; the author corrected
both issues before integration. Actual CPU controls paused initialization for
32.933 seconds with the deadline disabled, then continued the same process;
an explicit 20-second deadline stopped before candidate dispatch. Completed
same-source runs resumed with the deadline disabled, 120 and 240 seconds while
eight Runtime record identities/statuses/results remained unchanged. A real
old-writer run passed the specific config comparison but remained blocked by
the existing control/trial/codec identity guard; no old record was rewritten.
Full GPU overlap, child-process cleanup and unknown recovery remain unqualified.
The review found that `28_inspect_revision.py` overwrites its JSON output and
must not be described as read-only; `22_null.log` is an actual CPU run, not
only a preview. Evidence and full Gate boundaries:
`/tmp/astrolabe-4o9-pipeline-recovery-evidence/36_review_corrections/32_delivery.md`.

On integrated `main@04a8231f`, the same 13-residue seed-17 CPU configuration
completed three evaluations and four proposals with an explicit 120-second
deadline; completed-run resume with only that execution deadline changed to
240 seconds returned the same evaluation and proposal counts and scores.
Input and output are under
`/tmp/astrolabe-4o9-pipeline-recovery-evidence/36_review_corrections/37_integrated_main`;
the commands reuse `15_cpu_task.yaml` and the existing a13 container with
`/xcf26/zpzeng/gitrepo/Astrolabe` bound as `/work`, first running with
`+search.execution.score_startup_timeout_s=120`, then the same output with
`search.resume=true` and the deadline set to `240`. This is a CPU
completed-resume control, not GPU or interrupted-recovery qualification.

### Declared covalent sources for guided proposals (Astrolabe-4o9.2)

`main@f10a32ce`, `7cfc3fa7`, `561408eb`, and `4ae1e373` bind the
explicitly declared chemical topology, original coordinates and USER_CCD to
the retained structure source. Required declarations are preserved; unsupported
optional declarations and non-integral residue numbers fail before dispatch.
Startup and the consumer verify the approved inputs, including removal of an
already approved declaration. Bonds are never inferred from distances. The
guided MPNN consumes a protein projection; this does **not** mean the neural
network conditions on the bond graph.

An independent review identified three initial P1 failures; the author fixed
them and the reviewer rechecked the final version. On integrated main the real
BL1 CPU proposal, seed 20261118, completed two 20-sample rounds and 61 edits;
initial/final sequences, budget, seed, telemetry and status matched the frozen
reviewed run. Cys13 and the ZBV ligand were preserved. The actual model request
is a software qualification, not an additional scientific observation. Source
identity, original CCD, negative startup/changed-input controls and detailed
limits are recorded in
`/tmp/astrolabe-4o9-declared-covalent-evidence/45_independent_recheck.md`;
the integrated run is under `runs/50_integrated_main` in the same evidence
directory. Full resolved-config capture, general search/recovery, RFD4 and GPU
remain unqualified; historical inputs and prior failures are retained.

**Known main regression:** the current startup guard also rejects a retained
structure with `cyclization.signal_mode: none`, even when the cyclization
configuration is used only to measure Loss and emits no prediction condition.
The original 9TP Loss input in
`/tmp/astrolabe-4o9-loss-cyclic-finite-evidence/02_input.yaml` demonstrates
this. A candidate fix exists as `d4bcf888` on
`codex/4o9-measurement-only-cyclization`, but is not merged pending independent
review of the condition and authorization boundaries. On that branch the real
9TP run produced the same CSV as the valid baseline; a `both` signal and a
per-bond `both` override remained guarded, and the original BL1 declared bond
passed its proposal-only preflight. These controls do not qualify general
search or recovery for declared bonds.

### Realized mutation plans and slot files (Astrolabe-4o9.3, .8, .9)

`main@e2edde3c`, `2ad4ee0b`, `361e88b8`, and `d67dcef7` materialize
per-alias plans before composition and bind the pre-update entropy gate to
the actual sampling probability row, measured in nats. Draw metadata follows
the selected attempt even when candidates deduplicate; committed argmax edits
are distinguished from probability-row draws. Entropy is not inferred from
unrelated scores or sequence composition. Review and fixed-CPU evidence:
`/tmp/astrolabe-4o9-a-preupdate-evidence/51_independent_review.md` and
`49_handoff.md` in that directory.

The same batch stops creating `proposal_steps/slots/<slot_id>.json` while
retaining the in-memory slot state, checkpoint, and existing supply, step,
prefetch and readiness receipts. Terminal slot records are no longer retained
as a full per-slot JSON history; those other receipts are not exact substitutes.
Historical files were not deleted. Independent review of the removed output:
`/tmp/astrolabe-4o9-a-preupdate-evidence/58_slot_handoff.md`. The integrated
main real CPU composition run at
`/tmp/astrolabe-4o9-sidecar-evidence/07_integrated_main` reproduced all five
score rows of the prior run and created neither the old mutation proposal
directory nor a slot directory. The reviewed recovery used a completed step
with no active slot; active prefetch, hard-crash, unknown, other backends and
joint sequence–structure recovery remain unqualified.

### Proton declared fixed mask (Astrolabe-4o9.1)

`main@e185e0aa` installs the existing mask-preserving adapter at the Proton
daemon boundary and makes preservation the runner and preset default. In the
actual native parser diagnostic the declared editable set stayed at 46 of
120 binder positions instead of incorrectly expanding to 120; the original
fixed position 51 remained fixed. One original Proton request completed but
made zero sequence edits, so this is not evidence of a nonzero-edit trajectory.
No energy or Score-reference interface is enabled by this change. The
independent review and input/command evidence are in
`/tmp/astrolabe-4o9-public-score-reference-independent-review/01_review.md`
and `/tmp/astrolabe-4o9/public-score-reference/outputs/01_public_scores/35_handoff.md`.

### Finite cyclic Loss parameters (Astrolabe-4o9.6)

`main@13dcd0c9` rejects non-finite sigma or margin in four cyclic-closure
Loss methods before measuring the corresponding Loss. Previously `sigma=nan`
could produce a false score of 1.0. The reviewed real 9TP coordinate control
preserved six Loss values and all 26 CSV fields for valid parameters; each of
12 NaN/positive-infinity/negative-infinity cases failed without a score CSV.
These checks ran on the pre-commit worktree; the independent reviewer verified
the final one-file diff and retained evidence at
`/tmp/astrolabe-4o9-loss-cyclic-finite-review/01_independent_review.md`.
Two integrated-main reruns could not start: the container launcher failed its
mount and Python runtime setup before entering the application. Therefore no
integrated-main run is claimed for this change. Validation still occurs at Loss
consumption, not necessarily before a predictive model is loaded; startup
preflight remains pending.

### Evaluator release confirmation and stage placement

`codex/evaluator-cpu-gpu-stage-final` extends the evaluator owner lifecycle so an
unconfirmed stage-lease or capacity-reservation finish quarantines the owner and
keeps the broker fence, with release phase and exception type in the lifecycle.
The response remains a known resource-release failure rather than inference
`outcome_unknown`; future requests are refused before broker admission until the
owner is torn down and rebuilt. The lease exposes its finish-confirmation state;
the owner does not retry an unconfirmed finish. A paired CPU fake-lease control
exercises stage and capacity failures, normal release, known inference failure,
and refusal before new admission; the existing CPU stage replay retains the
unknown-Pending-capacity control.

The execution overview now distinguishes the generic three-stage contract from
AF3's CPU `host_prepare`, device upload/infer/materialize, and CPU
`host_finalize`. `OwnedModelDaemon.request` also supplements any `Mapping`
result without mutating it unless new response metadata must be added. CPU
controls: [`01_cpu_stage_replay.py`](../verification/evaluator_unification/cpu-gpu-stage-release/01_cpu_stage_replay.py)
and [`02_broker_release_control.py`](../verification/evaluator_unification/cpu-gpu-stage-release/02_broker_release_control.py).

**验收记录（2026-12-06；限定为 CPU 控制回放）。** 输入为合成 CPU
`EvaluatorStages` 请求（分别让 `infer`、`evaluation_host_memory` 的 finish
丢失确认）、已知推理异常、以及不可变成功/失败 `Mapping`；环境为 worktree
`/tmp/astrolabe-evaluator-cpu-gpu-stage-final`、Python 3.12.12、无 Torch/NumPy、
无 GPU。命令（均 exit 0）：

```sh
PYTHONPATH=$PWD /xcf26/zpzeng/.local/bin/python3.12 verification/evaluator_unification/cpu-gpu-stage-release/01_cpu_stage_replay.py
PYTHONPATH=$PWD /xcf26/zpzeng/.local/bin/python3.12 verification/evaluator_unification/cpu-gpu-stage-release/02_broker_release_control.py
```

| ID | 结论 | 结果与范围 |
| --- | --- | --- |
| B1 | PASS | 复用 `model_execution.py`、`runtime/admission.Lease`、`OwnedModelDaemon.request`；未建第二套 owner。只在本授权 worktree 检视/修改，其他 worktree 未触碰。 |
| C1 | BLOCKED | CPU 回放覆盖同一 fake owner 的不同请求输入/回执；未加载真实常驻模型，故 load-count、worker identity 与真实 daemon 生命周期未验。 |
| C2 | BLOCKED | 受控单请求生命周期和隔离后拒绝通过；真实 bounded-queue 并发、取消/超时与完整资源回收未运行。 |
| C7 | BLOCKED | unknown Pending 保留容量、不重试及 release-unconfirmed fence 由 CPU double 覆盖；无真实 broker 断连、进程恢复/分布式恢复。 |
| F1 | PASS | 变更留在现有 admission、evaluator owner 与 daemon response 三个权威调用点。 |
| F2 | N/A | 本任务未创建、集成或退役 branch/worktree；既有其他 worktree 均保持不变。 |
| F3 | PASS | 变更仅限三处 owner 代码、三份相关文档及本目录的编号回放/日志；提交前检查 diff/status。 |
| F4 | PASS | 文档区分通用 stages 与 AF3 CPU host hooks；链接指向存在的文件与章节；release 错误明确不等价于 scientific `outcome_unknown`。 |
| F5 | PASS（限定） | 实际入口 CPU 控制回放通过；不声称原生 broker、GPU 数值、吞吐或科学等价性。 |
| F6 | PASS（限定） | 本次实现闭合；真实 broker/GPU 生命周期作为待验边界保留，不以控制回放宣称通过。 |

结果日志分别保存在 `verification/evaluator_unification/cpu-gpu-stage-release/`
的 `01_cpu_stage_replay.log` 和 `02_broker_release_control.log`。第二个回放特意
模拟旧 CPU context manager 吞掉 release 异常，验证 owner 仍从 lease 状态恢复
`BrokerClosed`、隔离且不重试；另直接调用原生 `Lease.__exit__` 验证其保留
`finish_error` 并传播异常。以上是受控代码路径证据，不是 broker/GPU 资格认证。

## AF3 SIF final GPU capacity check (2026-12-07)

**BLOCKED：GPU0、GPU1 均不满足原定 20 GiB 即时准入条件；本次没有启动 AF3。**
2026-12-07 22:31:55（Asia/Hong_Kong），f102 的一次 `nvidia-smi`
检查得到以下结果。显存数据是检查时的快照，不代表持续可用容量。

| 物理设备 | UUID | 空闲 MiB | 已有计算进程 PID / 显存 MiB | GPU 利用率 |
| --- | --- | ---: | --- | ---: |
| GPU0 | `GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192` | 7,907 | 261876 / 16,210 | 97% |
| GPU1 | `GPU-30d927cc-acb0-e77b-3b40-57758b615824` | 7,907 | 264631 / 16,210 | 95% |

两卡均为 RTX 3090，报告总显存 24,576 MiB。每卡空闲容量距原定
20,480 MiB 尚差 12,573 MiB，且均有冲突计算进程。因此未选择设备，未调用
canary、容器、模型加载或 runtime admission；没有排队、等待、抢占、增加预算
或重发。没有新 AF3 forward、OOM 或 unknown issued work。

证据目录（`E`）：
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-sif-7bf9fa4d/20261207T120453Z/final_gpu_20261207T143155Z`。
`E/01_gpu_snapshot.*` 保存本次实际检查命令、exit 0、GPU/进程 CSV
及采集限制；工具合并 stdout/stderr，未单独采集 stderr。
`E/03_resource_decision.json` 记录不派发决定、冻结条件和四个未启动样本。
未伪造 native `admission.jsonl`、canary exit 或 `core_evaluation.json`。

冻结对象与原始证据：

- SIF：同一父目录 `04_rebuild/astrolabe-af3-7bf9fa4d.sif`，
  4,230,955,008 bytes；镜像源码 `7bf9fa4dd10b74607e2a87a0263275968851a728`。
- 指定工作树：`/tmp/zpzeng/worktrees/astrolabe-sif-clean`，实际 HEAD
  `3b073bc35db47faa1f9ab4ee49f392a420a3d90e`；较镜像源码仅增加既有验收文档。
- 原配置 `config/af3_explicit_core.yaml`，输入序列 `ACDEFGHIKLMNPQRSTVWY`，
  RNG seeds 17/18，每 seed 2 samples，1 recycle，单卡单请求、20 GiB、no-wait。
- 原权重 `/xcfhome/pubdata/folding/alphafold3/models/af3.bin`。
  原镜像环境 `XLA_PYTHON_CLIENT_PREALLOCATE=false`；本次未启动容器，
  未设置外部 `PYTHONPATH`、overlay，也未使用网络、Slurm 或 pytest。
- `E/02_*` 留存原配置及前次命令/环境引用；标为 `not_executed` 的命令本次未执行。
  既有 build/clean import/CPU PASS 引用同父目录 `05_final_acceptance`，本次未重验，
  不计入 GPU 结果，也不混入旧镜像的 partial-forward 记录。

本次计划 4 个样本，完成 0，科学失败样本 0，未启动/缺失 4，排除 0；
已派发且终态 unknown 的请求为 0。seed 17 与 seed 18 各两个样本均未执行，
实际 runtime sample 坐标与分数未产生。新增结构 0、带分数样本 0；
没有可供读取的 `core_evaluation.json` 或可供 Structset 入库的新交付。
本次新增 GPU allocation、job、lease、常驻模型进程均为 0，无遗留等待任务。

| 适用 ID | 状态 | 实际证据与边界 |
| --- | --- | --- |
| C3 | BLOCKED | `E/01_gpu_snapshot.*`：两张卡均不足 20,480 MiB 且有计算进程；未启动 native admission。 |
| E2, E3, E8 | PASS | `E/03_resource_decision.json`：四个计划样本完整保留，冻结镜像/配置/seed/预算及前次证据可追溯；不混批、不虚构科学结果。 |
| E7 | BLOCKED | 本次未派发，无结构/分数可交付或入库；未创建空 batch 冒充结果。 |
| F1, F4, F6 | PASS | 沿用 `Astrolabe-5nt` 与本 ledger；CONTEXT 导航、证据、未验边界和下一依赖一并更新。 |
| F2 | PASS | 既有 `codex/sif-clean-v2` 继续 active，保留原 HEAD；仅验收记录提交本地 main，不合入未验收 SIF 实现。 |
| F3 | PASS | `git diff --check`、本次两份文档的 scoped diff；SIF/运行产物不入 Git，原有 `vendor/protenix` 改动保持不变。 |
| F5 | BLOCKED | 实际 `nvidia-smi` 资源检查完成；四样本真实 AF3/GPU、坐标及分数验收未运行。 |
| G4, G5, G6 | PASS | 无等待/抢占/重发、零派发和零 unknown；BLOCKED 与未执行结果分开记录。 |

全部清单 ID 的适用性、命令、输入、环境、状态和限制见
`E/05_engineering_acceptance.tsv`；文档检查及提交回执同存 `E`。
未涉及实现修改、性能比较、模型替换、故障恢复或独立结构分析的条目标为 N/A，
不将本次资源检查升级为安装或科学验收通过。

持久 owner：`Astrolabe-5nt` / SIF acceptance integrator。完整 GPU 验收仍 BLOCKED。
后续需另获授权，且 GPU0 或 GPU1 即时空闲至少 20,480 MiB、无冲突进程时，
才可执行一次相同 SIF/配置/权重/seed 的四样本 canary，核对真实样本坐标、
结构和有限分数。此次授权在本次资源检查停止；未留下自动重试或后台监控。

## AF3 self-contained SIF runtime (2026-12-07; Astrolabe-5nt)

The shared image runtime remains unchanged. The OwnedAF3 child service is configured to
launch /opt/af3-runtime/bin/python, a --system-site-packages venv with only
hash-locked Triton 3.1.0 overlaid. Runtime preflight checks the exact lock and
the SIF import probe starts both interpreters with PYTHONPATH and PYTHONHOME
removed. Partial images export `ASTROLABE_AF3_PYTHON` only when the image-owned
interpreter is executable. Child-library discovery includes the venv and base
interpreter sysconfig paths without resolving away the venv invocation path.

The canary resolves Apptainer/Singularity explicitly, reports missing engines
through argparse, and validates the unique newly created numbered run directory.
Its README requires the device UUID; its AF3 scientific settings are unchanged.
Behavioral regression coverage exercises real symlink venvs, child-environment
sanitation, OwnedAF3 and NativeAF3Runner consumers, the cross-interpreter mode
fence, full/shared-only runtime checks, and reused output roots. The lifecycle
and native build suites run with these cases: **21 passed**, exit 0. Regression
repair also materializes a disposable unstructured mutator config before merging
derived fields, avoiding an inherited OmegaConf struct-mode rejection.

**Outcome: implementation, native build and isolated CPU/import acceptance PASS;
complete AF3 GPU canary FAIL.** Implementation commit: `5be054a0` on retained
active branch `codex/sif-clean-v2`; baseline
`235ff25b83757b2740eb8587655df1669e02fe5f`. Native build owner remains
`scripts/install.py -> scripts/containers/apptainer_build.py ->
container/Astrolabe.af3.def`. The first installer attempt failed during host CPU
dependency bootstrap before Apptainer started. Linked attempt 2 used existing host
Python 3.12 only for installer startup and completed with exit 0. The image owns
Python 3.11.14, JAX/JAXLIB 0.4.34, shared Torch 2.7.1/Triton 3.3.1 and AF3 Triton
3.1.0. No runtime Python dependency is supplied by the installer interpreter.

Evidence root (`D`):
`/xcf26/zpzeng/.gh_container/astrolabe-af3-selfcontained-20261207`.
Target image (`SIF`):
`/xcf26/zpzeng/.gh_container/images/astrolabe-af3-selfcontained-20261207.sif`.
Size: 4,229,672,960 bytes; SHA256:
`c431ec38bdfeed8097d56fbeb7b62a7d7c9e30876a2f56286bd9be3ca0297693`.
The native `SIF.build.json` records context SHA256
`febe89e154b4cdeaf4ef0de5e5b234fc9b3e2cfea974e1c4909bdb4408870394` and
definition SHA256
`8a498ad5c8f2c22b6b3c4207f313e50689d2602453f1cfc587433c7b5a8d9f31`.
`D/14_image_source.json` verifies ten image-owned runtime/config files against
`5be054a0`. The external canary wrapper includes the separately committed
host-PID/lock and writable HOME/cache fixes `17f832d6` and `417d3caa`; its frozen
bytes and source HEAD are recorded in `D/09_canary_result.json`. These wrapper
fixes were not silently substituted into the already-built image.

All post-build checks run from outside the repository. CPU/import checks use
`--cleanenv --containall --no-home --no-mount cwd,bind-paths,hostfs --pwd /tmp`.
The GPU wrapper preserves the host PID namespace for the existing broker, mounts
host lock storage, read-only weights and its output directory, and uses image
Python/dependencies. No new-image check binds a host Python environment or
injects PYTHONPATH/PYTHONHOME. The older-SIF pytest harness has explicit test
dependency binds; that evidence is separate from self-contained-image acceptance.

| Check | Exit / status | Retained command and evidence under D |
|---|---|---|
| Focused regression, final branch state | 0 / PASS; 21 passed, one upstream pytest warning | `04_provenance.json` unit_tests command; `01_pytest_attempt4.log/.exit` |
| Native install/build, attempt 2 | 0 / PASS, including build-time testscript | `03_build_attempt2.command/.log/.exit`; `SIF.build.json` |
| Contained target-image testscript | 0 / PASS | `05_apptainer_test.command/.log/.exit` |
| Full runtime check with `--root /opt/Astrolabe` | 0 / PASS | `06_runtime_check.command/.log/.exit` |
| Dual-interpreter imports | 0 / PASS; Triton 3.3.1 versus 3.1.0, AF3 `_get_config=True` | `07_import_smoke.command/.log/.exit` |
| Installed native CPU smoke | 0 / PASS; 3 evaluations through declared dummy ESMFold workflow | `08_native_cpu.command/.log/.exit`; not AF3 numerical evidence |
| Installed console help | 0 / PASS | `15_cli_help.command/.log/.exit` |
| Single real GPU0 canary | 1 / FAIL; second request refused by no-wait `evaluation_memory` admission | `09_canary.command/.log/.exit`; `gpu-canary/admission.jsonl` |
| Public structure-consumer dry-run | 2 / BLOCKED; no completed native delivery to ingest | `12_structset_dryrun.command/.stderr/.exit`; no structures or scores registered |

The canary kept image-owned `af3_explicit_core.yaml`, sequence
`ACDEFGHIKLMNPQRSTVWY`, seed 17, RNG seeds [17,18], two samples per seed,
one recycle, Triton attention, bucket 256, no data pipeline and mutation count
zero. Only GPU0, UUID `GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192`, was used.
Admission retained CPU 2, RAM 8 GiB and VRAM 20,480 MiB. Original weights
`/xcfhome/pubdata/folding/alphafold3/models/af3.bin` have SHA256
`d5ae64bddf52099e4a855aed24dc83ecf87a7263f60c653faf72cf7fcfb5a372`;
AF3 source pin is `4b154d922759c918dd4b5a4d5a779853100fd20e`.

Public broker events show one real `infer` phase returning after 42.857 s and
`finalize`/`host_finalize` returning without error. The same AF3 PID reached
24,347,934,720 bytes (22.676 GiB), exceeding its 20 GiB budget. The second
request then received one `admission_no_wait` refusal. This is a measured
process-memory/budget mismatch, not an external-occupancy claim; no OOM was
reported. All 12 leases were released, the model was reaped, and GPU0 returned
to 24,125 MiB free with no compute process. See `D/10_admission_summary.json` and
`D/10_gpu0_after_*.csv`. A successful phase is not a complete canary or accepted
sample result: the denominator remains four planned samples, zero accepted
deliveries and four unverified scientific terminals. `OutcomeUnknown` is
retained; no automatic replay, resource-budget increase or scientific override
was performed.

Applicable engineering gates, limited to this task's evidence:

| IDs | Status | Evidence / boundary |
|---|---|---|
| B1, B3 | PASS | Existing installer, lifecycle and runtime-check owners reused; no new orchestration or budget owner. |
| B4, C6 | PASS | Actual factory rejects in-process cross-interpreter mode before construction; missing-engine/full-versus-shared checks covered by focused regression. |
| C1 | BLOCKED | Daemon routing and shutdown covered; complete two-request real output/reuse evidence unavailable after second-request refusal. |
| C3 | FAIL | Correct GPU0 UUID and cleanup verified; measured AF3 process exceeds declared budget and full canary fails. Same-card concurrency and multi-GPU are unverified. |
| C7 | BLOCKED | Linked build retry and observed unknown-work fence preserved; no authorized crash/resume or recovery-suite certification. |
| D1 | PASS | Installed canonical console help and native canary delegation executed. |
| D5 | BLOCKED | Native clean image builds and CPU/import checks pass; representative AF3 GPU workflow does not complete. |
| D6, D7, E8 | PASS | New-run directory regression, isolated external-directory checks, image/weights/config identities and failure provenance retained. |
| E7 | BLOCKED | Native structset consumer reports missing completed delivery; no synthetic or partial score import. |
| F1, F2, F3, F4 | PASS | One owner and evidence lineage; active branch retained; runtime artifacts outside Git; docs and commands match actual evidence. |
| F5 | FAIL | Executed verification retained, including the failed mandatory GPU boundary. |
| F6, G1, G2, G4, G5, G6 | PASS | Implemented sibling cases, terminal supervision, resource ownership and unresolved scope explicitly recorded. |
| G3 | BLOCKED | Host bootstrap failure, stale fixture and OmegaConf regression resolved within their recorded scopes; AF3 memory-contract mismatch remains unresolved under the frozen budget. |
| C5, D3 | N/A | No performance claim, seed-policy change or multi-GPU implementation is delivered. |

**Remaining owner/dependency:** Astrolabe-5nt remains active for full GPU
acceptance. Passing requires both original requests and all four sample outputs
to complete within the agreed scientific/resource contract, with finite scores
and nonempty structures validated through public consumers. The next dependency
is an explicitly agreed resolution of the observed memory/budget mismatch; the
single authorized no-wait attempt is exhausted. Build/import/CPU acceptance and
all failed-attempt evidence remain valid and separate from that open boundary.

## AF3 SIF 04_rebuild supervised acceptance (2026-12-07)

**Outcome: build/import/native CPU PASS; complete AF3 GPU canary FAIL.**
One real GPU infer/finalize phase completed, but the second request was refused
by no-wait memory admission. No accepted structure or score delivery exists.
This closes the earlier draft status only for the frozen `04_rebuild` candidate.
The concurrent installation build targeting
`~/.gh_container/images/astrolabe-af3-selfcontained-20261207.sif` has separate
ownership and evidence and was not validated here.

The sole supervisor retained the original build session
`astrolabe-sif-286ac178-rebuild` through exit 0 without restarting it. Evidence
root (`D` in the commands below):
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-sif-235ff25/20261207T071447Z/04_rebuild`.
The original `03_attempt` image and the other installation build are excluded.

| Identity | Recorded value |
|---|---|
| Frozen image source | `286ac1784a1d92ad0280f7221dab3312a782bd8f` |
| Final SIF (`SIF` below) | `D/astrolabe-af3-286ac178.sif` |
| Size | 4,229,394,432 bytes |
| SHA256 | `09d76820ed342518f2e88c6881b209afb247ea576abc1749e7676fe7e0f76d19` |
| Build terminal | `build.exit=0`, `build.end=2026-12-07T10:09:03Z` |
| Definition Git blob | `21613bef32e5f926d075d826481f444d8b3fa5cf` |
| Effective definition SHA256 | `05aa155deb35fcf901dff418b79bec0dde0e27cccee4ddb6532829a1065dc008` |
| Conda lock Git blob | `0262b710ac2e44cc95f901fe70c3b81c1fef514a` |
| AF3 runtime lock Git blob | `181da4bdac5ea0cd9734434eea2bfb841b80e2e8` |
| Shared runtime lock Git blob | `11dc71d031e50b51a0e068ff3f8adc70947678bb` |
| Host canary wrapper | frozen copies from `5be054a0`, `17f832d6`, then `417d3caa99f756e8dc229639f3292223f23cdc7b` |

The native build command is retained verbatim in `D/run.command`. It invokes
`scripts/containers/apptainer_build.py` with Apptainer, fakeroot, the AF3
definition, `--partial-runtime --image-software alphafold3 --without-pyrosetta`,
and this attempt's output/cache/state paths. The generated build manifest is
`D/astrolabe-af3-286ac178.sif.build.json`; `D/input_locks.txt` and
`D/submodule_pins.txt` retain the source input identities.

Environment for all acceptance rows: host `f102.hn.org`, Apptainer 1.5.2 at
`/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer`; image Python
3.11.14 and JAX 0.4.34. CPU commands use `--cleanenv --containall --no-home`.
The legacy squashfuse executable shim on PATH is only a host mount helper;
it supplies no Python package or runtime overlay. Host Python 3.12 starts the
stdlib GPU wrapper only. Model imports and inference run inside the SIF.

| Acceptance boundary | Status | Exact entry / observed evidence |
|---|---|---|
| Build and contained `%test` | PASS | `D/run.command`, `build.log`, `build.exit=0`; staged files are readable to the ordinary runtime user. |
| Clean AF3 imports | PASS | `apptainer exec --cleanenv --containall --no-home --pwd /tmp "$SIF" /opt/af3-runtime/bin/python -c 'import triton,jsonschema,alphafold3,jax; from triton.runtime.jit import JITFunction; print(triton.__version__, hasattr(JITFunction,"_get_config"), jsonschema.__version__)'` prints `3.1.0 True 4.26.0`; `03_validation/04_clean_import.exit=0`. |
| Dual interpreter smoke | PASS | Image `/alphafold3_venv/bin/python /opt/Astrolabe/scripts/validation/sif_import_smoketest.py`; `03_validation/05_import_smoketest.exit=0`. Shared Triton remains 3.3.1; AF3 Triton is 3.1.0 and exposes `_get_config`. |
| No host Python overlay | PASS | `03_validation/06_runtime_provenance.log`: `PYTHONPATH=null`, `PYTHONHOME=null`; AF3 prefix `/opt/af3-runtime`, base `/alphafold3_venv`; module paths are inside the image. No `native-triton31` or `af3_cli_env`. |
| Installed native CPU workflow | PASS | Image `/alphafold3_venv/bin/python /opt/Astrolabe/scripts/validation/sif_native_cpu_smoketest.py --installed`; `03_validation/07_native_cpu.exit=0`, three evaluations. This uses the declared dummy ESMFold workflow, not AF3 model inference. |
| Original real GPU canary | FAIL | `bash D/13_gpu_retry2.command`, `14_gpu_retry2.exit=1`, from `2026-12-07T10:15:24Z` to `10:16:42Z`. `15_gpu_retry2_output/admission.jsonl` records one `admission_no_wait` refusal for the second `evaluation_memory` request. |
| First real AF3 GPU forward phase | PASS | Public broker events: `infer` acquired and released with `error=null`, `oom=false`, duration 41.699 s; `finalize` and `host_finalize` released without error. This is a partial phase result; it does not accept both seeds or the whole canary. |
| Delivered structure and scores | BLOCKED | `structset --store D/16_structset.sqlite init --json` succeeded; `structset ingest uplift D/15_gpu_retry2_output/af3_explicit_core/001_run --method astrolabe --batch af3-sif-286ac178-canary --store D/16_structset.sqlite --dry-run --json` returned `integration_input`: no delivered manifest/candidate result/completed final beam. Receipt: `17_structset.dryrun.json`. No empty batch or synthetic measurements were registered. |
| GPU cleanup | PASS | Telemetry records `reap_model`; final sample has no process for this GPU, free 25,293,750,272 bytes. All 12 acquired leases have release events. Summary: `18_admission_summary.json`. |

The scientific input stayed image-owned `af3_explicit_core.yaml` (Git blob
`1efa04c97e409e7cdbb4363d5ea2fc02b3247fde`): sequence
`ACDEFGHIKLMNPQRSTVWY`, RNG seeds `[17,18]`, two samples per seed, one recycle,
Triton attention, bucket 256, no data pipeline, mutation count zero. Weights were
the original `/xcfhome/pubdata/folding/alphafold3/models/af3.bin`, 1,146,811,260
bytes, mtime `2024-11-13 09:34:48 +0800`, mounted read-only. The dispatch used
physical GPU 1, complete UUID `GPU-30d927cc-acb0-e77b-3b40-57758b615824`, RTX 3090,
24,576 MiB total and 24,122 MiB free before dispatch, with the unchanged 20,480
MiB admission budget and `ASTROLABE_GPU_ADMISSION_WAIT=no-wait`.

There was one canary scope, with three linked technical attempts and no change
to scientific inputs. `08_gpu.exit=1` exposed the wrapper's missing host PID/UUID
lock contract; `17f832d6` fixes that contract. `11_gpu_retry.exit=1` exposed
unwritable HOME/cache under `--no-home`; `417d3caa` provides container scratch
HOME and a writable output-local JAX cache. The next attempt verified both
startup fixes against the same SIF. These fixes affect the external wrapper;
the image and its frozen source identity remain unchanged. Every attempt has
its own command, log, resource inventory, start/end and exit receipt.

For the final refusal, telemetry attributes a peak of 24,347,934,720 bytes
(22.676 GiB) to this AF3 process against a 21,474,836,480-byte (20 GiB) budget.
This supports a process memory/budget mismatch, not an external-occupancy claim.
No OOM was reported. No capacity retry, larger budget, alternative backend,
sample reduction or automatic replay after `OutcomeUnknown` was performed.
The sampling denominator remains four planned samples; zero accepted deliveries
and four unverified per-sample scientific terminals. One full canary failed;
the two startup repairs are technical attempts, not extra observations.

Applicable engineering checklist, using the environment, frozen inputs and
command/evidence matrix above for every row:

| ID | Status | Evidence and limit |
|---|---|---|
| B1 | PASS | Existing worktree/build/tmux and native owners inventoried and reused; other installation build kept separate. |
| C3 | FAIL | Device/UUID and lease ledger recorded; this process exceeded the declared VRAM budget and subsequent admission refused. |
| C7 | BLOCKED | Build supervision survived session handoff; original attempts and unknown outcome retained. Crash/resume qualification was not run. |
| D1 | PASS | Both native smoke paths delegate to canonical `python -m astrolabe`; the wrapper owns only container setup and acceptance. |
| D5 | BLOCKED | Build/import/installed CPU and documented wrapper executed; complete representative AF3 GPU walkthrough failed. |
| D6 | BLOCKED | Build/config/weight/device/attempt provenance exists; complete native model-result delivery is absent. |
| D7 | BLOCKED | CPU and model startup work outside the checkout with clean env and image-only packages; complete GPU workflow remains unaccepted. |
| E2 | PASS | Four planned samples, zero accepted deliveries, four unverified scientific terminals; one failed full canary, linked startup attempts retained separately. |
| E3 | PASS | No mixing with 03_attempt, the parallel installation build, CPU dummy scores or other GPU jobs. |
| E7 | BLOCKED | Public Structset init/native ingest used; incomplete delivery rejected, so batch scores/selection/export are unavailable. |
| E8 | PASS | Each claim maps to the identity and acceptance tables, original logs or public telemetry projection; no scientific-quality claim. |
| F1 | PASS | Native build, broker, AF3 daemon, canonical CLI and Structset remain the authorities; no package/runtime replacement. |
| F2 | PASS | `codex/sif-clean-v2` is active at `417d3caa` before this documentation commit; sole acceptance supervisor owns this closeout. Main remains `d6eeb55b`; other worktrees retained. Full GPU acceptance remains open with a fixed-budget memory-policy dependency. |
| F3 | PASS | Only wrapper/README fixes and this acceptance documentation are committed; runtime artifacts stay outside Git and the pre-existing Astrolabe-5nt ledger edit is preserved unstaged. Main checkout and its vendor tree are untouched. |
| F4 | PASS | README describes host PID/UUID lock, writable HOME/cache and no-wait behavior; mental model/context link to this qualified result. |
| F5 | PASS | Actual SIF imports, installed native CPU and real GPU entry exercised; failures and limits retained. No unit tests or hash tests were added or run; the requested artifact SHA256 is identification evidence. |
| F6 | PASS | Packaging acceptance closed; full GPU/structures/scores explicitly blocked by the failed canary. Owner is the acceptance supervisor; acceptance criterion is all original samples delivered under the agreed budget. |
| G1 | PASS | Built SIF and committed startup fixes, then exercised them through the real native canary. |
| G2 | PASS | Audited `launcher.runtime_command`, broker identity check and the outer/inner GPU canary; CPU/build `--containall` uses retain their existing non-GPU isolation. |
| G3 | BLOCKED | Both wrapper root causes fixed and startup verified. The remaining memory/budget mismatch is recorded; no resource/scientific substitution or replay was authorized by this no-wait acceptance. |
| G4 | PASS | GPU inventory, full UUID, fixed budget and immediate native admission; no queuing, subagents or interference with other jobs. |
| G5 | PASS | Original build retained through terminal; linked technical attempts keep original evidence. Capacity refusal/unknown outcome was not automatically replayed. |
| G6 | PASS | Build, partial forward, complete failure and unavailable result delivery are reported separately with reproducible evidence. |

Open boundary: a complete original dual-seed canary, accepted structures and
scores under the agreed resource contract remain unverified. Resolving the
memory-policy/budget mismatch requires a separate scoped decision before any
further run. Numerical equivalence, scientific quality, performance, other
models, multi-GPU behavior and recovery fault injection were not qualified.

## AF3 SIF 7bf9fa4d final GPU0 acceptance (2026-12-07)

**Build, clean imports and installed native CPU: PASS. Full AF3 canary and
structure/score delivery: BLOCKED by no-wait GPU0 model-load admission.**
This is a new image and one new canary attempt; it does not inherit the older
`286ac178` image's partial-forward result. Existing task `Astrolabe-5nt` remains
open for full GPU acceptance and integration.

Evidence root (`E`):
`/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-sif-7bf9fa4d/20261207T120453Z/05_final_acceptance`.
Build root (`B`): sibling `04_rebuild`. Runtime evidence stays outside Git and
outside host `/tmp`. The active acceptance worktree is
`/tmp/zpzeng/worktrees/astrolabe-sif-clean`, branch `codex/sif-clean-v2`.

| Frozen identity | Value |
|---|---|
| Image source | `7bf9fa4dd10b74607e2a87a0263275968851a728` |
| SIF | `B/astrolabe-af3-7bf9fa4d.sif` |
| Build terminal / features | `B/build.exit=0`; `alphafold3`, `partial_runtime=true`; Apptainer 1.5.2 |
| SIF size / SHA256 | 4,230,955,008 bytes; `cbd77f519b844fc5ae3c76228cb75300e5171b402d03edae74ff39e462febd5c` (independently read and matched to build manifest) |
| Build fingerprint | `aeb47c84aa795baa9fd430285e00440a37430e01498969a9c61c3502e92db0cd` |
| Build command / metadata | `B/run.command`, `B/astrolabe-af3-7bf9fa4d.sif.build.json`; identity and copied manifest in `E/01_*`, `E/02_*` |
| Scientific input | Image-owned `config/af3_explicit_core.yaml`: sequence `ACDEFGHIKLMNPQRSTVWY`, seed 17, RNG seeds `[17,18]`, two samples per seed, one recycle, Triton attention, bucket 256, no data pipeline, mutation count zero |
| Original weights | `/xcfhome/pubdata/folding/alphafold3/models/af3.bin`, read-only; 1,146,811,260 bytes; SHA256 `d5ae64bddf52099e4a855aed24dc83ecf87a7263f60c653faf72cf7fcfb5a372` (`E/07_weights.sha256`) |
| GPU contract | Physical GPU0, UUID `GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192`, RTX 3090, 24,576 MiB total; fixed 20,480 MiB admission budget, `ASTROLABE_GPU_ADMISSION_WAIT=no-wait`, one invocation |

Host was f102.hn.org. Model/runtime checks used image Python 3.11.14 and JAX
0.4.34. The outer stdlib-only GPU wrapper used isolated host Python 3.9.21;
it supplied no model packages. CPU invocations used `--cleanenv --containall
--no-home --pwd /tmp`. GPU containment and mounts are retained verbatim in
`E/07_gpu_canary.stdout`: read-only original weights, output directory and
the native host GPU-lock mount; `HOME=/tmp` is container scratch and the JAX
cache is output-local. No host Python overlay, external `PYTHONPATH`,
`native-triton31` profile or site-packages bind was used. No pytest, network
or Slurm was used.

| Acceptance boundary | Status | Actual entry, terminal and evidence |
|---|---|---|
| Build | PASS | Existing completed build: `B/run.command`, `build.log`, `build.exit=0`; SIF identity above. No rebuild during acceptance. |
| Clean AF3 imports | PASS | Image `/opt/af3-runtime/bin/python` imported Triton, jsonschema, alphafold3, JAX and `JITFunction`; asserted and printed `3.1.0 True 4.26.0`, `sys.prefix=/opt/af3-runtime`, `sys.base_prefix=/alphafold3_venv`. Timeout 180 s, exit 0; `E/03_clean_import.*`. |
| Dual-interpreter import smoke | PASS | Image `/alphafold3_venv/bin/python /opt/Astrolabe/scripts/validation/sif_import_smoketest.py`; shared Triton 3.3.1, AF3 Triton 3.1.0 with `_get_config=true`. Timeout 240 s, exit 0; `E/04_dual_import.*`. |
| Canary launch environment | PASS | Clean image environment and a read-only probe with the same GPU containment, binds, HOME/cache and AF3 interpreter returned `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `PYTHONPATH=null`, `PYTHONHOME=null`. Exit 0, timeouts 60/180 s; `E/05_image_environment.*`, `E/10_canary_environment_probe.*`. Probe ran no model or broker. The original terminated process did not emit an in-process environment snapshot; this evidence corroborates its frozen launch environment. |
| Installed native CPU | PASS | Image `/alphafold3_venv/bin/python /opt/Astrolabe/scripts/validation/sif_native_cpu_smoketest.py --installed`; three evaluations through the public CLI, timeout 240 s, exit 0. `E/06_native_cpu.*`. This declared dummy ESMFold workflow is not AF3 inference. |
| Full four-sample AF3 canary | BLOCKED | One `sif_af3_smoketest.py` invocation delegated to image `01_sif_af3_gpu_canary.py` and `python -m astrolabe run --task af3_explicit_core`; no scientific overrides. Timeout 3,600 s; actual exit 1, `2026-12-07T14:10:47Z`–`14:11:11Z` (22:10:47–22:11:11 Asia/Hong_Kong). `E/07_gpu_canary.{command,stdout,stderr,exit,start,end}`. |
| Native delivery / public Structset | BLOCKED | No `core_evaluation.json`; native Structset init exited 0, native Astrolabe dry-run ingest exited 2 with `integration_input`: no delivered manifest/candidate result/completed final beam. `E/11_structset_init.*`, `E/12_structset_dryrun.*`. No synthetic batch, scores, selection or export was created. |
| Denominator / unknown | PASS | Planned 4; completed 0, failed scientific sample records 0, missing/unstarted 4, excluded 0. One canary startup failed; no inference request was issued and no unknown scientific sample record was emitted. All four sample outcomes remain unverified; accepted structures 0, accepted score-bearing samples 0. |

The broker recorded exactly one `admission_no_wait`, in phase `load`, with
`gpu load admission could not start immediately: no capacity available`.
There were no acquire/register-model/infer events. Its 21 healthy telemetry
samples observed GPU0 free memory falling to 17,487,101,952 bytes (16,677 MiB)
and a non-broker process peaking at 7,801,405,440 bytes (7,440 MiB). At refusal,
utilization was 98% in the latest preceding sample and 100% in the next sample.
The AF3 load controller recorded active 0, completions 0, queue 0 and peak 0;
that is not a measured AF3 inference working set. Device occupancy plus the
broker's exclusive unknown-load policy explains the immediate capacity
refusal; it does not establish that the new AF3 image exceeds 20 GiB. No OOM
or AF3 forward phase occurred. Raw telemetry and before/after device/process
snapshots are in `E/07_gpu0_canary_output/admission.jsonl` and `E/07_gpu_*.csv`.

The exact native run is `E/07_gpu0_canary_output/af3_explicit_core/001_run`.
Its public `execution.json` reports `failed`, zero advances and evaluator
initialization failure; `execution_audit.json` records no invocations or
assessments. `provenance.json` retains terminal failure, dependency/hardware
identity and persisted/resolved configuration hashes. Packaged source has no
`.git`; source identity is supplied by the frozen build manifest above.
`uplift status/catalog` returned `invalid_output` (`E/08_*`, `E/09_*`) because
this is a native Astrolabe run, not a managed Uplift run; those errors are not
delivery counts. Structset's native import is the downstream delivery check.

Initial non-GPU clean probes failed before image startup because the node's
default squashfuse helper could not load `libsquashfuse.so.0`; originals are
retained in `E/00_initial_mount_failure.*`. Reusing the previously documented
host mount-helper shim fixed that host setup only. One shell setup error
before wrapper invocation is retained in `E/07_prelaunch_setup_failure.txt`
and did not start Apptainer or create a scientific attempt. The real canary
was invoked once; no retry, increased budget, alternate GPU, queue, synthetic
result or unknown-work replay followed the admission refusal.

Applicable engineering checklist; commands, frozen inputs, environment and
evidence for these rows are the matrix above and `E/13_acceptance_summary.json`:

| ID | Status | Evidence / limit |
|---|---|---|
| B1 | PASS | Reused existing build, import, CPU, broker/canary and Structset owners; scoped baseline/current inspection recorded in `E/13_acceptance_summary.json`. |
| C3 | BLOCKED | GPU0 identity and fixed budget were enforced; immediate native admission refused due to available device capacity. No GPU replacement or waiting. |
| C7 | BLOCKED | Explicit failed startup and zero issued infer requests were reconciled without replay. Fault-injection/crash-resume qualification was not performed. |
| D1 | PASS | Existing canary delegates to canonical Astrolabe CLI; no new public entry. `E/07_gpu_canary.stdout`. |
| D5 | BLOCKED | Build/import/native CPU walkthrough passes; complete AF3 GPU representative workflow does not. |
| D6, D7 | BLOCKED | Image/input/config/device/failure provenance and clean repository-external CPU work are retained; full AF3 output delivery and repository-external GPU completion remain unqualified. |
| E2, E3 | PASS | Four planned samples retained, zero accepted and four unstarted; no mixing with older SIF, dummy CPU results or external GPU users. |
| E7 | BLOCKED | Public native Structset ingest rejects incomplete delivery; no batch scores/selection/export is available. |
| E8 | PASS | Claims trace to frozen source/image/weights, saved config/provenance, broker telemetry and native consumer receipts. No scientific-quality or performance claim. |
| F1 | PASS | Existing `Astrolabe-5nt`, canonical runtime and this ledger reference the same source, image and one attempt; no replacement result owner. |
| F2, F3 | PASS | Branch remains active pending GPU acceptance/integration; documentation-only closeout, no runtime artifacts staged. Main's pre-existing vendor change and other worktrees are preserved. |
| F4 | PASS | Context and mental model link this candidate separately from the prior SIF evidence; scoped diff/anchor checks retained in `E/14_document_verification.*`. |
| F5 | PASS | Real image imports, installed native CPU, actual public AF3 startup and native downstream consumer exercised; failures retained. This does not mark full GPU acceptance PASS. |
| F6 | PASS | Open boundary, acceptance condition, owner and next dependency are recorded below; task remains open. |
| G1 | PASS | Authorized acceptance executed to an explicit terminal and committed with evidence; scientific output remains blocked. |
| G2 | N/A | No source or runtime behavior fix in this closeout; documented host helper reused. |
| G3 | BLOCKED | Capacity refusal diagnosed and preserved; no authorized resource change or rerun to qualify AF3 under the frozen budget. |
| G4, G5 | PASS | One GPU0/no-wait attempt, no queue/retry/interference; terminal failed startup reconciled, no unknown issued inference work replayed. |
| G6 | PASS | Build/import/CPU success, actual exit 1, blocked four-sample workflow and absent deliveries are reported separately. |
| A1–A6, B2–B5, C1/C2/C4/C5/C6, D2–D4, E1/E4–E6/E9 | N/A | No algorithm, component, public parameter, multi-GPU/repeat, performance, orthogonal comparison or representative-structure selection change. |

Open owner: `Astrolabe-5nt` / SIF acceptance integrator, active on
`codex/sif-clean-v2`. The remaining criterion is one separately authorized
GPU0 no-wait run delivering exactly the four original seed/sample identities,
completed statuses, nonempty unique CIFs and finite pLDDT, pTM and ranking_score.
Single-chain A ipTM is not applicable: native NaN/null must be preserved, while
multi-chain ipTM must be finite. Exit 0 and public native delivery/Structset
receipts remain required under the same 20 GiB contract. Available GPU0
capacity is the next external dependency. This acceptance does not authorize
another run or merging the still-unqualified full GPU workflow into main.

Validator-only correction (2026-12-07, baseline `3b073bc3`):
`scripts/validation/sif_af3_smoketest.py` uses the receipt's physical-chain state
(`A` versus `AA`/`AB`) to allow explicitly present single-chain ipTM NaN/null
without rewriting the receipt. Missing ipTM fields, infinity, failed/unsupported
statuses, invalid identities and invalid coordinates still fail. No scientific
configuration, image, weights, seeds, sample counts, resource budget or dispatch
rule changed.

CPU checks on `f102.hn.org`, Python 3.9.21 (`/xcf26/zpzeng/miniconda/bin/python`):
`rtk proxy env PYTHONPYCACHEPREFIX=/tmp/zpzeng/sif-canary-pycache python -m py_compile
scripts/validation/sif_af3_smoketest.py` passed. An inline `rtk proxy python -`
AST/control check confirmed unchanged imports/CLI/dispatch outside the verifier
against `3b073bc3` and passed 24 synthetic receipt controls through the actual
`_verify_outputs` entry, including rejection cases; receipt contents stayed
unchanged. These controls produced no scientific structures or scores.
Full native GPU verification remains **BLOCKED**: the caller reports both GPU0
and GPU1 occupied. This repair ran no build, GPU work, network access or pytest.

## AF3 SIF local main integration (2026-12-07)

The reviewed implementation at `codex/sif-clean-v2@234e98ed` is integrated
into local `main` from first parent `c02df7a7`, with shared base `d6eeb55b`.
Final review ACCEPT covers code, build, imports and CPU behavior only. This
integration supersedes the earlier branch-active / not-yet-merged statements
above; their original GPU failure and capacity evidence remain unchanged.
The source branch/worktree is retained at `234e98ed` as merged, not deleted.

The existing temporary host-specific profile remains the separate
`d6eeb55b` change at `config/env/runtime_af3_native_triton31.json`. It was not
used for the clean self-contained SIF acceptance and is not GPU qualification.
The retained SIF was built from `7bf9fa4d`; the later validator-only correction
at `234e98ed` is merged source, not a claim that this image was rebuilt.

Build, clean imports and installed native CPU remain PASS for the frozen SIF
identified in [the candidate record](#af3-sif-7bf9fa4d-final-gpu0-acceptance-2026-12-07).
GPU canary completion is 0/1: external GPU0 occupancy caused no-wait model-load
admission refusal before inference. Scientific sample delivery is 0/4, all
four unstarted. The later GPU0/GPU1 capacity check remains BLOCKED as recorded
[above](#af3-sif-final-gpu-capacity-check-2026-12-07); no GPU/build rerun or
pytest is part of this integration.

Integration checks are limited to merge parents/path hygiene, source worktree
status, `py_compile` of the SIF validation/build entry points, and a clean
non-GPU import of the existing image. Exact commands, merge SHA, observed
results and image identity are appended together to `Astrolabe-5nt` and
`Astrolabe-4o9.5` notes. Applicable integration checklist IDs are B1, F1–F6,
G1 and G6; GPU-dependent C3/C7, D5–D7 and E7 retain the prior BLOCKED boundary,
while E2/E3/E8 preserve the original denominator and provenance. Unchanged
algorithm, performance and scientific-comparison contracts are N/A for this
merge operation.

Both tasks remain blocked. Recovery requires separate authorization and an
immediately available GPU0 or GPU1 with at least 20,480 MiB free and no
conflicting process, preserving the frozen SIF, original weights, configuration,
seeds 17/18, two samples per seed, one recycle, 20 GiB and no-wait contract.
For `Astrolabe-4o9.5`, the two previously recorded internal OutcomeUnknown
attempts must also be reconciled by their original RuntimeState owner before
any replay; the SIF acceptance does not clear them. No automatic retry,
background monitor or remote push is created.


## P0 Cluster C/D test migration and retired verification scripts (2026-12-08)

Scope: baseline `732b02ca`, branch `codex/p0-cd`, worktree
`/tmp/zpzeng/worktrees/p0-cd`. This branch remains active for integration by
the parent owner; no merge or push is part of this delivery. Only the eight
assigned tests, the three assigned verification scripts and their acceptance
records/context changed. No production file under `astrolabe/` changed.

The fixtures now use typed runtime owners, canonical `Scores` and
`ScoreArtifacts`, the registered RNA search algorithm and the real component
config merge. Refinement's local fake declares an Evaluator contract and forwards
Loss publication identities; the serial comparison supplies the same Candidate,
System and request identities as the spawned workers. Native-score restoration
compares all canonical fields as well as the historical wire projection,
including array dtype/shape and nested scopes. Corruption checks remove a required
wire field or insert a reserved extension in sorted order, so each still reaches
its intended rejection boundary. PyRosetta is required rather than skipped.

The historical `verification/domain_identity/replay.py` is removed; its
acceptance record now marks its commands as historical. Scoped caller inspection
found no executable caller of that replay. The still-used
`verification/trial/prefetch/inject.py` and
`verification/trial/vdm_bank_intake.py` wrap
`design.native_core_prediction.evaluate_candidate_source(source, request, *, step)`.
The first retains MCMC reply loss and Dummy delay injection and delays the empty
Evaluator selection at the candidate-source boundary. The second checks retained
coordinates against the actual input sequence, uses the explicit step and typed
output owner, and writes only `Scores.artifacts.structures`. Explicit structure
sources retain their original behavior. Neither script creates model samples or
claims a generated-source publication receipt. The old prefetch timing report
remains historical because its Evaluator span does not measure the new sequence
candidate-source delay.

Acceptance used the supplied a13 SIF, Python 3.11 and read-only pytest/runtime
dependency overlays, always binding this worktree to `/work`. The exact combined
command was:

```bash
rtk proxy env PATH="/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin:/usr/bin:/bin" \
  apptainer exec --cleanenv \
  -B /tmp/zpzeng/worktrees/p0-cd:/work \
  -B /tmp/zpzeng/py311-pytest-site:/opt/pytest-site:ro \
  -B /xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106:/opt/astrolabe-runtime-deps:ro \
  --pwd /work \
  --env PYTHONPATH=/work:/opt/pytest-site:/opt/astrolabe-runtime-deps \
  /xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif \
  python -m pytest -q tests/test_rna_beam.py tests/test_refinement_worker.py \
  tests/test_startup_validation.py tests/test_ph_sensitive_losses.py \
  tests/test_proton_network_fallback.py tests/test_interface_motif_rmsd.py \
  tests/test_design_native_scores.py tests/test_evidence_boundaries.py
```

Exit 0: **`60 passed, 2 warnings in 52.17s`**, with no failures, errors, skips or
xfails. The two warnings are the installed anyio pytest-plugin deprecation and an
unchanged production import of the deprecated score alias. Retained local output:
`.pytest_cache/p0-cd/01_pytest.log`. Before repair, collection failed on the
nonexistent `CoreExecution.STATELESS`; subsequent runs exposed missing RNA
source identity, an obsolete merge spy, missing Loss identity forwarding and
stale wire-field expectations. These were fixture defects, not reasons to add
production compatibility shims or relax assertions. A gateway interruption lost
two local result handles; no matching Python verification process remained, and
the final commands above/below were rerun to collect explicit terminal results.

`rtk proxy python3 scripts/validation/architecture_ratchet.py` exited 0:
`PASS (1 metric(s) improved; run with --tighten to lock in).` All ceilings were
preserved; score-alias test files decreased from the ceiling of 26 to 22. Output:
`.pytest_cache/p0-cd/02_ratchet.log`.

Two actual CLI controls used the same Apptainer prefix through `python` above:

```bash
verification/trial/prefetch/inject.py --request-ms 0 --evaluate-ms 1 -- \
  run --standalone verification/trial/prefetch/task.yaml --no-chdir -- \
  out_dir=/work/.pytest_cache/p0-cd/prefetch-cli \
  raw_model_results_dir=/work/.pytest_cache/p0-cd/prefetch-raw steps=2

verification/trial/vdm_bank_intake.py \
  --reference /work/verification/domain_identity/input.pdb \
  --sequence-only-candidates -- \
  run --standalone verification/trial/prefetch/task.yaml --no-chdir -- \
  out_dir=/work/.pytest_cache/p0-cd/vdm-intake-cli \
  raw_model_results_dir=/work/.pytest_cache/p0-cd/vdm-intake-raw \
  steps=2 seqs.A=ADK 'seqs.B=+GG' 'stages.default.oligo=[A]' \
  "mutator.mutator_terms.MCMC.position_selector.expression=positions(1, chain='A')"
```

Both exited 0 after an initial observation and one real MCMC proposal, rejected
by the configured gate. Seed 17 and mutation budget 1 came from the retained
prefetch task. The first produced a real `replay_frame` read/returned pair and
WFrac 0 -> 1/13. The second checked the constructed ADK reference at step 0 and
used the requested sequence-only candidate branch at step 1 (WFrac 0 -> 1/3).
Their saved config, scores, proposal receipts and execution audit are under
`.pytest_cache/p0-cd/{prefetch-cli,vdm-intake-cli}/trial_prefetch/001_run/`.
The first vdM control command tried deleting B while changing A, leaving B's
shared-segment reference unresolved; startup rejected it with exit 2 before a
run. The corrected command above explicitly fixes B as GG. These are CPU entry
checks, not a vdM bank rescan, GPU prediction, recovery qualification for a native
model, or a new prefetch performance comparison.

| Checklist ID | Status | Actual entry, result and boundary |
|---|---|---|
| A2 | PASS | Canonical score/artifact and original-sibling evidence checks in the combined suite; no new model-output claim. |
| A5 | PASS | Cold native-score restoration, canonical scopes and corruption rejection in `test_design_native_scores.py`. |
| A6 | PASS | Fixed-seed RNA controls preserve evaluations, proposals, resumed beam and RNG in `test_rna_beam.py`. |
| B1 | PASS | Existing diff, branch/worktree inventory, registries, source owner and scoped callers inspected; existing owners reused. |
| B3 | PASS | Verification helpers delegate to the existing candidate-source owner and real CLI; no search/budget owner added. |
| B5 | PASS | Historical replay removed, two active helpers migrated; `rg -n -e SequenceEvaluator -e astrolabe.evaluators.sequence verification --glob '*.py'` returns no matches (exit 1). |
| C6 | PASS | Startup fail-fast tests and the rejected malformed CLI input; valid controls reach the real pipeline. |
| C7 | PASS | Refinement receipt/unknown fencing, raw-only recovery and RNA resume assertions pass within the CPU suite. |
| D1 | PASS | Both retained helper scripts invoke the real `astrolabe` CLI; the obsolete standalone replay is removed. |
| F1 | PASS | Candidate-source dispatch remains in the existing owner; production code is unchanged. |
| F3 | PASS | `git diff --check` exits 0; changed tests are exactly the assigned eight; runtime outputs remain ignored. |
| F4 | PASS | Updated helper descriptions and historical acceptance notices match their current dispatch boundaries. |
| F5 | PASS | Exact combined pytest, real CPU script entries and unchanged-ceiling architecture ratchet as recorded above. |
| F6 | PASS | All requested files handled; no requested implementation remains pending. Broader historical coverage is not requalified. |
| G1 | PASS | Working edits and executed verification delivered on `codex/p0-cd`. |
| G2 | PASS | All eight assigned fixtures and all Python references to the retired class in `verification/` audited. |
| G3 | PASS | Reproduced fixture failures corrected at their current contracts; no skip/xfail, swallowed exception or weakened assertion added. |
| G4 | PASS | One read-only V1 child inspected only the three script owners/callers; parent owns all edits and local immediate CPU runs. |
| G5 | PASS | Lost local handles reconciled before rerun; no production attempt or unknown model request resubmitted. |
| G6 | PASS | Exact summaries, inputs, environments, evidence paths and unverified boundaries recorded here and linked from context. |
| A1, A3, A4, B2, B4, C1-C5, D2-D7, E1-E9, F2 | N/A | No production input/proposal/backend/cache/resource/CLI/schema/install/scientific change, performance claim, or branch creation/integration/retirement. |

## 2026-12-09 Six-Way Adversarial Audit (`f4266c20..63771bfa` + `a8697cde`) and Systemic Unification Plan

A 6-way concurrent read-only adversarial audit (`agentrouter-retry/gpt-6.2-sol`, `xhigh`) inspected the 61 refactoring commits `f4266c20..63771bfa` plus interaction with external `HEAD` commit `a8697cde`. Rather than applying point patches, every confirmed issue is grouped into one of **7 systemic root-cause classes**, with a repo-wide sweep for sibling sites exhibiting the same defect pattern.

### Recorded Findings Ledger

#### A. Refactoring Range (`f4266c20..63771bfa`) — P1 (9 confirmed)

| ID | Class | Location (`63771bfa` / `HEAD`) | Defect Summary |
|---|---|---|---|
| AUD-P1-1 | Class 1 (Wire Identity) | `astrolabe/design/types.py:1286-1297`, `astrolabe/design/native_refinement.py:878-886`, `astrolabe/design/beam/rna_prepared.py:31-51,121-128`, `astrolabe/design/beam/rna_beam.py:53` (repo-wide sweep) | Moving persisted dataclasses across modules changed `cls.__module__`-derived wire tags and protocol IDs, breaking cold-read of `f4266c20` RNA checkpoints (`RNAPreparedCheckpoint`, `_RNAPreparedCheckpoint`) and historical isolated refinement receipts (`DurableProposalRequest`, `DurablePredictionRequest`, `RawPredictionReceipt`, `ScoreReceipt`, `DurableMeasurementRequest`, `BufferedTerminal`, `TerminalBuffer`). |
| AUD-P1-2 | Class 3 (Matrix Retention) | `astrolabe/design/configured_refinement.py:44-62,1305`, `astrolabe/design/native_scores.py:863`, `astrolabe/config/loss_metadata.py` | Hardcoded `_PAE_MATRIX_LOSSES` omitted `interchain_pae_block_min`, stripping the PAE matrix before scoring in `normal`/`resume` mode. |
| AUD-P1-3 | Class 3 (Compaction Closure) | `astrolabe/design/runtime.py:303-308,718`, `astrolabe/design/native_refinement.py:1155-1166` | Default `normal` compaction pruned `models/initialize` `ModelReady` and attempt `CallKey`, causing `RecoveryDataUnavailable` on `search.resume=true` and `Runtime.inspect_attempts()`. |
| AUD-P1-4 | Class 2 (Atomic Publish) | `astrolabe/design/native_scores.py:951-975`, `astrolabe/design/native_refinement.py:2848-2855`, `astrolabe/design/refinement_worker.py:754-761`, `astrolabe/design/configured_frozen_af3.py:469-475` | Shared-directory `O_EXCL` create-then-write races allow a concurrent worker to read a 0-byte/partial CIF and fail with `FileExistsError` -> `OutcomeUnknown`. |
| AUD-P1-5 | Class 4 (Pipeline Driver) | `astrolabe/runtime/pipeline_driver.py:257-278,344-347`, `astrolabe/design/trajectory_recovery.py:337,385`, `astrolabe/design/portable_native_builder.py:1759` | Direct `pipeline_driver` invocation without `runner` passes a `SimpleNamespace` into `source_manifest()`, raising `TypeError` in `inspect.getsourcefile()`. |
| AUD-P1-6 | Class 6 (Source Manifests) | `astrolabe/design/beam/protein_beam_contract.py:40-53`, `astrolabe/experimental/candidate_batch_runner.py:309` (repo-wide sweep) | Contract source lists kept `run.py` while omitting migrated runtime modules (`pipeline_setup.py`, `pipeline_outputs.py`, etc.), leaving `config_hash` blind to changes in moved implementations. |
| AUD-P1-7 | Class 4 (RuntimeContext) | `astrolabe/losses/base.py:1138-1142,1274-1275`, `astrolabe/core/protomer_config_parser.py:974-980` | `LossEngine` built cache keys (`mutated_sequence`) under the caller's context while executing Loss callbacks under `self.runtime_context`, contaminating score cache across runs. |
| AUD-P1-8 | Class 4 (RuntimeContext) | `astrolabe/core/runtime_context.py:138-151`, `astrolabe/posthoc/refold.py:845-869,2265-2277,2472-2477` (plus all 8 `reset_runtime_context()` sites) | `reset_runtime_context()` returned an active outer scoped context instead of isolating, causing nested `run_refold` slots to overwrite the caller's live `RuntimeState`. |
| AUD-P1-9 | Class 4 (RuntimeContext) | `astrolabe/structure_processors/base.py:89-118,158-166,209-215,308-311`, `astrolabe/structure_processors/haddock3.py:544-567` | Nested predockers looked up instances from context B without capturing/binding B on execution, writing HADDOCK3 dynamic binding sites into outer context A. |

#### B. Refactoring Range (`f4266c20..63771bfa`) — P2 (31 confirmed) & Nit (1)

- **Class 4 (`RuntimeContext` & `pipeline_*` boundaries — 12 P2)**:
  - `AUD-P2-1` `astrolabe/selectors/hole.py:129-139,353-358,464-468`, `astrolabe/structure_processors/hole_scan.py:125-133` (step from explicit context, paths/resources from caller context).
  - `AUD-P2-2` `astrolabe/runtime/pipeline_init.py:169-175,792-825,852-859,896-900`, `astrolabe/initializers/structure.py:412-424` (`build_initializer`/`apply_initializer` drop explicit `runtime_context` between segment planning and structure initializer construction).
  - `AUD-P2-3` `astrolabe/mutators/wrappers/ligandmpnn_utils.py:30-36,82-89,911-919` (local parse reads process-global `custom_ccd` instead of active scoped context).
  - `AUD-P2-4` `astrolabe/mutators/wrappers/proton_pottsmpnn_runner.py:48-61,211-223,411` (registers runner into process-global `resource_owner` instead of `resolve_runtime_context().components.resource_owner`).
  - `AUD-P2-5` `astrolabe/structure_processors/peptide_docker.py:198-216,382-386` (reads protomer from B but resolves segment aliases/lengths from caller context).
  - `AUD-P2-6` `astrolabe/structure_processors/autodock.py:2246-2255,2292-2304` (receipt calls `_current_step()` without `self._runtime_context`).
  - `AUD-P2-7` `astrolabe/design/legacy.py:585-590,669,811-825` (`LegacyContext` writes candidate to bound store A while `refresh_protomers()` refreshes outer store B).
  - `AUD-P2-8` `astrolabe/runtime/pipeline_setup.py:216-220,236-245,542-549` (non-global explicit `RuntimeState` succeeds in `prepare_pipeline_state()` then fails `begin_initialization()`).
  - `AUD-P2-9` `astrolabe/runtime/pipeline_driver.py:570-571,613-632` (multi-repeat inside `use_runtime_context(ctx)` reuses same `run_id`/`candidate_id`).
  - `AUD-P2-10` `astrolabe/runtime/pipeline_driver.py:110-123` vs `astrolabe/runtime/pipeline_eval.py:70-92` (split hook `ContextVar`s prevent driver hooks from reaching evaluation).
  - `AUD-P2-11` `astrolabe/runtime/pipeline_driver.py:135-143` (`_finish_run_provenance(..., runtime_context=B)` reads journal from outer context A).
  - `AUD-P2-12` `astrolabe/runtime/pipeline_outputs.py:75-87,235-243` (`ensure_evaluation_complex_poses(..., runtime_context=B)` runs `setup_extra_residues()` and Pose loading outside B).
  - `AUD-P2-13` `run.py:161-163`, `astrolabe/runtime/pipeline_outputs.py:228-243` (`run._evaluation_result_needs_complex_poses` monkeypatch compatibility lost).
- **Class 5 (Process-group ownership & cleanup diagnostics — 2 P2)**:
  - `AUD-P2-14` `astrolabe/runtime/process_lifetime.py:73-94` (`terminate_process_tree` skips live descendants after leader exit and calls `killpg(proc.pid)` when `start_new_session=False`).
  - `AUD-P2-15` `astrolabe/runtime/doctor.py:179-186,645-658` (`finally` cleanup wait timeout masks original RAPiDock probe error).
- **Class 3 (Compaction retention & commit ordering — 2 P2)**:
  - `AUD-P2-16` `astrolabe/design/configured_refinement.py:3393-3413`, `astrolabe/design/refinement_worker.py:508-538` (default `normal` compaction prunes `raw_scores` blob referenced by delivered root Raw JSON receipt).
  - `AUD-P2-17` `astrolabe/design/runtime.py:315-323`, `astrolabe/design/checkpoint_blobs.py:221-223` (`prune()` commits `data.sqlite` deletion before `journal.sqlite` commits checkpoint deletion).
- **Class 6 (MPNN / Loss / CLI / Validation / Examples / Verification hygiene — 8 P2 + 1 Nit)**:
  - `AUD-P2-18` `astrolabe/mutators/ligandmpnn.py:64,94-101`, `astrolabe/mutators/base.py:388-398` (internal `grouped` parameter exposed as public option accepted but ignored by `multistate: far_apart`).
  - `AUD-P2-19` `astrolabe/losses/__init__.py:12-27`, `astrolabe/losses/{channel_hole,structure,interaction}.py` (eager top-level `Bio.PDB` imports across all 3 loss modules can block unrelated `LossRegistry` imports).
  - `AUD-P2-20` `scripts/validation/posthoc_continuation.py:174-176,365-366,460-461` (rejects legacy frozen `-m astrolabe.cli` layout and checks after baseline launch).
  - `AUD-P2-21` `scripts/validation/posthoc_{gpu_acceptance,parallel_daemon,parallel_final}.py` (hardcoded `-m astrolabe.cli.main` fails when `--repo-root` targets pre-Wave-10 layout).
  - `AUD-P2-22` `astrolabe/cli/__main__.py` missing (breaks `python -m astrolabe.cli` documented at `docs/architecture_convergence.md:1554`).
  - `AUD-P2-23` `examples/02_composable_sequence_search.py:15-23` (imports removed `Domain`/`Occurrence`/`Polymer` and `astrolabe.design.sampling`).
  - `AUD-P2-24` `verification/evaluator_unification/audit15-physical-axes/read_native_raw.py:19` (imports removed `astrolabe.design.native_refinement_runtime`).
  - `AUD-P2-25` All 6 `verification/**/*.py` scripts + `docs/development/08_evaluator_score_execution.md:178` still referencing removed `StandardScores` (`preparation-replay.py`, `replay_close.py`, `hole-loss-replay.py`, `penalty_replay.py`, `replay.py`, `predocker_intake.py`).
  - `AUD-NIT-1` `astrolabe/mutators/far_apart_tied_multitarget_ligandmpnn.py` removed (no repo callers; YAML functionality intact in MPNN family).
- **Class 7 (Ratchet AST enforcement, CI coverage, and test assertion strength — 6 P2)**:
  - `AUD-P2-26` `astrolabe/config/task_startup.py:423-425` (concatenates `.framework/journal.sqlite` and `.framework/assets.json` outside `PersistenceLayout`).
  - `AUD-P2-27` `scripts/validation/architecture_ratchet.py:85-106,154-165,191-214` (string pre-filter and regex blind spots for `Scores (`, import aliases, and Python 3.9 `SyntaxError` skip).
  - `AUD-P2-28` `scripts/validation/release_cpu.py`, `.github/workflows/release-cpu.yml` (missing ratchet execution and new storage/retention/history CPU suites).
  - `AUD-P2-29` `tests/test_refinement_worker.py:196,204-236` (missing SQL `rowcount == 1` check and conflated digest vs missing-RNG failure).
  - `AUD-P2-30` `tests/test_phase6c2_pipeline_init.py:70-71,235,250` (stub ignores locked `mutable_mask`, asserting `XXXXX`/`WWWWW` instead of `CXXXC`/`CWWWC`).
  - `AUD-P2-31` `tests/test_phase6c3_pipeline_eval.py:504-598` (stub ignores `sequence_overrides`, never verifying lookahead `GGGG` consumption).

#### C. External `HEAD` Commit (`a8697cde`) — Separate Attribution (2 P1 + 2 P2)

- `EXT-P1-1` (Class 3) `astrolabe/design/store.py:949-954,1296-1325`: `resolve()` on `.framework/data` before mixed-layout and symlink guards allows compaction to `unlink()` objects inside a symlinked shared directory.
- `EXT-P1-2` (Class 7) `astrolabe/runtime/model_execution.py:2182-2205,2299-2301`: resident registry + multi-worker (`ASTROLABE_RESIDENT_MODEL_MULTI_ENDPOINT=1`) silently bypasses registry and spawns private owners instead of failing closed.
- `EXT-P2-1` (Class 7) `astrolabe/design/native_flow.py:207-227`, `astrolabe/runtime/pipeline_driver.py:366-398`: `ASTROLABE_PROPOSAL_BUFFER_SIZE` recognized in `native_flow` without a production wiring owner (silently falls through).
- `EXT-P2-2` (Class 7) `astrolabe/evaluators/async_io.py:376-389,539-569`: cancelled queued archive writes are excluded from the `flush()`/`close()` error barrier.

### Seven Systemic Unification Tracks

1. **Class 1 (Durable Wire Identity)**: Centralize historical wire tags and decode aliases in `astrolabe/design/types.py` + `DataclassCodec`, cover every moved/merged persisted dataclass (`native_refinement_runtime`, `rna_prepared`, `rna_beam`), use `serialized_type_tag` in default codec IDs, and enforce baseline wire-tag parity by test.
2. **Class 2 (Atomic Exclusive File Publish)**: Introduce one canonical atomic no-overwrite byte publisher (sibling temp file + atomic no-overwrite link/publish + post-publish conflict verification) and migrate all shared/content-addressed `O_EXCL` writers.
3. **Class 3 (Storage Compaction, Retention Closure, Symlink Safety & Single-Source Matrix Retention)**: Commit journal pruning before blob pruning; define one compaction retention root set covering `ModelReady`, queryable `CallKey`s, and published root Raw receipts; preserve symlink non-dereference in `store.py`; unify `PAE_MATRIX_LOSSES`/`PDE_MATRIX_LOSSES`/`CONTACT_PROBS_LOSSES` in `astrolabe/config/loss_metadata.py` verified against all registered Losses.
4. **Class 4 (Unified `RuntimeContext` Isolation & Scoped Execution)**: Add `isolated_runtime_context()` and re-entrant `bind_runtime_context()` in `astrolabe/core/runtime_context.py`; unify `pipeline_*` hooks into one shared `ContextVar`; enforce resolve-once + bind-at-entry across `LossEngine`, `StructureProcessor`/HADDOCK3/Vina/RAPiDock/HOLE, `pipeline_{setup,init,eval,outputs,driver}`, `LegacyContext`, `run_refold`/all `reset_runtime_context()` callers, `ligandmpnn_utils`, and `proton_pottsmpnn_runner`; separate runner module identity from callable hooks in `pipeline_driver`.
5. **Class 5 (Process-Group Ownership & Cleanup Diagnostics)**: Track explicit owned PGID in `process_lifetime.py` (`ManagedProcess`/explicit `pgid`), handle leader-exited live groups without signaling inherited parent PGIDs, and attach cleanup diagnostics without masking primary errors in `doctor.py` and sibling cleanup sites.
6. **Class 6 (Contract, Lazy-Plugin & Path Hygiene)**: Complete `source_manifest`/`scientific_contract` file sets across `protein_beam_contract.py` and `candidate_batch_runner.py`; strip internal parameters from public mutator config validation; make `Bio.PDB` lazy across `losses/{channel_hole,structure,interaction}.py`; add `astrolabe/cli/__main__.py`; add one shared repo-root-aware CLI resolver for `scripts/validation/posthoc_*.py`; migrate all remaining `examples/`, `verification/`, and doc references off retired symbols.
7. **Class 7 (Ratchet AST Enforcement, CI Coverage, Test Integrity & `a8697cde` Fail-Closed Guards)**: Upgrade `architecture_ratchet.py` to alias-aware AST checks and migrate `task_startup.py` to `PersistenceLayout`; wire ratchet and storage/retention CPU tests into `release_cpu.py`/CI; strengthen the 3 weak test suites; fix fail-closed/barrier violations in `model_execution.py`, `native_flow.py`, and `async_io.py`.

### Systemic Unification Landing and Verification Receipt (`17260d44..8e5ba306`)

All 7 systemic unification tracks landed on `main` across 4 file-disjoint commits:

- `55cc1b14` (**Track A / Classes 1–3**): Pinned `f4266c20` wire tags + dual-tag decode aliases for all 11 moved persisted dataclasses in `astrolabe/design/types.py` and `DataclassCodec`; added canonical `astrolabe/utils/atomic_io.py::publish_bytes_exclusive` across all 5 design writers; fixed symlink non-dereferencing (`os.path.abspath` + `validate_not_symlink`), journal-before-blob compaction ordering, `ModelReady`/`CallKey`/delivered-root-raw retention closures, and single-source `PAE_MATRIX_LOSSES`/`PDE_MATRIX_LOSSES`/`CONTACT_PROBS_LOSSES` in `astrolabe/config/loss_metadata.py`; strengthened `tests/test_refinement_worker.py` and added `tests/test_systemic_storage_and_wire_identity.py` (21 tests; 11 Track A suites `185 passed` in SIF).
- `30287024` (**Track C / Class 6**): Completed `protein_beam_contract.py` `_contract_source_paths()`; separated `_internal_init_params` from public mutator config validation across `base.py`, `ligandmpnn.py`, and `dynamicmpnn.py`; deferred `Bio.PDB` / transitive `file_parser` imports across `losses/{channel_hole,structure,interaction}.py`; added `astrolabe/cli/__main__.py` and `scripts/validation/_cli_compat.py` across all 4 `posthoc_*.py` scripts; migrated `examples/02_composable_sequence_search.py`, all 7 `verification/**/*.py` scripts, and `docs/development/08_evaluator_score_execution.md`; added `tests/test_systemic_contracts_and_hygiene.py` (`56 passed` across 9 suites in SIF).
- `452089f6` (**Track B / Classes 4–5**): Added `isolated_runtime_context()`, re-entrant `bind_runtime_context()`, and isolated-state support in `runtime_context.py` / `global_config.py`; unified `pipeline_*` hooks into one `ContextVar`; fixed direct `pipeline_driver` runner module identity (`_RunnerModuleProxy`) and per-repeat isolation; bound owning `runtime_context` across `LossEngine`, `LegacyContext`, `posthoc/{refold,hipae}`, `structure_processors/{base,haddock3,peptide_docker,autodock,hole_scan}`, `selectors/{utils,hotspot,leaves,hole}`, `initializers/structure`, `pipeline_{setup,init,eval,outputs,logging,driver}`, and `mutators/wrappers/{ligandmpnn_utils,ligandmpnn_run,proton_pottsmpnn_runner}`; tracked owned PGIDs in `process_lifetime.py` and preserved primary probe errors via `managed_process_scope` in `doctor.py`; strengthened `test_phase6c2_pipeline_init.py` and `test_phase6c3_pipeline_eval.py`; added `tests/test_systemic_runtime_context_and_process_lifetime.py` (`262 passed` across 18 suites in SIF).
- `8e5ba306` (**Track D / Class 7**): Migrated `task_startup.py` to `PersistenceLayout`; upgraded `scripts/validation/architecture_ratchet.py` to pure-AST alias-aware enforcement; enrolled ratchet + storage/retention/history/guard suites in `scripts/validation/release_cpu.py` and `.github/workflows/release-cpu.yml`; fixed fail-closed guards and async archive cancellation barrier in `model_execution.py`, `native_flow.py`, and `async_io.py`; added `tests/test_systemic_ratchet_and_guards.py` (`124 + 22 passed` in SIF).

Integrated verification on clean detached `HEAD` (`8e5ba306`) inside Apptainer SIF (`/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif`):
- `python scripts/validation/architecture_ratchet.py --details`: exit `0`, 0 regressions, tightened `global_config_prod_files: 7 -> 1` (sole remaining: `astrolabe/core/runtime_context.py`) and `legacy_type_alias_prod_lines: 6 -> 0` (12 of 23 metrics now locked at `0`).
- Integrated systemic + strengthened suites (7 files): `110 passed, 0 failed` in 44.63s.
- Full `python scripts/validation/release_cpu.py -q --tb=short`: ratchet PASS, `497 passed, 5 skipped, 2 subtests passed`, with 3 pre-existing failures from `a8697cde` in `tests/test_remaining_state_protocols.py` (`esmfold2`/`opendde` missing `_pool_lock` and `rf3` shutdown exception wrapping; outside this audit scope and untouched).
- Untested boundaries: No GPU inference, SLURM cluster execution, or end-to-end GPU posthoc refold run was performed (CPU/contract/SIF runtime verification only).

### Follow-Up Landing (`ac9d25f0..a0c5ea6c`): M09 Pooled Wrapper Unification & Phase 6C-5

- `ac9d25f0` (**Systemic M09 Pooled Shutdown Contract**): Swept all evaluator and initializer wrappers and unified M09 cleanup fencing and single-fault exception identity across all four persistent pooled runners (`ESMFold2Runner`, `OpenDDERunner`, `RF3RunnerService`, `Mol1Runner`) without weakening `tests/test_remaining_state_protocols.py`; added 20 parametrized regression tests in `tests/test_wrapper_m09_shutdown_contract.py` (`30 passed` with `test_remaining_state_protocols.py`, `57 passed` in `test_wave2b_evaluators_b.py`, full `release_cpu.py` exit `0` with `500 passed, 5 skipped`).
- `a0c5ea6c` (**Phase 6C-5 Reverse `run.py` Import Removal**): Rebased `b8eee7af` cleanly onto `8cf8d1b5`, preserving all `a8697cde` and Track A–D fixes while removing all 9 non-CLI reverse imports of `run.py` (`run_module_reverse_importers: 10 -> 1`, sole remaining: `astrolabe/cli/app.py`; `151 passed, 0 failed` across 11 targeted SIF suites).




## RFD4 inverse folding 的配体坐标 selector（2026-12-10）

`mutator.mutator_terms.rfd4.movable_ligand_selector` 随每轮已接受的母本解析，继续使用既有的 `inverse_folding` 注册项、RNG、Proteina 权重和采样循环。Astrolabe 对选中的原子取消 `C_CRD`，保留这些 token 的原生 flow 更新，对其余 token 继续应用原生目标坐标边际分布。原子名称、元素、电荷、连接关系和供受体条件仍通过原有输入路径传递。

- A/B/D：TMP15–ZBV 实例的 CLI 与 f102 真 GPU 检查覆盖整体配体、默认配置及适用模式。CLI `run --standalone ... --dry-run` 对 `mode=partial` 加此 selector 返回启动错误。既有固定配体请求在当前 worker 的 `validate` 入口得到 43 个固定重原子，最大偏差 0.00072 Å。真实 ZBV 结构的原生 `prepare` 对单独放开 `O2D` 的请求生成 42 个固定原子和一个可动原子。
- C/E/F：RTX 3090 上从 Stage C step 0 父本调用 `uplift run astrolabe`，seed 40549987 的 60 步原生模型加载 40 个序列位点、43 个采样配体原子和 0 个固定原子。模型输入中 Cys13 SG 与 ZBV CAB 的单键及产物电荷通过检查。候选相对父本的配体 RMSD 在蛋白 Cα 拟合后为 8.27 Å，在单独拟合配体后为 2.69 Å。首次技术失败保留为同一任务下的重试。项目运行 `6f4d390112f647cdbfa88d520ff78780`，配置名 `TMP15-RF3Pocket.v1-rfd4-mobile-20274993`。`scripts/validation/architecture_ratchet.py` 通过。

## 串行 beam 按父本轮换 mutator（2026-12-10）

基线 a531bacc；搜索及父本恢复继续由 configured refinement / native refinement 拥有。
详细语义见[独立提案](beam_refinement.md#独立提案)。f102 证据目录：
`/tmp/zpzeng/astrolabe-cycle-cli-1796891092295`（profile 的位置为 GPCR rev37 inputs 下的 profiles/）。

- A3/A6、B1/B3、D1/D2、F1/F3/F4、G1：PASS（CPU）。用 checkout 的
  `./scripts/astrolabe run -t profiling_cpu_example -o <证据目录>/cpu-overlay.yaml`，
  无 GPU 的 Astrolabe_a13_schema_runtime_20261118.sif 实际执行两个带不相交位点选择器的 MCMC alias；
  12 个 slot，各改变两个位置。第二代两个父本交错执行，各自从 Left 重新开始。
  未设 cycle 的 stack-overlay.yaml 对照中，两 alias 在同一步各改变一个位置。
  CPU 运行的 01_evaluations.jsonl 记录各 slot，模型调用未被模拟为生产结果。
- B4/C6/D7：三个原始 profile 各以 `./scripts/astrolabe run --standalone PROFILE --no-chdir --dry-run`
  通过（GH_WEIGHT_AF3、GH_WEIGHT_LIGANDMPNN 指向本机权重）。不存在的 alias 和显式 bootstrap
  各以 exit 2 拒绝。01_prepare.py 单独调用原生组件准备：三份均构造两个实际 mutator
  及 ABC 输入；只将 TY3 资源路径换为 f102 对应输入，未启动模型。
- F2/F5/F6/G6：CPU 搜索和架构检查可验；分支只交付给父 owner，
  **全生产 preflight 在本基线 BLOCKED**：原始评分量 legacy_native_token_ipsae_min
  需要另一个已存在的 971fa6a4。没有更换评分量或纳入该提交。
  三个生产 trial 的 RFD4 / LigandMPNN / AF3 数值结果及 TY3 资源准入均未验证。

## RFD4 串行 repeat 的单卡常驻（2026-12-10）

`RFD4Backend` 通过 `NativeModelClient` 借用批次拥有的进程。模型、环境和设备身份相同才能复用。并行持有的另一个 alias 使用独立客户端。磁盘命中沿用原有 CPU 校验。新生成的提案在同一 worker 内完成准备、采样与校验。[运行说明](rfd4_codesign.md#模型常驻与计时)

实测使用 f102 同一张 RTX 3090、同一容器、原生权重 `a06e2509`、两个独立空结果缓存。`TMP15-RF3Pocket.v1` 固定 ZBV，动态释放 40 个口袋位点，保留原始配体原子氢键角色、Cys13–ZBV 共价键、bf16-mixed 与 60 步。两版各完成 2/2 个样本。基线为 `a7147dd7`。Uplift 基线运行 `305f81611ba4451fa16b69d381404772`，常驻运行 `3cbf4278c99640739b6e9745fdbdfdce`。证据根目录为 f102 的 `/tmp/zpzeng/r4res-n8hsqety`。

| 提案 seed | 基线 mutator 秒 | 常驻 mutator 秒 | 常驻原生采样秒 | 新旧蛋白序列 |
| --- | ---: | ---: | ---: | --- |
| 40549987 | 176.92 | 133.05 | 70.15 | 相同 |
| 40549988 | 133.73 | 58.95 | 23.23 | A 链第 20 位从 G 变为 A |

- **B1/C1/C2/C3/D3/D6/D7/G1/G2/G4 — PASS**。真实入口 `uplift run astrolabe` 以 `--backend local --jobs 1 --devices 0 --gpu-admission shared --gpu-admission-wait no-wait --task-memory-mib 23500 --model-lifetime batch` 运行。证据目录中的 `final.yaml`、`hosts.json`、`runtime.json` 和 `final-uplift` 分别对应 `--input`、`--config`、`--astrolabe-runtime-config` 和 `--output`。基线改用 `baseline.yaml`、`baseline-hosts.json`、`baseline-uplift`。最终两次提案记录同一进程 4023071、同一实例 `9457ddd497a94fdc9a146bf456a007ab`、请求序号 1 和 2，第二次采样前后所有权重均在 `cuda:0`。批次结束时确认该 PID 已退出。
- **A3/C5/E1/E2/E3/E5/E8/G6 — PASS**（限表中两个提案）。`python3 01_compare.py` 按 seed 配对，核对请求、设备和生成坐标。全 mutator 时间取两组 `info.log` 的 `duration_ms`。原生时间只覆盖 `run_generation`。两个常驻样本均保留共价单键，43 个固定配体重原子的 RMSD 均为 0.00048 Å。与基线按原子名匹配的坐标未拟合 RMSD 分别为 0.01391 Å（2032 个原子）、0.01382 Å（2020 个原子）。该配置的 `torch_deterministic` 为 false。第二个 seed 在一个允许设计的位点得到不同序列。
- **F1/F2/F3/F4/F5/F6/G3 — PASS**。既有架构检查的 evaluator journal 路径重复声明改为取 `PersistenceLayout.trajectory_root`；结果路径沿用原值。`python3.11 scripts/validation/architecture_ratchet.py` 与 `git diff --check` 通过。测试范围为同一 CLI 的串行单卡 repeat；独立作业间共享、多 GPU 和 TY3 耗时未测。

## RFD4 常驻 mutator 与原生采样的耗时差（2026-12-10）

`TMP15-RF3Pocket.v1` 使用上节相同的 f102 RTX 3090、固定 ZBV、40 个动态设计位点、原生权重、60 步和 bf16-mixed。基线是已经支持 GPU 常驻的 `ae871673`。两组都从空的 RFD4 结果缓存开始。通过 `uplift run astrolabe` 各提交一个串行 repeat 批次，基线 2 次，本次 3 次。

| seed | 基线完整 mutator（秒） | 本次完整 mutator（秒） | 本次原生采样（秒） | 本次完整 worker（秒） |
| --- | ---: | ---: | ---: | ---: |
| 40549987，首个请求 | 133.05 | 114.49 | 72.49 | 77.30 |
| 40549988，热请求 | 58.95 | 29.81 | 23.70 | 25.47 |
| 40549989，热请求 | — | 29.89 | 23.83 | 25.58 |

同一热 seed 的基线原生采样为 23.23 秒，完整 mutator 与采样的差从 35.72 秒降为 6.11 秒。旧版冻结和计算提案时多次构造完整后端指纹，CPU 核验多次重新导入 Proteina/Torch，repeat 之间还会重新读取权重内容。现在冻结记录只携带绑定完整指纹的摘要，派发前一次检查同时核验冻结记录与当前资产。原生包清单发生变化时重新枚举文件名，每次核验仍逐文件读取状态。CPU worker 每次重新解析配置，连续兼容的 repeat 共用该进程。

两个热请求的 worker 准备和校验合计分别占 1.77、1.75 秒。派发前和生成后的身份核验合计分别占 2.00、2.02 秒。剩余约 2.3 秒包含冻结输入、运行时通信和发布产物，本次没有将这几项单独计时。首个请求还包含环境初始化、模型启动和首次权重读取。

3 个样本使用同一 GPU worker（PID `404858`，请求序号 1 至 3）。两个共有 seed 的完整科学请求、原生配置、权重、设备和 21,286 个依赖文件的身份均与基线相同。3 个产物均保留 Cys13 SG–ZBV CAB 单键和 43 个固定配体重原子，固定原子对齐 RMSD 均为 0.000483 Å。

基线 Uplift run `3cbf4278c99640739b6e9745fdbdfdce`，本次 `f12e974007e74167b84e392db5e57fb0`。复现配置位于 f102 的 `/tmp/zpzeng/r4gap-vae84t6t`。在该目录运行：

```bash
uplift run astrolabe --hosts local --backend local --jobs 1 --devices 0 \
  --gpu-admission shared --gpu-admission-wait no-wait --task-memory-mib 23500 \
  --model-lifetime batch --config hosts.json --astrolabe-runtime-config runtime.json \
  --input layout.yaml --output layout-uplift
python3 02_measure.py /tmp/zpzeng/r4res-n8hsqety/final-uplift layout-uplift
python3 03_compare.py /tmp/zpzeng/r4res-n8hsqety/final-uplift layout-uplift
```

已完成批次的计时可直接执行后两条读取。重新测量新生成的耗时时，选用新的输出目录和空的 `cache_dir`。

## GPCR RFD4：去除固定伙伴链、同父本原生批采样（2026-12-10）

基线 c3374b29。局部验证目录 /tmp/zpzeng/rfd4-gpcr-batch.RAyLWI，三臂 rev37
的 CHRM1–NVP / seed 70501，372 aa 受体、NVP、27 aa G11 α5。预算缩为 4 次
AF3；RFD4 权重 a06e2509、bf16-mixed、60 步。只在 f102 的单张 RTX 3090 验收，
不部署 TY3，不修改生产批次。使用该目录的 case.yaml、hosts.json、runtime-qualified.json：
`uplift run astrolabe --hosts local --backend local --jobs 1 --devices 0 --gpu-admission shared --gpu-admission-wait no-wait --task-memory-mib 23500 --input case.yaml --output out-env2 --config hosts.json --astrolabe-runtime-config runtime-qualified.json --model-lifetime batch --keep-worker-attempts --results all`。

- A/B/D/E/G (PASS，本例)：运行 faf08caef75c476eb4243fe04922e6e7 交付一条轨迹。
  缓存组 c074624f037c 的两个 manifest 记录同一原生请求 1、同一模型实例、
  实际 validation_step batch_widths=[2]，有序成员 0 和 1。RFD4 均只收到
  A/B，两个独立释放掩码分别为 82/89/172/340 和 169/314/318/343。
  AF3 catalog 四份坐标均有 A/B/C，C 序列相同；两个 RFD4 输出的 A 序列
  分别与不同的 AF3 产物逐位相同。其余两份对应起点与 LigandMPNN。
- C (PASS，物理批宽而非加速倍数)：一次 run_generation 采两个候选，冷请求
  原生 sampling_seconds=121.69。没有同卡、同条件的单样本计时对照，不推算吞吐比。
- F (PASS)：python3.11 scripts/validation/architecture_ratchet.py，git diff --check。
- 失败保留在 failure1/2/3.json：共享源码树中的私有旧结果不可读，改为只读挂载
  实际源码/config；首次裁剪后目标分区仍含 C，修正在条件规划入口；为原生 AE
  补齐只读源码快照的空目录 runs/pretrained/autoencoder/val_stuff 后成功。
  这些都是同一验收样本的技术尝试，不算独立设计。多 GPU、DRD1、TY3、
  大于 2 的实际批宽和长期吞吐：本次未测。

## 2026-12-14 · Minimal main vdM adapter port

Status: validated on an owned detached worktree based on
`ea2f6b26b8f9153e14d3b52b6d7f9cf77f0b6bf0`; production activation is pending.
The port reuses the core adapter and native observer wiring from `4f5de2ce` and
`91b33050`, without merging their other branch changes. Main's runtime context,
non-vdM initialization, scoring and resource owners remain in place. The two
missing native loader/audit owners are limited to the worker's dependency
closure; unrelated posthoc CLI/goal/packing features are excluded.

Applicable acceptance: A3; B1-B5; C1, C6-C7; D1, D6-D7; E5, E8;
F1-F6; G1-G6. Evidence for this port is retained under
`vdm-design/.local/candidate-repair-20261214`:

| Check | Status | Retained evidence |
| --- | --- | --- |
| Owner/API compatibility and qualified loader closure | PASS | Independent review; only the vdM integration files and existing owners changed. |
| Architecture ratchet and patch whitespace | PASS | `main-port-ratchet.json`; all 23 metrics at their ceilings; `git diff --check` exit 0. |
| Non-vdM startup without the optional core installed | PASS | `main-port-sif-checks.json`; an import finder rejected all `vdm_design` imports while shared startup/recovery and no/disabled-vdM requirements passed. |
| Enabled, disabled and null vdM params selection | PASS | Same SIF receipt; existing pipeline-init tests: 4 passed, 6 deselected. |
| Actual main CLI with the installed 0.2.0 wheel | PASS | `native-astrolabe-main-v1/run-result.json` and `summary.json`; exit 0 in 307.583 s, unchanged scientific input, 29 native observations and one accepted A:D273S proposal. |
| Canary source matches this port | PASS | All 545 files in `native-astrolabe-main-v1/astrolabe-sources.json` match; canonical source digest `666cfdf2e89398d4f054ec016e50338ea3093f59102226b687653eada1612e01`. |
| Production main and historical runtime activation | PENDING | Performed after review by the integration owner; this detached worktree does not alter the main checkout or installed packages. |

The CLI evidence includes the final candidate SHA and native acceptance receipt.
The accepted structure passed the frozen core's interaction and repulsive-pair
policy with unchanged heavy coordinates; this check does not establish affinity,
folding or experimental activity. No new energy threshold, scientific input or
core/worker implementation was introduced by the main port. Existing main
recovery and the library's validated checkpoint owner remain in place; this
canary records a fresh run, not an additional interrupted-resume benchmark.

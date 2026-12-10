# 普通 Trial：继续消费同父候选，切换父证据才停发旧批次

本回放记录默认同步供给。后续显式开启的后台补货及仪器化时序对照见[普通 Trial CPU 预取](proposal-prefetch.md)。

**普通及可恢复 Trial 的容量开关。** `ASTROLABE_PROPOSAL_BUFFER_SIZE` 是供给器最多
允许同时存留或在途的**槽数**，不是 `proposal_batch.count`（一批的科学抽样上限），
也不是 `dispatch_count`（提前准备的输入槽上限）。开关不写入这两个字段。不指定
环境变量时保留原有路径；批次未配置时容量 1 保留串行 RNG，更大则拒绝。选择了
批次策略时须从原任务继承或显式提供 count；环境变量不能补这个必填项。

目前显式容量仅用于同步、unordered、单一 MCMC substitution 的普通或可恢复轨迹。
供给器在 native refill 或 journal 读取前为完整批次预留 count 个槽，剩余空间不足
以容纳整批的配置在启动时拒绝。返回后按实际 draw 数计费。批次是不可拆的回执，
游标前移不释放仍存留的 draw；换批或失效才释放。每份**额外**在建或已缓存的
兄弟输入再占一个槽，按需派给当前 Trial 的输入不在队列内。槽满只推迟可选准备，
轮到原 draw 时现场准备，不跳过、不补抽、不延后未知请求的对账。
例如同为 count=2、dispatch_count=2，容量 2 只容整批，容量 3 还可提前准备
一份兄弟输入。这个上界按槽而不是按字节计，也不是去重后的序列数。
跨批 prefetch、分支搜索、proposal-only 不消费该有界路径；不会自动关闭预取后继续。
Python 安装的自定义回调不能用于恢复。

供给回执分别记录 buffer_capacity、draw_capacity、retained_draws、dispatch_count；
readiness.json 的 metric.supply_slots 给出包含在途预留的峰值及构成、实际存留峰值、
成功提前准备数和因满而停止准备的次数。invalidations 记录父标识、原因与失效后缀。
恢复沿用 journal 的容量与原生 draw 游标；容量不写入科学 count 或随机种子。

**修复对象是阶段试进失败后的分数交接，不是抽样或接受规则。** 普通 Mutation Decision 拒绝时，由 `Decisions` 清除待提交编辑，并返回最后接受修订的评价。直接试进阶段时，事务会复制来源 `StandardScores`，以便独立准备试进；`aa91b35` 即使目标评价未通过 gate，也把这份防御性副本返回给下一步。`TrajectoryProposalSupply` 以评价对象身份区分父证据，因而把同一份已接受评价视为已变，每步清池、从新的 step seed 另抽。现在直接试进回退后仍返回原来源证据；试进成功仍由原 owner 更新最后接受修订的评价。接受突变、提交阶段或实际证据变化时，下一步不会从旧批次派发。

`proposal_steps/supply-*.json` 记录准备好的批次；`step-*.json` 记录实际交给 Trial 的一个 draw，不代表 Evaluator 成功或 Decision 已提交。两种回执现在都记录 `parent_evaluation_invocation_ids`，可与 `execution_audit.json` 中的接受、阶段重评估和实际输入对账。没有已观测的来源调用时，列表为空；不把回执当作续跑授权。另将 ProteinMPNN 检查用的 ProDy 间接导入移到 MPNN 分支，纯 MCMC 不再因未选后端的包缺失，在创建供给器时中止。

## CPU 验收

证据根：f102 的 `/tmp/astrolabe-trial-supply.idBX7j`。使用登记的 `Astrolabe_a13_schema_runtime_20261118.sif:/alphafold3_venv/bin/python`；未加 `--nv`，`CUDA_VISIBLE_DEVICES` 为空，profiling 不采 GPU。真实入口是 `python -m astrolabe run --profile --standalone TASK --no-chdir [--overlay OVERLAY] -- …`；Sequence 与 Dummy 都不会启动结构预测，MCMC 通过一个真实常驻 CPU daemon 处理每轮请求。

每个可完成的运行有 1 次根评价、4 次 Trial 尝试（`steps=5`），另有配置要求的阶段重评估。固定 seed 17、预算 1 个共享 Segment 位点，A/B 各有固定前、后缀，并共享 5 个可编辑位点；MCMC 只允许 W/Y，默认对照使用目标 `0` 且关闭 Metropolis，突变同分即拒。DummyCPU 发布固定 `plddt=0.625`，不写结构；除 `k1`（每批 1 个 draw）外，显式批配置为 `unordered`、每批 3 个 draw。普通路径对照未设置 `mutator.proposal_batch`。

| 对照 | 从回执核对什么 |
| --- | --- |
| `pinned/rollback` → `qualified/rollback` | 同为父修订 0、同为 4 次突变拒绝；0–4 步的 Dummy 试进各执行一次、各被 gate 拒绝。按步骤 1–4，修复前的 `(supply_step, draw)` 是 `(1,0) (2,0) (3,0) (4,0)`，修复后是 `(1,0) (1,1) (1,2) (4,0)`。因此实际 MCMC 请求由 4 个降到 2 个；Dummy 自己成功返回并不替换父证据。 |
| `qualified/stage_cut` | 第 1 步的 Sequence 候选被拒；`step == 1` 才试进 Dummy，实际重评的是原父序列。阶段提交仍为父修订 0，但第 2 步的证据 ID 改为 Dummy 的调用，供给从批次 2 的 draw 0 开始，而不是发批次 1 的 draw 1。 |
| `qualified/accept` | 目标改为 A 的 W/Y 比例。第 1 步由 `0/13` 升至 `1/13`，原有判定接受；第 2 步用父修订 1 和批次 2 的 draw 0。接下来 3 次突变同分拒绝，继续在批次 2 中顺序派发。 |
| `qualified/reject`、`qualified/k1`、两份 `legacy` | 无试进的同父拒绝仍按配好的游标走；`count=1` 每步从本步批次的 draw 0 开始；全部均只评估一个 Trial 候选。比对了 opt-out 前后的实际输入和接受记录。固定前后缀保持不变；共享位点在 A/B 的两份投影算一个预算。 |
| `qualified/decision_error` | 原生决策 gate 的受控除零发生在成功评价之后，运行失败但保留已执行评价、已发 draw 和原父修订，不另发请求。 |
| `qualified/lost_reply` | 真实 CLI 和常驻 daemon 完成前三步；第二次批次请求的真实响应在客户端读取后被故障注入扣留，没有交给供给器。owner 报 `RequestOutcomeUnknown`，CLI 退出 1；请求 trace 仅有第一次成功、第二次未知，无第三次请求。旧批次和三个 step 回执保留；无 step 4 的 proposal、评价或接受记录。 |

在证据根，每个场景的生效配置、试进/接受记录及实际评价输入位于 `<phase>/<scenario>/out/trial_supply_control/001_run/{config.yaml,execution_audit.json,proposal_steps/}`；请求 ID、结果和时间在同场景的 `requests.jsonl`。输入为 `task-k3.yaml`、`task-k1.yaml`、`task-control.yaml`，场景 overlays 和 CLI 参数见 `dummy.yaml`、`stage-cut.yaml`、`accept.yaml`、`sif-cases.sh`；对账命令及结果见 `receipt-checks.sh`、`checks.log`。受控丢回复使用 `drop-proposal-reply.py` 从同一 Python CLI 入口运行，只改当前进程的收包行为；它并不重写 daemon 生产或 Trial 消费。用户首选的宿主 Python 路径对照为 `baseline/reject/cli.log`（原来的 ProDy 导入失败）和 `fixed/reject/cli.log`（移走不相关导入后能进入 worker 启动，但宿主环境没有 Torch，未安装）。端到端结论以上述 SIF 运行作准。

## 同步备货不是等待重叠

当前 `stage_next` 同步等待 `run_proposal_batch` 完成后才派发当前 draw，再进入 `perform_evaluation`。一个批次内的后续 draw 已就绪，所以没必要再等 daemon；这不是在 Evaluator 执行时后台补位。区分两者的可复核判据是：比较同机 profile 中 Mutator 的 `ipc.model_request_wait` 与实际 `evaluator.evaluate` 区间，并用请求/调用 ID 对账。上述回退对照中，修复前 4 个、修复后 2 个 Mutator 等待区间，与各自 10 个 Evaluator 区间均无重叠。后续 draw 不发新请求只证明批次复用。有真实重叠还需实际请求等待与评价区间相交，并以相同派发内容和请求量对照评价前等候，而不是用丢弃更多候选换表面吞吐。

本次未增加重叠：现有普通 Trial owner 只提供同步请求；若在最后一个 draw 评估时提前填下一批，同一父修订可能在该次评价后失效，原来不会发出的请求也会被执行。现有 `count` 限制每批 draw 而非授权这类额外生产。把同一批分成前缀和后台尾部则需要另定请求/抽样连续性；当前 batch route 也不支持 typed search、持久恢复或 transition-consistency gate。不改这些边界，不以 Sequence/Dummy 的 CPU 时间推断 GPU 加速。

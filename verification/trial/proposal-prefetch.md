# 普通 Trial：核验下一批 Mutator 提案的 CPU 预取

当前 `prefetch/inject.py` 用 `stages.default.evaluator=[]` 的候选来源入口注入
纯序列等待，Dummy 仍通过其真实 `evaluate` 注入等待。原生 MCMC 回复的延迟和
扣留逻辑保持不变。纯序列等待不再位于 `evaluator.evaluate` span 内；下面固定旧
提交的运行数据与 `report.py` 的 Evaluator 时间窗口口径属于历史证据，不能用来
证明当前候选来源路径的时间重叠。

使用真实的 `astrolabe run --standalone`、同一个常驻 MCMC CPU daemon、Sequence 与不写结构的 Dummy。回放比较同一候选源码的 `mutator.proposal_batch.prefetch: false/true`，另保留功能开发前的 `c490dfc` 同步对照。只执行即时 CPU；不排队、不启动结构预测、不使用 GPU。

固定 seed 17、`steps=5`（步 0 初始评价，步 1–4 各消费一个 draw）、`unordered`、K=1、全局及 MCMC 预算各为一个共享 Segment 位点。Selector 以 `segment` 为 identity，只允许改 A/B 的第 8 位。两个 protomer 各 13 个残基，固定前后缀和其余位点不变；实际派发的两条序列在该共享位点改为 W 或 Y，算一个 edit。Sequence 的评分为 A 链 W/Y 比例 `WFrac`，根为 0，第一次评价的候选为 1/13。成功切换阶段时 DummyCPU 用 0.625 pLDDT 重评原父序列，不提交被拒绝的突变。

## 复现命令

在包含本验收目录的工作树执行。以下 `2629ec7` 同时包含配置和运行时；无需切换当前分支或 main。f102 使用已登记的 a13 SIF，不传 `--nv`，清空 `CUDA_VISIBLE_DEVICES`。宿主 `python3` 用已有 PyYAML 读生效配置；模型 daemon 使用 SIF 的 Python。

```bash
VERIFY=$PWD/verification/trial/prefetch
E=$(mktemp -d /tmp/apf.XXXXXXXX)
CANDIDATE=2629ec7
git worktree add --detach "$E/base" c490dfc
git worktree add --detach "$E/candidate" "$CANDIDATE"
python3 "$VERIFY/replay.py" --source "$E/base" --out "$E" --mode base \
  --cases native reject accept stage
python3 "$VERIFY/replay.py" --source "$E/candidate" --out "$E" --mode paired \
  --cases reject --repeat 3
python3 "$VERIFY/replay.py" --source "$E/candidate" --out "$E" --mode paired \
  --cases native accept stage unknown unknown-change
python3 "$VERIFY/report.py" "$E" > "$E/report.json"
```

每个子目录的 `command.txt` 记录原始命令；`execution.json` 记录源码、机器、进程退出码和退出后 daemon PID epoch/socket 核对。使用短 scratch 路径，给 UNIX socket 路径留足长度。无延迟场景直接执行 `python -m astrolabe`。其余场景由 `inject.py` 在 CLI 进程启用两个回放接缝，再运行同一模块入口。每份实际收到的 MCMC 回复仅在原 `_read_frame` 读出后、交给请求 owner 前增加等待；Sequence/Dummy 只在实际 `evaluate` 返回之前增加等待。不会替换 daemon、请求 payload、模型输出、Evaluator 的调用或结果。故障场景的第二份原生回复被读出，但在延迟后不给请求 owner，改抛 `TimeoutError`；原传输代码据此报告 `RequestOutcomeUnknown`。故障场景的 CLI 退出 1 是预期结果。

| 场景 | Mutator 回复 / Evaluator 注入延迟 | 要核对的行为 |
| --- | ---: | --- |
| `native` | 0 / 0 ms | 不加延迟的本机开关对照，不要求超轻 CPU Evaluator 有可测重叠。 |
| `reject` | 550 / 650 ms | 四次 draw 全部 gate 拒绝，父证据不变。第二至第四次用上一评价中发起的请求结果；draw 和原生请求 seed 与关闭预取相同。 |
| `accept` | 550 / 650 ms | 第一次 Mutation Decision 接受并更新父修订；旧父的第二批请求正常完成但不派发，下一步从新父取结果。 |
| `stage` | 550 / 650 ms | 第一次 Mutation Decision 拒绝；原父从 Sequence 成功试进 Dummy，修订仍为 0，评价调用 ID 变化。旧 Sequence 证据下的准备结果不派发。 |
| `unknown`、`unknown-change` | 1200 / 250 ms | 第二份回复都不交付。后一场景先接受第一个 draw 再处置仍在途的旧父请求；原已接受记录保留。两场景都不继续请求、不派发 step 2。 |

`report.py` 使用 `config.yaml`、`execution_audit.json`、`proposal_steps/{supply,step,prefetch}-*.json` 和 `requests.jsonl` 对账。它用实际请求 ID 在 `out/profile/*/events-*.jsonl` 找到 `ipc.model_request_wait`，再与同一进程的 `evaluator.evaluate` 按时间区间相交；比较的不是线程数，也不是设置文件中的并行标记。K=1 的评估前 IPC 等待定义为**本步使用的 IPC 区间与「上一步 Evaluator 结束至本步 Evaluator 开始」区间的交集**，不等于该间隔的全部关键路径；同时报告后者供区分。统计只用 `reject`，按三组同步/异步运行比较步骤 2–4（每种模式 9 个匹配的步间间隔）；顺序按重复轮次交替。注入的 client/Evaluator 等待不会重现 GPU 或生产后端负载，不据此估算它们的加速。

## f102 实测：相同的四个 draw，预取移走了评估前的 IPC 等待

同父拒绝运行中，关闭和开启预取时每次都是 **4 次 MCMC 请求、5 次 Sequence 调用**（含根），实际派发的 draw、原生 seed、Selector 限定位点、Evaluator 输入、Loss 和接受记录相同。三组重复中，预取有 9/9 次和上一评价实测相交；同步为 0/9。

| 拒绝场景：步骤 2–4 的 9 个匹配间隔，毫秒中位数 | 同步 | 预取 |
| --- | ---: | ---: |
| Mutator `ipc.model_request_wait` 全段 | 552.792 | 568.838 |
| 上一步 `evaluator.evaluate` 全段 | 650.519 | 650.484 |
| Mutator IPC 与上一步评价相交 | 0 | 549.608 |
| 上一步评价结束后、本步评价前尚未完成的 IPC | 552.792 | 0 |
| 上一步评价结束到本步评价开始的总间隔 | 874.749 | 316.410 |

没有缩短单个 MCMC 请求。上述等待转移发生在客户端和 Evaluator 分别注入 550/650 ms 延迟的回放中。

无延迟开关对照也得到相同的四个 draw 和分数，但三个异步 refill 与上一评价均不相交；Sequence 评价约 0.2–0.4 ms。这个未注入的 CPU 对照不证明性能收益。

| 场景 | 实测终态（候选 `2629ec7`） |
| --- | --- |
| 接受第一个 draw | 旧父修订 0 下的第二批正常返回，`prefetch-000002.json` 标记 `discarded / accepted`。它的请求 ID 不在任何已派发的批次中；第 2 步改用父修订 1。预取为 5 次实际请求，同步为 4 次；两者都只派发 4 个 draw。 |
| 成功切换到 DummyCPU | 第 1 步候选被拒，Dummy 对原父序列重评并成功进入 `retry`。父修订仍为 0，但证据由 Sequence 的 `evaluation-000001` 改为 DummyCPU 的 `evaluation-000003`。旧批次正常返回但标记 `discarded / stage_changed`，不派发；请求仍是预取 5 次、同步 4 次。 |
| 同父未知、接受后旧父未知 | 两组各只有 2 次实际请求、2 次实际评价（根、步 1）和一个已派发 draw。第二份回复的传输 ID 同故障注入回执一致，原生 trace 为 `RequestOutcomeUnknown`；没有重发、没有步 2。接受后未知时，接受日志先于扣留回复日志，修订 1 保留，旧父预取标记 `unknown / accepted`。 |
| 终止与清理 | 所有成功预取运行最后一次是给步 4 的批次，没有步 5 请求或回执；两类未知以失败退出。在全部 20 次运行退出后，未发现任何原 daemon PID epoch 仍存在或保留的 owner socket。 |

原始证据在 f102 的 `/tmp/apf.WjM2ei1G/`：`report.json` 汇总 4 个 `c490dfc` 基线与 `2629ec7` 的 8 组开关对照。各组的生效配置、原生候选 seed、实际派发、接受、阶段和评分回执均已对账。具体原始命令保存在各组 `command.txt`。

### 父状态提交后，只保留已发出的 alias 请求

`prefetch/mixed-accept.yaml` 是集成分支的单独对照，不计入上述 `2629ec7` 矩阵。复用任意预取 `command.txt` 的 SIF、bind 和环境参数，将源码与输出换到集成候选和新 scratch。向 `inject.py` 传 `--request-ms 1200 --evaluate-ms 250`，不传 `--withhold-reply`；向正常 CLI 添加 `--overlay "$VERIFY/mixed-accept.yaml"`。此配置令 MCMC 与 XMix 依次发出、各改一个不同共享位点，第一步接受后第二步为最后一步。检查首个旧父 MCMC 请求在接受前开始、接受后正常返回；预期 `prefetch-000002.json` 为 `discarded / accepted`，MCMC `completed`、XMix `not_sent`。总共 5 次请求（两批正式请求各 2 次、旧父预取 1 次），无步 3 预取。f102 实测：两个版本都先读到旧父 MCMC 回复，随后第 1 步接受，之后客户端才交付该回复。修复前仍发旧父 XMix，执行 6 次请求；修复后 XMix 明确记录为 `not_sent`，执行 5 次请求。两版的接受记录相同：步 1 接受为修订 1，步 2 从新父派发并拒绝；均无步 3 预取。有效配置、日志、原生请求及两个 `prefetch-000002.json` 在 `/tmp/astrolabe-prefetch-discard.8gychPTW/`。

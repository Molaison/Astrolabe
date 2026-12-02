# 普通 Trial：所有提案后端共用同父队列

f102 即时 CPU；原始回执位于 `/tmp/astrolabe-all-parent-supply.gf3zKv`，基线
`bfad591`。使用普通 Trial 原有的逐候选 Decision，未启动结构预测。
`vdm_bank_intake.py --sequence-only-candidates` 让真实 Sequence Evaluator
在步 0 提供已保留的结构，后续只验证候选派发；拒绝对照保留步 0 的结构和分数。
它不替换 Mutator、调度、接受规则或原生模型输出。

| 回放 | 实际观察 |
| --- | --- |
| 独立 Proton-Potts，EGFR 7D12 亲本、靶 His A31/A94、原 v6 CPU 后端 | 相同任务的 `count=3` 在基线退化为步 1–5 各一批，每批 1 抽；候选版在步 1、4 各备一批，按 `(1,0) (1,1) (1,2) (4,0) (4,1)` 领取。5 次候选评价均拒绝；同一模型 worker，实际生成 6 份，其中 1 份未领取。供给次数减少，不代表模型抽样数减少。 |
| NVP vdM ligand 受控结构，固定配体，预算 4 | 提案和 Trial 均返回 3 个不同组合，突变数 3/1/2；Designer 几何状态为 `built/reused/reused`。Trial 的 3 个 draw 均来自步 1 的批次，真实 Sequence Evaluator 逐个领取。 |
| 无激活日程、静态 `positions()` 的单一 PoreBlocker | 4 次候选来自两批；激活游标实际为 0、1、2、3，而不是按备货批次增长。 |
| PoreBlocker 只在步 1、3 激活 | 配置同样使用 `count=3`，但 `parent_batch_blockers` 标记激活日程并逐步准备。步 2、4 无编辑；步 1、3 的激活游标为 0、1。 |
| 既有 MCMC 异步补货 | 仍按第一批 3 抽、然后步 4 补批；既有 prefetch 回执标记 `consumed`。 |
| pH 命令入口 | 独立 Proton 协议可以消费任务声明的 `proposal_batch.count=3`；与 `placement.sample_count` 重复声明在预演时拒绝。 |

实际领取见各 `001_run/proposal_steps/step-*.json`，备货及失效原因见
`supply-*.json`，Evaluator 输入和决定见同目录 `execution_audit.json`。
这组回放验证公共调度和代表性后端，不等于重新验证所有模型权重或 GPU 吞吐。

# vdM 采样、同父领取和换父

f102 即时 CPU，证据根 `/tmp/astrolabe-vdm-sampled-bank.5XeoJc`。用
`design ph-binder --proposal-only` 和前轮 TNFα p10 优化复合物，保持 core Selector、
H–H/H–K/H–R 库、几何门槛、窗口 6.0–7.4 和突变预算 5。core 运行用已登记的许可 a13 SIF；
不排队、不加载结构预测模型。只有显式设置 `placement.sample_count` 才采样。

| 回放 | 实测行为 |
|---|---|
| 纯 vdM seed 17、18，各抽 4 个 | 每批 4 个不同的位点／身份方案，只有一个跨批重合；每个方案都有独立的 vdM 坐标。没有 Proton 请求。 |
| vdM→Proton，seed 17，抽 3 个 | 一次扫描、3 套不同坐标；同一 Proton daemon 加载模型 1 次、处理 3 个请求。每个请求绑定对应的 vdM 放置 ID。 |
| H–K 单位点对，试抽 5 个 | 1 个方案，随后 4 个 `vdm_candidates_exhausted`；无重复、无补零。与 `inventory_limit` 同时配置则在启动前被拒绝。 |
| 普通 Trial，同父 5 次拒绝 | 批容量 3。实际供应 `(supply_step, draw)` 为 `(1,0) (1,1) (1,2) (4,0) (4,1)`；第二批命中同一 daemon 的几何池。一次真正扫描，5 次按序派发的放置各异，没有评估第六个已准备但未领取的方案。 |
| 普通 Trial，第 1 步接受 | 旧批只派发 draw 0；第 2 步从修订 1、不同的 Evaluator 证据重新扫描，不能领取旧父的 draw 1/2。 |

当前 `vdm_bank_intake.py` 包装 `stages.default.evaluator=[]` 的候选来源入口：
步 0 采用已保留结构，后续只读 Trial 已派发方案的 vdM 坐标，并检查坐标序列
等于实际派发序列。Mutator、Trial、接受判定和分时回执均为原生。拒绝用显式接受 gate，
接受用同分 Metropolis。该控制**不是**重折叠，也不证明与 GPU Evaluator 有异步时间重叠。
看各 `001_run/proposal_steps/{supply,step}-*.json` 和 `execution_audit.json`，不要根据
待派发候选数推断实际 Evaluator 调用数。
该辅助入口不覆盖显式结构来源，也不生成模型样本或结构来源发布回执；上表保留的是
原运行的历史结果，本次接口迁移没有重跑这些 vdM 批次。

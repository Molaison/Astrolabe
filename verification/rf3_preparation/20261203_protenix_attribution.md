# #21 恢复 A20 的 Protenix 数值归因

同一张 RTX 3090、相同原生配置、关闭准备复用的短对照中，Protenix v2
首次可观测的前向差异出现在原子到 token 的均值聚合。一次先出现在第一步
denoiser 的 FP32 聚合，另一次先出现在输入嵌入的 BF16 聚合。原生聚合
用 `scatter_add_` 对映射到同一个 token 的浮点原子特征求和。

## 原条件和比较边界

使用 [#21 已恢复的 A20](20261203_replay.md) 及 301 行 A3M，沿用 a13
SIF、原 `protenix-v2.pt`、原 CCD、原生 `ProtenixRunner`、
Protenix `2475421477ab` 和 f102 GPU 0。有效配置为 seed 17、模型 BF16、
1 recycle、2 diffusion steps、1 sample、`enable_tf32=true`、
`skip_amp.sample_diffusion=true`、原生 diffusion shared-vars cache 关闭。
实际测得 denoiser 聚合为 FP32。模型处于 eval，`deterministic` 和
PyTorch 确定性算子开关均为原配置的 `false`。每臂一个独立模型进程，
仅处理首个 Evaluation 请求，轨迹步数由 4 缩为 1。各臂显式设置
`ASTROLABE_PREPARATION_REUSE=off`，用 16,000 MiB Uplift 本机共享即时
准入。运行回执记录的 GPU UUID 均为
`GPU-b3a1062e-f48d-03e4-a705-8a783a7f7192`。阶段观测沿用
`audit-12-sol@4e5bf7e` 的 Protenix stage observer，在隔离工作树增加
输入、采样器与原子聚合边界，保留原生模型调用和返回值。

首轮两臂的 55 个实际模型输入张量和有效模型配置逐值一致。模型入口、
采样入口和每次随机抽样前后的 Torch CPU、CUDA 和 NumPy 随机状态均一致，
包括初始正态噪声、两次增量噪声、两次 SciPy 旋转、两次平移。输入嵌入、
MSA、Pairformer、噪声 schedule、第一步 denoiser 输入和
`DiffusionConditioning` 输出一致。第一步 `AtomAttentionEncoder` 中
聚合的原子特征与 token 索引一致，聚合结果首个分叉，398/15,360 个分量
不同，最大绝对差 `1.52587890625e-5`。差异随后进入 token transformer，
第一步 denoiser 输出的最大差为 `0.0391232967376709`。第二步的随机
抽样仍一致，传入它的坐标已经不同。

第二对在 `InputFeatureEmbedder` 的 `AtomAttentionEncoder` 先出现
差异。进入 BF16 均值聚合的原子特征和索引一致，输出有 1/7,680 个
分量变化，最大差 `0.00390625`。该对保存了两臂的实际张量。运行时
比较器误指向首轮参考臂，采用离线直接比较同一对的两个原始快照，
结果存为 `a20.focus.stages-pair.json`。该比较器在前向返回后读取快照。

## 原生算子和最小复现

`protenix/model/modules/transformer.py:943` 调用
`aggregate_atom_to_token(..., reduce="mean")`。原生
`protenix/utils/scatter_utils.py:83` 先求浮点特征和，第 93 行用另一
次 scatter 得到每个 token 的原子数，第 97 行再做除法。浮点特征和
调用第 51 行的 `torch.Tensor.scatter_add_`。该 CUDA 路径用原子操作将
多个原子写到同一个 token，线程的浮点累加顺序可能变化。

验证只在选中的原生调用保存 scatter 前的目标、原子特征、索引和
scatter 后的结果，以及除法的分子、分母和结果。观测在原 CUDA 流中
复制张量。前向结束后使用相同存储布局和已经验证未被修改的特征与索引，
每次从新的全零目标开始调用同一个原生操作，等待 GPU 完成后再读回结果。
这些重放输出只用来比较单个算子。两次焦点前向各做 32 次 FP32
特征求和重放，64/64 次与各自真实调用输出不同，原子计数 0/64 次
变化，CUDA RNG 状态逐值一致。例如一条实际输入的 token 1、通道 6
在两次完成的重放中分别是 `134.70834350585938` 和 `134.70835876464844`。

第三对同时捕获两处聚合。两臂 denoiser FP32 求和的初始目标、129,024
个特征分量和 129,024 个广播索引逐值一致。求和输出已有 315/15,360
个分量不同，最大差 `6.103515625e-5`。原子计数和除法分母逐值一致，
除法结果仍有 285/15,360 个分量不同。两臂各 32 次 FP32 求和重放
同样全部变化。输入嵌入 BF16 求和在这对前向中恰好相同，两臂直接
重放分别有 17/256、16/256 次与各自真实调用不同，原子计数 0/512 次
变化。实测 token 18、通道 343 的两次求和分别为 `4.90625` 和
`4.9375`。离线比较证明，直接重放的 FP32、BF16 操作数分别与第一对、
第二对首次分叉前的特征和索引逐值相同。重放只调用 CUDA
`scatter_add_`，只需实际特征、索引和全零目标，对 CUDA RNG 无消耗。

以固定原子行顺序在 CPU 上用相同 dtype 求和，两次结果逐值相同。
第一条 FP32 实际调用中，该固定顺序结果与原 CUDA 输出有 2,756/15,360
个分量不同，最大绝对差 `0.0001220703125`。这是可能更改结果的算子
替换点。CPU 影子计算仅比对该算子，模型继续使用原生 CUDA 输出。

## #21 验收边界

| 短运行对照 | 首个不同的聚合输出 | 未对齐坐标最大分量差（Å） | 原验收 |
| --- | --- | ---: | --- |
| `first`／`repeat` | denoiser 第一步 FP32，398/15,360 | 0.23380 | FAIL |
| `focus-first`／`focus-repeat` | 输入嵌入 BF16，1/7,680 | 0.59351 | FAIL |
| `dual-first`／`dual-repeat` | denoiser 第一步 FP32，285/15,360 | 0.20581 | FAIL |

三对均交付 168 个身份、顺序相同的原子，三对的 B-factor 和 Structset
pLDDT 均有差异。pTM 有 1/3 对变化。6/6 个实际请求均完成且各交付
一个样本。单算子重放不计入结构配对分母。各 arm 的 run、attempt、
GPU 身份和 Structset 分数见
[公开回执摘要](20261203_protenix_attribution_receipts.jsonl)。

对恢复 A20，关闭缓存、使用独立的首请求并直接重放原生求和，都能
触发漂移。这排除了 Astrolabe 准备复用、跨请求状态和 RNG 偏移作为
此次观测漂移的起点。上一轮 8 对恢复的 Protenix 缓存开关对照交给模型
的准备数据和入口 RNG 逐值相同，且 8 对无缓存重复全部超过坐标阈值。
这些证据支持已测请求的准备行为验收。算子定位针对恢复 A20，原
A20+B10 的无缓存漂移已测得，仍无该双链的逐算子归因。原历史运行
已经清理的交付坐标也仍缺失。

在固定的原生设置下，Protenix 的 0.001 Å 未对齐逐坐标一致性和同次
置信度逐值一致性仍未通过。缓存开关配对不能由存在自身漂移的无缓存
基线签收为整段精确等价。原阈值、原权重、原运行配置和 RF3
[已完成验收](20261203_replay.md) 继续适用。

## 复核

[归因证据目录](/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/21-continuation/attribution)
保存实际 `a20.yaml`、host profiles、各臂 runtime、监督器回执、
`*.status.json`、`*.catalog.json`、受管 Structset 回执及 scores。
每臂的 `*-tensors/request-01.pt` 保存阶段张量，`*.scatter.pt` 保存
原算子输入、输出、两个有差异的重放和 CPU 影子结果。
`a20*.stages-pair.json` 按执行顺序记录分叉。`*.scatter.json` 保存
完成的重复次数、差异规模和具体示例。`a20.operand-link.json` 逐值
核对算子重放使用的特征和索引与首次发生分叉的前向观测。

在 `c9b6c14` 的隔离工作树应用证据目录对应的
`source-observer.patch`、`source-focus-observer.patch` 或
`source-dual-observer.patch`。后两组须把本目录的
`protenix_scatter_observation.py` 放入隔离树的
`astrolabe/evaluators/_audit21_scatter_observation.py`。以实际
host profile 和 runtime 绑定该树，使用新的运行和观测输出路径。
重复臂的 `ASTROLABE_PROTENIX_FORWARD_REFERENCE` 指向本对第一臂
张量目录。提交和收集沿用 [原生续验入口](20261203_replay.md#复跑入口)，
设备 0、共享准入预算 16,000 MiB，先同步 Structset 再核对坐标与分数。
离线阶段比较用 `protenix_scatter_observation.py --stages LEFT.pt
RIGHT.pt`，算子操作数比较传入两份 `*.scatter.pt`。
Structset 复核选择对每臂单独执行
`structset select --batch ARM --name ARM-a20-review --metric ptm --ge 0
--representative all --min-count 1 --require-min-count`，保留每臂唯一
实际样本。各 `ARM.selection.jsonl` 由 `structset selection export`
生成，保留 Uplift attempt、原坐标和两项分数。

## `4c19815` 工程验收清单

生产代码 owner 是两族原生准备缓存。实际入口用上一轮和本轮
`uplift run astrolabe` 通过普通 Evaluator 运行，原始输入身份、环境和
命令见 [原生续验](20261203_replay.md) 与上节。`summary.jsonl` 位于
上一轮证据根，保存 40 对逐组结论。本节登记整条 #21。

| ID | 状态 | 现有实测和边界 |
| --- | --- | --- |
| A5 | N/A | Score、归约和分数缓存没有改动。逐链准备缓存的依赖、失效和值由 C4 验收。 |
| B2 | PASS | 缓存开关复用普通 Evaluator 的原生调用链和常驻模型。RF3 用 `LoadPolymerMSAs` 与后续原生 pipeline，Protenix 用 `RawMsa.from_a3m`、`MSACore.sequences_to_array` 与原生组装。诊断沿用 #12 observer，使用原请求、原 RNG 和 Uplift/Structset。 |
| B5 | PASS | `git worktree list`、`git show 63dcf0d`、`git show 4e5bf7e` 和原 `evidence/21/{scope,closeout}.md` 提供已有工作树、验收输入、缓存实现和观测接点。续用原工作树、原缓存与已恢复输入。 |
| C1 | PASS | `rf3-large-reuse-proof.trace.jsonl`、`protenix-historical-large-reuse.trace.jsonl` 分别记录一个实际模型 PID 完成四个有独立 ID 的请求，交付后的 Uplift attempt 为终态。可变 A3M 按各请求重走原生全局准备。 |
| C3 | PASS | `*.status.json` 登记 f101/f102 的实际 GPU/attempt、共享预算及终态。16,000 MiB 的 Protenix 显存不足曾在派发前拒绝，原 run 同卡即时准入后完成。本轮六次各用独立进程在 f102 RTX 3090 GPU 0 顺序交付。 |
| C4 | PASS | `*.preparation-spans.jsonl`、`*.changed-input.jsonl` 和 `summary.jsonl` 证明暖态命中、只改 B 时 A 命中/B 失效、映射读本次输入。RF3 8/8 对准备逐值相同，Protenix 恢复输入和合成输入的缓存开关对照各 8/8 对准备逐值相同。适用范围为逐链准备缓存。 |
| C5 | FAIL | RF3 已证明准备复用和固定输出，未测得稳定的整段提速。Protenix 的解析、编码有配对耗时，但原生输出超阈，整段提速验收失败。见原生续验的分阶段耗时和本轮逐算子证据。 |
| C6 | N/A | `ASTROLABE_PREPARATION_REUSE` 由已经选中的准备 owner 读取。启动配置校验、依赖和权重加载仍走既有入口。C3/G5 保留实际的资源拒绝与重试。 |
| E1 | PASS | 两轮按后端、输入、缓存状态和 GPU 配对比较。YAML、runtime、有效模型配置、各组分母和原阈值可回查。Protenix 短对照每臂只取第一请求，保留原两次扩散迭代。 |
| E2 | PASS | 上轮计划 40 对均有数值，坐标 RF3 16/16 通过、Protenix 0/24 通过。本轮新增 3/3 对可比较，坐标 0/3 通过。上一轮两个技术失败 attempt 保留并在终态后重试，重试归入原请求。已清理的历史原始交付另列缺项。 |
| E3 | PASS | RF3、Protenix 恢复 A20、恢复 A20+B10、原登记合成 A20/A20+B10 和本轮无缓存恢复 A20 分别保存配对表。算子重放按 dtype 和实际调用计数。 |
| E5 | PASS | 阶段耗时以实际缓存开关为对照，归因仅覆盖恢复 A20 的原生条件。客观失败保留在坐标和置信度结论内。 |
| E6 | PASS | 上轮全部冻结请求列在 `summary.jsonl`。本轮固定首请求，纳入三对的全部交付，报告首次不同的张量以及每个直接重放分母。 |
| E7 | PASS | `a20.yaml`、runtime、逐臂模型配置、host/GPU 回执、observer patch、已恢复输入、提交号和受管结构可互查。 |
| E9 | PASS | `uplift catalog` 后先 `structset ingest uplift --managed`，再 `batch show --tasks --structures` 和 `scores list --by-structure`。本轮六份坐标的复核选择按各 batch 冻结并导出。 |
| F1 | PASS | RF3 和 Protenix 各有一个常驻准备缓存 owner 和一个原生组装路径。Uplift 绑定请求，Structset 绑定交付，隔离诊断只读原生算子输入输出。 |
| F2 | PASS | `close-20261203-21` 完成提交后交接集成。三个 detached 观测树保留为证据，位于归因目录，附各自补丁。 |
| F3 | PASS | `4063712` RF3、`71a55fe` Protenix、`c9b6c14` 真实准备配对，最后一笔提交仅含验证代码、归因与公开回执摘要。运行二进制和张量产物留在证据目录。 |
| F4 | PASS | [复用说明](README.md) 的开关由两个准备 owner 实际消费。回放命令用 `uplift run astrolabe` 的 `--input`、`--output` 和 `--astrolabe-runtime-config` 实测完成。 |
| F5 | FAIL | 普通公开入口、原生准备和 RF3 整段配对已实测。Protenix 的整段坐标和置信度精确等价失败，阈值维持 0.001 Å。 |
| F6 | PASS | 准备复用完成。原历史坐标缺项由原运行归档决定。Protenix 固定配方的整段精确性失败，若另行制定可复现的数值协议，其定义和签收由科学条件 owner 决定。 |
| G1 | PASS | 两族在原生入口实际命中复用及受影响链失效。实现、命令、坐标和准备证据在原生续验及本轮回执中。 |
| G2 | PASS | 同一原生归约检查了输入嵌入的 BF16 和 denoiser 的 FP32 路线，均能用冻结操作数复现。修复范围限 #21 Astrolabe 缓存，未发现需修复的缓存故障。 |
| G3 | BLOCKED | 原配置失败已用真实操作数定位至 CUDA `scatter_add_` 的浮点累加。稳定的固定顺序替换已在算子输出上显示非等价，固定原配置内没有可签收的修复。 |
| G4 | PASS | Uplift 本机 shared/no-wait，按原显存预算即获准入，attempt/GPU/交付有公开回执。归因阶段始终在同一张 RTX 3090。 |
| G5 | PASS | 上轮两个技术故障终态在原 run 回执中保留，原请求各做明确重试；已交付结果按原始回执消费。焦点臂读错比较参考后从原快照重算。 |
| G6 | PASS | 本表和配对分母交代已完成、失败、阻塞和不适用。Protenix 整段精确性及端到端性能未被签收。 |

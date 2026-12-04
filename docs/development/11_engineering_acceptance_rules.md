# 工程验收规则

**状态：**规范性合同，适用于 Astrolabe 的框架、组件、运行时、CLI、配置、科学输出与开发文档修改。本文定义验收标准，**不代表既有代码或历史运行已通过全部条目**；每次修改仅对本次适用条目给出实测结论。

**权威清单与交叉引用：**

- 总约束与长期架构约定：[`AGENTS.md`](../../AGENTS.md)
- 机读检查清单（与下文 Gate A–G 条目一一对应）：[`11_engineering_acceptance_checklist.tsv`](11_engineering_acceptance_checklist.tsv)（所有 `blocking=yes` 且适用本次修改的条目，交付前必须提供实测证据）
- Evaluator、Score 与执行/恢复细节：[Evaluator 与 Score 的执行合同](08_evaluator_score_execution.md)
- Mutator、提案组合与 daemon 细节：[Mutator 开发合同](mutator.md)
- 模块职责、配置规则、CLI 与验证阶梯：[开发者手册](../developer_guide.md) · [Repository Mental Model](../repository_mental_model.md#cross-module-development-rules) · [跨模块交接合同](module_handoffs.md#artifact-contract)

## 1. 完成定义与 Gate 总览

一项修改只有在以下条件同时成立时才算完成：

1. 用户可观察行为已实现，而非仅提交计划、接口草案或 dry-run。
2. 行为由明确的单一 owner 拥有，调用方经现有注册、适配与配置路径访问。
3. 受影响的共享边界具备形式合同、真实行为验证或二者兼有。
4. 失败、未知、部分完成与不适用在输出和报告中清晰区分。
5. 保持原有科学口径；确需变更时，明示旧新定义、比较条件与影响范围。
6. 交付记录逐项列明适用 ID、执行命令、输入身份、运行环境、结果与产物路径。

“程序退出 0”“文件存在”“GPU 忙碌”“任务已提交”“配置中启用了 cache”均**不是**计算正确或性能提升的充分证据。

| Gate | 对应 TSV ID | 核心合同 | 细则与下游验收参照 |
| --- | --- | --- | --- |
| [Gate A](#gate-a) | `A1`–`A6` | 统一内核与形式合同测试 | [08_evaluator_score_execution.md](08_evaluator_score_execution.md#evaluator-downstream-acceptance) · [mutator.md](mutator.md#mutator-downstream-acceptance) · [developer_guide.md](../developer_guide.md#design-control) |
| [Gate B](#gate-b) | `B1`–`B5` | 扩展、复用盘点与旧入口迁移 | [developer_guide.md](../developer_guide.md#extension-evaluator) · [08_evaluator_score_execution.md](08_evaluator_score_execution.md#evaluator-downstream-acceptance) · [mutator.md](mutator.md#mutator-downstream-acceptance) |
| [Gate C](#gate-c) | `C1`–`C7` | 运行时常驻、缓存、性能与恢复 | [08_evaluator_score_execution.md](08_evaluator_score_execution.md) · [developer_guide.md](../developer_guide.md#execution-boundary) · [adaptive_runtime.md](../adaptive_runtime.md) |
| [Gate D](#gate-d) | `D1`–`D7` | CLI 规范入口与产品化可用性 | [command_design_rules.md](../command_design_rules.md) · [developer_guide.md](../developer_guide.md#validation-evidence) |
| [Gate E](#gate-e) | `E1`–`E9` | 科学证据可比性与 `structset` 整理 | 本节 `E1`–`E9` · [developer_guide.md](../developer_guide.md#validation-evidence) |
| [Gate F](#gate-f) | `F1`–`F6` | 工程闭环、工作树卫生与文档同步 | [developer_guide.md](../developer_guide.md#validation) · [developer_guide.md](../developer_guide.md#branch-integration) |
| [Gate G](#gate-g) | `G1`–`G6` | 代理执行闭环、资源与如实交付 | [`AGENTS.md`](../../AGENTS.md) · [developer_guide.md](../developer_guide.md#validation) |

<a id="gate-a"></a>
## 2. Gate A：统一内核与形式合同（A1–A6）

统一的是数据、请求、结果和控制语义，不是把所有模型换成同一实现。细则见 [Evaluator 执行合同](08_evaluator_score_execution.md#evaluator-responsibility) 与 [Mutator 合同](mutator.md#mutator-responsibility)，本文不重复长篇实现细节。

### A1. Evaluator 输入与条件投影（`unified_input`）

- `CoreInput` 覆盖蛋白/核酸序列、结构、小分子 SMILES/构象、PTM/NCAA、MSA/template、链与残基映射、约束及样本。
- Adapter 仅投影选中后端实际消费的字段。
- 必需但不支持的输入在模型派发前拒绝；可选但不支持的输入返回可审计的 `skip` 回执。
- 无实际消费证据时，不得声称某约束已在模型中生效。

### A2. Evaluator 输出与样本归属（`unified_output`）

- `CoreOutput` 表达结构、模型样本、逐残基/原子置信度、残基对 PAE/PDE、原生轴及其他派生指标。
- 每个值绑定 producer、单位、对象、sample、映射与定义范围。
- 缺失不等于零；聚合值不能冒充样本值；不同 sample 的结构与分数不得无标识混用。逐样本消费合同见 [loss.md](loss.md#sample-confidence-loss) 与 [08_evaluator_score_execution.md](08_evaluator_score_execution.md#refold-core-samples)。

### A3. Mutator 与提案语义（`mutator_contract`）

- 统一处理离散编辑、待采样分布、原生联合样本以及序列–坐标联合提案。
- `temperature`、bias、mask、ignore、固定位置、编辑预算（`stages.*.mutation_num`）与跨 protomer 同步在公共边界表达。
- 概率、logit、log probability 与经验频率不得互换。
- 已发出的原生请求结果未知时，不得自动重抽候选冒充原请求。组合与三档 MPNN 细则见 [mutator.md](mutator.md#mutator-responsibility)。

### A4. 联合生成组件（`joint_generator`）

- RFD4 等同时生成序列和结构的方法保持不可拆分的科学单元。
- 同时作为 Mutator 和 Evaluator 使用时，必须共享明确的结构、条件、请求身份与缓存；不得为适配旧接口复制生成或松弛计算。另见 [RFD4 接入](../rfd4_codesign.md)。

### A5. Score 粒度与缓存失效（`score_cache`）

- Score 支持全局、残基、block、residue-pair 等实际消费粒度。
- 缓存项记录输入身份、结构版本、模型/协议、sample、定义与依赖；序列、结构、映射、权重、样本或目标改变时，仅失效受影响结果。
- “同长度”不等于“同输入”；编译缓存与 feature/prepare 缓存须分别验收（另见 `C4`、[module_handoffs.md](module_handoffs.md#incremental-preparation) 与 [09_selector.md](09_selector.md#selector-loss-evidence)）。

### A6. 搜索策略与共享控制合同（`search_control`）

- MCMC、Beam Search、Feynman-Kac、MCTS 与 collection/refinement 共用候选、proposal、evidence、assessment、预算、RNG 与恢复合同。
- 策略只决定父代、扩展、保留与停止；不得各自建立第二套候选状态或预算 owner。控制循环见 [developer_guide.md](../developer_guide.md#design-control)。

### Gate A 形式合同测试与通过标准

```bash
# 按受影响边界选取对应合同测试与执行层检查（示例命令，按需运行）
python -m pytest -q tests/test_design_coordinator.py tests/test_standard_score_snapshot.py tests/test_sequence_losses.py
python scripts/validation/release_cpu.py -q
python scripts/validation/release_cpu.py --suite execution -q
./scripts/astrolabe run --proposal-only ...
```

真实通过标准：

- 形式合同测试覆盖合法投影、必需条件派发前拒绝、可选条件跳过回执、缺失值、轴映射、分布值域与样本绑定，并对应 [E0–E4](08_evaluator_score_execution.md#evaluator-downstream-acceptance) / [M0–M4](mutator.md#mutator-downstream-acceptance)。
- 核心路径须经实际组件入口验证（如 `Evaluator.evaluate_core()`、提案组合器与公开 CLI），不能只测内部 helper。
- 搜索策略测试固定输入、seed、预算与完成顺序，核对提案、评估次序、接受决策、RNG 状态与停止原因。
- 缓存测试至少包含两个独立请求或两个独立进程，证明命中、单一依赖变更失效与数值复用。

<a id="gate-b"></a>
## 3. Gate B：扩展与迁移流程（B1–B5）

### B1. 实现前复用盘点（`reuse_inventory`）

- 动工前先盘点现有分支、worktree、会话、任务、registry、rules、config preset 与已有实现，确认是否已有 owner 或可复用路径；写明复用或新增理由。

### B2. 新后端与组件接入顺序（`extension`）

1. 复用既有组件 registry（`EvaluatorRegistry`、`MutatorRegistry` 等）、搜索的固定 typed 分派、请求、结果、采样、loss、score 与输出合同；搜索不支持运行期 factory 注册。
2. 只实现 Adapter、轻量延迟加载 factory、注册项、能力声明与必要测试。
3. 在真实最小输入上核对实际消费字段与输出；配置声明不能代替真实模型能力验收。

扩展模板见 [developer_guide.md](../developer_guide.md#extension-evaluator) 与 [extension-score](../developer_guide.md#extension-score)。

### B3. 禁止复制控制逻辑（`duplicate_control`）

新增 backend 或任务路径时，不得复制：

- `coordinator.drive()` 或其他搜索循环；
- budget/seed/RNG 所有权；
- 通用候选、接受或 stage 转移逻辑；
- 通用任务模板与结果整理器；
- 已由 registry、cache、daemon、Uplift、Slurm、fileorg 或 `structset` 提供的入口。

### B4. 能力边界与派发前拒绝（`capability_boundary`）

- 后端不支持的输入、约束、版本、设备或执行模式，必需项在模型加载/派发前拒绝，可选项返回可审计的 `skip` 回执；无效请求不得产生任何原生调用。

### B5. 旧入口迁移与退役（`legacy_migration`）

- 新统一路径接管真实 consumer 后，旧专属路径应迁移或删除。
- 兼容入口只能做翻译和委派，不得保留第二条控制循环或第二个预算 owner。
- 删除前核对调用方、运行记录与外部依赖，不能只凭分支名判断可删除。
- 无法迁移的能力明确标记为 `unsupported` 或 `pending`，不伪造统一覆盖。

### Gate B 扩展检验流程与通过标准

```bash
# 盘点与注册边界检查（示例命令，按需运行）
git branch -a && git worktree list
./scripts/astrolabe run --print-config --dry-run ...
./scripts/astrolabe run --proposal-only ...
python -m pytest -q tests/test_design_native_registry.py tests/test_native_registry_seams.py
```

真实通过标准：

- 从公共配置与公开入口验证 registry 选择、延迟加载（未选后端不加载）、alias 解析与未知类型拒绝。
- 单变量扰动检查：仅改变选区、预算、来源或后端时，核对受影响字段按预期改变且未选字段未被误施加。
- 以两个兼容请求验证常驻进程加载次数，并以负例证明无效请求不触发原生调用。
- 静态架构扫描仅辅助定位重复循环，最终结论必须来自实际入口与调用链核验。

<a id="gate-c"></a>
## 4. Gate C：运行时与性能验证（C1–C7）

阶段资源生命周期、持久回执与恢复细节见 [08_evaluator_score_execution.md](08_evaluator_score_execution.md) 与 [developer_guide.md](../developer_guide.md#execution-boundary)；并发与自适应缓存边界见 [adaptive_runtime.md](../adaptive_runtime.md)。

### C1. 常驻与跨请求复用（`resident_model`）

- 同一 owner 跨请求复用已加载模型、权重、编译产物与兼容准备结果。
- 每个请求保留独立输入、RNG、样本与回执。
- worker 身份覆盖模型、权重、精度、配置及 cyclic/constraint 等语义。

### C2. 流水化与有界队列（`pipeline`）

- Evaluator 推理、Mutator 生成、CPU Score 与结果落盘可异步重叠；Mutator 不阻塞已有候选的 Evaluator 消费。
- 生产者供给不足与消费者处理不足分别诊断；队列有界；取消、超时、失败与 release 不遗留不可回收 owner。异步补货约束见 [mutator.md](mutator.md#trial-proposal-prefetch) 与 [module_handoffs.md](module_handoffs.md#proposal-supply)。

### C3. 设备分配与资源准入（`device_resources`）

- 多 GPU、多进程、多服务器按实际设备、空闲显存与资源余量分配。
- 同卡共享须停留在已声明且经核验的显存预算内，不得从 worker 数推断实际并发。

### C4. 编译缓存、特征准备与 Bucket 复用（`compile_cache`）

- AF3/Protenix 等固定形状任务验证跨请求、跨进程编译缓存。
- 长度 bucket 必须证明边界命中与复用，不能只证明缓存目录已配置。
- feature/prepare 缓存须证明输入身份一致时复用、改变单一依赖后失效，且数值一致。

### C5. 性能结论与固定口径对比（`performance`）

- 优化前冻结输入、模型、权重、精度、seed、样本数、预算与硬件资源。
- 先证明优化路径实际触发，再通过公共 `astrolabe run` 比较完整任务端到端 wall-clock（区分冷/暖，同工作量吞吐变化可同时报告 `T_baseline / T_candidate - 1` 与原始耗时，见 [developer_guide.md](../developer_guide.md#validation)）。
- GPU 利用率、队列积压、重叠时间与单阶段耗时只作诊断，不替代端到端结论。
- 科学结果必须严格一致或满足预先声明的容差；工作量或科学口径不同不构成性能提升。

### C6. 启动 Fail-fast 与并行初始化清理（`fail_fast`）

- 配置、依赖、资产、设备与协议错误在模型加载或派发前尽可能 fail fast。
- 可并行初始化的部分不无理由串行；并行初始化有界且失败时完整清理。
- 错误信息包含发生了什么、可能原因、阻断对象与下一步可执行动作。

### C7. 中断恢复与 Unknown 围栏（`recovery`）

- 已发出但终态未知的请求保留 `unknown`，禁止自动重投。
- 中断后从 owner 记录的真实 checkpoint/resume 入口继续，已完成结果只回收不重推；显式重试建立新关联 attempt 并保留原记录。状态转移与形式验证范围见 [developer_guide.md](../developer_guide.md#validation) 与 [08_evaluator_score_execution.md](08_evaluator_score_execution.md)。

### Gate C 验证清单与可执行命令

```bash
# CPU 合同、执行层与恢复形式验证（按改动边界选取）
python scripts/validation/release_cpu.py -q                     # just test-cpu
python scripts/validation/release_cpu.py --suite execution -q   # just test-execution
python scripts/validation/verify_runtime_recovery.py --self-test # just verify-recovery

# 端到端性能与专项 profile（仅在涉及相应后端/性能声明时运行）
astrolabe run ...                                               # 固定输入/配置对照
just af3_feat_profile
just af3_infer_bench
```

真实通过标准：

- 连续兼容请求的模型加载次数、请求身份、各自回执与正常关闭证据。
- prepare cache 命中、单一依赖变更失效及输出数值对照。
- 跨进程编译缓存命中、长度 bucket 边界复用与冷/暖实际耗时。
- 单卡基线、同卡并发与目标多卡配置的设备清单、准入账本、进程归属与释放证据。
- 完整任务 wall-clock、有效工作量、失败/未知数量与科学结果等价性对照。
- 断点恢复、重复提交、超时与取消清理的 journal、回执与 attempt 关联证据。

<a id="gate-d"></a>
## 5. Gate D：CLI 与产品化可用性（D1–D7）

CLI 规则细则见 [CLI 设计规则](../command_design_rules.md) 与 [开发者手册](../developer_guide.md) 第 2、5、6、7 节。

### D1. Canonical 入口与禁止重复公开入口（`canonical_cli`）

- 一个能力只有一个规范公开入口；`astrolabe` 是规范 CLI，不得保留同类能力的第二个公开入口，旧脚本仅委派或移除。
- `--help`、错误退出码与配置诊断可被首次使用者直接理解。

### D2. 参数精简与显式默认值（`defaults`）

- 常用任务只要求用户提供少量任务特有输入；seed、repeats、steps、输出目录、资源与常规样本数具备显式默认值。
- 高级选项不干扰基本路径；新增公开参数须满足 [开发者手册](../developer_guide.md) 5.1 节七项声明（consumer、meaning、units、direction、valid range、default/owner、acceptance）。

### D3. 多卡与重复运行（`multi_gpu_repeat`）

- 同一配置可通过单命令指定多卡与 N 次重复；seed 自动派生或显式指定并逐 run 记录。
- 结果目录、provenance、源码身份、配置与 seed 可一一对应到每次运行。

### D4. 交互式配置与动态补全（`config_completion`）

- 交互式配置从 live registry 选择组件、补齐必需参数并支持编辑与回退；非 TTY 环境早期返回清晰错误与退出码 `2`。
- 动态补全保持懒加载与合理缓存，不加载重型模型或扫描全仓；补全结果与实际 parser 类型、路径及用法一致。

### D5. Clean-room 安装与文档一致（`install_docs`）

- 在 clean clone / clean environment 按 README 完成安装、`--help`、minimal example、representative workflow 与输出解释。
- 环境、权重与容器初始化尽量由单命令完成，缺项给出可执行修复命令；README 与当前 parser/config 一致，过时说明删除。

### D6. 输出稳定契约与 Provenance（`output_provenance`）

- 输出目录与文件名稳定、schema 有文档，缺失/部分/失败语义显式可见。
- 至少记录源码 commit、配置（含持久化与解析哈希，见 [developer_guide.md](../developer_guide.md#validation-evidence)）、seed、依赖、硬件、输入身份与产物路径。

### D7. 仓库外无隐藏状态运行（`no_hidden_state`）

- 可运行工作流不依赖开发者 home、硬编码绝对路径、手工中间文件、手工缓存或未登记环境变量，在仓库外干净目录仅靠声明输入和环境即可完成。

### Gate D 验证清单与可执行命令

```bash
# 安装入口、帮助、预览、诊断与补全检查（示例命令，按需运行）
astrolabe --help
./scripts/astrolabe <command> --help
./scripts/astrolabe run --print-config --dry-run ...
./scripts/astrolabe env doctor ...
./scripts/astrolabe completion complete ...
python -m pytest -q tests/test_cli_completion.py tests/test_release_cli.py tests/test_distribution.py
just test-daily-cli
```

真实通过标准：

- 验证已安装的 console entry point（`astrolabe`），而非仅在源码树内直接调用 Python 模块。
- 核对入口清单、`--help`、非法配置退出码、非 TTY 退出码 `2`、`--print-config --dry-run` 与持久化配置。
- 运行 Bash/Zsh completion 与实际 parser 的真实往返及交互流程检查。
- 经双卡重复运行 canary 核对真实设备参与、独立 run 目录、seed 与 provenance。
- 在仓库外干净目录验证运行、下游输出读取与 representative workflow。

<a id="gate-e"></a>
## 6. Gate E：科学证据与 Structure Set（E1–E9）

### E1. 可比性条件冻结（`benchmark_comparability`）

- 对比组保持输入、基线、样本数、seed、预算、分母、模型身份与阈值一致；严禁改动任一项来美化结果。

### E2. 计划分母与失败/缺失记账（`failure_denominator`）

- 失败样本保留在计划分母中；缺失不是失败，也不能静默归零、算作成功或从分母中消失。
- 报告 planned、successful、failed、missing、excluded 数量及明确原因。

### E3. 批次、评估器与化学条件隔离（`no_batch_mixing`）

- 不同批次、不同 evaluator、不同化学条件或不同 evaluation context 不得在数值或分母中静默混合；汇总须附分表并写明可比依据。

### E4. 优化模型与正交终评分离（`orthogonal_evaluation`）

- 优化模型与最终正交 evaluator 分开；终评采用独立 evaluator 与声明样本，替换 optimizer 或 evaluator 时明示适用边界。

### E5. 比较与因果结论口径（`claim_scope`）

- 每个“提升、有效、优于、导致”均写明比较对象、指标、基线、条件与适用范围。
- 阶段收益不能替代完整任务收益；实测、推断、估计与未知严格分开表述。

### E6. 代表样本选择与防 Cherry-picking（`no_cherry_pick`）

- 代表性结构或图表的选择标准独立于预期叙事并提前固定，可由冻结表重算复现。
- 失败样本与反例保持可见，不能只挑最好或最差样例。

### E7. 使用 `structset` 整理结构、评分与 Selection（`structset`）

交付结构、评分、筛选与审阅包统一使用 `structset`，禁止以 `find`、shell glob 或私有状态文件建立平行结构清单。标准可执行路径：

```bash
structset init
structset ingest uplift OUT --managed --batch NAME
# 若为非 Uplift 原生输出，按目录布局选用：
#   structset ingest uplift OUT --batch NAME --method astrolabe
#   或 structset ingest astrolabe <spec>
structset batch show NAME --tasks
structset scores list NAME --by-structure
structset select --name <selection-name> --batch NAME \
  --metric <metric> --ge <threshold> [--context-id <ctx>] [--scope <scope>]
structset selection validate <selection-name> --check-paths
structset selection export <selection-name> --output <table.csv>
structset selection bundle <selection-name> --output <review-bundle-dir>
structset selection verify-bundle <review-bundle-dir>
```

约束要求：

- 结构、score、selection 与 review bundle 必须来自已登记的 batch/selection。
- Uplift 运行完成后先执行受管 ingest，再查询任务状态、覆盖率、分数与选择。
- 不同 evaluation context、缺失值与失败不得通过合并表静默消除。
- 人工 review bundle 保留原始结构身份、相对路径、分数与参考选择，并通过 `verify-bundle` 校验。
- 仅在需要原始证据核对或故障诊断时，才定点读取 worker 文件。

### E8. 科学运行 Provenance 与 Claim 产物追溯（`claim_provenance`）

- 每次科学运行记录源码 commit、配置、seed、依赖、硬件、输入身份与产物 provenance（承接 `D6`）。
- 每个论文图、表或正文 claim 均可追溯到 source data、生成脚本、配置、运行记录、具体 revision、样本集合、分母与失败行。

### E9. 重复样本与结构独立性（`simulation_independence`）

- 不同种子生成的相同序列或高度相似结构，在未声明去重/聚类规则前不得计作独立结构观测。

### Gate E 检查清单

- 计划分母及 planned/successful/failed/missing/excluded 核账。
- 每方法、每靶点、每状态的实际样本数、去重规则与唯一性。
- 正交 evaluator 身份、seed、样本与缺失覆盖。
- `structset` batch 摘要、scores 列表、frozen selection、导出表及 `verify-bundle` 回执。
- 每个图表/正文 claim 到 source data、脚本、配置与运行记录的追溯矩阵。

<a id="gate-f"></a>
## 7. Gate F：工程闭环（F1–F6）

### F1. 单一权威实现与谱系一致（`single_truth`）

- 一个能力只保留一个权威实现。
- 配置、运行记录、结果、分析、Beads、fileorg、Uplift、Slurm 与 `structset` 记录指向同一任务、版本与输入。

### F2. 分支与 Worktree 生命周期（`branch_lifecycle`）

- 分支/worktree 处于 `active`、`merged` 或 `archived` 须有明确状态、commit、owner 与剩余工作记录；不保留失效入口。集成流程见 [developer_guide.md](../developer_guide.md#branch-integration)。

### F3. 修改卫生与无关改动保护（`change_hygiene`）

- 按目的分组提交；不混入运行产物、缓存、临时输出或无关修改；保留其他 owner 的未提交工作。

### F4. 文档与真实入口同步（`docs_match`）

- 行为、CLI、配置或 schema 变化时同步更新配置示例、文档、测试与索引；文档与实际 parser、config、入口及已实现能力一致，无过时命令或断链。

### F5. 行为导向验收与分层检查（`verification`）

- 检查实际入口与可观察行为，不以退出码、文件哈希、缓存回执或 mock 成功代替。
- 按 [developer_guide.md](../developer_guide.md#validation) 选取 V0–V3 或专项验收层；失败与跳过原样保留，缺依赖不等于 `N/A`。
- 文档声明的规则必须能在实际入口、测试或回执中找到对应证据。

### F6. 计划闭合与同类分支收口（`plan_closure`）

- 设计文档或路线图中的未完成项须记录状态、owner、验收条件与下一依赖；已写规则但未实现时明确标为 `pending`，不声称已实施。
- 修复一个特例后继续排查同类分支，直至该类能力统一。

### Gate F 检查命令

```bash
git status --short
git diff -- <owned-paths>
git diff --check
# 验收规则文档及 TSV 格式静态核对
awk -F'\t' 'NR==1{if(NF!=7){print "bad header NF="NF; exit 1}} NR>1{if(NF!=7){print "line "NR" NF="NF; exit 1} if(seen[$1]++){print "dup id "$1; exit 1}} END{print "TSV ok, rows="NR-1}' docs/development/11_engineering_acceptance_checklist.tsv
```

<a id="gate-g"></a>
## 8. Gate G：代理执行闭环（G1–G6）

### G1. 交付可执行实现（`implementation`）

- 不只给计划；在具备实现授权时完成实现、真实运行、验收与必要交付。
- 优先复用现有 CLI、registry、daemon、Uplift、Slurm、fileorg 与 `structset`。

### G2. 按调用族同类修复（`class_fix`）

- 发现缺陷后排查同一 owner、同一调用族与同类模式，避免只修单个样例而遗留同类问题。

### G3. 复现根因与禁止静默掩盖（`root_cause`）

- 先复现、定位并修复根因，再报告结果。
- 禁止静默 fallback、吞异常、合成假分数或伪造成功。

### G4. 合规资源调度与子代理分工（`resource_dispatch`）

- 使用允许的即时资源，测试不排队；生产批次保持原模型、配置、seed、预算与调度合同不变。
- 使用子代理时明确划分所有权、输入、产物与验证，避免重复实现或重复提交。

### G5. 未知终态核对与关联重试（`unknown_work`）

- 等待超时不等于任务失败；句柄丢失先从作业记录恢复。
- 已完成结果只回收，未知终态先核对，禁止自动重投未知工作；确需重试时显式建立新关联 attempt 并保留原记录。

### G6. 如实交付与边界声明（`truthful_completion`）

- 明确列出改了哪些行为、运行了什么、通过了什么、失败/阻塞了什么以及哪些边界未验证。
- 不因代码能运行就宣布科学正确；同步更新项目上下文、决定与未完成事项，保留可复现命令、输入身份、环境与产物路径。

## 9. 交付记录模板

```text
任务：
适用规则 ID：
改动 owner / 公共入口：
比较基线：
输入、seed、样本、预算：
实际执行环境：

ID | 状态 | 命令/入口 | 结果 | 证据路径 | 限制

科学结果与未验证边界：
回滚或恢复入口：
```

状态仅使用以下四类：

- `PASS`：实际检查通过，且证据覆盖该条目要求。
- `FAIL`：检查已执行但未通过。
- `BLOCKED`：缺少资源、权限、依赖或外部 owner（缺依赖不记为 `N/A`）。
- `N/A`：本次修改确实不涉及该条目，并写明理由。

`PASS` 仅覆盖实际执行的输入、模型、资源与工作量；未执行的真实 GPU、后端、长任务、数值等价或科学结论必须单独列为未验证边界。

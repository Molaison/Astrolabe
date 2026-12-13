# 配置模块 profiling

在原来的任务配置上开启 `profiling`，即可观察模块耗时、CPU 进程树和可选的
GPU 设备采样。默认关闭；采集不改变模型参数、随机数、候选顺序或资源准入。

```bash
astrolabe run --standalone task.yaml --profile --dry-run
astrolabe run --standalone task.yaml --profile
```

`--profile` 放在 Hydra overrides 之前。它等价于 `profiling.enabled=true`；
`--dry-run` 校验配置而不创建 profiling 产物。也可在同一份 YAML 中配置：

```yaml
profiling:
  enabled: true
  modules: ["*"]
  sample_interval_s: 1.0
  gpu: false
  cprofile: false
  max_events: 200000
  output_dir: null
```

| 字段 | 用途 |
| --- | --- |
| `modules` | 模块名称 glob；例如 `["evaluator.*", "score.*", "mutate.*"]`。`["*"]` 采集所有已接入边界。 |
| `sample_interval_s` | 资源采样间隔，正有限秒数。短间隔增加采样开销。 |
| `gpu` | 使用现有 `NvidiaSMISampler` 采集设备 UUID、利用率、显存和进程；查询失败保留为未知。 |
| `cprofile` | 输出 CPU Python 调用统计 `.pstats`，包含明显的诊断开销。可用 `python -m pstats FILE` 查看。 |
| `max_events` | 每个进程事件上限；超限记录丢失数量，报告不把缺失当作空闲。 |
| `output_dir` | profiling 产物父目录；默认在任务的 `out_dir/profile` 下创建独立会话目录。 |

模块筛选不关闭资源采样：CPU 资源随会话采集，GPU 资源由 `gpu` 控制。首次使用可运行
不调用结构预测模型的 CPU 序列组成示例：

```bash
astrolabe run --task profiling_cpu_example --dry-run
astrolabe run --task profiling_cpu_example out_dir=outputs/profile-example
```

复用 [`config/profiling.yaml`](../config/profiling.yaml) 作为 overlay 也可开启采集。
启用 GPU 采样可加 `profiling.gpu=true`。容器需能访问产物目录和 `nvidia-smi`；
profiling 不申请 GPU，也不改变现有作业、GPU 模式或线程配置。

运行结束（包括异常清理）后，终端显示产物位置。目录中包含 `session.json`、
各进程的 `events-*.jsonl`、`summary.json`、`report.html` 和 `trace.json`。
在浏览器打开 HTML，或将 `trace.json` 载入 Perfetto/Chrome tracing，即可查看
进程与线程的模块跨度。原始事件保留 PID、线程、主机和失败状态。
会话从公共配置校验之后开始，包含后续导入、组件初始化、计算和清理；
启动器和配置解析时间不在这个窗口内。

```bash
astrolabe profile report /path/to/session
astrolabe profile compare /path/to/before /path/to/after --output comparison
```

两个命令都不改写原始采集数据。终端默认显示会话状态、耗时、异常和报告位置。
用 `--json` 或重定向标准输出可获取完整 JSON。HTML 报告引用同目录的 JSON，不展示完整配置。
比较结果列出配置与源码差异、模块耗时比率和缺失证据，不能证明科学等价或性能提升。

`astrolabe explore --profile SESSION_DIR --json` 只读已有报告。目录存在但
`summary.json` 缺失或无法解析时，对应的 `profiles[]` 条目中 `status` 为 `unknown`，
`gpu_sampling` 为 `null`，原因见 `warnings`。读到有效摘要后，`gpu_sampling.status`
区分已观测（`observed`）、未启用（`disabled`）、不可用（`unavailable`）和未知（`unknown`）。
`series` 保留前 64 组中的有效记录，`omitted` 统计无效或超限的组数。

**设备利用率不是任务活跃率。** `series[].position` 是报告内的序号，不是 GPU 编号。
时间加权利用率包含同卡其他工作。覆盖率表示有效采样区间占会话时间的比例。
多设备不合并，报告级单卡字段为 `null`。关闭 GPU 采样时，报告级 `coverage_pct` 仅指 CPU。
仅查看报告时，网页默认展开已有的设备序列，缺失读数显示为“—”，实测零保留为零。
网页获取报告列表失败时会提示内容可能已过期。刷新设备读数不会清除此提示。

## 用现有并发配置做对照

profiling 配置选择观察范围。并发仍由现有执行配置控制，例如
[`beam_refinement.yaml`](../config/beam_refinement.yaml) 的：

```yaml
search:
  execution:
    workers: 2
    in_flight: 2
    model_sharing: shared
execution:
  cpu_slots: 2
  max_concurrency: 2
```

这些字段有不同的边界：`workers` 为隔离 CPU worker 数，`in_flight` 为在途工作
上限，`cpu_slots` 为资源准入容量；它们都不能直接当作 GPU kernel 并发数。
配置须满足现有资源合同。先固定输入、seed、模型、权重与设备，分别保存修改前后
的配置和 profiling 目录，再比较对应模块的墙钟、CPU 工作量、等待和重叠。

## 配置持久化与 Score/Mutator 流水线

在同一份任务配置的 `search.execution` 中设置以下选项。闭包复用默认开启，
异步 Mutator 和独立 Score 队列默认关闭；可独立恢复原来的执行方式，
不改变模型参数、科学评分或代际选择规则。
也可使用 [`config/pipeline_overlap.yaml`](../config/pipeline_overlap.yaml)
作为 `--overlay`；它保留原任务的 worker、CPU 和 GPU 配额。

```yaml
search:
  execution:
    mode: isolated
    model_sharing: shared
    workers: 4
    in_flight: 4
    reuse_durable_closures: true
    async_mutator: true
    score_queue_size: 4
execution:
  cpu_slots: 4
  max_concurrency: 1
```

| 选项 | 生效范围和关闭方式 |
| --- | --- |
| `reuse_durable_closures` | 默认开启；复用当前进程已成功落盘的内置 codec 成员证明，仍验证文件身份和引用链。自定义 codec 完整重验。设为 `false` 恢复严格重复校验与同步。 |
| `async_mutator` | 在 isolated 模式中，将支持的原生 LigandMPNN 远端等待移出主线程，准备和结果应用仍按提案顺序执行。不支持的 mutation stack 或只能在主线程调用的 owner 同步回退。设为 `false` 关闭。 |
| `score_queue_size` | 独立 Score 等待加运行总容量，须为非负整数；正值要求 isolated/shared。设为 `0` 恢复预测和 Score 共用在途额度。 |

闭包复用的当前默认值经过 Python 3.11 CPU 成对控制流及持久化验收：比较
完整候选、分数、结构字节、选择与 RNG，覆盖五个 refinement 恢复边界、
文件/目录同步及 journal 提交前的进程退出，以及 warm/cold 缓存篡改和缺失。
证明不跨进程保留；worker 恢复读取磁盘并完整校验引用闭包。损坏文件拒绝，
缺失成员仅可从仍在内存中的已验证字节重新持久化；自定义 codec 完整重验。
SQLite 对象存储保持原事务路径，不使用目录成员复用证明。
这些检查没有执行 GPU 推理，不证明当前版本的 GPU 数值等价或任何提速；
历史 GPU 测量仍仅适用于下文对应版本、模型和输入。详见
[Astrolabe-uav 实施台账](architecture_convergence.md#astrolabe-uav-persistence-reuse)。

启用独立 Score 队列后，`in_flight` 限制预测及等待进入 Score 的原始结果。
原始结果可靠落盘后可移交 Score；Score 满时保留在有界的原始结果槽中。
包括已完成但尚未按 ID 顺序发布的结果在内，未发布 evaluation 总数不超过
`in_flight + score_queue_size`。完成一个 generation 仍须等待全部必要评分，
不会提前用未评分候选作选择。中断后只依据原生持久化回执恢复，未知推理不自动重放。

使用原来的 `astrolabe run ... --dry-run` 核验配置，另设新的输出目录执行对照。
诊断时采集 `datastore.*`、`runtime.*`、`mutate.*`、`proposal.*`、
`pipeline.*`、`score.*` 和 `evaluator.*`。`datastore.persist.reuse`
记录命中与回退；`proposal.staged` / `proposal.synchronous_fallback`
说明实际路径；`pipeline.credit` 记录预测、原始结果暂存和 Score 占用。
比较完整耗时、采样覆盖和跨模块重叠，再用关闭 profiling 的重复运行确认收益。

Evaluator 性能验收仍分两步：先用预先准备的真实输入与持续就绪队列检查推理能力和
科学一致性；然后按该服务能力检查 Beam、Mutate 和 Score 供给。已有
[`model_gpu_throughput.py`](../scripts/validation/model_gpu_throughput.py)
可用于其支持后端的受控模型对照。profiling 不会自行重放科学请求。

### 已验证的 D5056_D15 对照范围

r58 在同一 GPU、271 residues、seed 10079、完整 Rosetta Score、4 CPU workers
及 GPU 模型并发 1 下，完成 11 次推理资格及六次完整设计任务，共 83 次 AF3。
六次运行的候选、结构、全部 Score、最终选择和 RNG 均 exact。
两版各两次关闭 profiling 的运行，平均 CLI 耗时为 347.722 → 339.769 秒
（减少 2.29%），GPU 时间加权均值为 56.558% → 57.874%，采样覆盖
99.811% → 100%。两对候选都更快，但未达到预设 3% 提速确认门槛。

诊断中持久化 union 为 139.969 → 117.846 秒，12 个提案全部 staged，
远端等待期间可观察到主控制持久化推进；Score 活跃峰值仍为 1，
与 AF3 重叠时间仅为 2.193 → 2.532 秒。此工作负载没有证明增加 Score
实际并行数，也不代表队列已饱和。GPU 利用率是设备采样，不是 kernel occupancy。
因此，三个开关继续默认关闭；在自己的任务上按相同科学合同做对照后使用。

## 阅读指标与增加观测点

模块总耗时是包含子调用的墙钟总和，存在嵌套与并行，不能相加当作完整运行时间。
`thread_cpu_ns` 仅计当前 Python 线程的 CPU 时间；进程树资源采样包含 native
线程，但短命进程和采样间隔中的变化可能漏记。报告保留各自分母和覆盖范围。

普通主机调用跨度不等于 GPU kernel 时间。明确完成边界上的推理跨度包含原有的
完成等待，profiling 不插入 CUDA 全局同步。GPU 设备利用率包括设备上的其他工作；
采样中的进程归属和跨度重叠均不能证明设备独占或 kernel 并行。性能收益需另用
未开启 profiling 的匹配运行验收。

新模块可直接使用同一个观测 API：

```python
from astrolabe.profiling import span, event, profiled

@profiled("custom.prepare")
def prepare(inputs):
    return build_features(inputs)

with span("custom.score", candidate_id="candidate-7"):
    scores = calculate_scores(result)
event("custom.queue", ready=4, in_flight=2)
```

默认关闭时调用不产生文件。子进程通过 `ASTROLABE_PROFILE_SESSION` 继承会话，
每个进程写自己的事件文件；显式过滤环境的启动器应合并 `child_environment()`。
跨容器还需让同一绝对会话路径可见。已经运行的外部共享服务不会因客户端开启
profiling 自动添加内部观测点；客户端只能观察请求/等待边界。

Python 直接调用自定义流水线时可显式拥有会话：

```python
from astrolabe.profiling import profile_session, span

with profile_session({"enabled": True}, output_dir="outputs") as session:
    with span("custom.workflow"):
        result = run_workflow()
# astrolabe profile report <session.directory>
```

运行中断或写出失败时，事件可能不完整；报告会保留这一限制。profiling 产物只用于
观测，不能代替科学结果、durable receipt、恢复检查或未知请求的裁决。

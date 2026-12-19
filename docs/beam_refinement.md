# 通用 Beam refinement

通过 `beam_refinement` 显式选择 `search.algorithm: beam`；`base.yaml`
保留日常轨迹入口。示例的宽度、预算和并行参数是演示值，不是最优值。
新运行中的旧 `branching` + `owner: native_refinement` 必须显式改为 `algorithm: beam`
并删除 `owner`；完整算法和迁移表见[开发者手册](developer_guide.md#search-algorithms)。

```bash
astrolabe run -t beam_refinement --dry-run env=env
astrolabe run -t beam_refinement env=env
```

示例使用 46 aa、seed 17、ESMFold 和 MCMC proposal。评估预算 3 包含 root，
因此最多评分 root 和两个子候选。`search.max_evaluations` 优先于 `steps`；
后者只在未给出显式评估预算时作为 root-inclusive 上限，不乘 Beam 宽度。

`search.execution.mode: isolated` 启用常驻预测与 CPU Score 进程；
`workers` 限制进程数，`in_flight` 限制包含 Score 的在途候选数。
`model_sharing: shared` 让 worker 附着到同一个兼容的模型 owner。
`execution.mode: resident_serial` 保持模型请求串行，同时允许准备、评分和
proposal 供给重叠。CPU worker 数不代表模型推理并发数。

隔离模式省略 `search.execution.model_sharing` 时默认使用 `shared`。
当 `stages.default.evaluator` 选中 BioEmu2 时，daemon 归各 worker 私有，
需显式设置 `search.execution.model_sharing: replicated`，
并将 `search.execution.score_queue_size` 保持为 `0`。`run --dry-run`
会报告选中 evaluator 的这项能力。`astrolabe daemon backends --json` 在
BioEmu2 的 `isolated_refinement` 字段公开支持的模式和 daemon 归属。

父进程按稳定顺序生成 proposal 并提交结果，每代评分完成后再选择下一代父代。
候选不会因 worker 先完成而优先入选。`prediction_rng: fixed_request` 是并行
模式的显式科学合同；未配置执行模式时，旧串行 `continuation` 随机流仍保留。
两种随机流不能直接宣称逐位相同。

raw、Score 与成员分别提交。完整 raw 可以恢复 CPU Score；已发出但缺少可信
完成证据的预测保留为 unknown。请求、数据或 sidecar 不一致时拒绝恢复。
默认保留配置、身份、`01_evaluations.jsonl`、`03_final_beam.json`、分数证据和交付坐标。控制状态只在内存中：不创建 `.framework`，不能把这种运行改为断点续跑。隔离 worker 的临时交换目录在成功交付后回收。

需要续跑时，从**首次启动**就指定 `+search.execution.retention=resume`
（或 `ASTROLABE_RETENTION_MODE=resume`）。此时 `.framework` 保存控制前沿、分数与 RNG，隔离运行另保留 worker 回执。显式 `durable` 还保留详细历史。
同代 ready 队列剩余不超过 `in_flight` 个候选时可以补下一批；父代仍在整代评分结束后选定。

新运行的 `.trajectory/evaluators.sqlite` 中，`events` 按 attempt 记录签发、worker PID/启动时刻标识和本地终态；`allocation` 是外层 Slurm allocation，不是内层提交号。模型 daemon 的真实 RPC 由 `daemon_handles` 映射到原生 outcomes 库，按 `(generation,request)` 查询。该库由 daemon 在回送响应前提交；未确认的送达、进程消失或单独一条 issued 记录都不是计算失败或重投许可。

恢复时保留原任务、seed、评分和搜索配置，设置 `search.resume=true`，并将
`out_dir` 指向上述文件所在的实际 run 目录，不是首次启动时的输出父目录。
入口要求恰好一个 repeat；完整 Score 回执直接复用，不再次推理或评分。

### 跨版本读取和续跑

通用 Beam 在读取旧配置和导入根预测时，把完全缺失的七个 Beam 选项与原默认值等价处理。
任何非默认设置、部分缺失或来源差异仍需通过原有校验。旧 `branching` 的
`native_refinement` 和 `archived_refinement` 路由只供 `--finalize-run` 读取。

已签发的控制合同还绑定策略和执行代码。若合同不匹配，请用原任务记录的提交和环境续跑。
可在独立工作树中检出已核实的原提交，保留原模型、输入和任务目录。

```bash
git worktree add --detach "$RECOVERY_DIR" "$RUN_COMMIT"
```

从该工作树使用原启动命令，按上文指定实际 run 目录和续跑选项。不要重新签发合同或编辑 journal。
Protein Beam 复用旧根预测时会在新任务中保存经核实的坐标和快照。
原始运行仍是来源校验的一部分，续跑期间请保留其配置、状态、快照和坐标。

当前入口限定单个静态 stage；Metropolis 接受、stage transaction、结构初始化
及模型初始化器的搜索恢复不在此入口的已支持范围。真实后端的数值、恢复和吞吐
资格分别验收。合同和对应检查见
[Evaluator 与 Score 执行合同](development/08_evaluator_score_execution.md)。

## 独立提案

串行 beam 可在已有 stage 的 alias 间轮换。同一父本的四个 slot 分别调用
`rfd4, LigandMPNN, rfd4, LigandMPNN`；每次只消费该父本，而不是上一兄弟的结果：

```yaml
search:
  algorithm: beam
  execution: {mode: serial}
  proposals_per_parent: 4
  proposal_mutator_cycle: [rfd4, LigandMPNN]
```

cycle 列表必须非空，覆盖 `stages.default.mutators` 中的所有 alias，大小写一致。
每个父本从索引 0 开始，按取模选择；每次选中的 mutator 单独使用 stage 的
`mutation_num`。不能同时设置 stage weights、proposal batch 或 stack pre-update。
不配置 cycle 时执行原有 stage 组合。既有候选去重和评估预算仍生效，
四个提案位置不保证四次新预测。`01_evaluations.jsonl` 的 proposal 事件记录
父本、slot 和所选 alias。

RFD4 inverse folding 的 `sequence_only` 提案读父本评估的坐标；不得为 cycle
指定 `bootstrap_structures`。RFD4 原生请求 seed 仍按 mutator seed、run seed
及全局提案步号计算。相同父本的兄弟有不同步号，但不同 seed 不保证序列不同。

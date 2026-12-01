# Predocker 缓存、候选和恢复的 CPU 回放

固定基线 `aa91b35`。f102 上从 `initialize_predockers()` 加载有效配置，
经 `LigandMPNNMutator.prepare_mutation_input()` → `prepare_structure_input_scores()`
取得实际会传给模型的 `pdb_path`，再用 Bio.PDB 读取坐标和残基；未调用
LigandMPNN 模型。C2 使用公开的 `run_nested_predocker_on_structures()`。
Vina 软失败使用现有 `autodock_penalty()` Loss 入口读取当前步的惩罚。

| 对照 | `aa91b35` | 修复后 |
|---|---|---|
| AllAlanine 真／假条件、重复输入 | `ABC.plddt=0.8` 交付 ALA，原输入重复时命中；`0.2` 返回原 VAL 坐标。原 Evaluator 路径和分数不变。 | 保持。暖缓存条件为假不抽样，Vina 消费计数仍是 6；快照中的缓存 RNG 也不变。 |
| 旧版 Dimer 同名异内容 | 两个输入的 B:12 Cα x 为 3、13 Å；第二次覆盖同一路径，首输入缓存再读为 13 Å。禁用缓存也覆盖已交付路径。 | 再读为 3 Å；禁用缓存时两次交付路径也独立。 |
| 同一路径改写坐标 | AllAlanine 的 B:12 Cα 停在 3 Å。C2 输入尺寸加倍，A:1 Cα x 仍为 6.936 Å。 | AllAlanine 新结果为 10 Å，旧结果为 3 Å。C2 新结果为 13.872 Å，旧结果仍为 6.936 Å。 |
| Vina 多构象 | 原生 PDBQT 交付 3 个模型；OpenBabel 的合并 PDB 带重复 MODEL 和逐模型 CONECT，Bio.PDB 整文件读取只交付第一个 pose。 | 每个 ENDMDL 块独立解析。本次原生同样交付 3 个模型，消费端全部可读；六次消费实际取到三种构象。 |
| Vina JSON 快照 | 单构象命中恢复后计数相同，未覆盖真实多构象抽样。 | 恢复到新建 owner 后，第 7 次消费与未中断路径交付同一 PDB 和坐标；没有重新调用 Vina。 |
| Vina 软失败、命中与恢复 | 成功后输入 B 缺失 13 号残基，其失败请求却交付上次成功 pose（B:12 x=10 Å、B:13 存在）；当次和下一步的惩罚为 100、0。被硬链接的 fallback 随输入改写变为 33 Å。 | 首次和命中均交付本次 B:12 x=23 Å 且无 B:13 的 fallback；惩罚均为 100。随后成功候选池命中置 0；恢复失败候选池后在新步重新发布 100。改写失败输入后新结果为 33 Å，先前交付的结果仍为 23 Å。 |
| Vina 只改参考；严格失败 | 参考删除 B:13 后仍命中成功 pose，Loss 为 0；`fail_on_error: true` 对缺失残基的输入抛错、未建候选池。 | 参考改写触发重新准备，当前输入的 fallback、Loss 100；严格失败行为不变。 |

Vina 回放固定 `exhaustiveness: 1`、`num_modes: 5`、`rank_vina_order: true`、
`cache_first_pose_only: false`、`binding_site_strategy: aligned_reference_pocket`，
  B 链参考位点 11–13，`taskset` 给一个 CPU（复核日志确认原生命令使用 `--cpu 1`）。
原生 Vina 按原规则自行取 seed，
每次的候选分母来自该次 PDBQT 的实际模型数，不假定五个都能交付。保留原排名、
抽样及接受规则；修正截断后，多候选缓存会按原规则抽样，因而不保证重现旧代码误读
出来的单构象轨迹。失败坐标不参与上一个成功候选池的抽样。

## 回执与复跑

- 基线：`/tmp/astrolabe-predocker-state-baseline-final-logged.quiPSJ3o/`。同一入口的
  13 项中 4 项符合预期、9 项复现缺陷，退出 1。
- 修复：`/tmp/astrolabe-predocker-state-fixed-accepted.rfe21y38/`。13 项均符合预期，退出 0。
- 修复重复核：`/tmp/astrolabe-predocker-state-accept.y75gr8vM/`。13 项再次通过，保留原生命令。
- 两边均包含 `replay.log`、`outputs/effective-predocker.yaml`、原生 PDBQT、配套 PDB
  和成功／失败候选池 JSON；回执逐项给出文件路径。各次原始输入和派生输入均为脚本生成的
  小构象，未使用生产输入。

在 checkout 根目录，使用已登记的 a13 SIF；所选 CPU 必须已在当前进程的 affinity 内：

```bash
out=$(mktemp -d /tmp/astrolabe-predocker-state-replay.XXXXXXXX)
source_path=$PWD
startup=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
apptainer=/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer
sif=/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif
taskset -c 0 "$apptainer" exec --bind /xcf26,/tmp \
  --env CUDA_VISIBLE_DEVICES= --env BABEL_LIBDIR=/alphafold3_venv/lib/openbabel/3.1.0 \
  --env "PYTHONPATH=$source_path:$startup" "$sif" /alphafold3_venv/bin/python \
  verification/predocker_state/replay.py "$out/outputs" >"$out/replay.log" 2>&1
```

如重跑基线，先将 `git archive aa91b35 astrolabe` 解包到 scratch，并把
`source_path` 指到该目录。无需切换或改写 `main`。

仅验证 Predocker 本地候选池的恢复，不是 Trial 断点续跑。旧版路径键无法证明构象归属，
新候选池格式不读取旧候选池。
未运行 HADDOCK3 对接、RPXDock、AutoDock-GPU、PLACER、
序列模型或结构预测；无生产提交。

## LossEngine：缓存不能代替当前步的惩罚文件

`546468a` 的 `loss-owner-boundary.log` 已确认：直接调用注册 Loss 或新建
`StandardScores` 时，步骤 10、11 的惩罚为 100、0；复用同一对象时，LossEngine
误用已缓存的 100。惩罚 JSON 不是 Evaluator 证据，并且同一步也可能被后续 Predocker
操作替换。仅在选中的 Loss specs 包含 `_type: autodock_penalty` 时，本次评分跳过
合并结果缓存并重新读文件。不会清空评分缓存，也不改变惩罚值或缺文件的定义。

[`penalty_replay.py`](penalty_replay.py) 只读复用上述真实 Vina 产物，在 scratch
原子替换副本。实际调用 `LossEngine.score_context()` 和 `eval_score()`，
别名 `docking_cost` 映射到 `autodock_penalty`，加上固定的 pLDDT 0.8：

| 对照 | `546468a` | 修复后 |
|---|---|---|
| 同一对象，步骤 10 → 11 | 惩罚 100 → 100；总分 100.8 → 100.8。 | 惩罚 100 → 0；总分 100.8 → 0.8。 |
| 同一对象，步骤 11 的证据从成功替换为失败，再换回成功 | 惩罚 0 → 0 → 0。 | 惩罚 0 → 100 → 0。 |
| 严格失败归档步骤 15，无惩罚文件 | 沿用旧的 100。 | 按既有定义读到 0。 |
| 只选 pLDDT、配置已定义但未选择惩罚项 | 两次评分只派发一次 pLDDT。 | 两次评分仍只派发一次 pLDDT。 |

回执：基线 [`replay.log`](/tmp/astrolabe-penalty-baseline.UhP9eI2O/replay.log)、
修复 [`replay.log`](/tmp/astrolabe-penalty-fixed-final.3PtHocgB/replay.log)、
只读导出 `main` 的 `cf7a05a` 后在 scratch 应用补丁的
[`replay.log`](/tmp/astrolabe-penalty-main-replay.wgiJjJZG/replay.log)。
f102 使用宿主 Python，未启动对接或预测，也未写入原归档或 `main`。

```bash
out=$(mktemp -d /tmp/astrolabe-penalty-replay.XXXXXXXX)
archive=/tmp/astrolabe-predocker-state-accept.y75gr8vM/outputs
startup=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:$startup" \
  /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python \
  verification/predocker_state/penalty_replay.py "$archive" "$out/sidecars" \
  >"$out/replay.log" 2>&1
```

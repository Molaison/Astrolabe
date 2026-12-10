# 新 root 安装验收（f102，2026-12-10）

**已通过：** AF3 精确 SIF 缓存部署、两个新根的 Uplift/Structset GPU 验收；
ESMFold2.1 Full / OpenDDE v2 的独立公开第三方运行环境；在不含 PyRosetta
的正式 CLI 中运行联合基线的固定结构 ROI/ΔSASA。**未通过完整三模型验收：**
现场没有两项显式许可接受记录，因此没有安装或推理 ESMFold2.1 / OpenDDE v2
模型软件。不能用原站点的结构、仅有可执行文件或通过 import 替代新根验收。

安装用法见[安装指南](../../docs/getting_started.md#one-command-using-an-immutable-af3-image-and-the-two-release-environments)。
本包从 `463d8cfe` 开始，前一增量 `0effa980` 已提交只读快照缓存。未改科学方法、
父仓库台账、main 或远端。没有修改旧安装/缓存、激活用户 Python、代签条款、
下载模型或 AF3 全量序列库。**全量序列库的下载与完成条件都是 false，预算为 0 B**；
显式 MSA/模板的旧科学入口没有更改。

### f102：无需预先激活 Python 环境的单命令入口

站点文件 `/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/01_cached_site.json`
保存本机已核实的 6 个绝对位置，不含凭据、许可、安装根或预算。以下是在仓库根执行的正式三模型**预检**：

```bash
./scripts/astrolabe setup --cached-site "$HOME/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/01_cached_site.json" --root "$HOME/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/integrated-full" --download-budget-bytes 6442450944 --no-activate-checkout --preflight
```

实际现场结果：两个许可阻塞、剩余模型**软件**包体 3,247,573 B、模型权重下载 0 B、全量序列库 0 B。
安装时去掉 `--preflight`；仅在使用方已明确接受原条款时，加
`--accept-license esmfold2-aup --accept-license opendde-v2-community`。
此前缀的完整三模型安装和其中两个模型的真实预测尚未验收。站点文件中写入
`accept_license` 或以命令行给出冲突路径会报错，不创建目标根。
若只需已验收的 AF3，同一个文件加 `--software alphafold3 --offline` 即可，
无需这两个其他模型的许可，也无需为模型包预留新下载预算。

## 现场路径和证据 owner

- `W=/tmp/zpzeng/worktrees/astrolabe-qualified-setup-1210`，证据 `Q=$W/.qualify`；
  该工作树及其未跟踪回执须保留。旧 `Q/01_acceptance.md` 是完成独立安装之前的交接，
  并非目前状态。所有命令用 Bash，在 checkout 外的工作目录是 `/tmp/zpzeng`。
- `R=/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210`；
  个人持久归档/uv cache 是 `$R/cache`，所有大型安装均在同盘专用前缀。盘点时
  /xcf26 文件系统有约 129 TiB 可用（不是用户配额）；没有向 /tmp 写入大型依赖。
- 既有只读来源：`~/.gh_container/cache/container-build/pip` 与 `~/.cache/pip`；
  HF_HOME `~/.cache/huggingface` 只读。源软件/权重/旧站点均未迁移。
- 许可盘点 `Q/existing-acceptance-records.json`：55 个 Git 工作树、共 58 个定点根、
  4 类已知 manifest；环境登记中也查了两个精确 ID。仅命中
  `~/.gh_container/assets/software-manifest.json` 的 `pyrosetta-license`；不推断或重用为新授权。
  不读 shell 历史、认证 token 或用户邮件。
- `Q/sources.json`：逐目标 gitlink 查 common/linked Git 对象库和已登记工作树；
  精确 commit 命中 AF3、eigen-source、boost-regex-source，其余 7 个未命中。
  9 个 AF3/C++ 源目录仅与 AF3 源码构建有关，另一个是 Biohub 源码；
  **缓存安装无需任何一个**，不为缺少这些目录拉取源码。原始 host 源码构建未完成验收。
- 资格来源：AF3 专用镜像的输入 commit `7bf9fa4d`，SIF 4,230,955,008 B，
  SHA256 `cbd77f519b844fc5ae3c76228cb75300e5171b402d03edae74ff39e462febd5c`；
  runtime 子解释器、参数和 CCD 不等价于一个未经核对的可变 site env。新根只读使用原
  `/xcfhome/pubdata/folding/alphafold3/models/af3.bin`，未选 SynthID/AF3-LA。
  ESMFull@3d5aa494 + 官方共享 CCD、OpenDDE 2.0.0 通用权重与 common 文件按原站点核对；
  旧 s1 的 GPU 交付和旧 ESM 运行不计入本包数据。

## 当前 single-command 配置

```bash
W=/tmp/zpzeng/worktrees/astrolabe-qualified-setup-1210
V=/xcf26/zpzeng/scientific-tool-runtimes/verification
R=$V/astrolabe-qualified-setup-1210
SIF=$V/astrolabe-sif-7bf9fa4d/20261207T120453Z/04_rebuild/astrolabe-af3-7bf9fa4d.sif
ENGINE=$HOME/.gh_container/envs/_gh_apptainer/bin/apptainer
export ASTROLABE_PY=$HOME/scientific-tool-runtimes/esmfold2-3.5.1-cu126/bin/python
opts=(--runner-backend cached-host --root "$R/full-pending" --download-cache "$R/cache"
      --download-budget-bytes 6442450944 --sif "$SIF" --apptainer-bin "$ENGINE"
      --af3-weights /xcfhome/pubdata/folding/alphafold3/models
      --hf-source-cache "$HOME/.cache/huggingface"
      --opendde-v2-assets "$V/astrolabe-opendde-v2.vIjZOtvY/data" --no-activate-checkout)
cd /tmp/zpzeng
"$W/scripts/astrolabe" setup "${opts[@]}" --preflight
```

`Q/complete-preflight.json`：三项模型均列入，15 个本地模型/化学输入，源码要求为空。
还缺 `esmfold2-aup` 与 `opendde-v2-community`；不读取或自动继承任何历史同意。
真实安装（不传接受选项）退出 1，未建 full-pending。授权到位后，使用方以同一命令去掉
`--preflight`，显式提供适用的接受 ID；随后还须对两个当前未资格化的模型做独立
Uplift/no-wait 与 Structset 验收。这里不是三模型已部署的声明。

`--profile all` 的实测解析记录：`Q/final-all.json`（62 个选择，两个 Rosetta 项均
未选），`final-all,pyrosetta.json`（63），`final-all,rosetta.json`（64，保留
rosetta → pyrosetta 历史依赖）。PyRosetta 的许可和站点仍可被预检；固定结构方案未启用它。

## 包体预算与可续用性

上限 6,442,450,944 B。实际 90 次包体传输，共 **4,206,036,640 B**，剩余
**2,236,414,304 B**。逐次来源、精确归档大小/摘要和恢复位置分别见
`$R/cache/*.archives.json`、`$R/cache/download-meter.json`。这是下载的归档载荷，
不是解包占用、发行索引 HTTP 流量或 GPU 运算量。初次联网填充、之后离线构建；
未删除旧包。新 root 复用 uv 原生 hardlink，不因跨文件系统复制旧缓存。

| 阶段 | 新下载 B | 安装/验证边界 |
|---|---:|---|
| ESM 计算 base-v2（含 wheel 构建工具） | 2,553,271,270 | root-A 首次全程 1,703.93 s，构建 123.54 s。root-B 全程 5.95 s、构建 4.80 s、下载 0 B；两前缀从 checkout 外执行 Torch/SciPy/Biopython。 |
| Pose-free CLI | 56,936,714 | pose-A 为非 editable 包，安装 78.36 s；pose-B 与 pose-integrated 离线新增 0 B。输入源码 commit 与依赖声明分开固定；未使用开发者的 PYTHONPATH。 |
| OpenDDE v2 发布依赖 | 1,466,778,339 | 初次 pip check 通过但真实 torch 导入缺 libcupti.so.12，现场保留 release-A。根因是 cuda-toolkit 的依赖 extras 不可忽略；补齐精确锁后，在新 release-B 离线安装（新增 0 B，122.68 s）。 |
| ESMFold2.1 发布依赖 | 129,050,317 | 与前述 CUDA 包去重后新取；新 release-B 的安装阶段 65.53 s。两个 release-C 前缀随后均使用同一缓存离线重建。 |
| 仍待许可的模型软件 wheel | 尚未取 | 新增公开软件包体精确预算 **3,247,573 B**：esm 3.5.1 **2,829,747 B**，opendde 2.0.0 **417,826 B**。不是模型权重大小。 |

首轮旧回执未对 HTTP 和所有摘要验证单独打点，不能用总耗时减安装时间冒充下载时间。
后续回执分别提供 HTTP 读取、显式归档校验和安装耗时；首次/复用差异不构成科学推理加速。
`Q/04_release_deps.py`、`Q/05_release_archives.py` 记录本次发布锁的取证方法：
参考已工作的 CPython 3.12 METADATA 闭包（含条件和请求的 extras），核对 PyPI / PyTorch
cu126 正式平台分发，锁文件保留精确版本、payload 大小、URL、SHA256。
单独的 ESM 发布闭包不同于共享数值 base；例如已工作的发行环境使用 Biotite 1.8.0，
不能为了省包将它替换为 pose-free 1.5.0 或 OpenDDE 1.6.0。

```bash
dep=(--runner-backend layered-host --download-cache "$R/cache" --download-budget-bytes 6442450944
     --pip-source-cache "$HOME/.gh_container/cache/container-build/pip" --pip-source-cache "$HOME/.cache/pip"
     --no-activate-checkout)
"$W/scripts/astrolabe" setup "${dep[@]}" --software esmfold2 --prepare-base base-v2 --offline --root "$R/root-B"
"$W/scripts/astrolabe" setup "${dep[@]}" --software esmfold2 --prepare-base esmfold2-release-deps --offline --root "$R/release-C"
"$W/scripts/astrolabe" setup "${dep[@]}" --software opendde-v2 --prepare-base opendde-v2-deps --offline --root "$R/release-C"
"$W/scripts/astrolabe" setup "${dep[@]}" --software gemmi,biotite --prepare-base pose-free-cli \
  --cli-revision 85bb57ed --offline --root "$R/pose-integrated"
```

两个 release-C 的新 Python 还在**同一 AF3 SIF 内**经只读挂载实际调用
（`Q/*-deps-sif-import.log`）：Torch 2.11.0+cu126 / 2.13.0+cu126，CUDA 构建均 12.6，
与各自的 SciPy、Biotite 和 RDKit 一同运行；宿主验证记录 `Q/*-deps-host-probe.json`。
这些是新环境的软件能力，**不是** ESM 或 OpenDDE 权重前向。

## AF3 原生行为与结构

相同 SIF、原参数、相同输入，两个干净前缀 af3-final-A/B 各自执行：

```bash
"$W/scripts/astrolabe" setup --runner-backend apptainer --software alphafold3 \
  --sif "$SIF" --apptainer-bin "$ENGINE" --root "$R/af3-final-A" --skip-build \
  --no-setup-host-envs --skip-submodules --no-activate-checkout \
  --af3-weights /xcfhome/pubdata/folding/alphafold3/models \
  --extra-bind /xcfhome/pubdata/folding/alphafold3/models:/xcfhome/pubdata/folding/alphafold3/models:ro
```

另用 `cached-host --software alphafold3` 单命令组装并核对公开根入口（cached-subset/B）。
检查 SIF 身份、模型路径、隔离 Triton 解释器及 AF3 Doctor，不以文件存在或返回 0 替代。
A/B 净取镜像和参数均为 0 B；总 37.00 / 31.24 s，包内校验 29.89 / 29.41 s；
`assets/cached-af3-install.json` 的其他安装阶段 5.45 / 0.23 s；剩下为外围 CLI 开销。

```bash
E=/tmp/zpzeng/worktrees/astrolabe-qualified-af3-1210/.af3-throughput
P=$R/af3-final-A
# final-hosts-A.json selects $P/bin/astrolabe; B uses its own installed wrapper.
ASTROLABE_RUNTIME_CONFIG="$P/config/env/runtime_local.json" uplift run astrolabe \
  --input "$E/03_single.yaml" --config "$W/.qualify/final-hosts-A.json" --hosts local \
  --astrolabe-runtime-config "$P/config/env/runtime_local.json" --backend local --devices 1 \
  --jobs 1 --task-memory-mib 23552 --gpu-admission shared --gpu-admission-wait no-wait --wait 0 \
  --queue-idle-seconds 1 --keep-worker-attempts --timing --output "$R/af3-receipt-v2" --json
```

A/B 分别为 run `9d6590d629894e1a8c3f5d862ab75b4b` /
`f5ea874c39344e09b4ab5383e9643fc6`。RTX 3090 GPU1
`GPU-30d927cc-acb0-e77b-3b40-57758b615824`，同样的 20 aa 合成单体、种子 17/18、
每种子 2 样本、1 recycle、Triton、bucket 256、不搜索 MSA、mutation_num=0。
分别是 1 项交付、4/4 结构，成功运行用时 122.30 / 109.71 s，即 0.0327 / 0.0365
交付结构/s（含 controller）。不是 8 个独立生物样本，亦非主线对候选的性能实验证明。
`$R/setup-acceptance.sqlite`：`setup-af3` / `setup-af3-b`，原生
`structset ingest uplift`、`batch tasks`、`batch structures`、`score list --by-structure`
回执在 Q/AF3*.json。按原生 artifact 键、原子 ID、分数上下文比对，
4 个结构的序列化坐标最大绝对差为 0 Å，16 条入库测量的最大绝对差为 0
（`Q/deploy-parity.json`）。没有稳态/原始主线的同条件性能资格，不声称 2×。

初始失败均保留：老 a13 SIF 缺 jsonschema；旧 Doctor 误用 cwd 相对 env 文件；
首次生成的多路由配置不满足 Uplift 的单 run pin（原生未启动）；更换 pin 后 Uplift
拒绝复用旧 OUT，按其要求保留旧记录、另立有 lineage 的技术尝试。此前 GPU0 的 no-start
未被当成运行结果，未复投未知作业。见 Q/af3-A-*、final-uplift-retry.log 和
af3-receipt-v2-lineage.txt。没有排队、生产作业或 job-runner。

## 联合提交的固定结构验收

```bash
S=/tmp/zpzeng/worktrees/astrolabe-qualified-rosetta-1210
P=$R/pose-integrated
cd /tmp/zpzeng
ASTROLABE_RUNTIME_ACTIVE=1 CUDA_VISIBLE_DEVICES="" ASTROLABE_DIUBIQUITIN_PDB="$S/.qualified/inputs/0.pdb" \
  "$P/bin/astrolabe" run -t container_smoke \
  --overlay "$S/verification/selector/qualified_metrics/06_roi_area.overlay.yaml" -- \
  task_name=qualified out_dir="$P/1aar" raw_model_results_dir="$P/native-raw" seed=17
```

包源码 `85bb57ed51eae2ef66bb4641902eac5b2eb7634f` 同时包含 `183a6f7a` 和
planner 修复 `48dd6d6b`。Gemmi 0.7.4、Biotite 1.5.0、SciPy 1.17.0；
pip check 通过，使用已有 1AAR 两条链、不跑模型不产生新坐标。联合版本从 checkout 外正式
CLI 跑通（8.06 s）。Structset 表适配沿用原输入和 `AB.roi_distance`、`AB.area` 的
原有绑定，`integrated-1aar` 为 1 个输入、2 条 measured：**34.360622952047564 Å**
和 **1466.196775585413 Å²**。后者按双侧总计、不除二；没有比较或替换 Rosetta SC/CMS。

## 工程 Gate 与尚缺证据

- **PASS B1/F1/F2/F3/F4/G2/G4/G5**：复用既有 checkout installer、profile、UV base、SIF launcher、
  Uplift 与 Structset；私有前缀、原生计量、受管入库，所有运行产物在 Git 外。
  只在隔离分支交付，不改来源缓存或其 owner。安装指南、实际 parser 与 all/显式选择相符。
- **PASS C6/D2/D6**：实际许可阻断、旧镜像启动失败、正确 AF3 Doctor、all 选择、预算和
  每个阶段的原回执；三模型完整执行不因缺权重/许可降级或伪造成功。
- **PASS D1/D5/D7/F5/G1（AF3、发布依赖及固定结构 CLI 范围）**，**BLOCKED**（其余两个模型
  的实际激活/前向及整组安装）：缺两项使用方显式许可。输入、命令、包版本、环境与产物见上。
- **PASS C7（跨根离线复用、并发发布）**；未做整批 SIGKILL 后所有阶段的验证，未知工作不自动重发。
  **PASS G3**：保留原始失败，纠正 CUPTI extras 并在新 prefix 实际导入；Uplift pin 修复后
  真正交付并入库。**F6/G6：**独立阶段交付，模型许可阻塞归使用方确认，完整后端核验仍归安装 owner。
- **PASS E1/E2/E3/E5/E7/E8**（仅两个 AF3 部署同输入同卡的交付、失败及可追溯比较；
  结构/样本、两种部署与旧站点未混算）；**BLOCKED C5** 对原始主线的推理提速结论。
  **N/A A1–A6/B2–B5/C1–C4/D3–D4/E4/E6/E9**：未修改科学组件、模型采样、算法、
  GPU 并发策略、科学评估方法或结构筛选定义。
- 架构验收：CPython 3.12 `python3 scripts/validation/architecture_ratchet.py`；
  `git diff --check`。未运行/编写单元测试或哈希测试。

## 补验：裸 shell 经父集成的 `--cached-site` 实装 AF3

**结果：installed，exit 0，41.44 s。** 前文的 `ASTROLABE_PY` 是当时的环境记录，
不是 AF3-only 缓存部署的必需条件。本次从 checkout 外用 `env -i` 清掉
`ASTROLABE_PY`、`PYTHONPATH`、`CONDA_PREFIX`，禁用用户 site、pip index 和 uv 联网。
脚本选中原先出错的 `/xcf26/zpzeng/.local/bin/python3.12` symlink（CPython 3.12.12），
该解释器没有 standalone packaging、PyYAML、OmegaConf 或 Hydra。

**实际命令**（f102；源码快照和新 root 保留，不要覆盖）：

```bash
R=/xcf26/zpzeng/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210
D=$R/f102-bare-af3.T97woZy8
cd /tmp/zpzeng
env -i HOME="$HOME" USER="$USER" PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
  LANG=C.UTF-8 TMPDIR=/tmp/zpzeng PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
  PIP_NO_INDEX=1 UV_OFFLINE=1 "$D/checkout/scripts/astrolabe" setup \
  --cached-site "$R/01_cached_site.json" --software alphafold3 --root "$D/root" \
  --download-budget-bytes 0 --offline --no-activate-checkout
```

父方 `f5500912` 的只读 source export 加本次补丁用于验证确切短命令；
site 参数解析和父方的 `package_metadata.py` 未改。在本包分支上使用等价的
显式 `--runner-backend cached-host --sif … --apptainer-bin … --af3-weights … --download-cache …`
也完成了裸 shell 新前缀安装。未写入父集成树、integrated-full 或 f102-short-af3。

- **根因及修复（C6/G2/G3）**：按软件 ID 选择镜像时只需要静态软件集合，不需要执行
  task planner 或装载 PROPKA 协议。镜像构建器和安装器改为读同一份静态软件目录；
  任务 planner 保留原来的常量导出，实际选用 PROPKA 时仍走原协议。命名软件选择失败
  不再转入任务组合的 CPU bootstrap。AF3-only 收据复用现有 stdlib 原子 JSON
  写入器，不加载用于另外两个后端的 wheel resolver。这不是通过修补一个已损坏的 venv
  来绕过错误，也没有改动真正的任务组合流程。
- **行为验收（D1/D5/D7/F5/G1：PASS，仅 AF3 命名安装）**：需要 Bash、可用的
  Python 3.11+ 标准库、可工作的站点 Apptainer 和宿主挂载工具、已核验的 SIF/
  构建 sidecar、本地原始授权参数以及可写的 root/cache。镜像内仍必须通过原 import
  和 `af3_explicit_core` Doctor。实测 Doctor `ok=2 missing=0 unresolved=0`；
  新根 `bin/astrolabe run --help` 成功，已装 runner 实际导入 AF3 3.0.1/JAX
  0.4.34，读到 1,146,811,260 B 的原始参数文件。不创建 `ROOT/envs/cpu`；
  包体计量前后均为 90 次、4,206,036,640 B，本次增量 0 B，模型下载 0 B，
  `accepted_licenses=[]`。SIF 身份仍为 `cbd77f51…62febd5c`。
- **证据（B1/F1/F3/F4/G6）**：`$W/.qualify/bootstrap-bare/` 中的
  `before-nested.log`、`before-outer.log`、`bootstrap-python.txt`、`final.patch`、
  `final.log`、`final.time`、`installed-help.txt`、`installed-import.txt`、
  `meter-{before,after}.json`、`ratchet.log`；以及 `$D/root/assets/{cached-af3-install,cached-release-install}.json`。
  父方原始失败保留在 `/tmp/zpzeng/astrolabe-qualification.RxYrQH6C/short-af3-install.log`。
  架构棘轮运行于非 ESM 的 CPython 3.12，exit 0，零回退，未修改 ceiling。
  本次验收不含 GPU 推理、训练、性能比较或 ESMFold/OpenDDE 许可；不将先前的科学结果算作本次运行。

**正式 checkout 的最后复核。** 首次从有既有科学 runtime profile 的本地
`main` 启动时，旧 launcher 把宿主 setup 错送入容器，容器看不到站点文件。
失败发生在建根前，保留 `main-af3-install.log`。修复 `b6d9f6ec` 后，仅
`--cached-site` / `--runner-backend cached-host` 的配置命令走宿主；
普通 `run` 仍遵守原 profile。以相同裸 shell（不设 `ASTROLABE_PY`，
禁网络包来源）从真实仓库执行：

```bash
./scripts/astrolabe setup --cached-site "$HOME/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/01_cached_site.json" --software alphafold3 --root "$HOME/scientific-tool-runtimes/verification/astrolabe-qualified-setup-1210/main-af3" --offline --download-budget-bytes 0 --no-activate-checkout
```

**exit 0，39.13 s，新增包体 0 B。** 新根 `bin/astrolabe run --help` 在
checkout 外成功。同一主线的三后端预算预检只有两个许可阻塞，未创建完整根；
不给非宿主命令配置有效 runtime profile 仍明确失败。旧半成品前缀用修复版重开
也已完成（32.52 s，无重下载）。命令、错误和回执：
`/tmp/zpzeng/astrolabe-qualification.RxYrQH6C/{main-af3-install.log,main-host-af3-install.log,main-host-af3-time.txt,main-trio-preflight.json,short-af3-resumed.log}`。

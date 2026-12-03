# Astrolabe-izo.25 · RF3 原生 MSA 准备

[#21 续跑及逐请求验收](20261203_replay.md) 保存原输入恢复、受管坐标、
原生准备与 RNG 对照。设置 `ASTROLABE_PREPARATION_REUSE=off` 可在同一
RF3 或 Protenix owner 中关闭 Astrolabe 的逐链复用，保留原生准备入口
和阶段日志。该设置在 owner 创建时读取。

RF3 的 in-process runner 和 daemon 共用 `resident_engine_kernel`。它在
`RF3InferenceEngine.run()` 前为当前 Foundry pipeline 的 `LoadPolymerMSAs`
启用常驻复用。条目按链类型、canonical 和 non-canonical query、A3M
完整字节、原生 loader／parser、行数限制和文本编码取用。文件读取期间检测到替换或修改时走
原生 loader，原生解析期间文件版本发生变化的结果不入缓存。显式纯文本 A3M
以外的输入和已有原生磁盘缓存继续由原生 loader 处理。

`PairAndMergePolymerMSAs` 读取当前请求的逐链行副本，后续重新配对、
编码、映射 token 和采样。修改模板坐标、共价拓扑或链映射后仍可复用
依赖相同的逐链行。Foundry 用当前请求重新组装坐标、拓扑、模板和模型
特征。条目随 pipeline 保留，并受 128 条及 64 MiB 的行数组与 A3M
字节预算限制。

## CPU replay

Astrolabe 开始修订为 `58a9783c9eb6e8f2159b394e2ea0632aff9e92f1`。
全量组直接调用原生引擎，复用组通过共享 resident kernel 调用同一原生引擎。
2026-12-02（UTC+8）在 f102.hn.org 使用现有 Foundry
`e7601390a5b8a22002bccace9ac0fe240ef1371b`、AtomWorks 2.1.1、
Torch 2.7.1、单个 CPU 线程、seed 17、1 recycle 和同一原生 pipeline
配置。输入为两个合成 12 残基链，每份 A3M 513 行，另有一条合成的
5 残基坐标模板。

[replay.py](replay.py) 调用公开的 Foundry `RF3InferenceEngine.run()`
读取 JSON，并使用 `build_af3_transform_pipeline()`。在 Foundry 调用
`fabric.to_device()` 时读取实际 batch。两组共用这个观测点。每种输入
逐值比较所有 batch 字段，包括 tensors、原子坐标、注释和键，保留键名、
dtype 和维度检查。记录 `LoadPolymerMSAs` 的原生 transform 计时、
A3M parser 实际调用及行数，以及从 `run()` 到 `fabric.to_device()` 的
耗时。每轮为复用组新建 resident pipeline。

三轮共完成 33 组配对比较，每个 batch 有 121 至 122 个字段，逐值
一致。下表为三轮中位数。`run()` 包括 JSON 解析和整个 CPU
pipeline，首次进程内初始化的原始计时也保留在
[逐次计时与失效记录](cpu-replay.jsonl)。

| 输入 | 原生 loader 全量 → 复用（ms） | `run()` 至设备交接全量 → 复用（ms） |
| --- | --- | --- |
| 首次全量 | 21.16 → 21.64 | 3683.37 → 3748.52 |
| 相同输入 | 20.81 → 1.34 | 3752.53 → 3775.75 |
| 等长 query 与 A3M 同时更换 | 20.78 → 14.22 | 3618.71 → 3591.02 |
| 只改等长 query | 21.45 → 12.05 | 3649.04 → 3604.65 |
| 原路径 A3M 改内容 | 21.04 → 11.85 | 3761.12 → 3694.04 |

| 输入变化 | 复用组进入原生 A3M parser 的文件 | 当前 batch 变化 |
| --- | --- | --- |
| 首次全量、相同输入、相同字节换路径 | 首次两份，后两种均为零 | 与首次全量结果一致 |
| A 链等长 query 替换并换 A3M | A 链新 A3M | 残基、原子和 MSA 特征 |
| 只改 A 链 query，保留原 A3M 字节 | A 链原 A3M | 残基、原子和 query 投影 |
| 在原路径改 A 链 A3M 内容 | A 链原路径 | `feats/msa_stack`、`feats/profile` |
| 模板坐标移动 | 零 | 当前模板坐标和 `feats/distogram_condition` |
| A 链首尾环化 | 零 | 原子键和 token 键 |
| A 链改名为 C，排序移到 B 之后 | 零 | 原子链身份、MSA 和 token 映射 |
| A 链改用同内容 gzip A3M | A 链 gzip 文件 | 与首次全量结果一致 |
| 移除 A 链显式 A3M | 零 | 当前 MSA 和 profile |

```bash
mkdir -p output-rf3-preparation/tmp
env -u ASTROLABE_RESOURCE_SOCKET -u LOCAL_MSA_DIRS \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TMPDIR="$PWD/output-rf3-preparation/tmp" \
  XDG_CACHE_HOME="$PWD/output-rf3-preparation/cache" \
  /xcf26/zpzeng/gitrepo/foundry/.venv/bin/python \
  verification/rf3_preparation/replay.py output-rf3-preparation/final --rounds 3 \
  > output-rf3-preparation/final.jsonl 2> output-rf3-preparation/final.log
```

并行 Evaluator 任务已在含本实现的本地 `main@28718d4` 用固定 Foundry
权重在一张 RTX 3090 上交付两份结构。配置为单条合成 20 残基蛋白，
`homologies` 为空。该验收证明同一 worker 中实际的权重前向。
后续的显式 A3M 原生前向证明了缓存命中和失效，端到端尚未取得稳定提速证据。
[GPU 配对与计时](20261203_replay.md#耗时)。
[Uplift 和 Structset 证据](../../docs/development/08_evaluator_score_execution.md#实施验收)。

此前 [RF3 模板对照](../evaluator_unification/rf3-template-fixed-parity.log)
覆盖适配器 PDB 物化。[原生输入记录](../evaluator_unification/rf3-native-prepare.log)
覆盖 Foundry 输入解析和部分条件投影。

## Protenix v2.0.0 原生准备

从 `main@28718d4` 开始，Protenix Evaluator 对原生解析后、按顺序交付给
`MSACore.sequences_to_array()` 的同内容链对齐做有界复用。条目同时绑定
链类型和原生编码器。编码器收到的对齐行或顺序改变时，该链重新编码。
#21 在同一 owner 内同时复用原生 `RawMsa.from_a3m()`，
条目绑定实际 query、聚合物类型、包括 header 的 A3M 全文、深度限制、去重
参数和本进程的 v2.0.0 解析器。命中返回列表或数组的副本。CCD、模板、
全局配对、token 映射和随机参考坐标使用当前请求。
Protenix 的 `protenix_from_dict_to_feature()` 仍每次调用
`SampleDictToFeatures.get_feature_dict()` 和适用的
`InferenceMSAFeaturizer.make_msa_feature()`，使用当前 atom/token 及
entity 映射，再将 `input_feature_dict` 交给模型。

f102 用已有 a13 SIF、原 CCD、CPU、固定 seed 17 做受控对照。输入为
20 和 10 残基两条合成蛋白链，A3M 各 301 行。主线复演的 13 组
逐组比对各含 90 个原生张量、数组和坐标注解，所有值一致。输入不变时
两条链复用。只改 A 的 query、行内容或长度时只重新编码 A。交换链顺序后
原生管线按当前角色重新配对、映射和输出坐标特征。三次同输入暖态整段中位数
为 55.45→43.37 ms，其中 featurizer 为 23.28→8.99 ms。
主线证据 `/tmp/astrolabe-audit-protenix-msarows.RHFecf1O/comparison-main.log`。

既有
[A3M 物化计时](../evaluator_unification/protenix-staging-final-head.log)
覆盖固定两份 A3M 文件的转换，暖态中位数 0.068 ms。
[CPU 原生记录](../evaluator_unification/protenix-native-encoding.log)
覆盖 RNA 修饰和环化特征，[配体参考坐标记录](../evaluator_unification/protenix-reference.log)
覆盖原生参考坐标。

### 化学、拓扑与模板的 CPU 对照

沿用两条合成蛋白链、每条链 301 行 A3M、固定 seed 和原生 v2.0.0 CCD。
与缓存实现合入前的全量准备逐字段比较，共 11 组，全部一致。每组有 90 个
原生字段，环化组有 92 个。

| 对同一请求的修改 | 原生特征变化 | 增量组的多行 MSA 编码 |
| --- | --- | --- |
| A16 改为磷酸丝氨酸 SEP | token 从 30 增至 39，参考原子从 245 增至 249 | 0 |
| 给 A 链加入首尾循环 offsets | 新增 `cyclic_relative_patches` 和 `cyclic_asym_ids` | 0 |
| 加入 A1 N 到 A20 C 的共价键 | `token_bonds` 改变，参考原子从 245 减至 244 | 0 |

同一重复中的三次暖态整段中位数由 57.442 ms 降至 44.25 ms，特征阶段由
24.389 ms 降至 9.695 ms。新 owner 收到同一 SEP 请求会重新编码两条链。
证据 `/tmp/astrolabe-audit-protenix-topology.rBzAMwRS/comparison.log`。

`main@156cbf3` 使用原生 AF3 写出的 20 残基 mmCIF。同一 Protenix owner
连续收到原模板、重复请求、同一 ID 修改坐标、恢复原模板和冲突后重新请求。
原生特征中第 7 位 Cα 相对相邻两点的 y 位移依次为
0、0、1.25、0 和 1.25 Å。首次编码两条链，后四次都复用。五份有效结果与
对应的独立全量准备相比，各 90 个原生字段逐值相同。变化限于
`template_atom_positions` 和 `template_unit_vector`。同一请求中同链或跨链
传入两份同 ID 且内容不同的模板都会报错。原生 Protenix 使用自己的对齐，
AF3 的显式 query-to-template map 仅用于适配器选择源链，未进入这次原生
对齐验收。证据 `/tmp/astrolabe-audit-protenix-template-main.AVASweFB/compare.jsonl`。

Core 准备入口现在核对 Protenix 原生 featurizer 实际接受的 query-to-template
map。两条映射一致时，第 7 位 Cα 保留 1.25 Å 位移。显式映射删掉查询的
第 7 位但原生对齐仍含该位置时，入口在调用模型前报告装配 `AB`、链 `A`、
模板 `a001_T` 及零基索引 `6`。第二个显式模板 `a002_T` 被原生过滤时也会
在模型前报错。同一 owner 随后处理有效请求时，两个链的 MSA 编码均复用，
坐标与原始有效请求相同。旧准备入口继续使用 Protenix 原生对齐。
证据 `/tmp/astrolabe-audit-protenix-template-map.Al3rdLzn/with-filter-control.jsonl`。

历史 RTX 3090 / `protenix-v2.pt` 对照中，基线复跑与候选各有两个
168 原子输出。基线复跑对齐 RMSD 为 0.0711 / 0.0746 Å，候选为
0.0781 / 0.0699 Å，两组都超过原逐坐标 0.001 Å 精确阈值，差异
归因未定。该历史 GPU 对照早于逐链缓存。
[历史 GPU 对照](../evaluator_unification/protenix-gpu-repeated-control.txt)

`main@b332bb7` 用同一 a13 SIF 和 `protenix-v2.pt` 在 f102 的 RTX 3090
GPU 0 上实际推理。原 20 残基合成查询、seed 17、1 recycle 和 2 个
diffusion steps 保持一致。两次求值共用一个 evaluator 和一个模型进程，
均使用同一份含查询行的 301 行 A3M，各交付一份结构。首次调用原生 MSA
编码耗时 9.121 ms，第二次命中并返回输入数组的副本，耗时 0.058 ms。
候选工作树的独立复验也记录了一次 miss 和一次 hit。主线的原生
prepare/infer/finalize 阶段分别为 0.023/2.274/4.792 s 和
0.021/0.612/0.011 s。这两次前向同时经历了模型冷暖态变化，阶段耗时仅用于
报告该次推理；缓存自身的影响由 MSA span 和以上 CPU 全量配对对照核对。
证据 `/tmp/astrolabe-audit-protenix-msa-gpu.FkeTZsEX`，
Uplift 主线 attempt `011a292d4ea54464ac14348f301389ad`。

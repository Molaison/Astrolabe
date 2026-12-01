# AF3 CPU：单点替换后复用未变 MSA 行

基线 `aa91b35` 的生产适配器按完整 query、A3M、聚合物类型和去重模式查原生 MSA 缓存。
完全相同的请求仍然命中整份缓存。单点替换和对应 A3M 首行改动后，新键缺失；
`Msa.from_a3m().featurize()` 把变动后的 query 和全部未变 homolog 行一起送进
`msa_features.extract_msa_features`。在下述 2,048 行输入上，这个编码器是暖态请求
测到的耗时最大的可复用步骤，不是 JAX 编译或模板处理。现有模板读入、原生 CCD/参考构象
缓存不改；模板特征仍按当次候选的链映射和 token 轴组装。

沿用历史 `21d6688` 中的 `MsaRowCache`，现在由当前 `AlphaFold3Evaluator` 持有，
在 `run_function → predict_structure → featurise_input` 的环境锁内选择。
缓存以精确对齐行文本（含小写插入）、聚合物类型及编码器为键，最多 32,768 行、
64 MiB 行文本加数组数据（不含 Python 对象开销）。只缓存行编码和 deletion row；
native query 校验、A3M 解析、species、链配对、profile、crop、padding、模板、
参考坐标及特征轴仍由原路径生成。原 `msa_cache` 关闭或 `msa_cache_max_entries`
为 0 时不使用行级缓存；后者仍只决定原生整份 MSA 缓存的容量。请求拿到的数组与
缓存不共享可写存储。行不合法或宽度不兼容时由原生完整输入报错。

JAX 的可执行文件缓存仍以 pytree、shape、dtype 和 weak type 等编译签名复用，
不认为同 bucket 等于同一 feature。每次预测的 seed、候选、SampleKey、坐标和分数
不参与行缓存；本回放在模型调用前截获 BatchDict 和 seed，未执行模型。

## 验收

f102 已登记的 a13 schema SIF，Python 3.11 / JAX 0.4.34 / NumPy 1.26.4，
仅 CPU。两个不同序列的蛋白链分别是 320/20 个残基，输入是脚本确定生成的测试序列
与 A3M，不搜索同源数据库。链 A 的 unpaired MSA 2,048 行（含 query），
seed 17，bucket 40 / 容差 40，原生 MSA 缓存 1 / 8，参考结构缓存 1 / 20,000，
参考结构 workers 8，空模板和空 paired A3M。基线和候选同设置。
实际入口是 `AlphaFold3Evaluator.prepare_input → run_function`，原生
`WholePdbPipeline` 真实运行；模型端只有接收记录，不加载权重。

逐轮从空缓存做 1 次首轮、1 次相同输入、1 次 A:K9W（且只替换 A3M query 行）
及 1 次在已变 query 下给第一条 homolog 行加入小写插入。每种变化另清空原生准备
缓存、构造新 evaluator，以 `msa_cache_max_entries=0` 关闭两层 MSA 缓存，
从零构建同一份改后输入。比较模型交接的所有 59 个非对象数组的 dtype、形状和
实际值，并通过 `token_atoms_layout` 和 `flat_output_layout` 比较链、残基、原子和
元素；变化前后检查 `aatype`、MSA query 行、deletion matrix 和 token 轴。
宽度 321 的 homolog 对 320 的 query，以及沿用旧首行的 A3M，均原生拒绝，
没有模型交接。宽度错误的异常类型及完整消息与冷路径相同。
热态 `msa_cache_max_entries=0` 对照再次编码全部变动链行。

三轮的耗时中位数（ms，基线 → 候选；整段包含依赖核对及组装）：

| 请求 | 整段 CPU 准备 | 原生 MSA 段 | 原生行编码器 | 编码器实际读取 |
| --- | ---: | ---: | ---: | --- |
| 首轮，缓存为空 | 1,523 → 1,790 | 318 → 338 | 281 → 289 | 两侧各 2,050 条批量行和 10 次单行读取 |
| 完全相同的请求 | 240 → 223 | 32 → 31 | 0 → 0 | 两侧均为整份原生 MSA 命中 |
| 只改 query | 528 → 261 | 316 → 49 | 281 → 1.03 | 2,048 条批量行加 5 次单行读取 → 只读取新 query，含校验共 6 次 |
| 只改 homolog 插入 | 512 → 234 | 320 → 44 | 282 → 0.55 | 2,048 条批量行加 2 次单行读取 → 新 homolog 一次、query 校验两次 |

每轮两个改后输入与各自冷路径均通过 59 个数组和两套物理轴对照。
首轮额外保留行数据；候选首轮 MSA 段实测多约 21 ms，整段耗时还受参考结构冷构建波动
影响（其基线/候选中位数 1,067/1,321 ms）。这些是共享节点的一组 CPU 数据，
不代表浅 MSA、实际生产轨迹或 GPU 吞吐。

## 重跑

从当前工作树启动：

```bash
a=/xcf26/zpzeng/.gh_container/envs/_gh_apptainer/bin/apptainer
s=/xcf26/zpzeng/.gh_container/images/Astrolabe_a13_schema_runtime_20261118.sif
deps=/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106
"$a" exec --bind "$PWD:$PWD" \
  --env PYTHONPATH="$deps:$PWD",JAX_PLATFORMS=cpu,CUDA_VISIBLE_DEVICES= \
  "$s" /alphafold3_venv/bin/python \
  verification/evaluator_unification/af3-incremental-preparation.py --rounds 3 --expect-reuse
```

在基线重跑时用 `git archive aa91b35 astrolabe` 解包到另一个目录，把该目录
加到容器 bind 和 `PYTHONPATH`，代替工作树地址，并去掉 `--expect-reuse`。
有效配置取自两树相同的 `config/components/evaluator.yaml`；日志首行记录实际 AF3
安装路径与观察到的缓存能力。原始回执：`/tmp/astrolabe-af3-incremental.fJ2HTdtF/baseline-final.log`、
`/tmp/astrolabe-af3-incremental.fJ2HTdtF/candidate-final.log`。未运行模型、GPU、队列或生产任务；
没有测带模板、配对 MSA、PTM/配体、模型数值或搜索吞吐，无权由本回放推断这些结果。

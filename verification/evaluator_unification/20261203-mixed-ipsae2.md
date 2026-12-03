# #29 混合 IPSAE2 的公开恢复和根导入

将配置中的 DNA、RNA 修饰传入 `FoldingInput`。在 f102 使用已登记的 AF3 权重、原混合输入、seed 17、两个 diffusion 样本、1 recycle、原 Triton 配方。历史串行 Raw `9730c2d49da34459a8ba78fb1510d777` 经公开 CLI 冷恢复成功。隔离根导入需要原始 worker 完成回执，因此沿相同模型设置补了一个隔离请求。Uplift run `821b8cdcd41047a49f17b2e37a5b0460`、attempt `4a5d796525d64ab0aa65b19805526cba` 交付两份样本和一个选中坐标，Structset 读取根目标 `0.8384448739082762`。

同一份隔离 Raw 冷恢复的目标为 `0.8384448739082762`。新 isolated 根只将 `RnaToProteinWide` 的权重由 1 调到 2，保留全部 Loss 原值，目标变为 `0.9002345980789754`。根导入回执记 `inference_count=0`。cutoff、方向、区域和输出量各改一项，四个请求均报告 `frozen AF3 Raw does not cover this mixed IPSAE2 request`。历史冷恢复、隔离冷恢复、重新加权和覆盖拒绝均未产生新增模型请求。两份原生样本先与固定 IPSAE2 0.1.13 逐方向比较，再按样本等权归约。16 个预登记方向中有 3 次带帧零值，发布计划的全部 20 个方向记录中有 4 次。无帧缺项用两份真实样本各 76 个蛋白计分单元做零参考帧控制。两次均返回 `No valid reference frame`。

命令、环境、原始回执和日志在 `/xcf26/zpzeng/.cache/astrolabe-implementation.R1G2gTsB/evidence/close-28-29/29/`。`uplift.command`、`tasks.json`、`catalog.json` 和 `structset-scores.json` 给出原生发布。`historical-resume.command`、`resume.cpu.command`、`weights.final.command` 及四个覆盖负例的 `.cpu.command` 给出公开入口。`source-receipt.path` 指向隔离原始 Raw，`read-mixed-raw.command` 与 `read-mixed-raw.jsonl` 给出样本级冷读，`ipsae2-directions.jsonl` 给出固定版本逐方向结果。手工容器环境的初次冷读出现配置身份不一致。改用原 launcher 环境并关闭 CUDA driver 预初始化后，两份原有 Raw 都完成公开冷恢复。根导入的最终 CPU 命令单独执行。

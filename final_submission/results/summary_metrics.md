# E1200 结果和可追溯记录

固定 seed 42，训练 6,858 张、验证 1,715 张、测试 6,427 张。输入 640，batch 8，FP32，MuSGD，160 轮。完整参数见 [E1200.json](../code/configs/E1200.json)。验证指标采用 VOC 全点插值，严格 IoU > 0.4，包含 No finding 在内的 15 类等权平均。

| 实验 | 模型文件 | 后处理 | 验证 mAP15 | Kaggle Private | 提交编号 |
|---|---|---|---:|---:|---|
| E1200 | [best_soft.pt · e116](../checkpoints/links.md) | RAC σ=0.3，α=0.75，λ=4 | 0.39958 | 0.497 | 60260752 |
| E1200 | 同一文件 | Gaussian σ=0.5 | 0.38675 | 0.485 | 59813367 |

第 116 轮由逐轮 Gaussian 验证分数选出，同分取较晚轮次。固定权重后换用 RAC，验证 mAP15 增加 0.01283，Private 增加 0.012，均为绝对差。第 160 轮的验证 mAP15 分别为 0.36887（Gaussian）和 0.38544（RAC）。RAC 未用于全周期选轮。

## 核验入口

- [SwanLab 训练记录](https://swanlab.cn/@wgyhm/CVPJ/runs/p2964dfaf3c45f1fb2a9b019/chart) 保存原训练曲线。历史同步核验覆盖 160 轮、2,080 个指标点，记录中缺失和错值均为 0。访问权限取决于项目设置。
- [Kaggle 提交记录](https://www.kaggle.com/competitions/amia-public-challenge-2026/submissions) 需有相应参赛权限。Private 成绩来自原回执。
- [下载 logs.zip](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip)（5,878,531 字节） · [校验清单](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/SHA256SUMS.txt)。包内含 160 轮完整训练控制台、5,655 条结构化事件、逐轮验证记录、测试导出、RAC 原始候选和回执。解压后的 `README.md` 说明文件位置。工作流外层日志原本为空，实际训练与导出输出分别保存在 `E1200.console.log` 和 `test-E1200.log`。
- 日志包 SHA-256 为 `4421c3ef831207d0fe00d5dcf9fdd00db0ffa8872f5f87c14c86809ac205bc05`。
- 从已存的原始候选复算，验证 CSV 和测试 CSV 均与提交时的留存文件逐字节一致。该检查不涉及加载原模型。

| RAC 文件 | SHA-256 |
|---|---|
| 验证 | `3801e4a80e700f5a2d39bd76fce4aef566c0eb57d1303d02fc17ec82b6c8020d` |
| 测试 | `856d11478cc6f36a1f2b6a797f873265747204114dfc6feb9805509db0746e41` |

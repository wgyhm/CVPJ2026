# DASF-Net · Final submission

AMIA Public Challenge 2026 胸部 X 光异常检测。单模型 E1200 使用 YOLO26l、ASFF 和 P2，随机初始化训练 160 轮。第 116 轮的 EMA 权重经 RAC-Soft-NMS 后，验证集 mAP15 为 **0.39958**，Kaggle Private 为 **0.497**。

[下载模型权重](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt) · [下载完整日志](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) · [SHA-256 校验清单](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/SHA256SUMS.txt)

附件位于私有仓库的 [GitHub Release](https://github.com/wgyhm/CVPJ2026/releases/tag/dasf-e1200-final)，请登录有读取权限的 GitHub 账号下载。

| 入口 | 内容 |
|---|---|
| [运行指南](code/README.md) | 环境、外部数据、从零训练、加载单个 checkpoint、复算原始候选 |
| [固定配置](code/configs/E1200.json) | 训练参数、划分校验值、模型初始摘要和 RAC 参数 |
| [权重记录](checkpoints/links.md) | 下载地址、原文件位置、版本与 SHA-256 |
| [结果与日志](results/summary_metrics.md) | 评测协议、提交回执、SwanLab 和离线记录范围 |
| [自查清单](check_list.md) | 本次验证范围 |

本目录可独立取出运行。训练代码源自仓库标签 `v1.0-e1200`，保留了原 checkpoint 序列化所用的 Python 模块和类名。RAC 在训练结束后直接处理原始检测分数。数据、模型二进制、逐图预测与运行日志保存在 Git 仓库之外。

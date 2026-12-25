# E1200 模型权重

| 字段 | 内容 |
|---|---|
| 模型 | DASF-Net，seed 42，第 116 轮，EMA |
| 原文件 | `best_soft.pt` |
| 下载 | [DASF-Net-E1200-e116.pt](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt)（54,276,097 字节） |
| SHA-256 | `edad127b04d1662a0b853ca9ec1f19664e5dfaf45232812d1e09bfef300633e4` |
| 关联文件 | [完整日志](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) · [校验清单](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/SHA256SUMS.txt) |

登录具备仓库读取权限的 GitHub 账号即可下载。下载权重、日志包和校验清单至同一目录后，运行 `sha256sum -c SHA256SUMS.txt`。

启智 ILM2 的历史导出路径

```text
/inspire/qb-ilm2/project/advanced-machine-learning-and-applications/public/zhagnchenhe/CVPJ/code/CVPJ2026/models/yolo26/runs/paper16-640-soft-20261213-E1200/weights/best_soft.pt
```

训练完成时脚本将 `best.pt` 复制到 `best_soft.pt` 并核对字节摘要。文件名中的 soft 指原选轮协议，RAC 无独立训练参数。同一权重用于两种后处理。不要将 `last.pt`、`best_raw.pt` 或调试权重当作该文件。

只加载来源可信的模型。用[评测入口](../code/README.md)传入上述摘要，加载前会检查文件内容。自行重训的模型使用该次训练生成的 `best_model.json` 中的 `checkpoint_sha256`。

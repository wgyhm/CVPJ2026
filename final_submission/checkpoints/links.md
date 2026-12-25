# E1200 模型权重

| 字段 | 内容 |
|---|---|
| 模型 | DASF-Net，seed 42，第 116 轮，EMA |
| 原文件 | `best_soft.pt` |
| 建议归档文件名 | `DASF-Net-E1200-e116.pt` |
| SHA-256 | `edad127b04d1662a0b853ca9ec1f19664e5dfaf45232812d1e09bfef300633e4` |
| 获取状态 | 原始导出清单留有下方项目内路径。文件当前可读性与外部下载地址待核实。 |

启智 ILM2 的历史导出路径

```text
/inspire/qb-ilm2/project/advanced-machine-learning-and-applications/public/zhagnchenhe/CVPJ/code/CVPJ2026/models/yolo26/runs/paper16-640-soft-20261213-E1200/weights/best_soft.pt
```

训练完成时脚本将 `best.pt` 复制到 `best_soft.pt` 并核对字节摘要。文件名中的 soft 指原选轮协议，RAC 无独立训练参数。同一权重用于两种后处理。不要将 `last.pt`、`best_raw.pt` 或调试权重当作该文件。

只加载来源可信的模型。用[评测入口](../code/README.md)传入上述摘要，加载前会检查文件内容。自行重训的模型使用该次训练生成的 `best_model.json` 中的 `checkpoint_sha256`。

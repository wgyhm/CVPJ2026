# 方案 3 · RT-DETR-L 胸片病灶检测

首轮 15 epochs 已完成训练与提交；新一轮默认 50 epochs，按固定 val 的比赛 VOC mAP 选择 best。结果与验证状态见 [项目进度](../../docs/progress.md)。下文历史检查记录按当时状态保留。首次迁移请先完成 [Linux GPU 安装](../../docs/setup.md)。

从 COCO 预训练的 `rtdetr-l.pt` 开始，使用 `ultralytics.RTDETR`，根据 AMIA 标注重建 14 类异常检测头。空标签胸片也参与训练。这个基线回答的问题是，在相同训练样本、分辨率和预算下，用对象查询检测病灶会怎样改变逐病种的召回和误报。[2026 参赛者 Jaro Drongowski 的 RT-DETR V3](https://www.kaggle.com/code/jarodrongowski/amia-public-challenge-2026-rt-detr) · [Ultralytics RT-DETR](https://docs.ultralytics.com/models/rtdetr/)

## 公开方案与本项目设置

| 项目 | Drongowski 的公开 V3 | 本项目首轮对照 |
| --- | --- | --- |
| 输入与初始化 | RT-DETR-L，COCO 权重，640×640 | 同样的初始化和尺寸，保留原始多医生异常框，同图同类完全相同的框计一次 |
| 划分 | 按图随机划分 85% / 15%，seed 42 | 共用项目 seed 42 的多标签划分，6,858 张训练、1,715 张验证，相同像素的训练来源图归入同组 |
| 训练 | 上限 300 轮，patience 15，两张 T4。代码设 `BATCH=8`，训练调用传 `BATCH*2`，总 batch 为 16 | 正式对照固定 15 轮、batch 16，显式设 `--patience 0` 关闭早停。三条路线共用训练轮数和输入尺寸，另记实测耗时及显存 |
| 导出与比较 | `conf=0.05`，作者 V3 的公开页面记录私榜 0.41900 | 首轮统一 `conf=0.017`，用固定验证集计算 VOC 2010 AP，匹配条件为 `IoU > 0.4`。单列 0–13 类 mAP、AP14 和正常片误报率 |

训练器按数据配置建立 14 类的 `RTDETRDetectionModel`，并载入形状匹配的 COCO 参数。编码器融合多尺度特征，6 层解码器更新 300 个 256 维的对象查询。每个查询输出一个框和各类别分数，训练时与标注框做一对一匹配。Ultralytics 8.3.228 推理时取各查询分数最高的类别，按 `conf` 筛选。作者传入的 `iou=0.40` 在此版本的 RT-DETR 预测器里不参与结果筛选。[原始论文](https://arxiv.org/abs/2304.08069) · [训练器源码](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/models/rtdetr/train.py) · [推理源码](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/models/rtdetr/predict.py)

## 运行

从 CVPJ 根目录执行。`check` 可只读检查现有标注，加 `--forward` 会加载通用初始化，在真实胸片上执行一次 14 类 CPU 前向，优化步数为零。

```bash
RTDETR_PY=.venv-baseline/bin/python
RTDETR_TASK=models/rtdetr_l/run.py
"$RTDETR_PY" -B "$RTDETR_TASK" check
"$RTDETR_PY" -B "$RTDETR_TASK" check --forward
```

本路线的 `prepare` 已根据正式 seed 42 划分生成 6,858 份训练标签和 1,715 份验证标签，并核对了对应 PNG。训练标签和清单位于 `models/rtdetr_l/prepared/`，训练输出在 `models/rtdetr_l/runs/`。下例为首次训练的路径，重复运行时采用训练程序打印的实际 checkpoint 路径。数据准备记录（本地产物：`logs/prepare.log`）

```bash
"$RTDETR_PY" -B "$RTDETR_TASK" prepare
"$RTDETR_PY" -B "$RTDETR_TASK" train --imgsz 640 --epochs 50 --batch 16 --patience 0
RTDETR_WEIGHTS=models/rtdetr_l/runs/train_640_e50/weights/best.pt
"$RTDETR_PY" -B "$RTDETR_TASK" val --weights "$RTDETR_WEIGHTS" --conf 0.017
"$RTDETR_PY" -B "$RTDETR_TASK" predict --weights "$RTDETR_WEIGHTS" --conf 0.017
```

`val` 导出验证 CSV 并计算项目指标，`score` 可单独对同一划分的两列 CSV 评分。导出的框由 PNG 归一化坐标还原至原片 `W=dim1, H=dim0`。零个有效框时输出 `14 1.0 0 0 1 1`。测试按提交模板中的 6,427 个图像 ID 排序。[2026 比赛数据](https://www.kaggle.com/competitions/amia-public-challenge-2026/data) · [比赛评测说明](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview) · [项目评分实现](../../scripts/amia_voc.py)

## 验证记录

通用权重保存在 `models/rtdetr_l/weights/rtdetr-l.pt`，与官方公布的 66,511,432 字节一致，归档完整性检查通过。本次下载文件的 SHA-256 为 `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f`。[Ultralytics v8.3.0 官方权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt)

首次重建可使用项目共用的 Python 环境，再下载并核对这份初始化权重。[环境安装步骤](../../docs/baseline.md)

```bash
mkdir -p models/rtdetr_l/weights
curl -fL --retry 2 -o models/rtdetr_l/weights/rtdetr-l.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt
echo '6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f  models/rtdetr_l/weights/rtdetr-l.pt' | sha256sum -c -
```

`check --forward` 已通过 8,573 张训练来源图、6,427 个测试 ID 和 30,400 个异常框的坐标往返检查。使用 PyTorch 2.7.1+cpu 和 Ultralytics 8.3.228 在一张真实的 1024×1024 异常片上验证了 640 输入、80 类 COCO 权重到 14 类检测头的加载，以及原片坐标的比赛格式导出。观察到的解码输出形状为 `[1, 300, 18]`，即每个查询给出 4 个框参数和 14 个类别分数。该前向检查的优化步数为 0。独立入口检查日志（本地产物：`logs/check-forward.log`） · 解码器前向记录（本地产物：`runs/check/decoder.json`）

2026-12-03 已在物理 GPU 3 使用项目内 CUDA 12.6 运行库启动正式训练，worker 看到的卡号为 `cuda:0`。每轮 429 批，第 1 批 GIoU、分类、L1 损失分别为 2.15241、12.51841、1.13735。第 5 批已执行 5 次优化器更新，记录的学习率为 `1.72805e-6`。验证集 AP 需要使用训练后的 checkpoint 另行评测。启动命令及 CUDA 环境（本地产物：`logs/launch-20261203a.json`） · 训练实际参数（本地产物：`runs/train_640/args.yaml`） · 原始训练指标（本地产物：`logs/metrics-20261203a.jsonl`）

## 后续只改一个变量

1. **训练标签融合。** 一对一匹配会给同一病灶的多个医生框分配多个查询。保留固定验证真值，仅在训练集中按图、按病种融合不同医生的重叠框。可从等权 WBF、IoU 0.4 开始，保留单医生孤立框。对照原始标签的同病灶重复预测数、异常 14 类 mAP 和逐病种召回。[原赛亚军的多医生框处理](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview)
2. **分辨率。** 若主要漏掉结节或肿块中的小框，把 640 改为 1024，保持数据、优化器步数和评测口径一致，记录小框召回、显存和单图推理时间。小框阈值可用训练集原片归一化框面积的下四分位固定下来。
3. **解码器深度。** 取得一个训练好的 checkpoint 后，可从不同解码层读出预测，检查每减少一层带来的延迟和异常类 AP 变化。宽输入和标签融合各自单独实验。[官方模型说明](https://docs.ultralytics.com/models/rtdetr/)

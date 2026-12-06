# 方案 1 · YOLOv8s

首轮 15 epochs 已完成训练与提交；新一轮默认 50 epochs，按固定 val 的比赛 VOC mAP 选择 best。结果与验证状态见 [项目进度](../../docs/progress.md)。下文历史检查记录按当时状态保留。首次迁移请先完成 [Linux GPU 安装](../../docs/setup.md)。

从 Juan Vargas 的 AMIA 2026 单模型 notebook 起步。初始化读取 `models/yolov8s.pt`，由项目安装脚本下载并核对摘要；原服务器任务目录内另有指向同一份 COCO 权重的链接，该链接不随源码迁移。将检测头改为 14 个异常类，将 1024×1024 灰度 PNG 复制为三通道并缩放到 640×640。检测头在 P3、P4、P5 特征图上分别预测类别和框，步长为 8、16、32 像素。[2026 参赛 notebook](https://www.kaggle.com/code/juanvargs/amia-public-challenge-2026-yolov8s-v1) · [YOLOv8 模型结构](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/models/v8/yolov8.yaml)

## 从哪里开始

在 CVPJ 根目录运行以下命令。`check` 可在划分就绪前核对官方 CSV 和坐标，`--forward` 还会用一张已解压的阳性图做 CPU 前向。

```bash
.venv-baseline/bin/python models/yolov8s/run.py check --forward
```

完整 PNG 和 `seed42` 划分就绪后，按以下顺序准备标签并训练。项目按图像多标签分层，Juan 的 notebook 按正常与异常分层。`prepare` 在 `models/yolov8s/prepared/` 下生成本路线的标签与清单。训练默认 50 轮，batch 16，patience 0，FP32，`close_mosaic=0`。每轮使用与测试导出相同的处理，在 val 上计算 15 类 VOC mAP（严格 IoU > 0.4），据此保存 `best.pt`。[项目固定划分](../../docs/baseline.md)

```bash
.venv-baseline/bin/python models/yolov8s/run.py prepare
.venv-baseline/bin/python models/yolov8s/run.py train
```

首次 50 轮训练的 checkpoint 位于 `models/yolov8s/runs/train_640_e50/weights/best.pt`。重复训练时，将 `RUN_DIR` 改为训练命令实际打印的 checkpoint 所属运行目录。`val` 生成并评分验证 CSV，`score` 可独立复算，`predict` 按测试模板导出提交文件。

```bash
RUN_DIR=models/yolov8s/runs/train_640_e50
WEIGHTS="$RUN_DIR/weights/best.pt"
.venv-baseline/bin/python models/yolov8s/run.py val --weights "$WEIGHTS" --output "$RUN_DIR/val_predictions.csv"
.venv-baseline/bin/python models/yolov8s/run.py score "$RUN_DIR/val_predictions.csv"
.venv-baseline/bin/python models/yolov8s/run.py predict --weights "$WEIGHTS" --output "$RUN_DIR/submission.csv"
```

已有流程可继续用 `scripts/amia_baseline.py`，它沿用 `runs/amia/yolov8s_640/` 的首次训练输出路径。[原 baseline 入口](../../scripts/amia_baseline.py)

## 标签、坐标和评分

- 训练保留医生标注的异常框，去掉图内同类且坐标完全相同的重复框。类别 14 的正常片使用空标签。原始标注以 `dim1` 为宽、`dim0` 为高，转换为 YOLO 归一化 `cx cy w h`，导出时按每张原片尺寸还原为 `x_min y_min x_max y_max`。[标签和坐标实现](../../scripts/amia_data.py)
- 默认推理置信度阈值 0.017，NMS IoU 0.40，每图最多 300 框。没有有效异常框时输出 `14 1.0 0 0 1 1`。本地按 VOC 2010 全点插值计算 AP，预测需与同类真值的 IoU 严格大于 0.4。对照时同时看 0–14 类 mAP、0–13 异常类 mAP、逐类 AP 和正常片误报率。[本地评分器](../../scripts/amia_voc.py) · [AMIA 比赛页](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview)

## 下一组单变量对照

1. 固定 640 输入和验证真值，只改训练标签。3,398 张异常片中，3,284 张有至少一对跨医生、同病种且 IoU 大于 0.4 的框。可按图和病种尝试等权加权框融合（WBF），起始 IoU 取 0.4，保留孤立框。比较异常类 mAP 和重复框。[本地标注统计](../../docs/baseline.md) · [原赛亚军复盘](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview)
2. 回到原始训练标签，只把输入从 640 提到 1024。2,324 个结节或肿块标注框中，854 个在 640 输入下短边小于 16 像素。两次使用同一批验证图和同一小框定义，比较这类病灶的召回、正常片误报率和显存。如果仍有集中漏检，可单独测试步长 4 的 P2 检测层。[本地标注统计和小框定义](../../docs/baseline.md)

## 已有验证

本目录的 `check --forward` 已在 CPU 上通过。Ultralytics 8.3.228 加载了项目原有的 YOLOv8s 权重，将 `Detect` 头切换为 14 类，对一张 1024×1024 阳性胸片完成单图前向。同期检查覆盖 8,573 张标注图和 6,427 张测试图的 ID，以及 30,400 个训练框的坐标往返。本路线前向日志（本地产物：`logs/check-forward.log`）

原 baseline 的批次检查还覆盖了同时含正常片和异常片的 `[2, 3, 640, 640]` 输入。框回归、分类和 DFL 损失均为有限值。两项检查的优化器更新次数均为 0。训练后的验证 mAP、小框召回和任务验收成绩待实测。批次和损失记录（本地产物：`../../logs/baseline/smoke-check.json`）

## 2026-12-03 正式训练

本次使用固定划分的 6,858 张训练图和 1,715 张验证图，在 GPU 0 上以 640 输入、batch 16、seed 42、FP32 训练，显式设置 15 轮和 `patience=0`。08:07:49 UTC 完成首次优化器更新，第一批的框回归、分类和 DFL 损失分别为 3.41543、10.05708 和 2.79084。每轮 429 批，本次结果随训练写入 `runs/train_640/`。本次参数（本地产物：`runs/train_640/args.yaml`） · 正式训练指标（本地产物：`logs/metrics-20261203a.jsonl`） · 训练日志（本地产物：`logs/train-20261203a.log`）

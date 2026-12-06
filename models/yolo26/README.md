# 方案 2 · AMIA 2026 胸片检测 YOLO26s

首轮 15 epochs 已完成训练与提交；新一轮默认 50 epochs，按固定 val 的比赛 VOC mAP 选择 best。结果与验证状态见 [项目进度](../../docs/progress.md)。下文历史检查记录按当时状态保留。首次迁移请先完成 [Linux GPU 安装](../../docs/setup.md)。

用同一批胸片比较 YOLO26 和方案 1 的 YOLOv8s。两者都选 small，输入 640×640，固定 seed 42；首轮 15 轮，新一轮 50 轮。用户所称的 YOLOv26 在 Ultralytics 中写作 **YOLO26**，本方案从 COCO 检测权重 `yolo26s.pt` 初始化，训练 AMIA 的 0–13 类。正常片用空标签训练，提交时没有保留框的图写入类别 14。[官方模型配置](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/cfg/models/26/yolo26.yaml) · [AMIA 比赛](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview)

2026 参赛者 `stpeteishii` 的公开 notebook 用 `yolo26m.pt`、480 像素、200 轮训练，预测设 `conf=0.1`。源代码中训练和验证都指向同一训练目录。本项目按图像 ID 留出验证集，并与方案 1 对齐分辨率、训练预算和初始筛选阈值 `conf=0.017`。导出时用 `img_size.csv` 的原片宽高将 PNG 上的预测框还原到比赛坐标。[作者 notebook](https://www.kaggle.com/code/stpeteishii/amia-yolo26-train-and-predict) · [项目比较口径](../../docs/baseline.md)

## 从项目根目录运行

`check --forward` 加载本目录的 COCO 权重，换成 14 类检测头，在真实胸片上做一次 CPU 推理。训练、验证、测试预测分别使用 `train`、`val`、`predict`。`prepare` 读取项目的固定划分，写出 `models/yolo26/prepared/`。重复训练时使用命令打印的实际权重路径。

```bash
PY=.venv-baseline/bin/python
ROUTE=models/yolo26
"$PY" -B "$ROUTE/run.py" check --forward
"$PY" -B "$ROUTE/run.py" prepare
"$PY" -B "$ROUTE/run.py" train
RUN_DIR="$ROUTE/runs/train_640_e50"
CKPT="$RUN_DIR/weights/best.pt"
"$PY" -B "$ROUTE/run.py" val --weights "$CKPT"
"$PY" -B "$ROUTE/run.py" predict --weights "$CKPT"
"$PY" -B "$ROUTE/run.py" score "$RUN_DIR/val_predictions.csv"
```

首次重建时，先按项目依赖说明建立 `.venv-baseline`。YOLO26 入口从本目录的 `.runtime/` 加载固定版本，复用该环境的 PyTorch。权重为 20,422,725 字节，本地 SHA-256 已与发行记录核对。[项目依赖说明](../../docs/baseline.md) · [Ultralytics v8.4.0 发行说明](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.0) · [权重发行记录](https://api.github.com/repos/ultralytics/assets/releases/assets/340096060)

```bash
mkdir -p .cache/tmp .cache/pip models/yolo26/weights
TMPDIR="$PWD/.cache/tmp" PIP_CACHE_DIR="$PWD/.cache/pip" .venv-baseline/bin/python -m pip install --no-deps --no-compile --target models/yolo26/.runtime ultralytics==8.4.0
curl -fL --retry 2 -o models/yolo26/weights/yolo26s.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt
echo '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b  models/yolo26/weights/yolo26s.pt' | sha256sum -c -
```

## 表征和下一组对照

灰度 PNG 复制成三通道，经主干和颈部得到步长为 8、16、32 的 P3/P4/P5 特征。检测头在每个尺度回归四个边距，`reg_max=1`。固定的 v8.4.0 在训练时有一对多和一对一分支。推理时从一对一分支按分数取候选框，再按置信度和每图上限筛选，跳过常规 NMS。改变 NMS IoU 无法改变这条推理路径的去重行为，比赛评分仍按 `IoU > 0.4` 匹配。[检测头源码](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/nn/modules/head.py) · [后处理源码](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/utils/nms.py) · [项目评分实现](../../scripts/amia_voc.py)

- **小病灶漏检较多**时，先只将训练与推理分辨率一起从 640 提到 1024，保留三个特征层。按固定原片面积分组比较小框召回，同时记录显存和每图耗时。若有收益，再单测 640 输入增加步长 4 的 P2 检测层，判断更细的空间表征能否带来同样的召回改善。
- **同类病灶附近反复出框**时，只在训练集融合同一图、同一类、不同医生的重叠框。验证真值和输入分辨率固定，比较异常 14 类 mAP 与同病灶的重复预测数。这个对照来自原赛亚军的多医生标注处理。[原赛亚军复盘](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview)

已运行 `--help` 和 `check --forward`。在 Ultralytics 8.4.0 下，14 类 `DetectionModel/Detect` 对一张 1024×1024 的异常胸片完成了 CPU 前向，优化器执行 0 步。该检查也通过了 30,400 个不同异常标注框的原片坐标往返校验。AMIA 训练、固定验证集 mAP 与推理测速待完成。CPU 前向日志（本地产物：`logs/check-forward.log`）

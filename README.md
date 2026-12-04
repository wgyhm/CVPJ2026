# CVPJ2026 · 胸部 X 光异常检测

AMIA Public Challenge 2026 三个单模型基线：**YOLOv8s、YOLO26s、RT-DETR-L**。检测 14 类胸部异常；正常片按比赛格式导出类别 14。

三个模型共用原始坐标转换、seed 42 固定划分和 VOC 2010 评分器。正式对照设置为 640 输入、batch 16、FP32、15 轮、`patience=0`。本地比赛口径使用严格的 `IoU > 0.4`，与框架 mAP50 / mAP50–95 分开记录。

- [任务背景与要求](docs/task.md)
- [Linux + NVIDIA 安装、数据准备与完整运行](docs/setup.md)
- [三个方案与评测细节](docs/baseline.md)
- [进度及历史成绩](docs/progress.md)
- [GitHub 身份配置与协作](docs/collaboration.md)
- [智能体工作边界](AGENTS.md)

## 快速开始

目标环境为 Linux、Python 3.12、NVIDIA GPU。先确认目标服务器驱动能够运行 PyTorch CUDA 12.6 构建。

```bash
git clone https://github.com/wgyhm/CVPJ2026.git
cd CVPJ2026
bash scripts/setup_linux.sh
```

配置各平台自己的 Kaggle 凭据、下载官方数据，再重建清单与固定划分。完整步骤见 [安装说明](docs/setup.md)。这些步骤会下载文件并校验全部影像，安装脚本本身不下载比赛数据、不启动训练。

数据准备好后，以 YOLOv8s 为例：

```bash
PY=.venv-baseline/bin/python
"$PY" -B models/yolov8s/run.py check --forward
"$PY" -B models/yolov8s/run.py prepare
"$PY" -B models/yolov8s/run.py train --device 0 --imgsz 640 --batch 16 --epochs 15 --patience 0
```

训练结束后，以终端打印的实际 best checkpoint 为准。首次默认路径如下：

```bash
WEIGHTS=models/yolov8s/runs/train_640/weights/best.pt
"$PY" -B models/yolov8s/run.py val --weights "$WEIGHTS" --device 0 --batch 16
"$PY" -B models/yolov8s/run.py predict --weights "$WEIGHTS" --device 0 --batch 16
```

`predict` 生成本地 CSV；向比赛平台提交为独立操作。

| 模型 | 入口 | Ultralytics |
|---|---|---|
| YOLOv8s | [models/yolov8s/run.py](models/yolov8s/run.py) | 8.3.228 |
| YOLO26s | [models/yolo26/run.py](models/yolo26/run.py) | 8.4.0，项目内独立 overlay |
| RT-DETR-L | [models/rtdetr_l/run.py](models/rtdetr_l/run.py) | 8.3.228 |

## 仓库内容

```text
models/          三个模型的入口与说明
scripts/         公共训练、数据重建、评测及可选日志同步代码
tests/           标准库回归测试
configs/         数据、固定划分、初始化权重的可复现摘要
docs/            项目背景、安装、进度与协作说明
AGENTS.md        项目工作边界
```

GitHub 保存代码与文档。`data/`、权重、`prepared/`、`runs/`、`logs/`、虚拟环境、缓存和认证文件均被忽略。当前训练完成的 `best.pt` / `last.pt` 不随仓库迁移；使用历史训练成果推理需要另行取得对应权重。

`start.sh` 启动原服务器的 Codex，会调用本机兄弟目录中的入口；模型训练直接使用上述 Python 命令。参见 [本机启动说明](docs/launch.md)。

## 最小验证

以下检查不需要比赛数据、PyTorch 或 GPU：

```bash
python3 -B -m unittest discover -s tests -v
python3 -B models/yolov8s/run.py --help
python3 -B models/yolo26/run.py --help
python3 -B models/rtdetr_l/run.py --help
```

全量数据校验、固定划分摘要比对和真实模型前向的条件见 [安装说明](docs/setup.md)。本仓库不重新分发比赛数据；数据访问和使用以 [AMIA 比赛页面](https://www.kaggle.com/competitions/amia-public-challenge-2026) 的要求为准。

# CVPJ2026 · 胸部 X 光异常检测

## [Final submission · DASF-Net + RAC-Soft-NMS](final_submission/README.md)

最终提交采用 E1200 第 116 轮的 EMA 权重。验证集 mAP15 为 **0.39958**，Kaggle Private 为 **0.497**。在 [final_submission/code](final_submission/code/README.md) 下运行训练、评测和预测入口。另见[权重记录](final_submission/checkpoints/links.md)和[结果与日志](final_submission/results/summary_metrics.md)。

[下载模型权重](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt) · [下载完整日志](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) · [SHA-256 校验清单](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/SHA256SUMS.txt)

## 历史基线与实验代码

[原始 E1200 批次](docs/E1200.md)记录了 Gaussian Soft-NMS 选轮和导出流程。最终提交在同一权重的原始候选上使用 RAC。

AMIA Public Challenge 2026 三个单模型基线：**YOLOv8s、YOLO26s、RT-DETR-L**。检测 14 类胸部异常；正常片按比赛格式导出类别 14。

三个模型共用原始坐标转换、seed 42 固定划分和 VOC 2010 评分器。15 和 50 epochs 的历史训练已完成；从头训练默认 640 输入、batch 16、FP32、50 epochs、`patience=0`。每轮用固定 val 的 15 类 VOC 2010 mAP（严格 `IoU > 0.4`）选 `best.pt`，同步记录框架 mAP50 / mAP50–95。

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
"$PY" -B models/yolov8s/run.py train --device 0 --imgsz 640 --batch 16 --epochs 50 --patience 0
```

训练结束后，以终端打印的实际 best checkpoint 为准。首次默认路径如下：

```bash
WEIGHTS=models/yolov8s/runs/train_640_e50/weights/best.pt
"$PY" -B models/yolov8s/run.py val --weights "$WEIGHTS" --device 0 --batch 16
"$PY" -B models/yolov8s/run.py predict --weights "$WEIGHTS" --device 0 --batch 16
```

`predict` 生成本地 CSV；向比赛平台提交为独立操作。

| 模型 | 入口 | Ultralytics |
|---|---|---|
| YOLOv8s | [models/yolov8s/run.py](models/yolov8s/run.py) | 8.3.228 |
| YOLO26s | [models/yolo26/run.py](models/yolo26/run.py) | 8.4.0，项目内独立 overlay |
| RT-DETR-L | [models/rtdetr_l/run.py](models/rtdetr_l/run.py) | 8.3.228 |

## Kaggle 与 SwanLab 配置

以下从仓库根目录执行；只保存配置方法，真实 token / API key 不进入 Git。

| 配置 | 本地位置或参数 | 用途 |
|---|---|---|
| Kaggle API token | `.kaggle/access_token`，文件只含 token | 下载比赛数据 |
| Kaggle 旧版凭据 | `.kaggle/kaggle.json`，保留下载的 JSON 原格式 | 旧版 username/key 认证，作为替代方式 |
| SwanLab API key | `swanlab_api_key.md`，文件只含 key，不加 Markdown 标题或代码围栏 | 可选训练曲线上传 |
| SwanLab 空间和项目 | `--workspace <你的空间> --project <你的项目>` | 上传器默认 `wgyhm/CVPJ`，可显式覆盖 |
| GPU 与运行参数 | `--device 0 --imgsz 640 --batch 16 --epochs 50` | 按目标机器选择 GPU；完整参数见模型入口 `--help` |

先在 Kaggle 账号设置生成 API token，并加入比赛、接受规则。可在自己的 Bash 终端隐藏输入并保存到项目内（重新执行会替换该 token 文件）：

```bash
mkdir -p .kaggle
chmod 700 .kaggle
( umask 077
  read -rsp 'Kaggle API token: ' cvpj_kaggle_token; printf '\n'
  printf '%s\n' "$cvpj_kaggle_token" > .kaggle/access_token
)
chmod 600 .kaggle/access_token
./scripts/kaggle.sh competitions files amia-public-challenge-2026
```

也可使用 `./scripts/kaggle.sh auth login` 浏览器登录，或设置 `KAGGLE_API_TOKEN` 环境变量。项目包装器将 Kaggle 配置留在 `.kaggle/`。无需同时配置多种认证方式；使用旧版 JSON 时将文件权限设为 600。

SwanLab 为可选项；本地训练、验证与推理无需配置它。启用上传时先安装独立环境并保存 key（重新执行会替换该 key 文件）：

```bash
mkdir -p .cache/tmp .cache/pip
python3 -m venv --copies .venv-swanlab
TMPDIR="$PWD/.cache/tmp" PIP_CACHE_DIR="$PWD/.cache/pip" \
  .venv-swanlab/bin/python -m pip install swanlab==0.10.6
( umask 077
  read -rsp 'SwanLab API key: ' cvpj_swanlab_key; printf '\n'
  printf '%s\n' "$cvpj_swanlab_key" > swanlab_api_key.md
)
chmod 600 swanlab_api_key.md
```

上传器优先读取 `SWANLAB_API_KEY` 环境变量，否则读取上述文件；也支持 `--key-file` 指定项目内文件。训练时加 `--metrics-log` 记录指标，再单独运行上传器；完整启动命令见 [训练与日志同步](docs/setup.md#4-训练验证和导出)。`.env` 不会被入口自动加载。

## 仓库内容

```text
models/          三个模型的入口与说明
scripts/         公共训练、数据重建、评测及可选日志同步代码
tests/           标准库回归测试
configs/         数据、固定划分、初始化权重的可复现摘要
docs/            项目背景、安装、进度与协作说明
AGENTS.md        项目工作边界
```

GitHub 保存代码与文档。`data/`、权重、`prepared/`、`runs/`、`logs/`、虚拟环境、缓存和认证文件均被忽略。训练生成的 `best.pt` / `last.pt` / `resume.pt` 不随仓库迁移；使用历史训练成果推理需要另行取得对应权重。

可选的 `start.sh` 用于已有共享启动器的服务器，会调用同级 `codex/start.sh`；模型训练直接使用上述 Python 命令。参见 [本机启动说明](docs/launch.md)。

多卡代码与恢复入口见 [DDP 说明](docs/ddp.md)。三模型真实数据多卡闭环尚未全部验证，默认使用单卡入口。教程、临时文件和本机八卡历史方案不随本次源码提交。

## 最小验证

以下检查不需要比赛数据、PyTorch 或 GPU：

```bash
python3 -B -m unittest discover -s tests -v
python3 -B models/yolov8s/run.py --help
python3 -B models/yolo26/run.py --help
python3 -B models/rtdetr_l/run.py --help
```

全量数据校验、固定划分摘要比对和真实模型前向的条件见 [安装说明](docs/setup.md)。本仓库不重新分发比赛数据；数据访问和使用以 [AMIA 比赛页面](https://www.kaggle.com/competitions/amia-public-challenge-2026) 的要求为准。

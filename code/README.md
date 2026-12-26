# 复现 E1200

从仓库根目录执行 `cd code`，以下命令均在该目录下运行。单卡正式训练和独立推理共用同一份 [E1200 配置](configs/E1200.json)。默认不联网提交预测，不调用 SwanLab。

## 1. 安装

目标为 Linux、Python 3.12 和 NVIDIA GPU。下列环境直接安装 Ultralytics 8.4.0。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

仅在 CPU 上调试时，把 PyTorch 安装源改成 `https://download.pytorch.org/whl/cpu`。训练不使用任何外部预训练模型。

## 2. 准备数据

从 [AMIA Public Challenge 2026](https://www.kaggle.com/competitions/amia-public-challenge-2026/data) 取得官方文件，按原层级解压。数据版本按配置中三份元数据和三个划分文件的 SHA-256 标识。保留原始 CSV 字节及 PNG，不要重编码。将 AMIA_DATA 设为以下目录的绝对路径。

```text
$AMIA_DATA/
├── train.csv
├── img_size.csv
├── sample_submission.csv
├── train/train/<image_id>.png
└── test/test/<image_id>.png
```

```bash
export AMIA_DATA=/absolute/path/to/amia-public-challenge-2026
python scripts/prepare.py
```

首次运行按解码像素分组，重建 seed 42 多标签分层划分。训练 6,858 张，验证 1,715 张，测试 6,427 张。缓存写在本目录的 `.cache/` 和 `experiments/`。评测和推理也会自动执行准备步骤。首次运行需要训练 PNG，RAC 使用训练标注计算跨医生重叠分布，测试标签不参与。测试推理另外需要测试 PNG。

## 3. 复现最终提交

从 GitHub Release 下载[第 116 轮模型](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/DASF-Net-E1200-e116.pt)，并核对[权重记录](../checkpoints/links.md)。可放在任意可读目录中，校验失败会在加载前退出。验证和预测可以单独运行，不需要训练目录、历史日志或其他模型。

```bash
CKPT=/absolute/path/to/DASF-Net-E1200-e116.pt
SHA=edad127b04d1662a0b853ca9ec1f19664e5dfaf45232812d1e09bfef300633e4
./run_eval.sh --weights "$CKPT" --sha256 "$SHA" --device 0
./run_predict.sh --weights "$CKPT" --sha256 "$SHA" --device 0
```

验证指标见 `outputs/E1200/val/report.json`，测试提交文件为 `outputs/E1200/test/rac.csv`。两条命令都保留 `candidates.raw.csv`。重复执行时加 `--name second_run` 选择新目录。CPU 推理传入 `--device cpu`。不同硬件和数值库可能导致候选分数有差异。

推理以 640 输入、batch 8、FP32、无 TTA、置信度 > 0.017、Top-300 生成原始候选。在原图坐标下按同图同类计算 Gaussian Soft-NMS（σ=0.3），随后结合空间支持和跨医生先验（α=0.75，λ=4）重新评分。保留候选及其行内顺序，No finding 原样输出。指标与回执见[结果表](../results/summary_metrics.md)。

## 4. 从头训练

```bash
./run_train.sh --device 0
```

[训练入口](scripts/paper16_train.py) 从 [YOLO26l YAML](configs/architectures/yolo26l.yaml) 创建模型，在 [P2 检测层](scripts/paper16_models.py) 和 [ASFF](scripts/final8_models.py) 构建后验证初始参数摘要。训练采用 MuSGD，前 100 轮基础学习率 0.005，后 60 轮余弦降至 0.0001。每轮按 Gaussian σ=0.5 验证 mAP15 选模，同分取较晚轮。最终提交的 [RAC](scripts/rac.py) 从原始候选独立计算，避免重复降分。

训练目录为 `models/yolo26/runs/dasf-final-E1200/`。训练结束后核对 `COMPLETE`、`completion.json`、`costs.jsonl` 和 `best_model.json` 中的重载验证，使用 `weights/best_soft.pt` 推理。重训的文件摘要与最佳轮次可能变化，应采用本次记录中的摘要。结构化日志写入 `models/yolo26/logs/dasf-final/`，控制台输出由启动脚本另存。重复训练使用新的工作副本，避免覆盖已有结果。

## 5. 本地检查

```bash
python -m unittest discover -s tests -v
python scripts/check_model.py
./run_train.sh --device cpu --probe --probe-epochs 1 --tag cpu1
```

第一条默认执行协议测试。第二条用两个带标注的样本检查增强、初值、128 输入下的梯度与更新、临时权重重载，以及 640 输入下的推理。第三条按 160 轮调度运行一轮，训练和验证各用 64 张图，调试权重仅用于检查流程。正式版和调试版分别初始化。

解压 [logs.zip](https://github.com/wgyhm/CVPJ2026/releases/download/dasf-e1200-final/logs.zip) 后，把 E1200_RAW 设为含 `val.raw.csv` 和 `test.raw.csv` 的目录。以下命令会核对两份完整 RAC 文件的 SHA-256 和验证分数，无需加载模型。输入须为未降分的原始候选。

```bash
export E1200_RAW=/absolute/path/to/raw/E1200
python -m unittest discover -s tests -v
./run_eval.sh --raw "$E1200_RAW/val.raw.csv" --name replay
./run_predict.sh --raw "$E1200_RAW/test.raw.csv" --name replay
```

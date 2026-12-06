# Linux + NVIDIA GPU 运行说明

目标环境保持 Linux、Python 3.12 和 NVIDIA GPU。训练使用 PyTorch 2.7.1 / torchvision 0.22.1 的 CUDA 12.6 构建。驱动由目标平台提供；仓库脚本只安装项目内依赖，不安装或修改系统驱动。

## 1. 安装环境和初始化权重

从仓库根目录运行：

```bash
python3 --version
nvidia-smi
bash scripts/setup_linux.sh
```

脚本在 `.venv-baseline/` 安装训练环境，在 `.venv/` 安装 Kaggle 与图像校验依赖，缓存写入 `.cache/`。YOLOv8s / RT-DETR-L 固定 Ultralytics 8.3.228；YOLO26 在 `models/yolo26/.runtime/` 独立安装 8.4.0，加载逻辑位于 `scripts/amia_model_task.py`。三个 COCO 权重从官方发行地址下载，并与 `configs/reproducibility.json` 中的 SHA-256 比对。

已有不同摘要的权重不会被覆盖。不要将一次正式训练所得 checkpoint 放到通用初始化权重的位置。

安装脚本会修改当前项目的两个虚拟环境。原服务器已有可用环境时，无须为了保存代码重跑安装。历史正式训练通过项目内 `PYTHONPATH=.cache/amia-gpu-runtime` 加载 CUDA 库；新平台由安装脚本直接安装 CUDA wheel，不依赖这个历史路径。

只核对已有初始化权重：

```bash
python3 -B scripts/fetch_weights.py --check
```

PyTorch 安装来源：[历史版本官方命令](https://pytorch.org/get-started/previous-versions/)。本仓库验证状态以 [进度记录](progress.md) 为准；提供安装命令不等同于已在另一台服务器执行验证。

## 2. 配置 Kaggle 并下载官方数据

在自己的 Kaggle 账号加入 [AMIA Public Challenge 2026](https://www.kaggle.com/competitions/amia-public-challenge-2026)，接受适用规则。账号凭据只配置在当前机器的项目内；不从 GitHub 获取或共享其他人的凭据。

```bash
./scripts/kaggle.sh auth login
./scripts/kaggle.sh competitions download amia-public-challenge-2026 -p data/raw/amia-public-challenge-2026
```

CLI 会使用浏览器认证流程；无图形界面的服务器按终端提示在浏览器操作。若该账号使用 Kaggle API token，将账号所提供的凭据放在项目 `.kaggle/`，并限制为当前用户可读。`scripts/kaggle_entrypoint.py` 将 SDK 的 Kaggle 配置路径限制在该目录。

归档期望位置为 `data/raw/amia-public-challenge-2026/amia-public-challenge-2026.zip`。建议数据准备预留 30 GB，覆盖原 ZIP、约 6.59 GB 解压文件和临时空间；权重、环境与后续训练另需空间。

## 3. 从首次克隆重建清单与固定划分

```bash
.venv/bin/python -B scripts/bootstrap_amia.py
.venv/bin/python -B scripts/validate_amia_archive.py
.venv/bin/python -B scripts/split_amia.py
.venv/bin/python -B scripts/bootstrap_amia.py --verify-splits
```

第一步核对本项目已验证归档的 SHA-256，从 ZIP 中提取四个 CSV，初始化旧校验器所需的清单与状态文件。兼容文件 `amia-official-files.json` 的新建版本来源于已核对摘要的本地 ZIP；不是新获取的独立远端清单。已有元数据和完成状态会保留；不同内容的原始 CSV 不会被覆盖。

归档摘要来自本项目对下载文件的实际计算，不冒充官方公布的摘要。如果 Kaggle 后续重新打包导致 ZIP 摘要不同，先核对数据版本，不跳过检查或直接改参考值。

第二步校验所有 ZIP 成员的 CRC、文件大小、PNG 解码、1024×1024 尺寸与像素摘要，影像解压到 `data/extracted/amia-public-challenge-2026/`。第三步生成 seed 42 的多标签划分；第四步与本项目已完成划分的 ID 文件摘要比对。

| 集合 | 图像数 |
|---|---:|
| 训练 | 6,858 |
| 验证 | 1,715 |
| 官方测试 | 6,427 |

同图医生标注随图像归组。训练与验证无相同解码像素；官方训练/测试有一组像素重复，保留官方数据与既定数量并记录。没有患者 ID，不声称患者级独立。固定划分文件与标注 CSV 在本地生成，不进入 Git。

## 4. 训练、验证和导出

```bash
PY=.venv-baseline/bin/python
MODEL=models/yolov8s
"$PY" -B "$MODEL/run.py" check --forward
"$PY" -B "$MODEL/run.py" prepare
"$PY" -B "$MODEL/run.py" train --device 0 --imgsz 640 --batch 16 --epochs 50 --patience 0
```

将 `MODEL` 换为 `models/yolo26` 或 `models/rtdetr_l` 可切换模型。各任务使用独立的 `prepared/` 和 `runs/`，数据影像共用。50 轮首次运行输出 `runs/train_640_e50/`；重复训练会递增目录，也可用 `--name` 指定新目录，使用终端最后打印的 checkpoint 路径。旧的 15 轮输出不覆盖。当前没有迁入旧 checkpoint，50 轮从相同 COCO 初始化重新训练，使用完整的 50 轮学习率计划。

```bash
RUN_DIR="$MODEL/runs/train_640_e50"
WEIGHTS="$RUN_DIR/weights/best.pt"
"$PY" -B "$MODEL/run.py" val --weights "$WEIGHTS" --device 0 --batch 16 --conf 0.017
"$PY" -B "$MODEL/run.py" score "$RUN_DIR/val_predictions.csv"
"$PY" -B "$MODEL/run.py" predict --weights "$WEIGHTS" --device 0 --batch 16 --conf 0.017
```

训练每轮在固定 1,715 张 val 上，复用 `predict` 的坐标转换、无异常占位、置信度 0.017 和模型各自的解码流程，按 VOC 2010 全点插值 / 严格 `IoU > 0.4` 计算 0–14 类 mAP，并用它作为保存 best 和早停的 fitness。同分取较晚轮次。原框架指标独立记录；测试集和 Kaggle 分数不参与选择。

每轮预测和评分保存在 `val/epochNNN.csv` / `.json`；`best_model.json` 记录最佳轮次、指标、推理设置、验证划分和权重摘要，`weights/best.pt` 即比赛口径的最佳模型。为匹配实际保存的权重，验证使用 EMA 权重的 FP16 存储精度，执行 FP32 推理。训练结束重新加载 best 做一次完整 val，并保存 `best_val_predictions.csv` / `best_val_metrics.json`，核对重载分数与选择分数一致。

`predict` 输出本地 `submission.csv`，应为 `image_id,PredictionString` 两列、6,427 个测试 ID，坐标还原为每张原片尺寸。

向 Kaggle 提交及向 SwanLab 上传日志均属于外部写入，需要相应用户指令。上述命令不会自动提交。可选 SwanLab 代码保存在 `scripts/amia_swanlab.py`，使用独立项目内环境安装 `swanlab==0.10.6`，API key 放在已忽略的 `swanlab_api_key.md`。训练与评测不要求配置 SwanLab。

凭据配置及 SwanLab 独立环境安装见 [README](../README.md#kaggle-与-swanlab-配置)。下列上传命令会向指定空间发送指标和训练日志，请使用自己的空间和项目。

例如单个模型后台训练与同步；更换 `MODEL`、`GPU` 和空间/项目变量即可运行其他模型。GPU 卡号按目标机器选择：

```bash
MODEL=yolov8s
GPU=0
SWANLAB_WORKSPACE=你的空间
SWANLAB_PROJECT=你的项目
TAG="e50-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "models/$MODEL/logs"
JOURNAL="models/$MODEL/logs/metrics-$TAG.jsonl"
TRAIN_LOG="models/$MODEL/logs/train-$TAG.log"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  nohup .venv-baseline/bin/python -u -B "models/$MODEL/run.py" train \
  --device "$GPU" --imgsz 640 --batch 16 --epochs 50 --patience 0 \
  --name "train_640_$TAG" --metrics-log "$JOURNAL" > "$TRAIN_LOG" 2>&1 < /dev/null &
TRAIN_PID=$!
nohup .venv-swanlab/bin/python -u -B scripts/amia_swanlab.py \
  --model "$MODEL" --journal "$JOURNAL" --trainer-log "$TRAIN_LOG" --pid "$TRAIN_PID" \
  --run-id "${MODEL}${TAG//[^a-zA-Z0-9]/}" --workspace "$SWANLAB_WORKSPACE" --project "$SWANLAB_PROJECT" \
  > "models/$MODEL/logs/swanlab-$TAG.log" 2>&1 < /dev/null &
```

上传器从训练启动事件读取真实 epochs、batch、输入尺寸、划分数量和选择指标，比赛分数以 `competition/` 开头。查看 `metrics-*.swanlab.json` 中的状态和云端链接，确认在线连接和上传；本地训练进程存在不代表云端上传成功。

### 从已完成的 50 轮权重继续到 100 轮

历史 50 轮 `last.pt` 已被框架清除优化器、EMA 更新计数和训练轮次。`--continue-run` 对这类权重使用 `weights_only` 续训：重建原类型优化器，追加全局第 51–100 轮，学习率计划按总计 100 轮重算；不声称完整状态恢复。旧 best 参与新运行的 best 比较，源目录保留。

先另行取得源运行的 `weights/last.pt`、`weights/best.pt`、`best_model.json` 及对应训练完成指标日志，放到项目内。以下路径为示例，应替换为实际目录；这些文件不随 Git 提供：

```bash
MODEL=yolov8s
SOURCE_RUN=models/$MODEL/runs/your_completed_e50_run
SOURCE_JOURNAL=models/$MODEL/logs/your_completed_e50_metrics.jsonl
.venv-baseline/bin/python -B "models/$MODEL/run.py" train \
  --continue-run "$SOURCE_RUN" --continue-journal "$SOURCE_JOURNAL" \
  --device 0 --epochs 100 --imgsz 640 --batch 16 --patience 0 \
  --check-continuation
```

预检校验模型、轮次、分数协议、源摘要与固定划分后退出，不训练或上传。执行续训时移除 `--check-continuation`，增加新的 `--name` 和 `--metrics-log`，按前述后台命令启动。`continuation.json` 保存来源与重建状态；`progress/segment_optimizer_steps` 记录本段实际更新次数。

新版训练器在框架收尾清理前保存 `weights/resume.pt`，保留优化器、EMA 与更新计数；`last.pt` / `best.pt` 用于推理。完整状态恢复使用 [DDP 恢复入口](ddp.md)及经过核验的快照包，不将 `resume.pt` 直接传给仅接受 stripped 权重的 `--continue-run`。

## 5. 验证与本地产物

可选多卡入口、通信检查和完整 checkpoint 预检见 [DDP 运行说明](ddp.md)。旧单卡入口保留，多卡必须使用显式 torchrun 入口。

无需数据和第三方包即可检查现有逻辑：

```bash
python3 -B -m unittest discover -s tests -v
python3 -B models/yolov8s/run.py --help
python3 -B models/yolo26/run.py --help
python3 -B models/rtdetr_l/run.py --help
```

新平台还应完成 CUDA 张量检查、三个真实样图前向、数据全量校验及划分摘要比对，再开始正式训练。已有历史训练权重、预测 CSV 和日志不会随代码仓库迁移。

数据尚未迁入时，可先运行真实检测网络的合成张量 GPU 检查：

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-baseline/bin/python -B scripts/smoke_amia_gpu.py --model yolov8s --device 0
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-baseline/bin/python -B scripts/smoke_amia_gpu.py --model yolo26 --device 1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-baseline/bin/python -B scripts/smoke_amia_gpu.py --model rtdetr_l --device 3
```

每项检查执行 seed 42 的 CUDA 矩阵前向/反向、真实 14 类检测器在 `[2,3,640,640]` 合成输入上的损失、反向和一次参数更新，证据写入各模型 `logs/gpu-smoke.json`。这是运行环境检查，不是 AMIA 数据训练或验证成绩；数据到位后仍需真实样图前向和完整一轮的训练/比赛口径验证。

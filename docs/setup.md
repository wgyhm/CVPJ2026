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
"$PY" -B "$MODEL/run.py" train --device 0 --imgsz 640 --batch 16 --epochs 15 --patience 0
```

将 `MODEL` 换为 `models/yolo26` 或 `models/rtdetr_l` 可切换模型。各任务使用独立的 `prepared/` 和 `runs/`，数据影像共用。首次运行输出 `runs/train_640/`；重复训练会递增目录，使用终端最后打印的 checkpoint 路径。

```bash
RUN_DIR="$MODEL/runs/train_640"
WEIGHTS="$RUN_DIR/weights/best.pt"
"$PY" -B "$MODEL/run.py" val --weights "$WEIGHTS" --device 0 --batch 16 --conf 0.017
"$PY" -B "$MODEL/run.py" score "$RUN_DIR/val_predictions.csv"
"$PY" -B "$MODEL/run.py" predict --weights "$WEIGHTS" --device 0 --batch 16 --conf 0.017
```

验证按项目 VOC 2010 / `IoU > 0.4` 单独评分；框架选 best 时使用自身验证指标。`predict` 输出本地 `submission.csv`，应为 `image_id,PredictionString` 两列、6,427 个测试 ID，坐标还原为每张原片尺寸。

向 Kaggle 提交及向 SwanLab 上传日志均属于外部写入，需要相应用户指令。上述命令不会自动提交。可选 SwanLab 代码保存在 `scripts/amia_swanlab.py`，使用独立项目内环境安装 `swanlab==0.10.6`，API key 放在已忽略的 `swanlab_api_key.md`。训练与评测不要求配置 SwanLab。

## 5. 验证与本地产物

无需数据和第三方包即可检查现有逻辑：

```bash
python3 -B -m unittest discover -s tests -v
python3 -B models/yolov8s/run.py --help
python3 -B models/yolo26/run.py --help
python3 -B models/rtdetr_l/run.py --help
```

新平台还应完成 CUDA 张量检查、三个真实样图前向、数据全量校验及划分摘要比对，再开始正式训练。已有历史训练权重、预测 CSV 和日志不会随代码仓库迁移。

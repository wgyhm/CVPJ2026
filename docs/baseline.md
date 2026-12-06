# AMIA 2026 胸片异常检测 baseline

首次迁移以 [Linux + NVIDIA 安装与数据重建](setup.md) 为入口。本页保留方案依据和历史 CPU 环境示例；文中标明“本地产物”的路径不包含在 GitHub 源码仓库中。

**先用 YOLOv8s 建立验证基准，再用相同的图像和预算比较 YOLO26s 与 RT-DETR-L。** 三个任务各有入口和输出目录，共用原片坐标转换、正常片处理和 VOC 评分器。历史首轮使用 COCO 初始化、640×640、15 轮、batch 16、seed 42。新一轮默认 50 轮，按固定 val 的比赛 VOC mAP 选 best，步骤见 [运行说明](setup.md)。[YOLOv8s 任务](../models/yolov8s/README.md) · [YOLO26s 任务](../models/yolo26/README.md) · [RT-DETR-L 任务](../models/rtdetr_l/README.md)

## 三条可比较的路线

| 方案 | 从哪里开始 | 模型看到的表征 | 下一步只改一个变量 | 用什么判断 |
| --- | --- | --- | --- | --- |
| **1 · YOLOv8s** | 采用 Juan Vargas 的单模型配方，训练 0–13 类，正常图作为空标签。 | 卷积主干与颈部生成步长 8、16、32 的 P3/P4/P5 特征，推理用分病种 NMS 去重。 | 在同一验证集上将输入从 640 提到原始 PNG 的 1024。 | 看小结节召回、异常 14 类 mAP 及显存。[2026 YOLOv8s notebook](https://www.kaggle.com/code/juanvargs/amia-public-challenge-2026-yolov8s-v1) · [YOLOv8 模型配置](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/models/v8/yolov8.yaml) |
| **2 · YOLO26s** | St. Pete Ishii 的 2026 notebook 使用 YOLO26m、训练尺寸 480、上限 200 轮，训练与验证指向相同目录。项目选 s 规格，在独立留出集上与方案 1 对照。 | P3/P4/P5 特征同时监督一对多和一对一分支。推理读取一对一分支的候选框，按分数取前列，使用原生免 NMS 路径。 | 固定 640 和模型，只对训练集内不同医生的同类重叠框做融合，比较一对一检测头对标注方式的敏感度。 | 看重复框、气胸与结节的 AP、正常片误报率及单图耗时。[2026 YOLO26 notebook](https://www.kaggle.com/code/stpeteishii/amia-yolo26-train-and-predict) · [8.4.0 模型配置](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/cfg/models/26/yolo26.yaml) · [原赛亚军标注融合](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview) |
| **3 · RT-DETR-L** | 参考 Jaro Drongowski 的 2026 V3。作者采用 85/15 划分、最多 300 轮。本项目用 640 输入、最多 15 轮。 | 编码器融合多尺度特征，解码器用 300 个对象查询预测框和类别，训练时与病灶一对一匹配。 | 固定 checkpoint 和输入，测试从较浅的解码层读出预测。 | 比较逐类 AP 与每张图的推理耗时，另记重复检出。[2026 RT-DETR V3](https://www.kaggle.com/code/jarodrongowski/amia-public-challenge-2026-rt-detr) · [官方 RT-DETR](https://docs.ultralytics.com/models/rtdetr/) |

首轮比较保留各模型原生的损失、匹配方式和推理流程，所得差异反映整套检测器。表中每个后续改动都可以在同一模型内单独验证。原赛选手的技术博客另有胸片预处理与检测实验，适合对照输入表征的选择。[原赛选手技术博客](https://sheldonsebastian.github.io/vbd_cxr/)

## 数据和评测口径

2026 公开 notebook 里还有一份标题标注 0.999 的来源恢复方案，作者说明提交使用原赛同源影像的已有标签。比较模型表征时，表中选用由像素预测病灶的运行作参考。[该 notebook 的方法说明](https://www.kaggle.com/code/priyamsaha17/amia-2026-try-4-provenance-recovery)

- **用 AMIA 的划分重新训练。** 原赛发布 15,000 张训练和 3,000 张测试 DICOM，2026 赛使用同源数据的 15,000 张 1024×1024 PNG，官方训练、测试分别为 8,573、6,427 张。原赛适合借鉴标注融合和分类后处理。直接复用原赛训练权重可能让 AMIA 留出图像进入预训练。这里使用通用 COCO 初始化。[原赛数据页](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) · [AMIA 赛题](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview) · [AMIA 数据页](https://www.kaggle.com/competitions/amia-public-challenge-2026/data)
- **让同图所有标注同组。** 项目使用 seed 42 的多标签固定划分，规模为 6,858 / 1,715，测试取提交模板中的 6,427 个唯一 ID。划分脚本会将相同解码像素的训练图分在同组。Juan 的 notebook 按有无异常做 80/20 分层，本项目另外考虑了稀有类别。训练 CSV 每图有三位医生，5,175 张只有正常标签，3,398 张有异常。气胸只出现在 79 张训练来源图上，应同时看该类的验证样本数和召回。[划分脚本](../scripts/split_amia.py) · 类别统计（本地产物：`../data/manifests/metadata-inspection.json`）
- **按原片尺寸换算框。** `img_size.csv` 给出 `H=dim0, W=dim1`，原片像素框转换为 YOLO 标签时，中心横坐标和宽度除以 W，纵坐标和高度除以 H。推理用模型已还原至输入 PNG 的归一化边角坐标，再乘原片的 W、H。30,400 个异常框中有 28,392 个至少一条边坐标超过 1024。例如，对于 2400×3000 的原图，框 `(240,600,1200,1500)` 的 YOLO 表示是 `(0.30,0.35,0.40,0.30)`。[AMIA 数据页](https://www.kaggle.com/competitions/amia-public-challenge-2026/data) · 官方 PNG 抽样和坐标检查（本地产物：`../data/manifests/amia-sample-validation.json`）
- **训练 14 个异常类，按比赛格式导出正常片。** 一张图有几个框就输出几组六元组 `class score xmin ymin xmax ymax`。没有保留框时输出 `14 1.0 0 0 1 1`。测试集以提交模板定序，缺图会报错。数据入口只使用测试 ID 和原图尺寸。[AMIA 提交格式](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview)
- **本地单独计算 VOC 2010 AP。** 对各类框按置信度排序，在同图同类中一对一计命中，条件为 `IoU > 0.4`，再积分精度包络。固定验证真值保留每个不同的原始异常框，完全相同的同类框只计一次。每张正常片计一个类别 14 框。分别输出 0–14 类宏平均、0–13 类宏平均、各类 AP 和有异常预测的正常图占比。同分数时按固定图像 ID 顺序评分。同一病灶若有多个不同的医生框，单个预测只能命中其中一个，因此比较训练标签融合前后时固定这套验证真值。多医生框在私榜的合并细节未公开，本地分数用于同一口径下比较方案。推理 NMS 的 `iou` 控制去重，Ultralytics 默认 `box.map` 对应 0.50–0.95。[AMIA 评分说明](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview) · [Ultralytics 验证指标](https://docs.ultralytics.com/modes/val/) · [本地评分实现](../scripts/amia_voc.py)

## 运行三个任务

从 CVPJ 根目录运行。以下两项只需要 Python 标准库和项目内已有 CSV，能在完整影像就绪前验证坐标、AP、重复预测与提交行覆盖。

```bash
python3 -B models/yolov8s/run.py check
python3 -B -m unittest discover -s tests -v
```

项目内有一张已标注异常 PNG 时，可以直接检查模型是否跑通。下面的命令加载 COCO 权重，建立 14 类检测头，在 CPU 上对真实胸片做一次前向计算并检查输出格式。优化步数为零。

```bash
.venv-baseline/bin/python -B models/yolov8s/run.py check --forward
.venv-baseline/bin/python -B models/yolo26/run.py check --forward
.venv-baseline/bin/python -B models/rtdetr_l/run.py check --forward
```

三个命令均已在同一张 1024×1024 官方异常胸片上运行成功。YOLOv8s、RT-DETR-L 使用 Ultralytics 8.3.228。YOLO26s 使用任务目录内的 8.4.0，与前两者共用项目内的 PyTorch。三个检测头各自输出 14 类，优化器执行 0 步。YOLOv8s 另有标签读取、损失计算、checkpoint 重载与导出记录。YOLOv8s 前向（本地产物：`../models/yolov8s/logs/check-forward.log`） · YOLO26s 前向（本地产物：`../models/yolo26/logs/check-forward.log`） · RT-DETR-L 前向（本地产物：`../models/rtdetr_l/logs/check-forward.log`） · YOLOv8s 集成检查（本地产物：`../logs/baseline/smoke-check.json`）

项目训练入口读取 `data/splits/amia-public-challenge-2026/seed42/{train,val,test}_ids.csv`。现有数据准备流程在 ZIP 下载完成后校验、解压并生成这些清单。准备命令按清单写 14 类 YOLO 标签和图像列表，两份列表都引用项目内同一份训练 PNG。[数据准备及进度](progress.md) · [归档校验](../scripts/validate_amia_archive.py)

三条路线统一使用 FP32、早停 patience 5、`close_mosaic=0`、推理置信度 0.017 和每图最多 300 框。只有 YOLOv8s 使用 NMS IoU 0.40。下例选方案 2；将 `MODEL_DIR` 改为第一或第三个模型目录即可切换任务。各自的 `prepared/` 保存训练标签和框架缓存，各自的 `runs/` 保存 checkpoint 和预测。重复训练时采用入口打印的实际 checkpoint 路径。框架按内置指标选 `best.pt`，本地 `val` 单独计算比赛口径的指标。[2026 YOLOv8s 参数来源](https://www.kaggle.com/code/juanvargs/amia-public-challenge-2026-yolov8s-v1)

```bash
BASELINE_PY=.venv-baseline/bin/python
MODEL_DIR=models/yolo26
"$BASELINE_PY" -B "$MODEL_DIR/run.py" prepare
"$BASELINE_PY" -B "$MODEL_DIR/run.py" train
BASELINE_WEIGHTS="$MODEL_DIR/runs/train_640/weights/best.pt"
"$BASELINE_PY" -B "$MODEL_DIR/run.py" val --weights "$BASELINE_WEIGHTS"
"$BASELINE_PY" -B "$MODEL_DIR/run.py" predict --weights "$BASELINE_WEIGHTS"
```

`val` 写出运行目录下的 `val_predictions.csv` 并打印逐类 AP，`predict` 生成本地 `submission.csv`。三个入口的 `score` 对同一 CSV 给出相同指标。原方案 1 入口 `scripts/amia_baseline.py` 仍使用首次运行目录 `runs/amia/yolov8s_640/`。

2026-12-03 的正式三模型对照已并行启动。该轮额外传入 `--epochs 15 --patience 0` 以运行完整预算，用 `--metrics-log` 记录训练并同步到 SwanLab。启动清单保存每个模型的实际命令、设备、固定划分摘要和结果目录。本次正式运行（本地产物：`../logs/training/amia-20261203a.json`） · [SwanLab 项目](https://swanlab.cn/@wgyhm/CVPJ)

### 在新环境中重建

Python 3.12。下面给出项目内 CPU 环境的安装方式。GPU 训练可在项目内使用与驱动匹配的 PyTorch 2.7.1 / torchvision 0.22.1 CUDA 构建，入口可通过 `--device 0` 选择单卡。[固定依赖](../requirements-baseline.txt) · [PyTorch 对应版本](https://pytorch.org/get-started/previous-versions/)

```bash
mkdir -p .cache/tmp .cache/pip models/yolov8s/weights
export TMPDIR="$PWD/.cache/tmp" PIP_CACHE_DIR="$PWD/.cache/pip" XDG_CACHE_HOME="$PWD/.cache"
python3 -m venv --copies .venv-baseline
BASELINE_PY=.venv-baseline/bin/python
"$BASELINE_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
"$BASELINE_PY" -m pip install -r requirements-baseline.txt
curl -fL --retry 2 -o models/yolov8s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt
test -e models/yolov8s/weights/yolov8s.pt || ln -s ../../yolov8s.pt models/yolov8s/weights/yolov8s.pt
sha256sum models/yolov8s.pt
```

本次从 Ultralytics 官方发行包获取的 COCO 初始化文件 SHA-256 为 `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a`。[官方权重发行页](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

## 先做哪组对照

本地标注给出了两项可以直接验证的线索。3,398 张异常片中，3,284 张至少有一对来自不同医生、同病种且 IoU 大于 0.4 的框，适合优先检验训练标签融合。按原宽高归一化后换算到 640，2,324 个结节或肿块框中有 854 个短边小于 16 像素。该类框的短边中位数从 640 输入的 20.75 像素增加到 1024 输入的 33.19 像素。以上统计单位为医生标注框或图像，指标增益要由固定验证集实测。官方训练标注（本地产物：`../data/raw/amia-public-challenge-2026/metadata/train.csv`）

1. **先取 A 的验证预测。** 按正常图、重复框和漏检的小框各抽样。定义小框时可以在训练集按原片归一化面积 `框面积/(W×H)` 取下四分位，固定界限后统计验证召回。保留验证真值和同一分数截断口径。
2. **由错误决定第一次改动。** 多医生为同一病灶画出近似框时，只在训练集按图、病种和不同医生融合重叠框，单医生标到的孤立框先保留。原赛亚军用过加权框融合（WBF），其 IoU 0.4 可作为首个对照值，三位医生先取等权。小框漏检集中时，先测同一个 A 的 640 与 1024。若仍受限，再单测步长 4 的 P2 特征层。[原赛亚军标注融合](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/writeups/szi-2nd-place-solution-quick-overview) · [2026 高分辨率 YOLO 教程](https://www.kaggle.com/code/ferariz/thoracic-abnormality-detection-baseline)
3. **用三组 640 输入的结果比较检测表征。** 固定图像、训练标签、预算、导出阈值和验证真值，比较 YOLOv8s 的密集检测、YOLO26s 的一对一输出与 RT-DETR-L 的对象查询。每组记录 15 类 mAP、异常 14 类 mAP、AP14、正常图误报率和逐类 AP。在同一硬件、相同 batch 下测单图耗时。若某条路线在 15 轮时仍明显改善，追加预算单独记为第二轮实验。

如果专门研究输入表征，可在 A 的固定分辨率下把三个灰度通道 `[g,g,g]` 中的一个替换为局部对比度增强图 `CLAHE(g)`，只比较这次替换对结节召回和正常片误报率的影响。原赛选手曾把这类增强通道列入效果较弱的尝试，优先级可以放在标签融合和分辨率之后。[原赛选手的预处理实验记录](https://github.com/Beaver48/kaggle-vinbigdata/blob/main/README.md)

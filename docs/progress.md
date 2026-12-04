# 项目进度

## 2026-12-02：建立项目边界

- 已建立根目录 `AGENTS.md`，明确当前任务来源、废弃方向、项目内操作限制、范围变更和验证要求。
- 已建立 `docs/task.md`，记录已确认要求和缺失信息。
- 本次仅在当前项目内新增文档，未修改父级规则或其他项目。
- 当前没有业务代码、训练任务或实验结果；建立边界文档不代表完成飞书任务。

## 验证记录

- 文档检查通过：三个文件均位于当前项目内，内容非空；本地文档引用有效。
- 已核对规则包含项目内操作限制、废弃方向声明，以及飞书正文尚未取得的状态。
- 本次仅涉及文档，未运行代码或训练测试。

## 下一步与阻碍

- 飞书任务正文尚不可读，具体实现和验收要求仍待补齐。
- 获得正文或用户提供的目标、交付物及验收要求后，更新任务摘要并制定项目内执行步骤。

## 2026-12-02：项目启动入口

- 新增可执行 `start.sh`，切换到 CVPJ 后调用用户指定的现有 `../codex/start.sh`，原样传递参数。
- 新增 `docs/launch.md`，说明启动方法、共享运行环境和工作目录边界；在 `AGENTS.md` 中记录此次授权的工具运行例外。
- 原启动脚本未修改。通过 Bash 语法检查及项目内临时模拟验证，覆盖工作目录切换、含空格路径和参数、退出码传递、原入口缺失提示。
- 验证未启动实际交互会话或代理，真实登录和联网状态未验证。

## 2026-12-02：数据下载方案准备

- 用户要求根据指定飞书任务制定数据下载方案；已读取项目边界、任务摘要和进度记录。
- 网页工具未能打开任务链接；使用 Python 3 标准库只读访问同一链接，响应最终地址为 `https://accounts.feishu.cn/accounts/page/login`，HTTP 200 对应登录页，未取得任务正文。
- 未发现可用的已连接文档会话。当前未核实数据集名称、版本、下载地址、文件规模、访问条件或任务要求的数据划分。
- 现阶段仅提出待核实的通用流程：提取下载清单、检查存储与访问条件、小批验证、断点续传、完整性核验与记录；这些步骤是方案建议，不是飞书正文要求。
- 下载目标、工具缓存、临时文件和日志须限定在当前项目内。本次未下载数据、未安装依赖、未启动训练或云端任务。
- 已同步任务摘要中的本次授权范围。剩余阻碍：需要取得正文中的数据要求及完整来源链接，才能给出针对具体数据的命令、存储估算和验收清单。

## 2026-12-02：执行下载准备

- 用户指示“开始执行”，已更新任务摘要中的授权范围。
- 重新检查项目文件，未发现数据来源清单或任务正文；无可用的已连接文档会话。再次只读访问飞书任务链接，仍返回 HTTP 200 登录页，最终地址为 `https://accounts.feishu.cn/accounts/page/login`。
- 已建立 `data/manifests/`、`data/raw/`、`data/extracted/`、`.cache/download/` 和 `logs/download/`，均位于当前项目内。
- 已建立 `data/manifests/download_manifest.csv` 清单模板，目前仅包含字段表头，尚无数据条目；未推测数据集或填入示例下载地址。
- 已建立 `data/manifests/preparation_status.json` 和 `logs/download/preparation.jsonl`，记录访问结果、准备状态和文件系统报告的剩余空间。未核实项目存储配额；数据规模未知，不能认定可用空间足够。
- 已检查目录和文件未通过符号链接跳转；清单可解析且没有数据条目，状态明确为等待数据要求。未安装依赖、未下载数据、未启动实验。
- 已请求用户补充任务中的数据集名称、版本、完整下载链接、必需子集和使用限制。下一步是在取得这些信息后填充清单、估算存储并进行小批下载验证。

## 2026-12-02：检查项目内 Lark CLI

- 用户要求检查项目根目录的 Lark CLI 能否登录，以继续读取飞书任务正文。
- 已只读查看当前项目根目录（包含隐藏文件），并在项目内按 Lark/Feishu 文件名检索；未发现对应 CLI 文件或目录。
- 已查询当前命令环境中的 `lark-cli`、`lark`、`feishu-cli` 和 `feishu`，四个命令均未找到。
- 当前无法验证 CLI 登录；未安装工具、未执行登录、未读取其他项目或修改共享配置。
- 已请求用户提供具体文件路径或启动命令。获得入口后需先确认登录凭据、配置和缓存可限定在用户授权的位置，再继续验证。

## 2026-12-02：核对用户指定的 .codex 路径

- 用户进一步指定检查 `/mnt/workspace/gezuhao/zhengyuqian/.codex`，本次只读核对该确切路径；`lstat` 返回 `FileNotFoundError`（errno 2），目录不存在。
- 当前进程的 `CODEX_HOME` 环境变量为 `/mnt/workspace/gezuhao/zhengyuqian/codex/home`；此信息来自路径变量，不代表该目录已获准检查或已找到 Lark CLI。
- 未读取实际 `CODEX_HOME` 目录、登录凭据或其他兄弟项目。按项目边界，继续检查该项目外目录需用户明确许可。
- 数据下载仍等待取得任务正文中的数据要求；尚未验证 CLI 登录。

## 2026-12-03：Lark 登录及任务正文读取成功

- 用户要求“现在重试”；重读已更新的 `AGENTS.md` 后，按明确例外从 CVPJ 执行 `../lark-cli auth status --verify`，用户身份 verified=true，令牌有效。
- 目录读取无标题后，通过 `docs +fetch --as user` 成功取得指定任务完整正文，版本 8；来源响应保存在 `docs/feishu-task-source.json`，未修改飞书文档。
- 已核实任务名称、检测输出和 AMIA/VinBigData 两个来源链接；已据官方 AMIA 比赛说明更新 `docs/task.md`，不再把正文读取列为阻碍。
- 当前主要下载目标为 AMIA 官方比赛数据；预期 PNG 尺寸和图像数量来自比赛说明，仍待实际文件核对。精确压缩包名称、文件大小、坐标系和项目配额尚未核实。
- 对两个明确来源的 Kaggle 文件清单执行匿名只读请求，均返回 HTTP 401。当前环境未找到 Kaggle 命令、认证环境变量或项目内认证文件，数据文件下载数仍为零。
- 已准备项目内 `scripts/kaggle.sh`、配置缓存目录和 `.gitignore`；下载工具环境准备中，CLI 安装与调用结果另行记录。
- 已建立 `data/manifests/download_plan.json`，并更新准备状态为等待 Kaggle 认证。后续流程为清单与容量核对、CSV、小批影像、完整下载与校验。

## 2026-12-03：下载工具就绪，等待 Kaggle 认证

- 已在项目 `.venv/` 安装 Kaggle CLI 2.2.5（SDK 0.1.38），补齐启动时报缺失的 `six==1.17.0`。依赖入口固定在 `requirements-download.txt`，完整安装版本记录在 `logs/download/kaggle-environment.txt`。
- 已建立 `scripts/kaggle.sh` 和 `scripts/kaggle_entrypoint.py`。代码检查发现当前 SDK 的令牌、旧版密钥和 OAuth 会使用固定 `~/.kaggle` 路径；现通过仅作用于此 CLI 进程的路径兼容处理，将该前缀定位到 CVPJ 的 `.kaggle/`，未改变 HOME 或第三方包源码。
- 验证通过：启动脚本 Bash 语法、CLI `--version`、登录帮助、`pip check`（无损坏依赖）。另以实际 SDK 的读取、模拟保存调用，验证 OAuth、旧版凭据和令牌文件均定位到项目内；验证未写入模拟或真实凭据。
- 已通过修正后的入口执行 AMIA 官方文件清单命令，退出码 1，明确返回 `Authentication required to call the Kaggle API.`；完整日志为 `logs/download/amia-file-list-attempt.log`。
- 飞书登录与任务正文读取成功，Kaggle 下载工具就绪。当前唯一直接执行阻碍是缺少可用的项目内 Kaggle 认证；比赛规则状态、精确文件容量和项目配额须认证后继续核对。
- 已请求用户提供已有凭据的文件路径，并在任务摘要中给出无浏览器自动启动的登录命令 `./scripts/kaggle.sh auth login --no-launch-browser`。用户需在终端完成浏览器授权与验证码输入；本次未执行 OAuth 授权或接受比赛规则。
- 实际数据下载尚未开始；下载清单仍无数据条目，未运行训练或其他实验。

## 2026-12-03：认证后核实数据清单与划分方案

- 用户告知已认证并要求下载位置与数据划分方案。实际官方 CLI 文件清单调用成功；通过项目内 SDK 获取全部 76 页、15,004 个远端文件，合计 6,586,100,424 字节。该值是原文件之和，ZIP 大小尚未测量。
- 已下载四个官方 CSV，保存到 `data/raw/amia-public-challenge-2026/metadata/`，合计 5,071,598 字节；逐文件大小与官方清单一致，并记录本地 SHA-256。
- 已实际核实：训练 8,573 个唯一 ID、45,925 条标注；测试 6,427 个唯一 ID、21,989 行。测试唯一 ID 集合与提交模板完全一致，训练测试 ID 互斥；全部远端 PNG 文件名分别与训练、测试 ID 集合一致。
- 已更新 `docs/task.md` 和机器可读下载方案：数据集中在 CVPJ/data，建议预留 30 GB；影像采用官方 AMIA 数据，保留原始包及原目录结构。
- 已记录划分建议（尚未执行）：官方训练集按图像 ID 多标签分层，seed=42，6,858 张训练、1,715 张验证；官方 6,427 张测试完整保留。同图所有标注同组；当前 CSV 无患者 ID，不能宣称患者级独立。
- 实际影像下载数为 0，未生成 train/val/test ID 文件，未运行训练。认证不再是阻碍；剩余检查包括项目配额、ZIP 与 PNG 完整性和标注坐标映射。


## 2026-12-03：执行影像下载与自动校验划分

- 用户要求开始执行已确认方案，范围为官方 AMIA 影像下载、验证与 seed=42 固定划分，不包含训练。
- 已下载一张异常训练图和一张测试图到最终影像目录，文件大小与官方清单一致；两图 PNG 完整性、实际解码及 1024×1024 尺寸均通过。
- 已核对 30,400 条异常框均位于 `img_size.csv` 原图范围，其中 28,392 条超出 1024；原始标注保留，后续训练前需按原图宽高映射到 PNG 坐标。
- 官方整包 Range 验证返回 206，压缩包总字节数为 6,588,897,444。原单连接低速下载已停止且断点保留，改用现有 aria2 的 16 连接从同一官方地址续传；未修改共享代理配置或服务。进程内直连测速更慢，保留原有网络路径。
- 已新增归档校验、划分和自动收尾脚本。元数据试算通过 6,858/1,715 数量、互斥、类别覆盖及复现检查；最终划分待全量图像验证及相同像素检查后落盘。
- 活动任务记录为 `data/manifests/amia-active-job.json`，下载日志为 `logs/download/amia-archive-aria2.log`。归档尚在下载，不能标记为数据准备完成。

## 2026-12-03 最小检测 baseline 与三个参考方案

- 已对照两届 Kaggle 赛题、原赛获奖队伍复盘和参赛者博客，通过 Kaggle 只读接口核对了 Juan Vargas、Fernando Arizmendi、Jaro Drongowski 的 2026 notebook 源码。Juan 版本的源码文件 SHA-256 为 `4cd4f02e8e71212e946086a26bc712f38476999d0220829f6c716afdef05fea8`。文档列出 YOLOv8s、整图分类辅助检测、RT-DETR-L 三条路线及各自的比较条件。[方案与复现步骤](baseline.md)
- 已实现方案 A 的数据准备、单模型训练、本地 VOC 2010 验证与提交文件导出，沿用项目 seed 42 的图像清单。固定模型配置为 YOLOv8s、640 输入、训练上限 15 轮。原始坐标到 YOLO 标签再还原的检查覆盖 30,400 个框。固定验证真值保留各医生的不同异常框，每张正常片计一个 14 类框。[代码入口](../scripts/amia_baseline.py)
- 对全部有标签图像作描述性检查，5,175 张为正常，3,398 张有异常。3,284 张异常图至少有一对不同医生的同类框满足 IoU > 0.4。将每个医生框按原图宽高缩放到 640×640，2,324 个结节或肿块框中有 854 个短边小于 16 像素。这些数值用来安排标签融合及分辨率对照。
- 四项标准库回归测试通过，覆盖非方形原图、严格 IoU 边界、重复命中、正常类、模板次序、缺图和验证 ID 覆盖。另以 50 组预测顺序核对 AP 的全点积分，结果一致。[回归测试](../tests/test_amia_baseline.py)
- 项目内 CPU 环境已安装并通过 `pip check`。公开数据检查命令 `check --forward` 在一张官方胸片上完成 14 类检测头的前向与输出格式检查。使用全部 8,573 张有标签图的真值作评分器输入时，15 类 AP 均为 1，符合评分器自检预期。运行日志（本地产物：`../logs/baseline/check-forward.log`） · 环境版本（本地产物：`../logs/baseline/environment-cpu.txt`）
- 集成检查使用官方异常、正常和测试 PNG 各一张。原生 YOLO 加载器输出两张三通道 640×640 输入，异常片含 6 个框，正常片为空标签。框回归、分类与分布焦点损失均为有限值。临时 14 类头重载后，在测试样图上分别检查了候选框的原片坐标和空预测占位串。本次优化步数为零。交付时全量影像归档仍在下载，正式划分、训练权重及本地模型 mAP 待后续数据准备和训练。集成检查证据（本地产物：`../logs/baseline/smoke-check.json`）

## 2026-12-03 三个独立模型任务

- 按用户调整，将第二方案改为 YOLO26。三个子智能体 `yolov8s`、`yolo26`、`rtdetr` 分别核对各自的公开参考、权重和独立 CLI。每个模型目录都提供从数据准备到本地预测导出的命令以及后续的单变量对照。[YOLOv8s](../models/yolov8s/README.md) · [YOLO26s](../models/yolo26/README.md) · [RT-DETR-L](../models/rtdetr_l/README.md)
- 方案 2 的公开 notebook 用 YOLO26m、480 输入、200 轮，训练与验证指向同一图像目录。本项目选 s 规格，在独立验证图像上与 YOLOv8s 对照。YOLO26s 使用项目内独立安装的 Ultralytics 8.4.0，其 12 项直接运行依赖均已满足。方案 1 和 3 分别使用 8.3.228 的 YOLO、RTDETR 接口。[2026 作者 notebook](https://www.kaggle.com/code/stpeteishii/amia-yolo26-train-and-predict) · [模型分发与依赖设置](../scripts/amia_model_task.py)
- 三个 `check --forward` 均在同一张 1024×1024 官方异常胸片上完成了 640 输入、14 类 CPU 前向，优化步数为 0。共用核验覆盖 8,573 张训练来源图、30,400 个异常框和 6,427 个测试图 ID。RT-DETR-L 的解码输出为 300 个查询，每个查询含四个框参数和十四个类别分数。方案 1 日志（本地产物：`../models/yolov8s/logs/check-forward.log`） · 方案 2 日志（本地产物：`../models/yolo26/logs/check-forward.log`） · 方案 3 日志（本地产物：`../models/rtdetr_l/logs/check-forward.log`） · 查询张量（本地产物：`../models/rtdetr_l/runs/check/decoder.json`）
- 分别保存、重载三个临时 14 类初始化模型，在同一张官方测试样图上核对 CSV 图像 ID、表头和原片坐标范围。每条路线在 `conf=0` 导出 300 个有效候选框，`conf=1` 导出正常片占位串。这两个阈值仅用于检验导出分支。YOLOv8s 导出检查（本地产物：`../models/yolov8s/logs/check-export.json`） · YOLO26s 导出检查（本地产物：`../models/yolo26/logs/check-export.json`） · RT-DETR-L 导出检查（本地产物：`../models/rtdetr_l/logs/check-export.json`）
- 五项回归测试通过，新增覆盖各任务标签目录、运行目录、原生后处理参数和空框 CSV。正式 seed 42 划分在本次检查时尚未落盘，三个模型的 AMIA 训练和验证集 mAP 待完成。[回归测试](../tests/test_amia_baseline.py)


## 2026-12-03：查询下载记录并恢复校验

- 查询发现下载及原收尾进程均已退出，活动任务记录仍误留 running；正式划分尚未生成。原错误为 ZIP Overlapped entries。
- 归档大小为 6,588,897,444 字节，MD5 为 `e3e1f873afb556ce6b06a78e1c190467`，与原下载控制文件记录的远端校验标识一致。网络日志中的一次 TLS 断连发生后传输继续，归档无需重下。
- 原失败条目的单线程读取通过。在同一归档的 80 张真实 PNG 上，共享读取器失败 24 次，每线程独立读取器全部通过；诊断证据见 `data/manifests/amia-zip-concurrency-diagnosis.json`。
- 已修正 `scripts/validate_amia_archive.py` 为每线程独立 ZIP 读取器，保留 CRC、大小、解码、尺寸与摘要校验。补正收尾脚本的失败状态、时间戳与旧错误清理，避免退出后仍显示 running。
- 已从现有整包恢复全量校验和固定划分流程，日志追加保留历史错误。当前进度以 `logs/download/amia-finalization.log` 为准；不得把小样及试算当成已完成的全量数据和正式划分。
- 未改动模型实现、既有 baseline 记录或启动训练。恢复检查记录见 `data/manifests/amia-download-recovery.json`。

## 数据下载与固定划分完成

- 官方整包下载完成，全部 15,004 个文件通过 ZIP CRC 和官方大小校验；15,000 张 PNG 均完成解码及 1024×1024 尺寸检查。
- 影像位于 `data/extracted/amia-public-challenge-2026/`；原始 ZIP 保留在 `data/raw/amia-public-challenge-2026/`。
- seed=42 的多标签分层划分已生成：训练 6,858 张、验证 1,715 张、官方测试 6,427 张；ID 互斥，所有类别在训练及验证中有覆盖。
- 已核对逐文件及解码像素摘要，训练/验证无相同解码像素；同图全部医生标注随图像归组。无患者 ID，未声称患者级独立。
- 官方训练/测试来源有 1 组像素重复，按已确认方案保留官方划分与数量并记录，不声称测试集像素级独立。
- 验证报告：`data/manifests/amia-data-validation.json`；划分证据：`data/splits/amia-public-challenge-2026/seed42/split_summary.json`。
- 原标注坐标保留不变，后续训练前需按 `img_size.csv` 缩放到 1024；本次未启动训练。


## 2026-12-03：正式落盘结果核对

- 全量校验、解压和固定划分已完成。独立读取落盘 CSV 核对：训练 6,858、验证 1,715、测试 6,427，ID 无交集，并集为 15,000。
- 训练与验证标注 CSV 合并后逐行多重集合与原始 45,925 条标注完全一致；所有医生标注均跟随对应图像，原坐标未改写。
- 实际下载清单包含 15,004 个逻辑源文件，字节数合计 6,586,100,424，每个文件均有本地 SHA-256 记录。
- 训练/验证解码像素无交集。官方训练/测试有 1 对像素重复，保留已确认的官方划分和数量，在 `split_summary.json`、全量验证报告及任务状态中明确记录；不宣称官方测试集像素级独立。
- 任务状态为 data_ready，活动任务为 complete；旧失败详情保留在日志和恢复记录，已从当前错误字段清除。未启动训练。

## 2026-12-03 三模型并行正式训练

三个子智能体分别在本地 GPU 0、1、3 启动 YOLOv8s、YOLO26s、RT-DETR-L。三组均在 08:07:49 UTC 记录到首批优化器更新。使用同一份 seed 42 划分、640 输入、batch 16 和 FP32，本次显式设置 `epochs=15`、`patience=0`。每轮 429 个训练批次，验证集为 1,715 张。三个子智能体在核对实际损失与优化器更新后已退出。训练进程和日志上传进程均在各自的后台会话运行。启动清单、命令与划分摘要（本地产物：`../logs/training/amia-20261203a.json`）

| 模型 | 训练 PID | 首轮耗时，含验证和保存 | 本地逐轮结果 | SwanLab 实验 |
| --- | ---: | ---: | --- | --- |
| YOLOv8s | 550060 | 106.5 秒 | results.csv（本地产物：`../models/yolov8s/runs/train_640/results.csv`） | [实时日志与曲线](https://swanlab.cn/@wgyhm/CVPJ/runs/amiayolov8s20261203a/chart) |
| YOLO26s | 550177 | 114.5 秒 | results.csv（本地产物：`../models/yolo26/runs/train_640/results.csv`） | [实时日志与曲线](https://swanlab.cn/@wgyhm/CVPJ/runs/amiayolo2620261203a/chart) |
| RT-DETR-L | 550342 | 180.7 秒 | results.csv（本地产物：`../models/rtdetr_l/runs/train_640/results.csv`） | [实时日志与曲线](https://swanlab.cn/@wgyhm/CVPJ/runs/amiartdetrl20261203a/chart) |

- 三个训练目录均已生成 `weights/best.pt`、`weights/last.pt` 和首轮验证结果。首轮用时按训练开始事件至该轮验证与保存完成计算。后续吞吐会影响总耗时。
- 已通过 SwanLab API 从 `wgyhm/CVPJ` 独立读回三组终端日志、批次损失、优化步数、学习率和验证 mAP50。面板中的 mAP50 和 mAP50–95 是训练框架的指标。比赛口径的 `IoU > 0.4` VOC 分数由项目 `val` 入口评测。YOLOv8s 云端回读（本地产物：`../models/yolov8s/logs/cloud-readback-20261203a.json`） · YOLO26s 云端回读（本地产物：`../models/yolo26/logs/cloud-readback-20261203a.json`） · RT-DETR-L 云端回读（本地产物：`../models/rtdetr_l/logs/cloud-readback-20261203a.json`）
- 本次 GPU 环境使用项目已有的 `.venv-baseline/bin/python`，通过 `PYTHONPATH=$PWD/.cache/amia-gpu-runtime` 加载 PyTorch 2.7.1+cu126 / torchvision 0.22.1+cu126。SwanLab 0.10.6 位于独立的 `.cache/amia-swanlab/venv`。本地 JSONL 以回调记录真实优化器更新，上传进程将标量与训练终端输出同步到各自的同名实验。六项回归测试通过。[指标回调](../scripts/amia_training_metrics.py) · [上传入口](../scripts/amia_swanlab.py)

## 2026-12-04 完成状态与推理提交方案核对

三个模型均完成 15 轮、6,435 个训练批次，训练事件以 `end` 结束。YOLOv8s 于 12 月 3 日 08:28:53 UTC 完成，YOLO26s 于 08:28:57 完成，RT-DETR-L 于 08:52:10 完成。本次独立读取 SwanLab 云端，三条实验状态均为 `FINISHED`。已核对各自的 `best.pt`、`last.pt`，并在启动清单追加最终状态和 best 权重摘要。已更新的训练清单（本地产物：`../logs/training/amia-20261203a.json`）

| 模型 | 日志中最高 mAP50–95 的轮次 | 同轮 mAP50 | 同轮 mAP50–95 |
| --- | ---: | ---: | ---: |
| YOLOv8s | 15 | 0.28318 | 0.13684 |
| YOLO26s | 14 | 0.20941 | 0.11586 |
| RT-DETR-L | 15 | 0.26368 | 0.14253 |

本轮用户要求给出每个 best 权重的测试集推理与提交方案。拟先在固定验证集按项目 VOC 口径复算，再分别导出完整 6,427 行测试预测，校验 ID、列名、原片坐标、正常类占位串及有限置信度，最后逐份上传并等待评分。上述表格记录框架验证指标，后续项目 VOC 分数另行报告。

Kaggle 实时 API 已核实账号已参赛、允许直接 CSV 提交、提交入口开启，当前提交历史为空。比赛截止时间为 2026-06-14 21:55 UTC，页面当前显示 Late Submission。当前阶段已核查方案所需条件，完整测试集预测文件和提交回执待执行。[比赛页面](https://www.kaggle.com/competitions/amia-public-challenge-2026/overview)

## 2026-12-04 三个 best 模型测试推理与提交完成

用户明确要求开始生成并提交后，三个 best 权重分别在 GPU 0、1、3 完成 1,715 张验证片和 6,427 张官方测试片的推理。输入为 640，batch 16，置信度阈值为 0.017，每图最多 300 框。YOLOv8s 使用 NMS IoU 0.40，YOLO26s 与 RT-DETR-L 使用各自的原生解码。每个 best 权重的 SHA-256 与训练完成时一致。推理参数、验证与提交清单（本地产物：`../logs/inference/amia-best-20261204.json`）

| 模型 | 本地 15 类 VOC mAP | 本地异常 14 类 VOC mAP | Kaggle Public | Kaggle Private | 提交编号 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 0.272802 | 0.247411 | 0.29700 | 0.31500 | 59334660 |
| YOLO26s | 0.244498 | 0.207823 | 0.34600 | 0.36000 | 59334663 |
| RT-DETR-L | 0.262848 | 0.280654 | 0.43100 | 0.44100 | 59334670 |

本地 VOC 分数使用固定验证集的原始不同医生框和 `IoU > 0.4`，正常图计一个类别 14 真值。测试预测分别输出如下文件，均包含 `image_id,PredictionString` 两列和 6,427 个唯一测试 ID，顺序与官方模板一致。已独立核对每组六元组的类别、有限置信度、原片整数坐标、框上限和正常类占位串。

- YOLOv8s 测试 CSV（本地产物：`../models/yolov8s/runs/train_640/submission_yolov8s_best.csv`） · 格式核验（本地产物：`../models/yolov8s/runs/train_640/submission_validation_best.json`） · Kaggle 回执（本地产物：`../models/yolov8s/runs/train_640/kaggle_submission_best.json`）
- YOLO26s 测试 CSV（本地产物：`../models/yolo26/runs/train_640/submission_yolo26s_best.csv`） · 格式核验（本地产物：`../models/yolo26/runs/train_640/submission_validation_best.json`） · Kaggle 回执（本地产物：`../models/yolo26/runs/train_640/kaggle_submission_best.json`）
- RT-DETR-L 测试 CSV（本地产物：`../models/rtdetr_l/runs/train_640/submission_rtdetr_l_best.csv`） · 格式核验（本地产物：`../models/rtdetr_l/runs/train_640/submission_validation_best.json`） · Kaggle 回执（本地产物：`../models/rtdetr_l/runs/train_640/kaggle_submission_best.json`）

三份文件分别上传一次，Kaggle 返回的状态均为 `COMPLETE`，无评分错误。已将云端回执的文件名、提交说明、编号与本地清单逐项核对，并重新计算已提交文件的 SHA-256。上述 Public 和 Private 分数均取自 Kaggle API 回执，属于当前比赛的 Late Submission。


## 2026-12-04 GitHub 源码迁移准备

用户确认 GitHub 账号为 `wgyhm`，目标仓库为 `https://github.com/wgyhm/CVPJ2026.git`，目标运行环境保持 Linux + NVIDIA GPU。本次仅保存模型相关代码及协作文档，数据、权重、训练输出、环境、缓存和认证均留在本地。

- 已在项目根目录初始化独立 Git 仓库，初始分支 `main`，origin 指向指定仓库。作者名称已设为 `wgyhm`，作者邮箱待用户配置；尚未创建 commit 或推送。
- 已整理 39 个源码、配置、文档和测试文件作为明确暂存清单。三个模型入口依赖公共 `scripts/`，因此一并保存。未使用整个项目目录直接暂存。检查确认数据、权重、缓存、Kaggle/SwanLab/GitHub 凭据和本机飞书来源记录均被忽略。
- 新增项目 README、Linux GPU 安装说明及协作说明，保留任务、方案与历史进度。49 个原本指向本地数据、权重或日志的链接改为本地产物路径说明。AGENTS.md 使用当前仓库根目录表达通用边界，原服务器的兄弟目录启动器例外注明只在原环境适用。
- 新增项目内环境安装入口，固定 Python 3.12、PyTorch 2.7.1+cu126 / torchvision 0.22.1+cu126；保留 Ultralytics 8.3.228 和 YOLO26 的 8.4.0 独立 overlay。安装器不下载比赛数据、不训练、不提交，不修改系统驱动或全局配置。本次未重装现有环境，未在另一台 GPU 服务器执行完整安装。
- 新增初始化权重下载/摘要检查和首次数据清单初始化入口；可复现配置仅保存已核实的本地文件摘要及来源。现有三个初始化权重、三个 seed42 ID 文件及 6,588,897,444 字节 ZIP 的 SHA-256 均与参考值一致。数据初始化入口在现有归档上执行通过，保留既有元数据和完成状态；本次未重新运行全量影像解压或划分。
- 原工作目录中的 10 项回归测试、19 个 Python 文件的语法解析、所有 shell 文件语法、三个模型 CLI、新脚本帮助以及 Kaggle auth login 帮助检查通过。新增测试覆盖首次初始化、保留完成状态、拒绝变更归档、保护原元数据和归档路径、固定划分变化检查。
- 从精确暂存清单导出无数据、虚拟环境和原缓存的干净源码目录，在该目录再次通过 10 项测试、三个模型 CLI 和安装器帮助。相对 Markdown 链接与拟提交内容检查通过。详细本机记录为 `.cache/migration-verification.json`，干净目录位于 `.cache/migration-checkout-_10s1eem/`；均不上传。
- 新增项目内 Git 包装入口及隐藏输入的 GitHub 认证配置入口。认证脚本只接受所有者账号 `wgyhm`，令牌保存在已忽略的 `.config/github/token`（目录 700、文件 600），或读取进程内 GH_TOKEN/GITHUB_TOKEN；不修改共享凭据助手或全局 Git 配置。

截至本次检查，未发现可用的 GitHub 环境令牌或项目内令牌，仓库作者邮箱尚未配置。公开 API 对目标仓库返回 404，无法据此区分尚未创建与私有不可见。待用户在本机配置提交邮箱和认证后，核实账号、仓库写权限和远端历史，再创建提交并推送；不强推覆盖历史。配置步骤见 [协作说明](collaboration.md)。


## 2026-12-04 GitHub 认证检查与本地提交

用户告知已完成配置后，仓库级作者姓名与邮箱均已读取成功，GitHub API 已验证认证账号为 `wgyhm`。目标仓库 API 返回 404；使用同一项目认证访问 Git 远端时返回 403，提示 `Write access to repository not granted`。这说明当前令牌尚不能完成目标仓库访问，无法读取远端历史或推送，不能宣称云端保存完成。

本地首次提交内容为前述已验证的 39 个源码、配置、文档和测试文件。当前阶段只补充本段进度记录，未修改已通过测试的模型或数据代码。所有原始数据、权重、输出和凭据继续被忽略。已向用户说明需核对该 Token 的仓库选择与 Contents 读写权限；权限恢复后读取远端历史、整合必要内容，再推送并核对远端提交。


## 2026-12-04 GitHub 源码保存完成

用户修正 Token 后，已重新验证认证账号为 `wgyhm`，目标仓库为私有仓库 `wgyhm/CVPJ2026`，默认分支为 `main`，账号具有写权限。首次检查远端无已有引用，未涉及覆盖或强制推送。

- 已成功推送首次源码提交 `4f12563dab5e9140b919627641d19dcfe97193fc`，本地 `main` 已跟踪 `origin/main`。
- 已分别通过 Git 远端引用和 GitHub API 回读，确认远端 main 指向该提交。进一步读取云端完整文件树，全部 39 个文件的路径与 Git blob SHA 均与本地提交一致。
- 云端已包含三个模型入口、共用代码、依赖与重建配置、测试、README、AGENTS.md、运行与协作说明。数据、标注、划分文件、权重、运行输出、虚拟环境、缓存和认证文件均未纳入提交。
- 本次发布沿用前述已通过的 10 项回归测试、干净源码检出检查及摘要验证；权限修正后未修改模型或数据处理代码。本段发布记录以独立文档提交同步到同一分支。

仓库入口：[wgyhm/CVPJ2026](https://github.com/wgyhm/CVPJ2026)。首次迁移从 [Linux + NVIDIA 运行说明](setup.md) 开始；新平台自行配置 Kaggle 访问及本地环境，当前已训练权重仍保存在原服务器。

# 项目进度与验证

本页保留交付结论和证据索引，训练状态为对应日期的历史核验，不是实时监控。完整旧记录保存在本地 `logs/source-publication-20261206/original-docs/docs/progress.md`；数据、日志、回执和权重不随 Git 提供。

## 数据与运行环境

- 已读取用户指定飞书任务正文（版本 8）；范围见 [任务说明](task.md)。
- 官方归档全部 15,004 个成员及 15,000 张 PNG 已校验；固定 seed 42 划分为 train 6,858、val 1,715、test 6,427，ID 摘要与 `configs/reproducibility.json` 一致。
- train/val 无相同解码像素；官方 train/test 有一组像素重复，保留官方归属。没有患者 ID，不声明患者级独立。
- 三模型单卡 CUDA 前向、反向及真实数据训练已在历史运行验证。移机后仍需重新执行环境与数据检查，见 [安装说明](setup.md)。

本地证据：`data/manifests/amia-data-validation.json`、`data/manifests/current-coordinate-inspection.json`、`data/splits/amia-public-challenge-2026/seed42/split_summary.json`。

## 已完成的 15 / 50 轮交付

三个模型均完成对应训练、完整 6,427 张测试片推理和 Kaggle 提交，回执状态为 COMPLETE。50 轮按固定 val 的 15 类 VOC 2010 mAP（严格 IoU > 0.4）选 best，同分取较晚轮次；测试分数未参与选择。

| 模型 | 15 轮 Public / Private | 50 轮 best 轮次 | 50 轮 val mAP | 50 轮 Public / Private | 50 轮提交编号 |
|---|---|---:|---:|---|---|
| YOLOv8s | 0.29700 / 0.31500 | 46 | 0.303304 | 0.32100 / 0.33100 | 59369218 |
| YOLO26s | 0.34600 / 0.36000 | 48 | 0.319299 | 0.44000 / 0.43900 | 59369227 |
| RT-DETR-L | 0.43100 / 0.44100 | 50 | 0.287807 | 0.47000 / 0.49900 | 59369246 |

50 轮各自完成 21,450 个训练批次和 5,666 次优化器更新；best 摘要、逐轮选择和重载预测已核对。测试 CSV 校验了列名、ID、模板顺序、类别、置信度、原片坐标与正常片占位串。15 与 50 轮对照同时改变了训练上限和 best 选择方式，不将其作为单一因素消融结论。

本地证据：`logs/inference/amia-best-20261204.json`、`logs/training/amia50-completion-20261205.json`、`logs/inference/amia50-best-20261205.json`；各模型运行目录中保留预测、格式校验与 Kaggle 回执。本次源码整理未重新查询比赛平台。

## 2026-12-06：续训与多卡检查

三个 50 轮 `last.pt` 已被框架清理训练状态，续训采用 `weights_only`：重建原类型优化器，追加第 51–100 轮，100 轮学习率计划重算，沿用旧 best 与固定 val 评分。合成续训和真实源权重预检通过，单卡训练及 SwanLab 同步已核验启动；本页不据此声称 100 轮已完成。

多卡准备实现了完整 checkpoint 恢复、rank 0 比赛评分与保存，并通过 2／4／8 卡通信及三模型合成 DDP 检查。真实数据单轮检查未全部完成：RT-DETR 在修复 spawn 序列化问题后出现损失抬高，数值行为与整轮闭环待验证。用户要求停止多卡，已退出多卡检查并原地恢复原三个单卡训练与上传进程；上次核验均有新增参数更新。方法与限制见 [DDP 说明](ddp.md)。

本地证据：`logs/training/amia100-20261206.json`、`logs/training/amia100-ddp-20261206.json`、`logs/training/ddp-stop-single-restore-20261206.json`。历史八卡方案与教学网页继续保留本地，本次不提交。

## 2026-12-06：最小化源码保存

用户已授权将当前代码推送到 `wgyhm/CVPJ2026`。保留三个模型、完整公共依赖、回归测试和必要文档；补齐临时文件与凭据忽略规则，README 增加 Kaggle token 和 SwanLab API key 的本地配置方法。checkpoint、数据、缓存、环境、教程及本机八卡历史方案均留本地。

从明确暂存清单导出无数据、环境、缓存和权重的全新源码快照：22 项标准库测试、三个模型及 DDP / SwanLab 入口帮助、启动器 Shell 语法全部通过；文档相对文件链接、Bash 示例语法、暂存差异空白检查与凭据模式扫描通过。发现并修复了一处测试依赖已有日志目录的问题。源码树共 52 个文件，约 241 KiB，没有 checkpoint 或运行产物。

验证证据：`logs/source-publication-20261206/checks.json` 和 `checks.log`。本次未运行 GPU 训练、修改现有训练进程或上传 SwanLab 日志；历史多卡限制保持不变。

本地提交沿用历史已配置的作者身份。用户补齐项目内 GitHub 凭据后，已验证认证账号为 `wgyhm`，目标为私有仓库 `wgyhm/CVPJ2026`，账号具有写权限。fetch 确认远端 main 无额外提交，已正常推送源码提交 `37f5156`，未强推。README 的凭据配置方法随源码保存，真实凭据、checkpoint 和本地产物未进入 Git。推送回读证据保存在本地 `logs/source-publication-20261206/push-verification.json`。

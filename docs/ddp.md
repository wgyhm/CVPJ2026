# 可选 DDP 与完整状态恢复

多卡入口与恢复代码已实现。历史 2／4／8 卡通信、三个模型合成数据恢复检查通过；真实数据单轮检查未全部通过，RT-DETR 的数值行为和整轮闭环仍待验证。用户已停止八卡工作并恢复单卡；默认使用 [单卡运行说明](setup.md)。这里提供配置方法，不代表正式多卡训练已验收。

## 通信与环境

各机器须先核对 CUDA、驱动及 NVML 配套情况。正常环境无需额外库；使用空闲 GPU 做小张量通信检查（输出目录必须是新目录）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-baseline/bin/python -B scripts/check_amia_nccl.py \
  --devices 0,1 --output logs/setup/nccl-check
```

`scripts/prepare_nvml.py` 仅针对历史内核驱动 `595.99.02` 提取匹配 NVML；版本、下载地址和摘要固定于源码。它下载并提取文件到 `.tools/nvml/`，不安装系统驱动。仅在确认相同驱动版本、确需该修复时使用；需要系统已有 `zstd`。匹配库通过目标进程的 `LD_LIBRARY_PATH` 选择，不能作为任意机器的通用安装步骤。库、RPM 和检查输出均不入库。

## 恢复快照与预检

`--snapshot` 必须指向项目内经过核验的快照目录，包含：

- `last.pt`：最近完整 epoch 的原生训练状态，包含 optimizer、EMA 和更新计数；已清理的推理权重不适用。
- `best.pt` 与 `best_model.json`：此前最佳权重与比赛评分元数据。
- `metrics.jsonl`：同一运行的启动配置和完整 epoch 指标。
- `inspection.json`：`model`（模型 slug）、`source_run`、`last_completed_epoch`（从 1 开始）及 `sha256` 文件摘要映射，至少包含上述两个权重。

快照不随仓库提供；不能仅靠下载初始化权重重建已有训练状态。`FullResume.load` 会核验源模型、框架版本、已完成轮次、优化器/EMA、best 摘要及固定验证划分。目标总轮数必须与原学习率计划相同；随机数状态未恢复，不保证与原单卡逐位等价。

下面以两卡和已有 100 轮计划的快照为例，替换为实际路径和设备：

```bash
SNAPSHOT=logs/training/your_verified_snapshot/yolov8s
.venv-baseline/bin/python -B scripts/amia_ddp.py \
  --model yolov8s --snapshot "$SNAPSHOT" --devices 0,1 \
  --epochs 100 --imgsz 640 --batch 16 --check-resume
```

预检不初始化通信、不训练、不上传。新机器尚需真实数据有界检查；以下命令会训练一轮，输出到新的独立目录，并保留原学习率计划：

```bash
.venv-baseline/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=2 scripts/amia_ddp.py \
  --model yolov8s --snapshot "$SNAPSHOT" --devices 0,1 \
  --epochs 100 --imgsz 640 --batch 16 --stop-after-epochs 1 \
  --name ddp_check --metrics-log models/yolov8s/logs/ddp-check.jsonl
```

每卡一进程，`--devices` 为物理卡列表，数量须与 `--nproc-per-node` 相等；入口在 CUDA 初始化前设置可见设备，不预设 `CUDA_VISIBLE_DEVICES`。batch 为全局总量，须整除卡数。每个运行使用新目录和新指标日志，SwanLab 上传单独启动一次。

所有 rank 参加原生验证，仅 rank 0 执行完整固定 val 的额外比赛评分、保存和指标写入，再广播 fitness。`workers/` 记录实际 sampler 分片及状态恢复证据。保留 `weights/resume.pt` 和继承 best；最终 best 重载验证的容差为 1e-7。只有验证通过后才考虑正式多卡续训，不用通信或合成检查代替真实训练验收。

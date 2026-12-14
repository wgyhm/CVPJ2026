#!/usr/bin/env bash
# Source this file before running models on the Inspire sandbox-base image.
CVPJ_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export LD_LIBRARY_PATH="$CVPJ_ROOT/.runtime-system/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TMPDIR="$CVPJ_ROOT/.cache/tmp" PIP_CACHE_DIR="$CVPJ_ROOT/.cache/pip"
export XDG_CACHE_HOME="$CVPJ_ROOT/.cache" XDG_CONFIG_HOME="$CVPJ_ROOT/.config"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$CVPJ_ROOT/.config/ultralytics"
export MPLCONFIGDIR="$CVPJ_ROOT/.cache/matplotlib" TORCH_HOME="$CVPJ_ROOT/.cache/torch"
export CUDA_CACHE_PATH="$CVPJ_ROOT/.cache/cuda" TRITON_CACHE_DIR="$CVPJ_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$CVPJ_ROOT/.cache/inductor"
export TORCH_EXTENSIONS_DIR="$CVPJ_ROOT/.cache/torch_extensions"
export PYTORCH_KERNEL_CACHE_PATH="$CVPJ_ROOT/.cache/torch/kernels"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false WANDB_MODE=disabled
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR" \
  "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
  "$TORCH_EXTENSIONS_DIR" "$PYTORCH_KERNEL_CACHE_PATH"

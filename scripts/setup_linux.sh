#!/usr/bin/env bash
# Rebuild a project-local Linux / NVIDIA environment. Never starts training.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: bash scripts/setup_linux.sh' \
        'Requires Linux, Python 3.12 and an NVIDIA driver compatible with CUDA 12.6.' \
        'Installs only inside this repository; downloads the three COCO checkpoints.' \
        'Does not download competition data or start training.'
    exit 0
fi
if [[ $# -ne 0 ]]; then
    printf 'Unknown argument: %s\n' "$1" >&2
    exit 2
fi
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$PROJECT_ROOT"
[[ $(uname -s) == Linux ]] || { printf 'Linux is required.\n' >&2; exit 1; }
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12"'
command -v nvidia-smi >/dev/null || { printf 'NVIDIA driver / nvidia-smi is required.\n' >&2; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

mkdir -p .cache/tmp .cache/pip .config
export TMPDIR="$PROJECT_ROOT/.cache/tmp" PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache" XDG_CONFIG_HOME="$PROJECT_ROOT/.config"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$PROJECT_ROOT/.config/ultralytics"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export CUDA_CACHE_PATH="$PROJECT_ROOT/.cache/cuda"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/.cache/inductor"
export TORCH_EXTENSIONS_DIR="$PROJECT_ROOT/.cache/torch_extensions"
export PYTORCH_KERNEL_CACHE_PATH="$PROJECT_ROOT/.cache/torch/kernels"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
unset PYTHONPATH

if [[ ! -x .venv-baseline/bin/python ]]; then
    python3 -m venv --copies .venv-baseline
fi
BASELINE_PY="$PROJECT_ROOT/.venv-baseline/bin/python"
"$BASELINE_PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Recreate the project venv with Python 3.12"'
"$BASELINE_PY" -m pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126
"$BASELINE_PY" -m pip install -r requirements-baseline.txt

mkdir -p models/yolo26/.runtime
"$BASELINE_PY" -m pip install --upgrade --no-deps --no-compile --target models/yolo26/.runtime ultralytics==8.4.0
"$BASELINE_PY" -m pip check
"$BASELINE_PY" -B -c 'import torch; assert torch.__version__ == "2.7.1+cu126", torch.__version__; assert torch.cuda.is_available(), "CUDA unavailable: check driver/device access"; print("CUDA check:", torch.ones(1, device="cuda:0").item(), torch.cuda.get_device_name(0))'
"$BASELINE_PY" -B scripts/fetch_weights.py

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv --copies .venv
fi
.venv/bin/python -m pip install -r requirements-download.txt
.venv/bin/python -m pip check
printf '%s\n' 'Environment and COCO weights ready. See docs/setup.md for Kaggle data preparation.'

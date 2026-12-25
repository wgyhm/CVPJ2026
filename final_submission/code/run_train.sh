#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false WANDB_MODE=disabled
mkdir -p models/yolo26/logs/dasf-final
log=$(mktemp models/yolo26/logs/dasf-final/train-XXXXXXXX.console.log)
python3 -u -B scripts/paper16_train.py "$@" 2>&1 | tee "$log"

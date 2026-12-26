#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false WANDB_MODE=disabled
exec python3 -B scripts/infer.py test "$@"

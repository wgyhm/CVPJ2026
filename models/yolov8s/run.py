#!/usr/bin/env python3
"""Run the YOLOv8s baseline for the AMIA Public Challenge 2026."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from amia_model_task import run_task


if __name__ == "__main__":
    run_task("yolov8s")

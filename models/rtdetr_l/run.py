#!/usr/bin/env python3
"""Run the AMIA 2026 RT-DETR-L baseline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from amia_model_task import run_task


if __name__ == "__main__":
    run_task("rtdetr_l")

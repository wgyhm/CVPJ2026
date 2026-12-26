"""Model choices and runtime setup for the DASF-Net."""

import os
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from amia_data import ROOT, local


@dataclass(frozen=True)
class ModelTask:
    slug: str
    title: str
    checkpoint: Path
    version: str

    @property
    def directory(self):
        return local(ROOT / "models" / self.slug)

    @property
    def runs(self):
        return local(self.directory / "runs")

    @property
    def prepared(self):
        return local(self.directory / "prepared")

    @property
    def predict_options(self):
        return {"max_det": 300}


TASKS = {"yolo26": ModelTask("yolo26", "YOLO26l", ROOT / "configs/architectures/yolo26l.yaml", "8.4.0")}


def configure_runtime(task):
    os.chdir(ROOT)
    config = task.directory / ".config/ultralytics"
    for key, folder in {
        "YOLO_CONFIG_DIR": config,
        "XDG_CONFIG_HOME": ROOT / ".config",
        "XDG_CACHE_HOME": ROOT / ".cache",
        "MPLCONFIGDIR": ROOT / ".cache/matplotlib",
        "TORCH_HOME": ROOT / ".cache/torch",
        "CUDA_CACHE_PATH": ROOT / ".cache/cuda",
        "TRITON_CACHE_DIR": ROOT / ".cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": ROOT / ".cache/inductor",
        "TORCH_EXTENSIONS_DIR": ROOT / ".cache/torch_extensions",
        "PYTORCH_KERNEL_CACHE_PATH": ROOT / ".cache/torch/kernels",
        "TMPDIR": ROOT / ".cache/tmp",
    }.items():
        folder = local(folder)
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")


def load_detector(weights, task):
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    configure_runtime(task)
    # Limit repository discovery to the standalone package.
    path_exists = Path.exists

    def project_exists(path):
        if path.name == ".git" and not path.is_relative_to(ROOT):
            return False
        return path_exists(path)

    with patch.object(Path, "exists", project_exists):
        import ultralytics
        from ultralytics import YOLO, settings

    if ultralytics.__version__ != task.version:
        raise RuntimeError(
            f"{task.title} needs ultralytics=={task.version}, found {ultralytics.__version__}. "
            f"Check requirements.txt."
        )
    settings.update(
        {
            "datasets_dir": str(ROOT / "data/derived"),
            "weights_dir": str(task.checkpoint.parent),
            "runs_dir": str(task.runs),
            "sync": False,
            "hub": False,
        }
    )
    detector = YOLO(str(weights))

    cfg = detector.model.yaml
    architecture = Path(cfg.get("yaml_file", "")).stem.lower().replace("-", "")
    if architecture == "yolo26":
        architecture += cfg.get("scale", "")
    if architecture != task.checkpoint.stem.replace("-", ""):
        raise ValueError(f"{weights} describes {cfg.get('yaml_file')}, expected {task.title}")
    if task.slug == "yolo26" and not detector.model.end2end:
        raise ValueError("The YOLO26l task requires its end-to-end detection head")
    return detector

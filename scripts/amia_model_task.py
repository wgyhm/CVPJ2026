"""Model choices and runtime setup for the three AMIA detection tasks."""

from dataclasses import dataclass, replace
import os
from pathlib import Path
import sys
from unittest.mock import patch

from amia_data import ROOT, local


@dataclass(frozen=True)
class ModelTask:
    slug: str
    title: str
    checkpoint: Path
    version: str
    legacy: bool = False

    @property
    def directory(self):
        return local(ROOT / "models" / self.slug)

    @property
    def runs(self):
        return local(ROOT / "runs/amia" if self.legacy else self.directory / "runs")

    @property
    def prepared(self):
        return local(ROOT / "data/derived/amia-yolo" if self.legacy else self.directory / "prepared")

    @property
    def predict_options(self):
        return {"max_det": 300, "iou": 0.40} if self.slug == "yolov8s" else {"max_det": 300}

    def prediction_path(self, weights, filename):
        run = weights.parent.parent
        if self.legacy or (weights.parent.name == "weights" and run.is_relative_to(self.runs)):
            return run / filename
        return self.runs / filename


TASKS = {
    "yolov8s": ModelTask("yolov8s", "YOLOv8s", ROOT / "models/yolov8s.pt", "8.3.228"),
    "yolo26": ModelTask("yolo26", "YOLO26s", ROOT / "models/yolo26/weights/yolo26s.pt", "8.4.0"),
    "rtdetr_l": ModelTask("rtdetr_l", "RT-DETR-L", ROOT / "models/rtdetr_l/weights/rtdetr-l.pt", "8.3.228"),
}
LEGACY = replace(TASKS["yolov8s"], legacy=True)


def configure_runtime(task):
    os.chdir(ROOT)
    config = (ROOT if task.legacy else task.directory) / ".config/ultralytics"
    for key, folder in {
        "YOLO_CONFIG_DIR": config, "XDG_CONFIG_HOME": ROOT / ".config",
        "XDG_CACHE_HOME": ROOT / ".cache", "MPLCONFIGDIR": ROOT / ".cache/matplotlib",
        "TORCH_HOME": ROOT / ".cache/torch", "CUDA_CACHE_PATH": ROOT / ".cache/cuda",
        "TRITON_CACHE_DIR": ROOT / ".cache/triton", "TORCHINDUCTOR_CACHE_DIR": ROOT / ".cache/inductor",
        "TORCH_EXTENSIONS_DIR": ROOT / ".cache/torch_extensions",
        "PYTORCH_KERNEL_CACHE_PATH": ROOT / ".cache/torch/kernels",
        "TMPDIR": ROOT / ".cache/tmp",
    }.items():
        folder = local(folder)
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")
    # Each task has its own settings file. Share the copy of the dataset font already in CVPJ.
    common_font = local(ROOT / ".config/ultralytics/Ultralytics/Arial.ttf")
    if not task.legacy and common_font.is_file():
        font = config / "Ultralytics/Arial.ttf"
        font.parent.mkdir(exist_ok=True)
        try:
            font.symlink_to(os.path.relpath(common_font, font.parent))
        except FileExistsError:
            pass

    if task.slug == "yolo26":
        overlay = local(task.directory / ".runtime")
        if (overlay / "ultralytics").is_dir() and str(overlay) not in sys.path:
            sys.path.insert(0, str(overlay))
            # Ultralytics can start worker interpreters during training.
            os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(overlay), os.getenv("PYTHONPATH"))))


def load_detector(weights, task=LEGACY):
    weights = local(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    configure_runtime(task)
    # Both pinned packages walk parents looking for .git during import.
    path_exists = Path.exists

    def project_exists(path):
        if path.name == ".git" and not path.is_relative_to(ROOT):
            return False
        return path_exists(path)

    with patch.object(Path, "exists", project_exists):
        import ultralytics
        from ultralytics import RTDETR, YOLO, settings

    if ultralytics.__version__ != task.version:
        raise RuntimeError(f"{task.title} needs ultralytics=={task.version}, found {ultralytics.__version__}. "
                           f"See models/{task.slug}/README.md.")
    settings.update({
        "datasets_dir": str(ROOT / "data/derived"), "weights_dir": str(task.checkpoint.parent),
        "runs_dir": str(ROOT / "runs" if task.legacy else task.runs), "sync": False, "hub": False,
    })
    detector = RTDETR(str(weights)) if task.slug == "rtdetr_l" else YOLO(str(weights))
    if not task.legacy:
        cfg = detector.model.yaml
        architecture = Path(cfg.get("yaml_file", "")).stem.lower().replace("-", "")
        if architecture in {"yolo26", "yolov8"}:
            architecture += cfg.get("scale", "")
        if not architecture and task.slug == "yolov8s":
            from ultralytics.utils import YAML

            # Early v8s checkpoints store the scaled graph without a YAML filename.
            reference = YAML.load(Path(ultralytics.__file__).parent / "cfg/models/v8/yolov8.yaml")
            scales = [cfg.get("depth_multiple"), cfg.get("width_multiple")]
            if (scales == reference["scales"]["s"][:2] and cfg["backbone"] == reference["backbone"]
                    and cfg["head"] == reference["head"]):
                architecture = "yolov8s"
        if architecture != task.checkpoint.stem.replace("-", ""):
            raise ValueError(f"{weights} describes {cfg.get('yaml_file')}, expected {task.title}")
        if task.slug == "yolo26" and not detector.model.end2end:
            raise ValueError("The YOLO26s task requires its end-to-end detection head")
    return detector


def run_task(slug):
    from amia_baseline import main

    main(TASKS[slug])

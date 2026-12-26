"""Frozen complete training split; the original validation/test boundaries stay fixed."""

import hashlib
import json
from pathlib import Path

from amia_data import ROOT, SPLITS, Dataset


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


CONFIG = ROOT / "configs/E1200.json"


def config():
    return json.loads(CONFIG.read_text())


def directory():
    return ROOT / "experiments" / config()["campaign"]


def subset_path():
    return directory() / "full-split.json"


def load_subset():
    data = Dataset.load()
    record = json.loads(subset_path().read_text())
    for split, expected in (("train", 6858), ("val", 1715), ("test", 6427)):
        if (
            len(data.ids[split]) != expected
            or data.ids[split] != record["ids"][split]
            or digest(SPLITS / f"{split}_ids.csv") != record["source_sha256"][split]
        ):
            raise ValueError(f"Frozen full split changed: {split}")
    return data


def normalization(identifier):
    return 0.0, 1.0


def training_data(data, identifier):
    return data


def model_task(identifier):
    from dataclasses import replace

    from amia_model_task import TASKS

    return replace(TASKS["yolo26"], checkpoint=ROOT / config()["architectures"][identifier])

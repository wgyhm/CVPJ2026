"""Read the AMIA split and convert original-pixel annotations to YOLO labels."""

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SLUG = "amia-public-challenge-2026"
EXTRACTED = Path(os.environ.get("AMIA_DATA", ROOT / "data" / SLUG)).resolve()
META = EXTRACTED
SPLITS = ROOT / ".cache/splits/seed42"
NAMES = (
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
)
NORMAL = "14 1.0 0 0 1 1"


def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path outside CVPJ: {path}")
    return path


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def read_ids(path):
    ids = [row["image_id"] for row in rows(path)]
    if not ids or len(set(ids)) != len(ids) or not all(i.isalnum() for i in ids):
        raise ValueError(f"Empty, duplicate or invalid image IDs in {path}")
    return ids


def read_annotations():
    sizes = {r["image_id"]: (int(r["dim1"]), int(r["dim0"])) for r in rows(META / "img_size.csv")}
    boxes = {}
    for r in rows(META / "train.csv"):
        image_id, label = r["image_id"], int(r["class_id"])
        targets = boxes.setdefault(image_id, set())
        if label == 14:
            continue
        w, h = sizes[image_id]
        x1, y1, x2, y2 = (float(r[c]) for c in ("x_min", "y_min", "x_max", "y_max"))
        if not (0 <= label < len(NAMES) and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Invalid source annotation for {image_id}: {r}")
        targets.add((label, (x1, y1, x2, y2)))
    return sizes, {i: sorted(v) for i, v in boxes.items()}


@dataclass
class Dataset:
    sizes: dict
    boxes: dict
    ids: dict

    @classmethod
    def load(cls):
        sizes, boxes = read_annotations()
        if not local(SPLITS / "test_ids.csv").is_file():
            raise FileNotFoundError(f"Project split not ready in {SPLITS}. Run prepare.py first.")
        ids = {s: read_ids(SPLITS / f"{s}_ids.csv") for s in ("train", "val", "test")}
        train, val, test = (set(ids[s]) for s in ("train", "val", "test"))
        template = read_ids(META / "sample_submission.csv")
        if (
            train & val
            or (train | val) != boxes.keys()
            or test & boxes.keys()
            or test != set(template)
            or (test | boxes.keys()) != sizes.keys()
        ):
            raise ValueError(
                "Split IDs disagree with train.csv, img_size.csv or the submission template"
            )
        ids["test"] = template
        return cls(sizes, boxes, ids)


def image_dir(split):
    group = "test" if split == "test" else "train"
    return EXTRACTED / group / group


def check_images(split, ids):
    folder = image_dir(split)
    with os.scandir(folder) as items:
        present = {
            Path(f.name).stem
            for f in items
            if f.name.endswith(".png")
            and (f.is_file(follow_symlinks=False) or (f.is_symlink() and local(f.path).is_file()))
        }
    missing = [i for i in ids if i not in present]
    if missing:
        raise FileNotFoundError(
            f"{split}: missing {len(missing)}/{len(ids)} PNGs in {folder}, e.g. {missing[0]}"
        )


def yolo_label(label, box, size):
    w, h = size
    x1, y1, x2, y2 = box
    values = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
    return f"{label} " + " ".join(f"{v:.9f}" for v in values) + "\n"


def prepare(data, base=None):
    """Build immutable lists and labels. Only the two image-directory links are shared."""
    digest = hashlib.sha256(b"AMIA raw unique xyxy, relative image lists v1\0")
    for path in (
        META / "train.csv",
        META / "img_size.csv",
        SPLITS / "train_ids.csv",
        SPLITS / "val_ids.csv",
    ):
        digest.update(path.read_bytes())
    digest.update(str(EXTRACTED).encode())
    for split in ("train", "val"):
        digest.update("\n".join(data.ids[split]).encode())
    base = local(ROOT / "data/derived/amia-yolo" if base is None else base)
    base.mkdir(parents=True, exist_ok=True)
    dataset = local(base / digest.hexdigest()[:16])
    config = dataset / "data.yaml"
    if local(config).is_file():
        return config

    with TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "images").mkdir(parents=True)
        for split in ("train", "val"):
            # Explicit file lists select each split from the shared official training directory.
            target = os.path.relpath(image_dir(split), dataset / "images")
            (stage / "images" / split).symlink_to(target, target_is_directory=True)
            labels = stage / "labels" / split
            labels.mkdir(parents=True)
            with (stage / f"{split}.txt").open("w") as images:
                for image_id in data.ids[split]:
                    images.write(f"./images/{split}/{image_id}.png\n")
                    lines = [yolo_label(c, b, data.sizes[image_id]) for c, b in data.boxes[image_id]]
                    (labels / f"{image_id}.txt").write_text("".join(lines))
        # Ultralytics resolves these paths against data.yaml. JSON is valid YAML.
        (stage / "data.yaml").write_text(
            json.dumps(
                {
                    "train": "train.txt",
                    "val": "val.txt",
                    "names": NAMES,
                },
                indent=2,
            )
            + "\n"
        )
        try:
            os.rename(stage, dataset)
        except OSError:
            if not config.is_file():
                raise
    return config

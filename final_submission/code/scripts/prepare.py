"""Rebuild the original split from the extracted AMIA files without editing them."""

import csv
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile

from amia_data import META, SPLITS, Dataset, image_dir, read_ids, rows
from paper16_data import config, digest, subset_path
from split_amia import make_split


def pixels(image_id):
    from PIL import Image

    with Image.open(image_dir("train") / f"{image_id}.png") as im:
        if im.size != (1024, 1024) or im.format != "PNG":
            raise ValueError(f"Unexpected training image {image_id}")
        h = hashlib.sha256(f"{im.mode}:{im.width}:{im.height}:".encode())
        h.update(im.tobytes())
        return h.hexdigest()


def rebuild(expected):
    labels = defaultdict(set)
    for row in rows(META / "train.csv"):
        labels[row["image_id"]].add(int(row["class_id"]))
    groups = defaultdict(list)
    ids = sorted(labels)
    with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as workers:
        for image_id, key in zip(ids, workers.map(pixels, ids), strict=True):
            groups[key].append(image_id)
    train, val = make_split(labels, dict(sorted(groups.items())))
    partitions = {
        "train": sorted(train),
        "val": sorted(val),
        "test": read_ids(META / "sample_submission.csv"),
    }
    for name, members in partitions.items():
        target = SPLITS / f"{name}_ids.csv"
        with NamedTemporaryFile(mode="w", newline="", dir=SPLITS, delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(["image_id"])
            writer.writerows([i] for i in members)
        if digest(f.name) != expected[target.name]:
            raise ValueError(f"Unexpected {name} split. Check the AMIA release and PNGs.")
        os.replace(f.name, target)


def prepare_split():
    expected = config()["data_sha256"]
    if not (META / "train.csv").is_file():
        raise FileNotFoundError(
            f"Set AMIA_DATA to the extracted AMIA folder containing train.csv. Got {META}"
        )
    for name, sha in expected.items():
        if not name.endswith("_ids.csv") and digest(META / name) != sha:
            raise ValueError(f"Unexpected AMIA metadata: {name}")
    SPLITS.mkdir(parents=True, exist_ok=True)
    partitions = {k: f"{k}_ids.csv" for k in ("train", "val", "test")}
    if any(not (SPLITS / n).is_file() or digest(SPLITS / n) != expected[n] for n in partitions.values()):
        print("Checking decoded training images and reconstructing the seed-42 split...", flush=True)
        rebuild(expected)
    dataset = Dataset.load()
    record = {
        "ids": dataset.ids,
        "source_sha256": {k: expected[n] for k, n in partitions.items()},
        "metadata_sha256": {
            n: expected[n] for n in ("train.csv", "img_size.csv", "sample_submission.csv")
        },
    }
    path = subset_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Inconsistent split cache at {path}")
    else:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        os.replace(f.name, path)
    print("Verified AMIA split:", {k: len(v) for k, v in dataset.ids.items()})
    return dataset


if __name__ == "__main__":
    prepare_split()

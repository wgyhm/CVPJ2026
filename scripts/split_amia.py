"""Freeze image-level AMIA splits after full image validation.

Iterative rare-label assignment follows the idea of Sechidis et al. (2011).
This standard-library implementation enforces the agreed exact capacities and
also keeps images with identical decoded pixels together.
Reference: https://github.com/trent-b/iterative-stratification
"""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = "amia-public-challenge-2026"
SEED = 42
ALGORITHM = "cvpj-capacity-constrained-iterative-multilabel-v1"


def local(path):
    path = Path(path)
    if not path.is_relative_to(ROOT) or path.resolve() != path:
        raise ValueError(f"Path outside project or through a symlink: {path}")
    return path


def read_csv(path):
    with local(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    local(path.parent).mkdir(parents=True, exist_ok=True)
    temporary = local(path.with_suffix(path.suffix + ".tmp"))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(local(path))


def make_split(labels, groups, seed=SEED):
    """Assign rare labels first; deficits use exact integer arithmetic."""
    generator = random.Random(seed)
    total = len(labels)
    remaining = [6858, 1715]
    assert sum(remaining) == total
    totals = Counter(label for image_id in sorted(labels) for label in sorted(labels[image_id]))
    deficits = [{label: count * capacity for label, count in totals.items()}
                for capacity in remaining]
    features = {key: Counter(label for image_id in members
                             for label in sorted(labels[image_id]))
                for key, members in groups.items()}
    waiting = set(groups)
    with_label = {label: {key for key in groups if label in features[key]}
                  for label in sorted(totals)}
    result = [set(), set()]

    def assign(key, priority):
        weight = len(groups[key])
        candidates = [fold for fold in (0, 1) if remaining[fold] >= weight]
        if not candidates:
            raise ValueError("Duplicate group cannot fit agreed split capacities")
        if priority is not None:
            best = max(deficits[fold][priority] for fold in candidates)
            candidates = [fold for fold in candidates if deficits[fold][priority] == best]
        capacity = max(remaining[fold] for fold in candidates)
        candidates = [fold for fold in candidates if remaining[fold] == capacity]
        chosen = generator.choice(candidates)
        result[chosen].update(groups[key])
        remaining[chosen] -= weight
        for label, count in features[key].items():
            deficits[chosen][label] -= count * total
            with_label[label].discard(key)
        waiting.remove(key)

    # Keep duplicate groups intact before allocating singleton images, which
    # then fill the exact remaining image capacities.
    duplicates = sorted(key for key in groups if len(groups[key]) > 1)
    generator.shuffle(duplicates)
    duplicates.sort(key=lambda key: -len(groups[key]))
    for key in duplicates:
        priority = min(features[key], key=lambda label: (totals[label], label))
        assign(key, priority)
    while waiting:
        counts = {label: sum(features[key][label] for key in keys)
                  for label, keys in with_label.items() if keys}
        if not counts:
            for key in sorted(waiting):
                assign(key, None)
            break
        rare_count = min(counts.values())
        priority = generator.choice(sorted(label for label, count in counts.items()
                                           if count == rare_count))
        selected = sorted(with_label[priority])
        generator.shuffle(selected)
        for key in selected:
            assign(key, priority)
    assert remaining == [0, 0]
    return result


def main():
    manifests = ROOT / "data/manifests"
    validation = json.loads(local(manifests / "amia-data-validation.json").read_text())
    assert validation["status"] == "verified" and validation["png_count"] == 15000
    source_overlap = validation["cross_official_train_test_pixel_duplicate_groups"]
    metadata = ROOT / "data/raw" / DATASET / "metadata"
    inspection = json.loads(local(manifests / "metadata-inspection.json").read_text())
    for name in ["train.csv", "test.csv", "sample_submission.csv"]:
        digest = hashlib.sha256(local(metadata / name).read_bytes()).hexdigest()
        assert digest == inspection[name]["sha256"], f"Source metadata changed: {name}"
    fields, annotations = read_csv(metadata / "train.csv")
    _, submission = read_csv(metadata / "sample_submission.csv")
    _, test_rows = read_csv(metadata / "test.csv")
    test_order = [row["image_id"] for row in submission]
    test_ids = set(test_order)
    assert len(test_ids) == len(test_order) == 6427
    assert test_ids == {row["image_id"] for row in test_rows}
    labels = defaultdict(set)
    class_names = {}
    for row in annotations:
        label = int(row["class_id"])
        assert 0 <= label <= 14
        labels[row["image_id"]].add(label)
        class_names[label] = row["class_name"]
    assert len(labels) == 8573 and not set(labels) & test_ids
    _, files = read_csv(manifests / "amia-validated-files.csv")
    groups = defaultdict(list)
    pixels_by_id = {}
    for row in files:
        if not row["remote_name"].endswith(".png"):
            continue
        image_id = Path(row["remote_name"]).stem
        assert local(ROOT / row["relative_path"]).is_file()
        pixels_by_id[image_id] = row["pixel_sha256"]
        if image_id in labels:
            groups[row["pixel_sha256"]].append(image_id)
    assert set(pixels_by_id) == set(labels) | test_ids
    groups = {key: sorted(members) for key, members in sorted(groups.items())}
    train_ids, val_ids = make_split(labels, groups)
    assert [train_ids, val_ids] == make_split(labels, groups), "Split was not reproducible"
    assert len(train_ids) == 6858 and len(val_ids) == 1715
    assert not train_ids & val_ids and not (train_ids | val_ids) & test_ids
    assert train_ids | val_ids == set(labels)
    assert not {pixels_by_id[key] for key in train_ids} & {pixels_by_id[key] for key in val_ids}
    destination = local(ROOT / "data/splits" / DATASET / "seed42")
    destination.mkdir(parents=True, exist_ok=True)
    collections = {"train": train_ids, "val": val_ids, "test": test_ids}
    pixel_sets = {name: {pixels_by_id[image_id] for image_id in image_ids}
                  for name, image_ids in collections.items()}
    pixel_intersections = {"train_val": len(pixel_sets["train"] & pixel_sets["val"]),
                           "train_test": len(pixel_sets["train"] & pixel_sets["test"]),
                           "val_test": len(pixel_sets["val"] & pixel_sets["test"])}
    assert pixel_intersections["train_val"] == 0
    paths = {}
    for name, image_ids in collections.items():
        ordered = test_order if name == "test" else sorted(image_ids)
        path = destination / f"{name}_ids.csv"
        write_csv(path, ["image_id"], ({"image_id": image_id} for image_id in ordered))
        _, persisted = read_csv(path)
        assert {row["image_id"] for row in persisted} == image_ids
        paths[name] = {"path": str(path.relative_to(ROOT)),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    annotation_counts = {}
    for name, image_ids in [("train", train_ids), ("val", val_ids)]:
        selected = [row for row in annotations if row["image_id"] in image_ids]
        write_csv(destination / f"{name}_annotations.csv", fields, selected)
        annotation_counts[name] = len(selected)
    assert sum(annotation_counts.values()) == len(annotations) == 45925
    distribution = []
    for label in range(15):
        train_n = sum(label in labels[image_id] for image_id in train_ids)
        val_n = sum(label in labels[image_id] for image_id in val_ids)
        assert train_n and val_n, f"Class {label} is missing from a split"
        distribution.append({"class_id": label, "class_name": class_names[label],
                             "total_images": train_n + val_n,
                             "train_images": train_n, "val_images": val_n,
                             "validation_fraction": val_n / (train_n + val_n)})
    write_csv(destination / "class_distribution.csv", list(distribution[0]), distribution)
    report = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "verified", "seed": SEED, "algorithm": ALGORITHM,
        "algorithm_source_sha256": hashlib.sha256(local(Path(__file__).resolve()).read_bytes()).hexdigest(),
        "counts": {name: len(image_ids) for name, image_ids in collections.items()},
        "annotation_rows": annotation_counts, "original_annotation_rows": len(annotations),
        "image_id_intersections": {"train_val": 0, "train_test": 0, "val_test": 0},
        "cross_split_identical_decoded_pixels": sum(pixel_intersections.values()),
        "pixel_hash_intersections": pixel_intersections,
        "official_train_test_duplicate_groups": source_overlap,
        "official_duplicate_policy": "Preserve the agreed official data and counts; report source overlap without claiming pixel-independent test data",
        "training_duplicate_groups_kept_together": sum(len(members) > 1 for members in groups.values()),
        "all_15_categories_present_in_train_and_val": True,
        "patient_ids_available": False, "patient_level_independence_guaranteed": False,
        "reproducibility_check_passed": True,
        "coordinates": "Annotations remain in original image coordinates; scale before using 1024 PNGs",
        "id_files": paths, "class_distribution": distribution,
    }
    local(destination / "split_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

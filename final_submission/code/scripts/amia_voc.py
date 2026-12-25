"""Local VOC 2010 all-points AP with AMIA's strict IoU threshold."""

from collections import defaultdict
from math import isfinite

from amia_data import NAMES, rows


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def average_precision(targets, predictions):
    total = sum(map(len, targets.values()))
    if not total:
        return None
    # VOC assigns a detection to its best same-class GT. A second hit is a false positive.
    matches = set()
    precision_at_hits = []
    ranked = sorted(predictions, key=lambda p: (-p[0], p[1]))
    for rank, (_, image_id, box) in enumerate(ranked, 1):
        candidates = targets.get(image_id, ())
        if not candidates:
            continue
        best, overlap = max(enumerate(iou(box, gt) for gt in candidates), key=lambda p: p[1])
        key = (image_id, best)
        if overlap > 0.4 and key not in matches:
            matches.add(key)
            precision_at_hits.append(len(matches) / rank)

    # The interpolated precision envelope changes recall by exactly 1/total at each hit.
    area = best_precision = 0.0
    for precision in reversed(precision_at_hits):
        best_precision = max(best_precision, precision)
        area += best_precision
    return area / total


def evaluate(data, path):
    labels = (*NAMES, "No finding")
    targets = [defaultdict(list) for _ in labels]
    predictions = [[] for _ in labels]
    val = set(data.ids["val"])
    for image_id in val:
        for label, box in data.boxes[image_id] or [(14, (0, 0, 1, 1))]:
            targets[label][image_id].append(box)

    seen = set()
    normal_with_boxes = set()
    for row in rows(path):
        image_id = row["image_id"]
        if image_id not in val or image_id in seen:
            raise ValueError(f"Unexpected or repeated validation ID: {image_id}")
        seen.add(image_id)
        tokens = row["PredictionString"].split()
        if not tokens or len(tokens) % 6:
            raise ValueError(f"Expected class/score/xyxy groups for {image_id}")
        w, h = data.sizes[image_id]
        for idx in range(0, len(tokens), 6):
            label = int(tokens[idx])
            conf, x1, y1, x2, y2 = map(float, tokens[idx + 1 : idx + 6])
            box = (x1, y1, x2, y2)
            if not (
                0 <= label < len(labels)
                and isfinite(conf)
                and 0 <= conf <= 1
                and 0 <= x1 < x2 <= w
                and 0 <= y1 < y2 <= h
            ):
                raise ValueError(f"Invalid validation prediction for {image_id}")
            if label == 14 and box != (0, 0, 1, 1):
                raise ValueError(f"Invalid No finding box for {image_id}")
            predictions[label].append((conf, image_id, box))
            if label < 14 and image_id in targets[14]:
                normal_with_boxes.add(image_id)
    if val != seen:
        raise ValueError(f"Missing {len(val - seen)} validation IDs")
    ap = [average_precision(gt, pred) for gt, pred in zip(targets, predictions)]
    if any(a is None for a in ap):
        raise ValueError("The fixed validation split must contain all 15 classes")
    return {
        "images": len(val),
        "mAP_0_14_IoU_gt_0.4": sum(ap) / 15,
        "mAP_0_13_IoU_gt_0.4": sum(ap[:14]) / 14,
        "AP_by_class": dict(zip(labels, ap)),
        "normal_image_false_positive_rate": len(normal_with_boxes) / len(targets[14]),
    }

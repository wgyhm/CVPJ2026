"""RAC-Soft-NMS on raw, original-coordinate candidates. Preserve CSV order."""

import csv
import math
from bisect import bisect_right
from collections import defaultdict

from amia_data import META, NORMAL, rows
from amia_voc import iou


def reader_prior(training_ids):
    """Each reader box contributes its best overlap with a different reader."""
    by_image = defaultdict(list)
    ids = set(training_ids)
    for row in rows(META / "train.csv"):
        c = int(row["class_id"])
        if c == 14 or row["image_id"] not in ids:
            continue
        box = tuple(float(row[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
        by_image[row["image_id"], c].append((row["rad_id"], box))
    dist = [[] for _ in range(15)]
    for (_, c), boxes in by_image.items():
        for reader, box in boxes:
            overlap = max((iou(box, b) for other, b in boxes if other != reader), default=0.0)
            dist[c].append(overlap)
            dist[14].append(overlap)  # pooled reference, not a disease class
    for values in dist:
        values.sort()
    if len(dist[14]) != 24346 or any(not values for values in dist):
        raise ValueError("Unexpected training annotations for the reader prior")
    return dist


def survival(dist, u):
    return 1 - bisect_right(dist, u) / len(dist)


def gaussian(scores, overlaps, sigma):
    pending = list(range(len(scores)))
    q = scores.copy()
    while len(pending) > 1:
        winner = max(pending, key=q.__getitem__)
        pending.remove(winner)
        for j in pending:
            q[j] *= math.exp(-(overlaps[winner][j] ** 2) / sigma)
    # This rounding is part of the original CSV protocol, before ranking.
    return [float(f"{v:.8g}") for v in q]


def rescore(line, dist, params):
    if line == NORMAL:
        return line
    tokens = line.split()
    if not tokens or len(tokens) % 6 or len(tokens) > 6 * params["max_det"]:
        raise ValueError("Malformed PredictionString")
    groups = defaultdict(list)
    for j in range(0, len(tokens), 6):
        c = int(tokens[j])
        if not 0 <= c < 14 or not params["conf"] <= float(tokens[j + 1]) <= 1:
            raise ValueError("Expected raw class 0–13 candidates before Gaussian decay")
        groups[c].append(j)
    for c, idx in groups.items():
        boxes = [tuple(map(float, tokens[j + 2 : j + 6])) for j in idx]
        scores = [float(tokens[j + 1]) for j in idx]
        ov = [[0.0 if i == j else iou(a, b) for j, b in enumerate(boxes)] for i, a in enumerate(boxes)]
        q = gaussian(scores, ov, params["sigma"])
        order = sorted(range(len(q)), key=lambda i: -q[i])
        for rank, i in enumerate(order):
            support = sum(x * x for x in ov[i])
            u = max((ov[i][j] for j in order[:rank]), default=0.0)
            prior = math.exp(params["lambda"] * u**2 * (survival(dist[c], u) - survival(dist[14], u)))
            z = q[i] * (1 + support) ** params["alpha"] * prior
            tokens[idx[i] + 1] = f"{z / (1 + z):.8g}"
    return " ".join(tokens)


def postprocess(raw, target, dataset, split, params):
    prior = reader_prior(dataset.ids["train"])
    with target.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "PredictionString"])
        for image, row in zip(dataset.ids[split], rows(raw), strict=True):
            if image != row["image_id"]:
                raise ValueError(f"Wrong {split} order at {image}")
            writer.writerow([image, rescore(row["PredictionString"], prior, params)])

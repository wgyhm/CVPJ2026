"""E1000 Gaussian decay, applied to original-coordinate CSV scores only."""

import csv
import math
from collections import defaultdict

from amia_baseline import predict as predict_raw
from amia_data import NORMAL, rows
from amia_voc import iou


def decay(value):
    tokens = value.split()
    groups = defaultdict(list)
    for j in range(0, len(tokens), 6):
        c = int(tokens[j])
        if c != 14:
            groups[c].append(j)
    for order in groups.values():
        if len(order) < 2:
            continue
        boxes = {j: tuple(map(float, tokens[j + 2 : j + 6])) for j in order}
        scores = {j: float(tokens[j + 1]) for j in order}
        while order:
            first = max(order, key=scores.get)
            order.remove(first)
            for j in order:
                scores[j] *= math.exp(-2 * iou(boxes[first], boxes[j]) ** 2)
        for j, s in scores.items():
            tokens[j + 1] = f"{s:.8g}"
    return " ".join(tokens)


def selftest():
    line = "1 0.9 0 0 10 10 1 0.1 0 0 10 10 2 0.7 0 0 10 10"
    out = decay(line).split()
    assert len(out) == 18 and math.isclose(float(out[7]), 0.1 * math.exp(-2), rel_tol=1e-7)
    assert float(out[7]) < 0.017 and out[13] == "0.7" and decay(NORMAL) == NORMAL


def raw_path(output):
    return output.with_suffix(".raw.csv")


def predict(model, data, split, output, args, task):
    head = model.model.model[-1]
    assert head.stride.tolist() in ([8, 16, 32], [4, 8, 16, 32]) and args.conf == 0.017
    head.p2_selected = head.total_selected = 0

    def enable(predictor):
        head.track_topk = True

    model.add_callback("on_predict_batch_start", enable)
    predict_raw(model, data, split, raw_path(output), args, task)
    temp = output.with_suffix(".soft.tmp")
    with temp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "PredictionString"])
        for row in rows(raw_path(output)):
            writer.writerow([row["image_id"], decay(row["PredictionString"])])
    temp.replace(output)
    if head.nl == 3:
        return 0.0
    assert head.total_selected == 300 * len(data.ids[split]), head.total_selected
    return head.p2_selected / head.total_selected


def coverage(data, path):
    from diagnostics import box_short_side

    totals = defaultdict(int)
    hits = defaultdict(int)
    duplicates = 0

    def group(i, box):
        x = box_short_side(data, i, box) * 640 / 1024
        return (
            "le4"
            if x <= 4
            else "4_8"
            if x <= 8
            else "8_16"
            if x <= 16
            else "16_32"
            if x <= 32
            else "gt32"
        )

    for row in rows(path):
        i = row["image_id"]
        for _, box in data.boxes[i]:
            totals[group(i, box)] += 1
        seen = set()
        tokens = row["PredictionString"].split()
        for j in range(0, len(tokens), 6):
            box = tuple(map(float, tokens[j + 2 : j + 6]))
            overlap, idx = max(
                ((iou(box, b), -k) for k, (c, b) in enumerate(data.boxes[i]) if c == int(tokens[j])),
                default=(0, 0),
            )
            if overlap > 0.4:
                if idx in seen:
                    duplicates += 1
                else:
                    hits[group(i, data.boxes[i][-idx][1])] += 1
                    seen.add(idx)
    return {
        "duplicate_hits": duplicates,
        **{
            f"{key}_640_{band}": value
            for band, n in totals.items()
            for key, value in [("gt", n), ("hits", hits[band]), ("recall", hits[band] / n)]
        },
    }

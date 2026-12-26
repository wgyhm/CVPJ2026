"""Training probes and validation diagnostics."""

from amia_data import rows
from amia_voc import iou


def select_smoke_ids(data, split, limit):
    """Keep split boundaries and cover available classes before filling by ID."""
    ids = sorted(data.ids[split])
    if not limit:
        return ids
    selected = []
    for label in range(15):
        for image_id in ids:
            labels = {item[0] for item in data.boxes[image_id]} or {14}
            if label in labels:
                if image_id not in selected:
                    selected.append(image_id)
                break
    if len(selected) > limit:
        raise ValueError("The subset limit is too small to cover available classes")
    selected.extend(i for i in ids if i not in selected)
    return sorted(selected[:limit])


def box_short_side(data, image_id, box):
    w, h = data.sizes[image_id]
    return min((box[2] - box[0]) * 1024 / w, (box[3] - box[1]) * 1024 / h)


def diagnostics(data, predictions, threshold=16):

    small = {
        (i, k)
        for i in data.ids["val"]
        for k, (_, b) in enumerate(data.boxes[i])
        if box_short_side(data, i, b) < threshold
    }
    detected, normal_boxes = set(), 0
    for row in rows(predictions):
        image_id = row["image_id"]
        tokens = row["PredictionString"].split()
        ranked = sorted(
            [
                (float(tokens[n + 1]), int(tokens[n]), tuple(map(float, tokens[n + 2 : n + 6])))
                for n in range(0, len(tokens), 6)
            ],
            reverse=True,
        )
        matched = set()
        for score, label, box in ranked:
            if label == 14:
                continue
            if not data.boxes[image_id]:
                normal_boxes += 1
            targets = [(k, b) for k, (c, b) in enumerate(data.boxes[image_id]) if c == label]
            if targets:
                k, overlap = max(((k, iou(box, b)) for k, b in targets), key=lambda p: p[1])
                if overlap > 0.4 and k not in matched:
                    matched.add(k)
                    if (image_id, k) in small:
                        detected.add((image_id, k))
    normals = sum(not data.boxes[i] for i in data.ids["val"])
    return {
        "small_box_count": len(small),
        "small_box_hits": len(detected),
        "small_box_recall": len(detected) / len(small) if small else None,
        "normal_mean_abnormal_boxes": normal_boxes / normals,
        "threshold_1024": threshold,
        "confidence": 0.017,
        "iou_strictly_greater_than": 0.4,
    }

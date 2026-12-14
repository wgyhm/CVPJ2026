"""Fixed-val diagnostics and batch-one latency after a completed experiment."""

from collections import defaultdict
import json
from pathlib import Path
import time

from amia_checkpoint import write_json
from amia_data import NAMES, image_dir, rows
from amia_voc import iou


def diagnostics(data, predictions, threshold=16):
    from amia_iteration_p0 import box_short_side

    small = {(i, k) for i in data.ids["val"] for k, (_, b) in enumerate(data.boxes[i])
             if box_short_side(data, i, b) < threshold}
    detected, normal_boxes = set(), 0
    for row in rows(predictions):
        image_id = row["image_id"]
        tokens = row["PredictionString"].split()
        ranked = sorted([(float(tokens[n+1]), int(tokens[n]), tuple(map(float, tokens[n+2:n+6])))
                         for n in range(0, len(tokens), 6)], reverse=True)
        matched = set()
        for score, label, box in ranked:
            if label == 14:
                continue
            if not data.boxes[image_id]:
                normal_boxes += 1
            targets = [(k, b) for k, (c, b) in enumerate(data.boxes[image_id]) if c == label]
            if targets:
                k, overlap = max(((k, iou(box, b)) for k, b in targets), key=lambda p: p[1])
                if overlap > .4 and k not in matched:
                    matched.add(k)
                    if (image_id, k) in small:
                        detected.add((image_id, k))
    normals = sum(not data.boxes[i] for i in data.ids["val"])
    return {"small_box_count": len(small), "small_box_hits": len(detected),
            "small_box_recall": len(detected)/len(small) if small else None,
            "normal_mean_abnormal_boxes": normal_boxes/normals,
            "threshold_1024": threshold, "confidence": .017, "iou_strictly_greater_than": .4}


def summarize(run, data, task, imgsz, device, campaign_dir):
    from amia_model_task import load_detector
    import cv2
    import numpy as np
    import torch

    threshold = json.loads((campaign_dir / "p0-data.json").read_text())["small_box_threshold_1024"]
    best = json.loads((run / "best_model.json").read_text())
    reports = [json.loads(p.read_text()) for p in sorted((run / "val").glob("epoch*.json"))]
    scores = [r["score"] for r in reports]
    report = {"best": best, "best_diagnostics": diagnostics(data, run / "best_val_predictions.csv", threshold),
              "last": reports[-1], "last_diagnostics": diagnostics(data, run / "val/epoch080.csv", threshold),
              "milestones": {str(r["epoch"]): r["score"] for r in reports if r["epoch"] in {50, 60, 80}},
              "last_five": {"mean": float(np.mean(scores[-5:])), "min": min(scores[-5:]), "max": max(scores[-5:])},
              "first_50_best": max(scores[:50]), "last_30_best": max(scores[50:])}
    model = load_detector(run / "weights/best.pt", task)
    paths = [str(image_dir("val") / f"{i}.png") for i in sorted(data.ids["val"])[:64]]
    options = dict(imgsz=imgsz, conf=.017, batch=1, device=device, half=False,
                   verbose=False, save=False, **task.predict_options)
    for path in paths[:10]:
        model.predict(path, **options)
    latencies, decoded_latencies = [], []
    for path in paths:
        torch.cuda.synchronize(); start = time.perf_counter()
        model.predict(path, **options)
        torch.cuda.synchronize(); latencies.append((time.perf_counter()-start)*1000)
        image = cv2.imread(path)
        torch.cuda.synchronize(); start = time.perf_counter()
        model.predict(image, **options)
        torch.cuda.synchronize(); decoded_latencies.append((time.perf_counter()-start)*1000)
    report["latency"] = {"batch": 1, "precision": "FP32", "warmup": 10, "images": 64,
                          "including_decode_preprocess_postprocess_ms": float(np.mean(latencies)),
                          "excluding_decode_including_preprocess_postprocess_ms": float(np.mean(decoded_latencies)),
                          "gpu": torch.cuda.get_device_name(), "imgsz": imgsz}
    write_json(run / "iteration-results.json", report)

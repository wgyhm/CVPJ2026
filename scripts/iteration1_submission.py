"""Verify frozen best checkpoints and produce individually audited Kaggle CSVs."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from types import SimpleNamespace

from amia_data import Dataset, ROOT, NORMAL
from amia_iteration import configuration, digest
from amia_model_task import load_detector
from amia_baseline import predict
from amia_voc import evaluate
from amia_checkpoint import write_json

CAMPAIGN = "iteration1-scratch-20261206"
DESTINATION = ROOT / "outputs" / CAMPAIGN / "kaggle-best"


def validate_csv(path, data):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "PredictionString"]:
            raise ValueError("Unexpected submission columns")
        records = list(reader)
    if [r["image_id"] for r in records] != data.ids["test"] or len(records) != 6427:
        raise ValueError("Test IDs must match all 6427 official template IDs in order")
    boxes = normals = 0
    for record in records:
        value = record["PredictionString"]
        if value == NORMAL:
            normals += 1
            continue
        tokens = value.split()
        if not tokens or len(tokens) % 6 or len(tokens) // 6 > 300:
            raise ValueError("Invalid PredictionString length")
        w, h = data.sizes[record["image_id"]]
        for start in range(0, len(tokens), 6):
            label, score, x1, y1, x2, y2 = map(float, tokens[start:start + 6])
            if (not all(math.isfinite(v) for v in (label, score, x1, y1, x2, y2))
                    or label != int(label) or not 0 <= label < 14 or not 0 <= score <= 1
                    or not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h):
                raise ValueError("Invalid class, score, or original-image coordinates")
            boxes += 1
    return {"rows": len(records), "normal_images": normals, "abnormal_boxes": boxes,
            "sha256": digest(path), "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("B0", "M0", "M30", "F0", "V15", "R1024", "L640"))
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    identifier = args.experiment
    _, task, options = configuration(identifier)
    run = task.runs / f"{CAMPAIGN}-{identifier}"
    if not (run / "COMPLETE").is_file():
        raise RuntimeError("Training must finish and revalidate best before test inference")
    best = json.loads((run / "best_model.json").read_text())
    weights = run / "weights/best.pt"
    if not best.get("saved_checkpoint_revalidated") or digest(weights) != best["checkpoint_sha256"]:
        raise ValueError("Best checkpoint verification/hash mismatch")
    output = DESTINATION / identifier
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    csv_path = output / f"{identifier}-best-e{best['epoch']:03d}.csv"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing["checkpoint_sha256"] != digest(weights)
                or existing["submission"]["sha256"] != digest(csv_path)):
            raise ValueError("Existing verified output has changed")
        print(json.dumps(existing), flush=True)
        return
    data = Dataset.load()
    model = load_detector(weights, task)
    inference = SimpleNamespace(imgsz=options["imgsz"], batch=16, device=args.device, conf=.017)
    print(f"REVALIDATING {identifier} best_epoch={best['epoch']}", flush=True)
    val_csv = output / "best-val-recheck.csv"
    predict(model, data, "val", val_csv, inference, task)
    score = evaluate(data, val_csv)
    write_json(output / "best-val-recheck.json", score)
    if not math.isclose(score["mAP_0_14_IoU_gt_0.4"], best["score"], abs_tol=1e-7, rel_tol=0):
        raise ValueError("Best checkpoint no longer reproduces its selected val score")
    print(f"PREDICTING {identifier} test_images=6427", flush=True)
    predict(model, data, "test", csv_path, inference, task)
    verified = validate_csv(csv_path, data)
    if digest(weights) != best["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed during inference")
    manifest = {"experiment": identifier, "campaign": CAMPAIGN,
                "verified_utc": datetime.now(timezone.utc).isoformat(),
                "best_epoch": best["epoch"], "best_val_mAP15": best["score"],
                "checkpoint": str(weights.relative_to(ROOT)), "checkpoint_sha256": digest(weights),
                "initialization": "random; no pretrained weights", "imgsz": options["imgsz"],
                "inference_batch": 16, "conf": .017, "max_det": 300,
                "precision": "FP32 inference from saved best checkpoint", "tta": False,
                "val_recheck_passed": True, "csv": str(csv_path.relative_to(ROOT)),
                "submission": verified}
    write_json(manifest_path, manifest)
    print("SUBMISSION_READY " + json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()

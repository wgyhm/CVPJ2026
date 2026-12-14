"""Train and evaluate single-model AMIA 2026 detectors on the fixed project split."""

import argparse
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from amia_data import (
    Dataset, META, NAMES, NORMAL, ROOT, check_images, image_dir, local,
    prepare, read_annotations, read_ids, yolo_label,
)
from amia_voc import evaluate
from amia_model_task import LEGACY, load_detector


def load_yolo(weights):
    return load_detector(weights)


def original_box(xyxyn, size):
    w, h = size
    if not all(math.isfinite(v) for v in xyxyn):
        raise ValueError(f"Non-finite model box: {xyxyn}")
    return tuple(round(min(1.0, max(0.0, v)) * d) for v, d in zip(xyxyn, (w, h, w, h)))


def prediction_string(result, size):
    if result.boxes is None:
        return NORMAL
    boxes = result.boxes.cpu()
    tokens = []
    for label, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True):
        if not (label == int(label) and 0 <= label < len(NAMES) and 0 <= score <= 1):
            raise ValueError("Unexpected model class or confidence")
        x1, y1, x2, y2 = original_box(box, size)
        if x1 < x2 and y1 < y2:
            tokens.append(f"{int(label)} {score:.8g} {x1} {y1} {x2} {y2}")
    return " ".join(tokens) or NORMAL


def predict(model, data, split, output, args, task=LEGACY):
    if model.task != "detect" or tuple(model.names[i] for i in range(len(model.names))) != NAMES:
        raise ValueError("Inference requires a 14-class AMIA detector in official class order")
    ids = data.ids[split]
    check_images(split, ids)
    output = local(output)
    protected = (ROOT / "data" / name for name in ("raw", "extracted", "splits"))
    if output.suffix.lower() != ".csv" or any(output.is_relative_to(p) for p in protected):
        raise ValueError("Choose a .csv output outside the official data and split directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            writer = csv.writer(tmp)
            writer.writerow(("image_id", "PredictionString"))
            for start in range(0, len(ids), args.batch):
                batch = ids[start:start + args.batch]
                paths = [str(image_dir(split) / f"{i}.png") for i in batch]
                results = model.predict(paths, stream=True, imgsz=args.imgsz, conf=args.conf,
                                        device=args.device, verbose=False, save=False, augment=False,
                                        batch=len(batch), **task.predict_options)
                for image_id, result in zip(batch, results, strict=True):
                    if Path(result.path).stem != image_id:
                        raise ValueError(f"Unexpected prediction order at {image_id}")
                    writer.writerow((image_id, prediction_string(result, data.sizes[image_id])))
            tmp.flush()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{len(ids)} rows -> {output}")


def check_metadata(forward=False, task=LEGACY):
    sizes, boxes = read_annotations()
    test = read_ids(META / "sample_submission.csv")
    if set(boxes) & set(test) or boxes.keys() | set(test) != sizes.keys():
        raise ValueError("Training and template IDs do not partition img_size.csv")
    for image_id, targets in boxes.items():
        for label, box in targets:
            _, cx, cy, w, h = map(float, yolo_label(label, box, sizes[image_id]).split())
            coords = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            rebuilt = original_box(coords, sizes[image_id])
            if max(abs(a - b) for a, b in zip(box, rebuilt)) > 0.501:
                raise ValueError(f"Coordinate round trip failed for {image_id}")
    background = sum(not v for v in boxes.values())
    report = {
        "labeled_images": len(boxes), "background_images": background, "abnormal_images": len(boxes) - background,
        "distinct_boxes_round_tripped": sum(map(len, boxes.values())), "test_images": len(test),
    }
    if forward:
        sample = min((p for p in image_dir("train").glob("*.png") if boxes.get(p.stem)), default=None)
        if sample is None:
            raise FileNotFoundError("The forward check needs one labeled positive PNG from the training folder")
        detector = load_detector(task.checkpoint, task)
        import torch
        import ultralytics

        torch.manual_seed(42)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        model_type = detector.task_map["detect"]["model"]
        net = model_type(deepcopy(detector.model.yaml), ch=3, nc=len(NAMES), verbose=False)
        net.load(detector.model, verbose=False)
        net.names = dict(enumerate(NAMES))
        detector.model = net
        result = detector.predict(str(local(sample)), imgsz=640, conf=0.017, device="cpu",
                                  save=False, verbose=False, **task.predict_options)[0]
        if net.model[-1].nc != len(NAMES) or result.names != net.names:
            raise ValueError("The detection head must use AMIA's 14 classes")
        prediction_string(result, sizes[sample.stem])
        report["cpu_forward"] = {
            "model": task.title, "ultralytics": ultralytics.__version__, "network": model_type.__name__,
            "head": type(net.model[-1]).__name__, "image_id": sample.stem, "PNG_shape": list(result.orig_shape),
            "detection_classes": len(result.names), "optimizer_steps": 0,
        }
    print(json.dumps(report, indent=2))


def main(task=LEGACY):
    parser = argparse.ArgumentParser(description=f"AMIA 2026 · {task.title}. {__doc__}")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Check all CSV boxes and test template without a GPU or split")
    check.add_argument("--forward", action="store_true", help="Also run the initialized 14-class model on one CPU image")
    commands.add_parser("prepare", help="Build YOLO labels and image lists using the frozen project split")
    score = commands.add_parser("score", help="Score an existing validation prediction CSV")
    score.add_argument("predictions", type=Path)
    for name, help_text in {
        "train": f"Fit {task.title} on the fixed training split",
        "val": "Write validation predictions and compute VOC metrics",
        "predict": "Write the submission CSV in official test order",
    }.items():
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--weights", type=Path, required=name != "train", default=task.checkpoint)
        cmd.add_argument("--imgsz", type=int, default=640)
        cmd.add_argument("--batch", type=int, default=16 if name == "train" else 8)
        cmd.add_argument("--device", help="e.g. 0 or cpu (default: automatic)")
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=50)
            cmd.add_argument("--workers", type=int, default=2,
                             help="DataLoader workers; use 0 when long TMPDIR paths prevent Unix sockets")
            cmd.add_argument("--patience", type=int, default=0, help="Early stopping patience, 0 to run every epoch")
            cmd.add_argument("--name", help="New run directory name (existing runs are never overwritten)")
            cmd.add_argument("--selection-conf", type=float, default=0.017,
                             help="Prediction confidence for per-epoch competition VOC validation")
            cmd.add_argument("--metrics-log", type=Path, help="Write batch and epoch metrics to a new local JSONL file")
            cmd.add_argument("--continue-run", type=Path, help="Continue a completed stripped run from last.pt weights")
            cmd.add_argument("--continue-journal", type=Path, help="Completed source run's metrics JSONL")
            cmd.add_argument("--check-continuation", action="store_true",
                             help="Verify the source and print continuation metadata without training")
        else:
            cmd.add_argument("--conf", type=float, default=0.017)
            cmd.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        check_metadata(args.forward, task)
        return
    data = Dataset.load()
    if args.command == "prepare":
        print(prepare(data, task.prepared))
        return
    if args.command == "score":
        print(json.dumps(evaluate(data, args.predictions), indent=2))
        return
    if args.imgsz <= 0 or args.batch <= 0 or getattr(args, "epochs", 1) <= 0:
        parser.error("imgsz, batch and epochs must be positive")
    if getattr(args, "patience", 0) < 0:
        parser.error("patience must be nonnegative")
    if getattr(args, "workers", 0) < 0:
        parser.error("workers must be nonnegative")
    if not 0 <= getattr(args, "conf", 0) <= 1:
        parser.error("conf must be between 0 and 1")
    if not 0 <= getattr(args, "selection_conf", 0.017) <= 1:
        parser.error("selection-conf must be between 0 and 1")
    if getattr(args, "name", None) and (Path(args.name).name != args.name or args.name in (".", "..")):
        parser.error("name must be a single directory name")
    if args.command == "train" and "," in (args.device or ""):
        parser.error("Competition checkpoint selection uses one GPU per model; pass a single device")
    continuation = None
    if args.command == "train" and bool(args.continue_run) != bool(args.continue_journal):
        parser.error("--continue-run and --continue-journal must be supplied together")
    if args.command == "train" and args.check_continuation and not args.continue_run:
        parser.error("--check-continuation requires --continue-run and --continue-journal")
    weights = local(args.continue_run / "weights/last.pt" if args.command == "train" and args.continue_run
                    else args.weights)
    if not weights.is_file():
        parser.error(f"Missing checkpoint: {weights}")
    if args.command == "train":
        for split in ("train", "val"):
            check_images(split, data.ids[split])
        config = prepare(data, task.prepared)
        model = load_detector(weights, task)
        from amia_checkpoint import competition_trainer

        if args.continue_run:
            from amia_continuation import Continuation
            from amia_data import SPLITS

            if tuple(model.names.values()) != NAMES:
                raise ValueError("Continuation requires the trained 14-class AMIA head")
            continuation = Continuation.load(args.continue_run, args.continue_journal, model.ckpt,
                                             task, data, args, SPLITS)
            if args.check_continuation:
                print(json.dumps(continuation.metadata, indent=2))
                return
        trainer = competition_trainer(model.task_map["detect"]["trainer"], task, data, weights,
                                      args.selection_conf, continuation)
        if args.metrics_log is not None:
            from amia_training_metrics import attach_metrics

            attach_metrics(model, task, args.metrics_log, continuation)
        run_name = args.name or (f"yolov8s_{args.imgsz}" if task.legacy else f"train_{args.imgsz}_e{args.epochs}")
        train_options = dict(continuation.options) if continuation else {}
        train_options.update(trainer=trainer, data=str(config), imgsz=args.imgsz, batch=args.batch, epochs=args.epochs,
                             patience=args.patience, device=args.device, workers=args.workers, seed=42, deterministic=True,
                             close_mosaic=0, cache=False, amp=False, plots=False,
                             project=str(task.runs), name=run_name)
        model.train(**train_options)
        print(f"Competition VOC best checkpoint for val/predict: {model.trainer.best}")
    else:
        split = "val" if args.command == "val" else "test"
        filename = "val_predictions.csv" if split == "val" else "submission.csv"
        output = args.output or task.prediction_path(weights, filename)
        model = load_detector(weights, task)
        predict(model, data, split, output, args, task)
        if split == "val":
            print(json.dumps(evaluate(data, output), indent=2))


if __name__ == "__main__":
    main()

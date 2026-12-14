"""Bounded real-data setup check: one epoch, then a fresh-process full-state resume.

Uses the complete frozen split and a two-epoch learning-rate horizon. Outputs
are debugging evidence, not a formal baseline experiment. Run each phase in a
separate process; never replace an existing run or snapshot.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from amia_checkpoint import competition_trainer, write_json
from amia_data import Dataset, ROOT, SPLITS, check_images, local, prepare
from amia_model_task import TASKS, load_detector
from amia_resume import FullResume
from amia_training_metrics import attach_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "resume"))
    parser.add_argument("--model", required=True, choices=TASKS)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0,
                        help="0 avoids Unix socket path limits on deeply nested shared storage")
    parser.add_argument("--train-limit", type=int, default=0, help="0 for the full frozen split")
    parser.add_argument("--val-limit", type=int, default=0, help="0 for the full frozen split")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("name must be one directory component")
    task = TASKS[args.model]
    data = Dataset.load()
    if args.train_limit < 0 or args.val_limit < 0 or args.workers < 0:
        parser.error("subset limits and workers must be nonnegative")
    data.ids["train"] = select_smoke_ids(data, "train", args.train_limit)
    data.ids["val"] = select_smoke_ids(data, "val", args.val_limit)
    for split in ("train", "val"):
        check_images(split, data.ids[split])
    run_name = f"{args.name}-{args.phase}"
    journal = task.directory / "logs" / f"{run_name}.jsonl"
    snapshot = local(task.directory / "logs" / args.name / "snapshot")
    subset = bool(args.train_limit or args.val_limit)
    preparation = task.prepared / args.name if subset else task.prepared
    if (task.runs / run_name).exists() or journal.exists():
        raise FileExistsError("Use a new run name; existing evidence is preserved")
    continuation = None
    weights = task.checkpoint if args.phase == "initial" else snapshot / "last.pt"
    detector = load_detector(weights, task)
    if args.phase == "resume":
        membership = json.loads((snapshot / "data-selection.json").read_text())
        if any(membership[f"{s}_ids"] != data.ids[s] for s in ("train", "val")):
            raise ValueError("Resume must preserve the exact smoke-check image IDs")
        continuation = FullResume.load(
            snapshot, detector.ckpt, task, data,
            SimpleNamespace(epochs=2, imgsz=args.imgsz, batch=args.batch, selection_conf=0.017), SPLITS,
        )
    trainer = competition_trainer(
        detector.task_map["detect"]["trainer"], task, data, weights, 0.017, continuation,
    )
    attach_metrics(detector, task, journal, continuation)
    if args.phase == "initial":
        detector.add_callback("on_train_epoch_end", lambda t: setattr(t, "stop", True))
    options = dict(continuation.options) if continuation else {
        "optimizer": "AdamW", "lr0": round(0.002 * 5 / (4 + 14), 6), "momentum": 0.9,
    }
    options.update(
        trainer=trainer, data=str(prepare(data, preparation)), imgsz=args.imgsz,
        batch=args.batch, epochs=2, patience=0, device=str(args.device), workers=args.workers,
        seed=42, deterministic=True, close_mosaic=0, cache=False, amp=False, plots=False,
        project=str(task.runs), name=run_name,
    )
    detector.train(**options)
    run = local(Path(detector.trainer.save_dir))
    write_json(run / "data-selection.json", {
        "subset": subset, "train_ids": data.ids["train"], "val_ids": data.ids["val"],
        "source_split_sha256": {s: digest(SPLITS / f"{s}_ids.csv") for s in ("train", "val")},
    })
    selection = json.loads((run / "best_model.json").read_text())
    assert selection["saved_checkpoint_revalidated"]
    import torch

    checkpoint = torch.load(run / "weights/resume.pt", map_location="cpu", weights_only=False)
    expected_epoch = 0 if args.phase == "initial" else 1
    assert checkpoint["epoch"] == expected_epoch
    assert checkpoint["optimizer"]["state"] and checkpoint["updates"] > 0
    if args.phase == "initial":
        snapshot.mkdir(parents=True, exist_ok=False)
        sources = {
            "last.pt": run / "weights/resume.pt", "best.pt": run / "weights/best.pt",
            "best_model.json": run / "best_model.json", "metrics.jsonl": journal,
            "data-selection.json": run / "data-selection.json",
        }
        for name, source in sources.items():
            shutil.copyfile(source, snapshot / name)
        write_json(snapshot / "inspection.json", {
            "model": task.slug, "source_run": str(run.relative_to(ROOT)),
            "last_completed_epoch": 1,
            "sha256": {name: digest(snapshot / name) for name in sources},
        })
        (snapshot / "COMPLETE").write_text("verified full-state checkpoint\n")
    else:
        witness = json.loads((run / "workers/rank0.json").read_text())
        assert witness["optimizer_state_verified"] and witness["ema_state_verified"]
        progress = json.loads((run / "workers/rank0-progress.json").read_text())
        assert progress["epoch"] == 2 and progress["segment_optimizer_steps"] > 0
    write_json(run / "lifecycle-check.json", {
        "passed": True, "purpose": "environment smoke verification, not formal training",
        "phase": args.phase, "model": task.title, "epochs_completed": expected_epoch + 1,
        "subset": subset,
        "train_images": len(data.ids["train"]), "val_images": len(data.ids["val"]),
        "selection_score": selection["score"], "best_checkpoint_revalidated": True,
        "full_state_saved": True, "fresh_process_resume": args.phase == "resume",
    })
    (run / "COMPLETE").write_text("lifecycle phase verified\n")
    print(f"LIFECYCLE_OK {task.slug} {args.phase}", flush=True)


if __name__ == "__main__":
    main()

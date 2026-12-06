"""Explicit torchrun worker for verified full-state, single-node AMIA continuation."""

import argparse
import json
import os
from pathlib import Path

from amia_data import Dataset, NAMES, ROOT, SPLITS, check_images, local, prepare
from amia_distributed import cleanup, initialize, primary_call, world_size
from amia_model_task import TASKS, configure_runtime, load_detector
from amia_resume import FullResume


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TASKS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--devices", required=True, help="Physical GPU indices; one per torchrun worker")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Global batch, divided among GPUs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--selection-conf", type=float, default=0.017)
    parser.add_argument("--name", help="New run directory; required for training")
    parser.add_argument("--metrics-log", type=Path)
    parser.add_argument("--stop-after-epochs", type=int, default=0,
                        help="Bounded validation segment; keep original learning-rate horizon, 0 for full run")
    parser.add_argument("--check-resume", action="store_true", help="Verify snapshot only; do not initialize DDP or train")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if (not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices)
            or args.batch <= 0 or args.batch % len(devices) or args.imgsz <= 0 or args.epochs <= 0):
        parser.error("Use unique physical devices, positive sizes, and a global batch divisible by GPU count")
    if not args.check_resume and (not args.name or not args.metrics_log):
        parser.error("Training needs --name and --metrics-log")
    if args.stop_after_epochs < 0:
        parser.error("stop-after-epochs must be nonnegative")
    if args.name and (Path(args.name).name != args.name or args.name in (".", "..")):
        parser.error("name must be one new directory name")
    return args


def run(args, data=None, after_setup=None):
    task = TASKS[args.model]
    configure_runtime(task)
    snapshot = local(args.snapshot)
    if not args.check_resume:
        initialize(args.devices)
    try:
        data = data or Dataset.load()
        detector = load_detector(snapshot / "last.pt", task)
        if tuple(detector.names.values()) != NAMES:
            raise ValueError("Full-state continuation needs an AMIA head")
        continuation = FullResume.load(snapshot, detector.ckpt, task, data, args, SPLITS)
        if args.check_resume:
            print(json.dumps(continuation.metadata, indent=2))
            return
        from amia_checkpoint import competition_trainer
        from amia_training_metrics import attach_metrics

        def prepare_once():
            if local(task.runs / args.name).exists():
                raise FileExistsError("Choose a new run name; source runs are never overwritten")
            for split in ("train", "val"):
                check_images(split, data.ids[split])
            return str(prepare(data, task.prepared))

        config = primary_call(prepare_once)
        trainer = competition_trainer(detector.task_map["detect"]["trainer"], task, data,
                                      continuation.weights, args.selection_conf, continuation)
        limit = getattr(args, "stop_after_epochs", 0)
        continuation.metadata["planned_segment_epochs"] = limit or args.epochs - continuation.completed
        continuation.metadata["bounded_validation_segment"] = bool(limit)
        attach_metrics(detector, task, args.metrics_log, continuation)
        if limit:
            final_epoch = continuation.completed + limit - 1
            detector.add_callback("on_train_epoch_end", lambda t: setattr(t, "stop", t.stop or t.epoch >= final_epoch))
        if after_setup:
            after_setup(detector)
        options = dict(continuation.options)
        options.update(trainer=trainer, data=config, imgsz=args.imgsz, batch=args.batch, epochs=args.epochs,
                       patience=0, device=args.devices, workers=args.workers, seed=42, deterministic=True,
                       close_mosaic=0, cache=False, amp=False, plots=False,
                       project=str(task.runs), name=args.name)
        detector.train(**options)
        return detector
    finally:
        if not args.check_resume:
            cleanup()


if __name__ == "__main__":
    run(arguments())

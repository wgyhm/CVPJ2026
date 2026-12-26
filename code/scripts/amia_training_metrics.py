"""Record scalar metrics without putting a network client in the training process."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from amia_data import ROOT, local
from amia_distributed import primary, world_size


def attach_metrics(model, task, path, continuation=None):
    if not primary():
        return
    path = local(path)
    if path.suffix != ".jsonl" or not path.is_relative_to(task.directory / "logs"):
        raise ValueError(f"Choose a new .jsonl under {task.directory}/logs")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    prior_batches = continuation.batches if continuation else 0
    prior_updates = continuation.updates if continuation else 0
    batches, updates = prior_batches, prior_updates
    last_epoch = -1

    def write(event, trainer, metrics=None, **data):
        record = {
            "time": datetime.now(UTC).isoformat(),
            "event": event,
            "batch": batches,
            "epoch": getattr(trainer, "epoch", trainer.start_epoch) + 1,
            "optimizer_steps": updates,
            "metrics": metrics or {},
            **data,
            "segment_batches": batches - prior_batches,
            "segment_optimizer_steps": updates - prior_updates,
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def optimizer_step(*_):
        nonlocal updates
        updates += 1

    def start(trainer):
        from paper16_checkpoint import SELECTION_KEY

        gpu = {}
        if getattr(trainer.device, "type", None) == "cuda":
            import torch

            properties = torch.cuda.get_device_properties(trainer.device)
            gpu = {
                "uuid": str(properties.uuid),
                "name": properties.name,
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "allocated_MiB": torch.cuda.memory_allocated(trainer.device) / 2**20,
            }
        trainer.optimizer.register_step_post_hook(optimizer_step)
        write(
            "start",
            trainer,
            model=task.title,
            batches_per_epoch=len(trainer.train_loader),
            run_dir=str(Path(trainer.save_dir).relative_to(ROOT)),
            device=str(trainer.device),
            epochs=trainer.epochs,
            batch_size=trainer.batch_size,
            gpu=gpu,
            config={
                "model": task.title,
                "ultralytics": task.version,
                "seed": trainer.args.seed,
                "imgsz": trainer.args.imgsz,
                "epochs": trainer.epochs,
                "batch": trainer.batch_size,
                "patience": trainer.args.patience,
                "amp": trainer.args.amp,
                "train_images": len(trainer.train_loader.dataset),
                "val_images": len(trainer.test_loader.dataset),
                "selection_metric": SELECTION_KEY,
                "selection_conf": getattr(trainer, "selection_conf", 0.017),
                "run_dir": str(Path(trainer.save_dir).relative_to(ROOT)),
                "world_size": world_size(),
                "per_device_batch": trainer.batch_size // world_size(),
                **(continuation.metadata if continuation else {}),
            },
        )

    def batch(trainer):
        nonlocal batches
        batches += 1
        if batches - prior_batches in (1, 5) or batches % 25 == 0:
            metrics = trainer.label_loss_items(trainer.tloss, prefix="batch")
            metrics["batch/lr"] = float(trainer.optimizer.param_groups[0]["lr"])
            write("batch", trainer, metrics)

    def epoch(trainer):
        nonlocal last_epoch
        if trainer.epoch != last_epoch:
            last_epoch = trainer.epoch
            metrics = {**trainer.label_loss_items(trainer.tloss), **trainer.metrics, **trainer.lr}
            write("epoch", trainer, {k: float(v) for k, v in metrics.items()})

    model.add_callback("on_train_start", start)
    model.add_callback("on_train_batch_end", batch)
    model.add_callback("on_fit_epoch_end", epoch)
    model.add_callback("on_train_end", lambda trainer: write("end", trainer))

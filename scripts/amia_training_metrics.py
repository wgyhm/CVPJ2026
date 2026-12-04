"""Record scalar metrics without putting a network client in the training process."""

from datetime import datetime, timezone
import json
from pathlib import Path

from amia_data import ROOT, local


def attach_metrics(model, task, path):
    path = local(path)
    if path.suffix != ".jsonl" or not path.is_relative_to(task.directory / "logs"):
        raise ValueError(f"Choose a new .jsonl under {task.directory}/logs")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    batches = updates = 0
    last_epoch = -1

    def write(event, trainer, metrics=None, **data):
        record = {
            "time": datetime.now(timezone.utc).isoformat(), "event": event, "batch": batches,
            "epoch": getattr(trainer, "epoch", trainer.start_epoch) + 1,
            "optimizer_steps": updates, "metrics": metrics or {}, **data,
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def optimizer_step(*_):
        nonlocal updates
        updates += 1

    def start(trainer):
        trainer.optimizer.register_step_post_hook(optimizer_step)
        write("start", trainer, model=task.title, batches_per_epoch=len(trainer.train_loader),
              run_dir=str(Path(trainer.save_dir).relative_to(ROOT)), device=str(trainer.device),
              epochs=trainer.epochs, batch_size=trainer.batch_size)

    def batch(trainer):
        nonlocal batches
        batches += 1
        if batches in (1, 5) or batches % 25 == 0:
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

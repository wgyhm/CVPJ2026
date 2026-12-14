"""Frozen YOLO26 first-iteration experiments; one process and one GPU per run."""

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from amia_checkpoint import competition_trainer, write_json
from amia_data import Dataset, NAMES, ROOT, SPLITS, local, prepare
from amia_model_task import TASKS, load_detector
from amia_training_metrics import attach_metrics

CONFIG = ROOT / "configs/yolo26-iteration1.json"
ALLOWED = {
    "epochs", "seed", "patience", "imgsz", "batch", "amp", "nbs", "workers",
    "optimizer", "lr0", "momentum", "lrf", "weight_decay", "warmup_epochs",
    "warmup_bias_lr", "warmup_momentum", "cos_lr", "mosaic", "close_mosaic",
    "fliplr", "hsv_h", "hsv_s", "hsv_v", "scale", "translate", "flipud",
    "degrees", "shear", "perspective", "mixup", "copy_paste", "cutmix",
    "deterministic", "cache", "plots", "pretrained",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def configuration(experiment):
    config = json.loads(CONFIG.read_text())
    override = dict(config["experiments"][experiment])
    scale = override.pop("model_scale", "s")
    options = {**config["base"], **override}
    if set(options) - ALLOWED or scale not in {"s", "l"}:
        raise ValueError("Unknown experiment field or model scale")
    if options["epochs"] != 80 or options["amp"] or options["patience"] != 0:
        raise ValueError("This campaign requires 80 full epochs, FP32, no early stopping")
    if options["optimizer"] != "MuSGD" or options["workers"] != 0:
        raise ValueError("Use the frozen optimizer and single-process data loader")
    if options.get("pretrained") is not False:
        raise ValueError("User requires random initialization without pretrained weights")
    task = replace(TASKS["yolo26"], title=f"YOLO26{scale}",
                   checkpoint=ROOT / f"configs/architectures/yolo26{scale}.yaml")
    return config, task, options


def atomic_torch_save(value, path):
    import torch

    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def full_state(trainer):
    """Preserve unquantized training state separately from inference checkpoints."""
    import numpy as np
    import torch

    dataset = trainer.train_loader.dataset
    return {
        "epoch": trainer.epoch, "train_args": vars(trainer.args),
        "model": {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()},
        "ema": {k: v.detach().cpu().clone() for k, v in trainer.ema.ema.state_dict().items()},
        "optimizer": deepcopy(trainer.optimizer.state_dict()),
        "scheduler": trainer.scheduler.state_dict(), "scaler": trainer.scaler.state_dict(),
        "ema_updates": trainer.ema.updates, "best_fitness": trainer.best_fitness,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        "loader_generator": trainer.train_loader.generator.get_state(),
        "dataset_buffer": list(getattr(dataset, "buffer", [])),
        "mosaic_probability": mosaic_probability(dataset),
        "gradients": {n: p.grad.detach().cpu().clone() for n, p in trainer.model.named_parameters()
                      if p.grad is not None},
        "restore_note": "Epoch-boundary state; no automatic restart. Validate sampler/accumulation replay before claiming exact continuation.",
    }


def mosaic_probability(dataset):
    def walk(transform):
        values = [float(transform.p)] if type(transform).__name__ == "Mosaic" else []
        for child in getattr(transform, "transforms", []):
            values.extend(walk(child))
        child = getattr(transform, "pre_transform", None)
        if child is not None:
            values.extend(walk(child))
        return values

    return max(walk(dataset.transforms), default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--device", default="0")
    parser.add_argument("--probe", action="store_true", help="32 train/32 val, one epoch, debug only")
    parser.add_argument("--probe-tag", default="p0-v3", help="Separate evidence for revised debug probes")
    args = parser.parse_args()
    config, task, options = configuration(args.experiment)
    data = Dataset.load()
    if not args.probe and [len(data.ids[s]) for s in ("train", "val")] != [6858, 1715]:
        raise ValueError("Unexpected frozen split size")
    campaign_dir = ROOT / "experiments" / config["campaign"]
    if not args.probe:
        p0 = json.loads((campaign_dir / "p0-approved.json").read_text())
        if p0["config_sha256"] != digest(CONFIG) or p0["architectures"][task.checkpoint.name] != digest(task.checkpoint):
            raise ValueError("Configuration/architecture changed after P0")
        for relative, checksum in p0["code_sha256"].items():
            if digest(ROOT / relative) != checksum:
                raise ValueError(f"Frozen source changed: {relative}")
    if args.probe:
        from smoke_amia_lifecycle import select_smoke_ids

        for split in ("train", "val"):
            data.ids[split] = select_smoke_ids(data, split, 32)
    if not args.probe_tag.isalnum() and not all(c.isalnum() or c == "-" for c in args.probe_tag):
        raise ValueError("Invalid probe tag")
    prefix = f"{args.probe_tag}-" if args.probe else ""
    name = f"{config['campaign']}-{prefix}{args.experiment}"
    run = task.runs / name
    journal = task.directory / "logs" / config["campaign"] / f"{prefix}{args.experiment}.jsonl"
    if run.exists() or journal.exists():
        raise FileExistsError(f"Refusing to replace existing experiment {name}")
    detector = load_detector(task.checkpoint, task)
    if detector.ckpt:
        raise ValueError("Scratch training must construct the architecture without loading a checkpoint")
    import numpy as np
    import torch

    base = competition_trainer(detector.task_map["detect"]["trainer"], task, data, task.checkpoint, 0.017)

    class IterationTrainer(base):
        def _handle_nan_recovery(self, epoch):
            if not torch.isfinite(self.loss).all() or not math.isfinite(float(self.fitness)):
                raise FloatingPointError("Non-finite training loss/fitness; preserve evidence and stop")
            return False

        def _close_dataloader_mosaic(self):
            super()._close_dataloader_mosaic()
            write_json(Path(self.save_dir) / "mosaic-closed.json", {
                "epoch": self.epoch + 1, "mosaic_probability": mosaic_probability(self.train_loader.dataset),
                "close_mosaic": self.args.close_mosaic,
            })
            from amia_iteration_p0 import preview_dataset

            state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            preview_dataset(deepcopy(self.train_loader.dataset), Path(self.save_dir) / "mosaic-close-preview")
            random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
            torch.cuda.set_rng_state_all(state[3])

    attach_metrics(detector, task, journal)
    started = time.monotonic()
    epoch_started = started

    def on_start(trainer):
        if type(trainer.optimizer).__name__ != "MuSGD" or trainer.amp or trainer.model.model[-1].nc != 14:
            raise ValueError("Model head/optimizer/precision does not match the experiment")
        torch.cuda.reset_peak_memory_stats(trainer.device)
        initial_hash = hashlib.sha256()
        for key, value in trainer.model.state_dict().items():
            initial_hash.update(key.encode())
            initial_hash.update(value.detach().cpu().numpy().tobytes())
        if trainer.args.pretrained is not False:
            raise ValueError("Pretrained initialization is forbidden for this campaign")
        if not args.probe and initial_hash.hexdigest() != p0["initial_states"][task.title]:
            raise ValueError("Random initialization differs from the frozen seed42 probe")
        write_json(run / "resolved.json", {
            "experiment": args.experiment, "probe": args.probe,
            "source_revision": config["source_revision"], "config_sha256": digest(CONFIG),
            "args": vars(trainer.args), "model": task.title, "head_classes": 14,
            "parameters": sum(p.numel() for p in trainer.model.parameters()),
            "initialization": "random", "pretrained": False,
            "architecture_sha256": digest(task.checkpoint), "initial_state_sha256": initial_hash.hexdigest(),
            "torch": torch.__version__,
            "ultralytics": task.version, "optimizer": type(trainer.optimizer).__name__,
            "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in trainer.optimizer.param_groups],
            "gpu": torch.cuda.get_device_name(trainer.device),
            "gpu_uuid": str(torch.cuda.get_device_properties(trainer.device).uuid),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "split_sha256": {s: digest(SPLITS / f"{s}_ids.csv") for s in ("train", "val", "test")},
            "train_images": len(data.ids["train"]), "val_images": len(data.ids["val"]),
            "started_utc": datetime.now(timezone.utc).isoformat(),
        })

    def on_batch(trainer):
        if not torch.isfinite(trainer.loss).all():
            raise FloatingPointError("Non-finite batch loss")

    saved_epoch = -1

    def on_epoch(trainer):
        nonlocal epoch_started, saved_epoch
        if saved_epoch == trainer.epoch:
            return
        saved_epoch = trainer.epoch
        now = time.monotonic()
        # This file is independent of native FP16 inference weights and optimizer stripping.
        state_path = run / "weights/full-state.pt"
        atomic_torch_save(full_state(trainer), state_path)
        write_json(run / "weights/full-state-complete.json", {
            "epoch": trainer.epoch + 1, "sha256": digest(state_path),
            "optimizer": "MuSGD", "model_and_optimizer_precision": "original FP32",
            "scheduler_rng_saved": True,
        })
        record = {
            "epoch": trainer.epoch + 1, "elapsed_seconds": now - started,
            "epoch_seconds": now - epoch_started,
            "peak_allocated_GiB": torch.cuda.max_memory_allocated(trainer.device) / 2**30,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved(trainer.device) / 2**30,
            "lr_groups": [g["lr"] for g in trainer.optimizer.param_groups],
            "mosaic_probability": mosaic_probability(trainer.train_loader.dataset),
        }
        with (run / "costs.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        epoch_started = time.monotonic()

    detector.add_callback("on_train_start", on_start)
    detector.add_callback("on_train_batch_end", on_batch)
    detector.add_callback("on_fit_epoch_end", on_epoch)
    if args.probe:
        detector.add_callback("on_train_epoch_end", lambda t: setattr(t, "stop", True))
    prepared = prepare(data, task.prepared / config["campaign"] / f"{prefix}{args.experiment}")
    detector.train(trainer=IterationTrainer, data=str(prepared), device=args.device,
                   project=str(task.runs), name=name, **options)
    selected = json.loads((run / "best_model.json").read_text())
    if not selected["saved_checkpoint_revalidated"]:
        raise RuntimeError("Best checkpoint was not verified")
    if not args.probe and detector.trainer.epoch + 1 != 80:
        raise RuntimeError("Experiment ended before 80 epochs")
    from amia_iteration_results import summarize

    if not args.probe:
        summarize(run, data, task, options["imgsz"], args.device, campaign_dir)
    write_json(run / "completion.json", {
        "experiment": args.experiment, "probe": args.probe,
        "epochs": detector.trainer.epoch + 1, "elapsed_seconds": time.monotonic() - started,
        "best_epoch": selected["epoch"], "best_score": selected["score"],
        "peak_allocated_GiB": torch.cuda.max_memory_allocated(detector.trainer.device) / 2**30,
    })
    (run / "COMPLETE").write_text("verified debug probe\n" if args.probe else "verified 80-epoch experiment\n")
    print(f"ITERATION_OK {args.experiment} probe={args.probe}", flush=True)


if __name__ == "__main__":
    main()

"""DASF-Net training from scratch on the fixed AMIA split."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from amia_data import prepare
from amia_iteration import atomic_torch_save, full_state
from amia_model_task import load_detector
from amia_training_metrics import attach_metrics
from iteration2_augment import install
from iteration3_augment import clean_transforms, transform_inventory
from paper16_checkpoint import competition_trainer, write_json
from paper16_data import (
    CONFIG,
    digest,
    load_subset,
    normalization,
    subset_path,
    training_data,
)


def state_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(experiment="E1200")
    parser.add_argument("--device", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--probe-full", action="store_true", help="Use full 6858/1715 data for the debug run"
    )
    parser.add_argument("--probe-epochs", type=int, default=3)
    parser.add_argument("--tag", default="p0")
    args = parser.parse_args()
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Use a single GPU process for E1200")
    cpu_probe = args.device == "cpu" and args.probe and not args.probe_full
    if (not args.device.isdigit() and not cpu_probe) or not args.tag.isalnum():
        parser.error("Use one numeric CUDA device and an alphanumeric probe tag")
    config = json.loads(CONFIG.read_text())
    variant = config["experiments"][args.experiment]
    options = {**config["base"], **variant}
    if args.probe_full and not args.probe:
        raise ValueError("--probe-full requires --probe")
    if not 1 <= args.probe_epochs <= 3:
        raise ValueError("Debug budget must be1..3 epochs inside the fixed160 schedule")
    if options["pretrained"] is not False or options["amp"] or options["epochs"] != 160:
        raise ValueError("Scratch/FP32/160-epoch contract violated")
    from prepare import prepare_split

    prepare_split()
    data = load_subset()
    from diagnostics import select_smoke_ids

    if args.probe and not args.probe_full:
        data.ids = dict(data.ids)
        for s in ("train", "val"):
            data.ids[s] = select_smoke_ids(data, s, 64)
    from paper16_data import model_task

    task = model_task(args.experiment)
    prefix = f"{args.tag}-" if args.probe else ""
    name = f"{config['campaign']}-{prefix}{args.experiment}"
    run = task.runs / name
    journal = task.directory / "logs" / config["campaign"] / f"{prefix}{args.experiment}.jsonl"
    if run.exists() or journal.exists():
        raise FileExistsError(f"Preserve existing run {name}")
    model = load_detector(task.checkpoint, task)
    if model.ckpt:
        raise ValueError("Pretrained checkpoint loaded")
    ipc = Path(".cache/mp") / f"pa-{args.experiment}-{os.getpid()}-{time.time_ns() % 100000}"
    ipc.mkdir(parents=True, exist_ok=False)
    mp.current_process()._config["tempdir"] = str(ipc)
    import numpy as np
    import torch

    control = mp.Array("d", [1, options["mosaic"]], lock=True)
    audit = mp.Array("d", 162 * 4, lock=True)
    base = competition_trainer(model.task_map["detect"]["trainer"], task, data, task.checkpoint, 0.017)
    from diagnostics import diagnostics

    prepared = prepare(
        training_data(data, args.experiment),
        task.prepared
        / config["campaign"]
        / ("probe-" + args.tag + "-" + args.experiment if args.probe else "formal-" + args.experiment),
    )
    clean_data = deepcopy(data)
    clean_data.ids["val"] = select_smoke_ids(data, "train", 64)
    clean_config = prepare(
        clean_data, task.prepared / config["campaign"] / f"clean-{prefix}{args.experiment}"
    )
    clean_val_list = clean_config.parent / "val.txt"

    from paper16_schedule import FlatCosineMixin

    class Trainer(FlatCosineMixin, base):
        lr_experiment = args.experiment

        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is not None:
                raise ValueError("No trained initialization is allowed")
            from paper16_models import build_model

            return build_model(cfg, self.data["nc"], self.data["channels"], args.experiment, verbose)

        def build_dataset(self, img_path, mode="val", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                clean_transforms(dataset.transforms)
                dataset.i3_transform_inventory = transform_inventory(dataset.transforms)
                if install(dataset.transforms, control, audit) != 1:
                    raise ValueError("Expected exactly one worker-visible Mosaic transform")
                from paper16_augment import attach

                attach(
                    dataset, args.experiment, control, ("probe-" + args.tag) if args.probe else "formal"
                )
                dataset.i3_transform_inventory = transform_inventory(dataset.transforms)
            return dataset

        def preprocess_batch(self, batch):
            numeric = batch.pop("p2_audit", None)
            if numeric is not None and hasattr(self, "area_counts"):
                self.area_counts += numeric.numpy()
            stats = batch.pop("paper16_stats", None)
            if stats is not None and hasattr(self, "crop_epoch_stats"):
                self.crop_epoch_stats += stats.numpy()
            sources = batch.pop("paper16_source_stats", None)
            if sources is not None and hasattr(self, "source_epoch_stats"):
                self.source_epoch_stats += sources.numpy()
            return super().preprocess_batch(batch)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            return super().get_dataloader(dataset_path, 8 if mode == "val" else batch_size, rank, mode)

        def validate(self):
            started = time.monotonic()
            result = super().validate()
            self.i3_validation_seconds = time.monotonic() - started
            return result

        def save_model(self):
            started = time.monotonic()
            result = super().save_model()
            self.i3_checkpoint_seconds = time.monotonic() - started
            return result

        def revalidate_best(self):
            original = self.batch_size
            self.batch_size = 8
            try:
                return super().revalidate_best()
            finally:
                self.batch_size = original

        def _handle_nan_recovery(self, epoch):
            if not torch.isfinite(self.loss).all() or not math.isfinite(float(self.fitness)):
                raise FloatingPointError(
                    "Non-finite training state; preserve evidence, no automatic recovery"
                )
            return False

        def competition_validate(self, metrics, native_fitness, previous_best):
            original_batch = self.batch_size
            self.batch_size = 8
            try:
                values, fitness, best = super().competition_validate(
                    metrics, native_fitness, previous_best
                )
            finally:
                self.batch_size = original_batch
            self.competition_selection.update(
                split_sha256=hashlib.sha256(("\n".join(data.ids["val"]) + "\n").encode()).hexdigest(),
                subset_manifest_sha256=digest(subset_path()),
                selection_batch=8,
            )
            output = Path(self.save_dir) / "val" / f"epoch{self.epoch + 1:03d}.csv"
            d = diagnostics(data, output)
            from paper16_soft import coverage

            d.update(coverage(data, output))
            self.competition_selection["diagnostics"] = d
            write_json(output.with_suffix(".json"), self.competition_selection)
            values.update({f"competition/{k}": v for k, v in d.items() if isinstance(v, (int, float))})
            return values, fitness, best

    start = time.monotonic()
    previous_epoch = start
    saved_epoch = -1
    clean_loader = None
    initial_hash = None

    def on_start(t):
        nonlocal clean_loader, initial_hash
        if t.args.pretrained is not False or t.args.resume or t.model.model[-1].nc != 14:
            raise ValueError("Invalid scratch initialization")
        if type(t.optimizer).__name__ != "MuSGD":
            raise ValueError("Unexpected optimizer")
        assert (t.model.input_mean, t.model.input_std) == normalization(args.experiment)
        assert t.accumulate == max(round(options["nbs"] / options["batch"]), 1) and all(
            g["momentum"] == 0.9 for g in t.optimizer.param_groups
        )
        initial_hash = state_hash(t.model)
        assert t.model.paper16_init == {"kind": "random", "transferred_tensors": 0}
        if initial_hash != config["initial_sha256"]:
            raise ValueError("Initial state differs from E1200")
        # Independent validation-mode loader; no augmentation, no optimizer or BN updates.
        original_workers = t.args.workers
        t.args.workers = 0
        try:
            clean_loader = t.get_dataloader(str(clean_val_list), batch_size=8, rank=-1, mode="val")
        finally:
            t.args.workers = original_workers
        if not cpu_probe:
            torch.cuda.reset_peak_memory_stats(t.device)
        write_json(
            run / "resolved.json",
            {
                "experiment": args.experiment,
                "probe": args.probe,
                "schedule": config["schedule"][args.experiment],
                "baseline": config["baseline"][args.experiment],
                "args": vars(t.args),
                "model": task.title,
                "input_normalization": {"mean": t.model.input_mean, "std": t.model.input_std},
                "train_labels": "raw",
                "initialization": t.model.paper16_init["kind"],
                "initialization_audit": t.model.paper16_init,
                "pretrained": False,
                "head_classes": 14,
                "config_sha256": digest(CONFIG),
                "architecture_sha256": digest(task.checkpoint),
                "base_initial_state_sha256": hashlib.sha256(
                    b"".join(
                        k.encode() + v.detach().cpu().numpy().tobytes()
                        for k, v in t.model.state_dict().items()
                        if k.startswith("model.")
                    )
                ).hexdigest(),
                "initial_state_sha256": initial_hash,
                "subset_sha256": digest(subset_path()),
                "train_images": len(data.ids["train"]),
                "val_images": len(data.ids["val"]),
                "optimizer": type(t.optimizer).__name__,
                "optimizer_groups": [
                    {k: v for k, v in g.items() if k != "params"} for g in t.optimizer.param_groups
                ],
                "gpu": None if cpu_probe else torch.cuda.get_device_name(t.device),
                "gpu_uuid": None if cpu_probe else str(torch.cuda.get_device_properties(t.device).uuid),
                "started_utc": datetime.now(UTC).isoformat(),
                "torch": torch.__version__,
                "ultralytics": task.version,
                "clean_loss_protocol": "EMA FP32 eval, fresh fixed initial criterion per evaluation, no augmentation; image-weighted batch means",
                "clean_train_ids": clean_data.ids["val"],
                "probe_full": args.probe_full,
                "transforms": t.train_loader.dataset.i3_transform_inventory,
                "validation_batch": 8,
                "factors": config["factors"][args.experiment],
                "module_kind": config["modules"][args.experiment],
                "crop": config["crop"].get(args.experiment),
                "loss_items_protocol": "one2one items; diagnostics/online records actual weighted per-image objective and both branches",
            },
        )

    def on_epoch_start(t):
        t.area_counts = np.zeros(4, np.int64)
        t.pos_counts = {}
        t.i3_epoch_started = time.monotonic()
        t.crop_epoch_stats = np.zeros((14, 4), np.float64)
        t.source_epoch_stats = np.zeros(5, np.float64)
        t.loss_diagnostic_sums = {k: 0.0 for k in ("images", "objective", "one2many", "one2one")}
        logical = t.epoch + 1
        # Flush prefetched batches before switching schedules; all four groups use this same loader lifecycle.
        iterator = t.train_loader.iterator
        if hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        p = options["mosaic"]
        with control.get_lock():
            control[:] = [logical, p]
        t.train_loader.reset()
        t.i2_logical_epoch = logical
        t.i2_mosaic_p = p

    def evaluate_clean(t, loader):
        ema = t.ema.ema
        old_criterion = getattr(ema, "criterion", None)
        ema.eval()
        ema.criterion = ema.init_criterion()
        total, count = None, 0
        try:
            with torch.no_grad():
                for batch in loader:
                    batch = {
                        k: v.to(t.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
                    }
                    batch["img"] = batch["img"].float() / 255
                    _, values = ema.loss(batch, ema(batch["img"]))
                    n = len(batch["img"])
                    total = values.detach() * n if total is None else total + values.detach() * n
                    count += n
            if count == 0 or not torch.isfinite(total).all():
                raise ValueError("Invalid fixed-protocol clean loss")
            return (total / count).cpu().tolist()
        finally:
            ema.criterion = old_criterion

    def on_metrics(t):
        if t.epoch == saved_epoch:
            return
        for key in ("objective", "one2many", "one2one"):
            t.metrics["diagnostics/online/" + key] = (
                t.loss_diagnostic_sums[key] / t.loss_diagnostic_sums["images"]
            )
        t.metrics["augmentation/mosaic_probability"] = t.i2_mosaic_p
        row = t.i2_logical_epoch * 4
        with audit.get_lock():
            calls, p_sum, p_last, _pid = audit[row : row + 4]
        if calls == 0 or abs(p_sum / calls - t.i2_mosaic_p) > 1e-8 or p_last != t.i2_mosaic_p:
            raise ValueError("Data workers did not apply the planned Mosaic probability")
        t.metrics["augmentation/worker_calls"] = calls
        t.metrics["augmentation/worker_probability"] = p_sum / calls
        if args.probe or t.epoch == 0 or (t.epoch + 1) % 5 == 0:
            rng = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all(),
            )
            try:
                for name, loader in (("train", clean_loader), ("val", t.test_loader)):
                    for key, value in zip(t.loss_names, evaluate_clean(t, loader), strict=True):
                        t.metrics[f"clean/{name}/{key}"] = float(value)
            finally:
                random.setstate(rng[0])
                np.random.set_state(rng[1])
                torch.set_rng_state(rng[2])
                torch.cuda.set_rng_state_all(rng[3])

    def on_epoch_end(t):
        t.i3_training_seconds = time.monotonic() - t.i3_epoch_started
        if args.probe and t.epoch >= args.probe_epochs - 1:
            t.stop = True

    def on_batch(t):
        diagnostic = t.model.criterion.last_diagnostic
        for branch in ("one2one", "one2many"):
            vec = getattr(t.model.criterion, branch).assigner.last_counts
            t.pos_counts[branch] = t.pos_counts.get(branch, 0) + vec
        count = diagnostic["images"]
        t.loss_diagnostic_sums["images"] += count
        for key in ("objective", "one2many", "one2one"):
            t.loss_diagnostic_sums[key] += count * diagnostic[key]
        if not torch.isfinite(t.loss).all():
            raise FloatingPointError("Non-finite batch loss")

    def save_state(t):
        nonlocal saved_epoch, previous_epoch
        if saved_epoch == t.epoch:
            return
        saved_epoch = t.epoch
        state = full_state(t)
        state["paper16_identity"] = {
            "experiment": args.experiment,
            "config_sha256": digest(CONFIG),
            "run": name,
            "best_raw": getattr(t, "best_raw", None),
        }
        state["mosaic_probability"] = t.i2_mosaic_p
        state["criterion_state"] = {
            k: getattr(t.model.criterion, k, None) for k in ("updates", "o2m", "o2o")
        }
        state["criterion_state"]["total_epochs"] = t.model.criterion.one2one.hyp.epochs
        state["last_opt_step"] = t.ema.updates * t.accumulate - 1
        state_started = time.monotonic()
        path = run / "weights/full-state.pt"
        atomic_torch_save(state, path)
        write_json(
            run / "weights/full-state-complete.json",
            {
                "epoch": t.epoch + 1,
                "sha256": digest(path),
                "precision": "FP32",
                "subset_sha256": digest(subset_path()),
            },
        )
        now = time.monotonic()
        row = t.i2_logical_epoch * 4
        with audit.get_lock():
            calls, p_sum, _p_last, worker_pid = audit[row : row + 4]
        record = {
            "crop_numeric_audit": dict(
                zip(
                    ("size_rejected", "aspect_rejected", "roundoff_clamped", "affine_rechecked"),
                    t.area_counts.tolist(),
                )
            ),
            "positives_by_level": {b: v.tolist() for b, v in t.pos_counts.items()},
            "epoch": t.epoch + 1,
            "crop_counts_by_class": t.crop_epoch_stats.tolist(),
            "source_augmentation_stats": t.source_epoch_stats.tolist(),
            "loss_diagnostics": {
                k: t.loss_diagnostic_sums[k] / t.loss_diagnostic_sums["images"]
                for k in ("objective", "one2many", "one2one")
            },
            "elapsed_seconds": now - start,
            "epoch_seconds": now - previous_epoch,
            "mosaic_probability": t.i2_mosaic_p,
            "logical_schedule_epoch": t.i2_logical_epoch,
            "worker_calls": calls,
            "worker_mean_probability": p_sum / calls,
            "worker_pid": worker_pid,
            "lr_groups": [g["lr"] for g in t.optimizer.param_groups],
            "momentum_groups": [g["momentum"] for g in t.optimizer.param_groups],
            "ema_updates": t.ema.updates,
            "peak_allocated_GiB": None
            if cpu_probe
            else torch.cuda.max_memory_allocated(t.device) / 2**30,
            "peak_reserved_GiB": None if cpu_probe else torch.cuda.max_memory_reserved(t.device) / 2**30,
            "accumulate": t.accumulate,
            "criterion_updates": t.model.criterion.updates,
            "criterion_o2m": t.model.criterion.o2m,
            "train_seconds": t.i3_training_seconds,
            "validation_seconds": t.i3_validation_seconds,
            "checkpoint_seconds": t.i3_checkpoint_seconds + time.monotonic() - state_started,
            "model_parameters_changed": state_hash(t.model) != initial_hash,
            "module_diagnostics": t.model.i9_diagnostics() if hasattr(t.model, "i9_diagnostics") else {},
        }
        with (run / "costs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        previous_epoch = time.monotonic()

    model.add_callback("on_train_start", on_start)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch)
    model.add_callback("on_train_epoch_end", on_epoch_end)
    model.add_callback("on_fit_epoch_end", on_metrics)
    attach_metrics(model, task, journal)
    model.add_callback("on_fit_epoch_end", save_state)
    model.train(
        trainer=Trainer,
        data=str(prepared),
        device=args.device,
        project=str(task.runs),
        name=name,
        **options,
    )
    import shutil

    shutil.copyfile(run / "weights/best.pt", run / "weights/best_soft.pt")
    selected = json.loads((run / "best_model.json").read_text())
    assert digest(run / "weights/best_soft.pt") == selected["checkpoint_sha256"]
    expected = args.probe_epochs if args.probe else 160
    if not selected["saved_checkpoint_revalidated"] or model.trainer.epoch + 1 != expected:
        raise ValueError("Incomplete training or best-checkpoint revalidation")
    write_json(
        run / "completion.json",
        {
            "experiment": args.experiment,
            "probe": args.probe,
            "epochs": expected,
            "best_epoch": selected["epoch"],
            "best_score": selected["score"],
            "elapsed_seconds": time.monotonic() - start,
            "initial_state_sha256": initial_hash,
        },
    )
    (run / "COMPLETE").write_text("Verified probe\n" if args.probe else "Verified 160 epochs\n")
    print("PAPER16_OK " + args.experiment, flush=True)


if __name__ == "__main__":
    main()

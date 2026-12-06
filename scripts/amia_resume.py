"""Restore native optimizer and EMA state from a verified epoch-boundary snapshot."""

from dataclasses import dataclass
import json
import os

from amia_checkpoint import SELECTION_KEY, write_json
from amia_continuation import Continuation, sha256
from amia_data import NAMES, ROOT, local
from amia_distributed import primary_call, rank, world_size


def assert_state_equal(actual, expected, label="state"):
    """Check saved values after native device/dtype conversion, including optimizer buffers."""
    import torch

    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual.detach().cpu().double(),
                                                                  expected.detach().cpu().double()):
            raise ValueError(f"Restoration mismatch: {label}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Restoration keys differ: {label}")
        for key in expected:
            assert_state_equal(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f"Restoration length differs: {label}")
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_state_equal(a, e, f"{label}[{index}]")
    elif actual != expected:
        raise ValueError(f"Restoration mismatch: {label}: {actual} != {expected}")


@dataclass(frozen=True)
class FullResume(Continuation):
    checkpoint: dict

    @classmethod
    def load(cls, snapshot, checkpoint, task, data, args, splits):
        snapshot = local(snapshot)
        inspection = json.loads((snapshot / "inspection.json").read_text())
        for name, expected in inspection["sha256"].items():
            if sha256(snapshot / name) != expected:
                raise ValueError(f"Snapshot hash mismatch: {name}")
        completed = checkpoint["epoch"] + 1
        original = checkpoint["train_args"]
        if (inspection["model"] != task.slug or completed != inspection["last_completed_epoch"]
                or not 0 < completed < args.epochs or original["epochs"] != args.epochs
                or checkpoint.get("optimizer") is None or not checkpoint["optimizer"]["state"]
                or checkpoint.get("ema") is None or checkpoint.get("updates", 0) <= 0):
            raise ValueError("Need a full epoch-boundary checkpoint with the same target learning-rate horizon")
        events = [json.loads(line) for line in (snapshot / "metrics.jsonl").read_text().splitlines()]
        config = events[0]["config"]
        boundary = next(e for e in reversed(events) if e["event"] == "epoch" and e["epoch"] == completed)
        if config["model"] != task.title or config["ultralytics"] != task.version:
            raise ValueError("Snapshot belongs to another model or framework version")
        for key, value in {"imgsz": args.imgsz, "batch": args.batch, "seed": 42,
                            "train_images": len(data.ids["train"]), "val_images": len(data.ids["val"]),
                            "selection_conf": args.selection_conf}.items():
            if config[key] != value:
                raise ValueError(f"Full resume must preserve {key}: {config[key]} != {value}")
        selection = json.loads((snapshot / "best_model.json").read_text())
        if (selection["selection_metric"] != SELECTION_KEY or selection["selection_split"] != "val"
                or selection["test_used_for_selection"] or selection["epoch"] > completed
                or selection["split_sha256"] != sha256(local(splits) / "val_ids.csv")
                or selection["checkpoint_sha256"] != sha256(snapshot / "best.pt")
                or checkpoint["best_fitness"] != selection["score"]
                or tuple(checkpoint["ema"].names.values()) != NAMES):
            raise ValueError("Snapshot best fitness, head or validation protocol mismatch")
        excluded = {"model", "data", "mode", "task", "resume", "project", "name", "save_dir",
                    "device", "batch", "epochs", "patience", "imgsz", "workers", "session", "pretrained"}
        options = {key: value for key, value in original.items() if key not in excluded}
        if options["optimizer"] == "auto":
            raise ValueError("A full-state snapshot must record its explicit optimizer choice")
        metadata = {
            "continuation_mode": "full_state", "source_run": inspection["source_run"],
            "source_snapshot": str(snapshot.relative_to(ROOT)),
            "source_last_sha256": inspection["sha256"]["last.pt"],
            "source_best_sha256": inspection["sha256"]["best.pt"],
            "completed_epochs": completed, "start_epoch": completed + 1,
            "target_epochs": args.epochs, "additional_epochs": args.epochs - completed,
            "prior_batches": boundary["batch"], "prior_optimizer_steps": boundary["optimizer_steps"],
            "optimizer_restored": True, "ema_updates_restored": True, "rng_state_restored": False,
            "source_ema_updates": checkpoint["updates"], "optimizer": options["optimizer"],
            "lr0": options["lr0"], "lrf": options["lrf"], "cos_lr": options["cos_lr"],
            "lr_schedule": "unchanged source horizon, continue at saved global epoch",
            "inherited_best_epoch": selection["epoch"], "inherited_best_score": selection["score"],
            "selection_split": "val", "test_used_for_selection": False,
        }
        return cls(snapshot, snapshot / "last.pt", snapshot / "best.pt", selection, completed,
                   boundary["batch"], boundary["optimizer_steps"], options, metadata, checkpoint)

    def initialize(self, trainer):
        trainer._load_checkpoint_state(self.checkpoint)
        assert_state_equal(trainer.optimizer.state_dict(), self.checkpoint["optimizer"], "optimizer")
        assert_state_equal(trainer.ema.ema.state_dict(), self.checkpoint["ema"].state_dict(), "EMA")
        if trainer.ema.updates != self.checkpoint["updates"]:
            raise ValueError("EMA update counter was not restored")
        trainer.start_epoch = self.completed
        trainer.best_fitness = self.selection["score"]
        # Shared copies and metadata are written only after every worker has
        # loaded the same state; native resume cannot redirect our output path.
        primary_call(lambda: super(FullResume, self).initialize(trainer))
        import torch
        import torch.distributed as dist

        sampler = trainer.train_loader.sampler
        indices = list(iter(sampler))
        parameters = torch.cat([p.detach().flatten()[:1] for p in trainer.model.parameters()])
        checksum = parameters.double().sum()
        if world_size() > 1:
            signatures = [torch.empty_like(checksum) for _ in range(world_size())]
            dist.all_gather(signatures, checksum)
            if not all(torch.equal(s, checksum) for s in signatures):
                raise ValueError("Workers disagree on loaded initial model parameters")
        witness = {"rank": rank(), "pid": os.getpid(), "process_group": os.getpgrp(),
            "session": os.getsid(0), "world_size": world_size(), "gpu_uuid": str(
            torch.cuda.get_device_properties(trainer.device).uuid), "device": str(trainer.device),
            "optimizer_state_verified": True, "ema_state_verified": True,
            "ema_updates": trainer.ema.updates, "start_epoch": trainer.start_epoch + 1,
            "sampler_type": type(sampler).__name__, "sampler_indices": indices,
            "per_device_batch": trainer.train_loader.batch_size,
            "initial_parameter_signature": float(checksum)}
        write_json(local(trainer.save_dir) / "workers" / f"rank{max(rank(), 0)}.json", witness)
        local_steps, last_epoch = 0, -1

        def count_step(*_):
            nonlocal local_steps
            local_steps += 1

        def record_epoch(current):
            nonlocal last_epoch
            if current.epoch == last_epoch:
                return
            last_epoch = current.epoch
            signature = torch.cat([p.detach().flatten()[:1] for p in current.model.parameters()]).double().sum()
            if world_size() > 1:
                all_signatures = [torch.empty_like(signature) for _ in range(world_size())]
                dist.all_gather(all_signatures, signature)
                if not all(torch.equal(value, signature) for value in all_signatures):
                    raise ValueError("DDP workers disagree on trained parameters")
            write_json(local(current.save_dir) / "workers" / f"rank{max(rank(), 0)}-progress.json", {
                "rank": rank(), "epoch": current.epoch + 1, "segment_optimizer_steps": local_steps,
                "parameter_signature": float(signature), "parameters_synchronized": True})

        trainer.optimizer.register_step_post_hook(count_step)
        trainer.add_callback("on_fit_epoch_end", record_epoch)

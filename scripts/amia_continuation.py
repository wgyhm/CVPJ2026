"""Explicit weights-only continuation when native final_eval stripped training state."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil

from amia_data import NAMES, ROOT, local
from amia_checkpoint import SELECTION_KEY, write_json


def sha256(path):
    return hashlib.sha256(local(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Continuation:
    run: Path
    weights: Path
    best: Path
    selection: dict
    completed: int
    batches: int
    updates: int
    options: dict
    metadata: dict

    @classmethod
    def load(cls, run, journal, checkpoint, task, data, args, splits):
        run, journal = local(run), local(journal)
        events = [json.loads(line) for line in journal.read_text().splitlines()]
        first, last = events[0], events[-1]
        completed = last["epoch"]
        if first["event"] != "start" or last["event"] != "end" or completed >= args.epochs:
            raise ValueError("Continuation needs a completed shorter run and a larger total --epochs")
        config = first["config"]
        if (config["model"] != task.title or config["ultralytics"] != task.version
                or config["epochs"] != completed or config["run_dir"] != str(run.relative_to(ROOT))):
            raise ValueError("Continuation journal does not describe the source model/run")
        for key, actual in {"imgsz": args.imgsz, "batch": args.batch,
                            "train_images": len(data.ids["train"]), "val_images": len(data.ids["val"]),
                            "selection_conf": args.selection_conf}.items():
            if config[key] != actual:
                raise ValueError(f"Continuation must preserve {key}: {config[key]} != {actual}")
        if checkpoint.get("optimizer") is not None or checkpoint.get("epoch") != -1:
            raise ValueError("This entrypoint is for stripped last.pt weights, not full-state resume")
        original = checkpoint["train_args"]
        if original["epochs"] != completed or original["seed"] != 42:
            raise ValueError("Checkpoint training arguments disagree with the completed run")
        weights, best = run / "weights/last.pt", run / "weights/best.pt"
        selection = json.loads((run / "best_model.json").read_text())
        final = json.loads((run / "val" / f"epoch{completed:03d}.json").read_text())
        split_hash = sha256(local(splits) / "val_ids.csv")
        if (selection["selection_metric"] != SELECTION_KEY or selection["selection_split"] != "val"
                or selection["test_used_for_selection"] or not selection["saved_checkpoint_revalidated"]
                or selection["split_sha256"] != split_hash or final["split_sha256"] != split_hash
                or final["epoch"] != completed or selection["epoch"] > completed
                or not math.isfinite(selection["score"]) or not 0 <= selection["score"] <= 1
                or selection["checkpoint_sha256"] != sha256(best)):
            raise ValueError("Source best checkpoint/protocol/split verification failed")
        # Resolve the pinned framework's original auto choice. Extending the
        # horizon to 100 would otherwise silently change auto to SGD.
        optimizer, lr, momentum = original["optimizer"], original["lr0"], original["momentum"]
        if optimizer == "auto":
            iterations = math.ceil(len(data.ids["train"]) / max(args.batch, original["nbs"])) * completed
            optimizer, lr, momentum = (("SGD", 0.01, 0.9) if iterations > 10000 else
                                      ("MuSGD" if task.slug == "yolo26" else "AdamW",
                                       round(0.002 * 5 / (4 + len(NAMES)), 6), 0.9))
        excluded = {"model", "data", "mode", "task", "resume", "project", "name", "save_dir",
                    "device", "batch", "epochs", "patience", "imgsz", "workers", "session", "pretrained"}
        options = {key: value for key, value in original.items() if key not in excluded}
        options.update(optimizer=optimizer, lr0=lr, momentum=momentum)
        if original["optimizer"] == "auto":
            options["warmup_bias_lr"] = 0.0
        metadata = {
            "continuation_mode": "weights_only", "source_run": str(run.relative_to(ROOT)),
            "source_journal": str(journal.relative_to(ROOT)),
            "source_last_sha256": sha256(weights), "source_best_sha256": sha256(best),
            "completed_epochs": completed, "start_epoch": completed + 1,
            "additional_epochs": args.epochs - completed, "target_epochs": args.epochs,
            "prior_batches": last["batch"], "prior_optimizer_steps": last["optimizer_steps"],
            "optimizer_restored": False, "ema_updates_restored": False, "rng_state_restored": False,
            "optimizer": optimizer, "lr0": lr, "momentum": momentum,
            "lrf": original["lrf"], "cos_lr": original["cos_lr"],
            "lr_schedule": "original schedule rebased to target total epochs at global epoch index",
            "inherited_best_epoch": selection["epoch"], "inherited_best_score": selection["score"],
            "selection_split": "val", "test_used_for_selection": False,
        }
        return cls(run, weights, best, selection, completed, last["batch"], last["optimizer_steps"],
                   options, metadata)

    def initialize(self, trainer):
        destination = local(trainer.save_dir)
        if destination == self.run:
            raise ValueError("Continuation must use a new run directory")
        if sha256(self.best) != self.metadata["source_best_sha256"]:
            raise ValueError("Source best changed since verification")
        trainer.start_epoch = self.completed
        trainer.best_fitness = self.selection["score"]
        shutil.copyfile(self.best, local(trainer.best))
        write_json(destination / "best_model.json", {
            **self.selection, "checkpoint": str(local(trainer.best).relative_to(ROOT)),
            "inherited_from_run": str(self.run.relative_to(ROOT)),
        })
        trainer.continuation = self
        write_json(destination / "continuation.json", self.metadata)
        print(f"{self.metadata['continuation_mode']} continuation: epochs {self.completed + 1}-{trainer.epochs}; "
              f"optimizer {self.metadata['optimizer']}; inherited val best "
              f"{trainer.best_fitness:.8f} (epoch {self.selection['epoch']})", flush=True)

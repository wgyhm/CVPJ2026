"""Choose checkpoints by validation VOC using the test export and scoring path."""

import hashlib
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from amia_data import ROOT, SPLITS, local
from amia_distributed import primary, primary_call

SELECTION_KEY = "competition/mAP_0_14_IoU_gt_0.4"


def write_json(path, value):
    path = local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def score_model(model, data, task, trainer, output, conf):
    from amia_voc import evaluate
    from paper16_soft import predict, raw_path

    args = SimpleNamespace(
        imgsz=trainer.args.imgsz, batch=trainer.batch_size, device=trainer.device, conf=conf
    )
    p2_fraction = predict(model, data, "val", output, args, task)
    raw = evaluate(data, raw_path(output))
    soft = evaluate(data, output)
    assert raw["AP_by_class"]["No finding"] == soft["AP_by_class"]["No finding"]
    assert raw["normal_image_false_positive_rate"] == soft["normal_image_false_positive_rate"]
    trainer.raw_score = raw["mAP_0_14_IoU_gt_0.4"]
    trainer.p2_fraction = p2_fraction
    return soft


def ema_snapshot(trainer, version):
    """Use the same EMA storage precision and arguments as native save_model."""
    return {
        "ema": deepcopy(trainer.ema.ema).half(),
        "model": None,
        "train_args": vars(trainer.args),
        "epoch": trainer.epoch,
        "version": version,
    }


def save_ema_candidate(trainer, path, version):
    import torch

    torch.save(ema_snapshot(trainer, version), path)


def score_ema(task, data, trainer, output, conf):
    from amia_model_task import load_detector

    # Loading a trained checkpoint also applies its arguments and compatibility
    # adjustments. Replacing a COCO wrapper's in-memory model bypasses that path.
    # Score a serialized candidate so selection and final reload use that same path.
    candidate = local(Path(output).with_suffix(".pt"))
    candidate.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_ema_candidate(trainer, candidate, task.version)
        return score_model(load_detector(candidate, task), data, task, trainer, output, conf)
    finally:
        candidate.unlink(missing_ok=True)


def competition_metrics(report):
    return {
        SELECTION_KEY: report["mAP_0_14_IoU_gt_0.4"],
        "competition/mAP_0_13_IoU_gt_0.4": report["mAP_0_13_IoU_gt_0.4"],
        "competition/normal_image_false_positive_rate": report["normal_image_false_positive_rate"],
        **{f"competition/AP/{name}": ap for name, ap in report["AP_by_class"].items()},
    }


def competition_trainer(base, task, data, weights, conf):
    """Preserve native validation, replace fitness before stopping and saving."""

    class CompetitionTrainer(base):
        selection_conf = conf

        def validate(self):
            previous_best = self.best_fitness
            metrics, native_fitness = super().validate()
            # Base.validate updates best_fitness with its own metric. Restore it
            # before comparing scores from our competition validation protocol.
            self.best_fitness = previous_best
            metrics, fitness, best = primary_call(
                lambda: self.competition_validate(metrics, native_fitness, previous_best)
            )
            self.best_fitness = best
            return metrics, fitness

        def competition_validate(self, metrics, native_fitness, previous_best):
            if metrics is None:
                raise RuntimeError("Native validation returned no metrics")
            output = local(Path(self.save_dir) / "val" / f"epoch{self.epoch + 1:03d}.csv")
            report = score_ema(task, data, self, output, conf)
            fitness = report["mAP_0_14_IoU_gt_0.4"]
            if not math.isfinite(fitness) or not 0 <= fitness <= 1:
                raise ValueError(f"Invalid competition fitness: {fitness}")
            metrics = {**metrics, "native/fitness": float(native_fitness), **competition_metrics(report)}
            metrics.update(
                {"competition/raw_mAP15": self.raw_score, "competition/p2_top300": self.p2_fraction}
            )
            self.competition_selection = {
                "soft_nms_sigma": 0.5,
                "raw_score": self.raw_score,
                "p2_top300_fraction": self.p2_fraction,
                "epoch": self.epoch + 1,
                "selection_metric": SELECTION_KEY,
                "score": fitness,
                "selection_split": "val",
                "images": len(data.ids["val"]),
                "split_sha256": hashlib.sha256(local(SPLITS / "val_ids.csv").read_bytes()).hexdigest(),
                "protocol": "VOC 2010 all-points AP, strict IoU > 0.4, classes 0-14",
                "confidence": conf,
                "imgsz": self.args.imgsz,
                "max_det": 300,
                "postprocessing": task.predict_options,
                "precision": "checkpoint FP16 weights, FP32 inference",
                "prediction_csv": str(output.relative_to(ROOT)),
                "metrics": report,
                "initial_checkpoint": str(local(weights).relative_to(ROOT)),
                "candidate_serialized_and_reloaded": True,
                "tie_break": "latest epoch",
                "test_used_for_selection": False,
            }
            write_json(output.with_suffix(".json"), self.competition_selection)
            if previous_best is None or fitness >= previous_best:
                self.best_fitness = fitness
            print(
                f"Competition val epoch {self.epoch + 1}: {fitness:.8f}; best {self.best_fitness:.8f}",
                flush=True,
            )
            return metrics, fitness, self.best_fitness

        def save_model(self):
            if not primary():
                return
            super().save_model()
            if self.raw_score >= getattr(self, "best_raw_score", -1):
                self.best_raw_score = self.raw_score
                raw = Path(self.last).with_name("best_raw.pt")
                temp = raw.with_suffix(".tmp")
                shutil.copyfile(self.last, temp)
                temp.replace(raw)
                write_json(
                    Path(self.save_dir) / "best_raw.json",
                    {
                        "epoch": self.epoch + 1,
                        "score": self.raw_score,
                        "checkpoint_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                    },
                )
            if self.fitness == self.best_fitness:
                path = local(self.best)
                selection = {
                    **self.competition_selection,
                    "checkpoint": str(path.relative_to(ROOT)),
                    "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                write_json(Path(self.save_dir) / "best_model.json", selection)

        def final_eval(self):
            primary_call(self.preserve_resume)
            # The native validator contains distributed collectives; all ranks
            # must participate before rank 0 runs the extra competition export.
            super().final_eval()
            primary_call(self.revalidate_best)

        def preserve_resume(self):
            # Native final_eval strips last.pt. Keep a full-state copy for a
            # future resume, without modifying the inference checkpoints.
            resume = local(Path(self.last).with_name("resume.pt"))
            if Path(self.last).is_file() and not resume.exists():
                temporary = resume.with_suffix(".pt.tmp")
                shutil.copyfile(local(self.last), temporary)
                temporary.replace(resume)

        def revalidate_best(self):
            if not Path(self.best).is_file():
                raise FileNotFoundError(f"Missing competition best checkpoint: {self.best}")
            from amia_model_task import load_detector

            report = score_model(
                load_detector(self.best, task),
                data,
                task,
                self,
                Path(self.save_dir) / "best_val_predictions.csv",
                conf,
            )
            selection = json.loads(local(Path(self.save_dir) / "best_model.json").read_text())
            actual = report["mAP_0_14_IoU_gt_0.4"]
            write_json(Path(self.save_dir) / "best_val_metrics.json", report)
            if not math.isclose(actual, selection["score"], abs_tol=1e-7, rel_tol=0):
                raise ValueError(
                    f"Saved best checkpoint VOC score {actual} != selected {selection['score']}"
                )
            self.metrics.update(competition_metrics(report))
            # Native final_eval strips optimizer state, changing the file hash.
            selection.update(
                checkpoint_sha256=hashlib.sha256(local(self.best).read_bytes()).hexdigest(),
                saved_checkpoint_revalidated=True,
            )
            write_json(Path(self.save_dir) / "best_model.json", selection)

    return CompetitionTrainer

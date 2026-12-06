import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from amia_continuation import Continuation, sha256
from amia_checkpoint import SELECTION_KEY, competition_trainer, write_json
from amia_model_task import TASKS
import amia_checkpoint


class ContinuationTests(unittest.TestCase):
    def source(self, folder, slug="yolo26"):
        run = folder / "source"
        (run / "weights").mkdir(parents=True)
        (run / "val").mkdir()
        (run / "weights/last.pt").write_text("epoch50")
        (run / "weights/best.pt").write_text("epoch48")
        (folder / "val_ids.csv").write_text("image_id\na\n")
        selection = {"epoch": 48, "score": 0.4, "selection_metric": SELECTION_KEY,
                     "selection_split": "val", "test_used_for_selection": False,
                     "saved_checkpoint_revalidated": True, "split_sha256": sha256(folder / "val_ids.csv"),
                     "checkpoint_sha256": sha256(run / "weights/best.pt")}
        write_json(run / "best_model.json", selection)
        write_json(run / "val/epoch050.json", {**selection, "epoch": 50, "score": 0.3})
        task = TASKS[slug]
        journal = folder / "source.jsonl"
        config = {"model": task.title, "ultralytics": task.version, "epochs": 50,
                  "run_dir": str(run.relative_to(ROOT)), "imgsz": 640, "batch": 16,
                  "train_images": 6858, "val_images": 1, "selection_conf": 0.017}
        journal.write_text(json.dumps({"event": "start", "config": config}) + "\n" + json.dumps(
            {"event": "end", "epoch": 50, "batch": 21450, "optimizer_steps": 5666}) + "\n")
        checkpoint = {"epoch": -1, "optimizer": None, "train_args": {
            "epochs": 50, "seed": 42, "optimizer": "auto", "lr0": 0.01, "momentum": 0.937,
            "nbs": 64, "lrf": 0.01, "cos_lr": False}}
        args = SimpleNamespace(epochs=100, imgsz=640, batch=16, selection_conf=0.017)
        data = SimpleNamespace(ids={"train": list(range(6858)), "val": ["a"]})
        return Continuation.load(run, journal, checkpoint, task, data, args, folder), checkpoint, args, data

    def test_keep_original_optimizer_instead_of_auto_sgd_and_reject_corrupt_best(self):
        folder = ROOT / ".cache/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            root = Path(tmp)
            continuation, checkpoint, args, data = self.source(root)
            self.assertEqual(continuation.options["optimizer"], "MuSGD")
            self.assertEqual(continuation.options["lr0"], 0.000556)
            self.assertEqual(continuation.completed, 50)
            self.assertFalse(continuation.metadata["optimizer_restored"])
            continuation.best.write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                Continuation.load(continuation.run, root / "source.jsonl", checkpoint,
                                  TASKS["yolo26"], data, args, root)

    def test_inherited_best_survives_worse_new_epoch(self):
        class Native:
            def resume_training(self, ckpt):
                pass

            def validate(self):
                self.best_fitness = 0.99
                return {}, 0.99

            def save_model(self):
                self.last.write_text("epoch51")
                if self.fitness == self.best_fitness:
                    self.best.write_text("new best")

        folder = ROOT / ".cache/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            root = Path(tmp)
            continuation, _, _, data = self.source(root, "yolov8s")
            cls = competition_trainer(Native, TASKS["yolov8s"], data, continuation.weights, 0.017, continuation)
            trainer = cls()
            trainer.save_dir = root / "new"
            trainer.save_dir.mkdir()
            trainer.best, trainer.last = trainer.save_dir / "best.pt", trainer.save_dir / "last.pt"
            trainer.epochs, trainer.args = 100, SimpleNamespace(imgsz=640)
            trainer.resume_training(None)
            self.assertEqual(trainer.start_epoch, 50)
            self.assertEqual(continuation.options["optimizer"], "AdamW")
            trainer.epoch = 50
            report = {"mAP_0_14_IoU_gt_0.4": 0.3, "mAP_0_13_IoU_gt_0.4": 0.3,
                      "normal_image_false_positive_rate": 0.1, "AP_by_class": {}}
            with patch.object(amia_checkpoint, "SPLITS", root), patch.object(
                    amia_checkpoint, "score_ema", return_value=report):
                trainer.metrics, trainer.fitness = trainer.validate()
                trainer.save_model()
            self.assertEqual(trainer.best.read_text(), "epoch48")
            self.assertEqual(json.loads((trainer.save_dir / "best_model.json").read_text())["epoch"], 48)
            self.assertEqual(continuation.best.read_text(), "epoch48")

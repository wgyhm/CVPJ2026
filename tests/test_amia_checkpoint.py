import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import amia_checkpoint
from amia_checkpoint import SELECTION_KEY, competition_trainer, ema_snapshot, score_ema
from amia_model_task import TASKS
from amia_swanlab import read_run_config


def report(score):
    return {"mAP_0_14_IoU_gt_0.4": score, "mAP_0_13_IoU_gt_0.4": score,
            "normal_image_false_positive_rate": 0.2, "AP_by_class": {"No finding": 0.5}}


class NativeTrainer:
    def resume_training(self, ckpt):
        pass

    def validate(self):
        if self.best_fitness is None or self.native_fitness > self.best_fitness:
            self.best_fitness = self.native_fitness
        return {"metrics/mAP50-95(B)": self.native_fitness}, self.native_fitness

    def save_model(self):
        self.last.write_text(str(self.epoch + 1))
        if self.best_fitness == self.fitness:
            self.best.write_text(str(self.epoch + 1))

    def final_eval(self):
        self.best.write_text(self.best.read_text() + " stripped")
        self.metrics = {"metrics/mAP50-95(B)": 0.9}


class CheckpointTests(unittest.TestCase):
    def test_competition_fitness_controls_saving_despite_opposite_native_ranking(self):
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            run = Path(tmp)
            (run / "val_ids.csv").write_text("image_id\na\n")
            data = SimpleNamespace(ids={"val": ["a"]})
            cls = competition_trainer(NativeTrainer, TASKS["yolov8s"], data, run / "initial.pt", 0.017)
            trainer = cls()
            trainer.best_fitness = None
            trainer.save_dir = run
            trainer.best, trainer.last = run / "best.pt", run / "last.pt"
            trainer.args = SimpleNamespace(imgsz=640)
            # Native metric chooses epoch 3, competition chooses epoch 2.
            with patch.object(amia_checkpoint, "SPLITS", run), patch.object(
                    amia_checkpoint, "score_ema", side_effect=[report(s) for s in (0.2, 0.4, 0.3)]):
                for trainer.epoch, trainer.native_fitness in enumerate((0.9, 0.1, 0.95)):
                    trainer.metrics, trainer.fitness = trainer.validate()
                    trainer.save_model()
            self.assertEqual(trainer.best.read_text(), "2")
            self.assertEqual(trainer.last.read_text(), "3")
            selected = json.loads((run / "best_model.json").read_text())
            self.assertEqual((selected["epoch"], selected["score"]), (2, 0.4))
            self.assertFalse(selected["test_used_for_selection"])
            self.assertEqual(trainer.metrics[SELECTION_KEY], 0.3)
            with patch("amia_model_task.load_detector"), patch.object(
                    amia_checkpoint, "score_model", return_value=report(0.4)):
                trainer.final_eval()
            self.assertEqual((run / "resume.pt").read_text(), "3")
            selected = json.loads((run / "best_model.json").read_text())
            self.assertTrue(selected["saved_checkpoint_revalidated"])
            self.assertEqual(selected["checkpoint_sha256"], hashlib.sha256(trainer.best.read_bytes()).hexdigest())
            with patch("amia_model_task.load_detector"), patch.object(
                    amia_checkpoint, "score_model", return_value=report(0.5)):
                with self.assertRaisesRegex(ValueError, "!= selected"):
                    trainer.final_eval()

    def test_ties_zero_scores_and_invalid_fitness(self):
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            run = Path(tmp)
            (run / "val_ids.csv").write_text("image_id\na\n")
            cls = competition_trainer(NativeTrainer, TASKS["yolo26"],
                                      SimpleNamespace(ids={"val": ["a"]}), run / "initial.pt", 0.017)
            trainer = cls()
            trainer.best_fitness, trainer.native_fitness = None, 0.95
            trainer.save_dir, trainer.best, trainer.last = run, run / "best.pt", run / "last.pt"
            trainer.args = SimpleNamespace(imgsz=640)
            with patch.object(amia_checkpoint, "SPLITS", run), patch.object(
                    amia_checkpoint, "score_ema", side_effect=[report(0), report(0), report(float("nan"))]):
                for trainer.epoch in range(2):
                    trainer.metrics, trainer.fitness = trainer.validate()
                    trainer.save_model()
                self.assertEqual(trainer.best.read_text(), "2")
                trainer.epoch = 2
                with self.assertRaisesRegex(ValueError, "Invalid competition fitness"):
                    trainer.validate()

    def test_snapshot_cannot_mutate_training_ema(self):
        class Net:
            value = "training"

            def half(self):
                self.value = "quantized"
                return self

            def float(self):
                return self

            def eval(self):
                self.value = "inference"
                return self

        net = Net()
        trainer = SimpleNamespace(ema=SimpleNamespace(ema=net), args=SimpleNamespace(imgsz=640), epoch=0)
        snapshot = ema_snapshot(trainer, "8.3.228")
        self.assertIsNot(snapshot["ema"], net)
        self.assertEqual(net.value, "training")
        self.assertEqual(snapshot["ema"].value, "quantized")
        self.assertEqual(snapshot["train_args"]["imgsz"], 640)

    def test_selection_loads_its_serialized_candidate(self):
        trainer = SimpleNamespace()
        task = TASKS["rtdetr_l"]
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            output = Path(tmp) / "epoch001.csv"
            model = SimpleNamespace()
            with patch.object(amia_checkpoint, "save_ema_candidate") as save, patch(
                    "amia_model_task.load_detector", return_value=model) as load, patch.object(
                    amia_checkpoint, "score_model", return_value=report(0.5)) as score:
                score_ema(task, None, trainer, output, 0.017)
            save.assert_called_once_with(trainer, output.with_suffix(".pt"), task.version)
            load.assert_called_once_with(output.with_suffix(".pt"), task)
            score.assert_called_once_with(model, None, task, trainer, output, 0.017)

    def test_swanlab_metadata_uses_actual_fifty_epoch_config(self):
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "metrics.jsonl"
            config = {"epochs": 50, "imgsz": 640, "seed": 42, "selection_metric": SELECTION_KEY}
            path.write_text(json.dumps({"event": "start", "config": config}) + "\n")
            self.assertEqual(read_run_config(path, 999999999), config)
            path.write_text('{"event": "start"')
            with patch("amia_swanlab.trainer_alive", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "before creating"):
                    read_run_config(path, 999999999)


if __name__ == "__main__":
    unittest.main()

import json
import os
import pickle
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from amia_checkpoint import SELECTION_KEY, write_json
from amia_continuation import sha256
from amia_data import NAMES
from amia_distributed import primary_call
from amia_model_task import TASKS
from amia_resume import FullResume
from amia_training_metrics import attach_metrics
from amia_transforms import rtdetr_ratio_pad


class DistributedTests(unittest.TestCase):
    def test_rtdetr_validation_transform_survives_spawn_serialization(self):
        labels = {"ratio_pad": (0.5, 0.5), "image": "unchanged"}
        native = lambda x: {**x, **{"ratio_pad": [x["ratio_pad"], [0, 0]]}}
        restored = pickle.loads(pickle.dumps(rtdetr_ratio_pad))
        self.assertEqual(restored(labels), native(labels))
        self.assertEqual(labels["ratio_pad"], (0.5, 0.5))
    def test_nonprimary_does_not_create_shared_metrics_journal(self):
        folder = ROOT / ".cache/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp, patch.dict(os.environ, RANK="1", WORLD_SIZE="2"):
            path = Path(tmp) / "metrics.jsonl"
            model = Mock()
            attach_metrics(model, TASKS["yolov8s"], path)
            self.assertFalse(path.exists())
            model.add_callback.assert_not_called()

    def test_primary_errors_are_broadcast_and_nonprimary_never_runs_operation(self):
        torch = ModuleType("torch")
        dist = ModuleType("torch.distributed")
        torch.distributed = dist
        dist.broadcast_object_list = Mock()
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}), patch.dict(
                os.environ, RANK="0", WORLD_SIZE="2"):
            def fail():
                raise ValueError("failed score")
            with self.assertRaisesRegex(RuntimeError, "failed score"):
                primary_call(fail)
            self.assertFalse(dist.broadcast_object_list.call_args.args[0][0][0])
        def receive(message, src):
            message[0] = (True, {"fitness": 0.4})
        dist.broadcast_object_list = receive
        operation = Mock()
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}), patch.dict(
                os.environ, RANK="1", WORLD_SIZE="2"):
            self.assertEqual(primary_call(operation), {"fitness": 0.4})
            operation.assert_not_called()

    def test_full_resume_uses_completed_boundary_not_partial_epoch_counters(self):
        folder = ROOT / ".cache/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            root = Path(tmp)
            (root / "last.pt").write_text("full native checkpoint")
            (root / "best.pt").write_text("best checkpoint")
            (root / "val_ids.csv").write_text("image_id\na\n")
            config = {"model": "YOLOv8s", "ultralytics": "8.3.228", "imgsz": 640,
                      "batch": 16, "seed": 42, "train_images": 6858, "val_images": 1,
                      "selection_conf": 0.017}
            events = [{"event": "start", "config": config},
                      {"event": "epoch", "epoch": 64, "batch": 27456, "optimizer_steps": 7168},
                      {"event": "batch", "epoch": 65, "batch": 27500, "optimizer_steps": 7179}]
            (root / "metrics.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
            selection = {"selection_metric": SELECTION_KEY, "selection_split": "val",
                         "test_used_for_selection": False, "epoch": 46, "score": 0.4,
                         "split_sha256": sha256(root / "val_ids.csv"), "checkpoint_sha256": sha256(root / "best.pt")}
            write_json(root / "best_model.json", selection)
            inspection = {"model": "yolov8s", "last_completed_epoch": 64, "source_run": "source",
                          "sha256": {n: sha256(root / n) for n in ("last.pt", "best.pt", "best_model.json", "metrics.jsonl")}}
            write_json(root / "inspection.json", inspection)
            checkpoint = {"epoch": 63, "optimizer": {"state": {0: {"momentum": 1}}}, "updates": 1502,
                          "best_fitness": 0.4, "ema": SimpleNamespace(names=dict(enumerate(NAMES))),
                          "train_args": {"epochs": 100, "optimizer": "AdamW", "lr0": 0.000556,
                                         "lrf": 0.01, "cos_lr": False}}
            args = SimpleNamespace(epochs=100, imgsz=640, batch=16, selection_conf=0.017)
            data = SimpleNamespace(ids={"train": list(range(6858)), "val": ["a"]})
            resume = FullResume.load(root, checkpoint, TASKS["yolov8s"], data, args, root)
            self.assertEqual((resume.batches, resume.updates), (27456, 7168))
            self.assertEqual(resume.metadata["start_epoch"], 65)
            self.assertTrue(resume.metadata["optimizer_restored"])
            (root / "best.pt").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Snapshot hash mismatch"):
                FullResume.load(root, checkpoint, TASKS["yolov8s"], data, args, root)

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from amia_model_task import TASKS
from amia_training_metrics import attach_metrics


class TrainingMetricsTest(unittest.TestCase):
    def test_native_callback_order_and_optimizer_updates(self):
        model = Mock()
        task = TASKS["yolov8s"]
        folder = task.directory / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            journal = Path(tmp) / "test.jsonl"
            attach_metrics(model, task, journal)
            hooks = dict(call.args for call in model.add_callback.call_args_list)
            optimizer = Mock(param_groups=[{"lr": 0.001}])
            trainer = SimpleNamespace(
                start_epoch=0, epochs=15, train_loader=[0, 1], batch_size=16, device="cuda:0",
                optimizer=optimizer, save_dir=task.runs / "train_640", metrics={"metrics/a": 0.5},
                tloss=[1.5], lr={"lr/pg0": 0.001},
                label_loss_items=lambda losses, prefix="train": {f"{prefix}/box_loss": losses[0]},
            )
            hooks["on_train_start"](trainer)
            trainer.epoch = 0
            optimizer.register_step_post_hook.call_args.args[0]()
            hooks["on_train_batch_end"](trainer)
            hooks["on_fit_epoch_end"](trainer)
            hooks["on_fit_epoch_end"](trainer)
            hooks["on_train_end"](trainer)
            events = [json.loads(s) for s in journal.read_text().splitlines()]
            self.assertEqual([e["event"] for e in events], ["start", "batch", "epoch", "end"])
            self.assertEqual([e["optimizer_steps"] for e in events], [0, 1, 1, 1])
            self.assertEqual(events[1]["metrics"]["batch/box_loss"], 1.5)
            self.assertEqual(events[2]["metrics"]["metrics/a"], 0.5)

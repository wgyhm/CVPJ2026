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
                start_epoch=0, epochs=50,
                train_loader=SimpleNamespace(dataset=list(range(6858))),
                test_loader=SimpleNamespace(dataset=list(range(1715))), batch_size=16, device="cuda:0",
                args=SimpleNamespace(seed=42, imgsz=640, patience=0, amp=False),
                optimizer=optimizer, save_dir=task.runs / "train_640", metrics={"metrics/a": 0.5},
                tloss=[1.5], lr={"lr/pg0": 0.001},
                label_loss_items=lambda losses, prefix="train": {f"{prefix}/box_loss": losses[0]},
            )
            class Loader:
                dataset = list(range(6858))

                def __len__(self):
                    return 429

            trainer.train_loader = Loader()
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
            self.assertEqual(events[0]["config"]["epochs"], 50)
            self.assertEqual(events[0]["config"]["val_images"], 1715)
            self.assertEqual(events[0]["config"]["selection_conf"], 0.017)

    def test_continuation_counts_only_actual_new_updates(self):
        model = Mock()
        task = TASKS["yolov8s"]
        (task.directory / "logs").mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=task.directory / "logs") as tmp:
            journal = Path(tmp) / "test.jsonl"
            continuation = SimpleNamespace(batches=21450, updates=5666, metadata={"optimizer_restored": False})
            attach_metrics(model, task, journal, continuation)
            hooks = dict(call.args for call in model.add_callback.call_args_list)
            trainer = SimpleNamespace(start_epoch=50, optimizer=Mock(param_groups=[{"lr": 0.00028078}]),
                                      tloss=[1.0], label_loss_items=lambda *a, **k: {"batch/loss": 1.0})
            hooks["on_train_batch_end"](trainer)
            event = json.loads(journal.read_text())
            self.assertEqual((event["epoch"], event["batch"], event["optimizer_steps"]), (51, 21451, 5666))
            self.assertEqual((event["segment_batches"], event["segment_optimizer_steps"]), (1, 0))

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import amia_data
from amia_baseline import original_box, predict
from amia_data import Dataset, NAMES, NORMAL, yolo_label
from amia_model_task import LEGACY, TASKS
from amia_voc import average_precision, evaluate


class BaselineTests(unittest.TestCase):
    def test_prepare_uses_frozen_ids_and_empty_background(self):
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            meta, splits, images = root / "meta", root / "splits", root / "source"
            for directory in (meta, splits, images / "train/train", images / "test/test"):
                directory.mkdir(parents=True)
            (meta / "train.csv").write_text("image_id,class_id,x_min,y_min,x_max,y_max\n"
                                            "a,8,240,600,1200,1500\nb,14,,,,\n")
            (meta / "img_size.csv").write_text("image_id,dim0,dim1\n" +
                                               "".join(f"{i},3000,2400\n" for i in "abcd"))
            (meta / "sample_submission.csv").write_text("image_id,PredictionString\nd,dummy\nc,dummy\n")
            for split, ids in {"train": "a", "val": "b", "test": "cd"}.items():
                (splits / f"{split}_ids.csv").write_text("image_id\n" + "\n".join(ids) + "\n")
            with patch.multiple(amia_data, ROOT=root, META=meta, SPLITS=splits, EXTRACTED=images):
                data = Dataset.load()
                self.assertEqual(data.ids["test"], ["d", "c"])
                config = amia_data.prepare(data)
                self.assertEqual(config, amia_data.prepare(data))
                self.assertEqual((config.parent / "val.txt").read_text().strip(), "./images/val/b.png")
                self.assertEqual((config.parent / "images/val").resolve(), images / "train/train")
                self.assertEqual((config.parent / "labels/val/b.txt").read_text(), "")
                fields = (config.parent / "labels/train/a.txt").read_text().split()
                self.assertEqual(list(map(float, fields)), [8, 0.3, 0.35, 0.4, 0.3])
                task_base = root / "models/yolo26/prepared"
                task_config = amia_data.prepare(data, task_base)
                self.assertTrue(task_config.is_relative_to(task_base))
                self.assertEqual((task_config.parent / "images/val").resolve(), images / "train/train")
                self.assertEqual((task_config.parent / "labels/train/a.txt").read_text().split(), fields)
                with self.assertRaisesRegex(FileNotFoundError, "missing 2/2 PNGs"):
                    amia_data.check_images("test", data.ids["test"])

    def test_task_postprocessing_and_run_directories(self):
        args = SimpleNamespace(batch=1, imgsz=640, conf=0.017, device="cpu")
        data = Dataset({"a": (2400, 3000)}, {}, {"test": ["a"]})
        model = Mock(task="detect", names=dict(enumerate(NAMES)))
        model.predict.return_value = [SimpleNamespace(path="a.png", boxes=None)]
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp, patch("amia_baseline.check_images"):
            for slug, task in TASKS.items():
                with self.subTest(model=slug):
                    run = ROOT / "models" / slug / "runs/train_640"
                    best = run / "weights/best.pt"
                    self.assertEqual(task.prediction_path(best, "submission.csv"), run / "submission.csv")
                    self.assertEqual(task.prediction_path(ROOT / "models/imported.pt", "submission.csv"),
                                     run.parent / "submission.csv")
                    output = Path(tmp) / f"{slug}.csv"
                    predict(model, data, "test", output, args, task)
                    options = model.predict.call_args.kwargs
                    self.assertEqual(options["max_det"], 300)
                    self.assertEqual(options.get("iou"), 0.40 if slug == "yolov8s" else None)
                    with output.open(newline="") as handle:
                        self.assertEqual(list(csv.DictReader(handle)), [{"image_id": "a", "PredictionString": NORMAL}])
        self.assertEqual(LEGACY.runs, ROOT / "runs/amia")

    def test_non_square_round_trip(self):
        size = (2400, 3000)
        box = (240, 600, 1200, 1500)
        label, cx, cy, width, height = map(float, yolo_label(8, box, size).split())
        self.assertEqual(label, 8)
        self.assertEqual((cx, cy, width, height), (0.3, 0.35, 0.4, 0.3))
        self.assertEqual(original_box((0.1, 0.2, 0.5, 0.5), size), box)

    def test_strict_iou_and_duplicate_detections(self):
        gt = (0, 0, 10, 10)
        self.assertEqual(average_precision({"x": [gt]}, [(1, "x", (0, 0, 4, 10))]), 0)
        self.assertEqual(average_precision({"x": [gt]}, [(1, "x", (0, 0, 4.01, 10))]), 1)
        predictions = [(0.9, "x", gt), (0.8, "x", gt), (0.7, "y", gt)]
        self.assertAlmostEqual(average_precision({"x": [gt], "y": [gt]}, predictions), (1 + 2 / 3) / 2)
        # A leading false positive exercises the right-to-left precision envelope.
        self.assertAlmostEqual(average_precision({"x": [gt], "y": [gt]},
                               [(1, "z", gt), (0.9, "x", gt), (0.8, "y", gt)]), 2 / 3)

    def test_complete_validation_template(self):
        ids = [str(i) for i in range(15)]
        box = (10, 10, 20, 20)
        data = Dataset({i: (32, 32) for i in ids},
                       {i: [(int(i), box)] if i != "14" else [] for i in ids}, {"val": ids})
        temp_root = ROOT / ".cache/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=temp_root) as tmp:
            path = Path(tmp) / "pred.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("image_id", "PredictionString"))
                for i in range(14):
                    writer.writerow((str(i), f"{i} 0.9 10 10 20 20"))
            with self.assertRaisesRegex(ValueError, "Missing"):
                evaluate(data, path)
            with path.open("a", newline="") as handle:
                csv.writer(handle).writerow(("14", NORMAL))
            report = evaluate(data, path)
            self.assertEqual(report["mAP_0_14_IoU_gt_0.4"], 1)
            self.assertEqual(report["normal_image_false_positive_rate"], 0)
            path.write_text(path.read_text().replace(NORMAL, "0 0.1 1 1 2 2"))
            report = evaluate(data, path)
            self.assertEqual(report["AP_by_class"]["No finding"], 0)
            self.assertEqual(report["mAP_0_14_IoU_gt_0.4"], 14 / 15)
            self.assertEqual(report["normal_image_false_positive_rate"], 1)
            with path.open("a", newline="") as handle:
                csv.writer(handle).writerow(("14", NORMAL))
            with self.assertRaisesRegex(ValueError, "repeated"):
                evaluate(data, path)


if __name__ == "__main__":
    unittest.main()

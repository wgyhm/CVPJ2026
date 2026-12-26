"""Fast protocol checks. Set AMIA_DATA and E1200_RAW for full replay."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from amia_data import NORMAL
from amia_voc import average_precision, evaluate
from paper16_data import config, digest
from paper16_schedule import factor
from prepare import prepare_split
from rac import postprocess, rescore


class Protocol(unittest.TestCase):
    def test_initialization_and_schedule(self):
        cfg = config()
        self.assertEqual(list(cfg["experiments"]), ["E1200"])
        self.assertFalse(cfg["base"]["pretrained"])
        self.assertEqual(cfg["base"]["epochs"], 160)
        self.assertEqual(cfg["base"]["seed"], 42)
        self.assertEqual(factor(99, 100, 160, 0.02), 1)
        self.assertLess(factor(100, 100, 160, 0.02), 1)
        self.assertAlmostEqual(factor(159, 100, 160, 0.02) * 0.005, 0.0001)

    def test_strict_iou(self):
        gt = {"id": [(0, 0, 10, 10)]}
        self.assertEqual(average_precision(gt, [(0.9, "id", (0, 0, 4, 10))]), 0)
        self.assertEqual(average_precision(gt, [(0.9, "id", (0, 0, 5, 10))]), 1)

    def test_rac(self):
        prior = [[0.0, 1.0]] * 15
        p = config()["inference"]
        self.assertEqual(rescore(NORMAL, prior, p), NORMAL)
        row = "1 0.9 0 0 10 10 1 0.8 0 0 10 10 2 0.5 0 0 10 10"
        out = rescore(row, prior, p).split()
        self.assertEqual(
            [t for i, t in enumerate(out) if i % 6 != 1],
            [t for i, t in enumerate(row.split()) if i % 6 != 1],
        )
        self.assertAlmostEqual(float(out[13]), 1 / 3)
        z = 0.8 * math.exp(-1 / 0.3) * 2**0.75
        self.assertAlmostEqual(float(out[7]), z / (1 + z))
        with self.assertRaises(ValueError):
            rescore("2 0.001 0 0 10 10", prior, p)

    @unittest.skipUnless(
        os.environ.get("E1200_RAW") and os.environ.get("AMIA_DATA"), "AMIA and raw candidates required"
    )
    def test_replay(self):
        data = prepare_split()
        expected = {
            "val": "3801e4a80e700f5a2d39bd76fce4aef566c0eb57d1303d02fc17ec82b6c8020d",
            "test": "856d11478cc6f36a1f2b6a797f873265747204114dfc6feb9805509db0746e41",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for split, sha in expected.items():
                target = Path(tmp) / f"{split}.csv"
                postprocess(
                    Path(os.environ["E1200_RAW"]) / f"{split}.raw.csv",
                    target,
                    data,
                    split,
                    config()["inference"],
                )
                self.assertEqual(digest(target), sha)
                if split == "val":
                    score = evaluate(data, target)["mAP_0_14_IoU_gt_0.4"]
                    self.assertAlmostEqual(score, 0.39957879097423743, places=12)


if __name__ == "__main__":
    unittest.main()

"""Evaluate validation data or export a test CSV, without a training directory."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from amia_baseline import predict
from amia_data import ROOT, local
from amia_model_task import load_detector
from amia_voc import evaluate
from paper16_data import config, digest, model_task
from prepare import prepare_split
from rac import postprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="Trusted E1200 EMA checkpoint")
    source.add_argument("--raw", type=Path, help="Replay raw predictions without loading a model")
    parser.add_argument("--sha256", help="Expected input digest, required for checkpoints")
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="E1200", help="New folder name under outputs/")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Choose a single new folder name")
    if args.weights and not args.sha256:
        parser.error("--weights requires --sha256 from the trusted checkpoint record")
    path = (args.raw or args.weights).resolve(strict=True)
    checksum = digest(path)
    if args.sha256 and checksum != args.sha256.lower():
        parser.error("Input SHA-256 mismatch")
    if args.weights and path.suffix != ".pt":
        parser.error("Expected a .pt checkpoint")
    cfg = config()
    params = cfg["inference"]
    data = prepare_split()
    dest = local(ROOT / "outputs" / args.name / args.split)
    dest.mkdir(parents=True, exist_ok=False)
    if args.weights:
        task = model_task("E1200")
        detector = load_detector(path, task)
        if detector.model.stride.tolist() != [4, 8, 16, 32] or not hasattr(detector.model, "i5_asff"):
            raise ValueError("Expected the DASF-Net P2 and ASFF architecture")
        options = SimpleNamespace(
            imgsz=cfg["base"]["imgsz"],
            batch=cfg["base"]["batch"],
            conf=params["conf"],
            device=args.device,
        )
        raw = dest / "candidates.raw.csv"
        predict(detector, data, args.split, raw, options, task)
    else:
        raw = path
    output = dest / "rac.csv"
    postprocess(raw, output, data, args.split, params)
    report = {
        "split": args.split,
        "images": len(data.ids[args.split]),
        "parameters": params,
        "input_type": "checkpoint" if args.weights else "raw",
        "input_sha256": checksum,
        "raw_sha256": digest(raw),
        "rac_sha256": digest(output),
    }
    if args.split == "val":
        report["metrics"] = evaluate(data, output)
    text = json.dumps(report, indent=2, allow_nan=False)
    (dest / "report.json").write_text(text + "\n")
    print(output)
    print(text)


if __name__ == "__main__":
    main()

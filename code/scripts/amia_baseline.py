"""Convert the detector's output to original-image coordinates before rescoring."""

import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from amia_data import NAMES, NORMAL, ROOT, check_images, image_dir, local


def original_box(xyxyn, size):
    w, h = size
    if not all(math.isfinite(v) for v in xyxyn):
        raise ValueError(f"Non-finite model box: {xyxyn}")
    return tuple(round(min(1.0, max(0.0, v)) * d) for v, d in zip(xyxyn, (w, h, w, h)))


def prediction_string(result, size):
    if result.boxes is None:
        return NORMAL
    boxes = result.boxes.cpu()
    tokens = []
    for label, score, box in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
    ):
        if not (label == int(label) and 0 <= label < len(NAMES) and 0 <= score <= 1):
            raise ValueError("Unexpected model class or confidence")
        x1, y1, x2, y2 = original_box(box, size)
        if x1 < x2 and y1 < y2:
            tokens.append(f"{int(label)} {score:.8g} {x1} {y1} {x2} {y2}")
    return " ".join(tokens) or NORMAL


def predict(model, data, split, output, args, task):
    if model.task != "detect" or tuple(model.names[i] for i in range(len(model.names))) != NAMES:
        raise ValueError("Inference requires a 14-class AMIA detector in official class order")
    ids = data.ids[split]
    check_images(split, ids)
    output = local(output)
    protected = (ROOT / "data" / name for name in ("raw", "extracted", "splits"))
    if output.suffix.lower() != ".csv" or any(output.is_relative_to(p) for p in protected):
        raise ValueError("Choose a .csv output outside the official data and split directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            writer = csv.writer(tmp)
            writer.writerow(("image_id", "PredictionString"))
            for start in range(0, len(ids), args.batch):
                batch = ids[start : start + args.batch]
                paths = [str(image_dir(split) / f"{i}.png") for i in batch]
                results = model.predict(
                    paths,
                    stream=True,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    device=args.device,
                    verbose=False,
                    save=False,
                    augment=False,
                    batch=len(batch),
                    **task.predict_options,
                )
                for image_id, result in zip(batch, results, strict=True):
                    if Path(result.path).stem != image_id:
                        raise ValueError(f"Unexpected prediction order at {image_id}")
                    writer.writerow((image_id, prediction_string(result, data.sizes[image_id])))
            tmp.flush()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{len(ids)} rows -> {output}")

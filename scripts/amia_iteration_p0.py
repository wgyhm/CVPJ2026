"""Training-only augmentation diagnostics and immutable first-iteration provenance."""

from copy import deepcopy
import json
from pathlib import Path
import random
from unittest.mock import patch

from amia_data import Dataset, NAMES, ROOT, SPLITS, META, image_dir, prepare
from amia_checkpoint import write_json
from amia_iteration import CONFIG, configuration, digest


def box_short_side(data, image_id, box):
    w, h = data.sizes[image_id]
    return min((box[2] - box[0]) * 1024 / w, (box[3] - box[1]) * 1024 / h)


def draw_preview(img, boxes, classes, path, normalized=True):
    import numpy as np
    from PIL import Image, ImageDraw

    if hasattr(img, "numpy"):
        img = img.permute(1, 2, 0).numpy()
    canvas = Image.fromarray(np.ascontiguousarray(img).astype("uint8"))
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    for box, label in zip(boxes, classes):
        if normalized:
            cx, cy, bw, bh = map(float, box)
            xy = ((cx - bw/2)*w, (cy - bh/2)*h, (cx + bw/2)*w, (cy + bh/2)*h)
        else:
            xy = tuple(map(float, box))
        draw.rectangle(xy, outline="red", width=2)
        draw.text((xy[0], xy[1]), str(int(label)), fill="yellow")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def preview_dataset(dataset, output, indices=None):
    import numpy as np
    import torch
    from ultralytics.data.augment import RandomPerspective

    output.mkdir(parents=True, exist_ok=True)
    indices = indices or list(range(min(4, len(dataset))))
    reports = []
    original = RandomPerspective.box_candidates
    for order, index in enumerate(indices):
        random.seed(4200 + order); np.random.seed(4200 + order); torch.manual_seed(4200 + order)
        counts = []

        def observed(*args, **kwargs):
            kept = original(*args, **kwargs)
            counts.append({"before_affine_filter": len(kept), "kept": int(kept.sum()),
                           "removed_by_crop_or_size_filter": int((~kept).sum())})
            return kept

        with patch.object(RandomPerspective, "box_candidates", staticmethod(observed)):
            sample = dataset[index]
        boxes = sample["bboxes"].numpy()
        if not np.isfinite(boxes).all() or (boxes.size and (boxes.min() < 0 or boxes.max() > 1)):
            raise ValueError("Augmentation produced invalid normalized boxes")
        draw_preview(sample["img"], boxes, sample["cls"].flatten().tolist(), output / f"sample-{order}.png")
        reports.append({"image": dataset.im_files[index], "seed": 4200 + order,
                        "output_boxes": len(boxes), "affine_filter": counts})
    write_json(output / "preview.json", {"samples": reports,
               "count_scope": "RandomPerspective clipping/size filter; excludes boxes already removed by Mosaic clipping"})
    return reports


def main():
    config, task, options = configuration("B0")
    from amia_model_task import load_detector

    load_detector(task.checkpoint, task)
    import cv2
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.augment import RandomHSV
    from ultralytics.data.dataset import YOLODataset

    out = ROOT / "experiments" / config["campaign"]
    out.mkdir(parents=True, exist_ok=True)
    data = Dataset.load()
    reference = json.loads((ROOT / "configs/reproducibility.json").read_text())
    for split, entry in reference["splits"].items():
        if digest(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Split digest mismatch: {split}")
    for name, entry in reference["dataset"]["metadata"].items():
        if digest(META / name) != entry["sha256"]:
            raise ValueError(f"Metadata digest mismatch: {name}")
    statistics = {}
    for split in ("train", "val"):
        sizes = [box_short_side(data, i, b) for i in data.ids[split] for _, b in data.boxes[i]]
        statistics[split] = {
            "images": len(data.ids[split]), "boxes": len(sizes),
            "short_side_quantiles_1024": dict(zip(("0", "0.1", "0.25", "0.5", "0.9", "1"),
                                                      map(float, np.quantile(sizes, [0, .1, .25, .5, .9, 1])))),
            "small_boxes": sum(s < 16 for s in sizes),
            "class_images": {name: sum(any(c == k for c, _ in data.boxes[i]) for i in data.ids[split])
                             for k, name in enumerate(NAMES)},
            "class_boxes": {name: sum(c == k for i in data.ids[split] for c, _ in data.boxes[i])
                            for k, name in enumerate(NAMES)},
        }
    if statistics["train"]["small_boxes"] < 100:
        raise ValueError("Fewer than 100 train boxes below 16 px; freeze a train-derived threshold before proceeding")
    selected = [next(i for i in data.ids["train"] if not data.boxes[i])]
    for predicate in (
        lambda i: any(box_short_side(data, i, b) < 16 for _, b in data.boxes[i]),
        lambda i: any(box_short_side(data, i, b) > 200 for _, b in data.boxes[i]),
        lambda i: bool(data.boxes[i]),
    ):
        selected.append(next(i for i in data.ids["train"] if i not in selected and predicate(i)))
    hs = []
    for order, image_id in enumerate(selected):
        image = cv2.imread(str(image_dir("train") / f"{image_id}.png"))
        equal = bool(np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 1], image[..., 2]))
        np.random.seed(42 + order)
        a = RandomHSV(.015, .7, .4)({"img": image.copy()})["img"]
        np.random.seed(42 + order)
        b = RandomHSV(0, 0, .4)({"img": image.copy()})["img"]
        delta = np.abs(a.astype("int16") - b.astype("int16"))
        hs.append({"image_id": image_id, "channels_equal": equal, "max_difference": int(delta.max()),
                   "mean_difference": float(delta.mean())})
        if not equal or delta.max():
            raise ValueError("H/S equivalence check failed")
        w, h = data.sizes[image_id]
        boxes = [(x1*1024/w, y1*1024/h, x2*1024/w, y2*1024/h) for _, (x1,y1,x2,y2) in data.boxes[image_id]]
        draw_preview(image[..., ::-1], boxes, [c for c, _ in data.boxes[image_id]],
                     out / "previews" / f"original-{order}.png", normalized=False)
    prepared = prepare(data, task.prepared / config["campaign"] / "preview")
    dataset = YOLODataset(img_path=str(prepared.parent / "train.txt"), imgsz=640, batch_size=16,
                          augment=True, hyp=get_cfg(overrides=options), rect=False, cache=False,
                          data={"names": dict(enumerate(NAMES)), "nc": 14}, task="detect")
    indices = [next(k for k, p in enumerate(dataset.im_files) if Path(p).stem == i) for i in selected]
    # Give Mosaic a fixed, representative reservoir, independent of sample order.
    reservoir = sorted(set(indices + list(range(32))))
    for index in reservoir:
        dataset.get_image_and_label(index)
    previews = {}
    for key in ("B0", "M0", "M30", "F0", "V15", "R1024"):
        _, _, variant = configuration(key)
        dataset.imgsz = variant["imgsz"]
        # Rebuild so cached image dimensions cannot leak across resolution variants.
        dataset.ims = [None] * len(dataset)
        dataset.buffer.clear()
        for index in reservoir:
            dataset.get_image_and_label(index)
        hyp = get_cfg(overrides=variant)
        dataset.transforms = dataset.build_transforms(hyp)
        previews[key] = preview_dataset(dataset, out / "previews" / key, indices)
        if key == "M30":
            dataset.close_mosaic(hyp=deepcopy(hyp))
            previews["M30-epoch51"] = preview_dataset(dataset, out / "previews" / "M30-epoch51", indices)
    report = {"config_sha256": digest(CONFIG), "small_box_threshold_1024": 16,
              "small_box_definition": "source-PNG-equivalent short side strictly below 16 px",
              "statistics": statistics, "hs_equivalence": hs,
              "fixed_train_samples": selected, "previews": previews}
    write_json(out / "p0-data.json", report)
    print(json.dumps({"P0_DATA_OK": True, "statistics": statistics, "hs_equivalence": hs}), flush=True)


if __name__ == "__main__":
    main()

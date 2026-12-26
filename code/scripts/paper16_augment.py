"""Independent source light/flip; cumulative E5J or exact native filtering."""

import gzip
import hashlib
import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
from paper16_data import config, directory
from ultralytics.data.augment import (
    Format,
    MixUp,
    Mosaic,
    RandomFlip,
    RandomPerspective,
)
from ultralytics.data.dataset import YOLODataset


def pixel_boxes(labels):
    inst = deepcopy(labels["instances"])
    inst.convert_bbox("xyxy")
    if inst.normalized:
        h, w = labels["img"].shape[:2]
        inst.denormalize(w, h)
    return inst.bboxes.copy()


def areas(boxes):
    return np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)


from collections import Counter

from p2fix_geometry import candidates


def source_parameters(seed, epoch, anchor, index, occurrence):
    key = f"{seed}:{epoch}:{anchor}:{index}:{occurrence}:source"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
    return bool(rng.random() < 0.5), bool(rng.random() < 0.5), float(rng.uniform(0.9, 1.1))


def brighten(image, gain):
    if (
        image.dtype != np.uint8
        or not np.array_equal(image[..., 0], image[..., 1])
        or not np.array_equal(image[..., 0], image[..., 2])
    ):
        raise ValueError("Expected native uint8 replicated grayscale source")
    value = image.astype(np.float32) * gain
    clipped = int(np.count_nonzero((value[..., 0] < 0) | (value[..., 0] > 255)))
    return np.rint(value.clip(0, 255)).astype(np.uint8), clipped


class CumulativeMosaic(Mosaic):
    def _mosaic4(self, labels):
        for slot, item in enumerate([labels, *labels["mix_labels"]]):
            item["cls"][:, 3] = slot
        return super()._mosaic4(labels)

    def _cat_labels(self, patches):
        for patch in patches:
            patch["cls"][:, 1] = areas(pixel_boxes(patch))
        before = [{"meta": p["cls"].tolist(), "boxes": pixel_boxes(p).tolist()} for p in patches]
        result = super()._cat_labels(patches)
        result["paper16_mosaic_before"] = before
        return result


class TrackedPerspective(RandomPerspective):
    def affine_transform(self, img, border):
        result = super().affine_transform(img, border)
        self.paper16_matrix = np.asarray(result[1], dtype=np.float64)
        self.paper16_scale = result[2]
        return result

    def box_candidates(self, box1, box2, **kwargs):
        self.area_stats = Counter()
        if self.paper16_basic:
            assert self.paper16_scale == 1.0 and not self.paper16_mosaic
            keep = (box2[2] > box2[0]) & (box2[3] > box2[1])
            ratio = np.ones(len(keep))
        elif self.paper16_cumulative:
            try:
                keep, ratio = candidates(
                    box2.T,
                    self.paper16_reference,
                    0.5,
                    scale=self.paper16_scale,
                    source=self.source_xyxy,
                    matrix=self.paper16_matrix,
                    stats=self.area_stats,
                )
            except ValueError as error:
                raise ValueError(
                    f"{error} source_meta={self.source_meta.tolist()} scale={self.paper16_scale}"
                ) from error
        else:
            # Exact frozen E602 native rule and its stage-local denominator.
            keep = super().box_candidates(box1, box2, **kwargs)
            ratio = np.divide(areas(box2.T), areas(box1.T) + 1e-16)
        self.paper16_ratio = ratio
        self.paper16_keep = keep
        self.paper16_boxes = box2.T.copy()
        return keep

    def __call__(self, labels):
        self.paper16_mosaic = bool(labels.get("paper16_mosaic_before", []))
        self.source_xyxy = pixel_boxes(labels).copy()
        self.source_meta = labels["cls"].copy()
        self.paper16_reference = labels["cls"][:, 1].copy()
        before = labels["cls"].copy()
        mosaic = labels.pop("paper16_mosaic_before", [])
        result = super().__call__(labels)
        result["cls"][:, 1] = self.paper16_ratio[self.paper16_keep]
        result["paper16_trace"] = {
            "mosaic_before": mosaic,
            "affine_meta": before.tolist(),
            "final_boxes_before_filter": self.paper16_boxes.tolist(),
            "ratio": self.paper16_ratio.tolist(),
            "keep": self.paper16_keep.tolist(),
            "scale": float(self.paper16_scale),
            "audit": dict(self.area_stats),
            "filter": "E5J-cumulative"
            if self.paper16_cumulative
            else ("basic" if self.paper16_basic else "E602-native"),
        }
        return result


class TraceMixUp(MixUp):
    def _mix_transform(self, labels):
        traces = [labels["paper16_trace"], labels["mix_labels"][0]["paper16_trace"]]
        result = super()._mix_transform(labels)
        result["paper16_trace"] = {"mixup_donors": traces}
        return result


class FinalFormat(Format):
    def __call__(self, labels):
        if labels["img"].shape[:2] != (640, 640):
            raise ValueError("Expected final640 output")
        return super().__call__(labels)


def instrument(t, cumulative, basic, seen=None):
    seen = set() if seen is None else seen
    if id(t) in seen:
        return
    seen.add(id(t))
    kind = type(t).__name__
    if kind == "Mosaic":
        t.__class__ = CumulativeMosaic
    elif kind == "RandomPerspective":
        t.__class__ = TrackedPerspective
        t.paper16_cumulative = cumulative
        t.paper16_basic = basic
    elif kind == "MixUp":
        t.__class__ = TraceMixUp
    elif kind == "Format":
        t.__class__ = FinalFormat
    if isinstance(t, RandomFlip) and t.direction == "horizontal":
        t.p = 0.0
    for child in getattr(t, "transforms", []):
        instrument(child, cumulative, basic, seen)
    for attr in ("pre_transform", "transform"):
        child = getattr(t, attr, None)
        if child is not None:
            instrument(child, cumulative, basic, seen)


class FinalDataset(YOLODataset):
    def get_image_and_label(self, index):
        result = super().get_image_and_label(index)
        if not self.augment:
            return result
        occurrence = self.paper16_source_calls
        self.paper16_source_calls += 1
        epoch = int(self.paper16_control[0])
        flip, light, gain = source_parameters(
            self.paper16_seed, epoch, self.paper16_anchor, index, occurrence
        )
        doflip = flip and self.paper16_factors["source_flip"]
        dolight = light and self.paper16_factors["source_brightness"]
        if doflip:
            flip_rng = random.getstate()
            result = RandomFlip(p=1.0, direction="horizontal")(result)
            random.setstate(flip_rng)
        clipped = 0
        if dolight:
            result["img"], clipped = brighten(result["img"], gain)
        record = {
            "image_index": int(index),
            "occurrence": occurrence,
            "flip": doflip,
            "brightness": dolight,
            "gain": gain if dolight else 1.0,
            "clipped_pixels": clipped,
        }
        self.paper16_sources.append(record)
        n = len(result["cls"])
        result["cls"] = np.concatenate(
            (
                result["cls"],
                areas(pixel_boxes(result))[:, None],
                np.full((n, 1), index),
                np.zeros((n, 1)),
                np.arange(n)[:, None],
            ),
            axis=1,
        ).astype(np.float32)
        return result

    def __getitem__(self, index):
        if not self.augment:
            return super().__getitem__(index)
        old_rng = random.getstate(), np.random.get_state()
        epoch = int(self.paper16_control[0])
        seed = self.paper16_seed + epoch * 1000003 + int(index) * 9176
        random.seed(seed)
        np.random.seed(seed % 2**32)
        self.paper16_anchor = int(index)
        self.paper16_source_calls = 0
        self.paper16_sources = []
        try:
            result = super().__getitem__(index)
        finally:
            random.setstate(old_rng[0])
            np.random.set_state(old_rng[1])
        meta = result["cls"]
        result["cls"] = meta[:, :1]
        trace = result.pop("paper16_trace", {})
        stats = np.zeros((14, 4), np.float64)
        counts = Counter()
        for donor in trace.get("mixup_donors", [trace]):
            counts.update(donor.get("audit", {}))
            for patch in donor.get("mosaic_before", []):
                for row in patch["meta"]:
                    stats[int(row[0]), 0] += 1
            for row in donor.get("affine_meta", []):
                stats[int(row[0]), 1] += 1
        for cls in meta[:, 0].tolist():
            stats[int(cls), 2:] += 1
        result["p2_audit"] = torch.tensor(
            [
                counts[k]
                for k in ("size_rejected", "aspect_rejected", "roundoff_clamped", "affine_rechecked")
            ]
        )
        result["paper16_stats"] = torch.from_numpy(stats)
        sources = self.paper16_sources
        result["paper16_source_stats"] = torch.tensor(
            [
                len(sources),
                sum(x["flip"] for x in sources),
                sum(x["brightness"] for x in sources),
                sum(x["gain"] for x in sources),
                sum(x["clipped_pixels"] for x in sources),
            ],
            dtype=torch.float64,
        )
        # Bound verbose audit while retaining epoch/class counts for all batches.
        if index < 4:
            path = (
                directory()
                / "traces"
                / self.paper16_tag
                / self.paper16_identifier
                / f"epoch{epoch:03d}-pid{os.getpid()}.jsonl.gz"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "index": int(index),
                "sources": sources,
                "trace": trace,
                "classes": meta[:, 0].tolist(),
                "xywh_normalized": result["bboxes"].tolist(),
                "metadata": meta[:, 1:].tolist(),
            }
            with gzip.open(path, "at") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return result

    @staticmethod
    def collate_fn(batch):
        numeric = torch.stack([x.pop("p2_audit") for x in batch]).sum(0)
        stats = torch.stack([x.pop("paper16_stats") for x in batch]).sum(0)
        sources = torch.stack([x.pop("paper16_source_stats") for x in batch]).sum(0)
        result = YOLODataset.collate_fn(batch)
        result["p2_audit"] = numeric
        result["paper16_stats"] = stats
        result["paper16_source_stats"] = sources
        return result


def attach(dataset, identifier, control, tag):
    dataset.__class__ = FinalDataset
    dataset.paper16_identifier = identifier
    dataset.paper16_control = control
    dataset.paper16_tag = tag
    dataset.paper16_seed = int(config()["base"]["seed"])
    dataset.paper16_factors = config()["factors"][identifier]
    instrument(
        dataset.transforms,
        dataset.paper16_factors["cumulative_crop"],
        dataset.paper16_factors["rule"] == "basic",
    )
    return dataset

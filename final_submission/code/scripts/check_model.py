"""Exercise E1200 on two real examples on CPU. No historical weights required."""

import multiprocessing as mp
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from amia_baseline import predict
from amia_data import NAMES, ROOT, prepare
from amia_model_task import load_detector
from diagnostics import select_smoke_ids
from iteration2_augment import install
from iteration3_augment import clean_transforms
from paper16_data import config, model_task
from paper16_train import state_hash
from prepare import prepare_split


def main():
    cfg = config()
    data = prepare_split()
    for split in ("train", "val"):
        data.ids[split] = select_smoke_ids(data, split, 64)
    task = model_task("E1200")
    detector = load_detector(task.checkpoint, task)
    if detector.ckpt:
        raise ValueError("Expected architecture-only initialization")
    del detector
    import torch
    from paper16_augment import attach
    from paper16_models import build_model
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils import YAML

    torch.set_num_threads(3)
    with TemporaryDirectory(dir=ROOT / ".cache") as tmp:
        folder = Path(tmp)
        hyp = get_cfg(overrides=cfg["base"])
        prepared = prepare(data, folder / "labels")
        dataset = YOLODataset(
            img_path=str(prepared.parent / "train.txt"),
            imgsz=640,
            batch_size=8,
            augment=True,
            hyp=deepcopy(hyp),
            data=YAML.load(str(prepared)),
            cache=False,
        )
        clean_transforms(dataset.transforms)
        control = mp.Array("d", [1, 1])
        audit = mp.Array("d", 162 * 4)
        if install(dataset.transforms, control, audit) != 1:
            raise RuntimeError("Missing Mosaic transform")
        attach(dataset, "E1200", control, "cpu-check")
        samples = []
        for i in range(len(dataset)):
            sample = dataset[i]
            if len(sample["cls"]):
                samples.append(sample)
            if len(samples) == 2:
                break
        assert len(samples) == 2 and audit[4] > 0
        batch = dataset.collate_fn(samples)
        batch["img"] = torch.nn.functional.interpolate(batch["img"].float() / 255, size=(128, 128))
        torch.manual_seed(42)
        model = build_model(str(task.checkpoint), 14, 3, "E1200")
        model.args = deepcopy(hyp)
        model.names = dict(enumerate(NAMES))
        initial = state_hash(model)
        print("Initial SHA-256", initial, flush=True)
        if initial != cfg["initial_sha256"]:
            raise ValueError("E1200 initial tensors differ from the frozen run")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
        model.train()
        loss, _ = model.loss(batch)
        assert torch.isfinite(loss).all()
        loss.sum().backward()
        assert model.p2.detail.weight.grad.abs().sum() > 0
        optimizer.step()
        assert state_hash(model) != initial
        model.eval()
        state = folder / "debug.pt"
        torch.save(
            {
                "ema": model.half(),
                "model": None,
                "train_args": vars(hyp),
                "epoch": 0,
                "version": task.version,
            },
            state,
        )
        restored = load_detector(state, task)
        assert restored.model.stride.tolist() == [4, 8, 16, 32]
        data.ids["val"] = data.ids["val"][:2]
        predict(
            restored,
            data,
            "val",
            folder / "debug.csv",
            SimpleNamespace(batch=2, device="cpu", imgsz=640, conf=0.017),
            task,
        )
    print("CPU data, initialization, gradient, update, reload and prediction passed.")


if __name__ == "__main__":
    main()

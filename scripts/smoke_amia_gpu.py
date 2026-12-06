"""One synthetic optimizer step on the real detector; never an AMIA result."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from amia_data import NAMES, ROOT, local
from amia_model_task import TASKS, load_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=TASKS)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch < 2 or args.imgsz < 32 or args.imgsz % 32 or args.device < 0:
        parser.error("batch >= 2, imgsz a positive multiple of 32, device >= 0 required")
    task = TASKS[args.model]
    detector = load_detector(task.checkpoint, task)
    import torch
    import ultralytics
    from ultralytics.cfg import get_cfg

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device(f"cuda:{args.device}")
    witness = torch.randn(8, 8, device=device, requires_grad=True)
    (witness @ witness).sum().backward()
    if not torch.isfinite(witness.grad).all():
        raise RuntimeError("Seeded CUDA kernel witness failed")
    model_type = detector.task_map["detect"]["model"]
    net = model_type(deepcopy(detector.model.yaml), ch=3, nc=len(NAMES), verbose=False)
    net.load(detector.model, verbose=False)
    net.names = dict(enumerate(NAMES))
    net.nc = len(NAMES)
    net.args = get_cfg()
    net.to(device).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
    batch = {"img": torch.rand(args.batch, 3, args.imgsz, args.imgsz, device=device),
             "batch_idx": torch.tensor([0, 1], device=device),
             "cls": torch.tensor([[0.0], [8.0]], device=device),
             "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.6, 0.6, 0.1, 0.1]], device=device)}
    before = next(net.parameters()).detach().clone()
    optimizer.zero_grad()
    loss, components = net(batch)
    total = loss.sum()
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite synthetic loss")
    total.backward()
    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Missing or non-finite gradients")
    optimizer.step()
    torch.cuda.synchronize(device)
    if torch.equal(before, next(net.parameters()).detach()):
        raise RuntimeError("Optimizer step did not change the first parameter")
    result = {"time": datetime.now(timezone.utc).isoformat(), "model": task.title,
              "data": "synthetic tensors, not AMIA images", "seed": 42,
              "device": str(device), "gpu": torch.cuda.get_device_name(device),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "input_shape": list(batch["img"].shape), "classes": len(NAMES),
              "optimizer_steps": 1, "parameters_changed": True,
              "loss": float(total.detach()), "loss_components": components.detach().cpu().tolist(),
              "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "validation_score": None, "formal_training_started": False}
    output = local(args.output or task.directory / "logs/gpu-smoke.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("GPU_SMOKE_OK " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

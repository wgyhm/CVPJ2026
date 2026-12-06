"""Explicit single-node DDP helpers; imports remain standard-library-only until needed."""

from datetime import timedelta
import os


def rank():
    return int(os.environ.get("RANK", "-1"))


def world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


def primary():
    return rank() in (-1, 0)


def primary_call(function):
    """Run file/score operations once and propagate failures to every rank."""
    if world_size() == 1:
        return function()
    import torch.distributed as dist

    message = [None]
    if primary():
        try:
            message[0] = (True, function())
        except Exception as exc:
            message[0] = (False, f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(message, src=0)
    success, value = message[0]
    if not success:
        raise RuntimeError(f"Rank 0 operation failed: {value}")
    return value


def initialize(devices):
    if "LOCAL_RANK" not in os.environ or world_size() < 2:
        raise ValueError("Launch multi-GPU training explicitly with python -m torch.distributed.run")
    parts = devices.split(",")
    if len(parts) != world_size() or len(set(parts)) != len(parts) or not all(p.isdigit() for p in parts):
        raise ValueError("Physical --devices must contain exactly one unique GPU per worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    import torch
    import torch.distributed as dist

    torch.multiprocessing.set_start_method("spawn", force=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=600),
                            device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))


def cleanup():
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()

"""Explicit single-node DDP helpers; imports remain standard-library-only until needed."""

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
        except Exception as exc:  # noqa: BLE001 - forward failures to all ranks
            message[0] = (False, f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(message, src=0)
    success, value = message[0]
    if not success:
        raise RuntimeError(f"Rank 0 operation failed: {value}")
    return value

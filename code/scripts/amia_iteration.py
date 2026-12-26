"""Preserve the most recent full training state separately from best EMA."""

import os
import random
from copy import deepcopy


def atomic_torch_save(value, path):
    import torch

    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def full_state(trainer):
    """Preserve unquantized training state separately from inference checkpoints."""
    import numpy as np
    import torch

    dataset = trainer.train_loader.dataset
    return {
        "epoch": trainer.epoch,
        "train_args": vars(trainer.args),
        "model": {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()},
        "ema": {k: v.detach().cpu().clone() for k, v in trainer.ema.ema.state_dict().items()},
        "optimizer": deepcopy(trainer.optimizer.state_dict()),
        "scheduler": trainer.scheduler.state_dict(),
        "scaler": trainer.scaler.state_dict(),
        "ema_updates": trainer.ema.updates,
        "best_fitness": trainer.best_fitness,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "loader_generator": trainer.train_loader.generator.get_state(),
        "dataset_buffer": list(getattr(dataset, "buffer", [])),
        "mosaic_probability": mosaic_probability(dataset),
        "gradients": {
            n: p.grad.detach().cpu().clone()
            for n, p in trainer.model.named_parameters()
            if p.grad is not None
        },
        "restore_note": "Epoch-boundary state; no automatic restart. Validate sampler/accumulation replay before claiming exact continuation.",
    }


def mosaic_probability(dataset):
    def walk(transform):
        values = [float(transform.p)] if type(transform).__name__ == "Mosaic" else []
        for child in getattr(transform, "transforms", []):
            values.extend(walk(child))
        child = getattr(transform, "pre_transform", None)
        if child is not None:
            values.extend(walk(child))
        return values

    return max(walk(dataset.transforms), default=0.0)

"""Flat + cosine schedule, retaining each optimizer group multiplier."""

import math


def factor(epoch, flat_epochs, total_epochs, final_ratio):
    # LambdaLR(0) and training epoch 1 both retain the peak. Epoch 160 hits the floor.
    progress = min(max((epoch + 1 - flat_epochs) / (total_epochs - flat_epochs), 0.0), 1.0)
    return final_ratio + (1 - final_ratio) * (1 + math.cos(math.pi * progress)) / 2


class FlatCosineMixin:
    def _setup_scheduler(self):
        from paper16_data import config
        from torch.optim.lr_scheduler import LambdaLR

        schedule = config()["schedule"][self.lr_experiment]
        assert self.args.warmup_epochs == 0 and self.args.momentum == 0.9
        self.paper16_warm = schedule["warmup"]
        self.lf = lambda epoch: factor(epoch, schedule["flat_epochs"], self.epochs, self.args.lrf)
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lf)

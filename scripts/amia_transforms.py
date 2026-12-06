"""Pickle-safe equivalents for the pinned RT-DETR validation preprocessing."""


def rtdetr_ratio_pad(labels):
    return {**labels, "ratio_pad": [labels["ratio_pad"], [0, 0]]}

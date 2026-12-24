"""Shared cosine learning rate schedule for pretraining and replay."""
from math import cos, pi
from taijiflow.config import cfg


def learning_rate(step, steps, peak, warmup=0):
    floor = cfg.training.cosine_floor
    scale = min(1, (step + 1) / warmup) if warmup else 1.
    return peak * scale * ((1 + floor) / 2 + (1 - floor) / 2 * cos(pi * step / steps))

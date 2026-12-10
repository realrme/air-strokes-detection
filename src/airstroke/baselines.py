"""Baselines.

B-pen: velocity-threshold rule with hysteresis (in the spirit of the
velocity-based rules of Roy et al. 2018 / Mukherjee et al. 2018). Speed is
normalized by the median speed of the sequence; a frame is pen-up when the
smoothed speed rises above `hi` and goes back to pen-down when it falls below
`lo`. Runs shorter than `min_len` frames are merged into their neighbours.
Thresholds are grid-searched on the training split only.

B-char: a small 1D-CNN over per-frame features that predicts the character
only (no stroke or pen supervision).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn as nn

from .features import speed
from .metrics import boundary_f1


# ---------------------------------------------------------------- B-pen
def pen_rule(xy: np.ndarray, hi: float, lo: float, win: int = 3, min_len: int = 2) -> np.ndarray:
    s = speed(xy)
    if win > 1:
        s = np.convolve(s, np.ones(win) / win, mode="same")
    s = s / max(np.median(s), 1e-9)
    pen = np.ones(len(s), dtype=np.int8)
    up = False
    for t, v in enumerate(s):
        if not up and v > hi:
            up = True
        elif up and v < lo:
            up = False
        pen[t] = 0 if up else 1
    # remove very short runs
    if min_len > 1:
        t = 0
        while t < len(pen):
            u = t
            while u < len(pen) and pen[u] == pen[t]:
                u += 1
            if u - t < min_len and t > 0:
                pen[t:u] = pen[t - 1]
            t = u
    return pen


def fit_pen_rule(xys: list, pens: list, tol: int = 3) -> tuple[dict, float]:
    best, best_f1 = None, -1.0
    for hi, lo, win in itertools.product(
        np.arange(1.0, 3.01, 0.1), np.arange(0.5, 2.01, 0.1), (1, 3, 5)
    ):
        if lo > hi:
            continue
        preds = [pen_rule(x, hi, lo, win) for x in xys]
        f1 = boundary_f1(preds, pens, tol)["f1"]
        if f1 > best_f1:
            best_f1, best = f1, {"hi": round(float(hi), 2), "lo": round(float(lo), 2), "win": win}
    return best, best_f1


# ---------------------------------------------------------------- B-char
class CharCNN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, width: int = 64):
        super().__init__()
        layers, c = [], in_dim
        for w in (width, width, width * 2, width * 2):
            layers += [nn.Conv1d(c, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU()]
            c = w
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x, mask):  # x (B,T,F), mask (B,T)
        h = self.net(x.transpose(1, 2))  # (B,C,T)
        m = mask[:, None, :].float()
        h = (h * m).sum(-1) / m.sum(-1).clamp(min=1)
        return self.head(h)


def pad_batch(feats: list[np.ndarray]):
    T = max(len(f) for f in feats)
    F = feats[0].shape[1]
    x = np.zeros((len(feats), T, F), np.float32)
    m = np.zeros((len(feats), T), bool)
    for i, f in enumerate(feats):
        x[i, : len(f)] = f
        m[i, : len(f)] = True
    return torch.from_numpy(x), torch.from_numpy(m)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

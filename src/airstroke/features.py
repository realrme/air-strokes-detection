"""Per-frame features from a fingertip trajectory (no pen information)."""
from __future__ import annotations

import numpy as np


def normalize(xy: np.ndarray) -> np.ndarray:
    """Center on the bounding-box middle and scale the longer side to 1."""
    lo, hi = xy.min(0), xy.max(0)
    span = max(float((hi - lo).max()), 1e-6)
    return (xy - (lo + hi) / 2) / span


def speed(xy: np.ndarray) -> np.ndarray:
    d = np.diff(xy, axis=0, prepend=xy[:1])
    return np.linalg.norm(d, axis=1)


def frame_features(xy: np.ndarray) -> np.ndarray:
    """(T, 7): x, y, dx, dy, speed, cos(theta), sin(theta). Uses normalized coords."""
    p = normalize(xy)
    d = np.diff(p, axis=0, prepend=p[:1])
    s = np.linalg.norm(d, axis=1)
    cos = np.where(s > 1e-8, d[:, 0] / np.maximum(s, 1e-8), 0.0)
    sin = np.where(s > 1e-8, d[:, 1] / np.maximum(s, 1e-8), 0.0)
    return np.stack([p[:, 0], p[:, 1], d[:, 0] * 10, d[:, 1] * 10, s * 10, cos, sin], 1).astype(np.float32)

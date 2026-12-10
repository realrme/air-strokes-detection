"""Load stroke medians from Make Me a Hanzi (graphics.txt).

Make Me a Hanzi uses a 1024x1024 box with the y axis pointing up and the
baseline at y=900 (see the project's README). We flip y so that y grows
downward like image coordinates, then scale to [0, 1].
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRAPHICS = ROOT / "data/raw/makemeahanzi/graphics.txt"


@lru_cache(maxsize=1)
def _load_all(path: str = str(GRAPHICS)) -> dict[str, list[list[list[float]]]]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[rec["character"]] = rec["medians"]
    return out


def all_characters() -> list[str]:
    return list(_load_all().keys())


def medians(char: str) -> list[np.ndarray]:
    """Return one (n_i, 2) float array per stroke, in stroke order, coords in [0,1]."""
    strokes = _load_all()[char]
    res = []
    for s in strokes:
        a = np.asarray(s, dtype=np.float64)
        x = a[:, 0] / 1024.0
        y = (900.0 - a[:, 1]) / 1024.0
        res.append(np.stack([x, y], axis=1))
    return res

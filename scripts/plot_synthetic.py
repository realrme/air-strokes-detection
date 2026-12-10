"""Draw a few synthetic samples (pen-down = dark, pen-up = light red) for checking and slides."""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.features import normalize  # noqa: E402

d = pickle.load(open(ROOT / "data/synthetic/pilot10.pkl", "rb"))
s = d["splits"]["train"]
cell, rows = 200, 3
chars = d["chars"]
img = np.full((cell * rows, cell * len(chars), 3), 255, np.uint8)
for ci in range(len(chars)):
    idx = np.flatnonzero(s["label"] == ci)[: rows * 7 : 7]
    for r, i in enumerate(idx):
        p = normalize(s["xy"][i]) * (cell * 0.8) + cell / 2
        p = p + [ci * cell, r * cell]
        pen = s["pen"][i]
        for t in range(1, len(p)):
            col = (30, 30, 30) if pen[t] else (150, 150, 255)
            cv2.line(img, tuple(np.int32(p[t - 1])), tuple(np.int32(p[t])), col, 2, cv2.LINE_AA)
out = ROOT / "results/figures/synthetic_examples.png"
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), img)
print(out)

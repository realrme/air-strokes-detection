"""Build the small synthetic dataset (writer-disjoint train / val / test).

Usage: uv run python scripts/make_synthetic.py --chars configs/chars_pilot10.txt
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.synth import build_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--chars", default="configs/chars_pilot10.txt")
ap.add_argument("--seed", type=int, default=2569)
ap.add_argument("--train-writers", type=int, default=40)
ap.add_argument("--val-writers", type=int, default=10)
ap.add_argument("--test-writers", type=int, default=20)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--out", default="data/synthetic/pilot10.pkl")
a = ap.parse_args()

chars = [c.strip() for c in open(ROOT / a.chars, encoding="utf-8") if c.strip()]
w0 = 0
splits = {}
for name, n in (("train", a.train_writers), ("val", a.val_writers), ("test", a.test_writers)):
    splits[name] = build_split(chars, range(w0, w0 + n), a.reps, a.seed)
    w0 += n

out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "wb") as f:
    pickle.dump({"chars": chars, "args": vars(a), "splits": splits}, f)

summary = {"chars": "".join(chars), "seed": a.seed}
for k, s in splits.items():
    lens = [len(x) for x in s["xy"]]
    summary[k] = {"samples": len(s["xy"]), "writers": int(len(set(s["writer"].tolist()))),
                  "frames_mean": float(np.mean(lens)), "frames_min": int(min(lens)), "frames_max": int(max(lens))}
print(json.dumps(summary, ensure_ascii=False, indent=1))

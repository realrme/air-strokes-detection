"""Evaluate the synthetic-trained baselines on real recordings from scripts/capture.py.

Usage: uv run python scripts/eval_real.py [--rec data/recordings]
Writes results/baseline_real.json. Prints an error and writes nothing if no recordings exist.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.baselines import CharCNN, pad_batch, pen_rule  # noqa: E402
from airstroke.bimg import ImgCNN, render, to_tensor  # noqa: E402
from airstroke.features import frame_features  # noqa: E402
from airstroke.metrics import boundary_f1, frame_f1, topk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rec", default="data/recordings")
ap.add_argument("--chars", default="configs/chars_pilot10.txt")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--hz", type=float, default=30.0, help="resample to the synthetic frame rate")
a = ap.parse_args()

chars = [c.strip() for c in open(ROOT / a.chars, encoding="utf-8") if c.strip()]
files = sorted((ROOT / a.rec).glob("*/*.npz"))
if not files:
    sys.exit(f"No recordings in {a.rec}. Run scripts/capture.py first.")


def load(f):
    z = np.load(f)
    t = z["t_ms"].astype(float) / 1000
    tip = z["landmarks"][:, 8, :2].astype(float)
    tip[:, 0] *= float(z["frame_w"]) / float(z["frame_h"])  # isotropic units
    ok = ~np.isnan(tip[:, 0])
    if ok.sum() < 5:
        return None
    tt = np.arange(t[ok][0], t[ok][-1], 1 / a.hz)
    xy = np.stack([np.interp(tt, t[ok], tip[ok, 0]), np.interp(tt, t[ok], tip[ok, 1])], 1)
    pen = z["pen"][np.clip(np.searchsorted(t, tt), 0, len(t) - 1)]
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else float("nan")
    return {"xy": xy.astype(np.float32), "pen": pen, "label": chars.index(str(z["char"])),
            "writer": str(z["writer"]), "fps": fps, "mp_ms": float(np.median(z["mp_ms"])),
            "detect": float(ok.mean())}


S = [s for s in (load(f) for f in files) if s is not None]
skipped = len(files) - len(S)
y = np.array([s["label"] for s in S])
res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": len(S), "skipped_no_hand": skipped,
       "writers": sorted({s["writer"] for s in S}),
       "per_char_samples": {chars[c]: int((y == c).sum()) for c in range(len(chars))},
       "camera_fps_median": float(np.median([s["fps"] for s in S])),
       "mediapipe_ms_median": float(np.median([s["mp_ms"] for s in S])),
       "hand_detected_ratio_mean": float(np.mean([s["detect"] for s in S]))}

params = json.load(open(ROOT / "results/models/bpen.json"))
labelled = [s for s in S if s["pen"].sum() > 0]
if labelled:
    preds = [pen_rule(s["xy"], **params) for s in labelled]
    res["B-pen"] = {"params": params, "samples_with_pen_labels": len(labelled),
                    "boundary_f1_tol3": boundary_f1(preds, [s["pen"] for s in labelled], 3),
                    "frame_f1_pendown": frame_f1(preds, [s["pen"] for s in labelled])}

feats = [frame_features(s["xy"]) for s in S]
runs = []
for seed in [int(x) for x in a.seeds.split(",")]:
    m = CharCNN(feats[0].shape[1], len(chars)); m.load_state_dict(torch.load(ROOT / f"results/models/bchar_seed{seed}.pt")); m.eval()
    with torch.no_grad():
        x, mk = pad_batch(feats); lg = m(x, mk).numpy()
    runs.append({"seed": seed, "top1": topk(lg, y, 1), "top5": topk(lg, y, 5),
                 "pred": [chars[i] for i in lg.argmax(1)]})
res["B-char"] = {"top1_mean": float(np.mean([r["top1"] for r in runs])), "top1_std": float(np.std([r["top1"] for r in runs])),
                 "top5_mean": float(np.mean([r["top5"] for r in runs])), "runs": runs,
                 "truth": [chars[i] for i in y]}
if (ROOT / "results/models/bimg_seed0.pt").exists():
    X = to_tensor([render(s["xy"]) for s in S])
    iruns = []
    for seed in [int(x) for x in a.seeds.split(",")]:
        m = ImgCNN(len(chars)); m.load_state_dict(torch.load(ROOT / f"results/models/bimg_seed{seed}.pt")); m.eval()
        with torch.no_grad():
            lg = m(X).numpy()
        iruns.append({"seed": seed, "top1": topk(lg, y, 1), "top5": topk(lg, y, 5),
                      "pred": [chars[i] for i in lg.argmax(1)]})
    res["B-img"] = {"top1_mean": float(np.mean([r["top1"] for r in iruns])),
                    "top1_std": float(np.std([r["top1"] for r in iruns])),
                    "top5_mean": float(np.mean([r["top5"] for r in iruns])), "runs": iruns}
out = ROOT / "results/baseline_real.json"
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("B-char", "B-img")}, ensure_ascii=False, indent=1))
for k in ("B-char", "B-img"):
    if k in res:
        print(k, "top1", res[k]["top1_mean"], "top5", res[k]["top5_mean"])

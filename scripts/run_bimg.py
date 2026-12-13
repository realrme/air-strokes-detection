"""Run B-img (trajectory image + 2D CNN) on the synthetic pilot set.

Usage: uv run python scripts/run_bimg.py
Outputs: results/bimg_synthetic.json, results/models/bimg_seed*.pt,
         results/figures/bimg_examples.png
"""
import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.baselines import n_params  # noqa: E402
from airstroke.bimg import ImgCNN, render, to_tensor  # noqa: E402
from airstroke.metrics import topk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic/pilot10.pkl")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--size", type=int, default=64)
a = ap.parse_args()

D = pickle.load(open(ROOT / a.data, "rb"))
chars, S = D["chars"], D["splits"]
torch.set_num_threads(max(1, torch.get_num_threads()))
res = {"dataset": {"file": a.data, "chars": "".join(chars), "n_classes": len(chars),
                   **{k: {"samples": len(v["xy"]), "writers": int(len(set(v["writer"].tolist())))} for k, v in S.items()},
                   "synthetic_seed": D["args"]["seed"]},
       "env": {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
               "platform": platform.platform(), "cpu_threads": torch.get_num_threads()},
       "date": time.strftime("%Y-%m-%d %H:%M:%S")}

t0 = time.time()
imgs = {k: [render(x, a.size) for x in v["xy"]] for k, v in S.items()}
render_ms = (time.time() - t0) * 1000 / sum(len(v) for v in imgs.values())
X = {k: to_tensor(v) for k, v in imgs.items()}
Y = {k: torch.from_numpy(v["label"]).long() for k, v in S.items()}

# example figure: first test sample of each character
row = [imgs["test"][int(np.where(S["test"]["label"] == c)[0][0])] for c in range(len(chars))]
(ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(ROOT / "results/figures/bimg_examples.png"), 255 - np.concatenate(row, 1))


def logits_of(model, split, bs=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[split][i:i + bs]) for i in range(0, len(X[split]), bs)]).numpy()


runs = []
for seed in [int(s) for s in a.seeds.split(",")]:
    torch.manual_seed(seed); np.random.seed(seed)
    model = ImgCNN(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    g = torch.Generator().manual_seed(seed)
    best = (-1, None, -1)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X["train"]), generator=g)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            loss = F.cross_entropy(model(X["train"][b]), Y["train"][b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        va = topk(logits_of(model, "val"), S["val"]["label"], 1)
        if va > best[0]:
            best = (va, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    train_s = time.time() - t0
    model.load_state_dict(best[1])
    lt = logits_of(model, "test")
    model.eval(); lat = []
    with torch.no_grad():
        for x in S["test"]["xy"][:200]:
            t1 = time.perf_counter(); model(to_tensor([render(x, a.size)])); lat.append((time.perf_counter() - t1) * 1000)
    pred = lt.argmax(1); y = S["test"]["label"]
    cm = np.zeros((len(chars), len(chars)), int)
    for t_, p_ in zip(y, pred): cm[t_, p_] += 1
    run = {"seed": seed, "best_epoch": best[2], "val_top1": best[0],
           "test_top1": topk(lt, y, 1), "test_top5": topk(lt, y, 5),
           "train_seconds_cpu": round(train_s, 1),
           "latency_ms_cpu_median": float(np.median(lat)), "latency_ms_cpu_p95": float(np.percentile(lat, 95)),
           "per_class_top1": {chars[c]: float((pred[y == c] == c).mean()) for c in range(len(chars))},
           "confusion": cm.tolist()}
    torch.save(model.state_dict(), ROOT / f"results/models/bimg_seed{seed}.pt")
    runs.append(run)
    print(f"B-img seed {seed}: val {run['val_top1']:.4f} test top1 {run['test_top1']:.4f} "
          f"top5 {run['test_top5']:.4f} ({train_s:.0f}s, {run['latency_ms_cpu_median']:.2f} ms)")

agg = lambda k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
res["B-img"] = {"model": "2D CNN 3x [Conv3x3-BN-ReLU-MaxPool] (32/64/128) + global avg pool + linear",
                "params": n_params(model),
                "input": f"{a.size}x{a.size} grayscale image of the whole fingertip path (one continuous line, "
                         "no pen state, no timing)",
                "render_ms_per_sample": render_ms, "epochs": a.epochs, "selection": "best val top-1 epoch",
                "test_top1": agg("test_top1"), "test_top5": agg("test_top5"),
                "latency_ms_cpu_median": agg("latency_ms_cpu_median"), "runs": runs}
out = ROOT / "results/bimg_synthetic.json"
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print("wrote", out)

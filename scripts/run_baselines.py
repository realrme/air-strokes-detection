"""Run B-pen and B-char on the synthetic pilot set and write measured numbers.

Usage: uv run python scripts/run_baselines.py
Outputs: results/baseline_synthetic.json, results/models/bchar_seed*.pt, results/models/bpen.json
"""
import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.baselines import CharCNN, fit_pen_rule, n_params, pad_batch, pen_rule  # noqa: E402
from airstroke.features import frame_features  # noqa: E402
from airstroke.metrics import boundary_f1, frame_f1, topk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic/pilot10.pkl")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--pen-fit-n", type=int, default=400)
a = ap.parse_args()

D = pickle.load(open(ROOT / a.data, "rb"))
chars, S = D["chars"], D["splits"]
res = {"dataset": {"file": a.data, "chars": "".join(chars), "n_classes": len(chars),
                   **{k: {"samples": len(v["xy"]), "writers": int(len(set(v["writer"].tolist())))} for k, v in S.items()},
                   "synthetic_seed": D["args"]["seed"]},
       "env": {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
               "platform": platform.platform()},
       "date": time.strftime("%Y-%m-%d %H:%M:%S")}

# ------------------------------------------------------------ B-pen
rng = np.random.default_rng(0)
idx = rng.choice(len(S["train"]["xy"]), a.pen_fit_n, replace=False)
t0 = time.time()
params, fit_f1 = fit_pen_rule([S["train"]["xy"][i] for i in idx], [S["train"]["pen"][i] for i in idx])
res["B-pen"] = {"params": params, "fit_on": f"{a.pen_fit_n} random train samples", "train_fit_boundary_f1": fit_f1,
                "fit_seconds": round(time.time() - t0, 1)}
for split in ("val", "test"):
    preds = [pen_rule(x, **params) for x in S[split]["xy"]]
    bf = boundary_f1(preds, S[split]["pen"], tol=3)
    res["B-pen"][split] = {"boundary_f1_tol3": bf, "frame_f1_pendown": frame_f1(preds, S[split]["pen"])}
(ROOT / "results/models").mkdir(parents=True, exist_ok=True)
json.dump(params, open(ROOT / "results/models/bpen.json", "w"))
print("B-pen", json.dumps(res["B-pen"], indent=1))

# ------------------------------------------------------------ B-char
feats = {k: [frame_features(x) for x in v["xy"]] for k, v in S.items()}
labels = {k: torch.from_numpy(v["label"]).long() for k, v in S.items()}


def logits_of(model, split, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(feats[split]), bs):
            x, m = pad_batch(feats[split][i:i + bs]); out.append(model(x, m))
    return torch.cat(out).numpy()


runs = []
for seed in [int(s) for s in a.seeds.split(",")]:
    torch.manual_seed(seed); np.random.seed(seed)
    model = CharCNN(feats["train"][0].shape[1], len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    g = torch.Generator().manual_seed(seed)
    best = (-1, None, -1)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(feats["train"]), generator=g).tolist()
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            x, m = pad_batch([feats["train"][j] for j in b])
            loss = F.cross_entropy(model(x, m), labels["train"][b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        va = topk(logits_of(model, "val"), S["val"]["label"], 1)
        if va > best[0]:
            best = (va, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    train_s = time.time() - t0
    model.load_state_dict(best[1])
    lt = logits_of(model, "test")
    # single-sample CPU latency on test sequences
    model.eval(); lat = []
    with torch.no_grad():
        for f in feats["test"][:200]:
            x, m = pad_batch([f]); t1 = time.perf_counter(); model(x, m); lat.append((time.perf_counter() - t1) * 1000)
    run = {"seed": seed, "best_epoch": best[2], "val_top1": best[0],
           "test_top1": topk(lt, S["test"]["label"], 1), "test_top5": topk(lt, S["test"]["label"], 5),
           "train_seconds_cpu": round(train_s, 1), "latency_ms_cpu_median": float(np.median(lat)),
           "latency_ms_cpu_p95": float(np.percentile(lat, 95))}
    # per-class test accuracy and confusion
    pred = lt.argmax(1); y = S["test"]["label"]
    run["per_class_top1"] = {chars[c]: float((pred[y == c] == c).mean()) for c in range(len(chars))}
    cm = np.zeros((len(chars), len(chars)), int)
    for t_, p_ in zip(y, pred): cm[t_, p_] += 1
    run["confusion"] = cm.tolist()
    torch.save(model.state_dict(), ROOT / f"results/models/bchar_seed{seed}.pt")
    runs.append(run)
    print(f"B-char seed {seed}: val {run['val_top1']:.4f} test top1 {run['test_top1']:.4f} top5 {run['test_top5']:.4f} ({train_s:.0f}s)")

agg = lambda k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
res["B-char"] = {"model": "1D-CNN 4x Conv1d(k=5) + masked mean pool + linear", "params": n_params(model),
                 "input": "per-frame x,y,dx,dy,speed,cos,sin (no pen state)",
                 "epochs": a.epochs, "selection": "best val top-1 epoch",
                 "test_top1": agg("test_top1"), "test_top5": agg("test_top5"),
                 "latency_ms_cpu_median": agg("latency_ms_cpu_median"), "runs": runs}
out = ROOT / "results/baseline_synthetic.json"
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print("wrote", out)

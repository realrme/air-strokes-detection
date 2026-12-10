"""Evaluation metrics."""
from __future__ import annotations

import numpy as np


def boundaries(pen: np.ndarray) -> np.ndarray:
    """Frame indices where the pen state changes (both up->down and down->up)."""
    pen = np.asarray(pen).astype(int)
    return np.flatnonzero(np.diff(pen) != 0) + 1


def match_boundaries(pred: np.ndarray, gt: np.ndarray, tol: int = 3) -> tuple[int, int, int]:
    """One-to-one greedy matching by distance within +-tol frames. Returns (tp, fp, fn)."""
    pairs = sorted(
        (abs(int(p) - int(g)), i, j)
        for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(int(p) - int(g)) <= tol
    )
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def boundary_f1(preds: list, gts: list, tol: int = 3) -> dict:
    TP = FP = FN = 0
    for p, g in zip(preds, gts):
        tp, fp, fn = match_boundaries(boundaries(p), boundaries(g), tol)
        TP += tp; FP += fp; FN += fn
    prec = TP / max(TP + FP, 1)
    rec = TP / max(TP + FN, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": TP, "fp": FP, "fn": FN}


def frame_f1(preds: list, gts: list) -> float:
    """F1 of the pen-down class over all frames."""
    p = np.concatenate(preds).astype(bool); g = np.concatenate(gts).astype(bool)
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def topk(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == labels[:, None]).any(1).mean())

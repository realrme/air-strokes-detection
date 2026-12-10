"""Turn Make Me a Hanzi stroke medians into synthetic air-writing trajectories.

Each sample is a fingertip path sampled at a fixed frame rate (30 FPS) with a
per-frame pen state label (1 = pen-down / writing a stroke, 0 = pen-up /
moving between strokes) and a stroke index (-1 during pen-up).

Every number below that describes how people write in the air (speeds,
pen-up/pen-down speed ratio, pauses, jitter, drift) is an ASSUMPTION chosen by
hand for the first baseline. They are not yet measured from real MediaPipe
recordings; replace them once pilot recordings exist (see README).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .hanzi import medians


@dataclass
class WriterStyle:
    """Parameters shared by all samples of one synthetic 'writer'."""
    scale: float          # character size relative to the 1x1 box
    rotation: float       # radians
    shear: float
    aspect: float         # x stretch
    v_down: float         # pen-down speed, box units per frame
    up_ratio: float       # pen-up speed / pen-down speed
    pause_prob: float     # chance of a short stop at the end of a stroke
    jitter: float         # std of per-frame tremor, box units
    drift: float          # std of the slow random-walk drift step
    shape_noise: float    # std of per-point deformation of the medians
    lig_curve: float      # how far pen-up paths bow sideways

    @staticmethod
    def sample(rng: np.random.Generator) -> "WriterStyle":
        return WriterStyle(
            scale=rng.uniform(0.8, 1.2),
            rotation=rng.normal(0.0, np.deg2rad(6)),
            shear=rng.normal(0.0, 0.10),
            aspect=rng.uniform(0.85, 1.15),
            v_down=rng.uniform(0.020, 0.045),
            up_ratio=rng.uniform(1.0, 2.5),
            pause_prob=rng.uniform(0.0, 0.6),
            jitter=rng.uniform(0.002, 0.008),
            drift=rng.uniform(0.0005, 0.0020),
            shape_noise=rng.uniform(0.005, 0.015),
            lig_curve=rng.uniform(0.0, 0.25),
        )


def _resample_polyline(p: np.ndarray, n: int, profile: str = "minjerk") -> np.ndarray:
    """Sample n points along polyline p with a bell-shaped speed profile."""
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-9 or n < 2:
        return np.repeat(p[:1], max(n, 1), axis=0)
    t = np.linspace(0.0, 1.0, n)
    if profile == "minjerk":
        s = 10 * t**3 - 15 * t**4 + 6 * t**5
    else:
        s = t
    d = s * total
    x = np.interp(d, cum, p[:, 0])
    y = np.interp(d, cum, p[:, 1])
    return np.stack([x, y], axis=1)


def _arc_len(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _ligature(a: np.ndarray, b: np.ndarray, curve: float, rng) -> np.ndarray:
    """Quadratic Bezier control polygon from a to b, bowed sideways."""
    mid = (a + b) / 2
    d = b - a
    normal = np.array([-d[1], d[0]])
    c = mid + normal * curve * rng.uniform(-1, 1)
    t = np.linspace(0, 1, 12)[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t**2 * b


def generate(char: str, style: WriterStyle, rng: np.random.Generator) -> dict:
    strokes = medians(char)
    # per-sample variation on top of the writer style
    v = style.v_down * rng.uniform(0.85, 1.15)
    pts, pen, sid = [], [], []

    def add(seg, p, k):
        pts.append(seg)
        pen.append(np.full(len(seg), p, dtype=np.int8))
        sid.append(np.full(len(seg), k, dtype=np.int16))

    deformed = []
    for s in strokes:
        s = s + rng.normal(0, style.shape_noise, s.shape)
        deformed.append(s)

    # lead-in: hand moves into the first stroke start
    start = deformed[0][0] + rng.normal(0, 0.15, 2)
    lead = _ligature(start, deformed[0][0], style.lig_curve, rng)
    n = max(3, int(round(_arc_len(lead) / (v * style.up_ratio))))
    add(_resample_polyline(lead, n)[:-1], 0, -1)

    for k, s in enumerate(deformed):
        n = max(3, int(round(_arc_len(s) / v)))
        seg = _resample_polyline(s, n)
        if rng.random() < style.pause_prob:
            seg = np.concatenate([seg, np.repeat(seg[-1:], rng.integers(1, 5), axis=0)])
        add(seg, 1, k)
        if k + 1 < len(deformed):
            lig = _ligature(s[-1], deformed[k + 1][0], style.lig_curve, rng)
            n = max(3, int(round(_arc_len(lig) / (v * style.up_ratio))))
            add(_resample_polyline(lig, n)[1:-1], 0, -1)

    # lead-out: hand leaves after the last stroke
    end = deformed[-1][-1]
    out = _ligature(end, end + rng.normal(0, 0.15, 2), style.lig_curve, rng)
    n = max(3, int(round(_arc_len(out) / (v * style.up_ratio))))
    add(_resample_polyline(out, n)[1:], 0, -1)

    xy = np.concatenate(pts)
    pen_arr = np.concatenate(pen)
    sid_arr = np.concatenate(sid)

    # global affine (writer style + small per-sample change)
    rot = style.rotation + rng.normal(0, np.deg2rad(2))
    c, si = np.cos(rot), np.sin(rot)
    A = np.array([[c, -si], [si, c]]) @ np.array([[style.aspect, style.shear], [0, 1.0]])
    A *= style.scale * rng.uniform(0.95, 1.05)
    xy = (xy - 0.5) @ A.T + 0.5

    # hand tremor + slow drift (MediaPipe-like noise, assumed)
    T = len(xy)
    drift = np.cumsum(rng.normal(0, style.drift, (T, 2)), axis=0)
    xy = xy + drift + rng.normal(0, style.jitter, (T, 2))

    return {"xy": xy.astype(np.float32), "pen": pen_arr, "stroke": sid_arr,
            "n_strokes": len(strokes)}


def build_split(chars: list[str], writer_ids: range, reps: int, seed: int) -> dict:
    """Generate samples for a set of writer ids. Writers never overlap between splits."""
    X, P, S, Y, W = [], [], [], [], []
    for w in writer_ids:
        wrng = np.random.default_rng([seed, w])
        style = WriterStyle.sample(wrng)
        for ci, ch in enumerate(chars):
            for r in range(reps):
                rng = np.random.default_rng([seed, w, ci, r])
                g = generate(ch, style, rng)
                X.append(g["xy"]); P.append(g["pen"]); S.append(g["stroke"])
                Y.append(ci); W.append(w)
    return {"xy": X, "pen": P, "stroke": S, "label": np.array(Y), "writer": np.array(W)}


def style_dict(style: WriterStyle) -> dict:
    return asdict(style)

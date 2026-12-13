# AirStroke (KU CS Project 01418499, ภาคปลาย 2569)

Stroke-aware mid-air recognition of Traditional Chinese characters from a
MacBook Air M1 webcam. Hybrid project: a learner app (SAD part) and pen-state
/ character models (research part).

This repository is separate from the TKU internship code. No code from the
TKU project is copied here.

## Layout

```
configs/                 character lists (configs/chars_pilot10.txt = 10-character pilot)
data/raw/makemeahanzi/   Make Me a Hanzi (downloaded, not committed)
data/synthetic/          generated synthetic trajectories (not committed, regenerate)
data/recordings/<writer>/ own webcam recordings, landmarks only (not committed)
models/                  MediaPipe hand_landmarker.task (downloaded)
src/airstroke/           library code
  hanzi.py               load stroke medians
  synth.py               medians -> synthetic air-writing trajectory with pen labels
  features.py            per-frame features
  baselines.py           B-pen (speed rule) and B-char (1D-CNN)
  metrics.py             boundary F1 (+-3 frames), frame F1, top-k
scripts/
  download_data.sh       fetch Make Me a Hanzi + MediaPipe model
  make_synthetic.py      build writer-disjoint train/val/test
  plot_synthetic.py      figure of synthetic samples
  run_baselines.py       fit/train baselines, write results/baseline_synthetic.json
  run_bimg.py            train/eval B-img (trajectory image + 2D CNN), write results/bimg_synthetic.json
  bench_pipeline.py      live camera FPS / latency, write results/system_latency.json
  capture.py             record own air-writing with the camera (clutch pen labels)
  eval_real.py           evaluate baselines on recordings -> results/baseline_real.json
  count_traditional.py   count Make Me a Hanzi chars usable as Traditional (OpenCC)
results/                 measured numbers (JSON) and figures
```

## Setup

```bash
uv sync                      # Python 3.12, versions pinned in uv.lock / requirements.txt
./scripts/download_data.sh
```

## Reproduce the Meeting 1 baseline (small dataset)

```bash
uv run python scripts/make_synthetic.py      # 10 chars, 40/10/20 writers x 5 reps, seed 2569
uv run python scripts/run_baselines.py       # B-pen + B-char, seeds 0,1,2
uv run python scripts/run_bimg.py            # B-img, seeds 0,1,2
uv run python scripts/bench_pipeline.py      # 30 s live camera: move your index finger as if writing
```

## Record real samples (needs camera permission for the terminal app)

```bash
uv run python scripts/capture.py --writer W01 --level novice --reps 3
uv run python scripts/eval_real.py
```

Write each character with the index finger. While drawing a stroke, hold the
trackpad button down inside the preview window with the other hand, and
release it while moving between strokes; this gives per-frame pen-state
labels. A panel at the top right animates the target character stroke by
stroke (numbered, from Make Me a Hanzi), so a writer who cannot write Chinese
can copy it; `--level` records the writer's skill. SPACE starts/stops a sample, `r` redoes it, `q` quits. Only hand
landmarks are saved, never video.

## Baselines

- **B-pen**: speed-threshold rule with hysteresis. Speed is normalized by the
  sequence median; thresholds (`hi`, `lo`, smoothing window) are grid-searched
  on 400 training samples to maximize boundary F1 (+-3 frames).
- **B-char**: 1D-CNN (4 conv layers, masked mean pooling) on per-frame
  features, character label only, no stroke or pen supervision.
- **B-img**: the whole fingertip path rendered as one 64x64 line image,
  classified by a small 2D CNN (offline-handwriting style; no pen state,
  stroke order or timing).

## Data and assumptions

- Synthetic trajectories come from Make Me a Hanzi stroke medians
  (graphics.txt, Arphic Public License; dictionary.txt, LGPL; see
  `data/raw/makemeahanzi/COPYING`).
- Writer style parameters in `src/airstroke/synth.py` (speeds, pen-up/pen-down
  speed ratio 1.0 to 2.5, pauses, jitter, drift) are hand-set assumptions, not
  measurements. Pen-state results on synthetic data therefore depend on these
  assumptions and must be checked on real recordings.
- Splits are writer-disjoint: synthetic writers 0-39 train, 40-49 val, 50-69 test.

# Baseline results, small dataset (Meeting 1, measured 2026-12-11)

Source: `results/baseline_synthetic.json` (produced by `scripts/run_baselines.py`).
Machine: MacBook Air M1 (8 GB), Python 3.12.4, PyTorch 2.15.0, CPU only.

## Dataset
- 10 characters: 人 大 中 天 未 末 東 門 國 學 (Make Me a Hanzi stroke medians)
- Synthetic air-writing trajectories at 30 FPS, writer-disjoint splits, seed 2569
  - train 2,000 samples (40 synthetic writers x 10 chars x 5 reps)
  - val 500 (10 writers), test 1,000 (20 writers)
- Real webcam recordings: none yet (0 samples)
- Make Me a Hanzi: 9,574 entries; 7,154 usable in Traditional text and 2,122 Traditional-only
  (approximation from OpenCC mappings, `results/makemeahanzi_traditional_count.json`)

## B-pen (speed rule with hysteresis), synthetic test set
| metric | value |
|---|---|
| boundary F1 (+-3 frames) | 0.710 (P 0.777, R 0.653) |
| frame F1 (pen-down) | 0.893 |
| val boundary F1 | 0.656 |
Thresholds hi=2.1, lo=0.9 (x median speed), no smoothing, fit on 400 train samples.

## B-char (1D-CNN, 148,042 params, no pen/stroke supervision), synthetic test set, seeds 0/1/2
| metric | value |
|---|---|
| top-1 | 99.83% +- 0.05 |
| top-5 | 100% |
| inference latency, 1 sample, CPU | 0.52 ms median |
| training time per seed (40 epochs, CPU) | 741-806 s |

## How to read these numbers
- B-char is near 100% because train and test come from the same synthetic generator
  and only 10 classes; it does NOT show real-world accuracy. The meaningful test is on
  real recordings (`scripts/eval_real.py`), not yet done.
- B-pen depends on the assumed pen-up/pen-down speed ratio (1.0 to 2.5) in the generator;
  it must be re-measured on real recordings with clutch labels.
- FPS and end-to-end latency with the camera are not measured yet (needs recording session).

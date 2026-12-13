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

## B-img (trajectory image + 2D CNN, 94,410 params), synthetic test set, seeds 0/1/2
Measured 2026-12-14 on the MacBook Air M1 (Python 3.12.4, PyTorch 2.15.0, CPU only), same machine as B-char.
(An earlier cloud Linux run gave top-1 99.40% +- 0.08; it is replaced by this run.)
Source: `results/bimg_synthetic.json` (produced by `scripts/run_bimg.py`).
| metric | value |
|---|---|
| top-1 | 99.53% +- 0.12 (seeds 99.5 / 99.4 / 99.7%) |
| top-5 | 100% |
| inference latency, 1 sample incl. rendering, CPU | 1.19 ms median (+- 0.13 over seeds) |
| training time per seed (30 epochs, CPU) | 154-165 s |
Input: 64x64 image of the whole fingertip path drawn as one continuous line
(no pen state, stroke order or timing). Same data and splits as B-char.
Errors are almost only 未 <-> 末 (per-class top-1 95-99%), the pair that differs only in the
relative length of the two horizontal strokes; B-char (which sees the time order) separates them better.
Example images: `results/figures/bimg_examples.png`.

## System speed (FPS / latency), live camera
Measured 2026-12-14 01:04 on the MacBook Air M1, built-in camera 1280x720 (requested 30 FPS),
preview window on, 30 s after 2 s warm-up, 613 frames, hand detected in 65% of frames.
Source: `results/system_latency.json` (produced by `scripts/bench_pipeline.py --seconds 30`).
| metric | median | p95 |
|---|---|---|
| camera FPS | 29.6 | |
| pipeline FPS (camera -> hand landmarks -> overlay) | 20.4 | |
| per-frame latency (frame read -> landmarks ready) | 31.2 ms | 49.1 ms |
| MediaPipe hand landmarks | 14.7 ms | 31.1 ms |
| recognition, B-pen + B-char + B-img together (n = 6 characters) | 9.8 ms | 83.3 ms |
| last frame of a character -> label shown | 43.5 ms | 151.2 ms |
Notes: the recognizers run once per finished character, not per frame, so FPS is the same for
all baselines and is limited by per-frame processing (MediaPipe + drawing). Recognition is timed
for all three together; per-baseline single-sample times are in the B-char / B-img tables (both
on the M1). The recognition p95 rests on 6 characters and likely includes the first-call warm-up;
a longer run (`--seconds 60`) and `--no-preview` would give steadier, display-free numbers.

## How to read these numbers
- B-char and B-img are near 100% because train and test come from the same synthetic generator
  and only 10 classes; it does NOT show real-world accuracy. The meaningful test is on
  real recordings (`scripts/eval_real.py`), not yet done.
- B-pen depends on the assumed pen-up/pen-down speed ratio (1.0 to 2.5) in the generator;
  it must be re-measured on real recordings with clutch labels.
- FPS and latency were measured with one person writing for 30 s; they describe this laptop only.

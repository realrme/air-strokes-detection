"""Measure live pipeline speed: camera -> MediaPipe hand landmarks -> B-pen / B-char / B-img.

Hold one hand in front of the camera and move the index finger as if writing
for the whole run (default 30 s). Every --char-every seconds the script treats
the last trajectory as one finished character and runs the recognizers on it,
which gives the "end of character -> result" latency.

Usage: uv run python scripts/bench_pipeline.py [--seconds 30] [--no-preview]
Writes results/system_latency.json. Needs camera permission for the terminal app.

Reported numbers (all wall clock on this machine):
  camera_fps            frames delivered by the camera per second
  pipeline_fps          frames fully processed (landmarks + overlay) per second
  frame_latency_ms      cap.read() returned -> landmarks ready and overlay drawn
                        (does not include camera exposure / USB / display delay)
  mediapipe_ms          HandLandmarker.detect_for_video only
  recognize_ms          B-pen + B-char + B-img on one finished trajectory
  char_end_to_result_ms one frame interval + recognize_ms (time from the last
                        frame of a character until its label can be shown)
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airstroke.baselines import CharCNN, pad_batch, pen_rule  # noqa: E402
from airstroke.bimg import ImgCNN, render, to_tensor  # noqa: E402
from airstroke.features import frame_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--video", help="read frames from a video file instead of the camera (code check only)")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--char-every", type=float, default=4.0)
ap.add_argument("--warmup", type=float, default=2.0, help="seconds ignored at the start")
ap.add_argument("--no-preview", action="store_true")
ap.add_argument("--chars", default="configs/chars_pilot10.txt")
ap.add_argument("--out", default="results/system_latency.json")
a = ap.parse_args()

chars = [c.strip() for c in open(ROOT / a.chars, encoding="utf-8") if c.strip()]
bpen = json.load(open(ROOT / "results/models/bpen.json"))
bchar = CharCNN(7, len(chars)); bchar.load_state_dict(torch.load(ROOT / "results/models/bchar_seed0.pt")); bchar.eval()
bimg = ImgCNN(len(chars)); bimg.load_state_dict(torch.load(ROOT / "results/models/bimg_seed0.pt")); bimg.eval()

cap = cv2.VideoCapture(a.video if a.video else a.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
cap.set(cv2.CAP_PROP_FPS, a.fps)
if not cap.isOpened():
    sys.exit("Cannot open camera. On macOS allow camera access for your terminal app "
             "(System Settings > Privacy & Security > Camera) and run again.")
landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
    running_mode=vision.RunningMode.VIDEO, num_hands=1))


def recognize(xy):
    t0 = time.perf_counter()
    pen_rule(xy, **bpen)
    with torch.no_grad():
        x, m = pad_batch([frame_features(xy)]); bchar(x, m)
        bimg(to_tensor([render(xy)]))
    return (time.perf_counter() - t0) * 1000


rec = {"t_read": [], "frame_ms": [], "mp_ms": [], "hand": []}
recog_ms, traj = [], []
t_start = time.perf_counter(); last_ts = -1; next_char = a.warmup + a.char_every
fw = fh = None
while True:
    ok, frame = cap.read()
    t_read = time.perf_counter()
    if not ok:
        if a.video:
            break
        sys.exit("camera read failed")
    el = t_read - t_start
    if el > a.seconds + a.warmup:
        break
    frame = cv2.flip(frame, 1); fh, fw = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ts = max(int(el * 1000), last_ts + 1); last_ts = ts
    t0 = time.perf_counter()
    r = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
    mp_ms = (time.perf_counter() - t0) * 1000
    hand = bool(r.hand_landmarks)
    if hand:
        tip = r.hand_landmarks[0][8]
        traj.append((tip.x * fw / fh, tip.y))
        cv2.circle(frame, (int(tip.x * fw), int(tip.y * fh)), 8, (0, 0, 255), -1)
    if not a.no_preview:
        cv2.putText(frame, f"bench {el:.0f}/{a.seconds + a.warmup:.0f}s  mp={mp_ms:.0f}ms", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("AirStroke bench", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    frame_ms = (time.perf_counter() - t_read) * 1000
    if el >= a.warmup:
        rec["t_read"].append(t_read); rec["frame_ms"].append(frame_ms); rec["mp_ms"].append(mp_ms); rec["hand"].append(hand)
    if el >= next_char:
        if len(traj) >= 10:
            recog_ms.append(recognize(np.array(traj[-150:], np.float32)))
        traj = []; next_char += a.char_every
cap.release()
cv2.destroyAllWindows()

t = np.array(rec["t_read"])
if len(t) < 10:
    sys.exit("too few frames measured")
dt = np.diff(t) * 1000
med = lambda v: float(np.median(v)) if len(v) else None
p95 = lambda v: float(np.percentile(v, 95)) if len(v) else None
res = {
    "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    "env": {"python": platform.python_version(), "torch": torch.__version__, "mediapipe": mp.__version__,
            "opencv": cv2.__version__, "machine": platform.machine(), "platform": platform.platform(),
            "processor": platform.processor()},
    "camera": {"index": a.camera, "requested": [a.width, a.height, a.fps], "actual_wh": [fw, fh],
               "reported_fps": cap.get(cv2.CAP_PROP_FPS)},
    "seconds_measured": float(t[-1] - t[0]), "frames": int(len(t)), "preview": not a.no_preview,
    "hand_detected_ratio": float(np.mean(rec["hand"])),
    "camera_fps": float(1000 / np.median(dt)),
    "pipeline_fps": float((len(t) - 1) / (t[-1] - t[0])),
    "frame_latency_ms": {"median": med(rec["frame_ms"]), "p95": p95(rec["frame_ms"])},
    "mediapipe_ms": {"median": med(rec["mp_ms"]), "p95": p95(rec["mp_ms"])},
    "recognize_ms": {"n": len(recog_ms), "median": med(recog_ms), "p95": p95(recog_ms)},
}
if recog_ms:
    res["char_end_to_result_ms"] = {"median": float(np.median(dt) + np.median(recog_ms)),
                                    "p95": float(np.percentile(dt, 95) + np.percentile(recog_ms, 95))}
out = ROOT / a.out
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
print("wrote", out)

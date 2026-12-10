"""Record air-writing samples from the laptop camera with MediaPipe Hand Landmarker.

Pen-state ground truth ("clutch" labelling): while you draw a stroke with the
index finger of your writing hand, hold the trackpad / mouse button down inside
the preview window with the other hand; release it when you move between
strokes. The button state is stored per frame as the pen label.

Keys (preview window focused):
  SPACE  start / stop recording the current sample (stop = save)
  r      discard the current sample and redo it
  q      quit

Usage:
  uv run python scripts/capture.py --writer W01 --chars configs/chars_pilot10.txt --reps 3
Saves one .npz per sample in data/recordings/<writer>/ and a session log JSON.
Only landmarks are stored, never video frames.
"""
import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--writer", required=True)
ap.add_argument("--chars", default="configs/chars_pilot10.txt")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

chars = [c.strip() for c in open(ROOT / a.chars, encoding="utf-8") if c.strip()]
pinyin = {}
for line in open(ROOT / "data/raw/makemeahanzi/dictionary.txt", encoding="utf-8"):
    r = json.loads(line)
    if r["character"] in chars:
        py = (r.get("pinyin") or ["?"])[0]
        pinyin[r["character"]] = "".join(c for c in unicodedata.normalize("NFD", py) if not unicodedata.combining(c))

out_dir = ROOT / "data/recordings" / a.writer
out_dir.mkdir(parents=True, exist_ok=True)
queue = [(c, r) for r in range(a.reps) for c in chars]
queue = [(c, r) for c, r in queue if not (out_dir / f"{chars.index(c):02d}_{r}.npz").exists()]
if not queue:
    sys.exit("All samples for this writer already exist.")

cap = cv2.VideoCapture(a.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
cap.set(cv2.CAP_PROP_FPS, a.fps)
if not cap.isOpened():
    sys.exit("Cannot open camera. On macOS allow camera access for your terminal app "
             "(System Settings > Privacy & Security > Camera) and run again.")

opts = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
    running_mode=vision.RunningMode.VIDEO, num_hands=1)
landmarker = vision.HandLandmarker.create_from_options(opts)

state = {"button": False}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["button"] = True
    elif event == cv2.EVENT_LBUTTONUP:
        state["button"] = False


WIN = "AirStroke capture"
cv2.namedWindow(WIN)
cv2.setMouseCallback(WIN, on_mouse)

session = {"writer": a.writer, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": []}
t_start = time.perf_counter()
recording, buf, trail = False, None, []
qi = 0
last_ts = -1
while qi < len(queue):
    ok, frame = cap.read()
    t_cap = time.perf_counter()
    if not ok:
        print("camera read failed"); break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ts = int((t_cap - t_start) * 1000)
    ts = max(ts, last_ts + 1); last_ts = ts
    t0 = time.perf_counter()
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
    mp_ms = (time.perf_counter() - t0) * 1000
    lm = np.full((21, 3), np.nan, np.float32)
    if result.hand_landmarks:
        lm = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], np.float32)
        tip = (int(lm[8, 0] * w), int(lm[8, 1] * h))
        cv2.circle(frame, tip, 8, (0, 0, 255) if state["button"] else (0, 200, 0), -1)
    if recording:
        buf["t_ms"].append(ts); buf["lm"].append(lm); buf["pen"].append(int(state["button"]))
        buf["mp_ms"].append(mp_ms)
        if not np.isnan(lm[8, 0]):
            trail.append(((int(lm[8, 0] * w), int(lm[8, 1] * h)), state["button"]))
    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1][0], trail[i][0], (0, 0, 255) if trail[i][1] else (200, 200, 200), 3)

    ch, rep = queue[qi]
    msg = f"[{qi + 1}/{len(queue)}] char #{chars.index(ch)} '{pinyin.get(ch, '?')}' rep {rep + 1}  " \
          f"{'REC' if recording else 'SPACE=start'}  pen={'DOWN' if state['button'] else 'up'}  mp={mp_ms:.0f}ms"
    cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if recording else (255, 255, 255), 2)
    cv2.imshow(WIN, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        if not recording:
            print(f"write: {ch} ({pinyin.get(ch, '?')}) rep {rep + 1}")
            recording, trail = True, []
            buf = {"t_ms": [], "lm": [], "pen": [], "mp_ms": []}
        else:
            recording = False
            n = len(buf["t_ms"])
            dur = (buf["t_ms"][-1] - buf["t_ms"][0]) / 1000 if n > 1 else 0
            path = out_dir / f"{chars.index(ch):02d}_{rep}.npz"
            np.savez_compressed(path, char=ch, writer=a.writer, rep=rep, frame_w=w, frame_h=h,
                                t_ms=np.array(buf["t_ms"]), landmarks=np.stack(buf["lm"]),
                                pen=np.array(buf["pen"], np.int8), mp_ms=np.array(buf["mp_ms"], np.float32))
            info = {"file": path.name, "char": ch, "rep": rep, "frames": n,
                    "fps": round((n - 1) / dur, 2) if dur > 0 else None,
                    "hand_detected_ratio": float(np.mean([not np.isnan(l[8, 0]) for l in buf["lm"]])),
                    "pen_down_frames": int(np.sum(buf["pen"])),
                    "mediapipe_ms_median": float(np.median(buf["mp_ms"]))}
            session["samples"].append(info)
            print("saved", info)
            if info["pen_down_frames"] == 0:
                print("WARNING: no pen-down frames; hold the trackpad button while drawing strokes")
            qi += 1; trail = []
    if key == ord("r") and recording:
        recording, trail = False, []
        print("discarded, redo")

cap.release()
cv2.destroyAllWindows()
session["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
log = out_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.json"
json.dump(session, open(log, "w"), ensure_ascii=False, indent=1)
print("session log:", log)

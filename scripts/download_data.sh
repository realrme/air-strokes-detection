#!/usr/bin/env bash
# Download Make Me a Hanzi (graphics.txt, dictionary.txt, licences) and the MediaPipe hand model.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/makemeahanzi models
for f in graphics.txt dictionary.txt COPYING README.md; do
  curl -sSfL -o "data/raw/makemeahanzi/$f" "https://raw.githubusercontent.com/skishore/makemeahanzi/master/$f"
done
curl -sSfL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
echo done

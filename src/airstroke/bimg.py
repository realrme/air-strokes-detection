"""B-img: render the whole fingertip trajectory as an image and classify it with a 2D CNN.

This is the "offline handwriting" style baseline: the trajectory is drawn as one
continuous line (pen-up movements included, because a mid-air writer never lifts
a pen), so the model sees no pen state, stroke order or timing.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from .features import normalize


def render(xy: np.ndarray, size: int = 64, thickness: int = 2, margin: int = 4) -> np.ndarray:
    """(T,2) trajectory -> (size,size) uint8 image, aspect kept, centred."""
    p = normalize(xy)  # longer side spans [-0.5, 0.5]
    s = size - 2 * margin - 1
    pts = np.round((p + 0.5) * s + margin).astype(np.int32)
    img = np.zeros((size, size), np.uint8)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 255, thickness, lineType=cv2.LINE_AA)
    return img


class ImgCNN(nn.Module):
    def __init__(self, n_classes: int, width: int = 32):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

        self.net = nn.Sequential(*block(1, width), *block(width, width * 2), *block(width * 2, width * 4),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(width * 4, n_classes)

    def forward(self, x):  # x (B,1,H,W) float in [0,1]
        return self.head(self.net(x))


def to_tensor(imgs: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(imgs)[:, None].astype(np.float32) / 255.0)

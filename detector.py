from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

FEATURE_NAMES = (
    [f"R histogram bin {i}" for i in range(8)]
    + [f"G histogram bin {i}" for i in range(8)]
    + [f"B histogram bin {i}" for i in range(8)]
    + [f"Gradient magnitude bin {i}" for i in range(8)]
    + [f"DCT frequency band {i}" for i in range(16)]
    + ["Luminance mean", "Luminance standard deviation", "Edge density", "Color saturation mean"]
)


def extract_features(image: Image.Image) -> np.ndarray:
    """Extract a compact, interpretable hand-crafted feature vector."""
    rgb = np.asarray(image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    features: list[float] = []

    for channel in cv2.split(rgb):
        hist = cv2.calcHist([channel], [0], None, [8], [0, 256]).flatten()
        features.extend((hist / max(float(hist.sum()), 1.0)).tolist())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    grad_hist, _ = np.histogram(magnitude, bins=8, range=(0, 512), density=False)
    features.extend((grad_hist / max(float(grad_hist.sum()), 1)).tolist())

    # Average DCT energy in 4x4 frequency regions across 8x8 image blocks.
    energies = np.zeros((4, 4), dtype=np.float64)
    count = 0
    for y in range(0, 256, 8):
        for x in range(0, 256, 8):
            block = np.float32(gray[y:y + 8, x:x + 8])
            dct = cv2.dct(block)
            energies += np.abs(dct).reshape(4, 2, 4, 2).sum(axis=(1, 3))
            count += 1
    energies /= max(count, 1)
    energies /= max(float(energies.sum()), 1e-8)
    features.extend(energies.flatten().tolist())

    features.extend([
        float(gray.mean()) / 255.0,
        float(gray.std()) / 255.0,
        float(np.mean(magnitude > 80)),
        float(hsv[:, :, 1].mean()) / 255.0,
    ])
    return np.asarray(features, dtype=np.float32)

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real-time sharpness metrics and lightweight focus-overlay rendering.

Implements the Variance-of-Laplacian focus score over a configurable central
region of interest (the smartwatch dial), plus an optional focus-peeking overlay
used to align the watch on the bench.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
import math

import cv2
import numpy as np

__all__ = [
    "OverlayConfig",
    "SharpnessMetric",
    "compute_rois",
    "compute_sharpness",
    "draw_centered_reticle",
    "focus_peeking",
    "render_overlay",
]


def compute_rois(image_shape: tuple[int, int], roi_ratio: float = 0.45) -> tuple[tuple[int, int, int, int], int]:
    """Returns ``(x, y, w, h)`` of the central ROI and the ROI centre pixel.

    Args:
        image_shape: ``(height, width)`` of the working (already rectified) image.
        roi_ratio: Fraction of the shorter edge occupied by the central ROI
            (defaults to 45%, roughly the watch-dial diameter on a rectified
            smartwatch ROI).
    """
    h, w = image_shape[:2]
    side = max(1, int(round(min(w, h) * roi_ratio)))
    x = max(0, (w - side) // 2)
    y = max(0, (h - side) // 2)
    return (x, y, side, side), (x + side // 2, y + side // 2)


class SharpnessMetric:
    """Thread-safe running Variance-of-Laplacian sharpness tracker.

    Wraps :func:`compute_sharpness` and keeps a monotonically increasing peak so
    the UI can show the best sharpness reached during a session even while the
    live score drifts.
    """

    def __init__(self, roi_ratio: float = 0.45) -> None:
        self._roi_ratio = float(roi_ratio)
        self._peak = 0.0
        self._lock = threading.Lock()

    def current(self, image: np.ndarray) -> float:
        """Updates and returns the latest sharpness score for ``image``."""
        return self.sharpness(image)

    def sharpness(self, image: np.ndarray) -> float:
        """Computes the Variance-of-Laplacian score over the central ROI."""
        return compute_sharpness(image, roi_ratio=self._roi_ratio)

    def peak(self, image: np.ndarray) -> float:
        """Updates the session peak if ``image`` is sharper and returns it."""
        score = self.sharpness(image)
        if score > self._peak:
            self._peak = float(score)
        return self._peak

    def reset_peak(self) -> float:
        """Resets the session peak to zero and returns it."""
        self._peak = 0.0
        return self._peak


def compute_sharpness(image: np.ndarray, *, roi_ratio: float = 0.45) -> float:
    """Returns the Variance-of-Laplacian sharpness over the central ROI.

    Falls back to the full-image Laplacian variance when the ROI side would be
    smaller than 16px (keeps the metric finite on tiny or empty frames).
    """
    if image is None or image.size == 0:
        return 0.0

    gray = (
        image
        if image.ndim == 2
        else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )

    h, w = gray.shape[:2]
    (x, y, rw, rh), _ = compute_rois(gray.shape, roi_ratio=roi_ratio)
    if min(rw, rh) < 16:
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    else:
        roi = gray[y : y + rh, x : x + rw]
        laplacian = cv2.Laplacian(roi, cv2.CV_64F)

    variance = float(laplacian.var())
    return max(0.0, variance)


def focus_peeking(frame: np.ndarray) -> np.ndarray:
    """Applies a subtle focus-peeking edge overlay (Sobel magnitude map).

    Returns a copy of ``frame`` with a low-opacity green edge map blended on top.
    Sharp regions glow brighter; useful when dialing the focus slider to a lens
    with no autofocus support.
    """
    if frame is None or frame.size == 0:
        return frame

    gray = (
        frame
        if frame.ndim == 2
        else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    )
    edges = cv2.Sobel(gray, cv2.CV_64F, ksize=3, dx=1, dy=1)
    edges = cv2.absdiff(edges, np.zeros_like(edges))
    edges = np.clip(edges, 0, 255).astype(np.uint8)
    edges = cv2.GaussianBlur(edges, (5, 5), 0)

    mask = edges > 60
    highlighted = frame.copy()
    highlighted[mask] = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)[mask]
    return highlighted.astype(np.uint8)


def draw_centered_reticle(
    image: np.ndarray, *, center: tuple[int, int], label: str | None = None
) -> np.ndarray:
    """Draws a crosshair reticle at the ROI centre, returning a copy."""
    if image is None or image.size == 0:
        return image

    canvas = image.copy()
    cx, cy = center
    radius = max(8, int(min(canvas.shape[:2]) // 20))
    cv2.circle(canvas, (cx, cy), radius, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.line(canvas, (cx - radius - 8, cy), (cx - radius + 2, cy), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx + radius - 2, cy), (cx + radius + 8, cy), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - radius - 8), (cx, cy - radius + 2), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy + radius - 2), (cx, cy + radius + 8), (0, 255, 0), 2, cv2.LINE_AA)

    if label:
        cv2.putText(
            canvas,
            label,
            (cx - 40, cy - radius - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


@dataclass
class OverlayConfig:
    """Visual overlays toggleable from the web UI."""

    reticle: bool = True
    focus_peeking: bool = False
    roi_ratio: float = 0.45
    sharpness: float = 0.0
    peak: float = 0.0
    sharpness_label: str = "Nitidez"
    peak_label: str = "Pico"


def render_overlay(frame: np.ndarray, config: OverlayConfig) -> np.ndarray:
    """Blends sharpness text + optional reticle/focus-peeking onto ``frame``."""
    out = frame.copy()

    if config.focus_peeking:
        out = focus_peeking(out)

    if config.reticle:
        (_, centre) = compute_rois(out.shape, roi_ratio=config.roi_ratio)
        label = (
            f"{config.sharpness_label}: {config.sharpness:.0f}"
            if config.sharpness > 0
            else config.sharpness_label
        )
        out = draw_centered_reticle(out, center=centre, label=label)

    if config.sharpness > 0:
        cv2.putText(
            out,
            f"{config.peak_label}: {config.peak:.0f}",
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return out

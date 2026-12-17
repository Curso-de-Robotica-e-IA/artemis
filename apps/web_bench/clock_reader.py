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

"""Lightweight, dependency-free clock reader for the smartwatch bench.

Reads a (rectified) smartwatch dial locally without any LLM/API:

* Analog clocks: detects the central hub, sweeps 360 rays outward from the hub to
  locate the two longest dark strokes (the hour and minute hands) and converts
  the hand angles into an ``H:M`` reading.
* Digital/LCD clocks: runs a small 7-segment glyph classifier to recover digits.

The result is intentionally conservative: when confidence is low it returns
``reading=None`` so the web UI can gate the "read" on the sharpness threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np

__all__ = [
    "ClockReading",
    "read_clock",
    "render_annotations",
]

# "gfedcba" -> digit, sampled as stroke occupancy at canonical segment positions.
_SEGMENT_MAPPING: dict[str, str] = {
    "1111111": "8",
    "1100000": "1",
    "1101101": "2",
    "1100111": "3",
    "0100101": "4",
    "0110110": "5",
    "1110110": "6",
    "1000001": "7",
    "1100111": "3",
    "1100111": "9",
}


@dataclass
class ClockReading:
    """Structured output of :func:`read_clock`.

    Attributes:
        reading: The human-readable time string (e.g. ``"10:08"``) or ``None`` when
            the reader is not confident enough to return a value.
        clock_type: ``"analog"`` or ``"digital"``.
        confidence: A 0..100 float score (0 when ``reading is None``).
        method: The sub-strategy that produced the reading.
        center: The estimated hub ``(x, y)`` in the working image.
        hands: Optional ``(hour_angle, minute_angle)`` in radians.
        bounding_box: ``(x, y, w, h)`` around the dial/segment, if found.
        peak_score: The Laplacian sharpness of the ROI used at read time.
    """

    reading: str | None = None
    clock_type: Literal["analog", "digital"] | None = None
    confidence: float = 0.0
    method: str = ""
    center: tuple[int, int] | None = None
    hands: tuple[float, float] | None = None
    bounding_box: tuple[int, int, int, int] | None = None
    peak_score: float = 0.0


def _to_gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _laplacian_variance(lap: np.ndarray) -> float:
    """Returns ``array.var()`` guarding against empty arrays."""
    if lap.size == 0:
        return 0.0
    return float(lap.var())


def _dial_bounding_box(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """Estimates a dial bounding box via circle detection on the whole frame."""
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=w // 4,
        param1=50,
        param2=40,
        minRadius=max(10, min(w, h) // 6),
        maxRadius=int(min(w, h) * 0.5),
    )
    if circles is None:
        return None
    _, _, radius = int(circles[0, 0, 0]), int(circles[0, 0, 1]), int(circles[0, 0, 2])
    cx = int(circles[0, 0, 0])
    cy = int(circles[0, 0, 1])
    return (cx - radius, cy - radius, 2 * radius, 2 * radius)


def _dial_ok(box: tuple[int, int, int, int], side: int) -> bool:
    """Rejects implausible dial boxes (too small or non-square-ish)."""
    _, _, bw, bh = box
    if min(bw, bh) < 0.15 * side:
        return False
    aspect = bw / float(bh) if bh else 0.0
    return 0.6 <= aspect <= 1.6


def _probe_directions(
    gray: np.ndarray, hub: tuple[int, int], outer_radius: int
) -> list[tuple[float, float]]:
    """Sweeps 360 directions from the hub and scores how much dark ink each ray.

    Returns ``(mass, angle)`` pairs, where ``mass`` is the number of dark pixels
    falling within a narrow angular wedge. The two wedges with the most dark ink
    are the hour and minute hands.
    """
    h, w = gray.shape[:2]
    hx, hy = hub
    directions = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    results: list[tuple[float, float]] = []

    for angle in directions:
        mass = 0
        # Count dark pixels inside a narrow angular wedge. Sample only the inner
        # dial region (from ~8% to ~78% of the radius) to ignore the dark outer
        # bezel ring, which is present in every direction.
        lo = int(outer_radius * 0.08)
        hi = int(outer_radius * 0.78)
        for deg in (-1, 0, 1):
            a = angle + math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            for t in range(lo, hi):
                sx = int(round(hx + t * ca))
                sy = int(round(hy + t * sa))
                if sx < 0 or sx >= w or sy < 0 or sy >= h:
                    continue
                if 255.0 - float(gray[sy, sx]) > 40:  # clearly dark (a hand)
                    mass += 1
        if mass >= 4:  # minimum ink to count as a hand
            results.append((float(mass), float(angle)))
    return results


def _angle_to_time(hour_angle: float, minute_angle: float) -> tuple[int, int]:
    hours = int((hour_angle / (2 * math.pi) * 12) % 12) or 12
    minutes = int(minute_angle / (2 * math.pi) * 60)
    return hours, minutes


def _read_analog(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    radius: int,
    peak_score: float,
) -> ClockReading:
    cx, cy, bw, bh = box
    # The box covers the whole dial; use the true dial radius (half the short
    # side) rather than the bounding-box width.
    actual_radius = max(8, int(min(bw, bh)) // 2 - 2)
    if actual_radius < 8:
        return ClockReading(peak_score=peak_score)

    directions = _probe_directions(gray, (cx, cy), actual_radius)
    if len(directions) < 2:
        return ClockReading(peak_score=peak_score)

    # Longest hand (biggest reach) is the minute hand; the second is the hour.
    directions.sort(key=lambda d: d[0], reverse=True)
    minute_angle, hour_angle = directions[0][1], directions[1][1]

    hours, minutes = _angle_to_time(hour_angle, minute_angle)
    confidence = min(95.0, 50.0 + radius / float(max(1, bh)) * 45.0)
    return ClockReading(
        reading=f"{hours:02d}:{minutes:02d}",
        clock_type="analog",
        confidence=float(confidence),
        method="ray-scan",
        center=(cx, cy),
        hands=(hour_angle, minute_angle),
        bounding_box=box,
    )


def _segment_bits(cell: np.ndarray, w: int, h: int) -> str:
    """Returns the ``gfedcba`` string for a single 7-segment glyph."""

    def has_stroke(rx: int, ry: int, rw: int, rh: int) -> bool:
        x0 = max(0, rx)
        y0 = max(0, ry)
        sub = cell[y0 : y0 + rh, x0 : x0 + rw]
        if sub.size == 0:
            return False
        return float(np.count_nonzero(sub)) / sub.size > 0.3

    top = has_stroke(w // 4, 0, w // 2, max(2, h // 6))
    top_right = has_stroke(w * 5 // 6, h // 6, w // 6, h // 2)
    bottom_right = has_stroke(w * 5 // 6, h * 2 // 3, w // 6, h // 3)
    bottom = has_stroke(w // 4, h * 2 // 3, w // 2, max(2, h // 6))
    bottom_left = has_stroke(w // 6, h * 2 // 3, w // 6, h // 3)
    top_left = has_stroke(w // 6, h // 6, w // 6, h // 2)
    middle = has_stroke(w // 4, h // 2, w // 2, max(2, h // 10))
    return "".join(
        [
            "1" if top else "0",
            "1" if top_left else "0",
            "1" if top_right else "0",
            "1" if middle else "0",
            "1" if bottom_left else "0",
            "1" if bottom_right else "0",
            "1" if bottom else "0",
        ]
    )


def _classify_segment_digit(cell: np.ndarray) -> str | None:
    """Classifies a single 7-segment glyph by simple stroke-position heuristics."""
    h, w = cell.shape[:2]
    if w < 6 or h < 6:
        return None
    bits = _segment_bits(cell, w, h)
    return _SEGMENT_MAPPING.get(bits)


def _read_digital(roi: np.ndarray) -> ClockReading:
    """Simple 7-segment reader for LCD-style dials."""
    if roi.ndim != 2:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(roi, 90, 255, cv2.THRESH_BINARY_INV)
    ys, xs = np.where(thresh > 0)
    if len(xs) < 10:
        return ClockReading()

    min_x, max_x, min_y, max_y = (
        int(xs.min()),
        int(xs.max()),
        int(ys.min()),
        int(ys.max()),
    )
    digit_width = (max_x - min_x) / 4.0  # expect up to 4 digits
    if digit_width < 8 or digit_width > 220:
        return ClockReading()

    segments: list[str] = []
    for i in range(4):
        start_x = int(min_x + i * digit_width)
        end_x = int(min_x + (i + 1) * digit_width)
        cell = thresh[max(0, min_y) : max_y + 1, start_x : end_x + 1]
        digit = _classify_segment_digit(cell)
        if digit is None:
            break
        segments.append(digit)

    if not segments:
        return ClockReading()

    time_str = "".join(segments)
    if len(time_str) >= 4:
        hours = int(time_str[:2])
        minutes = int(time_str[2:4])
        if hours > 23 or minutes > 59:
            return ClockReading()
        return ClockReading(
            reading=f"{hours:02d}:{minutes:02d}",
            clock_type="digital",
            confidence=82.0,
            method="7-segment",
        )
    if len(time_str) == 2:
        hours = int(time_str[0]) * 10 + int(time_str[1])
        if hours <= 23:
            return ClockReading(
                reading=f"{hours:02d}:00",
                clock_type="digital",
                confidence=70.0,
                method="7-segment",
            )
    return ClockReading()


def read_clock(
    frame: np.ndarray,
    *,
    min_sharpness: float = 0.0,
    roi_ratio: float = 0.45,
    peak_score: float = 0.0,
) -> ClockReading:
    """Reads a clock/chronometer from a rectified smartwatch ROI.

    Args:
        frame: BGR (or gray) image of the dial (already rectified by the bench).
        min_sharpness: Sharpness floor; returns ``reading=None`` below it.
        roi_ratio: Central ROI ratio (must match the focus metric's ROI).
        peak_score: The current session peak sharpness (stored for diagnostics).
    """
    if frame is None or frame.size == 0:
        return ClockReading()

    gray = _to_gray(frame)
    h, w = gray.shape[:2]

    side = max(16, int(round(min(w, h) * roi_ratio)))
    x = max(0, (w - side) // 2)
    y = max(0, (h - side) // 2)
    roi = gray[y : y + side, x : x + side]

    sharpness = _laplacian_variance(cv2.Laplacian(roi, cv2.CV_64F)) if roi.size else 0.0
    if sharpness < max(0.0, min_sharpness):
        return ClockReading(peak_score=peak_score)

    box = _dial_bounding_box(gray)
    if box is not None and _dial_ok(box, side):
        reading = _read_analog(
            gray, box, int(min(box[2], box[3])) - 2, peak_score
        )
    else:
        reading = _read_digital(roi)

    if peak_score > 0:
        reading.peak_score = peak_score
    else:
        reading.peak_score = sharpness
    return reading


def render_annotations(
    image: np.ndarray, reading: ClockReading
) -> np.ndarray:
    """Draws dial box / hands onto a copy of ``image`` for side-by-side display.

    Returns the same ``image`` unchanged (a copy is always made) so callers can
    freely blend it into an MJPEG stream.
    """
    if image is None or image.size == 0 or reading.reading is None:
        return image.copy() if image is not None else image

    canvas = image.copy()
    if reading.bounding_box is not None:
        bx, by, bw, bh = reading.bounding_box
        cv2.rectangle(
            canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2, cv2.LINE_AA
        )
    if reading.center is not None:
        cx, cy = reading.center
        cv2.circle(canvas, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"{reading.reading}  ({reading.confidence:.0f}%)",
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas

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

"""Real-time focus sharpness scoring (Variance of Laplacian) for the smartwatch bench."""

from __future__ import annotations

import math
import threading
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from artemis.vision_bench.calibration import BenchROIExtractor

__all__ = [
    "SharpnessSnapshot",
    "SharpnessTracker",
    "compute_laplacian_variance",
]


def _extract_focus_region(
    frame_bgr: np.ndarray,
    *,
    roi_extractor: BenchROIExtractor | None = None,
    already_rotated: bool = False,
    center_crop_ratio: float | None = None,
) -> np.ndarray:
    """Selects the smartwatch region used to evaluate focus sharpness."""
    region = (
        roi_extractor.extract(frame_bgr, already_rotated=already_rotated)
        if roi_extractor is not None
        else frame_bgr
    )
    if center_crop_ratio is not None and 0.0 < center_crop_ratio < 1.0:
        h, w = region.shape[:2]
        crop_h = max(1, int(round(h * center_crop_ratio)))
        crop_w = max(1, int(round(w * center_crop_ratio)))
        if crop_h >= 16 and crop_w >= 16:
            y0 = (h - crop_h) // 2
            x0 = (w - crop_w) // 2
            region = region[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return region


def compute_laplacian_variance(
    frame_bgr: np.ndarray | None,
    *,
    roi_extractor: BenchROIExtractor | None = None,
    already_rotated: bool = False,
    center_crop_ratio: float | None = None,
) -> float:
    """Computes the Variance of Laplacian (sigma^2_Lap) over the smartwatch screen region.

    Higher values indicate sharper edges and better optical focus. Returns ``0.0``
    gracefully for empty, ``None``, or degenerate frames.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0

    region = _extract_focus_region(
        frame_bgr,
        roi_extractor=roi_extractor,
        already_rotated=already_rotated,
        center_crop_ratio=center_crop_ratio,
    )
    if region.size == 0 or min(region.shape[:2]) < 3:
        return 0.0

    if region.ndim == 2:
        gray = region
    elif region.shape[2] == 4:
        gray = cv2.cvtColor(region, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(laplacian.var())
    if not math.isfinite(variance) or variance < 0.0:
        return 0.0
    return round(variance, 2)


class SharpnessSnapshot(BaseModel):
    """Point-in-time sharpness reading and session peak metrics."""

    laplacian_variance: float = Field(
        default=0.0,
        ge=0.0,
        description="Current Variance of Laplacian over the smartwatch screen region.",
    )
    peak_sharpness: float = Field(
        default=0.0,
        ge=0.0,
        description="Maximum Variance of Laplacian reached since last peak reset.",
    )
    laplacian_baseline: float | None = Field(
        default=None,
        ge=0.0,
        description="Saved calibration baseline sharpness (if recorded).",
    )
    ratio_to_peak: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Current sharpness divided by session peak (0.0..1.0).",
    )
    ratio_to_baseline: float | None = Field(
        default=None,
        ge=0.0,
        description="Current sharpness divided by saved baseline (when baseline > 0).",
    )
    quality: Literal["unknown", "blurry", "moderate", "sharp"] = Field(
        default="unknown",
        description="Qualitative focus indicator derived from Laplacian variance.",
    )
    samples: int = Field(default=0, ge=0)


def _classify_sharpness(score: float, baseline: float | None) -> Literal[
    "unknown", "blurry", "moderate", "sharp"
]:
    if score <= 0.0:
        return "unknown"
    if baseline is not None and baseline > 0.0:
        ratio = score / baseline
        if ratio >= 0.85:
            return "sharp"
        if ratio >= 0.55:
            return "moderate"
        return "blurry"
    if score >= 180.0:
        return "sharp"
    if score >= 60.0:
        return "moderate"
    return "blurry"


class SharpnessTracker:
    """Thread-safe running tracker for live and session-peak Laplacian variance."""

    def __init__(self, *, baseline: float | None = None) -> None:
        self._lock = threading.Lock()
        self._current: float = 0.0
        self._peak: float = 0.0
        self._baseline: float | None = (
            round(float(baseline), 2) if baseline is not None and baseline >= 0.0 else None
        )
        self._samples: int = 0

    def update(self, score: float) -> SharpnessSnapshot:
        """Records a new Laplacian variance reading and updates the session peak."""
        value = round(max(0.0, float(score)), 2) if math.isfinite(score) else 0.0
        with self._lock:
            self._current = value
            self._samples += 1
            if value > self._peak:
                self._peak = value
            return self._build_snapshot_locked()

    def update_from_frame(
        self,
        frame_bgr: np.ndarray | None,
        *,
        roi_extractor: BenchROIExtractor | None = None,
        already_rotated: bool = False,
        center_crop_ratio: float | None = None,
    ) -> SharpnessSnapshot:
        """Computes Laplacian variance from ``frame_bgr`` and updates the tracker."""
        score = compute_laplacian_variance(
            frame_bgr,
            roi_extractor=roi_extractor,
            already_rotated=already_rotated,
            center_crop_ratio=center_crop_ratio,
        )
        return self.update(score)

    def reset_peak(self) -> SharpnessSnapshot:
        """Resets the session peak to the current reading (or 0.0) and returns snapshot."""
        with self._lock:
            self._peak = 0.0
            return self._build_snapshot_locked()

    def set_baseline(self, baseline: float | None) -> SharpnessSnapshot:
        """Updates the reference baseline sharpness recorded at calibration."""
        with self._lock:
            self._baseline = (
                round(float(baseline), 2) if baseline is not None and baseline >= 0.0 else None
            )
            return self._build_snapshot_locked()

    def snapshot(self) -> SharpnessSnapshot:
        """Returns an immutable snapshot of current sharpness metrics."""
        with self._lock:
            return self._build_snapshot_locked()

    def _build_snapshot_locked(self) -> SharpnessSnapshot:
        ratio_to_peak = (
            min(1.0, round(self._current / self._peak, 4)) if self._peak > 0.0 else 0.0
        )
        ratio_to_baseline = (
            round(self._current / self._baseline, 4)
            if self._baseline is not None and self._baseline > 0.0
            else None
        )
        return SharpnessSnapshot(
            laplacian_variance=self._current,
            peak_sharpness=self._peak,
            laplacian_baseline=self._baseline,
            ratio_to_peak=ratio_to_peak,
            ratio_to_baseline=ratio_to_baseline,
            quality=_classify_sharpness(self._current, self._baseline),
            samples=self._samples,
        )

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

"""Thread-safe software/manual focus engine backed by OpenCV VideoCapture props.

Exposes live switching between continuous auto-focus and manual focus
(``CAP_PROP_FOCUS``) with fine steps, plus a hardware capability probe that reports
whether the attached camera actually responds to focus writes (so the web UI can
warn when the lens is a fixed-focus unit and requires a physical ring turn).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from apps.web_bench.focus_metrics import SharpnessMetric
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = ["FocusEngine", "FocusProbeResult", "AutoFocusMode"]

AutoFocusMode = Literal["auto", "manual"]


@dataclass
class FocusProbeResult:
    """Outcome of probing a camera's focus/hardware capabilities."""

    autofocus_supported: bool = False
    focus_manual_supported: bool = False
    focus_min: float = 0.0
    focus_max: float = 255.0
    focus_current: float = 0.0
    autofocus_default: float | None = None
    error: str | None = None

    @property
    def software_focus_supported(self) -> bool:
        """True when the camera can be driven by software focus (auto or manual)."""
        return self.autofocus_supported or self.focus_manual_supported

    @property
    def needs_physical_lens(self) -> bool:
        """True when no software focus is available (fixed-focus lens)."""
        return not self.software_focus_supported


class FocusEngine:
    """Thread-safe focus controller around a single :class:`cv2.VideoCapture`.

    All mutations funnel through a dedicated focus lock so auto/manual toggles and
    manual-focus writes never race the read loop that computes sharpness.
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        *,
        autofocus_supported: bool = False,
        focus_manual_supported: bool = False,
        focus_min: float = 0.0,
        focus_max: float = 255.0,
        autofocus_default: float | None = None,
        fine_step: float = 1.0,
        coarse_step: float = 5.0,
    ) -> None:
        self._cap = cap
        self._autofocus_supported = autofocus_supported
        self._focus_manual_supported = focus_manual_supported
        self._focus_min = focus_min
        self._focus_max = focus_max
        self._autofocus_default = autofocus_default
        self._fine_step = max(0.1, float(fine_step))
        self._coarse_step = max(1.0, float(coarse_step))

        self._lock = threading.RLock()
        self._mode: AutoFocusMode = "auto" if autofocus_supported else "manual"
        self._focus_value = (
            self._autofocus_default
            if self._autofocus_default is not None
            else (self._focus_max / 2.0 if focus_manual_supported else self._focus_min)
        )

    # --- Capability introspection -------------------------------------------

    @property
    def autofocus_supported(self) -> bool:
        return self._autofocus_supported

    @property
    def focus_manual_supported(self) -> bool:
        return self._focus_manual_supported

    @property
    def software_focus_supported(self) -> bool:
        return self._autofocus_supported or self._focus_manual_supported

    @property
    def needs_physical_lens(self) -> bool:
        return not self.software_focus_supported

    @property
    def mode(self) -> AutoFocusMode:
        return self._mode

    @property
    def focus_value(self) -> float:
        return self._focus_value

    @property
    def focus_range(self) -> tuple[float, float]:
        return (self._focus_min, self._focus_max)

    # --- Mutations (all serialized on the focus lock) -----------------------

    def set_mode(self, mode: AutoFocusMode) -> bool:
        """Switches between ``auto`` and ``manual`` focus without dropping the stream."""
        with self._lock:
            if mode == "auto" and not self._autofocus_supported:
                logger.warning("Camera does not support auto-focus; ignoring AUTO request.")
                return False
            if mode == "manual":
                self._mode = "manual"
                if self._focus_manual_supported:
                    self._set_focus_internal(self._clamp(self._focus_value))
                return True
            self._mode = "auto"
            if self._autofocus_supported:
                ok = self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0)
                if not ok:
                    logger.warning("Failed to enable autofocus via CAP_PROP_AUTOFOCUS.")
                    self._mode = "manual"
            return True

    def adjust_focus(self, delta: float) -> float:
        """Moves manual focus by ``delta`` (clamped) and returns the new value.

        No-op when software manual focus is unavailable.
        """
        with self._lock:
            if not self._focus_manual_supported:
                return self._focus_value
            if self._mode != "manual":
                self._mode = "manual"
            new_value = self._clamp(self._focus_value + delta)
            self._set_focus_internal(new_value)
            self._focus_value = new_value
            return new_value

    def set_focus(self, value: float) -> float:
        """Sets manual focus to an absolute ``value`` (clamped) and returns it."""
        with self._lock:
            if not self._focus_manual_supported:
                return self._focus_value
            if self._mode != "manual":
                self._mode = "manual"
            new_value = self._clamp(value)
            self._set_focus_internal(new_value)
            self._focus_value = new_value
            return new_value

    def set_fine_step(self, step: float) -> None:
        """Configures the +/-1 fine step magnitude."""
        with self._lock:
            self._fine_step = max(0.1, float(step))

    def set_coarse_step(self, step: float) -> None:
        """Configures the +/-5 coarse step magnitude."""
        with self._lock:
            self._coarse_step = max(1.0, float(step))

    def get_focus_readback(self) -> float:
        """Reads the live ``CAP_PROP_FOCUS`` value from the camera."""
        with self._lock:
            return float(self._cap.get(cv2.CAP_PROP_FOCUS))

    def get_exposure(self) -> float:
        """Reads the live ``CAP_PROP_EXPOSURE`` value (driver dependent)."""
        with self._lock:
            return float(self._cap.get(cv2.CAP_PROP_EXPOSURE))

    def set_exposure(self, value: float) -> bool:
        """Sets ``CAP_PROP_EXPOSURE`` (no-op if unsupported)."""
        with self._lock:
            ok = self._cap.set(cv2.CAP_PROP_EXPOSURE, float(value))
            return bool(ok)

    def set_brightness(self, value: float) -> bool:
        """Sets ``CAP_PROP_BRIGHTNESS`` (no-op if unsupported)."""
        with self._lock:
            ok = self._cap.set(cv2.CAP_PROP_BRIGHTNESS, float(value))
            return bool(ok)

    def set_contrast(self, value: float) -> bool:
        """Sets ``CAP_PROP_CONTRAST`` (no-op if unsupported)."""
        with self._lock:
            ok = self._cap.set(cv2.CAP_PROP_CONTRAST, float(value))
            return bool(ok)

    # --- Helpers ------------------------------------------------------------

    def _clamp(self, value: float) -> float:
        return max(self._focus_min, min(self._focus_max, float(value)))

    def _set_focus_internal(self, value: float) -> None:
        ok = self._cap.set(cv2.CAP_PROP_FOCUS, float(value))
        if not ok:
            logger.warning(f"Failed to write CAP_PROP_FOCUS={value}.")
        # Refresh the tracked value so UI always reflects the driver's response.
        live = self._cap.get(cv2.CAP_PROP_FOCUS)
        if live != 0.0 or not self._focus_manual_supported:
            self._focus_value = float(live) if live != 0.0 else value

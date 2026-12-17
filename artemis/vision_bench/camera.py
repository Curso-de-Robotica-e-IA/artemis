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

"""Thread-safe bench camera capture sources with optical focus/exposure controls."""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from artemis.vision_bench.calibration import BenchCalibration, CameraBackend
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "CameraOpticsSettings",
    "CameraOpticsStatus",
    "FrameSource",
    "OpenCVCameraSource",
    "StaticImageSource",
    "create_frame_source",
    "optics_from_calibration",
    "parse_camera_source",
]

_OPENCV_PROP_ERRORS = (cv2.error, OSError, RuntimeError, ValueError, TypeError)


class CameraOpticsSettings(BaseModel):
    """Desired optical camera settings (applied on open or live via UI)."""

    autofocus: bool | None = Field(
        default=None,
        description="Desired autofocus toggle (False disables AF for manual focus).",
    )
    focus_value: float | None = Field(
        default=None,
        description="Desired CAP_PROP_FOCUS manual focus value.",
    )
    exposure: float | None = Field(
        default=None,
        description="Desired CAP_PROP_EXPOSURE value.",
    )
    brightness: float | None = Field(
        default=None,
        description="Desired CAP_PROP_BRIGHTNESS value.",
    )
    backend: CameraBackend = Field(
        default="auto",
        description="Preferred capture backend on Windows ('auto', 'dshow', 'msmf').",
    )


class CameraOpticsStatus(BaseModel):
    """Runtime hardware capabilities and active optical parameters of a camera."""

    camera_source: str = "0"
    backend: str = "default"
    opened: bool = False
    frame_width: int = 0
    frame_height: int = 0
    autofocus_supported: bool = False
    focus_supported: bool = False
    exposure_supported: bool = False
    brightness_supported: bool = False
    autofocus: bool | None = None
    focus_value: float | None = None
    focus_min: float = 0.0
    focus_max: float = 255.0
    exposure: float | None = None
    brightness: float | None = None
    needs_physical_focus: bool = True
    status_message: str = ""


def optics_from_calibration(
    calibration: BenchCalibration | None,
) -> CameraOpticsSettings | None:
    """Extracts saved optical parameters from a :class:`BenchCalibration` if present."""
    if calibration is None:
        return None
    if not calibration.has_optical_settings() and calibration.camera_backend is None:
        return None
    return CameraOpticsSettings(
        autofocus=calibration.autofocus,
        focus_value=calibration.focus_value,
        exposure=calibration.exposure,
        brightness=calibration.brightness,
        backend=calibration.camera_backend or "auto",
    )


def _safe_prop_get(cap: cv2.VideoCapture, prop_id: int) -> float | None:
    """Reads an OpenCV capture property safely, returning None on driver error or NaN."""
    try:
        value = float(cap.get(prop_id))
    except _OPENCV_PROP_ERRORS:
        return None
    if not math.isfinite(value):
        return None
    return value


def _safe_prop_set(cap: cv2.VideoCapture, prop_id: int, value: float) -> bool:
    """Writes an OpenCV capture property safely without propagating driver errors."""
    try:
        return bool(cap.set(prop_id, float(value)))
    except _OPENCV_PROP_ERRORS:
        return False


@runtime_checkable
class FrameSource(Protocol):
    """Protocol for capturing BGR frames from a bench camera or test double."""

    @property
    def is_opened(self) -> bool:
        """Whether the underlying source is ready to deliver frames."""
        ...

    def open(self) -> None:
        """Opens the camera or media source."""
        ...

    def read_frame(self, timeout_s: float = 5.0) -> np.ndarray:
        """Returns the most recent BGR frame copy."""
        ...

    def close(self) -> None:
        """Releases camera handles and stops background capture threads."""
        ...


def parse_camera_source(source: str | int) -> int | str:
    """Normalizes a camera source string like ``'0'`` to ``int(0)`` while keeping URLs/paths."""
    if isinstance(source, int):
        return source
    text = str(source).strip()
    if text.isdigit():
        return int(text)
    return text


class OpenCVCameraSource:
    """Low-latency OpenCV frame source with background draining and optical controls.

    Reading continuously in a daemon thread drains OpenCV's internal frame buffer so
    every :meth:`read_frame` call returns the **freshest** live image of the bench
    (instead of stale buffered frames captured before the human moved their hand).
    All OpenCV ``VideoCapture`` property calls are serialized on ``_cap_lock`` so live
    focus/exposure adjustments from the web UI never race frame acquisition.
    """

    def __init__(
        self,
        source: str | int = 0,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        warmup_frames: int = 5,
        backend: CameraBackend = "auto",
        optics: CameraOpticsSettings | None = None,
    ) -> None:
        self.source = parse_camera_source(source)
        self.width = width
        self.height = height
        self.fps = fps
        self.warmup_frames = max(0, int(warmup_frames))
        self.requested_backend: CameraBackend = (
            optics.backend if optics is not None and backend == "auto" else backend
        )
        self._initial_optics: CameraOpticsSettings | None = optics

        self._cap: cv2.VideoCapture | None = None
        self._cap_lock = threading.RLock()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_file_source = isinstance(self.source, str) and Path(self.source).is_file()

        self._active_backend: str = "default"
        self._frame_width: int = 0
        self._frame_height: int = 0
        self._autofocus_supported: bool = False
        self._focus_supported: bool = False
        self._exposure_supported: bool = False
        self._brightness_supported: bool = False
        self._autofocus: bool | None = None
        self._focus_value: float | None = None
        self._exposure: float | None = None
        self._brightness: float | None = None

    @property
    def is_opened(self) -> bool:
        with self._cap_lock:
            return self._cap is not None and self._cap.isOpened()

    @property
    def active_backend(self) -> str:
        """Returns the OpenCV capture backend active for this camera ('dshow', 'msmf', 'default')."""
        return self._active_backend

    def _open_capture_device(self) -> tuple[cv2.VideoCapture, str]:
        """Opens the underlying VideoCapture with Windows backend fallback."""
        if isinstance(self.source, int) and os.name == "nt":
            attempts: list[tuple[str, int | None]]
            if self.requested_backend == "msmf":
                attempts = [
                    ("msmf", cv2.CAP_MSMF),
                    ("dshow", cv2.CAP_DSHOW),
                    ("default", None),
                ]
            else:
                # Prefer DirectShow on Windows for lower latency, faster open, and
                # reliable UVC exposure/focus property access.
                attempts = [
                    ("dshow", cv2.CAP_DSHOW),
                    ("msmf", cv2.CAP_MSMF),
                    ("default", None),
                ]
            for label, api_pref in attempts:
                cap = (
                    cv2.VideoCapture(self.source)
                    if api_pref is None
                    else cv2.VideoCapture(self.source, api_pref)
                )
                if cap.isOpened():
                    return cap, label
                cap.release()
            return cv2.VideoCapture(self.source), "default"

        return cv2.VideoCapture(self.source), "default"

    def _probe_capabilities_locked(self, cap: cv2.VideoCapture) -> None:
        """Detects optical capabilities gracefully without throwing driver exceptions."""
        self._autofocus_supported = False
        self._focus_supported = False
        self._exposure_supported = False
        self._brightness_supported = False
        self._autofocus = None
        self._focus_value = None
        self._exposure = None
        self._brightness = None

        if self._is_file_source:
            return

        af_raw = _safe_prop_get(cap, cv2.CAP_PROP_AUTOFOCUS)
        if af_raw is not None and af_raw >= 0.0:
            self._autofocus_supported = True
            self._autofocus = af_raw >= 0.5
        else:
            if _safe_prop_set(cap, cv2.CAP_PROP_AUTOFOCUS, 0.0):
                af_after = _safe_prop_get(cap, cv2.CAP_PROP_AUTOFOCUS)
                if af_after is not None and af_after >= 0.0:
                    self._autofocus_supported = True
                    self._autofocus = af_after >= 0.5

        foc_raw = _safe_prop_get(cap, cv2.CAP_PROP_FOCUS)
        if foc_raw is not None and foc_raw >= 0.0:
            self._focus_supported = True
            self._focus_value = round(foc_raw, 2)
        else:
            # Some UVC drivers only expose CAP_PROP_FOCUS after disabling autofocus.
            if self._autofocus_supported and self._autofocus is True:
                _safe_prop_set(cap, cv2.CAP_PROP_AUTOFOCUS, 0.0)
            if _safe_prop_set(cap, cv2.CAP_PROP_FOCUS, 0.0):
                foc_after = _safe_prop_get(cap, cv2.CAP_PROP_FOCUS)
                if foc_after is not None and foc_after >= 0.0:
                    self._focus_supported = True
                    self._focus_value = round(foc_after, 2)
            # Restore original autofocus state if we changed it only for probing.
            if af_raw is not None and af_raw >= 0.0:
                _safe_prop_set(cap, cv2.CAP_PROP_AUTOFOCUS, af_raw)

        exp_raw = _safe_prop_get(cap, cv2.CAP_PROP_EXPOSURE)
        if exp_raw is not None:
            # On Windows DirectShow, valid exposure values are often negative log2 seconds
            # (e.g. -7.0 .. -1.0); verify writability using the current value.
            if _safe_prop_set(cap, cv2.CAP_PROP_EXPOSURE, exp_raw):
                self._exposure_supported = True
                self._exposure = round(exp_raw, 2)

        bri_raw = _safe_prop_get(cap, cv2.CAP_PROP_BRIGHTNESS)
        if bri_raw is not None and bri_raw >= 0.0:
            if _safe_prop_set(cap, cv2.CAP_PROP_BRIGHTNESS, bri_raw):
                self._brightness_supported = True
                self._brightness = round(bri_raw, 2)

    def _apply_optics_locked(
        self,
        cap: cv2.VideoCapture,
        *,
        autofocus: bool | None = None,
        focus_value: float | None = None,
        exposure: float | None = None,
        brightness: float | None = None,
    ) -> None:
        """Applies optical controls to an open capture handle (caller holds ``_cap_lock``)."""
        if self._is_file_source:
            return

        if autofocus is not None:
            ok_af = _safe_prop_set(cap, cv2.CAP_PROP_AUTOFOCUS, 1.0 if autofocus else 0.0)
            if ok_af:
                self._autofocus_supported = True
                af_live = _safe_prop_get(cap, cv2.CAP_PROP_AUTOFOCUS)
                self._autofocus = (
                    af_live >= 0.5 if af_live is not None and af_live >= 0.0 else bool(autofocus)
                )
            else:
                logger.debug(
                    f"Camera '{self.source}' driver ignored CAP_PROP_AUTOFOCUS={autofocus}."
                )

        if focus_value is not None and autofocus is not True:
            # Always disable autofocus before writing manual focus.
            if self._autofocus_supported or autofocus is False:
                if _safe_prop_set(cap, cv2.CAP_PROP_AUTOFOCUS, 0.0):
                    self._autofocus = False
            ok_foc = _safe_prop_set(cap, cv2.CAP_PROP_FOCUS, float(focus_value))
            if ok_foc:
                foc_live = _safe_prop_get(cap, cv2.CAP_PROP_FOCUS)
                if foc_live is not None and foc_live >= 0.0:
                    self._focus_supported = True
                    self._focus_value = round(foc_live, 2)
                else:
                    self._focus_value = round(float(focus_value), 2)
            else:
                logger.debug(
                    f"Camera '{self.source}' driver ignored CAP_PROP_FOCUS={focus_value}."
                )

        if exposure is not None:
            if _safe_prop_set(cap, cv2.CAP_PROP_EXPOSURE, float(exposure)):
                self._exposure_supported = True
                exp_live = _safe_prop_get(cap, cv2.CAP_PROP_EXPOSURE)
                self._exposure = round(exp_live if exp_live is not None else float(exposure), 2)
            else:
                logger.debug(f"Camera '{self.source}' driver ignored CAP_PROP_EXPOSURE={exposure}.")

        if brightness is not None:
            if _safe_prop_set(cap, cv2.CAP_PROP_BRIGHTNESS, float(brightness)):
                self._brightness_supported = True
                bri_live = _safe_prop_get(cap, cv2.CAP_PROP_BRIGHTNESS)
                self._brightness = round(
                    bri_live if bri_live is not None else float(brightness), 2
                )
            else:
                logger.debug(
                    f"Camera '{self.source}' driver ignored CAP_PROP_BRIGHTNESS={brightness}."
                )

    def apply_optics(
        self,
        *,
        autofocus: bool | None = None,
        focus_value: float | None = None,
        exposure: float | None = None,
        brightness: float | None = None,
    ) -> CameraOpticsStatus:
        """Applies optical parameters live and returns the updated hardware status."""
        with self._cap_lock:
            if self._cap is not None and self._cap.isOpened():
                self._apply_optics_locked(
                    self._cap,
                    autofocus=autofocus,
                    focus_value=focus_value,
                    exposure=exposure,
                    brightness=brightness,
                )
            return self.get_optics_status()

    def get_optics_status(self) -> CameraOpticsStatus:
        """Returns the current camera optical capabilities and active settings."""
        with self._cap_lock:
            opened = self._cap is not None and self._cap.isOpened()
            if not opened:
                message = "Camera fechada ou nao conectada."
            elif self._focus_supported:
                mode_label = "Autofoco ON" if self._autofocus else "Foco Manual"
                message = (
                    f"Controle de foco por software suportado ({self._active_backend.upper()}, "
                    f"{mode_label})."
                )
            else:
                message = (
                    f"Driver/lente nao expoe CAP_PROP_FOCUS via software "
                    f"({self._active_backend.upper()}). Use o medidor de nitidez (Laplaciano) "
                    "para ajustar o anel fisico da lente ou a distancia da camera."
                )

            return CameraOpticsStatus(
                camera_source=str(self.source),
                backend=self._active_backend,
                opened=opened,
                frame_width=self._frame_width,
                frame_height=self._frame_height,
                autofocus_supported=self._autofocus_supported,
                focus_supported=self._focus_supported,
                exposure_supported=self._exposure_supported,
                brightness_supported=self._brightness_supported,
                autofocus=self._autofocus,
                focus_value=self._focus_value,
                focus_min=0.0,
                focus_max=255.0,
                exposure=self._exposure,
                brightness=self._brightness,
                needs_physical_focus=not self._focus_supported,
                status_message=message,
            )

    def open(self) -> None:
        """Opens the OpenCV capture device, applies saved optics, and starts draining."""
        if self.is_opened:
            return

        with self._cap_lock:
            cap, backend_label = self._open_capture_device()
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    f"Could not open bench camera source '{self.source}'. "
                    "Verify the camera index/URL and that no other app is locking it."
                )

            self._active_backend = backend_label
            if self.width:
                _safe_prop_set(cap, cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            if self.height:
                _safe_prop_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            if self.fps:
                _safe_prop_set(cap, cv2.CAP_PROP_FPS, float(self.fps))
            # Minimize internal capture buffer where supported.
            _safe_prop_set(cap, cv2.CAP_PROP_BUFFERSIZE, 1.0)

            # Warm up auto-exposure / white-balance on live cameras.
            first_frame: np.ndarray | None = None
            warmup_count = 1 if self._is_file_source else max(1, self.warmup_frames)
            for _ in range(warmup_count):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    first_frame = frame

            if first_frame is not None:
                self._frame_height, self._frame_width = first_frame.shape[:2]
            else:
                self._frame_width = int(_safe_prop_get(cap, cv2.CAP_PROP_FRAME_WIDTH) or 0)
                self._frame_height = int(_safe_prop_get(cap, cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            self._probe_capabilities_locked(cap)
            if self._initial_optics is not None:
                self._apply_optics_locked(
                    cap,
                    autofocus=self._initial_optics.autofocus,
                    focus_value=self._initial_optics.focus_value,
                    exposure=self._initial_optics.exposure,
                    brightness=self._initial_optics.brightness,
                )

            self._cap = cap
            if first_frame is not None:
                with self._lock:
                    self._latest_frame = first_frame
                self._frame_ready.set()

            if not self._is_file_source:
                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._capture_loop,
                    name=f"artemis-bench-camera-{self.source}",
                    daemon=True,
                )
                self._thread.start()

            logger.info(
                f"Bench camera opened (source={self.source!r}, backend={self._active_backend}, "
                f"size={self._frame_width}x{self._frame_height}, "
                f"focus_supported={self._focus_supported})."
            )

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cap_lock:
                cap = self._cap
                if cap is None or not cap.isOpened():
                    ok, frame = False, None
                else:
                    ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                self._frame_height, self._frame_width = frame.shape[:2]
                with self._lock:
                    self._latest_frame = frame
                self._frame_ready.set()
            else:
                time.sleep(0.02)

    def read_frame(self, timeout_s: float = 5.0) -> np.ndarray:
        """Returns a copy of the latest available BGR frame."""
        if not self.is_opened:
            self.open()

        if self._is_file_source:
            with self._cap_lock:
                assert self._cap is not None
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    # Loop video file back to start for continuous testing.
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
            if ok and frame is not None and frame.size > 0:
                with self._lock:
                    self._latest_frame = frame
                return frame.copy()
            with self._lock:
                if self._latest_frame is not None:
                    return self._latest_frame.copy()
            raise RuntimeError(f"Failed to read frame from media file '{self.source}'.")

        if not self._frame_ready.wait(timeout=timeout_s):
            raise TimeoutError(
                f"Timed out after {timeout_s:.1f}s waiting for a frame from camera '{self.source}'."
            )
        with self._lock:
            if self._latest_frame is None:
                raise RuntimeError(f"No frame available from bench camera '{self.source}'.")
            return self._latest_frame.copy()

    def close(self) -> None:
        """Stops the capture thread and releases the OpenCV handle."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        self._frame_ready.clear()
        with self._lock:
            self._latest_frame = None


class StaticImageSource:
    """Deterministic frame source backed by in-memory arrays or image file(s) for testing."""

    def __init__(self, frames: np.ndarray | str | Path | list[np.ndarray | str | Path]) -> None:
        items = frames if isinstance(frames, list) else [frames]
        if not items:
            raise ValueError("StaticImageSource requires at least one image or frame.")
        self._frames: list[np.ndarray] = []
        for item in items:
            if isinstance(item, np.ndarray):
                self._frames.append(item.copy())
            else:
                img_path = Path(item)
                loaded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if loaded is None:
                    raise FileNotFoundError(f"Could not read static bench image: '{img_path}'")
                self._frames.append(loaded)
        self._index = 0
        self._opened = False

    @property
    def is_opened(self) -> bool:
        return self._opened

    def open(self) -> None:
        self._opened = True

    def read_frame(self, timeout_s: float = 5.0) -> np.ndarray:
        del timeout_s
        if not self._opened:
            self.open()
        frame = self._frames[self._index % len(self._frames)]
        if len(self._frames) > 1:
            self._index += 1
        return frame.copy()

    def close(self) -> None:
        self._opened = False


def create_frame_source(
    source: str | int = 0,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    backend: CameraBackend = "auto",
    optics: CameraOpticsSettings | None = None,
) -> FrameSource:
    """Factory that selects StaticImageSource for image files and OpenCVCameraSource otherwise."""
    parsed = parse_camera_source(source)
    if isinstance(parsed, str):
        path = Path(parsed)
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            return StaticImageSource(path)
    return OpenCVCameraSource(
        parsed,
        width=width,
        height=height,
        fps=fps,
        backend=backend,
        optics=optics,
    )

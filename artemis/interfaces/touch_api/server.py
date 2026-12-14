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

"""HTTP Touch & Input API server backed by ADB."""

import asyncio
import atexit
import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import cv2
from dotenv import dotenv_values, load_dotenv
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from artemis.config.paths import get_env_file
from artemis.config.settings import PROCESS_ENV_KEYS, VALID_PHYSICAL_CAMERA_ROTATIONS, settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.interfaces.touch_api.aruco_crop import (
    ArucoCropConfig,
    ArucoScreenCropper,
    ManualScreenCropConfig,
    apply_manual_screen_crop,
    parse_manual_screen_corners,
    resolve_aruco_dictionary,
)
from artemis.mcp.action_types import ActionResult
from artemis.mcp.actuators.adb import AdbActuator
from artemis.platform import platform
from artemis.toolchain import find_adb
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "DeviceConfigRequest",
    "DeviceConfigResponse",
    "EraseCharRequest",
    "FocusAndClearRequest",
    "InputTextRequest",
    "LongPressRequest",
    "PressKeyRequest",
    "ScreenshotResponse",
    "SwipeRequest",
    "TapPoint",
    "TapRequest",
    "TapSequenceRequest",
    "TouchActionResponse",
    "app",
    "close_physical_camera",
    "create_touch_api_app",
    "reset_aruco_homography_cache",
]

_WM_SIZE_PATTERN = re.compile(r"(\d+)x(\d+)")
_CAMERA_CAPTURE_LOCK = threading.Lock()
_CAMERA_WARMUP_FRAMES = 2
_CAMERA_FLUSH_FRAMES = 15
_CAMERA_DRAIN_MS = 450
_CAMERA_SETTLE_MS = 1500
_MIN_DRAIN_READS = 5
_PERSISTENT_CAMERA_CAP: Any = None
_PERSISTENT_CAMERA_INDEX: int | None = None
_PERSISTENT_CAMERA_BACKEND: str | None = None
_PERSISTENT_CAMERA_CAPTURE_CONFIG: "_PhysicalCameraCaptureConfig | None" = None
_LAST_CAMERA_ROTATION: int | None = None
_ARUCO_CROPPER = ArucoScreenCropper()
_CAMERA_ENV_DEFAULTS: dict[str, Any] = {
    "USE_PHYSICAL_CAMERA": False,
    "PHYSICAL_CAMERA_INDEX": 0,
    "PHYSICAL_CAMERA_ROTATION": 0,
    "PHYSICAL_CAMERA_WIDTH": None,
    "PHYSICAL_CAMERA_HEIGHT": None,
    "PHYSICAL_CAMERA_FPS": None,
    "PHYSICAL_CAMERA_FOURCC": None,
    "PHYSICAL_CAMERA_FLUSH_FRAMES": _CAMERA_FLUSH_FRAMES,
    "PHYSICAL_CAMERA_DRAIN_MS": _CAMERA_DRAIN_MS,
    "PHYSICAL_CAMERA_SETTLE_MS": _CAMERA_SETTLE_MS,
    "USE_ARUCO_CROP": False,
    "ARUCO_DICT": "DICT_6X6_250",
    "ARUCO_OUTPUT_WIDTH": 720,
    "ARUCO_OUTPUT_HEIGHT": 1600,
    "ARUCO_CROP_TOP": 0.0,
    "ARUCO_CROP_BOTTOM": 0.0,
    "ARUCO_CROP_LEFT": 0.0,
    "ARUCO_CROP_RIGHT": 0.0,
    "USE_MANUAL_SCREEN_CROP": False,
    "MANUAL_SCREEN_CORNERS": None,
}
_CAMERA_ENV_KEYS: tuple[str, ...] = tuple(_CAMERA_ENV_DEFAULTS.keys())
_DOTENV_REFRESH_LOCK = threading.Lock()
_DOTENV_MTIMES: dict[Path, int | None] = {}
_DOTENV_LOADED_CAMERA_KEYS: set[str] = set()


class DeviceConfigRequest(BaseModel):
    """Request payload for ``POST /device``."""

    device_id: str = Field(..., min_length=1, description="ADB serial number or IP:port")


class DeviceConfigResponse(BaseModel):
    """Response payload for ``POST /device``."""

    ok: bool
    device_id: str
    screen_width: int
    screen_height: int
    message: str
    error: str | None = None


class TapRequest(BaseModel):
    """Request payload for ``POST /tap``."""

    nx: int = Field(..., ge=0, le=1000)
    ny: int = Field(..., ge=0, le=1000)
    times: int = Field(default=1, ge=1)
    delay_ms: int = Field(default=100, ge=0)


class TapPoint(BaseModel):
    """Single normalized point in a ``POST /tap-sequence`` request."""

    nx: int = Field(..., ge=0, le=1000)
    ny: int = Field(..., ge=0, le=1000)


class TapSequenceRequest(BaseModel):
    """Request payload for ``POST /tap-sequence``."""

    points: list[TapPoint] = Field(..., min_length=1)
    delay_ms: int = Field(default=50, ge=0)


class LongPressRequest(BaseModel):
    """Request payload for ``POST /long-press``."""

    nx: int = Field(..., ge=0, le=1000)
    ny: int = Field(..., ge=0, le=1000)
    duration_ms: int = Field(default=1000, ge=1)


class SwipeRequest(BaseModel):
    """Request payload for ``POST /swipe``."""

    start_nx: int = Field(..., ge=0, le=1000)
    start_ny: int = Field(..., ge=0, le=1000)
    end_nx: int = Field(..., ge=0, le=1000)
    end_ny: int = Field(..., ge=0, le=1000)
    duration_ms: int = Field(default=400, ge=1)


class InputTextRequest(BaseModel):
    """Request payload for ``POST /input-text``."""

    text: str = Field(..., min_length=1)


class FocusAndClearRequest(BaseModel):
    """Request payload for ``POST /focus-and-clear``."""

    nx: int = Field(..., ge=0, le=1000)
    ny: int = Field(..., ge=0, le=1000)


class EraseCharRequest(BaseModel):
    """Request payload for ``POST /erase-char``."""

    times: int = Field(default=1, ge=1)


class PressKeyRequest(BaseModel):
    """Request payload for ``POST /press-key``."""

    key: str = Field(..., min_length=1)


class TouchActionResponse(BaseModel):
    """Standard JSON response returned by all action endpoints."""

    ok: bool
    message: str
    error: str | None = None


class ScreenshotResponse(BaseModel):
    """Response payload for ``GET /screenshot``."""

    ok: bool
    image_base64: str | None = None
    screen_width: int = 0
    screen_height: int = 0
    message: str = ""
    error: str | None = None


async def _query_adb_screen_size(device_id: str) -> tuple[int, int]:
    """Queries ADB for the active screen resolution (Override or Physical size)."""
    adb_bin = find_adb() or "adb"
    cmd = [adb_bin]
    if device_id and device_id != "default":
        cmd.extend(["-s", device_id])
    cmd.extend(["shell", "wm", "size"])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    output = stdout.decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        err_msg = stderr.decode("utf-8", errors="replace").strip() or output
        raise RuntimeError(f"Failed to query screen size for '{device_id}': {err_msg}")

    matches = _WM_SIZE_PATTERN.findall(output)
    if not matches:
        raise RuntimeError(f"Could not parse 'wm size' output for '{device_id}': {output}")

    width_str, height_str = matches[-1]
    return int(width_str), int(height_str)


async def _capture_adb_screenshot(device_id: str) -> bytes:
    """Captures raw PNG screenshot bytes via ``adb exec-out screencap -p``."""
    adb_bin = find_adb() or "adb"
    cmd = [adb_bin]
    if device_id and device_id != "default":
        cmd.extend(["-s", device_id])
    cmd.extend(["exec-out", "screencap", "-p"])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
    except TimeoutError as exc:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()
        raise TimeoutError(f"Timed out capturing screenshot for '{device_id}'.") from exc

    if proc.returncode != 0:
        err_msg = stderr.decode("utf-8", errors="replace").strip() or (
            f"adb exited with status {proc.returncode}"
        )
        raise RuntimeError(f"Failed to capture screenshot for '{device_id}': {err_msg}")

    if not stdout:
        err_msg = stderr.decode("utf-8", errors="replace").strip() or "Empty screenshot output"
        raise RuntimeError(f"Failed to capture screenshot for '{device_id}': {err_msg}")

    return stdout


def _extract_image_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Extracts ``(width, height)`` from encoded image bytes, or ``None`` if unreadable."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
        if width > 0 and height > 0:
            return int(width), int(height)
    except (OSError, ValueError):
        return None
    return None


def _extract_frame_dimensions(frame: Any) -> tuple[int, int] | None:
    """Extracts ``(width, height)`` from an OpenCV image array if shape is valid."""
    shape = getattr(frame, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 2:
        height, width = shape[0], shape[1]
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            return width, height
    return None


def _camera_dotenv_candidates() -> list[Path]:
    """Returns unique candidate ``.env`` paths in precedence order (highest first)."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for raw_path in (Path.cwd() / ".env", get_env_file()):
        try:
            resolved = raw_path.resolve()
        except OSError:
            resolved = raw_path
        if resolved in seen:
            continue
        seen.add(resolved)
        candidates.append(resolved)
    return candidates


def _snapshot_dotenv_mtimes(candidates: list[Path]) -> dict[Path, int | None]:
    snapshot: dict[Path, int | None] = {}
    for path in candidates:
        try:
            snapshot[path] = path.stat().st_mtime_ns if path.is_file() else None
        except OSError:
            snapshot[path] = None
    return snapshot


def _init_dotenv_tracking() -> None:
    _DOTENV_MTIMES.clear()
    _DOTENV_MTIMES.update(_snapshot_dotenv_mtimes(_camera_dotenv_candidates()))
    for key in _CAMERA_ENV_KEYS:
        if key in os.environ and key not in PROCESS_ENV_KEYS:
            _DOTENV_LOADED_CAMERA_KEYS.add(key)


_init_dotenv_tracking()


def _refresh_camera_env_from_dotenv() -> None:
    """Hot-reloads camera flags when ``.env`` changes without restarting the server."""
    candidates = _camera_dotenv_candidates()
    current_mtimes = _snapshot_dotenv_mtimes(candidates)
    with _DOTENV_REFRESH_LOCK:
        if current_mtimes == _DOTENV_MTIMES:
            return
        _DOTENV_MTIMES.clear()
        _DOTENV_MTIMES.update(current_mtimes)

        merged: dict[str, str] = {}
        for path in reversed(candidates):
            if current_mtimes.get(path) is None:
                continue
            try:
                parsed = dotenv_values(path)
            except OSError:
                continue
            for key in _CAMERA_ENV_KEYS:
                val = parsed.get(key)
                if val is not None:
                    merged[key] = val

        for key in _CAMERA_ENV_KEYS:
            if key in PROCESS_ENV_KEYS:
                continue
            if key in merged:
                os.environ[key] = merged[key]
                _DOTENV_LOADED_CAMERA_KEYS.add(key)
                if not merged[key].strip().strip("\"'") and hasattr(settings, key):
                    setattr(settings, key, _CAMERA_ENV_DEFAULTS[key])
            elif key in _DOTENV_LOADED_CAMERA_KEYS:
                os.environ.pop(key, None)
                _DOTENV_LOADED_CAMERA_KEYS.discard(key)
                if hasattr(settings, key):
                    setattr(settings, key, _CAMERA_ENV_DEFAULTS[key])


def _use_physical_camera() -> bool:
    """Returns whether ``GET /screenshot`` should capture from a physical camera."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("USE_PHYSICAL_CAMERA")
    if raw is not None:
        return raw.strip().strip("\"'").lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "USE_PHYSICAL_CAMERA", False))


def _physical_camera_index() -> int:
    """Returns the OpenCV camera index for physical camera screenshot capture."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_INDEX")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                index = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_INDEX={raw!r}; expected a non-negative integer."
                ) from exc
            if index < 0:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_INDEX={index}; expected a non-negative integer."
                )
            return index
    index = int(getattr(settings, "PHYSICAL_CAMERA_INDEX", 0))
    if index < 0:
        raise ValueError(f"Invalid PHYSICAL_CAMERA_INDEX={index}; expected a non-negative integer.")
    return index


def _physical_camera_rotation() -> int:
    """Returns the clockwise pre-ArUco rotation angle (0, 90, 180, or 270 degrees)."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_ROTATION")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                angle = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_ROTATION={raw!r}; "
                    "expected one of 0, 90, 180, or 270 degrees."
                ) from exc
            if angle not in VALID_PHYSICAL_CAMERA_ROTATIONS:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_ROTATION={angle}; "
                    "expected one of 0, 90, 180, or 270 degrees."
                )
            return angle
    configured = getattr(settings, "PHYSICAL_CAMERA_ROTATION", 0)
    if isinstance(configured, bool):
        raise ValueError(
            "Invalid PHYSICAL_CAMERA_ROTATION; expected one of 0, 90, 180, or 270 degrees."
        )
    try:
        angle = int(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={configured!r}; "
            "expected one of 0, 90, 180, or 270 degrees."
        ) from exc
    if angle not in VALID_PHYSICAL_CAMERA_ROTATIONS:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={angle}; "
            "expected one of 0, 90, 180, or 270 degrees."
        )
    return angle


def _rotate_frame_clockwise(frame: Any, degrees: int) -> Any:
    """Rotates a camera frame clockwise by 0, 90, 180, or 270 degrees."""
    if isinstance(degrees, bool) or degrees not in VALID_PHYSICAL_CAMERA_ROTATIONS:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={degrees!r}; "
            "expected one of 0, 90, 180, or 270 degrees."
        )
    if degrees == 0:
        return frame
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


@dataclass(frozen=True)
class _PhysicalCameraCaptureConfig:
    """Optional OpenCV VideoCapture properties requested for physical camera capture."""

    width: int | None = None
    height: int | None = None
    fps: int | None = None
    fourcc: str | None = None

    @property
    def is_configured(self) -> bool:
        return (
            self.width is not None
            or self.height is not None
            or self.fps is not None
            or self.fourcc is not None
        )


def _read_optional_positive_camera_int(key: str) -> int | None:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if not cleaned:
            return None
        try:
            value = int(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid {key}={raw!r}; expected a positive integer.") from exc
        if value <= 0:
            raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
        return value
    configured = getattr(settings, key, None)
    if configured is None:
        return None
    if isinstance(configured, bool):
        raise ValueError(f"Invalid {key}; expected a positive integer.")
    try:
        value = int(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {key}={configured!r}; expected a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
    return value


def _read_optional_camera_fourcc() -> str | None:
    raw = os.environ.get("PHYSICAL_CAMERA_FOURCC")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if not cleaned:
            return None
        if len(cleaned) != 4 or not cleaned.isascii():
            raise ValueError(
                f"Invalid PHYSICAL_CAMERA_FOURCC={raw!r}; "
                "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
            )
        return cleaned
    configured = getattr(settings, "PHYSICAL_CAMERA_FOURCC", None)
    if configured is None:
        return None
    if not isinstance(configured, str):
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_FOURCC={configured!r}; "
            "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
        )
    cleaned = configured.strip().strip("\"'")
    if not cleaned:
        return None
    if len(cleaned) != 4 or not cleaned.isascii():
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_FOURCC={configured!r}; "
            "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
        )
    return cleaned


def _physical_camera_capture_config() -> _PhysicalCameraCaptureConfig:
    """Resolves optional physical camera capture resolution, FPS, and FOURCC from env/settings."""
    _refresh_camera_env_from_dotenv()
    return _PhysicalCameraCaptureConfig(
        width=_read_optional_positive_camera_int("PHYSICAL_CAMERA_WIDTH"),
        height=_read_optional_positive_camera_int("PHYSICAL_CAMERA_HEIGHT"),
        fps=_read_optional_positive_camera_int("PHYSICAL_CAMERA_FPS"),
        fourcc=_read_optional_camera_fourcc(),
    )


def _safe_cap_get_number(cap: Any, prop_id: int) -> float | None:
    try:
        val = cap.get(prop_id)
    except (cv2.error, AttributeError, TypeError, ValueError):
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _decode_fourcc(value: float | None) -> str | None:
    if value is None:
        return None
    code = int(round(value))
    if code <= 0:
        return None
    chars = [chr((code >> (8 * idx)) & 0xFF) for idx in range(4)]
    if all(32 <= ord(ch) <= 126 for ch in chars):
        return "".join(chars)
    return None


def _format_capture_summary(
    width: int | None,
    height: int | None,
    fps: int | float | None,
    fourcc: str | None,
) -> str:
    if width is not None and height is not None:
        res = f"{width}x{height}"
    elif width is not None:
        res = f"width={width}"
    elif height is not None:
        res = f"height={height}"
    else:
        res = ""

    if fps is not None:
        fps_display: int | float = (
            int(fps) if isinstance(fps, int) or float(fps).is_integer() else fps
        )
        res = f"{res}@{fps_display}fps" if res else f"{fps_display}fps"

    parts = [res] if res else []
    if fourcc:
        parts.append(f"fourcc={fourcc}")
    return " ".join(parts) if parts else "unknown"


def _apply_camera_capture_config(
    cap: Any,
    capture_config: _PhysicalCameraCaptureConfig,
    *,
    camera_index: int,
    backend_name: str,
) -> None:
    """Applies optional FOURCC, resolution, and FPS settings and logs negotiated values."""
    if not capture_config.is_configured:
        return

    prop_steps: list[tuple[str, int, int | float]] = []
    if capture_config.fourcc is not None:
        try:
            fourcc_code = cv2.VideoWriter_fourcc(*capture_config.fourcc)
        except (cv2.error, AttributeError, TypeError, ValueError) as exc:
            logger.warning(
                f"Failed to encode PHYSICAL_CAMERA_FOURCC={capture_config.fourcc!r} "
                f"(index {camera_index}, backend {backend_name}): {exc}"
            )
        else:
            prop_steps.append(("CAP_PROP_FOURCC", cv2.CAP_PROP_FOURCC, fourcc_code))
    if capture_config.width is not None:
        prop_steps.append(("CAP_PROP_FRAME_WIDTH", cv2.CAP_PROP_FRAME_WIDTH, capture_config.width))
    if capture_config.height is not None:
        prop_steps.append(
            ("CAP_PROP_FRAME_HEIGHT", cv2.CAP_PROP_FRAME_HEIGHT, capture_config.height)
        )
    if capture_config.fps is not None:
        prop_steps.append(("CAP_PROP_FPS", cv2.CAP_PROP_FPS, capture_config.fps))

    for prop_name, prop_id, prop_value in prop_steps:
        try:
            cap.set(prop_id, prop_value)
        except (cv2.error, AttributeError, TypeError, ValueError) as exc:
            logger.warning(
                f"Failed to set {prop_name}={prop_value!r} on physical camera "
                f"(index {camera_index}, backend {backend_name}): {exc}"
            )

    raw_width = _safe_cap_get_number(cap, cv2.CAP_PROP_FRAME_WIDTH)
    raw_height = _safe_cap_get_number(cap, cv2.CAP_PROP_FRAME_HEIGHT)
    raw_fps = _safe_cap_get_number(cap, cv2.CAP_PROP_FPS)
    neg_width = int(round(raw_width)) if raw_width is not None and raw_width > 0 else None
    neg_height = int(round(raw_height)) if raw_height is not None and raw_height > 0 else None
    neg_fps = round(raw_fps, 2) if raw_fps is not None and raw_fps > 0 else None
    neg_fourcc = _decode_fourcc(_safe_cap_get_number(cap, cv2.CAP_PROP_FOURCC))

    requested_desc = _format_capture_summary(
        capture_config.width,
        capture_config.height,
        capture_config.fps,
        capture_config.fourcc,
    )
    negotiated_desc = _format_capture_summary(neg_width, neg_height, neg_fps, neg_fourcc)
    logger.info(
        f"Physical camera (index {camera_index}, backend {backend_name}) capture configured: "
        f"requested={requested_desc}, negotiated={negotiated_desc}"
    )


def _use_aruco_crop() -> bool:
    """Returns whether ``GET /screenshot`` should rectify and crop via ArUco markers."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("USE_ARUCO_CROP")
    if raw is not None:
        return raw.strip().strip("\"'").lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "USE_ARUCO_CROP", False))


def _use_manual_screen_crop() -> bool:
    """Returns whether ``GET /screenshot`` should apply manual 4-corner screen crop."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("USE_MANUAL_SCREEN_CROP")
    if raw is not None:
        return raw.strip().strip("\"'").lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "USE_MANUAL_SCREEN_CROP", False))


def _read_optional_manual_screen_corners() -> str | None:
    raw = os.environ.get("MANUAL_SCREEN_CORNERS")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        return cleaned or None
    configured = getattr(settings, "MANUAL_SCREEN_CORNERS", None)
    if configured is None:
        return None
    if not isinstance(configured, str):
        raise ValueError(
            f"Invalid MANUAL_SCREEN_CORNERS={configured!r}; "
            "expected 'x1,y1;x2,y2;x3,y3;x4,y4' in TL,TR,BR,BL order."
        )
    cleaned = configured.strip().strip("\"'")
    return cleaned or None


def _read_env_or_setting_str(key: str, default: str) -> str:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            return cleaned
    val = getattr(settings, key, default)
    cleaned_val = str(val).strip().strip("\"'")
    return cleaned_val or default


def _read_env_or_setting_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                value = int(cleaned)
            except ValueError as exc:
                raise ValueError(f"Invalid {key}={raw!r}; expected a positive integer.") from exc
            if value <= 0:
                raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
            return value
    value = int(getattr(settings, key, default))
    if value <= 0:
        raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
    return value


def _read_env_or_setting_margin(key: str, default: float = 0.0) -> float:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                value = float(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {key}={raw!r}; expected a float between 0.0 and 0.45."
                ) from exc
            return value
    return float(getattr(settings, key, default))


def _camera_flush_frames() -> int:
    """Returns the number of buffered frames to flush on the persistent camera handle."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_FLUSH_FRAMES")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                return max(1, min(30, int(cleaned)))
            except ValueError:
                pass
    configured = int(getattr(settings, "PHYSICAL_CAMERA_FLUSH_FRAMES", _CAMERA_FLUSH_FRAMES))
    return max(1, min(30, configured))


def _physical_camera_settle_ms() -> int:
    """Returns the post-action settle delay (ms) before physical camera frame capture."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_SETTLE_MS")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                return max(0, int(cleaned))
            except ValueError:
                pass
    return max(0, int(getattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", _CAMERA_SETTLE_MS)))


def _physical_camera_drain_ms() -> int:
    """Returns the post-settle continuous read() drain duration (ms) for persistent capture."""
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_DRAIN_MS")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                return max(0, int(cleaned))
            except ValueError:
                pass
    return max(0, int(getattr(settings, "PHYSICAL_CAMERA_DRAIN_MS", _CAMERA_DRAIN_MS)))


def _camera_min_drain_reads(flush_frames: int | None = None) -> int:
    """Returns the minimum number of full read() calls to drain from a persistent handle."""
    resolved = _camera_flush_frames() if flush_frames is None else max(1, int(flush_frames))
    return max(_MIN_DRAIN_READS, resolved // 2)


def _is_valid_camera_frame(ret: Any, candidate: Any) -> bool:
    """Returns whether an OpenCV VideoCapture read() returned a non-empty frame."""
    if not ret or candidate is None:
        return False
    size = getattr(candidate, "size", 1)
    return not (isinstance(size, int) and size <= 0)


def _drain_persistent_camera_locked(
    cap: Any,
    min_reads: int,
    drain_ms: int,
    deadline: float,
) -> bool:
    """Time-bounded full-read() drain to clear stale DirectShow/MSMF ring-buffer frames."""
    target_reads = max(1, int(min_reads))
    drain_s = max(0, int(drain_ms)) / 1000.0
    drain_start = time.monotonic()
    reads_done = 0

    while True:
        now = time.monotonic()
        if now >= deadline:
            return False
        read_start = now
        ret, candidate = cap.read()
        if not _is_valid_camera_frame(ret, candidate):
            return False
        reads_done += 1
        after = time.monotonic()
        elapsed = after - drain_start
        # Never abort early on >25ms per-frame latency: drain both min_reads and drain_ms.
        if reads_done >= target_reads and elapsed >= drain_s:
            return True
        if reads_done >= max(target_reads, _CAMERA_FLUSH_FRAMES) and (after - read_start) < 0.001:
            remaining = min(0.01, drain_s - elapsed, deadline - after)
            if remaining > 0:
                time.sleep(remaining)


def _aruco_crop_config() -> ArucoCropConfig:
    """Resolves validated ArUco rectification and crop config from env and settings."""
    _refresh_camera_env_from_dotenv()
    dict_name = _read_env_or_setting_str("ARUCO_DICT", "DICT_6X6_250")
    canonical_dict, _ = resolve_aruco_dictionary(dict_name)
    return ArucoCropConfig(
        dict_name=canonical_dict,
        output_width=_read_env_or_setting_int("ARUCO_OUTPUT_WIDTH", 720),
        output_height=_read_env_or_setting_int("ARUCO_OUTPUT_HEIGHT", 1600),
        crop_top=_read_env_or_setting_margin("ARUCO_CROP_TOP", 0.0),
        crop_bottom=_read_env_or_setting_margin("ARUCO_CROP_BOTTOM", 0.0),
        crop_left=_read_env_or_setting_margin("ARUCO_CROP_LEFT", 0.0),
        crop_right=_read_env_or_setting_margin("ARUCO_CROP_RIGHT", 0.0),
    )


def _manual_screen_crop_config() -> ManualScreenCropConfig:
    """Resolves validated manual 4-corner screen crop config from env and settings."""
    _refresh_camera_env_from_dotenv()
    raw_corners = _read_optional_manual_screen_corners()
    if raw_corners is None:
        raise ValueError(
            "MANUAL_SCREEN_CORNERS is not set while USE_MANUAL_SCREEN_CROP=true. "
            "Run scripts/calibrate_screen_corners.py to calibrate and set "
            "MANUAL_SCREEN_CORNERS in .env."
        )
    corners = parse_manual_screen_corners(raw_corners)
    return ManualScreenCropConfig(
        corners=corners,
        output_width=_read_env_or_setting_int("ARUCO_OUTPUT_WIDTH", 720),
        output_height=_read_env_or_setting_int("ARUCO_OUTPUT_HEIGHT", 1600),
    )


def _camera_capture_backends() -> list[tuple[str, int | None]]:
    """Returns ordered OpenCV VideoCapture backends to try on the current platform."""
    if sys.platform == "win32":
        backends: list[tuple[str, int | None]] = []
        for name, attr in (("DSHOW", "CAP_DSHOW"), ("MSMF", "CAP_MSMF")):
            flag = getattr(cv2, attr, None)
            if isinstance(flag, int):
                backends.append((name, flag))
        if backends:
            return backends
    return [("DEFAULT", None)]


def _open_video_capture(camera_index: int, backend: int | None) -> Any:
    if backend is None:
        return cv2.VideoCapture(camera_index)
    return cv2.VideoCapture(camera_index, backend)


def _release_persistent_camera_locked() -> None:
    """Releases the cached OpenCV VideoCapture handle (caller holds ``_CAMERA_CAPTURE_LOCK``)."""
    global _PERSISTENT_CAMERA_CAP, _PERSISTENT_CAMERA_INDEX, _PERSISTENT_CAMERA_BACKEND
    global _PERSISTENT_CAMERA_CAPTURE_CONFIG, _LAST_CAMERA_ROTATION
    cap = _PERSISTENT_CAMERA_CAP
    _PERSISTENT_CAMERA_CAP = None
    _PERSISTENT_CAMERA_INDEX = None
    _PERSISTENT_CAMERA_BACKEND = None
    _PERSISTENT_CAMERA_CAPTURE_CONFIG = None
    _LAST_CAMERA_ROTATION = None
    _ARUCO_CROPPER.clear()
    if cap is not None:
        try:
            cap.release()
        except (cv2.error, RuntimeError, OSError) as exc:
            logger.warning(f"Failed to release persistent camera handle cleanly: {exc}")


def reset_aruco_homography_cache() -> None:
    """Clears the cached ArUco perspective transform matrix."""
    _ARUCO_CROPPER.clear()


def close_physical_camera() -> None:
    """Thread-safely releases any persistent physical camera VideoCapture handle."""
    if not _CAMERA_CAPTURE_LOCK.acquire(timeout=10.0):
        logger.warning("Timed out waiting for camera lock while closing persistent camera handle.")
        return
    try:
        _release_persistent_camera_locked()
    finally:
        _CAMERA_CAPTURE_LOCK.release()


atexit.register(close_physical_camera)


def _capture_camera_frame_sync(
    camera_index: int = 0,
    aruco_config: ArucoCropConfig | None = None,
    rotation: int = 0,
    capture_config: _PhysicalCameraCaptureConfig | None = None,
    manual_crop_config: ManualScreenCropConfig | None = None,
) -> tuple[bytes, tuple[int, int] | None]:
    """Captures a single frame from the physical camera and encodes it as JPEG bytes."""
    global _PERSISTENT_CAMERA_CAP, _PERSISTENT_CAMERA_INDEX, _PERSISTENT_CAMERA_BACKEND
    global _PERSISTENT_CAMERA_CAPTURE_CONFIG, _LAST_CAMERA_ROTATION
    effective_capture_config = (
        capture_config if capture_config is not None else _PhysicalCameraCaptureConfig()
    )
    if isinstance(rotation, bool) or rotation not in VALID_PHYSICAL_CAMERA_ROTATIONS:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={rotation!r}; "
            "expected one of 0, 90, 180, or 270 degrees."
        )
    if not _CAMERA_CAPTURE_LOCK.acquire(timeout=10.0):
        raise TimeoutError(
            f"Physical camera (index {camera_index}) is busy; timed out waiting for camera lock."
        )

    backends = _camera_capture_backends()
    tried_backends: list[str] = []
    opened_any = False
    frame: Any = None
    max_attempts = 2
    deadline = time.monotonic() + 8.0

    try:
        drain_ms = _physical_camera_drain_ms()
        min_drain_reads = _camera_min_drain_reads()
        deadline = time.monotonic() + max(8.0, (drain_ms / 1000.0) + 5.0)

        if _LAST_CAMERA_ROTATION is not None and _LAST_CAMERA_ROTATION != rotation:
            logger.info(
                f"Physical camera rotation changed ({_LAST_CAMERA_ROTATION} -> {rotation}); "
                "clearing cached ArUco homography."
            )
            _ARUCO_CROPPER.clear()

        if _PERSISTENT_CAMERA_CAP is not None and _PERSISTENT_CAMERA_INDEX != camera_index:
            logger.info(
                f"Physical camera index changed ({_PERSISTENT_CAMERA_INDEX} -> {camera_index}); "
                "reopening camera handle."
            )
            _release_persistent_camera_locked()

        if (
            _PERSISTENT_CAMERA_CAP is not None
            and _PERSISTENT_CAMERA_CAPTURE_CONFIG != effective_capture_config
        ):
            logger.info("Physical camera capture settings changed; reopening camera handle.")
            _release_persistent_camera_locked()

        if _PERSISTENT_CAMERA_CAP is not None:
            reused_cap = _PERSISTENT_CAMERA_CAP
            reused_backend = _PERSISTENT_CAMERA_BACKEND or "UNKNOWN"
            try:
                if reused_cap.isOpened():
                    opened_any = True
                    if reused_backend not in tried_backends:
                        tried_backends.append(reused_backend)
                    if _drain_persistent_camera_locked(
                        reused_cap,
                        min_reads=min_drain_reads,
                        drain_ms=drain_ms,
                        deadline=deadline,
                    ):
                        ret, candidate = reused_cap.read()
                        if _is_valid_camera_frame(ret, candidate):
                            frame = candidate
            except (cv2.error, RuntimeError, OSError) as exc:
                logger.warning(
                    f"Persistent camera handle read failed (index {camera_index}, "
                    f"backend {reused_backend}): {exc}"
                )
            if frame is None:
                logger.warning(
                    f"Physical camera frame read failed on persistent handle (index "
                    f"{camera_index}); releasing and reopening."
                )
                _release_persistent_camera_locked()

        if frame is None:
            for attempt in range(max_attempts):
                if attempt > 0:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.25)
                for backend_name, backend_flag in backends:
                    if attempt > 0 and time.monotonic() >= deadline:
                        break
                    if backend_name not in tried_backends:
                        tried_backends.append(backend_name)
                    cap = None
                    keep_open = False
                    try:
                        cap = _open_video_capture(camera_index, backend_flag)
                        if cap is None or not cap.isOpened():
                            continue
                        opened_any = True
                        try:
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        except (cv2.error, AttributeError, TypeError, ValueError):
                            pass
                        _apply_camera_capture_config(
                            cap,
                            effective_capture_config,
                            camera_index=camera_index,
                            backend_name=backend_name,
                        )

                        warmup_frames = 1 if backend_name == "MSMF" else _CAMERA_WARMUP_FRAMES
                        backend_stalled = False
                        for _ in range(warmup_frames):
                            if time.monotonic() >= deadline:
                                backend_stalled = True
                                break
                            grab_start = time.monotonic()
                            if cap.grab():
                                continue
                            if backend_name == "MSMF" or (time.monotonic() - grab_start) >= 1.0:
                                backend_stalled = True
                                break
                            time.sleep(0.05)
                        if backend_stalled:
                            continue

                        max_reads = 1 if backend_name == "MSMF" else 3
                        for read_idx in range(max_reads):
                            read_start = time.monotonic()
                            ret, candidate = cap.read()
                            if ret and candidate is not None and getattr(candidate, "size", 1) > 0:
                                frame = candidate
                                _PERSISTENT_CAMERA_CAP = cap
                                _PERSISTENT_CAMERA_INDEX = camera_index
                                _PERSISTENT_CAMERA_BACKEND = backend_name
                                _PERSISTENT_CAMERA_CAPTURE_CONFIG = effective_capture_config
                                keep_open = True
                                break
                            if (
                                (time.monotonic() - read_start) >= 1.0
                                or time.monotonic() >= deadline
                            ):
                                break
                            if read_idx + 1 < max_reads:
                                time.sleep(0.05)
                        if frame is not None:
                            break
                    finally:
                        if cap is not None and not keep_open:
                            cap.release()
                if frame is not None:
                    break
        if frame is not None:
            _LAST_CAMERA_ROTATION = rotation
    finally:
        _CAMERA_CAPTURE_LOCK.release()

    if frame is None:
        backends_desc = ", ".join(tried_backends)
        if opened_any:
            raise RuntimeError(
                f"Physical camera (index {camera_index}) opened but failed to capture a frame "
                f"(tried backends: {backends_desc}); another application (e.g., LogiTune, "
                "Teams, or Windows Camera) may be holding the camera exclusively."
            )
        raise RuntimeError(
            f"Physical camera (index {camera_index}) is disconnected, unavailable, or busy "
            f"(tried backends: {backends_desc})."
        )

    frame = _rotate_frame_clockwise(frame, rotation)

    if aruco_config is not None:
        crop_result = _ARUCO_CROPPER.process_frame(
            frame,
            aruco_config,
            camera_index=camera_index,
        )
        frame = crop_result.image
    elif manual_crop_config is not None:
        manual_result = apply_manual_screen_crop(frame, manual_crop_config)
        frame = manual_result.image

    encoded, buffer = cv2.imencode(".jpg", frame)
    if not encoded or buffer is None:
        raise RuntimeError(
            f"Failed to encode frame from physical camera (index {camera_index}) as JPEG."
        )

    jpeg_bytes = buffer.tobytes() if hasattr(buffer, "tobytes") else bytes(buffer)
    if not jpeg_bytes:
        raise RuntimeError(
            f"Encoded JPEG payload from physical camera (index {camera_index}) is empty."
        )

    dims = _extract_image_dimensions(jpeg_bytes) or _extract_frame_dimensions(frame)
    return jpeg_bytes, dims


async def _capture_camera_screenshot(
    camera_index: int = 0,
    aruco_config: ArucoCropConfig | None = None,
    rotation: int = 0,
    capture_config: _PhysicalCameraCaptureConfig | None = None,
    manual_crop_config: ManualScreenCropConfig | None = None,
) -> tuple[bytes, tuple[int, int] | None]:
    """Captures a single JPEG frame from the physical camera without blocking the event loop."""
    timeout_s = max(15.0, (_physical_camera_drain_ms() / 1000.0) + 10.0)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _capture_camera_frame_sync,
                camera_index,
                aruco_config,
                rotation,
                capture_config,
                manual_crop_config,
            ),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        raise TimeoutError(
            f"Timed out capturing screenshot from physical camera (index {camera_index})."
        ) from exc


def _build_context(
    device_id: str | None = None,
    width: int = 1080,
    height: int = 2400,
) -> ArtemisContext:
    serial = (
        device_id
        or os.environ.get("ADB_DEVICE_SERIAL")
        or getattr(settings, "ADB_DEVICE_SERIAL", None)
        or "default"
    )
    return ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id=str(serial),
            device_width=width,
            device_height=height,
        ),
    )


def _action_result_to_response(res: ActionResult) -> JSONResponse:
    if not res.ok:
        logger.error(f"Touch API action '{res.action}' failed: {res.detail or res.message}")
    body = TouchActionResponse(
        ok=res.ok,
        message=res.message,
        error=None if res.ok else (res.detail or res.message),
    )
    status_code = 200 if res.ok else 500
    return JSONResponse(body.model_dump(), status_code=status_code)


def _validation_error_response(exc: BaseException) -> JSONResponse:
    return JSONResponse(
        TouchActionResponse(ok=False, message=str(exc), error=str(exc)).model_dump(),
        status_code=422,
    )


def create_touch_api_app(
    actuator: AdbActuator | None = None,
    controller: UnifiedMobileController | None = None,
    ctx: ArtemisContext | None = None,
) -> Starlette:
    """Creates an ASGI application serving the ADB-backed touch and input routes."""
    state_holder: dict[str, Any] = {
        "actuator": actuator,
        "controller": controller,
        "ctx": ctx,
        "last_action_mono": 0.0,
    }

    async def _get_actuator() -> AdbActuator:
        act = state_holder["actuator"]
        if act is None:
            runtime_ctx = state_holder["ctx"]
            if runtime_ctx is None:
                default_serial = (
                    os.environ.get("ADB_DEVICE_SERIAL")
                    or getattr(settings, "ADB_DEVICE_SERIAL", None)
                    or "default"
                )
                try:
                    w, h = await _query_adb_screen_size(str(default_serial))
                except (RuntimeError, OSError, ValueError) as exc:
                    logger.error(
                        f"Touch API could not query target device '{default_serial}': {exc}"
                    )
                    raise RuntimeError(
                        f"Touch API target device '{default_serial}' is unavailable: {exc}"
                    ) from exc
                runtime_ctx = _build_context(device_id=str(default_serial), width=w, height=h)
                state_holder["ctx"] = runtime_ctx

            act = AdbActuator(
                runtime_ctx,
                controller=state_holder["controller"],
                enforce_non_invasive=False,
            )
            state_holder["actuator"] = act

        act_ctx = getattr(act, "ctx", None)
        act_device = getattr(act_ctx, "device", None) if act_ctx is not None else None
        if act_device is None:
            raise RuntimeError("Touch API target device context is not initialized.")
        return act

    def _mark_action_and_respond(res: ActionResult) -> JSONResponse:
        if res.ok:
            state_holder["last_action_mono"] = time.monotonic()
        return _action_result_to_response(res)

    def _action_exception_response(path: str, exc: BaseException) -> JSONResponse:
        logger.error(f"Touch API POST {path} failed: {exc}")
        return JSONResponse(
            TouchActionResponse(ok=False, message=str(exc), error=str(exc)).model_dump(),
            status_code=500,
        )

    async def health_endpoint(_request: Request) -> JSONResponse:
        current_ctx: ArtemisContext | None = state_holder.get("ctx")
        device_info = None
        if current_ctx and current_ctx.device:
            device_info = {
                "device_id": current_ctx.device.device_id,
                "screen_width": current_ctx.device.device_width,
                "screen_height": current_ctx.device.device_height,
            }
        use_camera = _use_physical_camera()
        camera_index: int | None = None
        camera_rotation: int | None = None
        if use_camera:
            try:
                camera_index = _physical_camera_index()
            except ValueError:
                camera_index = None
            try:
                camera_rotation = _physical_camera_rotation()
            except ValueError:
                camera_rotation = None
        use_aruco = _use_aruco_crop() if use_camera else False
        aruco_dict: str | None = None
        if use_aruco:
            try:
                aruco_dict = _aruco_crop_config().dict_name
            except ValueError:
                aruco_dict = None
        use_manual_crop = (not use_aruco and _use_manual_screen_crop()) if use_camera else False
        manual_corners_configured = False
        if use_manual_crop:
            try:
                _manual_screen_crop_config()
                manual_corners_configured = True
            except ValueError:
                manual_corners_configured = False
        return JSONResponse(
            {
                "status": "ok",
                "service": "artemis-touch-api",
                "device": device_info,
                "screenshot_source": "physical_camera" if use_camera else "adb",
                "physical_camera_index": camera_index,
                "physical_camera_rotation": camera_rotation,
                "aruco_crop_enabled": use_aruco,
                "aruco_dict": aruco_dict,
                "aruco_homography_cached": (
                    _ARUCO_CROPPER.has_cached_homography if use_aruco else False
                ),
                "manual_screen_crop_enabled": use_manual_crop,
                "manual_screen_corners_configured": manual_corners_configured,
            }
        )

    def _resolve_device_info(override_device_id: str | None = None) -> tuple[str, int, int]:
        current_ctx: ArtemisContext | None = state_holder.get("ctx")
        if current_ctx is None:
            current_ctx = getattr(state_holder.get("actuator"), "ctx", None)

        width = 1080
        height = 2400
        ctx_serial: str | None = None
        if current_ctx and current_ctx.device:
            ctx_serial = current_ctx.device.device_id
            width = current_ctx.device.device_width or width
            height = current_ctx.device.device_height or height

        serial = (
            override_device_id
            or ctx_serial
            or os.environ.get("ADB_DEVICE_SERIAL")
            or getattr(settings, "ADB_DEVICE_SERIAL", None)
            or "default"
        )
        return str(serial), int(width), int(height)

    def _screenshot_error_response(message: str, exc: BaseException) -> JSONResponse:
        body = ScreenshotResponse(
            ok=False,
            image_base64=None,
            screen_width=0,
            screen_height=0,
            message=message,
            error=str(exc),
        )
        return JSONResponse(body.model_dump(), status_code=500)

    async def screenshot_endpoint(request: Request) -> JSONResponse:
        query_device_id = request.query_params.get("device_id")
        device_id, fallback_w, fallback_h = _resolve_device_info(query_device_id)

        if _use_physical_camera():
            settle_s = _physical_camera_settle_ms() / 1000.0
            last_action_mono = float(state_holder.get("last_action_mono") or 0.0)
            if settle_s > 0 and last_action_mono > 0:
                remaining = settle_s - (time.monotonic() - last_action_mono)
                if remaining > 0:
                    await asyncio.sleep(remaining)
            try:
                camera_index = _physical_camera_index()
                camera_rotation = _physical_camera_rotation()
                capture_config = _physical_camera_capture_config()
                use_aruco = _use_aruco_crop()
                aruco_config = _aruco_crop_config() if use_aruco else None
                manual_crop_config = (
                    _manual_screen_crop_config()
                    if (not use_aruco and _use_manual_screen_crop())
                    else None
                )
                raw_bytes, dims = await _capture_camera_screenshot(
                    camera_index=camera_index,
                    aruco_config=aruco_config,
                    rotation=camera_rotation,
                    capture_config=capture_config,
                    manual_crop_config=manual_crop_config,
                )
            except (cv2.error, RuntimeError, OSError, ValueError, TimeoutError) as exc:
                logger.error(f"GET /screenshot (physical camera) failed: {exc}")
                return _screenshot_error_response(
                    "Failed to capture screenshot from physical camera.", exc
                )

            width, height = dims if dims is not None else (fallback_w, fallback_h)
            rot_suffix = f", rot {camera_rotation}deg" if camera_rotation else ""
            if aruco_config is not None:
                message = (
                    f"Captured ArUco-rectified physical camera screenshot ({width}x{height}, "
                    f"index {camera_index}{rot_suffix}, dict {aruco_config.dict_name})."
                )
            elif manual_crop_config is not None:
                message = (
                    f"Captured manually cropped physical camera screenshot ({width}x{height}, "
                    f"index {camera_index}{rot_suffix})."
                )
            else:
                message = (
                    f"Captured physical camera screenshot ({width}x{height}, "
                    f"index {camera_index}{rot_suffix})."
                )
        else:
            if _PERSISTENT_CAMERA_CAP is not None:
                await asyncio.to_thread(close_physical_camera)
            try:
                raw_bytes = await _capture_adb_screenshot(device_id)
            except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
                logger.error(f"GET /screenshot failed for '{device_id}': {exc}")
                return _screenshot_error_response(
                    f"Failed to capture screenshot for '{device_id}'.", exc
                )

            dims = _extract_image_dimensions(raw_bytes)
            width, height = dims if dims is not None else (fallback_w, fallback_h)

            current_ctx: ArtemisContext | None = state_holder.get("ctx")
            if dims is not None and current_ctx and current_ctx.device and not query_device_id:
                current_ctx.device.device_width = width
                current_ctx.device.device_height = height
            message = f"Captured screenshot ({width}x{height})."

        image_b64 = base64.b64encode(raw_bytes).decode("ascii")
        body = ScreenshotResponse(
            ok=True,
            image_base64=image_b64,
            screen_width=width,
            screen_height=height,
            message=message,
        )
        return JSONResponse(body.model_dump(), status_code=200)

    async def set_device_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = DeviceConfigRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)

        try:
            width, height = await _query_adb_screen_size(req.device_id)
        except (RuntimeError, OSError, ValueError) as exc:
            body = DeviceConfigResponse(
                ok=False,
                device_id=req.device_id,
                screen_width=0,
                screen_height=0,
                message=f"Failed to query device '{req.device_id}'.",
                error=str(exc),
            )
            return JSONResponse(body.model_dump(), status_code=500)

        new_ctx = _build_context(device_id=req.device_id, width=width, height=height)
        state_holder["ctx"] = new_ctx

        act: AdbActuator | None = state_holder["actuator"]
        if act is not None:
            act.ctx = new_ctx
            if hasattr(act, "controller") and act.controller is not None:
                act.controller.ctx = new_ctx
        else:
            state_holder["actuator"] = AdbActuator(
                new_ctx,
                controller=state_holder["controller"],
                enforce_non_invasive=False,
            )

        body = DeviceConfigResponse(
            ok=True,
            device_id=req.device_id,
            screen_width=width,
            screen_height=height,
            message=f"Device configured: {req.device_id} ({width}x{height}).",
        )
        return JSONResponse(body.model_dump(), status_code=200)

    async def tap_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = TapRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.click(req.nx, req.ny, times=req.times, delay_ms=req.delay_ms)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def tap_sequence_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = TapSequenceRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            points = [(pt.nx, pt.ny) for pt in req.points]
            res = await act.click_sequence(points, delay_ms=req.delay_ms)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def long_press_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = LongPressRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.long_press(req.nx, req.ny, duration_ms=req.duration_ms)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def swipe_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = SwipeRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.swipe(
                start=(req.start_nx, req.start_ny),
                end=(req.end_nx, req.end_ny),
                duration_ms=req.duration_ms,
            )
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def input_text_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = InputTextRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.input_text(req.text)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def focus_and_clear_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = FocusAndClearRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.focus_and_clear_text(req.nx, req.ny)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def erase_char_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json() if await request.body() else {}
            req = EraseCharRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = ActionResult.success(action="erase_one_char", message="No characters erased.")
            for _ in range(req.times):
                res = await act.erase_one_char()
                if not res.ok:
                    break
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    async def press_key_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            req = PressKeyRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _validation_error_response(exc)
        try:
            act = await _get_actuator()
            res = await act.press_key(req.key)
            return _mark_action_and_respond(res)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            return _action_exception_response(request.url.path, exc)

    routes = [
        Route("/", health_endpoint, methods=["GET"]),
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/device", set_device_endpoint, methods=["POST"]),
        Route("/screenshot", screenshot_endpoint, methods=["GET"]),
        Route("/tap", tap_endpoint, methods=["POST"]),
        Route("/tap-sequence", tap_sequence_endpoint, methods=["POST"]),
        Route("/long-press", long_press_endpoint, methods=["POST"]),
        Route("/swipe", swipe_endpoint, methods=["POST"]),
        Route("/input-text", input_text_endpoint, methods=["POST"]),
        Route("/focus-and-clear", focus_and_clear_endpoint, methods=["POST"]),
        Route("/erase-char", erase_char_endpoint, methods=["POST"]),
        Route("/press-key", press_key_endpoint, methods=["POST"]),
        Route("/key", press_key_endpoint, methods=["POST"]),
    ]

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(close_physical_camera)

    return Starlette(routes=routes, lifespan=_lifespan)


app = create_touch_api_app()


def main() -> None:
    """Runs the ADB Touch HTTP API server using Uvicorn."""
    import uvicorn

    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)

    use_camera = _use_physical_camera()
    if use_camera:
        try:
            rotation = _physical_camera_rotation()
            capture_cfg = _physical_camera_capture_config()
            capture_desc = f"physical_camera (index {_physical_camera_index()}"
            if capture_cfg.is_configured:
                capture_desc += (
                    ", capture="
                    f"{_format_capture_summary(capture_cfg.width, capture_cfg.height, capture_cfg.fps, capture_cfg.fourcc)}"
                )
            if rotation:
                capture_desc += f", rotate={rotation}deg"
            if _use_aruco_crop():
                cfg = _aruco_crop_config()
                capture_desc += f", aruco={cfg.dict_name} -> {cfg.output_width}x{cfg.output_height}"
            elif _use_manual_screen_crop():
                manual_cfg = _manual_screen_crop_config()
                capture_desc += (
                    f", manual_crop -> {manual_cfg.output_width}x{manual_cfg.output_height}"
                )
            capture_desc += ")"
        except ValueError as exc:
            capture_desc = f"physical_camera (invalid config: {exc})"
    else:
        capture_desc = "adb"
    logger.info(f"Touch API GET /screenshot capture source: {capture_desc}")
    host = os.environ.get("TOUCH_API_HOST", "127.0.0.1")
    port = int(os.environ.get("TOUCH_API_PORT", "8001"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

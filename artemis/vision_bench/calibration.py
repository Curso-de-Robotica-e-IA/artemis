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

"""Fixed homography calibration and deterministic ROI rectification for the multi-DUT vision bench."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

__all__ = [
    "BenchCalibration",
    "BenchROIExtractor",
    "CameraBackend",
    "DEFAULT_BENCH_CALIBRATION_PATH",
    "DeviceType",
    "RotationDeg",
    "compute_rect_output_size",
    "normalize_rotation_deg",
    "quad_from_cardinal_points",
    "rotate_frame",
    "rotate_quad_and_size",
    "save_bench_optics",
]

CameraBackend = Literal["auto", "dshow", "msmf"]
DeviceType = Literal["smartwatch", "ios", "generic_screen"]
RotationDeg = Literal[0, 90, 180, 270]
DEFAULT_BENCH_CALIBRATION_PATH = Path("config/bench_calibration.json")


def normalize_rotation_deg(value: int | None) -> RotationDeg:
    """Normalizes an integer rotation angle to one of ``0, 90, 180, 270`` degrees clockwise."""
    if value is None:
        return 0
    normalized = int(value) % 360
    if normalized == 0:
        return 0
    if normalized == 90:
        return 90
    if normalized == 180:
        return 180
    if normalized == 270:
        return 270
    raise ValueError(f"rotation_deg must be one of 0, 90, 180, 270 (got {value!r}).")


def rotate_frame(frame: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotates an OpenCV BGR frame by 0, 90, 180, or 270 degrees clockwise."""
    normalized = int(rotation_deg) % 360
    if normalized == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if normalized == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _rotate_point_cw(
    x: float,
    y: float,
    frame_width: int,
    frame_height: int,
    delta_deg: RotationDeg,
) -> list[float]:
    """Maps a pixel coordinate ``(x, y)`` across a clockwise frame rotation of ``delta_deg``."""
    w = max(1, int(frame_width))
    h = max(1, int(frame_height))
    if delta_deg == 90:
        return [round(float((h - 1) - y), 2), round(float(x), 2)]
    if delta_deg == 180:
        return [round(float((w - 1) - x), 2), round(float((h - 1) - y), 2)]
    if delta_deg == 270:
        return [round(float(y), 2), round(float((w - 1) - x), 2)]
    return [round(float(x), 2), round(float(y), 2)]


def rotate_quad_and_size(
    source_quad: list[list[float]],
    frame_size: tuple[int, int],
    output_size: tuple[int, int],
    delta_deg: RotationDeg,
) -> tuple[list[list[float]], tuple[int, int], tuple[int, int]]:
    """Transforms ``source_quad``, ``frame_size``, and ``output_size`` by ``delta_deg`` CW.

    Also shifts the ``[TL, TR, BR, BL]`` corner order so the rectified ROI rotates in lockstep
    with the camera frame without skewing, distorting, or introducing black canvas padding.
    """
    fw, fh = int(frame_size[0]), int(frame_size[1])
    ow, oh = int(output_size[0]), int(output_size[1])
    if delta_deg == 0:
        return [[float(pt[0]), float(pt[1])] for pt in source_quad], (fw, fh), (ow, oh)

    rotated_pts = [_rotate_point_cw(pt[0], pt[1], fw, fh, delta_deg) for pt in source_quad]
    if delta_deg == 90:
        # Old [TL, TR, BR, BL] -> new positions [TR, BR, BL, TL]; shift so new TL is index 0.
        reordered = [rotated_pts[3], rotated_pts[0], rotated_pts[1], rotated_pts[2]]
        return reordered, (fh, fw), (oh, ow)
    if delta_deg == 180:
        reordered = [rotated_pts[2], rotated_pts[3], rotated_pts[0], rotated_pts[1]]
        return reordered, (fw, fh), (ow, oh)
    # delta_deg == 270 (90 CCW): old [TL, TR, BR, BL] -> new [BL, TL, TR, BR].
    reordered = [rotated_pts[1], rotated_pts[2], rotated_pts[3], rotated_pts[0]]
    return reordered, (fh, fw), (oh, ow)


def compute_rect_output_size(
    source_quad: list[list[float]],
    *,
    target_long_side: int = 480,
) -> tuple[int, int]:
    """Computes rectified ``(output_width, output_height)`` preserving rectangular watch aspect.

    When a rectangular smartwatch screen is taller than it is wide (vertical portrait watch),
    this ensures ``output_height > output_width`` instead of forcing a square or sideways crop.
    """
    pts = np.array(source_quad, dtype=np.float64)
    width_top = float(np.linalg.norm(pts[1] - pts[0]))
    width_bottom = float(np.linalg.norm(pts[2] - pts[3]))
    height_right = float(np.linalg.norm(pts[2] - pts[1]))
    height_left = float(np.linalg.norm(pts[3] - pts[0]))

    measured_w = max(1.0, (width_top + width_bottom) * 0.5)
    measured_h = max(1.0, (height_left + height_right) * 0.5)
    long_side = max(64, min(2048, int(target_long_side)))

    if not math.isfinite(measured_w) or not math.isfinite(measured_h):
        return (long_side, long_side)

    if measured_h >= measured_w:
        out_h = long_side
        out_w = max(64, min(2048, int(round(long_side * (measured_w / measured_h)))))
    else:
        out_w = long_side
        out_h = max(64, min(2048, int(round(long_side * (measured_h / measured_w)))))
    return (out_w, out_h)


def quad_from_cardinal_points(
    top: tuple[float, float],
    right: tuple[float, float],
    bottom: tuple[float, float],
    left: tuple[float, float],
) -> list[list[float]]:
    """Builds a circumscribing quadrilateral [TL, TR, BR, BL] from 4 watch bezel points.

    Useful when calibrating a circular smartwatch on the static 3D rig: the operator
    clicks the 12h (top), 3h (right), 6h (bottom), and 9h (left) edges of the screen,
    and this helper computes the corresponding square/quadrilateral corners in camera
    coordinates so perspective homography maps the circle cleanly onto the rectified ROI.
    """
    t = np.array(top, dtype=np.float64)
    r = np.array(right, dtype=np.float64)
    b = np.array(bottom, dtype=np.float64)
    l_pt = np.array(left, dtype=np.float64)

    center = (t + r + b + l_pt) / 4.0
    vec_up = t - center
    vec_right = r - center
    vec_down = b - center
    vec_left = l_pt - center

    tl = center + vec_up + vec_left
    tr = center + vec_up + vec_right
    br = center + vec_down + vec_right
    bl = center + vec_down + vec_left
    return [
        [round(float(tl[0]), 2), round(float(tl[1]), 2)],
        [round(float(tr[0]), 2), round(float(tr[1]), 2)],
        [round(float(br[0]), 2), round(float(br[1]), 2)],
        [round(float(bl[0]), 2), round(float(bl[1]), 2)],
    ]


class BenchCalibration(BaseModel):
    """Static calibration profile for a fixed multi-DUT camera inspection bench.

    ``source_quad`` stores four points ``[TL, TR, BR, BL]`` in pixels on the
    (post-rotation) camera frame. Applying homography maps this quad deterministically
    onto a flat ``(output_width, output_height)`` screen image.
    """

    version: int = 1
    profile_id: str | None = Field(
        default=None,
        description="Optional DUT profile identifier (e.g. 'smartwatch', 'ios_iphone', 'esp32_tft').",
    )
    display_name: str | None = Field(
        default=None,
        description="Human-readable DUT profile label shown in UI and logs.",
    )
    device_type: DeviceType = Field(
        default="smartwatch",
        description="Target DUT family ('smartwatch', 'ios', or 'generic_screen').",
    )
    camera_source: str = Field(
        default="0",
        description="Camera index (e.g. '0', '1'), RTSP/HTTP URL, or video/image file path.",
    )
    preferred_resolution: tuple[int, int] | None = Field(
        default=None,
        description="Optional preferred camera capture (width, height) in pixels.",
    )
    screen_shape: Literal["rect", "circle"] = Field(
        default="rect",
        description="Physical DUT screen geometry ('rect' or 'circle').",
    )
    source_quad: list[list[float]] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Four ordered screen corners [TL, TR, BR, BL] in camera pixels.",
    )
    output_width: int = Field(default=480, ge=64, le=2048)
    output_height: int = Field(default=480, ge=64, le=2048)
    rotation_deg: RotationDeg = Field(
        default=0,
        description="Explicit clockwise rotation (0, 90, 180, 270) applied consistently across capture and ROI.",
    )
    camera_rotation_deg: RotationDeg = Field(default=0)
    apply_circular_mask: bool = Field(
        default=False,
        description="Zeroes pixels outside the inscribed circle (useful for round watches).",
    )
    apply_clahe: bool = Field(
        default=False,
        description="Applies mild CLAHE contrast normalization on the luminance channel.",
    )
    camera_frame_size: tuple[int, int] | None = Field(
        default=None,
        description="Reference (width, height) of the camera frame when calibrated.",
    )
    autofocus: bool | None = Field(
        default=None,
        description="Saved camera autofocus state (False disables AF for locked manual focus).",
    )
    focus_value: float | None = Field(
        default=None,
        description="Saved manual focus value (CAP_PROP_FOCUS, driver-dependent).",
    )
    exposure: float | None = Field(
        default=None,
        description="Saved manual exposure value (CAP_PROP_EXPOSURE, driver-dependent).",
    )
    brightness: float | None = Field(
        default=None,
        description="Optional saved brightness value (CAP_PROP_BRIGHTNESS, driver-dependent).",
    )
    laplacian_baseline: float | None = Field(
        default=None,
        ge=0.0,
        description="Reference Variance of Laplacian sharpness recorded at calibration.",
    )
    camera_backend: CameraBackend | None = Field(
        default=None,
        description="Preferred OpenCV capture backend on Windows ('auto', 'dshow', or 'msmf').",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_rotation_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        has_rot = "rotation_deg" in payload and payload["rotation_deg"] is not None
        has_cam_rot = (
            "camera_rotation_deg" in payload and payload["camera_rotation_deg"] is not None
        )
        if has_rot and not has_cam_rot:
            rot = normalize_rotation_deg(int(payload["rotation_deg"]))
            payload["rotation_deg"] = rot
            payload["camera_rotation_deg"] = rot
        elif has_cam_rot and not has_rot:
            rot = normalize_rotation_deg(int(payload["camera_rotation_deg"]))
            payload["rotation_deg"] = rot
            payload["camera_rotation_deg"] = rot
        elif has_rot and has_cam_rot:
            rot = normalize_rotation_deg(int(payload["rotation_deg"]))
            payload["rotation_deg"] = rot
            payload["camera_rotation_deg"] = rot
        return payload

    def with_rotation(
        self,
        new_rotation_deg: int,
        *,
        raw_frame_size: tuple[int, int] | None = None,
    ) -> BenchCalibration:
        """Returns a copy of this calibration updated to ``new_rotation_deg`` without padding skew."""
        target_rot = normalize_rotation_deg(new_rotation_deg)
        current_rot = normalize_rotation_deg(self.rotation_deg)
        delta_deg = normalize_rotation_deg((target_rot - current_rot) % 360)

        if not self.has_custom_homography():
            if raw_frame_size is not None and raw_frame_size[0] > 0 and raw_frame_size[1] > 0:
                rw, rh = int(raw_frame_size[0]), int(raw_frame_size[1])
                if target_rot in (90, 270):
                    rw, rh = rh, rw
            elif self.camera_frame_size is not None:
                rw, rh = int(self.camera_frame_size[0]), int(self.camera_frame_size[1])
                if delta_deg in (90, 270):
                    rw, rh = rh, rw
            else:
                rw, rh = int(self.output_width), int(self.output_height)
                if delta_deg in (90, 270):
                    rw, rh = rh, rw
            rw = max(64, rw)
            rh = max(64, rh)
            return self.model_copy(
                update={
                    "rotation_deg": target_rot,
                    "camera_rotation_deg": target_rot,
                    "source_quad": [
                        [0.0, 0.0],
                        [float(rw - 1), 0.0],
                        [float(rw - 1), float(rh - 1)],
                        [0.0, float(rh - 1)],
                    ],
                    "output_width": rw,
                    "output_height": rh,
                    "camera_frame_size": (rw, rh),
                }
            )

        if delta_deg == 0:
            return self.model_copy(
                update={"rotation_deg": target_rot, "camera_rotation_deg": target_rot}
            )

        base_frame_size = self.camera_frame_size or (self.output_width, self.output_height)
        new_quad, new_frame_size, new_out_size = rotate_quad_and_size(
            self.source_quad,
            base_frame_size,
            (self.output_width, self.output_height),
            delta_deg,
        )
        return self.model_copy(
            update={
                "rotation_deg": target_rot,
                "camera_rotation_deg": target_rot,
                "source_quad": new_quad,
                "camera_frame_size": new_frame_size,
                "output_width": new_out_size[0],
                "output_height": new_out_size[1],
            }
        )

    def has_custom_homography(self) -> bool:
        """Returns True when source_quad defines a non-trivial crop/perspective ROI."""
        if self.camera_frame_size is None:
            return True
        fw, fh = self.camera_frame_size
        full_quad = [
            [0.0, 0.0],
            [float(fw - 1), 0.0],
            [float(fw - 1), float(fh - 1)],
            [0.0, float(fh - 1)],
        ]
        return any(
            abs(pt[0] - ref[0]) > 1.0 or abs(pt[1] - ref[1]) > 1.0
            for pt, ref in zip(self.source_quad, full_quad, strict=True)
        )

    def has_optical_settings(self) -> bool:
        """Returns True if any optical parameter has been calibrated and saved."""
        return any(
            v is not None
            for v in (
                self.autofocus,
                self.focus_value,
                self.exposure,
                self.brightness,
                self.laplacian_baseline,
            )
        )

    @property
    def effective_rotation_deg(self) -> RotationDeg:
        """Returns the active clockwise rotation angle in degrees."""
        return normalize_rotation_deg(self.rotation_deg)

    @field_validator("source_quad")
    @classmethod
    def _validate_quad(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 4:
            raise ValueError("source_quad must contain exactly 4 [x, y] points (TL, TR, BR, BL).")
        for pt in value:
            if len(pt) != 2:
                raise ValueError("Each point in source_quad must be a [x, y] pair.")
        return [[float(pt[0]), float(pt[1])] for pt in value]

    def save(self, path: str | Path = DEFAULT_BENCH_CALIBRATION_PATH) -> Path:
        """Persists this calibration profile to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_BENCH_CALIBRATION_PATH) -> BenchCalibration:
        """Loads a calibration profile from JSON."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(
                f"Bench calibration file not found at '{target}'. "
                "Run calibration first (e.g., `uv run python bench_main.py --calibrate`)."
            )
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    @classmethod
    def full_frame_fallback(
        cls,
        width: int,
        height: int,
        *,
        camera_source: str = "0",
        screen_shape: Literal["rect", "circle"] = "rect",
    ) -> BenchCalibration:
        """Creates an identity calibration covering the entire camera frame."""
        w = max(64, int(width))
        h = max(64, int(height))
        return cls(
            camera_source=camera_source,
            screen_shape=screen_shape,
            source_quad=[
                [0.0, 0.0],
                [float(w - 1), 0.0],
                [float(w - 1), float(h - 1)],
                [0.0, float(h - 1)],
            ],
            output_width=w,
            output_height=h,
            camera_frame_size=(w, h),
        )


class BenchROIExtractor:
    """Fast, deterministic homography-based smartwatch ROI extractor and projector."""

    def __init__(self, calibration: BenchCalibration) -> None:
        self.calibration = calibration
        self._src_pts = np.array(calibration.source_quad, dtype=np.float32)
        w = calibration.output_width
        h = calibration.output_height
        self._dst_pts = np.array(
            [
                [0.0, 0.0],
                [float(w - 1), 0.0],
                [float(w - 1), float(h - 1)],
                [0.0, float(h - 1)],
            ],
            dtype=np.float32,
        )
        self._homography: np.ndarray = cv2.getPerspectiveTransform(self._src_pts, self._dst_pts)
        self._homography_inv: np.ndarray = cv2.getPerspectiveTransform(self._dst_pts, self._src_pts)

        self._circle_mask: np.ndarray | None = None
        if calibration.apply_circular_mask or calibration.screen_shape == "circle":
            if calibration.apply_circular_mask:
                mask = np.zeros((h, w), dtype=np.uint8)
                center = (w // 2, h // 2)
                radius = min(w, h) // 2
                cv2.circle(mask, center, radius, 255, -1)
                self._circle_mask = mask

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @property
    def output_size(self) -> tuple[int, int]:
        """Returns ``(output_width, output_height)`` of the rectified smartwatch ROI."""
        return (self.calibration.output_width, self.calibration.output_height)

    def prepare_camera_frame(self, raw_frame_bgr: np.ndarray) -> np.ndarray:
        """Applies configured rig rotation to a raw camera frame."""
        return rotate_frame(raw_frame_bgr, self.calibration.effective_rotation_deg)

    def extract(self, raw_frame_bgr: np.ndarray, *, already_rotated: bool = False) -> np.ndarray:
        """Extracts and rectifies the smartwatch screen ROI from a camera frame.

        When the calibration is a full-frame fallback (no 4-point homography crop), returns the
        rotated frame directly with its exact natural dimensions so rotating 90/270 degrees never
        warps into a mismatched landscape canvas with black padding at the top-left corner.
        """
        frame = raw_frame_bgr if already_rotated else self.prepare_camera_frame(raw_frame_bgr)
        if not self.calibration.has_custom_homography():
            roi = frame.copy()
        else:
            roi = cv2.warpPerspective(
                frame,
                self._homography,
                (self.calibration.output_width, self.calibration.output_height),
                flags=cv2.INTER_LINEAR,
            )
        if self.calibration.apply_clahe:
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = self._clahe.apply(l_chan)
            roi = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        if self._circle_mask is not None and self._circle_mask.shape[:2] == roi.shape[:2]:
            roi = cv2.bitwise_and(roi, roi, mask=self._circle_mask)
        return roi

    def norm_to_roi_px(self, x_norm: float, y_norm: float) -> tuple[int, int]:
        """Converts ``[0.0, 1.0]`` normalized coordinates to rectified ROI pixel coordinates."""
        w, h = self.output_size
        px = int(round(max(0.0, min(1.0, float(x_norm))) * (w - 1)))
        py = int(round(max(0.0, min(1.0, float(y_norm))) * (h - 1)))
        return (px, py)

    def norm_to_camera_px(self, x_norm: float, y_norm: float) -> tuple[int, int]:
        """Projects ``[0.0, 1.0]`` normalized watch coordinates back onto the camera frame via H^-1."""
        rx, ry = self.norm_to_roi_px(x_norm, y_norm)
        pt = np.array([[[float(rx), float(ry)]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self._homography_inv)
        cx = int(round(float(mapped[0, 0, 0])))
        cy = int(round(float(mapped[0, 0, 1])))
        return (cx, cy)

    def camera_quad_polygon(self) -> np.ndarray:
        """Returns the 4 calibration corners as an int32 array ready for ``cv2.polylines``."""
        return np.round(self._src_pts).astype(np.int32).reshape((-1, 1, 2))


def save_bench_optics(
    *,
    path: str | Path = DEFAULT_BENCH_CALIBRATION_PATH,
    autofocus: bool | None = None,
    focus_value: float | None = None,
    exposure: float | None = None,
    brightness: float | None = None,
    laplacian_baseline: float | None = None,
    camera_backend: CameraBackend | None = None,
    camera_source: str | None = None,
    rotation_deg: RotationDeg | None = None,
    frame_width: int = 640,
    frame_height: int = 480,
    profile_id: str | None = None,
    display_name: str | None = None,
    device_type: DeviceType | None = None,
    preferred_resolution: tuple[int, int] | None = None,
    screen_shape: Literal["rect", "circle"] | None = None,
    apply_circular_mask: bool | None = None,
) -> BenchCalibration:
    """Persists optical calibration and orientation fields into a calibration JSON file.

    Preserves any existing homography/quad fields when the file already exists;
    otherwise initializes a full-frame fallback calibration so the optical settings
    can be persisted even before 4-point homography calibration is run.
    """
    target = Path(path)
    if target.exists():
        cal = BenchCalibration.load(target)
        updates: dict[str, object] = {}
        if camera_source is not None:
            updates["camera_source"] = str(camera_source)
    else:
        cal = BenchCalibration.full_frame_fallback(
            frame_width,
            frame_height,
            camera_source=str(camera_source or "0"),
            screen_shape=screen_shape or "rect",
        )
        updates = {}

    if rotation_deg is not None:
        raw_size = (frame_width, frame_height) if frame_width > 0 and frame_height > 0 else None
        cal = cal.with_rotation(normalize_rotation_deg(rotation_deg), raw_frame_size=raw_size)

    if profile_id is not None:
        updates["profile_id"] = str(profile_id)
    if display_name is not None:
        updates["display_name"] = str(display_name)
    if device_type is not None:
        updates["device_type"] = device_type
    if preferred_resolution is not None:
        updates["preferred_resolution"] = (
            max(64, int(preferred_resolution[0])),
            max(64, int(preferred_resolution[1])),
        )
    if screen_shape is not None:
        updates["screen_shape"] = screen_shape
    if apply_circular_mask is not None:
        updates["apply_circular_mask"] = bool(apply_circular_mask)
    if autofocus is not None:
        updates["autofocus"] = bool(autofocus)
    if focus_value is not None:
        updates["focus_value"] = round(float(focus_value), 3)
    if exposure is not None:
        updates["exposure"] = round(float(exposure), 3)
    if brightness is not None:
        updates["brightness"] = round(float(brightness), 3)
    if laplacian_baseline is not None:
        updates["laplacian_baseline"] = round(max(0.0, float(laplacian_baseline)), 2)
    if camera_backend is not None:
        updates["camera_backend"] = camera_backend

    updated = cal.model_copy(update=updates) if updates else cal
    updated.save(target)
    return updated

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

"""Live multi-DUT bench camera service for optical focus, sharpness, profiles, and homography."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import os
from pathlib import Path
import sys
import threading
import time
from typing import Literal

import cv2
import numpy as np

from artemis.config import WORKSPACE_ROOT
from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
    CameraBackend,
    DEFAULT_BENCH_CALIBRATION_PATH,
    DeviceType,
    RotationDeg,
    compute_rect_output_size,
    normalize_rotation_deg,
    quad_from_cardinal_points,
    rotate_frame,
    save_bench_optics,
)
from artemis.vision_bench.camera import (
    CameraOpticsSettings,
    CameraOpticsStatus,
    OpenCVCameraSource,
    optics_from_calibration,
)
from artemis.vision_bench.profiles import (
    BenchProfileManager,
    DEFAULT_PROFILE_ID,
    describe_dut_context,
    sanitize_profile_id,
)
from artemis.vision_bench.sharpness import (
    SharpnessSnapshot,
    SharpnessTracker,
    compute_laplacian_variance,
)

__all__ = ["BenchCameraService", "bench_camera_service"]

_CENTER_CROP_RATIO = 0.55
_CAMERA_ERRORS = (cv2.error, OSError, RuntimeError, TimeoutError, ValueError, TypeError)


def _default_calibration_path() -> Path:
    env_path = os.environ.get("ARTEMIS_BENCH_CALIBRATION_PATH")
    if env_path:
        p = Path(env_path)
        return p if p.is_absolute() else (WORKSPACE_ROOT / p)
    return WORKSPACE_ROOT / DEFAULT_BENCH_CALIBRATION_PATH


def _draw_focus_zone_box(frame: np.ndarray, crop_ratio: float) -> None:
    """Draws a subtle guide rectangle showing the central region used for sharpness."""
    h, w = frame.shape[:2]
    crop_h = max(16, int(round(h * crop_ratio)))
    crop_w = max(16, int(round(w * crop_ratio)))
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    cv2.rectangle(
        frame,
        (x0, y0),
        (x0 + crop_w, y0 + crop_h),
        (255, 220, 60),
        2,
        cv2.LINE_AA,
    )


def _draw_sharpness_hud(frame: np.ndarray, snapshot: SharpnessSnapshot) -> None:
    """Renders a compact sharpness readout badge in the top-left corner of the frame."""
    text = f"Lap: {snapshot.laplacian_variance:.1f} | Pico: {snapshot.peak_sharpness:.1f}"
    if snapshot.laplacian_baseline is not None:
        text += f" | Base: {snapshot.laplacian_baseline:.1f}"

    color_map = {
        "sharp": (80, 230, 120),
        "moderate": (60, 210, 255),
        "blurry": (90, 110, 255),
        "unknown": (210, 210, 210),
    }
    fg = color_map.get(snapshot.quality, (210, 210, 210))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(frame, (8, 8), (18 + tw, 18 + th + 6), (18, 22, 32), -1)
    cv2.rectangle(frame, (8, 8), (18 + tw, 18 + th + 6), fg, 1)
    cv2.putText(
        frame,
        text,
        (13, 15 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        fg,
        1,
        cv2.LINE_AA,
    )


class BenchCameraService:
    """Manages an optional live multi-DUT bench camera session for focus, calibration & reading."""

    def __init__(
        self,
        calibration_path: Path | None = None,
        *,
        profiles_dir: Path | None = None,
        legacy_calibration_path: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._explicit_calibration_path: Path | None = calibration_path
        self._profile_manager = BenchProfileManager(
            profiles_dir=profiles_dir,
            legacy_calibration_path=legacy_calibration_path,
        )
        self._active_profile_id: str = DEFAULT_PROFILE_ID
        if calibration_path is not None:
            self._calibration_path: Path = calibration_path
        else:
            env_path = os.environ.get("ARTEMIS_BENCH_CALIBRATION_PATH")
            if env_path and env_path.strip():
                p = Path(env_path.strip())
                self._calibration_path = p if p.is_absolute() else (WORKSPACE_ROOT / p)
            else:
                self._profile_manager.ensure_builtin_profiles()
                self._active_profile_id = self._profile_manager.get_active_profile_id()
                _, _, prof_path = self._profile_manager.load_profile(self._active_profile_id)
                self._calibration_path = prof_path

        self._source: OpenCVCameraSource | None = None
        self._calibration: BenchCalibration | None = None
        self._roi_extractor: BenchROIExtractor | None = None
        self._sharpness = SharpnessTracker()
        self._camera_source: str = os.environ.get("ARTEMIS_BENCH_CAMERA_SOURCE", "1")
        self._backend: CameraBackend = "auto"
        self._rotation_deg: RotationDeg = 0
        self._last_error: str | None = None
        self._reload_calibration_locked()
        if self._calibration is not None:
            if self._calibration.camera_source:
                self._camera_source = str(self._calibration.camera_source)
            if self._calibration.camera_backend:
                self._backend = self._calibration.camera_backend
            if self._calibration.profile_id:
                self._active_profile_id = self._calibration.profile_id

    @property
    def calibration_path(self) -> Path:
        return self._calibration_path

    @property
    def active_profile_id(self) -> str:
        return self._active_profile_id

    @property
    def profile_manager(self) -> BenchProfileManager:
        return self._profile_manager

    def list_profiles(self) -> dict[str, object]:
        """Returns all available DUT profiles and the currently active profile id."""
        with self._lock:
            summaries = self._profile_manager.list_profiles()
            return {
                "active_profile": self._active_profile_id,
                "profiles": [item.model_dump(mode="json") for item in summaries],
            }

    def select_profile(self, profile_id: str) -> dict[str, object]:
        """Switches active DUT profile, reloads calibration/rotation/optics, and applies live."""
        with self._lock:
            safe_id = sanitize_profile_id(profile_id)
            cal = self._profile_manager.set_active_profile(safe_id)
            self._explicit_calibration_path = None
            self._active_profile_id = safe_id
            self._calibration_path = self._profile_manager.profile_path(safe_id)
            self._calibration = cal
            self._rotation_deg = cal.effective_rotation_deg
            self._camera_source = str(cal.camera_source or self._camera_source)
            if cal.camera_backend:
                self._backend = cal.camera_backend
            self._rebuild_extractor_locked()
            self._sharpness.set_baseline(cal.laplacian_baseline)
            self._sharpness.reset_peak()

            if self._source is not None and self._source.is_opened:
                if str(self._source.source) != str(self._camera_source):
                    try:
                        return self.connect(
                            camera_source=self._camera_source,
                            backend=self._backend,
                        )
                    except RuntimeError:
                        return self.get_status(refresh_sharpness=False)
                self._source.apply_optics(
                    autofocus=cal.autofocus,
                    focus_value=cal.focus_value,
                    exposure=cal.exposure,
                    brightness=cal.brightness,
                )
                try:
                    frame = self._source.read_frame(timeout_s=1.0)
                    self._compute_sharpness_locked(frame)
                except _CAMERA_ERRORS:
                    pass

            return self.get_status(refresh_sharpness=False)

    def create_profile(
        self,
        *,
        profile_id: str,
        display_name: str,
        device_type: DeviceType = "generic_screen",
        camera_source: str = "1",
        camera_backend: CameraBackend = "auto",
        preferred_resolution: tuple[int, int] | None = (1280, 720),
        screen_shape: Literal["rect", "circle"] = "rect",
        rotation_deg: RotationDeg = 0,
        output_width: int = 480,
        output_height: int = 640,
        apply_circular_mask: bool = False,
        activate: bool = True,
    ) -> dict[str, object]:
        """Creates a new DUT profile JSON without modifying legacy bench_calibration.json."""
        with self._lock:
            cal, saved_path = self._profile_manager.create_profile(
                profile_id=profile_id,
                display_name=display_name,
                device_type=device_type,
                camera_source=camera_source,
                camera_backend=camera_backend,
                preferred_resolution=preferred_resolution,
                screen_shape=screen_shape,
                rotation_deg=rotation_deg,
                output_width=output_width,
                output_height=output_height,
                apply_circular_mask=apply_circular_mask,
                activate=activate,
            )
            status = (
                self.select_profile(cal.profile_id or profile_id)
                if activate
                else self.get_status(refresh_sharpness=False)
            )
            return {
                "profile_id": cal.profile_id,
                "path": str(saved_path),
                "status": status,
                "profiles": self.list_profiles()["profiles"],
            }

    def calibrate_homography(
        self,
        *,
        points: list[list[float]] | None = None,
        screen_shape: Literal["rect", "circle"] = "rect",
        target_long_side: int | None = None,
        apply_circular_mask: bool | None = None,
        reset_homography: bool = False,
    ) -> dict[str, object]:
        """Saves a 4-point homography (or resets to full-frame) on the active DUT profile."""
        with self._lock:
            current_frame_size: tuple[int, int] | None = None
            live_raw: np.ndarray | None = None
            if self._source is not None and self._source.is_opened:
                try:
                    live_raw = self._source.read_frame(timeout_s=1.5)
                    rotated = rotate_frame(live_raw, self._rotation_deg)
                    current_frame_size = (int(rotated.shape[1]), int(rotated.shape[0]))
                except _CAMERA_ERRORS:
                    live_raw = None

            base_cal = self._calibration
            if current_frame_size is None:
                if base_cal is not None and base_cal.camera_frame_size is not None:
                    current_frame_size = base_cal.camera_frame_size
                elif base_cal is not None:
                    current_frame_size = (base_cal.output_width, base_cal.output_height)
                else:
                    current_frame_size = (540, 960)

            fw, fh = max(64, int(current_frame_size[0])), max(64, int(current_frame_size[1]))
            dtype: DeviceType = base_cal.device_type if base_cal is not None else "smartwatch"
            disp_name = base_cal.display_name if base_cal is not None else self._active_profile_id
            pref_res = base_cal.preferred_resolution if base_cal is not None else None

            if reset_homography:
                quad = [
                    [0.0, 0.0],
                    [float(fw - 1), 0.0],
                    [float(fw - 1), float(fh - 1)],
                    [0.0, float(fh - 1)],
                ]
                out_w, out_h = fw, fh
                circ_mask = False
            else:
                if not points or len(points) != 4:
                    raise ValueError(
                        "Homography calibration requires exactly 4 [x, y] points."
                    )
                clean_pts = [[float(pt[0]), float(pt[1])] for pt in points]
                default_long = 768 if dtype == "ios" else 480
                long_side = max(128, min(1440, int(target_long_side or default_long)))
                if screen_shape == "circle":
                    quad = quad_from_cardinal_points(
                        (clean_pts[0][0], clean_pts[0][1]),
                        (clean_pts[1][0], clean_pts[1][1]),
                        (clean_pts[2][0], clean_pts[2][1]),
                        (clean_pts[3][0], clean_pts[3][1]),
                    )
                    out_w, out_h = long_side, long_side
                    circ_mask = (
                        bool(apply_circular_mask) if apply_circular_mask is not None else True
                    )
                else:
                    quad = clean_pts
                    out_w, out_h = compute_rect_output_size(quad, target_long_side=long_side)
                    circ_mask = (
                        bool(apply_circular_mask) if apply_circular_mask is not None else False
                    )

            updated = BenchCalibration(
                profile_id=self._active_profile_id,
                display_name=disp_name,
                device_type=dtype,
                camera_source=self._camera_source,
                preferred_resolution=pref_res,
                screen_shape=screen_shape,
                source_quad=quad,
                output_width=out_w,
                output_height=out_h,
                rotation_deg=self._rotation_deg,
                camera_rotation_deg=self._rotation_deg,
                apply_circular_mask=circ_mask,
                apply_clahe=base_cal.apply_clahe if base_cal is not None else False,
                camera_frame_size=(fw, fh),
                autofocus=base_cal.autofocus if base_cal is not None else None,
                focus_value=base_cal.focus_value if base_cal is not None else None,
                exposure=base_cal.exposure if base_cal is not None else None,
                brightness=base_cal.brightness if base_cal is not None else None,
                laplacian_baseline=base_cal.laplacian_baseline if base_cal is not None else None,
                camera_backend=self._backend,
            )
            updated.save(self._calibration_path)
            self._calibration = updated
            self._rebuild_extractor_locked()

            if live_raw is not None:
                snap, _, _ = self._compute_sharpness_locked(live_raw)
                if snap.laplacian_variance > 0.0:
                    updated = updated.model_copy(
                        update={"laplacian_baseline": snap.laplacian_variance}
                    )
                    updated.save(self._calibration_path)
                    self._calibration = updated
                    self._sharpness.set_baseline(snap.laplacian_variance)

            return self.get_status(refresh_sharpness=False)

    def capture_observation_frames(
        self,
        *,
        profile_id: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, BenchCalibration, str]:
        """Captures ``(rotated_raw_bgr, roi_bgr, calibration, profile_id)`` using live camera if open."""
        with self._lock:
            if profile_id and sanitize_profile_id(profile_id) != self._active_profile_id:
                self.select_profile(profile_id)

            cal = self._calibration
            if cal is None:
                cal = BenchCalibration.full_frame_fallback(
                    540,
                    960,
                    camera_source=self._camera_source,
                ).model_copy(
                    update={
                        "profile_id": self._active_profile_id,
                        "rotation_deg": self._rotation_deg,
                        "camera_rotation_deg": self._rotation_deg,
                    }
                )

            if self._source is not None and self._source.is_opened:
                raw_frame = self._source.read_frame(timeout_s=2.5)
                _, rotated, roi = self._compute_sharpness_locked(raw_frame)
                optics_status = self._source.get_optics_status()
                effective_roi = roi if roi is not None else rotated
                effective_cal = cal.model_copy(
                    update={
                        "rotation_deg": self._rotation_deg,
                        "camera_rotation_deg": self._rotation_deg,
                        "camera_source": self._camera_source,
                        "exposure": (
                            optics_status.exposure
                            if optics_status.exposure is not None
                            else cal.exposure
                        ),
                        "brightness": (
                            optics_status.brightness
                            if optics_status.brightness is not None
                            else cal.brightness
                        ),
                    }
                )
                return rotated.copy(), effective_roi.copy(), effective_cal, self._active_profile_id

            # Camera is not currently open in the service: open transiently, capture, and release.
            saved_optics = optics_from_calibration(cal)
            pref_w, pref_h = cal.preferred_resolution if cal.preferred_resolution else (None, None)
            temp_src = OpenCVCameraSource(
                cal.camera_source,
                width=pref_w,
                height=pref_h,
                warmup_frames=3,
                backend=cal.camera_backend or self._backend,
                optics=saved_optics,
            )
            temp_src.open()
            try:
                raw_frame = temp_src.read_frame(timeout_s=3.5)
                optics_status = temp_src.get_optics_status()
            finally:
                temp_src.close()

            extractor = BenchROIExtractor(cal.with_rotation(self._rotation_deg))
            rotated = extractor.prepare_camera_frame(raw_frame)
            roi_frame = extractor.extract(rotated, already_rotated=True)
            effective_cal = cal.model_copy(
                update={
                    "rotation_deg": self._rotation_deg,
                    "camera_rotation_deg": self._rotation_deg,
                    "exposure": (
                        optics_status.exposure
                        if optics_status.exposure is not None
                        else cal.exposure
                    ),
                    "brightness": (
                        optics_status.brightness
                        if optics_status.brightness is not None
                        else cal.brightness
                    ),
                }
            )
            return rotated.copy(), roi_frame.copy(), effective_cal, self._active_profile_id

    def _rebuild_extractor_locked(self) -> None:
        cal = self._calibration
        if cal is not None and cal.has_custom_homography():
            rotated_cal = cal.with_rotation(self._rotation_deg)
            self._roi_extractor = BenchROIExtractor(rotated_cal)
        else:
            self._roi_extractor = None

    def _reload_calibration_locked(self, *, sync_rotation: bool = True) -> BenchCalibration | None:
        if not self._calibration_path.exists():
            self._calibration = None
            self._roi_extractor = None
            self._sharpness.set_baseline(None)
            return None
        try:
            cal = BenchCalibration.load(self._calibration_path)
        except (OSError, ValueError):
            self._calibration = None
            self._roi_extractor = None
            self._sharpness.set_baseline(None)
            return None

        self._calibration = cal
        if sync_rotation:
            self._rotation_deg = cal.effective_rotation_deg
        self._rebuild_extractor_locked()
        self._sharpness.set_baseline(cal.laplacian_baseline)
        return cal

    def _active_roi_extractor_locked(self) -> BenchROIExtractor | None:
        return self._roi_extractor

    def _compute_sharpness_locked(
        self, raw_frame: np.ndarray
    ) -> tuple[SharpnessSnapshot, np.ndarray, np.ndarray | None]:
        extractor = self._active_roi_extractor_locked()
        if extractor is not None:
            rotated = extractor.prepare_camera_frame(raw_frame)
            roi = extractor.extract(rotated, already_rotated=True)
            score = compute_laplacian_variance(roi)
            snap = self._sharpness.update(score)
            return snap, rotated, roi

        rotated = rotate_frame(raw_frame, self._rotation_deg)
        score = compute_laplacian_variance(rotated, center_crop_ratio=_CENTER_CROP_RATIO)
        snap = self._sharpness.update(score)
        return snap, rotated, None

    def connect(
        self,
        *,
        camera_source: str | None = None,
        backend: CameraBackend | None = None,
        calibration_path: str | None = None,
    ) -> dict[str, object]:
        """Opens the bench camera and restores saved optical calibration if present."""
        with self._lock:
            if calibration_path:
                p = Path(calibration_path)
                self._calibration_path = p if p.is_absolute() else (WORKSPACE_ROOT / p)

            cal = self._reload_calibration_locked()
            self._disconnect_locked()

            resolved_source = (
                camera_source
                if camera_source is not None and str(camera_source).strip() != ""
                else (cal.camera_source if cal is not None else self._camera_source)
            )
            resolved_backend: CameraBackend = (
                backend
                if backend is not None
                else (cal.camera_backend if cal is not None and cal.camera_backend else self._backend)
            )

            saved_optics = optics_from_calibration(cal)
            if saved_optics is not None:
                saved_optics = saved_optics.model_copy(update={"backend": resolved_backend})
            else:
                saved_optics = CameraOpticsSettings(backend=resolved_backend)

            source = OpenCVCameraSource(
                resolved_source,
                backend=resolved_backend,
                optics=saved_optics,
            )
            try:
                source.open()
            except _CAMERA_ERRORS as exc:
                self._last_error = str(exc)
                source.close()
                raise RuntimeError(str(exc)) from exc

            self._source = source
            self._camera_source = str(resolved_source)
            self._backend = resolved_backend
            self._last_error = None
            self._sharpness.reset_peak()

            try:
                frame = source.read_frame(timeout_s=2.0)
                self._compute_sharpness_locked(frame)
            except _CAMERA_ERRORS:
                pass

            return self.get_status(refresh_sharpness=False)

    def _disconnect_locked(self) -> None:
        if self._source is not None:
            self._source.close()
            self._source = None

    def disconnect(self) -> dict[str, object]:
        """Closes the active bench camera handle so CLI tasks can use the hardware."""
        with self._lock:
            self._disconnect_locked()
            return self.get_status(refresh_sharpness=False)

    def apply_optics(
        self,
        *,
        autofocus: bool | None = None,
        focus_value: float | None = None,
        exposure: float | None = None,
        brightness: float | None = None,
        rotation_deg: RotationDeg | int | None = None,
        save: bool = False,
        record_baseline: bool = True,
    ) -> dict[str, object]:
        """Applies focus/exposure/rotation settings live and optionally persists them to JSON."""
        with self._lock:
            if rotation_deg is not None:
                self._rotation_deg = normalize_rotation_deg(int(rotation_deg))
                self._rebuild_extractor_locked()

            optics_status: CameraOpticsStatus | None = None
            if self._source is not None and self._source.is_opened:
                optics_status = self._source.apply_optics(
                    autofocus=autofocus,
                    focus_value=focus_value,
                    exposure=exposure,
                    brightness=brightness,
                )
                try:
                    frame = self._source.read_frame(timeout_s=1.0)
                    self._compute_sharpness_locked(frame)
                except _CAMERA_ERRORS:
                    pass

            if save:
                snap = self._sharpness.snapshot()
                baseline_value: float | None = None
                if record_baseline:
                    if snap.laplacian_variance > 0.0:
                        baseline_value = snap.laplacian_variance
                    elif snap.peak_sharpness > 0.0:
                        baseline_value = snap.peak_sharpness

                saved_af = (
                    autofocus
                    if autofocus is not None
                    else (optics_status.autofocus if optics_status else None)
                )
                saved_focus = (
                    focus_value
                    if focus_value is not None
                    else (optics_status.focus_value if optics_status else None)
                )
                saved_exposure = (
                    exposure
                    if exposure is not None
                    else (optics_status.exposure if optics_status else None)
                )
                saved_brightness = (
                    brightness
                    if brightness is not None
                    else (optics_status.brightness if optics_status else None)
                )
                frame_w = optics_status.frame_width if optics_status and optics_status.frame_width > 0 else 640
                frame_h = optics_status.frame_height if optics_status and optics_status.frame_height > 0 else 480

                save_bench_optics(
                    path=self._calibration_path,
                    autofocus=saved_af,
                    focus_value=saved_focus,
                    exposure=saved_exposure,
                    brightness=saved_brightness,
                    laplacian_baseline=baseline_value,
                    camera_backend=self._backend,
                    camera_source=self._camera_source,
                    rotation_deg=self._rotation_deg,
                    frame_width=frame_w,
                    frame_height=frame_h,
                    profile_id=self._active_profile_id if self._explicit_calibration_path is None else None,
                    display_name=self._calibration.display_name if self._calibration else None,
                    device_type=self._calibration.device_type if self._calibration else None,
                    preferred_resolution=(
                        self._calibration.preferred_resolution if self._calibration else None
                    ),
                )
                self._reload_calibration_locked()

            return self.get_status(refresh_sharpness=False)

    def reset_peak(self) -> dict[str, object]:
        """Resets the session sharpness peak counter."""
        with self._lock:
            self._sharpness.reset_peak()
            return self.get_status(refresh_sharpness=False)

    def capture_jpeg(
        self,
        *,
        view: Literal["roi", "full"] = "roi",
        annotate: bool = True,
        jpeg_quality: int = 85,
    ) -> tuple[bytes, SharpnessSnapshot]:
        """Captures one annotated JPEG frame plus live sharpness metrics."""
        with self._lock:
            if self._source is None or not self._source.is_opened:
                raise RuntimeError("Bench camera is not connected.")
            raw_frame = self._source.read_frame(timeout_s=2.0)
            snap, rotated, roi = self._compute_sharpness_locked(raw_frame)
            extractor = self._active_roi_extractor_locked()

        if view == "roi" and roi is not None:
            display = roi.copy()
        else:
            display = rotated.copy()
            if extractor is not None:
                cv2.polylines(
                    display,
                    [extractor.camera_quad_polygon()],
                    isClosed=True,
                    color=(60, 230, 80),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            else:
                _draw_focus_zone_box(display, _CENTER_CROP_RATIO)

        if annotate:
            _draw_sharpness_hud(display, snap)

        ok, encoded = cv2.imencode(
            ".jpg",
            display,
            [int(cv2.IMWRITE_JPEG_QUALITY), max(50, min(98, int(jpeg_quality)))],
        )
        if not ok:
            raise RuntimeError("Failed to encode bench camera frame as JPEG.")
        return encoded.tobytes(), snap

    async def mjpeg_generator(
        self,
        *,
        view: Literal["roi", "full"] = "roi",
        annotate: bool = True,
        fps: float = 12.0,
    ) -> AsyncGenerator[bytes, None]:
        """Streams live bench camera JPEG frames as multipart MJPEG."""
        interval = max(0.04, 1.0 / max(1.0, float(fps)))
        while True:
            started = time.monotonic()
            try:
                frame_bytes, _ = await asyncio.to_thread(
                    self.capture_jpeg,
                    view=view,
                    annotate=annotate,
                )
            except _CAMERA_ERRORS:
                await asyncio.sleep(0.35)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(frame_bytes)).encode("ascii")
                + b"\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
            elapsed = time.monotonic() - started
            await asyncio.sleep(max(0.01, interval - elapsed))

    def get_status(self, *, refresh_sharpness: bool = True) -> dict[str, object]:
        """Returns comprehensive camera, optical capability, sharpness, and calibration status."""
        with self._lock:
            had_cal = self._calibration is not None
            self._reload_calibration_locked(sync_rotation=not had_cal)
            connected = self._source is not None and self._source.is_opened
            if connected and self._source is not None:
                if refresh_sharpness:
                    try:
                        frame = self._source.read_frame(timeout_s=0.5)
                        self._compute_sharpness_locked(frame)
                    except _CAMERA_ERRORS:
                        pass
                optics_status = self._source.get_optics_status()
            else:
                optics_status = CameraOpticsStatus(
                    camera_source=self._camera_source,
                    backend=self._backend,
                    opened=False,
                    autofocus=self._calibration.autofocus if self._calibration else None,
                    focus_value=self._calibration.focus_value if self._calibration else None,
                    exposure=self._calibration.exposure if self._calibration else None,
                    brightness=self._calibration.brightness if self._calibration else None,
                    needs_physical_focus=True,
                    status_message=(
                        "Camera da bancada desconectada. Clique em 'Conectar Camera' para "
                        "visualizar a tela do dispositivo e medir a nitidez em tempo real."
                    ),
                )

            sharpness_snap = self._sharpness.snapshot()
            cal = self._calibration
            disp_w = optics_status.frame_width
            disp_h = optics_status.frame_height
            if self._rotation_deg in (90, 270) and disp_w > 0 and disp_h > 0:
                disp_w, disp_h = disp_h, disp_w
            profiles_payload = (
                [p.model_dump(mode="json") for p in self._profile_manager.list_profiles()]
                if self._explicit_calibration_path is None
                else []
            )
            return {
                "connected": connected,
                "active_profile": self._active_profile_id,
                "profiles": profiles_payload,
                "camera_source": self._camera_source,
                "backend": optics_status.backend,
                "requested_backend": self._backend,
                "rotation_deg": self._rotation_deg,
                "display_width": disp_w,
                "display_height": disp_h,
                "last_error": self._last_error,
                "optics": optics_status.model_dump(mode="json"),
                "sharpness": sharpness_snap.model_dump(mode="json"),
                "sharpness_region": (
                    "homography_roi"
                    if self._active_roi_extractor_locked() is not None
                    else "center_crop_55"
                ),
                "calibration": {
                    "path": str(self._calibration_path),
                    "exists": self._calibration_path.exists(),
                    "profile_id": (
                        cal.profile_id if cal is not None and cal.profile_id else self._active_profile_id
                    ),
                    "display_name": (
                        cal.display_name if cal is not None and cal.display_name else self._active_profile_id
                    ),
                    "device_type": cal.device_type if cal is not None else "smartwatch",
                    "dut_context": describe_dut_context(cal),
                    "preferred_resolution": (
                        list(cal.preferred_resolution)
                        if cal is not None and cal.preferred_resolution is not None
                        else None
                    ),
                    "has_homography": cal.has_custom_homography() if cal is not None else False,
                    "screen_shape": cal.screen_shape if cal is not None else "rect",
                    "output_width": cal.output_width if cal is not None else 0,
                    "output_height": cal.output_height if cal is not None else 0,
                    "source_quad": cal.source_quad if cal is not None else None,
                    "camera_frame_size": (
                        list(cal.camera_frame_size)
                        if cal is not None and cal.camera_frame_size is not None
                        else None
                    ),
                    "camera_source": cal.camera_source if cal is not None else None,
                    "rotation_deg": cal.effective_rotation_deg if cal is not None else 0,
                    "camera_rotation_deg": cal.effective_rotation_deg if cal is not None else 0,
                    "autofocus": cal.autofocus if cal is not None else None,
                    "focus_value": cal.focus_value if cal is not None else None,
                    "exposure": cal.exposure if cal is not None else None,
                    "brightness": cal.brightness if cal is not None else None,
                    "laplacian_baseline": cal.laplacian_baseline if cal is not None else None,
                    "camera_backend": cal.camera_backend if cal is not None else None,
                },
            }


bench_camera_service = BenchCameraService()

if __name__ == "admin_console.services.bench_camera_service":
    sys.modules["apps.admin_console.services.bench_camera_service"] = sys.modules[__name__]
elif __name__ == "apps.admin_console.services.bench_camera_service":
    sys.modules["admin_console.services.bench_camera_service"] = sys.modules[__name__]

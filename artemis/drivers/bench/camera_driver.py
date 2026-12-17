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

"""ADB-free multi-DUT bench camera driver using fixed homography ROI extraction."""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import time
from typing import Literal

import cv2
import numpy as np

from artemis.drivers.base import BaseDeviceDriver, KeyCode, ScreenData, SwipeDirection
from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
)
from artemis.vision_bench.camera import (
    FrameSource,
    create_frame_source,
    optics_from_calibration,
)
from artemis.vision_bench.profiles import BenchProfileManager
from artemis.vision_bench.sharpness import compute_laplacian_variance
from artemis.vision_bench.web_hitl import BenchRunStore
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = ["BenchCameraDriver"]


class BenchCameraDriver(BaseDeviceDriver):
    """Pure-vision device driver reading any DUT on a static camera inspection bench.

    Zero ADB, zero Xcode/WebDriverAgent, zero UIAutomator2, zero scrcpy. Screen
    observations are produced solely from the mounted camera feed after deterministic
    homography rectification via :class:`BenchROIExtractor` using the active DUT profile.
    """

    def __init__(
        self,
        *,
        device_id: str = "smartwatch-bench",
        camera_source: str | int | None = None,
        frame_source: FrameSource | None = None,
        calibration: BenchCalibration | None = None,
        calibration_path: str | Path | None = None,
        profile_id: str | None = None,
        jpeg_quality: int = 92,
        settle_delay_s: float = 0.2,
    ) -> None:
        self._device_id = device_id
        self._jpeg_quality = max(50, min(100, int(jpeg_quality)))
        self._settle_delay_s = max(0.0, float(settle_delay_s))

        resolved_calibration = calibration
        resolved_profile_id = profile_id or (calibration.profile_id if calibration else None)
        if resolved_calibration is None:
            manager = BenchProfileManager()
            if calibration_path is not None:
                cal_path = Path(calibration_path)
                if cal_path.exists():
                    resolved_calibration = BenchCalibration.load(cal_path)
                    resolved_profile_id = resolved_profile_id or resolved_calibration.profile_id
                else:
                    logger.warning(
                        f"Bench calibration file '{cal_path}' not found; will fall back to full "
                        "camera frame until calibrated (`uv run python bench_main.py --calibrate`)."
                    )
            else:
                try:
                    resolved_calibration, _, resolved_profile_id = manager.resolve_calibration(
                        profile_id=profile_id
                    )
                except (OSError, ValueError) as exc:
                    logger.warning(f"Could not resolve active bench profile: {exc}")
                    resolved_calibration = None

        self._profile_id: str = resolved_profile_id or "smartwatch"

        effective_source = (
            camera_source
            if camera_source is not None
            else (resolved_calibration.camera_source if resolved_calibration else "0")
        )
        saved_optics = optics_from_calibration(resolved_calibration)
        pref_w: int | None = None
        pref_h: int | None = None
        if resolved_calibration is not None and resolved_calibration.preferred_resolution:
            pref_w, pref_h = resolved_calibration.preferred_resolution
        self._frame_source: FrameSource = (
            frame_source
            if frame_source is not None
            else create_frame_source(
                effective_source,
                width=pref_w,
                height=pref_h,
                optics=saved_optics,
            )
        )
        self._calibration: BenchCalibration | None = resolved_calibration
        self._roi_extractor: BenchROIExtractor | None = (
            BenchROIExtractor(resolved_calibration) if resolved_calibration is not None else None
        )
        self._width = resolved_calibration.output_width if resolved_calibration else 480
        self._height = resolved_calibration.output_height if resolved_calibration else 480

    @property
    def profile_id(self) -> str:
        """Active DUT profile identifier (e.g. 'ios_iphone', 'smartwatch')."""
        return self._profile_id

    @property
    def calibration(self) -> BenchCalibration | None:
        """Loaded calibration associated with this camera driver."""
        return self._calibration

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def screen_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def frame_source(self) -> FrameSource:
        """Exposes the shared camera source so preview transports never double-open the device."""
        return self._frame_source

    @property
    def roi_extractor(self) -> BenchROIExtractor:
        """Returns the active homography ROI extractor (initializing fallback if uncalibrated)."""
        if self._roi_extractor is None:
            self._ensure_extractor_from_live_frame()
        assert self._roi_extractor is not None
        return self._roi_extractor

    def _ensure_extractor_from_live_frame(self, sample_frame: np.ndarray | None = None) -> None:
        if self._roi_extractor is not None:
            return
        frame = sample_frame if sample_frame is not None else self._frame_source.read_frame()
        h, w = frame.shape[:2]
        self._calibration = BenchCalibration.full_frame_fallback(w, h)
        self._roi_extractor = BenchROIExtractor(self._calibration)
        self._width, self._height = self._roi_extractor.output_size

    async def connect(self) -> None:
        if not self._frame_source.is_opened:
            await asyncio.to_thread(self._frame_source.open)
        if self._roi_extractor is None:
            frame = await asyncio.to_thread(self._frame_source.read_frame)
            self._ensure_extractor_from_live_frame(frame)
        logger.info(
            f"BenchCameraDriver connected (device_id={self._device_id}, "
            f"roi={self._width}x{self._height})."
        )

    async def disconnect(self) -> None:
        await asyncio.to_thread(self._frame_source.close)
        logger.info(f"BenchCameraDriver disconnected ({self._device_id}).")

    def capture_roi_bgr(self) -> tuple[np.ndarray, np.ndarray]:
        """Synchronously reads one camera frame and returns ``(rotated_camera_frame, roi_bgr)``."""
        if not self._frame_source.is_opened:
            self._frame_source.open()
        raw_frame = self._frame_source.read_frame()
        if self._roi_extractor is None:
            self._ensure_extractor_from_live_frame(raw_frame)
        assert self._roi_extractor is not None
        cam_frame = self._roi_extractor.prepare_camera_frame(raw_frame)
        roi_frame = self._roi_extractor.extract(cam_frame, already_rotated=True)
        roi_h, roi_w = roi_frame.shape[:2]
        self._width, self._height = roi_w, roi_h
        return cam_frame, roi_frame

    async def get_screen_data(self, skip_settling: bool = False) -> ScreenData:
        """Captures the live smartwatch ROI from the bench camera without any ADB call."""
        if not skip_settling and self._settle_delay_s > 0:
            await asyncio.sleep(self._settle_delay_s)

        _, roi_bgr = await asyncio.to_thread(self.capture_roi_bgr)
        if os.environ.get("ARTEMIS_BENCH_WEB_HITL", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            session_id = os.environ.get("ARTEMIS_SESSION_ID")
            if session_id:
                try:
                    lap_var = compute_laplacian_variance(roi_bgr)
                    baseline = (
                        self._calibration.laplacian_baseline
                        if self._calibration is not None
                        else None
                    )
                    store = BenchRunStore(session_id)
                    await asyncio.to_thread(
                        store.record_observation,
                        roi_bgr,
                        laplacian_variance=lap_var,
                        laplacian_baseline=baseline,
                    )
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    logger.debug(f"Bench web observation publish skipped: {exc}")

        ok, encoded = cv2.imencode(
            ".jpg",
            roi_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode bench ROI frame as JPEG.")

        screenshot_bytes = encoded.tobytes()
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode("ascii")
        h, w = roi_bgr.shape[:2]
        self._width, self._height = w, h

        return ScreenData(
            screenshot_bytes=screenshot_bytes,
            screenshot_base64=screenshot_b64,
            ui_hierarchy_xml=None,
            ui_elements=[],
            width=w,
            height=h,
            timestamp=time.time(),
            platform="smartwatch_bench",
            package=None,
            activity=None,
        )

    # --- Direct driver actuation is intentionally unsupported (handled by BenchSmartwatchActuator) ---

    async def tap(
        self,
        x: int,
        y: int,
        duration_ms: int = 100,
        times: int = 1,
        delay_ms: int = 100,
    ) -> bool:
        del x, y, duration_ms, times, delay_ms
        logger.warning("Direct driver.tap() is a no-op on BenchCameraDriver; use BenchSmartwatchActuator.")
        return False

    async def long_press(self, x: int, y: int, duration_ms: int = 1000) -> bool:
        del x, y, duration_ms
        return False

    async def swipe(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int = 400,
    ) -> bool:
        del start_x, start_y, end_x, end_y, duration_ms
        return False

    async def swipe_direction(
        self,
        direction: SwipeDirection | Literal["up", "down", "left", "right"],
        duration_ms: int = 400,
    ) -> bool:
        del direction, duration_ms
        return False

    async def input_text(self, text: str, clear_existing: bool = True) -> bool:
        del text, clear_existing
        return False

    async def press_key(self, key: KeyCode | str | int) -> bool:
        del key
        return False

    async def launch_app(self, package_name: str) -> bool:
        del package_name
        return False

    async def stop_app(self, package_name: str) -> bool:
        del package_name
        return False

    async def get_current_package(self) -> str | None:
        return None

    async def execute_shell(self, command: str, timeout_seconds: float = 15.0) -> str:
        del command, timeout_seconds
        raise NotImplementedError("Shell execution (ADB) is disabled in optical bench vision mode.")

    async def start_video_recording(self, output_dir: Path | None = None) -> None:
        del output_dir
        return None

    async def stop_video_recording(self) -> str | None:
        return None

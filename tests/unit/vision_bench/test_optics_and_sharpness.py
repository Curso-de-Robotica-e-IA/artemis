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

"""Hermetic unit tests for optical focus control, sharpness metrics, and calibration persistence."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cv2
from httpx import ASGITransport, AsyncClient
import numpy as np
import pytest

from apps.admin_console.routers import bench_camera as bench_camera_router
from apps.admin_console.server import app
from apps.admin_console.services.bench_camera_service import BenchCameraService
from artemis.drivers.bench.camera_driver import BenchCameraDriver
from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
    RotationDeg,
    compute_rect_output_size,
    save_bench_optics,
)
from artemis.vision_bench.camera import (
    CameraOpticsSettings,
    OpenCVCameraSource,
    StaticImageSource,
    optics_from_calibration,
)
from artemis.vision_bench.sharpness import (
    SharpnessTracker,
    compute_laplacian_variance,
)


def _make_sharp_watch_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Builds a high-contrast synthetic smartwatch dial image with crisp edges and text."""
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.rectangle(frame, (160, 80), (480, 400), (235, 235, 240), -1)
    cv2.rectangle(frame, (180, 100), (460, 380), (20, 30, 50), 3)
    for y in range(130, 360, 24):
        cv2.line(frame, (200, y), (440, y), (30, 90, 210), 2)
    cv2.putText(
        frame,
        "10:42",
        (215, 265),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.1,
        (15, 15, 15),
        4,
        cv2.LINE_AA,
    )
    return frame


class _FakeVideoCapture:
    """Minimal cv2.VideoCapture test double with configurable UVC property support."""

    def __init__(
        self,
        frame: np.ndarray,
        *,
        support_focus: bool = True,
        support_exposure: bool = True,
        support_brightness: bool = True,
    ) -> None:
        self._frame = frame.copy()
        self._opened = True
        self._support_focus = support_focus
        self._support_exposure = support_exposure
        self._support_brightness = support_brightness
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(frame.shape[1]),
            cv2.CAP_PROP_FRAME_HEIGHT: float(frame.shape[0]),
            cv2.CAP_PROP_AUTOFOCUS: 1.0 if support_focus else -1.0,
            cv2.CAP_PROP_FOCUS: 20.0 if support_focus else -1.0,
            cv2.CAP_PROP_EXPOSURE: -6.0 if support_exposure else -1.0,
            cv2.CAP_PROP_BRIGHTNESS: 128.0 if support_brightness else -1.0,
        }
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray]:
        if not self._opened:
            return False, np.empty((0, 0, 3), dtype=np.uint8)
        return True, self._frame.copy()

    def get(self, prop_id: int) -> float:
        return float(self.props.get(prop_id, -1.0))

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((prop_id, float(value)))
        if prop_id in (cv2.CAP_PROP_AUTOFOCUS, cv2.CAP_PROP_FOCUS):
            if not self._support_focus:
                return False
            self.props[prop_id] = float(value)
            return True
        if prop_id == cv2.CAP_PROP_EXPOSURE:
            if not self._support_exposure:
                return False
            self.props[prop_id] = float(value)
            return True
        if prop_id == cv2.CAP_PROP_BRIGHTNESS:
            if not self._support_brightness:
                return False
            self.props[prop_id] = float(value)
            return True
        self.props[prop_id] = float(value)
        return True

    def release(self) -> None:
        self._opened = False


def test_legacy_calibration_loads_backwards_compatibly_and_preserves_homography(
    tmp_path: Path,
) -> None:
    legacy_payload = {
        "version": 1,
        "camera_source": "1",
        "screen_shape": "circle",
        "source_quad": [[160.0, 80.0], [480.0, 80.0], [480.0, 400.0], [160.0, 400.0]],
        "output_width": 480,
        "output_height": 480,
        "camera_rotation_deg": 90,
        "apply_circular_mask": True,
        "apply_clahe": True,
        "camera_frame_size": [640, 480],
    }
    cal_path = tmp_path / "bench_calibration.json"
    cal_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = BenchCalibration.load(cal_path)
    assert loaded.autofocus is None
    assert loaded.focus_value is None
    assert loaded.exposure is None
    assert loaded.laplacian_baseline is None
    assert loaded.has_custom_homography() is True
    assert optics_from_calibration(loaded) is None

    updated = save_bench_optics(
        path=cal_path,
        autofocus=False,
        focus_value=48.0,
        exposure=-5.5,
        brightness=135.0,
        laplacian_baseline=312.45,
        camera_backend="dshow",
    )
    assert updated.source_quad == loaded.source_quad
    assert updated.screen_shape == "circle"
    assert updated.camera_rotation_deg == 90
    assert updated.apply_circular_mask is True
    assert updated.autofocus is False
    assert updated.focus_value == 48.0
    assert updated.exposure == -5.5
    assert updated.brightness == 135.0
    assert updated.laplacian_baseline == 312.45
    assert updated.camera_backend == "dshow"

    reloaded = BenchCalibration.load(cal_path)
    optics = optics_from_calibration(reloaded)
    assert optics is not None
    assert optics.autofocus is False
    assert optics.focus_value == 48.0
    assert optics.exposure == -5.5
    assert optics.brightness == 135.0
    assert optics.backend == "dshow"


def test_save_bench_optics_creates_fallback_file_when_missing(tmp_path: Path) -> None:
    cal_path = tmp_path / "new_bench_calibration.json"
    assert not cal_path.exists()

    saved = save_bench_optics(
        path=cal_path,
        autofocus=False,
        focus_value=25.0,
        exposure=-6.0,
        laplacian_baseline=198.7,
        camera_source="1",
        frame_width=960,
        frame_height=540,
    )
    assert cal_path.exists()
    assert saved.camera_source == "1"
    assert saved.has_custom_homography() is False
    assert saved.autofocus is False
    assert saved.focus_value == 25.0
    assert saved.exposure == -6.0
    assert saved.laplacian_baseline == 198.7


def test_laplacian_variance_distinguishes_sharp_from_blurry_and_tracks_peak() -> None:
    sharp_frame = _make_sharp_watch_frame()
    blurry_frame = cv2.GaussianBlur(sharp_frame, (19, 19), 5.0)

    cal = BenchCalibration(
        camera_source="0",
        source_quad=[[160.0, 80.0], [480.0, 80.0], [480.0, 400.0], [160.0, 400.0]],
        output_width=320,
        output_height=320,
        camera_frame_size=(640, 480),
    )
    extractor = BenchROIExtractor(cal)

    sharp_score = compute_laplacian_variance(sharp_frame, roi_extractor=extractor)
    blurry_score = compute_laplacian_variance(blurry_frame, roi_extractor=extractor)

    assert sharp_score > 100.0
    assert blurry_score < sharp_score * 0.25
    assert compute_laplacian_variance(None) == 0.0
    assert compute_laplacian_variance(np.empty((0, 0, 3), dtype=np.uint8)) == 0.0

    tracker = SharpnessTracker(baseline=sharp_score)
    s1 = tracker.update(sharp_score)
    assert s1.peak_sharpness == sharp_score
    assert s1.quality == "sharp"
    assert s1.ratio_to_peak == 1.0

    s2 = tracker.update(blurry_score)
    assert s2.peak_sharpness == sharp_score
    assert s2.laplacian_variance == blurry_score
    assert s2.quality == "blurry"
    assert s2.ratio_to_peak < 0.3

    s3 = tracker.reset_peak()
    assert s3.peak_sharpness == 0.0


def test_camera_source_handles_unsupported_focus_driver_gracefully() -> None:
    frame = _make_sharp_watch_frame()
    fake_cap = _FakeVideoCapture(frame, support_focus=False, support_exposure=True)

    with patch("artemis.vision_bench.camera.cv2.VideoCapture", return_value=fake_cap):
        cam = OpenCVCameraSource(
            0,
            warmup_frames=1,
            optics=CameraOpticsSettings(autofocus=False, focus_value=50.0, exposure=-5.0),
        )
        cam.open()
        try:
            status = cam.get_optics_status()
            assert status.opened is True
            assert status.focus_supported is False
            assert status.autofocus_supported is False
            assert status.exposure_supported is True
            assert status.exposure == -5.0
            assert status.needs_physical_focus is True

            # Attempting to change focus must not raise and keeps focus_supported=False
            updated = cam.apply_optics(autofocus=False, focus_value=120.0, exposure=-4.0)
            assert updated.focus_supported is False
            assert updated.exposure == -4.0
        finally:
            cam.close()


def test_camera_source_applies_saved_manual_focus_when_supported() -> None:
    frame = _make_sharp_watch_frame()
    fake_cap = _FakeVideoCapture(frame, support_focus=True, support_exposure=True)

    with patch("artemis.vision_bench.camera.cv2.VideoCapture", return_value=fake_cap):
        cam = OpenCVCameraSource(
            0,
            warmup_frames=1,
            optics=CameraOpticsSettings(autofocus=False, focus_value=42.0, exposure=-7.0),
        )
        cam.open()
        try:
            status = cam.get_optics_status()
            assert status.focus_supported is True
            assert status.autofocus_supported is True
            assert status.autofocus is False
            assert status.focus_value == 42.0
            assert status.exposure == -7.0
            assert status.needs_physical_focus is False

            updated = cam.apply_optics(focus_value=95.0)
            assert updated.autofocus is False
            assert updated.focus_value == 95.0
        finally:
            cam.close()


def test_bench_camera_driver_auto_loads_saved_optics_into_frame_source(tmp_path: Path) -> None:
    cal_path = tmp_path / "bench_calibration.json"
    save_bench_optics(
        path=cal_path,
        autofocus=False,
        focus_value=64.0,
        exposure=-5.0,
        laplacian_baseline=240.0,
        camera_backend="dshow",
        camera_source="1",
    )

    driver = BenchCameraDriver(calibration_path=cal_path)
    source = driver.frame_source
    assert isinstance(source, OpenCVCameraSource)
    assert source.source == 1
    assert source.requested_backend == "dshow"
    assert source._initial_optics is not None
    assert source._initial_optics.autofocus is False
    assert source._initial_optics.focus_value == 64.0
    assert source._initial_optics.exposure == -5.0


@pytest.mark.asyncio
async def test_bench_camera_web_endpoints_status_optics_save_and_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _make_sharp_watch_frame()
    cal_path = tmp_path / "bench_calibration.json"
    cal = BenchCalibration(
        camera_source="0",
        source_quad=[[160.0, 80.0], [480.0, 80.0], [480.0, 400.0], [160.0, 400.0]],
        output_width=320,
        output_height=320,
        camera_frame_size=(640, 480),
    )
    cal.save(cal_path)

    service = BenchCameraService(calibration_path=cal_path)
    monkeypatch.setattr(bench_camera_router, "bench_camera_service", service)

    fake_cap = _FakeVideoCapture(frame, support_focus=False, support_exposure=True)

    with patch("artemis.vision_bench.camera.cv2.VideoCapture", return_value=fake_cap):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as ac:
            r_init = await ac.get("/api/bench/camera/status?refresh=false")
            assert r_init.status_code == 200
            assert r_init.json()["connected"] is False

            r_conn = await ac.post(
                "/api/bench/camera/connect",
                json={"camera_source": "0", "backend": "dshow"},
            )
            assert r_conn.status_code == 200
            conn_data = r_conn.json()
            assert conn_data["connected"] is True
            assert conn_data["optics"]["focus_supported"] is False
            assert conn_data["optics"]["exposure_supported"] is True
            assert conn_data["sharpness"]["laplacian_variance"] > 100.0
            assert conn_data["sharpness_region"] == "homography_roi"

            r_save = await ac.post(
                "/api/bench/camera/optics",
                json={"autofocus": False, "focus_value": 55.0, "exposure": -4.5, "save": True},
            )
            assert r_save.status_code == 200
            saved_data = r_save.json()
            assert saved_data["calibration"]["autofocus"] is False
            assert saved_data["calibration"]["focus_value"] == 55.0
            assert saved_data["calibration"]["exposure"] == -4.5
            assert saved_data["calibration"]["laplacian_baseline"] > 100.0
            assert saved_data["calibration"]["has_homography"] is True

            r_snap = await ac.get("/api/bench/camera/snapshot?view=roi")
            assert r_snap.status_code == 200
            assert r_snap.content.startswith(b"\xff\xd8")
            assert float(r_snap.headers["x-artemis-laplacian-variance"]) > 100.0

            r_reset = await ac.post("/api/bench/camera/reset-peak")
            assert r_reset.status_code == 200
            assert r_reset.json()["sharpness"]["peak_sharpness"] == 0.0

            r_disc = await ac.post("/api/bench/camera/disconnect")
            assert r_disc.status_code == 200
            assert r_disc.json()["connected"] is False


@pytest.mark.parametrize("rot_deg", [0, 90, 180, 270])
def test_rotation_deg_persistence_and_tight_upright_roi_without_top_left_padding(
    tmp_path: Path,
    rot_deg: RotationDeg,
) -> None:
    """Verifies rotation_deg persists in JSON and produces exact upright frames without black padding."""
    cal_path = tmp_path / f"bench_cal_{rot_deg}.json"
    saved = save_bench_optics(
        path=cal_path,
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        rotation_deg=rot_deg,
        camera_source="1",
        frame_width=640,
        frame_height=360,
    )
    assert saved.rotation_deg == rot_deg
    reloaded = BenchCalibration.load(cal_path)
    raw_json = json.loads(cal_path.read_text(encoding="utf-8"))
    assert raw_json["rotation_deg"] == rot_deg
    assert reloaded.rotation_deg == rot_deg
    assert reloaded.camera_rotation_deg == rot_deg

    # Build a brightly filled non-black landscape frame (640x360) with distinct corner markers.
    landscape = np.full((360, 640, 3), 180, dtype=np.uint8)
    landscape[0:60, 0:60] = (0, 0, 255)  # Red at raw top-left
    landscape[300:360, 580:640] = (0, 255, 0)  # Green at raw bottom-right

    driver = BenchCameraDriver(
        frame_source=StaticImageSource(landscape),
        calibration=reloaded,
    )
    cam_frame, roi_frame = driver.capture_roi_bgr()

    expected_shape = (640, 360, 3) if rot_deg in (90, 270) else (360, 640, 3)
    assert cam_frame.shape == expected_shape
    assert roi_frame.shape == expected_shape
    assert driver.screen_size == (expected_shape[1], expected_shape[0])
    # Zero black top-left canvas padding: all pixels must remain bright (no zero-filled border).
    assert int(roi_frame.mean()) > 120
    assert int(roi_frame[:, -10:].mean()) > 120
    assert int(roi_frame[-10:, :].mean()) > 120

    # Verify directional corner placement after clockwise rotation.
    if rot_deg == 90:
        # Raw top-left red moves to top-right!
        assert roi_frame[10, -10, 2] > 200 and roi_frame[10, -10, 0] < 30
    elif rot_deg == 180:
        # Raw top-left red moves to bottom-right!
        assert roi_frame[-10, -10, 2] > 200 and roi_frame[-10, -10, 0] < 30
    elif rot_deg == 270:
        # Raw top-left red moves to bottom-left!
        assert roi_frame[-10, 10, 2] > 200 and roi_frame[-10, 10, 0] < 30


def test_custom_homography_rotation_preserves_vertical_aspect_and_no_padding() -> None:
    """Rotating a custom homography quad keeps tight upright ROI without black border skew."""
    # Portrait rectangular smartwatch quad (width=200, height=320 -> vertical aspect ratio)
    quad = [[220.0, 80.0], [420.0, 80.0], [420.0, 400.0], [220.0, 400.0]]
    out_w, out_h = compute_rect_output_size(quad, target_long_side=480)
    assert out_h == 480
    assert out_w == 300
    assert out_h > out_w

    cal = BenchCalibration(
        camera_source="1",
        screen_shape="rect",
        source_quad=quad,
        output_width=out_w,
        output_height=out_h,
        camera_frame_size=(640, 480),
        rotation_deg=0,
    )
    rotated_cal = cal.with_rotation(90)
    assert rotated_cal.rotation_deg == 90
    assert rotated_cal.camera_frame_size == (480, 640)
    assert (rotated_cal.output_width, rotated_cal.output_height) == (out_h, out_w)

    # Paint the watch region inside a 640x480 frame with bright non-zero content.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[80:401, 220:421] = (90, 200, 140)
    extractor = BenchROIExtractor(rotated_cal)
    roi = extractor.extract(frame)
    assert roi.shape == (out_w, out_h, 3)
    # Entire extracted ROI must be filled with watch pixels (no black corner padding).
    assert int(roi.min()) >= 80


@pytest.mark.asyncio
async def test_bench_camera_optics_endpoint_persists_rotation_and_rotates_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/bench/camera/optics with rotation_deg=90 rotates live snapshot and saves JSON."""
    landscape = _make_sharp_watch_frame(width=640, height=360)
    cal_path = tmp_path / "bench_calibration.json"
    save_bench_optics(
        path=cal_path,
        camera_source="1",
        frame_width=640,
        frame_height=360,
        rotation_deg=0,
    )

    service = BenchCameraService(calibration_path=cal_path)
    monkeypatch.setattr(bench_camera_router, "bench_camera_service", service)
    fake_cap = _FakeVideoCapture(landscape, support_focus=True, support_exposure=True)

    with patch("artemis.vision_bench.camera.cv2.VideoCapture", return_value=fake_cap):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as ac:
            r_conn = await ac.post(
                "/api/bench/camera/connect",
                json={"camera_source": "1", "backend": "dshow"},
            )
            assert r_conn.status_code == 200

            r_rot = await ac.post(
                "/api/bench/camera/optics",
                json={"rotation_deg": 90, "save": True},
            )
            assert r_rot.status_code == 200
            rot_data = r_rot.json()
            assert rot_data["rotation_deg"] == 90
            assert rot_data["calibration"]["rotation_deg"] == 90
            assert rot_data["display_width"] == 360
            assert rot_data["display_height"] == 640

            r_snap = await ac.get("/api/bench/camera/snapshot?view=roi&annotate=false")
            assert r_snap.status_code == 200
            decoded = cv2.imdecode(np.frombuffer(r_snap.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            # Rotated 90 deg from 640x360 -> portrait 360x640 (height > width)
            assert decoded.shape == (640, 360, 3)

            await ac.post("/api/bench/camera/disconnect")

    reloaded = BenchCalibration.load(cal_path)
    assert reloaded.rotation_deg == 90
    assert reloaded.output_width == 360
    assert reloaded.output_height == 640

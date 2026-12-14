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

"""Unit tests for manual 4-corner perspective screen cropping, Touch API wiring, and calibration CLI."""

import base64
from io import BytesIO
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import cv2
import httpx
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from artemis.config.settings import Settings, settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.interfaces.touch_api import server as touch_server
from artemis.interfaces.touch_api.aruco_crop import (
    ManualScreenCropConfig,
    apply_manual_screen_crop,
    format_manual_screen_corners,
    parse_manual_screen_corners,
    resolve_aruco_dictionary,
)
from artemis.interfaces.touch_api.server import create_touch_api_app
from artemis.mcp.actuators import HttpTouchActuator, MockActuator
from artemis.platform import platform
from scripts import calibrate_screen_corners as cal_cli


def _build_synthetic_phone_scene(
    *,
    desk_w: int = 1280,
    desk_h: int = 960,
) -> tuple[np.ndarray, np.ndarray]:
    """Creates a tilted phone screen without ArUco markers and returns ``(frame, dst_quad_px)``."""
    scr_w, scr_h = 360, 800
    screen = np.zeros((scr_h, scr_w, 3), dtype=np.uint8)
    mid_x, mid_y = scr_w // 2, scr_h // 2
    # BGR quadrants: TL=Blue, TR=Green, BR=Red, BL=Yellow.
    screen[0:mid_y, 0:mid_x] = (230, 20, 20)
    screen[0:mid_y, mid_x:scr_w] = (20, 230, 20)
    screen[mid_y:scr_h, mid_x:scr_w] = (20, 20, 230)
    screen[mid_y:scr_h, 0:mid_x] = (20, 230, 230)

    src_quad = np.array(
        [[0.0, 0.0], [scr_w - 1.0, 0.0], [scr_w - 1.0, scr_h - 1.0], [0.0, scr_h - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [[410.0, 95.0], [790.0, 125.0], [835.0, 870.0], [360.0, 835.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    frame = cv2.warpPerspective(
        screen,
        matrix,
        (desk_w, desk_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(90, 80, 70),
    )
    return frame, dst_quad


def _build_aruco_scene(dict_name: str = "DICT_6X6_250") -> np.ndarray:
    """Creates a simple tilted desk scene with 4 corner ArUco markers."""
    _, dict_id = resolve_aruco_dictionary(dict_name)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board_w, board_h = 700, 1200
    board = np.full((board_h, board_w, 3), 235, dtype=np.uint8)
    board[240:960, 190:510] = (40, 180, 40)
    marker_size = 110
    for marker_id, (mx, my) in enumerate(
        [
            (30, 30),
            (board_w - 30 - marker_size, 30),
            (board_w - 30 - marker_size, board_h - 30 - marker_size),
            (30, board_h - 30 - marker_size),
        ],
        start=10,
    ):
        tag = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)
        board[my : my + marker_size, mx : mx + marker_size] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)

    src_quad = np.array(
        [[0.0, 0.0], [board_w - 1.0, 0.0], [board_w - 1.0, board_h - 1.0], [0.0, board_h - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [[360.0, 90.0], [870.0, 115.0], [955.0, 865.0], [290.0, 830.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    return cv2.warpPerspective(
        board,
        matrix,
        (1280, 960),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(110, 95, 80),
    )


def _assert_upright_quadrants(bgr_image: np.ndarray) -> None:
    """Asserts that the warped 360x800 BGR image has TL=Blue, TR=Green, BR=Red, BL=Yellow."""
    tl_bgr = bgr_image[200, 90]
    tr_bgr = bgr_image[200, 270]
    br_bgr = bgr_image[600, 270]
    bl_bgr = bgr_image[600, 90]
    assert tl_bgr[0] > 180 and tl_bgr[2] < 60
    assert tr_bgr[1] > 180 and tr_bgr[0] < 60 and tr_bgr[2] < 60
    assert br_bgr[2] > 180 and br_bgr[0] < 60
    assert bl_bgr[1] > 180 and bl_bgr[2] > 180 and bl_bgr[0] < 60


def _quad_px_to_env_str(dst_quad: np.ndarray, width: int, height: int) -> str:
    norm = [
        (float(pt[0]) / float(max(1, width - 1)), float(pt[1]) / float(max(1, height - 1)))
        for pt in dst_quad
    ]
    return format_manual_screen_corners(norm, precision=6)


@pytest.fixture(autouse=True)
def _reset_touch_api_manual_crop_env(monkeypatch):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setenv("USE_ARUCO_CROP", "false")
    monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "false")
    monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_DRAIN_MS", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "0")
    monkeypatch.delenv("PHYSICAL_CAMERA_WIDTH", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_HEIGHT", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FPS", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FOURCC", raising=False)
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.setattr(settings, "USE_ARUCO_CROP", False)
    monkeypatch.setattr(settings, "USE_MANUAL_SCREEN_CROP", False)
    monkeypatch.setattr(settings, "MANUAL_SCREEN_CORNERS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_ROTATION", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_DRAIN_MS", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_WIDTH", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_HEIGHT", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FPS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FOURCC", None)
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()
    yield
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()


def test_manual_screen_crop_settings_defaults_and_validation(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("USE_MANUAL_SCREEN_CROP", raising=False)
    monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)

    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        default_cfg = Settings()
        assert default_cfg.USE_MANUAL_SCREEN_CROP is False
        assert default_cfg.MANUAL_SCREEN_CORNERS is None

        # Allowing USE_MANUAL_SCREEN_CROP=True without corners lets users run the calibration CLI.
        no_corners_cfg = Settings.model_validate(
            {"USE_MANUAL_SCREEN_CROP": "true", "MANUAL_SCREEN_CORNERS": None}
        )
        assert no_corners_cfg.USE_MANUAL_SCREEN_CROP is True
        assert no_corners_cfg.MANUAL_SCREEN_CORNERS is None

        for raw_bool, expected in (
            (True, True),
            (False, False),
            ("true", True),
            ("1", True),
            ("yes", True),
            ("on", True),
            ("false", False),
            ("0", False),
            ("", False),
            (None, False),
        ):
            cfg = Settings.model_validate({"USE_MANUAL_SCREEN_CROP": raw_bool})
            assert cfg.USE_MANUAL_SCREEN_CROP is expected

        for raw_corners, expected_str in (
            (None, None),
            ("", None),
            ('""', None),
            ("0.25,0.10;0.75,0.10;0.75,0.90;0.25,0.90", "0.25,0.10;0.75,0.10;0.75,0.90;0.25,0.90"),
            (' "0,0;1,0;1,1;0,1" ', "0,0;1,0;1,1;0,1"),
        ):
            cfg = Settings.model_validate({"MANUAL_SCREEN_CORNERS": raw_corners})
            assert cfg.MANUAL_SCREEN_CORNERS == expected_str

        invalid_corners: tuple[object, ...] = (
            "0.25,0.10;0.75,0.10;0.75,0.90",  # 3 pairs
            "0,0;0.5,0;1,0;1,1;0,1",  # 5 pairs
            "0.25;0.75,0.10;0.75,0.90;0.25,0.90",  # malformed pair
            "0.25,0.10;1.20,0.10;0.75,0.90;0.25,0.90",  # > 1.0
            "-0.01,0.10;0.75,0.10;0.75,0.90;0.25,0.90",  # < 0.0
            "a,b;0.75,0.10;0.75,0.90;0.25,0.90",  # non-numeric
            "nan,0.10;0.75,0.10;0.75,0.90;0.25,0.90",  # NaN
            "inf,0.10;0.75,0.10;0.75,0.90;0.25,0.90",  # Inf
            "0.1,0.1;0.5,0.1;0.9,0.1;0.5,0.5",  # collinear top edge
            "0.2,0.2;0.8,0.8;0.8,0.2;0.2,0.8",  # self-intersecting bowtie
            "0.25,0.10;0.25,0.90;0.75,0.90;0.75,0.10",  # counter-clockwise order
            123,
            ["0,0"],
        )
        for bad in invalid_corners:
            with pytest.raises(ValidationError, match="MANUAL_SCREEN_CORNERS"):
                Settings.model_validate({"MANUAL_SCREEN_CORNERS": bad})


def test_manual_corner_parsing_formatting_and_perspective_warp():
    frame, dst_quad = _build_synthetic_phone_scene()
    frame_h, frame_w = frame.shape[:2]
    corners_str = _quad_px_to_env_str(dst_quad, frame_w, frame_h)

    parsed = parse_manual_screen_corners(corners_str)
    assert len(parsed) == 4
    cfg = ManualScreenCropConfig(corners=parsed, output_width=360, output_height=800)
    result = apply_manual_screen_crop(frame, cfg)

    assert result.image.shape == (800, 360, 3)
    assert result.homography.shape == (3, 3)
    assert result.pixel_points.shape == (4, 2)
    _assert_upright_quadrants(result.image)

    with pytest.raises(ValueError, match="empty camera frame"):
        apply_manual_screen_crop(np.zeros((0, 0, 3), dtype=np.uint8), cfg)

    tiny_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="too small"):
        apply_manual_screen_crop(tiny_frame, cfg)

    with pytest.raises(ValueError, match="positive integers"):
        ManualScreenCropConfig(corners=parsed, output_width=0, output_height=800)
    with pytest.raises(ValueError, match="positive integers"):
        ManualScreenCropConfig(corners=parsed, output_width=360, output_height=True)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.asyncio
async def test_touch_api_manual_crop_across_rotations_and_ignores_aruco_margins(
    rotation: int, monkeypatch
):
    app = create_touch_api_app()
    upright_frame, dst_quad = _build_synthetic_phone_scene()
    upright_h, upright_w = upright_frame.shape[:2]
    corners_str = _quad_px_to_env_str(dst_quad, upright_w, upright_h)

    inverse_cv_rot = {
        0: None,
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,
    }[rotation]
    camera_frame = (
        upright_frame if inverse_cv_rot is None else cv2.rotate(upright_frame, inverse_cv_rot)
    )

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, camera_frame)

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", str(rotation))
    monkeypatch.setenv("USE_ARUCO_CROP", "false")
    monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "true")
    monkeypatch.setenv("MANUAL_SCREEN_CORNERS", corners_str)
    monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "360")
    monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "800")
    # ARUCO_CROP_* margins must NOT be applied to manual 4-corner screen crop.
    monkeypatch.setenv("ARUCO_CROP_TOP", "0.2")
    monkeypatch.setenv("ARUCO_CROP_BOTTOM", "0.2")
    monkeypatch.setenv("ARUCO_CROP_LEFT", "0.2")
    monkeypatch.setenv("ARUCO_CROP_RIGHT", "0.2")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ),
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
        ):
            health_data = (await http_client.get("/health")).json()
            assert health_data["aruco_crop_enabled"] is False
            assert health_data["manual_screen_crop_enabled"] is True
            assert health_data["manual_screen_corners_configured"] is True
            assert health_data["physical_camera_rotation"] == rotation

            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["screen_width"] == 360
            assert data["screen_height"] == 800
            assert "manually cropped" in data["message"]
            assert mock_adb.await_count == 0

            decoded_bytes = base64.b64decode(data["image_base64"])
            decoded_bgr = cv2.imdecode(
                np.frombuffer(decoded_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            assert decoded_bgr is not None
            assert decoded_bgr.shape == (800, 360, 3)
            _assert_upright_quadrants(decoded_bgr)


@pytest.mark.asyncio
async def test_touch_api_aruco_precedence_adb_safety_and_missing_or_invalid_corners(monkeypatch):
    app = create_touch_api_app()
    aruco_frame = _build_aruco_scene()
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, aruco_frame)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(return_value=b"fake-adb-png"),
            ) as mock_adb,
        ):
            # 1. USE_ARUCO_CROP=true takes precedence over USE_MANUAL_SCREEN_CROP=true even without corners.
            monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
            monkeypatch.setenv("USE_ARUCO_CROP", "true")
            monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "true")
            monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)
            monkeypatch.setenv("ARUCO_DICT", "DICT_6X6_250")
            monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "360")
            monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "800")

            h_aruco = (await http_client.get("/health")).json()
            assert h_aruco["aruco_crop_enabled"] is True
            assert h_aruco["manual_screen_crop_enabled"] is False
            r_aruco = await http_client.get("/screenshot")
            assert r_aruco.status_code == 200
            assert "ArUco-rectified" in r_aruco.json()["message"]
            assert mock_adb.await_count == 0

            # 2. USE_ARUCO_CROP=false + USE_MANUAL_SCREEN_CROP=true with missing/invalid corners returns 500 cleanly.
            mock_cap_cls.reset_mock()
            monkeypatch.setenv("USE_ARUCO_CROP", "false")
            for bad_val in (None, "", "0.1,0.1;0.9,0.1;0.9,0.9"):
                if bad_val is None:
                    monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)
                else:
                    monkeypatch.setenv("MANUAL_SCREEN_CORNERS", bad_val)

                h_bad = (await http_client.get("/health")).json()
                assert h_bad["manual_screen_crop_enabled"] is True
                assert h_bad["manual_screen_corners_configured"] is False

                r_bad = await http_client.get("/screenshot")
                assert r_bad.status_code == 500
                d_bad = r_bad.json()
                assert d_bad["ok"] is False
                assert d_bad["image_base64"] is None
                assert "MANUAL_SCREEN_CORNERS" in (d_bad["error"] or "")

            mock_cap_cls.assert_not_called()
            assert mock_adb.await_count == 0

            # 3. USE_PHYSICAL_CAMERA=false always routes to ADB even with USE_MANUAL_SCREEN_CROP=true.
            monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
            with patch(
                "artemis.interfaces.touch_api.server._extract_image_dimensions",
                return_value=(1080, 2400),
            ):
                r_adb = await http_client.get("/screenshot")
                assert r_adb.status_code == 200
                assert mock_adb.await_count == 1
                assert base64.b64decode(r_adb.json()["image_base64"]) == b"fake-adb-png"
                mock_cap_cls.assert_not_called()


@pytest.mark.asyncio
async def test_manual_cropped_screenshot_preserves_real_device_resolution_for_tap_scaling(
    monkeypatch,
):
    mock_underlying_actuator = MockActuator(width=1080, height=2400)
    app = create_touch_api_app(actuator=mock_underlying_actuator)
    test_context = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="manual-crop-device",
            device_width=1080,
            device_height=2400,
        ),
    )

    frame, dst_quad = _build_synthetic_phone_scene()
    corners_str = _quad_px_to_env_str(dst_quad, frame.shape[1], frame.shape[0])
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, frame)

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("USE_ARUCO_CROP", "false")
    monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "true")
    monkeypatch.setenv("MANUAL_SCREEN_CORNERS", corners_str)
    monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "720")
    monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "1600")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._query_adb_screen_size",
                new=AsyncMock(return_value=(1080, 2400)),
            ),
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ),
        ):
            actuator = HttpTouchActuator(test_context, client=http_client)
            screen_data = await actuator.get_screen_data()
            assert screen_data.width == 1080
            assert screen_data.height == 2400
            assert test_context.device.device_width == 1080
            assert test_context.device.device_height == 2400

            decoded = Image.open(BytesIO(base64.b64decode(screen_data.base64)))
            assert decoded.size == (720, 1600)

            tap_res = await actuator.click(500, 500)
            assert tap_res.ok
            assert mock_underlying_actuator.action_history[-1]["x"] == 540
            assert mock_underlying_actuator.action_history[-1]["y"] == 1200


def test_manual_screen_crop_hot_reloads_from_dotenv(monkeypatch, tmp_path: Path):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "USE_PHYSICAL_CAMERA=true",
                "USE_ARUCO_CROP=true",
                "USE_MANUAL_SCREEN_CROP=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(touch_server, "_camera_dotenv_candidates", lambda: [dotenv_file])
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset())
    monkeypatch.setattr(touch_server, "_DOTENV_MTIMES", {})
    monkeypatch.setattr(touch_server, "_DOTENV_LOADED_CAMERA_KEYS", set())
    for key in touch_server._CAMERA_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    assert touch_server._use_aruco_crop() is True
    assert touch_server._use_manual_screen_crop() is False

    stat_1 = dotenv_file.stat()
    dotenv_file.write_text(
        "\n".join(
            [
                "USE_PHYSICAL_CAMERA=true",
                "USE_ARUCO_CROP=false",
                "USE_MANUAL_SCREEN_CROP=true",
                "ARUCO_OUTPUT_WIDTH=720",
                "ARUCO_OUTPUT_HEIGHT=1600",
                "MANUAL_SCREEN_CORNERS=0.20,0.10;0.80,0.10;0.80,0.90;0.20,0.90",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_1.st_atime_ns, stat_1.st_mtime_ns + 1_000_000_000))

    assert touch_server._use_aruco_crop() is False
    assert touch_server._use_manual_screen_crop() is True
    cfg = touch_server._manual_screen_crop_config()
    assert cfg.output_width == 720
    assert cfg.output_height == 1600
    assert cfg.corners == (
        (0.20, 0.10),
        (0.80, 0.10),
        (0.80, 0.90),
        (0.20, 0.90),
    )

    # Removing MANUAL_SCREEN_CORNERS from .env clears env + settings back to None.
    stat_2 = dotenv_file.stat()
    dotenv_file.write_text(
        "USE_PHYSICAL_CAMERA=true\nUSE_ARUCO_CROP=false\nUSE_MANUAL_SCREEN_CROP=true\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_2.st_atime_ns, stat_2.st_mtime_ns + 2_000_000_000))

    assert touch_server._use_manual_screen_crop() is True
    assert os.environ.get("MANUAL_SCREEN_CORNERS") is None
    assert settings.MANUAL_SCREEN_CORNERS is None
    with pytest.raises(ValueError, match="MANUAL_SCREEN_CORNERS is not set"):
        touch_server._manual_screen_crop_config()

    # Pre-existing process env overrides must never be clobbered by .env reloads.
    override_val = "0.25,0.15;0.75,0.15;0.75,0.85;0.25,0.85"
    monkeypatch.setenv("MANUAL_SCREEN_CORNERS", override_val)
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset({"MANUAL_SCREEN_CORNERS"}))
    stat_3 = dotenv_file.stat()
    dotenv_file.write_text(
        "\n".join(
            [
                "USE_PHYSICAL_CAMERA=true",
                "USE_ARUCO_CROP=false",
                "USE_MANUAL_SCREEN_CROP=true",
                "MANUAL_SCREEN_CORNERS=0.10,0.10;0.90,0.10;0.90,0.90;0.10,0.90",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_3.st_atime_ns, stat_3.st_mtime_ns + 3_000_000_000))
    cfg_override = touch_server._manual_screen_crop_config()
    assert cfg_override.corners == parse_manual_screen_corners(override_val)


def test_calibrate_screen_corners_helpers_and_capture_settings():
    assert cal_cli.compute_display_scale(1920, 1080, max_dim=960) == pytest.approx(0.5)
    assert cal_cli.compute_display_scale(640, 480, max_dim=900) == pytest.approx(1.0)

    nx, ny = cal_cli.display_point_to_normalized(
        disp_x=200.0,
        disp_y=150.0,
        frame_width=1001,
        frame_height=601,
        display_scale=0.5,
    )
    assert nx == pytest.approx(0.4)
    assert ny == pytest.approx(0.5)
    assert cal_cli.display_point_to_normalized(-10.0, 9999.0, 800, 600, 1.0) == (0.0, 1.0)

    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, fake_frame)

    with (
        patch(
            "scripts.calibrate_screen_corners._camera_backends",
            return_value=[("DSHOW", 700)],
        ),
        patch(
            "scripts.calibrate_screen_corners.cv2.VideoCapture",
            return_value=fake_cap,
        ) as mock_cap_cls,
        patch("scripts.calibrate_screen_corners.time.sleep"),
    ):
        captured = cal_cli.capture_camera_frame(
            1,
            width=1920,
            height=1080,
            fps=30,
            fourcc="MJPG",
        )
        assert captured is fake_frame
        mock_cap_cls.assert_called_once_with(1, 700)
        assert fake_cap.set.call_args_list == [
            call(cv2.CAP_PROP_BUFFERSIZE, 1),
            call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            call(cv2.CAP_PROP_FRAME_WIDTH, 1920),
            call(cv2.CAP_PROP_FRAME_HEIGHT, 1080),
            call(cv2.CAP_PROP_FPS, 30),
        ]
        fake_cap.release.assert_called_once()


def test_calibrate_screen_corners_cli_interactive_accept_and_cancel(tmp_path: Path, capsys):
    upright_frame, dst_quad = _build_synthetic_phone_scene()
    sideways_frame = cv2.rotate(upright_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    input_path = tmp_path / "phone_sideways.png"
    cv2.imwrite(str(input_path), sideways_frame)
    out_dir = tmp_path / "cal_previews"

    display_scale = cal_cli.compute_display_scale(
        upright_frame.shape[1], upright_frame.shape[0], max_dim=900
    )

    def _to_disp(pt: np.ndarray) -> tuple[int, int]:
        return (
            int(round(float(pt[0]) * display_scale)),
            int(round(float(pt[1]) * display_scale)),
        )

    callbacks: dict[str, object] = {}
    shown_windows: dict[str, np.ndarray] = {}
    step = [0]

    def _set_mouse_cb(win_name: str, cb) -> None:
        callbacks[win_name] = cb

    def _imshow(win_name: str, img: np.ndarray) -> None:
        shown_windows[win_name] = img.copy()

    def _wait_key(_delay: int) -> int:
        cb = callbacks[cal_cli._MAIN_WINDOW]
        idx = step[0]
        step[0] += 1
        if idx == 0:
            for pt in (dst_quad[0], dst_quad[1], dst_quad[2]):
                dx, dy = _to_disp(pt)
                cb(cv2.EVENT_LBUTTONDOWN, dx, dy, 0, None)
            # Click an intentionally shifted BL corner first, then undo on the next step.
            cb(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)
            return -1
        if idx == 1:
            return ord("u")
        if idx == 2:
            dx, dy = _to_disp(dst_quad[3])
            cb(cv2.EVENT_LBUTTONDOWN, dx, dy, 0, None)
            return -1
        return 13

    with (
        patch("scripts.calibrate_screen_corners.cv2.namedWindow"),
        patch("scripts.calibrate_screen_corners.cv2.setMouseCallback", side_effect=_set_mouse_cb),
        patch("scripts.calibrate_screen_corners.cv2.imshow", side_effect=_imshow),
        patch("scripts.calibrate_screen_corners.cv2.waitKey", side_effect=_wait_key),
        patch("scripts.calibrate_screen_corners.cv2.destroyWindow"),
        patch("scripts.calibrate_screen_corners.cv2.destroyAllWindows") as mock_destroy_all,
    ):
        exit_code = cal_cli.main(
            [
                "--image",
                str(input_path),
                "--rotate",
                "90",
                "--width",
                "360",
                "--height",
                "800",
                "--output-dir",
                str(out_dir),
            ]
        )

    assert exit_code == 0
    assert mock_destroy_all.call_count >= 1
    assert cal_cli._PREVIEW_WINDOW in shown_windows

    out_text = capsys.readouterr().out
    assert "USE_ARUCO_CROP=false" in out_text
    assert "USE_MANUAL_SCREEN_CROP=true" in out_text
    assert "PHYSICAL_CAMERA_ROTATION=90" in out_text

    corners_line = next(
        line for line in out_text.splitlines() if line.startswith("MANUAL_SCREEN_CORNERS=")
    )
    corners_value = corners_line.split("=", 1)[1]
    parsed_corners = parse_manual_screen_corners(corners_value)
    warped = apply_manual_screen_crop(
        upright_frame,
        ManualScreenCropConfig(corners=parsed_corners, output_width=360, output_height=800),
    )
    _assert_upright_quadrants(warped.image)

    corners_preview = out_dir / "manual_corners_preview.jpg"
    warped_preview = out_dir / "manual_warped_preview.jpg"
    assert corners_preview.is_file()
    assert warped_preview.is_file()
    with Image.open(warped_preview) as saved_img:
        assert saved_img.size == (360, 800)

    # Verify cancel ('q') exits cleanly with 1 and prints no MANUAL_SCREEN_CORNERS line.
    with (
        patch("scripts.calibrate_screen_corners.cv2.namedWindow"),
        patch("scripts.calibrate_screen_corners.cv2.setMouseCallback"),
        patch("scripts.calibrate_screen_corners.cv2.imshow"),
        patch("scripts.calibrate_screen_corners.cv2.waitKey", return_value=ord("q")),
        patch("scripts.calibrate_screen_corners.cv2.destroyAllWindows"),
    ):
        cancel_code = cal_cli.main(["--image", str(input_path), "--rotate", "90"])

    assert cancel_code == 1
    cancel_out = capsys.readouterr().out
    assert "MANUAL_SCREEN_CORNERS=" not in cancel_out

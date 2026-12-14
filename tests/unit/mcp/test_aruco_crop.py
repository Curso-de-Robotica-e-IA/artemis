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

"""Unit tests for ArUco perspective correction, cropping, caching, and Touch API wiring."""

import base64
from io import BytesIO
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
import httpx
import numpy as np
from PIL import Image
import pytest

from artemis.config.settings import settings
from artemis.interfaces.touch_api import server as touch_server
from artemis.interfaces.touch_api.aruco_crop import (
    ArucoCropConfig,
    ArucoScreenCropper,
    detect_aruco_quad,
    resolve_aruco_dictionary,
)
from artemis.interfaces.touch_api.server import create_touch_api_app
from scripts.detect_aruco_jig import main as detect_aruco_jig_main


def _build_synthetic_aruco_jig_frame(
    *,
    dict_name: str = "DICT_6X6_250",
    marker_ids: tuple[int, int, int, int] = (10, 11, 12, 13),
    occlude_marker_idx: int | None = None,
) -> np.ndarray:
    """Creates a perspective-warped desk scene containing a 4-quadrant screen and 4 ArUco tabs."""
    _, dict_id = resolve_aruco_dictionary(dict_name)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)

    board_w, board_h = 700, 1200
    board = np.full((board_h, board_w, 3), 235, dtype=np.uint8)

    # Outer dark bezel + 4 distinctly colored inner screen quadrants for spatial orientation verification:
    # TL=Blue (230,20,20), TR=Green (20,230,20), BR=Red (20,20,230), BL=Yellow (20,230,230) in BGR.
    bezel_x0, bezel_x1 = 150, 550
    bezel_y0, bezel_y1 = 150, 1050
    board[bezel_y0:bezel_y1, bezel_x0:bezel_x1] = (40, 40, 40)

    scr_x0, scr_x1 = 190, 510
    scr_y0, scr_y1 = 240, 960
    mid_x = (scr_x0 + scr_x1) // 2
    mid_y = (scr_y0 + scr_y1) // 2
    board[scr_y0:mid_y, scr_x0:mid_x] = (230, 20, 20)
    board[scr_y0:mid_y, mid_x:scr_x1] = (20, 230, 20)
    board[mid_y:scr_y1, mid_x:scr_x1] = (20, 20, 230)
    board[mid_y:scr_y1, scr_x0:mid_x] = (20, 230, 230)

    # Place 4 corner ArUco markers with mixed rotations so inner-corner extraction is tested.
    marker_size = 110
    placements = [
        (30, 30, 0),
        (board_w - 30 - marker_size, 30, 1),
        (board_w - 30 - marker_size, board_h - 30 - marker_size, 2),
        (30, board_h - 30 - marker_size, 3),
    ]
    for idx, (mx, my, rot_k) in enumerate(placements):
        if occlude_marker_idx == idx:
            continue
        tag = cv2.aruco.generateImageMarker(aruco_dict, marker_ids[idx], marker_size)
        if rot_k:
            tag = np.rot90(tag, k=rot_k)
        board[my : my + marker_size, mx : mx + marker_size] = cv2.cvtColor(
            tag, cv2.COLOR_GRAY2BGR
        )

    # Apply realistic camera tilt & offset onto a textured desk background (1280x960).
    desk_w, desk_h = 1280, 960
    src_quad = np.array(
        [[0.0, 0.0], [board_w - 1.0, 0.0], [board_w - 1.0, board_h - 1.0], [0.0, board_h - 1.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [[360.0, 90.0], [870.0, 115.0], [955.0, 865.0], [290.0, 830.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    frame = cv2.warpPerspective(
        board,
        matrix,
        (desk_w, desk_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(110, 95, 80),
    )
    return frame


@pytest.fixture(autouse=True)
def _reset_touch_api_camera_and_aruco(monkeypatch):
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_DRAIN_MS", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "0")
    monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "false")
    monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_WIDTH", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_HEIGHT", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FPS", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FOURCC", raising=False)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_ROTATION", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_DRAIN_MS", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", 0)
    monkeypatch.setattr(settings, "USE_MANUAL_SCREEN_CROP", False)
    monkeypatch.setattr(settings, "MANUAL_SCREEN_CORNERS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_WIDTH", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_HEIGHT", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FPS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FOURCC", None)
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()
    yield
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()


def test_aruco_detect_orders_corners_and_warps_perspective():
    frame = _build_synthetic_aruco_jig_frame(
        dict_name="DICT_6X6_250", marker_ids=(10, 11, 12, 13)
    )
    detection = detect_aruco_quad(frame, "DICT_6X6_250")
    assert detection.ordered_ids == (10, 11, 12, 13)
    assert detection.ordered_points is not None
    assert detection.ordered_points.shape == (4, 2)

    cropper = ArucoScreenCropper()
    cfg = ArucoCropConfig(dict_name="DICT_6X6_250", output_width=360, output_height=800)
    result = cropper.process_frame(frame, cfg, camera_index=1)

    assert result.used_cached_homography is False
    assert result.image.shape == (800, 360, 3)

    # Verify quadrants remain in true TL(Blue), TR(Green), BR(Red), BL(Yellow) positions.
    tl_bgr = result.image[250, 90]
    tr_bgr = result.image[250, 270]
    br_bgr = result.image[550, 270]
    bl_bgr = result.image[550, 90]
    assert tl_bgr[0] > 180 and tl_bgr[2] < 60
    assert tr_bgr[1] > 180 and tr_bgr[0] < 60 and tr_bgr[2] < 60
    assert br_bgr[2] > 180 and br_bgr[0] < 60
    assert bl_bgr[1] > 180 and bl_bgr[2] > 180 and bl_bgr[0] < 60


def test_aruco_crop_applies_normalized_margins():
    frame = _build_synthetic_aruco_jig_frame(dict_name="DICT_6X6_250")
    cropper = ArucoScreenCropper()
    # Inner corners are at (140, 140)..(560, 1060) => width=420, height=920.
    # Screen inside sits at x=[190..510], y=[240..960] (~12% left/right, ~11% top/bottom).
    cfg = ArucoCropConfig(
        dict_name="DICT_6X6_250",
        output_width=400,
        output_height=800,
        crop_top=0.15,
        crop_bottom=0.15,
        crop_left=0.15,
        crop_right=0.15,
    )
    result = cropper.process_frame(frame, cfg, camera_index=1)

    # 400 * (1 - 0.30) = 280; 800 * (1 - 0.30) = 560.
    assert result.image.shape == (560, 280, 3)
    # Entire cropped output must exclude the white outer tab background (mean B/G/R not near 235).
    edge_mean = float(result.image[5, 5].mean())
    assert edge_mean < 200.0


def test_aruco_crop_caches_homography_on_marker_occlusion_and_errors_without_cache():
    frame_full = _build_synthetic_aruco_jig_frame(dict_name="DICT_6X6_250")
    frame_occluded = _build_synthetic_aruco_jig_frame(
        dict_name="DICT_6X6_250", occlude_marker_idx=2
    )

    cfg = ArucoCropConfig(dict_name="DICT_6X6_250", output_width=360, output_height=800)

    # Fresh cropper with no cached homography must raise a clear error when < 4 markers are visible.
    cold_cropper = ArucoScreenCropper()
    with pytest.raises(RuntimeError, match="3/4 markers"):
        cold_cropper.process_frame(frame_occluded, cfg, camera_index=1)

    # Establish cache from a full frame, then occlude one marker on the next frame.
    res_initial = cold_cropper.process_frame(frame_full, cfg, camera_index=1)
    assert res_initial.used_cached_homography is False
    assert cold_cropper.has_cached_homography is True

    res_cached = cold_cropper.process_frame(frame_occluded, cfg, camera_index=1)
    assert res_cached.used_cached_homography is True
    assert res_cached.image.shape == (800, 360, 3)


def test_aruco_crop_cache_invalidation_rules():
    frame_full = _build_synthetic_aruco_jig_frame(dict_name="DICT_6X6_250")
    frame_occluded = _build_synthetic_aruco_jig_frame(
        dict_name="DICT_6X6_250", occlude_marker_idx=1
    )
    cropper = ArucoScreenCropper()

    cfg_base = ArucoCropConfig(dict_name="DICT_6X6_250", output_width=360, output_height=800)
    cropper.process_frame(frame_full, cfg_base, camera_index=1)

    # Changing normalized margins still reuses the homography cached for the same output dimensions.
    cfg_margins = ArucoCropConfig(
        dict_name="DICT_6X6_250",
        output_width=360,
        output_height=800,
        crop_top=0.1,
        crop_bottom=0.1,
        crop_left=0.1,
        crop_right=0.1,
    )
    res_margins = cropper.process_frame(frame_occluded, cfg_margins, camera_index=1)
    assert res_margins.used_cached_homography is True
    assert res_margins.image.shape == (640, 288, 3)

    # Changing camera_index or output dimensions invalidates the cached homography.
    with pytest.raises(RuntimeError, match="no cached homography"):
        cropper.process_frame(frame_occluded, cfg_base, camera_index=2)
    cfg_resized = ArucoCropConfig(dict_name="DICT_6X6_250", output_width=720, output_height=1600)
    with pytest.raises(RuntimeError, match="no cached homography"):
        cropper.process_frame(frame_occluded, cfg_resized, camera_index=1)


def test_aruco_dictionary_resolution_and_config_validation():
    for name in ("DICT_6X6_250", "dict_4x4_50", "DICT_5X5_100", "DICT_APRILTAG_36h11"):
        canonical, dict_id = resolve_aruco_dictionary(name)
        assert canonical.startswith("DICT_")
        assert isinstance(dict_id, int)

    with pytest.raises(ValueError, match="Unknown ARUCO_DICT"):
        resolve_aruco_dictionary("DICT_DOES_NOT_EXIST")

    with pytest.raises(ValueError, match="ARUCO_CROP_TOP"):
        ArucoCropConfig(crop_top=0.5)
    with pytest.raises(ValueError, match="ARUCO_CROP_LEFT"):
        ArucoCropConfig(crop_left=-0.05)


@pytest.mark.asyncio
async def test_touch_api_screenshot_route_aruco_toggle_and_adb_safety(monkeypatch):
    app = create_touch_api_app()
    raw_frame = _build_synthetic_aruco_jig_frame(dict_name="DICT_6X6_250")
    raw_h, raw_w = raw_frame.shape[:2]

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, raw_frame)

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("ARUCO_DICT", "DICT_6X6_250")
    monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "400")
    monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "800")
    monkeypatch.setenv("ARUCO_CROP_TOP", "0.1")
    monkeypatch.setenv("ARUCO_CROP_BOTTOM", "0.1")
    monkeypatch.setenv("ARUCO_CROP_LEFT", "0.1")
    monkeypatch.setenv("ARUCO_CROP_RIGHT", "0.1")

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
                new=AsyncMock(return_value=b"fake-adb-png"),
            ) as mock_adb,
        ):
            # 1. USE_ARUCO_CROP=false preserves raw physical camera frame dimensions untouched.
            monkeypatch.setenv("USE_ARUCO_CROP", "false")
            h_raw = (await http_client.get("/health")).json()
            assert h_raw["aruco_crop_enabled"] is False
            r_raw = await http_client.get("/screenshot")
            assert r_raw.status_code == 200
            d_raw = r_raw.json()
            assert d_raw["screen_width"] == raw_w
            assert d_raw["screen_height"] == raw_h
            assert mock_adb.await_count == 0

            # 2. USE_ARUCO_CROP=true warps & crops to 320x640 (400*0.8 x 800*0.8).
            monkeypatch.setenv("USE_ARUCO_CROP", "true")
            r_aruco = await http_client.get("/screenshot")
            assert r_aruco.status_code == 200
            d_aruco = r_aruco.json()
            assert d_aruco["ok"] is True
            assert d_aruco["screen_width"] == 320
            assert d_aruco["screen_height"] == 640
            assert "ArUco-rectified" in d_aruco["message"]
            decoded_bytes = base64.b64decode(d_aruco["image_base64"])
            with Image.open(BytesIO(decoded_bytes)) as img:
                assert img.format == "JPEG"
                assert img.size == (320, 640)

            h_aruco = (await http_client.get("/health")).json()
            assert h_aruco["aruco_crop_enabled"] is True
            assert h_aruco["aruco_dict"] == "DICT_6X6_250"
            assert h_aruco["aruco_homography_cached"] is True

            # 3. USE_PHYSICAL_CAMERA=false still invokes ADB fallback even with USE_ARUCO_CROP=true.
            monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
            with patch(
                "artemis.interfaces.touch_api.server._extract_image_dimensions",
                return_value=(1080, 2400),
            ):
                r_adb = await http_client.get("/screenshot")
                assert r_adb.status_code == 200
                assert mock_adb.await_count == 1
                assert base64.b64decode(r_adb.json()["image_base64"]) == b"fake-adb-png"


def test_aruco_env_flags_hot_reload_from_dotenv(monkeypatch, tmp_path: Path):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "USE_PHYSICAL_CAMERA=true",
                "PHYSICAL_CAMERA_INDEX=1",
                "USE_ARUCO_CROP=true",
                "ARUCO_DICT=DICT_4X4_50",
                "ARUCO_OUTPUT_WIDTH=720",
                "ARUCO_OUTPUT_HEIGHT=1600",
                "ARUCO_CROP_TOP=0.12",
                "ARUCO_CROP_BOTTOM=0.08",
                "ARUCO_CROP_LEFT=0.05",
                "ARUCO_CROP_RIGHT=0.06",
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
    cfg1 = touch_server._aruco_crop_config()
    assert cfg1.dict_name == "DICT_4X4_50"
    assert cfg1.output_width == 720
    assert cfg1.output_height == 1600
    assert cfg1.crop_top == pytest.approx(0.12)
    assert cfg1.crop_bottom == pytest.approx(0.08)
    assert cfg1.crop_left == pytest.approx(0.05)
    assert cfg1.crop_right == pytest.approx(0.06)

    stat_before = dotenv_file.stat()
    dotenv_file.write_text(
        "USE_PHYSICAL_CAMERA=true\nUSE_ARUCO_CROP=false\nARUCO_DICT=DICT_5X5_100\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000_000))
    assert touch_server._use_aruco_crop() is False
    assert touch_server._aruco_crop_config().dict_name == "DICT_5X5_100"


def test_detect_aruco_jig_cli_identifies_dict_and_saves_previews(tmp_path: Path, capsys):
    frame = _build_synthetic_aruco_jig_frame(
        dict_name="DICT_5X5_100", marker_ids=(1, 2, 3, 4)
    )
    input_path = tmp_path / "jig_frame.png"
    cv2.imwrite(str(input_path), frame)
    out_dir = tmp_path / "previews"

    exit_code = detect_aruco_jig_main(
        [
            "--image",
            str(input_path),
            "--output-dir",
            str(out_dir),
            "--width",
            "360",
            "--height",
            "800",
            "--crop-top",
            "0.1",
            "--crop-bottom",
            "0.1",
            "--crop-left",
            "0.1",
            "--crop-right",
            "0.1",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "DICT_5X5_100" in captured.out
    assert "(1, 2, 3, 4)" in captured.out

    detected_preview = out_dir / "aruco_detected_preview.jpg"
    warped_preview = out_dir / "aruco_warped_preview.jpg"
    assert detected_preview.is_file()
    assert warped_preview.is_file()
    with Image.open(warped_preview) as warped_img:
        assert warped_img.size == (288, 640)

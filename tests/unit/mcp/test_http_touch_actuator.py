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

"""Tests for HttpTouchActuator and the HTTP Touch API server."""

import base64
from io import BytesIO
import os
from pathlib import Path
import time
from unittest.mock import AsyncMock, MagicMock, call, patch

import cv2
import httpx
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from artemis.clients.http_screenshot import (
    MIN_PHYSICAL_CAMERA_TIMEOUT_S,
    HttpScreenshotError,
    _resolve_timeout,
    fetch_http_screenshot,
)
from artemis.config.settings import Settings, settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.interfaces.touch_api import server as touch_server
from artemis.interfaces.touch_api.aruco_crop import resolve_aruco_dictionary
from artemis.interfaces.touch_api.server import create_touch_api_app
from artemis.mcp.action_manifest import DEVICE_ACTIONS, validate_actuator
from artemis.mcp.actuators import (
    Actuator,
    AdbActuator,
    HttpTouchActuator,
    MockActuator,
    create_actuator,
)
from artemis.platform import platform
from scripts.detect_aruco_jig import main as detect_aruco_jig_main


@pytest.fixture(autouse=True)
def _reset_persistent_physical_camera(monkeypatch):
    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setenv("USE_ARUCO_CROP", "false")
    monkeypatch.setenv("USE_MANUAL_SCREEN_CROP", "false")
    monkeypatch.delenv("MANUAL_SCREEN_CORNERS", raising=False)
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "0")
    monkeypatch.delenv("PHYSICAL_CAMERA_WIDTH", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_HEIGHT", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FPS", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_FOURCC", raising=False)
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setenv("PHYSICAL_CAMERA_FLUSH_FRAMES", str(touch_server._CAMERA_FLUSH_FRAMES))
    monkeypatch.setenv("PHYSICAL_CAMERA_DRAIN_MS", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "0")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.setattr(settings, "USE_ARUCO_CROP", False)
    monkeypatch.setattr(settings, "USE_MANUAL_SCREEN_CROP", False)
    monkeypatch.setattr(settings, "MANUAL_SCREEN_CORNERS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_ROTATION", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_WIDTH", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_HEIGHT", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FPS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FOURCC", None)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FLUSH_FRAMES", touch_server._CAMERA_FLUSH_FRAMES)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_DRAIN_MS", 0)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", 0)
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()
    yield
    touch_server.close_physical_camera()
    touch_server.reset_aruco_homography_cache()


@pytest.fixture
def mock_underlying_actuator() -> MockActuator:
    return MockActuator(width=1080, height=2400)


@pytest.fixture
def touch_app(mock_underlying_actuator: MockActuator):
    return create_touch_api_app(actuator=mock_underlying_actuator)


@pytest.fixture
def test_context() -> ArtemisContext:
    return ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="test-device-123",
            device_width=1080,
            device_height=2400,
        ),
    )


def _make_client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def test_actuator_protocol_and_capabilities(test_context: ArtemisContext, touch_app, monkeypatch):
    from artemis.mcp.actuators.adb import NON_INVASIVE_EXCLUDED_ACTIONS

    client = _make_client(touch_app)
    actuator = HttpTouchActuator(test_context, client=client)

    assert isinstance(actuator, Actuator)
    assert isinstance(actuator, AdbActuator)
    assert isinstance(actuator, HttpTouchActuator)
    assert actuator.capabilities() == DEVICE_ACTIONS - NON_INVASIVE_EXCLUDED_ACTIONS
    assert "manage_app" not in actuator.capabilities()
    assert "input_text" not in actuator.capabilities()
    assert "open_link" not in actuator.capabilities()
    assert "wait_for_text" not in actuator.capabilities()
    assert "focus_and_clear_text" not in actuator.capabilities()
    assert "erase_one_char" not in actuator.capabilities()
    assert "press_key" not in actuator.capabilities()
    # Contract validation must pass with zero violations
    validate_actuator(actuator)

    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
    assert "press_key" in actuator.capabilities()
    validate_actuator(actuator)


@pytest.mark.asyncio
async def test_device_configuration_route(touch_app):
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1440, 3200)),
        ) as mock_query:
            resp = await http_client.post("/device", json={"device_id": "192.168.1.50:5555"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["device_id"] == "192.168.1.50:5555"
            assert data["screen_width"] == 1440
            assert data["screen_height"] == 3200
            mock_query.assert_awaited_once_with("192.168.1.50:5555")

            # Health endpoint should reflect the updated active device
            health_resp = await http_client.get("/health")
            assert health_resp.status_code == 200
            health_data = health_resp.json()
            assert health_data["status"] == "ok"
            assert health_data["device"]["device_id"] == "192.168.1.50:5555"
            assert health_data["device"]["screen_width"] == 1440
            assert health_data["device"]["screen_height"] == 3200


@pytest.mark.asyncio
async def test_auto_sync_device_configuration_on_first_action(
    test_context: ArtemisContext,
    touch_app,
):
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1080, 2400)),
        ) as mock_query:
            actuator = HttpTouchActuator(test_context, client=http_client)
            assert actuator._synced_device_id is None

            # First action should auto-sync device
            res1 = await actuator.click(500, 500)
            assert res1.ok
            assert actuator._synced_device_id == "test-device-123"
            assert mock_query.await_count == 1

            # Second action with same device should not trigger another sync
            res2 = await actuator.click(600, 600)
            assert res2.ok
            assert mock_query.await_count == 1


@pytest.mark.asyncio
async def test_touch_routes_delegation(
    test_context: ArtemisContext,
    touch_app,
    mock_underlying_actuator: MockActuator,
):
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1080, 2400)),
        ):
            actuator = HttpTouchActuator(test_context, client=http_client)

            # 1. Tap (/tap)
            res_tap = await actuator.click(500, 500)
            assert res_tap.ok
            assert "500, 500" in res_tap.message
            assert mock_underlying_actuator.action_history[-1]["action"] == "tap"

            # 2. Tap sequence (/tap-sequence)
            res_seq = await actuator.click_sequence([(100, 200), (800, 900)], delay_ms=20)
            assert res_seq.ok
            assert "[100, 200]" in res_seq.message

            # 3. Long press (/long-press)
            res_lp = await actuator.long_press(300, 400, duration_ms=1200)
            assert res_lp.ok
            assert "300, 400" in res_lp.message

            # 4. Swipe (/swipe)
            res_sw = await actuator.swipe((500, 800), (500, 200), duration_ms=350)
            assert res_sw.ok
            assert "[500, 800] to [500, 200]" in res_sw.message


@pytest.mark.asyncio
async def test_text_and_key_routes(
    test_context: ArtemisContext,
    touch_app,
    monkeypatch,
):
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1080, 2400)),
        ):
            actuator = HttpTouchActuator(test_context, client=http_client)

            # 1. Input text, focus_and_clear_text, erase_one_char, open_link, wait_for_text are disabled
            from artemis.mcp.action_types import ActionCode

            res_text = await actuator.input_text("Test Input")
            assert not res_text.ok
            assert res_text.code == ActionCode.UNSUPPORTED
            assert "Direct text injection is disabled in non-invasive mode" in res_text.message

            # 2. Focus and clear text disabled in non-invasive mode
            res_fc = await actuator.focus_and_clear_text(400, 300)
            assert not res_fc.ok
            assert res_fc.code == ActionCode.UNSUPPORTED

            # 3. Erase character disabled in non-invasive mode
            res_ec = await actuator.erase_one_char()
            assert not res_ec.ok
            assert res_ec.code == ActionCode.UNSUPPORTED

            # 4. Open link and wait_for_text disabled in non-invasive mode
            res_link = await actuator.open_link("https://example.com")
            assert not res_link.ok
            assert res_link.code == ActionCode.UNSUPPORTED

            res_wait = await actuator.wait_for_text("Settings")
            assert not res_wait.ok
            assert res_wait.code == ActionCode.UNSUPPORTED

            # 5. UI elements query returns empty list without touching device
            assert await actuator.get_ui_elements() == []

            # 6. Press key is disabled by default in pure visual mode, and works when DISABLE_ADB_KEY_EVENTS=false
            res_pk_disabled = await actuator.press_key("BACK")
            assert not res_pk_disabled.ok
            assert res_pk_disabled.code == ActionCode.UNSUPPORTED

            monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
            res_pk = await actuator.press_key("BACK")
            assert res_pk.ok


def test_create_actuator_factory(test_context: ArtemisContext, monkeypatch):
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "http")
    act_http = create_actuator(test_context)
    assert isinstance(act_http, HttpTouchActuator)

    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    act_adb = create_actuator(test_context)
    assert isinstance(act_adb, AdbActuator)
    assert not isinstance(act_adb, HttpTouchActuator)


@pytest.mark.asyncio
async def test_touch_api_validation_and_error_handling(touch_app):
    async with _make_client(touch_app) as http_client:
        # Invalid coordinate > 1000 should return 422
        resp_invalid = await http_client.post("/tap", json={"nx": 1500, "ny": 500})
        assert resp_invalid.status_code == 422
        data_invalid = resp_invalid.json()
        assert data_invalid["ok"] is False

        # Failure querying screen size in /device should return 500
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(side_effect=RuntimeError("Device offline")),
        ):
            resp_err = await http_client.post("/device", json={"device_id": "offline-device"})
            assert resp_err.status_code == 500
            data_err = resp_err.json()
            assert data_err["ok"] is False
            assert "Device offline" in (data_err["error"] or "")


@pytest.mark.asyncio
async def test_device_timeout_and_default_device_id_sync(touch_app):
    """POST /device must always be called (even for 'default' device_id) and use device_timeout_s (300s default)."""
    default_ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="default",
            device_width=1080,
            device_height=2400,
        ),
    )
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1080, 2400)),
        ) as mock_query:
            actuator = HttpTouchActuator(default_ctx, client=http_client)
            assert actuator.timeout_s == 30.0
            assert actuator.device_timeout_s == 300.0

            with patch.object(http_client, "post", wraps=http_client.post) as spy_post:
                res = await actuator.click(500, 500)
                assert res.ok
                assert actuator._synced_device_id == "default"
                mock_query.assert_awaited_once_with("default")

                # First call is POST /device with 300s timeout; second call is POST /tap with 30s timeout
                assert spy_post.await_count == 2
                device_call = spy_post.await_args_list[0]
                tap_call = spy_post.await_args_list[1]
                assert device_call.args[0].endswith("/device")
                assert device_call.kwargs["timeout"] == 300.0
                assert tap_call.args[0].endswith("/tap")
                assert tap_call.kwargs["timeout"] == 30.0


@pytest.mark.asyncio
async def test_agent_startup_mandatorily_calls_touch_api_device(monkeypatch):
    """When ARTEMIS_ACTUATOR_BACKEND='http', Agent initialization must call POST /device and wait before completing."""
    from artemis.mcp.action_types import ActionResult
    from artemis.sdk.agent import Agent
    from third_party.mobile_use.sdk.types.exceptions import AgentError

    HttpTouchActuator.reset_synced_devices()
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "http")
    monkeypatch.setattr(settings, "ARTEMIS_TOUCH_API_URL", "http://127.0.0.1:8001")
    monkeypatch.setattr(settings, "ARTEMIS_TOUCH_API_DEVICE_TIMEOUT_S", 240.0)
    monkeypatch.setenv("ARTEMIS_FAKE_LLM", "1")

    agent = Agent(device_id="robot-device-01")
    monkeypatch.setattr("third_party.mobile_use.sdk.agent.which", lambda _cmd: "/usr/bin/adb")
    monkeypatch.setattr(agent, "_init_clients", lambda **_kwargs: None)
    monkeypatch.setattr(
        agent,
        "_get_device_context",
        AsyncMock(
            return_value=DeviceContext(
                host_platform=platform.os_type.name,
                mobile_platform=DevicePlatform.ANDROID,
                device_id="robot-device-01",
                device_width=1080,
                device_height=2400,
            )
        ),
    )

    recorded_timeouts: list[float | None] = []

    async def _fake_post(self, path, payload, action=None, *, timeout_s=None):
        recorded_timeouts.append(timeout_s)
        assert path == "/device"
        assert payload == {"device_id": "robot-device-01"}
        return ActionResult.success(
            action=action or "configure_device",
            message="Device configured: robot-device-01 (1080x2400).",
        )

    with patch.object(HttpTouchActuator, "_post", new=_fake_post):
        ok = await agent.init()
        assert ok is True
        assert agent._initialized is True
        assert recorded_timeouts == [240.0]

        # Subsequent HttpTouchActuator created during task execution reuses the startup sync
        task_ctx = ArtemisContext(device=agent._device_context)
        task_actuator = HttpTouchActuator(task_ctx)
        assert task_actuator._synced_device_id == "robot-device-01"

    await agent.clean()
    assert HttpTouchActuator._synced_devices_by_url == {}

    # Verify startup fails with AgentError if POST /device fails
    agent_fail = Agent(device_id="robot-device-01")
    monkeypatch.setattr(agent_fail, "_init_clients", lambda **_kwargs: None)
    monkeypatch.setattr(
        agent_fail,
        "_get_device_context",
        AsyncMock(
            return_value=DeviceContext(
                host_platform=platform.os_type.name,
                mobile_platform=DevicePlatform.ANDROID,
                device_id="robot-device-01",
                device_width=1080,
                device_height=2400,
            )
        ),
    )
    with patch.object(
        HttpTouchActuator,
        "configure_device",
        new=AsyncMock(
            return_value=ActionResult.failure(
                action="configure_device",
                message="Robot calibration failed",
                detail="Robot arm timeout",
            )
        ),
    ):
        with pytest.raises(AgentError, match="Failed to configure device 'robot-device-01'"):
            await agent_fail.init()


def _encode_test_image(width: int, height: int, fmt: str) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(12, 34, 56)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_screenshot_route_uses_adb_when_physical_camera_disabled(touch_app, monkeypatch):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    png_bytes = _encode_test_image(100, 200, "PNG")

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(return_value=png_bytes),
            ) as mock_adb,
            patch("artemis.interfaces.touch_api.server.cv2.VideoCapture") as mock_cap,
        ):
            health_resp = await http_client.get("/health")
            assert health_resp.status_code == 200
            health_data = health_resp.json()
            assert health_data["screenshot_source"] == "adb"
            assert health_data["physical_camera_index"] is None

            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["screen_width"] == 100
            assert data["screen_height"] == 200
            assert base64.b64decode(data["image_base64"]) == png_bytes
            mock_adb.assert_awaited_once()
            mock_cap.assert_not_called()


@pytest.mark.asyncio
async def test_screenshot_route_uses_physical_camera_when_enabled(touch_app, monkeypatch):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            health_resp = await http_client.get("/health")
            assert health_resp.status_code == 200
            health_data = health_resp.json()
            assert health_data["screenshot_source"] == "physical_camera"
            assert health_data["physical_camera_index"] == 1

            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["screen_width"] == 320
            assert data["screen_height"] == 240
            assert "index 1" in data["message"]
            assert base64.b64decode(data["image_base64"]) == jpeg_bytes
            mock_cap_cls.assert_called_once()
            assert mock_cap_cls.call_args.args[0] == 1
            fake_cap.release.assert_not_called()
            assert fake_cap.grab.call_count >= 1
            touch_server.close_physical_camera()
            fake_cap.release.assert_called_once()
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_physical_camera_error_never_falls_back_to_adb(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ) as mock_cap_cls,
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 500
            data = resp.json()
            assert data["ok"] is False
            assert data["image_base64"] is None
            assert "index 1" in (data["error"] or "")
            assert mock_cap_cls.call_count >= 1
            assert all(c.args[0] == 1 for c in mock_cap_cls.call_args_list)
            assert fake_cap.release.call_count == mock_cap_cls.call_count
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_invalid_camera_index_returns_500_without_adb_fallback(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")

    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._capture_adb_screenshot",
            new=AsyncMock(),
        ) as mock_adb:
            for invalid_index in ("not-an-int", "-1"):
                monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", invalid_index)
                resp = await http_client.get("/screenshot")
                assert resp.status_code == 500
                data = resp.json()
                assert data["ok"] is False
                assert data["image_base64"] is None
                assert "PHYSICAL_CAMERA_INDEX" in (data["error"] or "")
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_falls_back_to_settings_when_env_unset(touch_app, monkeypatch):
    monkeypatch.delenv("USE_PHYSICAL_CAMERA", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_INDEX", raising=False)
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_INDEX", 2)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ) as mock_cap_cls,
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 500
            data = resp.json()
            assert data["ok"] is False
            assert data["image_base64"] is None
            assert "index 2" in (data["error"] or "")
            assert mock_cap_cls.call_count >= 1
            assert all(c.args[0] == 2 for c in mock_cap_cls.call_args_list)
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_camera_falls_back_across_backends_and_retries_read(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    cap_fail = MagicMock()
    cap_fail.isOpened.return_value = False
    cap_msmf = MagicMock()
    cap_msmf.isOpened.return_value = True
    cap_msmf.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700), ("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap_fail, cap_msmf],
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["screen_width"] == 320
            assert data["screen_height"] == 240
            assert mock_cap_cls.call_args_list == [call(1, 700), call(1, 1400)]
            cap_fail.release.assert_called_once()
            cap_msmf.release.assert_not_called()
            cap_msmf.read.assert_called_once()
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_dshow_retries_warmup_read_and_msmf_is_single_read(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    cap_dshow_warmup = MagicMock()
    cap_dshow_warmup.isOpened.return_value = True
    cap_dshow_warmup.read.side_effect = [(False, None), (True, fake_frame)]

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700), ("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=cap_dshow_warmup,
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            assert cap_dshow_warmup.read.call_count == 2
            mock_cap_cls.assert_called_once_with(1, 700)
            assert mock_adb.await_count == 0

        touch_server.close_physical_camera()
        cap_dshow_closed = MagicMock()
        cap_dshow_closed.isOpened.return_value = False
        cap_msmf_stall = MagicMock()
        cap_msmf_stall.isOpened.return_value = True
        cap_msmf_stall.read.return_value = (False, None)
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700), ("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap_dshow_closed, cap_msmf_stall, cap_dshow_closed, cap_msmf_stall],
            ),
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 500
            assert cap_msmf_stall.read.call_count == 2
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_screenshot_route_camera_opened_but_read_fails_returns_500_without_adb_fallback(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.read.return_value = (False, None)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700), ("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ),
            patch("artemis.interfaces.touch_api.server.time.sleep"),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 500
            data = resp.json()
            assert data["ok"] is False
            assert data["image_base64"] is None
            assert "failed to capture a frame" in (data["error"] or "")
            assert "tried backends: DSHOW, MSMF" in (data["error"] or "")
            assert mock_adb.await_count == 0


def test_screenshot_route_hot_reloads_camera_env_from_dotenv(monkeypatch, tmp_path):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("USE_PHYSICAL_CAMERA=true\nPHYSICAL_CAMERA_INDEX=2\n", encoding="utf-8")

    monkeypatch.setattr(touch_server, "_camera_dotenv_candidates", lambda: [dotenv_file])
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset())
    monkeypatch.setattr(touch_server, "_DOTENV_MTIMES", {})
    monkeypatch.setattr(touch_server, "_DOTENV_LOADED_CAMERA_KEYS", set())
    monkeypatch.delenv("USE_PHYSICAL_CAMERA", raising=False)
    monkeypatch.delenv("PHYSICAL_CAMERA_INDEX", raising=False)

    assert touch_server._use_physical_camera() is True
    assert touch_server._physical_camera_index() == 2

    stat_before = dotenv_file.stat()
    dotenv_file.write_text("USE_PHYSICAL_CAMERA=true\nPHYSICAL_CAMERA_INDEX=1\n", encoding="utf-8")
    os.utime(dotenv_file, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000_000))
    assert touch_server._physical_camera_index() == 1

    # Explicit pre-existing process env overrides must not be clobbered by .env reloads.
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "0")
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset({"PHYSICAL_CAMERA_INDEX"}))
    stat_mid = dotenv_file.stat()
    dotenv_file.write_text("USE_PHYSICAL_CAMERA=false\nPHYSICAL_CAMERA_INDEX=3\n", encoding="utf-8")
    os.utime(dotenv_file, ns=(stat_mid.st_atime_ns, stat_mid.st_mtime_ns + 1_000_000_000))

    assert touch_server._use_physical_camera() is False
    assert touch_server._physical_camera_index() == 0


@pytest.mark.asyncio
async def test_screenshot_route_reuses_persistent_camera_handle_and_releases_on_shutdown(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, fake_frame)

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
            "artemis.interfaces.touch_api.server.cv2.imencode",
            return_value=(True, jpeg_bytes),
        ),
    ):
        async with touch_app.router.lifespan_context(touch_app):
            async with _make_client(touch_app) as http_client:
                for _ in range(3):
                    resp = await http_client.get("/screenshot")
                    assert resp.status_code == 200
                    assert resp.json()["ok"] is True

                mock_cap_cls.assert_called_once_with(1, 700)
                assert fake_cap.grab.call_count == touch_server._CAMERA_WARMUP_FRAMES
                assert fake_cap.read.call_count == (
                    1 + 2 * (touch_server._camera_min_drain_reads() + 1)
                )
                fake_cap.release.assert_not_called()

        fake_cap.release.assert_called_once()
        assert touch_server._PERSISTENT_CAMERA_CAP is None


@pytest.mark.asyncio
async def test_screenshot_route_reopens_camera_on_index_change_and_read_failure(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)

    cap1 = MagicMock()
    cap1.isOpened.return_value = True
    cap1.grab.return_value = True
    cap1.read.return_value = (True, fake_frame)

    cap2 = MagicMock()
    cap2.isOpened.return_value = True
    cap2.grab.return_value = True
    cap2.read.side_effect = [(True, fake_frame), (False, None)]

    cap3 = MagicMock()
    cap3.isOpened.return_value = True
    cap3.grab.return_value = True
    cap3.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap1, cap2, cap3],
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            r1 = await http_client.get("/screenshot")
            assert r1.status_code == 200
            assert "index 1" in r1.json()["message"]
            cap1.release.assert_not_called()

            # Changing index releases cap1 and opens cap2.
            monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "2")
            r2 = await http_client.get("/screenshot")
            assert r2.status_code == 200
            assert "index 2" in r2.json()["message"]
            cap1.release.assert_called_once()
            cap2.release.assert_not_called()

            # A subsequent failed read on cap2 releases cap2 and opens cap3 automatically.
            r3 = await http_client.get("/screenshot")
            assert r3.status_code == 200
            assert "index 2" in r3.json()["message"]
            cap2.release.assert_called_once()
            cap3.release.assert_not_called()
            assert mock_cap_cls.call_args_list == [call(1, 700), call(2, 700), call(2, 700)]


@pytest.mark.asyncio
async def test_fetch_http_screenshot_timeout_floor_and_error_raising(monkeypatch):
    monkeypatch.setattr(settings, "ARTEMIS_TOUCH_API_TIMEOUT_S", 5.0)
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    effective_cam, _ = _resolve_timeout(None)
    assert effective_cam == MIN_PHYSICAL_CAMERA_TIMEOUT_S

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    effective_adb, _ = _resolve_timeout(None)
    assert effective_adb == 5.0

    def _error_500_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"ok": False, "error": "Camera locked"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_error_500_handler)) as client_500:
        assert await fetch_http_screenshot(base_url="http://testserver", client=client_500) is None
        with pytest.raises(HttpScreenshotError, match="HTTP 500.*Camera locked") as exc_info:
            await fetch_http_screenshot(
                base_url="http://testserver",
                client=client_500,
                raise_on_server_error=True,
            )
        assert exc_info.value.status_code == 500

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as client_timeout:
        assert (
            await fetch_http_screenshot(base_url="http://testserver", client=client_timeout) is None
        )
        with pytest.raises(HttpScreenshotError, match="ReadTimeout"):
            await fetch_http_screenshot(
                base_url="http://testserver",
                client=client_timeout,
                raise_on_error=True,
            )

    def _connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_connect_handler)) as client_conn:
        with pytest.raises(HttpScreenshotError, match="ConnectError"):
            await fetch_http_screenshot(
                base_url="http://testserver",
                client=client_conn,
                raise_on_error=True,
            )


@pytest.mark.asyncio
async def test_aruco_cropped_screenshot_preserves_real_device_resolution_for_tap_scaling(
    test_context: ArtemisContext,
    touch_app,
    mock_underlying_actuator: MockActuator,
    monkeypatch,
):
    """Cropped camera screenshots (670x1392) must never shrink 1080x2400 tap pixel coordinates."""
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)
    jpeg_bytes = _encode_test_image(670, 1392, "JPEG")
    fake_frame = MagicMock(shape=(1392, 670, 3), size=1392 * 670 * 3)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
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
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            actuator = HttpTouchActuator(test_context, client=http_client)
            screen_data = await actuator.get_screen_data()
            # Returned ScreenData & ctx.device must preserve 1080x2400, not 670x1392.
            assert screen_data.width == 1080
            assert screen_data.height == 2400
            assert test_context.device.device_width == 1080
            assert test_context.device.device_height == 2400

            tap_res = await actuator.click(500, 500)
            assert tap_res.ok
            assert mock_underlying_actuator.action_history[-1]["x"] == 540
            assert mock_underlying_actuator.action_history[-1]["y"] == 1200


@pytest.mark.asyncio
async def test_touch_api_key_tap_swipe_report_errors_explicitly_never_silent():
    """POST /press-key, /key, /tap, and /swipe must surface HTTP 500 with error details on failure."""
    from artemis.mcp.action_types import ActionResult

    failing_actuator = MagicMock()
    failing_actuator.ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="dev-fail",
            device_width=1080,
            device_height=2400,
        )
    )
    failing_actuator.press_key = AsyncMock(
        return_value=ActionResult.failure("press_key", "Key HOME rejected by ADB", detail="INJECT_EVENTS denied")
    )
    failing_actuator.click = AsyncMock(
        return_value=ActionResult.failure("click", "Tap failed at [500, 500]", detail="device offline")
    )
    failing_actuator.swipe = AsyncMock(
        return_value=ActionResult.failure("swipe", "Swipe failed", detail="adb exited 1")
    )
    app_with_failing_actuator = create_touch_api_app(actuator=failing_actuator)

    async with _make_client(app_with_failing_actuator) as client:
        for path, payload in (
            ("/press-key", {"key": "HOME"}),
            ("/key", {"key": "HOME"}),
            ("/tap", {"nx": 500, "ny": 500}),
            ("/swipe", {"start_nx": 500, "start_ny": 800, "end_nx": 500, "end_ny": 200}),
        ):
            resp = await client.post(path, json=payload)
            assert resp.status_code == 500
            body = resp.json()
            assert body["ok"] is False
            assert body["error"]

    # When no device is pre-configured and ADB screen-size query fails, actions must fail with HTTP 500.
    unconfigured_app = create_touch_api_app()
    async with _make_client(unconfigured_app) as client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(side_effect=RuntimeError("no devices/emulators found")),
        ):
            resp = await client.post("/press-key", json={"key": "HOME"})
            assert resp.status_code == 500
            body = resp.json()
            assert body["ok"] is False
            assert "no devices/emulators found" in (body["error"] or "")


@pytest.mark.asyncio
async def test_physical_camera_flushes_stale_ring_buffer_frames_and_honors_post_action_settle(
    touch_app, monkeypatch
):
    """After an action, GET /screenshot honors settle delay then drains buffered frames via read()."""
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_FLUSH_FRAMES", "5")
    monkeypatch.setenv("PHYSICAL_CAMERA_DRAIN_MS", "0")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "250")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    stale_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    fresh_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)

    buffer_queue: list[object] = []
    drained_items: list[str] = []
    events: list[tuple[str, object]] = []

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True

    def _grab() -> bool:
        if len(buffer_queue) > 1:
            buffer_queue.pop(0)
        return True

    def _read():
        if len(buffer_queue) > 1:
            item = buffer_queue.pop(0)
            drained_items.append(str(item))
            events.append(("read", str(item)))
            return True, item
        events.append(("read", "fresh"))
        return True, buffer_queue[0]

    fake_cap.grab.side_effect = _grab
    fake_cap.read.side_effect = _read

    sleep_calls: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        events.append(("sleep", seconds))

    async with _make_client(touch_app) as client:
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
                "artemis.interfaces.touch_api.server.cv2.imencode",
                side_effect=lambda _ext, frm: (
                    True,
                    jpeg_bytes if frm is fresh_frame else _encode_test_image(10, 10, "JPEG"),
                ),
            ),
            patch("artemis.interfaces.touch_api.server.asyncio.sleep", side_effect=_fake_sleep),
        ):
            # Initial open reads warmup frames and settles on stale_frame/queue head.
            buffer_queue[:] = ["warm1", "warm2", stale_frame]
            r1 = await client.get("/screenshot")
            assert r1.status_code == 200
            assert sleep_calls == []

            # Action fires, queueing 5 stale frames behind the post-action fresh_frame.
            r_key = await client.post("/press-key", json={"key": "HOME"})
            assert r_key.status_code == 200

            buffer_queue[:] = ["stale1", "stale2", "stale3", "stale4", "stale5", fresh_frame]
            drained_items.clear()
            events.clear()
            r2 = await client.get("/screenshot")
            assert r2.status_code == 200
            # Settle delay fired before the full read() drain, which cleared all 5 stale frames.
            assert any(delay > 0 for delay in sleep_calls)
            assert events[0][0] == "sleep"
            assert drained_items == ["stale1", "stale2", "stale3", "stale4", "stale5"]
            assert events[-1] == ("read", "fresh")
            assert base64.b64decode(r2.json()["image_base64"]) == jpeg_bytes


def test_physical_camera_directshow_defaults_and_flush_threshold(monkeypatch, tmp_path):
    """Verify post-settle time-bounded read() drain defaults, latency tolerance, and failure paths."""
    import sys

    from artemis.config.settings import (
        Settings,
        get_physical_camera_drain_ms,
        get_physical_camera_settle_ms,
    )

    for key in (
        "PHYSICAL_CAMERA_FLUSH_FRAMES",
        "PHYSICAL_CAMERA_DRAIN_MS",
        "PHYSICAL_CAMERA_SETTLE_MS",
        "USE_PHYSICAL_CAMERA",
        "ARTEMIS_SETTLE_MS",
    ):
        monkeypatch.delenv(key, raising=False)

    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        fresh_settings = Settings()
    assert fresh_settings.PHYSICAL_CAMERA_FLUSH_FRAMES == 15
    assert fresh_settings.PHYSICAL_CAMERA_DRAIN_MS == 450
    assert fresh_settings.PHYSICAL_CAMERA_SETTLE_MS == 1500
    assert fresh_settings.USE_PHYSICAL_CAMERA is False
    assert fresh_settings.ARTEMIS_SETTLE_MS == 150

    assert touch_server._CAMERA_FLUSH_FRAMES == 15
    assert touch_server._CAMERA_DRAIN_MS == 450
    assert touch_server._CAMERA_SETTLE_MS == 1500
    assert touch_server._MIN_DRAIN_READS == 5
    assert touch_server._CAMERA_ENV_DEFAULTS["PHYSICAL_CAMERA_FLUSH_FRAMES"] == 15
    assert touch_server._CAMERA_ENV_DEFAULTS["PHYSICAL_CAMERA_DRAIN_MS"] == 450
    assert touch_server._CAMERA_ENV_DEFAULTS["PHYSICAL_CAMERA_SETTLE_MS"] == 1500

    settings_mod = sys.modules["artemis.config.settings"]
    monkeypatch.setattr(settings_mod, "settings", fresh_settings)
    monkeypatch.setattr(touch_server, "settings", fresh_settings)
    assert touch_server._camera_flush_frames() == 15
    assert touch_server._physical_camera_drain_ms() == 450
    assert touch_server._physical_camera_settle_ms() == 1500
    assert get_physical_camera_drain_ms() == 450
    assert get_physical_camera_settle_ms() == 1500
    assert touch_server._camera_min_drain_reads(15) == 7
    assert touch_server._camera_min_drain_reads(5) == 5

    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)

    # 35ms per-frame read() latency (>25ms) must NOT abort early; runs full >=450ms (13 reads).
    clock_35ms = [0.0]
    cap_35ms = MagicMock()

    def _read_35ms():
        clock_35ms[0] += 0.035
        return True, fake_frame

    cap_35ms.read.side_effect = _read_35ms
    with patch(
        "artemis.interfaces.touch_api.server.time.monotonic", side_effect=lambda: clock_35ms[0]
    ):
        assert (
            touch_server._drain_persistent_camera_locked(
                cap_35ms, min_reads=7, drain_ms=450, deadline=10.0
            )
            is True
        )
    assert cap_35ms.read.call_count == 13
    assert clock_35ms[0] >= 0.450

    # 100ms per-frame latency hits 500ms at read 5, yet continues until min_reads=7 is satisfied.
    clock_100ms = [0.0]
    cap_100ms = MagicMock()

    def _read_100ms():
        clock_100ms[0] += 0.100
        return True, fake_frame

    cap_100ms.read.side_effect = _read_100ms
    with patch(
        "artemis.interfaces.touch_api.server.time.monotonic", side_effect=lambda: clock_100ms[0]
    ):
        assert (
            touch_server._drain_persistent_camera_locked(
                cap_100ms, min_reads=7, drain_ms=450, deadline=10.0
            )
            is True
        )
    assert cap_100ms.read.call_count == 7

    # Failed read() or exceeded deadline returns False.
    cap_fail = MagicMock()
    cap_fail.read.return_value = (False, None)
    assert (
        touch_server._drain_persistent_camera_locked(
            cap_fail, min_reads=5, drain_ms=0, deadline=time.monotonic() + 10.0
        )
        is False
    )

    cap_deadline = MagicMock()
    cap_deadline.read.return_value = (True, fake_frame)
    with patch("artemis.interfaces.touch_api.server.time.monotonic", return_value=11.0):
        assert (
            touch_server._drain_persistent_camera_locked(
                cap_deadline, min_reads=5, drain_ms=450, deadline=10.0
            )
            is False
        )
    cap_deadline.read.assert_not_called()


@pytest.mark.asyncio
async def test_physical_camera_msmf_persistent_handle_also_runs_full_read_drain(
    touch_app, monkeypatch
):
    """MSMF persistent handles must perform the full post-settle read() drain rather than 1 frame."""
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("PHYSICAL_CAMERA_FLUSH_FRAMES", "15")
    monkeypatch.setenv("PHYSICAL_CAMERA_DRAIN_MS", "0")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    fake_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)

    cap_dshow_closed = MagicMock()
    cap_dshow_closed.isOpened.return_value = False
    cap_msmf = MagicMock()
    cap_msmf.isOpened.return_value = True
    cap_msmf.grab.return_value = True
    cap_msmf.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700), ("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap_dshow_closed, cap_msmf],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            r1 = await client.get("/screenshot")
            assert r1.status_code == 200
            assert cap_msmf.read.call_count == 1

            r2 = await client.get("/screenshot")
            assert r2.status_code == 200
            assert cap_msmf.read.call_count == 1 + (touch_server._camera_min_drain_reads(15) + 1)


def _build_upright_aruco_jig_frame(
    *,
    dict_name: str = "DICT_6X6_250",
    marker_ids: tuple[int, int, int, int] = (10, 11, 12, 13),
    occlude_marker_idx: int | None = None,
) -> np.ndarray:
    """Creates an upright perspective-warped jig scene with 4 distinct BGR screen quadrants."""
    _, dict_id = resolve_aruco_dictionary(dict_name)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)

    board_w, board_h = 700, 1200
    board = np.full((board_h, board_w, 3), 235, dtype=np.uint8)

    bezel_x0, bezel_x1 = 150, 550
    bezel_y0, bezel_y1 = 150, 1050
    board[bezel_y0:bezel_y1, bezel_x0:bezel_x1] = (40, 40, 40)

    # TL=Blue (230,20,20), TR=Green (20,230,20), BR=Red (20,20,230), BL=Yellow (20,230,230) in BGR.
    scr_x0, scr_x1 = 190, 510
    scr_y0, scr_y1 = 240, 960
    mid_x = (scr_x0 + scr_x1) // 2
    mid_y = (scr_y0 + scr_y1) // 2
    board[scr_y0:mid_y, scr_x0:mid_x] = (230, 20, 20)
    board[scr_y0:mid_y, mid_x:scr_x1] = (20, 230, 20)
    board[mid_y:scr_y1, mid_x:scr_x1] = (20, 20, 230)
    board[mid_y:scr_y1, scr_x0:mid_x] = (20, 230, 230)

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
    return cv2.warpPerspective(
        board,
        matrix,
        (desk_w, desk_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(110, 95, 80),
    )


def _assert_upright_quadrant_colors(bgr_image: np.ndarray) -> None:
    """Asserts that the warped 360x800 BGR image has TL=Blue, TR=Green, BR=Red, BL=Yellow."""
    tl_bgr = bgr_image[250, 90]
    tr_bgr = bgr_image[250, 270]
    br_bgr = bgr_image[550, 270]
    bl_bgr = bgr_image[550, 90]
    assert tl_bgr[0] > 180 and tl_bgr[2] < 60
    assert tr_bgr[1] > 180 and tr_bgr[0] < 60 and tr_bgr[2] < 60
    assert br_bgr[2] > 180 and br_bgr[0] < 60
    assert bl_bgr[1] > 180 and bl_bgr[2] > 180 and bl_bgr[0] < 60


def test_physical_camera_rotation_settings_validation(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("PHYSICAL_CAMERA_ROTATION", raising=False)
    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        default_settings = Settings()
        assert default_settings.PHYSICAL_CAMERA_ROTATION == 0

        valid_cases: tuple[tuple[object, int], ...] = (
            (0, 0),
            (90, 90),
            (180, 180),
            (270, 270),
            ("90", 90),
            (" 270 ", 270),
            ('"180"', 180),
            ("", 0),
            (None, 0),
        )
        for raw_val, expected in valid_cases:
            cfg = Settings.model_validate({"PHYSICAL_CAMERA_ROTATION": raw_val})
            assert cfg.PHYSICAL_CAMERA_ROTATION == expected

        invalid_cases: tuple[object, ...] = (45, -90, 360, 1, "90.5", "invalid", True, False)
        for invalid_val in invalid_cases:
            with pytest.raises(ValidationError, match="PHYSICAL_CAMERA_ROTATION"):
                Settings.model_validate({"PHYSICAL_CAMERA_ROTATION": invalid_val})


def test_rotate_frame_clockwise_helper():
    sample = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)

    rot_0 = touch_server._rotate_frame_clockwise(sample, 0)
    assert np.array_equal(rot_0, sample)

    rot_90 = touch_server._rotate_frame_clockwise(sample, 90)
    assert rot_90.shape == (3, 2, 3)
    assert np.array_equal(rot_90, cv2.rotate(sample, cv2.ROTATE_90_CLOCKWISE))

    rot_180 = touch_server._rotate_frame_clockwise(sample, 180)
    assert rot_180.shape == (2, 3, 3)
    assert np.array_equal(rot_180, cv2.rotate(sample, cv2.ROTATE_180))

    rot_270 = touch_server._rotate_frame_clockwise(sample, 270)
    assert rot_270.shape == (3, 2, 3)
    assert np.array_equal(rot_270, cv2.rotate(sample, cv2.ROTATE_90_COUNTERCLOCKWISE))

    bad_angles: tuple[int | bool, ...] = (45, -90, 360, True)
    for bad_angle in bad_angles:
        with pytest.raises(ValueError, match="PHYSICAL_CAMERA_ROTATION"):
            touch_server._rotate_frame_clockwise(sample, bad_angle)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.asyncio
async def test_screenshot_route_applies_pre_aruco_rotation_before_warp(
    rotation: int, touch_app, monkeypatch
):
    upright_frame = _build_upright_aruco_jig_frame(dict_name="DICT_6X6_250")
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
    monkeypatch.setenv("USE_ARUCO_CROP", "true")
    monkeypatch.setenv("ARUCO_DICT", "DICT_6X6_250")
    monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "360")
    monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "800")
    monkeypatch.setenv("ARUCO_CROP_TOP", "0.0")
    monkeypatch.setenv("ARUCO_CROP_BOTTOM", "0.0")
    monkeypatch.setenv("ARUCO_CROP_LEFT", "0.0")
    monkeypatch.setenv("ARUCO_CROP_RIGHT", "0.0")

    async with _make_client(touch_app) as http_client:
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
            health_resp = await http_client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["physical_camera_rotation"] == rotation

            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["screen_width"] == 360
            assert data["screen_height"] == 800
            assert mock_adb.await_count == 0

            decoded_bytes = base64.b64decode(data["image_base64"])
            decoded_bgr = cv2.imdecode(
                np.frombuffer(decoded_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            assert decoded_bgr is not None
            assert decoded_bgr.shape == (800, 360, 3)
            _assert_upright_quadrant_colors(decoded_bgr)


@pytest.mark.asyncio
async def test_screenshot_route_invalid_camera_rotation_returns_500_without_adb_fallback(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch("artemis.interfaces.touch_api.server.cv2.VideoCapture") as mock_cap,
        ):
            for invalid_angle in ("45", "-90", "360", "not-an-angle"):
                monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", invalid_angle)
                resp = await http_client.get("/screenshot")
                assert resp.status_code == 500
                data = resp.json()
                assert data["ok"] is False
                assert data["image_base64"] is None
                assert "PHYSICAL_CAMERA_ROTATION" in (data["error"] or "")
            assert mock_adb.await_count == 0
            mock_cap.assert_not_called()


@pytest.mark.asyncio
async def test_screenshot_route_rotation_hot_reload_and_homography_cache_invalidation(
    touch_app, monkeypatch, tmp_path: Path
):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "USE_PHYSICAL_CAMERA=true\nPHYSICAL_CAMERA_INDEX=1\nPHYSICAL_CAMERA_ROTATION=90\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(touch_server, "_camera_dotenv_candidates", lambda: [dotenv_file])
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset())
    monkeypatch.setattr(touch_server, "_DOTENV_MTIMES", {})
    monkeypatch.setattr(touch_server, "_DOTENV_LOADED_CAMERA_KEYS", set())
    for key in touch_server._CAMERA_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    assert touch_server._physical_camera_rotation() == 90

    stat_before = dotenv_file.stat()
    dotenv_file.write_text(
        "USE_PHYSICAL_CAMERA=true\nPHYSICAL_CAMERA_INDEX=1\nPHYSICAL_CAMERA_ROTATION=270\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000_000))
    assert touch_server._physical_camera_rotation() == 270

    # Changing rotation 0 -> 180 (identical frame dimensions) must clear the ArUco homography cache.
    full_frame = _build_upright_aruco_jig_frame(dict_name="DICT_6X6_250")
    occluded_180_frame = cv2.rotate(
        _build_upright_aruco_jig_frame(dict_name="DICT_6X6_250", occlude_marker_idx=2),
        cv2.ROTATE_180,
    )
    current_frame = [full_frame]
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.side_effect = lambda: (True, current_frame[0])

    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset(touch_server._CAMERA_ENV_KEYS))
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "0")
    monkeypatch.setenv("USE_ARUCO_CROP", "true")
    monkeypatch.setenv("ARUCO_DICT", "DICT_6X6_250")
    monkeypatch.setenv("ARUCO_OUTPUT_WIDTH", "360")
    monkeypatch.setenv("ARUCO_OUTPUT_HEIGHT", "800")

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("DSHOW", 700)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ),
        ):
            r1 = await http_client.get("/screenshot")
            assert r1.status_code == 200
            assert touch_server._ARUCO_CROPPER.has_cached_homography is True

            current_frame[0] = occluded_180_frame
            monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "180")
            r2 = await http_client.get("/screenshot")
            assert r2.status_code == 500
            assert "no cached homography" in (r2.json()["error"] or "")


def test_detect_aruco_jig_cli_rotate_flag(tmp_path: Path, monkeypatch, capsys):
    for attr in ("ARUCO_CROP_TOP", "ARUCO_CROP_BOTTOM", "ARUCO_CROP_LEFT", "ARUCO_CROP_RIGHT"):
        monkeypatch.setattr(settings, attr, 0.0)

    upright_frame = _build_upright_aruco_jig_frame(
        dict_name="DICT_6X6_250", marker_ids=(10, 11, 12, 13)
    )
    rotated_ccw = cv2.rotate(upright_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    input_path = tmp_path / "jig_sideways.png"
    cv2.imwrite(str(input_path), rotated_ccw)

    out_dir_explicit = tmp_path / "previews_explicit"
    exit_code = detect_aruco_jig_main(
        [
            "--image",
            str(input_path),
            "--rotate",
            "90",
            "--output-dir",
            str(out_dir_explicit),
            "--width",
            "360",
            "--height",
            "800",
        ]
    )
    assert exit_code == 0
    out_text = capsys.readouterr().out
    assert "Ordered corner IDs (TL, TR, BR, BL): (10, 11, 12, 13)" in out_text
    assert "PHYSICAL_CAMERA_ROTATION=90" in out_text

    warped_img = cv2.imread(str(out_dir_explicit / "aruco_warped_preview.jpg"))
    assert warped_img is not None
    assert warped_img.shape == (800, 360, 3)
    _assert_upright_quadrant_colors(warped_img)

    # Invalid --rotate must fail argparse validation.
    with pytest.raises(SystemExit):
        detect_aruco_jig_main(["--image", str(input_path), "--rotate", "45"])
    capsys.readouterr()

    # Default --rotate inherits PHYSICAL_CAMERA_ROTATION from env/settings.
    out_dir_env = tmp_path / "previews_env"
    monkeypatch.setenv("PHYSICAL_CAMERA_ROTATION", "90")
    exit_code_env = detect_aruco_jig_main(
        [
            "--image",
            str(input_path),
            "--output-dir",
            str(out_dir_env),
            "--width",
            "360",
            "--height",
            "800",
        ]
    )
    assert exit_code_env == 0
    assert "PHYSICAL_CAMERA_ROTATION=90" in capsys.readouterr().out


def test_physical_camera_capture_settings_validation(monkeypatch, tmp_path: Path):
    for key in (
        "PHYSICAL_CAMERA_WIDTH",
        "PHYSICAL_CAMERA_HEIGHT",
        "PHYSICAL_CAMERA_FPS",
        "PHYSICAL_CAMERA_FOURCC",
    ):
        monkeypatch.delenv(key, raising=False)

    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        default_settings = Settings()
        assert default_settings.PHYSICAL_CAMERA_WIDTH is None
        assert default_settings.PHYSICAL_CAMERA_HEIGHT is None
        assert default_settings.PHYSICAL_CAMERA_FPS is None
        assert default_settings.PHYSICAL_CAMERA_FOURCC is None

        valid_int_cases: tuple[tuple[object, int | None], ...] = (
            (None, None),
            ("", None),
            ('""', None),
            (1920, 1920),
            ("1080", 1080),
            (" 30 ", 30),
            ('"60"', 60),
        )
        for field_name in (
            "PHYSICAL_CAMERA_WIDTH",
            "PHYSICAL_CAMERA_HEIGHT",
            "PHYSICAL_CAMERA_FPS",
        ):
            for raw_val, expected in valid_int_cases:
                cfg = Settings.model_validate({field_name: raw_val})
                assert getattr(cfg, field_name) == expected

            for invalid_val in (0, -1, "0", "-30", "1920.5", "abc", True, False):
                with pytest.raises(ValidationError, match=field_name):
                    Settings.model_validate({field_name: invalid_val})

        valid_fourcc_cases: tuple[tuple[object, str | None], ...] = (
            (None, None),
            ("", None),
            ("  ", None),
            ("MJPG", "MJPG"),
            (" YUY2 ", "YUY2"),
            ('"NV12"', "NV12"),
        )
        for raw_val, expected in valid_fourcc_cases:
            cfg = Settings.model_validate({"PHYSICAL_CAMERA_FOURCC": raw_val})
            assert cfg.PHYSICAL_CAMERA_FOURCC == expected

        for invalid_fourcc in ("MJP", "MJPEG", 1234, True, "MJPé"):
            with pytest.raises(ValidationError, match="PHYSICAL_CAMERA_FOURCC"):
                Settings.model_validate({"PHYSICAL_CAMERA_FOURCC": invalid_fourcc})


@pytest.mark.asyncio
async def test_physical_camera_capture_unset_preserves_default_behavior(touch_app, monkeypatch):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    jpeg_bytes = _encode_test_image(960, 540, "JPEG")
    fake_frame = MagicMock(shape=(540, 960, 3), size=540 * 960 * 3)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.grab.return_value = True
    fake_cap.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                return_value=fake_cap,
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            resp = await http_client.get("/screenshot")
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
            assert fake_cap.set.call_args_list == [call(cv2.CAP_PROP_BUFFERSIZE, 1)]
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_physical_camera_capture_applies_resolution_fps_and_optional_fourcc_and_logs_negotiated(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("PHYSICAL_CAMERA_WIDTH", "1920")
    monkeypatch.setenv("PHYSICAL_CAMERA_HEIGHT", "1080")
    monkeypatch.setenv("PHYSICAL_CAMERA_FPS", "30")
    monkeypatch.delenv("PHYSICAL_CAMERA_FOURCC", raising=False)

    jpeg_bytes = _encode_test_image(1920, 1080, "JPEG")
    fake_frame = MagicMock(shape=(1080, 1920, 3), size=1080 * 1920 * 3)
    yuy2_code = float(cv2.VideoWriter_fourcc(*"YUY2"))
    mjpg_code = float(cv2.VideoWriter_fourcc(*"MJPG"))

    def _make_cap(fourcc_code: float) -> MagicMock:
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.grab.return_value = True
        cap.read.return_value = (True, fake_frame)
        cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FOURCC: fourcc_code,
        }.get(prop, 0.0)
        return cap

    cap_native = _make_cap(yuy2_code)
    cap_mjpg = _make_cap(mjpg_code)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap_native, cap_mjpg],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
            patch.object(touch_server.logger, "info") as mock_log_info,
        ):
            r1 = await http_client.get("/screenshot")
            assert r1.status_code == 200
            assert cap_native.set.call_args_list == [
                call(cv2.CAP_PROP_BUFFERSIZE, 1),
                call(cv2.CAP_PROP_FRAME_WIDTH, 1920),
                call(cv2.CAP_PROP_FRAME_HEIGHT, 1080),
                call(cv2.CAP_PROP_FPS, 30),
            ]
            logged_messages = [str(c.args[0]) for c in mock_log_info.call_args_list if c.args]
            assert any(
                "requested=1920x1080@30fps" in msg
                and "negotiated=1920x1080@30fps fourcc=YUY2" in msg
                for msg in logged_messages
            )

            mock_log_info.reset_mock()
            monkeypatch.setenv("PHYSICAL_CAMERA_FOURCC", "MJPG")
            r2 = await http_client.get("/screenshot")
            assert r2.status_code == 200
            assert cap_mjpg.set.call_args_list == [
                call(cv2.CAP_PROP_BUFFERSIZE, 1),
                call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                call(cv2.CAP_PROP_FRAME_WIDTH, 1920),
                call(cv2.CAP_PROP_FRAME_HEIGHT, 1080),
                call(cv2.CAP_PROP_FPS, 30),
            ]
            logged_messages_2 = [str(c.args[0]) for c in mock_log_info.call_args_list if c.args]
            assert any(
                "requested=1920x1080@30fps fourcc=MJPG" in msg
                and "negotiated=1920x1080@30fps fourcc=MJPG" in msg
                for msg in logged_messages_2
            )
            assert mock_adb.await_count == 0


@pytest.mark.asyncio
async def test_physical_camera_capture_invalid_env_returns_500_without_adb_fallback(
    touch_app, monkeypatch
):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    invalid_cases = (
        ("PHYSICAL_CAMERA_WIDTH", "0"),
        ("PHYSICAL_CAMERA_WIDTH", "wide"),
        ("PHYSICAL_CAMERA_HEIGHT", "-1080"),
        ("PHYSICAL_CAMERA_FPS", "0"),
        ("PHYSICAL_CAMERA_FOURCC", "MJPEG"),
    )

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._capture_adb_screenshot",
                new=AsyncMock(),
            ) as mock_adb,
            patch("artemis.interfaces.touch_api.server.cv2.VideoCapture") as mock_cap,
        ):
            for env_key, invalid_val in invalid_cases:
                for k in (
                    "PHYSICAL_CAMERA_WIDTH",
                    "PHYSICAL_CAMERA_HEIGHT",
                    "PHYSICAL_CAMERA_FPS",
                    "PHYSICAL_CAMERA_FOURCC",
                ):
                    monkeypatch.delenv(k, raising=False)
                monkeypatch.setenv(env_key, invalid_val)
                resp = await http_client.get("/screenshot")
                assert resp.status_code == 500
                data = resp.json()
                assert data["ok"] is False
                assert data["image_base64"] is None
                assert env_key in (data["error"] or "")
            assert mock_adb.await_count == 0
            mock_cap.assert_not_called()


@pytest.mark.asyncio
async def test_physical_camera_capture_config_change_reopens_handle_and_hot_reloads_dotenv(
    touch_app, monkeypatch, tmp_path: Path
):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "USE_PHYSICAL_CAMERA=true",
                "PHYSICAL_CAMERA_INDEX=1",
                "PHYSICAL_CAMERA_WIDTH=1920",
                "PHYSICAL_CAMERA_HEIGHT=1080",
                "PHYSICAL_CAMERA_FPS=30",
                "PHYSICAL_CAMERA_FOURCC=MJPG",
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

    cfg1 = touch_server._physical_camera_capture_config()
    assert cfg1 == touch_server._PhysicalCameraCaptureConfig(
        width=1920, height=1080, fps=30, fourcc="MJPG"
    )

    stat_before = dotenv_file.stat()
    dotenv_file.write_text(
        "USE_PHYSICAL_CAMERA=true\nPHYSICAL_CAMERA_INDEX=1\nPHYSICAL_CAMERA_WIDTH=1280\n",
        encoding="utf-8",
    )
    os.utime(dotenv_file, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000_000))
    cfg2 = touch_server._physical_camera_capture_config()
    assert cfg2 == touch_server._PhysicalCameraCaptureConfig(
        width=1280, height=None, fps=None, fourcc=None
    )

    # Changing capture properties between /screenshot requests must release and reopen the handle.
    monkeypatch.setattr(touch_server, "PROCESS_ENV_KEYS", frozenset(touch_server._CAMERA_ENV_KEYS))
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_INDEX", "1")
    monkeypatch.setenv("PHYSICAL_CAMERA_WIDTH", "1280")
    monkeypatch.setenv("PHYSICAL_CAMERA_HEIGHT", "720")
    monkeypatch.setenv("PHYSICAL_CAMERA_FPS", "30")
    monkeypatch.delenv("PHYSICAL_CAMERA_FOURCC", raising=False)

    jpeg_bytes = _encode_test_image(1280, 720, "JPEG")
    fake_frame = MagicMock(shape=(720, 1280, 3), size=720 * 1280 * 3)
    cap1 = MagicMock()
    cap1.isOpened.return_value = True
    cap1.grab.return_value = True
    cap1.read.return_value = (True, fake_frame)
    cap2 = MagicMock()
    cap2.isOpened.return_value = True
    cap2.grab.return_value = True
    cap2.read.return_value = (True, fake_frame)

    async with _make_client(touch_app) as http_client:
        with (
            patch(
                "artemis.interfaces.touch_api.server._camera_capture_backends",
                return_value=[("MSMF", 1400)],
            ),
            patch(
                "artemis.interfaces.touch_api.server.cv2.VideoCapture",
                side_effect=[cap1, cap2],
            ) as mock_cap_cls,
            patch(
                "artemis.interfaces.touch_api.server.cv2.imencode",
                return_value=(True, jpeg_bytes),
            ),
        ):
            r1 = await http_client.get("/screenshot")
            assert r1.status_code == 200
            cap1.release.assert_not_called()

            monkeypatch.setenv("PHYSICAL_CAMERA_WIDTH", "1920")
            monkeypatch.setenv("PHYSICAL_CAMERA_HEIGHT", "1080")
            r2 = await http_client.get("/screenshot")
            assert r2.status_code == 200
            cap1.release.assert_called_once()
            cap2.release.assert_not_called()
            assert mock_cap_cls.call_args_list == [call(1, 1400), call(1, 1400)]
            assert call(cv2.CAP_PROP_FRAME_WIDTH, 1920) in cap2.set.call_args_list
            assert call(cv2.CAP_PROP_FRAME_HEIGHT, 1080) in cap2.set.call_args_list

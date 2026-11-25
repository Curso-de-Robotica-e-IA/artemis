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
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
from PIL import Image
import pytest

from artemis.clients.http_screenshot import (
    MIN_PHYSICAL_CAMERA_TIMEOUT_S,
    HttpScreenshotError,
    _resolve_timeout,
    fetch_http_screenshot,
)
from artemis.config.settings import settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.interfaces.touch_api import server as touch_server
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


@pytest.fixture(autouse=True)
def _reset_persistent_physical_camera(monkeypatch):
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setenv("USE_ARUCO_CROP", "false")
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.setenv("PHYSICAL_CAMERA_FLUSH_FRAMES", "6")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "0")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.setattr(settings, "USE_ARUCO_CROP", False)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_FLUSH_FRAMES", 6)
    monkeypatch.setattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", 0)
    touch_server.close_physical_camera()
    yield
    touch_server.close_physical_camera()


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


def test_actuator_protocol_and_capabilities(test_context: ArtemisContext, touch_app):
    client = _make_client(touch_app)
    actuator = HttpTouchActuator(test_context, client=client)

    assert isinstance(actuator, Actuator)
    assert isinstance(actuator, AdbActuator)
    assert isinstance(actuator, HttpTouchActuator)
    assert actuator.capabilities() == DEVICE_ACTIONS
    assert "input_text" in actuator.capabilities()
    assert "focus_and_clear_text" in actuator.capabilities()
    assert "erase_one_char" in actuator.capabilities()
    assert "press_key" in actuator.capabilities()
    # Contract validation must pass with zero violations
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
):
    async with _make_client(touch_app) as http_client:
        with patch(
            "artemis.interfaces.touch_api.server._query_adb_screen_size",
            new=AsyncMock(return_value=(1080, 2400)),
        ):
            actuator = HttpTouchActuator(test_context, client=http_client)

            # 1. Input text (/input-text)
            res_text = await actuator.input_text("Test Input")
            assert res_text.ok

            # 2. Focus and clear text (/focus-and-clear)
            res_fc = await actuator.focus_and_clear_text(400, 300)
            assert res_fc.ok

            # 3. Erase character (/erase-char)
            res_ec = await actuator.erase_one_char()
            assert res_ec.ok

            # 4. Press key (/press-key)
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
                assert (
                    fake_cap.grab.call_count
                    == touch_server._CAMERA_WARMUP_FRAMES + 2 * touch_server._CAMERA_FLUSH_FRAMES
                )
                assert fake_cap.read.call_count == 3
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
    """After an action, GET /screenshot honors settle delay and flushes buffered frames before read()."""
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("PHYSICAL_CAMERA_FLUSH_FRAMES", "5")
    monkeypatch.setenv("PHYSICAL_CAMERA_SETTLE_MS", "250")
    jpeg_bytes = _encode_test_image(320, 240, "JPEG")
    stale_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)
    fresh_frame = MagicMock(shape=(240, 320, 3), size=240 * 320 * 3)

    buffer_queue = ["stale1", "stale2", "stale3", "stale4", "stale5", fresh_frame]
    grabbed_items: list[str] = []

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True

    def _grab() -> bool:
        if len(buffer_queue) > 1:
            grabbed_items.append(str(buffer_queue.pop(0)))
        return True

    def _read():
        return True, buffer_queue[0]

    fake_cap.grab.side_effect = _grab
    fake_cap.read.side_effect = _read

    sleep_calls: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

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
            grabbed_items.clear()
            r2 = await client.get("/screenshot")
            assert r2.status_code == 200
            # Settle delay fired before capturing and all 5 buffered frames were flushed.
            assert any(delay > 0 for delay in sleep_calls)
            assert grabbed_items == ["stale1", "stale2", "stale3", "stale4", "stale5"]
            assert base64.b64decode(r2.json()["image_base64"]) == jpeg_bytes

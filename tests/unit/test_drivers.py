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

"""Unit tests for Unified Base Device Driver and implementations."""

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from artemis.clients.http_screenshot import HttpScreenshotError
from artemis.config.settings import settings
from artemis.drivers.android.adb_driver import AndroidAdbDriver
from artemis.drivers.base import KeyCode, ScreenData, SwipeDirection
from artemis.drivers.mock.mock_driver import MockDeviceDriver
from third_party.mobile_use.controllers.types import ElementQuery


_ONE_PIXEL_PNG = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
).decode("ascii")


@pytest.mark.asyncio
async def test_mock_driver_actions():
    """Verify MockDeviceDriver records and performs all core actions."""
    driver = MockDeviceDriver(device_id="test-mock", width=1080, height=2400)
    assert driver.device_id == "test-mock"
    assert driver.screen_size == (1080, 2400)

    # 1. Screen data
    screen_data = await driver.get_screen_data()
    assert isinstance(screen_data, ScreenData)
    assert screen_data.width == 1080
    assert screen_data.height == 2400
    assert screen_data.screenshot_base64 is not None

    # 2. Tap
    assert await driver.tap(500, 1000) is True
    assert driver.action_history[-1]["action"] == "tap"
    assert driver.action_history[-1]["x"] == 500

    # 3. Swipe
    assert await driver.swipe(100, 200, 300, 400) is True
    assert driver.action_history[-1]["action"] == "swipe"

    # 4. Swipe direction
    assert await driver.swipe_direction(SwipeDirection.UP) is True
    assert driver.action_history[-1]["direction"] == "up"

    # 5. Input text
    assert await driver.input_text("Hello Artemis") is True
    assert driver.action_history[-1]["text"] == "Hello Artemis"

    # 6. Press key
    assert await driver.press_key(KeyCode.HOME) is True
    assert driver.action_history[-1]["key"] == "home"

    # 7. App lifecycle
    assert await driver.launch_app("com.android.settings") is True
    assert await driver.get_current_package() == "com.android.settings"
    assert await driver.stop_app("com.android.settings") is True


@pytest.mark.asyncio
async def test_android_driver_with_mock_adb():
    """Verify AndroidAdbDriver formats shell commands properly."""
    mock_adb_client = MagicMock()
    mock_adb_device = MagicMock()
    mock_adb_client.device.return_value = mock_adb_device

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=mock_adb_client,
        width=1080,
        height=2400,
    )

    # Test tap
    await driver.tap(540, 1200)
    mock_adb_device.shell.assert_called_with("input tap 540 1200")

    # Test multi-tap
    await driver.tap(540, 1200, times=3, delay_ms=100)
    expected_multi = "input tap 540 1200 && sleep 0.100 && input tap 540 1200 && sleep 0.100 && input tap 540 1200"
    mock_adb_device.shell.assert_called_with(expected_multi)

    # Test press key
    await driver.press_key(KeyCode.BACK)
    mock_adb_device.shell.assert_called_with("input keyevent 4")


@pytest.mark.asyncio
async def test_android_driver_preserves_elements_from_combined_screen_data(monkeypatch):
    """The combined uiautomator2 response is the authoritative live snapshot."""
    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    mock_adb_client = MagicMock()
    mock_adb_client.device.return_value.app_current.return_value = None
    mock_ui_client = MagicMock()
    expected_elements = [
        {
            "text": "",
            "class": "android.widget.FrameLayout",
            "bounds": "[0,0][1080,2400]",
            "clickable": "false",
            "focusable": "false",
        },
        {
            "text": "Start",
            "class": "android.widget.Button",
            "bounds": "[10,20][100,80]",
        },
    ]
    mock_ui_client.get_screen_data.return_value = SimpleNamespace(
        base64=_ONE_PIXEL_PNG,
        hierarchy_xml="<hierarchy />",
        elements=expected_elements,
        width=1080,
        height=2400,
    )

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=mock_adb_client,
        ui_adb_client=mock_ui_client,
    )

    with patch(
        "artemis.drivers.android.adb_driver.fetch_http_screenshot",
        new=AsyncMock(return_value=None),
    ):
        screen_data = await driver.get_screen_data(skip_settling=True)

    assert screen_data.ui_elements == [expected_elements[1]]
    assert screen_data.ui_hierarchy_xml == "<hierarchy />"
    mock_ui_client.get_hierarchy.assert_not_called()


@pytest.mark.asyncio
async def test_android_driver_parses_xml_hierarchy_fallback(monkeypatch):
    """XML-only clients remain supported without discarding their hierarchy."""
    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    mock_adb_client = MagicMock()
    mock_adb_client.device.return_value.app_current.return_value = None
    mock_ui_client = MagicMock()
    mock_ui_client.get_screen_data.return_value = SimpleNamespace(
        base64=_ONE_PIXEL_PNG,
        width=1080,
        height=2400,
    )
    mock_ui_client.get_hierarchy.return_value = (
        '<hierarchy><node text="Settings" class="android.widget.TextView" '
        'bounds="[0,0][100,100]" /></hierarchy>'
    )

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=mock_adb_client,
        ui_adb_client=mock_ui_client,
    )

    with patch(
        "artemis.drivers.android.adb_driver.fetch_http_screenshot",
        new=AsyncMock(return_value=None),
    ):
        screen_data = await driver.get_screen_data(skip_settling=True)

    assert screen_data.ui_hierarchy_xml is not None
    assert any(element.get("text") == "Settings" for element in screen_data.ui_elements)


@pytest.mark.asyncio
async def test_find_element_prefers_fresh_bounds_over_stale_center():
    """Layout transitions must not leave dynamic element taps at old coordinates."""
    driver = MockDeviceDriver(device_id="test-mock", width=1080, height=2400)
    driver.get_screen_data = AsyncMock(
        return_value=ScreenData(
            screenshot_bytes=base64.b64decode(_ONE_PIXEL_PNG),
            screenshot_base64=_ONE_PIXEL_PNG,
            ui_elements=[
                {
                    "resource_id": "app:id/digit_4",
                    "bounds": "[10,1700][270,1940]",
                    "parsed_bounds": {
                        "left": 10,
                        "top": 1700,
                        "right": 270,
                        "bottom": 1940,
                    },
                    "center": [140, 1600],
                }
            ],
            width=1080,
            height=2400,
        )
    )

    _, center, error = await driver.find_element(ElementQuery(resource_id="app:id/digit_4"))

    assert error is None
    assert center == [140, 1820]


@pytest.mark.asyncio
async def test_android_driver_raises_on_physical_camera_failure_instead_of_green_placeholder(
    monkeypatch,
):
    """USE_PHYSICAL_CAMERA=true must surface HTTP 500/timeout/None errors instead of a 1x1 PNG."""
    monkeypatch.setenv("VISION_ONLY_MODE", "true")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", True)
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=MagicMock(),
    )

    # 1. HTTP 500 from Touch API
    def _handler_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"ok": False, "error": "Camera busy"})

    real_async_client = httpx.AsyncClient
    with patch(
        "artemis.clients.http_screenshot.httpx.AsyncClient",
        side_effect=lambda **_kw: real_async_client(transport=httpx.MockTransport(_handler_500)),
    ):
        with pytest.raises(HttpScreenshotError, match="HTTP 500.*Camera busy"):
            await driver.get_screen_data(skip_settling=True)

    # 2. HTTP timeout from Touch API
    def _handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("camera timed out", request=request)

    with patch(
        "artemis.clients.http_screenshot.httpx.AsyncClient",
        side_effect=lambda **_kw: real_async_client(transport=httpx.MockTransport(_handler_timeout)),
    ):
        with pytest.raises(HttpScreenshotError, match="ReadTimeout"):
            await driver.get_screen_data(skip_settling=True)

    # 3. Unexpected None payload returned by mocked fetch_http_screenshot
    with patch(
        "artemis.drivers.android.adb_driver.fetch_http_screenshot",
        new=AsyncMock(return_value=None),
    ):
        with pytest.raises(HttpScreenshotError, match="USE_PHYSICAL_CAMERA=true"):
            await driver.get_screen_data(skip_settling=True)


@pytest.mark.asyncio
async def test_android_driver_raises_on_touch_api_http_500_without_placeholder(monkeypatch):
    """Touch API HTTP 500 must not silently fall back to the 1x1 green PNG even with camera off."""
    monkeypatch.setenv("VISION_ONLY_MODE", "true")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", True)
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=MagicMock(),
    )

    def _handler_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"ok": False, "error": "ADB screencap failed"})

    real_async_client = httpx.AsyncClient
    with patch(
        "artemis.clients.http_screenshot.httpx.AsyncClient",
        side_effect=lambda **_kw: real_async_client(transport=httpx.MockTransport(_handler_500)),
    ):
        with pytest.raises(HttpScreenshotError, match="HTTP 500.*ADB screencap failed"):
            await driver.get_screen_data(skip_settling=True)


@pytest.mark.asyncio
async def test_android_driver_preserves_native_resolution_in_physical_camera_aruco_mode(
    monkeypatch,
):
    """Physical camera + ArUco image dimensions (e.g., 670x1392) must never overwrite real wm size (1080x2400)."""
    from io import BytesIO
    from PIL import Image
    from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
    from artemis.controllers.unified_controller import UnifiedMobileController
    from artemis.mcp.actuators.adb import AdbActuator
    from artemis.platform import platform

    monkeypatch.setenv("VISION_ONLY_MODE", "true")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", True)
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)

    mock_adb_client = MagicMock()
    mock_device = MagicMock()
    mock_device.app_current.return_value = None
    mock_device.shell.return_value = "Physical size: 1080x2400\n"
    mock_adb_client.device.return_value = mock_device

    driver = AndroidAdbDriver(
        device_id="NGCLC30107",
        adb_client=mock_adb_client,
        width=720,
        height=1600,
    )

    buf = BytesIO()
    Image.new("RGB", (670, 1392), color=(10, 20, 30)).save(buf, format="JPEG")
    crop_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    def _handler_ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ok": True,
                "image_base64": crop_b64,
                "screen_width": 670,
                "screen_height": 1392,
                "message": "ok",
            },
        )

    real_async_client = httpx.AsyncClient
    with patch(
        "artemis.clients.http_screenshot.httpx.AsyncClient",
        side_effect=lambda **_kw: real_async_client(transport=httpx.MockTransport(_handler_ok)),
    ):
        screen_data = await driver.get_screen_data(skip_settling=True)

    assert driver.screen_size == (1080, 2400)
    assert screen_data.width == 1080
    assert screen_data.height == 2400

    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="NGCLC30107",
            device_width=screen_data.width,
            device_height=screen_data.height,
        ),
    )
    actuator = AdbActuator(ctx, controller=UnifiedMobileController(ctx))
    # Normalized center (500, 500) must map to real 1080x2400 pixels (540, 1200), not (335, 696).
    assert actuator._to_px(500, 500) == (540, 1200)
    assert actuator._to_px(130, 925) == (140, 2220)


@pytest.mark.asyncio
async def test_android_driver_reports_adb_shell_failures_explicitly(caplog):
    """Null device handles, error strings, and non-zero exit codes must return False, and press_key logs [ADB]."""
    mock_adb_client = MagicMock()
    mock_device = MagicMock()
    mock_device.shell.return_value = ""
    mock_adb_client.device.return_value = mock_device

    driver = AndroidAdbDriver(device_id="NGCLC30107", adb_client=mock_adb_client)

    with caplog.at_level("INFO"):
        assert await driver.press_key(KeyCode.HOME) is True
    assert "[ADB] input keyevent 3" in caplog.text

    # Error message returned by adb shell must fail cleanly.
    mock_device.shell.return_value = (
        "java.lang.SecurityException: Injecting to another application requires INJECT_EVENTS permission"
    )
    assert await driver.press_key(KeyCode.HOME) is False
    assert await driver.tap(100, 200) is False
    assert await driver.swipe(100, 200, 300, 400) is False

    # Non-zero returncode attribute on shell output must fail cleanly.
    mock_device.shell.return_value = SimpleNamespace(returncode=1, output="Error: device offline")
    assert await driver.press_key(KeyCode.BACK) is False

    # Null device handle must return False without silent success.
    null_client = MagicMock()
    null_client.device.return_value = None
    null_driver = AndroidAdbDriver(device_id="missing-dev", adb_client=null_client)
    assert await null_driver.press_key(KeyCode.HOME) is False
    assert await null_driver.tap(10, 10) is False
    assert await null_driver.swipe(10, 10, 20, 20) is False

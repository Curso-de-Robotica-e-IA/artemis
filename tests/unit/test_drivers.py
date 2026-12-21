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
from unittest.mock import AsyncMock, MagicMock

import pytest

from artemis.drivers.base import KeyCode, ScreenData, SwipeDirection
from artemis.drivers.mock.mock_driver import MockDeviceDriver
from artemis.drivers.android.adb_driver import AndroidAdbDriver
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

    # 3b. Drag (press, hold, and drag)
    assert await driver.drag(100, 200, 300, 400, hold_ms=1500, duration_ms=500) is True
    assert driver.action_history[-1] == {
        "action": "drag",
        "start": (100, 200),
        "end": (300, 400),
        "hold_ms": 1500,
        "duration_ms": 500,
    }

    # 3c. Drag-and-hold then drop
    assert await driver.drop(500, 100) is False  # nothing held yet
    assert await driver.drag_and_hold(100, 200, 100, 150, hold_ms=1000, duration_ms=300) is True
    assert driver.action_history[-1]["action"] == "drag_and_hold"
    assert driver.action_history[-1]["continuing"] is False
    assert await driver.drop(500, 100, duration_ms=400) is True
    assert driver.action_history[-1] == {
        "action": "drop",
        "from": (100, 150),
        "end": (500, 100),
        "duration_ms": 400,
    }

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
async def test_android_driver_drag_motionevent_and_fallback():
    """AndroidAdbDriver.drag uses continuous motionevent DOWN->sleep->MOVE->UP with draganddrop fallback."""
    mock_adb_client = MagicMock()
    mock_adb_device = MagicMock()
    mock_adb_client.device.return_value = mock_adb_device
    mock_adb_device.shell.return_value = ""

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=mock_adb_client,
        width=1080,
        height=2400,
    )

    ok = await driver.drag(100, 200, 500, 200, hold_ms=1500, duration_ms=200)
    assert ok is True
    cmd = mock_adb_device.shell.call_args.args[0]
    assert cmd.startswith(
        "input motionevent DOWN 100 200 && sleep 1.500 && input motionevent MOVE "
    )
    assert "input motionevent MOVE 500 200" in cmd
    assert cmd.endswith("input motionevent UP 500 200")

    # hold_ms=0 skips the initial hold sleep
    mock_adb_device.shell.reset_mock()
    ok_no_hold = await driver.drag(100, 200, 500, 200, hold_ms=0, duration_ms=100)
    assert ok_no_hold is True
    cmd_no_hold = mock_adb_device.shell.call_args.args[0]
    assert cmd_no_hold.startswith("input motionevent DOWN 100 200 && input motionevent MOVE ")

    # Fallback to input draganddrop if device does not support input motionevent
    mock_adb_device.shell.reset_mock()
    mock_adb_device.shell.side_effect = ["Error: Unknown command: motionevent", ""]
    ok_fb = await driver.drag(100, 200, 500, 600, hold_ms=1200, duration_ms=500)
    assert ok_fb is True
    assert mock_adb_device.shell.call_count == 2
    assert (
        mock_adb_device.shell.call_args_list[1].args[0] == "input draganddrop 100 200 500 600 500"
    )

    # Returns False when both motionevent and fallback fail
    mock_adb_device.shell.reset_mock()
    mock_adb_device.shell.side_effect = [
        "Error: Unknown command: motionevent",
        "Error: Unknown command: draganddrop",
    ]
    ok_fail = await driver.drag(100, 200, 500, 600, hold_ms=1200, duration_ms=500)
    assert ok_fail is False


@pytest.mark.asyncio
async def test_android_driver_drag_and_hold_then_drop_and_auto_release():
    """drag_and_hold omits UP, continuation omits DOWN, drop emits MOVE->UP, and unrelated actions auto-release."""
    mock_adb_client = MagicMock()
    mock_adb_device = MagicMock()
    mock_adb_client.device.return_value = mock_adb_device
    mock_adb_device.shell.return_value = ""

    driver = AndroidAdbDriver(
        device_id="emulator-5554",
        adb_client=mock_adb_client,
        width=1080,
        height=2400,
    )

    # Dropping without an active hold returns False
    assert await driver.drop(500, 100) is False
    mock_adb_device.shell.assert_not_called()

    # 1. Fresh drag_and_hold sends DOWN -> sleep -> MOVE without UP
    assert await driver.drag_and_hold(200, 1200, 200, 1000, hold_ms=1200, duration_ms=200) is True
    cmd1 = mock_adb_device.shell.call_args.args[0]
    assert cmd1.startswith(
        "input motionevent DOWN 200 1200 && sleep 1.200 && input motionevent MOVE "
    )
    assert "UP" not in cmd1
    assert driver._held_position == (200, 1000)

    # 2. Continuing drag_and_hold moves from held position without a new DOWN or UP
    mock_adb_device.shell.reset_mock()
    assert await driver.drag_and_hold(200, 1000, 400, 800, hold_ms=0, duration_ms=200) is True
    cmd2 = mock_adb_device.shell.call_args.args[0]
    assert "DOWN" not in cmd2
    assert "UP" not in cmd2
    assert "input motionevent MOVE 400 800" in cmd2
    assert driver._held_position == (400, 800)

    # 3. Drop moves from held position to target and sends UP
    mock_adb_device.shell.reset_mock()
    assert await driver.drop(540, 150, duration_ms=200) is True
    cmd3 = mock_adb_device.shell.call_args.args[0]
    assert "DOWN" not in cmd3
    assert "input motionevent MOVE 540 150" in cmd3
    assert cmd3.endswith("input motionevent UP 540 150")
    assert driver._held_position is None

    # 4. In-place drop sends only UP at held position
    mock_adb_device.shell.reset_mock()
    assert await driver.drag_and_hold(300, 900, 300, 900, hold_ms=500, duration_ms=100) is True
    mock_adb_device.shell.reset_mock()
    assert await driver.drop() is True
    mock_adb_device.shell.assert_called_once_with("input motionevent UP 300 900")
    assert driver._held_position is None

    # 5. Unrelated action (tap) auto-releases active held touch before tapping
    assert await driver.drag_and_hold(300, 900, 350, 850, hold_ms=500, duration_ms=100) is True
    mock_adb_device.shell.reset_mock()
    assert await driver.tap(500, 500) is True
    assert mock_adb_device.shell.call_args_list[0].args[0] == "input motionevent UP 350 850"
    assert mock_adb_device.shell.call_args_list[1].args[0] == "input tap 500 500"
    assert driver._held_position is None


@pytest.mark.asyncio
async def test_android_driver_preserves_elements_from_combined_screen_data():
    """The combined uiautomator2 response is the authoritative live snapshot."""
    mock_adb_client = MagicMock()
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

    screen_data = await driver.get_screen_data(skip_settling=True)

    assert screen_data.ui_elements == [expected_elements[1]]
    assert screen_data.ui_hierarchy_xml == "<hierarchy />"
    mock_ui_client.get_hierarchy.assert_not_called()


@pytest.mark.asyncio
async def test_android_driver_parses_xml_hierarchy_fallback():
    """XML-only clients remain supported without discarding their hierarchy."""
    mock_adb_client = MagicMock()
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

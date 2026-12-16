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

"""Actuator layer tests: coordinate conversion, message parity, driver dispatch."""

from typing import Any, cast

import pytest

from artemis.config.settings import settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.mcp.action_manifest import DEVICE_ACTIONS, validate_actuator
from artemis.mcp.action_types import ActionCode
from artemis.mcp.actuators import Actuator, AdbActuator, MockActuator
from artemis.platform import platform


@pytest.fixture(autouse=True)
def _isolate_camera_visual_flags(monkeypatch):
    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)


@pytest.fixture
def actuator() -> MockActuator:
    return MockActuator(width=1000, height=2000)


def test_mock_actuator_satisfies_protocol(actuator):
    assert isinstance(actuator, Actuator)
    assert isinstance(actuator, AdbActuator)
    assert actuator.capabilities() == DEVICE_ACTIONS
    assert actuator.extensions() == []


@pytest.mark.asyncio
async def test_click_converts_normalized_to_pixels(actuator):
    res = await actuator.click(500, 500)
    assert res.ok and res.code is ActionCode.OK
    # Historical wording is part of the contract: transcripts and traces assert on it.
    assert res.message == "Tapped at [500, 500] (normalized)."
    assert res.normalized_coordinates == [500, 500]
    assert actuator.action_history[-1] == {
        "action": "tap",
        "x": 500,
        "y": 1000,
        "times": 1,
        "duration_ms": 100,
    }


@pytest.mark.asyncio
async def test_click_sequence_taps_each_point(actuator):
    res = await actuator.click_sequence([(100, 100), (900, 900)], delay_ms=1)
    assert res.ok
    assert res.message == ("Tapped in sequence at [100, 100]; [900, 900] (normalized).")
    taps = [h for h in actuator.action_history if h["action"] == "tap"]
    assert [(t["x"], t["y"]) for t in taps] == [(100, 200), (900, 1800)]


@pytest.mark.asyncio
async def test_long_press_message_and_duration(actuator):
    res = await actuator.long_press(250, 750, duration_ms=1500)
    assert res.ok
    assert res.message == "Long-pressed at [250, 750] (normalized) for 1500ms."
    assert res.duration_ms == 1500


@pytest.mark.asyncio
async def test_swipe_reports_normalized_endpoints(actuator):
    res = await actuator.swipe((500, 800), (500, 200), 400)
    assert res.ok
    assert res.message == "Swiped from [500, 800] to [500, 200] (normalized)."
    assert res.normalized_coordinates == [500, 800, 500, 200]


@pytest.mark.asyncio
async def test_press_key_forwards_unknown_keycode_to_driver(actuator):
    # Arbitrary keycodes (KEYCODE_* names, numeric codes) pass through to the driver,
    # matching the historical adb_server behavior of accepting any Android key event.
    res = await actuator.press_key("KEYCODE_DPAD_DOWN")
    assert res.ok
    assert res.message == "Pressed key 'KEYCODE_DPAD_DOWN'."
    assert actuator.action_history[-1]["action"] == "press_key"


@pytest.mark.asyncio
async def test_press_key_rejects_empty_key(actuator):
    res = await actuator.press_key("")
    assert not res.ok
    assert res.code is ActionCode.INVALID_ARGS


@pytest.mark.asyncio
async def test_input_text_append_moves_cursor_and_preserves_text(actuator, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _instant_sleep)
    res = await actuator.input_text("hello", (500, 300), clear_exist=False)
    assert res.ok
    assert res.message == "Typed 'hello' at [500, 300] (normalized)."
    actions = [h["action"] for h in actuator.action_history]
    # Append semantics: focus tap, cursor-to-end (KEYCODE_MOVE_END), then type without
    # clearing — matching the historical adb_server focus_and_input_text contract.
    assert actions == ["tap", "press_key", "input_text"]
    typed = actuator.action_history[-1]
    assert typed["clear_existing"] is False
    cursor = actuator.action_history[-2]
    assert cursor["key"] == "123"


@pytest.mark.asyncio
async def test_input_text_clear_erases_then_types_without_reclearing(actuator, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _instant_sleep)
    res = await actuator.input_text("hello", (500, 300), clear_exist=True)
    assert res.ok
    actions = [h["action"] for h in actuator.action_history]
    # The controller's full clear runs as a shell keyevent batch on this driver.
    assert actions == ["tap", "execute_shell", "input_text"]
    assert actuator.action_history[-1]["clear_existing"] is False


async def _instant_sleep(_delay, *args, **kwargs):
    return None


@pytest.mark.asyncio
async def test_wait_for_delay(actuator):
    res = await actuator.wait_for_delay(1)
    assert res.ok
    assert res.message == "Waited 1ms."


def test_partial_capabilities_are_reported():
    partial = MockActuator(capabilities=frozenset({"click_sequence"}))
    assert partial.capabilities() == frozenset({"click_sequence"})


@pytest.mark.asyncio
async def test_observation_primitives(actuator):
    shot = await actuator.take_screenshot()
    assert isinstance(shot, str) and len(shot) > 0
    data = await actuator.get_screen_data()
    assert data.width == 1000 and data.height == 2000


@pytest.mark.asyncio
async def test_press_key_surfaces_controller_false_for_home_back_enter():
    """HOME, BACK, and ENTER must return ActionResult(ok=False) when controller returns False."""

    class _FailingController:
        async def go_home(self) -> bool:
            return False

        async def go_back(self) -> bool:
            return False

        async def press_enter(self) -> bool:
            return False

    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="dev-1",
            device_width=1080,
            device_height=2400,
        )
    )
    act = AdbActuator(ctx, controller=cast(Any, _FailingController()))
    for key_name in ("HOME", "BACK", "ENTER"):
        res = await act.press_key(key_name)
        assert not res.ok
        assert res.code is ActionCode.DEVICE_ERROR
        assert key_name in res.message


@pytest.mark.asyncio
async def test_pure_visual_input_mode_hides_and_blocks_manage_app_and_input_text(monkeypatch):
    """Physical camera / pure visual mode removes manage_app & input_text and preserves ADB defaults."""
    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="dev-1",
            device_width=1080,
            device_height=2400,
        )
    )
    act = AdbActuator(ctx, controller=cast(Any, object()))

    # 1. Standard ADB mode (USE_PHYSICAL_CAMERA=false, flags unset): full DEVICE_ACTIONS kept.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    assert act.capabilities() == DEVICE_ACTIONS

    # 2. Physical camera active with flags unset -> pure visual mode auto-enables.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)
    caps = act.capabilities()
    assert "manage_app" not in caps
    assert "input_text" not in caps
    assert "press_key" not in caps
    assert {"click", "click_sequence", "swipe", "long_press"} <= caps
    validate_actuator(act)

    res_launch = await act.manage_app("launch", "Play Store")
    assert not res_launch.ok
    assert res_launch.code is ActionCode.UNSUPPORTED

    res_type = await act.input_text("spotify")
    assert not res_type.ok
    assert res_type.code is ActionCode.UNSUPPORTED

    res_key = await act.press_key("BACK")
    assert not res_key.ok
    assert res_key.code is ActionCode.UNSUPPORTED

    # 3. Explicit override RFNIT_PURE_VISUAL_INPUT=false restores both tools even with physical camera.
    monkeypatch.setenv("RFNIT_PURE_VISUAL_INPUT", "false")
    assert act.capabilities() == DEVICE_ACTIONS

    # 4. DISABLE_ADB_LAUNCH_APP=true disables only manage_app while keeping input_text in ADB mode.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.setenv("DISABLE_ADB_LAUNCH_APP", "true")
    caps_no_launch = act.capabilities()
    assert "manage_app" not in caps_no_launch
    assert "input_text" in caps_no_launch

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

"""Unit tests for DISABLE_ADB_KEY_EVENTS inheritance, guards, and prompts."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from jinja2 import Template
from langchain_core.messages import ToolMessage
from pydantic import ValidationError
import pytest

from artemis.agents.flash.runner import FlashRunner
from artemis.agents.operator.operator import OperatorNode
from artemis.agents.operator.prompts import (
    OPERATOR_PROMPT_TOOLSET,
    apply_operator_prompt_contract,
    load_operator_prompts,
    resolve_operator_prompt_tools,
)
from artemis.agents.validator.action_execution import exec_action
from artemis.config import (
    ADB_KEY_EVENTS_DISABLED_ERROR,
    ENV_VISION_ONLY_MODE,
    is_adb_key_events_disabled,
    settings,
)
from artemis.config.agent import MemoryTranscriptConfig
from artemis.config.settings import (
    Settings,
    is_non_invasive_mode,
    is_pure_visual_input_mode,
)
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.mcp.action_executor import McpActionExecutor
from artemis.mcp.action_manifest import validate_actuator
from artemis.mcp.action_types import ActionCode
from artemis.mcp.actuators import AdbActuator, HttpTouchActuator, MockActuator
from artemis.platform import platform


@pytest.fixture(autouse=True)
def _isolate_visual_and_key_flags(monkeypatch):
    for key in (
        ENV_VISION_ONLY_MODE,
        "ARTEMIS_ACTUATOR_BACKEND",
        "USE_PHYSICAL_CAMERA",
        "RFNIT_PURE_VISUAL_INPUT",
        "PURE_VISUAL_INPUT",
        "DISABLE_ADB_LAUNCH_APP",
        "DISABLE_ADB_KEY_EVENTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(ENV_VISION_ONLY_MODE, "false")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)


def _device_ctx() -> ArtemisContext:
    return ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="test-key-dev",
            device_width=1080,
            device_height=2400,
        )
    )


# ---------------------------------------------------------------------------
# (a) Settings, inheritance chain, and explicit overrides
# ---------------------------------------------------------------------------


def test_disable_adb_key_events_inheritance_chain_and_overrides(monkeypatch):
    # Baseline: standard ADB + digital screenshot mode -> False.
    assert is_pure_visual_input_mode() is False
    assert is_adb_key_events_disabled() is False

    # USE_PHYSICAL_CAMERA=true -> RFNIT_PURE_VISUAL_INPUT (None) -> DISABLE_ADB_KEY_EVENTS (None) => True.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    assert is_pure_visual_input_mode() is True
    assert is_adb_key_events_disabled() is True

    # RFNIT_PURE_VISUAL_INPUT=false breaks inheritance -> DISABLE_ADB_KEY_EVENTS (None) => False.
    monkeypatch.setenv("RFNIT_PURE_VISUAL_INPUT", "false")
    assert is_pure_visual_input_mode() is False
    assert is_adb_key_events_disabled() is False

    # Explicit DISABLE_ADB_KEY_EVENTS=true overrides RFNIT_PURE_VISUAL_INPUT=false & USE_PHYSICAL_CAMERA=false.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    assert is_adb_key_events_disabled() is True

    # RFNIT_PURE_VISUAL_INPUT=true with USE_PHYSICAL_CAMERA=false and DISABLE_ADB_KEY_EVENTS unset => True.
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setenv("RFNIT_PURE_VISUAL_INPUT", "true")
    assert is_pure_visual_input_mode() is True
    assert is_adb_key_events_disabled() is True

    # Explicit DISABLE_ADB_KEY_EVENTS=false overrides RFNIT_PURE_VISUAL_INPUT=true, USE_PHYSICAL_CAMERA=true,
    # and default_non_invasive=True.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
    assert is_adb_key_events_disabled() is False
    assert is_adb_key_events_disabled(default_non_invasive=True) is False


def test_disable_adb_key_events_settings_precedence_and_validation(monkeypatch):
    # settings.DISABLE_ADB_KEY_EVENTS applies when env var is unset.
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", True)
    assert is_adb_key_events_disabled() is True

    # Explicit env var overrides settings attribute.
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
    assert is_adb_key_events_disabled() is False

    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", False)
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    assert is_adb_key_events_disabled() is True

    # Pydantic Settings field validator parses optional bool flags and rejects invalid strings.
    assert Settings(DISABLE_ADB_KEY_EVENTS=None).DISABLE_ADB_KEY_EVENTS is None
    assert Settings(DISABLE_ADB_KEY_EVENTS="true").DISABLE_ADB_KEY_EVENTS is True
    assert Settings(DISABLE_ADB_KEY_EVENTS="false").DISABLE_ADB_KEY_EVENTS is False
    assert Settings(DISABLE_ADB_KEY_EVENTS="").DISABLE_ADB_KEY_EVENTS is None
    with pytest.raises(ValidationError):
        Settings(DISABLE_ADB_KEY_EVENTS="not-a-bool")


# ---------------------------------------------------------------------------
# (b) Tool filtering and runtime / executor guards (including "back" alias)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_actuators_filter_and_reject_press_key_when_disabled(monkeypatch):
    ctx = _device_ctx()
    adb_act = AdbActuator(ctx, controller=MagicMock())
    http_act = HttpTouchActuator(ctx)

    # 1. Standard ADB mode: AdbActuator exposes press_key.
    assert "press_key" in adb_act.capabilities()
    validate_actuator(adb_act)

    # HttpTouchActuator defaults to non-invasive -> press_key excluded and rejected.
    assert "press_key" not in http_act.capabilities()
    validate_actuator(http_act)
    res_http = await http_act.press_key("HOME")
    assert not res_http.ok
    assert res_http.code is ActionCode.UNSUPPORTED
    assert res_http.message == ADB_KEY_EVENTS_DISABLED_ERROR

    # 2. DISABLE_ADB_KEY_EVENTS=true removes press_key from AdbActuator and blocks press_key().
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    assert "press_key" not in adb_act.capabilities()
    validate_actuator(adb_act)
    res_adb = await adb_act.press_key("BACK")
    assert not res_adb.ok
    assert res_adb.code is ActionCode.UNSUPPORTED
    assert res_adb.message == ADB_KEY_EVENTS_DISABLED_ERROR

    # 3. Explicit DISABLE_ADB_KEY_EVENTS=false restores press_key on HttpTouchActuator even with physical camera.
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
    assert "press_key" in http_act.capabilities()
    assert "press_key" in adb_act.capabilities()


def test_flash_and_operator_omit_press_key_from_available_tools(monkeypatch):
    ctx = _device_ctx()
    ctx.actuator = AdbActuator(ctx, controller=MagicMock())

    # Enabled in standard ADB mode.
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_default = [t.name for t in FlashRunner(ctx, goal="Go home")._get_tools()]
    assert "press_key" in flash_tools_default
    assert "press_key" in OperatorNode(ctx)._available_device_actions()
    assert "press_key" in resolve_operator_prompt_tools(ctx)

    # Disabled via DISABLE_ADB_KEY_EVENTS=true.
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_disabled = [t.name for t in FlashRunner(ctx, goal="Go home")._get_tools()]
    assert "press_key" not in flash_tools_disabled
    assert "press_key" not in OperatorNode(ctx)._available_device_actions()
    assert "press_key" not in resolve_operator_prompt_tools(ctx)

    # Disabled via inheritance from USE_PHYSICAL_CAMERA=true.
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_cam = [t.name for t in FlashRunner(ctx, goal="Go home")._get_tools()]
    assert "press_key" not in flash_tools_cam
    assert "press_key" not in OperatorNode(ctx)._available_device_actions()
    assert "press_key" not in resolve_operator_prompt_tools(ctx)

    # Restored via explicit DISABLE_ADB_KEY_EVENTS=false.
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "false")
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_override = [t.name for t in FlashRunner(ctx, goal="Go home")._get_tools()]
    assert "press_key" in flash_tools_override
    assert "press_key" in OperatorNode(ctx)._available_device_actions()
    assert "press_key" in resolve_operator_prompt_tools(ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_name, args",
    [
        ("press_key", {"key": "HOME"}),
        ("press_key", {"key": "BACK"}),
        ("press_key", {"key": "RECENTS"}),
        ("press_key", {"key": "ENTER"}),
        ("mcp:press_key", {"key": "BACK"}),
        ("back", {}),
        ("BACK", {}),
        ("mcp:back", {}),
    ],
)
async def test_mcp_action_executor_rejects_press_key_and_back_alias(
    monkeypatch, tool_name, args
):
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    ctx = _device_ctx()
    actuator = MockActuator(width=1080, height=2400)
    executor = McpActionExecutor(ctx, actuator=actuator)
    state = SimpleNamespace(indexed_elements=[], indexed_points=[], latest_screenshot=None)

    res = await executor.execute(tool_name, args, "tc_key_1", state)

    assert res.status == "error"
    assert res.metadata["code"] == ActionCode.UNSUPPORTED.value
    assert res.text_summary == ADB_KEY_EVENTS_DISABLED_ERROR
    assert "on-screen Android navigation bar icons" in res.text_summary
    assert "virtual keyboard" in res.text_summary
    assert actuator.action_history == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action_item",
    [
        {"action": "press_key", "keycode": "KEYCODE_HOME"},
        {"action": "press_key", "keycode": "KEYCODE_BACK"},
        {"action": "back"},
    ],
)
async def test_validator_exec_action_rejects_press_key_and_back_alias(monkeypatch, action_item):
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    ctx = _device_ctx()
    session = MagicMock()
    session.call = AsyncMock(side_effect=AssertionError("session.call must not run"))

    ok, msg = await exec_action(ctx, session, action_item)

    assert ok is False
    assert msg == ADB_KEY_EVENTS_DISABLED_ERROR
    session.call.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["press_key", "back"])
async def test_operator_loop_rejects_press_key_and_back_with_clear_guidance(
    monkeypatch, tool_name
):
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    mock_ctx = MagicMock(spec=ArtemisContext)
    mock_ctx.actuator = None
    mock_ctx.execution_setup = None
    mock_ctx.data_engine = None

    mock_state = MagicMock()
    mock_state.subagent_calls = []
    mock_state.initial_goal = "Navigate back"
    mock_state.operator_raw_data = {
        "screenshot_b64": "YmFzZTY0X3NjcmVlbnNob3Q=",
        "xml_hierarchy": [],
        "width": 1080,
        "height": 2400,
    }
    mock_state.latest_ui_hierarchy = []

    turn_1 = MagicMock()
    turn_1.content = "Attempting hardware back."
    turn_1.tool_calls = [{"name": tool_name, "args": {"key": "BACK"}, "id": "call_key"}]
    turn_2 = MagicMock()
    turn_2.content = "Tapping on-screen back icon instead."
    turn_2.tool_calls = [
        {
            "name": "click",
            "args": {"target": [250, 960], "target_description": "on-screen back icon"},
            "id": "call_click",
        }
    ]
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=[turn_1, turn_2])
    mock_llm.bind_tools.return_value = mock_llm

    with patch("artemis.agents.operator.operator.get_llm", return_value=mock_llm):
        node = OperatorNode(
            mock_ctx, transcript_config=MemoryTranscriptConfig(enabled=False)
        )
        node_update = await node(mock_state)

    assert mock_llm.ainvoke.await_count == 2
    second_turn_messages = mock_llm.ainvoke.call_args_list[1].args[0]
    tool_msgs = {
        m.tool_call_id: m for m in second_turn_messages if isinstance(m, ToolMessage)
    }
    assert "call_key" in tool_msgs
    assert tool_msgs["call_key"].status == "error"
    assert tool_msgs["call_key"].content == ADB_KEY_EVENTS_DISABLED_ERROR

    decisions = json.loads(node_update["structured_decisions"])
    assert len(decisions) == 1
    assert decisions[0]["action"] == "tap"


# ---------------------------------------------------------------------------
# (c) Prompt instructions in Flash, Pro Operator, and Pro Planner
# ---------------------------------------------------------------------------


def test_prompts_include_nav_bar_and_keyboard_guidance_when_key_events_disabled(monkeypatch):
    ctx = _device_ctx()
    ctx.actuator = AdbActuator(ctx, controller=MagicMock())
    planner_data = json.loads(
        Path("artemis/agents/planner/planner.json").read_text(encoding="utf-8")
    )

    # 1. Standard ADB mode: press_key enabled -> guidance omitted everywhere.
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_runner = FlashRunner(ctx, goal="Search and navigate back")
        flash_tools_on = flash_runner._get_tools()
        flash_prompt_on = flash_runner._render_system_prompt(flash_tools_on)

    op_tools_on = resolve_operator_prompt_tools(ctx)
    op_prompt_on = apply_operator_prompt_contract(
        load_operator_prompts()["main_template"], available_tools=op_tools_on
    )
    planner_prompt_on = Template(planner_data["blocks"]["capabilities_operator"]).render(
        non_invasive_mode=is_non_invasive_mode(),
        disable_adb_key_events=is_adb_key_events_disabled(),
        pure_visual_input=is_pure_visual_input_mode(),
    )

    for prompt in (flash_prompt_on, op_prompt_on, planner_prompt_on):
        assert "On-Screen Navigation Bar & Keyboard Action Keys Only" not in prompt

    # 2. DISABLE_ADB_KEY_EVENTS=true (standalone, with manage_app/input_text still enabled)
    #    -> guidance included cleanly without leaking `press_key` into Flash/Operator prompts.
    monkeypatch.setenv("DISABLE_ADB_KEY_EVENTS", "true")
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_off = flash_runner._get_tools()
        flash_prompt_off = flash_runner._render_system_prompt(flash_tools_off)

    op_tools_off = resolve_operator_prompt_tools(ctx)
    op_prompt_off = apply_operator_prompt_contract(
        load_operator_prompts()["main_template"], available_tools=op_tools_off
    )
    planner_prompt_off = Template(planner_data["blocks"]["capabilities_operator"]).render(
        non_invasive_mode=is_non_invasive_mode(),
        disable_adb_key_events=is_adb_key_events_disabled(),
        pure_visual_input=is_pure_visual_input_mode(),
    )

    for prompt in (flash_prompt_off, op_prompt_off, planner_prompt_off):
        assert "**On-Screen Navigation Bar & Keyboard Action Keys Only**" in prompt
        assert "Back `<`, Home `○`, Recents `▢`" in prompt
        assert "Search / Enter / Go / Done" in prompt
        assert "`BACK`, `HOME`, `RECENTS`, `ENTER`" in prompt

    assert "`press_key`" not in flash_prompt_off
    assert "`press_key`" not in op_prompt_off
    assert "5. **On-Screen Navigation Bar & Keyboard Action Keys Only**" in flash_prompt_off

    # 3. Full pure visual mode (input_text also disabled) numbers the Flash rule as 6.
    monkeypatch.setenv("RFNIT_PURE_VISUAL_INPUT", "true")
    with patch("artemis.controllers.unified_controller.get_driver"):
        flash_tools_full = flash_runner._get_tools()
        flash_prompt_full = flash_runner._render_system_prompt(flash_tools_full)
    assert "6. **On-Screen Navigation Bar & Keyboard Action Keys Only**" in flash_prompt_full
    assert "tap the visible on-screen Home (`○`) or Back (`<`) navigation bar icon" in flash_prompt_full
    assert "`press_key`" not in flash_prompt_full


def test_operator_prompt_toolset_matches_existing_operator_contract():
    """Smoke check that full-set Operator prompt remains unchanged when press_key is present."""
    out = apply_operator_prompt_contract(
        load_operator_prompts()["main_template"],
        available_tools=OPERATOR_PROMPT_TOOLSET,
    )
    assert "`press_key`" in out
    assert "On-Screen Navigation Bar & Keyboard Action Keys Only" not in out

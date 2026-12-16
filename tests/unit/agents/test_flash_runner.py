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

"""Unit tests for Universal FlashRunner."""

import base64
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from artemis.agents.explorer.constants import ASK_EXPLORER_DESCRIPTION
from artemis.agents.flash.runner import FlashRunner
from artemis.agents.validator.tool_declarations import (
    ASK_EXPLORER_TOOL,
    ToolExecutionResult,
)
from artemis.context import ArtemisContext


@pytest.fixture
def mock_context():
    ctx = Mock(spec=ArtemisContext)
    ctx.llm_config = Mock()
    mock_llm_cfg = Mock()
    mock_llm_cfg.model = "gemini-2.5-flash"
    mock_llm_cfg.temperature = 0.1
    ctx.llm_config.get_agent.return_value = mock_llm_cfg

    ctx.device = Mock()
    ctx.device.device_width = 1080
    ctx.device.device_height = 2400
    ctx.data_engine = None
    ctx.adb_client = None
    ctx.driver = Mock()
    return ctx


def test_flash_runner_tools_initialization(mock_context, monkeypatch):
    """Verify FlashRunner gathers correct active tools in standard ADB mode."""
    from artemis.config.settings import settings

    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "false")
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", False)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="Test Open Settings")
        tools = runner._get_tools()

        tool_names = [t.name for t in tools]
        assert "click" in tool_names
        assert "click_sequence" in tool_names
        assert "swipe" in tool_names
        assert "input_text" in tool_names
        assert "manage_app" in tool_names
        assert "ask_explorer" in tool_names
        assert "report_task_status" in tool_names
        # Validator's report_failure_analysis should NOT be in FlashRunner
        assert "report_failure_analysis" not in tool_names
        # Flash has no note-writing tool and its prompt never teaches notes:
        # the Validator set's note readers are not bound.
        assert "read_note" not in tool_names
        assert "list_notes" not in tool_names
        assert tool_names[:2] == ["click", "click_sequence"]

        prompt = runner._render_system_prompt(tools)
        assert "**App Launching**" in prompt
        assert (
            "When coordinate grid lines are visible on the screenshot, use them to read the "
            "exact geometric center of the target button and avoid edges or gaps near adjacent keys."
            in prompt
        )
        assert (
            '4. **App Launching**: To start or reset an application, always use '
            '`manage_app(action="launch", app_name="...")` or `action="stop"`. '
            "Do not manually swipe across home screens." in prompt
        )
        assert "**Visual Navigation Only**" not in prompt
        assert "**Priority 1 — Home Screen**" not in prompt
        assert "**Wrong-App / Unintended Dialog Recovery**" not in prompt
        assert "**On-Screen Virtual Keyboard Typing**" not in prompt
        assert "without the on-screen virtual keyboard" not in prompt
        assert "tap at most one key or calculator button per turn" not in prompt
        assert "**Splash / Loading Screen Wait**" not in prompt


def test_flash_runner_pure_visual_input_mode_hides_launch_and_input_text_and_teaches_keyboard(
    mock_context, monkeypatch
):
    """In physical camera mode, manage_app & input_text are omitted and virtual keyboard typing is taught."""
    from artemis.config.settings import settings

    monkeypatch.setenv("VISION_ONLY_MODE", "false")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="Open Spotify and search Lo-Fi")
        tools = runner._get_tools()

        tool_names = [t.name for t in tools]
        assert "manage_app" not in tool_names
        assert "input_text" not in tool_names
        assert "press_key" not in tool_names
        assert "wait_for_delay" in tool_names
        assert {"click", "click_sequence", "long_press", "swipe"} <= set(tool_names)

        prompt = runner._render_system_prompt(tools)
        assert "**App Launching**" not in prompt
        assert "`manage_app`" not in prompt
        assert "`input_text`" not in prompt
        assert "`press_key`" not in prompt
        assert "**Visual Navigation Only**" in prompt

        p1 = prompt.index("**Priority 1 — Home Screen**")
        p2 = prompt.index("**Priority 2 — App Drawer**")
        p3 = prompt.index("**Priority 3 — Launcher Search**")
        p4 = prompt.index("**Wrong-App / Unintended Dialog Recovery**")
        assert p1 < p2 < p3 < p4

        assert (
            "When coordinate grid lines are visible on the screenshot, use them to read the "
            "exact geometric center of the target button and avoid edges or gaps near adjacent keys."
            in prompt
        )
        assert "quick single tap on the center of the icon" in prompt
        assert "never use `long_press` to launch an app" in prompt
        assert "open the app drawer (use `swipe` upward from the Home screen)" in prompt
        assert "wherever the device launcher places it" in prompt
        assert (
            "tap near the center of that search control—avoiding outer edges "
            "near neighboring app icons" in prompt
        )
        assert "do NOT tap `OK` or `Allow`" in prompt
        assert "tap the visible on-screen Home (`○`) or Back (`<`) navigation bar icon" in prompt
        assert "**On-Screen Navigation Bar & Keyboard Action Keys Only**" in prompt
        assert "**Splash / Loading Screen Wait**" in prompt
        assert (
            "do NOT blindly tap where controls are expected—call `wait_for_delay` "
            "for the app interface to finish loading before tapping controls" in prompt
        )

        assert "**On-Screen Virtual Keyboard Typing**" in prompt
        assert "tap each character key individually one by one on the virtual keyboard" in prompt
        assert (
            "If a search screen or input field is visible without the on-screen virtual keyboard"
            in prompt
        )
        assert "do NOT call `wait_for_delay` waiting for the keyboard to appear" in prompt
        assert (
            'immediately tap directly inside the "Search" / text input field to focus it '
            "and bring up the keyboard" in prompt
        )
        assert (
            "tap at most one key or calculator button per turn—never batch multiple "
            "keys or buttons in `click_sequence`" in prompt
        )
        assert (
            "verify on the next screenshot that the expected character or digit "
            "appeared on screen before tapping the next key" in prompt
        )
        assert "2-3 unmistakably clear keys" not in prompt
        assert "Never end a turn with only text announcing what you are going to type" in prompt

        visual_rules = prompt[
            prompt.index("4. **Visual Navigation Only**") : prompt.index(
                "# 6. TERMINATION PROTOCOL"
            )
        ]
        assert re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", visual_rules) is None

        prompt_without_wait = runner._render_system_prompt(
            [t for t in tools if t.name != "wait_for_delay"]
        )
        assert "`wait_for_delay`" not in prompt_without_wait
        assert (
            "If a search screen or input field is visible without the on-screen virtual keyboard, "
            "do NOT wait for the keyboard to appear" in prompt_without_wait
        )
        assert (
            'immediately tap directly inside the "Search" / text input field to focus it '
            "and bring up the keyboard" in prompt_without_wait
        )
        assert (
            "do NOT blindly tap where controls are expected—wait for the app interface "
            "to finish loading before tapping controls" in prompt_without_wait
        )

        for omitted in ("swipe", "click_sequence"):
            omitted_prompt = runner._render_system_prompt(
                [t for t in tools if t.name != omitted]
            )
            assert f"`{omitted}`" not in omitted_prompt


# --- Post-action screenshot fallback (failed action / unknown tool) ----------------


def _screen(elements):
    return SimpleNamespace(
        base64=base64.b64encode(b"POST-IMG").decode("ascii"),
        elements=elements,
        width=1080,
        height=2400,
    )


def _failed_click(tc_id="tc1"):
    return ToolExecutionResult(
        tool_call_id=tc_id,
        tool_name="click",
        status="error",
        text_summary="Error during click: Invalid target format: 3",
    )


@pytest.mark.asyncio
async def test_fallback_observation_renders_the_indexed_ui_list(mock_context, tmp_path):
    """After an action that produced no observation, the fallback capture must
    hand the next tail the same indexed minimal list the success path builds
    (never the raw element dict repr) and refresh the state like it."""
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.controller = Mock()
    runner.controller.get_screen_data = AsyncMock(
        return_value=_screen(
            [
                {
                    "text": "Settings",
                    "content-desc": "",
                    "bounds": "[40,120][1040,270]",
                    "class": "android.widget.TextView",
                    "resource-id": "android:id/title",
                }
            ]
        )
    )
    state = Mock()
    state.latest_screenshot = "old.jpg"
    exec_result = _failed_click()

    with patch("artemis.mcp.observation.get_temp_dir", return_value=tmp_path):
        post = await runner._capture_post_screenshot(
            exec_result, "click", frozenset({"click"}), state
        )

    assert post == b"POST-IMG"
    assert isinstance(exec_result.ui_elements_text, str)
    assert exec_result.ui_elements_text == "[1] Text: 'Settings' | Bounds: [37,50][962,112]"
    assert "{'text'" not in exec_result.ui_elements_text
    # State refreshed exactly as the executor's success path does.
    assert state.indexed_elements[0]["index"] == 1
    assert state.indexed_elements[0]["text"] == "Settings"
    assert state.indexed_points == [state.indexed_elements[0]["center"]]
    assert state.latest_screenshot != "old.jpg"
    assert state.latest_screenshot.startswith(str(tmp_path))
    assert exec_result.screenshot_path == state.latest_screenshot


@pytest.mark.asyncio
async def test_fallback_observation_is_skipped_for_non_action_tools(mock_context):
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.controller = Mock()
    runner.controller.get_screen_data = AsyncMock(return_value=_screen([]))
    state = Mock()
    exec_result = ToolExecutionResult(
        tool_call_id="tc", tool_name="ask_explorer", status="success", text_summary="found"
    )

    post = await runner._capture_post_screenshot(
        exec_result, "ask_explorer", frozenset({"click"}), state
    )

    assert post is None
    assert exec_result.ui_elements_text is None
    runner.controller.get_screen_data.assert_not_awaited()


@pytest.mark.asyncio
async def test_fallback_observation_keeps_the_executors_ui_list(mock_context, tmp_path):
    """An action that reported a UI list but no screenshot keeps its own list."""
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.controller = Mock()
    runner.controller.get_screen_data = AsyncMock(
        return_value=_screen([{"text": "Other", "bounds": "[0,0][100,100]"}])
    )
    exec_result = ToolExecutionResult(
        tool_call_id="tc",
        tool_name="click",
        status="success",
        text_summary="click executed",
        ui_elements_text="[1] Text: 'Mine' | Bounds: [0,0][10,10]",
    )

    with patch("artemis.mcp.observation.get_temp_dir", return_value=tmp_path):
        post = await runner._capture_post_screenshot(
            exec_result, "click", frozenset({"click"}), None
        )

    assert post == b"POST-IMG"
    assert exec_result.ui_elements_text == "[1] Text: 'Mine' | Bounds: [0,0][10,10]"


@pytest.mark.asyncio
async def test_fallback_observation_failure_is_contained(mock_context):
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.controller = Mock()
    runner.controller.get_screen_data = AsyncMock(side_effect=RuntimeError("adb gone"))
    state = Mock()
    state.latest_screenshot = "old.jpg"
    exec_result = _failed_click()

    post = await runner._capture_post_screenshot(exec_result, "click", frozenset({"click"}), state)

    assert post is None
    assert exec_result.ui_elements_text is None
    assert state.latest_screenshot == "old.jpg"


def test_flash_runner_executor_follows_the_flash_explorer_tier(mock_context):
    """The executor is tagged as the Flash profile so ask_explorer follows flash_mode."""
    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch("artemis.agents.flash.runner.McpActionExecutor") as executor_cls,
    ):
        runner = FlashRunner(mock_context, goal="Test Open Settings")

    executor_cls.assert_called_once()
    assert executor_cls.call_args.kwargs["agent_name"] == "flash"
    assert runner.executor is executor_cls.return_value


def test_ask_explorer_declaration_is_tier_agnostic(mock_context):
    """Flash binds the shared ask_explorer contract: query + context_feedback, no tier."""
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="Test Open Settings")
        declaration = next(t for t in runner._get_tools() if t.name == "ask_explorer")

    assert declaration is ASK_EXPLORER_TOOL
    assert declaration.description == ASK_EXPLORER_DESCRIPTION
    assert set(declaration.parameters["properties"]) == {"query", "context_feedback"}
    assert declaration.parameters["required"] == ["query"]


def test_flash_runner_screenshot_pruning(mock_context):
    """Verify that earlier screenshot blocks are pruned, keeping only the latest."""
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="Test Pruning")

        messages = [
            HumanMessage(
                content=[
                    {"type": "text", "text": "Turn 1 goal"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,SCREENSHOT_1"},
                    },
                ]
            ),
            ToolMessage(
                tool_call_id="tc1",
                name="click",
                content=[
                    {"type": "text", "text": "Clicked button"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,SCREENSHOT_2"},
                    },
                ],
            ),
            ToolMessage(
                tool_call_id="tc2",
                name="swipe",
                content=[
                    {"type": "text", "text": "Swiped up"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,SCREENSHOT_3"},
                    },
                ],
            ),
        ]

        runner._prune_intermediate_screenshots(messages)

        # Check Turn 1: image should be removed
        assert len(messages[0].content) == 1
        assert messages[0].content[0]["type"] == "text"

        # Check Turn 2 (Tool 1): image should be removed
        assert len(messages[1].content) == 1
        assert messages[1].content[0]["type"] == "text"

        # Check Turn 3 (Tool 2 - Latest): image MUST be preserved
        assert len(messages[2].content) == 2
        assert messages[2].content[0]["type"] == "text"
        assert messages[2].content[1]["type"] == "image_url"
        assert messages[2].content[1]["image_url"]["url"] == "data:image/jpeg;base64,SCREENSHOT_3"


# --- Recorded action shape (coordinate space + ledger rendering) ---------------------


def _record(runner, name, args, metadata=None):
    from types import SimpleNamespace

    runner.ctx.data_engine = Mock()
    runner.ctx.data_engine.current_step_id = None
    runner.ctx.data_engine.record_step.return_value = "step-1"
    exec_result = SimpleNamespace(
        status="success",
        text_summary=f"{name} executed",
        metadata=metadata or {},
        ui_elements_text="ui",
    )
    step_id = runner._record_action_step(
        name, args, exec_result, "thought", {}, b"pre", ["xml"], b"post"
    )
    assert step_id == "step-1"
    return runner.ctx.data_engine.record_step.call_args.kwargs["action_taken"]


def test_record_action_step_stamps_the_normalized_coordinate_space(mock_context):
    """Flash stores the model's own 0–1000 target verbatim, marked as
    normalized, so the agent-friendly view never re-normalizes it."""
    from artemis.utils.coordinates import (
        COORDINATE_SPACE_KEY,
        COORDINATE_SPACE_NORMALIZED,
        normalize_any_structure,
    )

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    recorded = _record(runner, "click", {"target": [320, 399]})
    assert recorded["coordinates"] == [320, 399]
    assert recorded["normalized_coordinates"] == [320, 399]
    assert recorded[COORDINATE_SPACE_KEY] == COORDINATE_SPACE_NORMALIZED
    assert normalize_any_structure(recorded, 1080, 2400)["coordinates"] == [320, 399]


def test_flash_records_render_in_the_ledger_with_their_arguments(mock_context):
    """The band-③ phrase reads the tool arguments Flash keeps under ``args``:
    app launches name the package, key presses the key, inputs the text,
    direction swipes the direction — never ``'None'``."""
    from artemis.utils.task_tree import format_actions_clean

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")

    launch = _record(runner, "manage_app", {"action": "launch", "app_name": "com.android.settings"})
    assert format_actions_clean(launch) == "Launched app 'com.android.settings'"
    stop = _record(runner, "manage_app", {"action": "stop", "app_name": "com.android.settings"})
    assert format_actions_clean(stop) == "Stopped app 'com.android.settings'"
    direct = _record(runner, "launch_app", {"app_name": "com.android.settings"})
    assert format_actions_clean(direct) == "Launched app 'com.android.settings'"

    key = _record(runner, "press_key", {"key": "BACK"})
    assert format_actions_clean(key) == "Pressed key 'BACK'"

    typed = _record(runner, "input_text", {"target": [500, 600], "text": "hello"})
    assert format_actions_clean(typed) == "Inputted 'hello' into field at [500, 600]"

    # A directional swipe names the direction first; the recorded canonical
    # path is the parenthesised detail.
    swipe_dir = _record(runner, "swipe", {"direction": "up"})
    assert format_actions_clean(swipe_dir) == "Swiped up (from [600, 700] to [600, 300])"
    swipe_fa = _record(runner, "swipe", {"action": "down"})
    assert format_actions_clean(swipe_fa) == "Swiped down (from [600, 300] to [600, 700])"
    swipe_coords = _record(runner, "swipe", {"coordinates": [556, 289, 556, 124]})
    assert format_actions_clean(swipe_coords) == "Swiped from [556, 289] to [556, 124]"


def test_flash_records_the_executors_target_semantics(mock_context):
    """Flash targets are coordinates, so the model's own description (validated
    and shaped by the executor into ``metadata.target_semantics``) is the only
    target semantics on record: top level, the shape Pro records, rendered as the
    action's label. Nothing is inferred when the executor hands back nothing."""
    from artemis.utils.task_tree import format_actions_clean

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")

    click_args = {"target": [320, 399], "target_description": "play button"}
    click = _record(
        runner,
        "click",
        click_args,
        metadata={"target_semantics": {"target_description": "play button"}},
    )
    assert click["target_description"] == "play button"
    assert "target_text" not in click
    assert format_actions_clean(click) == "Tapped 'play button' (self-described) at [320, 399]"

    burst = _record(
        runner,
        "click_sequence",
        {"sequence": [[500, 280], [885, 362]], "target_descriptions": ["video body", "skip"]},
        metadata={"target_semantics": {"target_descriptions": ["video body", "skip"]}},
    )
    assert burst["target_descriptions"] == ["video body", "skip"]
    assert format_actions_clean(burst) == (
        "Tapped sequence of targets: 'video body' (self-described) at [500, 280],"
        " 'skip' (self-described) at [885, 362]"
    )

    bare = _record(runner, "click", {"target": [320, 399]}, metadata={"target_semantics": {}})
    assert "target_description" not in bare
    assert "target_text" not in bare


def test_flash_records_an_index_target_as_the_resolved_point_with_observed_semantics(
    mock_context,
):
    """An element index is not a coordinate: the record carries the normalized
    point the executor resolved it to, plus the element's observed fields in
    the shape Pro records (never a self-described label)."""
    from artemis.utils.task_tree import format_actions_clean

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")

    click = _record(
        runner,
        "click",
        {"target": 3},
        metadata={
            "target_coordinates": [500, 520],
            "target_semantics": {
                "target_text": "Wi-Fi",
                "target_bounds": [37, 480, 962, 560],
                "target_resource_id": "android:id/title",
                "target_class": "android.widget.TextView",
            },
        },
    )
    assert click["coordinates"] == [500, 520]
    assert click["normalized_coordinates"] == [500, 520]
    assert click["target_text"] == "Wi-Fi"
    assert click["target_bounds"] == [37, 480, 962, 560]
    assert "target_description" not in click
    assert click["args"] == {"target": 3}  # the tool call itself, verbatim
    assert format_actions_clean(click) == "Tapped 'Wi-Fi' at [500, 520]"

    typed = _record(
        runner,
        "input_text",
        {"target": 2, "text": "hello"},
        metadata={"target_coordinates": [500, 300], "target_semantics": {"target_text": "Search"}},
    )
    assert typed["coordinates"] == [500, 300]
    assert format_actions_clean(typed) == "Inputted 'hello' into 'Search' at [500, 300]"


@pytest.mark.asyncio
async def test_visual_lens_receives_the_recorded_action_shape(mock_context):
    """The lens gets the recorded action minus its verb (what the Pro
    summarizer hands it), so ``manage_app``'s own ``action`` argument can no
    longer overwrite the action name in the rendered phrase."""
    from artemis.agents.flash.runner import _TurnRecord
    from artemis.agents.flash.summarizer import VisualStepSummarizer

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.summarizer = Mock()
    runner.executor.execute = AsyncMock(
        return_value=ToolExecutionResult(
            tool_call_id="tc",
            tool_name="manage_app",
            status="success",
            text_summary="Launched app 'Settings' (com.android.settings); foreground confirmed.",
            screenshot_bytes=b"post",
            metadata={"target_semantics": {}, "target_coordinates": None},
        )
    )
    args = {"action": "launch", "app_name": "Settings"}

    await runner._execute_and_record_action(
        "manage_app", args, "tc", Mock(), [], "thought", {}, b"pre", "xml", 0, _TurnRecord()
    )

    runner.summarizer.dispatch.assert_called_once()
    kwargs = runner.summarizer.dispatch.call_args.kwargs
    assert kwargs["action_name"] == "manage_app"
    assert "action" not in kwargs["action_args"]
    assert kwargs["action_args"]["args"] == args
    assert VisualStepSummarizer._action_phrase("manage_app", kwargs["action_args"]) == (
        "Launched app 'Settings'"
    )


# --- Native thinking (thought summaries) reach the step record ----------------------


def _thinking_response(content):
    from types import SimpleNamespace

    return SimpleNamespace(content=content, tool_calls=[])


def test_extract_response_thinking_reads_only_thinking_blocks(mock_context):
    """``include_thoughts`` replies carry ``thinking`` blocks next to ``text``
    blocks; only the former are native thinking, and plain-string replies
    carry none."""
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")

    blocks = [
        {"type": "thinking", "thinking": "**Verifying**\n\nMaps is open."},
        {"type": "text", "text": "Tapping the search bar."},
        {"type": "thinking", "thinking": "  "},
    ]
    assert runner._extract_response_thinking(_thinking_response(blocks)) == (
        "**Verifying**\n\nMaps is open."
    )
    assert runner._extract_response_text(_thinking_response(blocks)) == "Tapping the search bar."
    assert runner._extract_response_thinking(_thinking_response("plain reply")) == ""
    assert (
        runner._extract_response_thinking(_thinking_response([{"type": "text", "text": "t"}])) == ""
    )


def test_record_action_step_persists_native_thinking(mock_context):
    from types import SimpleNamespace

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.ctx.data_engine = Mock()
    runner.ctx.data_engine.current_step_id = None
    runner.ctx.data_engine.record_step.return_value = "step-1"
    exec_result = SimpleNamespace(
        status="success", text_summary="click executed", metadata={}, ui_elements_text="ui"
    )

    runner._record_action_step(
        "click",
        {"target": [1, 2]},
        exec_result,
        "thought",
        {},
        b"pre",
        ["xml"],
        b"post",
        native_text="native summary",
    )
    kwargs = runner.ctx.data_engine.record_step.call_args.kwargs
    assert kwargs["operator_raw_thinking"] == "thought"
    assert kwargs["operator_native_thinking"] == "native summary"

    runner._record_action_step(
        "click", {"target": [1, 2]}, exec_result, "thought", {}, b"pre", ["xml"], b"post"
    )
    assert runner.ctx.data_engine.record_step.call_args.kwargs["operator_native_thinking"] is None


@pytest.mark.asyncio
async def test_final_report_persists_native_thinking(mock_context):
    with patch("artemis.controllers.unified_controller.get_driver"):
        runner = FlashRunner(mock_context, goal="g")
    runner.ctx.data_engine = Mock()
    runner.ctx.data_engine.current_step_id = None
    runner.summarizer = None
    messages = []

    report = await runner._finalize_task_report(
        "report_task_status",
        {"status": "completed"},
        "tc",
        "final text",
        {},
        b"pre",
        ["xml"],
        messages,
        native_text="native summary",
    )
    assert report == {"status": "completed"}
    kwargs = runner.ctx.data_engine.record_step.call_args.kwargs
    assert kwargs["operator_raw_thinking"] == "final text"
    assert kwargs["operator_native_thinking"] == "native summary"
    assert isinstance(messages[-1], ToolMessage)


@pytest.mark.asyncio
async def test_flash_runner_nudges_pure_visual_text_only_typing_intent_and_continues(
    mock_context, monkeypatch
):
    """Text-only virtual keyboard narration in pure visual mode must nudge and continue to tap keys."""
    from langchain_core.messages import AIMessage
    from artemis.agents.flash.runner import _PURE_VISUAL_NO_TOOL_CALL_NOTICE
    from artemis.config.settings import settings
    from artemis.graph.state import State

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.delenv("RFNIT_PURE_VISUAL_INPUT", raising=False)
    monkeypatch.delenv("DISABLE_ADB_LAUNCH_APP", raising=False)
    monkeypatch.delenv("DISABLE_ADB_KEY_EVENTS", raising=False)
    monkeypatch.setenv("VISION_ONLY_MODE", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)
    monkeypatch.setattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    monkeypatch.setattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", True)

    seen_tail_texts: list[list[str]] = []
    responses = iter(
        [
            AIMessage(
                content=(
                    "The search field is active with the cursor ready. Now I'll type 'youtube' "
                    "using the virtual keyboard. Let me type each letter in sequence."
                ),
                tool_calls=[],
            ),
            AIMessage(
                content="Tapping key 'y'.",
                tool_calls=[
                    {
                        "name": "click",
                        "args": {"target": [550, 680], "target_description": "key y"},
                        "id": "tc_y",
                    }
                ],
            ),
            AIMessage(
                content="Finished.",
                tool_calls=[
                    {
                        "name": "report_task_status",
                        "args": {"status": "completed", "explanation": "Typed query"},
                        "id": "tc_done",
                    }
                ],
            ),
        ]
    )

    async def _fake_invoke(llm, current_tools, messages):
        seen_tail_texts.append(
            [b.get("text", "") for b in messages[-1].content if b.get("type") == "text"]
        )
        return next(responses)

    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.capture_screenshot_and_parse_ui",
            AsyncMock(return_value=("shot.jpg", b"IMG", "")),
        ),
    ):
        runner = FlashRunner(mock_context, goal="Search youtube on virtual keyboard", max_turns=0)
        runner._init_llm = Mock(return_value=Mock())
        runner._invoke_model = AsyncMock(side_effect=_fake_invoke)
        runner.executor.execute = AsyncMock(
            return_value=ToolExecutionResult(
                tool_call_id="tc_y",
                tool_name="click",
                status="success",
                text_summary="Tapped at [550, 680] (normalized).",
            )
        )
        runner._capture_post_screenshot = AsyncMock(return_value=b"POST_IMG")
        result = await runner.run(State(initial_goal="Search youtube on virtual keyboard"))

    assert result == {"status": "completed", "explanation": "Typed query"}
    assert runner._invoke_model.await_count == 3
    assert _PURE_VISUAL_NO_TOOL_CALL_NOTICE in seen_tail_texts[1]
    runner.executor.execute.assert_awaited_once()
    assert runner.executor.execute.call_args.args[0] == "click"
    assert runner.executor.execute.call_args.args[1]["target"] == [550, 680]


@pytest.mark.asyncio
async def test_flash_runner_recovers_from_mid_stream_llm_timeout_and_executes_key_tap(
    mock_context, monkeypatch
):
    """A single mid-stream LLM TimeoutError retries with a recovery notice instead of aborting."""
    from langchain_core.messages import AIMessage
    from artemis.agents.flash.runner import _LLM_TIMEOUT_RETRY_NOTICE
    from artemis.config.settings import settings
    from artemis.graph.state import State

    monkeypatch.setenv("USE_PHYSICAL_CAMERA", "true")
    monkeypatch.setattr(settings, "USE_PHYSICAL_CAMERA", True)

    seen_tail_texts: list[list[str]] = []
    attempt = 0

    async def _recover_after_timeout(llm, current_tools, messages):
        nonlocal attempt
        attempt += 1
        seen_tail_texts.append(
            [b.get("text", "") for b in messages[-1].content if b.get("type") == "text"]
        )
        if attempt == 1:
            raise TimeoutError("LLM call timed out after 180 seconds.")
        if attempt == 2:
            return AIMessage(
                content="Tapping key 'y'.",
                tool_calls=[
                    {
                        "name": "click",
                        "args": {"target": [550, 680], "target_description": "key y"},
                        "id": "tc_y",
                    }
                ],
            )
        return AIMessage(
            content="Done.",
            tool_calls=[
                {
                    "name": "report_task_status",
                    "args": {"status": "completed", "explanation": "done"},
                    "id": "tc_done",
                }
            ],
        )

    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.capture_screenshot_and_parse_ui",
            AsyncMock(return_value=("shot.jpg", b"IMG", "")),
        ),
    ):
        runner = FlashRunner(mock_context, goal="Type y", max_turns=0)
        runner._init_llm = Mock(return_value=Mock())
        runner._invoke_model = AsyncMock(side_effect=_recover_after_timeout)
        runner.executor.execute = AsyncMock(
            return_value=ToolExecutionResult(
                tool_call_id="tc_y",
                tool_name="click",
                status="success",
                text_summary="Tapped at [550, 680] (normalized).",
            )
        )
        runner._capture_post_screenshot = AsyncMock(return_value=b"POST_IMG")
        result = await runner.run(State(initial_goal="Type y"))

    assert result == {"status": "completed", "explanation": "done"}
    assert attempt == 3
    assert _LLM_TIMEOUT_RETRY_NOTICE in seen_tail_texts[1]
    runner.executor.execute.assert_awaited_once()

    # Three consecutive TimeoutErrors exceed retry budget and propagate cleanly.
    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.capture_screenshot_and_parse_ui",
            AsyncMock(return_value=("shot.jpg", b"IMG", "")),
        ),
    ):
        failing_runner = FlashRunner(mock_context, goal="Type y", max_turns=0)
        failing_runner._init_llm = Mock(return_value=Mock())
        failing_runner._invoke_model = AsyncMock(side_effect=TimeoutError("stalled"))
        with pytest.raises(TimeoutError, match="stalled"):
            await failing_runner.run(State(initial_goal="Type y"))
        assert failing_runner._invoke_model.await_count == 3


def test_flash_runner_disables_contending_local_ollama_summarizer_and_extends_timeout(
    mock_context, monkeypatch
):
    """Background summarizer is paused when sharing local ollama/vllm unless explicitly overridden."""
    monkeypatch.delenv("ARTEMIS_STEP_SUMMARIZER", raising=False)
    monkeypatch.delenv("STEP_SUMMARIZER", raising=False)
    monkeypatch.delenv("ARTEMIS_FLASH_LLM_TIMEOUT", raising=False)
    mock_context.llm_config.default = SimpleNamespace(provider="ollama")

    with patch("artemis.controllers.unified_controller.get_driver"):
        runner_local = FlashRunner(mock_context, goal="g")
        assert runner_local.summarizer is None

        monkeypatch.setenv("ARTEMIS_STEP_SUMMARIZER", "true")
        runner_override = FlashRunner(mock_context, goal="g")
        assert runner_override.summarizer is not None

    ollama_llm = SimpleNamespace(endpoint=SimpleNamespace(provider="ollama"))
    vllm_llm = SimpleNamespace(endpoint=SimpleNamespace(provider="vllm"))
    google_llm = SimpleNamespace(endpoint=SimpleNamespace(provider="google"))
    assert FlashRunner._resolve_hard_timeout(ollama_llm) == 300.0
    assert FlashRunner._resolve_hard_timeout(vllm_llm) == 300.0
    assert FlashRunner._resolve_hard_timeout(google_llm) == 180.0


def test_flash_runner_init_llm_raises_for_non_google_provider_instead_of_gemini_fallback(
    mock_context,
):
    """Non-Google operator providers must raise instead of silently falling back to Gemini."""
    mock_context.llm_config.operator = SimpleNamespace(
        provider="ollama", model="qwen3.8-max:27b"
    )
    mock_context.llm_config.default = SimpleNamespace(
        provider="ollama", model="qwen3.8-max:27b"
    )

    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.get_llm",
            side_effect=RuntimeError("ollama unreachable"),
        ),
        patch("artemis.agents.flash.runner.get_google_llm") as mock_google_llm,
    ):
        runner = FlashRunner(mock_context, goal="g")
        with pytest.raises(RuntimeError, match="ollama unreachable"):
            runner._init_llm()

    mock_google_llm.assert_not_called()

    # Google (or unset Mock) provider keeps the legacy Gemini fallback behavior.
    mock_context.llm_config.operator = SimpleNamespace(
        provider="google", model="gemini-3.5-flash"
    )
    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.get_llm",
            side_effect=RuntimeError("google config error"),
        ),
        patch("artemis.agents.flash.runner.get_google_llm", return_value=Mock()) as mock_google_llm,
    ):
        google_runner = FlashRunner(mock_context, goal="g")
        wrapper = google_runner._init_llm()

    mock_google_llm.assert_called_once_with(model_name="gemini-2.5-flash")
    assert wrapper.base_model is mock_google_llm.return_value

    unset_ctx = Mock()
    unset_ctx.llm_config = Mock()
    with (
        patch("artemis.controllers.unified_controller.get_driver"),
        patch(
            "artemis.agents.flash.runner.get_llm",
            side_effect=RuntimeError("unset config error"),
        ),
        patch("artemis.agents.flash.runner.get_google_llm", return_value=Mock()) as mock_unset_llm,
    ):
        unset_runner = FlashRunner(unset_ctx, goal="g")
        unset_wrapper = unset_runner._init_llm()

    mock_unset_llm.assert_called_once_with(model_name="gemini-2.5-flash")
    assert unset_wrapper.base_model is mock_unset_llm.return_value

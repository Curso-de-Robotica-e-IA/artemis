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

"""Prompt assembly tests: full-set output is byte-stable, absent tools leave no trace."""

from pathlib import Path
import re

from jinja2 import Template
import pytest

from artemis.agents.operator.prompts import load_operator_prompts
from artemis.agents.operator.prompts import (
    OPERATOR_PROMPT_TOOLSET,
    apply_operator_prompt_contract,
)
from artemis.agents.prompt_assembly import gate_segment, render_tool_enum

REPO_ROOT = Path(__file__).resolve().parents[3]

OPERATOR_DEVICE_TOOLS = (
    "click",
    "input_text",
    "swipe",
    "press_key",
    "manage_app",
    "wait_for_delay",
    "long_press",
)


def _tool_refs(text: str, tool: str) -> list[str]:
    """Finds real tool references (backticked or call form), ignoring prose."""
    return re.findall(rf"(`{tool}`|\b{tool}\()", text)


# --- render_tool_enum ----------------------------------------------------------------


def test_enum_plain_list():
    out = render_tool_enum(("a", "b", "c"), {"a", "b", "c"})
    assert out == "`a`, `b`, `c`"


def test_enum_oxford_or_and():
    tools = ("a", "b", "c")
    assert render_tool_enum(tools, set(tools), final_sep="or") == "`a`, `b`, or `c`"
    assert render_tool_enum(tools, set(tools), final_sep="and") == "`a`, `b`, and `c`"


def test_enum_two_items_no_oxford_comma():
    assert render_tool_enum(("a", "b"), {"a", "b"}, final_sep="or") == "`a` or `b`"


def test_enum_single_and_empty():
    assert render_tool_enum(("a", "b"), {"a"}) == "`a`"
    assert render_tool_enum(("a", "b"), set()) == ""


def test_gate_segment():
    assert gate_segment("teach", {"swipe"}, "swipe") == "teach"
    assert gate_segment("teach", set(), "swipe") == ""
    assert gate_segment("teach", {"a"}, "a", "b") == ""


# --- Operator prompt assembly --------------------------------------------------------


def test_full_toolset_is_the_default():
    """``available_tools=None`` must equal the explicit full set, byte for byte."""
    for template in load_operator_prompts().values():
        assert apply_operator_prompt_contract(template) == apply_operator_prompt_contract(
            template, available_tools=OPERATOR_PROMPT_TOOLSET
        )


@pytest.mark.parametrize(
    "tool",
    OPERATOR_DEVICE_TOOLS
    + ("video_analyzer", "search_history", "replay_steps", "get_step_screenshot"),
)
def test_removed_tool_leaves_no_reference(tool):
    """The executable definition of 'an absent tool costs the model nothing'."""
    for name, template in load_operator_prompts().items():
        out = apply_operator_prompt_contract(
            template, available_tools=OPERATOR_PROMPT_TOOLSET - {tool}
        )
        assert not _tool_refs(out, tool), f"'{tool}' still referenced in {name}"


def test_removed_swipe_takes_its_teaching_along():
    """Gating removes the drag/slider teaching, not just the backticked name."""
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(
        template, available_tools=OPERATOR_PROMPT_TOOLSET - {"swipe"}
    )
    assert "swipe/drag" not in out
    assert "sliders/SeekBars" not in out
    # The generic gesture-scope sentences survive.
    assert "Action Scope & Interaction Precision" in out


def test_removed_wait_for_delay_keeps_interval_line_coherent():
    """Only the wait_for_delay parenthetical goes; the SOP pacing step stays."""
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(
        template, available_tools=OPERATOR_PROMPT_TOOLSET - {"wait_for_delay"}
    )
    assert (
        "Adhere strictly to the exact duration declared in `<Interval>`, then execute"
        " a refresh action" in out
    )
    assert "Loading & Transitions" not in out


def test_reduced_enums_stay_well_formed():
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(
        template,
        available_tools=OPERATOR_PROMPT_TOOLSET - {"manage_app", "wait_for_delay"},
    )
    assert (
        "Physical device actions (`click`, `input_text`, `swipe`, `press_key`, `long_press`)" in out
    )
    assert (
        "Turn-Ending Action (`click`, `swipe`, `input_text`, `long_press`, or `press_key`)" in out
    )


def test_full_set_enum_slots_render_verbatim():
    """With every tool present the historical enumeration wording is reproduced."""
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(template)
    assert (
        "Physical device actions (`click`, `input_text`, `swipe`, `press_key`,"
        " `manage_app`, `wait_for_delay`, `long_press`)" in out
    )
    assert (
        "Turn-Ending Action (`click`, `swipe`, `input_text`, `long_press`,"
        " `press_key`, `manage_app`, or `wait_for_delay`)" in out
    )
    assert "Helper/Subagent tools (`ask_explorer`, `ask_diagnoser`, `video_analyzer`)" in out
    assert "ADB/task tools (`run_adb_command`, `manage_task`)" in out
    assert (
        "(`read_note`, `list_notes`, `search_history`, `replay_steps`, `get_step_screenshot`)"
        in out
    )
    # save_note is a write-through tool, never a result-dependent one; the on-demand
    # analyze_task_output is not advertised.
    assert "`save_note`, and" not in out
    assert "analyze_task_output" not in out


# --- Flash prompt assembly -----------------------------------------------------------


def _render_flash(available_tools: frozenset[str]) -> str:
    template_text = (REPO_ROOT / "artemis/agents/flash/flash_runner.md").read_text(encoding="utf-8")
    return Template(template_text).render(goal="test goal", available_tools=available_tools)


FLASH_FULL = frozenset(
    {"manage_app", "input_text", "wait_for_delay", "click_sequence", "click", "swipe"}
)


def test_flash_full_set_keeps_both_segments():
    out = _render_flash(FLASH_FULL)
    assert "**App Launching**" in out
    assert "**Timed Waiting & Transitions**" in out
    assert "**On-Screen Virtual Keyboard Typing**" not in out
    assert "{%" not in out


def test_flash_without_manage_app_drops_app_launching():
    out = _render_flash(FLASH_FULL - {"manage_app"})
    assert "**App Launching**" not in out
    assert not _tool_refs(out, "manage_app")
    # Replaces direct launch with the priority-ordered visual navigation rules while preserving input_text search.
    assert "**Visual Navigation Only**" in out
    assert "**Priority 1 — Home Screen**" in out
    assert "**Priority 2 — App Drawer**" in out
    assert "**Priority 3 — Launcher Search**" in out
    assert "`input_text`" in out
    assert "**On-Screen Virtual Keyboard Typing**" not in out
    # The neighbouring numbered rule survives.
    assert "**Do not determine element coordinates based on guesswork.**" in out


def _assert_device_agnostic_gboard_rules(out: str) -> None:
    assert "**Virtual Gboard Layout & State Rules**" in out
    assert "Locate the visual center of each key directly from the current screenshot" in out
    assert "normalized `0–1000` coordinate space" in out
    assert "Top letter row: `q w e r t y u i o p` (from left to right)." in out
    assert "Middle letter row: `a s d f g h j k l` (from left to right)." in out
    assert (
        "Bottom letter row: `Shift (↑)` on the far left, `z x c v b n m` in the center, "
        "and `Backspace (⌫)` on the far right." in out
    )
    assert (
        "Bottom utility bar (always below the `z–m` row and above the Android navigation bar): "
        "`?123` / `ABC` on the left, the wide `Space` bar in the center "
        "(never tap the `z–m` letter row above it), and `Search/Enter` on the right." in out
    )
    assert (
        "Gboard automatically reverts to lowercase after typing 1 uppercase letter: "
        "tap `Shift (↑)` ONCE, tap the desired uppercase letter on the next turn, "
        "and never tap `Shift` again to disable uppercase." in out
    )
    symbol_rule = (
        "If the keyboard accidentally enters symbol mode (`?123` / `@ # $`), "
        "tap the `ABC` key at the bottom-left of the utility bar "
        "before continuing to type letters."
    )
    assert symbol_rule in out
    start = out.index("**Virtual Gboard Layout & State Rules**")
    end = out.index(symbol_rule) + len(symbol_rule)
    gboard_section = out[start:end]
    assert re.search(r"\b[xy]\s*[≈=~:]\s*\d+", gboard_section) is None
    assert re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", gboard_section) is None


def test_flash_without_input_text_teaches_physical_virtual_keyboard():
    out = _render_flash(FLASH_FULL - {"input_text"})
    assert not _tool_refs(out, "input_text")
    assert "**App Launching**" in out
    assert "**On-Screen Virtual Keyboard Typing**" in out
    assert "**Open Virtual Keyboard**" in out
    assert "**Key-by-Key Physical Typing**" in out
    assert "never batch multiple keys or buttons in `click_sequence`" in out
    _assert_device_agnostic_gboard_rules(out)


def test_operator_without_input_text_teaches_physical_virtual_keyboard():
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(
        template,
        available_tools=OPERATOR_PROMPT_TOOLSET - {"input_text", "manage_app"},
    )
    assert not _tool_refs(out, "input_text")
    assert not _tool_refs(out, "manage_app")
    assert "**Visual Navigation Only**" in out
    assert "**On-Screen Virtual Keyboard Typing**" in out
    assert "**Open Virtual Keyboard**" in out
    assert "**Key-by-Key Physical Typing**" in out
    _assert_device_agnostic_gboard_rules(out)


def test_flash_without_wait_for_delay_drops_timed_waiting():
    out = _render_flash(FLASH_FULL - {"wait_for_delay"})
    assert "**Timed Waiting & Transitions**" not in out
    assert not _tool_refs(out, "wait_for_delay")
    assert "**State Drift & Progression Tolerance**" in out


def test_flash_without_manage_app_and_input_text_teaches_visual_keyboard_typing():
    out = _render_flash(frozenset({"click", "click_sequence", "swipe", "press_key"}))
    assert "**Visual Navigation Only**" in out
    assert "**On-Screen Virtual Keyboard Typing**" in out
    assert not _tool_refs(out, "manage_app")
    assert not _tool_refs(out, "input_text")


def test_flash_standard_adb_mode_unchanged_and_omits_pure_visual_rules():
    out = _render_flash(
        frozenset(
            {
                "click",
                "click_sequence",
                "long_press",
                "swipe",
                "press_key",
                "input_text",
                "manage_app",
                "wait_for_delay",
            }
        )
    )
    assert "**App Launching**" in out
    assert (
        "When coordinate grid lines are visible on the screenshot, use them to read the "
        "exact geometric center of the target button and avoid edges or gaps near adjacent keys."
        in out
    )
    assert (
        '4. **App Launching**: To start or reset an application, always use '
        '`manage_app(action="launch", app_name="...")` or `action="stop"`. '
        "Do not manually swipe across home screens." in out
    )
    assert "**Visual Navigation Only**" not in out
    assert "**On-Screen Virtual Keyboard Typing**" not in out
    assert "**Virtual Gboard Layout & State Rules**" not in out
    assert "**On-Screen Navigation Bar & Keyboard Action Keys Only**" not in out
    assert "**Splash / Loading Screen Wait**" not in out
    assert "tap at most one key or calculator button per turn" not in out
    assert "{%" not in out


def test_flash_pure_visual_mode_enforces_priority_recovery_and_single_key_typing():
    out = _render_flash(
        frozenset(
            {
                "click",
                "click_sequence",
                "long_press",
                "swipe",
                "press_key",
                "wait_for_delay",
            }
        )
    )
    p1 = out.index("**Priority 1 — Home Screen**")
    p2 = out.index("**Priority 2 — App Drawer**")
    p3 = out.index("**Priority 3 — Launcher Search**")
    p4 = out.index("**Wrong-App / Unintended Dialog Recovery**")
    p5 = out.index("**Splash / Loading Screen Wait**")
    assert p1 < p2 < p3 < p4 < p5

    assert (
        "When coordinate grid lines are visible on the screenshot, use them to read the "
        "exact geometric center of the target button and avoid edges or gaps near adjacent keys."
        in out
    )
    assert "quick single tap on the center of the icon" in out
    assert "never use `long_press` to launch an app" in out
    assert "wherever the device launcher places it" in out
    assert (
        "tap near the center of that search control—avoiding outer edges "
        "near neighboring app icons" in out
    )
    assert "do NOT tap `OK` or `Allow`" in out
    assert "immediately press `HOME` or `BACK` using `press_key`" in out
    assert (
        "do NOT blindly tap where controls are expected—call `wait_for_delay` "
        "for the app interface to finish loading before tapping controls" in out
    )
    assert (
        "tap at most one key or calculator button per turn—never batch multiple "
        "keys or buttons in `click_sequence`" in out
    )
    assert "2-3 unmistakably clear keys" not in out

    visual_rules = out[
        out.index("4. **Visual Navigation Only**") : out.index("# 6. TERMINATION PROTOCOL")
    ]
    assert re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", visual_rules) is None
    assert not _tool_refs(out, "manage_app")
    assert not _tool_refs(out, "input_text")


@pytest.mark.parametrize(
    "omitted_tool",
    ("swipe", "press_key", "click_sequence", "wait_for_delay"),
)
def test_flash_pure_visual_omitted_tool_leaves_no_reference(omitted_tool):
    base = frozenset(
        {
            "click",
            "click_sequence",
            "long_press",
            "swipe",
            "press_key",
            "wait_for_delay",
        }
    )
    out = _render_flash(base - {omitted_tool})
    assert f"`{omitted_tool}`" not in out
    assert not _tool_refs(out, omitted_tool)
    assert "{%" not in out
    assert "**Visual Navigation Only**" in out
    assert "**On-Screen Virtual Keyboard Typing**" in out

    expected_fallbacks = {
        "swipe": "scroll upward from the Home screen",
        "press_key": "tap the visible on-screen Home (`○`) or Back (`<`) navigation bar icon",
        "click_sequence": "never batch multiple keys or buttons in a single turn",
        "wait_for_delay": "do NOT wait for the keyboard to appear",
    }
    assert expected_fallbacks[omitted_tool] in out
    if omitted_tool == "press_key":
        assert "**On-Screen Navigation Bar & Keyboard Action Keys Only**" in out
    if omitted_tool == "wait_for_delay":
        assert (
            "do NOT blindly tap where controls are expected—wait for the app "
            "interface to finish loading before tapping controls" in out
        )


def test_operator_prompt_pure_visual_mode_teaches_keyboard_typing_without_leaking_removed_tools():
    template = load_operator_prompts()["main_template"]
    out = apply_operator_prompt_contract(
        template,
        available_tools=OPERATOR_PROMPT_TOOLSET - {"manage_app", "input_text"},
    )
    assert "**Visual Navigation Only**" in out
    assert "**On-Screen Virtual Keyboard Typing**" in out
    assert not _tool_refs(out, "manage_app")
    assert not _tool_refs(out, "input_text")

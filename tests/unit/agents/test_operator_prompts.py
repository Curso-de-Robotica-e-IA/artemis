# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import io
from unittest.mock import MagicMock

from PIL import Image
import pytest

from artemis.agents.operator.prompts import (
    ObservationPromptComponent,
    PromptBuilder,
    apply_operator_prompt_contract,
    load_operator_prompts,
)
from artemis.config import settings
from artemis.context import ArtemisContext
from artemis.graph.state import State


def test_operator_prompt_contract_matches_note_runtime_semantics():
    prompt = apply_operator_prompt_contract(load_operator_prompts()["main_template"])

    assert "**Write-Through Memory Tools** (`save_note`, `update_note`, `append_note`)" in prompt
    assert "May run alongside the turn's Turn-Ending Action (or Fast-Action Burst)" in prompt
    # The two execution tiers and the incident workflow are advertised.
    assert "**Vetted Single Action (default)**" in prompt
    # The burst ceiling is a context variable filled in by the later template render.
    assert (
        "**Fast-Action Burst (time-critical only)**: two to {{ max_burst_actions }}"
        " Turn-Ending Actions" in prompt
    )
    assert "--- Execution Incident (OPEN) ---" in prompt
    assert "Failure Analyzer" not in prompt
    assert (
        "(`read_note`, `list_notes`, `search_history`, `replay_steps`, `get_step_screenshot`)"
        in prompt
    )
    assert "recall_history" not in prompt
    assert "`save_note`, and `search_history`" not in prompt
    assert "Do NOT submit a Turn-Ending Action at the same time" not in prompt
    assert "memory note tools (`read_note`, `list_notes`, `save_note`, `update_note`" not in prompt


def test_operator_prompt_is_single_template_without_checker_dialogue():
    """The prompt is never switched by verification results: main_template is
    the only template, and no checker-dialogue machinery is advertised."""
    prompts = load_operator_prompts()
    assert set(prompts) == {"main_template"}
    prompt = apply_operator_prompt_contract(prompts["main_template"])
    assert "reply_to_checker" not in prompt
    assert "Checker" not in prompt


def test_operator_prompt_omits_environment_trust_and_explorer_directives():
    for template in load_operator_prompts().values():
        prompt = apply_operator_prompt_contract(template)
        assert "Untrusted Screen Content & Instruction Priority" not in prompt
        assert "Visual Explorer Rule" not in prompt


def test_operator_prompt_keeps_large_list_traversal_single_pass_until_boundary():
    for template in load_operator_prompts().values():
        prompt = apply_operator_prompt_contract(template)

        assert "do not advance to another milestone or mark it complete" in prompt
        assert "A single scroll that reveals no new content is not sufficient evidence" in prompt
        assert "one additional successful swipe in the same direction" in prompt
        assert "never reverse direction merely to prove completion" in prompt
        assert "even if older execution history has been pruned" in prompt
        assert "Terminate exploration when a definitive boundary is reached" not in prompt


def test_contract_strips_legacy_tool_literals():
    expected = apply_operator_prompt_contract(load_operator_prompts()["main_template"])

    assert "wait_for_delay(seconds=" not in expected
    assert 'press_key(key="home"' not in expected


def test_operator_prompt_includes_coordinate_grid_alignment_rule():
    raw_template = load_operator_prompts()["main_template"]
    default_prompt = apply_operator_prompt_contract(raw_template)
    pure_visual_prompt = apply_operator_prompt_contract(
        raw_template,
        available_tools=frozenset({"click", "swipe", "long_press", "press_key", "wait_for_delay"}),
    )

    for prompt in (default_prompt, pure_visual_prompt):
        assert "0–1000 coordinate grid (100 major / 50 minor lines)" in prompt
        assert "exact geometric center of buttons" in prompt


@pytest.mark.asyncio
async def test_observation_prompt_component_draws_coordinate_grid_when_enabled(monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (400, 800), color=(30, 30, 30)).save(buf, format="JPEG")
    raw_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    raw_b64_snapshot = str(raw_b64)

    component = ObservationPromptComponent()
    state = State.initial("Tap calculator 5")
    ctx = MagicMock(spec=ArtemisContext)

    async def _render_center_pixel() -> tuple[int, int, int]:
        builder = PromptBuilder()
        await component(builder, state, ctx, latest_screenshot_b64=raw_b64, minimal_list="")
        img_block = next(
            part
            for part in builder.human_parts
            if isinstance(part, dict) and part.get("type") == "image_url"
        )
        encoded = img_block["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as rendered:
            px = rendered.getpixel((200, 400))
            assert isinstance(px, tuple)
            return px[0], px[1], px[2]

    monkeypatch.delenv("VISION_ONLY_MODE", raising=False)
    monkeypatch.delenv("VISION_COORD_GRID", raising=False)
    monkeypatch.setattr(settings, "VISION_ONLY_MODE", False)
    monkeypatch.setattr(settings, "VISION_COORD_GRID", None)
    px_normal = await _render_center_pixel()
    assert max(abs(c - 30) for c in px_normal) <= 5

    monkeypatch.setenv("VISION_ONLY_MODE", "true")
    px_vision = await _render_center_pixel()
    assert px_vision[2] > 80

    monkeypatch.setenv("VISION_COORD_GRID", "false")
    px_disabled = await _render_center_pixel()
    assert max(abs(c - 30) for c in px_disabled) <= 5

    assert raw_b64 == raw_b64_snapshot

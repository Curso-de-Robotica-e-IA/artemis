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

"""ADB-backed actuator: the reference implementation of the actuator contract.

Outcome messages describe the dispatched command, such as
"Tapped at [x, y] (normalized)." The agent verifies the effect from subsequent
observations.

Error convention: device-level refusals the controller *reports* (an ``error`` field,
a falsy success flag) come back as ``ActionResult(ok=False)`` with the historical
message. Unexpected exceptions are allowed to propagate -- the caller (executor or MCP
server layer) owns the ``"Error during X: {e}"`` wrapping, exactly as the original
executor's ``try/except`` did.
"""

import asyncio
import inspect
import re
import time
from typing import Any

from artemis.config.settings import (
    is_adb_launch_app_disabled,
    is_non_invasive_mode,
    is_pure_visual_input_mode,
)
from artemis.context import ArtemisContext
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.mcp.action_manifest import DEVICE_ACTIONS, ExtensionTool
from artemis.mcp.action_types import ActionCode, ActionResult
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

#: Non-launch/non-typing system-channel actions always disabled in non-invasive mode.
NON_INVASIVE_BASE_EXCLUDED_ACTIONS: frozenset[str] = frozenset(
    {
        "open_link",
        "wait_for_text",
        "focus_and_clear_text",
        "erase_one_char",
    }
)

#: System-channel device actions disabled in non-invasive / vision-only mode.
NON_INVASIVE_EXCLUDED_ACTIONS: frozenset[str] = NON_INVASIVE_BASE_EXCLUDED_ACTIONS | frozenset(
    {
        "manage_app",
        "input_text",
    }
)

__all__ = [
    "AdbActuator",
    "NON_INVASIVE_BASE_EXCLUDED_ACTIONS",
    "NON_INVASIVE_EXCLUDED_ACTIONS",
    "find_element_at_coords",
    "ensure_focus_at_coords",
]


def find_element_at_coords(elements: list[dict], x: int, y: int) -> dict | None:
    """Finds the smallest (leaf-most) focusable element containing pixel [x, y].

    Moved from ``artemis.mcp.adb_server`` so both the stdio server and in-process
    actuator share one implementation.
    """
    matching_element = None
    min_area = float("inf")

    for elem in elements:
        is_focusable = (
            elem.get("focusable") == "true"
            or elem.get("clickable") == "true"
            or "EditText" in str(elem.get("class", ""))
        )
        if not is_focusable:
            continue

        bounds_str = elem.get("bounds")
        if bounds_str and isinstance(bounds_str, str):
            match = re.match(r"\[(\-?\d+),(\-?\d+)\]\[(\-?\d+),(\-?\d+)\]", bounds_str)
            if match:
                x1, y1, x2, y2 = map(int, match.groups())
                if x1 <= x <= x2 and y1 <= y <= y2:
                    area = (x2 - x1) * (y2 - y1)
                    if area < min_area:
                        min_area = area
                        matching_element = elem

    return matching_element


async def ensure_focus_at_coords(controller, x: int, y: int) -> str | None:
    """Ensures the element at pixel [x, y] is focused, tapping only if needed.

    Returns an error string on failure, ``None`` on success. Moved from
    ``artemis.mcp.adb_server``.
    """
    try:
        elements = await controller.get_ui_elements()
        elem = find_element_at_coords(elements, x, y)
        if elem and elem.get("focused") == "true":
            logger.info(f"Element under [{x}, {y}] is already focused. Skipping tap.")
            return None
    except Exception as e:
        logger.warning(f"Failed to check focus status: {e}. Falling back to unconditional tap.")

    result = await controller.tap_at(x=x, y=y)
    if hasattr(result, "error") and result.error:
        return result.error

    # Wait for the UI to settle and keyboard to pop up after tapping
    await asyncio.sleep(0.3)
    return None


class AdbActuator:
    """Drives an Android device through ``UnifiedMobileController`` over ADB."""

    def __init__(
        self,
        ctx: ArtemisContext,
        controller: UnifiedMobileController | None = None,
        *,
        enforce_non_invasive: bool = True,
    ):
        self.ctx = ctx
        self.controller = controller or UnifiedMobileController(ctx)
        self._enforce_non_invasive = enforce_non_invasive

    # --- Contract --------------------------------------------------------------------

    def capabilities(self) -> frozenset[str]:
        if not self._enforce_non_invasive:
            return DEVICE_ACTIONS
        caps = set(DEVICE_ACTIONS)
        if is_non_invasive_mode():
            caps -= NON_INVASIVE_BASE_EXCLUDED_ACTIONS
            caps.discard("press_key")
        if is_adb_launch_app_disabled():
            caps.discard("manage_app")
        if is_pure_visual_input_mode():
            caps.discard("input_text")
        return frozenset(caps)

    def extensions(self) -> list[ExtensionTool]:
        return []

    # --- Coordinate helpers ----------------------------------------------------------

    def _dims(self) -> tuple[int, int]:
        width = getattr(self.ctx.device, "device_width", 1080) if self.ctx.device else 1080
        height = getattr(self.ctx.device, "device_height", 2400) if self.ctx.device else 2400
        return width or 1080, height or 2400

    def _to_px(self, nx: int, ny: int) -> tuple[int, int]:
        width, height = self._dims()
        x = int(max(0, min(width - 1, int(nx) * width / 1000)))
        y = int(max(0, min(height - 1, int(ny) * height / 1000)))
        return x, y

    # --- Required action -------------------------------------------------------------

    async def click_sequence(
        self, points: list[tuple[int, int]], delay_ms: int = 50
    ) -> ActionResult:
        outcomes = []
        for i, (nx, ny) in enumerate(points):
            x, y = self._to_px(nx, ny)
            result = await self.controller.tap_at(x, y)
            err = getattr(result, "error", None) if result else None
            if err:
                return ActionResult.failure(
                    "click_sequence",
                    f"Error executing click at step {i + 1}: {err}",
                    detail=str(err),
                )
            outcomes.append(f"[{nx}, {ny}]")
            if i < len(points) - 1:
                await asyncio.sleep(max(0, delay_ms) / 1000.0)

        return ActionResult.success(
            "click_sequence",
            f"Tapped in sequence at {'; '.join(outcomes)} (normalized).",
        )

    # --- Optional actions ------------------------------------------------------------

    async def click(self, nx: int, ny: int, times: int = 1, delay_ms: int = 100) -> ActionResult:
        x, y = self._to_px(nx, ny)
        result = await self.controller.tap_at(x, y, times=times, delay_ms=delay_ms)
        err = getattr(result, "error", None) if result else None
        if err is not None:
            return ActionResult.failure("click", f"Error executing click: {err}", detail=str(err))
        return ActionResult.success(
            "click",
            f"Tapped at [{nx}, {ny}] (normalized).",
            normalized_coordinates=[int(nx), int(ny)],
        )

    async def long_press(self, nx: int, ny: int, duration_ms: int = 1000) -> ActionResult:
        x, y = self._to_px(nx, ny)
        result = await self.controller.tap_at(
            x, y, long_press=True, long_press_duration=duration_ms
        )
        err = getattr(result, "error", None) if result else None
        if err is not None:
            return ActionResult.failure(
                "long_press", f"Error executing long press: {err}", detail=str(err)
            )
        return ActionResult.success(
            "long_press",
            f"Long-pressed at [{nx}, {ny}] (normalized) for {duration_ms}ms.",
            normalized_coordinates=[int(nx), int(ny)],
            duration_ms=duration_ms,
        )

    async def input_text(
        self,
        text: str,
        target: tuple[int, int] | None = None,
        clear_exist: bool = True,
    ) -> ActionResult:
        if self._enforce_non_invasive and is_pure_visual_input_mode():
            return ActionResult.failure(
                "input_text",
                "Direct text injection is disabled in non-invasive mode. Tap the input field "
                "to open the on-screen virtual keyboard and tap each key individually using "
                "click or click_sequence.",
                code=ActionCode.UNSUPPORTED,
            )
        coords = None
        if target:
            nx, ny = target
            x, y = self._to_px(nx, ny)
            coords = [int(nx), int(ny)]
            err = await ensure_focus_at_coords(self.controller, x, y)
            if err:
                return ActionResult.failure(
                    "input_text",
                    f"Error focusing element: {err}",
                    detail=str(err),
                    normalized_coordinates=coords,
                )
        if clear_exist:
            if hasattr(self.controller, "erase_text") and not await self.controller.erase_text():
                return ActionResult.failure(
                    "input_text",
                    "Failed to clear existing text",
                    normalized_coordinates=coords,
                )
        elif hasattr(self.controller, "press_key"):
            # KEYCODE_MOVE_END: move cursor to the end for reliable append.
            await self.controller.press_key("123")
        if hasattr(self.controller, "type_text") and not await self.controller.type_text(
            text, clear_existing=False
        ):
            return ActionResult.failure(
                "input_text",
                f"Failed typing '{text}'.",
                normalized_coordinates=coords,
            )

        return ActionResult.success(
            "input_text",
            f"Typed '{text}'"
            + (f" at [{coords[0]}, {coords[1]}] (normalized)." if coords else "."),
            normalized_coordinates=coords,
        )

    async def swipe(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 400,
    ) -> ActionResult:
        nx1, ny1 = start
        nx2, ny2 = end
        px1, py1 = self._to_px(nx1, ny1)
        px2, py2 = self._to_px(nx2, ny2)
        err = await self.controller.swipe_coords(px1, py1, px2, py2, duration_ms)
        if err:
            return ActionResult.failure("swipe", f"Error dragging: {err}", detail=str(err))
        return ActionResult.success(
            "swipe",
            f"Swiped from [{nx1}, {ny1}] to [{nx2}, {ny2}] (normalized).",
            normalized_coordinates=[int(nx1), int(ny1), int(nx2), int(ny2)],
            duration_ms=duration_ms,
        )

    async def press_key(self, key: str) -> ActionResult:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return ActionResult.failure(
                "press_key",
                "Direct key event injection (press_key) is disabled in non-invasive mode on "
                "the ADB actuator. Use visual touch gestures (click or swipe on the on-screen "
                "navigation bar or virtual keyboard) instead.",
                code=ActionCode.UNSUPPORTED,
            )
        key_str = str(key).lower()
        if not key_str:
            return ActionResult.failure(
                "press_key",
                f"Error executing key press '{key}'.",
                code=ActionCode.INVALID_ARGS,
            )

        res: Any = None
        if key_str == "back" and hasattr(self.controller, "go_back"):
            res = await self.controller.go_back()
        elif key_str == "home" and hasattr(self.controller, "go_home"):
            res = await self.controller.go_home()
        elif key_str == "enter" and hasattr(self.controller, "press_enter"):
            res = await self.controller.press_enter()
        elif hasattr(self.controller, "press_key"):
            # Pass unrecognized keycodes through verbatim (KEYCODE_* names, numeric
            # codes): the driver resolves or forwards them, matching the historical
            # adb_server behavior of accepting any Android key event.
            res = await self.controller.press_key(key)
        else:
            return ActionResult.failure(
                "press_key",
                f"Controller does not support key press '{key}'.",
                code=ActionCode.UNSUPPORTED,
            )

        err = getattr(res, "error", None) if res is not None else None
        if err:
            logger.error(f"Error executing key press '{key}': {err}")
            return ActionResult.failure(
                "press_key",
                f"Error executing key press '{key}': {err}",
                detail=str(err),
            )
        if not res:
            logger.error(f"Key press '{key}' failed on device (controller returned {res!r}).")
            return ActionResult.failure(
                "press_key",
                f"Error executing key press '{key}': device command failed.",
                detail=f"Controller returned {res!r}",
            )

        return ActionResult.success("press_key", f"Pressed key '{key}'.")

    async def manage_app(self, action: str, app_name: str) -> ActionResult:
        if self._enforce_non_invasive and is_adb_launch_app_disabled():
            return ActionResult.failure(
                "manage_app",
                "manage_app is disabled in vision-only / non-invasive mode. Locate and launch "
                "the app visually via the home screen, app drawer swipes, or launcher search bar.",
                code=ActionCode.UNSUPPORTED,
            )
        # Imported lazily: launch_app pulls in tool wrappers that are costly at import.
        from artemis.tools.mobile.launch_app import find_package
        from third_party.mobile_use.utils.app_launch_utils import launch_app_with_retries

        res = find_package(self.ctx, app_name, use_fallback=False)
        pkg = await res if inspect.iscoroutine(res) else res
        if not pkg:
            return ActionResult.failure(
                "manage_app",
                f"Error finding package for app: {app_name}",
                code=ActionCode.PACKAGE_NOT_FOUND,
            )
        target_pkg = pkg

        if action.lower() == "launch":
            res_launch = launch_app_with_retries(self.ctx, target_pkg)
            if inspect.iscoroutine(res_launch):
                res_launch = await res_launch
            if isinstance(res_launch, tuple):
                success, error_msg = res_launch
            else:
                success, error_msg = bool(res_launch), ""

            if success:
                return ActionResult.success(
                    "manage_app",
                    f"Launched app '{app_name}' ({target_pkg}); foreground confirmed.",
                )
            return ActionResult.failure(
                "manage_app",
                f"Failed to launch app '{app_name}': {error_msg}",
                detail=error_msg or None,
            )
        elif action.lower() == "stop":
            if hasattr(self.controller, "terminate_app"):
                res_term = self.controller.terminate_app(target_pkg)
                if inspect.iscoroutine(res_term):
                    await res_term
            return ActionResult.success(
                "manage_app", f"Force-stopped app '{app_name}' ({target_pkg})."
            )
        return ActionResult.failure(
            "manage_app",
            f"Invalid manage_app action: {action}",
            code=ActionCode.INVALID_ARGS,
        )

    async def wait_for_delay(self, time_in_ms: int) -> ActionResult:
        delay_s = max(0.0, float(time_in_ms) / 1000.0)
        await asyncio.sleep(delay_s)
        return ActionResult.success(
            "wait_for_delay",
            f"Waited {time_in_ms}ms.",
            duration_ms=int(time_in_ms),
        )

    async def wait_for_text(
        self, text: str, wait_state: str | None = None, timeout_ms: int | None = None
    ) -> ActionResult:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return ActionResult.failure(
                "wait_for_text",
                "UI-tree text polling (wait_for_text) is disabled in non-invasive mode. "
                "Visually inspect the screen and use wait_for_delay instead.",
                code=ActionCode.UNSUPPORTED,
            )
        timeout_s = (timeout_ms or 5000) / 1000.0
        start = time.time()
        found = False
        target_state = (wait_state or "appear").lower()

        while time.time() - start < timeout_s:
            tree = await self.controller.get_ui_elements()
            text_present = text.lower() in str(tree or "").lower()
            if target_state == "appear" and text_present:
                found = True
                break
            elif target_state == "disappear" and not text_present:
                found = True
                break
            await asyncio.sleep(0.5)

        if found:
            return ActionResult.success(
                "wait_for_text",
                f"Text '{text}' {'appeared' if target_state == 'appear' else 'disappeared'}"
                f" in the UI tree after {int((time.time() - start) * 1000)}ms.",
            )
        return ActionResult.failure(
            "wait_for_text",
            f"Timed out waiting for text '{text}' to {target_state}.",
            code=ActionCode.TIMEOUT,
        )

    async def open_link(self, url: str) -> ActionResult:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return ActionResult.failure(
                "open_link",
                "Direct deep-link opening (open_link) is disabled in non-invasive mode. "
                "Open the browser visually and navigate using touch gestures instead.",
                code=ActionCode.UNSUPPORTED,
            )
        success = await self.controller.open_url(url)
        if success:
            return ActionResult.success("open_link", f"Opened link '{url}'.")
        return ActionResult.failure("open_link", f"Failed to open link '{url}'.")

    async def erase_one_char(self) -> ActionResult:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return ActionResult.failure(
                "erase_one_char",
                "Direct keyevent deletion (erase_one_char) is disabled in non-invasive mode. "
                "Tap the Backspace key on the on-screen virtual keyboard instead.",
                code=ActionCode.UNSUPPORTED,
            )
        success = await self.controller.erase_text(nb_chars=1)
        if success:
            return ActionResult.success("erase_one_char", "Erased one character.")
        return ActionResult.failure("erase_one_char", "Failed to erase one character.")

    async def focus_and_clear_text(self, nx: int, ny: int) -> ActionResult:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return ActionResult.failure(
                "focus_and_clear_text",
                "Direct focus and text clearing (focus_and_clear_text) is disabled in "
                "non-invasive mode. Tap the input field and use the on-screen virtual "
                "keyboard Backspace key instead.",
                code=ActionCode.UNSUPPORTED,
            )
        x, y = self._to_px(nx, ny)
        err = await ensure_focus_at_coords(self.controller, x, y)
        if err:
            return ActionResult.failure(
                "focus_and_clear_text",
                f"Error focusing element: {err}",
                detail=str(err),
                normalized_coordinates=[int(nx), int(ny)],
            )
        success = await self.controller.erase_text()
        if success:
            return ActionResult.success(
                "focus_and_clear_text",
                f"Cleared text at [{nx}, {ny}] (normalized).",
                normalized_coordinates=[int(nx), int(ny)],
            )
        return ActionResult.failure("focus_and_clear_text", "Failed to erase text.")

    # --- Internal observation primitives ---------------------------------------------

    async def take_screenshot(self) -> str:
        return await self.controller.take_screenshot()

    async def get_ui_elements(self) -> Any:
        if self._enforce_non_invasive and is_non_invasive_mode():
            return []
        return await self.controller.get_ui_elements()

    async def get_screen_data(self, skip_settling: bool = False) -> Any:
        try:
            return await self.controller.get_screen_data(skip_settling=skip_settling)
        except TypeError:
            return await self.controller.get_screen_data()

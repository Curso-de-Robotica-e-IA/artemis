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

"""HTTP-backed Touch and Input Actuator for ARTEMIS."""

from collections.abc import Sequence
import json
from typing import Any

import httpx

from artemis.clients.http_screenshot import fetch_http_screenshot
from artemis.config.constants import ADB_KEY_EVENTS_DISABLED_ERROR
from artemis.config.settings import (
    is_adb_key_events_disabled,
    is_adb_launch_app_disabled,
    is_physical_camera_enabled,
    is_pure_visual_input_mode,
    settings,
)
from artemis.context import ArtemisContext
from artemis.controllers.device_controller import ScreenDataResponse
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.mcp.action_manifest import DEVICE_ACTIONS
from artemis.mcp.action_types import ActionCode, ActionResult
from artemis.mcp.actuators.adb import AdbActuator, NON_INVASIVE_BASE_EXCLUDED_ACTIONS


class HttpTouchActuator(AdbActuator):
    """Actuator that routes touch, text, key actions, and screenshots via HTTP Touch API.

    Touch actions and screen captures (``GET /screenshot``) are dispatched over HTTP.
    App management remains handled through :class:`AdbActuator`.
    """

    _synced_devices_by_url: dict[str, str] = {}

    def __init__(
        self,
        ctx: ArtemisContext,
        controller: UnifiedMobileController | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        device_timeout_s: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(ctx, controller=controller)
        if client is not None and str(client.base_url).rstrip("/"):
            default_base_url = str(client.base_url).rstrip("/")
        else:
            default_base_url = getattr(settings, "ARTEMIS_TOUCH_API_URL", "http://127.0.0.1:8001")
        self.base_url = (base_url or default_base_url).rstrip("/")
        self.timeout_s = timeout_s or float(getattr(settings, "ARTEMIS_TOUCH_API_TIMEOUT_S", 30.0))
        self.device_timeout_s = device_timeout_s or max(
            self.timeout_s,
            float(getattr(settings, "ARTEMIS_TOUCH_API_DEVICE_TIMEOUT_S", 300.0)),
        )
        self._external_client = client
        self._synced_device_id: str | None = (
            self._synced_devices_by_url.get(self.base_url)
            if self._external_client is None
            else None
        )
        # Route controller observation calls through HTTP /screenshot when running
        # inside FlashRunner or ActionServer so local ADB is never invoked for screenshots.
        if type(self.controller) is UnifiedMobileController:
            setattr(self.controller, "get_screen_data", self.get_screen_data)
            setattr(self.controller, "take_screenshot", self.take_screenshot)
            setattr(self.controller, "get_ui_elements", self.get_ui_elements)

    @classmethod
    def reset_synced_devices(cls) -> None:
        """Clears cached device synchronization state across URLs."""
        cls._synced_devices_by_url.clear()

    def capabilities(self) -> frozenset[str]:
        """Exposes physical touch/input actions supported by the HTTP Touch API.

        Deep links (``open_link``), UI-tree text polling (``wait_for_text``), and
        keyevent/UI-tree text clearing (``focus_and_clear_text``, ``erase_one_char``)
        are excluded so the agent operates non-invasively. ``manage_app``,
        ``input_text``, and ``press_key`` are excluded by default and controlled
        independently by ``DISABLE_ADB_LAUNCH_APP``, ``RFNIT_PURE_VISUAL_INPUT``,
        and ``DISABLE_ADB_KEY_EVENTS``.
        """
        caps = set(DEVICE_ACTIONS - NON_INVASIVE_BASE_EXCLUDED_ACTIONS)
        if is_adb_launch_app_disabled(default_non_invasive=True):
            caps.discard("manage_app")
        if is_pure_visual_input_mode(default_non_invasive=True):
            caps.discard("input_text")
        if is_adb_key_events_disabled(default_non_invasive=True):
            caps.discard("press_key")
        return frozenset(caps)

    async def manage_app(self, action: str, app_name: str) -> ActionResult:
        """Refuses direct ADB app launch/stop unless explicitly allowed via DISABLE_ADB_LAUNCH_APP=false."""
        if is_adb_launch_app_disabled(default_non_invasive=True):
            return ActionResult.failure(
                "manage_app",
                "manage_app is disabled on the HTTP Touch API backend. Locate and open the "
                "application visually via home screen / app drawer swipes or the launcher search bar.",
                code=ActionCode.UNSUPPORTED,
            )
        return await super().manage_app(action, app_name)

    async def open_link(self, url: str) -> ActionResult:
        """Refuses direct ADB deep-link opening on the non-invasive HTTP Touch API backend."""
        return ActionResult.failure(
            "open_link",
            "Direct deep-link opening (open_link) is disabled on the HTTP Touch API backend. "
            "Open the browser visually and navigate via touch gestures instead.",
            code=ActionCode.UNSUPPORTED,
        )

    async def wait_for_text(
        self, text: str, wait_state: str | None = None, timeout_ms: int | None = None
    ) -> ActionResult:
        """Refuses UI-tree text polling on the non-invasive HTTP Touch API backend."""
        return ActionResult.failure(
            "wait_for_text",
            "UI-tree text polling (wait_for_text) is disabled on the HTTP Touch API backend. "
            "Visually inspect the screen and use wait_for_delay instead.",
            code=ActionCode.UNSUPPORTED,
        )

    def _resolve_device_id(self) -> str:
        if self.ctx and self.ctx.device and self.ctx.device.device_id:
            return str(self.ctx.device.device_id)
        return str(getattr(settings, "ADB_DEVICE_SERIAL", None) or "default")

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        action: str | None = None,
        *,
        timeout_s: float | None = None,
    ) -> ActionResult:
        action_name = action or path.lstrip("/").replace("-", "_")
        url = f"{self.base_url}{path}"
        effective_timeout = timeout_s if timeout_s is not None else self.timeout_s
        try:
            if self._external_client is not None:
                response = await self._external_client.post(
                    url, json=payload, timeout=effective_timeout
                )
            else:
                async with httpx.AsyncClient(timeout=effective_timeout) as client:
                    response = await client.post(url, json=payload)

            data = response.json()
            ok = bool(data.get("ok", response.is_success))
            message = str(data.get("message", ""))
            error = data.get("error")
            if ok:
                res = ActionResult.success(
                    action=action_name,
                    message=message or f"Action {action_name} succeeded.",
                    detail=error,
                )
                screen_w = data.get("screen_width")
                screen_h = data.get("screen_height")
                if (
                    isinstance(screen_w, int)
                    and not isinstance(screen_w, bool)
                    and screen_w > 0
                    and isinstance(screen_h, int)
                    and not isinstance(screen_h, bool)
                    and screen_h > 0
                ):
                    object.__setattr__(res, "screen_width", screen_w)
                    object.__setattr__(res, "screen_height", screen_h)
                return res
            return ActionResult.failure(
                action=action_name,
                message=message or (error or f"HTTP {response.status_code}"),
                detail=error,
            )
        except (httpx.HTTPError, ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
            return ActionResult.failure(
                action=action_name,
                message=f"HTTP Touch API request to {path} failed: {exc}",
                detail=str(exc),
            )

    async def _ensure_device_configured(self) -> ActionResult | None:
        device_id = self._resolve_device_id()
        if self._synced_device_id == device_id:
            return None

        res = await self.configure_device(device_id)
        if res.ok:
            return None
        return res

    async def configure_device(self, device_id: str | None = None) -> ActionResult:
        """Explicitly configures the target device on the Touch API server (/device).

        Uses ``self.device_timeout_s`` (default 300s) because on the physical
        robot this initial connection and calibration call takes 3+ minutes.
        """
        target_device_id = device_id or self._resolve_device_id()
        res = await self._post(
            "/device",
            {"device_id": target_device_id},
            action="configure_device",
            timeout_s=self.device_timeout_s,
        )
        if res.ok:
            self._synced_device_id = target_device_id
            if self._external_client is None:
                self._synced_devices_by_url[self.base_url] = target_device_id
            if self.ctx and self.ctx.device:
                self.ctx.device.device_id = target_device_id
                screen_w = getattr(res, "screen_width", None)
                screen_h = getattr(res, "screen_height", None)
                if isinstance(screen_w, int) and screen_w > 0:
                    self.ctx.device.device_width = screen_w
                if isinstance(screen_h, int) and screen_h > 0:
                    self.ctx.device.device_height = screen_h
        return res

    async def click(
        self,
        nx: int,
        ny: int,
        times: int = 1,
        delay_ms: int = 100,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        res = await self._post(
            "/tap",
            {"nx": nx, "ny": ny, "times": times, "delay_ms": delay_ms},
            action="click",
        )
        if res.ok:
            object.__setattr__(res, "normalized_coordinates", [int(nx), int(ny)])
        return res

    async def click_sequence(
        self,
        points: Sequence[tuple[int, int]],
        delay_ms: int = 50,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        serialized_points = [{"nx": px, "ny": py} for px, py in points]
        return await self._post(
            "/tap-sequence",
            {"points": serialized_points, "delay_ms": delay_ms},
            action="click_sequence",
        )

    async def long_press(
        self,
        nx: int,
        ny: int,
        duration_ms: int = 1000,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        res = await self._post(
            "/long-press",
            {"nx": nx, "ny": ny, "duration_ms": duration_ms},
            action="long_press",
        )
        if res.ok:
            object.__setattr__(res, "normalized_coordinates", [int(nx), int(ny)])
            object.__setattr__(res, "duration_ms", duration_ms)
        return res

    async def swipe(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 400,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        res = await self._post(
            "/swipe",
            {
                "start_nx": start[0],
                "start_ny": start[1],
                "end_nx": end[0],
                "end_ny": end[1],
                "duration_ms": duration_ms,
            },
            action="swipe",
        )
        if res.ok:
            object.__setattr__(
                res,
                "normalized_coordinates",
                [int(start[0]), int(start[1]), int(end[0]), int(end[1])],
            )
            object.__setattr__(res, "duration_ms", duration_ms)
        return res

    async def input_text(
        self,
        text: str,
        target: tuple[int, int] | None = None,
        clear_exist: bool = True,
    ) -> ActionResult:
        """Routes text injection to the Touch API when ``RFNIT_PURE_VISUAL_INPUT=false``."""
        if is_pure_visual_input_mode(default_non_invasive=True):
            return ActionResult.failure(
                "input_text",
                "Direct text injection is disabled in non-invasive mode. Tap the input field "
                "to open the on-screen virtual keyboard and tap each key individually using "
                "click or click_sequence.",
                code=ActionCode.UNSUPPORTED,
            )
        if err := await self._ensure_device_configured():
            return err
        coords = None
        if target:
            nx, ny = target
            coords = [int(nx), int(ny)]
            if clear_exist:
                focus_res = await self._post(
                    "/focus-and-clear",
                    {"nx": nx, "ny": ny},
                    action="focus_and_clear_text",
                )
            else:
                focus_res = await self.click(nx, ny)
            if not focus_res.ok:
                return focus_res
        res = await self._post(
            "/input-text",
            {"text": text},
            action="input_text",
        )
        if res.ok and coords is not None:
            object.__setattr__(res, "normalized_coordinates", coords)
        return res

    async def focus_and_clear_text(self, nx: int, ny: int) -> ActionResult:
        """Refuses direct text clearing on the non-invasive HTTP Touch API backend."""
        return ActionResult.failure(
            "focus_and_clear_text",
            "Direct focus and text clearing (focus_and_clear_text) is disabled in "
            "non-invasive mode. Tap the input field and use the on-screen virtual "
            "keyboard Backspace key instead.",
            code=ActionCode.UNSUPPORTED,
        )

    async def erase_one_char(self) -> ActionResult:
        """Refuses direct keyevent deletion on the non-invasive HTTP Touch API backend."""
        return ActionResult.failure(
            "erase_one_char",
            "Direct keyevent deletion (erase_one_char) is disabled in non-invasive mode. "
            "Tap the Backspace key on the on-screen virtual keyboard instead.",
            code=ActionCode.UNSUPPORTED,
        )

    async def press_key(self, key: str) -> ActionResult:
        """Routes key events to the Touch API when ``DISABLE_ADB_KEY_EVENTS=false``."""
        if is_adb_key_events_disabled(default_non_invasive=True):
            return ActionResult.failure(
                "press_key",
                ADB_KEY_EVENTS_DISABLED_ERROR,
                code=ActionCode.UNSUPPORTED,
            )
        if err := await self._ensure_device_configured():
            return err
        return await self._post("/press-key", {"key": key}, action="press_key")

    # --- HTTP Screen Observation -----------------------------------------------------

    async def _get_screenshot(self) -> tuple[str, int, int]:
        """Fetches the current screen image and dimensions from ``GET /screenshot``.

        Returns ``(image_base64, width, height)``. On HTTP timeouts, connection
        errors, or invalid responses, logs a clear error and returns
        ``("", width, height)`` using fallback dimensions so the loop continues.
        """
        fallback_w, fallback_h = self._dims()
        payload = await fetch_http_screenshot(
            base_url=self.base_url,
            timeout_s=self.timeout_s,
            client=self._external_client,
        )
        if payload is None:
            return "", fallback_w, fallback_h

        width = payload.width if payload.width is not None and payload.width > 0 else fallback_w
        height = payload.height if payload.height is not None and payload.height > 0 else fallback_h

        if is_physical_camera_enabled():
            # Preserve hardware panel resolution in ctx.device so normalized->pixel scaling
            # uses real Android screen coordinates, not cropped/camera frame dimensions.
            return payload.image_base64, fallback_w, fallback_h

        if self.ctx and self.ctx.device:
            self.ctx.device.device_width = width
            self.ctx.device.device_height = height

        return payload.image_base64, width, height

    async def take_screenshot(self) -> str:
        """Captures the current screen as a base64 string via ``GET /screenshot``."""
        image_b64, _, _ = await self._get_screenshot()
        return image_b64

    async def get_ui_elements(self) -> list[dict[str, Any]]:
        """Returns empty UI elements without touching Accessibility/UIAutomator2."""
        return []

    async def get_screen_data(self, skip_settling: bool = False) -> ScreenDataResponse:
        """Captures screen state via ``GET /screenshot`` in ``ScreenDataResponse`` format."""
        _ = skip_settling
        image_b64, width, height = await self._get_screenshot()
        return ScreenDataResponse(
            base64=image_b64,
            elements=[],
            width=width,
            height=height,
            platform="android",
        )

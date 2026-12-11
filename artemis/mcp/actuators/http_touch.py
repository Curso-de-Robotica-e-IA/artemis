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

from artemis.config.settings import settings
from artemis.context import ArtemisContext
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.mcp.action_types import ActionResult
from artemis.mcp.actuators.adb import AdbActuator


class HttpTouchActuator(AdbActuator):
    """Actuator that routes touch, text, and key actions through the HTTP Touch API.

    Screen observation (screenshots, UI hierarchy) and app management remain
    handled directly via ADB through :class:`AdbActuator`.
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
            default_base_url = getattr(settings, "ARTEMIS_TOUCH_API_URL", "http://127.0.0.1:11431")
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

    @classmethod
    def reset_synced_devices(cls) -> None:
        """Clears cached device synchronization state across URLs."""
        cls._synced_devices_by_url.clear()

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
                return ActionResult.success(
                    action=action_name,
                    message=message or f"Action {action_name} succeeded.",
                    detail=error,
                )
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
        effective_timeout = max(self.timeout_s, max(0, duration_ms) / 1000.0 + 10.0)
        res = await self._post(
            "/long-press",
            {"nx": nx, "ny": ny, "duration_ms": duration_ms},
            action="long_press",
            timeout_s=effective_timeout,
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

    async def drag_and_drop(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        hold_ms: int = 1000,
        duration_ms: int = 400,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        effective_timeout = max(
            self.timeout_s, (max(0, hold_ms) + max(0, duration_ms)) / 1000.0 + 10.0
        )
        res = await self._post(
            "/drag",
            {
                "start_nx": start[0],
                "start_ny": start[1],
                "end_nx": end[0],
                "end_ny": end[1],
                "hold_ms": hold_ms,
                "duration_ms": duration_ms,
            },
            action="drag_and_drop",
            timeout_s=effective_timeout,
        )
        if res.ok:
            object.__setattr__(
                res,
                "normalized_coordinates",
                [int(start[0]), int(start[1]), int(end[0]), int(end[1])],
            )
            object.__setattr__(res, "duration_ms", duration_ms)
        return res

    async def drag_and_hold(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        hold_ms: int = 1000,
        duration_ms: int = 400,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        effective_timeout = max(
            self.timeout_s, (max(0, hold_ms) + max(0, duration_ms)) / 1000.0 + 10.0
        )
        res = await self._post(
            "/drag-hold",
            {
                "start_nx": start[0],
                "start_ny": start[1],
                "end_nx": end[0],
                "end_ny": end[1],
                "hold_ms": hold_ms,
                "duration_ms": duration_ms,
            },
            action="drag_and_hold",
            timeout_s=effective_timeout,
        )
        if res.ok:
            object.__setattr__(
                res,
                "normalized_coordinates",
                [int(start[0]), int(start[1]), int(end[0]), int(end[1])],
            )
            object.__setattr__(res, "duration_ms", duration_ms)
        return res

    async def release_drag_and_hold(
        self,
        target: tuple[int, int] | None = None,
        duration_ms: int = 400,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        payload: dict[str, Any] = {"duration_ms": duration_ms}
        if target is not None:
            payload["end_nx"] = target[0]
            payload["end_ny"] = target[1]
        effective_timeout = max(self.timeout_s, max(0, duration_ms) / 1000.0 + 10.0)
        res = await self._post(
            "/drop",
            payload,
            action="release_drag_and_hold",
            timeout_s=effective_timeout,
        )
        if res.ok:
            if target is not None:
                object.__setattr__(
                    res, "normalized_coordinates", [int(target[0]), int(target[1])]
                )
            object.__setattr__(res, "duration_ms", duration_ms)
        return res

    async def input_text(
        self,
        text: str,
        target: tuple[int, int] | None = None,
        clear_exist: bool = True,
    ) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        coords = None
        if target:
            nx, ny = target
            coords = [int(nx), int(ny)]
            if clear_exist:
                focus_res = await self.focus_and_clear_text(nx, ny)
            else:
                focus_res = await self.click(nx, ny)
            if not focus_res.ok:
                return focus_res
        res = await self._post(
            "/input-text",
            {"text": text},
            action="input_text",
        )
        if res.ok and coords:
            object.__setattr__(res, "normalized_coordinates", coords)
        return res

    async def focus_and_clear_text(self, nx: int, ny: int) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        res = await self._post(
            "/focus-and-clear",
            {"nx": nx, "ny": ny},
            action="focus_and_clear_text",
        )
        if res.ok:
            object.__setattr__(res, "normalized_coordinates", [int(nx), int(ny)])
        return res

    async def erase_one_char(self) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        return await self._post("/erase-char", {"times": 1}, action="erase_one_char")

    async def press_key(self, key: str) -> ActionResult:
        if err := await self._ensure_device_configured():
            return err
        return await self._post("/press-key", {"key": key}, action="press_key")

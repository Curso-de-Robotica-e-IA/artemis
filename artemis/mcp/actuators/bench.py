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

"""ADB-free smartwatch bench actuator emitting normalized [0.0, 1.0] physical intents."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from artemis.context import ArtemisContext
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.drivers.bench.camera_driver import BenchCameraDriver
from artemis.mcp.action_manifest import ExtensionTool, INTERNAL_ACTIONS
from artemis.mcp.action_types import ActionCode, ActionResult
from artemis.vision_bench.intents import (
    ActionIntentType,
    NormalizedPoint,
    PhysicalActionIntent,
)
from artemis.vision_bench.transports import (
    DispatchResult,
    HumanBenchTransport,
    PhysicalActionTransport,
)
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "BENCH_SINGLE_FINGER_ACTIONS",
    "BenchSmartwatchActuator",
]

#: Capabilities physically achievable by a single mechanical finger on a smartwatch screen,
#: plus the adapter-internal observation primitives required by the MCP manifest.
BENCH_SINGLE_FINGER_ACTIONS: frozenset[str] = (
    frozenset(
        {
            "click_sequence",
            "click",
            "long_press",
            "swipe",
            "wait_for_delay",
        }
    )
    | INTERNAL_ACTIONS
)


class BenchSmartwatchActuator:
    """Actuator for the smartwatch bench (human-in-the-loop now, 1-finger robot next).

    Does **not** inherit from :class:`AdbActuator`. Translates every ARTEMIS ``0..1000``
    touch/gesture tool call into a :class:`PhysicalActionIntent` in normalized
    ``[0.0, 1.0]`` smartwatch-screen coordinates and dispatches it through a pluggable
    :class:`PhysicalActionTransport` (:class:`HumanBenchTransport`,
    :class:`SimulatedOverlayTransport`, or :class:`HttpRobotTransport`).
    """

    def __init__(
        self,
        ctx: ArtemisContext,
        controller: UnifiedMobileController | None = None,
        transport: PhysicalActionTransport | None = None,
    ) -> None:
        self.ctx = ctx
        self.controller = controller or UnifiedMobileController(ctx)
        self.transport: PhysicalActionTransport = transport or HumanBenchTransport()
        self._bind_driver_to_transport()

    def _bind_driver_to_transport(self) -> None:
        """Connects the shared BenchCameraDriver feed to preview-capable transports."""
        attach = getattr(self.transport, "attach_vision", None)
        if not callable(attach):
            return
        driver = getattr(self.controller, "_driver", None)
        if isinstance(driver, BenchCameraDriver):
            attach(driver.frame_source, driver.roi_extractor)

    # --- Manifest contract -----------------------------------------------------------

    def capabilities(self) -> frozenset[str]:
        return BENCH_SINGLE_FINGER_ACTIONS

    def extensions(self) -> list[ExtensionTool]:
        return []

    # --- Hint helpers ----------------------------------------------------------------

    def _extract_hint(self) -> tuple[str | None, str | None, int | None]:
        hint = getattr(self.ctx, "pending_action_hint", None)
        if not isinstance(hint, dict):
            return None, None, None
        target_desc = hint.get("target_description")
        if not target_desc and isinstance(hint.get("target_descriptions"), list):
            descs = [str(d).strip() for d in hint["target_descriptions"] if str(d).strip()]
            target_desc = " -> ".join(descs) if descs else None
        rationale = hint.get("rationale")
        step_number = hint.get("step_number")
        return (
            str(target_desc).strip() if target_desc else None,
            str(rationale).strip() if rationale else None,
            int(step_number) if isinstance(step_number, int) else None,
        )

    def _to_action_result(
        self,
        action: str,
        dispatch_res: DispatchResult,
        *,
        normalized_coordinates: list[int] | None = None,
        duration_ms: int | None = None,
    ) -> ActionResult:
        if dispatch_res.ok:
            res = ActionResult.success(
                action=action,
                message=dispatch_res.message,
                detail=dispatch_res.detail,
            )
            if normalized_coordinates is not None:
                object.__setattr__(res, "normalized_coordinates", normalized_coordinates)
            if duration_ms is not None:
                object.__setattr__(res, "duration_ms", duration_ms)
            return res

        code = ActionCode.DEVICE_ERROR
        return ActionResult.failure(
            action=action,
            message=dispatch_res.message,
            code=code,
            detail=dispatch_res.detail,
        )

    # --- Required & Optional single-finger actions -----------------------------------

    async def click(
        self,
        nx: int,
        ny: int,
        times: int = 1,
        delay_ms: int = 100,
    ) -> ActionResult:
        self._bind_driver_to_transport()
        target_desc, rationale, step_num = self._extract_hint()
        intent = PhysicalActionIntent(
            intent_type=ActionIntentType.TAP,
            point=NormalizedPoint.from_artemis_1000(nx, ny),
            times=max(1, int(times)),
            delay_ms=max(0, int(delay_ms)),
            target_description=target_desc,
            rationale=rationale,
            step_number=step_num,
        )
        res = await self.transport.dispatch(intent)
        return self._to_action_result(
            "click",
            res,
            normalized_coordinates=[int(nx), int(ny)],
        )

    async def click_sequence(
        self,
        points: Sequence[tuple[int, int]],
        delay_ms: int = 50,
    ) -> ActionResult:
        self._bind_driver_to_transport()
        if not points:
            return ActionResult.failure(
                "click_sequence",
                "click_sequence requires at least one point.",
                code=ActionCode.INVALID_ARGS,
            )
        target_desc, rationale, step_num = self._extract_hint()
        norm_points = [NormalizedPoint.from_artemis_1000(px, py) for px, py in points]
        intent = PhysicalActionIntent(
            intent_type=ActionIntentType.TAP_SEQUENCE,
            points=norm_points,
            delay_ms=max(0, int(delay_ms)),
            target_description=target_desc,
            rationale=rationale,
            step_number=step_num,
        )
        res = await self.transport.dispatch(intent)
        first = points[0]
        return self._to_action_result(
            "click_sequence",
            res,
            normalized_coordinates=[int(first[0]), int(first[1])],
        )

    async def long_press(
        self,
        nx: int,
        ny: int,
        duration_ms: int = 1000,
    ) -> ActionResult:
        self._bind_driver_to_transport()
        target_desc, rationale, step_num = self._extract_hint()
        intent = PhysicalActionIntent(
            intent_type=ActionIntentType.LONG_PRESS,
            point=NormalizedPoint.from_artemis_1000(nx, ny),
            duration_ms=max(100, int(duration_ms)),
            target_description=target_desc,
            rationale=rationale,
            step_number=step_num,
        )
        res = await self.transport.dispatch(intent)
        return self._to_action_result(
            "long_press",
            res,
            normalized_coordinates=[int(nx), int(ny)],
            duration_ms=int(duration_ms),
        )

    async def swipe(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        duration_ms: int = 400,
    ) -> ActionResult:
        self._bind_driver_to_transport()
        target_desc, rationale, step_num = self._extract_hint()
        intent = PhysicalActionIntent(
            intent_type=ActionIntentType.SWIPE,
            point=NormalizedPoint.from_artemis_1000(start[0], start[1]),
            end_point=NormalizedPoint.from_artemis_1000(end[0], end[1]),
            duration_ms=max(50, int(duration_ms)),
            target_description=target_desc,
            rationale=rationale,
            step_number=step_num,
        )
        res = await self.transport.dispatch(intent)
        return self._to_action_result(
            "swipe",
            res,
            normalized_coordinates=[int(start[0]), int(start[1]), int(end[0]), int(end[1])],
            duration_ms=int(duration_ms),
        )

    async def wait_for_delay(self, time_in_ms: int) -> ActionResult:
        self._bind_driver_to_transport()
        target_desc, rationale, step_num = self._extract_hint()
        intent = PhysicalActionIntent(
            intent_type=ActionIntentType.WAIT,
            duration_ms=max(0, int(time_in_ms)),
            target_description=target_desc,
            rationale=rationale,
            step_number=step_num,
        )
        res = await self.transport.dispatch(intent)
        return self._to_action_result("wait_for_delay", res, duration_ms=int(time_in_ms))

    # --- Internal observation primitives (100% camera-based, zero ADB/XML) -----------

    async def take_screenshot(self) -> str:
        data = await self.controller.get_screen_data(skip_settling=True)
        return str(data.base64)

    async def get_ui_elements(self) -> Any:
        return []

    async def get_screen_data(self, skip_settling: bool = False) -> Any:
        return await self.controller.get_screen_data(skip_settling=skip_settling)

    async def aclose(self) -> None:
        await self.transport.close()

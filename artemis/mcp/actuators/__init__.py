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

"""Actuator backends: pluggable implementations of the device action contract."""

import os

from artemis.config.settings import is_bench_vision_mode, settings
from artemis.context import ArtemisContext
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.mcp.actuators.adb import AdbActuator, NON_INVASIVE_EXCLUDED_ACTIONS
from artemis.mcp.actuators.base import Actuator
from artemis.mcp.actuators.bench import BENCH_SINGLE_FINGER_ACTIONS, BenchSmartwatchActuator
from artemis.mcp.actuators.http_touch import HttpTouchActuator
from artemis.mcp.actuators.mock import MockActuator
from artemis.vision_bench.transports import (
    HttpRobotTransport,
    HumanBenchTransport,
    SimulatedOverlayTransport,
)
from artemis.vision_bench.web_hitl import WebHumanBenchTransport


def _preview_enabled() -> bool:
    raw = os.environ.get("ARTEMIS_BENCH_PREVIEW")
    if raw is not None:
        return raw.strip().lower() not in {"0", "false", "no", "off"}
    return bool(getattr(settings, "ARTEMIS_BENCH_PREVIEW", True))


def _web_hitl_enabled() -> bool:
    raw = os.environ.get("ARTEMIS_BENCH_WEB_HITL", "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def create_actuator(
    ctx: ArtemisContext,
    controller: UnifiedMobileController | None = None,
) -> Actuator:
    """Creates the configured Actuator backend (ADB, HTTP Touch API, or Smartwatch Bench)."""
    backend = str(
        os.environ.get("ARTEMIS_ACTUATOR_BACKEND")
        or getattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    ).strip().lower()

    if backend == "bench_web_human" or (
        backend in ("bench_human", "bench") and _web_hitl_enabled()
    ):
        session_id = (
            os.environ.get("ARTEMIS_SESSION_ID")
            or getattr(getattr(ctx, "data_engine", None), "current_session_id", None)
            or "smartwatch-bench-session"
        )
        transport = WebHumanBenchTransport(session_id=str(session_id))
        return BenchSmartwatchActuator(ctx, controller=controller, transport=transport)
    if backend in ("bench_human", "bench") or (is_bench_vision_mode() and backend == "adb"):
        transport = HumanBenchTransport(show_window=_preview_enabled())
        return BenchSmartwatchActuator(ctx, controller=controller, transport=transport)
    if backend == "bench_sim":
        transport = SimulatedOverlayTransport()
        return BenchSmartwatchActuator(ctx, controller=controller, transport=transport)
    if backend == "bench_robot":
        robot_url = str(
            os.environ.get("ARTEMIS_BENCH_ROBOT_URL")
            or getattr(settings, "ARTEMIS_BENCH_ROBOT_URL", "http://127.0.0.1:8002")
        )
        transport = HttpRobotTransport(base_url=robot_url)
        return BenchSmartwatchActuator(ctx, controller=controller, transport=transport)
    if backend == "http":
        return HttpTouchActuator(ctx, controller=controller)
    return AdbActuator(ctx, controller=controller)


__all__ = [
    "Actuator",
    "AdbActuator",
    "BENCH_SINGLE_FINGER_ACTIONS",
    "BenchSmartwatchActuator",
    "HttpTouchActuator",
    "MockActuator",
    "NON_INVASIVE_EXCLUDED_ACTIONS",
    "create_actuator",
]

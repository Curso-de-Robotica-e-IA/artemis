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

"""Hermetic unit tests for the ADB-free smartwatch bench vision architecture."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import httpx
import numpy as np
import pytest

from artemis.config import is_bench_vision_mode, is_non_invasive_mode, is_vision_only_mode
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.controllers.unified_controller import UnifiedMobileController
from artemis.drivers.bench.camera_driver import BenchCameraDriver
from artemis.drivers.factory import create_driver
from artemis.mcp.action_manifest import validate_actuator
from artemis.mcp.action_server import build_action_server
from artemis.mcp.action_session import ActionSession
from artemis.mcp.actuators import BenchSmartwatchActuator, create_actuator
from artemis.runtime.awake_service import _awake_enabled
from artemis.sdk.agent import Agent
from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
    quad_from_cardinal_points,
)
from artemis.vision_bench.camera import StaticImageSource
from artemis.vision_bench.intents import (
    ActionIntentType,
    NormalizedPoint,
    PhysicalActionIntent,
    artemis_to_unit_coord,
    unit_to_artemis_coord,
)
from artemis.vision_bench.overlay import render_bench_preview, save_annotated_preview
from artemis.vision_bench.transports import (
    HttpRobotTransport,
    HumanBenchTransport,
    SimulatedOverlayTransport,
)


def _make_synthetic_bench_frame(width: int = 800, height: int = 600) -> np.ndarray:
    """Creates a synthetic overhead camera frame with a colored smartwatch screen inside."""
    frame = np.full((height, width, 3), 30, dtype=np.uint8)
    # Draw a bright rectangle simulating the smartwatch screen at [200..600, 100..500].
    cv2.rectangle(frame, (200, 100), (600, 500), (220, 180, 40), -1)
    cv2.circle(frame, (400, 300), 60, (40, 220, 40), -1)
    return frame


def _make_calibration(tmp_path: Path, *, screen_shape: str = "rect") -> tuple[BenchCalibration, Path]:
    cal = BenchCalibration(
        camera_source="0",
        screen_shape="circle" if screen_shape == "circle" else "rect",
        source_quad=[
            [200.0, 100.0],
            [600.0, 100.0],
            [600.0, 500.0],
            [200.0, 500.0],
        ],
        output_width=400,
        output_height=400,
        apply_circular_mask=(screen_shape == "circle"),
        apply_clahe=True,
        camera_frame_size=(800, 600),
    )
    path = cal.save(tmp_path / "bench_calibration.json")
    return cal, path


def test_calibration_roundtrip_and_homography_projection(tmp_path: Path) -> None:
    cal, path = _make_calibration(tmp_path)
    loaded = BenchCalibration.load(path)
    assert loaded.output_width == 400
    assert loaded.output_height == 400
    assert loaded.source_quad == cal.source_quad

    extractor = BenchROIExtractor(loaded)
    frame = _make_synthetic_bench_frame()
    roi = extractor.extract(frame)
    assert roi.shape == (400, 400, 3)

    # Center of normalized ROI (0.5, 0.5) must project back to center of quad (400, 300).
    cx, cy = extractor.norm_to_camera_px(0.5, 0.5)
    assert abs(cx - 400) <= 1
    assert abs(cy - 300) <= 1

    # Top-left (0.0, 0.0) projects to (200, 100); bottom-right (1.0, 1.0) projects to (600, 500).
    assert extractor.norm_to_camera_px(0.0, 0.0) == (200, 100)
    assert extractor.norm_to_camera_px(1.0, 1.0) == (600, 500)


def test_circular_calibration_quad_from_cardinal_points(tmp_path: Path) -> None:
    quad = quad_from_cardinal_points(
        top=(400, 100),
        right=(600, 300),
        bottom=(400, 500),
        left=(200, 300),
    )
    assert quad == [[200.0, 100.0], [600.0, 100.0], [600.0, 500.0], [200.0, 500.0]]

    cal, _ = _make_calibration(tmp_path, screen_shape="circle")
    extractor = BenchROIExtractor(cal)
    roi = extractor.extract(_make_synthetic_bench_frame())
    # Corners outside the inscribed circle must be masked to black (0, 0, 0).
    assert tuple(int(v) for v in roi[0, 0]) == (0, 0, 0)
    assert tuple(int(v) for v in roi[200, 200]) != (0, 0, 0)


def test_physical_action_intents_coords_and_portuguese_instructions() -> None:
    assert artemis_to_unit_coord(720) == 0.72
    assert artemis_to_unit_coord(-50) == 0.0
    assert artemis_to_unit_coord(1500) == 1.0
    assert unit_to_artemis_coord(0.35) == 350

    tap = PhysicalActionIntent(
        intent_type=ActionIntentType.TAP,
        point=NormalizedPoint.from_artemis_1000(720, 350),
        target_description="icone de configuracoes",
    )
    assert "TOQUE" in tap.human_instruction_pt()
    assert "0.72" in tap.human_instruction_pt()
    assert "0.35" in tap.human_instruction_pt()
    payload = tap.to_robot_payload()
    assert payload["type"] == "TAP"
    assert payload["x_norm"] == 0.72
    assert payload["y_norm"] == 0.35

    swipe = PhysicalActionIntent(
        intent_type=ActionIntentType.SWIPE,
        point=NormalizedPoint(x=0.5, y=0.8),
        end_point=NormalizedPoint(x=0.5, y=0.2),
        duration_ms=350,
    )
    assert "ARRASTE" in swipe.human_instruction_pt()
    swipe_payload = swipe.to_robot_payload()
    assert swipe_payload["x1_norm"] == 0.5
    assert swipe_payload["y2_norm"] == 0.2


def test_overlay_rendering_and_snapshot_saving(tmp_path: Path) -> None:
    cal, _ = _make_calibration(tmp_path)
    extractor = BenchROIExtractor(cal)
    frame = _make_synthetic_bench_frame()
    roi = extractor.extract(frame)

    for intent in (
        PhysicalActionIntent(
            intent_type=ActionIntentType.TAP,
            point=NormalizedPoint(x=0.72, y=0.35),
            target_description="Botao Configuracoes",
            rationale="Abrir menu principal do smartwatch.",
            step_number=1,
        ),
        PhysicalActionIntent(
            intent_type=ActionIntentType.SWIPE,
            point=NormalizedPoint(x=0.5, y=0.8),
            end_point=NormalizedPoint(x=0.5, y=0.2),
            step_number=2,
        ),
        PhysicalActionIntent(
            intent_type=ActionIntentType.LONG_PRESS,
            point=NormalizedPoint(x=0.5, y=0.5),
            duration_ms=1200,
            step_number=3,
        ),
        PhysicalActionIntent(
            intent_type=ActionIntentType.TAP_SEQUENCE,
            points=[NormalizedPoint(x=0.2, y=0.2), NormalizedPoint(x=0.8, y=0.8)],
            step_number=4,
        ),
        PhysicalActionIntent(
            intent_type=ActionIntentType.WAIT,
            duration_ms=1500,
            step_number=5,
        ),
    ):
        preview = render_bench_preview(frame, roi, extractor, intent, pulse_phase=0.5)
        assert preview.ndim == 3
        assert preview.shape[0] > 520
        assert preview.shape[1] > 480

    snap_path = save_annotated_preview(
        tmp_path / "snap.png",
        frame,
        roi,
        extractor,
        PhysicalActionIntent(
            intent_type=ActionIntentType.TAP,
            point=NormalizedPoint(x=0.5, y=0.5),
        ),
    )
    assert snap_path.exists()
    assert snap_path.stat().st_size > 0


@pytest.mark.asyncio
async def test_bench_camera_driver_captures_roi_without_adb(tmp_path: Path) -> None:
    cal, _ = _make_calibration(tmp_path)
    source = StaticImageSource(_make_synthetic_bench_frame())
    driver = BenchCameraDriver(
        device_id="smartwatch-bench",
        frame_source=source,
        calibration=cal,
        settle_delay_s=0.0,
    )
    await driver.connect()
    try:
        data = await driver.get_screen_data(skip_settling=True)
        assert data.width == 400
        assert data.height == 400
        assert data.ui_elements == []
        assert data.ui_hierarchy_xml is None
        assert data.platform == "smartwatch_bench"
        decoded = base64.b64decode(data.screenshot_base64)
        assert len(decoded) == len(data.screenshot_bytes)
        assert decoded.startswith(b"\xff\xd8")  # Valid JPEG header

        with pytest.raises(NotImplementedError):
            await driver.execute_shell("ls")
    finally:
        await driver.disconnect()


@pytest.mark.asyncio
async def test_human_bench_transport_confirm_skip_and_abort(tmp_path: Path) -> None:
    cal, _ = _make_calibration(tmp_path)
    source = StaticImageSource(_make_synthetic_bench_frame())
    extractor = BenchROIExtractor(cal)

    decisions = iter(["confirm", "skip", "abort"])
    seen_intents: list[PhysicalActionIntent] = []

    def fake_human(intent: PhysicalActionIntent) -> str:
        seen_intents.append(intent)
        return next(decisions)

    transport = HumanBenchTransport(
        frame_source=source,
        roi_extractor=extractor,
        show_window=False,
        post_confirm_delay_s=0.0,
        confirm_callback=fake_human,
    )

    tap = PhysicalActionIntent(
        intent_type=ActionIntentType.TAP,
        point=NormalizedPoint(x=0.5, y=0.5),
        target_description="Centro do relogio",
        rationale="Acordar mostrador",
    )
    res_ok = await transport.dispatch(tap)
    assert res_ok.ok is True
    assert res_ok.aborted is False
    assert res_ok.payload["x_norm"] == 0.5

    res_skip = await transport.dispatch(tap)
    assert res_skip.ok is False
    assert res_skip.skipped is True

    res_abort = await transport.dispatch(tap)
    assert res_abort.ok is False
    assert res_abort.aborted is True
    assert len(seen_intents) == 3
    await transport.close()


@pytest.mark.asyncio
async def test_simulated_and_http_robot_transports(tmp_path: Path) -> None:
    cal, _ = _make_calibration(tmp_path)
    source = StaticImageSource(_make_synthetic_bench_frame())
    extractor = BenchROIExtractor(cal)

    log_path = tmp_path / "actions.jsonl"
    sim = SimulatedOverlayTransport(
        frame_source=source,
        roi_extractor=extractor,
        snapshot_dir=tmp_path / "snaps",
        log_jsonl_path=log_path,
    )
    intent = PhysicalActionIntent(
        intent_type=ActionIntentType.TAP,
        point=NormalizedPoint(x=0.25, y=0.75),
        step_number=1,
    )
    sim_res = await sim.dispatch(intent)
    assert sim_res.ok is True
    assert sim_res.annotated_path is not None
    assert Path(sim_res.annotated_path).exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[0])["x_norm"] == 0.25

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "message": "Finger moved"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        robot = HttpRobotTransport(base_url="http://robot.local:8002", client=client)
        robot_res = await robot.dispatch(intent)
        assert robot_res.ok is True
        assert captured[0]["type"] == "TAP"
        assert captured[0]["x_norm"] == 0.25
        assert captured[0]["y_norm"] == 0.75


@pytest.mark.asyncio
async def test_bench_actuator_mcp_contract_and_hint_propagation(tmp_path: Path) -> None:
    cal, _ = _make_calibration(tmp_path)
    source = StaticImageSource(_make_synthetic_bench_frame())
    driver = BenchCameraDriver(
        device_id="smartwatch-bench",
        frame_source=source,
        calibration=cal,
        settle_delay_s=0.0,
    )

    ctx = ArtemisContext(
        device=DeviceContext(
            mobile_platform=DevicePlatform.SMARTWATCH_BENCH,
            device_id="smartwatch-bench",
            device_width=400,
            device_height=400,
        )
    )
    ctx._active_driver = driver
    controller = UnifiedMobileController(ctx)

    received: list[PhysicalActionIntent] = []

    def _confirm(intent: PhysicalActionIntent) -> str:
        received.append(intent)
        return "confirm"

    transport = HumanBenchTransport(
        show_window=False,
        post_confirm_delay_s=0.0,
        confirm_callback=_confirm,
    )
    actuator = BenchSmartwatchActuator(ctx, controller=controller, transport=transport)

    # Must satisfy the strict MCP action manifest contract.
    validate_actuator(actuator)
    caps = actuator.capabilities()
    assert {"click", "click_sequence", "long_press", "swipe", "wait_for_delay"} <= caps
    for forbidden in ("manage_app", "input_text", "press_key", "open_link", "wait_for_text"):
        assert forbidden not in caps

    server = build_action_server(actuator)
    session = ActionSession(server)
    await session.start()
    try:
        ctx.pending_action_hint = {
            "target_description": "Botao Wi-Fi",
            "rationale": "Ativar rede sem fio no relogio",
            "step_number": 2,
        }
        click_res = await session.call("click", {"target": [750, 250]})
        assert click_res.ok is True
        assert len(received) == 1
        assert received[0].point is not None
        assert received[0].point.x == 0.75
        assert received[0].point.y == 0.25
        assert received[0].target_description == "Botao Wi-Fi"
        assert received[0].rationale == "Ativar rede sem fio no relogio"
        assert received[0].step_number == 2

        swipe_res = await session.call(
            "swipe",
            {"start": [500, 800], "end": [500, 200], "duration_ms": 300},
        )
        assert swipe_res.ok is True
        assert received[-1].intent_type == ActionIntentType.SWIPE
        assert received[-1].point is not None and received[-1].point.y == 0.8
        assert received[-1].end_point is not None and received[-1].end_point.y == 0.2

        long_res = await session.call("long_press", {"target": [500, 500], "duration_ms": 1200})
        assert long_res.ok is True
        assert received[-1].intent_type == ActionIntentType.LONG_PRESS

        seq_res = await session.call(
            "click_sequence",
            {"sequence": [[200, 300], [800, 700]], "delay_ms": 80},
        )
        assert seq_res.ok is True
        assert received[-1].intent_type == ActionIntentType.TAP_SEQUENCE
        assert len(received[-1].points) == 2

        wait_res = await session.call("wait_for_delay", {"time_in_ms": 500})
        assert wait_res.ok is True
        assert received[-1].intent_type == ActionIntentType.WAIT

        obs = await session.observe(settle_ms=0)
        assert obs.ok is True
        assert obs.width == 400
        assert obs.height == 400
        assert obs.elements == []
    finally:
        await session.aclose()
        await actuator.aclose()
        await driver.disconnect()


@pytest.mark.asyncio
async def test_bench_mode_agent_init_and_factories_require_zero_adb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, cal_path = _make_calibration(tmp_path)
    img_path = tmp_path / "watch.png"
    cv2.imwrite(str(img_path), _make_synthetic_bench_frame())

    monkeypatch.setenv("ARTEMIS_DRIVER_BACKEND", "bench_camera")
    monkeypatch.setenv("ARTEMIS_ACTUATOR_BACKEND", "bench_human")
    monkeypatch.setenv("ARTEMIS_BENCH_CAMERA_SOURCE", str(img_path))
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(cal_path))
    monkeypatch.setenv("ARTEMIS_BENCH_PREVIEW", "false")
    monkeypatch.setenv("ARTEMIS_FAKE_LLM", "1")

    assert is_bench_vision_mode() is True
    assert is_vision_only_mode() is True
    assert is_non_invasive_mode() is True
    assert _awake_enabled() is False

    # Simulate an environment with NO adb executable installed at all.
    with patch("third_party.mobile_use.sdk.agent.which", return_value=None):
        agent = Agent()
        ok = await agent.init()
        assert ok is True
        assert agent._adb_client is None
        assert agent._ui_adb_client is None
        assert agent._device_context.mobile_platform == DevicePlatform.SMARTWATCH_BENCH
        assert agent._device_context.device_width == 400
        assert agent._device_context.device_height == 400

        ctx = ArtemisContext(device=agent._device_context)
        driver = create_driver(ctx)
        assert isinstance(driver, BenchCameraDriver)
        ctx._active_driver = driver
        actuator = create_actuator(ctx)
        assert isinstance(actuator, BenchSmartwatchActuator)
        assert isinstance(actuator.transport, HumanBenchTransport)

        await agent.clean()

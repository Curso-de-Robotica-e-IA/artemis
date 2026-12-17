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

"""Hermetic unit tests for ADB-free Smartwatch Bench mode in Admin Console & Web HITL."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient
import numpy as np
import pytest

from apps.admin_console.routers import tasks as tasks_router
from apps.admin_console.server import app
from apps.admin_console.services import bench_readiness_service
from apps.admin_console.services.task_queue_service import task_queue_service
from artemis.core.diagnostics.schema import ProbeCategory, ProbeResult, ProbeStatus
from artemis.runtime import AdbEndpoint, AdbTarget
from artemis.vision_bench.calibration import BenchCalibration, BenchROIExtractor
from artemis.vision_bench.camera import StaticImageSource
from artemis.vision_bench.intents import ActionIntentType, NormalizedPoint, PhysicalActionIntent
from artemis.vision_bench.web_hitl import BenchRunStore, WebHumanBenchTransport


def _write_sample_calibration(path: Path, *, camera_source: str = "1") -> BenchCalibration:
    cal = BenchCalibration(
        camera_source=camera_source,
        screen_shape="rect",
        source_quad=[[0.0, 0.0], [319.0, 0.0], [319.0, 239.0], [0.0, 239.0]],
        output_width=320,
        output_height=240,
        camera_frame_size=(320, 240),
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        laplacian_baseline=1850.0,
        camera_backend="auto",
    )
    cal.save(path)
    return cal


def _make_textured_frame(width: int = 320, height: int = 240) -> np.ndarray:
    """Produces a deterministic high-contrast BGR frame with non-zero Laplacian variance."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[30:210, 40:280] = (230, 230, 230)
    frame[60:180, 80:240] = (25, 90, 210)
    frame[90:150, 110:210] = (240, 240, 240)
    return frame


def _mock_base_probes(monkeypatch: pytest.MonkeyPatch, *, creds_ok: bool = True) -> None:
    async def _ok_python(self) -> ProbeResult:
        return ProbeResult(
            id="python_runtime",
            category=ProbeCategory.RUNTIME,
            title="Python Runtime",
            status=ProbeStatus.PASS,
            is_blocker=True,
            summary="Python 3.12",
            description="OK",
        )

    async def _ok_config(self) -> ProbeResult:
        return ProbeResult(
            id="system_config",
            category=ProbeCategory.RUNTIME,
            title="System Configuration",
            status=ProbeStatus.PASS,
            is_blocker=True,
            summary="Config Valid",
            description="OK",
        )

    async def _creds(self) -> ProbeResult:
        return ProbeResult(
            id="gemini_api_key",
            category=ProbeCategory.CREDENTIALS,
            title="Multimodal LLM API Key",
            status=ProbeStatus.PASS if creds_ok else ProbeStatus.FAIL,
            is_blocker=True,
            summary="Active (Gemini)" if creds_ok else "Key Missing",
            description="OK" if creds_ok else "Missing key",
        )

    async def _ocr(self) -> ProbeResult:
        return ProbeResult(
            id="vision_ocr_key",
            category=ProbeCategory.CREDENTIALS,
            title="Vision OCR API Key (Optional)",
            status=ProbeStatus.PASS,
            is_blocker=False,
            summary="Optional",
            description="Optional",
        )

    monkeypatch.setattr(bench_readiness_service.PythonRuntimeProbe, "probe", _ok_python)
    monkeypatch.setattr(bench_readiness_service.SystemConfigProbe, "probe", _ok_config)
    monkeypatch.setattr(bench_readiness_service.LLMCredentialsProbe, "probe", _creds)
    monkeypatch.setattr(bench_readiness_service.VisionOCRProbe, "probe", _ocr)


@pytest.mark.asyncio
async def test_readiness_smartwatch_bench_passes_without_any_adb_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """mode=smartwatch_bench succeeds with zero ADB devices when credentials, calibration & camera pass."""
    cal_path = tmp_path / "bench_calibration.json"
    _write_sample_calibration(cal_path, camera_source="1")
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(cal_path))
    bench_readiness_service.clear_bench_camera_probe_cache()
    _mock_base_probes(monkeypatch, creds_ok=True)

    # Ensure Android ADB readiness engine is NEVER invoked in smartwatch_bench mode.
    def _adb_must_not_run(*args, **kwargs):
        raise AssertionError("ADB readiness engine must not run in smartwatch_bench mode")

    from apps.admin_console.routers import system as system_router

    monkeypatch.setattr(system_router.readiness_engine, "run_all", _adb_must_not_run)
    monkeypatch.setattr(
        bench_readiness_service,
        "probe_bench_camera_availability",
        AsyncMock(
            return_value=(
                True,
                "Câmera USB índice 1 pronta (DSHOW, 960x540).",
                {"camera_source": "1", "backend": "dshow", "frame_width": 960, "frame_height": 540},
            )
        ),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get("/api/system/readiness", params={"mode": "smartwatch_bench"})

    assert res.status_code == 200
    data = res.json()
    assert data["overall_ready"] is True
    assert data["blocker_count"] == data["passed_blocker_count"]
    probe_ids = {p["id"] for p in data["probes"]}
    assert "android_adb" not in probe_ids
    assert "bench_calibration" in probe_ids
    assert "bench_camera" in probe_ids
    assert data["active_device"]["serial"] == "smartwatch-bench"
    assert "Camera 1" in data["active_device"]["model"]


@pytest.mark.asyncio
async def test_readiness_smartwatch_bench_fails_when_calibration_or_camera_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    missing_cal = tmp_path / "does_not_exist.json"
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(missing_cal))
    bench_readiness_service.clear_bench_camera_probe_cache()
    _mock_base_probes(monkeypatch, creds_ok=True)
    monkeypatch.setattr(
        bench_readiness_service,
        "probe_bench_camera_availability",
        AsyncMock(
            return_value=(
                False,
                "Câmera '1' indisponível.",
                {"camera_source": "1", "backend": "auto"},
            )
        ),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get("/api/system/readiness", params={"target": "bench"})

    assert res.status_code == 200
    data = res.json()
    assert data["overall_ready"] is False
    probes = {p["id"]: p for p in data["probes"]}
    assert probes["bench_calibration"]["status"] == "fail"
    assert probes["bench_camera"]["status"] == "fail"
    assert data["active_device"] is None


@pytest.mark.asyncio
async def test_run_defaults_selects_smartwatch_bench_when_calibration_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cal_path = tmp_path / "bench_calibration.json"
    _write_sample_calibration(cal_path, camera_source="1")
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(cal_path))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get("/api/run/defaults")

    assert res.status_code == 200
    data = res.json()
    assert data["bench_calibrated"] is True
    assert data["default_execution_mode"] == "smartwatch_bench"
    assert data["bench_camera_source"] == "1"


@pytest.mark.asyncio
async def test_run_task_smartwatch_bench_uses_calibration_camera_index_without_adb(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """POST /api/run with execution_mode=smartwatch_bench skips ADB probes & passes camera_index=1."""
    cal_path = tmp_path / "bench_calibration.json"
    _write_sample_calibration(cal_path, camera_source="1")
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(cal_path))
    monkeypatch.setenv("ARTEMIS_BENCH_RUNS_DIR", str(tmp_path / "bench_runs"))

    adb_probe_mock = AsyncMock(side_effect=AssertionError("ADB probe must not run for bench mode"))
    validate_serial_mock = AsyncMock(
        side_effect=AssertionError("ADB serial validation must not run for bench mode")
    )
    disconnect_called: list[bool] = []

    def _fake_disconnect() -> dict[str, object]:
        disconnect_called.append(True)
        return {"connected": False}

    enqueue_mock = AsyncMock(
        return_value={
            "status": "started",
            "execution_mode": "smartwatch_bench",
            "tasks": [{"session_id": "bench-sess-001", "status": "pending"}],
            "enqueued_count": 1,
            "total_queued": 1,
        }
    )

    monkeypatch.setattr(tasks_router.readiness_engine, "run_device_submission_probe", adb_probe_mock)
    monkeypatch.setattr(
        tasks_router.device_pool, "validate_explicit_serial_async", validate_serial_mock
    )
    monkeypatch.setattr(tasks_router.bench_camera_service, "disconnect", _fake_disconnect)
    monkeypatch.setattr(tasks_router.task_queue_service, "enqueue_tasks", enqueue_mock)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.post(
            "/api/run",
            json={
                "goal": "Ler o horário e o nível de bateria no smartwatch",
                "profile": "flash",
                "execution_mode": "smartwatch_bench",
            },
        )

    assert res.status_code == 200
    assert res.json()["execution_mode"] == "smartwatch_bench"
    assert disconnect_called == [True]
    adb_probe_mock.assert_not_awaited()
    validate_serial_mock.assert_not_awaited()
    enqueue_mock.assert_awaited_once()
    _, kwargs = enqueue_mock.call_args
    assert kwargs["execution_mode"] == "smartwatch_bench"
    assert kwargs["device_serial"] == "smartwatch-bench"
    assert kwargs["bench_camera_source"] == "1"
    assert kwargs["bench_calibration_path"] == str(cal_path)
    assert kwargs["bench_laplacian_baseline"] == 1850.0


def test_build_worker_invocation_sets_bench_environment_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    runs_dir = tmp_path / "bench_runs"
    monkeypatch.setenv("ARTEMIS_BENCH_RUNS_DIR", str(runs_dir))
    cal_path = tmp_path / "bench_calibration.json"

    task_item = {
        "session_id": "bench-worker-1",
        "goal": "Abrir configurações no smartwatch",
        "profile": "flash",
        "device_serial": "smartwatch-bench",
        "execution_mode": "smartwatch_bench",
        "bench_camera_source": "1",
        "bench_calibration_path": str(cal_path),
        "ingress": "frontend",
    }
    target = AdbTarget(endpoint=AdbEndpoint(host="127.0.0.1", port=5037), serial="smartwatch-bench")
    cmd, env = task_queue_service._build_worker_invocation(
        task_item,
        "bench-worker-1",
        "bench-worker-1",
        task_item["goal"],
        "flash",
        target,
    )

    assert "artemis.main" in cmd
    assert env["ARTEMIS_DRIVER_BACKEND"] == "bench_camera"
    assert env["ARTEMIS_ACTUATOR_BACKEND"] == "bench_web_human"
    assert env["ARTEMIS_BENCH_WEB_HITL"] == "1"
    assert env["VISION_ONLY_MODE"] == "true"
    assert env["ARTEMIS_BENCH_CAMERA_SOURCE"] == "1"
    assert env["ARTEMIS_BENCH_CALIBRATION_PATH"] == str(cal_path)
    assert env["ARTEMIS_BENCH_PREVIEW"] == "false"
    assert env["ARTEMIS_BENCH_RUNS_DIR"] == str(runs_dir)


@pytest.mark.asyncio
async def test_web_hitl_confirmation_flow_via_api_and_metrics_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Simulates a smartwatch_bench HITL step confirmed via HTTP API and verifies logs/bench_runs."""
    runs_dir = tmp_path / "bench_runs"
    monkeypatch.setenv("ARTEMIS_BENCH_RUNS_DIR", str(runs_dir))
    cal_path = tmp_path / "bench_calibration.json"
    cal = _write_sample_calibration(cal_path, camera_source="1")

    session_id = "bench-hitl-e2e-001"
    store = BenchRunStore(session_id, runs_dir=runs_dir)
    store.initialize(
        goal="Tocar no ícone de bateria do smartwatch",
        camera_source="1",
        calibration_path=str(cal_path),
        laplacian_baseline=cal.laplacian_baseline,
    )

    frame = _make_textured_frame()
    source = StaticImageSource([frame, frame, frame])
    extractor = BenchROIExtractor(cal)
    transport = WebHumanBenchTransport(
        session_id=session_id,
        frame_source=source,
        roi_extractor=extractor,
        runs_dir=runs_dir,
        post_confirm_delay_s=0.0,
        poll_interval_s=0.02,
        frame_refresh_interval_s=0.1,
    )

    intent = PhysicalActionIntent(
        intent_type=ActionIntentType.TAP,
        point=NormalizedPoint(x=0.5, y=0.5),
        target_description="Ícone de Bateria",
        rationale="Abrir detalhes de bateria no mostrador.",
        step_number=1,
    )

    dispatch_task = asyncio.create_task(transport.dispatch(intent))

    # Wait until the HITL state machine enters waiting_human.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        hitl_state = None
        for _ in range(50):
            state_res = await ac.get(f"/api/bench/runs/{session_id}/state")
            assert state_res.status_code == 200
            hitl_state = state_res.json()
            if hitl_state.get("status") == "waiting_human" and hitl_state.get("pending_action"):
                break
            await asyncio.sleep(0.02)

        assert hitl_state is not None
        assert hitl_state["status"] == "waiting_human"
        assert hitl_state["pending_action"]["intent_type"] == "TAP"
        assert "TOQUE" in hitl_state["pending_action"]["instruction_pt"]
        assert hitl_state["laplacian_variance"] > 0.0

        # Live overlay JPEG must be served cleanly.
        frame_res = await ac.get(
            f"/api/bench/runs/{session_id}/frame", params={"overlay": "true"}
        )
        assert frame_res.status_code == 200
        assert frame_res.headers["content-type"] == "image/jpeg"
        assert frame_res.content[:2] == b"\xff\xd8"

        # Operator clicks "Confirmar Toque / Próximo Passo" in Web UI.
        confirm_res = await ac.post(
            f"/api/bench/runs/{session_id}/confirm",
            json={
                "decision": "confirm",
                "action_id": hitl_state["pending_action"]["action_id"],
                "note": "Toque executado sem obstrução.",
            },
        )
        assert confirm_res.status_code == 200
        assert confirm_res.json()["status"] == "accepted"

        dispatch_result = await asyncio.wait_for(dispatch_task, timeout=5.0)
        assert dispatch_result.ok is True
        assert dispatch_result.aborted is False
        assert dispatch_result.skipped is False

        # Finalize run with oracle verdict and inspect persisted metrics.
        store.finalize_run(oracle_verdict="completed", summary="Bateria lida com sucesso (84%).")
        metrics_res = await ac.get(f"/api/bench/runs/{session_id}/metrics")
        assert metrics_res.status_code == 200
        metrics = metrics_res.json()

    assert metrics["oracle_verdict"] == "completed"
    assert metrics["oracle_summary"] == "Bateria lida com sucesso (84%)."
    assert len(metrics["steps"]) == 1
    step = metrics["steps"][0]
    assert step["decision"] == "confirm"
    assert step["system_latency_s"] >= 0.0
    assert step["human_latency_s"] >= 0.0
    assert step["pre_laplacian_variance"] > 0.0
    assert step["post_laplacian_variance"] > 0.0
    assert step["pre_image"] is not None
    assert step["overlay_image"] is not None
    assert step["post_image"] is not None
    assert (runs_dir / session_id / step["pre_image"]).is_file()
    assert (runs_dir / session_id / step["overlay_image"]).is_file()
    assert (runs_dir / session_id / step["post_image"]).is_file()
    assert (runs_dir / session_id / "steps.jsonl").is_file()


@pytest.mark.asyncio
async def test_web_hitl_rotates_and_crops_frame_upright_without_top_left_padding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """When rotation_deg=90 is saved, live HITL ROI frames are served upright without black borders."""
    import cv2

    runs_dir = tmp_path / "bench_runs"
    monkeypatch.setenv("ARTEMIS_BENCH_RUNS_DIR", str(runs_dir))
    cal_path = tmp_path / "bench_calibration.json"
    cal = BenchCalibration.full_frame_fallback(640, 360, camera_source="1").with_rotation(
        90, raw_frame_size=(640, 360)
    )
    cal.save(cal_path)

    session_id = "bench-hitl-rot-90"
    store = BenchRunStore(session_id, runs_dir=runs_dir)
    store.initialize(
        goal="Verificar orientação em pé do smartwatch",
        camera_source="1",
        calibration_path=str(cal_path),
    )

    landscape = np.full((360, 640, 3), 175, dtype=np.uint8)
    landscape[0:40, 0:40] = (0, 0, 255)  # Raw top-left red -> moves to top-right at 90 CW
    extractor = BenchROIExtractor(cal)
    roi = extractor.extract(landscape)
    assert roi.shape == (640, 360, 3)

    store.record_observation(roi, laplacian_variance=220.0)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get(f"/api/bench/runs/{session_id}/frame", params={"overlay": "false"})

    assert res.status_code == 200
    decoded = cv2.imdecode(np.frombuffer(res.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (640, 360, 3)
    assert int(decoded.mean()) > 120
    assert int(decoded[:, -10:].mean()) > 120
    # Confirm raw top-left red marker rotated to top-right
    assert decoded[10, -10, 2] > 200 and decoded[10, -10, 0] < 40

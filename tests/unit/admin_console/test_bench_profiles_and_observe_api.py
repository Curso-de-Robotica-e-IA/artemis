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

"""Hermetic unit tests for Multi-DUT bench profile switching, 4-point calibration, and /api/bench/observe."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
from httpx import ASGITransport, AsyncClient
import numpy as np
import pytest

from apps.admin_console.routers import (
    bench_camera as bench_camera_router,
    bench_observe as bench_observe_router,
    tasks as tasks_router,
)
from apps.admin_console.server import app
from apps.admin_console.services.bench_camera_service import BenchCameraService
from artemis.vision_bench.calibration import BenchCalibration


def _make_sample_frame(width: int = 960, height: int = 540) -> np.ndarray:
    frame = np.full((height, width, 3), 28, dtype=np.uint8)
    cv2.rectangle(frame, (120, 60), (840, 480), (235, 235, 240), -1)
    cv2.putText(frame, "iOS 09:41", (250, 290), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    return frame


class _StubCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame.copy()
        self._opened = True
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(frame.shape[1]),
            cv2.CAP_PROP_FRAME_HEIGHT: float(frame.shape[0]),
            cv2.CAP_PROP_AUTOFOCUS: 0.0,
            cv2.CAP_PROP_FOCUS: 30.0,
            cv2.CAP_PROP_EXPOSURE: -7.0,
            cv2.CAP_PROP_BRIGHTNESS: 128.0,
        }

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray]:
        return (True, self._frame.copy()) if self._opened else (False, np.empty((0, 0, 3), np.uint8))

    def get(self, prop_id: int) -> float:
        return float(self.props.get(prop_id, -1.0))

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = float(value)
        return True

    def release(self) -> None:
        self._opened = False


@pytest.mark.asyncio
async def test_bench_profiles_switch_calibrate_and_observe_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ARTEMIS_BENCH_CALIBRATION_PATH", raising=False)
    monkeypatch.delenv("ARTEMIS_BENCH_PROFILE", raising=False)
    monkeypatch.setenv("ARTEMIS_FAKE_LLM", "1")
    monkeypatch.setenv("ARTEMIS_BENCH_RUNS_DIR", str(tmp_path / "bench_runs"))

    legacy_path = tmp_path / "bench_calibration.json"
    legacy_cal = BenchCalibration(
        camera_source="1",
        screen_shape="rect",
        source_quad=[[0.0, 0.0], [539.0, 0.0], [539.0, 959.0], [0.0, 959.0]],
        output_width=540,
        output_height=960,
        rotation_deg=270,
        camera_frame_size=(540, 960),
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        brightness=128.0,
        laplacian_baseline=536.11,
        camera_backend="auto",
    )
    legacy_cal.save(legacy_path)
    legacy_bytes_before = legacy_path.read_bytes()

    profiles_dir = tmp_path / "bench_profiles"
    service = BenchCameraService(
        profiles_dir=profiles_dir,
        legacy_calibration_path=legacy_path,
    )
    monkeypatch.setattr(bench_camera_router, "bench_camera_service", service)
    monkeypatch.setattr(bench_observe_router, "bench_camera_service", service)
    monkeypatch.setattr(tasks_router, "bench_camera_service", service)

    fake_cap = _StubCapture(_make_sample_frame())

    with patch("artemis.vision_bench.camera.cv2.VideoCapture", return_value=fake_cap):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
            # 1. List profiles and verify built-ins exist.
            r_list = await ac.get("/api/bench/profiles")
            assert r_list.status_code == 200
            profile_ids = {p["profile_id"] for p in r_list.json()["profiles"]}
            assert {"smartwatch", "ios_iphone"} <= profile_ids

            # 2. Switch active profile to ios_iphone and connect camera.
            r_sel = await ac.post("/api/bench/profiles/select", json={"profile_id": "ios_iphone"})
            assert r_sel.status_code == 200
            assert r_sel.json()["active_profile"] == "ios_iphone"
            assert r_sel.json()["calibration"]["device_type"] == "ios"

            r_conn = await ac.post("/api/bench/camera/connect", json={"camera_source": "1"})
            assert r_conn.status_code == 200
            assert r_conn.json()["connected"] is True

            # 3. Calibrate 4-point vertical portrait homography on ios_iphone.
            r_cal = await ac.post(
                "/api/bench/camera/calibrate",
                json={
                    "points": [[100, 120], [420, 120], [420, 820], [100, 820]],
                    "screen_shape": "rect",
                    "target_long_side": 768,
                },
            )
            assert r_cal.status_code == 200
            cal_summary = r_cal.json()["calibration"]
            assert cal_summary["has_homography"] is True
            assert cal_summary["output_height"] == 768
            assert cal_summary["output_height"] > cal_summary["output_width"]

            # 4. Run single-shot visual observation (/api/bench/observe) + image fetch + audit.
            r_obs = await ac.post(
                "/api/bench/observe",
                json={"prompt": "Descreva a tela do iPhone", "profile_id": "ios_iphone"},
            )
            assert r_obs.status_code == 200
            obs = r_obs.json()
            assert obs["dut_profile"] == "ios_iphone"
            assert obs["human_audit"] == "PENDING"
            assert obs["laplacian_var"] > 0.0
            assert obs["image_payload_kb"] > 0.0
            assert obs["image_rect_url"].startswith("/api/bench/observe/")

            r_img = await ac.get(obs["image_rect_url"])
            assert r_img.status_code == 200
            assert r_img.headers["content-type"] == "image/png"
            assert r_img.content.startswith(b"\x89PNG")

            r_audit = await ac.patch(
                f"/api/bench/observe/{obs['run_id']}/audit",
                json={"human_audit": "ACCURATE", "human_audit_note": "Leitura perfeita"},
            )
            assert r_audit.status_code == 200
            assert r_audit.json()["human_audit"] == "ACCURATE"
            assert r_audit.json()["human_audit_note"] == "Leitura perfeita"

            r_hist = await ac.get("/api/bench/observe/history", params={"profile_id": "ios_iphone"})
            assert r_hist.status_code == 200
            assert r_hist.json()["count"] == 1
            assert r_hist.json()["records"][0]["human_audit"] == "ACCURATE"

            # 5. Also verify POST /api/run with execution_mode='observe_only'.
            r_run_obs = await ac.post(
                "/api/run",
                json={
                    "goal": "Descrever tela sem toque",
                    "execution_mode": "observe_only",
                    "dut_profile": "ios_iphone",
                },
            )
            assert r_run_obs.status_code == 200
            assert r_run_obs.json()["execution_mode"] == "observe_only"
            assert r_run_obs.json()["observation"]["dut_profile"] == "ios_iphone"

            # 6. Create a custom profile via API.
            r_new = await ac.post(
                "/api/bench/profiles",
                json={
                    "profile_id": "rpi_ihm",
                    "display_name": "Raspberry Pi IHM",
                    "device_type": "generic_screen",
                    "camera_source": "1",
                    "activate": False,
                },
            )
            assert r_new.status_code == 200
            assert r_new.json()["profile_id"] == "rpi_ihm"

            await ac.post("/api/bench/camera/disconnect")

    # Legacy config/bench_calibration.json must remain byte-for-byte untouched!
    assert legacy_path.read_bytes() == legacy_bytes_before

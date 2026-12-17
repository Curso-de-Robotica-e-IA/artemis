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

"""Hermetic unit tests for Multi-DUT bench profiles and single-shot visual observation logging."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from artemis.vision_bench.calibration import BenchCalibration
from artemis.vision_bench.observer import (
    CSV_COLUMNS,
    encode_vlm_jpeg,
    find_observation_record,
    list_observation_records,
    run_bench_observation,
    update_observation_audit,
)
from artemis.vision_bench.profiles import (
    BenchProfileManager,
    build_bench_vision_notice,
    describe_dut_context,
)


def _write_legacy_smartwatch_calibration(path: Path) -> bytes:
    cal = BenchCalibration(
        camera_source="1",
        screen_shape="rect",
        source_quad=[[10.0, 20.0], [310.0, 20.0], [310.0, 420.0], [10.0, 420.0]],
        output_width=300,
        output_height=400,
        rotation_deg=270,
        camera_frame_size=(540, 960),
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        brightness=128.0,
        laplacian_baseline=536.11,
        camera_backend="auto",
    )
    cal.save(path)
    return path.read_bytes()


def _make_portrait_iphone_frame(width: int = 450, height: int = 960) -> np.ndarray:
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.putText(frame, "09:41", (95, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (245, 245, 245), 5)
    cv2.putText(frame, "88%", (340, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 230, 120), 2)
    cv2.rectangle(frame, (30, 320), (420, 460), (220, 220, 230), 2)
    return frame


def test_multi_dut_profiles_preserve_legacy_calibration_and_switch_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ARTEMIS_BENCH_CALIBRATION_PATH", raising=False)
    monkeypatch.delenv("ARTEMIS_BENCH_PROFILE", raising=False)

    legacy_path = tmp_path / "bench_calibration.json"
    profiles_dir = tmp_path / "bench_profiles"
    legacy_bytes_before = _write_legacy_smartwatch_calibration(legacy_path)

    mgr = BenchProfileManager(
        profiles_dir=profiles_dir,
        legacy_calibration_path=legacy_path,
    )
    mgr.ensure_builtin_profiles()

    # Legacy file must never be overwritten or altered.
    assert legacy_path.read_bytes() == legacy_bytes_before

    # Smartwatch profile inherits the legacy calibration settings independently.
    sw_id, sw_cal, sw_path = mgr.load_profile("smartwatch")
    assert sw_id == "smartwatch"
    assert sw_path.parent == profiles_dir
    assert sw_cal.laplacian_baseline == 536.11
    assert sw_cal.device_type == "smartwatch"
    assert sw_cal.source_quad == [[10.0, 20.0], [310.0, 20.0], [310.0, 420.0], [10.0, 420.0]]

    # Switch to ios_iphone and persist independent optics/rotation.
    ios_cal = mgr.set_active_profile("ios_iphone")
    assert mgr.get_active_profile_id() == "ios_iphone"
    assert ios_cal.device_type == "ios"
    assert ios_cal.display_name == "iOS / iPhone"

    updated_ios = ios_cal.model_copy(update={"exposure": -5.5, "laplacian_baseline": 812.3})
    mgr.save_profile(updated_ios, profile_id="ios_iphone")

    # Create a custom future DUT profile without changing any code.
    esp_cal, esp_path = mgr.create_profile(
        profile_id="esp32_tft",
        display_name="ESP32 TFT 2.8",
        device_type="generic_screen",
        camera_source="1",
        rotation_deg=90,
        output_width=320,
        output_height=240,
        activate=False,
    )
    assert esp_path.is_file()
    assert esp_cal.device_type == "generic_screen"

    listed_ids = {p.profile_id for p in mgr.list_profiles()}
    assert {"smartwatch", "ios_iphone", "esp32_tft"} <= listed_ids

    # Active profile resolves ios_iphone, while smartwatch & legacy remain completely intact.
    resolved_cal, resolved_path, resolved_pid = mgr.resolve_calibration()
    assert resolved_pid == "ios_iphone"
    assert resolved_cal is not None
    assert resolved_cal.exposure == -5.5
    assert resolved_path == profiles_dir / "ios_iphone.json"

    _, sw_reloaded, _ = mgr.load_profile("smartwatch")
    assert sw_reloaded.exposure == -7.0
    assert sw_reloaded.laplacian_baseline == 536.11
    assert legacy_path.read_bytes() == legacy_bytes_before


def test_legacy_calibration_env_override_takes_precedence_for_backwards_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_path = tmp_path / "bench_calibration.json"
    _write_legacy_smartwatch_calibration(legacy_path)
    monkeypatch.setenv("ARTEMIS_BENCH_CALIBRATION_PATH", str(legacy_path))

    mgr = BenchProfileManager(
        profiles_dir=tmp_path / "bench_profiles",
        legacy_calibration_path=legacy_path,
    )
    mgr.set_active_profile("ios_iphone")

    cal, resolved_path, _ = mgr.resolve_calibration()
    assert cal is not None
    assert resolved_path == legacy_path
    assert cal.laplacian_baseline == 536.11


def test_dynamic_bench_vision_notice_removes_smartwatch_bias_for_ios_and_observe_only() -> None:
    ios_cal = BenchCalibration.full_frame_fallback(360, 768, camera_source="1").model_copy(
        update={
            "profile_id": "ios_iphone",
            "display_name": "iOS / iPhone",
            "device_type": "ios",
        }
    )
    ctx_pt = describe_dut_context(ios_cal)
    assert "iOS" in ctx_pt
    assert "smartwatch" not in ctx_pt.lower()

    notice_interactive = build_bench_vision_notice(ios_cal, observe_only=False)
    assert "iOS" in notice_interactive
    assert "smartwatch" not in notice_interactive.lower()
    assert "watchface" not in notice_interactive.lower()

    notice_obs = build_bench_vision_notice(ios_cal, observe_only=True)
    assert "Do NOT attempt taps, swipes" in notice_obs
    assert "iOS" in notice_obs


def test_observe_pipeline_saves_png_jpeg_json_csv_and_updates_human_audit(
    tmp_path: Path,
) -> None:
    raw_frame = _make_portrait_iphone_frame(width=540, height=960)
    roi_frame = _make_portrait_iphone_frame(width=420, height=900)
    cal = BenchCalibration.full_frame_fallback(420, 900, camera_source="1").model_copy(
        update={
            "profile_id": "ios_iphone",
            "display_name": "iOS / iPhone",
            "device_type": "ios",
            "rotation_deg": 270,
            "exposure": -7.0,
            "brightness": 128.0,
            "laplacian_baseline": 300.0,
        }
    )

    # Verify optimized JPEG scales longest side down cleanly <= 720px.
    jpg_bytes, (vw, vh) = encode_vlm_jpeg(roi_frame, max_long_side=720)
    assert jpg_bytes.startswith(b"\xff\xd8")
    assert max(vw, vh) == 720
    assert vh > vw

    seen_prompts: list[str] = []

    def _fake_vlm(payload: bytes, full_prompt: str) -> tuple[str, str, str]:
        assert payload.startswith(b"\xff\xd8")
        seen_prompts.append(full_prompt)
        return (
            "1. Tela de Bloqueio iOS\n2. Hora 09:41, bateria 88%\n3. Imagem nítida sem reflexos.",
            "google",
            "gemini-3.5-flash-lite",
        )

    runs_dir = tmp_path / "bench_runs"
    rec = run_bench_observation(
        prompt="Leia hora e bateria na tela do iPhone",
        profile_id="ios_iphone",
        calibration=cal,
        runs_dir=runs_dir,
        frames_provider=lambda: (raw_frame, roi_frame),
        vlm_caller=_fake_vlm,
    )

    assert rec.dut_profile == "ios_iphone"
    assert rec.provider == "google"
    assert rec.model_name == "gemini-3.5-flash-lite"
    assert rec.laplacian_var > 0.0
    assert rec.image_payload_kb > 0.0
    assert rec.human_audit == "PENDING"
    assert "09:41" in rec.vlm_response_text
    assert Path(rec.image_raw_path).is_file()
    assert Path(rec.image_rect_path).is_file()
    assert "iOS" in seen_prompts[0]
    assert "smartwatch" not in seen_prompts[0].lower()

    # Verify session_log.json and observations.csv exist with expected schema.
    session_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(session_dirs) == 1
    assert session_dirs[0].name.endswith("_ios_iphone")

    json_log = json.loads((session_dirs[0] / "session_log.json").read_text(encoding="utf-8"))
    assert len(json_log["records"]) == 1
    assert json_log["records"][0]["run_id"] == rec.run_id

    with (session_dirs[0] / "observations.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["human_audit"] == "PENDING"

    # Update human audit and confirm both JSON & CSV reflect the update atomically.
    audited = update_observation_audit(
        rec.run_id,
        human_audit="ACCURATE",
        human_audit_note="Hora e bateria conferem com o iPhone físico.",
        runs_dir=runs_dir,
    )
    assert audited.human_audit == "ACCURATE"
    assert audited.human_audit_note == "Hora e bateria conferem com o iPhone físico."

    found = find_observation_record(rec.run_id, runs_dir=runs_dir)
    assert found is not None
    assert found[0].human_audit == "ACCURATE"

    history = list_observation_records(profile_id="ios_iphone", runs_dir=runs_dir)
    assert len(history) == 1
    assert history[0].human_audit == "ACCURATE"

    with (session_dirs[0] / "observations.csv").open("r", encoding="utf-8", newline="") as fh:
        rows_after = list(csv.DictReader(fh))
    assert rows_after[0]["human_audit"] == "ACCURATE"
    assert rows_after[0]["human_audit_note"] == "Hora e bateria conferem com o iPhone físico."

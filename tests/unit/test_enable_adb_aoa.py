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

"""Hermetic unit tests for scripts/enable_adb_aoa.py."""

from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image
import pytest

from scripts import enable_adb_aoa as bootstrap


def _tiny_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 260), color=(20, 40, 80)).save(buf, format="JPEG")
    return buf.getvalue()


def test_parse_adb_devices_output() -> None:
    sample = (
        "List of devices attached\n"
        "AAA111\tunauthorized\n"
        "BBB222\tdevice\n"
        "CCC333\toffline\n"
    )
    assert bootstrap.parse_adb_devices_output(sample) == bootstrap.AdbDeviceStatus(
        state="device", serial="BBB222"
    )
    assert bootstrap.parse_adb_devices_output(sample, serial="AAA111") == (
        bootstrap.AdbDeviceStatus(state="unauthorized", serial="AAA111")
    )
    assert bootstrap.parse_adb_devices_output(sample, serial="MISSING") == (
        bootstrap.AdbDeviceStatus(state="missing", serial="MISSING")
    )
    assert bootstrap.parse_adb_devices_output("List of devices attached\n") == (
        bootstrap.AdbDeviceStatus(state="missing", serial=None)
    )


def test_run_bootstrap_exits_immediately_when_adb_already_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap,
        "query_adb_status",
        lambda **_kw: bootstrap.AdbDeviceStatus(state="device", serial="N3KN4M0112"),
    )
    monkeypatch.setattr(
        bootstrap,
        "_create_llm",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("LLM should not be initialized")),
    )
    args = bootstrap.build_parser().parse_args(["--serial", "N3KN4M0112"])
    assert asyncio.run(bootstrap.run_bootstrap(args)) == 0


def test_run_bootstrap_enables_and_authorizes_adb(monkeypatch: pytest.MonkeyPatch) -> None:
    adb_states = iter(
        [
            bootstrap.AdbDeviceStatus(state="missing", serial="N3KN4M0112"),  # initial
            bootstrap.AdbDeviceStatus(state="missing", serial="N3KN4M0112"),  # step 1 check
            bootstrap.AdbDeviceStatus(state="unauthorized", serial="N3KN4M0112"),  # post-tap1
            bootstrap.AdbDeviceStatus(state="unauthorized", serial="N3KN4M0112"),  # step 2 check
            bootstrap.AdbDeviceStatus(state="device", serial="N3KN4M0112"),  # post-tap2
        ]
    )
    monkeypatch.setattr(bootstrap, "query_adb_status", lambda **_kw: next(adb_states))

    async def _fake_capture() -> tuple[bytes, tuple[int, int]]:
        return _tiny_jpeg_bytes(), (120, 260)

    monkeypatch.setattr(bootstrap, "capture_screen_bytes", _fake_capture)
    monkeypatch.setattr(bootstrap.touch_api_server, "close_physical_camera", lambda: None)

    recorded_actions: list[tuple[str, int, int]] = []

    class FakeAoa:
        def __init__(self, **_kw: object) -> None:
            self.closed = False

        def connect(self):
            return SimpleNamespace(
                serial="N3KN4M0112",
                display_name=lambda: "motorola moto g - 2025",
            )

        def tap(self, x: int, y: int) -> None:
            recorded_actions.append(("tap", x, y))

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(bootstrap, "AoaHidController", FakeAoa)

    seen_prompts: list[str] = []
    llm_replies = iter(
        [
            json.dumps({"action": "tap", "x": 800, "y": 300, "reason": "Enable USB debugging"}),
            json.dumps({"action": "tap", "x": 750, "y": 650, "reason": "Tap Allow popup"}),
        ]
    )

    class FakeLlm:
        async def ainvoke(self, messages):
            seen_prompts.append(messages[1].content[0]["text"])
            return SimpleNamespace(content=next(llm_replies))

    monkeypatch.setattr(bootstrap, "_create_llm", lambda **_kw: FakeLlm())

    args = bootstrap.build_parser().parse_args(
        ["--serial", "N3KN4M0112", "--settle-ms", "0", "--max-steps", "5"]
    )
    assert asyncio.run(bootstrap.run_bootstrap(args)) == 0
    assert recorded_actions == [("tap", 800, 300), ("tap", 750, 650)]
    assert "unauthorized" in seen_prompts[1]


def test_execute_aoa_action_validates_payload() -> None:
    aoa = MagicMock()
    decision = bootstrap.BootstrapAction(action="tap", reason="missing coords")
    with pytest.raises(ValueError, match="tap requires x and y"):
        bootstrap.execute_aoa_action(aoa, decision)

    swipe = bootstrap.BootstrapAction(
        action="swipe", x1=500, y1=800, x2=500, y2=200, duration_ms=300, reason="scroll"
    )
    summary = bootstrap.execute_aoa_action(aoa, swipe)
    assert "swipe(500, 800 -> 500, 200" in summary
    aoa.swipe.assert_called_once_with(500, 800, 500, 200, duration_ms=300)

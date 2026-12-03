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

"""Unit tests for device-targeted live screen streaming routes and service."""

import asyncio
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from apps.admin_console.core.state import state
from apps.admin_console.server import app
from apps.admin_console.services import device_stream_service as dss_mod
from apps.admin_console.services.device_stream_service import DeviceStreamService
from artemis.utils.screencap import PNG_SIGNATURE


class _DummyProc:
    """Async subprocess stub returning canned stdout per captured invocation."""

    def __init__(self, stdout: bytes, returncode: int = 0) -> None:
        self._stdout = stdout
        self.returncode = returncode
        self.killed = False

    async def communicate(self):
        return self._stdout, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode


@pytest.fixture(autouse=True)
def _clean_server_state(monkeypatch):
    orig_runs = dict(state.active_runs)
    orig_queue = list(state.queue_items)
    orig_connections = dict(state.active_connections)
    orig_active_sid = state.active_session_id
    state.active_runs.clear()
    state.queue_items.clear()
    state.active_connections.clear()
    state.active_session_id = None

    monkeypatch.setattr(dss_mod.DeviceExecutionLock, "get_active_owners", lambda: {})
    monkeypatch.setattr(dss_mod.DeviceExecutionLock, "get_queued_tasks", lambda: [])
    monkeypatch.setattr(dss_mod.session_repo, "get_session_by_id", lambda _sid: None)
    monkeypatch.setattr(dss_mod.session_repo, "get_video_recording_for_session", lambda _sid: None)
    monkeypatch.setattr(dss_mod.readiness_engine, "get_probe_target_serial", lambda: None)

    yield

    state.active_runs.clear()
    state.active_runs.update(orig_runs)
    state.queue_items[:] = orig_queue
    state.active_connections.clear()
    state.active_connections.update(orig_connections)
    state.active_session_id = orig_active_sid


@pytest.mark.asyncio
async def test_device_state_selects_explicit_wifi_serial_over_usb_first(monkeypatch):
    monkeypatch.setattr(
        dss_mod.device_stream_service,
        "list_connected_serials",
        lambda _endpoint=None: asyncio.sleep(0, result=["usb-001", "192.168.1.55:5555"]),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get(
            "/api/stream/device-state",
            params={"serial": "192.168.1.55:5555", "session_id": "wifi-sess"},
        )

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is True
    assert data["serial"] == "192.168.1.55:5555"
    assert "serial=192.168.1.55%3A5555" in data["live_stream_url"]
    assert "session_id=wifi-sess" in data["live_stream_url"]


@pytest.mark.asyncio
async def test_device_state_resolves_session_bound_wifi_serial(monkeypatch):
    state.active_runs["wifi-sess"] = {
        "process": None,
        "device_id": "192.168.1.55:5555",
        "goal": "Open Settings",
        "profile": "flash",
    }
    monkeypatch.setattr(
        dss_mod.device_stream_service,
        "list_connected_serials",
        lambda _endpoint=None: asyncio.sleep(0, result=["usb-001", "192.168.1.55:5555"]),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get("/api/stream/device-state", params={"session_id": "wifi-sess"})

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is True
    assert data["serial"] == "192.168.1.55:5555"
    assert "serial=192.168.1.55%3A5555" in data["live_stream_url"]


@pytest.mark.asyncio
async def test_device_state_explicit_disconnected_serial_does_not_fallback_to_usb(monkeypatch):
    monkeypatch.setattr(
        dss_mod.device_stream_service,
        "list_connected_serials",
        lambda _endpoint=None: asyncio.sleep(0, result=["usb-001"]),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get(
            "/api/stream/device-state",
            params={"serial": "192.168.1.55:5555"},
        )

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is False
    assert data["serial"] is None
    assert data["live_stream_url"] is None


@pytest.mark.asyncio
async def test_stream_service_falls_back_to_active_run_and_probe_target_before_first_adb_device(
    monkeypatch,
):
    service = DeviceStreamService()
    monkeypatch.setattr(
        service,
        "list_connected_serials",
        lambda _endpoint=None: asyncio.sleep(0, result=["usb-001", "192.168.1.55:5555"]),
    )

    # 1. Idle preferred serial selected in UI
    monkeypatch.setattr(
        dss_mod.readiness_engine, "get_probe_target_serial", lambda: "192.168.1.55:5555"
    )
    assert await service.get_device_serial() == "192.168.1.55:5555"

    # 2. Running task overrides idle preference
    state.active_session_id = "usb-run"
    state.queue_items.append(
        {"session_id": "usb-run", "device_serial": "usb-001", "status": "running"}
    )
    assert await service.get_device_serial() == "usb-001"


@pytest.mark.asyncio
async def test_stream_workers_are_isolated_per_serial_and_capture_with_target_flag(monkeypatch):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: "adb")
    monkeypatch.setattr(
        service,
        "list_connected_serials",
        lambda _endpoint=None: asyncio.sleep(0, result=["usb-001", "192.168.1.55:5555"]),
    )

    seen_commands: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **_kwargs):
        cmd_tuple = tuple(str(part) for part in cmd)
        seen_commands.append(cmd_tuple)
        if "-s" in cmd_tuple and "screencap" in cmd_tuple:
            serial_val = cmd_tuple[cmd_tuple.index("-s") + 1]
            payload = PNG_SIGNATURE + (f"PNG_{serial_val}_" + ("x" * 1100)).encode("utf-8")
            return _DummyProc(payload, returncode=0)
        if "dumpsys" in cmd_tuple:
            return _DummyProc(b"", returncode=0)
        return _DummyProc(b"", returncode=1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    wifi_gen = service.mjpeg_frame_generator(serial="192.168.1.55:5555", session_id="wifi-sess")
    usb_gen = service.mjpeg_frame_generator(serial="usb-001", session_id="usb-sess")

    wifi_chunk = await asyncio.wait_for(wifi_gen.__anext__(), timeout=2.0)
    usb_chunk = await asyncio.wait_for(usb_gen.__anext__(), timeout=2.0)

    await wifi_gen.aclose()
    await usb_gen.aclose()

    assert b"PNG_192.168.1.55:5555_" in wifi_chunk
    assert b"PNG_usb-001_" not in wifi_chunk
    assert b"PNG_usb-001_" in usb_chunk
    assert b"PNG_192.168.1.55:5555_" not in usb_chunk

    assert any(
        "-s" in cmd and cmd[cmd.index("-s") + 1] == "192.168.1.55:5555" and "screencap" in cmd
        for cmd in seen_commands
    )


@pytest.mark.asyncio
async def test_api_status_includes_top_level_device_serial_for_active_run(monkeypatch):
    from apps.admin_console.routers import tasks as tasks_router

    monkeypatch.setattr(tasks_router.task_queue_service, "ensure_worker_running", lambda: None)
    monkeypatch.setattr(
        tasks_router.DeviceExecutionLock,
        "get_active_owner",
        lambda: SimpleNamespace(
            session_id="wifi-sess",
            device_id="192.168.1.55:5555",
            description="Open Settings",
            pid=999999,
            ingress="frontend",
            acquired_at="2026-11-19T12:00:00Z",
        ),
    )
    monkeypatch.setattr(
        tasks_router.DeviceExecutionLock,
        "get_active_owners",
        lambda: {
            "192.168.1.55:5555": SimpleNamespace(
                session_id="wifi-sess",
                device_id="192.168.1.55:5555",
                description="Open Settings",
                pid=999999,
                ingress="frontend",
                acquired_at="2026-11-19T12:00:00Z",
            )
        },
    )
    monkeypatch.setattr(tasks_router.DeviceExecutionLock, "get_queued_tasks", lambda: [])

    state.active_session_id = "wifi-sess"
    state.active_runs["wifi-sess"] = {
        "process": SimpleNamespace(returncode=None, pid=999999),
        "device_id": "192.168.1.55:5555",
        "goal": "Open Settings",
        "profile": "flash",
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as ac:
        res = await ac.get("/api/status")

    assert res.status_code == 200
    payload = res.json()
    assert payload["session_id"] == "wifi-sess"
    assert payload["device_serial"] == "192.168.1.55:5555"


@pytest.mark.asyncio
async def test_mjpeg_generator_stops_and_releases_worker_on_client_disconnect(monkeypatch):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: None)
    monkeypatch.setattr(
        dss_mod.session_repo,
        "get_session_status",
        lambda _sid: "running",
    )

    disconnected = False

    class _FakeRequest:
        async def is_disconnected(self) -> bool:
            return disconnected

    gen = service.mjpeg_frame_generator(
        serial="usb-001",
        session_id="live-sess",
        request=_FakeRequest(),
    )

    async def _drain():
        chunks = []
        async for chunk in gen:
            chunks.append(chunk)
        return chunks

    task = asyncio.create_task(_drain())
    await asyncio.sleep(0.1)
    assert len(service._workers) == 1
    disconnected = True
    chunks = await asyncio.wait_for(task, timeout=2.0)
    assert chunks == []
    assert service._workers == {}


@pytest.mark.asyncio
async def test_mjpeg_generator_stops_when_scoped_session_reaches_terminal_status(monkeypatch):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: None)
    status_box = {"status": "running"}
    monkeypatch.setattr(
        dss_mod.session_repo,
        "get_session_status",
        lambda _sid: status_box["status"],
    )

    state.active_runs["sess-1"] = {
        "process": None,
        "device_id": "usb-001",
        "goal": "Test",
        "profile": "flash",
    }

    gen = service.mjpeg_frame_generator(serial="usb-001", session_id="sess-1")

    async def _drain():
        async for _ in gen:
            pass

    drain_task = asyncio.create_task(_drain())
    await asyncio.sleep(0.1)
    assert len(service._workers) == 1

    # Simulate task completion: active_runs clears and DB status becomes completed.
    state.active_runs.pop("sess-1", None)
    status_box["status"] = "completed"

    await asyncio.wait_for(drain_task, timeout=2.0)
    assert service._workers == {}


@pytest.mark.asyncio
async def test_stream_worker_selects_active_physical_display_on_flip_device(monkeypatch):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: "adb")
    monkeypatch.setattr(dss_mod, "_DISPLAY_REFRESH_INTERVAL_SECONDS", 0.0)

    dumpsys_unfolded = (
        b"mViewports=["
        b"DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=0, "
        b"uniqueId='local:4630947043778501779'}, "
        b"DisplayViewport{type=INTERNAL, valid=true, isActive=false, displayId=1, "
        b"uniqueId='local:4630947043778501780'}]\n"
        b"  Display Id=0\n  Display State=ON\n"
        b"  Display Id=1\n  Display State=OFF\n"
    )
    dumpsys_folded = (
        b"mViewports=["
        b"DisplayViewport{type=INTERNAL, valid=true, isActive=false, displayId=0, "
        b"uniqueId='local:4630947043778501779'}, "
        b"DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=1, "
        b"uniqueId='local:4630947043778501780'}]\n"
        b"  Display Id=0\n  Display State=OFF\n"
        b"  Display Id=1\n  Display State=ON\n"
    )

    state_box = {"folded": False}
    seen_screencap_cmds: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **_kwargs):
        cmd_tuple = tuple(str(part) for part in cmd)
        if "dumpsys" in cmd_tuple and "display" in cmd_tuple:
            return _DummyProc(dumpsys_folded if state_box["folded"] else dumpsys_unfolded, 0)
        if "screencap" in cmd_tuple:
            seen_screencap_cmds.append(cmd_tuple)
            if "-d" in cmd_tuple:
                did = cmd_tuple[cmd_tuple.index("-d") + 1]
                return _DummyProc(PNG_SIGNATURE + f"DISP_{did}_".encode() + b"x" * 1100, 0)
            warning = b"[Warning] Multiple displays were found, but no display id was specified!\n"
            return _DummyProc(warning + PNG_SIGNATURE + b"DEFAULT_" + b"x" * 1100, 0)
        return _DummyProc(b"", 1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    gen = service.mjpeg_frame_generator(serial="N0OJ460182")
    chunk_unfolded = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
    assert b"[Warning]" not in chunk_unfolded
    assert b"\r\n\r\n" + PNG_SIGNATURE + b"DISP_4630947043778501779_" in chunk_unfolded

    # Fold the device so cover display becomes active; next frame should follow it.
    state_box["folded"] = True
    chunk_folded = None
    for _ in range(5):
        candidate = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
        if b"DISP_4630947043778501780_" in candidate:
            chunk_folded = candidate
            break
    await gen.aclose()

    assert chunk_folded is not None
    assert b"[Warning]" not in chunk_folded
    assert any(
        "-d" in cmd and cmd[cmd.index("-d") + 1] == "4630947043778501779"
        for cmd in seen_screencap_cmds
    )
    assert any(
        "-d" in cmd and cmd[cmd.index("-d") + 1] == "4630947043778501780"
        for cmd in seen_screencap_cmds
    )


@pytest.mark.asyncio
async def test_stream_worker_strips_multi_display_warning_and_recovers_via_surfaceflinger(
    monkeypatch,
):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: "adb")

    sf_output = (
        b'Display 4630947043778501779 (HWC display 0): port=147 displayName=""\n'
        b'Display 4630947043778501780 (HWC display 1): port=148 displayName=""\n'
    )
    seen_screencap_cmds: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **_kwargs):
        cmd_tuple = tuple(str(part) for part in cmd)
        if "dumpsys" in cmd_tuple and "SurfaceFlinger" in cmd_tuple:
            return _DummyProc(sf_output, 0)
        if "dumpsys" in cmd_tuple and "display" in cmd_tuple:
            return _DummyProc(b"", 0)
        if "screencap" in cmd_tuple:
            seen_screencap_cmds.append(cmd_tuple)
            if "-d" in cmd_tuple:
                did = cmd_tuple[cmd_tuple.index("-d") + 1]
                return _DummyProc(PNG_SIGNATURE + f"SF_{did}_".encode() + b"x" * 1100, 0)
            warning = b"[Warning] Multiple displays were found, but no display id was specified!\n"
            return _DummyProc(warning + PNG_SIGNATURE + b"WARN_" + b"x" * 1100, 0)
        return _DummyProc(b"", 1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    gen = service.mjpeg_frame_generator(serial="N0OJ460182")
    chunk = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
    await gen.aclose()

    assert b"[Warning]" not in chunk
    assert b"\r\n\r\n" + PNG_SIGNATURE + b"SF_4630947043778501779_" in chunk
    assert any(
        "-d" in cmd and cmd[cmd.index("-d") + 1] == "4630947043778501779"
        for cmd in seen_screencap_cmds
    )


@pytest.mark.asyncio
async def test_stream_worker_rejects_non_png_screencap_error_payload(monkeypatch):
    service = DeviceStreamService()
    monkeypatch.setattr(dss_mod, "find_adb", lambda: "adb")

    async def fake_exec(*cmd, **_kwargs):
        cmd_tuple = tuple(str(part) for part in cmd)
        if "dumpsys" in cmd_tuple:
            return _DummyProc(b"", 0)
        # screencap can exit with returncode 0 while printing an error string.
        return _DummyProc(b"Failed to take take screenshot. " + b"x" * 1200, 0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    worker = await service._acquire_worker(serial="N0OJ460182")
    try:
        await asyncio.sleep(0.15)
        assert worker.latest_frame is None
    finally:
        await service._release_worker(worker)

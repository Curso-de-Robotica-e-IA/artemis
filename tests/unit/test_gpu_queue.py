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

"""Hermetic unit tests for the GPU execution-lease microservice and ARTEMIS client."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

from fastapi import FastAPI
import httpx
import pytest

from apps.admin_console.routers.system import router as system_router
from apps.admin_console.routers.tasks import router as tasks_router
from artemis.runtime.gpu_queue import (
    ENV_GPU_QUEUE_URL,
    GpuQueueLease,
    GpuQueueStatus,
    GpuQueueUnavailableError,
    ensure_gpu_queue_available,
    fetch_gpu_queue_status,
    format_queue_wait_message,
)


def _load_gpu_queue_service_module() -> ModuleType:
    app_path = Path(__file__).resolve().parents[2] / "scripts" / "gpu_queue" / "app.py"
    module_name = "artemis_gpu_queue_service"
    spec = importlib.util.spec_from_file_location(module_name, app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_SERVICE_MOD = _load_gpu_queue_service_module()


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_service_fifo_ordering_and_anonymous_status():
    clock = _FakeClock()
    manager = _SERVICE_MOD.GpuQueueManager(ttl_seconds=30.0, max_concurrency=1, clock=clock)
    app = _SERVICE_MOD.create_app(manager=manager, sweep_interval_seconds=60.0)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(base_url="http://gpu-queue.local", transport=transport) as client:
        status0 = (await client.get("/status")).json()
        assert status0["busy"] is False
        assert status0["queue_size"] == 0
        assert status0["waiting_count"] == 0

        t1 = (await client.post("/tickets")).json()
        assert t1["active"] is True
        assert t1["ahead"] == 0
        assert t1["queue_size"] == 1

        t2 = (await client.post("/tickets")).json()
        assert t2["active"] is False
        assert t2["ahead"] == 1
        assert t2["queue_size"] == 2

        t3 = (await client.post("/tickets")).json()
        assert t3["active"] is False
        assert t3["ahead"] == 2
        assert t3["queue_size"] == 3

        status_busy = (await client.get("/status")).json()
        assert status_busy == {
            "busy": True,
            "active_count": 1,
            "waiting_count": 2,
            "queue_size": 3,
            "max_concurrency": 1,
            "ttl_seconds": 30.0,
        }

        rel = (await client.delete(f"/tickets/{t1['ticket_id']}")).json()
        assert rel == {"released": True, "queue_size": 2}

        hb2 = (await client.post(f"/tickets/{t2['ticket_id']}/heartbeat")).json()
        assert hb2["active"] is True
        assert hb2["ahead"] == 0
        assert hb2["queue_size"] == 2

        hb3 = (await client.post(f"/tickets/{t3['ticket_id']}/heartbeat")).json()
        assert hb3["active"] is False
        assert hb3["ahead"] == 1
        assert hb3["queue_size"] == 2


@pytest.mark.asyncio
async def test_service_evicts_expired_tickets_and_promotes_next():
    clock = _FakeClock()
    manager = _SERVICE_MOD.GpuQueueManager(ttl_seconds=20.0, max_concurrency=1, clock=clock)
    app = _SERVICE_MOD.create_app(manager=manager, sweep_interval_seconds=60.0)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(base_url="http://gpu-queue.local", transport=transport) as client:
        t1 = (await client.post("/tickets")).json()
        t2 = (await client.post("/tickets")).json()

        # Refresh t2 at t=15 so t2 stays alive while t1 expires at t=21.
        clock.advance(15.0)
        hb2_before = (await client.post(f"/tickets/{t2['ticket_id']}/heartbeat")).json()
        assert hb2_before["active"] is False
        assert hb2_before["ahead"] == 1

        clock.advance(6.0)
        hb2_after = (await client.post(f"/tickets/{t2['ticket_id']}/heartbeat")).json()
        assert hb2_after["active"] is True
        assert hb2_after["ahead"] == 0
        assert hb2_after["queue_size"] == 1

        hb1_missing = await client.post(f"/tickets/{t1['ticket_id']}/heartbeat")
        assert hb1_missing.status_code == 404


@pytest.mark.asyncio
async def test_client_disabled_when_env_not_configured(monkeypatch):
    monkeypatch.delenv(ENV_GPU_QUEUE_URL, raising=False)
    monkeypatch.setattr("artemis.runtime.gpu_queue.settings.ARTEMIS_GPU_QUEUE_URL", None)

    status = await fetch_gpu_queue_status()
    assert status.configured is False
    assert status.available is False

    ensured = await ensure_gpu_queue_available()
    assert ensured.configured is False

    async with GpuQueueLease() as lease:
        assert lease.enabled is False
        assert lease.ticket_id is None


@pytest.mark.asyncio
async def test_client_fails_closed_when_configured_but_unreachable(monkeypatch):
    def _failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    transport = httpx.MockTransport(_failing_handler)
    monkeypatch.setenv(ENV_GPU_QUEUE_URL, "http://gpu-queue.offline:11430")

    status = await fetch_gpu_queue_status(transport=transport)
    assert status.configured is True
    assert status.available is False
    assert status.error is not None
    assert "ARTEMIS_GPU_QUEUE_URL" in status.error

    with pytest.raises(GpuQueueUnavailableError, match="unavailable"):
        await ensure_gpu_queue_available(transport=transport)

    lease = GpuQueueLease(transport=transport)
    with pytest.raises(GpuQueueUnavailableError, match="unavailable"):
        await lease.acquire()


@pytest.mark.asyncio
async def test_client_waits_reports_position_and_acquires_on_release(monkeypatch):
    manager = _SERVICE_MOD.GpuQueueManager(ttl_seconds=30.0, max_concurrency=1)
    app = _SERVICE_MOD.create_app(manager=manager, sweep_interval_seconds=60.0)
    transport = httpx.ASGITransport(app=app)

    published: list[tuple[str, str, dict]] = []

    def _capture_progress(stage: str, message: str, session_id: str | None = None, **details):
        published.append((stage, message, {"session_id": session_id, **details}))

    monkeypatch.setattr("artemis.runtime.gpu_queue.publish_startup_progress", _capture_progress)

    lease1 = GpuQueueLease(
        "http://gpu-queue.local",
        session_id="sess-1",
        poll_interval_s=0.05,
        heartbeat_interval_s=0.2,
        transport=transport,
    )
    await lease1.acquire()

    waited_positions: list[tuple[int, int]] = []
    second_waiting = asyncio.Event()

    def _on_wait(ahead: int, queue_size: int) -> None:
        waited_positions.append((ahead, queue_size))
        second_waiting.set()

    lease2 = GpuQueueLease(
        "http://gpu-queue.local",
        session_id="sess-2",
        poll_interval_s=0.05,
        heartbeat_interval_s=0.2,
        on_wait=_on_wait,
        transport=transport,
    )
    acquire2_task = asyncio.create_task(lease2.acquire())

    await asyncio.wait_for(second_waiting.wait(), timeout=2.0)
    assert waited_positions == [(1, 2)]
    assert not acquire2_task.done()

    await lease1.release()
    await asyncio.wait_for(acquire2_task, timeout=2.0)

    sess2_events = [(s, m) for s, m, d in published if d["session_id"] == "sess-2"]
    assert sess2_events == [
        ("gpu_queue", "Requesting GPU execution slot"),
        ("gpu_queue_waiting", "Waiting for GPU — 1 task ahead"),
        ("gpu_queue_ready", "GPU execution slot acquired"),
    ]

    await lease2.release()
    final_status = await fetch_gpu_queue_status("http://gpu-queue.local", transport=transport)
    assert final_status.configured is True
    assert final_status.available is True
    assert final_status.queue_size == 0


@pytest.mark.asyncio
async def test_client_cancellation_while_waiting_releases_ticket():
    manager = _SERVICE_MOD.GpuQueueManager(ttl_seconds=30.0, max_concurrency=1)
    app = _SERVICE_MOD.create_app(manager=manager, sweep_interval_seconds=60.0)
    transport = httpx.ASGITransport(app=app)

    lease1 = GpuQueueLease(
        "http://gpu-queue.local",
        poll_interval_s=0.05,
        heartbeat_interval_s=0.2,
        transport=transport,
    )
    await lease1.acquire()

    second_waiting = asyncio.Event()
    lease2 = GpuQueueLease(
        "http://gpu-queue.local",
        poll_interval_s=0.05,
        heartbeat_interval_s=0.2,
        on_wait=lambda _ahead, _size: second_waiting.set(),
        transport=transport,
    )
    acquire2_task = asyncio.create_task(lease2.acquire())
    await asyncio.wait_for(second_waiting.wait(), timeout=2.0)

    acquire2_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await acquire2_task

    status = await fetch_gpu_queue_status("http://gpu-queue.local", transport=transport)
    assert status.queue_size == 1
    assert status.waiting_count == 0

    await lease1.release()


def test_format_queue_wait_message_pluralization():
    assert format_queue_wait_message(1) == "Waiting for GPU — 1 task ahead"
    assert format_queue_wait_message(3) == "Waiting for GPU — 3 tasks ahead"


@pytest.mark.asyncio
async def test_admin_console_run_fails_closed_when_gpu_queue_unavailable(monkeypatch):
    async def _fail_unavailable():
        raise GpuQueueUnavailableError(
            "GPU queue is configured (ARTEMIS_GPU_QUEUE_URL=http://gpu:11430), "
            "but the queue service is unavailable."
        )

    monkeypatch.setattr(
        "apps.admin_console.routers.tasks.ensure_gpu_queue_available",
        _fail_unavailable,
    )

    api = FastAPI()
    api.include_router(tasks_router)
    transport = httpx.ASGITransport(app=api)

    async with httpx.AsyncClient(base_url="http://test.local", transport=transport) as client:
        response = await client.post("/api/run", json={"goal": "Open Settings"})

    assert response.status_code == 503
    assert "ARTEMIS_GPU_QUEUE_URL" in response.json()["detail"]


@pytest.mark.asyncio
async def test_admin_console_system_gpu_queue_endpoint_returns_anonymous_status(monkeypatch):
    async def _fake_status() -> GpuQueueStatus:
        return GpuQueueStatus(
            configured=True,
            available=True,
            url="http://gpu:11430",
            busy=True,
            active_count=1,
            waiting_count=2,
            queue_size=3,
            max_concurrency=1,
        )

    monkeypatch.setattr(
        "apps.admin_console.routers.system.fetch_gpu_queue_status",
        _fake_status,
    )

    api = FastAPI()
    api.include_router(system_router)
    transport = httpx.ASGITransport(app=api)

    async with httpx.AsyncClient(base_url="http://test.local", transport=transport) as client:
        response = await client.get("/api/system/gpu-queue")

    assert response.status_code == 200
    assert response.json() == {
        "configured": True,
        "available": True,
        "url": "http://gpu:11430",
        "busy": True,
        "active_count": 1,
        "waiting_count": 2,
        "queue_size": 3,
        "max_concurrency": 1,
        "error": None,
    }

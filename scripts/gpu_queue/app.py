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

"""Lightweight anonymous FIFO execution-lease service for a shared GPU/Ollama server.

Clients acquire a ticket before starting an ARTEMIS task, send periodic heartbeats
while waiting and running, and release the ticket when the task ends or is cancelled.
Expired tickets (no heartbeat within ``GPU_QUEUE_TTL_SECONDS``) are evicted
automatically so crashed or disconnected clients never deadlock the queue.

Privacy guarantee: this service never stores or returns user identities, prompts,
device serials, or task metadata—only opaque UUID tickets and queue counts.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
import os
import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


def _env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


class QueueStatusResponse(BaseModel):
    """Public anonymous queue snapshot."""

    busy: bool
    active_count: int
    waiting_count: int
    queue_size: int
    max_concurrency: int
    ttl_seconds: float


class TicketResponse(BaseModel):
    """State of a single ticket without exposing any details about other tasks."""

    ticket_id: str
    active: bool
    ahead: int
    queue_size: int
    ttl_seconds: float


class ReleaseResponse(BaseModel):
    """Outcome of releasing a ticket."""

    released: bool
    queue_size: int


@dataclass
class _TicketRecord:
    ticket_id: str
    created_at: float
    last_seen: float


class GpuQueueManager:
    """In-memory FIFO lease queue with heartbeat-based TTL eviction."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 45.0,
        max_concurrency: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_concurrency = max(1, int(max_concurrency))
        self._clock = clock
        self._lock = asyncio.Lock()
        self._tickets: OrderedDict[str, _TicketRecord] = OrderedDict()

    def _evict_expired_locked(self) -> int:
        now = self._clock()
        expired_ids = [
            ticket_id
            for ticket_id, record in self._tickets.items()
            if (now - record.last_seen) >= self.ttl_seconds
        ]
        for ticket_id in expired_ids:
            self._tickets.pop(ticket_id, None)
        return len(expired_ids)

    def _build_ticket_response_locked(self, ticket_id: str) -> TicketResponse | None:
        if ticket_id not in self._tickets:
            return None
        index = 0
        for current_id in self._tickets:
            if current_id == ticket_id:
                break
            index += 1
        active = index < self.max_concurrency
        ahead = 0 if active else index
        return TicketResponse(
            ticket_id=ticket_id,
            active=active,
            ahead=ahead,
            queue_size=len(self._tickets),
            ttl_seconds=self.ttl_seconds,
        )

    async def sweep_expired(self) -> int:
        async with self._lock:
            return self._evict_expired_locked()

    async def status(self) -> QueueStatusResponse:
        async with self._lock:
            self._evict_expired_locked()
            queue_size = len(self._tickets)
            active_count = min(queue_size, self.max_concurrency)
            waiting_count = max(0, queue_size - active_count)
            return QueueStatusResponse(
                busy=active_count >= self.max_concurrency,
                active_count=active_count,
                waiting_count=waiting_count,
                queue_size=queue_size,
                max_concurrency=self.max_concurrency,
                ttl_seconds=self.ttl_seconds,
            )

    async def acquire(self) -> TicketResponse:
        async with self._lock:
            self._evict_expired_locked()
            now = self._clock()
            ticket_id = uuid.uuid4().hex
            self._tickets[ticket_id] = _TicketRecord(
                ticket_id=ticket_id,
                created_at=now,
                last_seen=now,
            )
            response = self._build_ticket_response_locked(ticket_id)
            assert response is not None
            return response

    async def heartbeat(self, ticket_id: str) -> TicketResponse | None:
        async with self._lock:
            self._evict_expired_locked()
            record = self._tickets.get(ticket_id)
            if record is None:
                return None
            record.last_seen = self._clock()
            return self._build_ticket_response_locked(ticket_id)

    async def inspect_ticket(self, ticket_id: str) -> TicketResponse | None:
        async with self._lock:
            self._evict_expired_locked()
            return self._build_ticket_response_locked(ticket_id)

    async def release(self, ticket_id: str) -> ReleaseResponse:
        async with self._lock:
            self._evict_expired_locked()
            existed = self._tickets.pop(ticket_id, None) is not None
            return ReleaseResponse(released=existed, queue_size=len(self._tickets))


def create_app(
    *,
    manager: GpuQueueManager | None = None,
    sweep_interval_seconds: float | None = None,
) -> FastAPI:
    """Build the FastAPI GPU queue service application."""
    queue_manager = manager or GpuQueueManager(
        ttl_seconds=_env_float("GPU_QUEUE_TTL_SECONDS", 45.0, minimum=5.0),
        max_concurrency=_env_int("GPU_QUEUE_MAX_CONCURRENCY", 1, minimum=1),
    )
    sweep_interval = (
        sweep_interval_seconds
        if sweep_interval_seconds is not None
        else _env_float("GPU_QUEUE_SWEEP_INTERVAL_SECONDS", 5.0, minimum=1.0)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def _sweeper() -> None:
            while True:
                await asyncio.sleep(sweep_interval)
                await queue_manager.sweep_expired()

        task = asyncio.create_task(_sweeper())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="ARTEMIS GPU Execution Queue", lifespan=lifespan)
    app.state.queue_manager = queue_manager

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status", response_model=QueueStatusResponse)
    async def get_status() -> QueueStatusResponse:
        return await queue_manager.status()

    @app.post("/tickets", response_model=TicketResponse, status_code=201)
    async def create_ticket() -> TicketResponse:
        return await queue_manager.acquire()

    @app.post("/tickets/{ticket_id}/heartbeat", response_model=TicketResponse)
    async def heartbeat_ticket(ticket_id: str) -> TicketResponse:
        result = await queue_manager.heartbeat(ticket_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Ticket not found or expired.")
        return result

    @app.get("/tickets/{ticket_id}", response_model=TicketResponse)
    async def get_ticket(ticket_id: str) -> TicketResponse:
        result = await queue_manager.inspect_ticket(ticket_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Ticket not found or expired.")
        return result

    @app.delete("/tickets/{ticket_id}", response_model=ReleaseResponse)
    async def delete_ticket(ticket_id: str) -> ReleaseResponse:
        return await queue_manager.release(ticket_id)

    return app


app = create_app()

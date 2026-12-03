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

"""Client for the optional remote GPU execution-lease queue service.

When ``ARTEMIS_GPU_QUEUE_URL`` is configured, each ARTEMIS task acquires an
anonymous FIFO ticket before touching the shared GPU/Ollama server, sends
periodic heartbeats while waiting and running, and releases the ticket on exit
or cancellation.  If the queue URL is configured but the queue service cannot
be reached, execution fails closed with :class:`GpuQueueUnavailableError`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
import os

import httpx
from pydantic import BaseModel

from artemis.config import settings
from artemis.utils.startup_progress import publish_startup_progress
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

ENV_GPU_QUEUE_URL = "ARTEMIS_GPU_QUEUE_URL"
ENV_GPU_QUEUE_POLL_INTERVAL_S = "ARTEMIS_GPU_QUEUE_POLL_INTERVAL_S"
ENV_GPU_QUEUE_HEARTBEAT_INTERVAL_S = "ARTEMIS_GPU_QUEUE_HEARTBEAT_INTERVAL_S"
ENV_GPU_QUEUE_REQUEST_TIMEOUT_S = "ARTEMIS_GPU_QUEUE_REQUEST_TIMEOUT_S"

_MAX_TRANSIENT_WAIT_ERRORS = 2


class GpuQueueUnavailableError(RuntimeError):
    """Raised when ARTEMIS_GPU_QUEUE_URL is configured but the queue service is unavailable."""


class GpuQueueStatus(BaseModel):
    """Anonymous status snapshot of the remote GPU queue service."""

    configured: bool
    available: bool
    url: str | None = None
    busy: bool = False
    active_count: int = 0
    waiting_count: int = 0
    queue_size: int = 0
    max_concurrency: int = 1
    error: str | None = None


def get_gpu_queue_url() -> str | None:
    """Return the normalized GPU queue base URL, or None when disabled."""
    raw = os.getenv(ENV_GPU_QUEUE_URL)
    if raw is None:
        raw = settings.ARTEMIS_GPU_QUEUE_URL
    if not raw:
        return None
    cleaned = str(raw).strip().rstrip("/")
    return cleaned or None


def _resolve_float_setting(env_name: str, fallback: float, *, minimum: float) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return max(minimum, float(fallback))
    try:
        return max(minimum, float(raw))
    except ValueError:
        return max(minimum, float(fallback))


def _format_unavailable_message(url: str, reason: str) -> str:
    return (
        f"GPU queue is configured ({ENV_GPU_QUEUE_URL}={url}), "
        f"but the queue service is unavailable ({reason}). "
        f"Verify the GPU queue service is running or unset {ENV_GPU_QUEUE_URL}."
    )


def format_queue_wait_message(ahead: int) -> str:
    """Build a concise user-facing message without exposing any other task's details."""
    if ahead <= 1:
        return "Waiting for GPU — 1 task ahead"
    return f"Waiting for GPU — {ahead} tasks ahead"


async def fetch_gpu_queue_status(
    queue_url: str | None = None,
    *,
    timeout_s: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GpuQueueStatus:
    """Query the anonymous ``GET /status`` endpoint of the configured GPU queue."""
    resolved_url = queue_url.strip().rstrip("/") if queue_url else get_gpu_queue_url()
    if not resolved_url:
        return GpuQueueStatus(configured=False, available=False, url=None)

    effective_timeout = (
        max(0.5, float(timeout_s))
        if timeout_s is not None
        else _resolve_float_setting(
            ENV_GPU_QUEUE_REQUEST_TIMEOUT_S,
            settings.ARTEMIS_GPU_QUEUE_REQUEST_TIMEOUT_S,
            minimum=0.5,
        )
    )

    try:
        async with httpx.AsyncClient(
            base_url=resolved_url,
            timeout=effective_timeout,
            transport=transport,
        ) as client:
            response = await client.get("/status")
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected non-object JSON payload from GPU queue /status.")
        return GpuQueueStatus(
            configured=True,
            available=True,
            url=resolved_url,
            busy=bool(payload.get("busy", False)),
            active_count=int(payload.get("active_count", 0)),
            waiting_count=int(payload.get("waiting_count", 0)),
            queue_size=int(payload.get("queue_size", 0)),
            max_concurrency=int(payload.get("max_concurrency", 1)),
        )
    except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
        return GpuQueueStatus(
            configured=True,
            available=False,
            url=resolved_url,
            error=_format_unavailable_message(resolved_url, str(exc) or type(exc).__name__),
        )


async def ensure_gpu_queue_available(
    queue_url: str | None = None,
    *,
    timeout_s: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GpuQueueStatus:
    """Fail closed with :class:`GpuQueueUnavailableError` if the queue is configured but offline."""
    status = await fetch_gpu_queue_status(
        queue_url=queue_url,
        timeout_s=timeout_s,
        transport=transport,
    )
    if status.configured and not status.available:
        raise GpuQueueUnavailableError(
            status.error or _format_unavailable_message(status.url or "", "unreachable")
        )
    return status


class GpuQueueLease:
    """Async FIFO execution lease against the remote GPU queue microservice."""

    def __init__(
        self,
        queue_url: str | None = None,
        *,
        session_id: str | None = None,
        poll_interval_s: float | None = None,
        heartbeat_interval_s: float | None = None,
        request_timeout_s: float | None = None,
        on_wait: Callable[[int, int], None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.queue_url = queue_url.strip().rstrip("/") if queue_url else get_gpu_queue_url()
        self.session_id = session_id
        self.poll_interval_s = (
            max(0.05, float(poll_interval_s))
            if poll_interval_s is not None
            else _resolve_float_setting(
                ENV_GPU_QUEUE_POLL_INTERVAL_S,
                settings.ARTEMIS_GPU_QUEUE_POLL_INTERVAL_S,
                minimum=0.2,
            )
        )
        self.heartbeat_interval_s = (
            max(0.1, float(heartbeat_interval_s))
            if heartbeat_interval_s is not None
            else _resolve_float_setting(
                ENV_GPU_QUEUE_HEARTBEAT_INTERVAL_S,
                settings.ARTEMIS_GPU_QUEUE_HEARTBEAT_INTERVAL_S,
                minimum=1.0,
            )
        )
        self.request_timeout_s = (
            max(0.5, float(request_timeout_s))
            if request_timeout_s is not None
            else _resolve_float_setting(
                ENV_GPU_QUEUE_REQUEST_TIMEOUT_S,
                settings.ARTEMIS_GPU_QUEUE_REQUEST_TIMEOUT_S,
                minimum=0.5,
            )
        )
        self._on_wait = on_wait
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._ticket_id: str | None = None
        self._ttl_seconds: float = 45.0
        self._heartbeat_task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        return self.queue_url is not None

    @property
    def ticket_id(self) -> str | None:
        return self._ticket_id

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            assert self.queue_url is not None
            self._client = httpx.AsyncClient(
                base_url=self.queue_url,
                timeout=self.request_timeout_s,
                transport=self._transport,
            )
        return self._client

    async def _request_ticket(self) -> dict[str, object]:
        assert self.queue_url is not None
        client = self._ensure_client()
        try:
            response = await client.post("/tickets")
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not payload.get("ticket_id"):
                raise ValueError("Invalid /tickets response payload.")
            return payload
        except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
            raise GpuQueueUnavailableError(
                _format_unavailable_message(self.queue_url, str(exc) or type(exc).__name__)
            ) from exc

    async def _send_heartbeat(self, ticket_id: str) -> dict[str, object] | None:
        client = self._ensure_client()
        response = await client.post(f"/tickets/{ticket_id}/heartbeat")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid /heartbeat response payload.")
        return payload

    def _notify_waiting(self, ahead: int, queue_size: int) -> None:
        message = format_queue_wait_message(ahead)
        logger.info(f"[GpuQueue] {message} (queue_size={queue_size})")
        publish_startup_progress(
            "gpu_queue_waiting",
            message,
            session_id=self.session_id,
            ahead=ahead,
            queue_size=queue_size,
        )
        if self._on_wait is not None:
            self._on_wait(ahead, queue_size)

    async def _heartbeat_loop(self) -> None:
        assert self._ticket_id is not None
        interval = min(self.heartbeat_interval_s, max(0.1, self._ttl_seconds / 3.0))
        while True:
            await asyncio.sleep(interval)
            ticket_id = self._ticket_id
            if not ticket_id:
                return
            try:
                refreshed = await self._send_heartbeat(ticket_id)
                if refreshed is None:
                    logger.warning(
                        "[GpuQueue] Active ticket expired on queue server while task is running."
                    )
                    return
            except (httpx.HTTPError, OSError, ValueError) as exc:
                logger.warning(f"[GpuQueue] Heartbeat failed while task is running: {exc}")

    async def acquire(self) -> GpuQueueLease:
        """Acquire an active execution slot, waiting in FIFO order if busy."""
        if not self.enabled:
            return self

        assert self.queue_url is not None
        publish_startup_progress(
            "gpu_queue",
            "Requesting GPU execution slot",
            session_id=self.session_id,
        )

        payload = await self._request_ticket()
        self._ticket_id = str(payload["ticket_id"])
        self._ttl_seconds = float(payload.get("ttl_seconds", 45.0) or 45.0)
        active = bool(payload.get("active", False))
        ahead = int(payload.get("ahead", 0) or 0)
        queue_size = int(payload.get("queue_size", 1) or 1)
        last_reported_ahead: int | None = None
        consecutive_errors = 0

        try:
            while not active:
                if ahead != last_reported_ahead:
                    self._notify_waiting(ahead, queue_size)
                    last_reported_ahead = ahead

                sleep_s = min(self.poll_interval_s, max(0.05, self._ttl_seconds / 3.0))
                await asyncio.sleep(sleep_s)

                try:
                    refreshed = await self._send_heartbeat(self._ticket_id)
                    consecutive_errors = 0
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    consecutive_errors += 1
                    if consecutive_errors > _MAX_TRANSIENT_WAIT_ERRORS:
                        raise GpuQueueUnavailableError(
                            _format_unavailable_message(
                                self.queue_url,
                                str(exc) or type(exc).__name__,
                            )
                        ) from exc
                    logger.warning(
                        f"[GpuQueue] Temporary queue poll error "
                        f"({consecutive_errors}/{_MAX_TRANSIENT_WAIT_ERRORS}): {exc}"
                    )
                    continue

                if refreshed is None:
                    logger.warning("[GpuQueue] Ticket expired while waiting; re-acquiring slot.")
                    payload = await self._request_ticket()
                    self._ticket_id = str(payload["ticket_id"])
                    self._ttl_seconds = float(payload.get("ttl_seconds", 45.0) or 45.0)
                    active = bool(payload.get("active", False))
                    ahead = int(payload.get("ahead", 0) or 0)
                    queue_size = int(payload.get("queue_size", 1) or 1)
                    continue

                active = bool(refreshed.get("active", False))
                ahead = int(refreshed.get("ahead", 0) or 0)
                queue_size = int(refreshed.get("queue_size", 1) or 1)

            publish_startup_progress(
                "gpu_queue_ready",
                "GPU execution slot acquired",
                session_id=self.session_id,
            )
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            return self
        except asyncio.CancelledError:
            await self.release()
            raise
        except GpuQueueUnavailableError:
            await self.release()
            raise

    async def release(self) -> None:
        """Stop heartbeats and release the ticket (best-effort, idempotent)."""
        if self._heartbeat_task is not None:
            if not self._heartbeat_task.done():
                self._heartbeat_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._heartbeat_task
            self._heartbeat_task = None

        ticket_id = self._ticket_id
        self._ticket_id = None

        if ticket_id and self._client is not None:
            try:
                await self._client.delete(f"/tickets/{ticket_id}")
            except (httpx.HTTPError, OSError) as exc:
                logger.debug(f"[GpuQueue] Best-effort ticket release failed: {exc}")

        if self._client is not None:
            try:
                await self._client.aclose()
            except (httpx.HTTPError, OSError):
                pass
            self._client = None

    async def __aenter__(self) -> GpuQueueLease:
        return await self.acquire()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()

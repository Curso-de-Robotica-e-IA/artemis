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

"""Shared HTTP client helpers for retrieving device screenshots from the Touch API."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
import json
import os
from typing import Any

import httpx
from PIL import Image, UnidentifiedImageError

from artemis.config.settings import settings
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

MIN_PHYSICAL_CAMERA_TIMEOUT_S = 20.0

__all__ = [
    "HttpScreenshotError",
    "HttpScreenshotPayload",
    "decode_screenshot_image",
    "fetch_http_screenshot",
    "fetch_http_screenshot_image",
    "fetch_http_screenshot_image_sync",
    "fetch_http_screenshot_sync",
    "get_screenshot_api_url",
]


class HttpScreenshotError(RuntimeError):
    """Raised when retrieving a screenshot from the Touch API fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str = "",
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url
        self.detail = detail


@dataclass(frozen=True)
class HttpScreenshotPayload:
    """Decoded screenshot payload returned by ``GET /screenshot``."""

    image_base64: str
    image_bytes: bytes
    width: int | None = None
    height: int | None = None


def _is_physical_camera_enabled() -> bool:
    raw = os.environ.get("USE_PHYSICAL_CAMERA")
    if raw is not None:
        return raw.strip().strip("\"'").lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "USE_PHYSICAL_CAMERA", False))


def get_screenshot_api_url(base_url: str | None = None) -> str:
    """Returns the ``/screenshot`` URL resolved from ``base_url`` or settings."""
    resolved = base_url or getattr(settings, "ARTEMIS_TOUCH_API_URL", "http://127.0.0.1:8001")
    return f"{str(resolved).rstrip('/')}/screenshot"


def _resolve_timeout(timeout_s: float | None) -> tuple[float, httpx.Timeout]:
    if timeout_s is not None:
        effective = float(timeout_s)
    else:
        effective = float(getattr(settings, "ARTEMIS_TOUCH_API_TIMEOUT_S", 30.0))
        if _is_physical_camera_enabled():
            effective = max(effective, MIN_PHYSICAL_CAMERA_TIMEOUT_S)
    return effective, httpx.Timeout(effective, connect=min(effective, 5.0))


def _parse_dimension(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_screenshot_response(
    response: Any,
    url: str,
    *,
    raise_on_error: bool = False,
    raise_on_server_error: bool = False,
) -> HttpScreenshotPayload | None:
    status_code = getattr(response, "status_code", 200)
    is_success = getattr(response, "is_success", 200 <= status_code < 300)

    def _fail(
        msg: str,
        *,
        detail: str | None = None,
        server_error: bool = False,
    ) -> HttpScreenshotPayload | None:
        logger.error(msg)
        if raise_on_error or (raise_on_server_error and server_error):
            raise HttpScreenshotError(msg, status_code=status_code, url=url, detail=detail)
        return None

    try:
        data: Any = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        if not is_success:
            raw_text = str(getattr(response, "text", ""))[:200]
            return _fail(
                f"HTTP Touch API GET {url} returned HTTP {status_code}: {raw_text}",
                detail=raw_text or None,
                server_error=status_code >= 500,
            )
        return _fail(
            f"HTTP Touch API GET {url} returned invalid JSON ({type(exc).__name__}): {exc}",
            detail=str(exc),
        )

    if not is_success:
        detail = (
            (data.get("error") or data.get("message")) if isinstance(data, dict) else str(data)
        )
        detail_str = str(detail) if detail else "request failed"
        return _fail(
            f"HTTP Touch API GET {url} returned HTTP {status_code}: {detail_str}",
            detail=detail_str,
            server_error=status_code >= 500,
        )

    if not isinstance(data, dict):
        return _fail(
            f"HTTP Touch API GET {url} returned unexpected JSON type: {type(data).__name__}",
            detail=type(data).__name__,
        )

    if data.get("ok") is False:
        err_detail = str(data.get("error") or data.get("message") or "unknown error")
        return _fail(
            f"HTTP Touch API GET {url} reported failure: {err_detail}",
            detail=err_detail,
            server_error=True,
        )

    raw_b64 = (
        data.get("image_base64")
        or data.get("screenshot_base64")
        or data.get("image_b64")
        or data.get("base64")
        or data.get("screenshot")
        or data.get("image")
        or ""
    )
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        return _fail(f"HTTP Touch API GET {url} response missing base64 image data.")

    clean_b64 = raw_b64.strip()
    if clean_b64.startswith("data:") and "," in clean_b64:
        clean_b64 = clean_b64.split(",", 1)[1].strip()
    clean_b64 = "".join(clean_b64.split())

    try:
        image_bytes = base64.b64decode(clean_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        return _fail(
            f"HTTP Touch API GET {url} returned invalid base64 payload ({type(exc).__name__}): "
            f"{exc}",
            detail=str(exc),
        )

    raw_w = data.get("screen_width") if data.get("screen_width") is not None else data.get("width")
    raw_h = (
        data.get("screen_height") if data.get("screen_height") is not None else data.get("height")
    )
    return HttpScreenshotPayload(
        image_base64=clean_b64,
        image_bytes=image_bytes,
        width=_parse_dimension(raw_w),
        height=_parse_dimension(raw_h),
    )


def _log_request_error(exc: BaseException, url: str, effective_timeout: float) -> str:
    exc_type = type(exc).__name__
    if isinstance(exc, httpx.TimeoutException):
        msg = f"HTTP Touch API timed out on GET {url} after {effective_timeout}s ({exc_type}): {exc}"
    elif isinstance(exc, httpx.ConnectError):
        msg = f"HTTP Touch API is unreachable at GET {url} (connection error, {exc_type}): {exc}"
    elif isinstance(exc, httpx.HTTPError):
        msg = f"HTTP Touch API request to GET {url} failed ({exc_type}): {exc}"
    else:
        msg = f"Unexpected error fetching screenshot from {url} ({exc_type}): {exc}"
    logger.error(msg)
    return msg


def decode_screenshot_image(image_bytes: bytes, url: str = "") -> Image.Image | None:
    """Decodes raw PNG/JPEG bytes into a detached PIL ``Image``."""
    if not image_bytes:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            return img.copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        target = f" from {url}" if url else ""
        logger.error(f"HTTP Touch API returned unreadable image bytes{target}: {exc}")
        return None


async def fetch_http_screenshot(
    *,
    base_url: str | None = None,
    timeout_s: float | None = None,
    client: httpx.AsyncClient | None = None,
    raise_on_error: bool = False,
    raise_on_server_error: bool = False,
) -> HttpScreenshotPayload | None:
    """Asynchronously fetches a screenshot from the Touch API ``GET /screenshot`` route."""
    url = get_screenshot_api_url(base_url)
    effective, timeout = _resolve_timeout(timeout_s)
    try:
        if client is not None:
            response = await client.get(url, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as http_client:
                response = await http_client.get(url)
        return _parse_screenshot_response(
            response,
            url,
            raise_on_error=raise_on_error,
            raise_on_server_error=raise_on_server_error,
        )
    except HttpScreenshotError:
        raise
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        err_msg = _log_request_error(exc, url, effective)
        if raise_on_error:
            raise HttpScreenshotError(err_msg, url=url, detail=str(exc)) from exc
        return None


def fetch_http_screenshot_sync(
    *,
    base_url: str | None = None,
    timeout_s: float | None = None,
    client: httpx.Client | None = None,
    raise_on_error: bool = False,
    raise_on_server_error: bool = False,
) -> HttpScreenshotPayload | None:
    """Synchronously fetches a screenshot from the Touch API ``GET /screenshot`` route."""
    url = get_screenshot_api_url(base_url)
    effective, timeout = _resolve_timeout(timeout_s)
    try:
        if client is not None:
            response = client.get(url, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as http_client:
                response = http_client.get(url)
        return _parse_screenshot_response(
            response,
            url,
            raise_on_error=raise_on_error,
            raise_on_server_error=raise_on_server_error,
        )
    except HttpScreenshotError:
        raise
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        err_msg = _log_request_error(exc, url, effective)
        if raise_on_error:
            raise HttpScreenshotError(err_msg, url=url, detail=str(exc)) from exc
        return None


async def fetch_http_screenshot_image(
    *,
    base_url: str | None = None,
    timeout_s: float | None = None,
    client: httpx.AsyncClient | None = None,
) -> Image.Image | None:
    """Asynchronously fetches and decodes a PIL ``Image`` from ``GET /screenshot``."""
    payload = await fetch_http_screenshot(base_url=base_url, timeout_s=timeout_s, client=client)
    if payload is None:
        return None
    return decode_screenshot_image(payload.image_bytes, url=get_screenshot_api_url(base_url))


def fetch_http_screenshot_image_sync(
    *,
    base_url: str | None = None,
    timeout_s: float | None = None,
    client: httpx.Client | None = None,
) -> Image.Image | None:
    """Synchronously fetches and decodes a PIL ``Image`` from ``GET /screenshot``."""
    payload = fetch_http_screenshot_sync(base_url=base_url, timeout_s=timeout_s, client=client)
    if payload is None:
        return None
    return decode_screenshot_image(payload.image_bytes, url=get_screenshot_api_url(base_url))

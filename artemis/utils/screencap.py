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

"""Multi-display safe ADB ``screencap`` helpers.

On foldable/flip and multi-display Android devices, ``adb exec-out screencap -p``
without ``-d <physical_display_id>`` prints a warning to stderr. Because
``adb exec-out`` merges stderr into stdout, the warning text is prepended before
the PNG magic bytes (``\\x89PNG\\r\\n\\x1a\\n``), corrupting both MJPEG live
streams and Pillow ``Image.open`` callers, and leaving display selection
non-deterministic.

This module resolves the active physical display ID from ``dumpsys display`` /
``dumpsys SurfaceFlinger --display-id`` and validates/extracts PNG frames from
raw ``screencap`` stdout.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import re
import subprocess
import time

from artemis.runtime.adb_endpoint import AdbSession, current_adb_endpoint

logger = logging.getLogger("artemis.screencap")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MULTI_DISPLAY_WARNING_MARKER = b"Multiple displays were found"
DEFAULT_DISPLAY_QUERY_TIMEOUT_SECONDS = 3.0
DEFAULT_SCREENCAP_TIMEOUT_SECONDS = 10.0
_SYNC_MULTI_DISPLAY_CACHE_TTL_SECONDS = 5.0

_DISPLAY_STATE_RANK: dict[str, int] = {
    "ON": 2,
    "DOZE": 1,
    "DOZE_SUSPEND": 1,
    "ON_SUSPEND": 1,
}

_DISPLAY_STATE_RE = re.compile(r"Display Id=(\d+)[\r\n]+\s*Display State=([A-Z_]+)")
_VIEWPORT_RE = re.compile(r"DisplayViewport\{([^}]+)\}")
_VIEWPORT_TYPE_RE = re.compile(r"\btype=(\w+)")
_VIEWPORT_VALID_RE = re.compile(r"\bvalid=(true|false)")
_VIEWPORT_ACTIVE_RE = re.compile(r"\bisActive=(true|false)")
_VIEWPORT_DISPLAY_ID_RE = re.compile(r"\bdisplayId=(\d+)")
_VIEWPORT_LOCAL_ID_RE = re.compile(r"\buniqueId=['\"]?local:(\d+)['\"]?")
_SF_HWC_DISPLAY_RE = re.compile(r"Display\s+(\d+)\s+\(HWC display\s+(\d+)\)")
_SF_ANY_DISPLAY_RE = re.compile(r"Display\s+(\d+)\b")

# Cache of known multi-display devices for synchronous fallback callers:
# (endpoint_identity, serial) -> (physical_display_id, monotonic_timestamp).
_SYNC_MULTI_DISPLAY_CACHE: dict[tuple[str, str], tuple[str, float]] = {}


@dataclass(frozen=True, slots=True)
class DisplayTargetInfo:
    """Physical display resolution summary parsed from ``dumpsys display``."""

    active_display_id: str | None
    physical_display_count: int

    @property
    def is_multi_display(self) -> bool:
        return self.physical_display_count > 1


def extract_png_bytes(raw: bytes) -> bytes | None:
    """Extract a PNG payload from raw ``adb exec-out screencap -p`` bytes.

    Strips any leading text (such as multi-display warnings merged from stderr)
    preceding ``PNG_SIGNATURE``. Returns ``None`` when no PNG signature exists.
    """
    if not raw:
        return None
    idx = raw.find(PNG_SIGNATURE)
    if idx < 0:
        return None
    return raw[idx:]


def has_multi_display_warning(raw: bytes) -> bool:
    """Return True when ``raw`` contains screencap's multi-display warning."""
    if not raw:
        return False
    idx = raw.find(PNG_SIGNATURE)
    prefix = raw if idx < 0 else raw[:idx]
    return MULTI_DISPLAY_WARNING_MARKER in prefix


def build_screencap_args(serial: str, display_id: str | None = None) -> list[str]:
    """Build ADB arguments for ``exec-out screencap`` with optional ``-d``."""
    args = ["-s", serial, "exec-out", "screencap"]
    if display_id:
        args.extend(["-d", display_id])
    args.append("-p")
    return args


def parse_display_targets(dumpsys_display_output: str) -> DisplayTargetInfo:
    """Parse ``dumpsys display`` text to locate the active physical display ID."""
    if not dumpsys_display_output:
        return DisplayTargetInfo(active_display_id=None, physical_display_count=0)

    display_states: dict[int, str] = {
        int(match.group(1)): match.group(2)
        for match in _DISPLAY_STATE_RE.finditer(dumpsys_display_output)
    }

    candidates: list[tuple[tuple[int, int, int, int, int], str]] = []
    seen_physical_ids: set[str] = set()

    for viewport_match in _VIEWPORT_RE.finditer(dumpsys_display_output):
        body = viewport_match.group(1)
        local_match = _VIEWPORT_LOCAL_ID_RE.search(body)
        if not local_match:
            continue

        valid_match = _VIEWPORT_VALID_RE.search(body)
        if valid_match and valid_match.group(1) == "false":
            continue

        type_match = _VIEWPORT_TYPE_RE.search(body)
        viewport_type = type_match.group(1) if type_match else ""
        if viewport_type == "VIRTUAL":
            continue

        physical_id = local_match.group(1)
        seen_physical_ids.add(physical_id)

        display_id_match = _VIEWPORT_DISPLAY_ID_RE.search(body)
        display_id = int(display_id_match.group(1)) if display_id_match else 0

        active_match = _VIEWPORT_ACTIVE_RE.search(body)
        if active_match is None:
            active_rank = 0
        else:
            active_rank = 1 if active_match.group(1) == "true" else -1

        state = display_states.get(display_id, "")
        score = (
            _DISPLAY_STATE_RANK.get(state, 0),
            active_rank,
            1 if viewport_type == "INTERNAL" else 0,
            1 if display_id == 0 else 0,
            -display_id,
        )
        candidates.append((score, physical_id))

    if not candidates:
        return DisplayTargetInfo(active_display_id=None, physical_display_count=0)

    candidates.sort(key=lambda item: item[0], reverse=True)
    return DisplayTargetInfo(
        active_display_id=candidates[0][1],
        physical_display_count=len(seen_physical_ids),
    )


def parse_surfaceflinger_display_id(dumpsys_sf_output: str) -> str | None:
    """Parse ``dumpsys SurfaceFlinger --display-id`` and return the primary ID."""
    if not dumpsys_sf_output:
        return None

    hwc_matches = [
        (int(match.group(2)), match.group(1))
        for match in _SF_HWC_DISPLAY_RE.finditer(dumpsys_sf_output)
    ]
    if hwc_matches:
        hwc_matches.sort(key=lambda item: item[0])
        return hwc_matches[0][1]

    any_match = _SF_ANY_DISPLAY_RE.search(dumpsys_sf_output)
    return any_match.group(1) if any_match else None


async def _run_adb_async(
    adb_session: AdbSession,
    args: list[str],
    timeout: float,
) -> tuple[int, bytes]:
    """Run an ADB command asynchronously and return ``(returncode, stdout)``."""
    proc = await asyncio.create_subprocess_exec(
        *adb_session.command(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=adb_session.environment(),
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return -1, b""
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode if proc.returncode is not None else -1, stdout


async def query_display_target_async(
    adb_session: AdbSession,
    serial: str,
    *,
    timeout: float = DEFAULT_DISPLAY_QUERY_TIMEOUT_SECONDS,
    allow_surfaceflinger_fallback: bool = False,
) -> DisplayTargetInfo:
    """Query the device's physical display layout asynchronously."""
    try:
        rc, stdout = await _run_adb_async(
            adb_session,
            ["-s", serial, "shell", "dumpsys", "display"],
            timeout=timeout,
        )
        if rc == 0 and stdout:
            info = parse_display_targets(stdout.decode(errors="replace"))
            if info.active_display_id:
                return info
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        logger.debug("dumpsys display failed for %s: %s", serial, exc)

    if not allow_surfaceflinger_fallback:
        return DisplayTargetInfo(active_display_id=None, physical_display_count=0)

    try:
        rc, stdout = await _run_adb_async(
            adb_session,
            ["-s", serial, "shell", "dumpsys", "SurfaceFlinger", "--display-id"],
            timeout=timeout,
        )
        if rc == 0 and stdout:
            text = stdout.decode(errors="replace")
            sf_id = parse_surfaceflinger_display_id(text)
            if sf_id:
                count = len(_SF_ANY_DISPLAY_RE.findall(text))
                return DisplayTargetInfo(
                    active_display_id=sf_id,
                    physical_display_count=max(count, 1),
                )
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        logger.debug("dumpsys SurfaceFlinger --display-id failed for %s: %s", serial, exc)

    return DisplayTargetInfo(active_display_id=None, physical_display_count=0)


def query_display_target_sync(
    serial: str,
    *,
    adb_session: AdbSession | None = None,
    timeout: float = DEFAULT_DISPLAY_QUERY_TIMEOUT_SECONDS,
    allow_surfaceflinger_fallback: bool = True,
) -> DisplayTargetInfo:
    """Query the device's physical display layout synchronously."""
    session = adb_session or AdbSession(current_adb_endpoint())
    try:
        res = subprocess.run(
            session.command(["-s", serial, "shell", "dumpsys", "display"]),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
            env=session.environment(),
        )
        if res.returncode == 0 and res.stdout:
            info = parse_display_targets(res.stdout.decode(errors="replace"))
            if info.active_display_id:
                return info
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        logger.debug("dumpsys display failed for %s: %s", serial, exc)

    if not allow_surfaceflinger_fallback:
        return DisplayTargetInfo(active_display_id=None, physical_display_count=0)

    try:
        res = subprocess.run(
            session.command(["-s", serial, "shell", "dumpsys", "SurfaceFlinger", "--display-id"]),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
            env=session.environment(),
        )
        if res.returncode == 0 and res.stdout:
            text = res.stdout.decode(errors="replace")
            sf_id = parse_surfaceflinger_display_id(text)
            if sf_id:
                count = len(_SF_ANY_DISPLAY_RE.findall(text))
                return DisplayTargetInfo(
                    active_display_id=sf_id,
                    physical_display_count=max(count, 1),
                )
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        logger.debug("dumpsys SurfaceFlinger --display-id failed for %s: %s", serial, exc)

    return DisplayTargetInfo(active_display_id=None, physical_display_count=0)


def clear_sync_display_cache() -> None:
    """Clear the cached multi-display IDs used by synchronous captures."""
    _SYNC_MULTI_DISPLAY_CACHE.clear()


def capture_adb_screencap_png(
    serial: str,
    *,
    adb_session: AdbSession | None = None,
    timeout: float = DEFAULT_SCREENCAP_TIMEOUT_SECONDS,
) -> bytes:
    """Capture a valid PNG screenshot via ``adb exec-out screencap -p``.

    Automatically handles multi-display/foldable devices by resolving the active
    physical display ID when ``screencap`` warns about multiple displays, and
    strips any leading non-PNG text merged into stdout by ``exec-out``.
    Raises ``OSError`` or ``subprocess.SubprocessError`` on failure.
    """
    session = adb_session or AdbSession(current_adb_endpoint())
    cache_key = (session.endpoint.identity, serial)
    now = time.monotonic()

    cached_display_id: str | None = None
    cached_entry = _SYNC_MULTI_DISPLAY_CACHE.get(cache_key)
    if cached_entry is not None:
        entry_id, entry_ts = cached_entry
        if now - entry_ts <= _SYNC_MULTI_DISPLAY_CACHE_TTL_SECONDS:
            cached_display_id = entry_id
        else:
            refreshed = query_display_target_sync(serial, adb_session=session)
            if refreshed.active_display_id:
                cached_display_id = refreshed.active_display_id
                _SYNC_MULTI_DISPLAY_CACHE[cache_key] = (cached_display_id, now)
            else:
                _SYNC_MULTI_DISPLAY_CACHE.pop(cache_key, None)

    def _exec_screencap(display_id: str | None) -> bytes:
        res = subprocess.run(
            session.command(build_screencap_args(serial, display_id=display_id)),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=True,
            env=session.environment(),
        )
        return res.stdout

    if cached_display_id is not None:
        try:
            raw = _exec_screencap(cached_display_id)
            png = extract_png_bytes(raw)
        except subprocess.CalledProcessError as exc:
            logger.debug(
                "Cached display_id %s screencap failed for %s: %s",
                cached_display_id,
                serial,
                exc,
            )
            png = None
        if png is not None:
            return png
        # Cached physical ID became stale (e.g. display topology changed); retry.
        _SYNC_MULTI_DISPLAY_CACHE.pop(cache_key, None)
        refreshed = query_display_target_sync(serial, adb_session=session)
        if refreshed.active_display_id and refreshed.active_display_id != cached_display_id:
            try:
                retry_raw = _exec_screencap(refreshed.active_display_id)
                retry_png = extract_png_bytes(retry_raw)
                if retry_png is not None:
                    _SYNC_MULTI_DISPLAY_CACHE[cache_key] = (
                        refreshed.active_display_id,
                        time.monotonic(),
                    )
                    return retry_png
            except subprocess.CalledProcessError as exc:
                logger.debug(
                    "Refreshed display_id %s screencap failed for %s: %s",
                    refreshed.active_display_id,
                    serial,
                    exc,
                )
        fallback_raw = _exec_screencap(None)
        fallback_png = extract_png_bytes(fallback_raw)
        if fallback_png is not None:
            return fallback_png
        raise OSError(f"adb screencap did not return a valid PNG for device {serial}")

    raw = _exec_screencap(None)
    png = extract_png_bytes(raw)

    if has_multi_display_warning(raw):
        info = query_display_target_sync(serial, adb_session=session)
        if info.active_display_id:
            _SYNC_MULTI_DISPLAY_CACHE[cache_key] = (info.active_display_id, time.monotonic())
            try:
                targeted_raw = _exec_screencap(info.active_display_id)
                targeted_png = extract_png_bytes(targeted_raw)
                if targeted_png is not None:
                    return targeted_png
            except (OSError, subprocess.SubprocessError) as exc:
                logger.debug(
                    "Targeted display_id %s screencap failed for %s: %s",
                    info.active_display_id,
                    serial,
                    exc,
                )

    if png is not None:
        return png

    raise OSError(f"adb screencap did not return a valid PNG for device {serial}")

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

"""Unit tests for subpath deployment support (ARTEMIS_ROOT_PATH)."""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from apps.admin_console.server import _get_rewritten_js, _rewrite_html, app
from apps.admin_console.services.media_service import MediaService
from artemis.config import WORKSPACE_ROOT


def _client(**transport_kwargs) -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=app, **transport_kwargs), base_url="http://localhost"
    )


# ---------------------------------------------------------------------------
# Middleware Redirection & Subpath Routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subpath_middleware_redirects_exact_path_without_trailing_slash(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    async with _client() as client:
        resp = await client.get("/lpx-auto/artemis", follow_redirects=False)
        assert resp.status_code == 307
        assert resp.headers["location"] == "/lpx-auto/artemis/"


@pytest.mark.asyncio
async def test_subpath_middleware_preserves_query_string_on_redirect(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    async with _client() as client:
        resp = await client.get("/lpx-auto/artemis?session=abc123", follow_redirects=False)
        assert resp.status_code == 307
        assert resp.headers["location"] == "/lpx-auto/artemis/?session=abc123"


@pytest.mark.asyncio
async def test_subpath_middleware_strips_prefix_for_api_routes(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    async with _client() as client:
        resp = await client.get("/lpx-auto/artemis/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data


@pytest.mark.asyncio
async def test_subpath_middleware_handles_already_stripped_path(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    async with _client() as client:
        resp = await client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data


# ---------------------------------------------------------------------------
# HTML Rewriting
# ---------------------------------------------------------------------------


def test_rewrite_html_replaces_base_href_and_links():
    html_input = (
        '<!DOCTYPE html><html><head><base href="/">'
        '<link rel="stylesheet" href="styles-123.css">'
        '<link rel="shortcut icon" href="/favicon.ico?v=2">'
        '<link rel="icon" href="/logo.png?v=2"></head>'
        '<body><script src="polyfills-456.js"></script>'
        '<script src="main-789.js"></script>'
        '<script>fetch("/api/status");</script></body></html>'
    )
    rewritten = _rewrite_html(html_input, "/lpx-auto/artemis")
    assert '<base href="/lpx-auto/artemis/">' in rewritten
    assert 'href="/lpx-auto/artemis/styles-123.css"' in rewritten
    assert 'src="/lpx-auto/artemis/polyfills-456.js"' in rewritten
    assert 'src="/lpx-auto/artemis/main-789.js"' in rewritten
    assert 'href="/lpx-auto/artemis/favicon.ico?v=2"' in rewritten
    assert 'href="/lpx-auto/artemis/logo.png?v=2"' in rewritten
    assert 'fetch("/lpx-auto/artemis/api/status");' in rewritten


def test_rewrite_html_leaves_content_untouched_when_root_path_empty():
    html_input = '<!DOCTYPE html><html><head><base href="/"></head></html>'
    rewritten = _rewrite_html(html_input, "")
    assert rewritten == html_input


@pytest.mark.asyncio
async def test_subpath_serves_rewritten_index_html(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    async with _client() as client:
        resp = await client.get("/lpx-auto/artemis/")
        assert resp.status_code == 200
        assert '<base href="/lpx-auto/artemis/">' in resp.text
        assert resp.headers.get("cache-control") == "no-cache, no-store, must-revalidate"


# ---------------------------------------------------------------------------
# JS Bundle Rewriting & Caching
# ---------------------------------------------------------------------------


def test_get_rewritten_js_rewrites_hardcoded_endpoints(tmp_path):
    js_file = tmp_path / "test_bundle.js"
    js_file.write_text(
        'fetch("/api/status"); new EventSource(`/api/stream`); img.src = "/images/foo.png"; '
        'video.src = "/videos/bar.mp4"; const p = "/local_file?path=abc";',
        encoding="utf-8",
    )
    rewritten_bytes = _get_rewritten_js(js_file, "/lpx-auto/artemis")
    rewritten_str = rewritten_bytes.decode("utf-8")

    assert '"/lpx-auto/artemis/api/status"' in rewritten_str
    assert "`/lpx-auto/artemis/api/stream`" in rewritten_str
    assert '"/lpx-auto/artemis/images/foo.png"' in rewritten_str
    assert '"/lpx-auto/artemis/videos/bar.mp4"' in rewritten_str
    assert '"/lpx-auto/artemis/local_file?path=abc"' in rewritten_str


# ---------------------------------------------------------------------------
# Media Service & Stream Router with Subpath
# ---------------------------------------------------------------------------


def test_media_service_path_to_video_url_with_subpath(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    test_video = WORKSPACE_ROOT / "artemis-traces" / "sample.mp4"
    url = MediaService.path_to_video_url(test_video)
    assert url.startswith("/lpx-auto/artemis/videos/")


def test_media_service_path_to_video_url_without_subpath(monkeypatch):
    monkeypatch.delenv("ARTEMIS_ROOT_PATH", raising=False)
    test_video = WORKSPACE_ROOT / "artemis-traces" / "sample.mp4"
    url = MediaService.path_to_video_url(test_video)
    assert url.startswith("/videos/")
    assert not url.startswith("/lpx-auto")


def test_media_service_resolve_video_segments_handles_subpath_url(tmp_path, monkeypatch):
    recording_dir = tmp_path / "recording_test"
    recording_dir.mkdir()
    video_file = recording_dir / "recording.mp4"
    video_file.touch()
    manifest_file = recording_dir / "recording.json"
    manifest_file.write_text(
        '{"segments": [{"file": "recording.mp4", "start": 0, "duration": 10, "width": 1080, "height": 2400}]}',
        encoding="utf-8",
    )

    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    video_url = f"/lpx-auto/artemis/videos/{video_file.as_posix().lstrip('/')}"
    segments = MediaService.resolve_video_segments(video_url)
    assert len(segments) == 1
    assert segments[0]["url"].startswith("/lpx-auto/artemis/videos/")


@pytest.mark.asyncio
async def test_stream_device_state_subpath_live_url(monkeypatch):
    monkeypatch.setenv("ARTEMIS_ROOT_PATH", "/lpx-auto/artemis")
    from unittest.mock import AsyncMock, patch

    with patch(
        "apps.admin_console.routers.stream.device_stream_service.get_device_serial",
        new=AsyncMock(return_value="device_test_123"),
    ):
        async with _client() as client:
            resp = await client.get("/api/stream/device-state?serial=device_test_123")
            assert resp.status_code == 200
            data = resp.json()
            assert data["live_stream_url"].startswith(
                "/lpx-auto/artemis/api/stream/device-live?serial=device_test_123"
            )

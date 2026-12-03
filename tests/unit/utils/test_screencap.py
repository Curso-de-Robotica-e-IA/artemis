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

"""Unit tests for multi-display safe ADB screencap utilities."""

from __future__ import annotations

from io import BytesIO
import subprocess
from unittest.mock import patch

from PIL import Image
import pytest

from artemis.clients.accessibility_client import AccessibilityClient
from artemis.runtime.adb_endpoint import AdbEndpoint, AdbSession
from artemis.utils import screencap as screencap_mod
from artemis.utils.screencap import (
    PNG_SIGNATURE,
    build_screencap_args,
    capture_adb_screencap_png,
    clear_sync_display_cache,
    extract_png_bytes,
    has_multi_display_warning,
    parse_display_targets,
    parse_surfaceflinger_display_id,
)

RAZR_MULTI_DISPLAY_WARNING = (
    b"[Warning] Multiple displays were found, but no display id was specified! "
    b"Defaulting to the first display found, however this default is not guaranteed "
    b"to be consistent across captures. A display id should be specified.\n"
    b"A display ID can be specified with the [-d display-id] option.\n"
    b'See "dumpsys SurfaceFlinger --display-id" for valid display IDs.\n'
)

RAZR_DUMPSYS_DISPLAY_UNFOLDED = """\
DISPLAY MANAGER (dumpsys display)
  mViewports=[DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=0, uniqueId='local:4630947043778501779', physicalPort=147, deviceWidth=1224, deviceHeight=2992}, DisplayViewport{type=INTERNAL, valid=true, isActive=false, displayId=1, uniqueId='local:4630947043778501780', physicalPort=148, deviceWidth=1080, deviceHeight=1272}]

Display States: size=2
---------------------
  Display Id=0
  Display State=ON
  Display Id=1
  Display State=OFF
"""

RAZR_DUMPSYS_DISPLAY_FOLDED = """\
DISPLAY MANAGER (dumpsys display)
  mViewports=[DisplayViewport{type=INTERNAL, valid=true, isActive=false, displayId=0, uniqueId='local:4630947043778501779', physicalPort=147, deviceWidth=1224, deviceHeight=2992}, DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=1, uniqueId='local:4630947043778501780', physicalPort=148, deviceWidth=1080, deviceHeight=1272}]

Display States: size=2
---------------------
  Display Id=0
  Display State=OFF
  Display Id=1
  Display State=ON
"""

RAZR_SURFACEFLINGER_OUTPUT = """\
Display 4630947043778501780 (HWC display 1): port=148 pnpId=QCM displayName=""
Display 4630947043778501779 (HWC display 0): port=147 pnpId=QCM displayName=""
"""


def _make_png(width: int = 8, height: int = 12, color: str = "blue") -> bytes:
    buf = BytesIO()
    Image.new("RGBA", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_sync_display_cache()
    yield
    clear_sync_display_cache()


def test_extract_png_bytes_handles_clean_warning_and_error_payloads():
    clean_png = _make_png()
    assert extract_png_bytes(clean_png) == clean_png
    assert extract_png_bytes(RAZR_MULTI_DISPLAY_WARNING + clean_png) == clean_png
    assert (
        extract_png_bytes(
            b"Failed to take take screenshot. Display Id '0' is not valid.\nCapturing failed.\n"
        )
        is None
    )
    assert extract_png_bytes(b"") is None


def test_has_multi_display_warning_checks_only_prefix():
    clean_png = _make_png()
    assert has_multi_display_warning(RAZR_MULTI_DISPLAY_WARNING + clean_png) is True
    assert has_multi_display_warning(RAZR_MULTI_DISPLAY_WARNING) is True
    assert has_multi_display_warning(clean_png) is False
    # Arbitrary payload bytes after PNG_SIGNATURE must not trigger warning detection.
    assert has_multi_display_warning(clean_png + b"Multiple displays were found") is False
    assert has_multi_display_warning(b"Failed to take screenshot") is False


def test_build_screencap_args():
    assert build_screencap_args("N0OJ460182") == [
        "-s",
        "N0OJ460182",
        "exec-out",
        "screencap",
        "-p",
    ]
    assert build_screencap_args("N0OJ460182", display_id="4630947043778501779") == [
        "-s",
        "N0OJ460182",
        "exec-out",
        "screencap",
        "-d",
        "4630947043778501779",
        "-p",
    ]


def test_parse_display_targets_unfolded_and_folded_flip():
    unfolded = parse_display_targets(RAZR_DUMPSYS_DISPLAY_UNFOLDED)
    assert unfolded.active_display_id == "4630947043778501779"
    assert unfolded.physical_display_count == 2
    assert unfolded.is_multi_display is True

    folded = parse_display_targets(RAZR_DUMPSYS_DISPLAY_FOLDED)
    assert folded.active_display_id == "4630947043778501780"
    assert folded.physical_display_count == 2
    assert folded.is_multi_display is True


def test_parse_display_targets_ignores_virtual_and_prefers_internal():
    single_with_virtual = """\
    mViewports=[
      DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=0, uniqueId='local:111111'},
      DisplayViewport{type=VIRTUAL, valid=true, isActive=true, displayId=2, uniqueId='virtual:scrcpy'}
    ]
    Display Id=0
    Display State=ON
    """
    info = parse_display_targets(single_with_virtual)
    assert info.active_display_id == "111111"
    assert info.physical_display_count == 1
    assert info.is_multi_display is False

    internal_and_external = """\
    mViewports=[
      DisplayViewport{type=EXTERNAL, valid=true, isActive=true, displayId=2, uniqueId='local:222222'},
      DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=0, uniqueId='local:111111'},
      DisplayViewport{type=INTERNAL, valid=false, isActive=true, displayId=3, uniqueId='local:333333'}
    ]
    Display Id=0
    Display State=ON
    Display Id=2
    Display State=ON
    """
    info_ext = parse_display_targets(internal_and_external)
    assert info_ext.active_display_id == "111111"
    assert info_ext.physical_display_count == 2
    assert info_ext.is_multi_display is True


def test_parse_surfaceflinger_display_id_prefers_hwc_zero():
    assert parse_surfaceflinger_display_id(RAZR_SURFACEFLINGER_OUTPUT) == "4630947043778501779"
    assert parse_surfaceflinger_display_id("Display 987654321\n") == "987654321"
    assert parse_surfaceflinger_display_id("") is None


def test_capture_adb_screencap_png_single_display_makes_one_call():
    session = AdbSession(AdbEndpoint.local(), adb_path="adb")
    expected_png = _make_png(10, 20)
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=expected_png, stderr=b"")

    with patch.object(screencap_mod.subprocess, "run", side_effect=fake_run):
        result = capture_adb_screencap_png("pixel-1", adb_session=session)

    assert result == expected_png
    assert len(seen_cmds) == 1
    assert "-d" not in seen_cmds[0]


def test_capture_adb_screencap_png_resolves_and_caches_flip_display():
    session = AdbSession(AdbEndpoint.local(), adb_path="adb")
    cover_png = _make_png(10, 12, "black")
    main_png = _make_png(12, 29, "green")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        if "dumpsys" in cmd and "display" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=RAZR_DUMPSYS_DISPLAY_UNFOLDED.encode(), stderr=b""
            )
        if "-d" in cmd and "4630947043778501779" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=main_png, stderr=b"")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=RAZR_MULTI_DISPLAY_WARNING + cover_png, stderr=b""
        )

    with patch.object(screencap_mod.subprocess, "run", side_effect=fake_run):
        first = capture_adb_screencap_png("N0OJ460182", adb_session=session)
        second = capture_adb_screencap_png("N0OJ460182", adb_session=session)

    assert first == main_png
    assert second == main_png
    # First call: default screencap -> dumpsys display -> targeted screencap;
    # Second call: hits cache directly with -d 4630947043778501779.
    assert len(seen_cmds) == 4
    assert seen_cmds[-1][-3:] == ["-d", "4630947043778501779", "-p"]


def test_capture_adb_screencap_png_recovers_from_stale_cached_display_id():
    session = AdbSession(AdbEndpoint.local(), adb_path="adb")
    folded_png = _make_png(10, 12, "yellow")
    screencap_mod._SYNC_MULTI_DISPLAY_CACHE[(session.endpoint.identity, "N0OJ460182")] = (
        "4630947043778501779",
        screencap_mod.time.monotonic(),
    )

    def fake_run(cmd, **_kwargs):
        if "dumpsys" in cmd and "display" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=RAZR_DUMPSYS_DISPLAY_FOLDED.encode(), stderr=b""
            )
        if "-d" in cmd and "4630947043778501779" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=b"Failed to take take screenshot. Display Id invalid.\n", stderr=b""
            )
        if "-d" in cmd and "4630947043778501780" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=folded_png, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    with patch.object(screencap_mod.subprocess, "run", side_effect=fake_run):
        result = capture_adb_screencap_png("N0OJ460182", adb_session=session)

    assert result == folded_png


def test_capture_adb_screencap_png_falls_back_to_stripped_png_if_dumpsys_fails():
    session = AdbSession(AdbEndpoint.local(), adb_path="adb")
    raw_png = _make_png(16, 32, "red")

    def fake_run(cmd, **_kwargs):
        if "dumpsys" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"err")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=RAZR_MULTI_DISPLAY_WARNING + raw_png, stderr=b""
        )

    with patch.object(screencap_mod.subprocess, "run", side_effect=fake_run):
        result = capture_adb_screencap_png("N0OJ460182", adb_session=session)

    assert result.startswith(PNG_SIGNATURE)
    assert result == raw_png


def test_capture_adb_screencap_png_raises_oserror_on_non_png_output():
    session = AdbSession(AdbEndpoint.local(), adb_path="adb")

    def fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout=b"Failed to take take screenshot.\n", stderr=b""
        )

    with patch.object(screencap_mod.subprocess, "run", side_effect=fake_run):
        with pytest.raises(OSError, match="valid PNG"):
            capture_adb_screencap_png("N0OJ460182", adb_session=session)


def test_accessibility_client_get_screenshot_decodes_multi_display_warning_output():
    client = AccessibilityClient("N0OJ460182")
    raw_png = _make_png(14, 28, "purple")

    def fake_run(cmd, **_kwargs):
        if "dumpsys" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=RAZR_MULTI_DISPLAY_WARNING + raw_png, stderr=b""
        )

    with (
        patch.object(
            screencap_mod,
            "AdbSession",
            return_value=AdbSession(AdbEndpoint.local(), adb_path="adb"),
        ),
        patch.object(screencap_mod.subprocess, "run", side_effect=fake_run),
    ):
        img = client.get_screenshot()

    assert img is not None
    assert img.size == (14, 28)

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

"""Unit tests for intelligent image downscaling for LLM vision models."""

import base64
import io

import pytest
from PIL import Image

from artemis.utils.image_scaling import draw_coordinate_grid, encode_image_for_llm


def _create_test_image_bytes(width: int, height: int, color: tuple = (255, 0, 0)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_encode_image_downscaling():
    # Large 1200 x 2400 image (aspect ratio 1:2)
    raw = _create_test_image_bytes(1200, 2400)
    b64 = encode_image_for_llm(raw, max_dim=1200)

    # Decode and check dimensions
    decoded = base64.b64decode(b64)
    with Image.open(io.BytesIO(decoded)) as im:
        assert im.height == 1200
        assert im.width == 600
        # Aspect ratio is exactly 1:2 preserved
        assert abs((im.width / im.height) - (1200 / 2400)) < 0.01


def test_encode_image_no_upscale():
    # Small 400 x 800 image
    raw = _create_test_image_bytes(400, 800)
    b64 = encode_image_for_llm(raw, max_dim=1280)

    decoded = base64.b64decode(b64)
    with Image.open(io.BytesIO(decoded)) as im:
        assert im.width == 400
        assert im.height == 800


def test_encode_image_disabled_downscaling():
    # Downscaling disabled with max_dim=0
    raw = _create_test_image_bytes(1080, 2400)
    b64 = encode_image_for_llm(raw, max_dim=0)

    decoded = base64.b64decode(b64)
    with Image.open(io.BytesIO(decoded)) as im:
        assert im.width == 1080
        assert im.height == 2400


def test_encode_image_from_base64_and_pil():
    raw = _create_test_image_bytes(1000, 2000)
    raw_b64 = base64.b64encode(raw).decode("utf-8")

    # From base64 string
    res_b64 = encode_image_for_llm(raw_b64, max_dim=1000)
    decoded = base64.b64decode(res_b64)
    with Image.open(io.BytesIO(decoded)) as im:
        assert im.height == 1000
        assert im.width == 500

    # From PIL Image instance
    pil_im = Image.new("RGB", (1000, 2000), (0, 255, 0))
    res_pil_b64 = encode_image_for_llm(pil_im, max_dim=1000)
    decoded_pil = base64.b64decode(res_pil_b64)
    with Image.open(io.BytesIO(decoded_pil)) as im:
        assert im.height == 1000
        assert im.width == 500


def test_encode_image_empty_and_fallback():
    assert encode_image_for_llm(None) == ""
    assert encode_image_for_llm(b"") == ""
    assert encode_image_for_llm("") == ""


def test_encode_image_reads_dynamic_artemis_jsonc_without_restart(tmp_path, monkeypatch):
    cfg_file = tmp_path / "artemis.jsonc"
    cfg_file.write_text(
        """{
  // Screenshot dim comment
  "default": {"provider": "google", "model": "gemini-3.8-flash"},
  "agent": {
    "image_max_dim": 1600
  }
}
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("artemis.config.paths.get_config_path", lambda name, *a, **kw: cfg_file)
    monkeypatch.setenv("ARTEMIS_IMAGE_MAX_DIM", "640")

    raw = _create_test_image_bytes(1000, 2000)

    # First read picks 1600 from artemis.jsonc (takes precedence over env var).
    b64_1600 = encode_image_for_llm(raw)
    with Image.open(io.BytesIO(base64.b64decode(b64_1600))) as im:
        assert max(im.width, im.height) == 1600

    # Updating artemis.jsonc takes effect immediately on the next call.
    cfg_file.write_text(
        '{"default": {"provider": "google", "model": "gemini-3.8-flash"}, "agent": {"image_max_dim": 720}}',
        encoding="utf-8",
    )
    b64_720 = encode_image_for_llm(raw)
    with Image.open(io.BytesIO(base64.b64decode(b64_720))) as im:
        assert max(im.width, im.height) == 720

    # 0 disables downscaling even if ARTEMIS_IMAGE_MAX_DIM env var is still set.
    cfg_file.write_text(
        '{"default": {"provider": "google", "model": "gemini-3.8-flash"}, "agent": {"image_max_dim": 0}}',
        encoding="utf-8",
    )
    b64_orig = encode_image_for_llm(raw)
    with Image.open(io.BytesIO(base64.b64decode(b64_orig))) as im:
        assert (im.width, im.height) == (1000, 2000)


def test_encode_image_falls_back_to_env_when_omitted_in_jsonc(tmp_path, monkeypatch):
    cfg_file = tmp_path / "artemis.jsonc"
    cfg_file.write_text(
        '{"default": {"provider": "google", "model": "gemini-3.8-flash"}, "agent": {}}',
        encoding="utf-8",
    )
    monkeypatch.setattr("artemis.config.paths.get_config_path", lambda name, *a, **kw: cfg_file)
    monkeypatch.setenv("ARTEMIS_IMAGE_MAX_DIM", "800")

    raw = _create_test_image_bytes(1000, 2000)
    b64_env = encode_image_for_llm(raw)
    with Image.open(io.BytesIO(base64.b64decode(b64_env))) as im:
        assert max(im.width, im.height) == 800

    monkeypatch.delenv("ARTEMIS_IMAGE_MAX_DIM", raising=False)
    monkeypatch.delenv("IMAGE_MAX_DIM", raising=False)
    monkeypatch.delenv("ARTEMIS_SCREENSHOT_MAX_DIM", raising=False)
    b64_default = encode_image_for_llm(raw)
    with Image.open(io.BytesIO(base64.b64decode(b64_default))) as im:
        assert max(im.width, im.height) == 1280


def test_draw_coordinate_grid_draws_lines_labels_without_mutating_input():
    img = Image.new("RGB", (500, 1000), color=(20, 20, 20))
    original_bytes = img.tobytes()

    out = draw_coordinate_grid(img)
    assert out.size == (500, 1000)
    assert out.mode == "RGB"
    assert img.tobytes() == original_bytes

    for coord in range(100, 1000, 100):
        x = int(round(coord / 1000.0 * 500))
        y = int(round(coord / 1000.0 * 1000))
        vx_pixel = out.getpixel((x, 525))
        hy_pixel = out.getpixel((262, y))
        assert isinstance(vx_pixel, tuple)
        assert isinstance(hy_pixel, tuple)
        assert 20 < vx_pixel[2] < 255
        assert 20 < hy_pixel[2] < 255

    sample_major = out.getpixel((100, 525))
    assert isinstance(sample_major, tuple)
    for minor_coord in range(50, 1000, 100):
        mx = int(round(minor_coord / 1000.0 * 500))
        my = int(round(minor_coord / 1000.0 * 1000))
        mv_pixel = out.getpixel((mx, 525))
        mh_pixel = out.getpixel((262, my))
        assert isinstance(mv_pixel, tuple)
        assert isinstance(mh_pixel, tuple)
        assert 20 < mv_pixel[2] < sample_major[2] < 255
        assert 20 < mh_pixel[2] < sample_major[2] < 255

    assert out.getpixel((62, 325)) == (20, 20, 20)

    top_label_has_text = any(
        isinstance(px := out.getpixel((px_x, px_y)), tuple) and px[0] > 200
        for px_x in range(240, 260)
        for px_y in range(1, 22)
    )
    left_label_has_text = any(
        isinstance(px := out.getpixel((px_x, px_y)), tuple) and px[0] > 200
        for px_x in range(1, 30)
        for px_y in range(490, 510)
    )
    assert top_label_has_text
    assert left_label_has_text

    # On light themes, minor lines remain fainter than major lines and labels retain dark outlines.
    light = Image.new("RGB", (500, 1000), color=(245, 245, 245))
    out_light = draw_coordinate_grid(light)
    major_light = out_light.getpixel((100, 525))
    minor_light = out_light.getpixel((75, 525))
    assert isinstance(major_light, tuple)
    assert isinstance(minor_light, tuple)
    assert major_light[0] < minor_light[0] < 245

    top_has_dark_outline = any(
        isinstance(px := out_light.getpixel((px_x, px_y)), tuple) and px[0] < 40
        for px_x in range(240, 260)
        for px_y in range(1, 22)
    )
    top_has_bright_text = any(
        isinstance(px := out_light.getpixel((px_x, px_y)), tuple) and px[0] > 200
        for px_x in range(240, 260)
        for px_y in range(1, 22)
    )
    assert top_has_dark_outline
    assert top_has_bright_text


def test_encode_image_for_llm_with_draw_coord_grid():
    raw = _create_test_image_bytes(600, 1200, color=(30, 30, 30))

    b64_plain = encode_image_for_llm(raw, max_dim=1200, draw_coord_grid=False)
    b64_grid = encode_image_for_llm(raw, max_dim=1200, draw_coord_grid=True)
    assert b64_grid != b64_plain

    with Image.open(io.BytesIO(base64.b64decode(b64_plain))) as plain_im:
        assert plain_im.size == (600, 1200)
        plain_center = plain_im.getpixel((300, 600))
        assert isinstance(plain_center, tuple)
        assert max(abs(c - 30) for c in plain_center) <= 5

    with Image.open(io.BytesIO(base64.b64decode(b64_grid))) as grid_im:
        assert grid_im.size == (600, 1200)
        grid_center = grid_im.getpixel((300, 600))
        minor_px = grid_im.getpixel((90, 390))
        off_grid = grid_im.getpixel((75, 390))
        assert isinstance(grid_center, tuple)
        assert isinstance(minor_px, tuple)
        assert isinstance(off_grid, tuple)
        assert grid_center[2] > 80
        assert 45 < minor_px[2] < grid_center[2]
        assert max(abs(c - 30) for c in off_grid) <= 5

    assert encode_image_for_llm(b"IMG", draw_coord_grid=True) == base64.b64encode(b"IMG").decode(
        "utf-8"
    )

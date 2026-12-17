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

"""High-visibility OpenCV overlay renderer for the smartwatch bench preview."""

from __future__ import annotations

import math
from pathlib import Path
import textwrap
import unicodedata

import cv2
import numpy as np

from artemis.vision_bench.calibration import BenchROIExtractor
from artemis.vision_bench.intents import ActionIntentType, PhysicalActionIntent

__all__ = [
    "ascii_safe",
    "draw_intent_on_image",
    "render_bench_preview",
    "save_annotated_preview",
]

# BGR colors for high contrast on both dark OLED and bright watch faces.
_COLOR_CYAN = (255, 255, 0)
_COLOR_GREEN = (60, 230, 60)
_COLOR_RED = (40, 40, 255)
_COLOR_ORANGE = (0, 165, 255)
_COLOR_YELLOW = (0, 240, 255)
_COLOR_WHITE = (245, 245, 245)
_COLOR_DARK_BG = (24, 24, 28)
_COLOR_BANNER_OK = (28, 74, 38)


def ascii_safe(text: str) -> str:
    """Strips accents so OpenCV Hershey fonts render cleanly without '?' glyphs."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return decomposed.encode("ascii", "ignore").decode("ascii")


def _draw_outlined_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    scale: float = 0.6,
    color: tuple[int, int, int] = _COLOR_WHITE,
    thickness: int = 2,
) -> None:
    clean = ascii_safe(text)
    cv2.putText(
        image,
        clean,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        clean,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_pulsing_target(
    image: np.ndarray,
    pt: tuple[int, int],
    *,
    pulse_phase: float,
    color: tuple[int, int, int],
    label: str | None = None,
    base_radius: int = 18,
) -> None:
    px, py = pt
    pulse = 0.5 + 0.5 * math.sin(pulse_phase * 2.0 * math.pi)
    outer_r = int(round(base_radius + 10 * pulse))
    inner_r = max(6, int(round(base_radius * 0.45)))
    arm = outer_r + 12

    # Dark halo for contrast on bright backgrounds.
    cv2.circle(image, (px, py), outer_r, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.circle(image, (px, py), outer_r, color, 2, cv2.LINE_AA)
    cv2.circle(image, (px, py), inner_r, _COLOR_RED, -1, cv2.LINE_AA)
    cv2.circle(image, (px, py), inner_r, _COLOR_WHITE, 2, cv2.LINE_AA)

    cv2.line(image, (px - arm, py), (px - inner_r - 3, py), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(image, (px + inner_r + 3, py), (px + arm, py), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(image, (px, py - arm), (px, py - inner_r - 3), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(image, (px, py + inner_r + 3), (px, py + arm), (0, 0, 0), 4, cv2.LINE_AA)

    cv2.line(image, (px - arm, py), (px - inner_r - 3, py), color, 2, cv2.LINE_AA)
    cv2.line(image, (px + inner_r + 3, py), (px + arm, py), color, 2, cv2.LINE_AA)
    cv2.line(image, (px, py - arm), (px, py - inner_r - 3), color, 2, cv2.LINE_AA)
    cv2.line(image, (px, py + inner_r + 3), (px, py + arm), color, 2, cv2.LINE_AA)

    if label:
        h, w = image.shape[:2]
        tx = max(8, min(w - 180, px + outer_r + 8))
        ty = max(24, min(h - 12, py - 8))
        _draw_outlined_text(image, label, (tx, ty), scale=0.55, color=color, thickness=2)


def draw_intent_on_image(
    image: np.ndarray,
    intent: PhysicalActionIntent,
    point_mapper,
    *,
    pulse_phase: float = 0.0,
) -> np.ndarray:
    """Draws the visual representation of ``intent`` onto a copy of ``image``.

    ``point_mapper(x_norm, y_norm) -> (px, py)`` maps normalized ``[0.0, 1.0]``
    smartwatch coordinates into pixel coordinates on ``image`` (either the
    rectified ROI or the raw bench camera frame via inverse homography).
    """
    canvas = image.copy()
    h, w = canvas.shape[:2]
    base_radius = max(14, int(min(w, h) * 0.045))

    if intent.intent_type == ActionIntentType.TAP and intent.point is not None:
        pt = point_mapper(intent.point.x, intent.point.y)
        tag = f"TOQUE ({intent.point.x:.2f}, {intent.point.y:.2f})"
        if intent.times > 1:
            tag = f"{intent.times}x " + tag
        _draw_pulsing_target(
            canvas,
            pt,
            pulse_phase=pulse_phase,
            color=_COLOR_CYAN,
            label=tag,
            base_radius=base_radius,
        )
    elif intent.intent_type == ActionIntentType.LONG_PRESS and intent.point is not None:
        pt = point_mapper(intent.point.x, intent.point.y)
        secs = intent.duration_ms / 1000.0
        _draw_pulsing_target(
            canvas,
            pt,
            pulse_phase=pulse_phase,
            color=_COLOR_ORANGE,
            label=f"SEGURE {secs:.1f}s",
            base_radius=base_radius + 4,
        )
    elif (
        intent.intent_type == ActionIntentType.SWIPE
        and intent.point is not None
        and intent.end_point is not None
    ):
        p1 = point_mapper(intent.point.x, intent.point.y)
        p2 = point_mapper(intent.end_point.x, intent.end_point.y)

        cv2.arrowedLine(canvas, p1, p2, (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.18)
        cv2.arrowedLine(canvas, p1, p2, _COLOR_YELLOW, 3, cv2.LINE_AA, tipLength=0.18)

        # Animated travelling finger dot along the swipe vector.
        t = pulse_phase % 1.0
        mx = int(round(p1[0] + (p2[0] - p1[0]) * t))
        my = int(round(p1[1] + (p2[1] - p1[1]) * t))
        cv2.circle(canvas, (mx, my), max(6, base_radius // 2), _COLOR_CYAN, -1, cv2.LINE_AA)

        cv2.circle(canvas, p1, max(10, base_radius // 2 + 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, max(8, base_radius // 2), _COLOR_GREEN, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, max(10, base_radius // 2 + 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, max(8, base_radius // 2), _COLOR_RED, -1, cv2.LINE_AA)

        _draw_outlined_text(
            canvas,
            "INICIO",
            (max(8, p1[0] - 28), max(22, p1[1] - 16)),
            scale=0.52,
            color=_COLOR_GREEN,
        )
        _draw_outlined_text(
            canvas,
            "FIM",
            (max(8, p2[0] - 16), min(h - 10, p2[1] + 24)),
            scale=0.52,
            color=_COLOR_RED,
        )
    elif intent.intent_type == ActionIntentType.TAP_SEQUENCE and intent.points:
        mapped = [point_mapper(p.x, p.y) for p in intent.points]
        for idx in range(len(mapped) - 1):
            cv2.line(canvas, mapped[idx], mapped[idx + 1], (0, 0, 0), 5, cv2.LINE_AA)
            cv2.line(canvas, mapped[idx], mapped[idx + 1], _COLOR_YELLOW, 2, cv2.LINE_AA)
        for idx, pt in enumerate(mapped, start=1):
            _draw_pulsing_target(
                canvas,
                pt,
                pulse_phase=(pulse_phase + idx * 0.2) % 1.0,
                color=_COLOR_CYAN if idx == 1 else _COLOR_ORANGE,
                label=f"[{idx}]",
                base_radius=max(12, base_radius - 3),
            )
    elif intent.intent_type == ActionIntentType.WAIT:
        secs = intent.duration_ms / 1000.0
        _draw_outlined_text(
            canvas,
            f"AGUARDE {secs:.1f}s (NAO TOQUE)",
            (max(12, w // 2 - 140), h // 2),
            scale=0.72,
            color=_COLOR_YELLOW,
        )

    return canvas


def render_bench_preview(
    camera_frame_bgr: np.ndarray,
    roi_frame_bgr: np.ndarray,
    extractor: BenchROIExtractor,
    intent: PhysicalActionIntent | None = None,
    *,
    pulse_phase: float = 0.0,
    footer_hint: str = (
        "Execute no smartwatch, RETIRE A MAO da camera e pressione [ESPACO] ou [ENTER] "
        "| [S] Pular | [ESC] Cancelar"
    ),
    target_height: int = 520,
) -> np.ndarray:
    """Builds a side-by-side preview (Camera Frame + Rectified Watch ROI) with HUD banners."""
    cam_vis = camera_frame_bgr.copy()
    roi_vis = roi_frame_bgr.copy()

    # Outline calibrated smartwatch screen region on the camera feed.
    quad = extractor.camera_quad_polygon()
    cv2.polylines(cam_vis, [quad], isClosed=True, color=_COLOR_GREEN, thickness=2, lineType=cv2.LINE_AA)

    if intent is not None:
        cam_vis = draw_intent_on_image(
            cam_vis,
            intent,
            extractor.norm_to_camera_px,
            pulse_phase=pulse_phase,
        )
        roi_vis = draw_intent_on_image(
            roi_vis,
            intent,
            extractor.norm_to_roi_px,
            pulse_phase=pulse_phase,
        )

    # Resize both panels to a consistent viewing height.
    panel_h = max(240, int(target_height))
    cam_h, cam_w = cam_vis.shape[:2]
    roi_h, roi_w = roi_vis.shape[:2]

    cam_scaled_w = max(240, int(round(cam_w * (panel_h / float(cam_h)))))
    roi_scaled_w = max(240, int(round(roi_w * (panel_h / float(roi_h)))))

    cam_panel = cv2.resize(cam_vis, (cam_scaled_w, panel_h), interpolation=cv2.INTER_AREA)
    roi_panel = cv2.resize(roi_vis, (roi_scaled_w, panel_h), interpolation=cv2.INTER_AREA)

    _draw_outlined_text(cam_panel, "CAMERA DA BANCADA (AO VIVO)", (12, 26), scale=0.58, color=_COLOR_GREEN)
    _draw_outlined_text(roi_panel, "SMARTWATCH (ROI RETIFICADA)", (12, 26), scale=0.58, color=_COLOR_CYAN)

    divider = np.full((panel_h, 6, 3), 50, dtype=np.uint8)
    body = np.hstack([cam_panel, divider, roi_panel])
    total_w = body.shape[1]

    # Build top HUD banner with action instruction + agent rationale.
    header_lines: list[tuple[str, tuple[int, int, int], float]] = []
    if intent is not None:
        step_prefix = f"[Passo {intent.step_number}] " if intent.step_number else ""
        header_lines.append((step_prefix + intent.human_instruction_pt(), _COLOR_YELLOW, 0.72))
        if intent.target_description:
            header_lines.append((f"Alvo: {intent.target_description}", _COLOR_CYAN, 0.56))
        if intent.rationale:
            flat_reason = " ".join(str(intent.rationale).split())
            wrapped = textwrap.wrap(f"Justificativa: {flat_reason}", width=max(60, total_w // 11))
            for line in wrapped[:2]:
                header_lines.append((line, _COLOR_WHITE, 0.50))
    else:
        header_lines.append(("ARTEMIS - MODO VISAO DE BANCADA (SMARTWATCH)", _COLOR_CYAN, 0.68))

    header_h = 20 + len(header_lines) * 28
    header = np.full((header_h, total_w, 3), _COLOR_DARK_BG, dtype=np.uint8)
    y_cursor = 28
    for text, color, scale in header_lines:
        _draw_outlined_text(header, text, (14, y_cursor), scale=scale, color=color, thickness=2)
        y_cursor += 28

    footer_h = 44
    footer = np.full((footer_h, total_w, 3), _COLOR_BANNER_OK, dtype=np.uint8)
    _draw_outlined_text(footer, footer_hint, (14, 28), scale=0.55, color=_COLOR_WHITE, thickness=1)

    return np.vstack([header, body, footer])


def save_annotated_preview(
    output_path: str | Path,
    camera_frame_bgr: np.ndarray,
    roi_frame_bgr: np.ndarray,
    extractor: BenchROIExtractor,
    intent: PhysicalActionIntent,
) -> Path:
    """Renders and writes an annotated bench preview PNG to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas = render_bench_preview(
        camera_frame_bgr,
        roi_frame_bgr,
        extractor,
        intent,
        pulse_phase=0.25,
    )
    cv2.imwrite(str(target), canvas)
    return target

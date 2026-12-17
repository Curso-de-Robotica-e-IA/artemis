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

"""One-time interactive homography calibration tool for the static 3D smartwatch rig."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
    DEFAULT_BENCH_CALIBRATION_PATH,
    DeviceType,
    compute_rect_output_size,
    quad_from_cardinal_points,
    rotate_frame,
)
from artemis.vision_bench.camera import create_frame_source, optics_from_calibration
from artemis.vision_bench.overlay import ascii_safe

__all__ = ["calibrate_bench_camera"]

_RECT_LABELS = ["1: Sup-Esq (TL)", "2: Sup-Dir (TR)", "3: Inf-Dir (BR)", "4: Inf-Esq (BL)"]
_CIRCLE_LABELS = ["1: Topo (12h)", "2: Direita (3h)", "3: Base (6h)", "4: Esquerda (9h)"]


def calibrate_bench_camera(
    camera_source: str | int = "0",
    *,
    output_path: str | Path = DEFAULT_BENCH_CALIBRATION_PATH,
    screen_shape: Literal["rect", "circle"] = "rect",
    output_width: int = 480,
    output_height: int = 480,
    rotation_deg: Literal[0, 90, 180, 270] = 0,
    apply_circular_mask: bool | None = None,
    apply_clahe: bool = False,
    profile_id: str | None = None,
    display_name: str | None = None,
    device_type: DeviceType | None = None,
) -> BenchCalibration:
    """Opens the static bench camera and lets the operator click 4 reference points once.

    * For ``screen_shape='rect'``: click the 4 watch screen corners in clockwise order
      (Top-Left -> Top-Right -> Bottom-Right -> Bottom-Left).
    * For ``screen_shape='circle'``: click the 4 cardinal bezel edges (12h -> 3h -> 6h -> 9h);
      the circumscribing homography quad is computed automatically.

    Keys during calibration:
      - Left Click: add reference point
      - ``C`` / Right Click: clear points
      - ``R``: rotate camera frame +90 deg
      - ``M``: toggle circular mask
      - ``T``: toggle rect / circle mode
      - ``S`` or ``ENTER`` (once 4 points are selected): save calibration JSON and exit
      - ``ESC`` / ``Q``: cancel without saving
    """
    existing_cal: BenchCalibration | None = None
    out_target = Path(output_path)
    if out_target.exists():
        try:
            existing_cal = BenchCalibration.load(out_target)
        except (OSError, ValueError):
            existing_cal = None

    saved_optics = optics_from_calibration(existing_cal)
    source = create_frame_source(camera_source, optics=saved_optics)
    source.open()

    points: list[tuple[int, int]] = []
    current_shape: Literal["rect", "circle"] = screen_shape
    current_rotation: Literal[0, 90, 180, 270] = rotation_deg
    circular_mask = (
        apply_circular_mask if apply_circular_mask is not None else (screen_shape == "circle")
    )
    window_name = "Artemis - Calibracao Fixa da Bancada Optica (Multi-DUT)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((int(x), int(y)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            points.clear()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _on_mouse)

    print("\n" + "=" * 76)
    print("  ARTEMIS — CALIBRACAO FIXA DA BANCADA OPTICA (MULTI-DUT)")
    print("-" * 76)
    print(f"  Camera: {camera_source} | Destino: {output_path}")
    print("  Clique nos 4 pontos da tela do dispositivo sob a camera:")
    print("    - Modo RETANGULAR: Sup-Esq -> Sup-Dir -> Inf-Dir -> Inf-Esq")
    print("    - Modo CIRCULAR:   Topo (12h) -> Direita (3h) -> Base (6h) -> Esquerda (9h)")
    print("  Atalhos: [T] Retangular/Circular | [R] Girar 90° | [M] Mascara circular")
    print("           [C] Limpar pontos | [ENTER/S] Salvar | [ESC/Q] Cancelar")
    print("=" * 76 + "\n", flush=True)

    saved_calibration: BenchCalibration | None = None
    try:
        while True:
            raw = source.read_frame(timeout_s=5.0)
            frame = rotate_frame(raw, current_rotation)
            fh, fw = frame.shape[:2]
            vis = frame.copy()

            labels = _CIRCLE_LABELS if current_shape == "circle" else _RECT_LABELS

            for idx, (px, py) in enumerate(points):
                cv2.circle(vis, (px, py), 7, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (px, py), 10, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    ascii_safe(labels[idx]),
                    (px + 10, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            roi_preview: np.ndarray | None = None
            candidate_cal: BenchCalibration | None = None

            if len(points) == 4:
                if current_shape == "circle":
                    quad = quad_from_cardinal_points(points[0], points[1], points[2], points[3])
                    eff_out_w, eff_out_h = output_width, output_height
                else:
                    quad = [[float(px), float(py)] for px, py in points]
                    if output_width == output_height:
                        eff_out_w, eff_out_h = compute_rect_output_size(
                            quad, target_long_side=max(output_width, output_height)
                        )
                    else:
                        eff_out_w, eff_out_h = output_width, output_height

                candidate_cal = BenchCalibration(
                    profile_id=profile_id or (existing_cal.profile_id if existing_cal else None),
                    display_name=display_name or (existing_cal.display_name if existing_cal else None),
                    device_type=device_type or (existing_cal.device_type if existing_cal else "smartwatch"),
                    camera_source=str(camera_source),
                    preferred_resolution=(
                        existing_cal.preferred_resolution if existing_cal else None
                    ),
                    screen_shape=current_shape,
                    source_quad=quad,
                    output_width=eff_out_w,
                    output_height=eff_out_h,
                    rotation_deg=current_rotation,
                    camera_rotation_deg=current_rotation,
                    apply_circular_mask=circular_mask,
                    apply_clahe=apply_clahe,
                    camera_frame_size=(fw, fh),
                    autofocus=existing_cal.autofocus if existing_cal else None,
                    focus_value=existing_cal.focus_value if existing_cal else None,
                    exposure=existing_cal.exposure if existing_cal else None,
                    brightness=existing_cal.brightness if existing_cal else None,
                    laplacian_baseline=existing_cal.laplacian_baseline if existing_cal else None,
                    camera_backend=existing_cal.camera_backend if existing_cal else None,
                )
                extractor = BenchROIExtractor(candidate_cal)
                cv2.polylines(
                    vis,
                    [extractor.camera_quad_polygon()],
                    isClosed=True,
                    color=(60, 230, 60),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
                roi_preview = extractor.extract(frame, already_rotated=True)
            elif len(points) >= 2:
                pts_arr = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts_arr], isClosed=False, color=(0, 200, 255), thickness=2)

            next_hint = (
                f"Proximo clique: {labels[len(points)]}"
                if len(points) < 4
                else "4 pontos OK! Pressione [ENTER] ou [S] para salvar."
            )
            cv2.rectangle(vis, (0, 0), (fw, 58), (20, 20, 24), -1)
            cv2.putText(
                vis,
                ascii_safe(
                    f"Modo: {current_shape.upper()} | Rot: {current_rotation}deg | "
                    f"Mascara: {'ON' if circular_mask else 'OFF'}"
                ),
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                ascii_safe(next_hint),
                (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (60, 230, 60) if len(points) == 4 else (245, 245, 245),
                2,
                cv2.LINE_AA,
            )

            if roi_preview is not None:
                rh, rw = roi_preview.shape[:2]
                target_w = max(200, int(round(rw * (fh / float(rh)))))
                resized_roi = cv2.resize(roi_preview, (target_w, fh), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    resized_roi,
                    "PREVIEW ROI RETIFICADA",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                display = np.hstack([vis, np.full((fh, 6, 3), 60, dtype=np.uint8), resized_roi])
            else:
                display = vis

            cv2.imshow(window_name, display)
            key = cv2.waitKey(25) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                raise KeyboardInterrupt("Calibracao cancelada pelo usuario.")
            if key in (ord("c"), ord("C")):
                points.clear()
            elif key in (ord("r"), ord("R")):
                rotation_cycle: dict[int, Literal[0, 90, 180, 270]] = {
                    0: 90,
                    90: 180,
                    180: 270,
                    270: 0,
                }
                current_rotation = rotation_cycle[current_rotation]
                points.clear()
            elif key in (ord("m"), ord("M")):
                circular_mask = not circular_mask
            elif key in (ord("t"), ord("T")):
                current_shape = "circle" if current_shape == "rect" else "rect"
                circular_mask = current_shape == "circle"
                points.clear()
            elif key in (13, 10, ord("s"), ord("S")) and candidate_cal is not None:
                saved_path = candidate_cal.save(output_path)
                saved_calibration = candidate_cal
                print(f"✅ Calibracao salva com sucesso em: {saved_path}", flush=True)
                break
    finally:
        source.close()
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass

    assert saved_calibration is not None
    return saved_calibration

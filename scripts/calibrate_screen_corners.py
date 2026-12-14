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

"""Interactive CLI to calibrate 4 normalized phone screen corners for manual camera cropping."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from artemis.config.settings import VALID_PHYSICAL_CAMERA_ROTATIONS, settings
from artemis.interfaces.touch_api.aruco_crop import (
    ManualScreenCropConfig,
    ManualScreenCropResult,
    NormalizedCorner,
    apply_manual_screen_crop,
    format_manual_screen_corners,
)

_CORNER_LABELS: tuple[str, ...] = ("TL", "TR", "BR", "BL")
_MAIN_WINDOW = "Calibrate Screen Corners (TL, TR, BR, BL)"
_PREVIEW_WINDOW = "Warped Screen Preview"


def _camera_backends() -> list[tuple[str, int | None]]:
    if sys.platform == "win32":
        backends: list[tuple[str, int | None]] = []
        for name, attr in (("DSHOW", "CAP_DSHOW"), ("MSMF", "CAP_MSMF")):
            flag = getattr(cv2, attr, None)
            if isinstance(flag, int):
                backends.append((name, flag))
        if backends:
            return backends
    return [("DEFAULT", None)]


def _default_camera_index() -> int:
    raw = os.environ.get("PHYSICAL_CAMERA_INDEX")
    if raw is not None and raw.strip().strip("\"'"):
        return int(raw.strip().strip("\"'"))
    return int(getattr(settings, "PHYSICAL_CAMERA_INDEX", 0))


def _default_camera_rotation() -> int:
    raw = os.environ.get("PHYSICAL_CAMERA_ROTATION")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                angle = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_ROTATION={raw!r}; "
                    "expected one of 0, 90, 180, or 270 degrees."
                ) from exc
            if angle not in VALID_PHYSICAL_CAMERA_ROTATIONS:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_ROTATION={angle}; "
                    "expected one of 0, 90, 180, or 270 degrees."
                )
            return angle
    configured = getattr(settings, "PHYSICAL_CAMERA_ROTATION", 0)
    if isinstance(configured, bool):
        raise ValueError(
            "Invalid PHYSICAL_CAMERA_ROTATION; expected one of 0, 90, 180, or 270 degrees."
        )
    try:
        angle = int(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={configured!r}; "
            "expected one of 0, 90, 180, or 270 degrees."
        ) from exc
    if angle not in VALID_PHYSICAL_CAMERA_ROTATIONS:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={angle}; "
            "expected one of 0, 90, 180, or 270 degrees."
        )
    return angle


def _read_env_or_setting_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            value = int(cleaned)
            if value <= 0:
                raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
            return value
    value = int(getattr(settings, key, default))
    if value <= 0:
        raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
    return value


def _read_optional_positive_int(key: str) -> int | None:
    raw = os.environ.get(key)
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if not cleaned:
            return None
        value = int(cleaned)
        if value <= 0:
            raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
        return value
    configured = getattr(settings, key, None)
    if configured is None:
        return None
    if isinstance(configured, bool):
        raise ValueError(f"Invalid {key}; expected a positive integer.")
    value = int(configured)
    if value <= 0:
        raise ValueError(f"Invalid {key}={value}; expected a positive integer.")
    return value


def _read_optional_fourcc() -> str | None:
    raw = os.environ.get("PHYSICAL_CAMERA_FOURCC")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if not cleaned:
            return None
        if len(cleaned) != 4 or not cleaned.isascii():
            raise ValueError(
                f"Invalid PHYSICAL_CAMERA_FOURCC={raw!r}; "
                "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
            )
        return cleaned
    configured = getattr(settings, "PHYSICAL_CAMERA_FOURCC", None)
    if configured is None:
        return None
    cleaned = str(configured).strip().strip("\"'")
    if not cleaned:
        return None
    if len(cleaned) != 4 or not cleaned.isascii():
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_FOURCC={configured!r}; "
            "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
        )
    return cleaned


def _apply_capture_settings(
    cap: Any,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    fourcc: str | None = None,
) -> None:
    """Applies optional OpenCV VideoCapture FOURCC, resolution, FPS, and buffer settings."""
    steps: list[tuple[int, int | float]] = [(cv2.CAP_PROP_BUFFERSIZE, 1)]
    if fourcc is not None:
        try:
            fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
            steps.append((cv2.CAP_PROP_FOURCC, fourcc_code))
        except (cv2.error, AttributeError, TypeError, ValueError):
            pass
    if width is not None:
        steps.append((cv2.CAP_PROP_FRAME_WIDTH, width))
    if height is not None:
        steps.append((cv2.CAP_PROP_FRAME_HEIGHT, height))
    if fps is not None:
        steps.append((cv2.CAP_PROP_FPS, fps))

    for prop_id, prop_value in steps:
        try:
            cap.set(prop_id, prop_value)
        except (cv2.error, AttributeError, TypeError, ValueError):
            pass


def capture_camera_frame(
    camera_index: int,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    fourcc: str | None = None,
) -> np.ndarray:
    """Captures one steady-state frame from the configured physical camera index."""
    tried: list[str] = []
    for backend_name, backend_flag in _camera_backends():
        tried.append(backend_name)
        cap = (
            cv2.VideoCapture(camera_index)
            if backend_flag is None
            else cv2.VideoCapture(camera_index, backend_flag)
        )
        try:
            if cap is None or not cap.isOpened():
                continue
            _apply_capture_settings(cap, width=width, height=height, fps=fps, fourcc=fourcc)
            for _ in range(2):
                cap.grab()
                time.sleep(0.03)
            for _ in range(3):
                ret, frame = cap.read()
                if ret and frame is not None and getattr(frame, "size", 0) > 0:
                    return frame
                time.sleep(0.05)
        finally:
            if cap is not None:
                cap.release()
    raise RuntimeError(
        f"Failed to capture a frame from camera index {camera_index} "
        f"(tried backends: {', '.join(tried)})."
    )


def _rotate_frame_clockwise(frame: np.ndarray, degrees: int) -> np.ndarray:
    """Rotates a camera frame clockwise by 0, 90, 180, or 270 degrees."""
    if isinstance(degrees, bool) or degrees not in VALID_PHYSICAL_CAMERA_ROTATIONS:
        raise ValueError(
            f"Invalid PHYSICAL_CAMERA_ROTATION={degrees!r}; "
            "expected one of 0, 90, 180, or 270 degrees."
        )
    if degrees == 0:
        return frame
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


def compute_display_scale(frame_width: int, frame_height: int, max_dim: int = 900) -> float:
    """Returns a downscale factor in ``(0, 1]`` so frames fit comfortably in a GUI window."""
    if frame_width <= 0 or frame_height <= 0 or max_dim <= 0:
        raise ValueError("Frame dimensions and max_dim must be positive integers.")
    return min(1.0, float(max_dim) / float(max(frame_width, frame_height)))


def display_point_to_normalized(
    disp_x: float,
    disp_y: float,
    frame_width: int,
    frame_height: int,
    display_scale: float,
) -> NormalizedCorner:
    """Converts a clicked GUI display coordinate into clamped ``[0.0, 1.0]`` normalized coords."""
    if frame_width <= 0 or frame_height <= 0 or display_scale <= 0.0:
        raise ValueError("Frame dimensions and display_scale must be positive.")
    orig_x = float(disp_x) / float(display_scale)
    orig_y = float(disp_y) / float(display_scale)
    scale_x = float(max(1, frame_width - 1))
    scale_y = float(max(1, frame_height - 1))
    nx = min(1.0, max(0.0, orig_x / scale_x))
    ny = min(1.0, max(0.0, orig_y / scale_y))
    return (nx, ny)


def _resize_for_display(image: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    frame_h, frame_w = int(image.shape[0]), int(image.shape[1])
    scale = compute_display_scale(frame_w, frame_h, max_dim=max_dim)
    if scale >= 1.0:
        return image.copy(), 1.0
    disp_w = max(1, int(round(frame_w * scale)))
    disp_h = max(1, int(round(frame_h * scale)))
    return cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA), scale


def render_calibration_overlay(
    display_frame: np.ndarray,
    corners_norm: Sequence[NormalizedCorner],
    *,
    frame_width: int,
    frame_height: int,
    display_scale: float,
    error_message: str | None = None,
) -> np.ndarray:
    """Draws corner markers, quad edges, and instructions onto a copy of ``display_frame``."""
    canvas = display_frame.copy()
    scale_x = float(max(1, frame_width - 1))
    scale_y = float(max(1, frame_height - 1))

    disp_points: list[tuple[int, int]] = []
    for nx, ny in corners_norm:
        dx = int(round(nx * scale_x * display_scale))
        dy = int(round(ny * scale_y * display_scale))
        disp_points.append((dx, dy))

    if len(disp_points) >= 2:
        pts_arr = np.array(disp_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas,
            [pts_arr],
            isClosed=(len(disp_points) == 4),
            color=(0, 255, 0),
            thickness=2,
        )

    for idx, (dx, dy) in enumerate(disp_points):
        label = _CORNER_LABELS[idx] if idx < len(_CORNER_LABELS) else f"P{idx + 1}"
        cv2.circle(canvas, (dx, dy), 6, (0, 255, 0), -1)
        cv2.putText(
            canvas,
            label,
            (dx + 8, max(24, dy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if len(corners_norm) < 4:
        next_label = _CORNER_LABELS[len(corners_norm)]
        status_text = (
            f"Click {next_label} ({len(corners_norm)}/4) | "
            "Right-click/U: Undo | R: Reset | Q/Esc: Cancel"
        )
    else:
        status_text = "4/4 corners set | Enter/Space/Y: Accept | U: Undo | R: Reset | Q/Esc: Cancel"

    banner_h = 60 if error_message else 34
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_h), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        status_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    if error_message:
        cv2.putText(
            canvas,
            error_message[:100],
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (80, 80, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _safe_close_window(win_name: str) -> None:
    try:
        cv2.destroyWindow(win_name)
    except cv2.error:
        pass


def _window_visible(win_name: str) -> bool | None:
    try:
        prop = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return None
    return bool(prop >= 1.0)


def run_interactive_corner_picker(
    frame: np.ndarray,
    *,
    output_width: int,
    output_height: int,
    max_window_dim: int = 900,
) -> tuple[ManualScreenCropConfig, ManualScreenCropResult] | None:
    """Opens an OpenCV GUI for clicking 4 TL,TR,BR,BL corners and previewing the warp."""
    if frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("Cannot calibrate screen corners on an empty frame.")

    frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
    display_base, display_scale = _resize_for_display(frame, max_window_dim)

    corners: list[NormalizedCorner] = []
    latest_valid: tuple[ManualScreenCropConfig, ManualScreenCropResult] | None = None
    error_message: str | None = None
    preview_open = False
    needs_eval = False
    window_tracking_active = False

    def _clear_selection_preview() -> None:
        nonlocal latest_valid, error_message, preview_open
        latest_valid = None
        error_message = None
        if preview_open:
            _safe_close_window(_PREVIEW_WINDOW)
            preview_open = False

    def _evaluate_if_needed() -> None:
        nonlocal needs_eval, latest_valid, error_message, preview_open
        if not needs_eval:
            return
        needs_eval = False
        if len(corners) != 4:
            return
        try:
            cfg = ManualScreenCropConfig(
                corners=(corners[0], corners[1], corners[2], corners[3]),
                output_width=output_width,
                output_height=output_height,
            )
            res = apply_manual_screen_crop(frame, cfg)
        except (ValueError, cv2.error) as exc:
            latest_valid = None
            error_message = str(exc)
            if preview_open:
                _safe_close_window(_PREVIEW_WINDOW)
                preview_open = False
            return

        latest_valid = (cfg, res)
        error_message = None
        preview_img, _ = _resize_for_display(res.image, max_window_dim)
        cv2.imshow(_PREVIEW_WINDOW, preview_img)
        preview_open = True

    def _on_mouse(event: int, x: int, y: int, _flags: int, _userdata: Any) -> None:
        nonlocal needs_eval
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(corners) < 4:
                corners.append(
                    display_point_to_normalized(x, y, frame_w, frame_h, display_scale)
                )
                needs_eval = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            if corners:
                corners.pop()
                _clear_selection_preview()

    try:
        cv2.namedWindow(_MAIN_WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(_MAIN_WINDOW, _on_mouse)

        while True:
            _evaluate_if_needed()
            overlay = render_calibration_overlay(
                display_base,
                corners,
                frame_width=frame_w,
                frame_height=frame_h,
                display_scale=display_scale,
                error_message=error_message,
            )
            cv2.imshow(_MAIN_WINDOW, overlay)

            visible = _window_visible(_MAIN_WINDOW)
            if visible is True:
                window_tracking_active = True
            elif window_tracking_active and visible is not True:
                return None

            raw_key = cv2.waitKey(30)
            _evaluate_if_needed()
            key = raw_key & 0xFF if raw_key != -1 else -1

            if key in (27, ord("q"), ord("Q")):
                return None
            if key in (13, 10, 32, ord("y"), ord("Y")) and latest_valid is not None:
                return latest_valid
            if key in (8, 127, ord("u"), ord("U"), ord("z"), ord("Z")):
                if corners:
                    corners.pop()
                    _clear_selection_preview()
            elif key in (ord("r"), ord("R")):
                corners.clear()
                _clear_selection_preview()
    finally:
        cv2.destroyAllWindows()


def save_calibration_previews(
    frame: np.ndarray,
    config: ManualScreenCropConfig,
    result: ManualScreenCropResult,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Saves annotated corner overlay and warped preview images into ``output_dir``."""
    _ = config
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    pts_int = np.round(result.pixel_points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(annotated, [pts_int], isClosed=True, color=(0, 255, 0), thickness=2)
    for pt, label in zip(result.pixel_points, _CORNER_LABELS, strict=True):
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        cv2.circle(annotated, (px, py), 6, (0, 255, 0), -1)
        cv2.putText(
            annotated,
            label,
            (px + 8, max(24, py - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    corners_path = output_dir / "manual_corners_preview.jpg"
    warped_path = output_dir / "manual_warped_preview.jpg"
    cv2.imwrite(str(corners_path), annotated)
    cv2.imwrite(str(warped_path), result.image)
    return corners_path, warped_path


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value!r}.")
    return parsed


def _fourcc_arg(value: str) -> str:
    cleaned = value.strip().strip("\"'")
    if len(cleaned) != 4 or not cleaned.isascii():
        raise argparse.ArgumentTypeError(
            f"Expected a 4-character ASCII FOURCC code, got {value!r}."
        )
    return cleaned


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capture a frame from PHYSICAL_CAMERA_INDEX (or load an image), apply "
            "PHYSICAL_CAMERA_ROTATION, interactively click TL/TR/BR/BL phone screen corners, "
            "preview the perspective warp, and print MANUAL_SCREEN_CORNERS for .env."
        )
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=_default_camera_index(),
        help="OpenCV camera index (defaults to PHYSICAL_CAMERA_INDEX).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=VALID_PHYSICAL_CAMERA_ROTATIONS,
        default=_default_camera_rotation(),
        help=(
            "Clockwise rotation in degrees applied before picking corners "
            "(0, 90, 180, or 270; defaults to PHYSICAL_CAMERA_ROTATION)."
        ),
    )
    parser.add_argument(
        "--capture-width",
        type=_positive_int_arg,
        default=_read_optional_positive_int("PHYSICAL_CAMERA_WIDTH"),
        help="Optional camera capture width (defaults to PHYSICAL_CAMERA_WIDTH).",
    )
    parser.add_argument(
        "--capture-height",
        type=_positive_int_arg,
        default=_read_optional_positive_int("PHYSICAL_CAMERA_HEIGHT"),
        help="Optional camera capture height (defaults to PHYSICAL_CAMERA_HEIGHT).",
    )
    parser.add_argument(
        "--fps",
        type=_positive_int_arg,
        default=_read_optional_positive_int("PHYSICAL_CAMERA_FPS"),
        help="Optional camera capture FPS (defaults to PHYSICAL_CAMERA_FPS).",
    )
    parser.add_argument(
        "--fourcc",
        type=_fourcc_arg,
        default=_read_optional_fourcc(),
        help="Optional 4-char ASCII FOURCC code (defaults to PHYSICAL_CAMERA_FOURCC).",
    )
    parser.add_argument(
        "--width",
        type=_positive_int_arg,
        default=_read_env_or_setting_int("ARUCO_OUTPUT_WIDTH", 720),
        help="Target rectified output width in pixels (defaults to ARUCO_OUTPUT_WIDTH).",
    )
    parser.add_argument(
        "--height",
        type=_positive_int_arg,
        default=_read_env_or_setting_int("ARUCO_OUTPUT_HEIGHT", 1600),
        help="Target rectified output height in pixels (defaults to ARUCO_OUTPUT_HEIGHT).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to an existing image file instead of opening a physical camera.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save annotated corner and warped preview images.",
    )
    parser.add_argument(
        "--max-window-dim",
        type=_positive_int_arg,
        default=900,
        help="Maximum width/height in pixels for OpenCV calibration preview windows (default: 900).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for calibrating manual 4-corner perspective screen cropping."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            print(f"ERROR: Could not load image at {args.image}", file=sys.stderr)
            return 1
    else:
        frame = capture_camera_frame(
            args.camera_index,
            width=args.capture_width,
            height=args.capture_height,
            fps=args.fps,
            fourcc=args.fourcc,
        )

    frame = _rotate_frame_clockwise(frame, args.rotate)
    picked = run_interactive_corner_picker(
        frame,
        output_width=args.width,
        output_height=args.height,
        max_window_dim=args.max_window_dim,
    )
    if picked is None:
        print("Calibration cancelled; no MANUAL_SCREEN_CORNERS generated.")
        return 1

    cfg, result = picked
    if args.output_dir is not None:
        corners_path, warped_path = save_calibration_previews(frame, cfg, result, args.output_dir)
        print(f"Saved corners preview: {corners_path}")
        print(f"Saved warped preview: {warped_path}")

    corners_str = format_manual_screen_corners(cfg.corners)
    print("\nRecommended .env configuration:")
    print("USE_PHYSICAL_CAMERA=true")
    print(f"PHYSICAL_CAMERA_INDEX={args.camera_index}")
    print(f"PHYSICAL_CAMERA_ROTATION={args.rotate}")
    print("USE_ARUCO_CROP=false")
    print("USE_MANUAL_SCREEN_CROP=true")
    print(f"ARUCO_OUTPUT_WIDTH={cfg.output_width}")
    print(f"ARUCO_OUTPUT_HEIGHT={cfg.output_height}")
    print(f"MANUAL_SCREEN_CORNERS={corners_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

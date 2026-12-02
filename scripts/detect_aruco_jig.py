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

"""Diagnostic CLI to identify the ArUco dictionary and markers on a physical camera jig."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from artemis.config.settings import VALID_PHYSICAL_CAMERA_ROTATIONS, settings
from artemis.interfaces.touch_api.aruco_crop import (
    COMMON_ARUCO_DICTS,
    ArucoCropConfig,
    ArucoDetectionResult,
    ArucoScreenCropper,
    detect_aruco_quad,
    resolve_aruco_dictionary,
)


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


def capture_single_frame(camera_index: int) -> np.ndarray:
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


def scan_dictionaries(
    frame: np.ndarray,
    dict_names: Sequence[str] | None = None,
) -> list[ArucoDetectionResult]:
    """Scans a frame across ArUco dictionaries and returns results with >= 1 detected marker."""
    candidates = list(dict_names) if dict_names else list(COMMON_ARUCO_DICTS)
    hits: list[ArucoDetectionResult] = []
    seen: set[str] = set()
    for candidate in candidates:
        canonical, _ = resolve_aruco_dictionary(candidate)
        if canonical in seen:
            continue
        seen.add(canonical)
        res = detect_aruco_quad(frame, canonical)
        if res.ids:
            hits.append(res)
    hits.sort(
        key=lambda r: (
            1 if r.ordered_points is not None else 0,
            len(r.ids),
        ),
        reverse=True,
    )
    return hits


def save_debug_previews(
    frame: np.ndarray,
    detection: ArucoDetectionResult,
    config: ArucoCropConfig,
    output_dir: Path,
    *,
    camera_index: int = 0,
) -> tuple[Path, Path | None]:
    """Saves annotated detection preview and (if 4 markers found) warped & cropped preview."""
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()

    if detection.corners and detection.ids:
        raw_corners = tuple(c.reshape(1, 4, 2).astype(np.float32) for c in detection.corners)
        raw_ids = np.array(detection.ids, dtype=np.int32).reshape(-1, 1)
        cv2.aruco.drawDetectedMarkers(annotated, raw_corners, raw_ids)

    warped_path: Path | None = None
    if detection.ordered_points is not None and detection.ordered_ids is not None:
        pts_int = np.round(detection.ordered_points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [pts_int], isClosed=True, color=(0, 255, 0), thickness=2)
        labels = ("TL", "TR", "BR", "BL")
        for corner_pt, label, marker_id in zip(
            detection.ordered_points, labels, detection.ordered_ids, strict=True
        ):
            px, py = int(round(float(corner_pt[0]))), int(round(float(corner_pt[1])))
            cv2.circle(annotated, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(
                annotated,
                f"{label}:{marker_id}",
                (px + 8, max(20, py - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        crop_cfg = ArucoCropConfig(
            dict_name=detection.dict_name,
            output_width=config.output_width,
            output_height=config.output_height,
            crop_top=config.crop_top,
            crop_bottom=config.crop_bottom,
            crop_left=config.crop_left,
            crop_right=config.crop_right,
        )
        crop_result = ArucoScreenCropper().process_frame(
            frame, crop_cfg, camera_index=camera_index
        )
        warped_path = output_dir / "aruco_warped_preview.jpg"
        cv2.imwrite(str(warped_path), crop_result.image)

    detected_path = output_dir / "aruco_detected_preview.jpg"
    cv2.imwrite(str(detected_path), annotated)
    return detected_path, warped_path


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capture a frame from PHYSICAL_CAMERA_INDEX (or load an image), detect ArUco "
            "markers across common dictionaries, and save debug + warped crop previews."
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
            "Clockwise rotation in degrees applied before ArUco detection "
            "(0, 90, 180, or 270; defaults to PHYSICAL_CAMERA_ROTATION)."
        ),
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to an existing image file to analyze instead of opening a camera.",
    )
    parser.add_argument(
        "--dict",
        dest="dict_name",
        type=str,
        default=None,
        help="Optional single ArUco dictionary to check (default scans all common dictionaries).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("aruco_debug"),
        help="Directory where preview images will be saved (default: ./aruco_debug).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(getattr(settings, "ARUCO_OUTPUT_WIDTH", 720)),
        help="Target rectified output width before cropping (default: 720).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(getattr(settings, "ARUCO_OUTPUT_HEIGHT", 1600)),
        help="Target rectified output height before cropping (default: 1600).",
    )
    parser.add_argument(
        "--crop-top",
        type=float,
        default=float(getattr(settings, "ARUCO_CROP_TOP", 0.0)),
        help="Normalized top margin (0.0-0.45) trimmed after warp.",
    )
    parser.add_argument(
        "--crop-bottom",
        type=float,
        default=float(getattr(settings, "ARUCO_CROP_BOTTOM", 0.0)),
        help="Normalized bottom margin (0.0-0.45) trimmed after warp.",
    )
    parser.add_argument(
        "--crop-left",
        type=float,
        default=float(getattr(settings, "ARUCO_CROP_LEFT", 0.0)),
        help="Normalized left margin (0.0-0.45) trimmed after warp.",
    )
    parser.add_argument(
        "--crop-right",
        type=float,
        default=float(getattr(settings, "ARUCO_CROP_RIGHT", 0.0)),
        help="Normalized right margin (0.0-0.45) trimmed after warp.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for calibrating the physical camera ArUco jig."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            print(f"ERROR: Could not load image at {args.image}", file=sys.stderr)
            return 1
    else:
        frame = capture_single_frame(args.camera_index)

    frame = _rotate_frame_clockwise(frame, args.rotate)

    dict_names = [args.dict_name] if args.dict_name else None
    hits = scan_dictionaries(frame, dict_names=dict_names)
    if not hits:
        print(
            "No ArUco markers detected across tested dictionaries. "
            "Check lighting, focus, camera angle, and marker padding."
        )
        return 1

    print("Detected ArUco markers by dictionary:")
    for hit in hits:
        quad_status = "4-corner quad ready" if hit.ordered_points is not None else "incomplete quad"
        print(f"  - {hit.dict_name}: {len(hit.ids)} markers, ids={sorted(hit.ids)} ({quad_status})")

    best = hits[0]
    cfg = ArucoCropConfig(
        dict_name=best.dict_name,
        output_width=args.width,
        output_height=args.height,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        crop_left=args.crop_left,
        crop_right=args.crop_right,
    )
    detected_path, warped_path = save_debug_previews(
        frame, best, cfg, args.output_dir, camera_index=args.camera_index
    )
    print(f"Saved detection preview: {detected_path}")
    if warped_path is not None and best.ordered_ids is not None:
        print(f"Saved warped & cropped preview: {warped_path}")
        print(f"Ordered corner IDs (TL, TR, BR, BL): {best.ordered_ids}")
        print("\nRecommended .env configuration:")
        print("USE_PHYSICAL_CAMERA=true")
        print(f"PHYSICAL_CAMERA_INDEX={args.camera_index}")
        print(f"PHYSICAL_CAMERA_ROTATION={args.rotate}")
        print("USE_ARUCO_CROP=true")
        print(f"ARUCO_DICT={best.dict_name}")
        print(f"ARUCO_OUTPUT_WIDTH={args.width}")
        print(f"ARUCO_OUTPUT_HEIGHT={args.height}")
        print(f"ARUCO_CROP_TOP={args.crop_top}")
        print(f"ARUCO_CROP_BOTTOM={args.crop_bottom}")
        print(f"ARUCO_CROP_LEFT={args.crop_left}")
        print(f"ARUCO_CROP_RIGHT={args.crop_right}")
        return 0

    print(
        f"WARNING: Best dictionary {best.dict_name} only detected {len(best.ids)}/4 markers "
        f"(ids={best.ids}); all 4 corners are required for perspective rectification."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

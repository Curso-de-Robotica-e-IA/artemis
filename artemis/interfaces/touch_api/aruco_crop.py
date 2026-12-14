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

"""ArUco marker detection, perspective correction, and screen cropping helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import threading

import cv2
import numpy as np

from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

COMMON_ARUCO_DICTS: tuple[str, ...] = (
    "DICT_6X6_250",
    "DICT_6X6_100",
    "DICT_6X6_50",
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_7X7_50",
    "DICT_7X7_100",
    "DICT_7X7_250",
    "DICT_ARUCO_ORIGINAL",
    "DICT_APRILTAG_36h11",
    "DICT_APRILTAG_36h10",
    "DICT_APRILTAG_25h9",
    "DICT_APRILTAG_16h5",
    "DICT_ARUCO_MIP_36h12",
)

_MAX_CROP_MARGIN = 0.45
_MIN_QUAD_AREA_PX2 = 100.0
_MIN_NORMALIZED_CROSS = 1e-9

NormalizedCorner = tuple[float, float]
NormalizedQuad = tuple[NormalizedCorner, NormalizedCorner, NormalizedCorner, NormalizedCorner]

__all__ = [
    "ArucoCropConfig",
    "ArucoCropResult",
    "ArucoDetectionResult",
    "ArucoScreenCropper",
    "COMMON_ARUCO_DICTS",
    "ManualScreenCropConfig",
    "ManualScreenCropResult",
    "NormalizedCorner",
    "NormalizedQuad",
    "apply_manual_screen_crop",
    "apply_normalized_crop",
    "detect_aruco_quad",
    "format_manual_screen_corners",
    "parse_manual_screen_corners",
    "resolve_aruco_dictionary",
]


def _validate_normalized_quad(corners: Sequence[tuple[float, float]]) -> NormalizedQuad:
    """Validates 4 normalized ``[0.0, 1.0]`` points forming a convex quad in TL,TR,BR,BL order."""
    if isinstance(corners, (str, bytes)) or len(corners) != 4:
        raise ValueError(
            "Invalid MANUAL_SCREEN_CORNERS; expected 4 corner pairs in TL,TR,BR,BL order."
        )

    validated: list[NormalizedCorner] = []
    for idx, pt in enumerate(corners):
        if isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}; expected an (x, y) pair."
            )
        raw_x, raw_y = pt[0], pt[1]
        if (
            isinstance(raw_x, bool)
            or isinstance(raw_y, bool)
            or not isinstance(raw_x, (int, float))
            or not isinstance(raw_y, (int, float))
        ):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}; coordinates must be numbers."
            )
        x = float(raw_x)
        y = float(raw_y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}; coordinates must be finite."
            )
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}=({x}, {y}); "
                "normalized coordinates must be within [0.0, 1.0]."
            )
        validated.append((x, y))

    for i in range(4):
        p0 = validated[i]
        p1 = validated[(i + 1) % 4]
        p2 = validated[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if cross <= _MIN_NORMALIZED_CROSS:
            raise ValueError(
                "Invalid MANUAL_SCREEN_CORNERS; expected a non-degenerate convex quad "
                "ordered clockwise as TL,TR,BR,BL."
            )

    return (validated[0], validated[1], validated[2], validated[3])


def parse_manual_screen_corners(raw: str) -> NormalizedQuad:
    """Parses ``x1,y1;x2,y2;x3,y3;x4,y4`` into validated normalized TL,TR,BR,BL corners."""
    if not isinstance(raw, str):
        raise ValueError(
            f"Invalid MANUAL_SCREEN_CORNERS={raw!r}; "
            "expected 'x1,y1;x2,y2;x3,y3;x4,y4' in TL,TR,BR,BL order."
        )
    cleaned = raw.strip().strip("\"'")
    tokens = [tok.strip() for tok in cleaned.split(";")]
    if len(tokens) != 4 or any(not tok for tok in tokens):
        raise ValueError(
            f"Invalid MANUAL_SCREEN_CORNERS={raw!r}; "
            "expected 4 semicolon-separated 'x,y' pairs in TL,TR,BR,BL order."
        )

    parsed: list[NormalizedCorner] = []
    for idx, token in enumerate(tokens):
        parts = [p.strip() for p in token.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1} ({token!r}); "
                "expected 'x,y' in TL,TR,BR,BL order."
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1} ({token!r}); "
                "expected numeric coordinates in [0.0, 1.0]."
            ) from exc
        parsed.append((x, y))

    return _validate_normalized_quad(parsed)


def format_manual_screen_corners(
    corners: Sequence[tuple[float, float]],
    *,
    precision: int = 4,
) -> str:
    """Formats 4 normalized TL,TR,BR,BL corners as a ``MANUAL_SCREEN_CORNERS`` env string."""
    validated = _validate_normalized_quad(corners)
    return ";".join(f"{x:.{precision}f},{y:.{precision}f}" for x, y in validated)


@dataclass(frozen=True)
class ArucoCropConfig:
    """Configuration for ArUco perspective warp and normalized inner screen cropping."""

    dict_name: str = "DICT_6X6_250"
    output_width: int = 720
    output_height: int = 1600
    crop_top: float = 0.0
    crop_bottom: float = 0.0
    crop_left: float = 0.0
    crop_right: float = 0.0

    def __post_init__(self) -> None:
        canonical_name, _ = resolve_aruco_dictionary(self.dict_name)
        object.__setattr__(self, "dict_name", canonical_name)

        if self.output_width <= 0 or self.output_height <= 0:
            raise ValueError(
                f"Invalid ArUco output size ({self.output_width}x{self.output_height}); "
                "width and height must be positive integers."
            )

        for field_name, margin in (
            ("ARUCO_CROP_TOP", self.crop_top),
            ("ARUCO_CROP_BOTTOM", self.crop_bottom),
            ("ARUCO_CROP_LEFT", self.crop_left),
            ("ARUCO_CROP_RIGHT", self.crop_right),
        ):
            if not math.isfinite(margin) or margin < 0.0 or margin > _MAX_CROP_MARGIN:
                raise ValueError(
                    f"Invalid {field_name}={margin}; expected a float in [0.0, {_MAX_CROP_MARGIN}]."
                )

        if (self.crop_top + self.crop_bottom) >= 1.0:
            raise ValueError(
                f"ARUCO_CROP_TOP + ARUCO_CROP_BOTTOM must be < 1.0 "
                f"(got {self.crop_top} + {self.crop_bottom})."
            )
        if (self.crop_left + self.crop_right) >= 1.0:
            raise ValueError(
                f"ARUCO_CROP_LEFT + ARUCO_CROP_RIGHT must be < 1.0 "
                f"(got {self.crop_left} + {self.crop_right})."
            )


@dataclass(frozen=True)
class ManualScreenCropConfig:
    """Configuration for manual 4-corner perspective screen cropping."""

    corners: NormalizedQuad
    output_width: int = 720
    output_height: int = 1600

    def __post_init__(self) -> None:
        validated = _validate_normalized_quad(self.corners)
        object.__setattr__(self, "corners", validated)
        if (
            isinstance(self.output_width, bool)
            or isinstance(self.output_height, bool)
            or self.output_width <= 0
            or self.output_height <= 0
        ):
            raise ValueError(
                f"Invalid manual screen crop output size "
                f"({self.output_width}x{self.output_height}); "
                "width and height must be positive integers."
            )


@dataclass(frozen=True)
class ManualScreenCropResult:
    """Result of applying manual 4-corner perspective warp."""

    image: np.ndarray
    homography: np.ndarray
    pixel_points: np.ndarray


@dataclass(frozen=True)
class ArucoDetectionResult:
    """Result of scanning a frame for ArUco markers and ordering the 4 jig corners."""

    dict_name: str
    corners: list[np.ndarray]
    ids: list[int]
    ordered_points: np.ndarray | None
    ordered_ids: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class ArucoCropResult:
    """Result of applying ArUco perspective warp and normalized inner cropping."""

    image: np.ndarray
    homography: np.ndarray
    used_cached_homography: bool
    detected_marker_ids: tuple[int, ...]
    ordered_points: np.ndarray | None
    ordered_ids: tuple[int, int, int, int] | None


def resolve_aruco_dictionary(dict_name: str) -> tuple[str, int]:
    """Resolves an OpenCV ArUco dictionary name to ``(canonical_name, dict_id)``."""
    cleaned = str(dict_name).strip().strip("\"'")
    if not cleaned:
        raise ValueError("ARUCO_DICT cannot be empty.")

    aruco_mod = getattr(cv2, "aruco", None)
    if aruco_mod is None:
        raise RuntimeError("OpenCV cv2.aruco module is unavailable in this environment.")

    exact_attr = getattr(aruco_mod, cleaned, None)
    if isinstance(exact_attr, int) and cleaned.startswith("DICT_"):
        return cleaned, exact_attr

    lowered = cleaned.lower()
    for attr in dir(aruco_mod):
        if not attr.startswith("DICT_"):
            continue
        if attr.lower() == lowered:
            val = getattr(aruco_mod, attr, None)
            if isinstance(val, int):
                return attr, val

    supported = ", ".join(COMMON_ARUCO_DICTS[:8])
    raise ValueError(
        f"Unknown ARUCO_DICT={dict_name!r}; expected an OpenCV DICT_* name (e.g. {supported})."
    )


def _build_detector(dict_id: int) -> cv2.aruco.ArucoDetector:
    """Builds an OpenCV 5.0+ ``ArucoDetector`` for the requested dictionary."""
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    subpix = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", None)
    if isinstance(subpix, int):
        params.cornerRefinementMethod = subpix
    return cv2.aruco.ArucoDetector(dictionary, params)


def _order_quad_indices(centers: np.ndarray) -> tuple[int, int, int, int]:
    """Orders 4 marker centers as ``(top_left, top_right, bottom_right, bottom_left)``."""
    sums = centers[:, 0] + centers[:, 1]
    diffs = centers[:, 0] - centers[:, 1]
    tl_idx = int(np.argmin(sums))
    br_idx = int(np.argmax(sums))
    tr_idx = int(np.argmax(diffs))
    bl_idx = int(np.argmin(diffs))

    if len({tl_idx, tr_idx, br_idx, bl_idx}) == 4:
        return tl_idx, tr_idx, br_idx, bl_idx

    centroid = centers.mean(axis=0)
    angles = [
        (float(math.atan2(float(centers[i, 1] - centroid[1]), float(centers[i, 0] - centroid[0]))), i)
        for i in range(4)
    ]
    angles.sort(key=lambda item: item[0])
    cyclic = [idx for _, idx in angles]
    tl_pos = min(range(4), key=lambda pos: float(sums[cyclic[pos]]))
    rotated = cyclic[tl_pos:] + cyclic[:tl_pos]
    return rotated[0], rotated[1], rotated[2], rotated[3]


def detect_aruco_quad(frame: np.ndarray, dict_name: str) -> ArucoDetectionResult:
    """Detects ArUco markers and extracts the 4 inner-most jig corners in TL/TR/BR/BL order."""
    canonical_name, dict_id = resolve_aruco_dictionary(dict_name)
    detector = _build_detector(dict_id)
    raw_corners, raw_ids, _ = detector.detectMarkers(frame)

    corners = [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in (raw_corners or ())]
    ids = [int(v) for v in raw_ids.flatten().tolist()] if raw_ids is not None else []

    if len(corners) < 4 or len(ids) < 4:
        return ArucoDetectionResult(
            dict_name=canonical_name,
            corners=corners,
            ids=ids,
            ordered_points=None,
            ordered_ids=None,
        )

    selected_indices = list(range(len(corners)))
    if len(selected_indices) > 4:
        selected_indices.sort(key=lambda idx: float(cv2.contourArea(corners[idx])), reverse=True)
        selected_indices = selected_indices[:4]

    sel_corners = [corners[i] for i in selected_indices]
    sel_ids = [ids[i] for i in selected_indices]
    centers = np.array([m.mean(axis=0) for m in sel_corners], dtype=np.float32)

    tl_i, tr_i, br_i, bl_i = _order_quad_indices(centers)
    order = (tl_i, tr_i, br_i, bl_i)

    ordered_centers = np.array([centers[i] for i in order], dtype=np.float32)
    quad_centroid = ordered_centers.mean(axis=0)

    inner_points: list[np.ndarray] = []
    for idx in order:
        marker_pts = sel_corners[idx]
        dists = np.linalg.norm(marker_pts - quad_centroid, axis=1)
        inner_points.append(marker_pts[int(np.argmin(dists))])

    ordered_points = np.ascontiguousarray(np.vstack(inner_points), dtype=np.float32)
    ordered_ids = (sel_ids[tl_i], sel_ids[tr_i], sel_ids[br_i], sel_ids[bl_i])

    if float(cv2.contourArea(ordered_points)) <= _MIN_QUAD_AREA_PX2:
        return ArucoDetectionResult(
            dict_name=canonical_name,
            corners=corners,
            ids=ids,
            ordered_points=None,
            ordered_ids=None,
        )

    return ArucoDetectionResult(
        dict_name=canonical_name,
        corners=corners,
        ids=ids,
        ordered_points=ordered_points,
        ordered_ids=ordered_ids,
    )


def apply_normalized_crop(image: np.ndarray, config: ArucoCropConfig) -> np.ndarray:
    """Trims normalized outer margins from a rectified image to isolate the phone screen."""
    height, width = image.shape[:2]
    top_px = round(height * config.crop_top)
    bottom_px = round(height * config.crop_bottom)
    left_px = round(width * config.crop_left)
    right_px = round(width * config.crop_right)

    y0 = max(0, top_px)
    y1 = min(height, height - bottom_px)
    x0 = max(0, left_px)
    x1 = min(width, width - right_px)

    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"Invalid ArUco crop margins yielded empty region ({x0}:{x1}, {y0}:{y1}) "
            f"for warped image {width}x{height}."
        )
    return image[y0:y1, x0:x1].copy()


def _build_warp_dst_points(output_width: int, output_height: int) -> np.ndarray:
    """Builds the 4 destination corners ``(TL, TR, BR, BL)`` for perspective warping."""
    return np.array(
        [
            [0.0, 0.0],
            [float(output_width - 1), 0.0],
            [float(output_width - 1), float(output_height - 1)],
            [0.0, float(output_height - 1)],
        ],
        dtype=np.float32,
    )


def _warp_perspective_image(
    frame: np.ndarray,
    homography: np.ndarray,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    """Applies perspective warp to ``(output_width, output_height)`` using linear interpolation."""
    return cv2.warpPerspective(
        frame,
        homography,
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
    )


def apply_manual_screen_crop(
    frame: np.ndarray,
    config: ManualScreenCropConfig,
) -> ManualScreenCropResult:
    """Warps the manually specified normalized 4-corner screen region to rectified output."""
    if frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("Cannot run manual screen crop on an empty camera frame.")

    frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
    scale_x = float(max(1, frame_w - 1))
    scale_y = float(max(1, frame_h - 1))
    pixel_points = np.ascontiguousarray(
        [[nx * scale_x, ny * scale_y] for nx, ny in config.corners],
        dtype=np.float32,
    )

    if float(cv2.contourArea(pixel_points)) <= _MIN_QUAD_AREA_PX2:
        raise ValueError(
            "Invalid MANUAL_SCREEN_CORNERS; selected screen area on frame "
            f"{frame_w}x{frame_h} is too small."
        )

    dst_pts = _build_warp_dst_points(config.output_width, config.output_height)
    homography = cv2.getPerspectiveTransform(pixel_points, dst_pts)
    warped = _warp_perspective_image(frame, homography, config.output_width, config.output_height)
    return ManualScreenCropResult(
        image=warped,
        homography=homography,
        pixel_points=pixel_points,
    )


class ArucoScreenCropper:
    """Thread-safe perspective rectifier and cropper with cached homography fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache_key: tuple[int, int, int, str, int, int] | None = None
        self._homography: np.ndarray | None = None

    @property
    def has_cached_homography(self) -> bool:
        """Returns whether a valid homography matrix is currently cached."""
        with self._lock:
            return self._homography is not None

    def clear(self) -> None:
        """Clears any cached homography matrix."""
        with self._lock:
            self._cache_key = None
            self._homography = None

    def process_frame(
        self,
        frame: np.ndarray,
        config: ArucoCropConfig,
        *,
        camera_index: int = 0,
    ) -> ArucoCropResult:
        """Detects the 4 jig markers, warps the screen, and trims configured margins."""
        if frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError("Cannot run ArUco crop on an empty camera frame.")

        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        cache_key = (
            int(camera_index),
            frame_h,
            frame_w,
            config.dict_name,
            config.output_width,
            config.output_height,
        )

        detection = detect_aruco_quad(frame, config.dict_name)
        used_cached = False

        if detection.ordered_points is not None:
            dst_pts = _build_warp_dst_points(config.output_width, config.output_height)
            homography = cv2.getPerspectiveTransform(detection.ordered_points, dst_pts)
            with self._lock:
                self._cache_key = cache_key
                self._homography = homography.copy()
        else:
            with self._lock:
                cached = (
                    self._homography.copy()
                    if self._homography is not None and self._cache_key == cache_key
                    else None
                )
            if cached is None:
                raise RuntimeError(
                    f"ArUco crop failed: detected {len(detection.ids)}/4 markers "
                    f"(ids={detection.ids}, dict={config.dict_name}) and no cached homography "
                    "is available yet. Ensure all 4 corner markers are visible to the camera or "
                    "run scripts/detect_aruco_jig.py to verify the dictionary."
                )
            homography = cached
            used_cached = True
            logger.warning(
                f"ArUco detected {len(detection.ids)}/4 markers (ids={detection.ids}, "
                f"dict={config.dict_name}); reusing cached homography matrix."
            )

        warped = _warp_perspective_image(
            frame,
            homography,
            config.output_width,
            config.output_height,
        )
        cropped = apply_normalized_crop(warped, config)
        return ArucoCropResult(
            image=cropped,
            homography=homography,
            used_cached_homography=used_cached,
            detected_marker_ids=tuple(detection.ids),
            ordered_points=detection.ordered_points,
            ordered_ids=detection.ordered_ids,
        )

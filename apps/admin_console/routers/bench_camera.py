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

"""Bench Camera Optical Focus & Real-Time Sharpness Router for Artemis Web UI."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from artemis.vision_bench.calibration import CameraBackend, RotationDeg

try:
    from admin_console.services.bench_camera_service import bench_camera_service
except ImportError:
    from apps.admin_console.services.bench_camera_service import bench_camera_service

router = APIRouter(prefix="/api/bench/camera", tags=["bench-camera"])


class BenchCameraConnectRequest(BaseModel):
    """Payload to connect or switch the active bench camera."""

    camera_source: str | None = Field(
        default=None,
        description="Camera index (e.g. '0', '1'), URL, or media path.",
    )
    backend: CameraBackend | None = Field(
        default=None,
        description="Capture backend on Windows ('auto', 'dshow', 'msmf').",
    )
    calibration_path: str | None = Field(
        default=None,
        description="Optional override path for bench_calibration.json.",
    )


class BenchCameraOpticsRequest(BaseModel):
    """Payload to apply and/or persist optical focus, exposure, and orientation parameters."""

    autofocus: bool | None = Field(default=None)
    focus_value: float | None = Field(default=None)
    exposure: float | None = Field(default=None)
    brightness: float | None = Field(default=None)
    rotation_deg: RotationDeg | None = Field(
        default=None,
        description="Explicit clockwise rotation in degrees (0, 90, 180, 270).",
    )
    save: bool = Field(
        default=False,
        description="When True, persists optical settings into config/bench_calibration.json.",
    )
    record_baseline: bool = Field(
        default=True,
        description="When saving, records current Laplacian variance as laplacian_baseline.",
    )


class BenchCalibrateRequest(BaseModel):
    """Payload to save 4-point homography calibration (or reset to full frame) on active profile."""

    points: list[list[float]] | None = Field(
        default=None,
        description="Four [x, y] points in post-rotation camera pixels (TL, TR, BR, BL).",
    )
    screen_shape: Literal["rect", "circle"] = Field(default="rect")
    target_long_side: int | None = Field(default=None, ge=128, le=1440)
    apply_circular_mask: bool | None = Field(default=None)
    reset_homography: bool = Field(default=False)


@router.get("/status")
async def get_bench_camera_status(refresh: bool = True) -> dict[str, object]:
    """Returns live camera connection, software focus capability, sharpness, and saved calibration."""
    return await asyncio.to_thread(bench_camera_service.get_status, refresh_sharpness=refresh)


@router.post("/connect")
async def connect_bench_camera(request: BenchCameraConnectRequest) -> dict[str, object]:
    """Connects the bench USB camera and applies any saved focus calibration."""
    try:
        return await asyncio.to_thread(
            bench_camera_service.connect,
            camera_source=request.camera_source,
            backend=request.backend,
            calibration_path=request.calibration_path,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/disconnect")
async def disconnect_bench_camera() -> dict[str, object]:
    """Releases the bench camera handle cleanly."""
    return await asyncio.to_thread(bench_camera_service.disconnect)


@router.post("/optics")
async def update_bench_camera_optics(request: BenchCameraOpticsRequest) -> dict[str, object]:
    """Applies autofocus, manual focus, exposure, brightness, and rotation; optionally saves."""
    return await asyncio.to_thread(
        bench_camera_service.apply_optics,
        autofocus=request.autofocus,
        focus_value=request.focus_value,
        exposure=request.exposure,
        brightness=request.brightness,
        rotation_deg=request.rotation_deg,
        save=request.save,
        record_baseline=request.record_baseline,
    )


@router.post("/calibrate")
async def calibrate_bench_homography(request: BenchCalibrateRequest) -> dict[str, object]:
    """Saves 4-point homography calibration (or resets to full-frame) on the active DUT profile."""
    try:
        return await asyncio.to_thread(
            bench_camera_service.calibrate_homography,
            points=request.points,
            screen_shape=request.screen_shape,
            target_long_side=request.target_long_side,
            apply_circular_mask=request.apply_circular_mask,
            reset_homography=request.reset_homography,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/reset-peak")
async def reset_bench_sharpness_peak() -> dict[str, object]:
    """Resets the session maximum Laplacian variance peak."""
    return await asyncio.to_thread(bench_camera_service.reset_peak)


@router.get("/snapshot")
async def get_bench_camera_snapshot(
    view: Literal["roi", "full"] = Query(default="roi"),
    annotate: bool = Query(default=True),
) -> Response:
    """Returns a single JPEG frame from the active bench camera."""
    try:
        jpeg_bytes, snap = await asyncio.to_thread(
            bench_camera_service.capture_jpeg,
            view=view,
            annotate=annotate,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "X-Artemis-Laplacian-Variance": str(snap.laplacian_variance),
            "X-Artemis-Peak-Sharpness": str(snap.peak_sharpness),
        },
    )


@router.get("/stream")
async def stream_bench_camera(
    view: Literal["roi", "full"] = Query(default="roi"),
    annotate: bool = Query(default=True),
) -> StreamingResponse:
    """Streams live MJPEG video of the smartwatch bench camera with sharpness HUD."""
    return StreamingResponse(
        bench_camera_service.mjpeg_generator(view=view, annotate=annotate),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "keep-alive",
        },
    )

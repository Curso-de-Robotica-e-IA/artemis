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

"""Multi-DUT Profile Management & Single-Shot Visual Observation Router for Artemis Web UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from artemis.vision_bench.calibration import CameraBackend, DeviceType, RotationDeg
from artemis.vision_bench.observer import (
    HumanAuditStatus,
    find_observation_record,
    list_observation_records,
    run_bench_observation,
    update_observation_audit,
)

try:
    from admin_console.services.bench_camera_service import bench_camera_service
except ImportError:
    from apps.admin_console.services.bench_camera_service import bench_camera_service

router = APIRouter(prefix="/api/bench", tags=["bench-profiles-observe"])


class BenchProfileSelectRequest(BaseModel):
    """Switches the active DUT profile across /bench, /admin, and camera drivers."""

    profile_id: str = Field(..., description="Profile identifier (e.g. 'ios_iphone', 'smartwatch').")


class BenchProfileCreateRequest(BaseModel):
    """Creates a new independent DUT profile without editing code or legacy config."""

    profile_id: str = Field(..., description="Slug identifier (e.g. 'esp32_tft', 'rpi_ihm').")
    display_name: str = Field(..., description="Human-readable label shown in UI.")
    device_type: DeviceType = Field(default="generic_screen")
    camera_source: str = Field(default="1")
    camera_backend: CameraBackend = Field(default="auto")
    preferred_resolution: tuple[int, int] | None = Field(default=(1280, 720))
    screen_shape: Literal["rect", "circle"] = Field(default="rect")
    rotation_deg: RotationDeg = Field(default=0)
    output_width: int = Field(default=480, ge=64, le=2048)
    output_height: int = Field(default=640, ge=64, le=2048)
    apply_circular_mask: bool = Field(default=False)
    activate: bool = Field(default=True)


class BenchObserveRequest(BaseModel):
    """Triggers a single-shot Capture -> Sharpness -> VLM Describe -> Log JSON/CSV cycle."""

    prompt: str | None = Field(
        default=None,
        description="Optional custom prompt; defaults to structured screen description.",
    )
    profile_id: str | None = Field(
        default=None,
        description="Optional DUT profile override; defaults to currently active profile.",
    )
    provider: str | None = Field(default=None)
    model: str | None = Field(default=None)
    max_long_side: int = Field(default=720, ge=320, le=1024)


class BenchObserveAuditRequest(BaseModel):
    """Updates the human audit verdict and optional note on a persisted observation."""

    human_audit: HumanAuditStatus = Field(
        ...,
        description="One of PENDING, ACCURATE, PARTIAL, HALLUCINATION_OR_ERROR.",
    )
    human_audit_note: str | None = Field(
        default=None,
        description="Short manual audit note persisted to session_log.json and observations.csv.",
    )


def _decorate_record(record_dict: dict[str, Any]) -> dict[str, Any]:
    run_id = record_dict.get("run_id", "")
    return {
        **record_dict,
        "image_rect_url": f"/api/bench/observe/{run_id}/image?kind=rect",
        "image_raw_url": f"/api/bench/observe/{run_id}/image?kind=raw",
    }


@router.get("/profiles")
async def list_bench_profiles() -> dict[str, object]:
    """Lists all available DUT profiles and which one is active."""
    return await asyncio.to_thread(bench_camera_service.list_profiles)


@router.post("/profiles/select")
async def select_bench_profile(request: BenchProfileSelectRequest) -> dict[str, object]:
    """Selects and activates a DUT profile, reloading its calibration, rotation, and optics."""
    try:
        return await asyncio.to_thread(bench_camera_service.select_profile, request.profile_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/profiles")
async def create_bench_profile(request: BenchProfileCreateRequest) -> dict[str, object]:
    """Creates a new independent DUT profile file under config/bench_profiles/."""
    try:
        return await asyncio.to_thread(
            bench_camera_service.create_profile,
            profile_id=request.profile_id,
            display_name=request.display_name,
            device_type=request.device_type,
            camera_source=request.camera_source,
            camera_backend=request.camera_backend,
            preferred_resolution=request.preferred_resolution,
            screen_shape=request.screen_shape,
            rotation_deg=request.rotation_deg,
            output_width=request.output_width,
            output_height=request.output_height,
            apply_circular_mask=request.apply_circular_mask,
            activate=request.activate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/observe")
async def observe_bench_screen(request: BenchObserveRequest) -> dict[str, Any]:
    """Captures one rectified screenshot, computes sharpness, queries VLM, and logs JSON/CSV."""

    def _run_sync() -> dict[str, Any]:
        raw_rotated, roi_bgr, eff_cal, active_pid = bench_camera_service.capture_observation_frames(
            profile_id=request.profile_id
        )
        record = run_bench_observation(
            prompt=request.prompt,
            profile_id=active_pid,
            calibration=eff_cal,
            frames_provider=lambda: (raw_rotated, roi_bgr),
            provider_override=request.provider,
            model_override=request.model,
            max_long_side=request.max_long_side,
        )
        return _decorate_record(record.model_dump(mode="json"))

    try:
        return await asyncio.to_thread(_run_sync)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/observe/history")
async def get_bench_observe_history(
    profile_id: str | None = Query(default=None),
    date: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, Any]:
    """Lists recent single-shot bench visual observation records."""
    records = await asyncio.to_thread(
        list_observation_records,
        profile_id=profile_id,
        date_str=date,
        limit=limit,
    )
    return {
        "records": [_decorate_record(r.model_dump(mode="json")) for r in records],
        "count": len(records),
    }


@router.patch("/observe/{run_id}/audit")
@router.post("/observe/{run_id}/audit")
async def audit_bench_observation(
    run_id: str,
    request: BenchObserveAuditRequest,
) -> dict[str, Any]:
    """Updates human_audit and optional note for a persisted observation in JSON & CSV."""
    try:
        updated = await asyncio.to_thread(
            update_observation_audit,
            run_id,
            human_audit=request.human_audit,
            human_audit_note=request.human_audit_note,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _decorate_record(updated.model_dump(mode="json"))


@router.get("/observe/{run_id}/image")
async def get_bench_observation_image(
    run_id: str,
    kind: Literal["rect", "raw", "vlm"] = Query(default="rect"),
) -> FileResponse:
    """Serves the saved PNG/JPEG image for a recorded bench observation."""
    found = await asyncio.to_thread(find_observation_record, run_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Observation '{run_id}' not found.")
    record, session_dir = found
    if kind == "raw":
        target = Path(record.image_raw_path)
        media_type = "image/png"
    elif kind == "vlm" and record.image_vlm_path:
        target = Path(record.image_vlm_path)
        media_type = "image/jpeg"
    else:
        target = Path(record.image_rect_path)
        media_type = "image/png"

    resolved = target.resolve()
    session_root = session_dir.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(session_root):
        raise HTTPException(status_code=404, detail="Observation image file not found on disk.")
    return FileResponse(
        resolved,
        media_type=media_type,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate, max-age=0"},
    )

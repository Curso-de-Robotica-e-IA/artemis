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

"""Web Human-in-the-Loop (HITL) control & live ROI frame router for smartwatch bench runs."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from artemis.vision_bench.web_hitl import BenchRunStore, HumanDecision

try:
    from admin_console.services.task_queue_service import task_queue_service
except ImportError:
    from apps.admin_console.services.task_queue_service import task_queue_service

router = APIRouter(prefix="/api/bench/runs", tags=["bench-runs"])


class BenchHitlConfirmRequest(BaseModel):
    """Operator confirmation payload submitted from the web UI during a bench run."""

    decision: HumanDecision = Field(
        default="confirm",
        description="Operator decision: 'confirm' (tap completed), 'skip', or 'abort'.",
    )
    action_id: str | None = Field(
        default=None,
        description="Optional action_id to confirm; defaults to the currently pending action.",
    )
    note: str | None = Field(
        default=None,
        description="Optional operator observation recorded in the bench run metrics.",
    )


def _open_store(session_id: str) -> BenchRunStore:
    try:
        return BenchRunStore(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{session_id}/state")
async def get_bench_run_state(session_id: str) -> dict[str, Any]:
    """Returns the current Human-in-the-Loop state machine snapshot for a bench session."""
    store = _open_store(session_id)
    current = await asyncio.to_thread(store.read_state)
    if current is None:
        raise HTTPException(
            status_code=404,
            detail=f"Smartwatch bench run '{session_id}' was not found.",
        )
    return current


@router.get("/{session_id}/frame")
async def get_bench_run_frame(
    session_id: str,
    overlay: bool = Query(default=True),
) -> Response:
    """Returns the latest rectified smartwatch ROI JPEG (optionally with target overlay)."""
    store = _open_store(session_id)
    frame_bytes = await asyncio.to_thread(store.read_frame_bytes, overlay=overlay)
    if frame_bytes is None:
        raise HTTPException(
            status_code=404,
            detail=f"No smartwatch bench frame is available yet for session '{session_id}'.",
        )
    return Response(
        content=frame_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
        },
    )


@router.post("/{session_id}/confirm")
async def confirm_bench_run_step(
    session_id: str,
    payload: BenchHitlConfirmRequest,
) -> dict[str, Any]:
    """Submits human confirmation ('Toque Concluído / Continuar', skip, or abort) from web UI."""
    store = _open_store(session_id)
    if not await asyncio.to_thread(store.exists):
        raise HTTPException(
            status_code=404,
            detail=f"Smartwatch bench run '{session_id}' was not found.",
        )
    try:
        record = await asyncio.to_thread(
            store.submit_decision,
            payload.decision,
            action_id=payload.action_id,
            note=payload.note,
        )
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updated_state = await asyncio.to_thread(store.read_state)
    if updated_state is not None:
        task_queue_service._broadcast_event("bench_hitl_updated", updated_state)

    return {
        "status": "accepted",
        "decision": record,
        "state": updated_state,
    }


@router.get("/{session_id}/metrics")
async def get_bench_run_metrics(session_id: str) -> dict[str, Any]:
    """Returns recorded trial metrics (latencies, Laplacian variance, images, oracle verdict)."""
    store = _open_store(session_id)
    metrics = await asyncio.to_thread(store.read_metrics)
    if metrics is None:
        raise HTTPException(
            status_code=404,
            detail=f"No bench metrics found for session '{session_id}'.",
        )
    return metrics

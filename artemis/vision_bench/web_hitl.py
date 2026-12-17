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

"""Web Human-in-the-Loop (HITL) transport, live frame state, and trial metrics for smartwatch bench."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import socket
import time
from typing import Any, Literal
import uuid

import cv2
import numpy as np

from artemis.config import WORKSPACE_ROOT, read_ipc_port
from artemis.vision_bench.calibration import BenchROIExtractor
from artemis.vision_bench.camera import FrameSource
from artemis.vision_bench.intents import ActionIntentType, PhysicalActionIntent
from artemis.vision_bench.overlay import draw_intent_on_image
from artemis.vision_bench.sharpness import SharpnessTracker, compute_laplacian_variance
from artemis.vision_bench.transports import DispatchResult
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "BenchRunStore",
    "DEFAULT_BENCH_RUNS_DIR",
    "HumanDecision",
    "WebHumanBenchTransport",
    "publish_bench_hitl_event",
    "resolve_bench_runs_dir",
    "sanitize_bench_session_id",
]

DEFAULT_BENCH_RUNS_DIR = Path("logs/bench_runs")
HumanDecision = Literal["confirm", "skip", "abort"]

_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FRAME_ERRORS = (cv2.error, OSError, RuntimeError, TimeoutError, ValueError, TypeError)


def resolve_bench_runs_dir(base_dir: str | Path | None = None) -> Path:
    """Returns the root directory for smartwatch bench run artifacts (`logs/bench_runs`)."""
    if base_dir is not None:
        return Path(base_dir)
    env_dir = os.environ.get("ARTEMIS_BENCH_RUNS_DIR")
    if env_dir and env_dir.strip():
        candidate = Path(env_dir.strip())
        return candidate if candidate.is_absolute() else (WORKSPACE_ROOT / candidate)
    return WORKSPACE_ROOT / DEFAULT_BENCH_RUNS_DIR


def sanitize_bench_session_id(session_id: str) -> str:
    """Validates a session identifier so it cannot traverse outside the runs directory."""
    clean = str(session_id).strip()
    if not clean or clean in {".", ".."} or not _SAFE_SESSION_RE.match(clean):
        raise ValueError(f"Invalid bench session_id: {session_id!r}")
    return clean


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    encoded = (json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _encode_jpeg(frame_bgr: np.ndarray, quality: int = 88) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(50, min(98, int(quality)))],
    )
    if not ok:
        raise RuntimeError("Failed to encode smartwatch bench frame as JPEG.")
    return encoded.tobytes()


def publish_bench_hitl_event(session_id: str, state_payload: dict[str, Any]) -> None:
    """Best-effort local IPC push so SSE subscribers receive instant HITL updates."""
    ipc_port = read_ipc_port()
    if not ipc_port:
        return
    event_data = dict(state_payload)
    event_data.setdefault("session_id", str(session_id))
    encoded = (
        json.dumps(
            {"event_type": "bench_hitl_updated", "data": event_data},
            ensure_ascii=False,
            default=str,
        )
        + "\n"
    ).encode("utf-8")
    try:
        with socket.create_connection(("127.0.0.1", ipc_port), timeout=0.25) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(encoded)
    except OSError:
        return


class BenchRunStore:
    """File-backed HITL state machine and trial metrics store under `logs/bench_runs/<sid>/`."""

    def __init__(
        self,
        session_id: str,
        *,
        runs_dir: str | Path | None = None,
    ) -> None:
        self.session_id = sanitize_bench_session_id(session_id)
        self.runs_root = resolve_bench_runs_dir(runs_dir)
        self.run_dir = self.runs_root / self.session_id
        self.frames_dir = self.run_dir / "frames"
        self.decisions_dir = self.run_dir / "decisions"
        self.state_path = self.run_dir / "state.json"
        self.metrics_path = self.run_dir / "metrics.json"
        self.steps_jsonl_path = self.run_dir / "steps.jsonl"
        self.live_roi_path = self.run_dir / "live_roi.jpg"
        self.live_overlay_path = self.run_dir / "live_overlay.jpg"

    def exists(self) -> bool:
        return self.state_path.is_file()

    def read_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def read_metrics(self) -> dict[str, Any] | None:
        if not self.metrics_path.is_file():
            return None
        try:
            raw = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def read_steps(self) -> list[dict[str, Any]]:
        if not self.steps_jsonl_path.is_file():
            return []
        steps: list[dict[str, Any]] = []
        try:
            for line in self.steps_jsonl_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                if isinstance(item, dict):
                    steps.append(item)
        except (OSError, ValueError):
            return steps
        return steps

    def read_frame_bytes(self, *, overlay: bool = True) -> bytes | None:
        target = self.live_overlay_path if overlay else self.live_roi_path
        if not target.is_file():
            fallback = self.live_roi_path if overlay else self.live_overlay_path
            target = fallback
        if not target.is_file():
            return None
        try:
            return target.read_bytes()
        except OSError:
            return None

    def _compute_metrics_summary(self, metrics: dict[str, Any]) -> dict[str, Any]:
        steps = metrics.get("steps") or []
        sys_latencies = [
            float(s["system_latency_s"])
            for s in steps
            if isinstance(s, dict) and isinstance(s.get("system_latency_s"), (int, float))
        ]
        human_latencies = [
            float(s["human_latency_s"])
            for s in steps
            if isinstance(s, dict) and isinstance(s.get("human_latency_s"), (int, float))
        ]
        lap_values: list[float] = []
        for s in steps:
            if not isinstance(s, dict):
                continue
            for key in ("pre_laplacian_variance", "post_laplacian_variance"):
                val = s.get(key)
                if isinstance(val, (int, float)) and val > 0:
                    lap_values.append(float(val))
        for obs in metrics.get("observations") or []:
            if isinstance(obs, dict):
                val = obs.get("laplacian_variance")
                if isinstance(val, (int, float)) and val > 0:
                    lap_values.append(float(val))

        return {
            "steps_completed": len(steps),
            "observations_count": len(metrics.get("observations") or []),
            "avg_system_latency_s": (
                round(sum(sys_latencies) / len(sys_latencies), 3) if sys_latencies else None
            ),
            "avg_human_latency_s": (
                round(sum(human_latencies) / len(human_latencies), 3) if human_latencies else None
            ),
            "avg_laplacian_variance": (
                round(sum(lap_values) / len(lap_values), 2) if lap_values else None
            ),
            "oracle_verdict": str(metrics.get("oracle_verdict") or "running"),
        }

    def initialize(
        self,
        *,
        goal: str,
        camera_source: str,
        calibration_path: str | None = None,
        laplacian_baseline: float | None = None,
    ) -> dict[str, Any]:
        """Creates the bench run folder and initial HITL state + metrics files."""
        now = time.time()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.decisions_dir.mkdir(parents=True, exist_ok=True)

        metrics = self.read_metrics() or {
            "session_id": self.session_id,
            "execution_mode": "smartwatch_bench",
            "goal": goal,
            "camera_source": str(camera_source),
            "calibration_path": str(calibration_path or ""),
            "laplacian_baseline": laplacian_baseline,
            "started_at": now,
            "finished_at": None,
            "total_elapsed_s": None,
            "oracle_verdict": "running",
            "oracle_summary": None,
            "observations": [],
            "steps": [],
        }
        _atomic_write_json(self.metrics_path, metrics)

        existing_state = self.read_state()
        if existing_state is not None:
            return existing_state

        initial_state: dict[str, Any] = {
            "session_id": self.session_id,
            "execution_mode": "smartwatch_bench",
            "goal": goal,
            "status": "running",
            "phase": "observing",
            "step_number": 0,
            "pending_action": None,
            "current_instruction": "Observe a tela do dispositivo sob a câmera enquanto o agente analisa o frame...",
            "camera_source": str(camera_source),
            "calibration_path": str(calibration_path or ""),
            "laplacian_variance": 0.0,
            "laplacian_baseline": laplacian_baseline,
            "sharpness_quality": "unknown",
            "frame_seq": 0,
            "has_frame": False,
            "has_overlay": False,
            "started_at": now,
            "updated_at": now,
            "metrics_summary": self._compute_metrics_summary(metrics),
        }
        _atomic_write_json(self.state_path, initial_state)
        publish_bench_hitl_event(self.session_id, initial_state)
        return initial_state

    def record_observation(
        self,
        roi_bgr: np.ndarray,
        *,
        laplacian_variance: float,
        laplacian_baseline: float | None = None,
        sharpness_quality: str | None = None,
    ) -> dict[str, Any]:
        """Publishes a live observation ROI frame and records its sharpness reading."""
        now = time.time()
        jpeg = _encode_jpeg(roi_bgr)
        _atomic_write_bytes(self.live_roi_path, jpeg)

        current_state = self.read_state() or self.initialize(
            goal="",
            camera_source="1",
            laplacian_baseline=laplacian_baseline,
        )
        if not current_state.get("pending_action"):
            _atomic_write_bytes(self.live_overlay_path, jpeg)

        metrics = self.read_metrics() or {
            "session_id": self.session_id,
            "execution_mode": "smartwatch_bench",
            "goal": current_state.get("goal", ""),
            "started_at": current_state.get("started_at", now),
            "oracle_verdict": "running",
            "observations": [],
            "steps": [],
        }
        obs_list = metrics.setdefault("observations", [])
        obs_idx = len(obs_list) + 1
        obs_file = self.frames_dir / f"obs_{obs_idx:03d}.jpg"
        _atomic_write_bytes(obs_file, jpeg)
        obs_list.append(
            {
                "index": obs_idx,
                "timestamp": now,
                "laplacian_variance": round(float(laplacian_variance), 2),
                "image": str(obs_file.relative_to(self.run_dir)).replace("\\", "/"),
            }
        )
        _atomic_write_json(self.metrics_path, metrics)

        tracker = SharpnessTracker(
            baseline=laplacian_baseline
            if laplacian_baseline is not None
            else current_state.get("laplacian_baseline")
        )
        snap = tracker.update(laplacian_variance)

        frame_seq = int(current_state.get("frame_seq") or 0) + 1
        updated_state = {
            **current_state,
            "laplacian_variance": snap.laplacian_variance,
            "laplacian_baseline": snap.laplacian_baseline,
            "sharpness_quality": sharpness_quality or snap.quality,
            "frame_seq": frame_seq,
            "has_frame": True,
            "has_overlay": self.live_overlay_path.is_file(),
            "updated_at": now,
            "metrics_summary": self._compute_metrics_summary(metrics),
        }
        if not updated_state.get("pending_action") and updated_state.get("status") not in {
            "completed",
            "failed",
            "cancelled",
        }:
            updated_state["phase"] = "observing"
            updated_state["status"] = "running"
            updated_state["current_instruction"] = (
                "Observe a tela do dispositivo enquanto o agente decide o próximo passo..."
            )

        _atomic_write_json(self.state_path, updated_state)
        publish_bench_hitl_event(self.session_id, updated_state)
        return updated_state

    def begin_pending_action(
        self,
        intent: PhysicalActionIntent,
        *,
        roi_bgr: np.ndarray | None,
        overlay_bgr: np.ndarray | None,
        laplacian_variance: float,
        system_latency_s: float,
        laplacian_baseline: float | None = None,
    ) -> tuple[str, dict[str, Any], str | None, str | None]:
        """Transitions the HITL state machine into `waiting_human` and writes pre/overlay frames."""
        now = time.time()
        current_state = self.read_state() or self.initialize(
            goal="",
            camera_source="1",
            laplacian_baseline=laplacian_baseline,
        )
        step_num = int(intent.step_number or (int(current_state.get("step_number") or 0) + 1))
        action_id = f"step-{step_num}-{uuid.uuid4().hex[:8]}"

        pre_rel: str | None = None
        overlay_rel: str | None = None
        if roi_bgr is not None and roi_bgr.size > 0:
            roi_jpeg = _encode_jpeg(roi_bgr)
            _atomic_write_bytes(self.live_roi_path, roi_jpeg)
            pre_path = self.frames_dir / f"step_{step_num:03d}_pre.jpg"
            _atomic_write_bytes(pre_path, roi_jpeg)
            pre_rel = str(pre_path.relative_to(self.run_dir)).replace("\\", "/")

        if overlay_bgr is not None and overlay_bgr.size > 0:
            ov_jpeg = _encode_jpeg(overlay_bgr)
            _atomic_write_bytes(self.live_overlay_path, ov_jpeg)
            ov_path = self.frames_dir / f"step_{step_num:03d}_overlay.jpg"
            _atomic_write_bytes(ov_path, ov_jpeg)
            overlay_rel = str(ov_path.relative_to(self.run_dir)).replace("\\", "/")
        elif roi_bgr is not None and roi_bgr.size > 0:
            _atomic_write_bytes(self.live_overlay_path, _encode_jpeg(roi_bgr))

        tracker = SharpnessTracker(
            baseline=laplacian_baseline
            if laplacian_baseline is not None
            else current_state.get("laplacian_baseline")
        )
        snap = tracker.update(laplacian_variance)

        instruction = intent.human_instruction_pt()
        pending_payload: dict[str, Any] = {
            "action_id": action_id,
            "step_number": step_num,
            "intent_type": intent.intent_type.value,
            "instruction_pt": instruction,
            "target_description": intent.target_description,
            "rationale": intent.rationale,
            "payload": intent.to_robot_payload(),
            "requested_at": now,
            "system_latency_s": round(max(0.0, float(system_latency_s)), 3),
            "pre_laplacian_variance": snap.laplacian_variance,
            "pre_image": pre_rel,
            "overlay_image": overlay_rel,
        }

        metrics = self.read_metrics() or {}
        frame_seq = int(current_state.get("frame_seq") or 0) + 1
        updated_state = {
            **current_state,
            "status": "waiting_human",
            "phase": "waiting_human",
            "step_number": step_num,
            "pending_action": pending_payload,
            "current_instruction": instruction,
            "laplacian_variance": snap.laplacian_variance,
            "laplacian_baseline": snap.laplacian_baseline,
            "sharpness_quality": snap.quality,
            "frame_seq": frame_seq,
            "has_frame": self.live_roi_path.is_file(),
            "has_overlay": self.live_overlay_path.is_file(),
            "updated_at": now,
            "metrics_summary": self._compute_metrics_summary(metrics),
        }
        _atomic_write_json(self.state_path, updated_state)
        publish_bench_hitl_event(self.session_id, updated_state)
        return action_id, updated_state, pre_rel, overlay_rel

    def update_live_frames(
        self,
        roi_bgr: np.ndarray,
        overlay_bgr: np.ndarray,
        *,
        laplacian_variance: float,
    ) -> None:
        """Refreshes the live preview JPEG and sharpness readout while waiting for confirmation."""
        _atomic_write_bytes(self.live_roi_path, _encode_jpeg(roi_bgr))
        _atomic_write_bytes(self.live_overlay_path, _encode_jpeg(overlay_bgr))
        current_state = self.read_state()
        if current_state is None:
            return
        tracker = SharpnessTracker(baseline=current_state.get("laplacian_baseline"))
        snap = tracker.update(laplacian_variance)
        current_state["laplacian_variance"] = snap.laplacian_variance
        current_state["sharpness_quality"] = snap.quality
        current_state["frame_seq"] = int(current_state.get("frame_seq") or 0) + 1
        current_state["has_frame"] = True
        current_state["has_overlay"] = True
        current_state["updated_at"] = time.time()
        _atomic_write_json(self.state_path, current_state)

    def submit_decision(
        self,
        decision: HumanDecision = "confirm",
        *,
        action_id: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Records the human operator's web UI confirmation for the active pending action."""
        clean_decision = str(decision).strip().lower()
        if clean_decision not in {"confirm", "skip", "abort"}:
            raise ValueError(f"Unsupported bench HITL decision: {decision!r}")

        current_state = self.read_state()
        resolved_action_id = action_id.strip() if isinstance(action_id, str) and action_id.strip() else None
        if resolved_action_id is None and isinstance(current_state, dict):
            pending = current_state.get("pending_action")
            if isinstance(pending, dict) and pending.get("action_id"):
                resolved_action_id = str(pending["action_id"])

        if not resolved_action_id:
            if clean_decision == "abort":
                resolved_action_id = "abort-latest"
            else:
                raise LookupError(
                    "No pending human action is waiting for confirmation in this bench session."
                )

        safe_action_id = sanitize_bench_session_id(resolved_action_id)
        self.decisions_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "session_id": self.session_id,
            "action_id": safe_action_id,
            "decision": clean_decision,
            "note": note,
            "submitted_at": time.time(),
        }
        _atomic_write_json(self.decisions_dir / f"{safe_action_id}.json", record)
        return record

    def poll_decision(self, action_id: str) -> dict[str, Any] | None:
        """Checks whether the web operator has confirmed, skipped, or aborted `action_id`."""
        safe_action_id = sanitize_bench_session_id(action_id)
        for candidate in (
            self.decisions_dir / f"{safe_action_id}.json",
            self.decisions_dir / "abort-latest.json",
        ):
            if candidate.is_file():
                try:
                    raw = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(raw, dict):
                    return raw
        return None

    def complete_pending_action(
        self,
        action_id: str,
        *,
        intent: PhysicalActionIntent,
        decision: str,
        human_latency_s: float,
        system_latency_s: float,
        pre_laplacian: float,
        post_laplacian: float | None,
        pre_image: str | None,
        overlay_image: str | None,
        post_roi_bgr: np.ndarray | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Persists step metrics (pre/post images, latencies, Laplacian) and resumes observing."""
        now = time.time()
        current_state = self.read_state() or self.initialize(goal="", camera_source="1")
        step_num = int(intent.step_number or current_state.get("step_number") or 1)

        post_rel: str | None = None
        if post_roi_bgr is not None and post_roi_bgr.size > 0:
            post_jpeg = _encode_jpeg(post_roi_bgr)
            _atomic_write_bytes(self.live_roi_path, post_jpeg)
            _atomic_write_bytes(self.live_overlay_path, post_jpeg)
            post_path = self.frames_dir / f"step_{step_num:03d}_post.jpg"
            _atomic_write_bytes(post_path, post_jpeg)
            post_rel = str(post_path.relative_to(self.run_dir)).replace("\\", "/")

        step_record: dict[str, Any] = {
            "action_id": action_id,
            "step_number": step_num,
            "timestamp": now,
            "intent_type": intent.intent_type.value,
            "instruction_pt": intent.human_instruction_pt(),
            "target_description": intent.target_description,
            "rationale": intent.rationale,
            "payload": intent.to_robot_payload(),
            "decision": decision,
            "note": note,
            "system_latency_s": round(max(0.0, float(system_latency_s)), 3),
            "human_latency_s": round(max(0.0, float(human_latency_s)), 3),
            "pre_laplacian_variance": round(max(0.0, float(pre_laplacian)), 2),
            "post_laplacian_variance": (
                round(max(0.0, float(post_laplacian)), 2) if post_laplacian is not None else None
            ),
            "pre_image": pre_image,
            "overlay_image": overlay_image,
            "post_image": post_rel,
        }

        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.steps_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(step_record, ensure_ascii=False, default=str) + "\n")

        metrics = self.read_metrics() or {
            "session_id": self.session_id,
            "execution_mode": "smartwatch_bench",
            "goal": current_state.get("goal", ""),
            "started_at": current_state.get("started_at", now),
            "oracle_verdict": "running",
            "observations": [],
            "steps": [],
        }
        metrics.setdefault("steps", []).append(step_record)
        summary = self._compute_metrics_summary(metrics)
        metrics["summary"] = summary
        _atomic_write_json(self.metrics_path, metrics)

        effective_lap = post_laplacian if post_laplacian is not None else pre_laplacian
        tracker = SharpnessTracker(baseline=current_state.get("laplacian_baseline"))
        snap = tracker.update(effective_lap)

        next_status = "cancelled" if decision == "abort" else "running"
        next_phase = "cancelled" if decision == "abort" else "observing"
        next_instruction = (
            "Execução cancelada pelo operador."
            if decision == "abort"
            else "Toque confirmado! Analisando a nova tela do dispositivo..."
        )
        updated_state = {
            **current_state,
            "status": next_status,
            "phase": next_phase,
            "step_number": step_num,
            "pending_action": None,
            "last_action": step_record,
            "current_instruction": next_instruction,
            "laplacian_variance": snap.laplacian_variance,
            "sharpness_quality": snap.quality,
            "frame_seq": int(current_state.get("frame_seq") or 0) + 1,
            "has_frame": self.live_roi_path.is_file(),
            "has_overlay": self.live_overlay_path.is_file(),
            "updated_at": now,
            "metrics_summary": summary,
        }
        _atomic_write_json(self.state_path, updated_state)
        publish_bench_hitl_event(self.session_id, updated_state)
        return updated_state

    def finalize_run(
        self,
        oracle_verdict: str,
        *,
        summary: str | None = None,
    ) -> dict[str, Any] | None:
        """Records the terminal oracle verdict and summary stats into `metrics.json` and `state.json`."""
        current_state = self.read_state()
        metrics = self.read_metrics()
        if current_state is None and metrics is None:
            return None

        now = time.time()
        verdict = str(oracle_verdict or "completed").strip().lower()
        if verdict == "success":
            verdict = "completed"

        if metrics is None:
            metrics = {
                "session_id": self.session_id,
                "execution_mode": "smartwatch_bench",
                "goal": (current_state or {}).get("goal", ""),
                "started_at": (current_state or {}).get("started_at", now),
                "observations": [],
                "steps": [],
            }
        started_at = float(metrics.get("started_at") or now)
        metrics["finished_at"] = now
        metrics["total_elapsed_s"] = round(max(0.0, now - started_at), 3)
        metrics["oracle_verdict"] = verdict
        if summary is not None:
            metrics["oracle_summary"] = summary
        metrics_summary = self._compute_metrics_summary(metrics)
        metrics["summary"] = metrics_summary
        _atomic_write_json(self.metrics_path, metrics)

        if current_state is not None:
            final_instruction = (
                "Ensaio concluído com sucesso."
                if verdict == "completed"
                else "Ensaio cancelado."
                if verdict == "cancelled"
                else "Ensaio finalizado com falha."
            )
            updated_state = {
                **current_state,
                "status": verdict,
                "phase": verdict,
                "pending_action": None,
                "current_instruction": summary or final_instruction,
                "updated_at": now,
                "metrics_summary": metrics_summary,
            }
            _atomic_write_json(self.state_path, updated_state)
            publish_bench_hitl_event(self.session_id, updated_state)
            return updated_state
        return metrics


class WebHumanBenchTransport:
    """Web-driven Human-in-the-Loop transport controlled via the Artemis Web UI API.

    Publishes rectified ROI + target crosshair overlay frames and Portuguese instructions
    to :class:`BenchRunStore` (`logs/bench_runs/<session_id>/`), broadcasts SSE updates
    via local IPC, waits for operator confirmation from the web UI (zero terminal Enter
    required), captures post-action sharpness, and logs full trial metrics automatically.
    """

    def __init__(
        self,
        session_id: str,
        *,
        frame_source: FrameSource | None = None,
        roi_extractor: BenchROIExtractor | None = None,
        runs_dir: str | Path | None = None,
        post_confirm_delay_s: float = 0.25,
        poll_interval_s: float = 0.05,
        frame_refresh_interval_s: float = 0.2,
    ) -> None:
        self.session_id = sanitize_bench_session_id(session_id)
        self.store = BenchRunStore(self.session_id, runs_dir=runs_dir)
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor
        self.post_confirm_delay_s = max(0.0, float(post_confirm_delay_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.frame_refresh_interval_s = max(0.05, float(frame_refresh_interval_s))
        self._step_counter = 0
        self._last_cycle_monotonic = time.monotonic()
        self.history: list[PhysicalActionIntent] = []

    def attach_vision(
        self,
        frame_source: FrameSource,
        roi_extractor: BenchROIExtractor,
    ) -> None:
        """Binds the shared BenchCameraDriver source and ROI extractor."""
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor

    def _capture_roi_and_overlay(
        self,
        intent: PhysicalActionIntent | None,
        *,
        pulse_phase: float = 0.25,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        if self._frame_source is None or self._roi_extractor is None:
            return None, None, 0.0
        try:
            raw_frame = self._frame_source.read_frame(timeout_s=1.0)
            cam_frame = self._roi_extractor.prepare_camera_frame(raw_frame)
            roi_frame = self._roi_extractor.extract(cam_frame, already_rotated=True)
            lap_var = compute_laplacian_variance(roi_frame)
            if intent is not None:
                overlay = draw_intent_on_image(
                    roi_frame,
                    intent,
                    self._roi_extractor.norm_to_roi_px,
                    pulse_phase=pulse_phase,
                )
            else:
                overlay = roi_frame.copy()
            return roi_frame, overlay, lap_var
        except _FRAME_ERRORS as exc:
            logger.debug(f"[WebHumanBenchTransport] Frame capture notice: {exc}")
            return None, None, 0.0

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        """Pauses for web operator confirmation, refreshes live overlay, and records metrics."""
        now_mono = time.monotonic()
        system_latency_s = max(0.0, now_mono - self._last_cycle_monotonic)
        self._step_counter += 1
        if intent.step_number is None:
            intent.step_number = self._step_counter
        self.history.append(intent)

        pre_roi, pre_overlay, pre_lap = await asyncio.to_thread(
            self._capture_roi_and_overlay, intent, pulse_phase=0.25
        )
        baseline = (
            self._roi_extractor.calibration.laplacian_baseline
            if self._roi_extractor is not None
            else None
        )
        action_id, _, pre_rel, ov_rel = await asyncio.to_thread(
            self.store.begin_pending_action,
            intent,
            roi_bgr=pre_roi,
            overlay_bgr=pre_overlay,
            laplacian_variance=pre_lap,
            system_latency_s=system_latency_s,
            laplacian_baseline=baseline,
        )

        wait_started = time.monotonic()
        last_refresh = wait_started
        wait_timeout_s = (
            intent.duration_ms / 1000.0
            if intent.intent_type == ActionIntentType.WAIT and intent.duration_ms > 0
            else None
        )

        decision = "confirm"
        note: str | None = None

        while True:
            decision_record = self.store.poll_decision(action_id)
            if decision_record is not None:
                decision = str(decision_record.get("decision") or "confirm").strip().lower()
                raw_note = decision_record.get("note")
                note = str(raw_note) if raw_note is not None else None
                break

            elapsed_wait = time.monotonic() - wait_started
            if wait_timeout_s is not None and elapsed_wait >= wait_timeout_s:
                decision = "confirm"
                break

            if (
                self._frame_source is not None
                and self._roi_extractor is not None
                and (time.monotonic() - last_refresh) >= self.frame_refresh_interval_s
            ):
                pulse = (elapsed_wait * 1.6) % 1.0
                live_roi, live_ov, live_lap = await asyncio.to_thread(
                    self._capture_roi_and_overlay, intent, pulse_phase=pulse
                )
                if live_roi is not None and live_ov is not None:
                    await asyncio.to_thread(
                        self.store.update_live_frames,
                        live_roi,
                        live_ov,
                        laplacian_variance=live_lap,
                    )
                last_refresh = time.monotonic()

            await asyncio.sleep(self.poll_interval_s)

        human_latency_s = round(max(0.0, time.monotonic() - wait_started), 3)

        post_roi: np.ndarray | None = None
        post_lap: float | None = None
        if decision == "confirm":
            if self.post_confirm_delay_s > 0:
                await asyncio.sleep(self.post_confirm_delay_s)
            post_roi, _, captured_lap = await asyncio.to_thread(
                self._capture_roi_and_overlay, None
            )
            if post_roi is not None:
                post_lap = captured_lap

        await asyncio.to_thread(
            self.store.complete_pending_action,
            action_id,
            intent=intent,
            decision=decision,
            human_latency_s=human_latency_s,
            system_latency_s=system_latency_s,
            pre_laplacian=pre_lap,
            post_laplacian=post_lap,
            pre_image=pre_rel,
            overlay_image=ov_rel,
            post_roi_bgr=post_roi,
            note=note,
        )
        self._last_cycle_monotonic = time.monotonic()

        if decision == "abort":
            return DispatchResult(
                ok=False,
                aborted=True,
                elapsed_s=human_latency_s,
                message="Action cancelled by human bench operator via Web UI.",
                payload=intent.to_robot_payload(),
            )
        if decision == "skip":
            return DispatchResult(
                ok=False,
                skipped=True,
                elapsed_s=human_latency_s,
                message="Action skipped by human bench operator via Web UI.",
                payload=intent.to_robot_payload(),
            )

        return DispatchResult(
            ok=True,
            elapsed_s=human_latency_s,
            message=f"Human confirmed bench action via Web UI: {intent.human_instruction_pt()}",
            payload=intent.to_robot_payload(),
        )

    async def close(self) -> None:
        return None

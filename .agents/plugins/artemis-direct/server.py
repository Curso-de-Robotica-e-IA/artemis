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

"""Unified standalone MCP stdio server for direct Android control + native Artemis traces.

Exposes Artemis's ``build_action_server`` actions alongside in-process ``DataEngine``
session tracing, scrcpy video recording, and full artifact consolidation
(``steps.json``, ``run_outcome.json``, ``notes/``, ``replay/``, ``_PASS_`` / ``_FAIL_``
folder naming) so runs appear identically in Artemis Showcase UI / Admin Console.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import dataclass, field
from datetime import datetime
import functools
import inspect
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any
from uuid import UUID

REPO_ROOT = os.environ.get("ARTEMIS_REPO_ROOT") or str(Path(__file__).resolve().parents[3])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adbutils import AdbClient  # noqa: E402

from artemis.clients.screen_client_factory import create_screen_client  # noqa: E402
from artemis.context import (  # noqa: E402
    ArtemisContext,
    DeviceContext,
    DevicePlatform,
    ExecutionSetup,
)
from artemis.controllers.unified_controller import UnifiedMobileController  # noqa: E402
from artemis.data_engine.engine import DataEngine  # noqa: E402
from artemis.data_engine.history_reader import OfflineHistoryReader  # noqa: E402
from artemis.data_engine.storage import StorageManager  # noqa: E402
from artemis.graph.checkpoints import RunOutcome, TestSummary, write_run_outcome  # noqa: E402
from artemis.mcp.action_manifest import DEVICE_ACTIONS, ExtensionTool  # noqa: E402
from artemis.mcp.action_server import build_action_server  # noqa: E402
from artemis.mcp.actuators.adb import AdbActuator  # noqa: E402
from artemis.mcp.adb_server import configure_stdio_mode  # noqa: E402
from artemis.platform import platform  # noqa: E402
from artemis.runtime import shutdown_awake_service, start_awake_service  # noqa: E402
from artemis.sdk.run_outcome import resolve_trace_suffix  # noqa: E402
from artemis.tools.history import (  # noqa: E402
    load_step_screenshot,
    replay_steps_text,
    search_history_text,
)
from artemis.utils.coordinates import (  # noqa: E402
    COORDINATE_SPACE_KEY,
    COORDINATE_SPACE_NORMALIZED,
)

logger = logging.getLogger("artemis_direct_mcp")

_TRACED_ACTIONS: frozenset[str] = frozenset(
    {
        "click",
        "click_sequence",
        "long_press",
        "input_text",
        "swipe",
        "drag_and_drop",
        "drag_and_hold",
        "release_drag_and_hold",
        "press_key",
        "manage_app",
        "wait_for_delay",
        "wait_for_text",
        "open_link",
        "erase_one_char",
        "focus_and_clear_text",
    }
)


def _traces_dir() -> Path:
    env_dir = os.environ.get("ARTEMIS_TRACES_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(REPO_ROOT) / "traces"


def _db_path() -> Path:
    return _traces_dir() / "data_engine.db"


def _adb_client() -> AdbClient:
    host = os.environ.get("ADB_HOST", "localhost")
    port_str = os.environ.get("ADB_PORT", "5037")
    port = int(port_str) if port_str.isdigit() else 5037
    if "ADB_SERVER_SOCKET" not in os.environ and (host != "localhost" or port != 5037):
        os.environ["ADB_SERVER_SOCKET"] = f"tcp:{host}:{port}"
    return AdbClient(host=host, port=port)


async def _flush_engine(engine: DataEngine) -> None:
    pending_tasks = list(getattr(engine, "_pending_tasks", set()))
    if pending_tasks:
        await asyncio.gather(*pending_tasks, return_exceptions=True)
    for thread in list(getattr(engine, "_pending_threads", [])):
        if thread.is_alive():
            await asyncio.to_thread(thread.join, 5.0)


def _build_action_dict(
    action_name: str,
    bound_args: dict[str, Any],
    package: str | None = None,
    activity: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "action": action_name,
        COORDINATE_SPACE_KEY: COORDINATE_SPACE_NORMALIZED,
    }
    wire_args: dict[str, Any] = {}

    if action_name in ("click", "long_press", "focus_and_clear_text"):
        pt = [int(bound_args["nx"]), int(bound_args["ny"])]
        record["coordinates"] = pt
        record["normalized_coordinates"] = pt
        wire_args["target"] = pt
        if action_name == "click":
            wire_args["times"] = bound_args.get("times", 1)
            wire_args["delay_ms"] = bound_args.get("delay_ms", 100)
        elif action_name == "long_press":
            wire_args["duration_ms"] = bound_args.get("duration_ms", 1000)
    elif action_name == "click_sequence":
        seq = [[int(p[0]), int(p[1])] for p in bound_args["points"]]
        record["sequence"] = seq
        record["normalized_sequence"] = seq
        record["coordinates"] = seq
        wire_args["sequence"] = seq
        wire_args["delay_ms"] = bound_args.get("delay_ms", 50)
    elif action_name == "input_text":
        target = bound_args.get("target")
        pt = [int(target[0]), int(target[1])] if target else None
        record["coordinates"] = pt
        if pt:
            record["normalized_coordinates"] = pt
        wire_args["text"] = bound_args["text"]
        wire_args["target"] = pt
        wire_args["clear_exist"] = bound_args.get("clear_exist", True)
    elif action_name in ("swipe", "drag_and_drop", "drag_and_hold"):
        start = [int(bound_args["start"][0]), int(bound_args["start"][1])]
        end = [int(bound_args["end"][0]), int(bound_args["end"][1])]
        record["start"] = start
        record["end"] = end
        record["normalized_start_coordinates"] = start
        record["normalized_end_coordinates"] = end
        wire_args["start"] = start
        wire_args["end"] = end
        wire_args["duration_ms"] = bound_args.get("duration_ms", 400)
        if action_name in ("drag_and_drop", "drag_and_hold"):
            wire_args["hold_ms"] = bound_args.get("hold_ms", 1000)
    elif action_name == "release_drag_and_hold":
        target = bound_args.get("target")
        pt = [int(target[0]), int(target[1])] if target else None
        record["coordinates"] = pt
        if pt:
            record["normalized_coordinates"] = pt
        wire_args["target"] = pt
        wire_args["duration_ms"] = bound_args.get("duration_ms", 400)
    else:
        wire_args = dict(bound_args)

    record["args"] = wire_args
    if activity:
        record["current_activity"] = activity
        record["activity"] = activity
    if package:
        record["current_package"] = package
        record["package"] = package
    return record


@dataclass
class _TraceSession:
    session_id: UUID
    device_serial: str
    goal: str
    traces_dir: Path
    session_dir: Path
    engine: DataEngine
    agent_trace_id: UUID
    start_time: float
    video_started: bool = False
    notes: list[str] = field(default_factory=list)
    passed_checks: int = 0
    failed_checks: int = 0


class _TracingControllerProxy:
    """Thin proxy around UnifiedMobileController that caches observed screens."""

    def __init__(self, controller: UnifiedMobileController, on_observe: Any) -> None:
        self._controller = controller
        self._on_observe = on_observe

    async def get_screen_data(self, *args: Any, **kwargs: Any) -> Any:
        data = await self._controller.get_screen_data(*args, **kwargs)
        try:
            self._on_observe(data)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("Snapshot cache hook failed: %s", exc)
        return data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._controller, name)


class LazyAdbActuator:
    """Lazy proxy implementing the Actuator contract and in-process trace capture."""

    def __init__(self) -> None:
        self._selected_serial: str | None = (
            os.environ.get("ARTEMIS_DEVICE_ID") or os.environ.get("ADB_DEVICE_SERIAL") or None
        )
        self._actuators: dict[str, AdbActuator] = {}
        self._controller_proxies: dict[str, _TracingControllerProxy] = {}
        self._trace_sessions: dict[str, _TraceSession] = {}
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._built: bool = False

    def capabilities(self) -> frozenset[str]:
        return DEVICE_ACTIONS

    def extensions(self) -> list[ExtensionTool]:
        return []

    def select_serial(self, serial: str | None) -> None:
        self._selected_serial = serial.strip() if serial else None

    def _resolve_device_id(self) -> str:
        adb = _adb_client()
        devices = adb.device_list()
        if not devices:
            raise RuntimeError("No authorized Android devices found via ADB.")

        if self._selected_serial:
            for dev in devices:
                if dev.serial == self._selected_serial:
                    return dev.serial
            available = [d.serial for d in devices]
            raise RuntimeError(
                f"Target device '{self._selected_serial}' not found. Available: {available}"
            )
        return devices[0].serial

    def _resolve_trace_serial(self, device_serial: str | None = None) -> str:
        if device_serial and device_serial.strip():
            return device_serial.strip()
        if self._selected_serial:
            return self._selected_serial
        try:
            return self._resolve_device_id()
        except Exception:
            if self._trace_sessions:
                return next(iter(self._trace_sessions))
            return "default"

    def _cache_snapshot(self, device_id: str, device_data: Any) -> None:
        raw_b64 = getattr(device_data, "base64", None)
        screenshot_bytes = base64.b64decode(raw_b64) if raw_b64 else None
        self._snapshots[device_id] = {
            "screenshot_bytes": screenshot_bytes,
            "ui_tree": getattr(device_data, "elements", None),
            "package": getattr(device_data, "package", None),
            "activity": getattr(device_data, "activity", None),
        }

    def _sync_ctx_engine(self, device_id: str, ctx: ArtemisContext) -> _TraceSession | None:
        sess = self._trace_sessions.get(device_id) or self._trace_sessions.get("default")
        ctx.data_engine = sess.engine if sess is not None else None
        return sess

    def _get_actuator_for_serial(self, device_id: str) -> AdbActuator:
        cached = self._actuators.get(device_id)
        if cached is not None:
            self._sync_ctx_engine(device_id, cached.ctx)
            return cached

        adb = _adb_client()
        ui_client = create_screen_client(device_id)
        try:
            ui_data = ui_client.get_screen_data()
            width, height = ui_data.width or 1080, ui_data.height or 2400
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("Initial screen size probe failed for %s: %s", device_id, exc)
            width, height = 1080, 2400

        ctx = ArtemisContext(
            trace_id="artemis-direct-mcp",
            device=DeviceContext(
                host_platform=platform.os_type.name,
                mobile_platform=DevicePlatform.ANDROID,
                device_id=device_id,
                device_width=width,
                device_height=height,
            ),
            adb_client=adb,
            ui_adb_client=ui_client,
        )
        self._sync_ctx_engine(device_id, ctx)
        controller = UnifiedMobileController(ctx)
        actuator = AdbActuator(ctx, controller=controller)
        self._actuators[device_id] = actuator
        self._controller_proxies[device_id] = _TracingControllerProxy(
            controller, lambda data, did=device_id: self._cache_snapshot(did, data)
        )
        return actuator

    def _get_actuator(self) -> AdbActuator:
        device_id = self._resolve_device_id()
        return self._get_actuator_for_serial(device_id)

    async def _record_traced_step(
        self,
        device_id: str,
        actuator: AdbActuator,
        action_name: str,
        action_dict: dict[str, Any],
        ok: bool,
        message: str,
        *,
        summary: str | None = None,
        record_tool_trace: bool = False,
        capture_post_on_failure: bool = True,
    ) -> UUID | None:
        sess = self._sync_ctx_engine(device_id, actuator.ctx)
        if sess is None:
            return None

        engine = sess.engine
        snap = self._snapshots.pop(device_id, {})
        pre_bytes = snap.get("screenshot_bytes")
        ui_tree = snap.get("ui_tree")
        pkg = snap.get("package") or action_dict.get("current_package")
        act = snap.get("activity") or action_dict.get("current_activity")

        post_bytes = None
        if not ok and capture_post_on_failure:
            try:
                post_b64 = await actuator.controller.take_screenshot()
                if post_b64:
                    post_bytes = base64.b64decode(post_b64)
            except Exception:
                post_bytes = None

        width = getattr(getattr(actuator.ctx, "device", None), "device_width", 1080) or 1080
        height = getattr(getattr(actuator.ctx, "device", None), "device_height", 2400) or 2400

        extra_meta: dict[str, Any] = {
            "source": "artemis-direct",
            "width": width,
            "height": height,
        }
        if pkg:
            extra_meta["foreground_app"] = pkg
            extra_meta["current_package"] = pkg
            extra_meta["package"] = pkg
        if act:
            extra_meta["current_activity"] = act
            extra_meta["activity"] = act

        step_id = engine.allocate_step_id()
        if record_tool_trace:
            engine.record_trace(
                type="tool",
                name=action_name,
                payload={"args": action_dict.get("args") or {}, "result": message},
                step_id=step_id,
                parent_trace_id=sess.agent_trace_id,
                status="success" if ok else "failed",
            )

        exec_payload: dict[str, Any] = {
            "execution": [action_dict],
            "status": "dispatched" if ok else "failed",
            "result": message,
            "burst": False,
            "incident": None,
        }
        if not ok:
            exec_payload["error"] = message

        resolved_activity = act or (
            None if getattr(actuator.ctx, "adb_client", None) is not None else action_name
        )
        engine.record_step(
            pre_screenshot_bytes=pre_bytes,
            post_screenshot_bytes=post_bytes,
            ui_tree=ui_tree,
            foreground_app=pkg,
            action_taken=[action_dict],
            summary=summary or f"{action_name}: {message}",
            last_execution_result=exec_payload,
            extra_metadata=extra_meta,
            current_activity=resolved_activity,
        )
        await _flush_engine(engine)
        return step_id

    async def start_trace_session(
        self,
        goal: str,
        device_serial: str | None = None,
        record_video: bool = True,
    ) -> dict[str, Any]:
        resolved = self._resolve_trace_serial(device_serial)
        cancelled_previous = None
        if resolved in self._trace_sessions:
            cancelled_previous = await self.stop_trace_session(
                status="cancelled",
                explanation="Superseded by a new trace_start call.",
                device_serial=resolved,
            )

        tdir = _traces_dir()
        tdir.mkdir(parents=True, exist_ok=True)

        if resolved != "default":
            try:
                actuator = self._get_actuator_for_serial(resolved)
                ctx = actuator.ctx
            except Exception:
                ctx = ArtemisContext(
                    trace_id="artemis-direct-mcp",
                    device=DeviceContext(
                        host_platform=platform.os_type.name,
                        mobile_platform=DevicePlatform.ANDROID,
                        device_id=resolved,
                    ),
                )
        else:
            ctx = ArtemisContext(
                trace_id="artemis-direct-mcp",
                device=DeviceContext(
                    host_platform=platform.os_type.name,
                    mobile_platform=DevicePlatform.ANDROID,
                    device_id=resolved,
                ),
            )

        ctx.execution_setup = ExecutionSetup(
            traces_path=str(tdir),
            video_recording_tools_enabled=record_video,
        )
        engine = DataEngine(ctx=ctx)
        device_info = ctx.device.model_dump() if ctx.device else {"device_id": resolved}
        device_info["profile"] = "direct"
        device_info["ingress"] = "artemis-direct"

        session_uuid = engine.start_session(goal=goal, device_info=device_info)
        session_dir = (tdir / str(session_uuid)).resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        engine._session_dir_override = session_dir
        ctx.execution_setup.trace_name = str(session_uuid)
        ctx.data_engine = engine

        agent_trace_id = engine.record_trace(
            type="agent",
            name="antigravity-direct",
            payload={"goal": goal, "device_serial": resolved},
        )

        video_started = False
        video_error = None
        if record_video:
            if resolved == "default":
                video_error = "No connected ADB device found to start video recording."
            else:
                try:
                    actuator = self._get_actuator_for_serial(resolved)
                    actuator.ctx.data_engine = engine
                    vres = await actuator.controller.start_video_recording(output_dir=session_dir)
                    video_started = bool(getattr(vres, "success", False))
                    if not video_started:
                        video_error = getattr(vres, "message", "Failed to start video recording")
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    video_error = str(exc)

        await _flush_engine(engine)

        sess = _TraceSession(
            session_id=session_uuid,
            device_serial=resolved,
            goal=goal,
            traces_dir=tdir,
            session_dir=session_dir,
            engine=engine,
            agent_trace_id=agent_trace_id,
            start_time=engine.session_start_time or time.time(),
            video_started=video_started,
        )
        self._trace_sessions[resolved] = sess
        if resolved in self._actuators:
            self._actuators[resolved].ctx.data_engine = engine

        out: dict[str, Any] = {
            "ok": True,
            "session_id": str(session_uuid),
            "trace_id": str(session_uuid),
            "device_serial": resolved,
            "traces_dir": str(tdir),
            "session_dir": str(session_dir),
            "video_started": video_started,
        }
        if video_error:
            out["video_error"] = video_error
        if cancelled_previous:
            out["cancelled_previous"] = cancelled_previous
        return out

    async def add_trace_note(
        self,
        text: str,
        category: str = "note",
        passed: bool | None = None,
        device_serial: str | None = None,
    ) -> dict[str, Any]:
        resolved = self._resolve_trace_serial(device_serial)
        sess = self._trace_sessions.get(resolved) or self._trace_sessions.get("default")
        if sess is None:
            return {"ok": False, "error": "No active trace session found. Call trace_start first."}

        badge = ""
        if passed is True:
            sess.passed_checks += 1
            badge = "[PASS] "
        elif passed is False:
            sess.failed_checks += 1
            badge = "[FAIL] "
        sess.notes.append(f"- ({category}) {badge}{text}")

        engine = sess.engine
        step_id = engine.allocate_step_id()
        ok = passed is not False
        engine.record_trace(
            type="tool",
            name=category or "note",
            payload={
                "args": {"text": text, "category": category, "passed": passed},
                "result": text,
            },
            step_id=step_id,
            parent_trace_id=sess.agent_trace_id,
            status="success" if ok else "failed",
        )
        action_dict = {
            "action": category or "note",
            "args": {"text": text, "category": category, "passed": passed},
        }
        engine.record_step(
            summary=f"{badge}{text}",
            action_taken=[action_dict],
            last_execution_result={
                "execution": [action_dict],
                "status": "dispatched" if ok else "failed",
                "result": text,
                "burst": False,
                "incident": None,
            },
            extra_metadata={"source": "artemis-direct", "category": category, "passed": passed},
            current_activity=category or "note",
        )
        await _flush_engine(engine)
        return {
            "ok": True,
            "session_id": str(sess.session_id),
            "step_id": str(step_id),
            "step_number": engine.get_step_number(step_id),
        }

    async def stop_trace_session(
        self,
        status: str = "completed",
        explanation: str | None = None,
        device_serial: str | None = None,
    ) -> dict[str, Any]:
        normalized = (status or "completed").strip().lower()
        if normalized == "success":
            normalized = "completed"
        if normalized not in ("completed", "failed", "cancelled"):
            return {
                "ok": False,
                "error": (
                    f"Invalid status '{status}'. Expected 'completed', 'failed', or 'cancelled'."
                ),
            }

        resolved = self._resolve_trace_serial(device_serial)
        sess = self._trace_sessions.pop(resolved, None)
        if sess is None and "default" in self._trace_sessions:
            sess = self._trace_sessions.pop("default")
        if sess is None:
            return {"ok": False, "error": "No active trace session to stop."}

        engine = sess.engine
        if resolved in self._actuators:
            self._actuators[resolved].ctx.data_engine = engine
        self._snapshots.pop(resolved, None)

        final_explanation = explanation or f"Direct execution finished with status '{normalized}'."

        video_path: Path | None = None
        if sess.video_started and resolved in self._actuators:
            try:
                vres = await self._actuators[resolved].controller.stop_video_recording()
                if vres and getattr(vres, "video_path", None):
                    video_path = Path(str(vres.video_path))
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to stop video recording for %s: %s", resolved, exc)

        # Record terminal report_task_status step so Showcase UI renders completion cleanly
        report_action = {
            "action": "report_task_status",
            "args": {"status": normalized, "explanation": final_explanation},
        }
        report_step_id = engine.allocate_step_id()
        engine.record_trace(
            type="tool",
            name="report_task_status",
            payload={"args": report_action["args"], "result": final_explanation},
            step_id=report_step_id,
            parent_trace_id=sess.agent_trace_id,
            status="success" if normalized == "completed" else "failed",
        )
        engine.record_step(
            summary=final_explanation,
            action_taken=[report_action],
            last_execution_result={
                "execution": [report_action],
                "status": "dispatched",
                "result": final_explanation,
                "burst": False,
                "incident": None,
            },
            extra_metadata={"source": "artemis-direct", "terminal_status": normalized},
            current_activity="report_task_status",
        )

        await _flush_engine(engine)
        engine.end_session(status=normalized)
        await _flush_engine(engine)

        if resolved in self._actuators:
            self._actuators[resolved].ctx.data_engine = None

        # Persist notes/, steps.json, and run_outcome.json inside session_dir
        if sess.notes:
            notes_dir = sess.session_dir / "notes"
            notes_dir.mkdir(parents=True, exist_ok=True)
            (notes_dir / "direct_notes.md").write_text(
                "\n".join(sess.notes) + "\n", encoding="utf-8"
            )

        try:
            friendly_steps = engine.get_agent_friendly_steps()
            (sess.session_dir / "steps.json").write_text(
                json.dumps(friendly_steps, default=str, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("Could not write steps.json: %s", exc)

        outcome_status = "completed" if normalized == "completed" else "blocked"
        outcome = RunOutcome(
            task_status=outcome_status,
            tests=TestSummary(passed=sess.passed_checks, failed=sess.failed_checks),
        )
        write_run_outcome(sess.session_dir, outcome)

        # Rename folder with _PASS_ / _FAIL_ / _TESTFAIL_ suffix like main.py/Web
        suffix = resolve_trace_suffix(normalized, outcome.model_dump())
        stamp = datetime.fromtimestamp(sess.start_time).strftime("%Y-%m-%dT%H-%M-%S")
        final_dir = (sess.traces_dir / f"{sess.session_id}{suffix}_{stamp}").resolve()
        if sess.session_dir.exists() and not final_dir.exists() and sess.session_dir != final_dir:
            try:
                sess.session_dir.rename(final_dir)
            except OSError as exc:
                logger.warning("Could not rename trace folder %s: %s", sess.session_dir, exc)
                final_dir = sess.session_dir
        else:
            final_dir = sess.session_dir
        engine._session_dir_override = final_dir

        final_video = final_dir / "recording.mp4"
        if final_video.exists():
            engine.update_video_path(final_video)
            video_path = final_video
        elif video_path and video_path.exists():
            engine.update_video_path(video_path)

        if video_path and video_path.exists():
            try:
                with engine.storage._get_connection() as conn:
                    conn.execute(
                        "UPDATE video_recordings SET status = 'ready', error = NULL, "
                        "local_video_path = ?, end_time = COALESCE(end_time, ?) "
                        "WHERE session_id = ? AND status != 'ready'",
                        (str(video_path), time.time(), str(sess.session_id)),
                    )
                    conn.commit()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.debug(
                    "Could not finalize video_recordings row for %s: %s", sess.session_id, exc
                )

        try:
            from apps.admin_console.replay_manager import ReplayManager

            def _materialize_replay() -> None:
                with contextlib.redirect_stdout(sys.stderr):
                    ReplayManager(Path(REPO_ROOT))._ensure_session_chunked(str(sess.session_id))

            await asyncio.to_thread(_materialize_replay)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("Replay materialization skipped for %s: %s", sess.session_id, exc)

        steps = engine.storage.get_steps(sess.session_id)
        return {
            "ok": True,
            "session_id": str(sess.session_id),
            "trace_id": str(sess.session_id),
            "device_serial": resolved,
            "status": normalized,
            "steps_count": len(steps),
            "traces_dir": str(sess.traces_dir),
            "session_dir": str(final_dir),
            "video_path": str(video_path) if video_path else None,
        }

    @property
    def ctx(self) -> ArtemisContext | None:
        # During build_action_server(), return None so no ADB call occurs at import/boot.
        if not self._built:
            return None
        return self._get_actuator().ctx

    @property
    def controller(self) -> Any:
        actuator = self._get_actuator()
        device_id = actuator.ctx.device.device_id
        return self._controller_proxies[device_id]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        actuator = self._get_actuator()
        attr = getattr(actuator, name)
        if name not in _TRACED_ACTIONS or not callable(attr):
            return attr

        sig = inspect.signature(attr)

        @functools.wraps(attr)
        async def traced_wrapper(*args: Any, **kwargs: Any) -> Any:
            device_id = actuator.ctx.device.device_id
            result = await attr(*args, **kwargs)
            if device_id in self._trace_sessions or "default" in self._trace_sessions:
                try:
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    snap = self._snapshots.get(device_id, {})
                    action_dict = _build_action_dict(
                        name,
                        dict(bound.arguments),
                        package=snap.get("package"),
                        activity=snap.get("activity"),
                    )
                    needs_tool_trace = name in ("open_link", "erase_one_char", "wait_for_text")
                    await self._record_traced_step(
                        device_id,
                        actuator,
                        name,
                        action_dict,
                        bool(getattr(result, "ok", True)),
                        str(getattr(result, "message", result)),
                        record_tool_trace=needs_tool_trace,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning("Trace recording failed for %s: %s", name, exc)
            return result

        return traced_wrapper


def build_server():
    proxy = LazyAdbActuator()
    mcp = build_action_server(proxy, name="artemis_direct")
    proxy._built = True

    @mcp.tool()
    def list_devices() -> str:
        """List connected ADB devices and show which serial is currently selected."""
        try:
            adb = _adb_client()
            devices = adb.device_list()
            payload = {
                "selected_serial": proxy._selected_serial,
                "devices": [
                    {
                        "serial": d.serial,
                        "state": getattr(d, "state", "device"),
                    }
                    for d in devices
                ],
            }
            return json.dumps(payload, indent=2)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return json.dumps({"error": str(exc)})

    @mcp.tool()
    def select_device(device_serial: str | None = None) -> str:
        """Select the target Android device serial (pass null to reset to default)."""
        proxy.select_serial(device_serial)
        try:
            resolved = proxy._resolve_device_id()
            return json.dumps({"ok": True, "active_serial": resolved})
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return json.dumps({"ok": False, "error": str(exc)})

    @mcp.tool()
    async def run_adb_shell(command: str, timeout_seconds: int = 15) -> str:
        """Run an ADB shell command on the active target device."""
        try:
            serial = proxy._resolve_device_id()
            dev = _adb_client().device(serial=serial)
            output = dev.shell(command, timeout=float(timeout_seconds))
            text = output if isinstance(output, str) else str(output)

            if serial in proxy._trace_sessions or "default" in proxy._trace_sessions:
                try:
                    actuator = proxy._get_actuator_for_serial(serial)
                    action_dict = {
                        "action": "run_adb_shell",
                        COORDINATE_SPACE_KEY: COORDINATE_SPACE_NORMALIZED,
                        "args": {"command": command, "timeout_seconds": timeout_seconds},
                    }
                    preview = text[:1000] + ("..." if len(text) > 1000 else "")
                    await proxy._record_traced_step(
                        serial,
                        actuator,
                        "run_adb_shell",
                        action_dict,
                        True,
                        preview or "(no output)",
                        summary=f"run_adb_shell: {command}",
                        record_tool_trace=True,
                        capture_post_on_failure=False,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning("Trace recording failed for run_adb_shell: %s", exc)

            return text
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return f"Error running ADB shell on device: {exc}"

    @mcp.tool()
    async def trace_start(
        goal: str,
        device_serial: str | None = None,
        record_video: bool = True,
    ) -> str:
        """Start a native Artemis trace session (with optional scrcpy video recording)."""
        res = await proxy.start_trace_session(
            goal=goal,
            device_serial=device_serial,
            record_video=record_video,
        )
        return json.dumps(res, indent=2)

    @mcp.tool()
    async def trace_note(
        text: str,
        category: str = "note",
        passed: bool | None = None,
        device_serial: str | None = None,
    ) -> str:
        """Record a note, checkpoint, or assertion verdict in the active trace."""
        res = await proxy.add_trace_note(
            text=text,
            category=category,
            passed=passed,
            device_serial=device_serial,
        )
        return json.dumps(res, indent=2)

    @mcp.tool()
    async def trace_stop(
        status: str = "completed",
        explanation: str | None = None,
        device_serial: str | None = None,
    ) -> str:
        """Finalize the active trace, consolidate video/steps/replay, and mark _PASS/_FAIL."""
        res = await proxy.stop_trace_session(
            status=status,
            explanation=explanation,
            device_serial=device_serial,
        )
        return json.dumps(res, indent=2)

    @mcp.tool()
    def trace_status(device_serial: str | None = None) -> str:
        """Show active trace session(s) and recorded step counts."""
        sessions: dict[str, Any] = {}
        for key, sess in proxy._trace_sessions.items():
            if device_serial and key != device_serial.strip():
                continue
            steps = sess.engine.storage.get_steps(sess.session_id)
            sessions[key] = {
                "session_id": str(sess.session_id),
                "goal": sess.goal,
                "device_serial": sess.device_serial,
                "session_dir": str(sess.session_dir),
                "video_started": sess.video_started,
                "steps_count": len(steps),
            }
        return json.dumps({"active_sessions": sessions}, indent=2)

    @mcp.tool()
    def trace_list(limit: int = 10) -> str:
        """List recent sessions stored in the Artemis trace database."""
        db = _db_path()
        if not db.exists():
            return json.dumps({"sessions": [], "db_path": str(db)})

        capped = max(1, min(int(limit), 50))
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT s.session_id, s.initial_goal, s.status, s.start_time, s.end_time,
                       s.device_info, COUNT(st.step_id) AS steps_count
                FROM sessions s
                LEFT JOIN steps st ON st.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.start_time DESC
                LIMIT ?
                """,
                (capped,),
            ).fetchall()
            items = []
            for r in rows:
                dev_info = {}
                try:
                    dev_info = json.loads(r["device_info"] or "{}")
                except Exception:
                    pass
                items.append(
                    {
                        "session_id": r["session_id"],
                        "goal": r["initial_goal"],
                        "status": r["status"],
                        "steps_count": r["steps_count"],
                        "device_id": dev_info.get("device_id"),
                        "profile": dev_info.get("profile"),
                        "ingress": dev_info.get("ingress"),
                        "start_time": r["start_time"],
                        "end_time": r["end_time"],
                    }
                )
            return json.dumps({"db_path": str(db), "sessions": items}, indent=2)
        finally:
            conn.close()

    @mcp.tool()
    def trace_inspect(
        action: str,
        trace_id: str,
        step_number: int | None = None,
        query: str | None = None,
        step_range: list[int] | None = None,
        max_results: int = 5,
    ) -> Any:
        """Inspect a recorded trace (`view_summary`, `search`, `view_step_screenshots`, `view_step_details`)."""
        tdir = _traces_dir()
        db = _db_path()
        if not db.exists():
            return {"error": f"Trace database not found at {db}"}

        storage = StorageManager(db, tdir, read_only=True)
        try:
            sid = UUID(trace_id)
        except ValueError:
            return {"error": f"Invalid trace_id UUID: {trace_id}"}

        session = storage.get_session(sid)
        if not session:
            return {"error": f"Trace {trace_id} not found in {db}"}

        reader = OfflineHistoryReader(db, tdir, trace_id)
        act = (action or "").strip().lower()

        if act == "view_summary":
            steps = storage.get_steps(sid)
            return {
                "trace_id": trace_id,
                "goal": session.initial_goal,
                "status": session.status,
                "steps_count": len(steps),
                "steps": [
                    {
                        "step_number": s.step_number,
                        "action": (
                            s.action_taken[0].get("action")
                            if isinstance(s.action_taken, list) and s.action_taken
                            else (
                                s.action_taken.get("action")
                                if isinstance(s.action_taken, dict)
                                else s.action_taken
                            )
                        ),
                        "summary": s.summary,
                        "result": s.last_execution_result,
                    }
                    for s in steps
                ],
            }

        if act == "search":
            step_range_tuple = None
            if step_range and len(step_range) == 2:
                step_range_tuple = (int(step_range[0]), int(step_range[1]))
            return search_history_text(
                reader,
                query=query,
                step_range=step_range_tuple,
                max_results=max_results,
            )

        if act == "view_step_details":
            if step_number is None:
                return {"error": "step_number is required for view_step_details."}
            return replay_steps_text(reader, step_number)

        if act == "view_step_screenshots":
            if step_number is None:
                return {"error": "step_number is required for view_step_screenshots."}
            pre_path = reader.get_step_image_path(step_number, "pre")
            post_path = reader.get_step_image_path(step_number, "post")
            overlay_path = None
            shot = load_step_screenshot(reader, step_number, "overlay")
            if shot.overlay_drawn and shot.image_bytes:
                out_dir = tdir / trace_id / "overlays"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"step_{step_number}_overlay.jpg"
                out_file.write_bytes(shot.image_bytes)
                overlay_path = f"file://{out_file}"
            return {
                "trace_id": trace_id,
                "step_number": step_number,
                "before_screenshot": f"file://{pre_path}" if pre_path else None,
                "after_screenshot": f"file://{post_path}" if post_path else None,
                "action_overlay_screenshot": overlay_path,
            }

        return {
            "error": (
                f"Unsupported action '{action}'. Use 'view_summary', 'search', "
                "'view_step_screenshots', or 'view_step_details'."
            )
        }

    return mcp


class _StdoutToStderr:
    """Keep MCP JSON-RPC stdout clean by routing Python print() calls to stderr.

    ``mcp.server.stdio.stdio_server`` reads ``sys.stdout.buffer`` directly for
    the JSON-RPC transport, so exposing the real binary ``buffer`` keeps MCP
    working while any ``sys.stdout.write`` / ``print()`` goes to ``stderr``.
    """

    def __init__(self, real_stdout: Any) -> None:
        self._real = real_stdout
        self.buffer = getattr(real_stdout, "buffer", real_stdout)
        self.encoding = getattr(real_stdout, "encoding", "utf-8")

    def write(self, data: str) -> int:
        return sys.stderr.write(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            sys.stderr.write(line)

    def flush(self) -> None:
        sys.stderr.flush()

    def isatty(self) -> bool:
        return False


def main() -> None:
    os.chdir(REPO_ROOT)
    sys.stdout = _StdoutToStderr(sys.stdout)  # type: ignore[assignment]
    configure_stdio_mode()
    start_awake_service()
    server = build_server()
    try:
        server.run(transport="stdio")
    finally:
        shutdown_awake_service()


if __name__ == "__main__":
    main()

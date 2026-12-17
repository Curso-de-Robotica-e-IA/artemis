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

"""ADB-free readiness probes and mode resolution for Smartwatch Bench (`vision_bench`)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal

import cv2

from artemis.config import WORKSPACE_ROOT
from artemis.core.diagnostics.probes.credentials_probe import (
    LLMCredentialsProbe,
    VisionOCRProbe,
)
from artemis.core.diagnostics.probes.runtime_probe import (
    PythonRuntimeProbe,
    SystemConfigProbe,
)
from artemis.core.diagnostics.schema import (
    DeviceInfo,
    ProbeAction,
    ProbeCategory,
    ProbeResult,
    ProbeStatus,
    SystemReadinessReport,
)
from artemis.platform import platform
from artemis.vision_bench.calibration import (
    BenchCalibration,
    CameraBackend,
    DEFAULT_BENCH_CALIBRATION_PATH,
)
from artemis.vision_bench.camera import (
    OpenCVCameraSource,
    optics_from_calibration,
    parse_camera_source,
)
from artemis.vision_bench.profiles import BenchProfileManager, describe_dut_context

try:
    from admin_console.core.state import state
    from admin_console.services.bench_camera_service import bench_camera_service
except ImportError:
    from apps.admin_console.core.state import state
    from apps.admin_console.services.bench_camera_service import bench_camera_service

__all__ = [
    "DEFAULT_BENCH_CAMERA_INDEX",
    "ExecutionMode",
    "build_smartwatch_bench_readiness_report",
    "clear_bench_camera_probe_cache",
    "has_valid_bench_calibration",
    "normalize_execution_mode",
    "probe_bench_camera_availability",
    "resolve_bench_calibration_path",
]

ExecutionMode = Literal["android", "smartwatch_bench"]
DEFAULT_BENCH_CAMERA_INDEX = "1"
_BENCH_MODE_ALIASES = frozenset(
    {"smartwatch_bench", "bench", "vision_bench", "smartwatch", "camera_bench", "observe_only"}
)
_CAMERA_PROBE_TTL_S = 15.0
_CAMERA_PROBE_ERRORS = (cv2.error, OSError, RuntimeError, TimeoutError, ValueError, TypeError)

_camera_probe_cache: dict[tuple[str, str], tuple[float, tuple[bool, str, dict[str, Any]]]] = {}


def normalize_execution_mode(
    mode: str | None = None,
    target: str | None = None,
) -> ExecutionMode:
    """Normalizes query/body mode aliases into `'android'` or `'smartwatch_bench'`."""
    raw = mode if mode is not None and str(mode).strip() else target
    if raw is None:
        return "android"
    clean = str(raw).strip().lower()
    if clean in _BENCH_MODE_ALIASES:
        return "smartwatch_bench"
    return "android"


def clear_bench_camera_probe_cache() -> None:
    """Clears cached USB camera availability probes (used on forced refresh and in tests)."""
    _camera_probe_cache.clear()


def resolve_bench_calibration_path(
    calibration_path: str | Path | None = None,
    *,
    profile_id: str | None = None,
) -> Path:
    """Resolves the active bench calibration path (explicit arg > env > active DUT profile > legacy)."""
    if calibration_path is not None and str(calibration_path).strip():
        candidate = Path(str(calibration_path).strip())
        return candidate if candidate.is_absolute() else (WORKSPACE_ROOT / candidate)
    env_path = os.environ.get("ARTEMIS_BENCH_CALIBRATION_PATH")
    if profile_id is None and env_path and env_path.strip():
        candidate = Path(env_path.strip())
        return candidate if candidate.is_absolute() else (WORKSPACE_ROOT / candidate)
    mgr = BenchProfileManager()
    _, resolved_path, _ = mgr.resolve_calibration(profile_id=profile_id)
    if resolved_path.is_file():
        return resolved_path
    return WORKSPACE_ROOT / DEFAULT_BENCH_CALIBRATION_PATH


def has_valid_bench_calibration(
    calibration_path: str | Path | None = None,
    *,
    profile_id: str | None = None,
) -> tuple[bool, BenchCalibration | None, str | None, Path]:
    """Loads and validates the active bench profile or legacy calibration without touching hardware."""
    resolved = resolve_bench_calibration_path(calibration_path, profile_id=profile_id)
    if not resolved.is_file():
        return (
            False,
            None,
            f"Arquivo de calibração não encontrado em '{resolved}'.",
            resolved,
        )
    try:
        cal = BenchCalibration.load(resolved)
        return True, cal, None, resolved
    except (OSError, ValueError) as exc:
        return False, None, f"Calibração inválida em '{resolved}': {exc}", resolved


def _bench_task_is_currently_running() -> bool:
    """Returns True when an in-flight smartwatch_bench task already owns the USB camera."""
    for run in list(state.active_runs.values()):
        if isinstance(run, dict) and run.get("execution_mode") == "smartwatch_bench":
            return True
    for item in list(state.queue_items):
        if (
            isinstance(item, dict)
            and item.get("status") == "running"
            and item.get("execution_mode") == "smartwatch_bench"
        ):
            return True
    return False


def _probe_camera_hardware_sync(
    camera_source: str,
    *,
    backend: CameraBackend = "auto",
    calibration: BenchCalibration | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Checks whether `camera_source` can be opened and read cleanly, then releases it."""
    parsed = parse_camera_source(camera_source)
    if isinstance(parsed, str):
        path_obj = Path(parsed)
        if path_obj.is_file():
            return (
                True,
                f"Fonte de mídia disponível ({path_obj.name}).",
                {
                    "camera_source": str(camera_source),
                    "backend": "file",
                    "in_use_by_service": False,
                    "in_use_by_task": False,
                },
            )

    optics = optics_from_calibration(calibration)
    src = OpenCVCameraSource(
        parsed,
        warmup_frames=1,
        backend=backend,
        optics=optics,
    )
    try:
        src.open()
        status = src.get_optics_status()
        return (
            True,
            (
                f"Câmera USB índice {camera_source} pronta "
                f"({status.backend.upper()}, {status.frame_width}x{status.frame_height})."
            ),
            {
                "camera_source": str(camera_source),
                "backend": status.backend,
                "frame_width": status.frame_width,
                "frame_height": status.frame_height,
                "focus_supported": status.focus_supported,
                "in_use_by_service": False,
                "in_use_by_task": False,
            },
        )
    except _CAMERA_PROBE_ERRORS as exc:
        return (
            False,
            f"Câmera '{camera_source}' indisponível: {exc}",
            {
                "camera_source": str(camera_source),
                "backend": backend,
                "error": str(exc),
                "in_use_by_service": False,
                "in_use_by_task": False,
            },
        )
    finally:
        src.close()


async def probe_bench_camera_availability(
    camera_source: str,
    *,
    backend: CameraBackend = "auto",
    calibration: BenchCalibration | None = None,
    force_refresh: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Checks bench USB camera availability with non-destructive reuse and short TTL caching."""
    # 1. If the optical calibration preview already holds this camera open, report Ready!
    service_status = bench_camera_service.get_status(refresh_sharpness=False)
    if (
        service_status.get("connected") is True
        and str(service_status.get("camera_source")) == str(camera_source)
    ):
        optics = service_status.get("optics") if isinstance(service_status.get("optics"), dict) else {}
        return (
            True,
            (
                f"Câmera USB índice {camera_source} conectada no console óptico "
                f"({str(service_status.get('backend', 'auto')).upper()}). "
                "Será transferida automaticamente ao iniciar a task."
            ),
            {
                "camera_source": str(camera_source),
                "backend": str(service_status.get("backend", backend)),
                "frame_width": optics.get("frame_width", 0),
                "frame_height": optics.get("frame_height", 0),
                "in_use_by_service": True,
                "in_use_by_task": False,
            },
        )

    # 2. If a bench task is actively running, never fight the worker for the UVC camera handle.
    if _bench_task_is_currently_running():
        return (
            True,
            f"Câmera USB índice {camera_source} em uso pela task ativa da Bancada Smartwatch.",
            {
                "camera_source": str(camera_source),
                "backend": backend,
                "in_use_by_service": False,
                "in_use_by_task": True,
            },
        )

    cache_key = (str(camera_source), str(backend))
    now = time.monotonic()
    if not force_refresh and cache_key in _camera_probe_cache:
        cached_at, cached_result = _camera_probe_cache[cache_key]
        if (now - cached_at) <= _CAMERA_PROBE_TTL_S:
            return cached_result

    result = await asyncio.to_thread(
        _probe_camera_hardware_sync,
        str(camera_source),
        backend=backend,
        calibration=calibration,
    )
    _camera_probe_cache[cache_key] = (time.monotonic(), result)
    return result


async def build_smartwatch_bench_readiness_report(
    *,
    force_refresh: bool = False,
    calibration_path: str | Path | None = None,
) -> SystemReadinessReport:
    """Evaluates prerequisites for `smartwatch_bench` mode without requiring ADB or Android."""
    python_probe = PythonRuntimeProbe()
    config_probe = SystemConfigProbe()
    credentials_probe = LLMCredentialsProbe()
    ocr_probe = VisionOCRProbe()

    base_results = list(
        await asyncio.gather(
            python_probe.probe(),
            config_probe.probe(),
            credentials_probe.probe(),
            ocr_probe.probe(),
        )
    )

    cal_ok, cal, cal_error, resolved_path = has_valid_bench_calibration(calibration_path)
    camera_source = (
        str(cal.camera_source)
        if cal is not None and str(cal.camera_source).strip()
        else DEFAULT_BENCH_CAMERA_INDEX
    )
    backend: CameraBackend = (
        cal.camera_backend if cal is not None and cal.camera_backend else "auto"
    )

    if cal_ok and cal is not None:
        dut_label = cal.display_name or cal.profile_id or "Bancada"
        cal_probe = ProbeResult(
            id="bench_calibration",
            category=ProbeCategory.DEVICE,
            title=f"Bench Calibration ({dut_label})",
            status=ProbeStatus.PASS,
            is_blocker=True,
            summary=f"Calibrated ({dut_label} · Camera {camera_source})",
            description=(
                f"Valid bench calibration loaded from '{resolved_path}' "
                f"(DUT={dut_label}, ROI {cal.output_width}x{cal.output_height}, shape={cal.screen_shape})."
            ),
            metadata={
                "path": str(resolved_path),
                "exists": True,
                "profile_id": cal.profile_id or "smartwatch",
                "display_name": dut_label,
                "device_type": cal.device_type,
                "dut_context": describe_dut_context(cal),
                "camera_source": camera_source,
                "camera_index": camera_source,
                "screen_shape": cal.screen_shape,
                "output_width": cal.output_width,
                "output_height": cal.output_height,
                "has_homography": cal.has_custom_homography(),
                "has_optical_settings": cal.has_optical_settings(),
                "laplacian_baseline": cal.laplacian_baseline,
                "camera_backend": backend,
                "autofocus": cal.autofocus,
                "focus_value": cal.focus_value,
                "exposure": cal.exposure,
            },
            actions=[],
        )
    else:
        cal_probe = ProbeResult(
            id="bench_calibration",
            category=ProbeCategory.DEVICE,
            title="Smartwatch Bench Calibration",
            status=ProbeStatus.FAIL,
            is_blocker=True,
            summary="Calibration Missing",
            description=cal_error
            or "config/bench_calibration.json is missing or invalid for smartwatch bench mode.",
            metadata={
                "path": str(resolved_path),
                "exists": resolved_path.is_file(),
                "camera_source": camera_source,
                "camera_index": camera_source,
            },
            actions=[
                ProbeAction(
                    action_type="command",
                    label="Calibrate Bench Camera",
                    payload=f"uv run python bench_main.py --calibrate --camera {camera_source}",
                )
            ],
        )

    cam_ok, cam_message, cam_meta = await probe_bench_camera_availability(
        camera_source,
        backend=backend,
        calibration=cal,
        force_refresh=force_refresh,
    )
    if cam_ok:
        cam_probe = ProbeResult(
            id="bench_camera",
            category=ProbeCategory.DEVICE,
            title="Smartwatch Bench USB Camera",
            status=ProbeStatus.PASS,
            is_blocker=True,
            summary=f"Camera {camera_source} Ready",
            description=cam_message,
            metadata={
                **cam_meta,
                "camera_index": camera_source,
                "mode": "smartwatch_bench",
            },
            actions=[],
        )
    else:
        cam_probe = ProbeResult(
            id="bench_camera",
            category=ProbeCategory.DEVICE,
            title="Smartwatch Bench USB Camera",
            status=ProbeStatus.FAIL,
            is_blocker=True,
            summary=f"Camera {camera_source} Unavailable",
            description=cam_message,
            metadata={
                **cam_meta,
                "camera_index": camera_source,
                "mode": "smartwatch_bench",
            },
            actions=[
                ProbeAction(
                    action_type="hint",
                    label="Check USB Camera",
                    payload=(
                        f"Verifique se a câmera USB (índice {camera_source}) está conectada "
                        "e não está bloqueada por outro aplicativo."
                    ),
                )
            ],
        )

    probes = [*base_results, cal_probe, cam_probe]
    blockers = [probe for probe in probes if probe.is_blocker]
    passed_blockers = [probe for probe in blockers if probe.status == ProbeStatus.PASS]
    overall_ready = len(blockers) > 0 and len(blockers) == len(passed_blockers)

    active_device: DeviceInfo | None = None
    if cal_ok and cal is not None and cam_ok:
        dut_label = cal.display_name or cal.profile_id or "Multi-DUT Bench"
        active_device = DeviceInfo(
            serial="smartwatch-bench",
            state="device",
            model=f"Bancada Câmera — {dut_label} (Camera {camera_source})",
            product="vision_bench",
            android_version=None,
            screen_resolution=f"{cal.output_width}x{cal.output_height}",
            is_locked=False,
            is_emulator=False,
            installed_packages=[],
        )

    return SystemReadinessReport(
        overall_ready=overall_ready,
        blocker_count=len(blockers),
        passed_blocker_count=len(passed_blockers),
        probes=probes,
        active_device=active_device,
        os_type=platform.os_type.value,
        timestamp=time.time(),
    )


if __name__ == "admin_console.services.bench_readiness_service":
    sys.modules["apps.admin_console.services.bench_readiness_service"] = sys.modules[__name__]
elif __name__ == "apps.admin_console.services.bench_readiness_service":
    sys.modules["admin_console.services.bench_readiness_service"] = sys.modules[__name__]

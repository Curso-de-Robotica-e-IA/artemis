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

"""Multi-DUT profile management and dynamic bench context helpers (Smartwatch, iOS, Generic)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Literal
import uuid

from pydantic import BaseModel, Field

from artemis.config.paths import WORKSPACE_ROOT
from artemis.vision_bench.calibration import (
    BenchCalibration,
    CameraBackend,
    DEFAULT_BENCH_CALIBRATION_PATH,
    DeviceType,
    RotationDeg,
    normalize_rotation_deg,
)

__all__ = [
    "ACTIVE_PROFILE_FILENAME",
    "BenchProfileManager",
    "BenchProfileSummary",
    "DEFAULT_BENCH_PROFILES_DIR",
    "DEFAULT_PROFILE_ID",
    "build_bench_vision_notice",
    "describe_dut_context",
    "resolve_bench_profiles_dir",
    "sanitize_profile_id",
]

DEFAULT_BENCH_PROFILES_DIR = Path("config/bench_profiles")
ACTIVE_PROFILE_FILENAME = "active.json"
DEFAULT_PROFILE_ID = "smartwatch"

_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")

@dataclass(frozen=True)
class _BuiltinProfileSpec:
    display_name: str
    device_type: DeviceType
    camera_source: str
    camera_backend: CameraBackend
    preferred_resolution: tuple[int, int]
    screen_shape: Literal["rect", "circle"]
    rotation_deg: RotationDeg
    output_width: int
    output_height: int
    apply_circular_mask: bool
    autofocus: bool
    focus_value: float
    exposure: float
    brightness: float


_BUILTIN_META: dict[str, _BuiltinProfileSpec] = {
    "smartwatch": _BuiltinProfileSpec(
        display_name="Smartwatch",
        device_type="smartwatch",
        camera_source="1",
        camera_backend="auto",
        preferred_resolution=(960, 540),
        screen_shape="rect",
        rotation_deg=270,
        output_width=540,
        output_height=960,
        apply_circular_mask=False,
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        brightness=128.0,
    ),
    "ios_iphone": _BuiltinProfileSpec(
        display_name="iOS / iPhone",
        device_type="ios",
        camera_source="1",
        camera_backend="auto",
        preferred_resolution=(1920, 1080),
        screen_shape="rect",
        rotation_deg=270,
        output_width=540,
        output_height=960,
        apply_circular_mask=False,
        autofocus=False,
        focus_value=30.0,
        exposure=-7.0,
        brightness=128.0,
    ),
}


def sanitize_profile_id(profile_id: str) -> str:
    """Validates and normalizes a DUT profile identifier into a safe filename stem."""
    clean = str(profile_id or "").strip().lower().replace(" ", "_")
    if not clean or clean == "active" or not _PROFILE_ID_RE.match(clean):
        raise ValueError(
            f"Invalid DUT profile_id {profile_id!r}. Use lowercase letters, digits, '_' or '-' "
            "(1-48 chars, not 'active')."
        )
    return clean


def resolve_bench_profiles_dir(profiles_dir: str | Path | None = None) -> Path:
    """Resolves the directory storing per-DUT bench profile JSON files."""
    if profiles_dir is not None:
        p = Path(profiles_dir)
        return p if p.is_absolute() else (WORKSPACE_ROOT / p)
    env_dir = os.environ.get("ARTEMIS_BENCH_PROFILES_DIR")
    if env_dir and env_dir.strip():
        p = Path(env_dir.strip())
        return p if p.is_absolute() else (WORKSPACE_ROOT / p)
    return WORKSPACE_ROOT / DEFAULT_BENCH_PROFILES_DIR


def _resolve_legacy_path(legacy_path: str | Path | None = None) -> Path:
    if legacy_path is not None:
        p = Path(legacy_path)
        return p if p.is_absolute() else (WORKSPACE_ROOT / p)
    return WORKSPACE_ROOT / DEFAULT_BENCH_CALIBRATION_PATH


def _atomic_write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _default_calibration_for_builtin(profile_id: str) -> BenchCalibration:
    meta = _BUILTIN_META[profile_id]
    w = meta.output_width
    h = meta.output_height
    rot = normalize_rotation_deg(meta.rotation_deg)
    return BenchCalibration(
        profile_id=profile_id,
        display_name=meta.display_name,
        device_type=meta.device_type,
        camera_source=meta.camera_source,
        camera_backend=meta.camera_backend,
        preferred_resolution=meta.preferred_resolution,
        screen_shape=meta.screen_shape,
        source_quad=[
            [0.0, 0.0],
            [float(w - 1), 0.0],
            [float(w - 1), float(h - 1)],
            [0.0, float(h - 1)],
        ],
        output_width=w,
        output_height=h,
        rotation_deg=rot,
        camera_rotation_deg=rot,
        apply_circular_mask=meta.apply_circular_mask,
        camera_frame_size=(w, h),
        autofocus=meta.autofocus,
        focus_value=meta.focus_value,
        exposure=meta.exposure,
        brightness=meta.brightness,
        laplacian_baseline=None,
    )


def _backfill_profile_metadata(
    cal: BenchCalibration,
    profile_id: str,
) -> BenchCalibration:
    """Ensures loaded profile calibrations carry consistent profile_id/display_name/device_type."""
    meta = _BUILTIN_META.get(profile_id)
    updates: dict[str, object] = {}
    if not cal.profile_id:
        updates["profile_id"] = profile_id
    if not cal.display_name:
        if meta:
            updates["display_name"] = meta.display_name
        else:
            updates["display_name"] = profile_id.replace("_", " ").title()
    if meta and cal.device_type == "smartwatch" and meta.device_type != "smartwatch":
        updates["device_type"] = meta.device_type
    return cal.model_copy(update=updates) if updates else cal


def describe_dut_context(calibration: BenchCalibration | None) -> str:
    """Returns a concise Portuguese description of the active DUT under optical inspection."""
    if calibration is None:
        return "dispositivo sob inspeção óptica via câmera"
    dtype = calibration.device_type
    name = calibration.display_name or calibration.profile_id or dtype
    if dtype == "ios":
        return f"dispositivo iOS ({name}) sob inspeção óptica via câmera — tela vertical retangular"
    if dtype == "smartwatch":
        shape_label = "tela circular" if calibration.screen_shape == "circle" else "tela retangular"
        return f"smartwatch ({name}) sob inspeção óptica via câmera — {shape_label}"
    return f"dispositivo com tela ({name}) sob inspeção óptica via câmera"


def build_bench_vision_notice(
    calibration: BenchCalibration | None = None,
    *,
    observe_only: bool = False,
) -> str:
    """Builds the dynamic, non-biased prompt context notice for bench vision execution."""
    dtype: DeviceType = calibration.device_type if calibration is not None else "generic_screen"
    name = (
        (calibration.display_name or calibration.profile_id)
        if calibration is not None
        else "Bench DUT"
    )
    if dtype == "ios":
        device_desc = f"an iOS device ({name}, vertical rectangular portrait screen)"
    elif dtype == "smartwatch":
        shape_note = (
            "circular screen"
            if calibration is not None and calibration.screen_shape == "circle"
            else "compact rectangular screen"
        )
        device_desc = f"a smartwatch ({name}, {shape_note})"
    else:
        device_desc = f"a target device screen ({name})"

    if observe_only or os.environ.get("ARTEMIS_BENCH_OBSERVE_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return (
            f"(Optical bench observation mode enabled: you are passively observing {device_desc} "
            "through a fixed camera with no ADB/Xcode/XML access. Do NOT attempt taps, swipes, "
            "or physical actuation. Only inspect the visible screen, report legible text/values, "
            "screen context, and any optical artifacts such as glare or blur.)"
        )

    return (
        f"(Optical bench vision mode enabled: you are observing {device_desc} "
        "through a fixed overhead camera with no ADB/Xcode/XML access. Operate purely via "
        "single-finger physical gestures using normalized visual coordinates [0-1000] relative "
        "to the rectified device screen. If the user's goal is purely observational (read/describe "
        "the screen), do not tap or swipe — answer directly from the current screenshot.)"
    )


class BenchProfileSummary(BaseModel):
    """Serializable summary of a DUT profile for API responses and web UI selectors."""

    profile_id: str
    display_name: str
    device_type: DeviceType
    camera_source: str = "1"
    camera_index: str = "1"
    camera_backend: CameraBackend | None = "auto"
    preferred_resolution: tuple[int, int] | None = None
    screen_shape: Literal["rect", "circle"] = "rect"
    output_width: int = 540
    output_height: int = 960
    rotation_deg: RotationDeg = 0
    has_homography: bool = False
    has_optical_settings: bool = False
    laplacian_baseline: float | None = None
    exposure: float | None = None
    brightness: float | None = None
    autofocus: bool | None = None
    focus_value: float | None = None
    path: str = ""
    exists: bool = False
    is_active: bool = False
    is_builtin: bool = False
    dut_context: str = Field(default="")


class BenchProfileManager:
    """Manages independent per-DUT calibration profiles while preserving legacy compatibility."""

    def __init__(
        self,
        *,
        profiles_dir: str | Path | None = None,
        legacy_calibration_path: str | Path | None = None,
    ) -> None:
        self.profiles_dir = resolve_bench_profiles_dir(profiles_dir)
        self.legacy_calibration_path = _resolve_legacy_path(legacy_calibration_path)

    @property
    def active_file(self) -> Path:
        return self.profiles_dir / ACTIVE_PROFILE_FILENAME

    def profile_path(self, profile_id: str) -> Path:
        safe_id = sanitize_profile_id(profile_id)
        return self.profiles_dir / f"{safe_id}.json"

    def ensure_builtin_profiles(self) -> None:
        """Creates missing built-in profile JSON files without modifying legacy calibration."""
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

        # Seed smartwatch profile from legacy config/bench_calibration.json if present (read-only).
        sw_path = self.profile_path("smartwatch")
        if not sw_path.is_file():
            if self.legacy_calibration_path.is_file():
                try:
                    legacy_cal = BenchCalibration.load(self.legacy_calibration_path)
                    sw_cal = legacy_cal.model_copy(
                        update={
                            "profile_id": "smartwatch",
                            "display_name": legacy_cal.display_name or "Smartwatch",
                            "device_type": "smartwatch",
                            "preferred_resolution": legacy_cal.preferred_resolution or (960, 540),
                        }
                    )
                except (OSError, ValueError):
                    sw_cal = _default_calibration_for_builtin("smartwatch")
            else:
                sw_cal = _default_calibration_for_builtin("smartwatch")
            sw_cal.save(sw_path)

        ios_path = self.profile_path("ios_iphone")
        if not ios_path.is_file():
            ios_cal = _default_calibration_for_builtin("ios_iphone")
            ios_cal.save(ios_path)

    def get_active_profile_id(self) -> str:
        """Returns the currently active DUT profile ID (env > active.json > default)."""
        env_profile = os.environ.get("ARTEMIS_BENCH_PROFILE")
        if env_profile and env_profile.strip():
            try:
                return sanitize_profile_id(env_profile)
            except ValueError:
                pass
        if self.active_file.is_file():
            try:
                raw = json.loads(self.active_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("active_profile"):
                    return sanitize_profile_id(str(raw["active_profile"]))
            except (OSError, ValueError):
                pass
        return DEFAULT_PROFILE_ID

    def set_active_profile(self, profile_id: str) -> BenchCalibration:
        """Persists ``profile_id`` as the active bench profile and returns its calibration."""
        safe_id = sanitize_profile_id(profile_id)
        self.ensure_builtin_profiles()
        _, cal, _ = self.load_profile(safe_id)
        _atomic_write_json(
            self.active_file,
            {
                "active_profile": safe_id,
                "updated_at": round(time.time(), 3),
            },
        )
        return cal

    def load_profile(
        self,
        profile_id: str | None = None,
    ) -> tuple[str, BenchCalibration, Path]:
        """Loads calibration for ``profile_id`` (or active profile), returning ``(id, cal, path)``."""
        pid = sanitize_profile_id(profile_id) if profile_id else self.get_active_profile_id()
        target = self.profile_path(pid)
        if target.is_file():
            cal = _backfill_profile_metadata(BenchCalibration.load(target), pid)
            return pid, cal, target

        if pid == "smartwatch" and self.legacy_calibration_path.is_file():
            cal = _backfill_profile_metadata(
                BenchCalibration.load(self.legacy_calibration_path), "smartwatch"
            )
            return pid, cal, self.legacy_calibration_path

        if pid in _BUILTIN_META:
            self.ensure_builtin_profiles()
            if target.is_file():
                cal = _backfill_profile_metadata(BenchCalibration.load(target), pid)
                return pid, cal, target
            return pid, _default_calibration_for_builtin(pid), target

        raise FileNotFoundError(
            f"Bench DUT profile '{pid}' not found at '{target}'."
        )

    def save_profile(
        self,
        calibration: BenchCalibration,
        *,
        profile_id: str | None = None,
    ) -> Path:
        """Saves a DUT profile under ``config/bench_profiles/<profile_id>.json`` (never legacy)."""
        pid = sanitize_profile_id(profile_id or calibration.profile_id or self.get_active_profile_id())
        updated = _backfill_profile_metadata(
            calibration.model_copy(update={"profile_id": pid}),
            pid,
        )
        target = self.profile_path(pid)
        return updated.save(target)

    def create_profile(
        self,
        *,
        profile_id: str,
        display_name: str,
        device_type: DeviceType = "generic_screen",
        camera_source: str = "1",
        camera_backend: CameraBackend = "auto",
        preferred_resolution: tuple[int, int] | None = (1280, 720),
        screen_shape: Literal["rect", "circle"] = "rect",
        rotation_deg: RotationDeg = 0,
        output_width: int = 480,
        output_height: int = 640,
        apply_circular_mask: bool = False,
        exposure: float | None = -7.0,
        brightness: float | None = 128.0,
        autofocus: bool | None = False,
        focus_value: float | None = 30.0,
        activate: bool = False,
    ) -> tuple[BenchCalibration, Path]:
        """Creates (or updates) an independent DUT profile file without modifying legacy config."""
        safe_id = sanitize_profile_id(profile_id)
        self.ensure_builtin_profiles()
        rot = normalize_rotation_deg(rotation_deg)
        w = max(64, int(output_width))
        h = max(64, int(output_height))
        cal = BenchCalibration(
            profile_id=safe_id,
            display_name=display_name.strip() or safe_id,
            device_type=device_type,
            camera_source=str(camera_source).strip() or "1",
            camera_backend=camera_backend,
            preferred_resolution=preferred_resolution,
            screen_shape=screen_shape,
            source_quad=[
                [0.0, 0.0],
                [float(w - 1), 0.0],
                [float(w - 1), float(h - 1)],
                [0.0, float(h - 1)],
            ],
            output_width=w,
            output_height=h,
            rotation_deg=rot,
            camera_rotation_deg=rot,
            apply_circular_mask=bool(apply_circular_mask),
            camera_frame_size=(w, h),
            autofocus=autofocus,
            focus_value=focus_value,
            exposure=exposure,
            brightness=brightness,
            laplacian_baseline=None,
        )
        saved_path = self.save_profile(cal, profile_id=safe_id)
        if activate:
            self.set_active_profile(safe_id)
        return cal, saved_path

    def list_profiles(self) -> list[BenchProfileSummary]:
        """Lists all available DUT profiles (built-ins + any custom profiles on disk)."""
        self.ensure_builtin_profiles()
        active_id = self.get_active_profile_id()

        discovered_ids: list[str] = ["ios_iphone", "smartwatch"]
        if self.profiles_dir.is_dir():
            for file_path in sorted(self.profiles_dir.glob("*.json")):
                stem = file_path.stem.lower()
                if stem == "active" or stem in discovered_ids:
                    continue
                try:
                    safe = sanitize_profile_id(stem)
                except ValueError:
                    continue
                discovered_ids.append(safe)

        summaries: list[BenchProfileSummary] = []
        for pid in discovered_ids:
            try:
                _, cal, path = self.load_profile(pid)
            except (OSError, ValueError):
                continue
            summaries.append(
                BenchProfileSummary(
                    profile_id=pid,
                    display_name=cal.display_name or pid,
                    device_type=cal.device_type,
                    camera_source=cal.camera_source,
                    camera_index=cal.camera_source,
                    camera_backend=cal.camera_backend,
                    preferred_resolution=cal.preferred_resolution,
                    screen_shape=cal.screen_shape,
                    output_width=cal.output_width,
                    output_height=cal.output_height,
                    rotation_deg=cal.effective_rotation_deg,
                    has_homography=cal.has_custom_homography(),
                    has_optical_settings=cal.has_optical_settings(),
                    laplacian_baseline=cal.laplacian_baseline,
                    exposure=cal.exposure,
                    brightness=cal.brightness,
                    autofocus=cal.autofocus,
                    focus_value=cal.focus_value,
                    path=str(path),
                    exists=path.is_file(),
                    is_active=(pid == active_id),
                    is_builtin=(pid in _BUILTIN_META),
                    dut_context=describe_dut_context(cal),
                )
            )
        return summaries

    def resolve_calibration(
        self,
        *,
        calibration_path: str | Path | None = None,
        profile_id: str | None = None,
    ) -> tuple[BenchCalibration | None, Path, str]:
        """Resolves ``(calibration, path, profile_id)`` with strict backwards compatibility.

        Precedence:
        1. Explicit ``calibration_path`` argument
        2. ``ARTEMIS_BENCH_CALIBRATION_PATH`` environment variable (when ``profile_id`` is None)
        3. Explicit ``profile_id`` or active profile from ``config/bench_profiles/active.json``
        4. Legacy ``config/bench_calibration.json``
        """
        if calibration_path is not None and str(calibration_path).strip():
            p = Path(str(calibration_path).strip())
            resolved = p if p.is_absolute() else (WORKSPACE_ROOT / p)
            if resolved.is_file():
                cal = BenchCalibration.load(resolved)
                pid = cal.profile_id or (
                    resolved.stem
                    if resolved.parent.resolve() == self.profiles_dir.resolve()
                    else DEFAULT_PROFILE_ID
                )
                return _backfill_profile_metadata(cal, pid), resolved, pid
            return None, resolved, profile_id or DEFAULT_PROFILE_ID

        env_cal_path = os.environ.get("ARTEMIS_BENCH_CALIBRATION_PATH")
        if profile_id is None and env_cal_path and env_cal_path.strip():
            p = Path(env_cal_path.strip())
            resolved = p if p.is_absolute() else (WORKSPACE_ROOT / p)
            if resolved.is_file():
                cal = BenchCalibration.load(resolved)
                pid = cal.profile_id or (
                    resolved.stem
                    if resolved.parent.resolve() == self.profiles_dir.resolve()
                    else DEFAULT_PROFILE_ID
                )
                return _backfill_profile_metadata(cal, pid), resolved, pid
            return None, resolved, DEFAULT_PROFILE_ID

        pid = sanitize_profile_id(profile_id) if profile_id else self.get_active_profile_id()
        prof_path = self.profile_path(pid)
        if prof_path.is_file():
            cal = _backfill_profile_metadata(BenchCalibration.load(prof_path), pid)
            return cal, prof_path, pid

        if pid == "smartwatch" and self.legacy_calibration_path.is_file():
            cal = _backfill_profile_metadata(
                BenchCalibration.load(self.legacy_calibration_path), "smartwatch"
            )
            return cal, self.legacy_calibration_path, "smartwatch"

        if pid in _BUILTIN_META:
            self.ensure_builtin_profiles()
            if prof_path.is_file():
                cal = _backfill_profile_metadata(BenchCalibration.load(prof_path), pid)
                return cal, prof_path, pid

        return None, prof_path, pid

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

"""Bootstrap USB ADB debugging using physical camera vision, an LLM, and AOA 2.0 HID.

Usage example (reuses camera/crop and LLM settings from ``.env`` / ``config/artemis.jsonc``):

    uv run --with pyusb python scripts/enable_adb_aoa.py --serial N3KN4M0112

When the target phone already shows up as ``device`` in ``adb devices``, the
script exits immediately with code ``0`` without opening the camera or USB HID.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Literal, cast

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from artemis.config.llm import initialize_llm_config
from artemis.config.paths import get_env_file
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.interfaces.touch_api import server as touch_api_server
from artemis.interfaces.touch_api.aoa_hid import AoaHidController, AoaHidError
from artemis.llm.structured import ParseFailure, content_to_text, parse_structured
from artemis.platform import platform
from artemis.services.llm import get_llm
from artemis.toolchain import find_adb
from artemis.utils.image_scaling import encode_image_for_llm

AdbState = Literal["device", "unauthorized", "offline", "missing"]


class BootstrapAction(BaseModel):
    """Structured single-step decision returned by the vision LLM."""

    action: Literal["tap", "swipe", "long_press", "input_text", "press_key", "wait", "done", "fail"]
    x: int | None = Field(default=None, ge=0, le=1000)
    y: int | None = Field(default=None, ge=0, le=1000)
    x1: int | None = Field(default=None, ge=0, le=1000)
    y1: int | None = Field(default=None, ge=0, le=1000)
    x2: int | None = Field(default=None, ge=0, le=1000)
    y2: int | None = Field(default=None, ge=0, le=1000)
    duration_ms: int | None = Field(default=None, ge=50, le=5000)
    text: str | None = None
    key: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class AdbDeviceStatus:
    """Snapshot of the target phone's state in ``adb devices``."""

    state: AdbState
    serial: str | None


def parse_adb_devices_output(output: str, *, serial: str | None = None) -> AdbDeviceStatus:
    """Parses ``adb devices`` output for a specific serial (or the best attached device)."""
    entries: list[tuple[str, AdbState]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        dev_serial, raw_state = parts[0], parts[1].lower()
        if raw_state in ("device", "unauthorized", "offline"):
            entries.append((dev_serial, cast(AdbState, raw_state)))

    if serial:
        for dev_serial, state in entries:
            if dev_serial == serial:
                return AdbDeviceStatus(state=state, serial=dev_serial)
        return AdbDeviceStatus(state="missing", serial=serial)

    priority: dict[AdbState, int] = {"device": 0, "unauthorized": 1, "offline": 2, "missing": 3}
    if not entries:
        return AdbDeviceStatus(state="missing", serial=None)
    best_serial, best_state = min(entries, key=lambda item: priority[item[1]])
    return AdbDeviceStatus(state=best_state, serial=best_serial)


def query_adb_status(
    *,
    serial: str | None = None,
    adb_bin: str | None = None,
    timeout_s: float = 5.0,
) -> AdbDeviceStatus:
    """Queries ``adb devices`` and returns the target device state."""
    binary = adb_bin or find_adb() or "adb"
    try:
        proc = subprocess.run(
            [binary, "devices"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return AdbDeviceStatus(state="missing", serial=serial)
    if proc.returncode != 0:
        return AdbDeviceStatus(state="missing", serial=serial)
    return parse_adb_devices_output(proc.stdout, serial=serial)


async def wait_for_adb_state_change(
    *,
    serial: str | None,
    adb_bin: str | None,
    wait_s: float,
    poll_s: float = 0.5,
    stop_on_unauthorized: bool = True,
) -> AdbDeviceStatus:
    """Polls ``adb devices`` briefly to catch USB re-enumeration or authorization."""
    start = time.monotonic()
    deadline = start + max(0.0, wait_s)
    stop_states: tuple[AdbState, ...] = (
        ("device", "unauthorized") if stop_on_unauthorized else ("device",)
    )
    status = query_adb_status(serial=serial, adb_bin=adb_bin)
    if status.state in stop_states or wait_s <= 0:
        return status
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        await asyncio.sleep(min(poll_s, max(0.01, remaining)))
        status = query_adb_status(serial=serial, adb_bin=adb_bin)
        if status.state in stop_states:
            return status
    return status


def build_system_prompt(*, allow_keyboard: bool, has_pin: bool) -> str:
    """Builds the concise system prompt for enabling USB debugging via vision."""
    keyboard_lines = (
        '- {"action": "input_text", "text": "USB", "reason": "..."} '
        "(ASCII only; only after focusing a text field)\n"
        '- {"action": "press_key", "key": "HOME|BACK|ENTER|BACKSPACE|TAB|UP|DOWN|LEFT|RIGHT|'
        'SEARCH", "reason": "..."}\n'
        if allow_keyboard
        else "- Keyboard injection is disabled; tap on-screen keys and navigation buttons instead.\n"
    )
    pin_line = (
        "- A device PIN was provided by the user; if the lock screen asks for a PIN, type it "
        "and confirm.\n"
        if has_pin
        else "- If a PIN/pattern/password lock screen blocks access, return "
        '{"action": "fail", "reason": "Device requires unlock PIN/password"}.\n'
    )
    return (
        "You control an Android phone using a physical camera and USB HID touch/input.\n"
        "Your ONLY goal is to enable USB Debugging (Depuração USB) and authorize this computer "
        "so ADB reports the device as 'device'.\n"
        "Coordinates are normalized integers from 0 to 1000 (top-left is 0,0; bottom-right is "
        "1000,1000).\n"
        "A semi-transparent 0-1000 coordinate grid may be overlaid on the screenshot to help "
        "with accuracy.\n\n"
        "Common paths (labels may be in English, Portuguese, or another language):\n"
        "1. If the screen is on a swipe-only lock screen, swipe up from (500,850) to (500,200).\n"
        "2. Open Settings (Configurações).\n"
        "3. Find Developer options (Opções do desenvolvedor) — often under System (Sistema) — "
        "or use Settings search.\n"
        "4. If Developer options is missing, open About phone (Sobre o telefone) -> tap Build "
        "number (Número da versão) repeatedly until developer mode is enabled, then go back.\n"
        "5. Enable the 'USB debugging' (Depuração USB) switch and confirm any warning popup "
        "(OK / Permitir).\n"
        "6. When ADB status is 'unauthorized', look for the 'Allow USB debugging?' / "
        "'Permitir depuração USB?' popup and tap 'Allow' / 'Permitir' "
        "(optionally check 'Always allow from this computer' first).\n"
        f"{pin_line}\n"
        "Return ONLY ONE valid JSON object (no markdown fences, no extra prose):\n"
        '- {"action": "tap", "x": 500, "y": 500, "reason": "..."}\n'
        '- {"action": "swipe", "x1": 500, "y1": 800, "x2": 500, "y2": 200, '
        '"duration_ms": 400, "reason": "..."}\n'
        '- {"action": "long_press", "x": 500, "y": 500, "duration_ms": 800, "reason": "..."}\n'
        f"{keyboard_lines}"
        '- {"action": "wait", "duration_ms": 1500, "reason": "..."}\n'
        '- {"action": "done", "reason": "USB debugging appears enabled and authorized"}\n'
        '- {"action": "fail", "reason": "why it cannot be completed"}\n'
    )


def build_user_message_text(
    *,
    step: int,
    max_steps: int,
    adb_status: AdbDeviceStatus,
    history: Sequence[str],
    pin: str | None = None,
) -> str:
    """Formats the per-step prompt with live ADB state and compact action history."""
    if adb_status.state == "unauthorized":
        status_hint = (
            "CRITICAL: ADB sees the device as 'unauthorized'! USB debugging is already ON. "
            "Focus on accepting the 'Allow USB debugging?' / 'Permitir depuração USB?' popup "
            "on the phone screen."
        )
    elif adb_status.state == "offline":
        status_hint = "ADB sees the device as 'offline'. Wait briefly or check USB/popup."
    else:
        status_hint = (
            "ADB does NOT see the device yet. Navigate to Developer options and enable "
            "USB debugging (Depuração USB)."
        )

    lines = [
        f"Step {step}/{max_steps}.",
        f"ADB status: {adb_status.state}. {status_hint}",
    ]
    if pin:
        lines.append(f"Unlock PIN (use only if a PIN lock screen is visible): {pin}")
    if history:
        lines.append("Recent actions:")
        lines.extend(f"- {entry}" for entry in history[-8:])
    lines.append("Inspect the attached phone screen photo and return the next JSON action.")
    return "\n".join(lines)


def execute_aoa_action(aoa: AoaHidController, decision: BootstrapAction) -> str:
    """Executes a validated LLM decision over AOA 2.0 HID and returns a history summary."""
    act = decision.action
    if act == "tap":
        if decision.x is None or decision.y is None:
            raise ValueError("tap requires x and y coordinates.")
        aoa.tap(decision.x, decision.y)
        return f"tap({decision.x}, {decision.y}) - {decision.reason}"

    if act == "long_press":
        if decision.x is None or decision.y is None:
            raise ValueError("long_press requires x and y coordinates.")
        dur = decision.duration_ms or 800
        aoa.long_press(decision.x, decision.y, duration_ms=dur)
        return f"long_press({decision.x}, {decision.y}, {dur}ms) - {decision.reason}"

    if act == "swipe":
        coords = (decision.x1, decision.y1, decision.x2, decision.y2)
        if any(value is None for value in coords):
            raise ValueError("swipe requires x1, y1, x2, and y2 coordinates.")
        assert (
            decision.x1 is not None
            and decision.y1 is not None
            and decision.x2 is not None
            and decision.y2 is not None
        )
        dur = decision.duration_ms or 400
        aoa.swipe(decision.x1, decision.y1, decision.x2, decision.y2, duration_ms=dur)
        return (
            f"swipe({decision.x1}, {decision.y1} -> {decision.x2}, {decision.y2}, {dur}ms) "
            f"- {decision.reason}"
        )

    if act == "input_text":
        if not decision.text:
            raise ValueError("input_text requires non-empty text.")
        aoa.input_text(decision.text)
        return f"input_text({decision.text!r}) - {decision.reason}"

    if act == "press_key":
        if not decision.key:
            raise ValueError("press_key requires key.")
        aoa.press_key(decision.key)
        return f"press_key({decision.key}) - {decision.reason}"

    if act == "wait":
        dur = decision.duration_ms or 1500
        time.sleep(dur / 1000.0)
        return f"wait({dur}ms) - {decision.reason}"

    return f"{act} - {decision.reason}"


async def capture_screen_bytes() -> tuple[bytes, tuple[int, int] | None]:
    """Captures a frame using Touch API's existing physical camera + crop pipeline."""
    camera_index = touch_api_server._physical_camera_index()  # noqa: SLF001
    camera_rotation = touch_api_server._physical_camera_rotation()  # noqa: SLF001
    capture_config = touch_api_server._physical_camera_capture_config()  # noqa: SLF001
    use_aruco = touch_api_server._use_aruco_crop()  # noqa: SLF001
    aruco_config = touch_api_server._aruco_crop_config() if use_aruco else None  # noqa: SLF001
    manual_crop_config = (
        touch_api_server._manual_screen_crop_config()  # noqa: SLF001
        if (not use_aruco and touch_api_server._use_manual_screen_crop())  # noqa: SLF001
        else None
    )
    return await touch_api_server._capture_camera_screenshot(  # noqa: SLF001
        camera_index=camera_index,
        aruco_config=aruco_config,
        rotation=camera_rotation,
        capture_config=capture_config,
        manual_crop_config=manual_crop_config,
    )


def _create_llm(
    *,
    llm_role: str,
    model_name: str | None,
    provider: str | None,
) -> Any:
    llm_cfg = initialize_llm_config()
    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform=platform.os_type.name,
            mobile_platform=DevicePlatform.ANDROID,
            device_id="aoa-bootstrap",
            device_width=1000,
            device_height=1000,
        ),
        llm_config=llm_cfg,
    )
    return get_llm(ctx, name=llm_role, model_name=model_name, provider=provider)


def _parse_vendor_id(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(raw.strip(), 0)


async def run_bootstrap(args: argparse.Namespace) -> int:
    """Runs the closed-loop camera + LLM + AOA HID bootstrap until ADB is ready."""
    adb_bin = find_adb() or "adb"
    serial = args.serial or os.environ.get("ADB_DEVICE_SERIAL") or None
    initial = query_adb_status(serial=serial, adb_bin=adb_bin)
    if initial.state == "device":
        print(f"ADB already available: {initial.serial} (device).")
        return 0

    print(
        f"ADB not ready (state={initial.state}, serial={serial or 'auto'}). "
        "Starting camera + AI + AOA 2.0 HID bootstrap..."
    )

    if args.camera_index is not None:
        os.environ["PHYSICAL_CAMERA_INDEX"] = str(args.camera_index)
    if args.camera_rotation is not None:
        os.environ["PHYSICAL_CAMERA_ROTATION"] = str(args.camera_rotation)
    os.environ["USE_PHYSICAL_CAMERA"] = "true"

    save_dir = Path(args.save_frames) if args.save_frames else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    llm = _create_llm(llm_role=args.llm_role, model_name=args.model, provider=args.provider)
    system_prompt = build_system_prompt(
        allow_keyboard=not args.no_keyboard,
        has_pin=bool(args.pin),
    )
    settle_s = max(
        0.0,
        (
            args.settle_ms
            if args.settle_ms is not None
            else touch_api_server._physical_camera_settle_ms()  # noqa: SLF001
        )
        / 1000.0,
    )
    vendor_id = _parse_vendor_id(args.vendor_id)
    history: list[str] = []

    aoa: AoaHidController | None = None
    if not args.dry_run:
        aoa = AoaHidController(
            vendor_id=vendor_id,
            serial=serial,
            rotation=args.touch_rotation,
            enable_keyboard=not args.no_keyboard,
            enable_consumer=not args.no_keyboard,
            register_delay_s=args.register_delay,
            reconnect_timeout_s=args.reconnect_timeout,
        )

    try:
        if aoa is not None:
            info = aoa.connect()
            print(f"AOA HID connected: {info.display_name()}")
            if serial is None and info.serial:
                serial = info.serial

        for step in range(1, args.max_steps + 1):
            adb_status = query_adb_status(serial=serial, adb_bin=adb_bin)
            if adb_status.state == "device":
                print(f"SUCCESS: ADB is online ({adb_status.serial}).")
                return 0

            raw_bytes, dims = await capture_screen_bytes()
            if save_dir is not None:
                (save_dir / f"step_{step:02d}.jpg").write_bytes(raw_bytes)

            image_b64 = encode_image_for_llm(raw_bytes, draw_coord_grid=not args.no_grid)
            if not image_b64:
                print(f"[step {step}] Empty camera frame; retrying...")
                await asyncio.sleep(0.5)
                continue

            user_text = build_user_message_text(
                step=step,
                max_steps=args.max_steps,
                adb_status=adb_status,
                history=history,
                pin=args.pin,
            )
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=[
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ]
                ),
            ]
            response = await llm.ainvoke(messages)
            raw_text = content_to_text(getattr(response, "content", response))
            parsed = parse_structured(raw_text, BootstrapAction)
            if isinstance(parsed, ParseFailure):
                print(f"[step {step}] Invalid LLM JSON ({parsed.error}); raw={parsed.raw[:200]}")
                history.append(f"invalid_response ({parsed.error})")
                continue

            dims_label = f"{dims[0]}x{dims[1]}" if dims else "unknown"
            print(
                f"[step {step}/{args.max_steps}] adb={adb_status.state} frame={dims_label} "
                f"-> {parsed.model_dump(exclude_none=True)}"
            )

            if parsed.action == "fail":
                print(f"FAILED: {parsed.reason}")
                return 1

            if parsed.action == "done":
                status = await wait_for_adb_state_change(
                    serial=serial,
                    adb_bin=adb_bin,
                    wait_s=args.adb_wait_s,
                )
                if status.state == "device":
                    print(f"SUCCESS: ADB is online ({status.serial}).")
                    return 0
                history.append(f"done_rejected (adb={status.state}) - {parsed.reason}")
                continue

            if args.dry_run:
                print("Dry-run enabled; stopping after first proposed action.")
                return 0

            assert aoa is not None
            try:
                summary = execute_aoa_action(aoa, parsed)
                history.append(summary)
            except (AoaHidError, ValueError) as exc:
                print(f"[step {step}] Action error: {exc}")
                history.append(f"action_error ({exc})")
                continue

            # Poll across settle time so we catch 'device' promptly after toggling
            # USB debugging or tapping Allow on the authorization dialog.
            status = await wait_for_adb_state_change(
                serial=serial,
                adb_bin=adb_bin,
                wait_s=max(settle_s, 0.5),
                stop_on_unauthorized=(adb_status.state != "unauthorized"),
            )
            if status.state == "device":
                print(f"SUCCESS: ADB is online ({status.serial}).")
                return 0

        print(f"FAILED: Reached max steps ({args.max_steps}) without ADB becoming ready.")
        return 1
    finally:
        if aoa is not None:
            aoa.close()
        await asyncio.to_thread(touch_api_server.close_physical_camera)


def build_parser() -> argparse.ArgumentParser:
    """Creates the CLI argument parser for ``scripts/enable_adb_aoa.py``."""
    parser = argparse.ArgumentParser(
        description="Enable USB ADB debugging using physical camera vision, an LLM, and AOA HID."
    )
    parser.add_argument(
        "--serial",
        default=None,
        help="Target device serial number (defaults to ADB_DEVICE_SERIAL or auto-detect).",
    )
    parser.add_argument(
        "--vendor-id",
        default=None,
        help="Optional USB vendor ID filter (e.g. 0x22B8 for Motorola).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Override PHYSICAL_CAMERA_INDEX for OpenCV capture.",
    )
    parser.add_argument(
        "--camera-rotation",
        type=int,
        choices=(0, 90, 180, 270),
        default=None,
        help="Override PHYSICAL_CAMERA_ROTATION (clockwise degrees).",
    )
    parser.add_argument(
        "--touch-rotation",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Optional coordinate rotation applied before sending AOA HID touch reports.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=25,
        help="Maximum number of vision/action iterations (default: 25).",
    )
    parser.add_argument(
        "--settle-ms",
        type=int,
        default=None,
        help="Wait time after each action before next camera frame (defaults to "
        "PHYSICAL_CAMERA_SETTLE_MS).",
    )
    parser.add_argument(
        "--register-delay",
        type=float,
        default=1.5,
        help="Seconds to wait after registering AOA HID descriptors (default: 1.5).",
    )
    parser.add_argument(
        "--reconnect-timeout",
        type=float,
        default=15.0,
        help="Seconds to retry USB reconnection after re-enumeration (default: 15.0).",
    )
    parser.add_argument(
        "--adb-wait-s",
        type=float,
        default=4.0,
        help="Seconds to poll ADB after LLM reports 'done' (default: 4.0).",
    )
    parser.add_argument(
        "--llm-role",
        default="operator",
        help="ARTEMIS LLM role from config/artemis.jsonc (default: operator).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional LLM provider override (e.g. google, openai, ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional LLM model override.",
    )
    parser.add_argument(
        "--pin",
        default=None,
        help="Optional lock-screen PIN (never stored; passed to the LLM only for this run).",
    )
    parser.add_argument(
        "--no-keyboard",
        action="store_true",
        help="Register touchscreen HID only (force on-screen typing and nav bar taps).",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Disable the 0-1000 coordinate grid overlay on images sent to the LLM.",
    )
    parser.add_argument(
        "--save-frames",
        default=None,
        help="Directory to save captured camera frames (step_01.jpg, ...).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Capture one frame and print the proposed action without connecting AOA HID.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    env_file = get_env_file()
    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(run_bootstrap(args))
    except (AoaHidError, RuntimeError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

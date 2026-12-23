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

"""Android Open Accessory (AOA 2.0) HID controller over USB.

Registers virtual USB HID devices (touchscreen, optional boot keyboard, and
optional consumer-control keys for HOME/BACK/SEARCH) directly through Android's
AOA 2.0 control transfers, so touch and basic key input work even when ADB /
USB debugging is disabled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib
import struct
import threading
import time
from typing import Any, TypeVar

from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

AOA_GET_PROTOCOL = 51
AOA_REGISTER_HID = 54
AOA_UNREGISTER_HID = 55
AOA_SET_HID_REPORT_DESC = 56
AOA_SEND_HID_EVENT = 57

TOUCH_HID_ID = 1
KEYBOARD_HID_ID = 2
CONSUMER_HID_ID = 3

HID_MAX_COORD = 32767
NORM_MAX = 1000
VALID_TOUCH_ROTATIONS = frozenset({0, 90, 180, 270})

# Single-finger absolute multitouch digitizer (Report ID 1, 8 bytes:
# [report_id, tip_switch, contact_id, x_lo, x_hi, y_lo, y_hi, contact_count]).
TOUCH_REPORT_DESC = bytes(
    [
        0x05, 0x0D,  # Usage Page (Digitizers)
        0x09, 0x04,  # Usage (Touch Screen)
        0xA1, 0x01,  # Collection (Application)
        0x85, 0x01,  #   Report ID (1)
        0x09, 0x22,  #   Usage (Finger)
        0xA1, 0x02,  #   Collection (Logical)
        0x09, 0x42,  #     Usage (Tip Switch)
        0x15, 0x00,  #     Logical Minimum (0)
        0x25, 0x01,  #     Logical Maximum (1)
        0x75, 0x01,  #     Report Size (1)
        0x95, 0x01,  #     Report Count (1)
        0x81, 0x02,  #     Input (Data,Var,Abs)
        0x95, 0x07,  #     Report Count (7) - padding
        0x81, 0x03,  #     Input (Const,Var,Abs)
        0x09, 0x51,  #     Usage (Contact Identifier)
        0x25, 0x0A,  #     Logical Maximum (10)
        0x75, 0x08,  #     Report Size (8)
        0x95, 0x01,  #     Report Count (1)
        0x81, 0x02,  #     Input (Data,Var,Abs)
        0x05, 0x01,  #     Usage Page (Generic Desktop)
        0x26, 0xFF, 0x7F,  # Logical Maximum (32767)
        0x75, 0x10,  #     Report Size (16)
        0x09, 0x30,  #     Usage (X)
        0x81, 0x02,  #     Input (Data,Var,Abs)
        0x09, 0x31,  #     Usage (Y)
        0x81, 0x02,  #     Input (Data,Var,Abs)
        0xC0,        #   End Collection (Logical)
        0x05, 0x0D,  #   Usage Page (Digitizers)
        0x09, 0x54,  #   Usage (Contact Count)
        0x25, 0x0A,  #   Logical Maximum (10)
        0x75, 0x08,  #   Report Size (8)
        0x81, 0x02,  #   Input (Data,Var,Abs)
        0xC0,        # End Collection (Application)
    ]
)

# Standard USB HID Boot Keyboard (8 bytes: [modifiers, reserved, k1..k6]).
KEYBOARD_REPORT_DESC = bytes(
    [
        0x05, 0x01,  # Usage Page (Generic Desktop)
        0x09, 0x06,  # Usage (Keyboard)
        0xA1, 0x01,  # Collection (Application)
        0x05, 0x07,  #   Usage Page (Keyboard/Keypad)
        0x19, 0xE0,  #   Usage Minimum (Left Control)
        0x29, 0xE7,  #   Usage Maximum (Right GUI)
        0x15, 0x00,  #   Logical Minimum (0)
        0x25, 0x01,  #   Logical Maximum (1)
        0x75, 0x01,  #   Report Size (1)
        0x95, 0x08,  #   Report Count (8)
        0x81, 0x02,  #   Input (Data,Var,Abs) - modifiers
        0x95, 0x01,  #   Report Count (1)
        0x75, 0x08,  #   Report Size (8)
        0x81, 0x01,  #   Input (Const,Array,Abs) - reserved
        0x95, 0x06,  #   Report Count (6)
        0x75, 0x08,  #   Report Size (8)
        0x15, 0x00,  #   Logical Minimum (0)
        0x25, 0x65,  #   Logical Maximum (101)
        0x05, 0x07,  #   Usage Page (Keyboard/Keypad)
        0x19, 0x00,  #   Usage Minimum (0)
        0x29, 0x65,  #   Usage Maximum (101)
        0x81, 0x00,  #   Input (Data,Array,Abs) - keycodes
        0xC0,        # End Collection
    ]
)

# Consumer Control device for reliable Android navigation keys (2 bytes LE usage).
CONSUMER_REPORT_DESC = bytes(
    [
        0x05, 0x0C,  # Usage Page (Consumer)
        0x09, 0x01,  # Usage (Consumer Control)
        0xA1, 0x01,  # Collection (Application)
        0x15, 0x00,  #   Logical Minimum (0)
        0x26, 0xFF, 0x03,  # Logical Maximum (0x03FF)
        0x19, 0x00,  #   Usage Minimum (0)
        0x2A, 0xFF, 0x03,  # Usage Maximum (0x03FF)
        0x75, 0x10,  #   Report Size (16)
        0x95, 0x01,  #   Report Count (1)
        0x81, 0x00,  #   Input (Data,Array,Abs)
        0xC0,        # End Collection
    ]
)

_MOD_LEFT_SHIFT = 0x02

_CONSUMER_USAGES: dict[str, int] = {
    "HOME": 0x0223,    # AC Home
    "BACK": 0x0224,    # AC Back
    "SEARCH": 0x0221,  # AC Search
}

_KEYBOARD_KEYS: dict[str, tuple[int, int]] = {
    "ENTER": (0, 0x28),
    "RETURN": (0, 0x28),
    "ESCAPE": (0, 0x29),
    "ESC": (0, 0x29),
    "BACKSPACE": (0, 0x2A),
    "DEL": (0, 0x2A),
    "DELETE": (0, 0x4C),
    "TAB": (0, 0x2B),
    "SPACE": (0, 0x2C),
    "RIGHT": (0, 0x4F),
    "LEFT": (0, 0x50),
    "DOWN": (0, 0x51),
    "UP": (0, 0x52),
}

_UNSHIFTED_ASCII: dict[str, int] = {
    **{chr(ord("a") + i): 0x04 + i for i in range(26)},
    "1": 0x1E, "2": 0x1F, "3": 0x20, "4": 0x21, "5": 0x22,
    "6": 0x23, "7": 0x24, "8": 0x25, "9": 0x26, "0": 0x27,
    "\n": 0x28, "\r": 0x28, "\t": 0x2B, " ": 0x2C,
    "-": 0x2D, "=": 0x2E, "[": 0x2F, "]": 0x30, "\\": 0x31,
    ";": 0x33, "'": 0x34, "`": 0x35, ",": 0x36, ".": 0x37, "/": 0x38,
}

_SHIFTED_ASCII: dict[str, int] = {
    **{chr(ord("A") + i): 0x04 + i for i in range(26)},
    "!": 0x1E, "@": 0x1F, "#": 0x20, "$": 0x21, "%": 0x22,
    "^": 0x23, "&": 0x24, "*": 0x25, "(": 0x26, ")": 0x27,
    "_": 0x2D, "+": 0x2E, "{": 0x2F, "}": 0x30, "|": 0x31,
    ":": 0x33, '"': 0x34, "~": 0x35, "<": 0x36, ">": 0x37, "?": 0x38,
}


class AoaHidError(RuntimeError):
    """Raised when AOA 2.0 HID discovery, registration, or input injection fails."""


@dataclass(frozen=True)
class AoaDeviceInfo:
    """Metadata describing a connected AOA 2.0-capable USB device."""

    vendor_id: int
    product_id: int
    serial: str | None
    manufacturer: str | None
    product: str | None
    protocol_version: int

    def display_name(self) -> str:
        label = " ".join(part for part in (self.manufacturer, self.product) if part).strip()
        label = label or f"{self.vendor_id:04x}:{self.product_id:04x}"
        serial_part = self.serial or "unknown-serial"
        return f"{label} ({self.vendor_id:04x}:{self.product_id:04x}, serial={serial_part})"


def _load_usb_core() -> Any:
    try:
        return importlib.import_module("usb.core")
    except ImportError as exc:
        raise AoaHidError(
            "pyusb is required for AOA HID control. Install it with "
            "`uv pip install pyusb` or run with `uv run --with pyusb ...`."
        ) from exc


def _usb_error_types(usb_core: Any) -> tuple[type[BaseException], ...]:
    usb_err = getattr(usb_core, "USBError", None)
    if isinstance(usb_err, type) and issubclass(usb_err, BaseException):
        return (usb_err, OSError, ValueError, NotImplementedError)
    return (OSError, ValueError, NotImplementedError)


def _safe_usb_str(dev: Any, attr: str, usb_errors: tuple[type[BaseException], ...]) -> str | None:
    try:
        val = getattr(dev, attr, None)
    except usb_errors:
        return None
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _get_aoa_protocol(dev: Any, usb_errors: tuple[type[BaseException], ...]) -> int | None:
    try:
        # Ignore standard USB hubs (device class 0x09).
        if getattr(dev, "bDeviceClass", None) == 0x09:
            return None
        raw = dev.ctrl_transfer(0xC0, AOA_GET_PROTOCOL, 0, 0, 2)
    except usb_errors:
        return None
    data = bytes(raw)
    if len(data) < 2:
        return None
    return int.from_bytes(data[:2], "little")


def normalized_to_hid(nx: int, ny: int, *, rotation: int = 0) -> tuple[int, int]:
    """Maps normalized ``0..1000`` screen coordinates to ``0..32767`` HID space."""
    if rotation not in VALID_TOUCH_ROTATIONS:
        raise ValueError(f"Unsupported touch rotation {rotation}; expected one of 0, 90, 180, 270.")
    cx = max(0, min(int(nx), NORM_MAX))
    cy = max(0, min(int(ny), NORM_MAX))
    if rotation == 90:
        cx, cy = cy, NORM_MAX - cx
    elif rotation == 180:
        cx, cy = NORM_MAX - cx, NORM_MAX - cy
    elif rotation == 270:
        cx, cy = NORM_MAX - cy, cx
    hid_x = (cx * HID_MAX_COORD + NORM_MAX // 2) // NORM_MAX
    hid_y = (cy * HID_MAX_COORD + NORM_MAX // 2) // NORM_MAX
    return min(hid_x, HID_MAX_COORD), min(hid_y, HID_MAX_COORD)


def pack_touch_report(tip: bool, hid_x: int, hid_y: int, *, contact_id: int = 0) -> bytes:
    """Packs a single-finger AOA HID touch report (matches ``TOUCH_REPORT_DESC``)."""
    tip_val = 1 if tip else 0
    contact_count = 1 if tip else 0
    clamped_x = max(0, min(int(hid_x), HID_MAX_COORD))
    clamped_y = max(0, min(int(hid_y), HID_MAX_COORD))
    return struct.pack("<BBBHHB", 1, tip_val, contact_id & 0xFF, clamped_x, clamped_y, contact_count)


def pack_keyboard_report(modifier: int = 0, keycode: int = 0) -> bytes:
    """Packs an 8-byte USB HID boot keyboard report."""
    return struct.pack("<BBBBBBBB", modifier & 0xFF, 0, keycode & 0xFF, 0, 0, 0, 0, 0)


def pack_consumer_report(usage: int = 0) -> bytes:
    """Packs a 2-byte USB HID Consumer Control report."""
    return struct.pack("<H", usage & 0x03FF)


def char_to_hid_key(ch: str) -> tuple[int, int] | None:
    """Maps a printable US-ASCII character to ``(modifier, keycode)``."""
    if ch in _UNSHIFTED_ASCII:
        return 0, _UNSHIFTED_ASCII[ch]
    if ch in _SHIFTED_ASCII:
        return _MOD_LEFT_SHIFT, _SHIFTED_ASCII[ch]
    return None


def find_aoa_devices(
    *,
    vendor_id: int | None = None,
    serial: str | None = None,
    usb_core: Any = None,
) -> list[tuple[Any, AoaDeviceInfo]]:
    """Enumerates connected USB devices that support AOA protocol version >= 2."""
    core = usb_core if usb_core is not None else _load_usb_core()
    usb_errors = _usb_error_types(core)

    find_kwargs: dict[str, Any] = {"find_all": True}
    if vendor_id is not None:
        find_kwargs["idVendor"] = vendor_id

    try:
        candidates = list(core.find(**find_kwargs) or [])
    except usb_errors as exc:
        raise AoaHidError(f"Failed to enumerate USB devices: {exc}") from exc

    matches: list[tuple[Any, AoaDeviceInfo]] = []
    for dev in candidates:
        dev_serial = _safe_usb_str(dev, "serial_number", usb_errors)
        if serial is not None and dev_serial != serial:
            continue
        proto = _get_aoa_protocol(dev, usb_errors)
        if proto is None or proto < 2:
            continue
        info = AoaDeviceInfo(
            vendor_id=int(getattr(dev, "idVendor", 0)),
            product_id=int(getattr(dev, "idProduct", 0)),
            serial=dev_serial,
            manufacturer=_safe_usb_str(dev, "manufacturer", usb_errors),
            product=_safe_usb_str(dev, "product", usb_errors),
            protocol_version=proto,
        )
        matches.append((dev, info))
    return matches


class AoaHidController:
    """Thread-safe AOA 2.0 HID input controller with automatic USB reconnection."""

    def __init__(
        self,
        *,
        vendor_id: int | None = None,
        serial: str | None = None,
        rotation: int = 0,
        enable_keyboard: bool = True,
        enable_consumer: bool = True,
        register_delay_s: float = 1.5,
        reconnect_timeout_s: float = 15.0,
        reconnect_poll_s: float = 0.5,
        usb_core: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rotation not in VALID_TOUCH_ROTATIONS:
            raise ValueError(
                f"Unsupported touch rotation {rotation}; expected one of 0, 90, 180, 270."
            )
        self.vendor_id = vendor_id
        self.serial = serial
        self.rotation = rotation
        self.enable_keyboard = enable_keyboard
        self.enable_consumer = enable_consumer
        self.register_delay_s = max(0.0, register_delay_s)
        self.reconnect_timeout_s = max(0.0, reconnect_timeout_s)
        self.reconnect_poll_s = max(0.05, reconnect_poll_s)
        self._usb_core = usb_core
        self._sleep = sleep_fn
        self._lock = threading.RLock()
        self._dev: Any = None
        self._registered_ids: list[int] = []
        self.device_info: AoaDeviceInfo | None = None

    def __enter__(self) -> AoaHidController:
        self.connect()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _core(self) -> Any:
        if self._usb_core is None:
            self._usb_core = _load_usb_core()
        return self._usb_core

    def _ctrl_out(self, dev: Any, req: int, value: int = 0, index: int = 0, data: Any = None) -> None:
        dev.ctrl_transfer(0x40, req, value, index, data)

    def _register_descriptor(self, dev: Any, hid_id: int, desc: bytes) -> None:
        self._ctrl_out(dev, AOA_REGISTER_HID, hid_id, len(desc))
        self._ctrl_out(dev, AOA_SET_HID_REPORT_DESC, hid_id, 0, desc)
        self._registered_ids.append(hid_id)

    def _unregister_all_locked(self) -> None:
        dev = self._dev
        ids = list(self._registered_ids)
        self._registered_ids.clear()
        self._dev = None
        if dev is None:
            return
        usb_errors = _usb_error_types(self._core())
        for hid_id in ids:
            try:
                self._ctrl_out(dev, AOA_UNREGISTER_HID, hid_id, 0)
            except usb_errors:
                logger.debug(f"Ignoring USB error while unregistering HID {hid_id}.")

    def connect(self) -> AoaDeviceInfo:
        """Finds an AOA 2.0 Android device and registers virtual HID descriptors."""
        with self._lock:
            self._unregister_all_locked()
            core = self._core()
            matches = find_aoa_devices(
                vendor_id=self.vendor_id,
                serial=self.serial,
                usb_core=core,
            )
            if not matches:
                target_desc = []
                if self.vendor_id is not None:
                    target_desc.append(f"vendor={self.vendor_id:#06x}")
                if self.serial:
                    target_desc.append(f"serial={self.serial}")
                suffix = f" ({', '.join(target_desc)})" if target_desc else ""
                raise AoaHidError(
                    f"No AOA 2.0-capable Android device found{suffix}. "
                    "Check the USB cable, permissions (udev), and VENDOR_ID/serial."
                )

            dev, info = matches[0]
            if len(matches) > 1 and not self.serial:
                logger.warning(
                    f"Multiple AOA 2.0 devices found; selecting {info.display_name()}. "
                    "Pass --serial to target a specific device."
                )

            usb_errors = _usb_error_types(core)
            try:
                self._dev = dev
                self._register_descriptor(dev, TOUCH_HID_ID, TOUCH_REPORT_DESC)
                if self.enable_keyboard:
                    self._register_descriptor(dev, KEYBOARD_HID_ID, KEYBOARD_REPORT_DESC)
                if self.enable_consumer:
                    self._register_descriptor(dev, CONSUMER_HID_ID, CONSUMER_REPORT_DESC)
            except usb_errors as exc:
                self._unregister_all_locked()
                raise AoaHidError(
                    f"Failed to register AOA HID descriptors on {info.display_name()}: {exc}"
                ) from exc

            # Lock subsequent reconnects to the same physical serial when available.
            if self.serial is None and info.serial:
                self.serial = info.serial
            self.device_info = info
            if self.register_delay_s > 0:
                self._sleep(self.register_delay_s)
            logger.info(f"AOA HID ready on {info.display_name()} (HID ids={self._registered_ids})")
            return info

    def close(self) -> None:
        """Unregisters all virtual HID devices."""
        with self._lock:
            self._unregister_all_locked()

    def reconnect(self) -> AoaDeviceInfo:
        """Waits for the device to reappear after USB re-enumeration and re-registers HID."""
        deadline = time.monotonic() + self.reconnect_timeout_s
        last_error: AoaHidError | None = None
        while True:
            try:
                return self.connect()
            except AoaHidError as exc:
                last_error = exc
                if time.monotonic() >= deadline:
                    raise AoaHidError(
                        f"Timed out waiting for AOA device to reconnect after USB reset: {last_error}"
                    ) from last_error
                self._sleep(self.reconnect_poll_s)

    def _run_with_reconnect(self, action_name: str, operation: Callable[[Any], T]) -> T:
        with self._lock:
            if self._dev is None:
                self.connect()
            usb_errors = _usb_error_types(self._core())
            try:
                return operation(self._dev)
            except usb_errors as exc:
                logger.warning(
                    f"USB error during AOA {action_name} ({exc}); reconnecting and retrying once."
                )
                self._unregister_all_locked()
                self.reconnect()
                try:
                    return operation(self._dev)
                except usb_errors as retry_exc:
                    raise AoaHidError(
                        f"AOA {action_name} failed after reconnect: {retry_exc}"
                    ) from retry_exc

    def _send_hid(self, dev: Any, hid_id: int, report: bytes) -> None:
        self._ctrl_out(dev, AOA_SEND_HID_EVENT, hid_id, 0, report)

    def tap(self, nx: int, ny: int, *, times: int = 1, delay_ms: int = 100) -> None:
        """Performs one or more taps at normalized ``0..1000`` coordinates."""
        hid_x, hid_y = normalized_to_hid(nx, ny, rotation=self.rotation)
        count = max(1, int(times))
        gap_s = max(0.0, delay_ms / 1000.0)

        def _op(dev: Any) -> None:
            for idx in range(count):
                self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(True, hid_x, hid_y))
                self._sleep(0.06)
                self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(False, hid_x, hid_y))
                if idx + 1 < count and gap_s > 0:
                    self._sleep(gap_s)

        self._run_with_reconnect("tap", _op)

    def tap_sequence(self, points: Sequence[tuple[int, int]], *, delay_ms: int = 50) -> None:
        """Taps a sequence of normalized ``0..1000`` points."""
        if not points:
            return
        gap_s = max(0.0, delay_ms / 1000.0)
        hid_points = [normalized_to_hid(nx, ny, rotation=self.rotation) for nx, ny in points]

        def _op(dev: Any) -> None:
            for idx, (hid_x, hid_y) in enumerate(hid_points):
                self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(True, hid_x, hid_y))
                self._sleep(0.05)
                self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(False, hid_x, hid_y))
                if idx + 1 < len(hid_points) and gap_s > 0:
                    self._sleep(gap_s)

        self._run_with_reconnect("tap_sequence", _op)

    def long_press(self, nx: int, ny: int, *, duration_ms: int = 1000) -> None:
        """Presses and holds at normalized ``0..1000`` coordinates."""
        hid_x, hid_y = normalized_to_hid(nx, ny, rotation=self.rotation)
        hold_s = max(0.05, duration_ms / 1000.0)

        def _op(dev: Any) -> None:
            self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(True, hid_x, hid_y))
            self._sleep(hold_s)
            self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(False, hid_x, hid_y))

        self._run_with_reconnect("long_press", _op)

    def swipe(
        self,
        start_nx: int,
        start_ny: int,
        end_nx: int,
        end_ny: int,
        *,
        duration_ms: int = 400,
        steps: int = 20,
    ) -> None:
        """Performs a smooth interpolated swipe between normalized ``0..1000`` coordinates."""
        step_count = max(1, int(steps))
        interval_s = max(0.0, (duration_ms / 1000.0) / step_count)
        start_x, start_y = normalized_to_hid(start_nx, start_ny, rotation=self.rotation)
        end_x, end_y = normalized_to_hid(end_nx, end_ny, rotation=self.rotation)

        def _op(dev: Any) -> None:
            for i in range(step_count + 1):
                t = i / step_count
                hx = round(start_x + (end_x - start_x) * t)
                hy = round(start_y + (end_y - start_y) * t)
                self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(True, hx, hy))
                if interval_s > 0:
                    self._sleep(interval_s)
            self._send_hid(dev, TOUCH_HID_ID, pack_touch_report(False, end_x, end_y))

        self._run_with_reconnect("swipe", _op)

    def press_key(self, key: str) -> None:
        """Sends a named navigation or keyboard key over AOA HID."""
        normalized = key.strip().upper().removeprefix("KEYCODE_")
        if normalized in _CONSUMER_USAGES:
            if not self.enable_consumer:
                raise AoaHidError(f"Consumer HID is disabled; cannot send key '{key}'.")
            usage = _CONSUMER_USAGES[normalized]

            def _consumer_op(dev: Any) -> None:
                self._send_hid(dev, CONSUMER_HID_ID, pack_consumer_report(usage))
                self._sleep(0.04)
                self._send_hid(dev, CONSUMER_HID_ID, pack_consumer_report(0))

            self._run_with_reconnect(f"press_key({normalized})", _consumer_op)
            return

        if normalized in _KEYBOARD_KEYS:
            if not self.enable_keyboard:
                raise AoaHidError(f"Keyboard HID is disabled; cannot send key '{key}'.")
            modifier, keycode = _KEYBOARD_KEYS[normalized]

            def _kb_op(dev: Any) -> None:
                self._send_hid(dev, KEYBOARD_HID_ID, pack_keyboard_report(modifier, keycode))
                self._sleep(0.04)
                self._send_hid(dev, KEYBOARD_HID_ID, pack_keyboard_report(0, 0))

            self._run_with_reconnect(f"press_key({normalized})", _kb_op)
            return

        raise AoaHidError(
            f"Unsupported AOA HID key '{key}'. Supported keys: "
            f"{', '.join(sorted({*_CONSUMER_USAGES, *_KEYBOARD_KEYS}))}."
        )

    def input_text(self, text: str, *, key_delay_ms: int = 25) -> None:
        """Types US-ASCII text using the virtual AOA HID boot keyboard."""
        if not self.enable_keyboard:
            raise AoaHidError("Keyboard HID is disabled; cannot inject text.")
        mapped: list[tuple[int, int]] = []
        unsupported: list[str] = []
        for ch in text:
            pair = char_to_hid_key(ch)
            if pair is None:
                unsupported.append(ch)
            else:
                mapped.append(pair)
        if unsupported:
            bad = "".join(dict.fromkeys(unsupported))
            raise AoaHidError(
                f"AOA HID boot keyboard only supports US-ASCII characters; unsupported: {bad!r}."
            )
        delay_s = max(0.0, key_delay_ms / 1000.0)

        def _op(dev: Any) -> None:
            for modifier, keycode in mapped:
                self._send_hid(dev, KEYBOARD_HID_ID, pack_keyboard_report(modifier, keycode))
                self._sleep(0.02)
                self._send_hid(dev, KEYBOARD_HID_ID, pack_keyboard_report(0, 0))
                if delay_s > 0:
                    self._sleep(delay_s)

        self._run_with_reconnect("input_text", _op)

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

"""Hermetic unit tests for the AOA 2.0 HID controller."""

from __future__ import annotations

import struct
import types

import pytest

from artemis.interfaces.touch_api.aoa_hid import (
    AOA_GET_PROTOCOL,
    AOA_REGISTER_HID,
    AOA_SEND_HID_EVENT,
    AOA_SET_HID_REPORT_DESC,
    AOA_UNREGISTER_HID,
    CONSUMER_HID_ID,
    HID_MAX_COORD,
    KEYBOARD_HID_ID,
    TOUCH_HID_ID,
    AoaHidController,
    AoaHidError,
    char_to_hid_key,
    find_aoa_devices,
    normalized_to_hid,
    pack_consumer_report,
    pack_keyboard_report,
    pack_touch_report,
)


class FakeUsbError(OSError):
    """Fake pyusb USBError for hermetic testing."""


class FakeUsbDevice:
    """Minimal USB device stub supporting AOA 2.0 control transfers."""

    def __init__(
        self,
        *,
        vendor_id: int = 0x22B8,
        product_id: int = 0x2E76,
        serial: str = "N3KN4M0112",
        manufacturer: str = "motorola",
        product: str = "moto g - 2025",
        protocol: int = 2,
        device_class: int = 0,
        fail_send_times: int = 0,
    ) -> None:
        self.idVendor = vendor_id
        self.idProduct = product_id
        self.serial_number = serial
        self.manufacturer = manufacturer
        self.product = product
        self.bDeviceClass = device_class
        self.protocol = protocol
        self.fail_send_times = fail_send_times
        self.transfers: list[tuple[int, int, int, int, bytes | int | None]] = []

    def ctrl_transfer(
        self,
        bm_request_type: int,
        b_request: int,
        w_value: int = 0,
        w_index: int = 0,
        data_or_w_length: bytes | int | None = None,
    ) -> bytes | int:
        self.transfers.append((bm_request_type, b_request, w_value, w_index, data_or_w_length))
        if bm_request_type == 0xC0 and b_request == AOA_GET_PROTOCOL:
            return self.protocol.to_bytes(2, "little")
        if b_request == AOA_SEND_HID_EVENT and self.fail_send_times > 0:
            self.fail_send_times -= 1
            raise FakeUsbError("No such device (it may have been disconnected)")
        return len(data_or_w_length) if isinstance(data_or_w_length, (bytes, bytearray)) else 0


def _fake_usb_core(devices: list[FakeUsbDevice]) -> types.SimpleNamespace:
    def _find(*, find_all: bool = False, idVendor: int | None = None, **_kw: object):
        matched = [d for d in devices if idVendor is None or d.idVendor == idVendor]
        return matched if find_all else (matched[0] if matched else None)

    return types.SimpleNamespace(find=_find, USBError=FakeUsbError)


def test_normalized_to_hid_bounds_and_rotations() -> None:
    assert normalized_to_hid(0, 0) == (0, 0)
    assert normalized_to_hid(1000, 1000) == (HID_MAX_COORD, HID_MAX_COORD)
    assert normalized_to_hid(-50, 2000) == (0, HID_MAX_COORD)
    assert normalized_to_hid(500, 500) == (16384, 16384)
    assert normalized_to_hid(100, 200, rotation=90) == normalized_to_hid(200, 900)
    assert normalized_to_hid(100, 200, rotation=180) == normalized_to_hid(900, 800)
    assert normalized_to_hid(100, 200, rotation=270) == normalized_to_hid(800, 100)
    with pytest.raises(ValueError, match="Unsupported touch rotation"):
        normalized_to_hid(0, 0, rotation=45)


def test_pack_reports_match_descriptor_layouts() -> None:
    down = struct.unpack("<BBBHHB", pack_touch_report(True, 100, 200))
    up = struct.unpack("<BBBHHB", pack_touch_report(False, 100, 200))
    assert down == (1, 1, 0, 100, 200, 1)
    assert up == (1, 0, 0, 100, 200, 0)

    kb = struct.unpack("<BBBBBBBB", pack_keyboard_report(0x02, 0x04))
    assert kb == (0x02, 0, 0x04, 0, 0, 0, 0, 0)

    consumer = struct.unpack("<H", pack_consumer_report(0x0223))
    assert consumer == (0x0223,)


def test_find_aoa_devices_skips_hubs_and_non_aoa_devices() -> None:
    hub = FakeUsbDevice(vendor_id=0x214B, device_class=0x09, serial="HUB")
    old_phone = FakeUsbDevice(vendor_id=0x18D1, serial="OLD", protocol=1)
    moto = FakeUsbDevice(vendor_id=0x22B8, serial="N3KN4M0112", protocol=2)
    other = FakeUsbDevice(vendor_id=0x04E8, serial="SAM999", protocol=2)
    core = _fake_usb_core([hub, old_phone, moto, other])

    found = find_aoa_devices(usb_core=core)
    assert [info.serial for _, info in found] == ["N3KN4M0112", "SAM999"]

    by_serial = find_aoa_devices(serial="N3KN4M0112", usb_core=core)
    assert len(by_serial) == 1
    assert by_serial[0][1].vendor_id == 0x22B8


def test_controller_registers_taps_swipes_keys_and_unregisters() -> None:
    dev = FakeUsbDevice()
    core = _fake_usb_core([dev])
    sleeps: list[float] = []

    with AoaHidController(
        vendor_id=0x22B8,
        serial="N3KN4M0112",
        register_delay_s=1.5,
        usb_core=core,
        sleep_fn=sleeps.append,
    ) as ctrl:
        assert ctrl.device_info is not None
        ctrl.tap(500, 500)
        ctrl.swipe(500, 800, 500, 200, duration_ms=100, steps=4)
        ctrl.press_key("HOME")
        ctrl.press_key("ENTER")
        ctrl.input_text("Ab!")

    registered = [t[2] for t in dev.transfers if t[1] == AOA_REGISTER_HID]
    desc_ids = [t[2] for t in dev.transfers if t[1] == AOA_SET_HID_REPORT_DESC]
    unregistered = [t[2] for t in dev.transfers if t[1] == AOA_UNREGISTER_HID]
    assert registered == [TOUCH_HID_ID, KEYBOARD_HID_ID, CONSUMER_HID_ID]
    assert desc_ids == [TOUCH_HID_ID, KEYBOARD_HID_ID, CONSUMER_HID_ID]
    assert unregistered == [TOUCH_HID_ID, KEYBOARD_HID_ID, CONSUMER_HID_ID]
    assert sleeps[0] == 1.5

    touch_reports = [
        struct.unpack("<BBBHHB", t[4])
        for t in dev.transfers
        if t[1] == AOA_SEND_HID_EVENT and t[2] == TOUCH_HID_ID and isinstance(t[4], bytes)
    ]
    # 2 events for tap + (4+1) down moves + 1 release for swipe = 8 touch reports.
    assert len(touch_reports) == 8
    assert touch_reports[0][1] == 1 and touch_reports[0][5] == 1
    assert touch_reports[1][1] == 0 and touch_reports[1][5] == 0
    assert touch_reports[2][4] > touch_reports[6][4]  # y moves upward (800 -> 200)
    assert touch_reports[7][1] == 0 and touch_reports[7][5] == 0

    consumer_reports = [
        struct.unpack("<H", t[4])[0]
        for t in dev.transfers
        if t[1] == AOA_SEND_HID_EVENT and t[2] == CONSUMER_HID_ID and isinstance(t[4], bytes)
    ]
    assert consumer_reports == [0x0223, 0]

    assert char_to_hid_key("é") is None
    kb_reports = [
        struct.unpack("<BBBBBBBB", t[4])
        for t in dev.transfers
        if t[1] == AOA_SEND_HID_EVENT and t[2] == KEYBOARD_HID_ID and isinstance(t[4], bytes)
    ]
    # ENTER (down/up) + 'A', 'b', '!' (down/up each) = 8 reports.
    assert len(kb_reports) == 8
    assert kb_reports[0][2] == 0x28  # ENTER
    assert kb_reports[2][0] == 0x02 and kb_reports[2][2] == 0x04  # 'A' (Shift+a)


def test_controller_reconnects_after_usb_reenumeration() -> None:
    reconnected_dev = FakeUsbDevice(serial="N3KN4M0112", product_id=0x2E76)
    pool: list[FakeUsbDevice] = []

    class DisconnectingDevice(FakeUsbDevice):
        def ctrl_transfer(self, bm, req, val=0, idx=0, data=None):
            if req == AOA_SEND_HID_EVENT:
                pool[:] = [reconnected_dev]
                raise FakeUsbError("No such device (it may have been disconnected)")
            return super().ctrl_transfer(bm, req, val, idx, data)

    first_dev = DisconnectingDevice(serial="N3KN4M0112")
    pool.append(first_dev)

    def _find(*, find_all: bool = False, **_kw: object):
        return list(pool) if find_all else (pool[0] if pool else None)

    core = types.SimpleNamespace(find=_find, USBError=FakeUsbError)
    ctrl = AoaHidController(
        register_delay_s=0.0,
        reconnect_timeout_s=2.0,
        reconnect_poll_s=0.05,
        usb_core=core,
        sleep_fn=lambda _s: None,
    )
    ctrl.connect()
    assert ctrl.serial == "N3KN4M0112"

    ctrl.tap(250, 750)
    reconnected_sends = [t for t in reconnected_dev.transfers if t[1] == AOA_SEND_HID_EVENT]
    assert len(reconnected_sends) == 2
    ctrl.close()


def test_controller_rejects_non_ascii_text() -> None:
    dev = FakeUsbDevice()
    ctrl = AoaHidController(usb_core=_fake_usb_core([dev]), register_delay_s=0.0, sleep_fn=lambda _: None)
    ctrl.connect()
    with pytest.raises(AoaHidError, match="US-ASCII"):
        ctrl.input_text("Depuração")
    ctrl.close()

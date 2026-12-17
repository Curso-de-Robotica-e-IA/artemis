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

"""Pluggable physical action transports for the smartwatch bench.

Every transport consumes the exact same :class:`PhysicalActionIntent` in normalized
``[0.0, 1.0]`` smartwatch-screen coordinates:

* :class:`HumanBenchTransport` (default ``bench_human``): pauses execution, displays a
  pulsing overlay on the live camera feed + rectified ROI alongside clear Portuguese
  instructions in the terminal, and waits for the human operator to execute the gesture,
  remove their hand, and press SPACE/ENTER.
* :class:`SimulatedOverlayTransport` (``bench_sim``): non-blocking dry-run transport for
  automated tests and offline validation; logs intents and optionally saves annotated PNGs.
* :class:`HttpRobotTransport` (``bench_robot``): forwards ``PhysicalActionIntent`` JSON
  payloads over HTTP to the future 1-finger physical robot controller.
* :class:`SerialRobotTransport`: ready-to-extend skeleton for direct USB/Serial controllers.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Protocol, runtime_checkable

import cv2
import httpx
import numpy as np

from artemis.vision_bench.calibration import BenchROIExtractor
from artemis.vision_bench.camera import FrameSource
from artemis.vision_bench.intents import ActionIntentType, PhysicalActionIntent
from artemis.vision_bench.overlay import render_bench_preview, save_annotated_preview
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "DispatchResult",
    "HumanBenchTransport",
    "HttpRobotTransport",
    "PhysicalActionTransport",
    "SerialRobotTransport",
    "SimulatedOverlayTransport",
]


@dataclass
class DispatchResult:
    """Outcome returned by a :class:`PhysicalActionTransport`."""

    ok: bool
    message: str
    aborted: bool = False
    skipped: bool = False
    elapsed_s: float = 0.0
    annotated_path: str | None = None
    detail: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class PhysicalActionTransport(Protocol):
    """Contract shared by human-in-the-loop, simulated, and physical robot transports."""

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        """Executes or dispatches a normalized ``[0.0, 1.0]`` physical action intent."""
        ...

    async def close(self) -> None:
        """Releases any GUI windows, HTTP clients, or hardware connections."""
        ...


def _poll_terminal_key_nonblocking() -> str | None:
    """Returns a single character pressed in the terminal without blocking, or None."""
    if os.name == "nt":
        try:
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return ch
        except (ImportError, OSError):
            return None
        return None

    try:
        import select

        if sys.stdin and not sys.stdin.closed and sys.stdin.isatty():
            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if ready:
                return sys.stdin.read(1)
    except (OSError, ValueError):
        return None
    return None


def _print_human_prompt(intent: PhysicalActionIntent) -> None:
    """Prints a prominent Portuguese action card to the terminal."""
    lines = [
        "",
        "=" * 76,
        f"  ARTEMIS BANCADA SMARTWATCH{f' | PASSO {intent.step_number}' if intent.step_number else ''}",
        "-" * 76,
        f"  {intent.human_instruction_pt()}",
    ]
    if intent.target_description:
        lines.append(f"  Alvo: {intent.target_description}")
    if intent.rationale:
        summary = " ".join(str(intent.rationale).split())
        if len(summary) > 260:
            summary = summary[:257] + "..."
        lines.append(f"  Justificativa: {summary}")
    lines.append("-" * 76)
    if intent.intent_type == ActionIntentType.WAIT:
        lines.append(
            "  Aguarde o tempo indicado (ou pressione [ESPACO]/[ENTER] para continuar ja)."
        )
    else:
        lines.append(
            "  1) Execute o toque/gesto no smartwatch conforme a mira na tela."
        )
        lines.append(
            "  2) RETIRE A MAO da frente da camera."
        )
        lines.append(
            "  3) Pressione [ESPACO] ou [ENTER] (na janela de preview ou aqui no terminal)."
        )
        lines.append("     ([S] = pular acao | [ESC] = cancelar)")
    lines.append("=" * 76)
    print("\n".join(lines), flush=True)


class HumanBenchTransport:
    """Interactive human-in-the-loop transport for smartwatch bench validation.

    Pauses the ARTEMIS loop on every physical action, displays the live bench camera
    feed with a pulsing target overlay and side-by-side rectified watch screen, prints
    clear Portuguese instructions, and waits for SPACE/ENTER confirmation after the
    human finishes the gesture and removes their hand from the camera's field of view.
    """

    def __init__(
        self,
        frame_source: FrameSource | None = None,
        roi_extractor: BenchROIExtractor | None = None,
        *,
        show_window: bool = True,
        window_name: str = "Artemis - Bancada Smartwatch (Operador Humano)",
        post_confirm_delay_s: float = 0.25,
        snapshot_dir: str | Path | None = None,
        confirm_callback: Callable[[PhysicalActionIntent], str] | None = None,
    ) -> None:
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor
        self.show_window = show_window
        self.window_name = window_name
        self.post_confirm_delay_s = max(0.0, float(post_confirm_delay_s))
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self._confirm_callback = confirm_callback
        self._step_counter = 0
        self._window_open = False
        self.history: list[PhysicalActionIntent] = []

    def attach_vision(
        self,
        frame_source: FrameSource,
        roi_extractor: BenchROIExtractor,
    ) -> None:
        """Binds the live bench camera source and ROI extractor to this transport."""
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor

    def _wait_for_human_sync(self, intent: PhysicalActionIntent) -> tuple[str, str | None]:
        """Blocking helper executed inside a worker thread so asyncio stays responsive."""
        self._step_counter += 1
        if intent.step_number is None:
            intent.step_number = self._step_counter

        _print_human_prompt(intent)

        if self._confirm_callback is not None:
            decision = str(self._confirm_callback(intent)).strip().lower()
            return decision, None

        use_gui = self.show_window and self._frame_source is not None and self._roi_extractor is not None
        annotated_path: str | None = None

        if not use_gui:
            if intent.intent_type == ActionIntentType.WAIT and intent.duration_ms > 0:
                time.sleep(intent.duration_ms / 1000.0)
                return "confirm", annotated_path
            try:
                answer = input("  >>> Pressione [ENTER] apos executar e retirar a mao (s=pular, q=cancelar): ")
            except EOFError:
                return "confirm", annotated_path
            normalized = answer.strip().lower()
            if normalized in {"q", "quit", "cancel", "esc"}:
                return "abort", annotated_path
            if normalized in {"s", "skip", "pular"}:
                return "skip", annotated_path
            return "confirm", annotated_path

        assert self._frame_source is not None
        assert self._roi_extractor is not None

        start_ts = time.monotonic()
        wait_total_s = (
            intent.duration_ms / 1000.0 if intent.intent_type == ActionIntentType.WAIT else None
        )
        saved_snapshot = False
        decision = "confirm"

        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._window_open = True
        except cv2.error as exc:
            logger.warning(f"OpenCV GUI window unavailable ({exc}); falling back to terminal confirmation.")
            try:
                answer = input("  >>> Pressione [ENTER] apos executar e retirar a mao (s=pular, q=cancelar): ")
            except EOFError:
                return "confirm", annotated_path
            normalized = answer.strip().lower()
            if normalized in {"q", "quit", "cancel", "esc"}:
                return "abort", annotated_path
            if normalized in {"s", "skip", "pular"}:
                return "skip", annotated_path
            return "confirm", annotated_path

        while True:
            elapsed = time.monotonic() - start_ts
            pulse_phase = (elapsed * 1.8) % 1.0

            try:
                raw_frame = self._frame_source.read_frame(timeout_s=1.0)
                cam_frame = self._roi_extractor.prepare_camera_frame(raw_frame)
                roi_frame = self._roi_extractor.extract(cam_frame, already_rotated=True)
            except (RuntimeError, TimeoutError, OSError, cv2.error) as exc:
                logger.warning(f"Bench preview frame read warning: {exc}")
                cam_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                w, h = self._roi_extractor.output_size
                roi_frame = np.zeros((h, w, 3), dtype=np.uint8)

            if not saved_snapshot and self.snapshot_dir is not None:
                snap_file = self.snapshot_dir / f"step_{intent.step_number:03d}_{intent.intent_type.value.lower()}.png"
                annotated_path = str(
                    save_annotated_preview(
                        snap_file,
                        cam_frame,
                        roi_frame,
                        self._roi_extractor,
                        intent,
                    )
                )
                saved_snapshot = True

            if wait_total_s is not None:
                remaining = max(0.0, wait_total_s - elapsed)
                footer = (
                    f"Aguardando {remaining:.1f}s... "
                    "Pressione [ESPACO]/[ENTER] para continuar imediatamente | [ESC] Cancelar"
                )
                if remaining <= 0.0:
                    decision = "confirm"
                    break
            else:
                footer = (
                    "Execute no smartwatch, RETIRE A MAO da camera e pressione [ESPACO] ou [ENTER] "
                    "| [S] Pular | [ESC] Cancelar"
                )

            preview = render_bench_preview(
                cam_frame,
                roi_frame,
                self._roi_extractor,
                intent,
                pulse_phase=pulse_phase,
                footer_hint=footer,
            )
            cv2.imshow(self.window_name, preview)

            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10, 32):  # ENTER or SPACE
                decision = "confirm"
                break
            if key == 27:  # ESC
                decision = "abort"
                break
            if key in (ord("s"), ord("S")):
                decision = "skip"
                break

            term_ch = _poll_terminal_key_nonblocking()
            if term_ch is not None:
                if term_ch in ("\r", "\n", " "):
                    decision = "confirm"
                    break
                if term_ch == "\x1b":
                    decision = "abort"
                    break
                if term_ch.lower() == "s":
                    decision = "skip"
                    break

        return decision, annotated_path

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        """Pauses for human execution on the bench and returns after SPACE/ENTER confirmation."""
        start = time.monotonic()
        self.history.append(intent)
        decision, annotated_path = await asyncio.to_thread(self._wait_for_human_sync, intent)
        elapsed = round(time.monotonic() - start, 3)

        if decision == "abort":
            return DispatchResult(
                ok=False,
                aborted=True,
                elapsed_s=elapsed,
                annotated_path=annotated_path,
                message="Action cancelled by human bench operator (ESC).",
                payload=intent.to_robot_payload(),
            )
        if decision == "skip":
            return DispatchResult(
                ok=False,
                skipped=True,
                elapsed_s=elapsed,
                annotated_path=annotated_path,
                message="Action skipped by human bench operator.",
                payload=intent.to_robot_payload(),
            )

        if self.post_confirm_delay_s > 0 and self._confirm_callback is None:
            await asyncio.sleep(self.post_confirm_delay_s)

        return DispatchResult(
            ok=True,
            elapsed_s=elapsed,
            annotated_path=annotated_path,
            message=f"Human confirmed bench action: {intent.human_instruction_pt()}",
            payload=intent.to_robot_payload(),
        )

    async def close(self) -> None:
        if self._window_open:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                logger.debug("Bench preview window was already closed.")
            self._window_open = False


class SimulatedOverlayTransport:
    """Non-blocking simulated transport for dry-runs, CI, and hermetic unit tests."""

    def __init__(
        self,
        frame_source: FrameSource | None = None,
        roi_extractor: BenchROIExtractor | None = None,
        *,
        snapshot_dir: str | Path | None = None,
        log_jsonl_path: str | Path | None = None,
    ) -> None:
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path else None
        self.history: list[PhysicalActionIntent] = []

    def attach_vision(
        self,
        frame_source: FrameSource,
        roi_extractor: BenchROIExtractor,
    ) -> None:
        self._frame_source = frame_source
        self._roi_extractor = roi_extractor

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        start = time.monotonic()
        self.history.append(intent)
        payload = intent.to_robot_payload()
        annotated_path: str | None = None

        if (
            self.snapshot_dir is not None
            and self._frame_source is not None
            and self._roi_extractor is not None
        ):
            raw = self._frame_source.read_frame(timeout_s=2.0)
            cam = self._roi_extractor.prepare_camera_frame(raw)
            roi = self._roi_extractor.extract(cam, already_rotated=True)
            step_idx = intent.step_number or len(self.history)
            snap = self.snapshot_dir / f"sim_step_{step_idx:03d}_{intent.intent_type.value.lower()}.png"
            annotated_path = str(
                save_annotated_preview(snap, cam, roi, self._roi_extractor, intent)
            )

        if self.log_jsonl_path is not None:
            self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        logger.info(f"[SimulatedBench] Dispatched {intent.human_instruction_pt()} | payload={payload}")
        return DispatchResult(
            ok=True,
            elapsed_s=round(time.monotonic() - start, 4),
            annotated_path=annotated_path,
            message=f"Simulated bench action: {intent.human_instruction_pt()}",
            payload=payload,
        )

    async def close(self) -> None:
        return None


class HttpRobotTransport:
    """HTTP transport forwarding ``PhysicalActionIntent`` payloads to a 1-finger robot controller."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8002",
        *,
        endpoint: str = "/action",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = "/" + endpoint.lstrip("/")
        self.timeout_s = float(timeout_s)
        self._external_client = client

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        start = time.monotonic()
        payload = intent.to_robot_payload()
        url = f"{self.base_url}{self.endpoint}"

        if intent.intent_type == ActionIntentType.WAIT and intent.duration_ms > 0:
            await asyncio.sleep(intent.duration_ms / 1000.0)
            return DispatchResult(
                ok=True,
                elapsed_s=round(time.monotonic() - start, 3),
                message=f"Waited {intent.duration_ms}ms on robot bench.",
                payload=payload,
            )

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(url, json=payload, timeout=self.timeout_s)
            else:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(url, json=payload)

            data = resp.json() if resp.content else {}
            ok = bool(data.get("ok", resp.is_success))
            message = str(data.get("message") or f"Robot executed {intent.intent_type.value}.")
            error = data.get("error")
            return DispatchResult(
                ok=ok,
                elapsed_s=round(time.monotonic() - start, 3),
                message=message if ok else str(error or message),
                detail=str(error) if error else None,
                payload=payload,
            )
        except (httpx.HTTPError, OSError, ValueError, json.JSONDecodeError) as exc:
            return DispatchResult(
                ok=False,
                elapsed_s=round(time.monotonic() - start, 3),
                message=f"Robot HTTP transport failed ({url}): {exc}",
                detail=str(exc),
                payload=payload,
            )

    async def close(self) -> None:
        return None


class SerialRobotTransport:
    """Extension stub for a future USB/Serial single-finger robot controller (e.g. Arduino/ESP32)."""

    def __init__(self, port: str = "COM3", baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate

    def encode_command(self, intent: PhysicalActionIntent) -> str:
        """Encodes a ``PhysicalActionIntent`` into a single-line JSON serial command."""
        return json.dumps(intent.to_robot_payload(), separators=(",", ":")) + "\n"

    async def dispatch(self, intent: PhysicalActionIntent) -> DispatchResult:
        return DispatchResult(
            ok=False,
            message=(
                f"SerialRobotTransport on '{self.port}' is not connected yet. "
                f"Prepared payload: {self.encode_command(intent).strip()}"
            ),
            payload=intent.to_robot_payload(),
        )

    async def close(self) -> None:
        return None

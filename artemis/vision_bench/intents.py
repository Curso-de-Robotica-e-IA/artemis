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

"""Canonical physical action intents in normalized [0.0, 1.0] watch-screen coordinates.

ARTEMIS agents operate internally in the canonical ``0..1000`` integer coordinate space.
At the actuator boundary, :class:`BenchSmartwatchActuator` translates those calls into
hardware-agnostic :class:`PhysicalActionIntent` payloads in ``[0.0, 1.0]`` relative to
the rectified smartwatch ROI. Both :class:`HumanBenchTransport` (human-in-the-loop
bench validation) and future single-finger robot transports (HTTP / Serial / MQTT)
consume the exact same intent contract.
"""

from __future__ import annotations

from enum import Enum
import time
from typing import Any

from pydantic import BaseModel, Field

__all__ = [
    "ActionIntentType",
    "NormalizedPoint",
    "PhysicalActionIntent",
    "artemis_to_unit_coord",
    "format_human_instruction_pt",
    "unit_to_artemis_coord",
]


def artemis_to_unit_coord(value: int | float) -> float:
    """Converts a ``0..1000`` ARTEMIS coordinate into a clamped ``[0.0, 1.0]`` float."""
    clamped = max(0.0, min(1000.0, float(value)))
    return round(clamped / 1000.0, 4)


def unit_to_artemis_coord(value: float) -> int:
    """Converts a ``[0.0, 1.0]`` normalized coordinate back to ``0..1000`` integer scale."""
    clamped = max(0.0, min(1.0, float(value)))
    return int(round(clamped * 1000.0))


class ActionIntentType(str, Enum):
    """Supported physical single-finger actions on the smartwatch bench."""

    TAP = "TAP"
    TAP_SEQUENCE = "TAP_SEQUENCE"
    LONG_PRESS = "LONG_PRESS"
    SWIPE = "SWIPE"
    WAIT = "WAIT"


class NormalizedPoint(BaseModel):
    """A 2D point in normalized ``[0.0, 1.0]`` smartwatch-screen coordinates."""

    x: float = Field(..., ge=0.0, le=1.0, description="Horizontal position (0.0=left, 1.0=right)")
    y: float = Field(..., ge=0.0, le=1.0, description="Vertical position (0.0=top, 1.0=bottom)")

    @classmethod
    def from_artemis_1000(cls, nx: int | float, ny: int | float) -> NormalizedPoint:
        """Creates a normalized point from ARTEMIS ``0..1000`` coordinates."""
        return cls(x=artemis_to_unit_coord(nx), y=artemis_to_unit_coord(ny))

    def to_artemis_1000(self) -> tuple[int, int]:
        """Converts this point to ARTEMIS ``0..1000`` integer coordinates."""
        return (unit_to_artemis_coord(self.x), unit_to_artemis_coord(self.y))


class PhysicalActionIntent(BaseModel):
    """Hardware-agnostic physical action intent for a single-finger smartwatch actuator."""

    intent_type: ActionIntentType
    point: NormalizedPoint | None = Field(
        default=None,
        description="Primary point for TAP / LONG_PRESS in [0.0, 1.0] ROI coordinates.",
    )
    end_point: NormalizedPoint | None = Field(
        default=None,
        description="Destination point for SWIPE in [0.0, 1.0] ROI coordinates.",
    )
    points: list[NormalizedPoint] = Field(
        default_factory=list,
        description="Ordered sequence of points for TAP_SEQUENCE in [0.0, 1.0] coordinates.",
    )
    times: int = Field(default=1, ge=1, description="Repeat count for TAP actions.")
    delay_ms: int = Field(
        default=100,
        ge=0,
        description="Delay in milliseconds between repeated taps or sequence points.",
    )
    duration_ms: int = Field(
        default=400,
        ge=0,
        description="Hold/gesture/wait duration in milliseconds.",
    )
    target_description: str | None = Field(
        default=None,
        description="Semantic description of the UI target from the agent.",
    )
    rationale: str | None = Field(
        default=None,
        description="Short agent reasoning explaining why this action was chosen.",
    )
    step_number: int | None = Field(
        default=None,
        description="1-based step index within the current task, when available.",
    )
    timestamp: float = Field(default_factory=time.time)

    def to_robot_payload(self) -> dict[str, Any]:
        """Serializes the intent to a clean JSON dict ready for HTTP/Serial/MQTT transports."""
        payload: dict[str, Any] = {
            "type": self.intent_type.value,
            "timestamp": self.timestamp,
        }
        if self.intent_type == ActionIntentType.TAP and self.point is not None:
            payload.update(
                {
                    "x_norm": self.point.x,
                    "y_norm": self.point.y,
                    "times": self.times,
                    "delay_ms": self.delay_ms,
                }
            )
        elif self.intent_type == ActionIntentType.LONG_PRESS and self.point is not None:
            payload.update(
                {
                    "x_norm": self.point.x,
                    "y_norm": self.point.y,
                    "duration_ms": self.duration_ms,
                }
            )
        elif (
            self.intent_type == ActionIntentType.SWIPE
            and self.point is not None
            and self.end_point is not None
        ):
            payload.update(
                {
                    "x1_norm": self.point.x,
                    "y1_norm": self.point.y,
                    "x2_norm": self.end_point.x,
                    "y2_norm": self.end_point.y,
                    "duration_ms": self.duration_ms,
                }
            )
        elif self.intent_type == ActionIntentType.TAP_SEQUENCE:
            payload.update(
                {
                    "points": [{"x_norm": p.x, "y_norm": p.y} for p in self.points],
                    "delay_ms": self.delay_ms,
                }
            )
        elif self.intent_type == ActionIntentType.WAIT:
            payload.update({"duration_ms": self.duration_ms})

        if self.target_description:
            payload["target_description"] = self.target_description
        if self.step_number is not None:
            payload["step_number"] = self.step_number
        return payload

    def human_instruction_pt(self) -> str:
        """Returns a clear Portuguese instruction for a human bench operator."""
        return format_human_instruction_pt(self)


def format_human_instruction_pt(intent: PhysicalActionIntent) -> str:
    """Formats a :class:`PhysicalActionIntent` into a clear Portuguese bench command."""
    if intent.intent_type == ActionIntentType.TAP and intent.point is not None:
        if intent.times > 1:
            return (
                f"ACAO: {intent.times}x TOQUES em "
                f"(x={intent.point.x:.2f}, y={intent.point.y:.2f})"
            )
        return f"ACAO: TOQUE em (x={intent.point.x:.2f}, y={intent.point.y:.2f})"

    if intent.intent_type == ActionIntentType.LONG_PRESS and intent.point is not None:
        secs = intent.duration_ms / 1000.0
        return (
            f"ACAO: TOQUE LONGO ({secs:.1f}s) em "
            f"(x={intent.point.x:.2f}, y={intent.point.y:.2f})"
        )

    if (
        intent.intent_type == ActionIntentType.SWIPE
        and intent.point is not None
        and intent.end_point is not None
    ):
        return (
            f"ACAO: ARRASTE do ponto VERDE ({intent.point.x:.2f}, {intent.point.y:.2f}) "
            f"ao VERMELHO ({intent.end_point.x:.2f}, {intent.end_point.y:.2f})"
        )

    if intent.intent_type == ActionIntentType.TAP_SEQUENCE:
        pts = " -> ".join(f"({p.x:.2f}, {p.y:.2f})" for p in intent.points)
        return f"ACAO: SEQUENCIA DE {len(intent.points)} TOQUES: {pts}"

    if intent.intent_type == ActionIntentType.WAIT:
        secs = intent.duration_ms / 1000.0
        return f"ACAO: AGUARDE {secs:.1f}s (sem tocar no relogio)"

    return f"ACAO: {intent.intent_type.value}"

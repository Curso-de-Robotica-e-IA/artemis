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

"""Application settings and environment variable configuration management."""

import math
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings

from artemis.config.constants import (
    DEFAULT_ADB_HOST,
    DEFAULT_ADB_PORT,
    DEFAULT_MODEL,
    DEFAULT_PROFILE,
    ENV_ANTHROPIC_API_KEY,
    ENV_DATA_ENGINE_DB_PATH,
    ENV_GCP_API_KEY,
    ENV_GEMINI_API_KEY,
    ENV_GOOGLE_API_KEY,
    ENV_OCR_API_KEY,
    ENV_OPEN_ROUTER_API_KEY,
    ENV_OPENAI_API_KEY,
    ENV_VISION_API_KEY,
    ENV_VISION_ONLY_MODE,
    ENV_XAI_API_KEY,
)
from artemis.config.paths import (
    GLOBAL_APP_DIR,
    get_data_engine_db_path,
    get_default_traces_path,
    get_env_file,
    get_temp_dir,
)
from third_party.mobile_use.utils.logger import get_logger


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _load_dotenv_candidates() -> None:
    """Load .env files without overriding explicit process environment variables.

    Precedence: process env > CWD .env > canonical .env > global app .env.
    """
    seen: set[Path] = set()
    for candidate in (Path.cwd() / ".env", get_env_file(), GLOBAL_APP_DIR / ".env"):
        if not _safe_is_file(candidate):
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        load_dotenv(dotenv_path=candidate, override=False, verbose=True)


# Keys already present in the process environment before loading .env files, so
# explicit process/CLI overrides retain precedence even if .env is reloaded later.
PROCESS_ENV_KEYS: frozenset[str] = frozenset(os.environ.keys())

# Installed wheels load .env from the user directory, outside site-packages.
_load_dotenv_candidates()

logger = get_logger(__name__)


def is_placeholder_key(val: str | SecretStr | None) -> bool:
    """Check if an API credential is empty or an unconfigured placeholder value."""
    if val is None:
        return True
    raw_str = val.get_secret_value() if isinstance(val, SecretStr) else str(val)
    raw_str = raw_str.strip().lower()
    if not raw_str:
        return True
    if raw_str in (
        "api_key",
        "your_api_key",
        "your_api_key_here",
        "your_gemini_api_key_here",
        "your_google_cloud_vision_api_key_here",
        "your_openai_api_key_here",
        "your_anthropic_api_key_here",
        "your_openrouter_api_key_here",
        "your_xai_api_key_here",
        "none",
        "empty",
        "null",
        "undefined",
    ):
        return True
    if (
        (raw_str.startswith("your_") and raw_str.endswith("_here"))
        or (raw_str.startswith("<") and raw_str.endswith(">"))
        or (raw_str.startswith("[") and raw_str.endswith("]"))
        or "dummy" in raw_str
    ):
        return True
    return False


VALID_PHYSICAL_CAMERA_ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)
_MIN_MANUAL_CORNERS_CROSS = 1e-9


def _validate_manual_screen_corners_str(cleaned: str) -> str:
    """Validates a non-empty normalized 4-corner string in ``TL,TR,BR,BL`` order."""
    tokens = [tok.strip() for tok in cleaned.split(";")]
    if len(tokens) != 4 or any(not tok for tok in tokens):
        raise ValueError(
            f"Invalid MANUAL_SCREEN_CORNERS={cleaned!r}; "
            "expected 4 semicolon-separated 'x,y' pairs in TL,TR,BR,BL order."
        )

    pts: list[tuple[float, float]] = []
    for idx, token in enumerate(tokens):
        parts = [p.strip() for p in token.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1} ({token!r}); "
                "expected 'x,y' in TL,TR,BR,BL order."
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1} ({token!r}); "
                "expected numeric coordinates in [0.0, 1.0]."
            ) from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}; coordinates must be finite."
            )
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS corner #{idx + 1}=({x}, {y}); "
                "normalized coordinates must be within [0.0, 1.0]."
            )
        pts.append((x, y))

    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if cross <= _MIN_MANUAL_CORNERS_CROSS:
            raise ValueError(
                "Invalid MANUAL_SCREEN_CORNERS; expected a non-degenerate convex quad "
                "ordered clockwise as TL,TR,BR,BL."
            )

    return cleaned


class Settings(BaseSettings):
    """Centralized ARTEMIS runtime settings loaded from environment and .env files."""

    # LLM Provider Authentication
    OPENAI_API_KEY: SecretStr | None = None
    GOOGLE_API_KEY: SecretStr | None = None
    GEMINI_API_KEY: SecretStr | None = None
    GCP_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    XAI_API_KEY: SecretStr | None = None
    OPEN_ROUTER_API_KEY: SecretStr | None = None

    # Google Cloud Vision OCR Authentication
    OCR_API_KEY: SecretStr | None = None
    VISION_API_KEY: SecretStr | None = None
    API_KEY: SecretStr | None = None

    # Custom Provider Endpoints
    OPENAI_BASE_URL: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE_URL",
            "OPENAI_API_BASE",
        ),
    )

    # Android ADB Connectivity
    ADB_HOST: str | None = Field(default=DEFAULT_ADB_HOST)
    ADB_PORT: int | None = Field(default=DEFAULT_ADB_PORT)
    ADB_DEVICE_SERIAL: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ADB_DEVICE_SERIAL",
            "ANDROID_SERIAL",
            "ARTEMIS_DEVICE_ID",
        ),
    )
    ARTEMIS_ACTUATOR_BACKEND: str = Field(
        default="adb",
        description="Device actuation backend: 'adb' for direct ADB, or 'http' for HTTP Touch API.",
    )
    ARTEMIS_TOUCH_API_URL: str = Field(
        default="http://127.0.0.1:8001",
        description="Base URL for the HTTP Touch API server.",
    )
    ARTEMIS_TOUCH_API_TIMEOUT_S: float = Field(
        default=30.0,
        description="Timeout in seconds for HTTP Touch API requests.",
    )
    ARTEMIS_TOUCH_API_DEVICE_TIMEOUT_S: float = Field(
        default=300.0,
        description=(
            "Timeout in seconds for the initial POST /device handshake on the HTTP Touch API "
            "(real robot connection and internal setup typically takes 3+ minutes)."
        ),
    )
    USE_PHYSICAL_CAMERA: bool = Field(
        default=False,
        description=(
            "If True, the Touch API GET /screenshot endpoint captures frames from a connected "
            "physical USB camera instead of ADB screencap."
        ),
    )

    @field_validator("USE_PHYSICAL_CAMERA", mode="before")
    @classmethod
    def _parse_use_physical_camera(cls, v: object) -> bool:
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        return str(v).strip().strip("\"'").lower() in ("true", "1", "yes", "on")

    PHYSICAL_CAMERA_INDEX: int = Field(
        default=0,
        ge=0,
        description=(
            "OpenCV camera index used by the Touch API GET /screenshot endpoint when "
            "USE_PHYSICAL_CAMERA=true (0 = first camera; use 1+ on hosts with an "
            "integrated webcam to target an external USB camera)."
        ),
    )

    @field_validator("PHYSICAL_CAMERA_INDEX", mode="before")
    @classmethod
    def _parse_physical_camera_index(cls, v: object) -> int:
        if v is None:
            return 0
        if isinstance(v, bool):
            raise ValueError("PHYSICAL_CAMERA_INDEX must be a non-negative integer.")
        if isinstance(v, int):
            return v
        cleaned = str(v).strip().strip("\"'")
        if not cleaned:
            return 0
        return int(cleaned)

    PHYSICAL_CAMERA_ROTATION: int = Field(
        default=0,
        description=(
            "Clockwise rotation in degrees applied to raw physical camera frames before "
            "ArUco detection and perspective warp (0, 90, 180, or 270; use 90 for "
            "landscape camera mounts with the phone top on the left)."
        ),
    )

    @field_validator("PHYSICAL_CAMERA_ROTATION", mode="before")
    @classmethod
    def _parse_physical_camera_rotation(cls, v: object) -> int:
        if v is None:
            return 0
        if isinstance(v, bool):
            raise ValueError(
                "Invalid PHYSICAL_CAMERA_ROTATION; expected one of 0, 90, 180, or 270 degrees."
            )
        if isinstance(v, int):
            angle = v
        else:
            cleaned = str(v).strip().strip("\"'")
            if not cleaned:
                return 0
            try:
                angle = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PHYSICAL_CAMERA_ROTATION={v!r}; "
                    "expected one of 0, 90, 180, or 270 degrees."
                ) from exc
        if angle not in VALID_PHYSICAL_CAMERA_ROTATIONS:
            raise ValueError(
                f"Invalid PHYSICAL_CAMERA_ROTATION={angle}; "
                "expected one of 0, 90, 180, or 270 degrees."
            )
        return angle

    PHYSICAL_CAMERA_WIDTH: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional OpenCV capture frame width in pixels (CAP_PROP_FRAME_WIDTH) when "
            "USE_PHYSICAL_CAMERA=true. Unset (None) preserves backend default."
        ),
    )
    PHYSICAL_CAMERA_HEIGHT: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional OpenCV capture frame height in pixels (CAP_PROP_FRAME_HEIGHT) when "
            "USE_PHYSICAL_CAMERA=true. Unset (None) preserves backend default."
        ),
    )
    PHYSICAL_CAMERA_FPS: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional OpenCV capture frame rate (CAP_PROP_FPS) when "
            "USE_PHYSICAL_CAMERA=true. Unset (None) preserves backend default."
        ),
    )
    PHYSICAL_CAMERA_FOURCC: str | None = Field(
        default=None,
        description=(
            "Optional 4-character ASCII FOURCC code (CAP_PROP_FOURCC, e.g., MJPG, YUY2, NV12) "
            "when USE_PHYSICAL_CAMERA=true. Unset (None) lets the camera use its native format."
        ),
    )

    @field_validator(
        "PHYSICAL_CAMERA_WIDTH",
        "PHYSICAL_CAMERA_HEIGHT",
        "PHYSICAL_CAMERA_FPS",
        mode="before",
    )
    @classmethod
    def _parse_optional_positive_camera_int(cls, v: object, info: ValidationInfo) -> int | None:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError(f"Invalid {info.field_name}; expected a positive integer.")
        if isinstance(v, int):
            value = v
        else:
            cleaned = str(v).strip().strip("\"'")
            if not cleaned:
                return None
            try:
                value = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {info.field_name}={v!r}; expected a positive integer."
                ) from exc
        if value <= 0:
            raise ValueError(f"Invalid {info.field_name}={value}; expected a positive integer.")
        return value

    @field_validator("PHYSICAL_CAMERA_FOURCC", mode="before")
    @classmethod
    def _parse_optional_camera_fourcc(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError(
                f"Invalid PHYSICAL_CAMERA_FOURCC={v!r}; "
                "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
            )
        cleaned = v.strip().strip("\"'")
        if not cleaned:
            return None
        if len(cleaned) != 4 or not cleaned.isascii():
            raise ValueError(
                f"Invalid PHYSICAL_CAMERA_FOURCC={v!r}; "
                "expected a 4-character ASCII string (e.g., MJPG, YUY2, NV12)."
            )
        return cleaned

    USE_ARUCO_CROP: bool = Field(
        default=False,
        description=(
            "If True, physical camera screenshots apply ArUco 4-corner perspective correction "
            "and screen cropping."
        ),
    )

    @field_validator("USE_ARUCO_CROP", mode="before")
    @classmethod
    def _parse_use_aruco_crop(cls, v: object) -> bool:
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        return str(v).strip().strip("\"'").lower() in ("true", "1", "yes", "on")

    ARUCO_DICT: str = Field(
        default="DICT_6X6_250",
        description=(
            "OpenCV ArUco dictionary name used when USE_ARUCO_CROP=true "
            "(e.g., DICT_4X4_50, DICT_5X5_100, DICT_6X6_250, DICT_APRILTAG_36h11)."
        ),
    )

    @field_validator("ARUCO_DICT", mode="before")
    @classmethod
    def _parse_aruco_dict(cls, v: object) -> str:
        if v is None:
            return "DICT_6X6_250"
        cleaned = str(v).strip().strip("\"'")
        return cleaned or "DICT_6X6_250"

    ARUCO_OUTPUT_WIDTH: int = Field(
        default=720,
        gt=0,
        description="Target rectified output width in pixels before ARUCO_CROP_* trimming.",
    )
    ARUCO_OUTPUT_HEIGHT: int = Field(
        default=1600,
        gt=0,
        description="Target rectified output height in pixels before ARUCO_CROP_* trimming.",
    )

    @field_validator("ARUCO_OUTPUT_WIDTH", "ARUCO_OUTPUT_HEIGHT", mode="before")
    @classmethod
    def _parse_aruco_output_dim(cls, v: object, info: ValidationInfo) -> int:
        default_dim = 720 if info.field_name == "ARUCO_OUTPUT_WIDTH" else 1600
        if v is None:
            return default_dim
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be a positive integer.")
        if isinstance(v, int):
            return v
        cleaned = str(v).strip().strip("\"'")
        if not cleaned:
            return default_dim
        return int(cleaned)

    ARUCO_CROP_TOP: float = Field(
        default=0.0,
        ge=0.0,
        le=0.45,
        description="Normalized top margin (0.0-0.45) trimmed after ArUco perspective warp.",
    )
    ARUCO_CROP_BOTTOM: float = Field(
        default=0.0,
        ge=0.0,
        le=0.45,
        description="Normalized bottom margin (0.0-0.45) trimmed after ArUco perspective warp.",
    )
    ARUCO_CROP_LEFT: float = Field(
        default=0.0,
        ge=0.0,
        le=0.45,
        description="Normalized left margin (0.0-0.45) trimmed after ArUco perspective warp.",
    )
    ARUCO_CROP_RIGHT: float = Field(
        default=0.0,
        ge=0.0,
        le=0.45,
        description="Normalized right margin (0.0-0.45) trimmed after ArUco perspective warp.",
    )

    @field_validator(
        "ARUCO_CROP_TOP",
        "ARUCO_CROP_BOTTOM",
        "ARUCO_CROP_LEFT",
        "ARUCO_CROP_RIGHT",
        mode="before",
    )
    @classmethod
    def _parse_aruco_crop_margin(cls, v: object, info: ValidationInfo) -> float:
        if v is None:
            return 0.0
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be a float between 0.0 and 0.45.")
        if isinstance(v, (int, float)):
            return float(v)
        cleaned = str(v).strip().strip("\"'")
        if not cleaned:
            return 0.0
        return float(cleaned)

    USE_MANUAL_SCREEN_CROP: bool = Field(
        default=False,
        description=(
            "If True and USE_ARUCO_CROP=false, physical camera screenshots warp the rotated "
            "frame using the 4 normalized MANUAL_SCREEN_CORNERS into "
            "ARUCO_OUTPUT_WIDTH x ARUCO_OUTPUT_HEIGHT."
        ),
    )

    @field_validator("USE_MANUAL_SCREEN_CROP", mode="before")
    @classmethod
    def _parse_use_manual_screen_crop(cls, v: object) -> bool:
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        return str(v).strip().strip("\"'").lower() in ("true", "1", "yes", "on")

    MANUAL_SCREEN_CORNERS: str | None = Field(
        default=None,
        description=(
            "Optional 4 normalized (0..1) screen corners in TL,TR,BR,BL order after "
            "PHYSICAL_CAMERA_ROTATION, formatted as 'x1,y1;x2,y2;x3,y3;x4,y4'."
        ),
    )

    @field_validator("MANUAL_SCREEN_CORNERS", mode="before")
    @classmethod
    def _parse_manual_screen_corners(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError(
                f"Invalid MANUAL_SCREEN_CORNERS={v!r}; "
                "expected 'x1,y1;x2,y2;x3,y3;x4,y4' in TL,TR,BR,BL order."
            )
        cleaned = v.strip().strip("\"'")
        if not cleaned:
            return None
        return _validate_manual_screen_corners_str(cleaned)

    RFNIT_PURE_VISUAL_INPUT: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("RFNIT_PURE_VISUAL_INPUT", "PURE_VISUAL_INPUT"),
        description=(
            "If True, disables ADB app launch (manage_app) and direct ADB text injection "
            "(input_text), enforcing visual navigation and letter-by-letter on-screen virtual "
            "keyboard typing. If unset (None), automatically follows USE_PHYSICAL_CAMERA."
        ),
    )
    DISABLE_ADB_LAUNCH_APP: bool | None = Field(
        default=None,
        description=(
            "If True, disables ADB manage_app shortcuts. If unset (None), follows "
            "RFNIT_PURE_VISUAL_INPUT."
        ),
    )
    DISABLE_ADB_KEY_EVENTS: bool | None = Field(
        default=None,
        description=(
            "If True, disables ADB/hardware press_key events (HOME, BACK, RECENTS, ENTER), "
            "forcing the agent to tap on-screen Android navigation bar icons and virtual "
            "keyboard action keys instead. If unset (None), follows RFNIT_PURE_VISUAL_INPUT."
        ),
    )

    @field_validator(
        "RFNIT_PURE_VISUAL_INPUT",
        "DISABLE_ADB_LAUNCH_APP",
        "DISABLE_ADB_KEY_EVENTS",
        "VISION_COORD_GRID",
        mode="before",
    )
    @classmethod
    def _parse_optional_bool_flag(cls, v: object, info: ValidationInfo) -> bool | None:
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        cleaned = str(v).strip().strip("\"'").lower()
        if not cleaned:
            return None
        if cleaned in ("true", "1", "yes", "on"):
            return True
        if cleaned in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{info.field_name} must be a boolean value or empty.")

    PHYSICAL_CAMERA_FLUSH_FRAMES: int = Field(
        default=15,
        ge=1,
        le=30,
        description=(
            "Number of buffered frames to flush from the persistent OpenCV VideoCapture "
            "before capturing the live frame."
        ),
    )
    PHYSICAL_CAMERA_DRAIN_MS: int = Field(
        default=450,
        ge=0,
        description=(
            "Minimum wall-clock duration in milliseconds to continuously drain buffered frames "
            "via full read() calls from the persistent physical camera handle after "
            "PHYSICAL_CAMERA_SETTLE_MS before capturing the live frame."
        ),
    )
    PHYSICAL_CAMERA_SETTLE_MS: int = Field(
        default=1500,
        ge=0,
        description=(
            "Minimum post-action settling delay in milliseconds when USE_PHYSICAL_CAMERA=true "
            "so UI transitions and USB camera frames reflect the latest screen."
        ),
    )

    @field_validator(
        "PHYSICAL_CAMERA_FLUSH_FRAMES",
        "PHYSICAL_CAMERA_DRAIN_MS",
        "PHYSICAL_CAMERA_SETTLE_MS",
        mode="before",
    )
    @classmethod
    def _parse_camera_runtime_int(cls, v: object, info: ValidationInfo) -> int:
        defaults = {
            "PHYSICAL_CAMERA_FLUSH_FRAMES": 15,
            "PHYSICAL_CAMERA_DRAIN_MS": 450,
            "PHYSICAL_CAMERA_SETTLE_MS": 1500,
        }
        default_val = defaults.get(info.field_name or "", 1500)
        if v is None:
            return default_val
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be an integer.")
        if isinstance(v, int):
            return v
        cleaned = str(v).strip().strip("\"'")
        if not cleaned:
            return default_val
        return int(cleaned)

    # UI hierarchy backend: "auto" = Accessibility Helper with UIAutomator2
    # fallback, "helper" = helper only, "uiautomator" = UIAutomator2 only.
    ARTEMIS_HIERARCHY_BACKEND: str = Field(default="auto")
    # Whether a task may install / upgrade the Accessibility Helper APK on a device
    # it holds. False = only attach to a helper installed by `artemis helper install`.
    ARTEMIS_HELPER_AUTO_INSTALL: bool = Field(default=True)

    # Execution Defaults
    PROJECT_NAME: str | None = None
    ARTEMIS_DEFAULT_PROFILE: str = Field(default=DEFAULT_PROFILE)
    ARTEMIS_DEFAULT_MODEL: str = Field(default=DEFAULT_MODEL)
    ARTEMIS_TASK_TIMEOUT: float | None = Field(
        default=600.0,
        validation_alias=AliasChoices(
            "ARTEMIS_TASK_TIMEOUT",
            "ARTEMIS_TIMEOUT",
            "TASK_TIMEOUT",
        ),
        description="Timeout in seconds for agent tasks. None or <= 0 for unlimited.",
    )

    @field_validator("ARTEMIS_TASK_TIMEOUT", mode="before")
    @classmethod
    def _parse_task_timeout(cls, v: object) -> float | None:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return None if v <= 0 else float(v)
        s = str(v).strip().lower()
        if s in ("0", "-1", "none", "null", "unlimited", "infinite", "disable", "disabled", "false"):
            return None
        try:
            val = float(s)
            return None if val <= 0 else val
        except ValueError:
            return 600.0

    ARTEMIS_IMAGE_MAX_DIM: int = Field(
        default=1280,
        validation_alias=AliasChoices(
            "ARTEMIS_IMAGE_MAX_DIM",
            "IMAGE_MAX_DIM",
            "ARTEMIS_SCREENSHOT_MAX_DIM",
        ),
        description="Maximum dimension in pixels for screenshots sent to LLM. 0 to disable.",
    )

    ARTEMIS_UI_OCCLUSION_WARNINGS: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "ARTEMIS_UI_OCCLUSION_WARNINGS",
            "UI_OCCLUSION_WARNINGS",
        ),
        description="Whether to append mutual occlusion warnings to UI elements in minimal list.",
    )

    ARTEMIS_SETTLE_MS: int = Field(
        default=150,
        validation_alias=AliasChoices(
            "ARTEMIS_SETTLE_MS",
            "SETTLE_MS",
        ),
        description="Settling delay in milliseconds before capturing screen in observe().",
    )

    ARTEMIS_STEP_SUMMARIZER: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "ARTEMIS_STEP_SUMMARIZER",
            "STEP_SUMMARIZER",
        ),
        description="Whether to run background step visual summarization in Flash runner.",
    )

    # Explorer Tool Settings (the tier itself is configured in artemis.jsonc or
    # via ARTEMIS_EXPLORER_VERSION; see artemis.config.agent.ExplorerConfig)
    EXPLORER_CACHING: bool | None = Field(
        default=None,
        description=(
            "Environment-level override for Explorer context caching; unset"
            " defers to the agent configuration and the tier default."
        ),
    )

    # LLM Reliability
    LLM_PAUSE_TIMEOUT_SECONDS: float = Field(
        default=900.0,
        description=(
            "How long a task waits in the paused state after exhausting LLM"
            " retries before failing with LLMExhaustedError. <= 0 waits"
            " forever (legacy interactive behavior)."
        ),
    )

    # Paths & Storage
    TRACES_PATH: Path = Field(default_factory=get_default_traces_path)
    DATA_ENGINE_DB_PATH: Path = Field(default_factory=get_data_engine_db_path)
    TEMP_PATH: Path = Field(default_factory=get_temp_dir)

    # Experimentation & Ablation Studies
    VISION_ONLY_MODE: bool = Field(
        default=False,
        description=(
            "If True, prompt omits XML/UI elements list for vision-only ablation"
            " studies while preserving DB telemetry and image data."
        ),
    )
    VISION_COORD_GRID: bool | None = Field(
        default=None,
        description=(
            "If True, overlays a semi-transparent 0-1000 coordinate grid "
            "(major lines every 100 units with high-contrast top/left axis labels and "
            "fainter minor lines every 50 units) onto LLM-bound screenshots without "
            "modifying raw trace images. If unset (None), automatically follows VISION_ONLY_MODE."
        ),
    )

    model_config = {"env_file": ".env", "extra": "ignore"}

    @model_validator(mode="after")
    def fallback_api_keys(self) -> "Settings":
        """Normalize Google / Gemini / GCP and OCR API keys and filter placeholders."""
        # Sanitize any placeholder values loaded from environment or .env
        for attr in (
            "OPENAI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "GCP_API_KEY",
            "ANTHROPIC_API_KEY",
            "XAI_API_KEY",
            "OPEN_ROUTER_API_KEY",
            "OCR_API_KEY",
            "VISION_API_KEY",
            "API_KEY",
        ):
            val = getattr(self, attr, None)
            if val and is_placeholder_key(val):
                setattr(self, attr, None)

        if not self.GOOGLE_API_KEY:
            if self.GEMINI_API_KEY:
                self.GOOGLE_API_KEY = self.GEMINI_API_KEY
            elif self.GCP_API_KEY:
                self.GOOGLE_API_KEY = self.GCP_API_KEY
        if self.GOOGLE_API_KEY and not self.GEMINI_API_KEY:
            self.GEMINI_API_KEY = self.GOOGLE_API_KEY

        if not self.OPENAI_BASE_URL:
            env_url = (
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("OPENAI_API_BASE_URL")
                or os.environ.get("OPENAI_API_BASE")
            )
            if env_url:
                self.OPENAI_BASE_URL = env_url
        if self.OPENAI_BASE_URL and "192.168.155.46:11434" in str(self.OPENAI_BASE_URL):
            import socket
            try:
                with socket.create_connection(("192.168.155.46", 11434), timeout=0.4):
                    pass
            except OSError:
                try:
                    with socket.create_connection(("127.0.0.1", 11434), timeout=0.4):
                        self.OPENAI_BASE_URL = str(self.OPENAI_BASE_URL).replace("192.168.155.46:11434", "127.0.0.1:11434")
                except OSError as exc:
                    logger.debug(f"Local Ollama fallback socket probe skipped: {exc}")

        # Fallback for OCR & Vision API keys
        if not self.OCR_API_KEY and self.VISION_API_KEY:
            self.OCR_API_KEY = self.VISION_API_KEY
        return self

    def get_api_key(self, provider: str) -> SecretStr | None:
        """Get API key for a specified provider.

        Args:
            provider: Provider name (e.g., 'google', 'gemini', 'openai', 'ocr', 'vision').

        Returns:
            SecretStr containing the API key or None if not configured.
        """
        from artemis.llm.google.provider import is_google_family_provider

        provider_lower = provider.lower()
        key: SecretStr | None = None
        if is_google_family_provider(provider_lower):
            key = self.GOOGLE_API_KEY or self.GEMINI_API_KEY or self.GCP_API_KEY
        elif provider_lower in ("ocr", "vision", "google_vision"):
            key = self.OCR_API_KEY or self.VISION_API_KEY
        elif provider_lower == "openai":
            key = self.OPENAI_API_KEY
        elif provider_lower in ("anthropic", "claude"):
            key = self.ANTHROPIC_API_KEY
        elif provider_lower == "openrouter":
            key = self.OPEN_ROUTER_API_KEY
        elif provider_lower in ("xai", "grok"):
            key = self.XAI_API_KEY

        if key and not is_placeholder_key(key):
            return key
        return None

    def set_api_key(self, provider: str, key: str, persist_to_env: bool = False) -> None:
        """Dynamically set an API key at runtime, optionally persisting to .env in the app dir.

        Args:
            provider: Target provider name.
            key: Secret API key string.
            persist_to_env: Whether to save the key to the app directory's .env file.
        """
        secret = SecretStr(key)
        from artemis.llm.google.provider import is_google_family_provider

        provider_lower = provider.lower()
        env_key_name = None

        if is_google_family_provider(provider_lower):
            self.GOOGLE_API_KEY = secret
            self.GEMINI_API_KEY = secret
            self.GCP_API_KEY = secret
            env_key_name = ENV_GEMINI_API_KEY
            os.environ[ENV_GOOGLE_API_KEY] = key
            os.environ[ENV_GEMINI_API_KEY] = key
            os.environ[ENV_GCP_API_KEY] = key
        elif provider_lower == "openai":
            self.OPENAI_API_KEY = secret
            env_key_name = ENV_OPENAI_API_KEY
            os.environ[ENV_OPENAI_API_KEY] = key
        elif provider_lower in ("anthropic", "claude"):
            self.ANTHROPIC_API_KEY = secret
            env_key_name = ENV_ANTHROPIC_API_KEY
            os.environ[ENV_ANTHROPIC_API_KEY] = key
        elif provider_lower == "openrouter":
            self.OPEN_ROUTER_API_KEY = secret
            env_key_name = ENV_OPEN_ROUTER_API_KEY
            os.environ[ENV_OPEN_ROUTER_API_KEY] = key
        elif provider_lower == "xai":
            self.XAI_API_KEY = secret
            env_key_name = ENV_XAI_API_KEY
            os.environ[ENV_XAI_API_KEY] = key
        elif provider_lower in ("ocr", "vision", "google_vision"):
            self.OCR_API_KEY = secret
            self.VISION_API_KEY = secret
            env_key_name = ENV_OCR_API_KEY
            os.environ[ENV_OCR_API_KEY] = key
            os.environ[ENV_VISION_API_KEY] = key

        if persist_to_env and env_key_name:
            target_env_files = [get_env_file()]
            seen_paths = set()
            for env_file in target_env_files:
                try:
                    env_file.parent.mkdir(parents=True, exist_ok=True)
                    resolved = env_file.resolve()
                    if resolved in seen_paths:
                        continue
                    seen_paths.add(resolved)

                    lines = []
                    if env_file.exists():
                        lines = env_file.read_text(encoding="utf-8").splitlines()

                    # Determine keys to update
                    keys_to_update = [env_key_name]
                    if is_google_family_provider(provider_lower):
                        keys_to_update = [ENV_GEMINI_API_KEY, ENV_GOOGLE_API_KEY, ENV_GCP_API_KEY]
                    elif provider_lower in ("ocr", "vision", "google_vision"):
                        keys_to_update = [ENV_OCR_API_KEY, ENV_VISION_API_KEY]

                    new_lines = []
                    updated_set = set()
                    for line in lines:
                        replaced = False
                        for k in keys_to_update:
                            if (
                                line.startswith(f"{k}=")
                                or line.startswith(f"#{k}=")
                                or line.startswith(f"# {k}=")
                            ):
                                new_lines.append(f"{k}={key}")
                                updated_set.add(k)
                                replaced = True
                                break
                        if not replaced:
                            new_lines.append(line)

                    # Ensure the primary key is present if not replaced
                    primary_key = keys_to_update[0]
                    if primary_key not in updated_set:
                        new_lines.append(f"{primary_key}={key}")

                    env_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                except Exception as e:
                    logger.warning(f"Could not persist {env_key_name} to {env_file}: {e}")


# Singleton instance
settings = Settings()

# Synchronize DATA_ENGINE_DB_PATH in environment for external sub-processes/tools
if settings.DATA_ENGINE_DB_PATH:
    os.environ[ENV_DATA_ENGINE_DB_PATH] = str(settings.DATA_ENGINE_DB_PATH)


def _parse_env_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    cleaned = value.strip().strip("\"'").lower()
    if not cleaned:
        return None
    if cleaned in ("true", "1", "yes", "on"):
        return True
    if cleaned in ("false", "0", "no", "off"):
        return False
    return None


def is_vision_only_mode() -> bool:
    """Check if VISION_ONLY_MODE is enabled (process env takes precedence over .env/settings)."""
    val = os.environ.get(ENV_VISION_ONLY_MODE)
    if val is not None:
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "VISION_ONLY_MODE", False))


def is_non_invasive_mode() -> bool:
    """Check if non-invasive execution mode is active (HTTP Touch API backend or VISION_ONLY_MODE)."""
    if is_vision_only_mode():
        return True
    raw_backend = os.environ.get("ARTEMIS_ACTUATOR_BACKEND")
    if raw_backend is None or not raw_backend.strip():
        raw_backend = getattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    backend = str(raw_backend).strip().strip("\"'").lower()
    return backend == "http"


def is_vision_coord_grid_enabled() -> bool:
    """Returns whether the 0-1000 coordinate grid overlay is active for LLM screenshots.

    Checks ``VISION_COORD_GRID`` in env, then ``settings.VISION_COORD_GRID``;
    when unset (``None``), automatically follows :func:`is_vision_only_mode`.
    """
    env_flag = _parse_env_bool(os.environ.get("VISION_COORD_GRID"))
    if env_flag is not None:
        return env_flag
    configured = getattr(settings, "VISION_COORD_GRID", None)
    if configured is not None:
        return bool(configured)
    return is_vision_only_mode()


def is_physical_camera_enabled() -> bool:
    """Returns whether USE_PHYSICAL_CAMERA is active via env or settings."""
    env_flag = _parse_env_bool(os.environ.get("USE_PHYSICAL_CAMERA"))
    if env_flag is not None:
        return env_flag
    return bool(getattr(settings, "USE_PHYSICAL_CAMERA", False))


def is_pure_visual_input_mode(*, default_non_invasive: bool = False) -> bool:
    """Returns whether RFNIT pure visual input mode is active.

    Checks ``RFNIT_PURE_VISUAL_INPUT`` / ``PURE_VISUAL_INPUT`` in env, then
    ``settings.RFNIT_PURE_VISUAL_INPUT``; when unset (``None``), follows
    ``default_non_invasive``, :func:`is_physical_camera_enabled`, or
    :func:`is_non_invasive_mode`.
    """
    for key in ("RFNIT_PURE_VISUAL_INPUT", "PURE_VISUAL_INPUT"):
        env_flag = _parse_env_bool(os.environ.get(key))
        if env_flag is not None:
            return env_flag
    configured = getattr(settings, "RFNIT_PURE_VISUAL_INPUT", None)
    if configured is not None:
        return bool(configured)
    return default_non_invasive or is_physical_camera_enabled() or is_non_invasive_mode()


def is_adb_launch_app_disabled(*, default_non_invasive: bool = False) -> bool:
    """Returns whether ADB ``manage_app`` launch/stop shortcuts are disabled.

    Checks ``DISABLE_ADB_LAUNCH_APP`` in env, then
    ``settings.DISABLE_ADB_LAUNCH_APP``; when unset (``None``), follows
    :func:`is_pure_visual_input_mode`.
    """
    env_flag = _parse_env_bool(os.environ.get("DISABLE_ADB_LAUNCH_APP"))
    if env_flag is not None:
        return env_flag
    configured = getattr(settings, "DISABLE_ADB_LAUNCH_APP", None)
    if configured is not None:
        return bool(configured)
    return is_pure_visual_input_mode(default_non_invasive=default_non_invasive)


def is_adb_key_events_disabled(*, default_non_invasive: bool = False) -> bool:
    """Returns whether ADB/hardware ``press_key`` events are disabled.

    Checks ``DISABLE_ADB_KEY_EVENTS`` in env, then
    ``settings.DISABLE_ADB_KEY_EVENTS``; when unset (``None``), follows
    :func:`is_pure_visual_input_mode`.
    """
    env_flag = _parse_env_bool(os.environ.get("DISABLE_ADB_KEY_EVENTS"))
    if env_flag is not None:
        return env_flag
    configured = getattr(settings, "DISABLE_ADB_KEY_EVENTS", None)
    if configured is not None:
        return bool(configured)
    return is_pure_visual_input_mode(default_non_invasive=default_non_invasive)


def get_physical_camera_settle_ms() -> int:
    """Returns the post-action settle delay (ms) for physical camera captures."""
    raw = os.environ.get("PHYSICAL_CAMERA_SETTLE_MS")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                return max(0, int(cleaned))
            except ValueError:
                pass
    return max(0, int(getattr(settings, "PHYSICAL_CAMERA_SETTLE_MS", 1500)))


def get_physical_camera_drain_ms() -> int:
    """Returns the post-settle continuous read() drain duration (ms) for physical cameras."""
    raw = os.environ.get("PHYSICAL_CAMERA_DRAIN_MS")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            try:
                return max(0, int(cleaned))
            except ValueError:
                pass
    return max(0, int(getattr(settings, "PHYSICAL_CAMERA_DRAIN_MS", 450)))

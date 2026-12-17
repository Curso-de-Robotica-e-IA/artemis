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

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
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

# Installed wheels load .env from the user directory, outside site-packages.
# Load highest-to-lowest priority with override=False so explicit process
# environment variables (e.g., VISION_ONLY_MODE=true in the shell) always win
# over .env defaults while workspace .env still overrides global .env.
_canonical_env = get_env_file()
load_dotenv(dotenv_path=_canonical_env, override=False, verbose=True)
_global_env = GLOBAL_APP_DIR / ".env"
if _global_env.exists() and _global_env.resolve() != _canonical_env.resolve():
    load_dotenv(dotenv_path=_global_env, override=False, verbose=True)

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
    ARTEMIS_DRIVER_BACKEND: str = Field(
        default="adb",
        description="Device driver backend: 'adb' for Android ADB, 'bench_camera' for static bench camera, or 'mock'.",
    )
    ARTEMIS_ACTUATOR_BACKEND: str = Field(
        default="adb",
        description=(
            "Device actuation backend: 'adb', 'http', 'bench_human' (human-in-the-loop bench), "
            "'bench_sim' (non-blocking overlay simulation), or 'bench_robot' (HTTP physical robot)."
        ),
    )
    ARTEMIS_BENCH_CAMERA_SOURCE: str = Field(
        default="0",
        description="Bench camera index (e.g. '0'), RTSP/HTTP URL, or media file path.",
    )
    ARTEMIS_BENCH_CALIBRATION_PATH: str = Field(
        default="config/bench_calibration.json",
        description="Path to the fixed homography calibration JSON for the 3D smartwatch rig.",
    )
    ARTEMIS_BENCH_PREVIEW: bool = Field(
        default=True,
        description="Whether to display the live OpenCV bench preview window with action overlays.",
    )
    ARTEMIS_BENCH_ROBOT_URL: str = Field(
        default="http://127.0.0.1:8002",
        description="Base URL for the future 1-finger physical robot HTTP controller.",
    )
    ARTEMIS_BENCH_SETTLE_MS: int = Field(
        default=250,
        description="Post-action settling delay in milliseconds before bench camera capture.",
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


def is_bench_vision_mode() -> bool:
    """Check if smartwatch bench camera vision mode (ADB-free) is active."""
    driver_backend = str(
        os.environ.get("ARTEMIS_DRIVER_BACKEND")
        or getattr(settings, "ARTEMIS_DRIVER_BACKEND", "adb")
    ).strip().lower()
    if driver_backend in ("bench_camera", "bench", "smartwatch_bench"):
        return True
    actuator_backend = str(
        os.environ.get("ARTEMIS_ACTUATOR_BACKEND")
        or getattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    ).strip().lower()
    return actuator_backend.startswith("bench")


def is_vision_only_mode() -> bool:
    """Check if VISION_ONLY_MODE is enabled (process env takes precedence over .env/settings)."""
    if is_bench_vision_mode():
        return True
    val = os.environ.get(ENV_VISION_ONLY_MODE)
    if val is not None:
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(getattr(settings, "VISION_ONLY_MODE", False))


def is_non_invasive_mode() -> bool:
    """Check if non-invasive execution mode is active (bench vision, HTTP Touch API, or VISION_ONLY_MODE)."""
    if is_bench_vision_mode() or is_vision_only_mode():
        return True
    backend = str(
        os.environ.get("ARTEMIS_ACTUATOR_BACKEND")
        or getattr(settings, "ARTEMIS_ACTUATOR_BACKEND", "adb")
    ).strip().lower()
    return backend == "http"

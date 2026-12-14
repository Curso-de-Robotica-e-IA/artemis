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

"""LLM provider, model hierarchy, fallback chaining, and configuration loaders."""

from pathlib import Path
from typing import Any


from artemis.config.constants import (
    LLM_CONFIG_FILENAME,
    AgentNode,
)
from artemis.config.paths import ROOT_DIR, get_config_path
from artemis.utils.cython_compat import CyFunctionDetector
from third_party.mobile_use.config import llm as base_llm_config
from third_party.mobile_use.config.llm import (
    LLM,
    AgentNodeWithFallback,
    LLMConfigBase,
    LLMConfigUtils,
    LLMUtilsNodeWithFallback,
    LLMWithFallback,
    validate_vertex_ai_credentials,
)
from third_party.mobile_use.utils.file import load_jsonc
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "LLM",
    "AgentNodeWithFallback",
    "LLMUtilsNodeWithFallback",
    "CyFunctionDetector",
    "LLMConfig",
    "LLMConfigUtils",
    "LLMWithFallback",
    "deep_merge_llm_config",
    "get_default_llm_config",
    "initialize_llm_config",
    "lightweight_judge_default",
    "load_llm_config_override",
    "parse_llm_config",
    "validate_vertex_ai_credentials",
]


def lightweight_judge_default() -> "LLMWithFallback":
    """Factory default for the lightweight judge nodes (pixel safety net and
    planner validation): a flash-lite model at temperature 0."""
    return LLMWithFallback(
        provider="google",
        model="gemini-3.5-flash-lite",
        temperature=0.0,
        fallback=LLM(
            provider="google",
            model="gemini-3.1-flash-lite",
            temperature=0.0,
        ),
    )


class LLMConfig(LLMConfigBase):
    """Comprehensive LLM configuration mapping every node to primary/fallback models."""

    default: LLMWithFallback | None = None
    summarizer: LLMWithFallback
    operator: LLMWithFallback
    operator_summarizer: LLMWithFallback
    log_reader_sub_agent: LLMWithFallback
    log_analyzer: LLMWithFallback
    diagnoser: LLMWithFallback
    checker: LLMWithFallback
    planner_avatar: LLMWithFallback
    history_analyzer_expert: LLMWithFallback
    diagnoser_expert: LLMWithFallback
    explorer: LLMWithFallback
    history_analyzer: LLMWithFallback | None = None
    validator_pixel_safety_net: LLMWithFallback | None = None
    planner_validation: LLMWithFallback | None = None
    output_analyzer: LLMWithFallback | None = None

    def validate_providers(self) -> None:
        """Validate credentials across all configured agent nodes."""
        super().validate_providers()
        if self.default:
            self.default.validate_provider("Default")
        self.summarizer.validate_provider("Summarizer")
        self.operator.validate_provider("Operator")
        self.operator_summarizer.validate_provider("OperatorSummarizer")
        self.log_reader_sub_agent.validate_provider("LogReaderSubAgent")
        self.log_analyzer.validate_provider("LogAnalyzer")
        self.diagnoser.validate_provider("Diagnoser")
        self.checker.validate_provider("Checker")
        self.planner_avatar.validate_provider("PlannerAvatar")
        self.history_analyzer_expert.validate_provider("HistoryAnalyzerExpert")
        self.diagnoser_expert.validate_provider("DiagnoserExpert")
        self.explorer.validate_provider("Explorer")
        if self.history_analyzer:
            self.history_analyzer.validate_provider("HistoryAnalyzer")
        if self.validator_pixel_safety_net:
            self.validator_pixel_safety_net.validate_provider("ValidatorPixelSafetyNet")
        if self.planner_validation:
            self.planner_validation.validate_provider("PlannerValidation")
        if self.output_analyzer:
            self.output_analyzer.validate_provider("OutputAnalyzer")

    def get_utils(self, item: str) -> LLMWithFallback:
        """Retrieve model configuration for a specific utility node with fallback to agent nodes."""
        if hasattr(self.utils, item):
            return getattr(self.utils, item)
        if hasattr(self, item):
            return getattr(self, item)
        return super().get_utils(item)

    def get_agent(self, item: AgentNode) -> LLMWithFallback:
        """Retrieve model configuration for a specific agent node with sensible defaults."""
        val = getattr(self, item)
        if val is None:
            if item == "history_analyzer":
                return self.operator
            elif item in ("validator_pixel_safety_net", "planner_validation"):
                # Both are cheap, high-frequency judges: the pixel safety net
                # runs before actions, the planner validator after every
                # milestone edit. When running on a non-Google default (or
                # operator when default is omitted in SDK usage), inherit that
                # provider/model at temperature 0 instead of demanding
                # GOOGLE_API_KEY.
                base_node = self.default or self.operator
                if base_node is not None and base_node.provider != "google":
                    updated_fallback = (
                        base_node.fallback.model_copy(update={"temperature": 0.0})
                        if base_node.fallback is not None
                        else base_node.fallback
                    )
                    return base_node.model_copy(
                        update={"temperature": 0.0, "fallback": updated_fallback}
                    )
                return lightweight_judge_default()
            elif item == "output_analyzer":
                return self.log_analyzer
        return val


def _merge_node_override(base_cfg: dict[str, Any], override: Any) -> dict[str, Any]:
    """Merge a node override onto the default LLM block.

    If ``model`` is absent or empty in ``override``, ``provider``, ``model``, and
    ``fallback`` fall back directly to ``default`` while keeping non-model node
    options intact.
    """
    node_cfg = dict(base_cfg)
    if isinstance(base_cfg.get("fallback"), dict):
        node_cfg["fallback"] = dict(base_cfg["fallback"])
    if not isinstance(override, dict):
        return node_cfg

    has_explicit_model = bool(override.get("model"))
    for k, v in override.items():
        if not has_explicit_model and k in ("provider", "model", "fallback"):
            continue
        if isinstance(v, dict) and isinstance(node_cfg.get(k), dict):
            node_cfg[k] = {**node_cfg[k], **v}
        else:
            node_cfg[k] = v
    return node_cfg


def _expand_default_into_nodes(config_dict: dict) -> dict:
    """Expand unified config format with 'default' and 'nodes' into full LLMConfig schema."""
    if "planner" in config_dict and "utils" in config_dict:
        return config_dict

    raw_default = config_dict.get("default")
    default_model_cfg = (
        dict(raw_default)
        if isinstance(raw_default, dict)
        else {
            "provider": "google",
            "model": "gemini-3.8-flash",
            "fallback": {
                "provider": "google",
                "model": "gemini-3.7-flash",
            },
        }
    )
    if "fallback" not in default_model_cfg or not isinstance(
        default_model_cfg.get("fallback"), dict
    ):
        default_model_cfg["fallback"] = {
            "provider": default_model_cfg.get("provider", "google"),
            "model": default_model_cfg.get("model", "gemini-3.8-flash"),
        }

    nodes_override = config_dict.get("nodes", {})

    all_agent_nodes = [
        "planner",
        "summarizer",
        "operator",
        "operator_summarizer",
        "log_reader_sub_agent",
        "log_analyzer",
        "diagnoser",
        "checker",
        "planner_avatar",
        "history_analyzer_expert",
        "diagnoser_expert",
        "explorer",
    ]

    optional_agent_nodes = (
        "history_analyzer",
        "validator_pixel_safety_net",
        "planner_validation",
        "output_analyzer",
    )

    all_utils_nodes = [
        "outputter",
        "hopper",
        "video_analyzer",
        "object_detector",
    ]

    result: dict[str, Any] = {"default": dict(default_model_cfg)}
    for node in all_agent_nodes:
        result[node] = _merge_node_override(default_model_cfg, nodes_override.get(node))

    for node in optional_agent_nodes:
        override = nodes_override.get(node)
        if not isinstance(override, dict) or not override:
            result[node] = None
            continue
        if node in ("validator_pixel_safety_net", "planner_validation"):
            use_judge_base = (
                default_model_cfg.get("provider") == "google"
                and not override.get("model")
                and not override.get("provider")
            )
            base_cfg = (
                lightweight_judge_default().model_dump() if use_judge_base else default_model_cfg
            )
            node_cfg = _merge_node_override(base_cfg, override)
            if "temperature" not in override:
                node_cfg["temperature"] = 0.0
            raw_fb_override = (
                override.get("fallback") if isinstance(override.get("fallback"), dict) else {}
            )
            if isinstance(node_cfg.get("fallback"), dict) and "temperature" not in raw_fb_override:
                node_cfg["fallback"]["temperature"] = 0.0
            result[node] = node_cfg
        else:
            result[node] = _merge_node_override(default_model_cfg, override)

    utils_dict: dict[str, Any] = {}
    for util in all_utils_nodes:
        utils_dict[util] = _merge_node_override(default_model_cfg, nodes_override.get(util))
    result["utils"] = utils_dict

    return result


def parse_llm_config() -> LLMConfig:
    """Parse and instantiate LLMConfig from artemis.jsonc or llm-config.json."""
    config_path = None
    for candidate in ("artemis.jsonc", "artemis.json", LLM_CONFIG_FILENAME):
        try:
            config_path = get_config_path(candidate)
            break
        except FileNotFoundError:
            continue

    if not config_path:
        config_path = get_config_path(LLM_CONFIG_FILENAME, ROOT_DIR / LLM_CONFIG_FILENAME)

    try:
        with open(config_path, encoding="utf-8") as f:
            config_dict = load_jsonc(f)
            expanded_dict = _expand_default_into_nodes(config_dict)
            return LLMConfig.model_validate(expanded_dict)
    except Exception as e:
        logger.error(f"Failed to load or parse llm config: {config_path}. Error: {e}")
        raise


def initialize_llm_config() -> LLMConfig:
    """Parse and validate credentials for LLMConfig."""
    return base_llm_config.initialize_llm_config(parse_llm_config)


def get_default_llm_config() -> LLMConfig:
    """Returns default LLMConfig parsed from standard configuration file."""
    return parse_llm_config()


def deep_merge_llm_config(base: LLMConfig, overrides: dict) -> LLMConfig:
    """Recursively merge dictionary overrides into an existing LLMConfig object."""
    base_dict = base.model_dump()

    def merge(d1: dict, d2: dict) -> None:
        for k, v in d2.items():
            if k in d1 and isinstance(d1[k], dict) and isinstance(v, dict):
                merge(d1[k], v)
            else:
                d1[k] = v

    merge(base_dict, overrides)
    return LLMConfig.model_validate(base_dict)


def load_llm_config_override(path: Path | str) -> LLMConfig:
    """Load custom LLM configuration JSON/JSONC overrides on top of default configuration."""
    resolved_path = Path(path)
    if not resolved_path.exists():
        try:
            resolved_path = get_config_path(str(path))
        except OSError:
            pass
    return base_llm_config.load_llm_config_override(
        resolved_path, get_default_llm_config, deep_merge_llm_config
    )

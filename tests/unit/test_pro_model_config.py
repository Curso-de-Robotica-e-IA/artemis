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

"""Unit tests for Pro Mode target inheritance and multi-provider routing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from artemis.agents.flash.summarizer import VisualStepSummarizer
from artemis.config.agent import (
    AgentGlobalConfig,
    MemoryChunkingConfig,
    StepSummarizerConfig,
    load_agent_config,
)
from artemis.config.llm import LLMConfig, _expand_default_into_nodes
from artemis.context import ArtemisContext
from artemis.memory.chunking import HistoryChunkManager, StepCapsuleLens


def test_agent_sub_configs_allow_missing_model_and_inherit_default(tmp_path: Path):
    """Omitting model/provider on step_summarizer or chunking cleanly inherits default."""
    cfg_path = tmp_path / "artemis.jsonc"
    cfg_path.write_text(
        """{
  "default": {
    "provider": "ollama",
    "model": "qwen3.8:27b",
    "fallback": {
      "provider": "ollama",
      "model": "qwen3.8:27b"
    }
  },
  "nodes": {
    "object_detector": {},
    "hopper": {}
  },
  "agent": {
    "flash": {
      "step_summarizer": {
        "enabled": true,
        "prune_history_xml": true
      }
    },
    "memory": {
      "chunking": {
        "max_steps": 12
      }
    }
  }
}
""",
        encoding="utf-8",
    )

    # Standalone models allow omitted model/provider without validation error.
    assert StepSummarizerConfig().model is None
    assert StepSummarizerConfig().provider is None
    assert MemoryChunkingConfig().model is None
    assert MemoryChunkingConfig().provider is None
    standalone_agent = AgentGlobalConfig.model_validate({})
    assert standalone_agent.flash.step_summarizer.model is None
    assert standalone_agent.memory.chunking.model is None

    # Loading with top-level 'default' inherits default provider/model.
    agent_cfg = load_agent_config(cfg_path)
    assert agent_cfg.flash.step_summarizer.provider == "ollama"
    assert agent_cfg.flash.step_summarizer.model == "qwen3.8:27b"
    assert agent_cfg.memory.chunking.provider == "ollama"
    assert agent_cfg.memory.chunking.model == "qwen3.8:27b"

    # Nodes object_detector and hopper fall back to default when empty.
    raw = {
        "default": {"provider": "ollama", "model": "qwen3.8:27b"},
        "nodes": {"object_detector": {}, "hopper": {}},
    }
    expanded = _expand_default_into_nodes(raw)
    llm_cfg = LLMConfig.model_validate(expanded)
    assert llm_cfg.utils.object_detector is not None
    assert llm_cfg.utils.object_detector.provider == "ollama"
    assert llm_cfg.utils.object_detector.model == "qwen3.8:27b"
    assert llm_cfg.utils.hopper.provider == "ollama"
    assert llm_cfg.utils.hopper.model == "qwen3.8:27b"
    assert llm_cfg.default is not None
    assert llm_cfg.default.fallback.model == "qwen3.8:27b"


def test_step_summarizer_passes_explicit_provider_and_inherits_default_when_none():
    """VisualStepSummarizer routes explicit provider/model or falls back to ctx default."""
    ctx = Mock(spec=ArtemisContext)
    ctx.data_engine = None
    ctx.llm_config = SimpleNamespace(
        default=SimpleNamespace(provider="openai", model="gpt-5.4"),
        summarizer=SimpleNamespace(provider="openai", model="gpt-5.4"),
    )

    with patch("artemis.agents.flash.summarizer.get_llm", return_value=Mock()) as mock_get_llm:
        summarizer_explicit = VisualStepSummarizer(
            ctx,
            model_name="claude-haiku",
            provider="anthropic",
        )
        assert summarizer_explicit._model_name == "claude-haiku"
        mock_get_llm.assert_called_once_with(
            ctx,
            name="summarizer",
            is_utils=False,
            temperature=0.0,
            model_name="claude-haiku",
            provider="anthropic",
        )

    with patch("artemis.agents.flash.summarizer.get_llm", return_value=Mock()) as mock_get_llm:
        summarizer_inherited = VisualStepSummarizer(ctx, model_name=None, provider=None)
        assert summarizer_inherited._model_name == "gpt-5.4"
        mock_get_llm.assert_called_once_with(
            ctx,
            name="summarizer",
            is_utils=False,
            temperature=0.0,
            model_name="gpt-5.4",
            provider="openai",
        )


def test_chunking_lens_routes_non_google_provider_and_inherits_default():
    """StepCapsuleLens supports explicit non-google providers and inherits default when omitted."""
    ctx = SimpleNamespace(
        llm_config=SimpleNamespace(
            default=SimpleNamespace(
                provider="ollama",
                model="qwen3.8:27b",
                fallback=SimpleNamespace(provider="openai", model="gpt-5.4"),
            ),
            summarizer=SimpleNamespace(
                provider="ollama",
                model="qwen3.8:27b",
                fallback=SimpleNamespace(provider="openai", model="gpt-5.4"),
            ),
        )
    )

    # 1. Explicit non-google provider uses build_chat_model
    lens_explicit = StepCapsuleLens(model_name="gpt-5.4", provider="openai", ctx=ctx)
    with patch("artemis.services.llm.build_chat_model", return_value=Mock()) as mock_build:
        llm = lens_explicit._get_llm()
        assert llm is not None
        mock_build.assert_called_once_with("openai", "gpt-5.4", temperature=0.0)

    # 2. Omitted chunking model inherits default (provider, model)
    mgr = HistoryChunkManager(
        ctx=ctx,
        chunking_config=SimpleNamespace(max_steps=12, min_steps=3, target_source_tokens=2000),
    )
    assert mgr._provider == "ollama"
    assert mgr._model_name == "qwen3.8:27b"
    assert mgr.capsule_service.lens._fallback_provider == "openai"
    assert mgr.capsule_service.lens._fallback_model_name == "gpt-5.4"


def test_optional_judge_node_expansion_and_sdk_inheritance():
    """Optional judge overrides propagate with temperature=0 and preserve flash-lite on Google."""
    # 1. Explicit non-Google overrides get temperature=0 default on primary and fallback.
    expanded_ollama = _expand_default_into_nodes(
        {
            "default": {
                "provider": "ollama",
                "model": "qwen4:35b-a3b",
                "temperature": 0.4,
                "fallback": {"provider": "ollama", "model": "qwen4:35b-a3b", "temperature": 0.5},
            },
            "nodes": {
                "planner_validation": {"model": "qwen3:4b"},
                "validator_pixel_safety_net": {"model": "qwen3:8b"},
            },
        }
    )
    cfg_ollama = LLMConfig.model_validate(expanded_ollama)
    pv = cfg_ollama.get_agent("planner_validation")
    psn = cfg_ollama.get_agent("validator_pixel_safety_net")
    assert pv.model == "qwen3:4b"
    assert pv.temperature == 0.0
    assert pv.fallback.temperature == 0.0
    assert psn.model == "qwen3:8b"
    assert psn.temperature == 0.0
    assert psn.fallback.temperature == 0.0

    # 2. Partial override without model/provider under Google keeps gemini-3.5-flash-lite.
    expanded_google = _expand_default_into_nodes(
        {
            "default": {
                "provider": "google",
                "model": "gemini-3.8-flash",
                "temperature": 0.3,
                "fallback": {"provider": "google", "model": "gemini-3.7-flash"},
            },
            "nodes": {
                "planner_validation": {"thinking_level": "low"},
                "validator_pixel_safety_net": {},
            },
        }
    )
    cfg_google = LLMConfig.model_validate(expanded_google)
    assert cfg_google.planner_validation is not None
    assert cfg_google.planner_validation.model == "gemini-3.5-flash-lite"
    assert cfg_google.planner_validation.temperature == 0.0
    assert cfg_google.planner_validation.thinking_level == "low"
    assert cfg_google.validator_pixel_safety_net is None
    assert cfg_google.get_agent("validator_pixel_safety_net").model == "gemini-3.5-flash-lite"

    # 3. Unconfigured judge nodes inherit non-Google default at temperature=0.
    cfg_no_override = LLMConfig.model_validate(
        _expand_default_into_nodes(
            {
                "default": {
                    "provider": "ollama",
                    "model": "qwen4:35b-a3b",
                    "temperature": 0.6,
                    "fallback": {"provider": "ollama", "model": "qwen4:8b", "temperature": 0.5},
                },
                "nodes": {},
            }
        )
    )
    assert cfg_no_override.planner_validation is None
    inherited_pv = cfg_no_override.get_agent("planner_validation")
    assert inherited_pv.provider == "ollama"
    assert inherited_pv.model == "qwen4:35b-a3b"
    assert inherited_pv.temperature == 0.0
    assert inherited_pv.fallback.temperature == 0.0

    # 4. SDK-style LLMConfig with default=None falls back to non-Google operator at temperature=0.
    sdk_dict = cfg_no_override.model_dump()
    sdk_dict["default"] = None
    sdk_dict["planner_validation"] = None
    sdk_dict["validator_pixel_safety_net"] = None
    cfg_sdk = LLMConfig.model_validate(sdk_dict)
    sdk_pv = cfg_sdk.get_agent("planner_validation")
    assert sdk_pv.provider == "ollama"
    assert sdk_pv.model == "qwen4:35b-a3b"
    assert sdk_pv.temperature == 0.0
    assert sdk_pv.fallback.temperature == 0.0


def test_execution_check_node_records_planner_validation_error_without_approving(
    monkeypatch, tmp_path: Path
):
    """status='error' from planner_validation logs warning and sets metadata without approving."""
    import asyncio
    from unittest.mock import MagicMock

    from artemis.graph.graph import execution_check_node
    from artemis.graph.state import State

    monkeypatch.setenv("ARTEMIS_STRICT_STATE", "1")
    state = State.initial("Check settings")
    state.latest_ui_hierarchy = []
    state.operator_raw_data = {
        "screenshot_b64": "",
        "xml_hierarchy": [],
        "ocr_results": None,
        "width": 1080,
        "height": 2400,
    }

    async def _err_task():
        return {"status": "error", "feedback": "Validation failed with error: missing key"}

    recorded_steps: list[dict] = []
    mock_engine = MagicMock()
    mock_engine.base_dir = tmp_path
    mock_engine.record_step.side_effect = lambda **kw: recorded_steps.append(kw) or "step-1"

    ctx = MagicMock()
    ctx.data_engine = mock_engine
    ctx.pending_checkpoints = []
    ctx.checkpoint_tasks = {}
    ctx.pending_validated_plan = "new-plan"
    ctx.last_validated_plan = "old-plan"
    ctx.transcript_ledger = None

    async def _run():
        ctx.planner_task = asyncio.create_task(_err_task())
        with patch("artemis.graph.graph.logger") as mock_logger:
            update = await execution_check_node(state, ctx)
        return update, mock_logger

    update, mock_logger = asyncio.run(_run())
    assert update["operator_feedback"] is None
    assert recorded_steps, f"record_step not called; errors={mock_logger.error.call_args_list}"
    assert recorded_steps[0]["extra_metadata"]["planner_validation_error"] is True
    assert "planner_flagged" not in recorded_steps[0]["extra_metadata"]
    info_msgs = [str(c.args[0]) for c in mock_logger.info.call_args_list if c.args]
    assert not any("approved" in msg.lower() for msg in info_msgs)
    warn_msgs = [str(c.args[0]) for c in mock_logger.warning.call_args_list if c.args]
    assert any("errored" in msg.lower() for msg in warn_msgs)

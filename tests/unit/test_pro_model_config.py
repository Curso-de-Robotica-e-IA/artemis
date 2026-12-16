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
from unittest.mock import AsyncMock, Mock, patch

from pydantic import SecretStr
import pytest

from artemis.agents.flash.summarizer import VisualStepSummarizer
from artemis.config import settings
from artemis.config.agent import (
    AgentGlobalConfig,
    MemoryChunkingConfig,
    StepSummarizerConfig,
    load_agent_config,
)
from artemis.config.llm import LLMConfig, _expand_default_into_nodes
from artemis.context import ArtemisContext
from artemis.memory.chunking import HistoryChunkManager, StepCapsuleLens
from artemis.sdk.agent import Agent
from artemis.sdk.builders import Builders
from third_party.mobile_use.sdk.types.task import AgentProfile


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


def test_expand_default_without_fallback_preserves_reasoning_options():
    """Omitting fallback in default propagates thinking_level and reasoning_effort cleanly."""
    expanded = _expand_default_into_nodes(
        {
            "default": {
                "provider": "openai",
                "model": "ornith-1.5:35b",
                "thinking_level": "low",
                "reasoning_effort": "low",
            }
        }
    )
    llm_cfg = LLMConfig.model_validate(expanded)
    assert llm_cfg.default is not None
    assert llm_cfg.default.thinking_level == "low"
    assert llm_cfg.default.reasoning_effort == "low"
    assert llm_cfg.default.fallback.provider == "openai"
    assert llm_cfg.default.fallback.model == "ornith-1.5:35b"
    assert llm_cfg.default.fallback.thinking_level == "low"
    assert llm_cfg.default.fallback.reasoning_effort == "low"
    assert llm_cfg.planner.reasoning_effort == "low"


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


@pytest.mark.asyncio
async def test_agent_prewarm_skips_google_for_non_google_provider(monkeypatch):
    """Gemini connection pre-warming must not fire when the active config uses Ollama/local models."""
    monkeypatch.delenv("ARTEMIS_FAKE_LLM", raising=False)
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("dummy-gemini-key"))

    llm_cfg = LLMConfig.model_validate(
        _expand_default_into_nodes(
            {"default": {"provider": "ollama", "model": "qwen3.8-max:27b"}}
        )
    )
    agent_cfg = (
        Builders.AgentConfig.with_default_profile(AgentProfile(name="default", llm_config=llm_cfg))
        .build(validate_profiles=False)
    )
    agent = Agent(config=agent_cfg)

    with (
        patch("artemis.sdk.agent.genai.Client") as mock_genai_client,
        patch("artemis.sdk.agent.ChatGoogleGenerativeAI") as mock_chat_google,
        patch("artemis.sdk.agent.publish_startup_progress") as mock_progress,
    ):
        await agent._prewarm_llm_connections()

    mock_genai_client.assert_not_called()
    mock_chat_google.assert_not_called()
    mock_progress.assert_called_once_with(
        "model_ready",
        "Model connection will initialize on first use",
        session_id=agent._session_id,
    )


@pytest.mark.asyncio
async def test_agent_prewarm_uses_configured_google_model_and_handles_gather_errors(monkeypatch):
    """Google pre-warming uses the configured Google model and reports gather exceptions cleanly."""
    monkeypatch.delenv("ARTEMIS_FAKE_LLM", raising=False)
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("dummy-gemini-key"))

    llm_cfg = LLMConfig.model_validate(
        _expand_default_into_nodes(
            {"default": {"provider": "google", "model": "google/gemini-3.5-flash"}}
        )
    )
    agent_cfg = (
        Builders.AgentConfig.with_default_profile(AgentProfile(name="default", llm_config=llm_cfg))
        .build(validate_profiles=False)
    )
    agent = Agent(config=agent_cfg)

    mock_client = Mock()
    mock_client.aio.models.count_tokens = AsyncMock(return_value=1)
    mock_chat = Mock()
    mock_chat.ainvoke = AsyncMock(return_value="ok")

    with (
        patch("artemis.sdk.agent.genai.Client", return_value=mock_client),
        patch("artemis.sdk.agent.ChatGoogleGenerativeAI", return_value=mock_chat) as mock_chat_cls,
        patch("artemis.sdk.agent.publish_startup_progress") as mock_progress,
        patch("artemis.sdk.agent.logger") as mock_logger,
    ):
        await agent._prewarm_llm_connections()

    mock_chat_cls.assert_called_once_with(
        model="gemini-3.5-flash", google_api_key="dummy-gemini-key"
    )
    mock_client.aio.models.count_tokens.assert_awaited_once_with(
        model="gemini-3.5-flash", contents="ping"
    )
    mock_chat.ainvoke.assert_awaited_once_with("ping")
    mock_logger.success.assert_called_once()
    mock_progress.assert_any_call(
        "model_ready", "Model connection is ready", session_id=agent._session_id
    )

    mock_client_err = Mock()
    mock_client_err.aio.models.count_tokens = AsyncMock(return_value=1)
    mock_chat_err = Mock()
    mock_chat_err.ainvoke = AsyncMock(side_effect=RuntimeError("429 RESOURCE_EXHAUSTED"))

    with (
        patch("artemis.sdk.agent.genai.Client", return_value=mock_client_err),
        patch("artemis.sdk.agent.ChatGoogleGenerativeAI", return_value=mock_chat_err),
        patch("artemis.sdk.agent.publish_startup_progress") as mock_progress_err,
        patch("artemis.sdk.agent.logger") as mock_logger_err,
    ):
        await agent._prewarm_llm_connections()

    mock_logger_err.success.assert_not_called()
    mock_logger_err.warning.assert_called_once()
    mock_progress_err.assert_any_call(
        "model_ready",
        "Model connection will initialize on first use",
        session_id=agent._session_id,
    )

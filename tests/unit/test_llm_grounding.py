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

"""Unit tests for ModelFactory instantiation and grounding tool wiring."""

from unittest.mock import Mock

from langchain_core.messages import HumanMessage
from pydantic import SecretStr
import pytest

from artemis.config.llm import LLMConfig, _expand_default_into_nodes
from artemis.config.settings import settings
from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
from artemis.llm.router import ModelEndpoint, ModelFactory, ModelProvider


def test_model_factory_anthropic_instantiation():
    """Verify Anthropic Claude model instantiation with thinking budget."""
    anth_ep = ModelEndpoint(
        provider=ModelProvider.ANTHROPIC,
        model_name="claude-3-7-sonnet-20250219",
        api_key="sk-ant-test-key",
        reasoning_effort="high",
    )
    model = ModelFactory.create_model(anth_ep)
    assert model.model == "claude-3-7-sonnet-20250219"
    assert getattr(model, "thinking", None) == {"type": "enabled", "budget_tokens": 32768}


def test_model_factory_openai_instantiation():
    """Verify OpenAI model instantiation with reasoning effort."""
    oai_ep = ModelEndpoint(
        provider=ModelProvider.OPENAI,
        model_name="o3-mini",
        api_key="sk-test-key",
        reasoning_effort="medium",
    )
    model = ModelFactory.create_model(oai_ep)
    assert model.model_name == "o3-mini"
    assert getattr(model, "reasoning_effort", None) == "medium"


@pytest.mark.parametrize("level", ["low", "minimal", "none"])
def test_model_factory_openai_maps_low_thinking_level_to_reasoning_effort(level: str):
    """Low/minimal/none thinking_level maps to reasoning_effort='low' for OpenAI/Ollama."""
    for provider in (ModelProvider.OPENAI, ModelProvider.OLLAMA):
        ep = ModelEndpoint(
            provider=provider,
            model_name="ornith-1.5:35b",
            api_key="local-key",
            api_base="http://127.0.0.1:11434/v1",
            thinking_level=level,
        )
        model = ModelFactory.create_model(ep)
        assert getattr(model, "reasoning_effort", None) == "low"
        payload = model._get_request_payload([HumanMessage(content="hi")])
        assert payload.get("reasoning_effort") == "low"

    medium_ep = ModelEndpoint(
        provider=ModelProvider.OPENAI,
        model_name="ornith-1.5:35b",
        api_key="local-key",
        thinking_level="medium",
    )
    assert getattr(ModelFactory.create_model(medium_ep), "reasoning_effort", None) is None

    override_ep = ModelEndpoint(
        provider=ModelProvider.OPENAI,
        model_name="ornith-1.5:35b",
        api_key="local-key",
        thinking_level="low",
        reasoning_effort="high",
    )
    assert getattr(ModelFactory.create_model(override_ep), "reasoning_effort", None) == "high"


def test_default_hard_timeout_env_override(monkeypatch):
    """Verify default 360s hard timeout and ARTEMIS_LLM_HARD_TIMEOUT override behavior."""
    from artemis.services.llm import _resolve_default_hard_timeout

    monkeypatch.delenv("ARTEMIS_LLM_HARD_TIMEOUT", raising=False)
    assert _resolve_default_hard_timeout() == 360.0

    monkeypatch.setenv("ARTEMIS_LLM_HARD_TIMEOUT", "480")
    assert _resolve_default_hard_timeout() == 480.0

    for invalid in ("abc", "0", "-10"):
        monkeypatch.setenv("ARTEMIS_LLM_HARD_TIMEOUT", invalid)
        assert _resolve_default_hard_timeout() == 360.0


def test_resolve_endpoint_maps_reasoning_and_local_timeout(monkeypatch):
    """Verify local OpenAI-compatible endpoints inherit 360s timeout and skip duplicate fallback."""
    from artemis.services.llm import (
        RobustChatModelWrapper,
        _resolve_endpoint,
        has_distinct_fallback,
    )

    monkeypatch.delenv("ARTEMIS_LLM_HARD_TIMEOUT", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local")
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", SecretStr("local"))

    llm_cfg = LLMConfig.model_validate(
        _expand_default_into_nodes(
            {
                "default": {
                    "provider": "openai",
                    "model": "ornith-1.5:35b",
                    "thinking_level": "low",
                }
            }
        )
    )
    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform="WINDOWS",
            mobile_platform=DevicePlatform.ANDROID,
            device_id="test-device",
            device_width=720,
            device_height=1600,
        ),
        llm_config=llm_cfg,
    )

    ep_main = _resolve_endpoint(ctx, "planner")
    ep_fb = _resolve_endpoint(ctx, "planner", use_fallback=True)
    assert ep_main.reasoning_effort == "low"
    assert ep_main.timeout_seconds == 360.0
    assert ep_fb.reasoning_effort == "low"
    assert ep_fb.timeout_seconds == 360.0

    main_wrapper = RobustChatModelWrapper(Mock(), endpoint=ep_main)
    fb_wrapper = RobustChatModelWrapper(Mock(), endpoint=ep_fb)
    assert has_distinct_fallback(main_wrapper, fb_wrapper) is False

    distinct_ep = ep_fb.model_copy(update={"model_name": "other-model"})
    assert (
        has_distinct_fallback(main_wrapper, RobustChatModelWrapper(Mock(), endpoint=distinct_ep))
        is True
    )


def test_robust_chat_model_wrapper_grounding_google():
    """Verify RobustChatModelWrapper auto-injects google_search and server-side tool config for Gemini."""
    from artemis.services.llm import RobustChatModelWrapper
    from langchain_core.tools import tool

    @tool
    def dummy_tool(query: str) -> str:
        """A test tool."""
        return query

    class MockGeminiModel:
        def __init__(self):
            self.bound_tools = []
            self.bound_kwargs = {}

        def bind_tools(self, tools, *args, **kwargs):
            self.bound_tools = tools
            self.bound_kwargs = kwargs
            return self

    # Case 1: enable_grounding=True automatically attaches google_search and tool_config
    ep_google = ModelEndpoint(
        provider=ModelProvider.GOOGLE,
        model_name="gemini-2.5-flash",
        enable_grounding=True,
    )
    wrapper = RobustChatModelWrapper(MockGeminiModel(), endpoint=ep_google)
    bound = wrapper.bind_tools([dummy_tool])

    assert any(isinstance(t, dict) and "google_search" in t for t in bound.base_model.bound_tools)
    assert bound.base_model.bound_kwargs.get("tool_config") == {
        "include_server_side_tool_invocations": True
    }

    # Case 2: Explicit google_search in tools automatically ensures tool_config
    ep_google_no_ground = ModelEndpoint(
        provider=ModelProvider.GOOGLE,
        model_name="gemini-2.5-flash",
        enable_grounding=False,
    )
    wrapper_explicit = RobustChatModelWrapper(MockGeminiModel(), endpoint=ep_google_no_ground)
    bound_explicit = wrapper_explicit.bind_tools([dummy_tool, {"google_search": {}}])

    assert any(
        isinstance(t, dict) and "google_search" in t for t in bound_explicit.base_model.bound_tools
    )
    assert bound_explicit.base_model.bound_kwargs.get("tool_config") == {
        "include_server_side_tool_invocations": True
    }


def test_robust_chat_model_wrapper_grounding_non_google():
    """Verify RobustChatModelWrapper ignores grounding and strips google_search for non-Google providers."""
    from artemis.services.llm import RobustChatModelWrapper
    from langchain_core.tools import tool

    @tool
    def dummy_tool(query: str) -> str:
        """A test tool."""
        return query

    class MockOpenAIModel:
        def __init__(self):
            self.bound_tools = []
            self.bound_kwargs = {}

        def bind_tools(self, tools, *args, **kwargs):
            self.bound_tools = tools
            self.bound_kwargs = kwargs
            return self

    ep_openai = ModelEndpoint(
        provider=ModelProvider.OPENAI,
        model_name="gpt-4o",
        enable_grounding=True,
    )
    wrapper = RobustChatModelWrapper(MockOpenAIModel(), endpoint=ep_openai)
    bound = wrapper.bind_tools([dummy_tool, {"google_search": {}}])

    # Should ignore grounding and strip {"google_search": {}}
    assert len(bound.base_model.bound_tools) == 1
    assert bound.base_model.bound_tools[0].name == "dummy_tool"
    assert "tool_config" not in bound.base_model.bound_kwargs


def test_chat_google_generative_ai_process_tool_config_patch():
    """Verify patched ChatGoogleGenerativeAI preserves include_server_side_tool_invocations even with tool_choice."""
    from artemis.llm.router import ModelFactory
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool

    @tool
    def dummy_tool(query: str) -> str:
        """A test tool."""
        return query

    # Trigger patching via Google model creation
    ep = ModelEndpoint(provider=ModelProvider.GOOGLE, model_name="gemini-2.5-flash", api_key="fake")
    model = ModelFactory.create_model(ep)
    assert isinstance(model, ChatGoogleGenerativeAI)

    formatted_tools = model._format_tools([dummy_tool, {"google_search": {}}], None)

    # 1. With tool_choice="auto"
    config_auto = model._process_tool_config("auto", None, formatted_tools)
    assert config_auto is not None
    assert config_auto.include_server_side_tool_invocations is True

    # 2. With tool_choice="any"
    config_any = model._process_tool_config("any", None, formatted_tools)
    assert config_any is not None
    assert config_any.include_server_side_tool_invocations is True

    # 3. With explicit tool_config
    config_explicit = model._process_tool_config(
        None, {"include_server_side_tool_invocations": True}, formatted_tools
    )
    assert config_explicit is not None
    assert config_explicit.include_server_side_tool_invocations is True

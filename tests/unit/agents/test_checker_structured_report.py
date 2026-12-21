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

"""The structured verdict request must never end on a model turn (Gemini
rejects such requests with 400 "Requests ending with a model turn are not
supported"), which is the natural state after the loop's tool-free reply."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from artemis.agents.checker.checker import CheckReport, CheckVerdict, _structured_report
from artemis.llm.reliability import LLMPermanentError, classify_failure
from artemis.llm.structured import ParseFailure, StructuredOutputError


def _llm(report: CheckReport):
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=report)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm, structured


@pytest.mark.asyncio
async def test_structured_report_appends_user_turn_after_model_reply():
    llm, structured = _llm(CheckReport(verdicts=[]))
    messages = [SystemMessage(content="s"), HumanMessage(content="h"), AIMessage(content="done")]

    await _structured_report(llm, messages)

    sent = structured.ainvoke.call_args.args[0]
    assert isinstance(sent[-1], HumanMessage)
    assert sent[-2] is messages[-1]
    assert len(messages) == 3  # caller's list untouched


@pytest.mark.asyncio
async def test_structured_report_keeps_user_ending_conversation_as_is():
    llm, structured = _llm(CheckReport(verdicts=[]))
    messages = [SystemMessage(content="s"), HumanMessage(content="final iteration")]

    await _structured_report(llm, messages)

    assert structured.ainvoke.call_args.args[0] is messages


@pytest.mark.asyncio
async def test_structured_report_falls_back_to_json_extraction_on_parse_error():
    cause = ValueError("expected value at line 1 column 1")
    err = LLMPermanentError(str(cause), failure=classify_failure(cause), cause=cause)
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=err)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured

    expected = CheckReport(
        verdicts=[CheckVerdict(item_text="x", kind="verify", status="passed", evidence="ok")]
    )
    messages = [SystemMessage(content="s"), HumanMessage(content="h"), AIMessage(content="draft")]

    with patch(
        "artemis.agents.checker.checker.acomplete_structured",
        new=AsyncMock(return_value=expected),
    ) as fallback_mock:
        result = await _structured_report(llm, messages)

    assert result == expected
    fallback_mock.assert_awaited_once()
    call_args = fallback_mock.await_args
    assert call_args.kwargs["schema"] is CheckReport
    sent = call_args.args[1]
    assert isinstance(sent[-1], HumanMessage)
    assert sent[-2] is messages[-1]
    assert "item_text" in str(sent[-1].content)
    assert "status" in str(sent[-1].content)


@pytest.mark.asyncio
async def test_structured_report_returns_empty_report_when_json_fallback_fails():
    cause = ValueError("expected value at line 1 column 1")
    err = LLMPermanentError(str(cause), failure=classify_failure(cause), cause=cause)
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=err)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured

    parse_err = StructuredOutputError(ParseFailure(raw="still bad", error="no JSON"))
    messages = [SystemMessage(content="s"), HumanMessage(content="final iteration")]

    with patch(
        "artemis.agents.checker.checker.acomplete_structured",
        new=AsyncMock(side_effect=parse_err),
    ):
        result = await _structured_report(llm, messages)

    assert result == CheckReport(verdicts=[])


@pytest.mark.asyncio
async def test_structured_report_propagates_non_parse_permanent_error():
    cause = RuntimeError("401 unauthorized: invalid api key")
    err = LLMPermanentError(str(cause), failure=classify_failure(cause), cause=cause)
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=err)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured

    with (
        patch(
            "artemis.agents.checker.checker.acomplete_structured",
            new=AsyncMock(),
        ) as fallback_mock,
        pytest.raises(LLMPermanentError),
    ):
        await _structured_report(llm, [SystemMessage(content="s"), HumanMessage(content="h")])

    fallback_mock.assert_not_awaited()

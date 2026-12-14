"""Helper-tool failures are structural (``ToolFailure`` / ``ToolMessage.status``),
never inferred from the words of the text."""

from unittest.mock import Mock

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
import pytest

from artemis.core.tool_failure import ToolFailure, is_tool_failure
from artemis.data_engine import engine as engine_mod
from artemis.tools.tool_wrapper import invoke_tool_with_injection
from artemis.utils.notes import format_list_notes_failure, format_read_note_failure


def test_tool_failure_is_a_plain_string_to_every_text_consumer():
    failure = ToolFailure("Failed to save note plan.md: disk full")
    assert isinstance(failure, str)
    assert failure == "Failed to save note plan.md: disk full"
    assert f"{failure}" == "Failed to save note plan.md: disk full"
    assert failure.startswith("Failed")


def test_is_tool_failure_reads_the_structure_not_the_words():
    assert is_tool_failure(ToolFailure("Error: note not found"))
    assert is_tool_failure(ToolFailure("plain wording still counts"))
    # Free-form text may legitimately start with "Error" or "Failed".
    assert not is_tool_failure("Error 404 was typed into the search box")
    assert not is_tool_failure("Failed login dialog is visible")
    assert not is_tool_failure("Successfully saved note")
    assert not is_tool_failure(None)


def test_is_tool_failure_honours_the_tool_message_status():
    assert is_tool_failure(ToolMessage(tool_call_id="t", content="anything", status="error"))
    assert not is_tool_failure(
        ToolMessage(tool_call_id="t", content="Error-looking text", status="success")
    )


def test_is_tool_failure_finds_a_failure_text_block():
    assert is_tool_failure([{"type": "text", "text": ToolFailure("boom")}])
    assert is_tool_failure([ToolFailure("boom"), {"type": "image_url", "image_url": {}}])
    assert not is_tool_failure([{"type": "text", "text": "Error: fine"}])


def test_note_failure_formatters_report_structurally():
    assert is_tool_failure(format_read_note_failure("plan", "file not found"))
    assert is_tool_failure(format_read_note_failure("plan", "permission denied"))
    assert is_tool_failure(format_list_notes_failure("boom"))


def test_tool_message_content_coerces_a_tool_failure_to_plain_str():
    """Pydantic drops the ``str`` subclass: the failure must be read from the raw
    tool return *before* the message is built, and carried as ``status``."""
    raw = ToolFailure("boom")
    assert is_tool_failure(raw)

    msg = ToolMessage(tool_call_id="t", content=raw)
    assert type(msg.content) is str
    assert is_tool_failure(msg.content) is False
    assert is_tool_failure(msg) is False  # default status is "success"

    explicit = ToolMessage(
        tool_call_id="t", content=raw, status="error" if is_tool_failure(raw) else "success"
    )
    assert is_tool_failure(explicit)


# --- invoke_tool_with_injection: the trace span follows the structure ---------------


def _text_tool(name: str, result):
    async def _run(query: str) -> str:
        return result

    return StructuredTool.from_function(coroutine=_run, name=name, description=name)


def _stub_engine(monkeypatch):
    engine = Mock()
    engine.current_step_id = "step-1"
    monkeypatch.setattr(engine_mod, "_CURRENT_DATA_ENGINE", engine, raising=False)
    return engine


def _final_trace_call(engine):
    calls = [c for c in engine.record_trace.call_args_list if c.kwargs.get("status") != "running"]
    assert len(calls) == 1
    return calls[0].kwargs


@pytest.mark.asyncio
async def test_invoke_tool_with_injection_traces_a_tool_failure_as_failed(monkeypatch):
    engine = _stub_engine(monkeypatch)
    tool = _text_tool("read_note", ToolFailure("Failed to read note plan.md: not found"))

    result = await invoke_tool_with_injection(tool, {"query": "plan.md"}, "tc-1")

    assert is_tool_failure(result)
    span = _final_trace_call(engine)
    assert span["status"] == "failed"
    assert span["name"] == "read_note"
    assert span["payload"]["error"] == "Failed to read note plan.md: not found"
    assert "result" not in span["payload"]


@pytest.mark.asyncio
async def test_invoke_tool_with_injection_traces_plain_error_text_as_success(monkeypatch):
    engine = _stub_engine(monkeypatch)
    tool = _text_tool("search_history", "Error: 3 matches for the typed search term")

    result = await invoke_tool_with_injection(tool, {"query": "Error:"}, "tc-2")

    assert not is_tool_failure(result)
    span = _final_trace_call(engine)
    assert span["status"] == "success"
    assert span["payload"]["result"] == "Error: 3 matches for the typed search term"
    assert "error" not in span["payload"]


@pytest.mark.asyncio
async def test_invoke_tool_with_injection_record_trace_false_preserves_current_trace_id(
    monkeypatch,
):
    """record_trace=False leaves CURRENT_TRACE_ID pointing at the enclosing TraceSpan."""
    from artemis.data_engine.context_vars import CURRENT_TRACE_ID
    from artemis.data_engine.trace import TraceSpan

    engine = _stub_engine(monkeypatch)
    seen_ids: list = []

    async def _run(query: str) -> str:
        seen_ids.append(CURRENT_TRACE_ID.get())
        return f"ok:{query}"

    tool = StructuredTool.from_function(coroutine=_run, name="probe_tool", description="probe")
    span = TraceSpan(name="probe_tool", trace_type="tool")
    with span:
        await invoke_tool_with_injection(tool, {"query": "x"}, "tc-3", record_trace=False)

    assert seen_ids == [span.trace_id]
    engine.record_trace.assert_not_called()


@pytest.mark.asyncio
async def test_planner_node_records_single_tool_span_and_marks_tool_failure(monkeypatch, tmp_path):
    """PlannerNode records 1 tool span with args on running and marks ToolFailure as failed."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from langchain_core.messages import AIMessage

    from artemis.agents.planner.planner import PlannerNode
    from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
    from artemis.data_engine.engine import DataEngine
    from artemis.graph.state import State

    recorded: list[dict] = []
    engine = Mock(spec=DataEngine)
    engine.current_step_id = "step-0"
    engine.current_session_id = None
    engine.base_dir = tmp_path
    engine.record_trace.side_effect = lambda **kw: recorded.append(kw)
    monkeypatch.setattr(engine_mod, "_CURRENT_DATA_ENGINE", engine, raising=False)

    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform="LINUX",
            mobile_platform=DevicePlatform.ANDROID,
            device_id="dummy",
            device_width=1080,
            device_height=2400,
        ),
        data_engine=engine,
    )

    async def _save_note(key: str, content: str) -> str:
        return ToolFailure("Invalid plan format: missing checkbox")

    save_tool = StructuredTool.from_function(
        coroutine=_save_note, name="save_note", description="save note"
    )
    node = PlannerNode(ctx=ctx, tools=[save_tool])

    img_path = tmp_path / "screen.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xd9")
    state = State.initial("Check Wi-Fi")
    state.latest_screenshot = str(img_path)

    first_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call-1",
                "name": "save_note",
                "args": {"key": "task_plan", "content": "bad plan"},
            }
        ],
    )
    stop_msg = AIMessage(content="done", tool_calls=[])
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm

    with (
        patch("artemis.agents.planner.planner.get_llm", return_value=mock_llm),
        patch("artemis.agents.planner.planner.encode_image_for_llm", return_value="abc"),
        patch(
            "artemis.agents.planner.planner.acomplete",
            new=AsyncMock(side_effect=[first_msg, stop_msg, stop_msg, stop_msg]),
        ),
    ):
        await node(state)

    tool_traces = [t for t in recorded if t.get("type") == "tool" and t.get("name") == "save_note"]
    assert {t["trace_id"] for t in tool_traces} and len({t["trace_id"] for t in tool_traces}) == 1
    running = [t for t in tool_traces if t["status"] == "running"][0]
    assert running["payload"]["args"]["key"] == "task_plan"
    final = [t for t in tool_traces if t["status"] != "running"][0]
    assert final["status"] == "failed"
    assert "Invalid plan format" in final["payload"]["error"]
    planner_trace = [
        t for t in recorded if t.get("type") == "agent" and t.get("name") == "planner"
    ][0]
    assert running["parent_trace_id"] == planner_trace["trace_id"]


@pytest.mark.asyncio
async def test_operator_node_records_single_tool_span_with_running_args(monkeypatch, tmp_path):
    """OperatorNode records exactly 1 tool trace with args on running and parent == operator."""
    from unittest.mock import AsyncMock, MagicMock, patch

    import base64

    from langchain_core.messages import AIMessage

    from artemis.agents.operator.operator import OperatorNode
    from artemis.context import ArtemisContext, DeviceContext, DevicePlatform
    from artemis.data_engine.engine import DataEngine
    from artemis.graph.state import State

    recorded: list[dict] = []
    engine = Mock(spec=DataEngine)
    engine.current_step_id = "step-1"
    engine.current_session_id = None
    engine.base_dir = tmp_path
    engine.get_agent_friendly_steps.return_value = []
    engine.record_trace.side_effect = lambda **kw: recorded.append(kw)
    monkeypatch.setattr(engine_mod, "_CURRENT_DATA_ENGINE", engine, raising=False)

    ctx = ArtemisContext(
        device=DeviceContext(
            host_platform="LINUX",
            mobile_platform=DevicePlatform.ANDROID,
            device_id="dummy",
            device_width=1080,
            device_height=2400,
        ),
        data_engine=engine,
    )

    async def _update_note(key: str, target_str: str, replacement_str: str) -> str:
        return "Updated note."

    update_tool = StructuredTool.from_function(
        coroutine=_update_note, name="update_note", description="update note"
    )
    node = OperatorNode(
        ctx=ctx,
        tools=[update_tool],
        transcript_config=MagicMock(enabled=False),
    )

    state = State.initial("Check Wi-Fi")
    state.latest_ui_hierarchy = []
    state.operator_raw_data = {
        "screenshot_b64": base64.b64encode(b"\xff\xd8\xff\xd9").decode(),
        "xml_hierarchy": [],
        "ocr_results": None,
        "width": 1080,
        "height": 2400,
    }

    first_msg = AIMessage(
        content="Updating plan",
        tool_calls=[
            {
                "id": "op-call-1",
                "name": "update_note",
                "args": {
                    "key": "task_plan",
                    "target_str": "- [ ] A",
                    "replacement_str": "- [/] A",
                },
            }
        ],
    )
    stop_msg = AIMessage(content="Waiting", tool_calls=[])
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm

    with (
        patch("artemis.agents.operator.operator.get_llm", return_value=mock_llm),
        patch(
            "artemis.agents.operator.operator.acomplete",
            new=AsyncMock(side_effect=[first_msg, stop_msg]),
        ),
    ):
        await node(state)

    tool_traces = [
        t for t in recorded if t.get("type") == "tool" and t.get("name") == "update_note"
    ]
    assert len({t["trace_id"] for t in tool_traces}) == 1
    running = [t for t in tool_traces if t["status"] == "running"][0]
    assert running["payload"]["args"]["key"] == "task_plan"
    op_trace = [t for t in recorded if t.get("type") == "agent" and t.get("name") == "operator"][0]
    assert running["parent_trace_id"] == op_trace["trace_id"]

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

import json
import sqlite3
from unittest.mock import MagicMock
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from artemis.agents.flash.runner import FlashRunner
from artemis.config import VISION_ONLY_NOTICE
from artemis.context import ArtemisContext
from artemis.data_engine.context_vars import CURRENT_TRACE_ID
from artemis.data_engine.engine import DataEngine
from artemis.data_engine.models import ImageRecord, SessionMetadata, StepRecord, TraceRecord
from artemis.data_engine.storage import StorageManager
from artemis.data_engine.trace import DataEngineCallbackHandler


def _flush(engine: DataEngine) -> None:
    for thread in list(engine._pending_threads):
        thread.join()


def test_flash_runner_audit_vision_only_vs_ui_elements(tmp_path):
    storage = StorageManager(tmp_path / "audit.db", tmp_path / "traces")

    # 1. Flash session with modern message payloads (Turn 1: UI Elements, Turn 2: Vision Only)
    s_flash_modern = uuid.uuid4()
    storage.create_session(
        SessionMetadata(
            session_id=s_flash_modern,
            initial_goal="Calculate 10 x 30",
            start_time=100.0,
        )
    )
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=s_flash_modern,
            type="agent",
            name="FlashRunner",
            timestamp=100.1,
            payload={"goal": "Calculate 10 x 30"},
        )
    )
    # Turn 1: system prompt mentions Visible UI Elements AND human prompt includes UI list
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=s_flash_modern,
            type="llm_call",
            name="FlashRunner",
            timestamp=101.0,
            payload={
                "messages": [
                    {
                        "type": "system",
                        "content": "Prefer the element index from --- Visible UI Elements ---.",
                    },
                    {
                        "type": "human",
                        "content": [
                            {"type": "text", "text": "# CURRENT OBSERVATION [T+00:01]"},
                            {"type": "image_url", "image_url": {"url": "<image_omitted>"}},
                            {
                                "type": "text",
                                "text": "--- Visible UI Elements ---\n[12] Button: 'Calculator'",
                            },
                        ],
                    },
                ],
                "tool_calls": [
                    {
                        "name": "click",
                        "args": {"target": 12, "target_description": "Calculator icon"},
                    }
                ],
            },
        )
    )
    # Turn 2: system prompt mentions Visible UI Elements, BUT human prompt is pure visual
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=s_flash_modern,
            type="llm_call",
            name="FlashRunner",
            timestamp=102.0,
            payload={
                "messages": [
                    {
                        "type": "system",
                        "content": "Prefer the element index from --- Visible UI Elements ---.",
                    },
                    {
                        "type": "human",
                        "content": [
                            {"type": "text", "text": "# CURRENT OBSERVATION [T+00:02]"},
                            {"type": "image_url", "image_url": {"url": "<image_omitted>"}},
                            {"type": "text", "text": VISION_ONLY_NOTICE},
                        ],
                    },
                ],
                "tool_calls": [
                    {
                        "name": "click",
                        "args": {"target": [350, 720], "target_description": "digit 1"},
                    }
                ],
            },
        )
    )

    # 2. Historical Flash session without payload.messages (falls back to images.ui_tree + steps)
    s_flash_hist = uuid.uuid4()
    step_ui_id = uuid.uuid4()
    step_vo_id = uuid.uuid4()
    storage.create_session(
        SessionMetadata(
            session_id=s_flash_hist,
            initial_goal="Legacy flash run",
            start_time=200.0,
        )
    )
    storage.create_image(
        ImageRecord(
            image_name="img_with_tree",
            timestamp=200.5,
            ui_tree=[{"index": "0", "text": "AC"}],
        )
    )
    storage.create_image(
        ImageRecord(
            image_name="img_without_tree",
            timestamp=201.5,
            ui_tree="",
        )
    )
    storage.create_step(
        StepRecord(
            step_id=step_ui_id,
            session_id=s_flash_hist,
            step_number=1,
            timestamp=200.6,
            pre_image_name="img_with_tree",
            action_taken={"action": "click", "args": {"target": 0}},
        )
    )
    storage.create_step(
        StepRecord(
            step_id=step_vo_id,
            session_id=s_flash_hist,
            step_number=2,
            timestamp=201.6,
            pre_image_name="img_without_tree",
            action_taken={"action": "click", "args": {"target": [500, 600]}},
        )
    )
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=s_flash_hist,
            step_id=step_ui_id,
            type="llm_call",
            name="FlashRunner",
            timestamp=200.7,
            payload={"response": "Tapping AC by index."},
        )
    )
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=s_flash_hist,
            step_id=step_vo_id,
            type="llm_call",
            name="FlashRunner",
            timestamp=201.7,
            payload={"response": "Tapping center visually."},
        )
    )

    modern_rows = storage.get_task_execution_audit(s_flash_modern)
    assert len(modern_rows) == 2
    assert modern_rows[0]["architecture"] == "flash"
    assert modern_rows[0]["agent_name"] == "FlashRunner"
    assert modern_rows[0]["task_prompt"] == "Calculate 10 x 30"
    assert modern_rows[0]["turn_number"] == 1
    assert modern_rows[0]["ui_tree_sent"] == 1
    assert modern_rows[0]["ui_mode"] == "ui_elements"
    assert "--- Visible UI Elements ---" in modern_rows[0]["ui_context_preview"]
    assert "[12] Button: 'Calculator'" in modern_rows[0]["ui_context_preview"]
    assert 'click({"target":12,"target_description":"Calculator icon"})' == (
        modern_rows[0]["action_command"]
    )

    assert modern_rows[1]["architecture"] == "flash"
    assert modern_rows[1]["agent_name"] == "FlashRunner"
    assert modern_rows[1]["turn_number"] == 2
    assert modern_rows[1]["ui_tree_sent"] == 0
    assert modern_rows[1]["ui_mode"] == "vision_only"
    assert modern_rows[1]["ui_context_preview"] == "NONE (Pure Visual)"
    assert '[350,720]' in modern_rows[1]["action_command"]

    hist_rows = storage.get_task_execution_audit(s_flash_hist)
    assert len(hist_rows) == 2
    assert hist_rows[0]["ui_tree_sent"] == 1
    assert hist_rows[0]["ui_mode"] == "ui_elements"
    assert "AC" in hist_rows[0]["ui_context_preview"]
    assert hist_rows[0]["action_command"] == 'click({"target":0})'

    assert hist_rows[1]["ui_tree_sent"] == 0
    assert hist_rows[1]["ui_mode"] == "vision_only"
    assert hist_rows[1]["ui_context_preview"] == "NONE (Pure Visual)"
    assert hist_rows[1]["action_command"] == 'click({"target":[500,600]})'


def test_flash_runner_record_llm_trace_scrubs_images_and_records_tools(tmp_path, monkeypatch):
    ctx = MagicMock(spec=ArtemisContext)
    ctx.execution_setup = MagicMock()
    ctx.execution_setup.traces_path = str(tmp_path / "traces")
    ctx.device = None

    monkeypatch.setattr(DataEngine, "_ipc_port_candidates", staticmethod(lambda: []))
    engine = DataEngine(ctx)
    session_id = engine.start_session("FlashRunner trace fidelity test")
    ctx.data_engine = engine
    engine.current_step_id = uuid.uuid4()

    runner = FlashRunner.__new__(FlashRunner)
    runner.ctx = ctx
    runner._llm = None

    parent_agent_id = engine.record_trace(
        type="agent",
        name="FlashRunner",
        payload={"goal": "FlashRunner trace fidelity test"},
    )
    tail = HumanMessage(
        content=[
            {"type": "text", "text": "# CURRENT OBSERVATION [T+00:05]"},
            {"type": "text", "text": "--- Current Screenshot ---"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/VERY_LONG_FAKE_BASE64"},
            },
            {"type": "text", "text": VISION_ONLY_NOTICE},
        ]
    )
    tool_calls = [
        {"name": "click", "args": {"target": [250, 500], "target_description": "digit 7"}}
    ]

    token = CURRENT_TRACE_ID.set(str(parent_agent_id))
    try:
        runner._record_llm_trace(
            {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            "Tapping digit 7.",
            tail_message=tail,
            tool_calls=tool_calls,
        )
    finally:
        CURRENT_TRACE_ID.reset(token)

    _flush(engine)

    with engine.storage._get_connection() as conn:
        trace_row = conn.execute(
            "SELECT parent_trace_id, payload FROM traces WHERE type = 'llm_call' AND name = 'FlashRunner'"
        ).fetchone()
    assert trace_row is not None
    assert trace_row["parent_trace_id"] == str(parent_agent_id)

    payload = json.loads(trace_row["payload"])
    assert "VERY_LONG_FAKE_BASE64" not in trace_row["payload"]
    assert payload["messages"][0]["content"][2]["image_url"]["url"] == "<image_omitted>"
    assert payload["tool_calls"] == tool_calls

    audit_rows = engine.storage.get_task_execution_audit(session_id)
    assert len(audit_rows) == 1
    assert audit_rows[0]["architecture"] == "flash"
    assert audit_rows[0]["agent_name"] == "FlashRunner"
    assert audit_rows[0]["ui_tree_sent"] == 0
    assert audit_rows[0]["ui_mode"] == "vision_only"
    assert audit_rows[0]["ui_context_preview"] == "NONE (Pure Visual)"
    assert audit_rows[0]["action_command"] == (
        'click({"target":[250,500],"target_description":"digit 7"})'
    )


def test_multi_agent_audit_planner_operator_checker_and_noise_filtering(tmp_path):
    storage = StorageManager(tmp_path / "multi.db", tmp_path / "traces")
    session_id = uuid.uuid4()
    storage.create_session(
        SessionMetadata(
            session_id=session_id,
            initial_goal="Open YouTube and verify feed",
            start_time=500.0,
        )
    )

    planner_agent_id = uuid.uuid4()
    operator_agent_1 = uuid.uuid4()
    operator_agent_2 = uuid.uuid4()
    checker_agent_ui = uuid.uuid4()
    checker_agent_vo = uuid.uuid4()
    safety_tool_id = uuid.uuid4()
    op_step_1 = uuid.uuid4()
    op_step_2 = uuid.uuid4()
    op_step_3 = uuid.uuid4()

    for step_num, step_id, ts, action_taken in (
        (
            1,
            op_step_1,
            510.0,
            [
                {
                    "action": "tap",
                    "normalized_coordinates": [725, 795],
                    "target_description": "YouTube icon",
                }
            ],
        ),
        (
            2,
            op_step_2,
            520.0,
            [{"action": "tap", "normalized_coordinates": [500, 500], "target_description": "OK"}],
        ),
        (
            3,
            op_step_3,
            530.0,
            [{"action": "wait_for_delay", "time_in_ms": 2000}],
        ),
    ):
        storage.create_step(
            StepRecord(
                step_id=step_id,
                session_id=session_id,
                step_number=step_num,
                timestamp=ts,
                action_taken=action_taken,
            )
        )

    for aid, name, step_id, ts in (
        (planner_agent_id, "planner", None, 501.0),
        (operator_agent_1, "operator", op_step_1, 510.1),
        (operator_agent_2, "operator", op_step_2, 520.1),
        (checker_agent_ui, "checker", None, 540.0),
        (checker_agent_vo, "checker", None, 550.0),
    ):
        storage.create_trace(
            TraceRecord(
                trace_id=aid,
                session_id=session_id,
                step_id=step_id,
                type="agent",
                name=name,
                timestamp=ts,
            )
        )

    # Planner turn
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            parent_trace_id=planner_agent_id,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=501.2,
            payload={
                "messages": [
                    {"type": "system", "content": "You are the Planner."},
                    {"type": "human", "content": [{"type": "text", "text": "Goal: Open YouTube"}]},
                ],
                "response": [
                    {
                        "type": "ai",
                        "content": "Saving plan.",
                        "additional_kwargs": {},
                        "tool_calls": [
                            {"name": "save_note", "args": {"key": "task_plan", "content": "..."}}
                        ],
                    }
                ],
            },
        )
    )

    # Operator Turn 2 (UI Elements mode)
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            step_id=op_step_1,
            parent_trace_id=operator_agent_1,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=510.2,
            payload={
                "messages": [
                    {"type": "system", "content": "You are the Android Device Operator."},
                    {
                        "type": "human",
                        "content": [
                            {"type": "text", "text": "# CURRENT OBSERVATION [T+00:10]"},
                            {
                                "type": "text",
                                "text": "--- Visible UI Elements ---\n[5] ImageView: 'YouTube'",
                            },
                            {"type": "text", "text": "--- Task Plan (recited) ---\n- [/] Open"},
                        ],
                    },
                ],
                "response": [
                    {
                        "type": "ai",
                        "content": "Clicking element 5.",
                        "additional_kwargs": {},
                        "tool_calls": [{"name": "click", "args": {"target": 5}}],
                    }
                ],
            },
        )
    )

    # Operator Turn 3 (Vision-Only mode even with "Visible UI Elements" in system prompt)
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            step_id=op_step_2,
            parent_trace_id=operator_agent_2,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=520.2,
            payload={
                "messages": [
                    {
                        "type": "system",
                        "content": "Use 'Visible UI Elements' when provided.",
                    },
                    {
                        "type": "human",
                        "content": [
                            {"type": "text", "text": "# CURRENT OBSERVATION [T+00:20]"},
                            {"type": "image_url", "image_url": {"url": "<image_omitted>"}},
                            {"type": "text", "text": VISION_ONLY_NOTICE},
                        ],
                    },
                ],
                "response": [{"type": "ai", "content": "Tapping OK visually.", "additional_kwargs": {}}],
            },
        )
    )

    # Operator Turn 4 (Raw XML hierarchy inside human prompt, action from steps table)
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            step_id=op_step_3,
            parent_trace_id=operator_agent_2,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=530.2,
            payload={
                "messages": [
                    {"type": "system", "content": "You are the Android Device Operator."},
                    {
                        "type": "human",
                        "content": [
                            {
                                "type": "text",
                                "text": '<hierarchy rotation="0"><node text="Loading"/></hierarchy>',
                            }
                        ],
                    },
                ],
                "response": [{"type": "ai", "content": "Waiting for load.", "additional_kwargs": {}}],
            },
        )
    )

    # Checker Turn 5 (UI Elements mode + final verdict nudge message after observation)
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            parent_trace_id=checker_agent_ui,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=540.2,
            payload={
                "messages": [
                    {"type": "system", "content": "You are the Checker."},
                    {
                        "type": "human",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "# User's Original Goal\nOpen YouTube\n\n"
                                    "# Final Screen Elements\n[0] TextView: 'Home'"
                                ),
                            },
                            {"type": "text", "text": "--- Final Screenshot ---"},
                            {"type": "image_url", "image_url": {"url": "<image_omitted>"}},
                        ],
                    },
                    {"type": "human", "content": "Now provide your structured verdict report."},
                ],
                "response": [
                    {
                        "type": "ai",
                        "content": "",
                        "additional_kwargs": {},
                        "tool_calls": [
                            {"name": "CheckReport", "args": {"verdicts": [{"status": "passed"}]}}
                        ],
                    }
                ],
            },
        )
    )

    # Checker Turn 6 (Vision-Only mode)
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            parent_trace_id=checker_agent_vo,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=550.2,
            payload={
                "messages": [
                    {"type": "system", "content": "You are the Checker."},
                    {
                        "type": "human",
                        "content": [
                            {
                                "type": "text",
                                "text": f"# User's Original Goal\nOpen YouTube\n\n{VISION_ONLY_NOTICE}",
                            },
                            {"type": "text", "text": "--- Final Screenshot ---"},
                            {"type": "image_url", "image_url": {"url": "<image_omitted>"}},
                        ],
                    },
                ],
                "response": [{"type": "ai", "content": "Verified visually.", "additional_kwargs": {}}],
            },
        )
    )

    # Noise traces that MUST be excluded from task_execution_audit
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            type="llm_call",
            name="llm_usage",
            timestamp=510.3,
            payload={"total_tokens": 200},
        )
    )
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            type="llm_call",
            name="llm_fallback",
            timestamp=510.4,
            payload={"reason": "timeout"},
        )
    )
    # Detached VisualStepSummarizer call
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            parent_trace_id=None,
            type="llm_call",
            name="ChatOpenAI",
            timestamp=515.0,
            payload={
                "messages": [{"type": "system", "content": "You are the Step Summarizer."}],
                "response": [{"type": "ai", "content": "Step summary."}],
            },
        )
    )
    # Internal tool-parented call (safety_net_pixel_validation)
    storage.create_trace(
        TraceRecord(
            trace_id=safety_tool_id,
            session_id=session_id,
            step_id=op_step_1,
            type="tool",
            name="safety_net_pixel_validation",
            timestamp=511.0,
        )
    )
    storage.create_trace(
        TraceRecord(
            trace_id=uuid.uuid4(),
            session_id=session_id,
            step_id=op_step_1,
            parent_trace_id=safety_tool_id,
            type="llm_call",
            name="ChatGoogleGenerativeAI",
            timestamp=511.1,
            payload={"messages": [{"type": "human", "content": "Compare screenshots."}]},
        )
    )

    rows = storage.get_task_execution_audit(session_id)
    assert len(rows) == 6
    assert [r["turn_number"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert all(r["architecture"] == "multi_agent" for r in rows)
    assert [r["agent_name"] for r in rows] == [
        "Planner",
        "Operator",
        "Operator",
        "Operator",
        "Checker",
        "Checker",
    ]

    # Turn 1: Planner (no UI tree)
    assert rows[0]["ui_tree_sent"] == 0
    assert rows[0]["ui_mode"] == "vision_only"
    assert rows[0]["ui_context_preview"] == "NONE (Pure Visual)"
    assert rows[0]["action_command"].startswith("save_note(")

    # Turn 2: Operator UI elements mode (stops cleanly before "--- Task Plan (recited) ---")
    assert rows[1]["ui_tree_sent"] == 1
    assert rows[1]["ui_mode"] == "ui_elements"
    assert rows[1]["ui_context_preview"] == "--- Visible UI Elements ---\n[5] ImageView: 'YouTube'"
    assert rows[1]["action_command"] == 'click({"target":5})'

    # Turn 3: Operator Vision-Only mode (no false positive from system prompt)
    assert rows[2]["ui_tree_sent"] == 0
    assert rows[2]["ui_mode"] == "vision_only"
    assert rows[2]["ui_context_preview"] == "NONE (Pure Visual)"
    assert 'coords=[500,500]' in rows[2]["action_command"]

    # Turn 4: Operator XML hierarchy + wait_for_delay fallback from steps.action_taken
    assert rows[3]["ui_tree_sent"] == 1
    assert rows[3]["ui_mode"] == "ui_elements"
    assert rows[3]["ui_context_preview"].startswith("<hierarchy")
    assert rows[3]["action_command"] == "wait_for_delay(2000ms)"

    # Turn 5: Checker UI Elements mode (ignores final nudge, stops before --- Final Screenshot ---)
    assert rows[4]["ui_tree_sent"] == 1
    assert rows[4]["ui_mode"] == "ui_elements"
    assert rows[4]["ui_context_preview"] == "# Final Screen Elements\n[0] TextView: 'Home'"
    assert rows[4]["action_command"].startswith("CheckReport(")

    # Turn 6: Checker Vision-Only mode
    assert rows[5]["ui_tree_sent"] == 0
    assert rows[5]["ui_mode"] == "vision_only"
    assert rows[5]["ui_context_preview"] == "NONE (Pure Visual)"
    assert rows[5]["action_command"] == "[text] Verified visually."


def test_callback_handler_serializes_tool_calls():
    ctx = MagicMock(spec=ArtemisContext)
    handler = DataEngineCallbackHandler(ctx)
    msg = AIMessage(
        content="Clicking 5",
        tool_calls=[{"name": "click", "args": {"target": [500, 500]}, "id": "tc_1"}],
    )
    serialized = handler._serialize_message(msg)
    assert serialized["type"] == "ai"
    assert serialized["content"] == "Clicking 5"
    assert serialized["tool_calls"] == [
        {"name": "click", "args": {"target": [500, 500]}}
    ]


def test_existing_tables_untouched(tmp_path):
    db_path = tmp_path / "schema.db"
    storage = StorageManager(db_path, tmp_path / "traces")
    sid = uuid.uuid4()
    storage.create_session(SessionMetadata(session_id=sid, initial_goal="Schema check"))

    with sqlite3.connect(db_path) as conn:
        obj = conn.execute(
            "SELECT type FROM sqlite_master WHERE name = 'task_execution_audit'"
        ).fetchone()
        assert obj == ("view",)

        sessions_cols = [
            row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        ]
        steps_cols = [row[1] for row in conn.execute("PRAGMA table_info(steps)").fetchall()]
        traces_cols = [row[1] for row in conn.execute("PRAGMA table_info(traces)").fetchall()]
        assert "initial_goal" in sessions_cols
        assert "action_taken" in steps_cols
        assert "payload" in traces_cols

    session = storage.get_session(sid)
    assert session is not None
    assert session.initial_goal == "Schema check"

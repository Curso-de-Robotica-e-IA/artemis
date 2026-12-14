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

"""Regression tests for ``Agent.get_steps`` action_taken shape handling.

The DataEngine persists ``action_taken`` as a *list* of action dicts (the
Operator emits ``actions_list`` and serialises it with ``json.dumps``). The
SDK reader historically assumed a single dict and crashed with
``AttributeError: 'list' object has no attribute 'get'`` when a caller used
``ArtemisRunner.run(..., return_steps=True)``.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from artemis.sdk.agent import Agent


def _agent_with_steps(step_records):
    """Build an uninitialised Agent whose steps come from a fake storage."""
    agent = object.__new__(Agent)
    agent._last_session_id = "session-abc"
    fake_storage = SimpleNamespace(get_steps=lambda session_id: step_records)
    return agent, fake_storage


@contextmanager
def _patched(fake_storage):
    with (
        patch(
            "artemis.config.paths.get_data_engine_db_path",
            return_value=MagicMock(),
        ),
        patch(
            "artemis.config.paths.get_default_traces_path",
            return_value=MagicMock(),
        ),
        patch(
            "artemis.data_engine.storage.StorageManager",
            return_value=fake_storage,
        ),
    ):
        yield


def test_get_steps_normalizes_list_action_taken():
    """A list-shaped action_taken (the canonical storage shape) must not crash."""
    list_action = [
        {
            "action": "swipe",
            "coordinates": [100, 200, 100, 400],
            "normalized_coordinates": [95, 83, 95, 166],
        }
    ]
    step = SimpleNamespace(
        step_number=1,
        action_taken=list_action,
        extra_metadata={},
        last_execution_result=None,
        summary="swiped down",
        operator_raw_thinking=None,
        timestamp=1.0,
    )
    agent, fake_storage = _agent_with_steps([step])

    with _patched(fake_storage):
        steps = agent.get_steps()

    assert len(steps) == 1
    assert steps[0]["action"] == "swipe"
    assert steps[0]["command"] == "swipe"
    assert steps[0]["coordinates"] == [95, 83, 95, 166]


def test_get_steps_handles_dict_action_taken():
    """A dict-shaped action_taken (legacy shape) keeps working."""
    dict_action = {"action": "press_key", "keycode": "KEYCODE_HOME"}
    step = SimpleNamespace(
        step_number=1,
        action_taken=dict_action,
        extra_metadata={},
        last_execution_result=None,
        summary="pressed home",
        operator_raw_thinking=None,
        timestamp=1.0,
    )
    agent, fake_storage = _agent_with_steps([step])

    with _patched(fake_storage):
        steps = agent.get_steps()

    assert len(steps) == 1
    assert steps[0]["action"] == "press_key"


def test_get_steps_handles_null_action_taken():
    """A NULL action_taken yields an empty action name without crashing."""
    step = SimpleNamespace(
        step_number=1,
        action_taken=None,
        extra_metadata={},
        last_execution_result=None,
        summary=None,
        operator_raw_thinking=None,
        timestamp=1.0,
    )
    agent, fake_storage = _agent_with_steps([step])

    with _patched(fake_storage):
        steps = agent.get_steps()

    assert len(steps) == 1
    assert steps[0]["action"] == ""


def test_get_steps_handles_burst_list_picks_first_action():
    """A burst (multiple actions) list resolves to the primary (first) action."""
    burst = [
        {"action": "drag_and_hold", "coordinates": [1, 2, 3, 4]},
        {"action": "release_drag_and_hold"},
    ]
    step = SimpleNamespace(
        step_number=1,
        action_taken=burst,
        extra_metadata={},
        last_execution_result=None,
        summary=None,
        operator_raw_thinking=None,
        timestamp=1.0,
    )
    agent, fake_storage = _agent_with_steps([step])

    with _patched(fake_storage):
        steps = agent.get_steps()

    assert len(steps) == 1
    assert steps[0]["action"] == "drag_and_hold"

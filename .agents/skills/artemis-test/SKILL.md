---
name: artemis-test
description: >-
  Use this skill when writing, fixing, updating, or removing unit tests, tool
  and prompt contract tests, pinned action-surface fixtures, LangGraph state
  visibility tests, Admin Console / Showcase UI / artemis-client tests, or
  Android integration and e2e tests in the ARTEMIS repository.
---

# ARTEMIS Testing & Contract Runbook (`artemis-test`)

Follow this runbook to write, update, and clean up deterministic, high-signal tests across **ARTEMIS**'s Python, thin-client, and Angular frontend test layers.

---

## 1. Test Suite Architecture & Layers

ARTEMIS partitions tests in `pyproject.toml`, `Makefile`, and `apps/showcase_ui/package.json`:

| Layer | Directory | Marker / Runner | Command | Requirements |
| :--- | :--- | :--- | :--- | :--- |
| **Unit (Default CI)** | `tests/unit/` | `pytest` *(unmarked)* | `uv run pytest` | 100% hermetic. Zero ADB, network, or API keys. Covers `artemis/`, `apps/admin_console/`, `mcp_server/`, `packages/artemis-bridge/`. |
| **Tool Contracts (Default CI)** | `tests/tools/` | `pytest` *(unmarked)* | `uv run pytest tests/tools` | Hermetic tool schemas, declarations, and wrappers. |
| **Thin Client SDK (Default CI)** | `packages/artemis-client/tests/` | `pytest` *(in `testpaths`)* | `uv run pytest packages/artemis-client/tests` | Zero-dependency HTTP transport & client tests. |
| **Showcase UI (Frontend)** | `apps/showcase_ui/` | Karma / Jasmine | `npm test` *(in `apps/showcase_ui`)* | Angular `.spec.ts` unit specs. |
| **Integration** | `tests/integration/` | `@pytest.mark.integration` | `make test-integration` | Cross-component tests; may require model credentials. |
| **Device / E2E** | `tests/integration/`, `tests/e2e/` | `@pytest.mark.android`, `@pytest.mark.e2e` | `make test-device` | Requires an attached, unlocked Android device or emulator. |

> **Critical Collection Rule**: Every file under `tests/integration/` or `tests/e2e/` must remain **safely collectable** (`uv run pytest tests --collect-only -q`) with zero Android devices, emulators, or API keys attached. Never connect to hardware or assert env vars at module import time.

---

## 2. Built-in Hermetic Test Doubles & Fixtures

Default `pytest` filters with `-m "not integration and not e2e and not cloud and not manual and not android"` and configures `pythonpath = [".", "apps", "apps/admin_console"]` plus `--cov-fail-under=60`.

1. **Fake LLM (`ARTEMIS_FAKE_LLM=1` & `artemis/llm/fake_model.py`)**:
   - Use `monkeypatch.setenv("ARTEMIS_FAKE_LLM", "1")` to bypass real API calls and pre-warming, or inject structured/tool-call responses via `artemis/llm/fake_model.py`.
2. **Mock Device Driver & Actuator**:
   - `artemis/drivers/mock/mock_driver.py` (`MockDriver`) for driver tests (`tests/unit/test_drivers.py`).
   - `artemis/mcp/actuators/mock.py` (`MockActuator`) for action server, executor, and session tests (`tests/unit/mcp/`).
3. **Strict Graph State Policing (`ARTEMIS_STRICT_STATE=1`)**:
   - Always enable strict visibility when testing Pro LangGraph nodes (`perception`, `planner`, `operator`, `execution_check`, `validator`, `summarizer`, `convergence`, `exit_settlement`):
     ```python
     def test_my_graph_node(monkeypatch):
         monkeypatch.setenv("ARTEMIS_STRICT_STATE", "1")
         state = State.initial("Open Settings")
         ...
     ```
   - Verify returned update dictionaries with `check_update("<node_name>", update_dict)` from `artemis.graph.visibility`.
4. **Trace & Storage Isolation (`tmp_path`)**:
   - Route `traces_dir`, SQLite DBs, and `DataEngine` paths into pytest's `tmp_path` so tests never pollute `traces/`.

---

## 3. Contract Suites & Pinned Action-Surface Fixtures

When adding, modifying, or removing capabilities, keep the corresponding contract suites aligned:

- **Action Specs & Pinned Surface Fixtures**: `tests/unit/mcp/test_action_specs.py` & `tests/fixtures/action_surfaces/` (`action_server_manifest.json`, `adb_server_manifest.json`, `operator_shells.json`, `tool_declarations.json`).
  - Pins exact model-facing schemas and ensures Flash declarations match Operator shells. When intentionally adding, changing, or removing a device action, regenerate the affected fixtures in the same commit and state why.
- **MCP Action Manifest & Prompt Assembly**: `tests/unit/mcp/test_action_manifest.py` & `tests/unit/agents/test_prompt_assembly.py`
  - Verifies every tool in `artemis/agents/flash/flash_runner.md`, `artemis/agents/validator/pixel_safety_net.md`, and `artemis/agents/operator/operator.json` is classified in `artemis/mcp/action_manifest.py` and disappears cleanly when omitted.
- **Actuators & Touch API**: `tests/unit/mcp/test_action_server.py`, `tests/unit/mcp/test_actuators.py`, `tests/unit/mcp/test_http_touch_actuator.py`.
- **External IDE MCP Server**: `tests/unit/mcp/test_mcp_tools.py`, `tests/unit/mcp/test_diagnose_tool.py`, `tests/unit/mcp/test_notifiers.py`, `tests/unit/mcp/test_mcp_stdio_lifecycle.py`.
- **LangGraph State & Checkpoints**: `tests/unit/graph/test_state_contract.py`, `tests/unit/graph/test_checkpoints.py`, `tests/unit/agents/test_plan_mutation_guardrails.py`.
- **Admin Console & Security Boundary**: `tests/unit/admin_console/test_security_boundary.py`, `tests/unit/admin_console/test_task_queue_service.py`, `tests/unit/admin_console/test_device_stream_routing.py`.
- **Runtime, GPU Queue & Screen Scaling**: `tests/unit/test_gpu_queue.py`, `tests/unit/utils/test_screencap.py`, `tests/unit/utils/test_image_scaling.py`, `tests/unit/runtime/`.
- **Cross-Boundary & Packaging**: `tests/unit/test_third_party_boundary.py`, `tests/unit/test_packaging_resources.py`, `tests/unit/test_install_paths.py`, `tests/unit/test_config_package.py`.

---

## 4. Testing Additions vs. Removals

- **On Additions**: Cover happy path, boundary/error cases (e.g., invalid coordinates, `ARTEMIS_STRICT_STATE=1`, `SameOriginBoundaryMiddleware`), and update contract/snapshot fixtures in the same change.
- **On Removals or Renames**: Delete obsolete unit/tool test cases, remove dead assertions, regenerate `tests/fixtures/action_surfaces/` if model surfaces changed, and confirm total coverage across `artemis` and `third_party` stays `>= 60%`.

---

## 5. Running & Measuring Coverage

```powershell
# Default hermetic suite (tests/unit, tests/tools, packages/artemis-client/tests)
uv run pytest

# Full coverage check across artemis/ and third_party/ (must stay >= 60%)
uv run pytest tests/unit tests/tools packages/artemis-client/tests -q --cov=artemis --cov=third_party --cov-fail-under=60

# Safe collection check across all test trees without hardware
uv run pytest tests --collect-only -q

# Angular Showcase UI unit tests (when apps/showcase_ui/ is modified)
npm --prefix apps/showcase_ui test
```

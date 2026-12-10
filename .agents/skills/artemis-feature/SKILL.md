---
name: artemis-feature
description: >-
  Use this skill when adding, modifying, or safely removing features in ARTEMIS,
  including device actions, agent tools, HTTP Touch API routes, LangGraph nodes
  and State fields, FlashRunner/memory extensions, config keys, LLM providers,
  CLI commands, IDE MCP tools, Admin Console routes, Showcase UI features,
  artemis-client SDK capabilities, or shared GPU queue hooks.
---

# ARTEMIS Feature Lifecycle Runbook (`artemis-feature`)

Use this runbook when **adding, extending, modifying, or removing** capabilities in **ARTEMIS**. Always consult `artemis-repo-map` first so no coupled registry, fixture, prompt, or resource bundle is missed.

---

## 1. Device Actions & Agent Tools (Canonical `ACTION_SPECS` Pipeline)

### 1.1 Adding or Modifying a Physical Device Action

1. **Drivers & Actuators**:
   - Implement the low-level operation in `artemis/drivers/base.py`, `artemis/drivers/android/adb_driver.py`, `artemis/drivers/cloud/cloud_driver.py`, and `artemis/drivers/mock/mock_driver.py` as needed.
   - Add the normalized `0..1000` actuator method to `artemis/mcp/actuators/base.py`, `artemis/mcp/actuators/adb.py`, `artemis/mcp/actuators/http_touch.py`, and `artemis/mcp/actuators/mock.py`.
   - If the action travels over the HTTP Touch API, add the endpoint and update docs in `artemis/interfaces/touch_api/server.py` and `artemis/interfaces/touch_api/README.md`.
2. **Manifest Classification (`artemis/mcp/action_manifest.py`)**:
   - Register the canonical tool name in `OPTIONAL_ACTIONS` (default for device actions so backends without it drop it cleanly).
   - Never add to `REQUIRED_ACTIONS` (currently only `click_sequence`) unless a prompt structurally cannot be assembled without it.
3. **Canonical Action Spec (`artemis/mcp/action_specs.py`)**:
   - Define the action **once** in `ACTION_SPECS`, projecting its `operator` shell, `declaration`, and `wire` dialects. Update `OPERATOR_SHELL_ORDER` if the Pro Operator binds it.
4. **Verb Mapping & Execution (`artemis/mcp/`)**:
   - Map any Operator-internal verb in `artemis/mcp/action_names.py` (`OPERATOR_ACTION_TO_CANONICAL` and `to_canonical_call`).
   - Add dispatch logic in `artemis/mcp/action_executor.py` (and `artemis/mcp/action_types.py` if result/parameter types change).
5. **LLM Tool Declarations**:
   - Wire `tool_declaration(...)` into `artemis/agents/validator/tool_declarations.py` instead of hand-writing duplicate schemas. Update `artemis/agents/explorer/tool_declarations.py` only if Explorer exposes the tool.
6. **Prompt Prose & Conditional Assembly**:
   - Author Operator prose in `artemis/agents/operator/operator.json` (never put prompt prose in `artemis/agents/operator/prompts.py`; update only ordering/slot tuples in `prompts.py` when adding/removing slots).
   - Update `artemis/agents/flash/flash_runner.md` or `artemis/agents/validator/pixel_safety_net.md` if applicable, and gate every tool reference through `artemis/agents/prompt_assembly.py`.
7. **Pinned Action-Surface Fixtures (`tests/fixtures/action_surfaces/`)**:
   - Regenerate `action_server_manifest.json`, `adb_server_manifest.json`, `operator_shells.json`, and `tool_declarations.json` whenever a model-facing schema changes, and explain the schema change in commit/PR notes (enforced by `tests/unit/mcp/test_action_specs.py`).

### 1.2 Adding a Backend-Independent Agent Tool

1. Implement in `artemis/tools/` and expose via `artemis/tools/index.py` or `artemis/tools/tool_wrapper.py`.
2. Classify in `BACKEND_INDEPENDENT_TOOLS` inside `artemis/mcp/action_manifest.py`.
3. Add its `ToolDeclaration` to `artemis/agents/validator/tool_declarations.py` (and `artemis/agents/explorer/tool_declarations.py` if used by Explorer).
4. Gate prompt mentions in `operator.json`, `flash_runner.md`, or `pixel_safety_net.md` via `artemis/agents/prompt_assembly.py`.

### 1.3 Safely Removing a Device Action or Tool (Symmetric Checklist)

Execute in leaf-to-core order so contract tests never fail mid-cleanup:
1. Remove tool mentions and teaching segments from `artemis/agents/operator/operator.json`, `artemis/agents/flash/flash_runner.md`, `artemis/agents/validator/pixel_safety_net.md`, and slot lists in `artemis/agents/operator/prompts.py`.
2. Remove declarations from `artemis/agents/validator/tool_declarations.py` (and `explorer/tool_declarations.py`).
3. Remove from `ACTION_SPECS` / `OPERATOR_SHELL_ORDER` (`artemis/mcp/action_specs.py`), `OPERATOR_ACTION_TO_CANONICAL` / `to_canonical_call` (`artemis/mcp/action_names.py`), `artemis/mcp/action_manifest.py`, and `artemis/mcp/action_executor.py`.
4. Remove methods from `artemis/mcp/actuators/` (`base.py`, `adb.py`, `http_touch.py`, `mock.py`), routes/docs from `artemis/interfaces/touch_api/server.py` & `README.md`, and unused driver methods in `artemis/drivers/`.
5. Regenerate `tests/fixtures/action_surfaces/*.json` and delete or update obsolete tests in `tests/tools/` and `tests/unit/mcp/`.

---

## 2. Pro Profile Graph (`artemis/graph/`) — Add & Remove

1. **Explicit `State` Schema (`artemis/graph/state.py`)**:
   - `State` enforces `extra="forbid"`. Add fields with explicit annotations and reducers (`take_last` / `sticky_or`) and ensure `State.initial(goal)` round-trips via `State(**state.model_dump())`.
2. **Visibility Manifest (`artemis/graph/visibility.py`)**:
   - Declare every read (`reads`) and mutation/return (`writes`) in `NODE_VISIBILITY`.
   - Wrap incoming state in every graph node with `state = strict_state(state, "<node_name>")`.
3. **Plan & Checkpoint Guardrails (`artemis/utils/plan_grammar.py`, `artemis/graph/checkpoints.py`, `artemis/graph/graph.py`)**:
   - Preserve machine-channel protections: incomplete nested subgoals cannot be bypassed when closing parent milestones; `[Loop:continuous]` milestones stay protected unless `state.user_stop_requested` is `True`; `checker-` / `checker:` note keys remain read-only to model writes.
4. **Removing a `State` Field or Node**:
   - Grep all nodes, `NODE_VISIBILITY`, `graph.py`, `State.initial()`, and tests before removal so `validate_manifest()` (`tests/unit/graph/test_state_contract.py`) reports zero ghost fields.

---

## 3. FlashRunner, 4-Region Memory, Screen Capture & Scaling

1. **Preserve the `S / F / A / T` Layout (`artemis/agents/flash/runner.py`, `artemis/memory/transcript.py`)**:
   - Keep **Region S (Stable Prefix)** static across turns so provider prompt caching stays valid.
   - Keep L1 text scrubbing, L2 summarization (`artemis/agents/flash/summarizer.py`), and L3 chunking (`artemis/memory/chunking.py`) non-blocking on the critical execution path.
2. **Coordinate, Resolution & Multi-Display Invariants**:
   - Keep model coordinates in `0..1000` normalized space (`artemis/utils/coordinates.py`) and never mutate native hardware `width`/`height` on `DeviceContext` or controller state.
   - Use `artemis/utils/image_scaling.py` for configurable resolution downscaling / landscape handling and `artemis/utils/screencap.py` for flip/multi-display screen capture.

---

## 4. Configuration, LLM Routing & Shared GPU Queue

- **Typed Config (`artemis/config/agent.py`, `artemis/config/llm.py`, `artemis/config/settings.py`)**:
  - Define strongly typed Pydantic fields and document new environment variables in `.env.example`.
  - **Dual `.jsonc` Sync**: Mirror structural schema additions or removals in both `config/artemis.jsonc` and `artemis/resources/config/artemis.jsonc`. Never copy local developer overrides (such as local Ollama provider settings or `image_max_dim: 0`) into `artemis/resources/config/artemis.jsonc`.
- **LLM Providers (`artemis/llm/router.py`, `artemis/services/llm.py`, `artemis/services/token_meter.py`)**:
  - Route calls through `RobustChatModelWrapper` so circuit breakers, transient error classification, fallback models, token metering, and `ARTEMIS_FAKE_LLM=1` work uniformly.
- **Shared GPU Lease Queue (`artemis/runtime/gpu_queue.py`, `scripts/gpu_queue/app.py`)**:
  - Coordinates local ARTEMIS instances sharing an Ollama/GPU host (default port `11430`). Keep payloads strictly anonymous (UUID tickets and timestamps only — never prompts or task details).

---

## 5. CLI, External IDE MCP Server, Web UI & Thin SDK

- **CLI Commands (`artemis/interfaces/cli/`)**:
  - Register or remove commands in `artemis/interfaces/cli/main.py` (`ui`, `restart`, `stop`, `status`, `run`, `init`, `doctor`, `batch`, `mcp`, `server`, `trace`, `helper`) and verify `artemis/main.py` (`normalize_argv`) handles root tokens properly.
  - On Windows, remember long-running foreground commands launched via `artemis.exe` pin the console-script shim (`uv run python -m artemis ui` avoids locking `.venv` during `uv sync`).
- **External IDE MCP Server (`mcp_server/`)**:
  - Distinct from internal `artemis/mcp/`. When adding or removing an IDE tool or notifier, update `mcp_server/tools/` or `mcp_server/notifiers/`, `mcp_server/server.py`, `mcp_server/rules.md`, `mcp_server/README.md`, and `tests/unit/mcp/test_mcp_tools.py` / `test_diagnose_tool.py` / `test_notifiers.py`.
- **Admin Console & Showcase UI (`apps/admin_console/`, `apps/showcase_ui/`)**:
  - Add/remove FastAPI routers, schemas, services, and SQLite repositories cleanly while preserving `SameOriginBoundaryMiddleware` (`apps/admin_console/core/security.py`).
  - When updating `apps/showcase_ui/`, keep Angular `.spec.ts` tests current, rebuild production assets into `artemis/resources/showcase_ui/` (`get_bundled_showcase_dist()`), and never commit `node_modules/`.
- **Thin Remote Client (`packages/artemis-client/`)**:
  - Maintain zero dependencies on ADB, LLMs, or `artemis`/`apps` internals. Expose new server capabilities via backward-compatible optional fields and `/api/v1/capabilities` negotiation (`packages/artemis-client/DESIGN.md`).

---

## 6. Feature Verification Checklist

Run targeted checks proportional to touched surfaces before full QA:

```powershell
uv run ruff check .
uv run python scripts/quality_ratchet.py
uv run pyright --project pyright-core.json
uv run pytest tests/unit/graph/test_state_contract.py tests/unit/mcp/test_action_manifest.py tests/unit/mcp/test_action_specs.py tests/unit/test_third_party_boundary.py
```

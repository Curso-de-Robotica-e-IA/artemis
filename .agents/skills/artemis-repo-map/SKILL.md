---
name: artemis-repo-map
description: >-
  Use this skill FIRST whenever analyzing, adding, modifying, renaming, moving,
  or removing any feature, device action, agent tool, LangGraph node/state field,
  CLI command, API route, UI component, config key, or module in the ARTEMIS
  repository. Maps every subsystem, change-coupling point, and cleanup target.
---

# ARTEMIS Repository Map & Change-Impact Protocol (`artemis-repo-map`)

Consult this skill **before editing** any file so you understand where a capability lives, what else depends on it, and what must be updated or cleaned up on **additions, modifications, renames, or removals**.

For a full file-by-file directory map, read [references/subsystem-map.md](./references/subsystem-map.md).

---

## 1. Repository Topology at a Glance

| Directory | Role | Runtime / Stack | Primary Tests |
| :--- | :--- | :--- | :--- |
| `artemis/` | Core mobile AI engine, LangGraph Pro graph, FlashRunner, MCP action server/actuators, CLI, SDK, runtime | Python 3.12+ | `tests/unit/`, `tests/tools/` |
| `apps/admin_console/` | FastAPI web console & trace replay backend (`artemis-admin`) | Python / FastAPI / SQLite | `tests/unit/admin_console/` |
| `apps/showcase_ui/` | Angular 22 web UI (built assets bundled in `artemis/resources/showcase_ui/`) | TypeScript / Angular | `apps/showcase_ui/` (`npm test`) |
| `mcp_server/` | External IDE FastMCP server (`mobile_run_task`, `mobile_diagnose`, notifiers) | Python / FastMCP | `tests/unit/mcp/` |
| `packages/artemis-client/` | Zero-dependency thin remote Python client (`artemis_client`) | Pure Python / `httpx` | `packages/artemis-client/tests/` |
| `packages/artemis-bridge/` | Device stream / local helper bridge package (`artemis_bridge`) | Python | `tests/unit/bridge/` |
| `packages/artemis-accessibility-helper/` | Android Accessibility Helper APK (`helper_manifest.json`) | Kotlin / Gradle | `artemis/core/diagnostics/` |
| `scripts/gpu_queue/` | Dockerized anonymous FIFO lease queue for shared GPU/Ollama | Python / FastAPI / Docker | `tests/unit/test_gpu_queue.py` |
| `third_party/mobile_use/` | Upstream-derived controllers, SDK builders, Hopper, logger | Python (public boundary) | `tests/unit/test_third_party_boundary.py` |
| `config/` | Workspace runtime defaults (`config/artemis.jsonc`) | JSONC | `tests/unit/test_config_package.py` |
| `playground/` | Containerized backend manager & Nginx deployment stack | Docker / Nginx / FastAPI | Manual / infra checks |
| `tests/` | Hermetic unit, tool contract, action-surface fixtures, integration, e2e | `pytest` | `pyproject.toml` (`testpaths`) |

---

## 2. Change-Impact Coupling Matrix (Additions & Removals)

Identify the change category below to see every coupled surface you must update when **adding/modifying** or **removing/renaming**.

| Change Category | Source of Truth | Coupled Targets on ADD / MODIFY | Cleanup Targets on REMOVE / RENAME | Enforcing Tests & Fixtures |
| :--- | :--- | :--- | :--- | :--- |
| **1. Device Action / Gesture** | `artemis/mcp/action_specs.py` (`ACTION_SPECS`) | `artemis/mcp/action_manifest.py`, `action_names.py`, `action_executor.py`, `actuators/{base,adb,http_touch,mock}.py`, `drivers/`, `interfaces/touch_api/server.py`, `validator/tool_declarations.py`, `operator/operator.json`, `operator/prompts.py` (slots), `flash/flash_runner.md`, `prompt_assembly.py` | Remove from prompts first, then `prompts.py`, `tool_declarations.py`, `action_specs.py`, `action_names.py`, `action_manifest.py`, `action_executor.py`, all `actuators/*.py`, `touch_api/server.py`, unused driver methods, regenerate fixtures | `tests/unit/mcp/test_action_specs.py`, `test_action_manifest.py`, `test_action_server.py`, `tests/fixtures/action_surfaces/*.json`, `tests/tools/` |
| **2. Backend-Independent Tool** | `artemis/tools/` (`index.py`, `tool_wrapper.py`) | Classify in `BACKEND_INDEPENDENT_TOOLS` (`action_manifest.py`), declare in `validator/tool_declarations.py` or `explorer/tool_declarations.py`, gate prompt mentions via `prompt_assembly.py` | Remove from prompts (`operator.json`, `flash_runner.md`, `pixel_safety_net.md`), tool declarations, `action_manifest.py`, `tools/index.py`, and tool module | `tests/unit/mcp/test_action_manifest.py`, `tests/unit/agents/test_prompt_assembly.py`, `tests/tools/` |
| **3. Actuator Backend / Touch API** | `artemis/mcp/actuators/base.py` | Implement `capabilities()` & `extensions()` in actuator (`adb.py`, `http_touch.py`, `mock.py`); update `artemis/interfaces/touch_api/server.py` & `README.md` if HTTP route changes | Remove route/method/env docs; verify `validate_actuator()` still passes for all remaining actuators (`REQUIRED_ACTIONS` & `INTERNAL_ACTIONS`) | `tests/unit/mcp/test_actuators.py`, `test_http_touch_actuator.py`, `test_action_manifest.py` |
| **4. Pro Graph `State` / Node** | `artemis/graph/state.py`, `artemis/graph/visibility.py` | Declare field + reducer in `State`; declare `reads`/`writes` in `NODE_VISIBILITY`; wrap node with `strict_state(state, "<node>")`; preserve `plan_grammar.py` & `checkpoints.py` guardrails | Grep all `reads`/`writes` in `NODE_VISIBILITY`, all node functions, `graph.py`, and `State.initial()` callers before removing any field or node | `tests/unit/graph/test_state_contract.py`, `test_checkpoints.py`, `ARTEMIS_STRICT_STATE=1` |
| **5. FlashRunner & 4-Region Memory** | `artemis/agents/flash/runner.py`, `artemis/memory/transcript.py` | Preserve `S / F / A / T` cache-safe layout; keep L1/L2 (`flash/summarizer.py`) and L3 (`memory/chunking.py`) non-blocking; use `coordinates.py` / `image_scaling.py` | Remove stale memory step hooks, replay/search adapters, and prompt slots in `flash_runner.md` | `tests/unit/agents/flash/`, `tests/unit/memory/` |
| **6. Config Key, Env Var, or LLM Model** | `artemis/config/{agent,llm,settings}.py` | Mirror structural keys in **both** `config/artemis.jsonc` and `artemis/resources/config/artemis.jsonc` (without local dev overrides); document env vars in `.env.example`; route models via `artemis/llm/router.py` | Remove schema fields from `artemis/config/`, defaults from both `.jsonc` files, `.env.example` entries, and callers in `services/llm.py` / `runner.py` | `tests/unit/test_config_package.py`, `tests/unit/test_packaging_resources.py`, `tests/unit/test_pro_model_config.py` |
| **7. CLI Command** | `artemis/interfaces/cli/commands/` | Register command/typer in `artemis/interfaces/cli/main.py`; verify `artemis/main.py` (`normalize_argv`) recognizes new root token | Remove subcommand registration from `cli/main.py`, delete command module, clean stale `--help` / docs / `README.md` / `Makefile` targets | `tests/unit/test_ui_command.py`, `uv run artemis --help` |
| **8. External IDE MCP Tool / Notifier** | `mcp_server/tools/`, `mcp_server/notifiers/` | Register in `mcp_server/server.py`, update `mcp_server/rules.md` & `mcp_server/README.md`, keep IDE sync in `artemis/interfaces/cli/commands/mcp.py` working | Unregister from `mcp_server/server.py`, remove tool/notifier module, clean `mcp_server/rules.md`, `mcp_server/README.md`, and `notifiers/__init__.py` | `tests/unit/mcp/test_mcp_tools.py`, `test_diagnose_tool.py`, `test_notifiers.py`, `test_mcp_stdio_lifecycle.py` |
| **9. Admin Console API / Thin SDK** | `apps/admin_console/`, `packages/artemis-client/` | Add router/service/repo in `apps/admin_console/`; keep `SameOriginBoundaryMiddleware` intact; update `packages/artemis-client/` only via backward-compatible optional fields & capabilities | Deprecate or check `/api/*` consumers in `apps/showcase_ui/` and `packages/artemis-client/` before deleting routes, schemas, or repositories | `tests/unit/admin_console/`, `packages/artemis-client/tests/`, `test_security_boundary.py` |
| **10. Showcase UI Feature** | `apps/showcase_ui/src/app/` | Update Angular components/models/services + `.spec.ts`; rebuild & sync `artemis/resources/showcase_ui/` if shipping bundled assets | Delete unused components/models/specs, rebuild `artemis/resources/showcase_ui/` so stale hashed bundles don't remain | `apps/showcase_ui/` (`npm test`, `npm run build`), `test_packaging_resources.py` |
| **11. Shared Runtime / GPU Queue** | `artemis/runtime/`, `scripts/gpu_queue/` | Keep `artemis/runtime/` neutral (no imports from `apps/` or `mcp_server/`); keep `gpu_queue` anonymous (UUID tickets only, default port `11430`) | Check callers across `artemis/`, `apps/admin_console/`, `mcp_server/`, and `scripts/` before changing or removing runtime helpers | `tests/unit/runtime/`, `tests/unit/test_gpu_queue.py`, `tests/unit/mcp/test_task_reconcile.py` |
| **12. Module Move or Deletion** | `artemis/`, `third_party/mobile_use/` | Enforce public symbols across boundary; carry Google Apache 2.0 header in first-party dirs; register `artemis` -> `third_party` moves in `artemis/_legacy_imports.py` | Grep entire repo + `pyright-core.json` + `pyproject.toml` + `Makefile`; remove stale `pyright-core.json` entries; **lower** `.quality-baseline.json` if debt decreased | `tests/unit/test_third_party_boundary.py`, `scripts/quality_ratchet.py`, `pyright --project pyright-core.json` |

---

## 3. Pre-Edit Discovery Protocol

### When Adding a Feature or Capability
1. Find the **canonical source of truth** from the matrix above (e.g., `ACTION_SPECS` for gestures, `State` for Pro graph, `artemis/config/` for settings).
2. Read the existing sibling implementation and its contract test to match naming, schemas, and error handling.
3. Check if any external surface mirrors the change (`artemis/resources/config/artemis.jsonc`, `tests/fixtures/action_surfaces/`, `packages/artemis-client/`, `mcp_server/rules.md`).

### When Removing, Renaming, or Moving Anything
1. **Run a repo-wide reference search first** across `artemis/`, `apps/`, `mcp_server/`, `packages/`, `scripts/`, `tests/`, `config/`, `.github/`, `Makefile`, `pyproject.toml`, and `pyright-core.json`.
2. **Check runtime-parsed & string-referenced files**:
   - Prompt JSON/Markdown (`artemis/agents/operator/operator.json`, `artemis/agents/flash/flash_runner.md`, `artemis/agents/validator/pixel_safety_net.md`)
   - Pinned snapshots (`tests/fixtures/action_surfaces/*.json`)
   - Config JSONC (`config/artemis.jsonc`, `artemis/resources/config/artemis.jsonc`)
   - Visibility & legacy maps (`artemis/graph/visibility.py`, `artemis/_legacy_imports.py`)
   - Tooling configs (`pyright-core.json`, `.quality-baseline.json`, `pyproject.toml`)
3. **Delete from leaves inward** (prompts/docs/callers -> registries/manifests -> implementations -> tests/fixtures) and run `artemis-qa` Gate 4 (Orphan Audit) immediately afterward.

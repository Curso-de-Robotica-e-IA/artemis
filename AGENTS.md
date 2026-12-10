# ARTEMIS Workspace Rules (`AGENTS.md`)

You are working in the **ARTEMIS** repository (*Autonomous Multimodal Mobile AI Engine*, Python 3.12+ with Angular Showcase UI, FastAPI Admin Console, External IDE MCP Server, and workspace packages). Follow these invariant architectural and engineering rules across all tasks.

---

## 1. Central Specialist Operating Model

This repository is operated through **one central specialist agent** ([`.agents/agents/artemis-engineer.md`](.agents/agents/artemis-engineer.md)) supported by **five modular skills** in `.agents/skills/` via progressive disclosure. Do not fragment tasks across separate subagent personas; instead, route every addition, modification, refactor, removal, or QA audit through the same unified workflow:

1. **Map Impact First (`artemis-repo-map`)**: Before adding, changing, renaming, or removing anything, consult `.agents/skills/artemis-repo-map/SKILL.md` to identify every owning subsystem, coupled registry, pinned fixture, config mirror, and cleanup target.
2. **Execute With Focused Skills**: Activate `artemis-feature`, `artemis-refactor`, `artemis-test`, and `artemis-qa` on demand according to the change lifecycle.
3. **Symmetric Change Discipline**:
   - **Additions** must update canonical specs, manifests, prompt assembly, pinned fixtures, config defaults, and tests together.
   - **Removals / Renames** must perform a full-repo reference sweep first and clean up prompts, `NODE_VISIBILITY`, `pyright-core.json`, `.quality-baseline.json`, fixtures, and obsolete tests so no orphans survive.

---

## 2. Repository Architecture Map

| Subsystem | Purpose | Primary Tests |
| :--- | :--- | :--- |
| `artemis/` | Core mobile AI engine: Pro LangGraph, FlashRunner, memory, MCP action server & actuators, drivers, CLI, SDK, neutral `artemis/runtime/` | `tests/unit/`, `tests/tools/` |
| `apps/admin_console/` | FastAPI backend (`artemis-admin`) for session traces, replay, device streaming, and task queueing | `tests/unit/admin_console/` |
| `apps/showcase_ui/` | Angular 22 frontend (built production assets bundled into `artemis/resources/showcase_ui/`) | `apps/showcase_ui/` (`npm test`) |
| `mcp_server/` | External IDE FastMCP server (`mobile_run_task`, `mobile_manage_task`, `mobile_get_device_state`, `mobile_inspect_trace`, `mobile_diagnose`, `notifiers/`) | `tests/unit/mcp/` |
| `packages/artemis-client/` | Zero-dependency thin remote Python SDK (`artemis_client`) | `packages/artemis-client/tests/` |
| `packages/artemis-bridge/` | Device stream / helper bridge package (`artemis_bridge`) | `tests/unit/bridge/` |
| `packages/artemis-accessibility-helper/` | Android Accessibility Helper APK & manifest (`helper_manifest.json`) | `artemis/core/diagnostics/` |
| `scripts/gpu_queue/` | Dockerized anonymous FIFO GPU/Ollama lease service (default port `11430`) | `tests/unit/test_gpu_queue.py` |
| `third_party/mobile_use/` | Upstream-derived controllers, SDK builders, Hopper, logger | `tests/unit/test_third_party_boundary.py` |
| `config/` & `playground/` | Workspace defaults (`config/artemis.jsonc`) and containerized deployment stack | `tests/unit/test_config_package.py` |

---

## 3. Environment, Code Style & Quality Ratchet

- **Tool Execution**: Run Python tools and scripts via `uv run` (e.g., `uv run pytest`, `uv run ruff`, `uv run pyright`, `uv run artemis`).
- **Public PyPI Only**: Never introduce private package indexes or non-PyPI URLs in `pyproject.toml` or `uv.lock` (enforced by `scripts/check_dependency_sources.py`).
- **Formatting & Imports**: `pyproject.toml` enforces `ban-relative-imports = "all"` (`TID`), line length `100`, double quotes, and `py312`. Always use full package imports (`from artemis...`, `from admin_console...`, `from third_party.mobile_use...`).
- **Quality Debt Ratchet (`scripts/quality_ratchet.py` & `.quality-baseline.json`)**:
  - Scans `artemis/` and `third_party/`. Never write `except Exception: pass` (`silent_broad_exception_handlers` must stay `0`).
  - Never exceed `broad_exception_handlers` or `type_ignore_comments` in `.quality-baseline.json`; catch specific exceptions (`OSError`, `ValueError`, `ValidationError`, `TimeoutError`, etc.).
  - Whenever refactoring **or deleting code** lowers a tracked count, update `.quality-baseline.json` downward in the same change.
- **Protected Core Typechecking (`pyright-core.json`)**:
  - Any changes to modules in `pyright-core.json` must pass `uv run pyright --project pyright-core.json` with zero errors. Update or prune `pyright-core.json` if a listed module is renamed or deleted.

---

## 4. Core Architectural Contracts

- **Canonical Device Actions, Prompts & Pinned Fixtures**:
  - Define device actions once in `artemis/mcp/action_specs.py` (`ACTION_SPECS`), classify in `artemis/mcp/action_manifest.py` (`REQUIRED_ACTIONS`, `OPTIONAL_ACTIONS`, `INTERNAL_ACTIONS`, `BACKEND_INDEPENDENT_TOOLS`), map Operator verbs in `artemis/mcp/action_names.py`, and project `ToolDeclaration`s via `tool_declaration(...)` (`artemis/agents/validator/tool_declarations.py`).
  - Keep Operator prose in `artemis/agents/operator/operator.json` (not `prompts.py`), gate every tool mention in `operator.json`, `artemis/agents/flash/flash_runner.md`, and `artemis/agents/validator/pixel_safety_net.md` via `artemis/agents/prompt_assembly.py`, and keep `tests/fixtures/action_surfaces/*.json` synchronized (`tests/unit/mcp/test_action_specs.py`).
  - Actuator backends (`artemis/mcp/actuators/adb.py`, `http_touch.py`, `mock.py`) implement `artemis/mcp/actuators/base.py` (`artemis/interfaces/touch_api/server.py` serves the reference HTTP Touch API).
- **LangGraph State & Node Visibility (`artemis/graph/state.py` & `artemis/graph/visibility.py`)**:
  - `State` uses `extra="forbid"`; construct initial state exclusively via `State.initial(goal)`.
  - Every `State` field read or written by a graph node (`perception`, `planner`, `operator`, `execution_check`, `validator`, `summarizer`, `convergence`, `exit_settlement`) must be declared in `NODE_VISIBILITY`, and nodes must wrap incoming state with `strict_state(state, "<node_name>")` (`ARTEMIS_STRICT_STATE=1`).
- **Package & Security Boundaries**:
  - **`artemis/` <-> `third_party/mobile_use/`**: Never import private `_` symbols across the boundary (`tests/unit/test_third_party_boundary.py`). First-party files in `artemis/`, `tests/`, and `scripts/` must carry the Google Apache 2.0 header without third-party attribution markers. Register `artemis/` -> `third_party/` moves in `artemis/_legacy_imports.py`.
  - **`artemis/runtime/`**: Neutral shared layer across `artemis/`, `apps/admin_console/`, and `mcp_server/`; do not import `apps/` or `mcp_server/` from `artemis/runtime/`.
  - **`packages/artemis-client/`**: Must stay zero-dependency (no imports from `artemis`, `apps`, ADB, or LLM SDKs).
  - **`apps/admin_console/`**: Preserve `SameOriginBoundaryMiddleware` (`apps/admin_console/core/security.py`).
  - **`scripts/gpu_queue/` & `artemis/runtime/gpu_queue.py`**: Keep GPU lease payloads strictly anonymous (UUID tickets and timestamps only).
- **Coordinate Space & Screen Scaling (`artemis/utils/coordinates.py`, `image_scaling.py`, `screencap.py`)**:
  - Model prompts and decisions operate in normalized `0..1000` coordinates or UI element indices (`[n]`). Never overwrite or scale native hardware `width` and `height` stored in `DeviceContext` or controller state.
- **Bundled Runtime Resources (`artemis/resources/`)**:
  - Mirror structural schema changes between `config/artemis.jsonc` and `artemis/resources/config/artemis.jsonc`, without leaking local dev overrides (e.g. local Ollama settings or `image_max_dim: 0`).
  - Keep `artemis/resources/showcase_ui/` synchronized when `apps/showcase_ui/` changes, and never track `node_modules/`.

---

## 5. Modular Skill Toolkit (`.agents/skills/`)

- **`artemis-repo-map`** (`.agents/skills/artemis-repo-map/SKILL.md`): Repo topology, change-impact coupling matrix, and pre-edit discovery for additions and removals.
- **`artemis-feature`** (`.agents/skills/artemis-feature/SKILL.md`): End-to-end feature addition, modification, and symmetric removal runbook across all subsystems.
- **`artemis-refactor`** (`.agents/skills/artemis-refactor/SKILL.md`): Safe module deletion/relocation, `.quality-baseline.json` ratchet paydown, `pyright-core.json`, and boundary hygiene.
- **`artemis-test`** (`.agents/skills/artemis-test/SKILL.md`): Hermetic unit, tool, contract, pinned-fixture, `artemis-client`, `admin_console`, Showcase UI, and device tests.
- **`artemis-qa`** (`.agents/skills/artemis-qa/SKILL.md`): CI gates, addition/removal orphan audits, packaging/resource checks, `artemis doctor`, and live trace inspection.

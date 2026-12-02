# ARTEMIS LLM Prompt Architecture & Customization Guide

This document maps how **ARTEMIS** builds, gates, compresses, and sends prompts to the LLM across its two execution profiles (**FlashRunner** and **Pro: Planner + Operator**), where navigation and decision-making priorities live, and how to inject custom decision hierarchies (such as **Home -> App Drawer -> Search Bar**) without breaking prompt-assembly or tool-manifest contracts.

---

## 1. High-Level Overview & Profile Dispatch

Execution enters through `third_party/mobile_use/sdk/agent.py` (lines 620–663), which routes the run based on `request.profile`:

- **`profile == "flash"` -> `FlashRunner` (`artemis/agents/flash/runner.py`)**
  - Runs a single reactive Observe-Think-Act loop (`FlashRunner.run()`) directly against `McpActionExecutor`.
  - No LangGraph graph, no `PlannerNode`, no Pre-Execution Safety Net, and no background `Checker`.
- **`profile == "pro"` (default) -> LangGraph (`artemis/graph/graph.py`, `get_graph()`)**
  - Orchestrates a multi-node closed loop:
    `START -> planner -> convergence -> perception -> operator -> execution_check -> validator -> summarizer -> convergence -> (exit_settlement) -> END`.
  - `PlannerNode` builds the initial `task_plan` note; `OperatorNode` reads screen observations and decides actions; `execution_check_node` records steps and harvests background `Checker` / advisory `planner_validation` findings; `ValidatorNode` vets/dispatches device actions.

### Shared Four-Region Transcript Ledger (`TranscriptLedger`)

Both **FlashRunner** and **Operator** (when `agent.memory.transcript.enabled` is true, falling back to a legacy 2-message path on error/disable) assemble conversation history through `TranscriptLedger` (`artemis/memory/transcript.py`):

| Region | Name | Contents & Lifetime |
| :--- | :--- | :--- |
| **S** | Stable Prefix | One `SystemMessage` rendered **once per session** (`set_static_prefix()`), remaining byte-identical across all turns to preserve LLM prefix KV caching. |
| **F** | Frozen History | Optional cold-start `[Restored history]` message plus L2/L3 compressed chunk capsules managed by `HistoryChunkManager`. |
| **A** | Active Window | Append-only committed turns (`HumanMessage` tail -> `AIMessage` -> `ToolMessage` results -> `--- Action Execution Result (T+mm:ss) ---`). Scrubbed irreversibly in place by `ScrubEdgeCompressor` (`artemis/agents/flash/context_compressor.py`) at two depths: text edge (`xml_scrub_depth`, default `1`: removes UI element lists, plan recitation, and `ephemeral_blocks`) and screenshot edge (`image_scrub_depth`, default `3`: replaces images + `--- Current Screenshot ---` labels with `--- Historical Visual Transition ---`). |
| **T** | Current Tail | Freshly built `HumanMessage` for the active turn (`# CURRENT OBSERVATION [T+mm:ss]`, live JPEG screenshot, UI element list or `VISION_ONLY_NOTICE`, and per-turn ephemeral notices). Enters **A** only after the turn stages and commits. |

---

## 2. File Map of Prompt Templates & Assembly Functions

### 2.1 Primary Agents (`FlashRunner`, `Operator`, `Planner`)

| Agent | File | Role & Key Symbols |
| :--- | :--- | :--- |
| **FlashRunner** | `artemis/agents/flash/flash_runner.md` | Single Jinja2 template (`{{ goal }}`, `{% if ... in available_tools %}`) containing Role, Cognitive Protocol, Dynamic Environment (`click_sequence`, `wait_for_delay`), History/Recall tools, Stagnation/Loop Prevention, Action Rules (`manage_app` vs `Visual Navigation Only`, `On-Screen Virtual Keyboard Typing`), and Termination Protocol. |
| **FlashRunner** | `artemis/agents/flash/runner.py` | - `_get_tools()` (lines 261–297): gathers `VALIDATOR_TOOLS_DECLARATION` (excluding `read_note`/`list_notes`) + `CLICK_SEQUENCE_TOOL` + optional `ASK_EXPLORER_TOOL`, history tools, `VIDEO_ANALYZER_TOOL`, `REPORT_TASK_STATUS_TOOL`; filters via `is_tool_denylisted(..., "flash")` and `filter_declarations(tools, actuator, "flash")`.<br>- `_render_system_prompt()` (lines 363–373): renders `flash_runner.md` with `goal` and `available_tools`.<br>- `_prepare_conversation()` (lines 1184–1196): sets static prefix `S` once and captures initial screenshot/UI.<br>- `_build_tail()` (lines 414–495): constructs live `HumanMessage` (`T`) with screenshot, `--- Visible UI Elements ---` (or `VISION_ONLY_NOTICE`), ephemeral notices, `UserGuidance`, `_FINAL_TURN_WARNING`, and `REASONING_REMINDER`.<br>- Runtime constants (lines 107–125): `_NO_TOOL_CALL_NOTICE`, `_PURE_VISUAL_NO_TOOL_CALL_NOTICE`, `_LLM_TIMEOUT_RETRY_NOTICE`, `_FINAL_TURN_WARNING`.<br>- `run()` / `_invoke_model()` (lines 1055–1377): commits prior turn, calls `ledger.render([tail])`, binds tools via `llm.bind_tools(current_tools)`, calls `acomplete(...)`, dispatches actions, stages turn. |
| **Operator (Pro)** | `artemis/agents/operator/operator.json` | Single JSON template key `"main_template"` using **two-phase** Jinja2 syntax: Phase 1 square brackets (`[% %]`, `[[ ]]`) for tool-availability assembly; Phase 2 curly braces (`{% %}`, `{{ }}`) for run/turn context (`initial_goal`, `plan_and_history`, `plan_grammar`, `max_burst_actions`, `max_tool_calls`, `transcript_history`). |
| **Operator (Pro)** | `artemis/agents/operator/prompts.py` | - `load_operator_prompts()` (lines 47–51): `@lru_cache` loader for `operator.json`.<br>- `resolve_operator_prompt_tools(ctx)` (lines 197–244): computes available tool names from `OPERATOR_PROMPT_TOOLSET` minus video/explorer/diagnoser/history gates and unavailable actuator capabilities.<br>- `apply_operator_prompt_contract()` (lines 119–146): Phase 1 render via `_CONTRACT_ENV` (`[[ tool_enum(...) ]]`, `[% if ... %]`).<br>- `render_transcript_static_system()` (lines 304–341): swaps `PLAN_HISTORY_TEMPLATE_SECTION` for `PLAN_HISTORY_STATIC_POINTER`, runs Phase 1 + Phase 2 rendering to build byte-stable `S`.<br>- `TemplatePromptComponent` (lines 357–388): legacy 2-message render (`transcript_history=False`).<br>- `PromptBuilder` (lines 149–190) & modular `PromptComponent` pipeline: `PlanRecitationPromptComponent`, `ExecutionIncidentPromptComponent`, `ObservationPromptComponent`, `ScreenshotSimilarityPromptComponent`, `HistoricalStateHintPromptComponent`, `InjectedInstructionPromptComponent`, `BackgroundTasksPromptComponent`, `FeedbackPromptComponent`, `ReasoningReminderPromptComponent`, `ToolLimitWarningPromptComponent`.<br>- Shared guidance helpers: `render_user_guidance()` / `add_user_guidance()` (lines 836–880). |
| **Operator (Pro)** | `artemis/agents/operator/operator.py` | - `OperatorNode._available_device_actions()` (lines 162–195): resolves backend capabilities (with fallback to `is_adb_launch_app_disabled()` and `is_pure_visual_input_mode()`).<br>- `OperatorNode._build_prompt()` / `_build_prompt_transcript()` (lines 214–470): runs `S + F + A + T` transcript build (or legacy 2-message fallback).<br>- `OperatorNode.__call__()` & `_invoke_llm_loop()` (lines 485–995): binds `operator_shell_tool(name)` + `self.tools`, enforces pre-decision vs turn-ending rules, plan-ledger gate (`render_plan_ledger_bounce()`), and fast-action burst cap (`OPERATOR_MAX_TOOL_ITERATIONS = 20`), then stages the turn into `TranscriptLedger`. |
| **Planner (Pro)** | `artemis/agents/planner/planner.json` | JSON object with `"blocks"` (`role`, `thinking_process`, `capabilities_operator`, `output_protocol_initial`, `examples_initial`, `check_generation`, `check_audit`, `role_validator`, `validator_guidelines`) and `"modes"` (`"initial_plan"` and `"validator"`). |
| **Planner (Pro)** | `artemis/agents/planner/planner.py` | - `_check_gates(ctx)` & `build_planner_system_blocks()` (lines 86–109): appends `"check_generation"` (`initial_plan`) or `"check_audit"` (`validator`) only when `midway_checks_enabled` or `final_check_enabled` is true.<br>- `PlannerNode.__call__()` (lines 212–439): joins selected `blocks` with `"\n\n"`, renders system prompt (`plan_grammar`, `midway_checks`, `final_check`), renders `"human"` (`Goal: {{ initial_goal }}`) + initial screenshot into `[SystemMessage, HumanMessage]`, binds note tools (`save_note`, `read_note`, `update_note`, `list_notes`), validates `task_plan` with `validate_plan_format()`.<br>- `run_async_planner_validation()` (lines 131–202): background advisory reviewer (`"validator"` mode) calling `get_llm(..., name="planner_validation").with_structured_output(ValidationResult)` on plan changes (no screenshot; inspects `history_str`, Operator thinking, `content_before`, `content_after`). |

### 2.2 Shared Assembly, Capability Manifest, Perception & Memory Files

| Subsystem | File | Key Symbols & Responsibility |
| :--- | :--- | :--- |
| Prompt Helpers | `artemis/agents/prompt_assembly.py` | `render_tool_enum()` (ordered Oxford-comma backticked lists), `gate_segment()`, `resolve_available()`. |
| Tool Contract | `artemis/mcp/action_manifest.py` | Classifies all tools into `REQUIRED_ACTIONS` (`click_sequence`), `OPTIONAL_ACTIONS` (`click`, `long_press`, `input_text`, `swipe`, `press_key`, `manage_app`, `wait_for_delay`, ...), `INTERNAL_ACTIONS`, and `BACKEND_INDEPENDENT_TOOLS`. Provides `validate_actuator()`, `available_device_actions()`, and `filter_declarations()`. |
| Actuator Gating | `artemis/mcp/actuators/adb.py`, `artemis/mcp/actuators/http_touch.py` | `AdbActuator.capabilities()` (lines 118–125) discards `"manage_app"` when `is_adb_launch_app_disabled()` and discards `"manage_app"` + `"input_text"` when `is_pure_visual_input_mode()`. `HttpTouchActuator` inherits `AdbActuator` and blocks `input_text()` at runtime when pure visual input is active. |
| Settings & Flags | `artemis/config/settings.py`, `artemis/config/constants.py` | `is_pure_visual_input_mode()` (follows `USE_PHYSICAL_CAMERA` if `RFNIT_PURE_VISUAL_INPUT` is unset), `is_adb_launch_app_disabled()` (follows `is_pure_visual_input_mode()`), `is_vision_only_mode()`, and `VISION_ONLY_NOTICE`. |
| Pro Perception | `artemis/graph/perception.py` | `perception_node()` captures screenshot + XML/OCR fusion into `State` and consumes `<session_dir>/injected_instruction.json` via `_check_injected_instruction_file()`. |
| Ledger & Scrub | `artemis/memory/transcript.py`, `artemis/agents/flash/context_compressor.py` | `TranscriptLedger` (`S + F + A + T` assembly, `mark_ephemeral()`, `render()`) and `ScrubEdgeCompressor` (text/ephemeral and screenshot scrubbing). |

> **Auxiliary Sub-Agent Prompts (Outside Main Turn Loop):** `checker.json`, `diagnoser.json`, `explorer.json`, `object_detector.json`, `pixel_safety_net.md`, `flash_summarizer.md`, `flash_summarizer_single.md`, `step_capsule.md`, `outputter.md`, `video_analyzer.md`, `log_analyzer.md`, `history_analyzer.md`, and `image_processor.md`.

---

## 3. Data Flow: User Task + Screenshot to Final LLM Payload

```mermaid
flowchart TD
    Goal["User Goal (request.goal)"] --> Dispatch{"Profile Dispatch (sdk/agent.py)"}
    Settings["Settings & Actuator Capabilities (is_pure_visual_input_mode, VISION_ONLY_MODE)"] --> FlashTools
    Settings --> OpTools

    Dispatch -->|"profile == flash"| FlashTools["FlashRunner._get_tools() + filter_declarations()"]
    FlashTools --> FlashSys["Render flash_runner.md -> SystemMessage (S)"]
    FlashCapture["capture_screenshot_and_parse_ui()"] --> FlashTail["_build_tail(): Screenshot + UI list / VISION_ONLY_NOTICE + ephemeral notices"]
    FlashSys --> FlashLedger["TranscriptLedger.render([tail]) -> S + F + A + T"]
    FlashTail --> FlashLedger
    FlashLedger --> FlashLLM["llm.bind_tools(current_tools) -> acomplete()"]

    Dispatch -->|"profile == pro"| PlanBlocks["build_planner_system_blocks() on planner.json"]
    PlanShot["state.latest_screenshot / take_screenshot()"] --> PlanMsg["[SystemMessage, HumanMessage(Goal + JPEG)]"]
    PlanBlocks --> PlanMsg
    PlanMsg --> PlanLLM["Planner LLM + note tools -> save_note(task_plan)"]

    PlanLLM --> Perception["perception_node(): Screenshot + XML/OCR + injected_instruction.json"]
    OpTools["resolve_operator_prompt_tools() + _available_device_actions()"] --> OpStatic["render_transcript_static_system() -> Phase 1 [%%] then Phase 2 {{}} -> S"]
    Perception --> OpTail["PromptBuilder tail: PlanRecitation + ExecutionIncident + Observation + Hints + Guidance"]
    OpStatic --> OpLedger["TranscriptLedger.render([tail]) -> S + F + A + T"]
    OpTail --> OpLedger
    OpLedger --> OpLLM["llm.bind_tools(traced_tools) -> acomplete() (up to 20 tool iters)"]
```

### Concrete Message Payload Shapes

1. **FlashRunner (`FlashRunner.run()`)**
   - `messages = ledger.render([tail])`:
     1. `S`: `[SystemMessage(rendered flash_runner.md)]` (installed once in `_prepare_conversation()`).
     2. `F`: `[Restored history]` and/or frozen chunk capsules (if any).
     3. `A`: Committed prior turns (`HumanMessage` tail -> `AIMessage` -> `ToolMessage` outcomes; failed turns append `--- Action Execution Result (T+mm:ss) ---`).
     4. `T`: Fresh `HumanMessage` built by `_build_tail()`:
        - `# CURRENT OBSERVATION [T+mm:ss]`
        - `--- Current Screenshot ---` + `{"type": "image_url", ...}` (JPEG scaled via `encode_image_for_llm`)
        - `VISION_ONLY_NOTICE` (if `VISION_ONLY_MODE=true`) **or** `--- Visible UI Elements ---\n<minimal_list>`
        - Ephemeral blocks (`mark_ephemeral`): queued `notices` (`_PURE_VISUAL_NO_TOOL_CALL_NOTICE`, `_LLM_TIMEOUT_RETRY_NOTICE`), `injected.wrapper` (`--- User Guidance ---`), `_FINAL_TURN_WARNING`, `REASONING_REMINDER`
        - Persistent block (non-ephemeral until chunked): `injected.body` (`User instruction (T+mm:ss): "..."`)
   - Bound tools (`llm.bind_tools(current_tools)`): filtered device actions + `ask_explorer` + history tools + `video_analyzer` + `report_task_status` (or `report_task_status` only on the final turn when `max_turns` is bounded).

2. **Operator (`OperatorNode.__call__()`)**
   - `messages = ledger.render([tail])` via `_build_prompt_transcript()` (default when `agent.memory.transcript.enabled` is true):
     1. `S`: `[SystemMessage(render_transcript_static_system(...))]`, where `PLAN_HISTORY_TEMPLATE_SECTION` is replaced by `PLAN_HISTORY_STATIC_POINTER` so the system message stays byte-stable across the whole session.
     2. `F`: Cold-start `[Restored history]` (`build_history_for("operator_cold_start", ...)`) and/or chunk capsules.
     3. `A`: Committed graph turns, each ending with `--- Action Execution Result (T+mm:ss) ---` (`Status: dispatched` or `Status: failed\nError: ...`).
     4. `T`: Fresh `HumanMessage` assembled by `PromptBuilder` from the fixed component pipeline:
        1. `# CURRENT OBSERVATION [T+mm:ss]`
        2. `PlanRecitationPromptComponent` (`--- Task Plan (recited) ---`)
        3. `ExecutionIncidentPromptComponent` (`--- Execution Incident (OPEN) ---` or `CLOSED`, ephemeral)
        4. `ObservationPromptComponent` (`--- Current Screenshot ---` + JPEG + `VISION_ONLY_NOTICE` or `--- Visible UI Elements ---`)
        5. `ScreenshotSimilarityPromptComponent` (pixel-identical last 3 steps check, ephemeral)
        6. `HistoricalStateHintPromptComponent` (dHash scan against older steps, ephemeral)
        7. `InjectedInstructionPromptComponent` (`--- User Guidance ---` ephemeral wrapper + persistent body)
        8. `BackgroundTasksPromptComponent` (active/finished background ADB tasks)
        9. `FeedbackPromptComponent` (`--- Verification Findings ---` from `Checker` / advisory Planner, ephemeral)
        10. `ReasoningReminderPromptComponent` (when prior turn had no prose, ephemeral)
        11. `ToolLimitWarningPromptComponent` (when prior turn hit 20-call cap, ephemeral)
   - Bound tools: `[operator_shell_tool(name) for name in OPERATOR_SHELL_ORDER if name in available_actions]` + note tools + `ask_diagnoser` + `ask_explorer` + `run_adb_command` + `manage_task` + history tools + `video_analyzer` + `analyze_task_output`.

3. **Planner (`PlannerNode.__call__()`)**
   - `[SystemMessage(rendered joined planner.json blocks), HumanMessage([{"type": "text", "text": "Goal: ..."}, {"type": "image_url", "image_url": ...}])]`.
   - Bound tools: `save_note`, `read_note`, `update_note`, `list_notes` (must persist valid Markdown checklist under key `task_plan`).

---

## 4. Decision-Making, Priority Rules & Pure Visual Input Interaction

### Where Priority Rules Currently Live

| Decision Domain | FlashRunner (`flash_runner.md` + `runner.py`) | Operator (`operator.json` + `operator.py`) | Planner (`planner.json`) |
| :--- | :--- | :--- | :--- |
| **App Launching & Visual Navigation** | `# 5. ACTION RULES` Rule 4: `manage_app` when available; else `**Visual Navigation Only**` (`tap the app icon on the Home screen, swipe up to open the app drawer, or tap a search bar`). | `# OPERATIONAL PRINCIPLES`: `[% if "manage_app" not in available_tools %]- **Visual Navigation Only**...[% endif %]`. | `blocks.thinking_process` (`### 3. Tiered Strategy`: `Tiered Paths`); `blocks.capabilities_operator` lists `App Management` (currently not gated on Pure Visual Input). |
| **Virtual Keyboard Typing** | `# 5. ACTION RULES` Rule 5 (`{% if "input_text" not in available_tools %}`): tap field first, do NOT call `wait_for_delay` when field is visible without keyboard, tap 1 char/turn (or 2–3 via `click_sequence`). Plus runtime `_PURE_VISUAL_NO_TOOL_CALL_NOTICE` nudge. | `# OPERATIONAL PRINCIPLES` (`[% if "input_text" not in available_tools %]`): tap field, tap each letter one by one, tap Search/Enter. | Not specified (delegated to Operator). |
| **Target Selection Priority** | `# 5. ACTION RULES` Rules 1–3: `Visible UI Elements` index (`target=3`) -> normalized `[x, y]` (`0-1000`) + `target_description` -> `ask_explorer` (`{% if "ask_explorer" in available_tools %}`). | `Phase 3: Target Selection & Physical Execution`: element index -> `ask_explorer` -> coordinate + `target_description`. | Milestone-level only (explicitly forbids micromanaging clicks). |
| **Transient UI & Timing** | `# 2. DYNAMIC ENVIRONMENT`: `wait_for_delay` for transitions vs `click_sequence` for transient UI. | `# TOOL USE PROTOCOL`: `Vetted Single Action` (Safety Net) vs `Fast-Action Burst` (`2..max_burst_actions` without Safety Net). | `blocks.thinking_process` (`Risk Pre-mortem`). |
| **Loop Prevention & Recovery** | `# 4. STAGNATION & LOOP PREVENTION` + `search_history`/`replay_steps`/`get_step_screenshot`/`video_analyzer`. | `Phase 1: Observation & Diagnosis` + `Execution Incident (OPEN/CLOSED)` + `ScreenshotSimilarityPromptComponent` + `HistoricalStateHintPromptComponent` + `ask_diagnoser`. | `blocks.validator_guidelines` (advisory review on top-level plan edits). |
| **User Override Authority** | `UserGuidance` (`--- User Guidance ---`, `has_plan=False`) outranks current milestones. | Static prompt + `UserGuidance` (`has_plan=True`) outranks `task_plan` and check lines. | N/A (`perception_node` also unprotects existing check lines). |

### How Pure Visual Input Mode Flows Automatically

1. Enabling `USE_PHYSICAL_CAMERA=true` (or `RFNIT_PURE_VISUAL_INPUT=true` / `DISABLE_ADB_LAUNCH_APP=true`) in `artemis/config/settings.py` flips `is_pure_visual_input_mode()` and `is_adb_launch_app_disabled()` to `True`.
2. `AdbActuator.capabilities()` (`artemis/mcp/actuators/adb.py`) removes `"manage_app"` and `"input_text"` from the actuator's capability set.
3. **FlashRunner** calls `filter_declarations(tools, actuator, "flash")` -> removes `manage_app` & `input_text` from bound tools -> `_render_system_prompt()` drops `**App Launching**` and enables `**Visual Navigation Only**` + `**On-Screen Virtual Keyboard Typing**` -> `run()` sets `pure_visual_mode = True` for `_PURE_VISUAL_NO_TOOL_CALL_NOTICE`.
4. **Operator** calls `OperatorNode._available_device_actions()` and `resolve_operator_prompt_tools(ctx)` -> removes `manage_app` & `input_text` from bound shell tools and from `apply_operator_prompt_contract()` -> enables `**Visual Navigation Only**` & `**On-Screen Virtual Keyboard Typing**` in `operator.json`.

> **Two Subtle Implementation Notes from the Codebase:**
> - **Operator `ctx.actuator` fallback:** `OperatorNode._available_device_actions()` has a fallback checking `is_pure_visual_input_mode()` when `ctx.actuator is None`, whereas `resolve_operator_prompt_tools(ctx)` checks `ctx.actuator.capabilities()` directly (when an actuator is wired in production, both agree).
> - **Planner awareness:** `planner.json` (`blocks.capabilities_operator`) is not currently gated on `is_pure_visual_input_mode()`, so in `pro` + Pure Visual mode the Planner's `Tiered Paths` section will still assume app-management shortcuts unless explicit fallback guidance is added to `planner.json` (or passed in the user goal).

---

## 5. Safe Customization Points & Contract Rules

### Recommended Places to Inject Custom Decision Hierarchies

| Scope | Where to Put It | Why |
| :--- | :--- | :--- |
| **Persistent Flash behavior** | `artemis/agents/flash/flash_runner.md` under `# 5. ACTION RULES` Rule 4 (`{% else %}` for Pure Visual Only, or before Rule 4 if always active) | Rendered once into the KV-cached `S` `SystemMessage`; automatically gated by `available_tools`. |
| **Persistent Pro Operator behavior** | `artemis/agents/operator/operator.json` (`main_template`, inside `# OPERATIONAL PRINCIPLES`, e.g. under `[% if "manage_app" not in available_tools %]` `Visual Navigation Only`) | Rendered once into the byte-stable `S` `SystemMessage` (`render_transcript_static_system()`). |
| **Persistent Pro Planner strategy** | `artemis/agents/planner/planner.json` inside `blocks.thinking_process` (`### 3. Tiered Strategy...`) or `blocks.examples_initial` | Shapes the initial `task_plan` milestones that drive the Operator. (Adding text inside an existing `initial_plan` block keeps `build_planner_system_blocks(..., include_checks=False)` untouched.) |
| **Single-task or A/B experimentation** | User `goal` string (`request.goal`) or runtime `<session_dir>/injected_instruction.json` (`UserGuidance`) | Zero template edits, zero risk to unit contract tests. |
| **Avoid** | Per-turn `PromptBuilder` components with `ephemeral=True` | Repeats static policy on every turn, wastes tokens, and defeats KV-cache prefix stability. |

### Six Prompt-Contract Invariants You Must Preserve

1. **Manifest Backtick Scan (`tests/unit/mcp/test_action_manifest.py`):**
   - `test_every_prompt_tool_reference_is_classified` scans `flash_runner.md`, `operator.json`, and `pixel_safety_net.md` with regex `(?:`([a-z][a-z0-9_]{2,})`|\b([a-z][a-z0-9_]{2,})\()`.
   - **Never wrap arbitrary snake_case prose in backticks** (e.g., do NOT write `` `app_drawer` `` or `` `home_screen` ``); only backtick known tools (`ALL_KNOWN_TOOLS`) or identifiers explicitly listed in `NON_TOOL_IDENTIFIERS`.
2. **Optional-Tool Gating (`tests/unit/agents/test_prompt_assembly.py`):**
   - `test_removed_tool_leaves_no_reference` and `test_flash_without_*` assert **zero** backticked `` `tool` `` or `tool(` matches when an optional tool (`swipe`, `click`, `press_key`, `wait_for_delay`, `manage_app`, `input_text`, etc.) is absent from `available_tools`.
   - Either describe gestures in plain prose (`swipe up`, `tap`, `search bar`) **without** backticking the tool name, or wrap the tool name in a tool-availability conditional.
3. **Correct Jinja2 Delimiters per File:**
   - `flash_runner.md`: standard Jinja2 `{% if "swipe" in available_tools %}...{% endif %}`.
   - `operator.json`: Phase 1 square-bracket Jinja2 `[% if "swipe" in available_tools %]...[% endif %]` (never `{% ... %}` for `available_tools`, because `available_tools` only exists in `_CONTRACT_ENV`!).
4. **Exact Substring Stability:**
   - In `operator.json`, keep `## Current Plan & Execution History\n{{ plan_and_history }}` (`PLAN_HISTORY_TEMPLATE_SECTION`) verbatim and appearing **exactly once**, or `render_transcript_static_system()` raises `ValueError`.
   - Do not modify existing asserted phrases checked by `test_operator_prompts.py`, `test_prompt_assembly.py`, `test_check_prompt_assembly.py`, or `test_flash_runner.py`.
5. **Planner Check-Gate Isolation (`tests/unit/agents/test_check_prompt_assembly.py`):**
   - Never put `- verify:` or `- assert:` strings into `planner.json` blocks mounted when `include_checks=False`.
6. **Preserve Standard ADB Mode (`USE_PHYSICAL_CAMERA=false`):**
   - Gate Pure-Visual-only navigation hierarchies inside `"manage_app" not in available_tools` (or `"input_text" not in available_tools`) so standard ADB runs keep `manage_app` behavior completely unchanged.

---

### Concrete Example: Adding `Home -> App Drawer -> Search Bar` Priority

Below is a contract-safe edit pattern for enforcing a strict three-tier visual app-opening hierarchy (**1. Home screen -> 2. App Drawer -> 3. Search Bar**) when `manage_app` is unavailable.

#### A. `artemis/agents/flash/flash_runner.md` (inside `# 5. ACTION RULES` Rule 4)

Replace the `{% else %}` branch of Rule 4 (line 45):

```markdown
{% if "manage_app" in available_tools %}4. **App Launching**: To start or reset an application, always use `manage_app(action="launch", app_name="...")` or `action="stop"`. Do not manually swipe across home screens.{% else %}4. **Visual Navigation Only**: Direct app-launch shortcuts are unavailable in this mode. To open an app, follow this strict priority order: (1) check the current Home screen (and at most one horizontal Home page if applicable) for the app icon and tap it directly; (2) if not visible on Home, {% if "swipe" in available_tools %}use `swipe` upward{% else %}scroll upward{% endif %} from the bottom/middle to open the app drawer and scan its grid; (3) only if the app is not quickly found in the app drawer, tap the Search bar inside the app drawer to search for it.{% endif %}
```

Notice why this passes all contract tests:
- `manage_app` enabled (`USE_PHYSICAL_CAMERA=false`): renders the original `**App Launching**` rule untouched.
- `swipe` disabled: `` `swipe` `` disappears cleanly, preventing `test_removed_tool_leaves_no_reference` or manifest leaks.
- No snake_case prose in backticks (`Home`, `app drawer`, `Search bar` are plain text).

#### B. `artemis/agents/operator/operator.json` (inside `main_template` -> `# OPERATIONAL PRINCIPLES`)

Update the `[% if "manage_app" not in available_tools %]` bullet inside `"main_template"` (remember JSON string escaping `\n` and Phase 1 `[% ... %]` delimiters):

```text
[% if "manage_app" not in available_tools %]- **Visual Navigation Only**: Direct app-launch shortcuts are unavailable in this mode. To open an app, follow this strict priority order: (1) check the Home screen for the app icon and tap it directly; (2) if not visible on Home, [% if "swipe" in available_tools %]use `swipe` upward[% else %]scroll upward[% endif %] to open the app drawer and scan its grid; (3) only if the app is not found in the app drawer, tap the Search bar to search for it.\n[% endif %]
```

#### C. `artemis/agents/planner/planner.json` (optional Pro planning alignment)

Inside `blocks.thinking_process` -> `### 3. Tiered Strategy, Funnel Approach & Feasibility Safeguards` -> `*Tiered Paths*`, add guidance so Pro plans mirror the hierarchy when navigating visually:

```text
When direct app launch is unavailable or navigating visually to open an app, sequence the fallback order explicitly: check Home screen icons -> check the app drawer -> use the app search bar as a last resort.
```

*(Does not reference `- verify:` / `- assert:`, preserves `build_planner_system_blocks(..., include_checks=False)`, and leaves `"modes"` untouched.)*

#### D. Recommended Companion Unit Tests (When You Implement a Custom Rule)

1. In `tests/unit/agents/test_flash_runner.py` (inside `test_flash_runner_pure_visual_input_mode_hides_launch_and_input_text_and_teaches_keyboard`):
   - Assert the rendered prompt in Pure Visual mode contains the priority order (`"check the current Home screen"`, `"open the app drawer"`, `"tap the Search bar"`).
   - Assert standard ADB mode (`test_flash_runner_tools_initialization`) does **not** contain `"**Visual Navigation Only**"`.
2. In `tests/unit/agents/test_prompt_assembly.py`:
   - Existing `test_removed_tool_leaves_no_reference` (parametrized over `"swipe"`, `"manage_app"`, `"input_text"`, etc.) automatically verifies that dropping `"swipe"` removes `` `swipe` `` from `operator.json`.
   - Add an equivalent `flash_runner.md` check for `"swipe"` omission using `_render_flash(FLASH_FULL - {"swipe"})` and `assert not _tool_refs(out, "swipe")`.

---

## 6. Verification Commands After Prompt Edits

Whenever modifying `flash_runner.md`, `operator.json`, `planner.json`, or assembly code, run:

```powershell
uv run pytest tests/unit/agents/test_prompt_assembly.py tests/unit/mcp/test_action_manifest.py tests/unit/agents/test_flash_runner.py tests/unit/agents/test_operator_prompts.py tests/unit/agents/test_operator_transcript.py tests/unit/agents/test_check_prompt_assembly.py tests/unit/utils/test_plan_grammar.py -v
```

If any Python file (such as `prompts.py`, `runner.py`, or unit tests) was modified, also run:

```powershell
uv run ruff check --no-cache artemis/agents/ tests/unit/agents/ tests/unit/mcp/test_action_manifest.py
uv run pyright artemis/agents/operator/prompts.py artemis/agents/flash/runner.py artemis/agents/planner/planner.py
```

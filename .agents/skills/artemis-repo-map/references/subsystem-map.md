# ARTEMIS Detailed Subsystem Map

Verified directory and module inventory for the **ARTEMIS** repository. Use this reference alongside [SKILL.md](../SKILL.md) to locate exact entrypoints, contract owners, and test counterparts.

---

## 1. Core Python Package (`artemis/`)

| Subpackage | Key Files & Responsibilities | Coupled Surfaces |
| :--- | :--- | :--- |
| **Entrypoints** | `artemis/__init__.py`, `artemis/__main__.py`, `artemis/main.py` (`normalize_argv`), `artemis/runner.py` (`ArtemisRunner`), `artemis/context.py` (`ArtemisContext`), `artemis/_legacy_imports.py` | `artemis/interfaces/cli/main.py`, `tests/unit/test_runner.py` |
| **Agents (`artemis/agents/`)** | `prompt_assembly.py`, `flash/` (`runner.py`, `flash_runner.md`, `summarizer.py`), `operator/` (`operator.py`, `operator.json`, `prompts.py`), `planner/` (`planner.py`), `validator/` (`tool_declarations.py`, `precondition_pixel.py`, `precondition_xml.py`, `pixel_safety_net.md`), `explorer/` (`native_runner.py`, `universal_runner.py`, `perception_tools.py`, `tool_declarations.py`), `checker/`, `diagnoser/`, `history_analyzer/`, `image_processor/`, `log_analyzer/`, `object_detector/`, `outputter/`, `summarizer/`, `video_analyzer/` (`native_coordinator.py`, `universal_engine.py`) | `artemis/mcp/action_manifest.py`, `artemis/mcp/action_specs.py`, `tests/unit/agents/`, `tests/tools/` |
| **MCP Action Layer (`artemis/mcp/`)** | `action_specs.py` (`ACTION_SPECS` canonical dialects), `action_manifest.py` (`REQUIRED_ACTIONS`, `OPTIONAL_ACTIONS`, `INTERNAL_ACTIONS`, `BACKEND_INDEPENDENT_TOOLS`), `action_names.py` (`OPERATOR_ACTION_TO_CANONICAL`, `to_canonical_call`), `action_executor.py`, `action_server.py`, `action_session.py`, `action_types.py`, `adb_server.py`, `observation.py`, `xml_search_server.py`, `actuators/` (`base.py`, `adb.py`, `http_touch.py`, `mock.py`) | `artemis/interfaces/touch_api/server.py`, `tests/unit/mcp/`, `tests/fixtures/action_surfaces/` |
| **Pro Graph (`artemis/graph/`)** | `state.py` (`State`, `extra="forbid"`, `State.initial`), `visibility.py` (`NODE_VISIBILITY`, `strict_state`, `check_update`, `validate_manifest`), `graph.py`, `perception.py`, `checkpoints.py` | `artemis/utils/plan_grammar.py`, `tests/unit/graph/` |
| **Memory (`artemis/memory/`)** | `transcript.py` (`TranscriptLedger`, 4-region `S/F/A/T`), `chunking.py` (L3), `context_policy.py`, `step_memory.py`, `step_capsule.md` | `artemis/agents/flash/`, `tests/unit/memory/` |
| **Tools (`artemis/tools/`)** | `index.py`, `tool_wrapper.py`, `base.py`, `command_tool.py`, `committee_tool.py`, `committee_prompts.json`, `diagnostic_tool.py`, `diagnoser_submit_answer_tool.py`, `explorer_tool.py`, `image_processor_tool.py`, `log_tool.py`, `object_detection_tool.py`, `scratchpad.py`, `video_tool.py`, `wait_tool.py`, `history/` (`replay.py`, `screenshot.py`, `search.py`), `mobile/` (`launch_app.py`, `log_utils.py`, `ocr.py`, `read_hierarchy.py`, `read_logs.py`, `search_logs.py`), `system/` (`adb_shell.py`) | `artemis/mcp/action_manifest.py`, `tests/unit/tools/`, `tests/tools/` |
| **Drivers & Clients** | `artemis/drivers/`: `base.py`, `factory.py`, `types.py`, `android/` (`adb_driver.py`, `hierarchy.py`, `input_ime.py`, `recorder.py`), `cloud/cloud_driver.py`, `mock/mock_driver.py`<br>`artemis/clients/`: `accessibility_client.py`, `screen_client_factory.py`<br>`artemis/controllers/`: `controller_factory.py`, `device_controller.py`, `types.py`, `unified_controller.py` | `tests/unit/test_drivers.py`, `tests/unit/clients/` |
| **Configuration (`artemis/config/`)** | `settings.py`, `agent.py`, `llm.py`, `constants.py`, `paths.py`, `runtime.py`, `core/` (`engine.py`, `interpolator.py`) | `config/artemis.jsonc`, `artemis/resources/config/artemis.jsonc`, `.env.example`, `tests/unit/config/` |
| **LLM & Services** | `artemis/llm/`: `router.py`, `fake_model.py` (`ARTEMIS_FAKE_LLM=1`), `parser.py`, `reliability.py`, `schemas.py`, `structured.py`, `google/` (`provider.py`, `usage.py`)<br>`artemis/services/`: `llm.py`, `token_meter.py` | `tests/unit/services/`, `tests/unit/test_pro_model_config.py` |
| **Runtime (`artemis/runtime/`)** | Neutral shared runtime layer: `trace_store.py`, `device_lock.py`, `device_pool.py`, `daemon_client.py`, `server_lifecycle.py`, `gpu_queue.py`, `awake_service.py`, `awake_lease.py`, `cancel_requests.py`, `helper_manager.py`, `adb_endpoint.py`, `process_probe.py`, `supervisor.py` | `apps/admin_console/`, `mcp_server/`, `tests/unit/runtime/`, `tests/unit/test_gpu_queue.py` |
| **Data, Telemetry & Diagnostics** | `artemis/data_engine/`: `engine.py`, `history_reader.py`, `models.py`, `storage.py`, `trace.py`, `context_vars.py`<br>`artemis/telemetry/`: `models.py`, `replay.py`, `tracer.py`, `storage/json_storage.py`<br>`artemis/core/`: `tool_declaration.py`, `tool_failure.py`, `diagnostics/` (`engine.py`, `readiness.py`, `schema.py`, `emulator_manager.py`, `device_smoke.py`, `adb_keys.py`, `adb_server_connection.py`, `hierarchy_parity.py`, `probes/`) | `tests/unit/data_engine/`, `tests/unit/core/` |
| **Interfaces (`artemis/interfaces/`)** | `cli/main.py` & `cli/commands/` (`ui`, `restart`, `stop`, `status`, `run`, `init`, `doctor`, `batch`, `mcp`, `server`, `trace`, `helper`), `sdk/` (`client.py`, `task.py`), `touch_api/` (`server.py`, `README.md`) | `artemis/main.py`, `tests/unit/test_ui_command.py`, `tests/unit/mcp/test_http_touch_actuator.py` |
| **Resources & Platform** | `artemis/resources/` (`__init__.py`, `config/artemis.jsonc`, `showcase_ui/`), `artemis/platform/` (`base.py`, `windows.py`, `linux.py`, `darwin.py`), `artemis/toolchain/` (`descriptors.py`, `resolver.py`), `artemis/sdk/` (`agent.py`, `constants.py`, `run_outcome.py`, `utils.py`, `builders/`, `types/`) | `tests/unit/test_packaging_resources.py`, `tests/unit/test_install_paths.py`, `tests/unit/sdk/` |
| **Utils (`artemis/utils/`)** | `coordinates.py`, `image_scaling.py`, `screencap.py`, `plan_grammar.py`, `task_tree.py`, `notes.py`, `ocr_api.py`, `ocr_xml_fusion.py`, `ui_filter.py`, `image_diff.py`, `image_hash.py`, `video.py`, `visualization.py`, `cv_canvas.py`, `element_hit_test.py`, `app_launch_utils.py`, `credentials_validator.py`, `python_executor.py`, `startup_progress.py`, `text.py`, `cython_compat.py` | `tests/unit/utils/` |

---

## 2. Applications (`apps/`)

- **`apps/admin_console/`** (FastAPI server entrypoint `artemis-admin` -> `apps.admin_console.server:main`):
  - `core/` (`config.py`, `security.py` with `SameOriginBoundaryMiddleware`, `state.py`)
  - `database/` (`connection.py`, `repositories/`: `session_repository.py`, `step_repository.py`, `trace_repository.py`)
  - `routers/` (`media.py`, `replay.py`, `sessions.py`, `steps.py`, `stream.py`, `system.py`, `tasks.py`)
  - `schemas/` (`task_schema.py`), `services/` (`custom_model_service.py`, `device_stream_service.py`, `ipc_service.py`, `media_service.py`, `model_service.py`, `task_preset_catalog.py`, `task_queue_service.py`, `worker_process_io.py`), `replay_manager.py`, `index.html`
  - Tests: `tests/unit/admin_console/`
- **`apps/showcase_ui/`** (Angular 22 UI):
  - `src/app/components/` (`agent-stream`, `chat-interface`, `floating-video-player`, `legacy-agent-stream`, `nav-switcher`)
  - `src/app/core/` (`data`, `models`, `services`), `src/app/pages/` (`home`, `workspace`, `legacy-workspace`), `src/app/utils/`
  - Built browser artifacts copied to `artemis/resources/showcase_ui/` for packaged wheel distribution.

---

## 3. External IDE MCP Server (`mcp_server/`)

- `mcp_server/server.py`, `mcp_server/base.py`, `mcp_server/__main__.py`, `mcp_server/rules.md`, `mcp_server/README.md`
- `mcp_server/tools/` (`task_runner.py`, `task_manager.py`, `device_state.py`, `inspect_trace.py`, `diagnose.py`)
- `mcp_server/background/task_runner.py`
- `mcp_server/notifiers/` (`base.py`, `agentapi.py`, `desktop.py`, `file.py`, `script.py`, `webhook.py`, `composite.py`)
- `mcp_server/utils/` (`device_utils.py`, `env_utils.py`)
- IDE installer & global rule sync: `artemis/interfaces/cli/commands/mcp.py` (`artemis mcp --install ...`)

---

## 4. Workspace Packages (`packages/`) & Third-Party (`third_party/`)

- **`packages/artemis-client/`**: Pure thin remote Python SDK (`packages/artemis-client/src/artemis_client/` -> `client.py`, `errors.py`, `models.py`, `transport.py`, `py.typed`; `packages/artemis-client/DESIGN.md`; `packages/artemis-client/tests/test_client.py`, `packages/artemis-client/tests/test_transport.py`). Zero runtime/ADB/LLM dependencies.
- **`packages/artemis-bridge/`**: Device streaming and bridge client (`src/artemis_bridge/`, `tests/unit/bridge/`).
- **`packages/artemis-accessibility-helper/`**: Android Accessibility Helper APK (`app/`, `ArtemisAccessibilityHelper.apk`, `helper_manifest.json`, `build_apk.sh`).
- **`third_party/mobile_use/`**: `agents/hopper/`, `clients/ui_automator_client.py`, `config/`, `controllers/`, `sdk/`, `tools/`, `utils/`, `context.py`, `graph.py`, `llm_service.py`, `main.py`, `testing.py`. Cross-imports with `artemis/` must be public-only (`tests/unit/test_third_party_boundary.py`).

---

## 5. Scripts, Quality Gates & Infrastructure

- **CI & Quality Scripts (`scripts/`)**: `check_dependency_sources.py`, `quality_ratchet.py`, `install_deps.ps1`, `install_deps.sh`, `start.ps1`, `run_ui.py`, `real_device_video_acceptance.py`, `run_edge_case_part.py`, `test_all_edge_cases.py`, `verify_concurrency_and_devices.py`
- **Shared GPU Queue (`scripts/gpu_queue/`)**: `app.py`, `Dockerfile`, `docker-compose.yml`, `README.md`, `requirements.txt` (default port `11430`)
- **Pinned Contract Fixtures (`tests/fixtures/action_surfaces/`)**: `action_server_manifest.json`, `adb_server_manifest.json`, `operator_shells.json`, `tool_declarations.json`
- **Quality Configs**: `.github/workflows/ci.yml`, `pyproject.toml`, `pyright-core.json`, `.quality-baseline.json`, `Makefile`

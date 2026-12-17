# Artemis Direct Execution Rules

When the user asks to run a task, test, or device interaction using `artemis-direct` (or asks for direct device control without Artemis's internal agent):

- **NEVER** call `mobile_run_task` or `mobile_manage_task` (and do not invoke `main.py` or `ArtemisRunner`).
- Activate and follow the `artemis-direct` skill, driving the device step by step exclusively through the `artemis-direct` MCP server tools (`list_devices`, `select_device`, `trace_start`, `observe_screen`, `click`, `click_sequence`, `long_press`, `input_text`, `swipe`, `drag_and_drop`, `drag_and_hold`, `release_drag_and_hold`, `press_key`, `manage_app`, `wait_for_delay`, `wait_for_text`, `open_link`, `erase_one_char`, `focus_and_clear_text`, `run_adb_shell`, `trace_note`, `trace_stop`, `trace_status`, `trace_list`, `trace_inspect`).
- If the `artemis-direct` MCP tools are not connected in the active session, report the missing MCP connection and stop — never fall back to `mobile_run_task`.
- For tasks or tests executed with `artemis-direct` (unless the user explicitly asks not to record a trace), wrap the run with `trace_start` -> step observations/actions -> `trace_note` checkpoints -> `trace_stop`.

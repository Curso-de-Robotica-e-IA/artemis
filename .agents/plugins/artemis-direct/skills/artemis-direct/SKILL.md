---
name: artemis-direct
description: >-
  Control a connected Android device directly from Antigravity using Artemis's
  canonical action server tools (click, click_sequence, observe_screen,
  drag_and_drop, swipe, input_text, run_adb_shell) with integrated native
  Artemis trace recording (trace_start, trace_note, trace_stop, trace_inspect)
  instead of launching Artemis's internal LLM loop.
---

# Artemis Direct Device Control & Trace Recording

Use `artemis-direct` when you want to observe and drive the Android device step
by step yourself (without calling `mobile_run_task`) while recording a trace
compatible with Artemis Showcase UI / Admin Console and `mobile_inspect_trace`.

## Workflow

1. **Confirm target device**:
   - Call `list_devices` first if multiple devices may be attached; use
     `select_device(device_serial=...)` to pin a specific serial.
   - Avoid driving a device while `mobile_diagnose` reports an active
     `mobile_run_task` on that same serial.

2. **Start trace recording (when tracing/video is desired)**:
   - Call `trace_start(goal="...", device_serial="...", record_video=True)`.
   - While active, every `observe_screen` and device action (`click`,
     `click_sequence`, `swipe`, `input_text`, `run_adb_shell`, etc.) is recorded
     automatically into `traces/data_engine.db` and the session folder.

3. **Observe before acting**:
   - Call `observe_screen(include_image=True)` to receive the current screen
     image alongside the indexed UI element list (`[0]`, `[1]`, ...) and
     foreground `package`/`activity`.

4. **Act using normalized coordinates (`0..1000`)**:
   - All spatial parameters (`target`, `start`, `end`, `points`) use normalized
     `0..1000` coordinates (not raw pixels).
   - Use `click_sequence` for rapid consecutive taps on transient UI,
     `drag_and_hold` + `release_drag_and_hold` (or `drag_and_drop`) for drags,
     and `run_adb_shell` for lightweight state/precondition checks.
   - Call `trace_note(text="...", passed=True|False)` to log verification
     checkpoints and assertions.

5. **Stop and inspect the trace**:
   - Call `trace_stop(status="completed", explanation="...")` when finished.
     This finalizes video, `steps.json`, `run_outcome.json`, `notes/`,
     `replay/`, and renames the folder with `_PASS_` / `_FAIL_` so it renders
     identically in the Artemis Web UI.
   - Use `trace_list` / `trace_inspect` (or `mobile_inspect_trace`) to review.

# Artemis Direct (Workspace Plugin)

Antigravity workspace plugin that exposes Artemis's canonical device actions
(`observe_screen`, `click`, `click_sequence`, `swipe`, `input_text`,
`drag_and_drop`, `run_adb_shell`, etc.) and native trace recording
(`trace_start`, `trace_note`, `trace_stop`, `trace_inspect`) directly to the
IDE agent—without launching Artemis's internal LLM loop.

## Prerequisites for Developers

1. Install project dependencies from the repository root:
   ```bash
   uv sync
   ```
2. Ensure `adb` is available on `PATH` and an authorized Android device (or
   emulator) is connected (`adb devices -l`).
3. *(Optional, for video recording)* Ensure `scrcpy` and `ffmpeg` are installed
   on `PATH`.
4. Open this repository in Antigravity and make sure the `artemis-direct`
   plugin/MCP server is enabled in **Additional Options (...) > MCP Servers**.

## Example Prompt

> Using `@artemis-direct` (without calling `mobile_run_task`), start a trace
> with `trace_start`, run the following task on the connected device, and finish
> with `trace_stop`: ...

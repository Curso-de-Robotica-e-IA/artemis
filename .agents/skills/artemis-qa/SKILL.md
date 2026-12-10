---
name: artemis-qa
description: >-
  Use this skill when performing quality assurance (QA), pre-PR or release
  readiness verification, CI pipeline validation, change-completeness and orphan
  audits for additions or removals, wheel/resource packaging checks, Showcase UI
  sync checks, environment diagnostics via artemis doctor, or auditing live
  Android execution traces in ARTEMIS.
---

# ARTEMIS QA & Release Gatekeeper Runbook (`artemis-qa`)

Follow this end-to-end verification protocol to audit code quality, architectural invariants, addition/removal completeness, packaging integrity, and live execution traces in **ARTEMIS**.

---

## Gate 1: Static Analysis, Supply Chain & Quality Ratchet

Run every check enforced by `.github/workflows/ci.yml` in sequence. All commands must exit `0`:

```powershell
# 1. Verify all locked dependencies come strictly from public PyPI
python scripts/check_dependency_sources.py

# 2. Check formatting (line-length 100, double quotes)
uv run ruff format --check .

# 3. Check linting & absolute import rules (E, F, TID, UP)
uv run ruff check .

# 4. Enforce exception-handler and type-ignore debt ratchet
uv run python scripts/quality_ratchet.py

# 5. Type-check protected core modules
uv run pyright --project pyright-core.json
```

---

## Gate 2: Hermetic Test Suite, Contracts, Coverage & Frontend Specs

Verify the deterministic Python suites (`>= 60%` branch/line coverage across `artemis/` and `third_party/`) and, when `apps/showcase_ui/` changed, Angular unit tests:

```powershell
# 1. Full deterministic test suite with coverage gate
uv run pytest tests/unit tests/tools packages/artemis-client/tests -q --cov=artemis --cov=third_party --cov-fail-under=60

# 2. Verify safe collection of all integration/e2e/device test files without hardware
uv run pytest tests --collect-only -q
```

If `apps/showcase_ui/` was modified:
```powershell
npm --prefix apps/showcase_ui test
npm --prefix apps/showcase_ui run build
```

---

## Gate 3: Packaging, Bundled Resources & Entrypoints

Verify that runtime defaults, bundled UI assets, and CLI/server entrypoints remain clean and release-ready:

```powershell
# 1. Run packaging resource and install-path contract tests
uv run pytest tests/unit/test_packaging_resources.py tests/unit/test_install_paths.py

# 2. Verify CLI entrypoints respond cleanly
uv run artemis --version
uv run artemis --help
```

Also verify:
- `artemis/resources/config/artemis.jsonc` matches structural schema changes in `config/artemis.jsonc` and contains **no** leaked local developer overrides (e.g., local Ollama endpoints/models or `image_max_dim: 0`).
- `artemis/resources/showcase_ui/` is synced whenever `apps/showcase_ui/` changes, and no `node_modules/` directories are tracked in git or packaged.
- `apps.admin_console.server:main` (`artemis-admin`) and `mcp_server` import cleanly.

---

## Gate 4: Change Completeness & Orphan Audit (Additions & Removals)

Audit the git diff against the coupling matrix in `.agents/skills/artemis-repo-map/SKILL.md`:

- **For Additions / Modifications**:
  - Device actions updated across `artemis/mcp/action_specs.py`, `action_manifest.py`, `action_names.py`, `action_executor.py`, actuators, prompts, `prompt_assembly.py`, and `tests/fixtures/action_surfaces/*.json`.
  - Pro graph state changes declared in `artemis/graph/state.py` + `artemis/graph/visibility.py` (`NODE_VISIBILITY`) + `strict_state(...)`.
  - New config keys / env vars mirrored in `artemis/config/`, `.env.example`, and both `artemis.jsonc` files.
  - New MCP server tools/notifiers documented in `mcp_server/rules.md` and `mcp_server/README.md`.
- **For Removals / Renames / Moves**:
  - Zero dangling imports or string references across `artemis/`, `apps/`, `mcp_server/`, `packages/`, `scripts/`, `tests/`, `config/`, `pyproject.toml`, `pyright-core.json`, and `Makefile`.
  - Zero dead tool mentions in `artemis/agents/operator/operator.json`, `artemis/agents/flash/flash_runner.md`, or `artemis/agents/validator/pixel_safety_net.md`.
  - Zero ghost fields in `NODE_VISIBILITY`; zero stale entries in `pyright-core.json`.
  - `.quality-baseline.json` lowered if deleted/refactored code reduced `broad_exception_handlers` or `type_ignore_comments`.
  - Pinned fixtures in `tests/fixtures/action_surfaces/` regenerated and obsolete tests removed.

---

## Gate 5: Environment Diagnostics & Live Device Trace Audit

When verifying runtime behavior or diagnosing execution issues on an Android device or emulator:

1. **Toolchain & Device Readiness**:
   ```powershell
   uv run artemis doctor
   uv run artemis helper status
   ```
   (Or invoke MCP `mobile_diagnose` when running inside an IDE session.)
2. **Live Smoke Execution (if an unlocked Android device/emulator is attached)**:
   ```powershell
   uv run artemis run "Open Settings and check Battery level" --profile flash --max-steps 5
   ```
3. **Trace Inspection (`traces/<session_id>/` via `uv run artemis trace list` / `view`)**:
   - `status.json`: check `status`, `hierarchy_backend` (`helper` vs fallback `uiautomator`), `hierarchy_backend_note`, and `token_meter` usage/cache hits.
   - `steps.json`: verify `coordinates` (`0..1000` normalized) vs `pixel_coordinates` against native screen `width`/`height`, `last_execution_result`, and `open_incident` / `last_closed_incident`.
   - Pro runs (`run_outcome.json`, `check_ledger.jsonl`, `recording.json`): verify Checker verdicts settled cleanly before `exit_settlement`.

---

## QA Sign-Off Report Template

Conclude every full QA audit with this structured summary table:

| Gate | Check | Status (`PASS`/`FAIL`/`SKIP`) | Details / Metrics |
| :--- | :--- | :---: | :--- |
| **Gate 1** | Supply Chain (`check_dependency_sources.py`) | | |
| **Gate 1** | Ruff Format & Lint (`TID` absolute imports) | | |
| **Gate 1** | Quality Ratchet (`.quality-baseline.json`) | | `broad_exception_handlers`, `type_ignore_comments` |
| **Gate 1** | Pyright Core (`pyright-core.json`) | | |
| **Gate 2** | Hermetic Tests, Coverage (`>= 60%`) & Frontend | | Total passed, coverage `%` |
| **Gate 3** | Packaging, Bundled Resources & Entrypoints | | |
| **Gate 4** | Addition / Removal Completeness & Orphan Audit | | |
| **Gate 5** | `artemis doctor` & Live Trace Audit | | Device status / Session ID |

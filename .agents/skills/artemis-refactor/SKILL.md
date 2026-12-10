---
name: artemis-refactor
description: >-
  Use this skill when refactoring code, safely deleting or relocating modules,
  paying down broad exception handlers or type-ignore comments in
  .quality-baseline.json, expanding or updating pyright-core.json, tightening
  LangGraph visibility, or maintaining boundaries across artemis/,
  artemis/runtime/, apps/, packages/, and third_party/mobile_use/.
---

# ARTEMIS Refactor & Cleanup Runbook (`artemis-refactor`)

Follow this runbook to execute behavior-preserving refactorings, safe module deletions or moves, boundary decoupling, and technical debt paydown in **ARTEMIS**.

---

## 1. Quality Debt Ratchet (`.quality-baseline.json`)

`scripts/quality_ratchet.py` scans all `.py` files under `artemis/` and `third_party/` for three metrics tracked in `.quality-baseline.json`:
- `broad_exception_handlers`: `except Exception:`, `except BaseException:`, or bare `except:`
- `silent_broad_exception_handlers`: `except Exception: pass` (must always be `0`)
- `type_ignore_comments`: `# type: ignore`

### Ratchet Workflow
1. **Measure Current Debt**:
   ```powershell
   uv run python scripts/quality_ratchet.py --print-current
   ```
2. **Narrow Exception Handlers**:
   - Replace `except Exception:` with specific tuples matching the call site:
     - File / OS / network / ADB I/O: `(OSError, TimeoutError, RuntimeError, ValueError)`
     - JSON / Pydantic parsing: `(json.JSONDecodeError, ValidationError, ValueError, KeyError, TypeError)`
     - Async cancellation: let `asyncio.CancelledError` propagate or handle it explicitly first.
   - Never leave a broad handler with only `pass`; log intentionally at `logger.debug(...)` or `logger.warning(...)`.
3. **Eliminate `# type: ignore` Comments**:
   - Replace with type narrowing (`isinstance`, explicit `None` checks), `typing.cast`, `Protocol`, or complete annotations.
4. **Lock In Improvements (Including Deletions)**:
   - Whenever refactoring **or deleting obsolete modules** reduces any metric below `.quality-baseline.json`, **lower `.quality-baseline.json` in the same commit** so debt cannot creep back.

---

## 2. Protected Typecheck Coverage (`pyright-core.json`)

1. **Check Candidate Modules**:
   ```powershell
   uv run pyright artemis/<path_to_module>.py
   ```
2. **Fix Type Issues**:
   - Use Python 3.12+ syntax (`list[str]`, `dict[str, Any]`, `X | None` instead of `Optional[X]`).
   - Annotate Pydantic models, dataclasses, and public helpers cleanly.
3. **Promote, Rename, or Remove Entries**:
   - Add clean modules to `"include"` in `pyright-core.json`.
   - Whenever renaming, moving, or deleting a module listed in `pyright-core.json`, update or remove its entry in the same change and verify:
     ```powershell
     uv run pyright --project pyright-core.json
     ```

---

## 3. Architectural Boundaries

1. **`artemis/` <-> `third_party/mobile_use/`**:
   - `tests/unit/test_third_party_boundary.py` AST-scans every `.py` file across both roots.
   - Never import private segments (`_helper`) across the boundary; promote shared helpers to public names and export in `__all__`.
   - Moving a module from `artemis/` to `third_party/mobile_use/` requires registering its old dotted path in `LEGACY_MODULES` inside `artemis/_legacy_imports.py`.
   - First-party files under `artemis/`, `tests/`, and `scripts/` must carry the Google LLC Apache 2.0 header and never include `"derived from"`, `"originally from"`, or `"minitap"` in the leading comment block.
2. **`artemis/runtime/` Neutral Base Layer**:
   - Shared across `artemis/`, `apps/admin_console/`, and `mcp_server/` (trace store, device locks/pool, daemon client, GPU queue, server lifecycle). Keep `artemis/runtime/` free of imports from `apps/` or `mcp_server/`.
3. **`packages/artemis-client/` Zero-Dependency Boundary**:
   - Must never import `artemis`, `apps`, `mcp_server`, ADB, or LLM libraries (`packages/artemis-client/DESIGN.md`).
4. **`apps/admin_console/` Security Boundary**:
   - Preserve `SameOriginBoundaryMiddleware` (`apps/admin_console/core/security.py`) when reorganizing routers, middleware, or services.

---

## 4. Safe Deletion, Renaming & State Tightening

- **Full-Repo Sweep Before Deletion**: Before removing or renaming any module, class, tool, CLI command, API route, or config key, grep across `artemis/`, `apps/`, `mcp_server/`, `packages/`, `scripts/`, `tests/`, `config/`, `pyproject.toml`, `pyright-core.json`, and `Makefile`.
- **Ban Relative Imports (`TID`)**: Convert any `from .module import X` or `from ..sub import Y` to absolute imports (`from artemis...`).
- **State Tightening (`artemis/graph/visibility.py` & `artemis/graph/state.py`)**:
  - When refactoring a graph node in `artemis/agents/` or `artemis/graph/`, remove any `NODE_VISIBILITY[node].reads` or `writes` entries no longer accessed, and drop unused `State` fields only after clearing all references.

---

## 5. Refactor Verification Checklist

Run the full verification suite after every refactoring or cleanup batch:

```powershell
uv run ruff format --check .
uv run ruff check .
uv run python scripts/quality_ratchet.py
uv run pyright --project pyright-core.json
uv run pytest tests/unit tests/tools packages/artemis-client/tests
```

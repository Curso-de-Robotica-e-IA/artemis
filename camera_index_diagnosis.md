# Physical Camera Index Diagnosis (`PHYSICAL_CAMERA_INDEX=1`)

## 1. Executive Summary

- **No hardcoded `cv2.VideoCapture(0)` exists anywhere in the repository**, and **`.env` parsing works cleanly in a fresh process**: in [`artemis/config/settings.py`](artemis/config/settings.py) and [`artemis/interfaces/touch_api/server.py`](artemis/interfaces/touch_api/server.py), `USE_PHYSICAL_CAMERA='true'` and `PHYSICAL_CAMERA_INDEX='1'` resolve to `settings.USE_PHYSICAL_CAMERA == True`, `settings.PHYSICAL_CAMERA_INDEX == 1`, `server._use_physical_camera() == True`, and `server._physical_camera_index() == 1`.
- **Windows 11 OS & OpenCV 5.0.0 hardware enumeration matches `.env`**: both DirectShow (`CAP_DSHOW`), Media Foundation (`CAP_MSMF`), and OpenCV `DEFAULT` (`MSMF`) map **`index 0` -> `Integrated Camera`** (`VID_04F2&PID_B725`, max `1280x720`) and **`index 1` -> `PC Camera`** (`VID_1BCF&PID_0C15`, external Sunplus SPCA2650 USB webcam, max `2560x1440`). An in-process ASGI probe of the current working-tree `server.app` returned `200 OK` on all 5 consecutive `GET /screenshot` requests from `index 1` (`PC Camera`, MAD `0.85–1.63` vs `cam1`, MAD `55.00–55.38` vs `cam0`).
- **Why camera `0` was captured instead of camera `1`**:
  1. **Primary Root Cause — Stale Touch API process / missing `.env` hot-reload in committed `HEAD` (`53cecc53` / `4df41d7d`)**: Committed `HEAD` loads `.env` only once at import time (`settings.py:82`, `load_dotenv(..., override=False)`) and once in `main()` (`server.py:730`, bypassed when launched via `uvicorn artemis.interfaces.touch_api.server:app`). Any Touch API server started while `PHYSICAL_CAMERA_INDEX` was `0` (or unset) stayed pinned on index `0` after `.env` was updated to `1`. Trace forensics from `2026-11-19` confirm this progression (`web_1795117045` captured camera `0`; after restarting/editing, `web_1795117181` hit index `1` on single-read `CAP_MSMF`; after uncommitted working-tree patches to `settings.py` and `server.py`, `web_1795118722` captured the smartphone screen from index `1` at step 3). Currently **no Touch API server is listening on port `8001`**, and the local hot-reload + `CAP_DSHOW` patch remains **uncommitted**.
  2. **Secondary Code Bug (Still Present in Uncommitted Working Tree) — `PROCESS_ENV_KEYS` Subprocess & Shell Shadowing**: [`artemis/config/settings.py:79`](artemis/config/settings.py#L79) snapshots `PROCESS_ENV_KEYS = frozenset(os.environ.keys())` before `_load_dotenv_candidates()`, and [`artemis/interfaces/touch_api/server.py:325`](artemis/interfaces/touch_api/server.py#L325) skips any key in `PROCESS_ENV_KEYS` during `.env` hot-reload. If a shell exports `PHYSICAL_CAMERA_INDEX=0`, **or** if any parent Python process imports `artemis.config.settings` (populating `os.environ` from `.env`) and spawns a child worker (such as `uvicorn --reload` or a wrapper launcher), the child records `PHYSICAL_CAMERA_INDEX` inside `PROCESS_ENV_KEYS` and ignores all subsequent `.env` edits.
  3. **Secondary Hot-Reload & Config Consistency Gaps (Uncommitted Working Tree)**:
     - `_camera_dotenv_candidates()` (`server.py:268`) checks only `(Path.cwd() / ".env", get_env_file())` and omits `GLOBAL_APP_DIR / ".env"` (unlike `settings.py:64`); starting from another working directory that contains a `.env` also shadows `ROOT_DIR / ".env"`.
     - `_refresh_camera_env_from_dotenv()` (`server.py:324-338`) updates `os.environ` on `.env` changes without updating `settings.USE_PHYSICAL_CAMERA` / `settings.PHYSICAL_CAMERA_INDEX` for non-empty values.
  4. **Windows Hardware Indexing & Capture Reliability Risks**:
     - `Get-PnpDevice` shows a previously attached `Logitech BRIO` (`Status: Unknown`) alongside `Integrated Camera` and `PC Camera`. USB/virtual/IR camera plug-unplug events can shift integer indices, and blind `CAP_DSHOW -> CAP_MSMF` fallback with the same integer index (`server.py:374-441`) can open the wrong camera if the two Windows stacks order devices differently.
     - Per-request `VideoCapture` open/close churn failed on 8 of 9 steps in trace `web_1795118722`, and [`artemis/drivers/android/adb_driver.py:179-182`](artemis/drivers/android/adb_driver.py#L179-L182) masked those HTTP 500 errors by emitting a 1×1 solid-green placeholder PNG.

---

## 2. Root Cause Analysis

### A. Committed `HEAD` (`53cecc53` / `4df41d7d`): One-Shot `.env` Loading & No Hot-Reload
1. At `HEAD` (`4df41d7d`), `artemis/config/settings.py` loads `.env` only once during module import via `_load_dotenv_candidates()` (`override=False`).
2. `artemis/interfaces/touch_api/server.py` had no `_refresh_camera_env_from_dotenv()` mechanism. Its `main()` only called `load_dotenv(dotenv_path=cwd_env, override=False)` once before `uvicorn.run(app, ...)` — and running `uv run uvicorn artemis.interfaces.touch_api.server:app` skipped `main()` entirely.
3. Because `load_dotenv(..., override=False)` never overwrites existing `os.environ` keys and `server.py` never re-read `.env`, a long-lived Touch API server kept using `PHYSICAL_CAMERA_INDEX=0` even after `.env` was edited to `PHYSICAL_CAMERA_INDEX=1`.
4. Additionally, `HEAD` `server.py:298-303` used bare `cv2.VideoCapture(camera_index)` (which defaults to `CAP_MSMF` on Windows) with a single `cap.read()` call and no backend fallback or warmup retries.

### B. Uncommitted Working Tree: `PROCESS_ENV_KEYS` Subprocess & Shell Shadowing
To enable hot-reloading without restarting `uvicorn`, the uncommitted working tree added `PROCESS_ENV_KEYS` (`settings.py:79`) and `_refresh_camera_env_from_dotenv()` (`server.py:301-338`). However, this introduces a subtle inheritance trap plus two reload inconsistencies:
1. **Child-process `PROCESS_ENV_KEYS` poisoning**: When a parent Python process imports `artemis.config.settings`, `_load_dotenv_candidates()` injects `.env` keys (`USE_PHYSICAL_CAMERA`, `PHYSICAL_CAMERA_INDEX`) into `os.environ`. If that parent then spawns a child process (e.g., `uvicorn --reload`, subprocess workers, or Python test/CLI wrappers), the child inherits those keys in `os.environ` *before* importing `settings.py`, so `PROCESS_ENV_KEYS` inside the child marks `.env`-originated keys as immutable process overrides (`if key in PROCESS_ENV_KEYS: continue` at `server.py:325-326`).
2. **Silent shell/CWD shadowing**: If `PHYSICAL_CAMERA_INDEX=0` exists in the launching shell or in a `.env` file inside a different working directory (`Path.cwd() / ".env"`), `load_dotenv(..., override=False)` and `_camera_dotenv_candidates()` silently prefer it over `ROOT_DIR / ".env"` with no diagnostic log or `/health` visibility.
3. **Partial `settings` sync & missing `GLOBAL_APP_DIR` candidate**: `_camera_dotenv_candidates()` (`server.py:268`) omits `GLOBAL_APP_DIR / ".env"` (present in `settings.py:64`), and `_refresh_camera_env_from_dotenv()` only resets `settings.*` on empty/deleted keys (`server.py:330-338`), leaving the `settings` singleton stale for non-empty updates.

### C. Windows Hardware Indexing, Cross-Backend Fallback & Capture Churn
1. **Volatile integer indices**: `Get-PnpDevice` reveals a historical `Logitech BRIO` entry (`Status: Unknown`) in addition to the active `Integrated Camera` and `PC Camera`. Any change in USB port/hub or active virtual/IR cameras shifts OpenCV numeric indices.
2. **Blind cross-backend index assumption**: `_camera_capture_backends()` (`server.py:374-384`) tries `CAP_DSHOW` then `CAP_MSMF` with the *same integer* `camera_index`. Today both backends happen to agree (`0 = Integrated Camera`, `1 = PC Camera`), but DirectShow and Media Foundation enumerate devices via separate Windows subsystems and do not guarantee identical index ordering across reboots or driver updates.
3. **Cold open/close failures masked as green frames**: Opening and closing the UVC stream on every `GET /screenshot` request caused intermittent frame-read failures (`HTTP 500`) in 8 out of 9 steps of trace `web_1795118722`, and `artemis/drivers/android/adb_driver.py:179-182` silently substituted a `1x1` green PNG instead of aborting or flagging the broken observation.

---

## 3. Evidence

### 3.1 Code Audit Snippets

#### Settings Loading & Parsing (`artemis/config/settings.py`)
Lines `58-82` (`PROCESS_ENV_KEYS` snapshot and `.env` candidate loading):
```python
def _load_dotenv_candidates() -> None:
    """Load .env files without overriding explicit process environment variables.

    Precedence: process env > CWD .env > canonical .env > global app .env.
    """
    seen: set[Path] = set()
    for candidate in (Path.cwd() / ".env", get_env_file(), GLOBAL_APP_DIR / ".env"):
        if not _safe_is_file(candidate):
            continue
        ...
        load_dotenv(dotenv_path=candidate, override=False, verbose=True)


# Keys already present in the process environment before loading .env files, so
# explicit process/CLI overrides retain precedence even if .env is reloaded later.
PROCESS_ENV_KEYS: frozenset[str] = frozenset(os.environ.keys())

# Installed wheels load .env from the user directory, outside site-packages.
_load_dotenv_candidates()
```

Lines `178-218` and `327` (no `env_prefix`; valid int/bool validators handle quotes and strings cleanly):
```python
    USE_PHYSICAL_CAMERA: bool = Field(default=False, ...)

    @field_validator("USE_PHYSICAL_CAMERA", mode="before")
    @classmethod
    def _parse_use_physical_camera(cls, v: object) -> bool:
        ...
        return str(v).strip().strip("\"'").lower() in ("true", "1", "yes", "on")

    PHYSICAL_CAMERA_INDEX: int = Field(default=0, ge=0, ...)

    @field_validator("PHYSICAL_CAMERA_INDEX", mode="before")
    @classmethod
    def _parse_physical_camera_index(cls, v: object) -> int:
        ...
        cleaned = str(v).strip().strip("\"'")
        if not cleaned:
            return 0
        return int(cleaned)
    ...
    model_config = {"env_file": ".env", "extra": "ignore"}
```

#### Committed `HEAD` (`4df41d7d` / `53cecc53`) vs. Uncommitted Working Tree (`artemis/interfaces/touch_api/server.py`)
At `HEAD`, `server.py:257-303` had no `.env` hot-reload and used bare `cv2.VideoCapture(camera_index)`:
```python
def _physical_camera_index() -> int:
    raw = os.environ.get("PHYSICAL_CAMERA_INDEX")
    ...
    index = int(getattr(settings, "PHYSICAL_CAMERA_INDEX", 0))
    return index

def _capture_camera_frame_sync(camera_index: int = 0) -> tuple[bytes, tuple[int, int] | None]:
    ...
    cap = cv2.VideoCapture(camera_index)
    if cap is None or not cap.isOpened():
        raise RuntimeError(...)
    ret, frame = cap.read()
```

In the uncommitted working tree, `server.py:264-371` adds hot-reload (still blocked by `PROCESS_ENV_KEYS`), `server.py:374-441` adds `CAP_DSHOW -> CAP_MSMF` retries, and `server.py:625-638` passes the resolved index through to capture:
```python
def _camera_dotenv_candidates() -> list[Path]:
    """Returns unique candidate ``.env`` paths in precedence order (highest first)."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for raw_path in (Path.cwd() / ".env", get_env_file()):
        ...

def _refresh_camera_env_from_dotenv() -> None:
    ...
        for key in _CAMERA_ENV_KEYS:
            if key in PROCESS_ENV_KEYS:
                continue
            if key in merged:
                os.environ[key] = merged[key]
                _DOTENV_LOADED_CAMERA_KEYS.add(key)
                if key == "PHYSICAL_CAMERA_INDEX" and not merged[key].strip().strip("\"'"):
                    settings.PHYSICAL_CAMERA_INDEX = 0
            elif key in _DOTENV_LOADED_CAMERA_KEYS:
                os.environ.pop(key, None)
                ...

def _physical_camera_index() -> int:
    _refresh_camera_env_from_dotenv()
    raw = os.environ.get("PHYSICAL_CAMERA_INDEX")
    if raw is not None:
        cleaned = raw.strip().strip("\"'")
        if cleaned:
            index = int(cleaned)
            ...
            return index
    index = int(getattr(settings, "PHYSICAL_CAMERA_INDEX", 0))
    ...
    return index
```

```python
# screenshot_endpoint (server.py:625-628)
if _use_physical_camera():
    camera_index = _physical_camera_index()
    raw_bytes, dims = await _capture_camera_screenshot(camera_index=camera_index)
```

`git grep` across `artemis/`, `third_party/`, `config/`, and `scripts/` confirmed **zero hardcoded `cv2.VideoCapture(0)` calls** (`artemis/utils/video.py:605, 660` only call `cv2.VideoCapture(str(video_path))` on recorded video files).

#### Silent Placeholder Fallback in Client Driver (`artemis/drivers/android/adb_driver.py:135-143, 179-182`)
```python
http_shot = await fetch_http_screenshot()
if http_shot is not None:
    screenshot_base64 = http_shot.image_base64
    screenshot_bytes = http_shot.image_bytes
...
if not screenshot_base64 or not isinstance(screenshot_base64, str):
    # Fallback for headless testing environments when the Touch API is unavailable
    screenshot_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    screenshot_bytes = base64.b64decode(screenshot_base64)
```

---

### 3.2 Runtime Environment, Git State & Process Check

- **Git branch & uncommitted state**: Branch `feat/rota-screenshot` (`HEAD` at `4df41d7d`, ahead of `origin/feat/rota-screenshot` by 2 commits). Modified uncommitted files:
  - `artemis/config/settings.py` (mtime `2026-11-19 16:54:10`)
  - `artemis/interfaces/touch_api/server.py` (mtime `2026-11-19 17:02:12`)
  - `tests/unit/mcp/test_http_touch_actuator.py`
  - `teste.md` (deleted)
- **`.env` inspection (`C:\Users\rvtc\Documents\dev\artemis\.env`, mtime `2026-11-19 16:43:19`, `BOM present: False`)**:
  - `L22: VISION_ONLY_MODE='true'`
  - `L25: USE_PHYSICAL_CAMERA='true'`
  - `L27: PHYSICAL_CAMERA_INDEX='1'`
  - `ARTEMIS_ACTUATOR_BACKEND` and `ARTEMIS_TOUCH_API_URL` are unset (defaulting to `"adb"` and `"http://127.0.0.1:8001"`).
  - `C:\Users\rvtc\AppData\Local\Artemis\.env` does not exist (`exists=False`).
- **Windows Process / User / Machine Environment Variables**: Neither `USE_PHYSICAL_CAMERA` nor `PHYSICAL_CAMERA_INDEX` is defined in User or Machine registry env vars or the current PowerShell process env.
- **Fresh-process runtime evaluation**:
  ```text
  CWD: C:\Users\rvtc\Documents\dev\artemis
  ROOT_DIR: C:\Users\rvtc\Documents\dev\artemis
  get_env_file: C:\Users\rvtc\Documents\dev\artemis\.env
  GLOBAL_APP_DIR: C:\Users\rvtc\AppData\Local\Artemis
  os.environ: {'USE_PHYSICAL_CAMERA': 'true', 'PHYSICAL_CAMERA_INDEX': '1', 'ARTEMIS_ACTUATOR_BACKEND': None, 'ARTEMIS_TOUCH_API_URL': None}
  in PROCESS_ENV_KEYS: {'USE_PHYSICAL_CAMERA': False, 'PHYSICAL_CAMERA_INDEX': False}
  settings: True 1 adb http://127.0.0.1:8001
  server funcs: True 1
  ```
- **Empirical reproduction of `PROCESS_ENV_KEYS` child-process inheritance bug**:
  ```text
  Parent in PROCESS_ENV_KEYS: {'USE_PHYSICAL_CAMERA': False, 'PHYSICAL_CAMERA_INDEX': False}
  Parent os.environ[PHYSICAL_CAMERA_INDEX]: 1
  Child PROCESS_ENV_KEYS + os.environ: {'PHYSICAL_CAMERA_INDEX': (True, '1'), 'USE_PHYSICAL_CAMERA': (True, 'true')}
  ```
- **Active network ports & Python processes**: `Get-NetTCPConnection -LocalPort 8001,8000` returned **no active listeners** (Touch API server is not currently running). Only `python.exe -m mcp_server` (PIDs `10796`, `20004`) was running.

---

### 3.3 Trace Forensics (`traces/`, `2026-11-19`)

| Timestamp (`2026-11-19`) | Trace / File | Captured Image / HTTP Result | Observed Evidence |
| :--- | :--- | :--- | :--- |
| `16:07:16` / `16:25:18` | `web_1795115233` / `web_1795116316` | `1080x2400 PNG` (`HTTP 200`) | ADB `screencap` mode (`USE_PHYSICAL_CAMERA=false`). |
| `16:37:28` | `web_1795117045` | `640x480 JPEG`, `mean=130.7–139.7` (`HTTP 200`) | **Built-in camera (index `0`)**: VLM `steps.json` saw *"two men in an office setting with a red wall"* / *"person wearing glasses and a blue hoodie"*. |
| `16:39:44` | `web_1795117181` | `HTTP 500` | `Failed to capture frame from physical camera (index 1); the camera may be disconnected or busy.` (old `HEAD` single-read error). |
| `16:41:16` | `web_1795117273` | `HTTP 500` | `Physical camera (index 2) is disconnected, unavailable, or busy.` |
| `16:43:19` – `17:02:12` | `.env`, `settings.py`, `server.py` | Local edits (uncommitted) | `.env` set to `PHYSICAL_CAMERA_INDEX='1'`; `server.py` patched with hot-reload + `DSHOW -> MSMF` retries. |
| `17:05:25` | `web_1795118722` | Step 3: `640x480 JPEG` (`HTTP 200`); Steps 1–2, 4–9: `1x1 PNG` (`HTTP 500`) | Step 3 captured the **Android home screen via USB camera (index `1`)** (`"Thu, Nov 19"`, `"05:06"`, Settings/Messages/Chrome). Steps 1–2 and 4–9 failed with `Physical camera (index 1) opened but failed to capture a frame (tried backends: DSHOW, MSMF)...` and fell back to `1x1` solid-green placeholder PNGs in `adb_driver.py`. |

---

### 3.4 OS & OpenCV Camera Enumeration Output

**Host Environment**: `Windows-11-10.0.26200-SP0`, `sys.platform == 'win32'`, Python `.venv\Scripts\python.exe`, OpenCV `5.0.0` (native Windows; WSL not in use).

#### Windows PnP Devices (`Get-PnpDevice -Class Camera,Image`)
| Status | Class | FriendlyName | InstanceId |
| :--- | :--- | :--- | :--- |
| `OK` | `Camera` | `PC Camera` | `USB\VID_1BCF&PID_0C15&MI_00\6&1C7109CC&0&0000` |
| `Unknown` | `Image` | `Logitech BRIO` | `USB\VID_046D&PID_085E&MI_00\7&21055B0B&0&0000` |
| `OK` | `Camera` | `Integrated Camera` | `USB\VID_04F2&PID_B725&MI_00\6&2F2184DE&0&0000` |

#### DirectShow (`ffmpeg -list_devices true -f dshow -i dummy`) & Media Foundation (`MFEnumDeviceSources`)
```text
# DirectShow video devices (ffmpeg)
[in#0] "Integrated Camera" (video)
[in#0]   Alternative name "@device_pnp_\\?\usb#vid_04f2&pid_b725&mi_00#6&2f2184de&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
[in#0] "PC Camera" (video)
[in#0]   Alternative name "@device_pnp_\\?\usb#vid_1bcf&pid_0c15&mi_00#6&1c7109cc&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"

# Media Foundation devices (MFEnumDeviceSources)
MFEnumDeviceSources hr: 0x0 count: 2
MSMF[0]: h1=0x0 name='Integrated Camera' h2=0x0 symlink='\\?\usb#vid_04f2&pid_b725&mi_00#6&2f2184de&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global'
MSMF[1]: h1=0x0 name='PC Camera' h2=0x0 symlink='\\?\usb#vid_1bcf&pid_0c15&mi_00#6&1c7109cc&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global'
```

- DirectShow capabilities (`ffmpeg -list_options`): `Integrated Camera` tops out at **`1280x720`** (MJPEG/YUYV); `PC Camera` supports **`1920x1080`** and **`2560x1440`** (MJPEG/YUYV).

#### OpenCV 5.0.0 Live Enumeration (`indices 0..4`)
```text
backend=DEFAULT   idx=0 opened=True  api=MSMF   wh_fps=(640.0, 480.0, 30.0) dt=1.884s frame=shape=(480, 640, 3) mean=0.7 std=0.9
backend=DEFAULT   idx=1 opened=True  api=MSMF   wh_fps=(640.0, 480.0, 30.0) dt=1.297s frame=shape=(480, 640, 3) mean=77.7 std=47.8
backend=DEFAULT   idx=2 opened=False api=None   wh_fps=None dt=0.034s frame=None
backend=CAP_DSHOW idx=0 opened=True  api=DSHOW  wh_fps=(640.0, 480.0, -1.0) dt=0.706s frame=shape=(480, 640, 3) mean=1.4 std=1.1
backend=CAP_DSHOW idx=1 opened=True  api=DSHOW  wh_fps=(640.0, 480.0, -1.0) dt=0.617s frame=shape=(480, 640, 3) mean=79.1 std=50.0
backend=CAP_DSHOW idx=2 opened=False api=None   wh_fps=None dt=0.001s frame=None
backend=CAP_MSMF  idx=0 opened=True  api=MSMF   wh_fps=(640.0, 480.0, 30.0) dt=1.872s frame=shape=(480, 640, 3) mean=8.7 std=1.0
backend=CAP_MSMF  idx=1 opened=True  api=MSMF   wh_fps=(640.0, 480.0, 30.0) dt=1.338s frame=shape=(480, 640, 3) mean=78.1 std=47.6
backend=CAP_MSMF  idx=2 opened=False api=None   wh_fps=None dt=0.027s frame=None
```

Resolution fingerprint confirms hardware identity across all backends (`idx=0` capped at `1280x720`; `idx=1` supports `1920x1080` and `2560x1440`), and cross-frame grayscale MAD separates the two streams cleanly (`idx=0` vs `idx=1`: MAD `68.51–76.80`; same index across `DSHOW`/`MSMF`: MAD `1.01–8.06`).

#### In-Process Touch API ASGI Probe (`artemis.interfaces.touch_api.server:app`)
```text
HEALTH: 200 {'status': 'ok', 'service': 'artemis-touch-api', 'device': None, 'screenshot_source': 'physical_camera', 'physical_camera_index': 1}
SHOT 1: status=200 dt=0.634s msg='Captured physical camera screenshot (640x480, index 1).' shape=(480, 640, 3) mean=79.0 std=49.8 mad_vs_cam0=55.38 mad_vs_cam1=1.20
SHOT 2: status=200 dt=0.599s msg='Captured physical camera screenshot (640x480, index 1).' shape=(480, 640, 3) mean=78.8 std=49.8 mad_vs_cam0=55.21 mad_vs_cam1=1.63
SHOT 3: status=200 dt=0.596s msg='Captured physical camera screenshot (640x480, index 1).' shape=(480, 640, 3) mean=78.6 std=49.9 mad_vs_cam0=55.05 mad_vs_cam1=0.99
SHOT 4: status=200 dt=0.612s msg='Captured physical camera screenshot (640x480, index 1).' shape=(480, 640, 3) mean=78.6 std=49.9 mad_vs_cam0=55.03 mad_vs_cam1=0.85
SHOT 5: status=200 dt=0.6s   msg='Captured physical camera screenshot (640x480, index 1).' shape=(480, 640, 3) mean=78.0 std=50.1 mad_vs_cam0=55.00 mad_vs_cam1=0.89
```

---

## 4. Recommended Fix

### Immediate Operational Verification (No Code Change Needed to Start Testing)
1. Confirm no stale Touch API server is running and start a fresh server from the repo root (so the working-tree fixes and `C:\Users\rvtc\Documents\dev\artemis\.env` are loaded):
   ```powershell
   uv run python -m artemis.interfaces.touch_api.server
   ```
2. Verify that neither your shell nor another `.env` overrides the setting (`Remove-Item Env:PHYSICAL_CAMERA_INDEX -ErrorAction SilentlyContinue`), then verify the live endpoint:
   ```powershell
   curl http://127.0.0.1:8001/health
   ```
   Expected fields: `"screenshot_source": "physical_camera"` and `"physical_camera_index": 1`.
3. Close any app that holds exclusive UVC access (Windows Camera, Teams, LogiTune, browser video tabs) before running tasks.

### Code Changes for Reliable `PHYSICAL_CAMERA_INDEX=1` Operation

1. **Fix `PROCESS_ENV_KEYS` inheritance and `.env` reload consistency (`artemis/config/settings.py` & `artemis/interfaces/touch_api/server.py`)**
   - In `settings.py`, record which keys were injected by `_load_dotenv_candidates()` (e.g., via an internal env marker such as `_ARTEMIS_DOTENV_INJECTED_KEYS`) rather than letting child processes (`uvicorn --reload` or subprocess launchers) misclassify inherited `.env` values as immutable `PROCESS_ENV_KEYS`.
   - Include `GLOBAL_APP_DIR / ".env"` in `_camera_dotenv_candidates()` (`server.py:268`) to match `settings.py:64`.
   - Sync `settings.USE_PHYSICAL_CAMERA` and `settings.PHYSICAL_CAMERA_INDEX` inside `_refresh_camera_env_from_dotenv()` for *all* reloaded values (not only empty/removed keys), and log a startup warning whenever an external process env variable overrides `.env`.

2. **Add deterministic Windows camera selection & observability (`artemis/config/settings.py` & `artemis/interfaces/touch_api/server.py`)**
   - Add optional settings `PHYSICAL_CAMERA_NAME: str | None` (e.g., `"PC Camera"`) and `PHYSICAL_CAMERA_BACKEND: Literal["auto", "dshow", "msmf"] = "auto"` so Windows hosts are immune to USB/virtual camera index shifts.
   - When `PHYSICAL_CAMERA_NAME` is set (or for logging/diagnostics), resolve the backend-specific index via Windows Media Foundation / DirectShow enumeration before opening, rather than blindly reusing the same integer index across `DSHOW -> MSMF`.
   - Include `physical_camera_backend` and `physical_camera_name` (when available) in startup logs and `GET /health`.

3. **Eliminate per-request USB capture churn & silent green-frame masking (`artemis/interfaces/touch_api/server.py` & `artemis/drivers/android/adb_driver.py`)**
   - Keep a thread-safe reusable `cv2.VideoCapture` handle in `server.py` (reopened if `camera_index` changes or a read fails, and released on ASGI shutdown) or discard 1–2 initial warmup frames to prevent USB camera open/close failures and exposure glitches like those observed in 8/9 steps of `web_1795118722`.
   - In `adb_driver.py:179-182`, avoid silently substituting the `1x1` green placeholder PNG when `USE_PHYSICAL_CAMERA` / HTTP Touch API returns an error during live runs (raise or surface the error clearly instead).

4. **Commit the verified working-tree fixes & tests** (`artemis/config/settings.py`, `artemis/interfaces/touch_api/server.py`, `tests/unit/mcp/test_http_touch_actuator.py`) alongside the follow-up changes above.

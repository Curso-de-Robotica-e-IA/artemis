# ArUco Perspective Correction & Screen Cropping Implementation

## 1. Overview

When `USE_PHYSICAL_CAMERA=true`, raw USB camera frames include the desk, mounting rig, and cables around the smartphone, causing VLM tap/swipe normalized coordinates (`0..1000`) to miss on-screen UI elements. This implementation adds **optional** ArUco-based perspective rectification (homography) and normalized inner-margin cropping to `GET /screenshot` in the Touch API server, while leaving both the raw physical camera mode (`USE_ARUCO_CROP=false`) and the ADB screencap path (`USE_PHYSICAL_CAMERA=false`) untouched.

---

## 2. Files Created & Modified

| File | Action | Responsibility |
| :--- | :--- | :--- |
| [artemis/interfaces/touch_api/aruco_crop.py](artemis/interfaces/touch_api/aruco_crop.py) | Created | OpenCV 5.0.0 ArUco dictionary resolution, 4-marker detection, rotation-invariant inner-corner ordering, perspective homography computation, thread-safe homography caching, and normalized margin cropping. |
| [artemis/interfaces/touch_api/server.py](artemis/interfaces/touch_api/server.py) | Modified | Hot-reload and validation for all `USE_ARUCO_CROP` / `ARUCO_*` env settings, integration into `_capture_camera_frame_sync` and `GET /screenshot`, ArUco status fields on `GET /health`, and automatic homography cache clearing on camera release/index change. |
| [artemis/config/settings.py](artemis/config/settings.py) | Modified | Added `USE_ARUCO_CROP`, `ARUCO_DICT`, `ARUCO_OUTPUT_WIDTH`, `ARUCO_OUTPUT_HEIGHT`, and `ARUCO_CROP_TOP/BOTTOM/LEFT/RIGHT` fields with Pydantic pre-validators. |
| [.env.example](.env.example) | Modified | Documented default values for the 8 new ArUco `.env` configuration flags. |
| [scripts/detect_aruco_jig.py](scripts/detect_aruco_jig.py) | Created | Diagnostic calibration CLI that captures a frame from `PHYSICAL_CAMERA_INDEX` (or reads `--image`), scans common `cv2.aruco` dictionaries, identifies the matching dictionary & 4 marker IDs, saves annotated/warped preview JPEGs, and prints copy-ready `.env` settings. |
| [tests/unit/mcp/test_aruco_crop.py](tests/unit/mcp/test_aruco_crop.py) | Created | 8 unit tests covering synthetic perspective-warped jig detection, mixed marker rotations, margin cropping, homography caching & invalidation, dictionary/config validation, Touch API toggles + ADB preservation, `.env` hot-reload, and the `detect_aruco_jig.py` CLI. |
| [tests/unit/mcp/test_http_touch_actuator.py](tests/unit/mcp/test_http_touch_actuator.py) | Modified | Pinned `USE_ARUCO_CROP=false` in the autouse fixture so existing camera tests remain isolated from local `.env` edits. |

---

## 3. Configuration Reference (`.env` Flags)

All new flags support live `.env` hot-reloading in `artemis/interfaces/touch_api/server.py` (no server restart needed unless overridden by a pre-existing shell environment variable):

| Flag | Type | Default | Valid Values / Range | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `USE_ARUCO_CROP` | `bool` | `false` | `true`, `1`, `yes`, `on` / `false`, `0`, `no`, `off` | Master toggle for ArUco perspective warp & cropping when `USE_PHYSICAL_CAMERA=true`. |
| `ARUCO_DICT` | `str` | `"DICT_6X6_250"` | Any `cv2.aruco.DICT_*` constant (e.g., `DICT_4X4_50`, `DICT_5X5_100`, `DICT_6X6_250`, `DICT_APRILTAG_36h11`; case-insensitive) | Predefined OpenCV ArUco/AprilTag dictionary printed on the jig corner tabs. |
| `ARUCO_OUTPUT_WIDTH` | `int` | `720` | Positive integer (`> 0`) | Target width (px) of the warped quadrilateral **before** inner margin trimming. |
| `ARUCO_OUTPUT_HEIGHT` | `int` | `1600` | Positive integer (`> 0`) | Target height (px) of the warped quadrilateral **before** inner margin trimming. |
| `ARUCO_CROP_TOP` | `float` | `0.0` | `0.0` to `0.45` (`TOP + BOTTOM < 1.0`) | Normalized fraction trimmed from the top of the warped frame to exclude the jig border/tab gap above the phone screen. |
| `ARUCO_CROP_BOTTOM` | `float` | `0.0` | `0.0` to `0.45` (`TOP + BOTTOM < 1.0`) | Normalized fraction trimmed from the bottom of the warped frame. |
| `ARUCO_CROP_LEFT` | `float` | `0.0` | `0.0` to `0.45` (`LEFT + RIGHT < 1.0`) | Normalized fraction trimmed from the left edge of the warped frame. |
| `ARUCO_CROP_RIGHT` | `float` | `0.0` | `0.0` to `0.45` (`LEFT + RIGHT < 1.0`) | Normalized fraction trimmed from the right edge of the warped frame. |

### How to Calibrate Margins (`ARUCO_CROP_*`)
1. Run `scripts/detect_aruco_jig.py` with `0.0` margins first and inspect `aruco_debug/aruco_warped_preview.jpg`.
2. Measure the unwanted border/bezel pixel strips around the phone display (`top_px`, `bottom_px`, `left_px`, `right_px`) relative to `ARUCO_OUTPUT_WIDTH` × `ARUCO_OUTPUT_HEIGHT`:
   - `ARUCO_CROP_TOP = top_px / ARUCO_OUTPUT_HEIGHT`
   - `ARUCO_CROP_BOTTOM = bottom_px / ARUCO_OUTPUT_HEIGHT`
   - `ARUCO_CROP_LEFT = left_px / ARUCO_OUTPUT_WIDTH`
   - `ARUCO_CROP_RIGHT = right_px / ARUCO_OUTPUT_WIDTH`
3. Re-run `scripts/detect_aruco_jig.py` with `--crop-top ... --crop-bottom ... --crop-left ... --crop-right ...` until `aruco_warped_preview.jpg` contains strictly the active smartphone screen, then copy the printed block into `.env`.

---

## 4. Pipeline Architecture

1. **OpenCV 5.0.0 Detection (`resolve_aruco_dictionary`, `detect_aruco_quad`)**:
   - Resolves `ARUCO_DICT` against `cv2.aruco` and builds `cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id), params)` with sub-pixel corner refinement (`CORNER_REFINE_SUBPIX`).
   - If more than 4 markers appear in frame, keeps the 4 largest markers by polygon area.
2. **Spatial Ordering & Inner-Most Corner Extraction**:
   - Orders the 4 markers consistently as `(top_left, top_right, bottom_right, bottom_left)` using `(x + y, x - y)` extrema with a cyclic centroid-angle fallback.
   - Computes the centroid of the 4 markers and selects the **inner-most vertex** (minimum Euclidean distance to the quad centroid) from each marker's 4 corners, making detection invariant to individual marker sticker rotation on the 3D-printed tabs.
   - Rejects degenerate quads (`area <= 100.0 px²`).
3. **Homography & Thread-Safe Caching (`ArucoScreenCropper`)**:
   - Maps `[TL, TR, BR, BL]` to `[(0, 0), (W-1, 0), (W-1, H-1), (0, H-1)]` via `cv2.getPerspectiveTransform` and warps via `cv2.warpPerspective(..., (W, H), flags=cv2.INTER_LINEAR)`.
   - Caches the `(camera_index, frame_h, frame_w, dict_name, output_width, output_height)` homography matrix under a `threading.Lock()`.
   - If a subsequent frame temporarily misses a marker (e.g., robot arm occlusion or glare), `ArucoScreenCropper` logs a warning and reuses the cached homography matrix.
   - Changing `ARUCO_CROP_*` margins reuses the cached homography immediately; changing `camera_index`, `ARUCO_DICT`, input resolution, `ARUCO_OUTPUT_WIDTH/HEIGHT`, or closing/reopening the camera invalidates the cache.
   - If `< 4` markers are visible and no valid homography is cached yet, `process_frame()` raises a descriptive `RuntimeError` (returned as HTTP 500 JSON without silently falling back to ADB or raw desk frames).
4. **Normalized Margin Cropping & Touch API Integration**:
   - `apply_normalized_crop()` slices `[y0:y1, x0:x1]` from the warped image before JPEG encoding (`cv2.imencode(".jpg", frame)`), so `GET /screenshot` returns the rectified screen dimensions (`screen_width`, `screen_height`) and cropped JPEG bytes.
   - `GET /health` exposes `"aruco_crop_enabled"`, `"aruco_dict"`, and `"aruco_homography_cached"`.
   - When `USE_ARUCO_CROP=false`, `_capture_camera_frame_sync` skips `ArucoScreenCropper` and returns the raw camera frame unchanged; when `USE_PHYSICAL_CAMERA=false`, `GET /screenshot` uses `_capture_adb_screenshot` unchanged.

---

## 5. Calibration & Endpoint Testing Guide

### Step 1: Identify Jig Dictionary & Preview Crop
```powershell
uv run python -m scripts.detect_aruco_jig --camera-index 1 --output-dir aruco_debug
```
Optional flags:
- Test with explicit crop margins and dimensions:
  ```powershell
  uv run python -m scripts.detect_aruco_jig --camera-index 1 --width 720 --height 1600 --crop-top 0.08 --crop-bottom 0.08 --crop-left 0.05 --crop-right 0.05
  ```
- Inspect an offline saved image without touching the webcam:
  ```powershell
  uv run python -m scripts.detect_aruco_jig --image path\to\frame.jpg --output-dir aruco_debug
  ```
Check the generated previews:
- `aruco_debug/aruco_detected_preview.jpg`: shows detected marker boxes, `TL`/`TR`/`BR`/`BL` corner labels, and the green inner quadrilateral.
- `aruco_debug/aruco_warped_preview.jpg`: shows the final perspective-rectified and margin-cropped image that ARTEMIS will see.

### Step 2: Enable in `.env` and Test Touch API
Add the calibrated flags printed by `scripts/detect_aruco_jig.py` to `.env`:
```ini
USE_PHYSICAL_CAMERA=true
PHYSICAL_CAMERA_INDEX=1
USE_ARUCO_CROP=true
ARUCO_DICT=DICT_6X6_250
ARUCO_OUTPUT_WIDTH=720
ARUCO_OUTPUT_HEIGHT=1600
ARUCO_CROP_TOP=0.08
ARUCO_CROP_BOTTOM=0.08
ARUCO_CROP_LEFT=0.05
ARUCO_CROP_RIGHT=0.05
```

Start the Touch API server and verify `/health` and `/screenshot`:
```powershell
uv run python -m artemis.interfaces.touch_api.server
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/screenshot
```
Expected `/health` fields when active: `"screenshot_source": "physical_camera"`, `"physical_camera_index": 1`, `"aruco_crop_enabled": true`, `"aruco_dict": "DICT_6X6_250"`.

---

## 6. Verification Summary

- **Ruff (`uv run ruff check --no-cache`)** on `artemis/config/settings.py`, `artemis/interfaces/touch_api/aruco_crop.py`, `artemis/interfaces/touch_api/server.py`, `scripts/detect_aruco_jig.py`, `tests/unit/mcp/test_aruco_crop.py`, and `tests/unit/mcp/test_http_touch_actuator.py`: `All checks passed!`.
- **Pyright**:
  - `uv run pyright --project pyright-core.json`: `0 errors, 0 warnings, 0 informations`.
  - `uv run pyright artemis/interfaces/touch_api/aruco_crop.py artemis/interfaces/touch_api/server.py artemis/config/settings.py scripts/detect_aruco_jig.py`: `0 errors, 0 warnings, 0 informations`.
- **Pytest**:
  - `uv run pytest tests/unit/mcp/test_aruco_crop.py tests/unit/mcp/test_http_touch_actuator.py tests/unit/test_drivers.py tests/unit/test_third_party_boundary.py -v`: `364 passed in 16.70s`.
  - `uv run pytest tests/unit/test_packaging_resources.py tests/unit/test_third_party_boundary.py -q`: `331 passed in 17.25s`.
- **Quality Debt Check**: Confirmed zero `except Exception` handlers or `# type: ignore` comments added in any modified or new file.

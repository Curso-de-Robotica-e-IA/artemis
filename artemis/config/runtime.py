# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime state coordination, temporary file lifecycles, and IPC synchronization."""

import os
from pathlib import Path
import time

from artemis.config.constants import (
    ENV_ANTIGRAVITY_LS_ADDRESS,
    ENV_ARTEMIS_IPC_PORT,
    IPC_PORT_FILENAME,
)
from artemis.config.paths import (
    ROOT_DIR,
    get_app_dir,
    get_ipc_port_file,
    get_ls_address_file,
    get_server_info_file,
    get_temp_dir,
    is_source_checkout,
)
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

_IPC_HTTP_PROBE_COOLDOWN_S = 60.0
_last_ipc_http_probe_failed_at: float | None = None


def _resolve_admin_status_url() -> str:
    """Resolve the local admin console status URL from server metadata (fallback port 8000)."""
    import json

    host = "127.0.0.1"
    port = 8000
    info_file = get_server_info_file()
    if info_file.exists():
        try:
            data = json.loads(info_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw_host = str(data.get("host") or "").strip()
                if raw_host and raw_host not in ("0.0.0.0", "::", "[::]"):
                    host = raw_host
                raw_port = data.get("port")
                if raw_port is not None and str(raw_port).isdigit():
                    parsed_port = int(str(raw_port))
                    if 1 <= parsed_port <= 65535:
                        port = parsed_port
        except (OSError, ValueError):
            pass
    return f"http://{host}:{port}/api/status"


def read_ipc_port() -> int | None:
    """Read the active ARTEMIS IPC port from environment, state files, or local server API."""
    global _last_ipc_http_probe_failed_at

    env_port = os.getenv(ENV_ARTEMIS_IPC_PORT)
    if env_port and env_port.strip().isdigit():
        return int(env_port.strip())

    candidate_paths = [get_temp_dir() / "artemis-ipc-port", get_app_dir() / IPC_PORT_FILENAME]
    if is_source_checkout():
        candidate_paths.append(ROOT_DIR / IPC_PORT_FILENAME)
    candidate_paths.append(get_ipc_port_file())
    for p in candidate_paths:
        if p.exists():
            try:
                content = p.read_text(encoding="utf-8").strip()
                if content.isdigit():
                    return int(content)
            except (OSError, ValueError):
                pass

    # Dynamic fallback: check local admin console status endpoint (with negative cooldown)
    now = time.monotonic()
    if (
        _last_ipc_http_probe_failed_at is not None
        and (now - _last_ipc_http_probe_failed_at) < _IPC_HTTP_PROBE_COOLDOWN_S
    ):
        return None

    try:
        import json
        import urllib.request

        req = urllib.request.Request(
            _resolve_admin_status_url(),
            headers={"User-Agent": "Artemis-IPC-Discovery"},
        )
        with urllib.request.urlopen(req, timeout=0.2) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                ipc_port = data.get("ipc_port") if isinstance(data, dict) else None
                if ipc_port and str(ipc_port).isdigit():
                    _last_ipc_http_probe_failed_at = None
                    return int(ipc_port)
    except (OSError, ValueError) as exc:
        logger.debug(f"IPC port discovery via admin console status skipped: {exc}")

    _last_ipc_http_probe_failed_at = now
    return None


def write_ipc_port(port: int) -> Path:
    """Save active IPC port to environment and temporary synchronization file."""
    global _last_ipc_http_probe_failed_at
    _last_ipc_http_probe_failed_at = None
    os.environ[ENV_ARTEMIS_IPC_PORT] = str(port)
    port_file = get_ipc_port_file()
    all_targets = [
        port_file,
        get_temp_dir() / "artemis-ipc-port",
        get_app_dir() / IPC_PORT_FILENAME,
    ]
    if is_source_checkout():
        all_targets.append(ROOT_DIR / IPC_PORT_FILENAME)
    for target in all_targets:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(port), encoding="utf-8")
        except Exception as e:
            logger.debug(f"Could not write IPC port to {target}: {e}")
    return port_file


def clear_ipc_port() -> None:
    """Remove IPC port synchronization state from the process and filesystem."""
    global _last_ipc_http_probe_failed_at
    _last_ipc_http_probe_failed_at = None
    os.environ.pop(ENV_ARTEMIS_IPC_PORT, None)
    all_targets = [
        get_ipc_port_file(),
        get_temp_dir() / "artemis-ipc-port",
        get_app_dir() / IPC_PORT_FILENAME,
    ]
    if is_source_checkout():
        all_targets.append(ROOT_DIR / IPC_PORT_FILENAME)
    for target in all_targets:
        if target.exists():
            try:
                target.unlink(missing_ok=True)
            except Exception as e:
                logger.debug(f"Failed to remove IPC port file {target}: {e}")


def read_ls_address() -> str | None:
    """Read the active Language Server address from environment or state file."""
    env_addr = os.getenv(ENV_ANTIGRAVITY_LS_ADDRESS)
    if env_addr and env_addr.strip():
        return env_addr.strip()

    addr_file = get_ls_address_file()
    if addr_file.exists():
        try:
            content = addr_file.read_text(encoding="utf-8").strip()
            if content:
                return content
        except Exception as e:
            logger.warning(f"Failed to read LS address from {addr_file}: {e}")

    return None


def write_ls_address(address: str) -> Path:
    """Save Language Server address to environment and temporary synchronization file."""
    clean_addr = address.strip()
    os.environ[ENV_ANTIGRAVITY_LS_ADDRESS] = clean_addr
    addr_file = get_ls_address_file()
    try:
        addr_file.parent.mkdir(parents=True, exist_ok=True)
        addr_file.write_text(clean_addr, encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to write LS address file to {addr_file}: {e}")
    return addr_file


def clear_ls_address() -> None:
    """Remove Language Server address synchronization state file."""
    addr_file = get_ls_address_file()
    if addr_file.exists():
        try:
            addr_file.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(f"Failed to remove LS address file {addr_file}: {e}")


def cleanup_temp_dir(subfolder: str | None = None, max_age_seconds: float | None = None) -> int:
    """Clean up expired temporary runtime files in the central temp directory.

    Args:
        subfolder: Optional subfolder within the temp directory.
        max_age_seconds: Maximum age in seconds before a file is deleted. If None, all files are purged.

    Returns:
        Number of files successfully deleted.
    """
    temp_dir = get_temp_dir(subfolder)
    if not temp_dir.exists():
        return 0

    now = time.time()
    deleted_count = 0

    for file_path in temp_dir.glob("*"):
        if file_path.is_file():
            try:
                if max_age_seconds is None or (now - file_path.stat().st_mtime) > max_age_seconds:
                    file_path.unlink(missing_ok=True)
                    deleted_count += 1
            except Exception as e:
                logger.warning(f"Could not delete temporary file {file_path}: {e}")

    return deleted_count


def init_ls_address() -> None:
    """Automatically write ANTIGRAVITY_LS_ADDRESS to shared synchronization file on startup.

    Allows decoupled background processes to communicate with Jetski.
    """
    ls_addr = os.environ.get(ENV_ANTIGRAVITY_LS_ADDRESS)
    if ls_addr:
        try:
            write_ls_address(ls_addr)
        except Exception as e:
            logger.debug(f"Failed to write LS address on startup: {e}")

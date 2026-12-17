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

"""Single-shot optical screenshot capture, VLM screen reading, and TCC CSV/JSON logging."""

from __future__ import annotations

import base64
from collections.abc import Callable
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any, Literal
import uuid

import cv2
from langchain_core.messages import HumanMessage
import numpy as np
from pydantic import BaseModel, Field

from artemis.config.llm import get_default_llm_config
from artemis.services.llm import build_chat_model
from artemis.vision_bench.calibration import BenchCalibration, BenchROIExtractor
from artemis.vision_bench.camera import create_frame_source, optics_from_calibration
from artemis.vision_bench.profiles import BenchProfileManager, describe_dut_context
from artemis.vision_bench.sharpness import SharpnessTracker, compute_laplacian_variance
from artemis.vision_bench.web_hitl import resolve_bench_runs_dir
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_OBSERVE_PROMPT",
    "HumanAuditStatus",
    "ObservationRecord",
    "encode_vlm_jpeg",
    "find_observation_record",
    "list_observation_records",
    "run_bench_observation",
    "update_observation_audit",
]

HumanAuditStatus = Literal["PENDING", "ACCURATE", "PARTIAL", "HALLUCINATION_OR_ERROR"]

VALID_HUMAN_AUDITS: frozenset[str] = frozenset(
    {"PENDING", "ACCURATE", "PARTIAL", "HALLUCINATION_OR_ERROR"}
)

CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "timestamp",
    "dut_profile",
    "camera_index",
    "rotation_deg",
    "exposure",
    "brightness",
    "laplacian_var",
    "image_raw_path",
    "image_rect_path",
    "prompt",
    "model_name",
    "provider",
    "vlm_latency_ms",
    "total_latency_ms",
    "image_payload_kb",
    "vlm_response_text",
    "human_audit",
    "human_audit_note",
)

DEFAULT_OBSERVE_PROMPT = (
    "Descreva objetivamente o que aparece na tela capturada pela câmera. "
    "Responda em português estruturado nos 3 tópicos abaixo:\n"
    "1. Contexto / tipo de tela (ex.: Tela de Bloqueio, Tela Inicial, App Ajustes, "
    "Central de Controle, Mostrador, Menu);\n"
    "2. Textos e valores numéricos legíveis (hora, data, bateria, títulos, notificações, botões);\n"
    "3. Elementos visuais principais e qualidade óptica (reflexo, desfoque, corte ou oclusão, se houver)."
)

VLMCaller = Callable[[bytes, str], tuple[str, str, str]]


class ObservationRecord(BaseModel):
    """Structured single-shot bench visual reading persisted to JSON and CSV."""

    run_id: str
    timestamp: str
    dut_profile: str
    dut_display_name: str = ""
    device_type: str = "generic_screen"
    camera_index: str = "1"
    rotation_deg: int = 0
    exposure: float | None = None
    brightness: float | None = None
    laplacian_var: float = 0.0
    laplacian_baseline: float | None = None
    sharpness_quality: str = "unknown"
    has_homography: bool = False
    roi_width: int = 0
    roi_height: int = 0
    image_raw_path: str
    image_rect_path: str
    image_vlm_path: str = ""
    prompt: str
    model_name: str
    provider: str
    vlm_latency_ms: float
    total_latency_ms: float
    image_payload_kb: float
    vlm_response_text: str
    human_audit: HumanAuditStatus = "PENDING"
    human_audit_note: str = Field(default="")


def encode_vlm_jpeg(
    frame_bgr: np.ndarray,
    *,
    max_long_side: int = 720,
    jpeg_quality: int = 88,
) -> tuple[bytes, tuple[int, int]]:
    """Resizes ``frame_bgr`` so its longest edge <= ``max_long_side`` and encodes as JPEG."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Cannot encode empty frame for VLM observation.")
    h, w = frame_bgr.shape[:2]
    cap = max(256, min(1024, int(max_long_side)))
    long_side = max(h, w)
    if long_side > cap:
        scale = cap / float(long_side)
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = frame_bgr
        new_w, new_h = w, h

    ok, encoded = cv2.imencode(
        ".jpg",
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(60, min(95, int(jpeg_quality)))],
    )
    if not ok:
        raise RuntimeError("Failed to encode optimized JPEG payload for VLM.")
    return encoded.tobytes(), (new_w, new_h)


def _extract_response_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _build_full_observation_prompt(
    user_prompt: str,
    calibration: BenchCalibration | None,
) -> str:
    dut_ctx = describe_dut_context(calibration)
    orientation = ""
    if calibration is not None:
        if calibration.output_height > calibration.output_width:
            orientation = " (orientação vertical / portrait)"
        elif calibration.output_width > calibration.output_height:
            orientation = " (orientação horizontal / landscape)"
    return (
        f"Contexto da Bancada Óptica: imagem capturada por câmera fixa de um {dut_ctx}{orientation}. "
        "Modo puramente observacional (zero toque, sem ADB/Xcode). "
        "Não sugira nem execute cliques; apenas leia e descreva fielmente o que está visível, "
        "sem inventar textos ilegíveis.\n\n"
        f"Instrução: {user_prompt.strip()}"
    )


def _invoke_configured_vlm(
    jpeg_bytes: bytes,
    full_prompt: str,
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
    timeout_s: float = 35.0,
) -> tuple[str, str, str]:
    """Calls the configured VLM (with automatic fallback) and returns ``(text, provider, model)``."""
    if os.environ.get("ARTEMIS_FAKE_LLM", "").strip() in {"1", "true", "yes"}:
        return (
            "[FAKE_LLM] Tela observada com sucesso via câmera da bancada (modo de teste hermético).",
            provider_override or "fake",
            model_override or "fake-vlm",
        )

    candidates: list[tuple[str, str]] = []
    if provider_override and model_override:
        candidates.append((provider_override.strip(), model_override.strip()))
    else:
        llm_cfg = get_default_llm_config()
        primary = llm_cfg.default or llm_cfg.operator
        if primary is not None:
            candidates.append((str(primary.provider), str(primary.model)))
            fallback = getattr(primary, "fallback", None)
            if fallback is not None:
                fb_pair = (str(fallback.provider), str(fallback.model))
                if fb_pair not in candidates:
                    candidates.append(fb_pair)

    if not candidates:
        candidates.append(("google", "gemini-3.5-flash-lite"))

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    msg = HumanMessage(
        content=[
            {"type": "text", "text": full_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
    )

    last_error: str | None = None
    for idx, (prov, mod) in enumerate(candidates):
        try:
            chat_model = build_chat_model(prov, mod, temperature=0.0, timeout=timeout_s)
            response = chat_model.invoke([msg])
            text = _extract_response_text(getattr(response, "content", response))
            if not text:
                raise RuntimeError(f"Empty response returned by {prov}/{mod}.")
            return text, prov, mod
        except (OSError, RuntimeError, TimeoutError, ValueError, TypeError) as exc:
            last_error = f"{prov}/{mod}: {exc}"
            logger.warning(
                f"Bench VLM observation attempt {idx + 1}/{len(candidates)} failed ({last_error})"
            )
            continue

    raise RuntimeError(
        f"Falha ao consultar o modelo VLM na bancada ({last_error or 'nenhum provedor respondeu'})."
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_session_files(session_dir: Path, payload: dict[str, Any]) -> None:
    """Atomically writes ``session_log.json`` and ``observations.csv`` for a daily DUT session."""
    session_dir.mkdir(parents=True, exist_ok=True)
    json_path = session_dir / "session_log.json"
    _atomic_write_text(
        json_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )

    csv_path = session_dir / "observations.csv"
    records = payload.get("records") or []
    tmp_csv = csv_path.with_suffix(f".csv.{uuid.uuid4().hex[:8]}.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            if isinstance(rec, dict):
                row = {col: rec.get(col, "") for col in CSV_COLUMNS}
                writer.writerow(row)
    os.replace(tmp_csv, csv_path)


def _load_session_payload(session_dir: Path, *, date_str: str, dut_profile: str) -> dict[str, Any]:
    json_path = session_dir / "session_log.json"
    if json_path.is_file():
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("records"), list):
                return raw
        except (OSError, ValueError):
            pass
    return {
        "date": date_str,
        "dut_profile": dut_profile,
        "records": [],
    }


def _capture_frames_from_calibration(
    calibration: BenchCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Opens camera transiently, captures one rotated raw frame and rectified ROI, and closes."""
    saved_optics = optics_from_calibration(calibration)
    pref_w, pref_h = (
        calibration.preferred_resolution if calibration.preferred_resolution else (None, None)
    )
    source = create_frame_source(
        calibration.camera_source,
        width=pref_w,
        height=pref_h,
        backend=calibration.camera_backend or "auto",
        optics=saved_optics,
    )
    source.open()
    try:
        raw_frame = source.read_frame(timeout_s=4.0)
    finally:
        source.close()

    extractor = BenchROIExtractor(calibration)
    rotated = extractor.prepare_camera_frame(raw_frame)
    roi = extractor.extract(rotated, already_rotated=True)
    return rotated, roi


def run_bench_observation(
    *,
    prompt: str | None = None,
    profile_id: str | None = None,
    calibration: BenchCalibration | None = None,
    profiles_dir: str | Path | None = None,
    legacy_calibration_path: str | Path | None = None,
    runs_dir: str | Path | None = None,
    frames_provider: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
    vlm_caller: VLMCaller | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    max_long_side: int = 720,
    jpeg_quality: int = 88,
    timeout_s: float = 35.0,
) -> ObservationRecord:
    """Executes one complete Capture -> Sharpness -> Save PNG/JPG -> VLM Read -> Log JSON/CSV cycle."""
    total_start = time.perf_counter()

    if calibration is None:
        manager = BenchProfileManager(
            profiles_dir=profiles_dir,
            legacy_calibration_path=legacy_calibration_path,
        )
        resolved_cal, _, resolved_pid = manager.resolve_calibration(profile_id=profile_id)
        if resolved_cal is None:
            raise RuntimeError(
                f"Calibração do perfil '{resolved_pid}' não encontrada. "
                "Configure a câmera em /bench antes de observar."
            )
        active_cal = resolved_cal
        active_pid = resolved_pid
    else:
        active_cal = calibration
        active_pid = profile_id or calibration.profile_id or "smartwatch"

    if frames_provider is not None:
        raw_rotated_bgr, roi_bgr = frames_provider()
    else:
        raw_rotated_bgr, roi_bgr = _capture_frames_from_calibration(active_cal)

    if roi_bgr is None or roi_bgr.size == 0:
        raise RuntimeError("Frame capturado da câmera da bancada está vazio.")

    lap_var = compute_laplacian_variance(roi_bgr)
    sharp_snap = SharpnessTracker(baseline=active_cal.laplacian_baseline).update(lap_var)

    now_dt = datetime.now()
    date_str = now_dt.strftime("%Y%m%d")
    run_id = f"obs_{now_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    timestamp_iso = now_dt.isoformat(timespec="milliseconds")

    runs_root = resolve_bench_runs_dir(runs_dir)
    session_dir = runs_root / f"{date_str}_{active_pid}"
    images_dir = session_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    raw_png_path = images_dir / f"{run_id}_raw.png"
    rect_png_path = images_dir / f"{run_id}_rect.png"
    vlm_jpg_path = images_dir / f"{run_id}_vlm.jpg"

    if not cv2.imwrite(str(raw_png_path), raw_rotated_bgr):
        raise RuntimeError(f"Failed to write raw PNG to '{raw_png_path}'.")
    if not cv2.imwrite(str(rect_png_path), roi_bgr):
        raise RuntimeError(f"Failed to write rectified PNG to '{rect_png_path}'.")

    vlm_jpeg_bytes, _ = encode_vlm_jpeg(
        roi_bgr,
        max_long_side=max_long_side,
        jpeg_quality=jpeg_quality,
    )
    vlm_jpg_path.write_bytes(vlm_jpeg_bytes)
    payload_kb = round(len(vlm_jpeg_bytes) / 1024.0, 2)

    user_prompt = (prompt or "").strip() or DEFAULT_OBSERVE_PROMPT
    full_prompt = _build_full_observation_prompt(user_prompt, active_cal)

    vlm_start = time.perf_counter()
    if vlm_caller is not None:
        vlm_text, used_provider, used_model = vlm_caller(vlm_jpeg_bytes, full_prompt)
    else:
        vlm_text, used_provider, used_model = _invoke_configured_vlm(
            vlm_jpeg_bytes,
            full_prompt,
            provider_override=provider_override,
            model_override=model_override,
            timeout_s=timeout_s,
        )
    vlm_latency_ms = round((time.perf_counter() - vlm_start) * 1000.0, 1)
    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 1)

    roi_h, roi_w = roi_bgr.shape[:2]
    record = ObservationRecord(
        run_id=run_id,
        timestamp=timestamp_iso,
        dut_profile=active_pid,
        dut_display_name=active_cal.display_name or active_pid,
        device_type=active_cal.device_type,
        camera_index=str(active_cal.camera_source),
        rotation_deg=int(active_cal.effective_rotation_deg),
        exposure=active_cal.exposure,
        brightness=active_cal.brightness,
        laplacian_var=lap_var,
        laplacian_baseline=active_cal.laplacian_baseline,
        sharpness_quality=sharp_snap.quality,
        has_homography=active_cal.has_custom_homography(),
        roi_width=roi_w,
        roi_height=roi_h,
        image_raw_path=str(raw_png_path).replace("\\", "/"),
        image_rect_path=str(rect_png_path).replace("\\", "/"),
        image_vlm_path=str(vlm_jpg_path).replace("\\", "/"),
        prompt=user_prompt,
        model_name=used_model,
        provider=used_provider,
        vlm_latency_ms=vlm_latency_ms,
        total_latency_ms=total_latency_ms,
        image_payload_kb=payload_kb,
        vlm_response_text=vlm_text,
        human_audit="PENDING",
        human_audit_note="",
    )

    session_payload = _load_session_payload(
        session_dir, date_str=date_str, dut_profile=active_pid
    )
    session_payload["records"].append(record.model_dump(mode="json"))
    _write_session_files(session_dir, session_payload)

    return record


def _iter_observation_session_dirs(runs_dir: str | Path | None = None) -> list[Path]:
    root = resolve_bench_runs_dir(runs_dir)
    if not root.is_dir():
        return []
    dirs = [
        p
        for p in root.iterdir()
        if p.is_dir() and (p / "session_log.json").is_file()
    ]
    dirs.sort(key=lambda p: p.name, reverse=True)
    return dirs


def find_observation_record(
    run_id: str,
    *,
    runs_dir: str | Path | None = None,
) -> tuple[ObservationRecord, Path] | None:
    """Finds a stored observation record by ``run_id`` across ``logs/bench_runs/``."""
    target_id = str(run_id).strip()
    if not target_id:
        return None
    for session_dir in _iter_observation_session_dirs(runs_dir):
        try:
            raw = json.loads((session_dir / "session_log.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        records = raw.get("records") if isinstance(raw, dict) else None
        if not isinstance(records, list):
            continue
        for item in records:
            if isinstance(item, dict) and str(item.get("run_id")) == target_id:
                return ObservationRecord.model_validate(item), session_dir
    return None


def list_observation_records(
    *,
    profile_id: str | None = None,
    date_str: str | None = None,
    limit: int = 30,
    runs_dir: str | Path | None = None,
) -> list[ObservationRecord]:
    """Returns recent observation records sorted newest-first."""
    results: list[ObservationRecord] = []
    clean_prof = profile_id.strip().lower() if profile_id else None
    clean_date = date_str.strip() if date_str else None

    for session_dir in _iter_observation_session_dirs(runs_dir):
        if clean_date and not session_dir.name.startswith(clean_date):
            continue
        try:
            raw = json.loads((session_dir / "session_log.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        records = raw.get("records") if isinstance(raw, dict) else None
        if not isinstance(records, list):
            continue
        for item in reversed(records):
            if not isinstance(item, dict):
                continue
            if clean_prof and str(item.get("dut_profile", "")).lower() != clean_prof:
                continue
            try:
                results.append(ObservationRecord.model_validate(item))
            except ValueError:
                continue
            if len(results) >= max(1, int(limit)):
                return results
    return results


def update_observation_audit(
    run_id: str,
    *,
    human_audit: HumanAuditStatus,
    human_audit_note: str | None = None,
    runs_dir: str | Path | None = None,
) -> ObservationRecord:
    """Updates ``human_audit`` and optional note in both ``session_log.json`` and ``observations.csv``."""
    clean_audit = str(human_audit).strip().upper()
    if clean_audit not in VALID_HUMAN_AUDITS:
        raise ValueError(
            f"Invalid human_audit {human_audit!r}. Must be one of {sorted(VALID_HUMAN_AUDITS)}."
        )
    target_id = str(run_id).strip()
    for session_dir in _iter_observation_session_dirs(runs_dir):
        json_path = session_dir / "session_log.json"
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            continue
        for idx, item in enumerate(records):
            if isinstance(item, dict) and str(item.get("run_id")) == target_id:
                item["human_audit"] = clean_audit
                if human_audit_note is not None:
                    item["human_audit_note"] = str(human_audit_note).strip()
                records[idx] = item
                _write_session_files(session_dir, payload)
                return ObservationRecord.model_validate(item)

    raise FileNotFoundError(f"Observation run_id '{run_id}' not found in bench logs.")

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

"""Entrypoint CLI da Bancada de Visao para Smartwatch (100% livre de ADB).

Exemplos de uso:
  1) Calibracao unica da camera fixa no suporte 3D (salva em config/bench_calibration.json):
       uv run python bench_main.py --calibrate --camera 0 --shape rect
       uv run python bench_main.py --calibrate --camera 0 --shape circle

  2) Executar uma task com o modo padrao 'Operador Humano na Bancada' (bench_human):
       uv run python bench_main.py "Abrir configuracoes e verificar o nivel da bateria"

  3) Executar em modo simulado (sem pausa humana) ou pronto para o futuro robo HTTP:
       uv run python bench_main.py --transport sim "Abrir configuracoes"
       uv run python bench_main.py --transport robot --robot-url http://127.0.0.1:8002 "Abrir configuracoes"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Literal

from artemis.vision_bench.calibration import BenchCalibration
from artemis.vision_bench.calibrator import calibrate_bench_camera
from artemis.vision_bench.intents import artemis_to_unit_coord
from artemis.vision_bench.observer import run_bench_observation
from artemis.vision_bench.profiles import BenchProfileManager

DEFAULT_BENCH_TASK = (
    "Observe the device screen under the camera and describe all legible text, time, battery, and active UI state."
)

_TRANSPORT_TO_BACKEND: dict[str, str] = {
    "human": "bench_human",
    "sim": "bench_sim",
    "robot": "bench_robot",
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ARTEMIS - Leitura Visual de Bancada para Smartwatch (Zero ADB)",
    )
    parser.add_argument(
        "goal",
        nargs="?",
        default=DEFAULT_BENCH_TASK,
        help="Objetivo em linguagem natural para executar no smartwatch.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Abre a ferramenta interativa de calibracao fixa (homografia) da camera 3D.",
    )
    parser.add_argument(
        "--dut-profile",
        default=None,
        help="Perfil de dispositivo (ex: ios_iphone, smartwatch). Se omitido, usa o perfil ativo.",
    )
    parser.add_argument(
        "--observe",
        action="store_true",
        help="Executa captura unica (screenshot + leitura VLM) sem acionar toques fisicos.",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Indice da webcam (ex: 0, 1), URL RTSP/HTTP ou caminho de imagem/video.",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="Caminho explicito do arquivo JSON de calibracao (sobrescreve o perfil ativo).",
    )
    parser.add_argument(
        "--shape",
        choices=["rect", "circle"],
        default="rect",
        help="Formato fisico da tela do smartwatch durante a calibracao (rect ou circle).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=480,
        help="Resolucao quadrada de saida da ROI retificada durante a calibracao (padrao: 480).",
    )
    parser.add_argument(
        "--rotation",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotacao inicial da camera em graus (0, 90, 180 ou 270).",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Habilita normalizacao leve de contraste/iluminacao (CLAHE) na calibracao.",
    )
    parser.add_argument(
        "--transport",
        choices=["human", "sim", "robot"],
        default="human",
        help="Transporte de atuacao fisica: 'human' (padrao), 'sim' (dry-run) ou 'robot' (HTTP).",
    )
    parser.add_argument(
        "--robot-url",
        default="http://127.0.0.1:8002",
        help="URL base do controlador HTTP do robo fisico (usado com --transport robot).",
    )
    parser.add_argument(
        "--profile",
        choices=["flash", "pro"],
        default="flash",
        help="Perfil de execucao do ARTEMIS (padrao: flash).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Limite opcional de passos/turnos da task.",
    )
    parser.add_argument(
        "--settle-ms",
        type=int,
        default=250,
        help="Atraso de estabilizacao (ms) antes da captura do novo frame da camera.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Desativa a janela OpenCV de preview (confirmacao somente via terminal).",
    )
    return parser.parse_args(argv)


def _format_unit_coords(coords: object) -> str:
    if not isinstance(coords, (list, tuple)) or not coords:
        return "N/A"
    if len(coords) == 2 and all(isinstance(v, (int, float)) for v in coords):
        return f"({artemis_to_unit_coord(coords[0]):.3f}, {artemis_to_unit_coord(coords[1]):.3f})"
    if len(coords) == 4 and all(isinstance(v, (int, float)) for v in coords):
        return (
            f"({artemis_to_unit_coord(coords[0]):.3f}, {artemis_to_unit_coord(coords[1]):.3f}) -> "
            f"({artemis_to_unit_coord(coords[2]):.3f}, {artemis_to_unit_coord(coords[3]):.3f})"
        )
    return str(coords)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    profile_mgr = BenchProfileManager()
    resolved_cal, resolved_cal_path, active_profile_id = profile_mgr.resolve_calibration(
        calibration_path=args.calibration,
        profile_id=args.dut_profile,
    )
    cal_path = Path(args.calibration) if args.calibration else resolved_cal_path
    effective_camera = (
        str(args.camera)
        if args.camera is not None
        else (resolved_cal.camera_source if resolved_cal is not None else "1")
    )

    if args.calibrate:
        rotation: Literal[0, 90, 180, 270] = (
            args.rotation
            if args.rotation != 0 or resolved_cal is None
            else resolved_cal.effective_rotation_deg
        )
        shape: Literal["rect", "circle"] = args.shape
        target_size = args.size if args.size != 480 else (768 if active_profile_id == "ios_iphone" else 480)
        try:
            calibrate_bench_camera(
                camera_source=effective_camera,
                output_path=cal_path,
                screen_shape=shape,
                output_width=target_size,
                output_height=target_size,
                rotation_deg=rotation,
                apply_clahe=args.clahe,
                profile_id=active_profile_id,
                display_name=resolved_cal.display_name if resolved_cal else None,
                device_type=resolved_cal.device_type if resolved_cal else None,
            )
            return 0
        except KeyboardInterrupt:
            print("\nCalibracao cancelada.", flush=True)
            return 130

    if args.observe:
        rec = run_bench_observation(
            prompt=args.goal if args.goal != DEFAULT_BENCH_TASK else None,
            profile_id=active_profile_id,
            calibration=resolved_cal,
        )
        print("\n" + "=" * 76)
        print(f"  ARTEMIS — LEITURA VISUAL RAPIDA ({rec.dut_display_name} / {rec.dut_profile})")
        print("-" * 76)
        print(f"  Run ID:       {rec.run_id}")
        print(f"  Modelo:       {rec.provider}/{rec.model_name}")
        print(f"  Latencia VLM: {rec.vlm_latency_ms:.0f} ms (Total: {rec.total_latency_ms:.0f} ms)")
        print(f"  Payload JPEG: {rec.image_payload_kb:.1f} KB | Nitidez Lap: {rec.laplacian_var:.1f}")
        print(f"  Imagem PNG:   {rec.image_rect_path}")
        print("-" * 76)
        print(rec.vlm_response_text)
        print("=" * 76 + "\n", flush=True)
        return 0

    loaded_cal: BenchCalibration | None = resolved_cal
    if loaded_cal is None and not cal_path.exists():
        print(
            f"[Aviso] Arquivo de calibracao '{cal_path}' nao encontrado.\n"
            f"        Execute primeiro: uv run python bench_main.py --calibrate --camera {effective_camera}\n"
            "        (Continuando com fallback de frame inteiro da camera.)",
            flush=True,
        )

    # Configura o ARTEMIS em modo 100% visao de bancada (zero ADB/XML/scrcpy).
    os.environ["ARTEMIS_DRIVER_BACKEND"] = "bench_camera"
    os.environ["ARTEMIS_ACTUATOR_BACKEND"] = _TRANSPORT_TO_BACKEND[args.transport]
    os.environ["VISION_ONLY_MODE"] = "true"
    os.environ["ARTEMIS_BENCH_CAMERA_SOURCE"] = str(effective_camera)
    os.environ["ARTEMIS_BENCH_CALIBRATION_PATH"] = str(cal_path)
    os.environ["ARTEMIS_BENCH_PROFILE"] = str(active_profile_id)
    os.environ["ARTEMIS_BENCH_PREVIEW"] = "false" if args.no_preview else "true"
    os.environ["ARTEMIS_BENCH_ROBOT_URL"] = str(args.robot_url)
    os.environ["ARTEMIS_BENCH_SETTLE_MS"] = str(args.settle_ms)
    os.environ["ARTEMIS_KEEP_DEVICE_AWAKE"] = "false"

    from artemis import ArtemisRunner

    print("\n" + "=" * 76)
    print(f"  ARTEMIS — BANCADA OPTICA MULTI-DUT ({active_profile_id} / ZERO ADB)")
    print("-" * 76)
    print(f"  Camera:      {effective_camera}")
    print(f"  Perfil DUT:  {active_profile_id}")
    print(f"  Calibracao:  {cal_path}")
    if loaded_cal is not None and loaded_cal.has_optical_settings():
        print(
            f"  Optica:      AF={loaded_cal.autofocus} | Foco={loaded_cal.focus_value} | "
            f"Exp={loaded_cal.exposure} | Baseline Lap={loaded_cal.laplacian_baseline}"
        )
    print(f"  Transporte:  {_TRANSPORT_TO_BACKEND[args.transport]}")
    print(f"  Perfil:      {args.profile}")
    print(f"  Objetivo:    {args.goal}")
    print("=" * 76 + "\n", flush=True)

    start_time = time.time()
    with ArtemisRunner(device_serial="smartwatch-bench", profile=args.profile) as bot:
        result = bot.run(
            args.goal,
            return_steps=True,
            max_steps=args.max_steps,
        )
    elapsed = time.time() - start_time

    print(f"\nTempo total de execucao: {elapsed:.2f}s")
    if isinstance(result, dict):
        print(f"Status final: {result.get('status')}")
        steps = result.get("steps") or []
        for step in steps:
            print(f"\nPasso {step.get('step_number')}: {step.get('command')}")
            print(f"  Coordenadas [0.0..1.0]: {_format_unit_coords(step.get('coordinates'))}")
            print(f"  Coordenadas [0..1000]:  {step.get('coordinates')}")
            print(f"  Status da acao:         {step.get('status', 'concluido')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

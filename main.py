import subprocess
import time
from contextlib import contextmanager

from artemis import ArtemisRunner
from artemis.toolchain import find_scrcpy


def mirror_screen(
    device_serial: str,
    title: str = "Artemis - Smartphone Mirror",
    always_on_top: bool = True,
) -> subprocess.Popen | None:
    """Inicia o espelhamento da tela via scrcpy em segundo plano."""
    scrcpy_bin = find_scrcpy() or "scrcpy"
    try:
        cmd = [
            scrcpy_bin,
            "--serial",
            device_serial,
            "--window-title",
            title,
            "--stay-awake",
        ]
        if always_on_top:
            cmd.append("--always-on-top")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.0)  # Aguarda a janela do scrcpy carregar
        return proc
    except Exception as e:
        print(f"[Aviso] Não foi possível iniciar o espelhamento via scrcpy: {e}")
        return None


@contextmanager
def start_screen_mirror(
    device_serial: str,
    title: str = "Artemis - Smartphone Mirror",
    auto_close: bool = True,
    always_on_top: bool = True,
):
    """Context manager que mantém a tela espelhada durante a execução."""
    proc = mirror_screen(device_serial, title=title, always_on_top=always_on_top)
    try:
        yield proc
    finally:
        if auto_close and proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

def get_device_serial() -> str:
    """Retorna o serial do dispositivo conectado via ADB."""
    try:
        result = subprocess.run(
            ["adb", "devices"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = result.stdout.strip().splitlines()
        for line in lines[1:]:  # Ignora a primeira linha (cabeçalho)
            if line.strip() and "device" in line:
                return line.split()[0]
    except Exception as e:
        print(f"[Erro] Não foi possível obter o serial do dispositivo: {e}")
    return ""


DEVICE_SERIAL = get_device_serial()

# Espelha a tela em segundo plano enquanto executa o bot
# Dica: defina auto_close=False se preferir manter a janela do scrcpy aberta após a automação

task_description = {
    "preconditions": {"control_center_style": "modern"},
      "goal": "Verify Quick Settings (Modern Control Center style): 1) Swipe down from the top-right corner to open Modern Quick Settings with blurred background and verify the brightness slider icon animation across high (filled), middle (half), and low (hollow) brightness levels. 2) Check that Device control / smart control is available. 3) Tap the Internet tile and verify the popup displays Mobile Data and Wi-Fi. 4) Swipe down from the top-left corner to open the Notification curtain with blurred background and scroll through the notifications. 5) Swipe left on the Notification curtain to switch to Quick Settings, then swipe right on Quick Settings to return to the Notification curtain.",
      "notes": "Setup posts 6 benchmark notifications for deterministic scroll verification. Device MUST be in Modern control center style (Settings > Home & lock screen > Control Center > Modern style); Classic style fails this task. Enforcement: am start -n com.android.systemui/com.motorola.systemui.prc.settings.PanelViewSettingActivity then select 'Modern style' (not stored in the settings provider; SystemUI-internal storage)."
    }

with start_screen_mirror(device_serial=DEVICE_SERIAL, auto_close=True):
    with ArtemisRunner(device_serial=DEVICE_SERIAL, profile="pro") as bot:
        # Basic task execution
        start_time = time.time()
        result = bot.run(
            f"{task_description['preconditions']} {task_description["goal"]}",
            return_steps=True,
        )
        end_time = time.time()
        print(f"Execution time: {end_time - start_time:.2f} seconds")

if result and "steps" in result:
    for step in result["steps"]:
        print(f"\nPasso {step['step_number']}: {step['command']}")
        print(f"  Activity atual: {step.get('current_activity') or step.get('activity') or 'Desconhecida'}")
        print(f"  Coordenadas (0-1000): {step['coordinates']}")
        print(f"  Pixels reais na tela: {step['pixel_coordinates']}")
        print(f"  Argumentos: {step['args']}")
        print(f"  Status da ação: {step.get('status', 'concluído')}")

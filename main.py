import argparse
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


def parse_args() -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Executa uma tarefa de automação Artemis no dispositivo Android conectado.",
    )
    parser.add_argument(
        "prompt",
        help="Objetivo/tarefa que o agente deve executar no dispositivo.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=("flash", "pro"),
        default="flash",
        help="Modo de execução: 'flash' (reativo e rápido) ou 'pro' (grafo completo). Padrão: flash.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device_serial = get_device_serial()
    if not device_serial:
        raise SystemExit("[Erro] Nenhum dispositivo Android conectado via ADB.")

    # Espelha a tela em segundo plano enquanto executa o bot
    # Dica: defina auto_close=False se preferir manter a janela do scrcpy aberta após a automação
    with start_screen_mirror(device_serial=device_serial, auto_close=True):
        with ArtemisRunner(device_serial=device_serial, profile=args.mode) as bot:
            # Basic task execution
            start_time = time.time()
            result = bot.run(
                args.prompt,
                return_steps=True,
            )
            end_time = time.time()
            print(f"Execution time: {end_time - start_time:.2f} seconds")

            print("Task Result:")
            print(result)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Єдиний запуск MQTT Analyzer і Network Guard."""

import argparse
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from src.network_config import (
    detect_default_interface,
    detect_interface_ip,
)

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

def main():
    parser = argparse.ArgumentParser(
        description="Smart Home Security — запуск аналізаторів"
    )
    parser.add_argument("--hub-ip", default=None)
    parser.add_argument("--iface", default=None)
    args = parser.parse_args()

    if args.iface is None:
        args.iface = detect_default_interface()
        print(
            f"[NETWORK] Автоматично визначено інтерфейс: {args.iface}",
            flush=True
        )

    if args.hub_ip is None:
        args.hub_ip = detect_interface_ip(args.iface)
        print(
            f"[NETWORK] Локальний хаб: {args.hub_ip}",
            flush=True
        )

    commands = {
        "MQTT Analyzer": [
            PYTHON, "-u", str(ROOT / "src/analyzer.py"),
            "--live", "--iface", args.iface,
        ],
        "Network Guard": [
            PYTHON, "-u", str(ROOT / "src/network_guard_tshark_v2.py"),
            "--hub-ip", args.hub_ip,
            "--live", "--iface", args.iface,
        ],
#         "Beaconing Analyzer": [
#             PYTHON, "-u", str(ROOT / "src/beaconing_context_live_test.py"),
#             "--iface", args.iface,
#         ],
    }

    backend = os.environ.get("AI_BACKEND", "ollama")

    consilium_version = os.environ.get(
        "CONSILIUM_VERSION", "v04"
    ).strip().lower()

    if (
        backend == "mlp"
        and consilium_version not in ("v03", "v04")
    ):
        raise RuntimeError(
            f"Невідома версія Consilium: {consilium_version}"
        )

    if os.environ.get("MAN_NETWORK_V3") == "1":
        if not (
            backend == "mlp"
            and consilium_version == "v04"
            and args.iface == "lo"
            and args.hub_ip == "127.0.0.1"
        ):
            raise RuntimeError(
                "Network Guard V3 requires local Consilium v0.4"
            )

        commands["Network Guard"] = [
            PYTHON, "-u",
            str(ROOT / "src/network_guard_tshark_v3_experiment.py"),
            "--hub-ip", args.hub_ip,
            "--live", "--iface", args.iface,
            "--emit-observations",
            "--output",
            str(ROOT / "results/network_events_v3_experiment.jsonl"),
        ]

        print(
            "[NETWORK] Experimental Network Guard V3 enabled",
            flush=True
        )

    consilium_script = (
        "consilium_live_v04.py"
        if consilium_version == "v04"
        else "consilium_live.py"
    )

    gemini_script = (
        "gemini_worker_v04.py"
        if backend == "mlp" and consilium_version == "v04"
        else "gemini_worker.py"
    )

    if backend == "mlp":
        mlp_python = ROOT / ".venv/bin/python"

        if not mlp_python.is_file():
            raise RuntimeError(
                f"Python-середовище MLP не знайдено: {mlp_python}"
            )

        commands[f"Consilium {consilium_version}"] = [
            str(mlp_python), "-u",
            str(ROOT / consilium_script),
        ]

    elif backend == "ollama":
        commands["AI Worker"] = [
            PYTHON, "-u", str(ROOT / "src/ai_worker.py"),
        ]

    else:
        raise RuntimeError(f"Невідомий AI_BACKEND: {backend}")

    processes = {}

    print("=" * 55, flush=True)
    print("SMART HOME SECURITY SYSTEM", flush=True)
    print(f"Hub: {args.hub_ip} | Interface: {args.iface}", flush=True)
    print("=" * 55, flush=True)

    try:
        for name, command in commands.items():
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                start_new_session=True,
            )
            processes[name] = process
            print(f"[START] {name} | PID: {process.pid}", flush=True)

        print("[SYSTEM] Для завершення натисніть Ctrl+C", flush=True)
        print("[GEMINI] Активація модуля обміну даними з Gemini", flush=True)

        stop_console = threading.Event()

        def console_commands():
            while not stop_console.is_set():
                try:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                    if not ready:
                        continue
                    command = sys.stdin.readline()
                    if not command:
                        return
                    command = command.strip().lower()
                except (OSError, ValueError):
                    return

                if command != "g":
                    if command:
                        print("[SYSTEM] Команда: g — Gemini Review", flush=True)
                    continue

                print("[GEMINI] Запуск модуля обміну даними...", flush=True)

                try:
                    subprocess.run(
                        [PYTHON, "-u", str(ROOT / gemini_script), "--menu"],
                        cwd=ROOT,
                        check=False,
                    )
                except OSError as error:
                    print(f"[GEMINI ERROR] {error}", flush=True)

                print("[SYSTEM] Повернення до LIVE-моніторингу", flush=True)

        console_thread = threading.Thread(
            target=console_commands,
            daemon=True,
        )
        console_thread.start()

        while True:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{name} завершився з кодом {process.returncode}"
                    )
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[SYSTEM] Зупинка...", flush=True)
    except RuntimeError as error:
        print(f"\n[ERROR] {error}", flush=True)
    finally:
        if "stop_console" in locals():
            stop_console.set()

        for process in processes.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)

        for process in processes.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

        print("[SYSTEM] Усі процеси завершено", flush=True)

if __name__ == "__main__":
    main()

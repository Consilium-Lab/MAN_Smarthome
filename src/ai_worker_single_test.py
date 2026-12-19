#!/usr/bin/env python3
"""Тестовий AI Worker: аналіз однієї збереженої події."""

import json
import sys
import time
import threading
from datetime import datetime, timezone
from pathlib import Path

from ai_local import analyze_event

ROOT = Path(__file__).resolve().parent.parent
EVENTS_FILE = ROOT / "results" / "network_events.jsonl"
RESULTS_FILE = ROOT / "results" / "ai_results.jsonl"


def main():
    if not EVENTS_FILE.exists():
        print("[AI ERROR] Журнал мережевих подій відсутній")
        return 1

    with EVENTS_FILE.open("r", encoding="utf-8") as file:
        lines = [line for line in file if line.strip()]

    if not lines:
        print("[AI ERROR] Журнал мережевих подій порожній")
        return 1

    event = json.loads(lines[-1])

    print("[AI] Тестовий аналіз збереженої події", flush=True)
    print(f"[AI] Event ID: {event.get('event_id')}", flush=True)
    print(
        f"[AI] Rules: {event.get('detected_rules')}",
        flush=True
    )

    started = time.monotonic()
    stop_indicator = threading.Event()

    def show_indicator():
        frames = ("◰", "◳", "◲", "◱")
        index = 0

        while not stop_indicator.is_set():
            seconds = int(time.monotonic() - started)
            print(
                f"\r[AI] {frames[index % 4]} Qwen аналізує... {seconds} с",
                end="",
                flush=True
            )
            index += 1
            stop_indicator.wait(0.5)

        print("\r\033[2K", end="", flush=True)

    indicator = threading.Thread(target=show_indicator, daemon=True)
    indicator.start()

    error_message = None

    try:
        analysis = analyze_event(event)
    except (RuntimeError, ValueError, KeyError) as error:
        error_message = str(error)
    finally:
        stop_indicator.set()
        indicator.join()

    if error_message is not None:
        print(f"[AI ERROR] {error_message}", flush=True)
        return 1

    elapsed = round(time.monotonic() - started, 2)

    result = {
        "event_id": event.get("event_id"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": __import__("os").getenv(
            "OLLAMA_MODEL", "qwen3:4b"
        ),
        "analysis_seconds": elapsed,
        "ai_analysis": {
            "local_qwen": analysis
        }
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(
        "[AI RESULT]",
        json.dumps(analysis, ensure_ascii=False, indent=2),
        flush=True
    )
    print(f"[AI] Час аналізу: {elapsed} с", flush=True)
    print(f"[AI] Результат збережено: {RESULTS_FILE}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

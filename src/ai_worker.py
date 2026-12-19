#!/usr/bin/env python3
"""Тестовий AI Worker: аналіз однієї збереженої події."""

import json
import os
import sys
import time
import threading
from datetime import datetime, timezone
from pathlib import Path

from ai_local import analyze_event

ROOT = Path(__file__).resolve().parent.parent
EVENTS_FILES = [
    ROOT / "results" / "network_events.jsonl",
    ROOT / "results" / "mqtt_events.jsonl",
]
RESULTS_FILE = ROOT / "results" / "ai_results.jsonl"
ERRORS_FILE = ROOT / "results" / "ai_errors.jsonl"
MAX_ATTEMPTS = 3



def load_processed_ids():
    """Повертає ID подій із раніше збереженими висновками."""
    processed = set()

    if not RESULTS_FILE.exists():
        return processed

    with RESULTS_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[AI WARNING] Некоректний запис результату: "
                    f"рядок {line_number}",
                    flush=True
                )
                continue

            if not isinstance(result, dict):
                continue

            event_id = result.get("event_id")
            analysis = result.get("ai_analysis", {}).get("local_qwen")

            if isinstance(event_id, str) and isinstance(analysis, dict):
                processed.add(event_id)

    return processed



def load_pending_events(processed_ids):
    """Знаходить необроблені події в обох журналах."""
    pending = []
    seen = set(processed_ids)

    for events_file in EVENTS_FILES:
        if not events_file.exists():
            continue

        with events_file.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"[AI WARNING] Некоректний JSON: "
                        f"{events_file.name}, рядок {line_number}",
                        flush=True
                    )
                    continue

                if not isinstance(event, dict):
                    continue

                event_id = event.get("event_id")

                if not isinstance(event_id, str) or not event_id:
                    print(
                        f"[AI WARNING] Подія без event_id: "
                        f"{events_file.name}, рядок {line_number}",
                        flush=True
                    )
                    continue

                if event_id in seen:
                    continue

                seen.add(event_id)
                pending.append(event)

    return pending



def process_event(event):
    """Аналізує одну подію та зберігає результат."""
    event_id = event["event_id"]

    print(f"[AI] Аналіз події {event_id}", flush=True)
    print(f"[AI] Rules: {event.get('detected_rules')}", flush=True)

    model_name = os.environ["OLLAMA_MODEL"]
    started = time.monotonic()
    stop_indicator = threading.Event()

    def show_indicator():
        frames = ("◰", "◳", "◲", "◱")
        index = 0

        while not stop_indicator.is_set():
            seconds = int(time.monotonic() - started)
            print(
                f"\r[AI] {frames[index % 4]} {model_name} аналізує... {seconds} с",
                end="",
                flush=True
            )
            index += 1
            stop_indicator.wait(0.5)

        print("\r\033[2K", end="", flush=True)

    indicator = threading.Thread(target=show_indicator, daemon=True)
    indicator.start()

    try:
        analysis = analyze_event(event)
    finally:
        stop_indicator.set()
        indicator.join()

    elapsed = round(time.monotonic() - started, 2)

    result = {
        "event_id": event_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": os.environ["OLLAMA_MODEL"],
        "analysis_seconds": elapsed,
        "ai_analysis": {"local_qwen": analysis}
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(
        "[AI RESULT]",
        json.dumps(analysis, ensure_ascii=False),
        flush=True
    )
    print(f"[AI] Час аналізу: {elapsed} с", flush=True)


def main():
    """Безперервно обробляє нові мережеві події."""
    print("[AI] Worker запущено. Очікування подій...", flush=True)

    retry_after = {}
    attempts = {}
    exhausted = set()
    skip_old = os.getenv("AI_SKIP_OLD_EVENTS") == "1"
    skipped_ids = set()

    if skip_old:
        old_ids_json = os.getenv("AI_OLD_EVENT_IDS")

        if old_ids_json is None:
            raise RuntimeError(
                "Не передано список старих подій AI_OLD_EVENT_IDS"
            )

        old_ids = json.loads(old_ids_json)

        if not isinstance(old_ids, list) or not all(
            isinstance(event_id, str) for event_id in old_ids
        ):
            raise ValueError("Некоректний список AI_OLD_EVENT_IDS")

        skipped_ids = set(old_ids)

        print(
            f"[AI] Пропускаємо старі події: {len(skipped_ids)}",
            flush=True
        )

    try:
        while True:
            processed = load_processed_ids()
            pending = load_pending_events(processed)

            for event in pending:
                event_id = event["event_id"]

                if event_id in skipped_ids or event_id in exhausted:
                    continue

                if time.monotonic() < retry_after.get(event_id, 0):
                    continue

                attempts[event_id] = attempts.get(event_id, 0) + 1

                try:
                    process_event(event)
                    retry_after.pop(event_id, None)
                    attempts.pop(event_id, None)

                except (RuntimeError, ValueError, KeyError, OSError) as error:
                    attempt = attempts[event_id]

                    print(
                        f"[AI ERROR] {event_id}: "
                        f"спроба {attempt}/{MAX_ATTEMPTS}: {error}",
                        flush=True
                    )

                    error_record = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "event_id": event_id,
                        "model": os.environ["OLLAMA_MODEL"],
                        "attempt": attempt,
                        "max_attempts": MAX_ATTEMPTS,
                        "error": str(error)
                    }

                    ERRORS_FILE.parent.mkdir(parents=True, exist_ok=True)

                    with ERRORS_FILE.open("a", encoding="utf-8") as file:
                        file.write(
                            json.dumps(error_record, ensure_ascii=False) + "\n"
                        )

                    if attempt >= MAX_ATTEMPTS:
                        exhausted.add(event_id)
                        print(
                            f"[AI] Подію {event_id} відкладено "
                            f"після {MAX_ATTEMPTS} невдалих спроб",
                            flush=True
                        )
                    else:
                        retry_after[event_id] = time.monotonic() + 60

            time.sleep(2)

    except KeyboardInterrupt:
        print("\n[AI] Worker зупинено користувачем", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

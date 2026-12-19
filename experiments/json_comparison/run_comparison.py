import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.home() / "MAN_SmartHome_Portable"
TEST_DIR = ROOT / "experiments/json_comparison"
RESULTS = TEST_DIR / "comparison_results.jsonl"

sys.path.insert(0, str(ROOT / "src"))

import ai_local

MODELS = [
    "granite3.3:2b",
    "llama3.2:1b",
    "gemma3:1b",
    "qwen2.5:1.5b",
    "qwen3:0.6b",
    "qwen3:1.7b",
    "qwen3:4b",
]

print("\n=== ЕКСПЕРИМЕНТ А/Б/В ===")
for i, model in enumerate(MODELS, 1):
    print(f"{i}. {model}")

choice = input("Оберіть модель [1-7]: ").strip()

if not choice.isdigit() or not 1 <= int(choice) <= len(MODELS):
    raise SystemExit("Некоректний вибір")

model = MODELS[int(choice) - 1]
ai_local.OLLAMA_MODEL = model

print(f"\nМодель: {model}")
print("Промпт і параметри генерації не змінюються.\n")

for variant, filename in [
    ("A", "A_original.json"),
    ("B", "B_sensor_type.json"),
    ("C", "C_no_false_rule.json"),
]:
    event = json.loads(
        (TEST_DIR / filename).read_text(encoding="utf-8")
    )

    print(f"[{variant}] Аналіз...", flush=True)
    started = time.monotonic()

    try:
        analysis = ai_local.analyze_event(event)
        status = "ok"
        error = None
    except Exception as exc:
        analysis = None
        status = "error"
        error = str(exc)

    seconds = round(time.monotonic() - started, 2)

    diagnostics_path = ROOT / "results/qwen_last_response.json"
    diagnostics = None
    if status == "ok" and diagnostics_path.exists():
        diagnostics = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event["event_id"],
        "model": model,
        "variant": variant,
        "input_file": filename,
        "input_event": event,
        "status": status,
        "analysis_seconds": seconds,
        "analysis": analysis,
        "error": error,
        "diagnostics": diagnostics,
    }

    with RESULTS.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{variant}] Статус: {status} | Час: {seconds} с")
    print(json.dumps(analysis, ensure_ascii=False, indent=2))
    if error:
        print("Помилка:", error)
    print()

print("Експеримент завершено.")
print("Результати:", RESULTS)

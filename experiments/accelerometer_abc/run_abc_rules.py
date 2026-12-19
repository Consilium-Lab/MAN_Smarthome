import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "MAN_SmartHome_Portable"
TEST_DIR = ROOT / "experiments/accelerometer_abc"
RESULTS = TEST_DIR / "abc_rules_results.jsonl"

sys.path.insert(0, str(ROOT / "src"))
import ai_local

ai_local.OLLAMA_MODEL = "qwen2.5:1.5b"

# Окремий експериментальний варіант із більшим контекстом.
original_analyze = ai_local.analyze_event

def analyze_with_rules(event):
    from unittest.mock import patch
    import json as json_module

    original_dumps = json_module.dumps

    def modified_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and "options" in obj and "messages" in obj:
            obj = dict(obj)
            obj["options"] = dict(obj["options"])
            obj["options"]["num_ctx"] = 2048
        return original_dumps(obj, *args, **kwargs)

    with patch.object(ai_local.json, "dumps", modified_dumps):
        return original_analyze(event)

ai_local.analyze_event = analyze_with_rules

original_prompt = ai_local.SYSTEM_PROMPT
rules = (TEST_DIR / "sensor_rules.txt").read_text(encoding="utf-8")
ai_local.SYSTEM_PROMPT = original_prompt + "\n\n" + rules

print("=== ЕКСПЕРИМЕНТ A/B/C З ПРАВИЛАМИ ===")
print("Модель:", ai_local.OLLAMA_MODEL)
print("Промпт: початковий + правила акселерометра")
print("Параметри: temperature=0, num_ctx=2048, num_predict=160")

for variant in ("A", "B", "C"):
    event = json.loads(
        (TEST_DIR / f"{variant}_event.json").read_text(encoding="utf-8")
    )

    print(f"\n[{variant}] Аналіз...", flush=True)
    started = time.monotonic()

    try:
        analysis = ai_local.analyze_event(event)
        status = "ok"
        error = None
    except Exception as exc:
        analysis = None
        status = "error"
        error = str(exc)

    elapsed = round(time.monotonic() - started, 2)

    diagnostics = None
    diagnostics_path = ROOT / "results/qwen_last_response.json"
    if status == "ok" and diagnostics_path.exists():
        diagnostics = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": ai_local.OLLAMA_MODEL,
        "variant": variant,
        "condition": "with_sensor_rules",
        "status": status,
        "elapsed_seconds": elapsed,
        "analysis": analysis,
        "error": error,
        "diagnostics": diagnostics,
    }

    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{variant}] Час: {elapsed} с | Статус: {status}")
    print(json.dumps(analysis, ensure_ascii=False, indent=2))
    if error:
        print("Помилка:", error)

print("\nЕксперимент завершено.")
print("Результати:", RESULTS)

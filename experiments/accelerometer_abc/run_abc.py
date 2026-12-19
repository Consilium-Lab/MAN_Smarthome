import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "MAN_SmartHome_Portable"
TEST_DIR = ROOT / "experiments/accelerometer_abc"
RESULTS = TEST_DIR / "abc_results.jsonl"

sys.path.insert(0, str(ROOT / "src"))
import ai_local

ai_local.OLLAMA_MODEL = "qwen2.5:1.5b"

print("=== ЕКСПЕРИМЕНТ: АКСЕЛЕРОМЕТР A/B/C ===")
print("Модель:", ai_local.OLLAMA_MODEL)
print("Промпт: початковий, без змін")
print("Параметри: temperature=0, num_ctx=1024, num_predict=160")

for variant in ("A", "B", "C"):
    filename = TEST_DIR / f"{variant}_event.json"
    event = json.loads(filename.read_text(encoding="utf-8"))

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
    if diagnostics_path.exists():
        diagnostics = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": ai_local.OLLAMA_MODEL,
        "variant": variant,
        "input_event": event,
        "status": status,
        "elapsed_seconds": elapsed,
        "analysis": analysis,
        "error": error,
        "diagnostics": diagnostics if status == "ok" else None,
    }

    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{variant}] Час: {elapsed} с | Статус: {status}")
    print(json.dumps(analysis, ensure_ascii=False, indent=2))

    if error:
        print("Помилка:", error)

print("\nЕксперимент завершено.")
print("Результати:", RESULTS)

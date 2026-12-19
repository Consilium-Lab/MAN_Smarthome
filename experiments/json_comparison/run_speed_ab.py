import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.home() / "MAN_SmartHome_Portable"
DIR = ROOT / "experiments/json_comparison"
OUTPUT = DIR / "speed_ab_results.jsonl"

sys.path.insert(0, str(ROOT / "src"))
import ai_local

ai_local.OLLAMA_MODEL = "qwen2.5:1.5b"

FILES = {
    "A": DIR / "A_original.json",
    "B": DIR / "B_sensor_type.json",
}

ORDER = ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B"]

def run(variant, trial):
    event = json.loads(FILES[variant].read_text(encoding="utf-8"))
    start = time.monotonic()
    status = "ok"
    analysis = None
    error = None

    try:
        analysis = ai_local.analyze_event(event)
    except Exception as exc:
        status = "error"
        error = str(exc)

    elapsed = round(time.monotonic() - start, 3)

    diagnostics = None
    if status == "ok":
        path = ROOT / "results/qwen_last_response.json"
        if path.exists():
            diagnostics = json.loads(path.read_text(encoding="utf-8"))

    d = diagnostics or {}

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trial": trial,
        "variant": variant,
        "model": ai_local.OLLAMA_MODEL,
        "status": status,
        "elapsed_seconds": elapsed,
        "prompt_tokens": d.get("prompt_eval_count"),
        "prompt_seconds": (d["prompt_eval_duration"] / 1e9
                           if d.get("prompt_eval_duration") is not None else None),
        "output_tokens": d.get("eval_count"),
        "generation_seconds": (d["eval_duration"] / 1e9
                               if d.get("eval_duration") is not None else None),
        "load_seconds": (d["load_duration"] / 1e9
                         if d.get("load_duration") is not None else None),
        "analysis": analysis,
        "error": error,
    }

    with OUTPUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{trial}] {variant}: {status}, {elapsed:.2f} с", flush=True)

print("Модель:", ai_local.OLLAMA_MODEL)
print("Прогрів моделі (не враховується)...", flush=True)
run("A", 0)

print("Починаємо 10 вимірювань...", flush=True)
for number, variant in enumerate(ORDER, start=1):
    run(variant, number)

print("Завершено. Результати:", OUTPUT)

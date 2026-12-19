import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT = Path.home() / "MAN_SmartHome_Portable"
FOLDER = ROOT / "experiments/accelerometer_abc"

sys.path.insert(0, str(ROOT / "src"))
import ai_local

MODEL = "qwen2.5:1.5b"
OPTIONS = {
    "temperature": 0,
    "num_ctx": 2048,
    "num_predict": 256
}

def run_test(variant, with_rules):
    event = json.loads(
        (FOLDER / f"{variant}_event.json").read_text(encoding="utf-8")
    )

    system_prompt = ai_local.SYSTEM_PROMPT

    if with_rules:
        rules = (FOLDER / "sensor_rules.txt").read_text(encoding="utf-8")
        system_prompt += "\n\n" + rules

    condition = "rules" if with_rules else "baseline"

    payload = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "options": OPTIONS,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(event, ensure_ascii=False)
            }
        ]
    }

    print(f"\nТест {variant} | Умова: {condition}", flush=True)

    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    started = time.monotonic()
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "condition": condition,
        "model": MODEL,
        "options": OPTIONS,
        "input_event": event,
        "system_prompt": system_prompt
    }

    try:
        with urlopen(request, timeout=600) as response:
            result = json.load(response)

        record["elapsed_seconds"] = round(
            time.monotonic() - started, 2
        )
        record["done_reason"] = result.get("done_reason")
        record["prompt_eval_count"] = result.get("prompt_eval_count")
        record["eval_count"] = result.get("eval_count")
        record["prompt_eval_duration"] = result.get("prompt_eval_duration")
        record["eval_duration"] = result.get("eval_duration")
        record["load_duration"] = result.get("load_duration")
        record["raw_content"] = result.get("message", {}).get("content", "")

        try:
            record["analysis"] = json.loads(record["raw_content"])
            record["status"] = "ok"
        except json.JSONDecodeError as exc:
            record["analysis"] = None
            record["status"] = "invalid_json"
            record["error"] = str(exc)

    except Exception as exc:
        record["elapsed_seconds"] = round(
            time.monotonic() - started, 2
        )
        record["status"] = "error"
        record["error"] = str(exc)

    output = FOLDER / "controlled_results.jsonl"

    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("Статус:", record["status"])
    print("Час:", record["elapsed_seconds"], "с")
    print("Токенів промпту:", record.get("prompt_eval_count"))
    print("Токенів відповіді:", record.get("eval_count"))
    print("Причина завершення:", record.get("done_reason"))
    print("Відповідь:", record.get("raw_content"))
    if record.get("error"):
        print("Помилка:", record["error"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Використання: python3 run_controlled.py A baseline"
        )

    variant = sys.argv[1].upper()
    condition = sys.argv[2].lower()

    if variant not in ("A", "B", "C"):
        raise SystemExit("Варіант має бути A, B або C")

    if condition not in ("baseline", "rules"):
        raise SystemExit("Умова має бути baseline або rules")

    run_test(variant, condition == "rules")

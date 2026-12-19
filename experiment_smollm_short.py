import json
import time
from urllib.request import Request, urlopen

MODEL = "smollm2:1.7b"
URL = "http://127.0.0.1:11434/api/chat"

event = {
    "sensor": "temperature",
    "value": -12
}

system_prompt = (
    "You analyze Smart Home security events. "
    "Return ONLY a JSON object with these fields: "
    "risk_level (low, medium, high, critical), "
    "threat_type (short English label). "
    "Do not copy the input."
)

payload = {
    "model": MODEL,
    "stream": False,
    "format": "json",
    "options": {
        "temperature": 0,
        "num_ctx": 1024,
        "num_predict": 80
    },
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(event)}
    ]
}

request = Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("MODEL:", MODEL, flush=True)
print("EVENT:", json.dumps(event), flush=True)
print("Аналіз розпочато...", flush=True)

start = time.monotonic()

try:
    with urlopen(request, timeout=180) as response:
        result = json.load(response)

    elapsed = time.monotonic() - start
    content = result["message"]["content"]

    print("\n=== РЕЗУЛЬТАТ ===")
    print("Час:", round(elapsed, 2), "с")
    print("Завантаження моделі:", round(result.get("load_duration", 0) / 1e9, 2), "с")
    print("Обробка запиту:", round(result.get("prompt_eval_duration", 0) / 1e9, 2), "с")
    print("Генерація:", round(result.get("eval_duration", 0) / 1e9, 2), "с")
    print("Вхідних токенів:", result.get("prompt_eval_count"))
    print("Вихідних токенів:", result.get("eval_count"))
    print("Причина завершення:", result.get("done_reason"))
    print("Відповідь:", content)

    try:
        answer = json.loads(content)
        valid = (
            isinstance(answer, dict)
            and answer.get("risk_level")
            in {"low", "medium", "high", "critical"}
            and isinstance(answer.get("threat_type"), str)
            and bool(answer["threat_type"].strip())
        )
        print("Коректний формат:", valid)
    except json.JSONDecodeError:
        print("Коректний формат: False")

except Exception as error:
    print("ПОМИЛКА:", error)

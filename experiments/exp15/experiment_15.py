
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = ["smollm2:1.7b", "qwen2.5:1.5b"]
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

events = json.loads((BASE / "test_events.json").read_text(encoding="utf-8"))
knowledge = (BASE / "knowledge.txt").read_text(encoding="utf-8")

SYSTEM_PROMPT = """You are a network security analyst.
Analyze the observed network event.
Classify the evidence, not the assumed intent.
Return ONLY valid JSON with exactly two fields:
"threat_type" and "reason".

Allowed threat_type values:
port_scanning, syn_flood, brute_force, insufficient_evidence.

Do not invent missing evidence.
Keep the reason under 25 words."""

def analyze(model, event, use_knowledge):
    prompt = SYSTEM_PROMPT

    if use_knowledge:
        prompt += "\n\nREFERENCE KNOWLEDGE:\n" + knowledge

    prompt += "\n\nNETWORK EVENT:\n"
    prompt += json.dumps(event, ensure_ascii=False)
    prompt += "\n\nJSON RESPONSE:"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 100,
            "num_ctx": 2048
        },
        "keep_alive": "0s"
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.load(response)

    elapsed = time.perf_counter() - start

    return {
        "response": result.get("response", ""),
        "total_seconds": round(elapsed, 3),
        "load_seconds": round(result.get("load_duration", 0) / 1e9, 3),
        "prompt_tokens": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
        "done_reason": result.get("done_reason")
    }


def main():
    output = BASE / "results_15.jsonl"

    print("=== EXPERIMENT 15 ===", flush=True)
    print("Models:", ", ".join(MODELS), flush=True)
    print("Events:", len(events), flush=True)

    # Each event is tested in both conditions.
    # Baseline always runs before knowledge.
    for model in MODELS:
        for event in events:
            for use_knowledge in [False, True]:
                condition = "KNOWLEDGE" if use_knowledge else "BASELINE"

                print(
                    f"\n{model} | {event['id']} | {condition}",
                    flush=True
                )

                record = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": model,
                    "event_id": event["id"],
                    "condition": condition
                }

                try:
                    result = analyze(model, event, use_knowledge)
                    record.update(result)
                    print("Time:", result["total_seconds"], "s", flush=True)
                    print("Answer:", result["response"], flush=True)

                except Exception as exc:
                    record["error"] = str(exc)
                    print("ERROR:", exc, flush=True)

                with output.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n=== FINISHED ===", flush=True)
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()

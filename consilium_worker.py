#!/usr/bin/env python3
"""Consilium: експериментальний аналіз JSONL-подій."""
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
from feature_extractor import (
    FEATURE_NAMES, extract_features, extract_scenario
)

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/consilium_v03.joblib"
META = ROOT / "models/consilium_v03.json"
OUTPUT = ROOT / "results/consilium_results.jsonl"

INPUTS = [
    ROOT / "results/mqtt_events.jsonl",
    ROOT / "results/network_events.jsonl",
]

model = joblib.load(MODEL)
metadata = json.loads(META.read_text(encoding="utf-8"))

if metadata["features"] != FEATURE_NAMES:
    raise RuntimeError("Несумісний порядок ознак!")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

counts = {"processed": 0, "skipped": 0}

with OUTPUT.open("a", encoding="utf-8") as output:
    for path in INPUTS:
        if not path.exists():
            print(f"[SKIP] Файл відсутній: {path.name}")
            continue

        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    event = json.loads(line)
                    scenario = extract_scenario(event)
                    features = extract_features(event)

                    if scenario is None or features is None:
                        counts["skipped"] += 1
                        continue

                    prediction = int(model.predict([features])[0])
                    probability = float(
                        model.predict_proba([features])[0][
                            list(model.classes_).index(1)
                        ]
                    )

                    result = {
                        "event_id": event.get("event_id"),
                        "scenario": scenario["scenario"],
                        "model": "Consilium v0.3",
                        "mode": "experimental",
                        "prediction": prediction,
                        "anomaly_probability": probability,
                        "features": features,
                        "detected_rules": event.get("detected_rules", []),
                        "cloud_ai": {
                            "status": "not_connected"
                        }
                    }

                    output.write(
                        json.dumps(result, ensure_ascii=False) + "\n"
                    )
                    counts["processed"] += 1

                    print(
                        f"[CONSILIUM] {result['event_id']} | "
                        f"{result['scenario']} | "
                        f"prediction={prediction} | "
                        f"P={probability:.3f}"
                    )

                except (ValueError, TypeError, KeyError) as exc:
                    counts["skipped"] += 1
                    print(f"[SKIP] {exc}")

print("\n=== CONSILIUM WORKER ===")
print("Оброблено:", counts["processed"])
print("Пропущено:", counts["skipped"])
print("Результати:", OUTPUT)
